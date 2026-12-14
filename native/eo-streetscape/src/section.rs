//! S2 Parametric Cross-Sections & Ruled Tapers.
//!
//! Builds an ordered strip stack from centerline outward (Left and Right) strictly
//! from Survey > OSM tags > `Rulebook` — ZERO street-dimension literals in Rust!
//! Mirrors lane order, travel directions, turn pockets, shoulders, and parking
//! polarity automatically via `rulebook.driving_side()` (`DrivingSide::Right` vs `Left`).

use crate::ingest::{
    LaneRoleHint, ParkingSideHint, PlacementHint, RailwayKind, SourceOneway, TaperHintKind,
};
use crate::network::{CleanedNetwork, Corridor, JunctionKind, LevelKind};
use anyhow::Result;
use eo_data::standards::{DrivingSide, Rulebook};
use eo_data::street_contract::{BikeSeparationKind, BikeStripOrderPolicy, RoundaboutKind};
use serde::{Deserialize, Serialize};

/// Canonical strip kind (matches `StreetContract` & `eo-render` layout semantics).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StripKind {
    Median,
    Travel,
    TurnOnly,
    BusOnly,
    BikeOnly,
    BikeBuffer,
    Parking,
    EmergencyShoulder,
    Gutter,
    Kerb,
    EdgeZone,
    FurnishingPlanting,
    SidewalkThroughway,
    Frontage,
    Verge,
    Ditch,
    Barrier,
    SharedStreet,
    /// Explicit narrow single-lane bidirectional yield street/alley (`>= 2.03 m` sedan envelope).
    SharedYield,
    Alley,
    Ramp,
    BridgeDeck,
    TunnelBore,
    Stairway,
    /// Center two-way left-turn lane (`lanes:both_ways >= 1`).
    TwoWayLeftTurn,
    /// Freeway/arterial parallel acceleration merge lane.
    AccelerationLane,
    /// Dedicated or street-running tram/light-rail trackway.
    Tramway,
    /// Raised transit / floating bus boarding island platform.
    TransitPlatform,
    /// Raised CROW Turbo-roundabout spiral lane divider.
    SpiralDivider,
    /// Approach-zone pedestrian curb-extension bulb-out.
    BulbOut,
    /// Raised mid-block or crossing pedestrian refuge island.
    RefugeIsland,
}

impl StripKind {
    pub fn is_carriageway(self) -> bool {
        matches!(
            self,
            StripKind::Median
                | StripKind::Travel
                | StripKind::TurnOnly
                | StripKind::BusOnly
                | StripKind::BikeOnly
                | StripKind::BikeBuffer
                | StripKind::Parking
                | StripKind::EmergencyShoulder
                | StripKind::Gutter
                | StripKind::SharedStreet
                | StripKind::SharedYield
                | StripKind::Alley
                | StripKind::Ramp
                | StripKind::BridgeDeck
                | StripKind::TunnelBore
                | StripKind::TwoWayLeftTurn
                | StripKind::AccelerationLane
                | StripKind::Tramway
                | StripKind::TransitPlatform
                | StripKind::SpiralDivider
                | StripKind::RefugeIsland
        )
    }

    pub fn is_drivable_motor_lane(self) -> bool {
        matches!(
            self,
            StripKind::Travel
                | StripKind::TurnOnly
                | StripKind::BusOnly
                | StripKind::SharedStreet
                | StripKind::SharedYield
                | StripKind::Alley
                | StripKind::Ramp
                | StripKind::BridgeDeck
                | StripKind::TunnelBore
                | StripKind::TwoWayLeftTurn
                | StripKind::AccelerationLane
        )
    }

    pub fn is_sidewalk_zone(self) -> bool {
        matches!(
            self,
            StripKind::EdgeZone
                | StripKind::FurnishingPlanting
                | StripKind::SidewalkThroughway
                | StripKind::Frontage
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LaneRole {
    ThroughOnly,
    LeftTurnOnly,
    RightTurnOnly,
    ThroughLeft,
    ThroughRight,
    AllMovements,
    BusOnly,
    BikeOnly,
    EmergencyShoulder,
    TwoWayLeftTurn,
    AccelerationMerge,
    TramOnly,
}

/// One ordered strip inside a corridor cross-section.
/// Lateral coordinates `u_lo..u_hi` are signed along `right_normal` (`-` left, `+` right).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StripSpec {
    pub ordinal: u16,
    pub kind: StripKind,
    pub role: Option<LaneRole>,
    /// Travel direction: +1 along corridor point order, -1 against, 0 non-directional/both.
    pub direction: i8,
    pub u_lo: f64,
    pub u_hi: f64,
    pub parking_hint: ParkingSideHint,
    /// True when an angled parking strip uses reverse / back-in stalls.
    #[serde(default)]
    pub parking_back_in: bool,
}

impl StripSpec {
    /// The same strip keeps its seed when the surface is split at a tile boundary.
    pub fn wear_seed(&self, corridor_id: u64) -> u32 {
        corridor_id as u32 ^ (self.ordinal as u32).wrapping_mul(0x9e3779b9)
    }

    pub fn width(&self) -> f64 {
        (self.u_hi - self.u_lo).abs()
    }
    pub fn center_u(&self) -> f64 {
        0.5 * (self.u_lo + self.u_hi)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TaperKind {
    Split1To2,
    Drop2To1,
    TurnPocket,
    WidthChange,
    ParallelAccelLane,
    DecelLane,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MergePriority {
    ZipperAlternate,
    LeftYields,
    RightYields,
}

/// Ruled longitudinal width taper along a corridor (`s_start..s_end`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaperSpan {
    pub kind: TaperKind,
    pub s_start: f64,
    pub s_end: f64,
    /// Signed half-width delta on the left side (`-u`) at full taper (`factor == 1.0`).
    pub delta_left_m: f64,
    /// Signed half-width delta on the right side (`+u`) at full taper (`factor == 1.0`).
    pub delta_right_m: f64,
    /// True if factor rises (`0 -> 1`) as `s` increases; false if factor falls (`1 -> 0`).
    pub expanding: bool,
    pub pocket_role: Option<LaneRole>,
    pub merge_priority: MergePriority,
    /// True when this taper models a curb-extension bulb-out (preserved across `solve_joint_tapers`).
    #[serde(default)]
    pub is_bulbout: bool,
}

impl TaperSpan {
    /// Smooth cosine-eased factor in `[0, 1]` at station `s`.
    pub fn factor_at(&self, s: f64) -> f64 {
        let span = (self.s_end - self.s_start).max(1e-6);
        let t = ((s - self.s_start) / span).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        if self.expanding { smooth } else { 1.0 - smooth }
    }
}

/// Ruled longitudinal sidewalk/verge width taper along a corridor (`s_start..s_end`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WalkTaperSpan {
    pub s_start: f64,
    pub s_end: f64,
    /// Signed sidewalk width change on the left side (`-u`) at full taper (`factor == 1.0`).
    pub delta_walk_left_m: f64,
    /// Signed sidewalk width change on the right side (`+u`) at full taper (`factor == 1.0`).
    pub delta_walk_right_m: f64,
    /// Signed rural verge+ditch width change on the left side (`-u`) at full taper.
    pub delta_verge_left_m: f64,
    /// Signed rural verge+ditch width change on the right side (`+u`) at full taper.
    pub delta_verge_right_m: f64,
    /// True if factor rises (`0 -> 1`) as `s` increases (end taper); false if `1 -> 0` (start taper).
    pub expanding: bool,
    /// True when this taper models a curb-extension bulb-out (preserved across `solve_joint_tapers`).
    #[serde(default)]
    pub is_bulbout: bool,
}

impl WalkTaperSpan {
    /// Smooth Hermite factor in `[0, 1]` at station `s`.
    pub fn factor_at(&self, s: f64) -> f64 {
        let span = (self.s_end - self.s_start).max(1e-6);
        let t = ((s - self.s_start) / span).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        if self.expanding { smooth } else { 1.0 - smooth }
    }
}

/// Full S2 parametric cross-section of one corridor.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorridorSection {
    pub corridor_idx: usize,
    pub corridor_id: u64,
    pub driving_side: DrivingSide,
    pub strips: Vec<StripSpec>,
    /// Carriageway outer edges (`[-half_left, +half_right]`) including gutter, excluding kerb.
    pub carriage_left_m: f64,
    pub carriage_right_m: f64,
    /// Kerb top outer width on each side (`0.0` for kerb-free / rural roads).
    pub kerb_width_left_m: f64,
    pub kerb_width_right_m: f64,
    /// Total sidewalk width (edge + furnishing + throughway + frontage) outside kerb.
    pub walk_left_m: f64,
    pub walk_right_m: f64,
    /// Outer verge + ditch reach for kerb-free rural roads.
    pub verge_left_m: f64,
    pub verge_right_m: f64,
    pub has_kerb: bool,
    pub speed_limit_mps: f64,
    pub tapers: Vec<TaperSpan>,
    /// Ruled longitudinal sidewalk/verge width tapers anchored to post-trim mouths.
    #[serde(default)]
    pub walk_tapers: Vec<WalkTaperSpan>,
}

impl CorridorSection {
    pub fn carriageway_half_left_at(&self, s: f64) -> f64 {
        let mut h = self.carriage_left_m;
        for t in &self.tapers {
            h += t.delta_left_m * t.factor_at(s);
        }
        h.max(0.25)
    }

    pub fn carriageway_half_right_at(&self, s: f64) -> f64 {
        let mut h = self.carriage_right_m;
        for t in &self.tapers {
            h += t.delta_right_m * t.factor_at(s);
        }
        h.max(0.25)
    }

    pub fn walk_left_at(&self, s: f64) -> f64 {
        let mut w = self.walk_left_m;
        for wt in &self.walk_tapers {
            w += wt.delta_walk_left_m * wt.factor_at(s);
        }
        w.max(0.0)
    }

    pub fn walk_right_at(&self, s: f64) -> f64 {
        let mut w = self.walk_right_m;
        for wt in &self.walk_tapers {
            w += wt.delta_walk_right_m * wt.factor_at(s);
        }
        w.max(0.0)
    }

    pub fn verge_left_at(&self, s: f64) -> f64 {
        let mut v = self.verge_left_m;
        for wt in &self.walk_tapers {
            v += wt.delta_verge_left_m * wt.factor_at(s);
        }
        v.max(0.0)
    }

    pub fn verge_right_at(&self, s: f64) -> f64 {
        let mut v = self.verge_right_m;
        for wt in &self.walk_tapers {
            v += wt.delta_verge_right_m * wt.factor_at(s);
        }
        v.max(0.0)
    }

    pub fn total_half_left_at(&self, s: f64) -> f64 {
        self.carriageway_half_left_at(s)
            + self.kerb_width_left_m
            + self.walk_left_at(s)
            + self.verge_left_at(s)
    }

    pub fn total_half_right_at(&self, s: f64) -> f64 {
        self.carriageway_half_right_at(s)
            + self.kerb_width_right_m
            + self.walk_right_at(s)
            + self.verge_right_at(s)
    }

    /// Maximum carriageway half-width (used by S3 junction setback calculations).
    pub fn max_carriage_half(&self) -> f64 {
        let dl: f64 = self.tapers.iter().map(|t| t.delta_left_m.max(0.0)).sum();
        let dr: f64 = self.tapers.iter().map(|t| t.delta_right_m.max(0.0)).sum();
        (self.carriage_left_m + dl).max(self.carriage_right_m + dr)
    }

    /// Re-pack surviving strips cleanly edge-to-edge without gaps and refresh
    /// `carriage_left_m`, `carriage_right_m`, `verge_*`, and `walk_*` extents.
    pub fn repack_strips(&mut self) {
        let mut carr_left: Vec<StripSpec> = Vec::new();
        let mut carr_center: Vec<StripSpec> = Vec::new();
        let mut carr_right: Vec<StripSpec> = Vec::new();
        let mut outer_left: Vec<StripSpec> = Vec::new();
        let mut outer_right: Vec<StripSpec> = Vec::new();
        let mut bulbouts: Vec<StripSpec> = Vec::new();

        for s in self.strips.drain(..) {
            if s.kind == StripKind::BulbOut {
                bulbouts.push(s);
            } else if s.kind.is_carriageway() {
                if s.u_lo < -1e-6 && s.u_hi > 1e-6 {
                    carr_center.push(s);
                } else if s.center_u() < 0.0 {
                    carr_left.push(s);
                } else {
                    carr_right.push(s);
                }
            } else if s.center_u() < 0.0 {
                outer_left.push(s);
            } else {
                outer_right.push(s);
            }
        }

        // Sort inner-to-outer on each side.
        carr_left.sort_by(|a, b| b.u_hi.total_cmp(&a.u_hi));
        carr_right.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo));
        outer_left.sort_by(|a, b| b.u_hi.total_cmp(&a.u_hi));
        outer_right.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo));

        let mut packed = Vec::new();
        // Pack ALL carriageway strips cleanly edge-to-edge centered symmetrically on u = 0
        // (matching surveyed curb-to-curb road centerlines so curbs sit at ±0.5 * total_w
        // while preserving exact strip ordering and opposing-lane divider offset!).
        let mut all_c: Vec<StripSpec> = carr_left
            .into_iter()
            .rev()
            .chain(carr_center)
            .chain(carr_right)
            .collect();
        let total_w: f64 = all_c.iter().map(|s| s.width()).sum();
        let mut u = -0.5 * total_w;
        for s in &mut all_c {
            let w = s.width();
            s.u_lo = u;
            s.u_hi = u + w;
            u += w;
        }
        packed.extend(all_c);
        let cur_l = -0.5 * total_w;
        let cur_r = 0.5 * total_w;

        self.carriage_left_m = (-cur_l).max(0.0);
        self.carriage_right_m = cur_r.max(0.0);

        let mut ol = cur_l;
        let mut kerb_l = 0.0;
        let mut walk_l = 0.0;
        let mut verge_l = 0.0;
        for mut s in outer_left {
            let w = s.width();
            s.u_hi = ol;
            s.u_lo = ol - w;
            ol -= w;
            match s.kind {
                StripKind::Kerb | StripKind::Barrier => kerb_l += w,
                k if k.is_sidewalk_zone() => walk_l += w,
                StripKind::Verge | StripKind::Ditch => verge_l += w,
                _ => {}
            }
            packed.push(s);
        }
        let mut or = cur_r;
        let mut kerb_r = 0.0;
        let mut walk_r = 0.0;
        let mut verge_r = 0.0;
        for mut s in outer_right {
            let w = s.width();
            s.u_lo = or;
            s.u_hi = or + w;
            or += w;
            match s.kind {
                StripKind::Kerb | StripKind::Barrier => kerb_r += w,
                k if k.is_sidewalk_zone() => walk_r += w,
                StripKind::Verge | StripKind::Ditch => verge_r += w,
                _ => {}
            }
            packed.push(s);
        }
        self.kerb_width_left_m = kerb_l;
        self.kerb_width_right_m = kerb_r;
        self.walk_left_m = walk_l;
        self.walk_right_m = walk_r;
        self.verge_left_m = verge_l;
        self.verge_right_m = verge_r;

        // Re-attach approach-zone bulb-out annotations flush inside the outer kerb edge without
        // shifting mid-block carriageway or sidewalk widths.
        for mut b in bulbouts {
            let w = b.width();
            if b.center_u() < 0.0 {
                b.u_lo = cur_l;
                b.u_hi = cur_l + w;
            } else {
                b.u_lo = cur_r - w;
                b.u_hi = cur_r;
            }
            packed.push(b);
        }

        packed.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo));
        for (idx, s) in packed.iter_mut().enumerate() {
            s.ordinal = idx as u16;
        }
        self.strips = packed;
    }

    /// Shift lateral strip coordinates to honor an explicit OSM `placement=` hint
    /// (`LeftOf(n)`, `RightOf(n)`, `MiddleOf(n)`), leaving `Center` / `Transition` untouched.
    pub fn apply_placement_hint(&mut self, placement: PlacementHint) {
        let lane_bounds: Vec<(f64, f64)> = self
            .strips
            .iter()
            .filter(|s| s.kind.is_drivable_motor_lane() || s.kind == StripKind::Tramway)
            .map(|s| (s.u_lo, s.u_hi))
            .collect();
        if lane_bounds.is_empty() {
            return;
        }
        let target_u = match placement {
            PlacementHint::Center | PlacementHint::Transition => return,
            PlacementHint::LeftOf(n) => {
                let idx = (n as usize).saturating_sub(1).min(lane_bounds.len() - 1);
                lane_bounds[idx].0
            }
            PlacementHint::RightOf(n) => {
                let idx = (n as usize).saturating_sub(1).min(lane_bounds.len() - 1);
                lane_bounds[idx].1
            }
            PlacementHint::MiddleOf(n) => {
                let idx = (n as usize).saturating_sub(1).min(lane_bounds.len() - 1);
                0.5 * (lane_bounds[idx].0 + lane_bounds[idx].1)
            }
        };
        if target_u.abs() <= 1e-4 {
            return;
        }
        for s in &mut self.strips {
            s.u_lo -= target_u;
            s.u_hi -= target_u;
        }
        let mut min_c = 0.0f64;
        let mut max_c = 0.0f64;
        for s in &self.strips {
            if s.kind.is_carriageway() {
                min_c = min_c.min(s.u_lo);
                max_c = max_c.max(s.u_hi);
            }
        }
        self.carriage_left_m = (-min_c).max(0.25);
        self.carriage_right_m = max_c.max(0.25);
    }

    /// Rulebook-driven Shedding Ladder: fit this corridor's carriageway inside optional
    /// `(max_left_m, max_right_m)` budgets by dropping whole secondary strips in strict
    /// priority order — NEVER squashing any motor lane below vehicle minimum!
    ///
    /// Shedding order:
    /// 1. Verge / Ditch
    /// 2. Parking
    /// 3. BikeBuffer
    /// 4. Median
    /// 5. EmergencyShoulder
    /// 6. TurnOnly / tapers on constrained side
    /// 7. BikeOnly
    /// 8. Excess Travel/BusOnly/Ramp/Deck/Bore lanes (one whole lane at a time, keeping >= 1)
    /// 9. Gutter (only when down to 1 lane and still tight)
    /// 10. Explicit `StripKind::SharedYield` (`>= SEDAN_MIN_LANE_M = 2.03 m`, never narrower!)
    ///
    /// Returns `Ok(true)` if any strip/taper was shed.
    pub fn apply_shedding_ladder(
        &mut self,
        max_left_m: Option<f64>,
        max_right_m: Option<f64>,
        rb: &Rulebook,
    ) -> Result<bool> {
        let bus_min = rb.vehicle_width_max()?.max(crate::validate::BUS_MIN_LANE_M);
        let sedan_min = crate::validate::SEDAN_MIN_LANE_M;

        let exceeds = |sec: &Self| -> (bool, bool) {
            let dl: f64 = sec.tapers.iter().map(|t| t.delta_left_m.max(0.0)).sum();
            let dr: f64 = sec.tapers.iter().map(|t| t.delta_right_m.max(0.0)).sum();
            let over_l = max_left_m.is_some_and(|m| sec.carriage_left_m + dl > m + 0.02);
            let over_r = max_right_m.is_some_and(|m| sec.carriage_right_m + dr > m + 0.02);
            (over_l, over_r)
        };

        let mut changed = false;
        let (mut over_l, mut over_r) = exceeds(self);
        if !over_l && !over_r {
            return Ok(false);
        }

        // Drop tapers expanding into the constrained side(s) first.
        if !self.tapers.is_empty() {
            let before = self.tapers.len();
            self.tapers.retain(|t| {
                !(over_l && t.delta_left_m > 1e-4) && !(over_r && t.delta_right_m > 1e-4)
            });
            if self.tapers.len() != before {
                changed = true;
            }
        }

        // Priority shedding stages (whole strip removal only).
        // Before dropping a surveyed `BikeOnly` facility, first narrow drivable motor lanes
        // down to the rulebook urban minimum (`>= 3.05 m > bus_min`) or shed an excess motor
        // lane when `>= 3` lanes exist so Embarcadero / Polk St protected bikeways survive intact!
        let pre_bike_stages: &[&[StripKind]] = &[
            &[StripKind::Verge, StripKind::Ditch],
            &[StripKind::Parking],
            &[StripKind::BikeBuffer],
            &[StripKind::Median, StripKind::RefugeIsland, StripKind::TransitPlatform, StripKind::SpiralDivider],
            &[StripKind::EmergencyShoulder],
            &[StripKind::TurnOnly],
        ];
        let urban_min_lane = rb.lane_width_urban()?.max(bus_min);
        let min_curbed_median_w = rb.curb_height()? * 4.0;

        for stage in pre_bike_stages {
            (over_l, over_r) = exceeds(self);
            if !over_l && !over_r {
                return Ok(changed);
            }
            // For `Median`/`RefugeIsland`, preserve a raised concrete center median curb whenever
            // narrowing arterial lanes to `urban_min_lane` (>= `bus_min`) and/or trimming the
            // median width down to `min_curbed_median_w` (~0.61 m = 2 ft Caltrans minimum curb
            // median) fits the budget — never collapsing a divided arterial into an undivided slab!
            if stage.contains(&StripKind::Median)
                && self
                    .strips
                    .iter()
                    .any(|s| matches!(s.kind, StripKind::Median | StripKind::RefugeIsland))
            {
                let mut trimmed_lanes = false;
                for s in &mut self.strips {
                    if s.kind.is_drivable_motor_lane() && s.width() > urban_min_lane + 0.05 {
                        let mid = s.center_u();
                        s.u_lo = mid - 0.5 * urban_min_lane;
                        s.u_hi = mid + 0.5 * urban_min_lane;
                        trimmed_lanes = true;
                    }
                }
                if trimmed_lanes {
                    self.repack_strips();
                    changed = true;
                }
                (over_l, over_r) = exceeds(self);
                if !over_l && !over_r {
                    return Ok(changed);
                }
                let dl: f64 = self.tapers.iter().map(|t| t.delta_left_m.max(0.0)).sum();
                let dr: f64 = self.tapers.iter().map(|t| t.delta_right_m.max(0.0)).sum();
                let ex_l = max_left_m.map_or(0.0, |m| (self.carriage_left_m + dl - m).max(0.0));
                let ex_r = max_right_m.map_or(0.0, |m| (self.carriage_right_m + dr - m).max(0.0));
                let need_total = 2.0 * ex_l.max(ex_r);
                if need_total > 0.02 {
                    let mut trimmed_med = false;
                    for s in &mut self.strips {
                        if matches!(s.kind, StripKind::Median | StripKind::RefugeIsland) {
                            let w = s.width();
                            let avail_trim = (w - min_curbed_median_w).max(0.0);
                            if avail_trim > 0.02 {
                                let cut = need_total.min(avail_trim);
                                let new_w = w - cut;
                                let mid = s.center_u();
                                s.u_lo = mid - 0.5 * new_w;
                                s.u_hi = mid + 0.5 * new_w;
                                trimmed_med = true;
                            }
                        }
                    }
                    if trimmed_med {
                        self.repack_strips();
                        changed = true;
                    }
                    (over_l, over_r) = exceeds(self);
                    if !over_l && !over_r {
                        return Ok(changed);
                    }
                }
                // Before deleting a physical center median on a divided multi-lane arterial
                // (e.g. Cesar Chavez under US-101), shed excess motor lanes one at a time while
                // preserving at least 1 drivable lane on EACH side of the median!
                loop {
                    (over_l, over_r) = exceeds(self);
                    if !over_l && !over_r {
                        return Ok(changed);
                    }
                    let Some(med_idx) = self
                        .strips
                        .iter()
                        .position(|s| matches!(s.kind, StripKind::Median | StripKind::RefugeIsland))
                    else {
                        break;
                    };
                    let left_lanes: Vec<usize> = self
                        .strips
                        .iter()
                        .enumerate()
                        .filter(|&(i, s)| i < med_idx && s.kind.is_drivable_motor_lane())
                        .map(|(i, _)| i)
                        .collect();
                    let right_lanes: Vec<usize> = self
                        .strips
                        .iter()
                        .enumerate()
                        .filter(|&(i, s)| i > med_idx && s.kind.is_drivable_motor_lane())
                        .map(|(i, _)| i)
                        .collect();
                    let drop_idx = if left_lanes.len() > right_lanes.len() && left_lanes.len() >= 2 {
                        Some(left_lanes[0])
                    } else if right_lanes.len() > left_lanes.len() && right_lanes.len() >= 2 {
                        right_lanes.last().copied()
                    } else if over_r && right_lanes.len() >= 2 {
                        right_lanes.last().copied()
                    } else if left_lanes.len() >= 2 {
                        Some(left_lanes[0])
                    } else if right_lanes.len() >= 2 {
                        right_lanes.last().copied()
                    } else {
                        None
                    };
                    let Some(di) = drop_idx else {
                        break;
                    };
                    self.strips.remove(di);
                    self.repack_strips();
                    changed = true;
                }
                (over_l, over_r) = exceeds(self);
                if !over_l && !over_r {
                    return Ok(changed);
                }
            }
            // For `EmergencyShoulder`, smoothly trim the shoulder width to fit the available
            // budget (down to >= 0.20 m paved asphalt) instead of dropping the entire 3.05 m
            // shoulder all at once — prevents parallel freeway/toll-plaza approaches from
            // opening 1 m grass wedges between adjacent asphalt lanes!
            if *stage == [StripKind::EmergencyShoulder] {
                let dl: f64 = self.tapers.iter().map(|t| t.delta_left_m.max(0.0)).sum();
                let dr: f64 = self.tapers.iter().map(|t| t.delta_right_m.max(0.0)).sum();
                let ex_l = max_left_m.map_or(0.0, |m| (self.carriage_left_m + dl - m).max(0.0));
                let ex_r = max_right_m.map_or(0.0, |m| (self.carriage_right_m + dr - m).max(0.0));
                let need_total = 2.0 * ex_l.max(ex_r);
                if need_total > 0.02 {
                    let mut rem = need_total;
                    // Prefer trimming constrained side's shoulder first, then the opposite side.
                    for pass in 0..2 {
                        if rem <= 0.02 {
                            break;
                        }
                        let mut drop_idxs = Vec::new();
                        for (i, s) in self.strips.iter_mut().enumerate() {
                            if rem <= 0.02 || s.kind != StripKind::EmergencyShoulder {
                                continue;
                            }
                            let on_l = s.center_u() <= 0.0;
                            let on_r = s.center_u() >= 0.0;
                            if pass == 0 && !((over_l && on_l) || (over_r && on_r)) {
                                continue;
                            }
                            let w = s.width();
                            if w - rem >= 0.20 {
                                if on_l {
                                    s.u_lo += rem;
                                } else {
                                    s.u_hi -= rem;
                                }
                                rem = 0.0;
                                changed = true;
                            } else {
                                drop_idxs.push(i);
                                rem = (rem - w).max(0.0);
                                changed = true;
                            }
                        }
                        for i in drop_idxs.into_iter().rev() {
                            self.strips.remove(i);
                        }
                        if changed {
                            self.repack_strips();
                        }
                    }
                }
                continue;
            }
            // Prefer removing from the constrained side(s) first; fall back to either side
            // since symmetric repacking shrinks both sides for single-sided/median removals.
            let mut removed = false;
            for pass in 0..2 {
                let idx = self.strips.iter().enumerate().find_map(|(i, s)| {
                    if !stage.contains(&s.kind) {
                        return None;
                    }
                    let on_l = s.center_u() <= 0.0;
                    let on_r = s.center_u() >= 0.0;
                    if pass == 0 && !((over_l && on_l) || (over_r && on_r)) {
                        return None;
                    }
                    Some(i)
                });
                if let Some(i) = idx {
                    self.strips.remove(i);
                    self.repack_strips();
                    changed = true;
                    removed = true;
                    break;
                }
            }
            if removed {
                // Re-check this stage in case both sides carry e.g. Parking.
                (over_l, over_r) = exceeds(self);
                if over_l || over_r {
                    let idx2 = self.strips.iter().position(|s| stage.contains(&s.kind));
                    if let Some(i) = idx2 {
                        self.strips.remove(i);
                        self.repack_strips();
                        changed = true;
                    }
                }
            }
        }

        // Preserve surveyed bikeways: if narrowing motor lanes to `urban_min_lane` (still >= bus_min)
        // or shedding an excess motor lane (when >= 3 motor lanes exist) fits the budget, do that
        // before ever dropping `BikeOnly`!
        (over_l, over_r) = exceeds(self);
        if (over_l || over_r) && self.strips.iter().any(|s| s.kind == StripKind::BikeOnly) {
            let mut trimmed_any = false;
            for s in &mut self.strips {
                if s.kind.is_drivable_motor_lane() && s.width() > urban_min_lane + 0.05 {
                    let mid = s.center_u();
                    s.u_lo = mid - 0.5 * urban_min_lane;
                    s.u_hi = mid + 0.5 * urban_min_lane;
                    trimmed_any = true;
                }
            }
            if trimmed_any {
                self.repack_strips();
                changed = true;
            }
            loop {
                (over_l, over_r) = exceeds(self);
                if !over_l && !over_r {
                    return Ok(changed);
                }
                let motor_indices: Vec<usize> = self
                    .strips
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.kind.is_drivable_motor_lane())
                    .map(|(i, _)| i)
                    .collect();
                if motor_indices.len() <= 2 {
                    break;
                }
                let drop_idx = if over_r {
                    *motor_indices.last().unwrap()
                } else {
                    motor_indices[0]
                };
                self.strips.remove(drop_idx);
                self.repack_strips();
                changed = true;
            }
        }

        // Stage 7: Shed `BikeOnly` only if still over budget after conserving motor lanes.
        loop {
            (over_l, over_r) = exceeds(self);
            if !over_l && !over_r {
                return Ok(changed);
            }
            let Some(i) = self.strips.iter().position(|s| s.kind == StripKind::BikeOnly) else {
                break;
            };
            self.strips.remove(i);
            self.repack_strips();
            changed = true;
        }

        // Stage 7b: Before dropping an entire travel lane (e.g. turning a 2+2 arterial into an
        // asymmetric 3-lane road), narrow wide arterial/highway motor lanes down to `urban_min_lane`
        // (`>= bus_min`) so curb-to-curb budgets preserve balanced lane counts cleanly!
        (over_l, over_r) = exceeds(self);
        if over_l || over_r {
            let mut trimmed_any = false;
            for s in &mut self.strips {
                if s.kind.is_drivable_motor_lane() && s.width() > urban_min_lane + 0.05 {
                    let mid = s.center_u();
                    s.u_lo = mid - 0.5 * urban_min_lane;
                    s.u_hi = mid + 0.5 * urban_min_lane;
                    trimmed_any = true;
                }
            }
            if trimmed_any {
                self.repack_strips();
                changed = true;
            }
        }

        // Stage 8: Shed excess motor lanes ONE WHOLE LANE at a time (keep at least 1!).
        loop {
            (over_l, over_r) = exceeds(self);
            if !over_l && !over_r {
                return Ok(changed);
            }
            let motor_indices: Vec<usize> = self
                .strips
                .iter()
                .enumerate()
                .filter(|(_, s)| s.kind.is_drivable_motor_lane())
                .map(|(i, _)| i)
                .collect();
            if motor_indices.len() <= 1 {
                break;
            }
            // Remove outermost motor lane on the constrained side.
            let drop_idx = if over_r {
                *motor_indices.last().unwrap()
            } else {
                motor_indices[0]
            };
            self.strips.remove(drop_idx);
            self.repack_strips();
            changed = true;
        }

        // Stage 9: If 1 motor lane + gutters still exceed budget, shed gutters cleanly.
        (over_l, over_r) = exceeds(self);
        if over_l || over_r {
            let before = self.strips.len();
            self.strips.retain(|s| s.kind != StripKind::Gutter);
            if self.strips.len() != before {
                self.repack_strips();
                changed = true;
            }
        }

        // Stage 10: If a single motor lane still exceeds budget, trim it strictly to fit the
        // remaining budget (`>= SEDAN_MIN_LANE_M = 2.03 m`, never narrower!). Keep `Travel`
        // whenever `target_w >= bus_min`; only downgrade to explicit `SharedYield` when
        // `target_w < bus_min` (never crushing a 6 m budget down to 2.59 m!).
        (over_l, over_r) = exceeds(self);
        if over_l || over_r {
            let max_total = match (max_left_m, max_right_m) {
                (Some(l), Some(r)) => l + r,
                (Some(l), None) => l * 2.0,
                (None, Some(r)) => r * 2.0,
                (None, None) => bus_min,
            };
            let target_w = max_total.max(sedan_min);
            if let Some(m) = self.strips.iter_mut().find(|s| s.kind.is_drivable_motor_lane()) {
                let cur_w = m.width();
                if target_w < cur_w - 0.05 {
                    if target_w < bus_min {
                        m.kind = StripKind::SharedYield;
                        m.role = Some(LaneRole::AllMovements);
                        m.direction = 0;
                    }
                    m.u_lo = -0.5 * target_w;
                    m.u_hi = 0.5 * target_w;
                    self.repack_strips();
                    changed = true;
                }
            }
        }

        Ok(changed)
    }

    /// Expand ONLY the facing side (`right = true` -> `+u`, `right = false` -> `-u`) of a
    /// motorway's `EmergencyShoulder` by `extra_m` (capped at `max_shoulder_m` total paved
    /// shoulder on that side) WITHOUT shifting any `Travel` lane `[u_lo, u_hi]` or the
    /// opposite outer kerb edge. Used to weld narrow grass gaps between parallel same-direction
    /// toll-plaza / freeway lanes cleanly asphalt-to-asphalt.
    pub fn expand_motorway_shoulder_side(
        &mut self,
        right: bool,
        extra_m: f64,
        max_shoulder_m: f64,
    ) -> bool {
        if extra_m <= 0.02 || max_shoulder_m <= 0.0 {
            return false;
        }
        let mut sh_idx: Option<usize> = None;
        for (i, s) in self.strips.iter().enumerate() {
            if s.kind == StripKind::EmergencyShoulder {
                if right && s.center_u() >= 0.0 {
                    sh_idx = Some(i);
                } else if !right && s.center_u() <= 0.0 {
                    sh_idx = Some(i);
                }
            }
        }
        let cur_sh = sh_idx.map_or(0.0, |i| self.strips[i].width());
        let add = extra_m.min((max_shoulder_m - cur_sh).max(0.0));
        if add <= 0.02 {
            return false;
        }
        if right {
            if let Some(i) = sh_idx {
                self.strips[i].u_hi += add;
            } else {
                let u0 = self.carriage_right_m;
                let ord = self.strips.len() as u16;
                let dir = self.strips.iter().find(|s| s.direction != 0).map_or(1, |s| s.direction);
                self.strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::EmergencyShoulder,
                    role: Some(LaneRole::EmergencyShoulder),
                    direction: dir,
                    u_lo: u0,
                    u_hi: u0 + add,
                    parking_hint: ParkingSideHint::None,
                    parking_back_in: false,
                });
            }
            for s in &mut self.strips {
                if s.kind == StripKind::Barrier && s.center_u() >= 0.0 {
                    s.u_lo += add;
                    s.u_hi += add;
                }
            }
            self.carriage_right_m += add;
        } else {
            if let Some(i) = sh_idx {
                self.strips[i].u_lo -= add;
            } else {
                let u0 = -self.carriage_left_m;
                let ord = self.strips.len() as u16;
                let dir = self.strips.iter().find(|s| s.direction != 0).map_or(1, |s| s.direction);
                self.strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::EmergencyShoulder,
                    role: Some(LaneRole::EmergencyShoulder),
                    direction: dir,
                    u_lo: u0 - add,
                    u_hi: u0,
                    parking_hint: ParkingSideHint::None,
                    parking_back_in: false,
                });
            }
            for s in &mut self.strips {
                if s.kind == StripKind::Barrier && s.center_u() <= 0.0 {
                    s.u_lo -= add;
                    s.u_hi -= add;
                }
            }
            self.carriage_left_m += add;
        }
        self.strips
            .sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo).then(a.ordinal.cmp(&b.ordinal)));
        true
    }
}

fn lane_width_for_class(highway: &str, rb: &Rulebook) -> Result<f64> {
    match highway {
        "motorway" | "trunk" => rb.lane_width_highway(),
        "motorway_link" | "trunk_link" => rb.ramp_lane_width(),
        "primary" | "primary_link" | "secondary" | "secondary_link" => rb.lane_width_arterial(),
        _ => rb.lane_width_urban(),
    }
}

fn speed_for_corridor(c: &Corridor, rb: &Rulebook) -> Result<f64> {
    if let Some(v) = c.maxspeed_mps {
        if v.is_finite() && v > 1.0 {
            return Ok(v);
        }
    }
    match c.highway.as_str() {
        "motorway" | "trunk" => rb.speed_highway_mps(),
        _ => rb.speed_urban_mps(),
    }
}

fn is_barrier_freeway(c: &Corridor) -> bool {
    if !c.is_motorway_or_ramp() {
        return false;
    }
    // Urban surface `trunk` boulevards with surveyed pedestrian sidewalks (e.g. 19th Ave,
    // Van Ness Ave, Lombard St, Park Presidio Blvd) have real curbs and sidewalks rather
    // than concrete freeway barriers!
    let has_surveyed_walk = c.highway == "trunk"
        && c.level_id == 0
        && c.level_kind == LevelKind::Ground
        && (c.sidewalk_left_m.is_some_and(|v| v > 0.1) || c.sidewalk_right_m.is_some_and(|v| v > 0.1));
    !has_surveyed_walk
}

fn sidewalk_width_for_class(c: &Corridor, rb: &Rulebook) -> Result<f64> {
    if c.kerb_free || c.rural_verge_ditch || is_barrier_freeway(c) {
        return Ok(0.0);
    }
    match c.highway.as_str() {
        "trunk" | "primary" | "secondary" => rb.sidewalk_width_commercial(),
        "tertiary" | "residential" | "unclassified" => rb.sidewalk_width_residential(),
        "service" | "living_street" => rb.sidewalk_width_alley(),
        _ => rb.sidewalk_width_industrial(),
    }
}

fn role_from_hint(h: LaneRoleHint) -> LaneRole {
    match h {
        LaneRoleHint::ThroughOnly => LaneRole::ThroughOnly,
        LaneRoleHint::LeftTurnOnly => LaneRole::LeftTurnOnly,
        LaneRoleHint::RightTurnOnly => LaneRole::RightTurnOnly,
        LaneRoleHint::ThroughLeft => LaneRole::ThroughLeft,
        LaneRoleHint::ThroughRight => LaneRole::ThroughRight,
        LaneRoleHint::AllMovements => LaneRole::AllMovements,
        LaneRoleHint::BusOnly => LaneRole::BusOnly,
        LaneRoleHint::BikeOnly => LaneRole::BikeOnly,
    }
}

fn effective_bike_sep(has_bike: bool, separated_flag: bool, sep: BikeSeparationKind) -> BikeSeparationKind {
    if sep != BikeSeparationKind::None {
        sep
    } else if has_bike && separated_flag {
        BikeSeparationKind::ConcreteCurb
    } else if has_bike {
        BikeSeparationKind::Painted
    } else {
        BikeSeparationKind::None
    }
}

fn bike_goes_curbside(sep: BikeSeparationKind, policy: BikeStripOrderPolicy) -> bool {
    match sep {
        BikeSeparationKind::ParkingProtected | BikeSeparationKind::SidewalkLevel => true,
        BikeSeparationKind::ConcreteCurb | BikeSeparationKind::FlexPosts => {
            policy != BikeStripOrderPolicy::BetweenTravelAndParking
        }
        BikeSeparationKind::PaintedBuffer => policy == BikeStripOrderPolicy::CurbsideSeparated,
        BikeSeparationKind::Painted | BikeSeparationKind::None => false,
    }
}

fn parking_strip_width(hint: ParkingSideHint, lane_parking_w: f64, offstreet_stall: (f64, f64)) -> f64 {
    let (sw, sl) = offstreet_stall;
    match hint {
        ParkingSideHint::Parallel | ParkingSideHint::LoadingZone => lane_parking_w,
        ParkingSideHint::Angled45 => {
            sl * std::f64::consts::FRAC_PI_4.sin() + sw * std::f64::consts::FRAC_PI_4.cos()
        }
        ParkingSideHint::Angled60 => {
            sl * std::f64::consts::FRAC_PI_3.sin() + sw * std::f64::consts::FRAC_PI_3.cos()
        }
        ParkingSideHint::Perpendicular90 => sl,
        ParkingSideHint::None => 0.0,
    }
}

/// Pre-cached `Rulebook` cross-section dimensions used by S1 (`network.rs`) to estimate
/// exact S2 carriageway half-widths in O(1) with zero hardcoded street literals.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WayWidthParams {
    pub driving_side: DrivingSide,
    pub bike_order_policy: BikeStripOrderPolicy,
    pub lane_urban: f64,
    pub lane_arterial: f64,
    pub lane_highway: f64,
    pub ramp_lw: f64,
    pub turn_w: f64,
    pub transit_w: f64,
    pub twltl_w: f64,
    pub lane_parking_w: f64,
    pub offstreet_stall: (f64, f64),
    pub bike_w: f64,
    pub bike_w_adj_park: f64,
    pub bike_sep_w: f64,
    pub bike_buf_w: f64,
    pub gutter_w: f64,
    pub curb_h: f64,
    pub shoulder_r: f64,
    pub ramp_sh_l: f64,
    pub ramp_sh_r: f64,
    pub refuge_min_w: f64,
    pub walk_through_default: f64,
}

impl WayWidthParams {
    pub(crate) fn from_rulebook(rb: &Rulebook) -> Result<Self> {
        let (ramp_sh_l, ramp_sh_r) = rb.ramp_shoulders()?;
        Ok(Self {
            driving_side: rb.driving_side(),
            bike_order_policy: rb.bike_strip_order(),
            lane_urban: rb.lane_width_urban()?,
            lane_arterial: rb.lane_width_arterial()?,
            lane_highway: rb.lane_width_highway()?,
            ramp_lw: rb.ramp_lane_width()?,
            turn_w: rb.turn_lane_width()?,
            transit_w: rb.lane_width_transit()?,
            twltl_w: rb.twltl_width()?,
            lane_parking_w: rb.parking_parallel_width()?,
            offstreet_stall: rb.parking_offstreet_stall()?,
            bike_w: rb.bike_lane_width_min()?,
            bike_w_adj_park: rb.bike_lane_width_adjacent_parking()?,
            bike_sep_w: rb.bike_lane_separated_width()?,
            bike_buf_w: rb.bike_lane_buffer_width()?,
            gutter_w: rb.gutter_width()?,
            curb_h: rb.curb_height()?,
            shoulder_r: rb.shoulder_right_width()?,
            ramp_sh_l,
            ramp_sh_r,
            refuge_min_w: rb.pedestrian_refuge_min_width()?.min_width_m,
            walk_through_default: rb.sidewalk_throughway_default()?,
        })
    }

    #[inline]
    fn lane_width_for_hw(&self, highway: &str) -> f64 {
        match highway {
            "motorway" | "trunk" => self.lane_highway,
            "motorway_link" | "trunk_link" => self.ramp_lw,
            "primary" | "primary_link" | "secondary" | "secondary_link" => self.lane_arterial,
            _ => self.lane_urban,
        }
    }

    /// Estimate exact S2 carriageway half-widths `(half_left_m, half_right_m)` for a raw
    /// `SourceWay` plus optional merged `divided_median_m` (mirroring `build_sections`).
    pub(crate) fn estimate_source_way_half_widths(
        &self,
        w: &crate::ingest::SourceWay,
        divided_median_m: f64,
    ) -> (f64, f64) {
        let is_ped_only = matches!(
            w.highway.as_str(),
            "footway" | "path" | "pedestrian" | "steps"
        );
        if is_ped_only {
            let h = self.walk_through_default * 0.5;
            return (h, h);
        }
        let is_mw_or_ramp = matches!(
            w.highway.as_str(),
            "motorway" | "motorway_link" | "trunk" | "trunk_link"
        );
        let is_ramp = w.highway.ends_with("_link");
        let is_ground = !w.bridge && !w.tunnel && !w.cut_and_cover && !is_ramp;
        let has_surveyed_walk = w.highway == "trunk"
            && w.layer == 0
            && is_ground
            && (w.sidewalk_left_m.is_some_and(|v| v > 0.1)
                || w.sidewalk_right_m.is_some_and(|v| v > 0.1));
        let barrier_fwy = is_mw_or_ramp && !has_surveyed_walk;

        self.estimate_half_widths_inner(
            &w.highway,
            w.oneway,
            w.lanes,
            w.lanes_forward,
            w.lanes_backward,
            w.lanes_both_ways,
            &w.turn_lanes_forward,
            &w.turn_lanes_backward,
            w.width_m,
            divided_median_m.max(w.median_width_m.unwrap_or(0.0)),
            w.kerb_free,
            w.rural_verge_ditch,
            w.shared_plaza,
            w.roundabout,
            w.roundabout_kind,
            w.refuge_island,
            w.railway,
            w.bus_lane,
            w.bus_bay_left,
            w.bus_bay_right,
            w.floating_bus_island_left,
            w.floating_bus_island_right,
            w.bike_left,
            w.bike_right,
            w.bike_separated,
            w.bike_sep_left,
            w.bike_sep_right,
            w.bike_two_way_left,
            w.bike_two_way_right,
            w.parking_left,
            w.parking_right,
            is_ground,
            is_ramp,
            is_mw_or_ramp,
            barrier_fwy,
        )
    }

    /// Estimate exact S2 carriageway half-widths `(half_left_m, half_right_m)` for a finalized
    /// `Corridor` (mirroring `build_sections`, zero hardcoded literals).
    pub(crate) fn estimate_corridor_half_widths(
        &self,
        c: &crate::network::Corridor,
    ) -> (f64, f64) {
        if c.is_pedestrian_only() {
            let h = self.walk_through_default * 0.5;
            return (h, h);
        }
        let is_mw_or_ramp = c.is_motorway_or_ramp();
        let is_ramp = c.level_kind == LevelKind::Ramp || c.highway.ends_with("_link");
        let is_ground = c.level_kind == LevelKind::Ground && !is_ramp;
        let has_surveyed_walk = c.highway == "trunk"
            && c.level_id == 0
            && is_ground
            && (c.sidewalk_left_m.is_some_and(|v| v > 0.1)
                || c.sidewalk_right_m.is_some_and(|v| v > 0.1)
                || c.sidewalk_evidence.left_present
                || c.sidewalk_evidence.right_present);
        let barrier_fwy = is_mw_or_ramp && !has_surveyed_walk;

        self.estimate_half_widths_inner(
            &c.highway,
            c.oneway,
            c.lanes,
            c.lanes_forward,
            c.lanes_backward,
            c.lanes_both_ways,
            &c.turn_lanes_forward,
            &c.turn_lanes_backward,
            c.width_override_m,
            c.divided_median_m,
            c.kerb_free,
            c.rural_verge_ditch,
            c.shared_plaza,
            c.roundabout,
            c.roundabout_kind,
            c.refuge_island,
            c.railway,
            c.bus_lane,
            c.bus_bay_left,
            c.bus_bay_right,
            c.floating_bus_island_left,
            c.floating_bus_island_right,
            c.bike_left,
            c.bike_right,
            c.bike_separated,
            c.bike_sep_left,
            c.bike_sep_right,
            c.bike_two_way_left,
            c.bike_two_way_right,
            c.parking_left,
            c.parking_right,
            is_ground,
            is_ramp,
            is_mw_or_ramp,
            barrier_fwy,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn estimate_half_widths_inner(
        &self,
        highway: &str,
        oneway: SourceOneway,
        lanes: Option<u32>,
        lanes_forward: Option<u32>,
        lanes_backward: Option<u32>,
        lanes_both_ways: Option<u32>,
        turn_lanes_forward: &[LaneRoleHint],
        turn_lanes_backward: &[LaneRoleHint],
        width_override_m: Option<f64>,
        divided_median_m: f64,
        kerb_free: bool,
        rural_verge_ditch: bool,
        shared_plaza: bool,
        roundabout: bool,
        roundabout_kind: RoundaboutKind,
        refuge_island: bool,
        railway: Option<RailwayKind>,
        bus_lane: bool,
        bus_bay_left: bool,
        bus_bay_right: bool,
        floating_bus_island_left: bool,
        floating_bus_island_right: bool,
        bike_left: bool,
        bike_right: bool,
        bike_separated: bool,
        bike_sep_left: BikeSeparationKind,
        bike_sep_right: BikeSeparationKind,
        bike_two_way_left: bool,
        bike_two_way_right: bool,
        parking_left: ParkingSideHint,
        parking_right: ParkingSideHint,
        is_ground: bool,
        is_ramp: bool,
        is_mw_or_ramp: bool,
        barrier_fwy: bool,
    ) -> (f64, f64) {
        let lw = self.lane_width_for_hw(highway);
        let twltl_n = if oneway == SourceOneway::Both {
            lanes_both_ways.unwrap_or(0)
        } else {
            0
        };
        let (fwd_n, bwd_n) = match oneway {
            SourceOneway::Forward => (lanes.or(lanes_forward).unwrap_or(1).max(1), 0),
            SourceOneway::Reverse => (0, lanes.or(lanes_backward).unwrap_or(1).max(1)),
            SourceOneway::Both => {
                let raw_total = lanes.unwrap_or(2 + twltl_n);
                let travel_total = raw_total.saturating_sub(twltl_n).max(2);
                let f = lanes_forward.unwrap_or(travel_total / 2).max(1);
                let b = lanes_backward.unwrap_or(travel_total.saturating_sub(f)).max(1);
                (f, b)
            }
        };
        let (right_n, right_dir, left_n, left_dir) = match self.driving_side {
            DrivingSide::Right => (fwd_n, 1i8, bwd_n, -1i8),
            DrivingSide::Left => (bwd_n, -1i8, fwd_n, 1i8),
        };
        let has_tram = matches!(railway, Some(RailwayKind::Tram | RailwayKind::LightRail));

        let mut total_w = 0.0f64;

        // Center reservation (mirrors `build_sections`).
        if has_tram && oneway == SourceOneway::Both {
            total_w += divided_median_m.max(self.refuge_min_w) + 2.0 * self.transit_w;
        } else if twltl_n >= 1 {
            total_w += self.twltl_w * (twltl_n.min(2) as f64);
        } else if refuge_island && oneway == SourceOneway::Both {
            total_w += divided_median_m.max(self.refuge_min_w);
        } else if divided_median_m > 0.05 {
            total_w += divided_median_m;
        }

        let is_turbo_ring = roundabout && roundabout_kind == RoundaboutKind::Turbo;
        let spiral_div_w = self.curb_h * 2.0;

        // Travel / turn / bus lanes.
        if oneway != SourceOneway::Both {
            let n_lanes = (fwd_n + bwd_n).max(1);
            let dir = if oneway == SourceOneway::Forward { 1i8 } else { -1i8 };
            let turn_hints = if dir > 0 { turn_lanes_forward } else { turn_lanes_backward };
            if has_tram {
                total_w += self.refuge_min_w + self.transit_w;
            }
            for k in 0..n_lanes {
                if is_turbo_ring && k > 0 {
                    total_w += spiral_div_w;
                }
                let is_curb_lane = match (self.driving_side, dir) {
                    (DrivingSide::Right, 1) | (DrivingSide::Left, -1) => k + 1 == n_lanes,
                    _ => k == 0,
                };
                let w = if let Some(&hint) = turn_hints.get(k as usize) {
                    match role_from_hint(hint) {
                        LaneRole::LeftTurnOnly | LaneRole::RightTurnOnly if n_lanes >= 2 => self.turn_w,
                        LaneRole::BusOnly => self.transit_w,
                        _ => lw,
                    }
                } else if bus_lane && is_curb_lane && n_lanes >= 2 {
                    self.transit_w
                } else {
                    lw
                };
                total_w += w;
            }
        } else {
            let right_hints = if right_dir > 0 { turn_lanes_forward } else { turn_lanes_backward };
            let left_hints = if left_dir > 0 { turn_lanes_forward } else { turn_lanes_backward };
            for (n, hints) in [(right_n, right_hints), (left_n, left_hints)] {
                for k in 0..n {
                    let is_outer = k + 1 == n;
                    let w = if let Some(&hint) = hints.get(k as usize) {
                        match role_from_hint(hint) {
                            LaneRole::LeftTurnOnly | LaneRole::RightTurnOnly if n >= 2 => self.turn_w,
                            LaneRole::BusOnly => self.transit_w,
                            _ => lw,
                        }
                    } else if bus_lane && is_outer && n >= 2 {
                        self.transit_w
                    } else {
                        lw
                    };
                    total_w += w;
                }
            }
        }

        // Per-side bike + buffer + parking + bus bay + floating bus island.
        let allow_parking = is_ground && !is_mw_or_ramp && !rural_verge_ditch && !roundabout;
        for (has_bike_flag, bike_sep_raw, bike_two_way, park_hint_raw, float_bus, bus_bay) in [
            (
                bike_right,
                bike_sep_right,
                bike_two_way_right,
                if allow_parking { parking_right } else { ParkingSideHint::None },
                floating_bus_island_right,
                bus_bay_right,
            ),
            (
                bike_left,
                bike_sep_left,
                bike_two_way_left,
                if allow_parking { parking_left } else { ParkingSideHint::None },
                floating_bus_island_left,
                bus_bay_left,
            ),
        ] {
            let sep = effective_bike_sep(has_bike_flag, bike_separated, bike_sep_raw);
            let has_bike = sep != BikeSeparationKind::None;
            let has_park = park_hint_raw != ParkingSideHint::None;
            let pw = if has_park {
                parking_strip_width(park_hint_raw, self.lane_parking_w, self.offstreet_stall)
            } else {
                0.0
            };
            let is_separated = matches!(
                sep,
                BikeSeparationKind::PaintedBuffer
                    | BikeSeparationKind::FlexPosts
                    | BikeSeparationKind::ConcreteCurb
                    | BikeSeparationKind::ParkingProtected
                    | BikeSeparationKind::SidewalkLevel
            );
            let bw = if bike_two_way {
                self.bike_sep_w.max(self.bike_w * 2.0)
            } else if is_separated && sep != BikeSeparationKind::PaintedBuffer {
                self.bike_sep_w
            } else if has_park && !bike_goes_curbside(sep, self.bike_order_policy) {
                self.bike_w_adj_park
            } else {
                self.bike_w
            };
            let buf_w = if is_separated { self.bike_buf_w } else { 0.0 };

            if bus_bay && !float_bus && !has_park && is_ground && !is_mw_or_ramp {
                total_w += self.transit_w;
            }
            if float_bus {
                total_w += self.refuge_min_w;
                if has_bike {
                    total_w += buf_w + bw;
                }
            } else {
                if has_bike {
                    total_w += buf_w + bw;
                }
                if has_park {
                    total_w += pw;
                }
            }
        }

        // Emergency shoulders.
        if barrier_fwy || rural_verge_ditch {
            if is_ramp {
                total_w += self.ramp_sh_l + self.ramp_sh_r;
            } else {
                total_w += 2.0 * self.shoulder_r;
            }
        }

        // Gutters.
        let has_kerb = !kerb_free && !rural_verge_ditch && !shared_plaza && !barrier_fwy;
        if has_kerb {
            total_w += 2.0 * self.gutter_w;
        }

        // Honor surveyed/explicit `width_override_m` identically to `build_sections`!
        if let Some(w_ov) = width_override_m {
            if w_ov.is_finite() && w_ov >= crate::validate::SEDAN_MIN_LANE_M && w_ov <= 48.0 {
                if w_ov > total_w + 0.15 || w_ov < total_w - 0.1 {
                    total_w = w_ov;
                }
            }
        }

        let half = (total_w * 0.5).max(0.25);
        (half, half)
    }
}

fn corridor_flows_into_cluster(c: &Corridor, at_start: bool) -> bool {
    match c.oneway {
        SourceOneway::Forward => !at_start,
        SourceOneway::Reverse => at_start,
        SourceOneway::Both => true,
    }
}

fn corridor_flows_out_of_cluster(c: &Corridor, at_start: bool) -> bool {
    match c.oneway {
        SourceOneway::Forward => at_start,
        SourceOneway::Reverse => !at_start,
        SourceOneway::Both => true,
    }
}

/// Fit an ordinary curb-to-curb survey without spending bike, parking or gutter
/// width on rounding differences. Preserve the same lane floors as the shedding
/// ladder. When there is no feasible fit the ladder still has priority.
fn fit_carriageway(sec: &mut CorridorSection, target: f64, rb: &Rulebook) -> Result<bool> {
    let delta = target - (sec.carriage_left_m + sec.carriage_right_m);
    let bus_min = rb.vehicle_width_max()?.max(crate::validate::BUS_MIN_LANE_M);
    let weight = |s: &StripSpec| {
        if !s.kind.is_drivable_motor_lane() {
            return 0.0;
        }
        if delta >= 0.0 {
            return 1.0;
        }
        let floor = if s.kind == StripKind::SharedYield {
            crate::validate::SEDAN_MIN_LANE_M
        } else {
            bus_min
        };
        (s.width() - floor).max(0.0)
    };
    let total: f64 = sec.strips.iter().map(weight).sum();
    if total == 0.0 || delta < -total {
        return Ok(false);
    }
    // Pack in the existing lateral order. Expanding across the centre line
    // before repacking can otherwise swap a lane with the median.
    let mut u = -target * 0.5;
    for s in sec.strips.iter_mut().filter(|s| s.kind.is_carriageway()) {
        let width = s.width() + delta * weight(s) / total;
        s.u_lo = u;
        s.u_hi = u + width;
        u = s.u_hi;
    }
    sec.repack_strips();
    Ok(true)
}

/// Build S2 parametric cross-sections for every corridor in `net` using `rulebook`
/// (zero street-dimension literals in Rust; all values read via `Rulebook`).
pub fn build_sections(net: &CleanedNetwork, rb: &Rulebook) -> Result<Vec<CorridorSection>> {
    build_sections_with_frontages(net, rb, false)
}

pub(crate) fn build_sections_with_frontages(
    net: &CleanedNetwork,
    rb: &Rulebook,
    surveyed_frontages: bool,
) -> Result<Vec<CorridorSection>> {
    let side = rb.driving_side();
    let bike_order_policy = rb.bike_strip_order();
    let lane_parking_w = rb.parking_parallel_width()?;
    let offstreet_stall = rb.parking_offstreet_stall()?;
    let bike_w = rb.bike_lane_width_min()?;
    let bike_w_adj_park = rb.bike_lane_width_adjacent_parking()?;
    let bike_sep_w = rb.bike_lane_separated_width()?;
    let bike_buf_w = rb.bike_lane_buffer_width()?;
    let gutter_w = rb.gutter_width()?;
    let curb_h = rb.curb_height()?;
    // Kerb top width matches standard curb face reveal (or barrier base width on decks).
    let barrier_w = rb.barrier_base_width()?;
    let edge_z = rb.sidewalk_edge_zone()?;
    let furn_z = rb.sidewalk_furnishing_min()?;
    let front_z = rb.sidewalk_frontage_min()?;
    let through_min = rb.sidewalk_throughway_min()?;
    let shoulder_r = rb.shoulder_right_width()?;
    let (ramp_sh_l, ramp_sh_r) = rb.ramp_shoulders()?;
    let turn_w = rb.turn_lane_width()?;
    let twltl_w = rb.twltl_width()?;
    let ramp_lw = rb.ramp_lane_width()?;
    let turn_taper_m = rb.taper_turn_bay_urban()?;
    let turn_storage_m = rb.turn_storage_min()?;
    let transit_w = rb.lane_width_transit()?;
    let refuge_spec = rb.pedestrian_refuge_min_width()?;
    let bulbout_trans = rb.bulbout_transition_length()?;

    // Pre-identify entrance ramps feeding into a `MergeGore` cluster so their strip is tagged
    // `StripKind::AccelerationLane` (`LaneRole::AccelerationMerge`).
    let mut is_merge_gore_ramp = vec![false; net.corridors.len()];
    for cl in &net.clusters {
        if cl.kind == JunctionKind::MergeGore {
            for leg in &cl.legs {
                let c = &net.corridors[leg.corridor_idx];
                if (c.level_kind == LevelKind::Ramp || c.highway.ends_with("_link"))
                    && corridor_flows_into_cluster(c, leg.at_start)
                {
                    is_merge_gore_ramp[leg.corridor_idx] = true;
                }
            }
        }
    }

    let mut sections = Vec::with_capacity(net.corridors.len());

    for (ci, c) in net.corridors.iter().enumerate() {
        let speed_mps = speed_for_corridor(c, rb)?;
        let mut strips: Vec<StripSpec> = Vec::new();
        let mut ord: u16 = 0;

        // Pedestrian-only stairway or standalone path.
        if c.is_pedestrian_only() {
            let half = rb.sidewalk_throughway_default()? * 0.5;
            let kind = if c.stairway { StripKind::Stairway } else { StripKind::SidewalkThroughway };
            strips.push(StripSpec {
                ordinal: 0,
                kind,
                role: None,
                direction: 0,
                u_lo: -half,
                u_hi: half,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            sections.push(CorridorSection {
                corridor_idx: ci,
                corridor_id: c.id,
                driving_side: side,
                strips,
                carriage_left_m: half,
                carriage_right_m: half,
                kerb_width_left_m: 0.0,
                kerb_width_right_m: 0.0,
                walk_left_m: 0.0,
                walk_right_m: 0.0,
                verge_left_m: 0.0,
                verge_right_m: 0.0,
                has_kerb: false,
                speed_limit_mps: rb.ped_walk_speed_mps()?,
                tapers: Vec::new(),
                walk_tapers: Vec::new(),
            });
            continue;
        }

        // Universal Z-style serpentine switchback corridor (`--switchback-streets`):
        // single centered narrow lane from `Rulebook` with crisp concentric curb rim and
        // ZERO wide folded sidewalks or parking lanes inside the Z-curves.
        if c.is_switchback {
            let sb_cfg = crate::switchback::SwitchbackDetectConfig::from_rulebook(rb)?;
            let half = 0.5 * sb_cfg.carriageway_width_m;
            let dir = match c.oneway {
                SourceOneway::Forward => 1i8,
                SourceOneway::Reverse => -1i8,
                SourceOneway::Both => 0i8,
            };
            strips.push(StripSpec {
                ordinal: 0,
                kind: StripKind::Kerb,
                role: None,
                direction: 0,
                u_lo: -(half + curb_h),
                u_hi: -half,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            strips.push(StripSpec {
                ordinal: 1,
                kind: StripKind::Travel,
                role: Some(LaneRole::AllMovements),
                direction: dir,
                u_lo: -half,
                u_hi: half,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            strips.push(StripSpec {
                ordinal: 2,
                kind: StripKind::Kerb,
                role: None,
                direction: 0,
                u_lo: half,
                u_hi: half + curb_h,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            sections.push(CorridorSection {
                corridor_idx: ci,
                corridor_id: c.id,
                driving_side: side,
                strips,
                carriage_left_m: half,
                carriage_right_m: half,
                kerb_width_left_m: curb_h,
                kerb_width_right_m: curb_h,
                walk_left_m: 0.0,
                walk_right_m: 0.0,
                verge_left_m: 0.0,
                verge_right_m: 0.0,
                has_kerb: true,
                speed_limit_mps: speed_mps,
                tapers: Vec::new(),
                walk_tapers: Vec::new(),
            });
            continue;
        }

        let lw = lane_width_for_class(&c.highway, rb)?;
        let twltl_n = if c.oneway == SourceOneway::Both {
            c.lanes_both_ways.unwrap_or(0)
        } else {
            0
        };
        let (fwd_n, bwd_n) = match c.oneway {
            SourceOneway::Forward => (c.lanes.or(c.lanes_forward).unwrap_or(1).max(1), 0),
            SourceOneway::Reverse => (0, c.lanes.or(c.lanes_backward).unwrap_or(1).max(1)),
            SourceOneway::Both => {
                let raw_total = c.lanes.unwrap_or(2 + twltl_n);
                let travel_total = raw_total.saturating_sub(twltl_n).max(2);
                let f = c.lanes_forward.unwrap_or(travel_total / 2).max(1);
                let b = c.lanes_backward.unwrap_or(travel_total.saturating_sub(f)).max(1);
                (f, b)
            }
        };

        let travel_kind = if is_merge_gore_ramp[ci] {
            StripKind::AccelerationLane
        } else {
            match c.level_kind {
                LevelKind::BridgeDeck => StripKind::BridgeDeck,
                LevelKind::TunnelBore | LevelKind::CutAndCover => StripKind::TunnelBore,
                LevelKind::Ramp => StripKind::Ramp,
                LevelKind::Ground => {
                    if c.shared_plaza {
                        StripKind::SharedStreet
                    } else if c.highway == "service" {
                        StripKind::Alley
                    } else {
                        StripKind::Travel
                    }
                }
            }
        };
        let default_travel_role = if travel_kind == StripKind::AccelerationLane {
            LaneRole::AccelerationMerge
        } else {
            LaneRole::AllMovements
        };

        // In RHT (+1): forward (+1) traffic uses right side (+u), backward (-1) uses left side (-u).
        // In LHT (-1): forward (+1) traffic uses left side (-u), backward (-1) uses right side (+u)!
        let (right_n, right_dir, left_n, left_dir) = match side {
            DrivingSide::Right => (fwd_n, 1i8, bwd_n, -1i8),
            DrivingSide::Left => (bwd_n, -1i8, fwd_n, 1i8),
        };
        let has_tram = matches!(c.railway, Some(RailwayKind::Tram | RailwayKind::LightRail));

        let mut cursor_r = 0.0f64;
        let mut cursor_l = 0.0f64;

        // Center reservation: Tramway + TransitPlatform > TWLTL > Mid-block RefugeIsland > Median.
        if has_tram && c.oneway == SourceOneway::Both {
            let plat_w = c.divided_median_m.max(refuge_spec.min_width_m);
            cursor_l = -0.5 * plat_w;
            cursor_r = 0.5 * plat_w;
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::TransitPlatform,
                role: None,
                direction: 0,
                u_lo: cursor_l,
                u_hi: cursor_r,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            ord += 1;
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Tramway,
                role: Some(LaneRole::TramOnly),
                direction: right_dir,
                u_lo: cursor_r,
                u_hi: cursor_r + transit_w,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            ord += 1;
            cursor_r += transit_w;
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Tramway,
                role: Some(LaneRole::TramOnly),
                direction: left_dir,
                u_lo: cursor_l - transit_w,
                u_hi: cursor_l,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            ord += 1;
            cursor_l -= transit_w;
        } else if twltl_n >= 1 {
            let center_w = twltl_w * (twltl_n.min(2) as f64);
            cursor_l = -0.5 * center_w;
            cursor_r = 0.5 * center_w;
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::TwoWayLeftTurn,
                role: Some(LaneRole::TwoWayLeftTurn),
                direction: 0,
                u_lo: cursor_l,
                u_hi: cursor_r,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            ord += 1;
        } else if c.refuge_island && c.oneway == SourceOneway::Both {
            let ref_w = c.divided_median_m.max(refuge_spec.min_width_m);
            cursor_l = -0.5 * ref_w;
            cursor_r = 0.5 * ref_w;
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::RefugeIsland,
                role: None,
                direction: 0,
                u_lo: cursor_l,
                u_hi: cursor_r,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            ord += 1;
        } else if c.divided_median_m > 0.05 {
            let median_w = c.divided_median_m.max(0.0);
            cursor_l = -0.5 * median_w;
            cursor_r = 0.5 * median_w;
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Median,
                role: None,
                direction: 0,
                u_lo: cursor_l,
                u_hi: cursor_r,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            ord += 1;
        }

        let is_turbo_ring = c.roundabout && c.roundabout_kind == RoundaboutKind::Turbo;
        let spiral_div_w = curb_h * 2.0;

        // Handle one-way streets centered symmetrically around u=0.
        if c.oneway != SourceOneway::Both {
            let n_lanes = (fwd_n + bwd_n).max(1);
            let dir = if c.oneway == SourceOneway::Forward { 1i8 } else { -1i8 };
            let turn_hints = if dir > 0 { &c.turn_lanes_forward } else { &c.turn_lanes_backward };
            let mut lane_specs: Vec<(StripKind, Option<LaneRole>, i8, f64)> = Vec::new();
            if has_tram {
                lane_specs.push((StripKind::TransitPlatform, None, 0, refuge_spec.min_width_m));
                lane_specs.push((StripKind::Tramway, Some(LaneRole::TramOnly), dir, transit_w));
            }
            for k in 0..n_lanes {
                if is_turbo_ring && k > 0 {
                    lane_specs.push((StripKind::SpiralDivider, None, 0, spiral_div_w));
                }
                let is_curb_lane = match (side, dir) {
                    (DrivingSide::Right, 1) | (DrivingSide::Left, -1) => k + 1 == n_lanes,
                    _ => k == 0,
                };
                let (kind, role, w) = if let Some(&hint) = turn_hints.get(k as usize) {
                    let r = role_from_hint(hint);
                    match r {
                        LaneRole::LeftTurnOnly | LaneRole::RightTurnOnly if n_lanes >= 2 => {
                            (StripKind::TurnOnly, r, turn_w)
                        }
                        LaneRole::BusOnly => (StripKind::BusOnly, r, transit_w),
                        _ => (travel_kind, r, lw),
                    }
                } else if c.bus_lane && is_curb_lane && n_lanes >= 2 {
                    (StripKind::BusOnly, LaneRole::BusOnly, transit_w)
                } else {
                    (travel_kind, default_travel_role, lw)
                };
                lane_specs.push((kind, Some(role), dir, w));
            }
            let total_w: f64 = lane_specs.iter().map(|s| s.3).sum();
            let mut u = -total_w * 0.5;
            for (kind, role, sdir, w) in lane_specs {
                strips.push(StripSpec {
                    ordinal: ord,
                    kind,
                    role,
                    direction: sdir,
                    u_lo: u,
                    u_hi: u + w,
                    parking_hint: ParkingSideHint::None,
                    parking_back_in: false,
                });
                ord += 1;
                u += w;
            }
            cursor_l = -total_w * 0.5;
            cursor_r = u;
        } else {
            // Two-way: build right-side (+u) lanes from center outward, then left-side (-u) outward.
            let right_hints = if right_dir > 0 { &c.turn_lanes_forward } else { &c.turn_lanes_backward };
            let left_hints = if left_dir > 0 { &c.turn_lanes_forward } else { &c.turn_lanes_backward };
            for k in 0..right_n {
                let is_outer = k + 1 == right_n;
                let (kind, role, w) = if let Some(&hint) = right_hints.get(k as usize) {
                    let r = role_from_hint(hint);
                    match r {
                        LaneRole::LeftTurnOnly | LaneRole::RightTurnOnly if right_n >= 2 => {
                            (StripKind::TurnOnly, r, turn_w)
                        }
                        LaneRole::BusOnly => (StripKind::BusOnly, r, transit_w),
                        _ => (travel_kind, r, lw),
                    }
                } else if c.bus_lane && is_outer && right_n >= 2 {
                    (StripKind::BusOnly, LaneRole::BusOnly, transit_w)
                } else if right_n >= 2 && k == 0 {
                    (travel_kind, LaneRole::ThroughLeft, lw)
                } else if right_n >= 2 && is_outer {
                    (travel_kind, LaneRole::ThroughRight, lw)
                } else {
                    (travel_kind, default_travel_role, lw)
                };
                strips.push(StripSpec {
                    ordinal: ord,
                    kind,
                    role: Some(role),
                    direction: right_dir,
                    u_lo: cursor_r,
                    u_hi: cursor_r + w,
                    parking_hint: ParkingSideHint::None,
                    parking_back_in: false,
                });
                ord += 1;
                cursor_r += w;
            }
            for k in 0..left_n {
                let is_outer = k + 1 == left_n;
                let (kind, role, w) = if let Some(&hint) = left_hints.get(k as usize) {
                    let r = role_from_hint(hint);
                    match r {
                        LaneRole::LeftTurnOnly | LaneRole::RightTurnOnly if left_n >= 2 => {
                            (StripKind::TurnOnly, r, turn_w)
                        }
                        LaneRole::BusOnly => (StripKind::BusOnly, r, transit_w),
                        _ => (travel_kind, r, lw),
                    }
                } else if c.bus_lane && is_outer && left_n >= 2 {
                    (StripKind::BusOnly, LaneRole::BusOnly, transit_w)
                } else if left_n >= 2 && k == 0 {
                    (travel_kind, LaneRole::ThroughLeft, lw)
                } else if left_n >= 2 && is_outer {
                    (travel_kind, LaneRole::ThroughRight, lw)
                } else {
                    (travel_kind, default_travel_role, lw)
                };
                strips.push(StripSpec {
                    ordinal: ord,
                    kind,
                    role: Some(role),
                    direction: left_dir,
                    u_lo: cursor_l - w,
                    u_hi: cursor_l,
                    parking_hint: ParkingSideHint::None,
                    parking_back_in: false,
                });
                ord += 1;
                cursor_l -= w;
            }
        }

        // Policy-driven bikeway + floating bus island + parking strip order on each side:
        // - Floating bus island: Travel -> TransitPlatform -> [Buffer] -> Curbside BikeOnly -> Curb
        // - ParkingProtected (SF B_PARKING) / Class IV curbside: Travel -> Parking -> Buffer -> Curbside BikeOnly -> Curb
        // - Painted / Class II (between travel & parking): Travel -> [Buffer] -> BikeOnly -> Parking -> Curb
        // A kerbside track and parking on the same side reverse the usual
        // strip order. Reserve their measured widths before fitting the lanes.
        let tracks = if surveyed_frontages && c.level_kind == LevelKind::Ground
            && !c.kerb_free && !c.rural_verge_ditch && !c.shared_plaza
            && !c.roundabout && !c.is_motorway_or_ramp()
        {
            c.kerbside_tracks.map(|t| t.filter(|v| {
                [v.total_m, v.buffer_m, v.gutter_m, v.parking_m]
                    .iter().all(|w| w.is_finite() && *w >= 0.0)
                    && v.total_m > v.buffer_m + v.gutter_m
            }))
        } else {
            [None; 2]
        };
        let allow_parking = c.level_kind == LevelKind::Ground
            && !c.is_motorway_or_ramp()
            && !c.rural_verge_ditch
            && !c.roundabout;
        let mut parked_w_left = 0.0f64;
        let mut parked_w_right = 0.0f64;

        for is_right in [true, false] {
            let track_slot = if is_right { tracks[0] } else { tracks[1] };
            if let Some(t) = track_slot {
                if is_right {
                    parked_w_right = t.parking_m;
                } else {
                    parked_w_left = t.parking_m;
                }
                continue;
            }
            let (has_bike_flag, bike_sep_raw, bike_two_way, park_hint, park_back_in, float_bus, bus_bay, sdir) =
                if is_right {
                    (
                        c.bike_right,
                        c.bike_sep_right,
                        c.bike_two_way_right,
                        if allow_parking { c.parking_right } else { ParkingSideHint::None },
                        c.parking_back_in_right,
                        c.floating_bus_island_right,
                        c.bus_bay_right,
                        right_dir,
                    )
                } else {
                    (
                        c.bike_left,
                        c.bike_sep_left,
                        c.bike_two_way_left,
                        if allow_parking { c.parking_left } else { ParkingSideHint::None },
                        c.parking_back_in_left,
                        c.floating_bus_island_left,
                        c.bus_bay_left,
                        left_dir,
                    )
                };

            let sep = effective_bike_sep(has_bike_flag, c.bike_separated, bike_sep_raw);
            let has_bike = sep != BikeSeparationKind::None;
            let has_park = park_hint != ParkingSideHint::None;
            let pw = if has_park {
                parking_strip_width(park_hint, lane_parking_w, offstreet_stall)
            } else {
                0.0
            };
            if is_right {
                parked_w_right = pw;
            } else {
                parked_w_left = pw;
            }

            let is_separated = matches!(
                sep,
                BikeSeparationKind::PaintedBuffer
                    | BikeSeparationKind::FlexPosts
                    | BikeSeparationKind::ConcreteCurb
                    | BikeSeparationKind::ParkingProtected
                    | BikeSeparationKind::SidewalkLevel
            );
            let bw = if bike_two_way {
                bike_sep_w.max(bike_w * 2.0)
            } else if is_separated && sep != BikeSeparationKind::PaintedBuffer {
                bike_sep_w
            } else if has_park && !bike_goes_curbside(sep, bike_order_policy) {
                bike_w_adj_park
            } else {
                bike_w
            };
            let buf_w = if is_separated { bike_buf_w } else { 0.0 };
            let bike_dir = if bike_two_way { 0 } else { sdir };
            let curbside_bike = float_bus || bike_goes_curbside(sep, bike_order_policy);

            let mut push_side = |kind: StripKind, role: Option<LaneRole>, dir: i8, w: f64, ph: ParkingSideHint, back_in: bool| {
                if w <= 1e-4 {
                    return;
                }
                let (u_lo, u_hi) = if is_right {
                    let lo = cursor_r;
                    cursor_r += w;
                    (lo, cursor_r)
                } else {
                    let hi = cursor_l;
                    cursor_l -= w;
                    (cursor_l, hi)
                };
                strips.push(StripSpec {
                    ordinal: ord,
                    kind,
                    role,
                    direction: dir,
                    u_lo,
                    u_hi,
                    parking_hint: ph,
                    parking_back_in: back_in,
                });
                ord += 1;
            };

            if bus_bay && !float_bus && !has_park && c.level_kind == LevelKind::Ground && !c.is_motorway_or_ramp() {
                push_side(StripKind::BusOnly, Some(LaneRole::BusOnly), sdir, transit_w, ParkingSideHint::None, false);
            }

            if float_bus {
                // Floating bus boarding island: platform inboard of curbside bikeway!
                push_side(
                    StripKind::TransitPlatform,
                    None,
                    0,
                    refuge_spec.min_width_m,
                    ParkingSideHint::None,
                    false,
                );
                if has_bike {
                    if buf_w > 0.0 {
                        push_side(StripKind::BikeBuffer, None, 0, buf_w, ParkingSideHint::None, false);
                    }
                    push_side(StripKind::BikeOnly, Some(LaneRole::BikeOnly), bike_dir, bw, ParkingSideHint::None, false);
                }
            } else if has_bike && curbside_bike {
                // SF Class IV B_PARKING / CROW separated track: Travel -> [Parking] -> Buffer -> BikeOnly -> Curb.
                if has_park {
                    push_side(StripKind::Parking, None, sdir, pw, park_hint, park_back_in);
                }
                if buf_w > 0.0 {
                    push_side(StripKind::BikeBuffer, None, 0, buf_w, ParkingSideHint::None, false);
                }
                push_side(StripKind::BikeOnly, Some(LaneRole::BikeOnly), bike_dir, bw, ParkingSideHint::None, false);
            } else {
                // SF Class II painted / buffered bike lane: Travel -> [Buffer] -> BikeOnly -> [Parking] -> Curb.
                if has_bike {
                    if buf_w > 0.0 {
                        push_side(StripKind::BikeBuffer, None, 0, buf_w, ParkingSideHint::None, false);
                    }
                    push_side(StripKind::BikeOnly, Some(LaneRole::BikeOnly), bike_dir, bw, ParkingSideHint::None, false);
                }
                if has_park {
                    push_side(StripKind::Parking, None, sdir, pw, park_hint, park_back_in);
                }
            }
        }

        let barrier_fwy = is_barrier_freeway(c);
        // Emergency shoulders on barrier freeways, ramps, and rural roads.
        if barrier_fwy || c.rural_verge_ditch {
            let (sh_l, sh_r) = if c.level_kind == LevelKind::Ramp {
                (ramp_sh_l, ramp_sh_r)
            } else {
                (shoulder_r, shoulder_r)
            };
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::EmergencyShoulder,
                role: Some(LaneRole::EmergencyShoulder),
                direction: right_dir,
                u_lo: cursor_r,
                u_hi: cursor_r + sh_r,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            ord += 1;
            cursor_r += sh_r;
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::EmergencyShoulder,
                role: Some(LaneRole::EmergencyShoulder),
                direction: left_dir,
                u_lo: cursor_l - sh_l,
                u_hi: cursor_l,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            ord += 1;
            cursor_l -= sh_l;
        }

        // Gutter pan on curbed streets.
        let has_kerb = !c.kerb_free && !c.rural_verge_ditch && !c.shared_plaza && !barrier_fwy;
        if has_kerb {
            for (track, cursor, sign, dir) in [
                (tracks[0], &mut cursor_r, 1.0, right_dir),
                (tracks[1], &mut cursor_l, -1.0, left_dir),
            ] {
                let mut add = |kind, width: f64, direction, role, parking_hint| {
                    if width <= 0.0 {
                        return;
                    }
                    let next = *cursor + sign * width;
                    strips.push(StripSpec {
                        ordinal: ord,
                        kind,
                        role,
                        direction,
                        u_lo: (*cursor).min(next),
                        u_hi: (*cursor).max(next),
                        parking_hint,
                        parking_back_in: false,
                    });
                    ord += 1;
                    *cursor = next;
                };
                if let Some(t) = track {
                    let bike = t.total_m - t.buffer_m - t.gutter_m;
                    add(StripKind::Parking, t.parking_m, dir, None, ParkingSideHint::Parallel);
                    add(StripKind::BikeBuffer, t.buffer_m, 0, None, ParkingSideHint::None);
                    add(StripKind::BikeOnly, bike, dir, Some(LaneRole::BikeOnly), ParkingSideHint::None);
                }
                let gutter = track.map_or(gutter_w, |t| t.gutter_m);
                add(StripKind::Gutter, gutter, 0, None, ParkingSideHint::None);
            }
        }

        let mut carriage_right_m = cursor_r;
        let mut carriage_left_m = -cursor_l;

        // Kerb / barrier / sidewalk zones / rural verge+ditch.
        let mut kerb_l = 0.0;
        let mut kerb_r = 0.0;
        let mut walk_l = 0.0;
        let mut walk_r = 0.0;
        let mut verge_l = 0.0;
        let mut verge_r = 0.0;

        if barrier_fwy {
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Barrier,
                role: None,
                direction: 0,
                u_lo: cursor_r,
                u_hi: cursor_r + barrier_w,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            ord += 1;
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Barrier,
                role: None,
                direction: 0,
                u_lo: cursor_l - barrier_w,
                u_hi: cursor_l,
                parking_hint: ParkingSideHint::None,
                parking_back_in: false,
            });
            ord += 1;
            kerb_l = barrier_w;
            kerb_r = barrier_w;
        } else if c.rural_verge_ditch {
            let vw = rb.sidewalk_width_residential()?;
            let dw = rb.sidewalk_furnishing_min()?;
            for (is_right, base) in [(true, cursor_r), (false, cursor_l)] {
                let sgn = if is_right { 1.0 } else { -1.0 };
                let v0 = base;
                let v1 = base + sgn * vw;
                let d1 = v1 + sgn * dw;
                strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::Verge,
                    role: None,
                    direction: 0,
                    u_lo: v0.min(v1),
                    u_hi: v0.max(v1),
                    parking_hint: ParkingSideHint::None,
                    parking_back_in: false,
                });
                ord += 1;
                strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::Ditch,
                    role: None,
                    direction: 0,
                    u_lo: v1.min(d1),
                    u_hi: v1.max(d1),
                    parking_hint: ParkingSideHint::None,
                    parking_back_in: false,
                });
                ord += 1;
            }
            verge_l = vw + dw;
            verge_r = vw + dw;
        } else if has_kerb {
            let default_sw = sidewalk_width_for_class(c, rb)?;
            // Survey inputs are normalized to the curb face. SF Better Streets
            // also defines its class defaults from that face. Preserve clear
            // width when using other jurisdictions' fallback walk dimensions.
            let walk = |survey: Option<f64>| {
                if !surveyed_frontages {
                    return survey.unwrap_or(default_sw);
                }
                match survey.filter(|w| w.is_finite() && *w >= 0.0) {
                    Some(width) => (width - curb_h).max(0.0),
                    None if rb.meta.sidewalk_width_includes_curb => (default_sw - curb_h).max(0.0),
                    None => default_sw,
                }
            };
            let sw_l = walk(c.sidewalk_left_m);
            let sw_r = walk(c.sidewalk_right_m);
            kerb_l = curb_h;
            kerb_r = curb_h;

            for (is_right, base, sw) in [(true, cursor_r, sw_r), (false, cursor_l, sw_l)] {
                let sgn = if is_right { 1.0 } else { -1.0 };
                let k0 = base;
                let k1 = base + sgn * curb_h;
                strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::Kerb,
                    role: None,
                    direction: 0,
                    u_lo: k0.min(k1),
                    u_hi: k0.max(k1),
                    parking_hint: ParkingSideHint::None,
                    parking_back_in: false,
                });
                ord += 1;
                if sw >= through_min || (surveyed_frontages && sw > 0.0) {
                    let mut u = k1;
                    let avail = sw;
                    let f_w = if avail >= through_min + furn_z + front_z { furn_z } else { 0.0 };
                    let e_w = if avail >= through_min + f_w + edge_z { edge_z } else { 0.0 };
                    let fr_w = if avail >= through_min + f_w + e_w + front_z { front_z } else { 0.0 };
                    let th_w = (avail - f_w - e_w - fr_w).max(through_min.min(avail));
                    for (kind, w) in [
                        (StripKind::EdgeZone, e_w),
                        (StripKind::FurnishingPlanting, f_w),
                        (StripKind::SidewalkThroughway, th_w),
                        (StripKind::Frontage, fr_w),
                    ] {
                        if w > 1e-4 {
                            let next = u + sgn * w;
                            strips.push(StripSpec {
                                ordinal: ord,
                                kind,
                                role: None,
                                direction: 0,
                                u_lo: u.min(next),
                                u_hi: u.max(next),
                                parking_hint: ParkingSideHint::None,
                                parking_back_in: false,
                            });
                            ord += 1;
                            u = next;
                        }
                    }
                    if is_right {
                        walk_r = sw;
                    } else {
                        walk_l = sw;
                    }
                }
            }
        }

        // Ruled tapers (1->2 turn pocket splits, 2->1 zipper lane drops, and curb-extension bulb-outs).
        let mut tapers = Vec::new();
        let mut walk_tapers = Vec::new();
        let len_m = c.length();
        match c.taper_hint {
            TaperHintKind::Split1To2LeftPocket => {
                let total_need = (turn_taper_m + turn_storage_m).min(len_m * 0.75);
                let s_start = (len_m - total_need).max(0.0);
                let s_end = (s_start + turn_taper_m.min(total_need * 0.6)).min(len_m);
                let (dl, dr) = match side {
                    DrivingSide::Right => (turn_w * 0.5, turn_w * 0.5),
                    DrivingSide::Left => (turn_w * 0.5, turn_w * 0.5),
                };
                tapers.push(TaperSpan {
                    kind: TaperKind::TurnPocket,
                    s_start,
                    s_end,
                    delta_left_m: dl,
                    delta_right_m: dr,
                    expanding: true,
                    pocket_role: Some(LaneRole::LeftTurnOnly),
                    merge_priority: MergePriority::RightYields,
                    is_bulbout: false,
                });
            }
            TaperHintKind::Split1To2RightPocket => {
                let total_need = (turn_taper_m + turn_storage_m).min(len_m * 0.75);
                let s_start = (len_m - total_need).max(0.0);
                let s_end = (s_start + turn_taper_m.min(total_need * 0.6)).min(len_m);
                tapers.push(TaperSpan {
                    kind: TaperKind::TurnPocket,
                    s_start,
                    s_end,
                    delta_left_m: turn_w * 0.5,
                    delta_right_m: turn_w * 0.5,
                    expanding: true,
                    pocket_role: Some(LaneRole::RightTurnOnly),
                    merge_priority: MergePriority::LeftYields,
                    is_bulbout: false,
                });
            }
            TaperHintKind::Drop2To1Zipper => {
                let drop_len = rb.taper_lane_reduction(speed_mps, lw)?.min(len_m * 0.8);
                let s_start = (len_m - drop_len).max(0.0);
                // Narrow cleanly from full width at `s_start` down to target reduced width at `len_m`
                // so the downstream narrower corridor welds with 0.0 mm width & crown step!
                let drop_l = if left_n >= 2 { lw } else { (carriage_left_m - lw).max(0.0).min(lw * 0.5) };
                let drop_r = if right_n >= 2 { lw } else { (carriage_right_m - lw).max(0.0).min(lw * 0.5) };
                carriage_left_m = (carriage_left_m - drop_l).max(lw * 0.5);
                carriage_right_m = (carriage_right_m - drop_r).max(lw * 0.5);
                tapers.push(TaperSpan {
                    kind: TaperKind::Drop2To1,
                    s_start,
                    s_end: len_m,
                    delta_left_m: drop_l,
                    delta_right_m: drop_r,
                    expanding: false,
                    pocket_role: None,
                    merge_priority: MergePriority::ZipperAlternate,
                    is_bulbout: false,
                });
            }
            TaperHintKind::None => {}
        }

        // Approach curb-extension bulb-outs (`bulbout_start` / `bulbout_end`) using SFPW reverse-curve
        // transition length: narrows carriageway into parking zone while widening sidewalk symmetrically.
        if has_kerb && !c.is_motorway_or_ramp() && (c.bulbout_start || c.bulbout_end) {
            let bl = if parked_w_left > 0.1 {
                parked_w_left.min(lane_parking_w)
            } else if parked_w_right <= 0.1 && walk_l > 0.1 {
                furn_z.min((carriage_left_m - rb.lane_width_urban()?).max(0.0))
            } else {
                0.0
            };
            let br = if parked_w_right > 0.1 {
                parked_w_right.min(lane_parking_w)
            } else if parked_w_left <= 0.1 && walk_r > 0.1 {
                furn_z.min((carriage_right_m - rb.lane_width_urban()?).max(0.0))
            } else {
                0.0
            };
            let max_bw = bl.max(br);
            if max_bw > 0.1 {
                if bl > 0.1 {
                    strips.push(StripSpec {
                        ordinal: ord,
                        kind: StripKind::BulbOut,
                        role: None,
                        direction: 0,
                        u_lo: -carriage_left_m,
                        u_hi: -carriage_left_m + bl,
                        parking_hint: ParkingSideHint::None,
                        parking_back_in: false,
                    });
                    ord += 1;
                }
                if br > 0.1 {
                    strips.push(StripSpec {
                        ordinal: ord,
                        kind: StripKind::BulbOut,
                        role: None,
                        direction: 0,
                        u_lo: carriage_right_m - br,
                        u_hi: carriage_right_m,
                        parking_hint: ParkingSideHint::None,
                        parking_back_in: false,
                    });
                    ord += 1;
                }
                let trans_len = bulbout_trans
                    .length_for_widening(max_bw)
                    .max(curb_h * 4.0)
                    .min(len_m * 0.25);
                if c.bulbout_start && trans_len > 0.1 {
                    tapers.push(TaperSpan {
                        kind: TaperKind::WidthChange,
                        s_start: 0.0,
                        s_end: trans_len,
                        delta_left_m: -bl,
                        delta_right_m: -br,
                        expanding: false,
                        pocket_role: None,
                        merge_priority: MergePriority::ZipperAlternate,
                        is_bulbout: true,
                    });
                    walk_tapers.push(WalkTaperSpan {
                        s_start: 0.0,
                        s_end: trans_len,
                        delta_walk_left_m: bl,
                        delta_walk_right_m: br,
                        delta_verge_left_m: 0.0,
                        delta_verge_right_m: 0.0,
                        expanding: false,
                        is_bulbout: true,
                    });
                }
                if c.bulbout_end && trans_len > 0.1 {
                    tapers.push(TaperSpan {
                        kind: TaperKind::WidthChange,
                        s_start: (len_m - trans_len).max(0.0),
                        s_end: len_m,
                        delta_left_m: -bl,
                        delta_right_m: -br,
                        expanding: true,
                        pocket_role: None,
                        merge_priority: MergePriority::ZipperAlternate,
                        is_bulbout: true,
                    });
                    walk_tapers.push(WalkTaperSpan {
                        s_start: (len_m - trans_len).max(0.0),
                        s_end: len_m,
                        delta_walk_left_m: bl,
                        delta_walk_right_m: br,
                        delta_verge_left_m: 0.0,
                        delta_verge_right_m: 0.0,
                        expanding: true,
                        is_bulbout: true,
                    });
                }
            }
        }
        let _ = ord;

        // Sort strips strictly from left (-u) to right (+u) for canonical ordering.
        strips.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo).then(a.ordinal.cmp(&b.ordinal)));

        let mut sec = CorridorSection {
            corridor_idx: ci,
            corridor_id: c.id,
            driving_side: side,
            strips,
            carriage_left_m,
            carriage_right_m,
            kerb_width_left_m: kerb_l,
            kerb_width_right_m: kerb_r,
            walk_left_m: walk_l,
            walk_right_m: walk_r,
            verge_left_m: verge_l,
            verge_right_m: verge_r,
            has_kerb,
            speed_limit_mps: speed_mps,
            tapers,
            walk_tapers,
        };
        // Always center the initial carriageway symmetrically on u = 0 (when no explicit
        // pre-computed Drop2To1 taper already adjusted base width) so curbs match surveyed
        // curb-to-curb road centerlines even for asymmetric lane/parking counts.
        let has_drop = sec.tapers.iter().any(|t| t.kind == TaperKind::Drop2To1);
        if !has_drop {
            sec.repack_strips();
        }
        // Honor surveyed corridor width cleanly: narrow through the Shedding Ladder (never
        // squashing below vehicle minimum!), and symmetrically expand surviving motor lanes
        // to match surveyed `w_ov` whenever initial strips or discrete shedding undershoot it.
        if let Some(w_ov) = c.width_override_m {
            // Keep the existing upper validity bound for survey imports.
            let valid_width = w_ov.is_finite() && w_ov <= 48.0;
            let fit = surveyed_frontages
                && sec.has_kerb
                && c.level_id == 0
                && matches!(c.level_kind, LevelKind::Ground | LevelKind::Ramp)
                && sec.tapers.is_empty()
                && valid_width
                && w_ov >= crate::validate::SEDAN_MIN_LANE_M;
            if fit && fit_carriageway(&mut sec, w_ov, rb)? {
                sections.push(sec);
                continue;
            }
            let cur_w = sec.carriage_left_m + sec.carriage_right_m;
            if w_ov.is_finite() && w_ov >= crate::validate::SEDAN_MIN_LANE_M && w_ov < cur_w - 0.1 {
                let half_budget = 0.5 * w_ov;
                let _ = sec.apply_shedding_ladder(Some(half_budget), Some(half_budget), rb)?;
                if fit {
                    fit_carriageway(&mut sec, w_ov, rb)?;
                }
            }
            let cur_w2 = sec.carriage_left_m + sec.carriage_right_m;
            if valid_width && w_ov > cur_w2 + 0.15 {
                let mut extra = w_ov - cur_w2;
                // Restore a trimmed physical center median up toward its surveyed `divided_median_m`
                // first so divided arterials keep a realistic concrete median curb width instead of
                // leaving a razor-thin curb next to over-wide motor lanes.
                if c.divided_median_m > 0.05 {
                    let med_cap = c.divided_median_m.min(rb.lane_width_urban()?.max(1.8));
                    for s in &mut sec.strips {
                        if matches!(s.kind, StripKind::Median | StripKind::RefugeIsland)
                            && s.width() < med_cap - 0.02
                            && extra > 0.05
                        {
                            let grow = (med_cap - s.width()).min(extra * 0.65);
                            s.u_hi += grow;
                            extra -= grow;
                        }
                    }
                }
                let motor_count = sec
                    .strips
                    .iter()
                    .filter(|s| s.kind.is_drivable_motor_lane())
                    .count();
                if motor_count > 0 && extra > 0.01 {
                    let per_lane = extra / motor_count as f64;
                    for s in &mut sec.strips {
                        if s.kind.is_drivable_motor_lane() {
                            s.u_hi += per_lane;
                        }
                    }
                }
                sec.repack_strips();
            }
        }
        // Apply explicit OSM `placement=` lane alignment shift when present.
        sec.apply_placement_hint(c.placement);
        sections.push(sec);
    }

    // Emit Parallel Acceleration Lanes (`ParallelAccelLane`) on receiving mainlines departing
    // `MergeGore` clusters and Deceleration Lanes (`DecelLane`) on approaching mainlines entering
    // `DivergeGore` clusters (strictly sized from `Rulebook`).
    for cl in &net.clusters {
        if cl.legs.len() < 3 || !matches!(cl.kind, JunctionKind::MergeGore | JunctionKind::DivergeGore) {
            continue;
        }
        let is_merge = cl.kind == JunctionKind::MergeGore;
        let ramp_leg = cl.legs.iter().copied().find(|l| {
            let c = &net.corridors[l.corridor_idx];
            let is_link = c.level_kind == LevelKind::Ramp || c.highway.ends_with("_link");
            is_link
                && if is_merge {
                    corridor_flows_into_cluster(c, l.at_start)
                } else {
                    corridor_flows_out_of_cluster(c, l.at_start)
                }
        });
        let main_leg = cl.legs.iter().copied().find(|l| {
            let c = &net.corridors[l.corridor_idx];
            let is_link = c.level_kind == LevelKind::Ramp || c.highway.ends_with("_link");
            let main_ok = if surveyed_frontages {
                matches!(c.highway.as_str(), "motorway" | "trunk")
            } else {
                !c.is_pedestrian_only()
            };
            main_ok
                && !is_link
                && if is_merge {
                    corridor_flows_out_of_cluster(c, l.at_start)
                } else {
                    corridor_flows_into_cluster(c, l.at_start)
                }
        });
        let (Some(rl), Some(ml)) = (ramp_leg, main_leg) else {
            continue;
        };
        let main_len = net.corridors[ml.corridor_idx].length();
        if main_len < ramp_lw * 2.0 {
            continue;
        }
        let kind = if is_merge {
            TaperKind::ParallelAccelLane
        } else {
            TaperKind::DecelLane
        };
        let sec = &mut sections[ml.corridor_idx];
        if sec.tapers.iter().any(|t| t.kind == kind && t.expanding == !ml.at_start) {
            continue;
        }
        // Determine which physical side of the mainline corridor (`-u` left vs `+u` right) the ramp
        // meets using `cross(main_out_dir, ramp_out_dir)` in `(x east, z south)` where `cross > 0`
        // lies on `right_normal(main_out_dir)`.
        let cr = crate::geom2d::cross(ml.out_dir, rl.out_dir);
        let ramp_on_outward_right = if cr.abs() > 1e-4 {
            cr > 0.0
        } else {
            side == DrivingSide::Right
        };
        let ramp_on_corridor_right = if ml.at_start {
            ramp_on_outward_right
        } else {
            !ramp_on_outward_right
        };
        let taper_len = rb
            .taper_lane_reduction(sec.speed_limit_mps, ramp_lw)?
            .min(main_len * 0.65);
        let (dl, dr, priority) = if ramp_on_corridor_right {
            (0.0, ramp_lw, MergePriority::RightYields)
        } else {
            (ramp_lw, 0.0, MergePriority::LeftYields)
        };
        let (s_start, s_end, expanding) = if ml.at_start {
            (0.0, taper_len, false)
        } else {
            ((main_len - taper_len).max(0.0), main_len, true)
        };
        let pocket_role = if is_merge {
            Some(LaneRole::AccelerationMerge)
        } else if ramp_on_outward_right {
            Some(LaneRole::RightTurnOnly)
        } else {
            Some(LaneRole::LeftTurnOnly)
        };
        sec.tapers.push(TaperSpan {
            kind,
            s_start,
            s_end,
            delta_left_m: dl,
            delta_right_m: dr,
            expanding,
            pocket_role,
            merge_priority: priority,
            is_bulbout: false,
        });
    }

    let zero_trims = vec![0.0; net.corridors.len()];
    solve_joint_tapers(net, &mut sections, &zero_trims, &zero_trims, rb)?;

    Ok(sections)
}

/// Idempotent universal post-trim & post-shedding taper solver for both carriageways
/// (`TaperKind::WidthChange`) and sidewalks/verges (`WalkTaperSpan`).
///
/// Anchors independent start and end tapers strictly to `[trim_start[ci], trim_start[ci] + l_start]`
/// and `[len - trim_end[ci] - l_end, len - trim_end[ci]]` (clamped so `start_end <= end_start`),
/// covers ALL collinear 2-leg motor-to-motor joints (including motorways/ramps, cross-class
/// `primary -> residential` transitions, and large width jumps), and accounts for lateral parity
/// (`a.at_start == b.at_start` left/right swap) so post-trim mouth steps stay `<= 0.02 m`
/// (carriageway) and `<= 0.05 m` (sidewalk/verge).
pub fn solve_joint_tapers(
    net: &CleanedNetwork,
    sections: &mut [CorridorSection],
    trim_start: &[f64],
    trim_end: &[f64],
    rb: &Rulebook,
) -> Result<()> {
    let n = net.corridors.len();
    if n == 0 || sections.len() < n {
        return Ok(());
    }
    let bulbout_trans = rb.bulbout_transition_length()?;
    let curb_h = rb.curb_height()?;

    // 1. Strip any previously computed joint `WidthChange` and joint `WalkTaperSpan` entries so
    //    re-running after S3 shedding & trim convergence is strictly idempotent.
    for sec in sections.iter_mut().take(n) {
        sec.tapers
            .retain(|t| t.kind != TaperKind::WidthChange || t.is_bulbout);
        sec.walk_tapers.retain(|wt| wt.is_bulbout);
    }

    let mut s0_arr = vec![0.0f64; n];
    let mut s1_arr = vec![0.0f64; n];
    for ci in 0..n {
        let total_len = net.corridors[ci].length();
        let s0 = trim_start
            .get(ci)
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, (total_len - 0.05).max(0.0));
        let te = trim_end.get(ci).copied().unwrap_or(0.0);
        let s1 = (total_len - te).clamp((s0 + 0.05).min(total_len), total_len);
        s0_arr[ci] = s0;
        s1_arr[ci] = s1;
    }

    #[derive(Clone, Copy, Default)]
    struct CarrEndReq {
        active: bool,
        delta_l: f64,
        delta_r: f64,
        desired_len: f64,
    }
    #[derive(Clone, Copy, Default)]
    struct WalkEndReq {
        active: bool,
        dw_l: f64,
        dw_r: f64,
        dv_l: f64,
        dv_r: f64,
        desired_len: f64,
    }

    let mut carr_start = vec![CarrEndReq::default(); n];
    let mut carr_end = vec![CarrEndReq::default(); n];
    let mut walk_start = vec![WalkEndReq::default(); n];
    let mut walk_end = vec![WalkEndReq::default(); n];

    // 2. Inspect every collinear 2-leg motor-to-motor cluster and plan independent start/end tapers.
    for cl in &net.clusters {
        if cl.legs.len() != 2 {
            continue;
        }
        let a = cl.legs[0];
        let b = cl.legs[1];
        if a.corridor_idx == b.corridor_idx
            || a.corridor_idx >= n
            || b.corridor_idx >= n
        {
            continue;
        }
        let ca = &net.corridors[a.corridor_idx];
        let cb = &net.corridors[b.corridor_idx];
        if ca.is_pedestrian_only() || cb.is_pedestrian_only() {
            continue;
        }
        // Require genuinely collinear through-continuation (within ~41 deg of straight).
        let cos_bend = crate::geom2d::dot(a.out_dir, b.out_dir).clamp(-1.0, 1.0);
        if cos_bend > -0.75 {
            continue;
        }

        let ci_a = a.corridor_idx;
        let ci_b = b.corridor_idx;
        let sa = if a.at_start { s0_arr[ci_a] } else { s1_arr[ci_a] };
        let sb = if b.at_start { s0_arr[ci_b] } else { s1_arr[ci_b] };
        let avail_a = (s1_arr[ci_a] - s0_arr[ci_a]).max(0.0);
        let avail_b = (s1_arr[ci_b] - s0_arr[ci_b]).max(0.0);
        // Lateral parity: if both legs start at the cluster (or both end at it), their corridor
        // tangents point in opposite directions across the joint, so left <-> right MUST swap!
        let swap_lr = a.at_start == b.at_start;

        // --- 2a. Carriageway mouth parity ---
        let wa_l = sections[ci_a].carriageway_half_left_at(sa);
        let wa_r = sections[ci_a].carriageway_half_right_at(sa);
        let wb_l = sections[ci_b].carriageway_half_left_at(sb);
        let wb_r = sections[ci_b].carriageway_half_right_at(sb);
        let (wb_in_a_l, wb_in_a_r) = if swap_lr { (wb_r, wb_l) } else { (wb_l, wb_r) };
        let (wa_in_b_l, wa_in_b_r) = if swap_lr { (wa_r, wa_l) } else { (wa_l, wa_r) };
        let carr_diff = (wa_l - wb_in_a_l).abs().max((wa_r - wb_in_a_r).abs());

        if carr_diff > 0.015 {
            let tot_a = wa_l + wa_r;
            let tot_b = wb_l + wb_r;
            let pick_a = if ca.is_switchback != cb.is_switchback {
                !ca.is_switchback
            } else if avail_a <= 0.04 && avail_b > 0.04 {
                false
            } else if avail_b <= 0.04 && avail_a > 0.04 {
                true
            } else if (tot_a - tot_b).abs() > 1e-4 {
                tot_a > tot_b
            } else if (avail_a - avail_b).abs() > 1e-3 {
                avail_a >= avail_b
            } else {
                ca.id <= cb.id
            };
            let (chosen_leg, target_l, target_r, cur_l, cur_r, avail) = if pick_a {
                (a, wb_in_a_l, wb_in_a_r, wa_l, wa_r, avail_a)
            } else {
                (b, wa_in_b_l, wa_in_b_r, wb_l, wb_r, avail_b)
            };
            if avail > 1e-3 {
                let speed = sections[chosen_leg.corridor_idx].speed_limit_mps;
                let rule_len = rb.taper_lane_reduction(speed, carr_diff)?;
                let desired = rule_len.min(avail * 0.50).max(avail.min(curb_h * 4.0));
                let req = CarrEndReq {
                    active: true,
                    delta_l: target_l - cur_l,
                    delta_r: target_r - cur_r,
                    desired_len: desired,
                };
                if chosen_leg.at_start {
                    carr_start[chosen_leg.corridor_idx] = req;
                } else {
                    carr_end[chosen_leg.corridor_idx] = req;
                }
            }
        }

        // --- 2b. Sidewalk & rural verge mouth parity (independent left & right sides!) ---
        let wka_l = sections[ci_a].walk_left_at(sa);
        let wka_r = sections[ci_a].walk_right_at(sa);
        let wkb_l = sections[ci_b].walk_left_at(sb);
        let wkb_r = sections[ci_b].walk_right_at(sb);
        let vga_l = sections[ci_a].verge_left_at(sa);
        let vga_r = sections[ci_a].verge_right_at(sa);
        let vgb_l = sections[ci_b].verge_left_at(sb);
        let vgb_r = sections[ci_b].verge_right_at(sb);

        let (wkb_in_a_l, wkb_in_a_r) = if swap_lr { (wkb_r, wkb_l) } else { (wkb_l, wkb_r) };
        let (vgb_in_a_l, vgb_in_a_r) = if swap_lr { (vgb_r, vgb_l) } else { (vgb_l, vgb_r) };

        let apply_side_walk = |is_a_left: bool,
                               va: f64,
                               vb: f64,
                               is_verge: bool,
                               ws: &mut [WalkEndReq],
                               we: &mut [WalkEndReq]| {
            let diff = (va - vb).abs();
            if diff <= 0.02 {
                return;
            }
            let b_is_left = if swap_lr { !is_a_left } else { is_a_left };
            let pick_a = if avail_a <= 0.04 && avail_b > 0.04 {
                false
            } else if avail_b <= 0.04 && avail_a > 0.04 {
                true
            } else {
                va >= vb
            };
            let (chosen_leg, chosen_is_left, delta, avail) = if pick_a {
                (a, is_a_left, vb - va, avail_a)
            } else {
                (b, b_is_left, va - vb, avail_b)
            };
            if avail <= 1e-3 {
                return;
            }
            let rule_len = bulbout_trans
                .length_for_widening(diff)
                .max(diff * 2.0)
                .max(curb_h * 4.0);
            let desired = rule_len.min(avail * 0.50).max(avail.min(curb_h * 4.0));
            let slot = if chosen_leg.at_start {
                &mut ws[chosen_leg.corridor_idx]
            } else {
                &mut we[chosen_leg.corridor_idx]
            };
            slot.active = true;
            slot.desired_len = slot.desired_len.max(desired);
            match (is_verge, chosen_is_left) {
                (false, true) => slot.dw_l = delta,
                (false, false) => slot.dw_r = delta,
                (true, true) => slot.dv_l = delta,
                (true, false) => slot.dv_r = delta,
            }
        };

        apply_side_walk(true, wka_l, wkb_in_a_l, false, &mut walk_start, &mut walk_end);
        apply_side_walk(false, wka_r, wkb_in_a_r, false, &mut walk_start, &mut walk_end);
        apply_side_walk(true, vga_l, vgb_in_a_l, true, &mut walk_start, &mut walk_end);
        apply_side_walk(false, vga_r, vgb_in_a_r, true, &mut walk_start, &mut walk_end);
    }

    // 3. Emit non-overlapping start and end tapers anchored strictly to `[s0, s0 + l_start]`
    //    and `[s1 - l_end, s1]` with `start_end <= end_start` guaranteed on every corridor!
    for ci in 0..n {
        let s0 = s0_arr[ci];
        let s1 = s1_arr[ci];
        let avail = (s1 - s0).max(0.0);
        if avail <= 1e-4 {
            continue;
        }
        let cs = carr_start[ci];
        let ce = carr_end[ci];
        if cs.active || ce.active {
            let mut l_s = if cs.active { cs.desired_len.min(avail) } else { 0.0 };
            let mut l_e = if ce.active { ce.desired_len.min(avail) } else { 0.0 };
            if cs.active && ce.active && l_s + l_e > avail {
                let k = avail / (l_s + l_e).max(1e-6);
                l_s *= k;
                l_e *= k;
            }
            if cs.active {
                let s_end = (s0 + l_s).min(s1).max(s0 + 1e-4);
                sections[ci].tapers.push(TaperSpan {
                    kind: TaperKind::WidthChange,
                    s_start: s0,
                    s_end,
                    delta_left_m: cs.delta_l,
                    delta_right_m: cs.delta_r,
                    expanding: false,
                    pocket_role: None,
                    merge_priority: MergePriority::ZipperAlternate,
                    is_bulbout: false,
                });
            }
            if ce.active {
                let s_start = (s1 - l_e).max(s0).min(s1 - 1e-4);
                sections[ci].tapers.push(TaperSpan {
                    kind: TaperKind::WidthChange,
                    s_start,
                    s_end: s1,
                    delta_left_m: ce.delta_l,
                    delta_right_m: ce.delta_r,
                    expanding: true,
                    pocket_role: None,
                    merge_priority: MergePriority::ZipperAlternate,
                    is_bulbout: false,
                });
            }
        }

        let ws = walk_start[ci];
        let we = walk_end[ci];
        if ws.active || we.active {
            let mut l_s = if ws.active { ws.desired_len.min(avail) } else { 0.0 };
            let mut l_e = if we.active { we.desired_len.min(avail) } else { 0.0 };
            if ws.active && we.active && l_s + l_e > avail {
                let k = avail / (l_s + l_e).max(1e-6);
                l_s *= k;
                l_e *= k;
            }
            if ws.active {
                let s_end = (s0 + l_s).min(s1).max(s0 + 1e-4);
                sections[ci].walk_tapers.push(WalkTaperSpan {
                    s_start: s0,
                    s_end,
                    delta_walk_left_m: ws.dw_l,
                    delta_walk_right_m: ws.dw_r,
                    delta_verge_left_m: ws.dv_l,
                    delta_verge_right_m: ws.dv_r,
                    expanding: false,
                    is_bulbout: false,
                });
            }
            if we.active {
                let s_start = (s1 - l_e).max(s0).min(s1 - 1e-4);
                sections[ci].walk_tapers.push(WalkTaperSpan {
                    s_start,
                    s_end: s1,
                    delta_walk_left_m: we.dw_l,
                    delta_walk_right_m: we.dw_r,
                    delta_verge_left_m: we.dv_l,
                    delta_verge_right_m: we.dv_r,
                    expanding: true,
                    is_bulbout: false,
                });
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::build_world_hardset_network;
    use crate::network::clean_network;

    #[test]
    fn surveyed_frontages_match_road_walk_and_curb_meshes_in_all_rulebooks() {
        use crate::heights::FlatElevation;
        use crate::ingest::{GlobalFrame, SourceNetwork, SourceWay};
        use crate::{StreetscapeBuildOptions, StreetscapeWorld, SurfaceKind};

        for id in ["us-ca-sf", "jp-tokyo", "nl-amsterdam", "un-vienna-baseline"] {
            let rb = Rulebook::bundled(id).unwrap();
            let mut src = SourceNetwork::empty("walk", id, GlobalFrame::at_lat_lon(0.0, 0.0, 1.0));
            let mut way = SourceWay::simple("a", "A", "residential", vec![[8.0, 64.0], [120.0, 64.0]]);
            way.lanes = Some(2);
            let left = rb.sidewalk_width_commercial().unwrap();
            let right = rb.sidewalk_throughway_min().unwrap();
            let curb = rb.curb_height().unwrap();
            way.sidewalk_left_m = Some(left);
            way.sidewalk_right_m = Some(right);
            src.ways.push(way);
            let legacy = build_sections(&clean_network(&src, &rb).unwrap(), &rb).unwrap();
            let nominal = legacy[0].carriage_left_m + legacy[0].carriage_right_m;
            for width in [nominal - curb / 4.0, nominal + curb / 4.0] {
                src.ways[0].width_m = Some(width);
                let world = StreetscapeWorld::build_with_build_options(
                    &src, &rb, &FlatElevation(0.0),
                    StreetscapeBuildOptions { surveyed_frontages: true, ..Default::default() },
                ).unwrap();
                let sec = &world.sections[0];
                let half = width * 0.5;
                assert!((sec.carriage_left_m - half).abs() < 1e-8, "{id} {width}");
                assert!((sec.carriage_right_m - half).abs() < 1e-8);
                assert!((sec.walk_left_m + sec.kerb_width_left_m - left).abs() < 1e-8);
                assert!((sec.walk_right_m + sec.kerb_width_right_m - right).abs() < 1e-8);
                let mesh = &world.meshes.tiles[&(0, 0)];
                let flow = world.heights.road_lift_m - world.heights.gutter_depth_m;
                let top = flow + curb;
                for (side, walk) in [(-1.0, left), (1.0, right)] {
                    let face = 64.0 + side * half;
                    let back = face + side * walk;
                    let y = top + rb.sidewalk_cross_slope().unwrap() * walk;
                    for (kind, z, height) in [
                        (SurfaceKind::CurbFace, face, flow),
                        (SurfaceKind::CurbFace, face, top),
                        (SurfaceKind::Sidewalk, back, y),
                    ] {
                        // Geometry is snapped to a millimetre before packing into f32.
                        assert!(mesh.positions.iter().zip(&mesh.semantics).any(|(p, sem)| {
                            sem.surface_kind == kind as u8
                                && (p[2] as f64 - z).abs() < 0.001
                                && (p[1] as f64 - height).abs() < 0.001
                        }), "{id} {kind:?} missing z={z} y={height}");
                    }
                }
            }
            src.ways[0].sidewalk_left_m = Some(0.0);
            src.ways[0].sidewalk_right_m = None;
            let net = clean_network(&src, &rb).unwrap();
            let sec = &build_sections_with_frontages(&net, &rb, true).unwrap()[0];
            assert_eq!(sec.walk_left_m, 0.0);
            let width = rb.sidewalk_width_residential().unwrap();
            let expected = if id == "us-ca-sf" { width - curb } else { width };
            assert!((sec.walk_right_m - expected).abs() < 1e-8);
        }
    }

    #[test]
    fn rht_and_lht_mirror_lane_directions_automatically() {
        let src_sf = build_world_hardset_network("lane-split-1to2-turn-pocket").unwrap();
        let rb_sf = Rulebook::bundled("us-ca-sf").unwrap();
        let sec_sf = build_sections(&clean_network(&src_sf, &rb_sf).unwrap(), &rb_sf).unwrap();

        let src_jp = build_world_hardset_network("tokyo-shinjuku-lht-arterial").unwrap();
        let rb_jp = Rulebook::bundled("jp-tokyo").unwrap();
        let sec_jp = build_sections(&clean_network(&src_jp, &rb_jp).unwrap(), &rb_jp).unwrap();

        let sf_pos: Vec<_> = sec_sf[0].strips.iter().filter(|s| s.kind.is_drivable_motor_lane() && s.center_u() > 0.0).collect();
        let jp_pos: Vec<_> = sec_jp[0].strips.iter().filter(|s| s.kind.is_drivable_motor_lane() && s.center_u() > 0.0).collect();
        assert!(sf_pos.iter().all(|s| s.direction == 1), "RHT right side must carry +1 forward travel");
        assert!(jp_pos.iter().all(|s| s.direction == -1), "LHT right side must carry -1 opposite travel");
    }

    #[test]
    fn lane_drop_and_turn_pocket_generate_ruled_tapers_from_rulebook() {
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let src_drop = build_world_hardset_network("lane-drop-2to1-zipper-merge").unwrap();
        let sec_drop = build_sections(&clean_network(&src_drop, &rb).unwrap(), &rb).unwrap();
        assert!(sec_drop.iter().any(|s| s.tapers.iter().any(|t| t.kind == TaperKind::Drop2To1)));

        let src_split = build_world_hardset_network("lane-split-1to2-turn-pocket").unwrap();
        let sec_split = build_sections(&clean_network(&src_split, &rb).unwrap(), &rb).unwrap();
        assert!(sec_split.iter().any(|s| s.tapers.iter().any(|t| t.kind == TaperKind::TurnPocket)));
    }
}
