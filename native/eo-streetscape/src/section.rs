//! S2 Parametric Cross-Sections & Ruled Tapers.
//!
//! Builds an ordered strip stack from centerline outward (Left and Right) strictly
//! from Survey > OSM tags > `Rulebook` — ZERO street-dimension literals in Rust!
//! Mirrors lane order, travel directions, turn pockets, shoulders, and parking
//! polarity automatically via `rulebook.driving_side()` (`DrivingSide::Right` vs `Left`).

use crate::geom2d::{
    BBoxItem, P2, SpatialIndex2D, arc_lengths, bbox, dot, intersect_lines, point_in_polygon,
    polyline_length, right_normal, sample_polyline, sub,
};
use crate::ingest::{ParkingSideHint, SourceOneway, TaperHintKind};
use crate::network::{CleanedNetwork, Corridor, LevelKind};
use anyhow::Result;
use eo_data::standards::{DrivingSide, Rulebook};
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
    Alley,
    Ramp,
    BridgeDeck,
    TunnelBore,
    Stairway,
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
                | StripKind::Alley
                | StripKind::Ramp
                | StripKind::BridgeDeck
                | StripKind::TunnelBore
        )
    }

    pub fn is_drivable_motor_lane(self) -> bool {
        matches!(
            self,
            StripKind::Travel
                | StripKind::TurnOnly
                | StripKind::BusOnly
                | StripKind::SharedStreet
                | StripKind::Alley
                | StripKind::Ramp
                | StripKind::BridgeDeck
                | StripKind::TunnelBore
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
}

impl StripSpec {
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
    /// Extra half-width added on the left side (`-u`) at full expansion.
    pub delta_left_m: f64,
    /// Extra half-width added on the right side (`+u`) at full expansion.
    pub delta_right_m: f64,
    /// True if expanding (`0 -> delta`) as `s` increases; false if narrowing (`delta -> 0`).
    pub expanding: bool,
    pub pocket_role: Option<LaneRole>,
    pub merge_priority: MergePriority,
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

/// Recorded pinch where real-world building clearance is tighter than the rulebook minimum.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SectionConflict {
    pub corridor_id: u64,
    pub side: i8,
    pub required_m: f64,
    pub available_m: f64,
    pub reason: String,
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
    /// Signed lateral shift (`+` right, `-` left) applied by the Building-Envelope Corridor Solver.
    #[serde(default)]
    pub center_shift_u: f64,
    /// Measured clearance from corridor centerline to nearest left/right building facade, if any.
    #[serde(default)]
    pub building_clear_left_m: Option<f64>,
    #[serde(default)]
    pub building_clear_right_m: Option<f64>,
    /// Explicit conflicts recorded when real-world building envelopes are tighter than minimums.
    #[serde(default)]
    pub conflicts: Vec<SectionConflict>,
}

impl CorridorSection {
    pub fn carriageway_half_left_at(&self, s: f64) -> f64 {
        let mut h = self.carriage_left_m;
        for t in &self.tapers {
            h += t.delta_left_m * t.factor_at(s);
        }
        h
    }

    pub fn carriageway_half_right_at(&self, s: f64) -> f64 {
        let mut h = self.carriage_right_m;
        for t in &self.tapers {
            h += t.delta_right_m * t.factor_at(s);
        }
        h
    }

    pub fn total_half_left_at(&self, s: f64) -> f64 {
        self.carriageway_half_left_at(s) + self.kerb_width_left_m + self.walk_left_m + self.verge_left_m
    }

    pub fn total_half_right_at(&self, s: f64) -> f64 {
        self.carriageway_half_right_at(s) + self.kerb_width_right_m + self.walk_right_m + self.verge_right_m
    }

    /// Maximum carriageway half-width (used by S3 junction setback calculations).
    pub fn max_carriage_half(&self) -> f64 {
        let dl: f64 = self.tapers.iter().map(|t| t.delta_left_m).sum();
        let dr: f64 = self.tapers.iter().map(|t| t.delta_right_m).sum();
        (self.carriage_left_m + dl).max(self.carriage_right_m + dr)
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

fn sidewalk_width_for_class(c: &Corridor, rb: &Rulebook) -> Result<f64> {
    if c.kerb_free || c.rural_verge_ditch || c.is_motorway_or_ramp() {
        return Ok(0.0);
    }
    match c.highway.as_str() {
        "primary" | "secondary" => rb.sidewalk_width_commercial(),
        "tertiary" | "residential" | "unclassified" => rb.sidewalk_width_residential(),
        "service" | "living_street" => rb.sidewalk_width_alley(),
        _ => rb.sidewalk_width_industrial(),
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct BuildingClearance {
    hard_left: Option<f64>,
    hard_right: Option<f64>,
    med_left: Option<f64>,
    med_right: Option<f64>,
}

/// Measure strictly-local signed left (`-rn`) and right (`+rn`) building facade clearances
/// along a ground corridor within bounded query radius `max_probe_m` (super-tile deterministic).
fn measure_corridor_building_clearance(
    pts: &[P2],
    tree: &SpatialIndex2D,
    buildings: &[Vec<P2>],
    max_probe_m: f64,
) -> BuildingClearance {
    let total_len = polyline_length(pts);
    if pts.len() < 2 || total_len < 0.2 {
        return BuildingClearance::default();
    }
    let cum = arc_lengths(pts);
    let end_guard = 0.5_f64.min(total_len * 0.08);
    let span = (total_len - 2.0 * end_guard).max(0.0);
    let n_samples = if span < 1.0 {
        1
    } else {
        ((span / 2.5).ceil() as usize + 1).clamp(2, 48)
    };

    let mut left_hits: Vec<f64> = Vec::new();
    let mut right_hits: Vec<f64> = Vec::new();
    let mut hard_l = f64::INFINITY;
    let mut hard_r = f64::INFINITY;

    for si in 0..n_samples {
        let s = if n_samples == 1 {
            total_len * 0.5
        } else {
            end_guard + span * (si as f64 / (n_samples - 1) as f64)
        };
        let (p, dir) = sample_polyline(pts, &cum, s);
        let rn = right_normal(dir);
        let qmn = [p[0] - max_probe_m, p[1] - max_probe_m];
        let qmx = [p[0] + max_probe_m, p[1] + max_probe_m];

        let mut st_l = f64::INFINITY;
        let mut st_r = f64::INFINITY;
        for bi in tree.query_aabb(qmn, qmx) {
            let ring = &buildings[bi];
            if ring.len() < 3 || point_in_polygon(p, ring) {
                continue;
            }
            for ei in 0..ring.len() {
                let e0 = ring[ei];
                let e1 = ring[(ei + 1) % ring.len()];
                if let Some((_, u, tb)) = intersect_lines(p, rn, e0, sub(e1, e0)) {
                    if (-1e-6..=1.0 + 1e-6).contains(&tb) && u.abs() <= max_probe_m {
                        if u < 0.0 {
                            st_l = st_l.min(-u);
                        } else if u > 0.0 {
                            st_r = st_r.min(u);
                        }
                    }
                }
                // Catch acute building corners projecting between sample stations.
                let dp = sub(e0, p);
                if dot(dp, dir).abs() <= 1.35 {
                    let u = dot(dp, rn);
                    if u.abs() <= max_probe_m {
                        if u < 0.0 {
                            st_l = st_l.min(-u);
                        } else if u > 0.0 {
                            st_r = st_r.min(u);
                        }
                    }
                }
            }
        }
        if st_l.is_finite() {
            hard_l = hard_l.min(st_l);
            left_hits.push(st_l);
        }
        if st_r.is_finite() {
            hard_r = hard_r.min(st_r);
            right_hits.push(st_r);
        }
    }

    let median = |v: &mut Vec<f64>| -> Option<f64> {
        if v.is_empty() {
            return None;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        Some(v[v.len() / 2])
    };
    BuildingClearance {
        hard_left: hard_l.is_finite().then_some(hard_l),
        hard_right: hard_r.is_finite().then_some(hard_r),
        med_left: median(&mut left_hits),
        med_right: median(&mut right_hits),
    }
}

/// Remove strips matching `pred` on one side (`is_right`: true => `u >= pivot`, false => `u <= pivot`)
/// and shift outer strips on that side smoothly inward to close the removed width.
fn drop_side_strips(strips: &mut Vec<StripSpec>, pivot: f64, is_right: bool, kind: StripKind) -> f64 {
    let mut removed_w = 0.0;
    let mut kept = Vec::with_capacity(strips.len());
    // Process from inside outward so outer strips shift inward by cumulative removed width.
    strips.sort_by(|a, b| {
        let da = (a.center_u() - pivot).abs();
        let db = (b.center_u() - pivot).abs();
        da.total_cmp(&db)
    });
    for mut s in strips.drain(..) {
        let on_side = if is_right {
            s.center_u() >= pivot - 1e-6
        } else {
            s.center_u() <= pivot + 1e-6
        };
        if on_side && s.kind == kind {
            removed_w += s.width();
        } else {
            if on_side && removed_w > 0.0 {
                if is_right {
                    s.u_lo -= removed_w;
                    s.u_hi -= removed_w;
                } else {
                    s.u_lo += removed_w;
                    s.u_hi += removed_w;
                }
            }
            kept.push(s);
        }
    }
    *strips = kept;
    removed_w
}

/// Scale all carriageway strips on one side of `pivot` by `factor` (in `(0, 1.5]`) around `pivot`.
fn scale_side_strips(strips: &mut [StripSpec], pivot: f64, is_right: bool, factor: f64) {
    for s in strips.iter_mut() {
        if !s.kind.is_carriageway() {
            continue;
        }
        let on_side = if is_right {
            s.u_lo >= pivot - 1e-5
        } else {
            s.u_hi <= pivot + 1e-5
        };
        if on_side {
            s.u_lo = pivot + (s.u_lo - pivot) * factor;
            s.u_hi = pivot + (s.u_hi - pivot) * factor;
        } else if s.u_lo < pivot && s.u_hi > pivot {
            // Strip straddling the pivot (e.g. centered single lane or median): scale only the side's portion.
            if is_right {
                s.u_hi = pivot + (s.u_hi - pivot) * factor;
            } else {
                s.u_lo = pivot + (s.u_lo - pivot) * factor;
            }
        }
    }
}

/// Build S2 parametric cross-sections for every corridor in `net` using `rulebook`
/// (zero street-dimension literals in Rust; all values read via `Rulebook`).
pub fn build_sections(net: &CleanedNetwork, rb: &Rulebook) -> Result<Vec<CorridorSection>> {
    build_sections_with_buildings(net, &[], rb)
}

/// Build S2 parametric cross-sections fitted to local `buildings` envelopes (D3 priority ladder).
pub fn build_sections_with_buildings(
    net: &CleanedNetwork,
    buildings: &[Vec<P2>],
    rb: &Rulebook,
) -> Result<Vec<CorridorSection>> {
    let side = rb.driving_side();
    let lane_parking_w = rb.parking_parallel_width()?;
    let bike_w = rb.bike_lane_width_min()?;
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
    let turn_taper_m = rb.taper_turn_bay_urban()?;
    let turn_storage_m = rb.turn_storage_min()?;
    let transit_w = rb.lane_width_transit()?;
    let veh_max_w = rb.vehicle_width_max()?;
    let max_frontage_ext = rb.sidewalk_width_commercial()? * 4.5;
    let bldg_probe_m = (rb.sidewalk_width_commercial()? * 7.0).max(26.0);

    let bldg_tree = if !buildings.is_empty() {
        let items: Vec<BBoxItem> = buildings
            .iter()
            .enumerate()
            .filter(|(_, r)| r.len() >= 3)
            .map(|(id, r)| {
                let (min, max) = bbox(r);
                BBoxItem { id, min, max }
            })
            .collect();
        Some(SpatialIndex2D::bulk_load(items))
    } else {
        None
    };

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
                center_shift_u: 0.0,
                building_clear_left_m: None,
                building_clear_right_m: None,
                conflicts: Vec::new(),
            });
            continue;
        }

        let lw = lane_width_for_class(&c.highway, rb)?;
        let (fwd_n, bwd_n) = match c.oneway {
            SourceOneway::Forward => (c.lanes.or(c.lanes_forward).unwrap_or(1).max(1), 0),
            SourceOneway::Reverse => (0, c.lanes.or(c.lanes_backward).unwrap_or(1).max(1)),
            SourceOneway::Both => {
                let total = c.lanes.unwrap_or(2).max(2);
                let f = c.lanes_forward.unwrap_or(total / 2).max(1);
                let b = c.lanes_backward.unwrap_or(total.saturating_sub(f)).max(1);
                (f, b)
            }
        };

        let travel_kind = match c.level_kind {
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
        };

        let median_w = c.divided_median_m.max(0.0);
        let mut cursor_r = median_w * 0.5;
        let mut cursor_l = -median_w * 0.5;

        if median_w > 0.05 {
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Median,
                role: None,
                direction: 0,
                u_lo: cursor_l,
                u_hi: cursor_r,
                parking_hint: ParkingSideHint::None,
            });
            ord += 1;
        }

        // In RHT (+1): forward (+1) traffic uses right side (+u), backward (-1) uses left side (-u).
        // In LHT (-1): forward (+1) traffic uses left side (-u), backward (-1) uses right side (+u)!
        let (right_n, right_dir, left_n, left_dir) = match side {
            DrivingSide::Right => (fwd_n, 1i8, bwd_n, -1i8),
            DrivingSide::Left => (bwd_n, -1i8, fwd_n, 1i8),
        };

        // Handle one-way streets centered symmetrically around u=0.
        if c.oneway != SourceOneway::Both {
            let n_lanes = (fwd_n + bwd_n).max(1);
            let dir = if c.oneway == SourceOneway::Forward { 1i8 } else { -1i8 };
            let total_w = n_lanes as f64 * lw;
            let mut u = -total_w * 0.5;
            for k in 0..n_lanes {
                let is_curb_lane = match (side, dir) {
                    (DrivingSide::Right, 1) | (DrivingSide::Left, -1) => k + 1 == n_lanes,
                    _ => k == 0,
                };
                let (kind, role, w) = if c.bus_lane && is_curb_lane && n_lanes >= 2 {
                    (StripKind::BusOnly, LaneRole::BusOnly, transit_w)
                } else {
                    (travel_kind, LaneRole::AllMovements, lw)
                };
                strips.push(StripSpec {
                    ordinal: ord,
                    kind,
                    role: Some(role),
                    direction: dir,
                    u_lo: u,
                    u_hi: u + w,
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                u += w;
            }
            cursor_l = -total_w * 0.5;
            cursor_r = u;
        } else {
            // Two-way: build right-side (+u) lanes from median outward, then left-side (-u) outward.
            for k in 0..right_n {
                let is_outer = k + 1 == right_n;
                let (kind, role, w) = if c.bus_lane && is_outer && right_n >= 2 {
                    (StripKind::BusOnly, LaneRole::BusOnly, transit_w)
                } else if right_n >= 2 && k == 0 {
                    (travel_kind, LaneRole::ThroughLeft, lw)
                } else if right_n >= 2 && is_outer {
                    (travel_kind, LaneRole::ThroughRight, lw)
                } else {
                    (travel_kind, LaneRole::AllMovements, lw)
                };
                strips.push(StripSpec {
                    ordinal: ord,
                    kind,
                    role: Some(role),
                    direction: right_dir,
                    u_lo: cursor_r,
                    u_hi: cursor_r + w,
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                cursor_r += w;
            }
            for k in 0..left_n {
                let is_outer = k + 1 == left_n;
                let (kind, role, w) = if c.bus_lane && is_outer && left_n >= 2 {
                    (StripKind::BusOnly, LaneRole::BusOnly, transit_w)
                } else if left_n >= 2 && k == 0 {
                    (travel_kind, LaneRole::ThroughLeft, lw)
                } else if left_n >= 2 && is_outer {
                    (travel_kind, LaneRole::ThroughRight, lw)
                } else {
                    (travel_kind, LaneRole::AllMovements, lw)
                };
                strips.push(StripSpec {
                    ordinal: ord,
                    kind,
                    role: Some(role),
                    direction: left_dir,
                    u_lo: cursor_l - w,
                    u_hi: cursor_l,
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                cursor_l -= w;
            }
        }

        // Add bike lanes + buffers (on-carriageway or separated Class IV / CROW tracks).
        let (bw, buf_w) = if c.bike_separated { (bike_sep_w, bike_buf_w) } else { (bike_w, 0.0) };
        if c.bike_right {
            if buf_w > 0.0 {
                strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::BikeBuffer,
                    role: None,
                    direction: 0,
                    u_lo: cursor_r,
                    u_hi: cursor_r + buf_w,
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                cursor_r += buf_w;
            }
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::BikeOnly,
                role: Some(LaneRole::BikeOnly),
                direction: right_dir,
                u_lo: cursor_r,
                u_hi: cursor_r + bw,
                parking_hint: ParkingSideHint::None,
            });
            ord += 1;
            cursor_r += bw;
        }
        if c.bike_left {
            if buf_w > 0.0 {
                strips.push(StripSpec {
                    ordinal: ord,
                    kind: StripKind::BikeBuffer,
                    role: None,
                    direction: 0,
                    u_lo: cursor_l - buf_w,
                    u_hi: cursor_l,
                    parking_hint: ParkingSideHint::None,
                });
                ord += 1;
                cursor_l -= buf_w;
            }
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::BikeOnly,
                role: Some(LaneRole::BikeOnly),
                direction: left_dir,
                u_lo: cursor_l - bw,
                u_hi: cursor_l,
                parking_hint: ParkingSideHint::None,
            });
            ord += 1;
            cursor_l -= bw;
        }

        // Add curbside parking strips (never on motorways, bridges, tunnels, or rural ditches).
        let allow_parking = c.level_kind == LevelKind::Ground
            && !c.is_motorway_or_ramp()
            && !c.rural_verge_ditch
            && !c.roundabout;
        if allow_parking && c.parking_right != ParkingSideHint::None {
            let pw = match c.parking_right {
                ParkingSideHint::Parallel | ParkingSideHint::LoadingZone => lane_parking_w,
                ParkingSideHint::Angled45 | ParkingSideHint::Angled60 | ParkingSideHint::Perpendicular90 => {
                    rb.parking_offstreet_stall()?.1
                }
                ParkingSideHint::None => 0.0,
            };
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Parking,
                role: None,
                direction: right_dir,
                u_lo: cursor_r,
                u_hi: cursor_r + pw,
                parking_hint: c.parking_right,
            });
            ord += 1;
            cursor_r += pw;
        }
        if allow_parking && c.parking_left != ParkingSideHint::None {
            let pw = match c.parking_left {
                ParkingSideHint::Parallel | ParkingSideHint::LoadingZone => lane_parking_w,
                ParkingSideHint::Angled45 | ParkingSideHint::Angled60 | ParkingSideHint::Perpendicular90 => {
                    rb.parking_offstreet_stall()?.1
                }
                ParkingSideHint::None => 0.0,
            };
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Parking,
                role: None,
                direction: left_dir,
                u_lo: cursor_l - pw,
                u_hi: cursor_l,
                parking_hint: c.parking_left,
            });
            ord += 1;
            cursor_l -= pw;
        }

        // Emergency shoulders on highways, ramps, and rural roads.
        if c.is_motorway_or_ramp() || c.rural_verge_ditch {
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
            });
            ord += 1;
            cursor_l -= sh_l;
        }

        // Gutter pan on curbed streets.
        let has_kerb = !c.kerb_free && !c.rural_verge_ditch && !c.shared_plaza && !c.is_motorway_or_ramp();
        if has_kerb {
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Gutter,
                role: None,
                direction: 0,
                u_lo: cursor_r,
                u_hi: cursor_r + gutter_w,
                parking_hint: ParkingSideHint::None,
            });
            ord += 1;
            cursor_r += gutter_w;
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Gutter,
                role: None,
                direction: 0,
                u_lo: cursor_l - gutter_w,
                u_hi: cursor_l,
                parking_hint: ParkingSideHint::None,
            });
            ord += 1;
            cursor_l -= gutter_w;
        }

        // Honor explicit surveyed `width_override_m` before building-envelope fitting.
        if let Some(wm) = c.width_override_m.filter(|v| v.is_finite() && *v > veh_max_w) {
            let mut cur_cw = cursor_r - cursor_l;
            if wm < cur_cw - 0.15 {
                // Drop optional curbside parking symmetrically first if over surveyed width.
                if cur_cw - wm > lane_parking_w * 0.5 {
                    let dr = drop_side_strips(&mut strips, 0.0, true, StripKind::Parking);
                    cursor_r -= dr;
                    let dl = drop_side_strips(&mut strips, 0.0, false, StripKind::Parking);
                    cursor_l += dl;
                    cur_cw = cursor_r - cursor_l;
                }
                if cur_cw > wm + 0.15 {
                    let factor = (wm / cur_cw).clamp(0.55, 1.0);
                    scale_side_strips(&mut strips, 0.0, true, factor);
                    scale_side_strips(&mut strips, 0.0, false, factor);
                    cursor_r *= factor;
                    cursor_l *= factor;
                }
            } else if wm > cur_cw + 0.25 {
                let factor = (wm / cur_cw).clamp(1.0, 1.45);
                scale_side_strips(&mut strips, 0.0, true, factor);
                scale_side_strips(&mut strips, 0.0, false, factor);
                cursor_r *= factor;
                cursor_l *= factor;
            }
        }

        let mut center_shift_u = 0.0;
        let mut conflicts: Vec<SectionConflict> = Vec::new();
        let default_sw = if has_kerb { sidewalk_width_for_class(c, rb)? } else { 0.0 };
        let mut sw_l = if has_kerb { c.sidewalk_left_m.unwrap_or(default_sw) } else { 0.0 };
        let mut sw_r = if has_kerb { c.sidewalk_right_m.unwrap_or(default_sw) } else { 0.0 };
        let kerb_w = if has_kerb { curb_h } else { 0.0 };

        // Building-Envelope Corridor Solver (D3 priority ladder, strictly local & deterministic).
        let bldg_clear = if let Some(ref tree) = bldg_tree {
            if c.level_kind == LevelKind::Ground && !c.is_motorway_or_ramp() {
                measure_corridor_building_clearance(&c.points, tree, buildings, bldg_probe_m)
            } else {
                BuildingClearance::default()
            }
        } else {
            BuildingClearance::default()
        };

        let wall_margin = 0.14;
        let lim_l = bldg_clear.hard_left.map(|d| (d - wall_margin).max(0.0));
        let lim_r = bldg_clear.hard_right.map(|d| (d - wall_margin).max(0.0));

        if lim_l.is_some() || lim_r.is_some() {
            let cw_l0 = -cursor_l;
            let cw_r0 = cursor_r;
            let need_l = cw_l0 + kerb_w + sw_l;
            let need_r = cw_r0 + kerb_w + sw_r;

            // Priority 1: Bounded lateral shift toward the side with slack, always keeping u=0 inside asphalt.
            let max_shift_cap = (lw * 0.65).min(2.0);
            let max_shift_right = (cw_l0 - 0.35).max(0.0).min(max_shift_cap);
            let max_shift_left = (cw_r0 - 0.35).max(0.0).min(max_shift_cap);
            if let Some(ll) = lim_l {
                if ll < need_l {
                    let slack_r = lim_r.map_or(max_shift_right, |lr| (lr - need_r).max(0.0));
                    let s = (need_l - ll).min(slack_r).min(max_shift_right);
                    if s > 0.02 {
                        center_shift_u = s;
                    }
                }
            }
            if center_shift_u == 0.0 {
                if let Some(lr) = lim_r {
                    if lr < need_r {
                        let slack_l = lim_l.map_or(max_shift_left, |ll| (ll - need_l).max(0.0));
                        let s = (need_r - lr).min(slack_l).min(max_shift_left);
                        if s > 0.02 {
                            center_shift_u = -s;
                        }
                    }
                }
            }
            if center_shift_u != 0.0 {
                for s in &mut strips {
                    s.u_lo += center_shift_u;
                    s.u_hi += center_shift_u;
                }
                cursor_l += center_shift_u;
                cursor_r += center_shift_u;
            }

            // Priority 2: Trim each tight side independently (drop parking -> trim sidewalk sub-zones
            // -> narrow lanes toward vehicle_width_max -> record conflict if still tight).
            for is_right in [false, true] {
                let Some(lim) = (if is_right { lim_r } else { lim_l }) else {
                    continue;
                };
                let cw_side = |cl: f64, cr: f64| if is_right { cr } else { -cl };
                let sw_side = if is_right { &mut sw_r } else { &mut sw_l };

                // 2a. Drop optional curbside parking on the tight side.
                if cw_side(cursor_l, cursor_r) + kerb_w + *sw_side > lim {
                    let dropped = drop_side_strips(&mut strips, center_shift_u, is_right, StripKind::Parking);
                    if is_right {
                        cursor_r = (cursor_r - dropped).max(center_shift_u + 0.35);
                    } else {
                        cursor_l = (cursor_l + dropped).min(center_shift_u - 0.35);
                    }
                }
                // 2b. Drop optional bike buffer if still tight.
                if cw_side(cursor_l, cursor_r) + kerb_w + *sw_side > lim {
                    let dropped = drop_side_strips(&mut strips, center_shift_u, is_right, StripKind::BikeBuffer);
                    if is_right {
                        cursor_r = (cursor_r - dropped).max(center_shift_u + 0.35);
                    } else {
                        cursor_l = (cursor_l + dropped).min(center_shift_u - 0.35);
                    }
                }
                // 2c. Trim optional sidewalk sub-zones down to `through_min`.
                if has_kerb && cw_side(cursor_l, cursor_r) + kerb_w + *sw_side > lim {
                    let avail_sw = (lim - cw_side(cursor_l, cursor_r) - kerb_w).max(through_min);
                    *sw_side = sw_side.min(avail_sw);
                }
                // 2d. If carriageway + kerb + through_min still exceeds facade clearance, compress
                //     carriageway strips on that side around `center_shift_u`.
                let cur_cw = cw_side(cursor_l, cursor_r);
                let target_cw_with_walk = lim - kerb_w - if has_kerb { through_min } else { 0.0 };
                if cur_cw > target_cw_with_walk && cur_cw > 0.4 {
                    let cur_span = if is_right {
                        (cursor_r - center_shift_u).max(0.1)
                    } else {
                        (center_shift_u - cursor_l).max(0.1)
                    };
                    // Prefer keeping at least one vehicle-width half-clearance; if even carriageway alone
                    // exceeds building clearance, fit strictly inside `lim - kerb_w` and log a conflict.
                    let min_legal = (veh_max_w * 0.5 + gutter_w).min(cur_cw);
                    let want_cw = if lim > min_legal + kerb_w {
                        target_cw_with_walk.max(min_legal)
                    } else {
                        (lim - kerb_w).max(0.45)
                    };
                    if want_cw < cur_cw {
                        let new_span = if is_right {
                            (want_cw - center_shift_u).max(0.25)
                        } else {
                            (want_cw + center_shift_u).max(0.25)
                        };
                        let factor = (new_span / cur_span).clamp(0.15, 1.0);
                        scale_side_strips(&mut strips, center_shift_u, is_right, factor);
                        if is_right {
                            cursor_r = center_shift_u + cur_span * factor;
                        } else {
                            cursor_l = center_shift_u - cur_span * factor;
                        }
                        if want_cw < min_legal - 0.05 {
                            conflicts.push(SectionConflict {
                                corridor_id: c.id,
                                side: if is_right { 1 } else { -1 },
                                required_m: min_legal + kerb_w,
                                available_m: lim,
                                reason: "carriageway narrowed below vehicle_width_max half to clear building facade".into(),
                            });
                        }
                    }
                }
                // 2e. Final sidewalk fit: never let sidewalk penetrate building facade; log conflict if < through_min.
                if has_kerb {
                    let max_sw = (lim - cw_side(cursor_l, cursor_r) - kerb_w).max(0.0);
                    if *sw_side > max_sw {
                        if max_sw < through_min - 0.02 {
                            conflicts.push(SectionConflict {
                                corridor_id: c.id,
                                side: if is_right { 1 } else { -1 },
                                required_m: through_min,
                                available_m: max_sw,
                                reason: "sidewalk narrowed below ADA throughway minimum to clear building facade".into(),
                            });
                        }
                        *sw_side = max_sw;
                    }
                }
            }
        }

        // Priority 3: Extend urban frontage cleanly to recessed facades (up to `max_frontage_ext`),
        // strictly capped by `lim` so protruding neighboring buildings are never touched.
        if has_kerb {
            for (is_right, med_opt, lim_opt, cw_val) in [
                (false, bldg_clear.med_left, lim_l, -cursor_l),
                (true, bldg_clear.med_right, lim_r, cursor_r),
            ] {
                if let Some(med) = med_opt {
                    let target_outer = match lim_opt {
                        Some(lim) => (med - wall_margin).min(lim),
                        None => (med - wall_margin).max(0.0),
                    };
                    let sw_side = if is_right { &mut sw_r } else { &mut sw_l };
                    let cur_outer = cw_val + kerb_w + *sw_side;
                    if target_outer > cur_outer + 0.25 && (target_outer - cur_outer) <= max_frontage_ext {
                        *sw_side = (target_outer - cw_val - kerb_w).max(*sw_side);
                    }
                }
            }
        }

        let mut carriage_right_m = cursor_r.max(0.35);
        let mut carriage_left_m = (-cursor_l).max(0.35);

        // Kerb / barrier / sidewalk zones / rural verge+ditch.
        let mut kerb_l = 0.0;
        let mut kerb_r = 0.0;
        let mut walk_l = 0.0;
        let mut walk_r = 0.0;
        let mut verge_l = 0.0;
        let mut verge_r = 0.0;

        if c.is_motorway_or_ramp() {
            strips.push(StripSpec {
                ordinal: ord,
                kind: StripKind::Barrier,
                role: None,
                direction: 0,
                u_lo: cursor_r,
                u_hi: cursor_r + barrier_w,
                parking_hint: ParkingSideHint::None,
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
            });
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
                });
                ord += 1;
            }
            verge_l = vw + dw;
            verge_r = vw + dw;
        } else if has_kerb {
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
                });
                ord += 1;
                if sw >= through_min || (sw > 0.25 && (lim_l.is_some() || lim_r.is_some())) {
                    let mut u = k1;
                    let avail = sw;
                    let base_sw = avail.min(default_sw.max(through_min));
                    let f_w = if base_sw >= through_min + furn_z + front_z { furn_z } else { 0.0 };
                    let e_w = if base_sw >= through_min + f_w + edge_z { edge_z } else { 0.0 };
                    let base_fr = if base_sw >= through_min + f_w + e_w + front_z { front_z } else { 0.0 };
                    let th_w = (base_sw - f_w - e_w - base_fr).max(through_min.min(avail));
                    let fr_w = (avail - f_w - e_w - th_w).max(0.0);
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
                            });
                            ord += 1;
                            u = next;
                        }
                    }
                    let _ = ord;
                    if is_right {
                        walk_r = sw;
                    } else {
                        walk_l = sw;
                    }
                }
            }
        }

        // Ruled tapers (1->2 turn pocket splits, 2->1 zipper lane drops).
        let mut tapers = Vec::new();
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
                });
            }
            TaperHintKind::None => {}
        }

        // Sort strips strictly from left (-u) to right (+u) for canonical ordering.
        strips.sort_by(|a, b| a.u_lo.total_cmp(&b.u_lo).then(a.ordinal.cmp(&b.ordinal)));

        sections.push(CorridorSection {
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
            center_shift_u,
            building_clear_left_m: bldg_clear.hard_left,
            building_clear_right_m: bldg_clear.hard_right,
            conflicts,
        });
    }

    // Add automatic smooth width-change tapers at 2-leg through joints where adjacent
    // corridors have different carriageway widths (never abrupt kerb steps!).
    for cl in &net.clusters {
        if cl.legs.len() != 2 {
            continue;
        }
        let a = cl.legs[0];
        let b = cl.legs[1];
        let wa_l = sections[a.corridor_idx].carriage_left_m;
        let wb_l = sections[b.corridor_idx].carriage_left_m;
        let wa_r = sections[a.corridor_idx].carriage_right_m;
        let wb_r = sections[b.corridor_idx].carriage_right_m;
        let diff = (wa_l - wb_l).abs().max((wa_r - wb_r).abs());
        if diff > 0.25 {
            // Apply ruled transition on the wider corridor approaching the joint.
            let (wider_leg, narrow_l, narrow_r) = if (wa_l + wa_r) > (wb_l + wb_r) {
                (a, wb_l, wb_r)
            } else {
                (b, wa_l, wa_r)
            };
            let sec = &mut sections[wider_leg.corridor_idx];
            if sec.tapers.is_empty() {
                let len_m = net.corridors[wider_leg.corridor_idx].length();
                let taper_len = rb.taper_lane_reduction(sec.speed_limit_mps, diff)?.min(len_m * 0.7);
                let dl = (sec.carriage_left_m - narrow_l).max(0.0);
                let dr = (sec.carriage_right_m - narrow_r).max(0.0);
                // Base shifts to narrower end and tapers up away from the joint.
                sec.carriage_left_m -= dl;
                sec.carriage_right_m -= dr;
                if wider_leg.at_start {
                    sec.tapers.push(TaperSpan {
                        kind: TaperKind::WidthChange,
                        s_start: 0.0,
                        s_end: taper_len,
                        delta_left_m: dl,
                        delta_right_m: dr,
                        expanding: true,
                        pocket_role: None,
                        merge_priority: MergePriority::ZipperAlternate,
                    });
                } else {
                    sec.tapers.push(TaperSpan {
                        kind: TaperKind::WidthChange,
                        s_start: (len_m - taper_len).max(0.0),
                        s_end: len_m,
                        delta_left_m: dl,
                        delta_right_m: dr,
                        expanding: false,
                        pocket_role: None,
                        merge_priority: MergePriority::ZipperAlternate,
                    });
                }
            }
        }
    }

    Ok(sections)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::build_world_hardset_network;
    use crate::network::clean_network;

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

    #[test]
    fn building_envelope_solver_obeys_d3_priority_ladder_and_clears_buildings() {
        use crate::StreetscapeWorld;
        use crate::heights::FlatElevation;
        use crate::ingest::{GlobalFrame, ParkingSideHint, SourceNetwork, SourceWay};
        use crate::validate::validate_world;

        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        // 1. Asymmetric corridor: tight wall at left (-8.0 m), wide setback at right (+16.0 m).
        //    Nominal 2-lane + 2-parking + 2-sidewalk needs ~10.3 m each side -> shifts RIGHT cleanly!
        let mut src = SourceNetwork::empty("bldg-shift", "us-ca-sf", GlobalFrame::at_lat_lon(37.78, -122.42, 1.0));
        let mut w = SourceWay::simple("st-1", "Tight St", "secondary", vec![[0.0, 0.0], [80.0, 0.0]]);
        w.lanes = Some(2);
        w.parking_left = ParkingSideHint::Parallel;
        w.parking_right = ParkingSideHint::Parallel;
        src.ways.push(w);
        // Right normal of (1, 0) is (0, +1); left normal is (0, -1).
        src.buildings.push(vec![[5.0, -28.0], [75.0, -28.0], [75.0, -8.0], [5.0, -8.0]]);
        src.buildings.push(vec![[5.0, 16.0], [75.0, 16.0], [75.0, 36.0], [5.0, 36.0]]);
        // Covered passage inside left building must isolate to level -1.
        let passage = SourceWay::simple("garage-1", "Garage Entry", "service", vec![[20.0, -24.0], [55.0, -24.0]]);
        src.ways.push(passage);

        let world = StreetscapeWorld::build_with_rulebook(&src, &rb, &FlatElevation(0.0)).unwrap();
        let rep = validate_world(&world);
        assert!(rep.is_zero_error(), "validation failed: {rep:?}");
        assert_eq!(world.network.covered_passages_filtered, 1, "indoor passage must isolate to level -1");
        assert_eq!(rep.building_in_carriageway, 0, "carriageway must clear both facades");
        assert_eq!(rep.building_in_sidewalk, 0, "sidewalk must clear both facades");
        assert_eq!(rep.unpaved_urban_frontage_gaps, 0, "recessed right facade must be bridged by Frontage");
        let main_sec = world.sections.iter().find(|s| s.building_clear_left_m.is_some()).unwrap();
        assert!(main_sec.center_shift_u > 0.5, "expected rightward shift away from tight left wall, got {}", main_sec.center_shift_u);
        assert!(
            main_sec.carriage_right_m + main_sec.kerb_width_right_m + main_sec.walk_right_m > 15.0,
            "expected right frontage to reach 16 m facade"
        );
    }
}
