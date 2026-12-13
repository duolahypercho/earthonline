//! S5 Access & Off-Street (Driveways, Alleys, Surface Parking Lots)
//! and S6 Roadside Zones (Planting Strips, Grass Verges, Tree Wells, Hedges,
//! Fences, Walls, Guardrails, Bollards, Front Yards).
//!
//! Every zone is emitted directly from the solved 2D layout (`S1-S4`) and
//! `Rulebook` (zero street-dimension literals), kept strictly clear of travel
//! lanes, bike lanes, crossings, curb ramps, driveways, and hydrants so
//! `eo-props` consumes authoritative layout zones directly.

use crate::blocks::BlockLayout;
use crate::geom2d::{
    P2, add, arc_lengths, dist, dot, ensure_positive_winding, left_normal, normalize,
    point_in_polygon, poly_difference, polygon_area, polygon_centroid, polygons_strictly_overlap,
    project_point_to_polyline, right_normal, sample_polyline, scale, sub,
};
use crate::ingest::{BarrierKind, LotStallAngle, ProvenanceKind, SourceNetwork};
use crate::junction::JunctionLayout;
use crate::network::CleanedNetwork;
use crate::section::{CorridorSection, StripKind};
use crate::stable_id;
use anyhow::Result;
use eo_data::standards::Rulebook;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Access archetype governing rulebook-derived curb-cut width and apron geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DrivewayArchetype {
    #[default]
    ResidentialGarage,
    CommercialDriveThrough,
    ParkingLotEntry,
}

/// One graded driveway (3D depressed kerb cut + flared wings + apron across furnishing/walk + pad).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DrivewaySpec {
    pub id: u64,
    pub source_id: String,
    pub corridor_idx: Option<usize>,
    pub curb_point: P2,
    pub inner_point: P2,
    pub width_m: f64,
    pub wing_m: f64,
    pub lip_height_m: f64,
    pub apron_polygon: Vec<P2>,
    pub pad_polygon: Vec<P2>,
    /// Access archetype (residential garage, commercial drive-through/alley, or parking-lot entry).
    #[serde(default)]
    pub archetype: DrivewayArchetype,
    /// Host corridor kerb side (`-1` = left kerb edge, `+1` = right kerb edge, `0` = unattached).
    #[serde(default)]
    pub side: i8,
    /// Exact arc-length stations `[s_wing_lo, s_throat_lo, s_throat_hi, s_wing_hi]` along the
    /// host corridor's kerb edge polyline (`left_kerb_edge` or `right_kerb_edge`).
    #[serde(default)]
    pub s_wing_lo: f64,
    #[serde(default)]
    pub s_throat_lo: f64,
    #[serde(default)]
    pub s_throat_hi: f64,
    #[serde(default)]
    pub s_wing_hi: f64,
    /// Effective sloped apron depth measured perpendicularly inward from the kerb face (`d_in = 0`)
    /// to the edge of the level ADA pedestrian clear path (`d_in = apron_depth_m`), capped to
    /// preserve at least `sidewalk_throughway_min`.
    #[serde(default)]
    pub apron_depth_m: f64,
    /// Total sidewalk width (kerb top + walk zones) on the host corridor side from the kerb face.
    #[serde(default)]
    pub host_walk_total_m: f64,
    /// Adjacent curb return tip length marked `RED_CURB | NO_PARK_ZONE` (from `Rulebook`).
    #[serde(default)]
    pub red_tip_m: f64,
    /// Unit outward normal pointing from the carriageway into the sidewalk at `curb_point`.
    #[serde(default)]
    pub outward_normal: P2,
    /// True when attached to a ground curbed corridor kerb for 3D depressed curb-cut carving.
    #[serde(default)]
    pub carved: bool,
}

/// One generated off-street stall inside a surface parking lot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LotStallSpec {
    pub id: u64,
    pub lot_id: u64,
    pub angle: LotStallAngle,
    pub accessible: bool,
    pub center: P2,
    pub heading_rad: f64,
    pub width_m: f64,
    pub length_m: f64,
    pub polygon: Vec<P2>,
}

/// One solved surface parking lot: perimeter, aisles, typed stalls, curbed end islands,
/// ADA access aisles & head-curb sign posts, and entry/exit driveway link.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParkingLotLayout {
    pub id: u64,
    pub source_id: String,
    pub polygon: Vec<P2>,
    /// Exact road- and sidewalk-clipped `(outer, holes)` shapes for overlap-free meshing.
    #[serde(default)]
    pub clipped_shapes: Vec<(Vec<P2>, Vec<Vec<P2>>)>,
    pub aisles: Vec<Vec<P2>>,
    pub stalls: Vec<LotStallSpec>,
    pub end_islands: Vec<Vec<P2>>,
    /// Striped 5–8 ft (1.524–2.438 m) ADA access aisles placed strictly beside accessible stalls.
    #[serde(default)]
    pub ada_access_aisles: Vec<Vec<P2>>,
    /// Upright ADA accessible sign posts `(pos_xz, face_yaw_rad)` at the head/front curb of each
    /// accessible stall (never in the driving aisle).
    #[serde(default)]
    pub ada_sign_posts: Vec<(P2, f64)>,
    pub entry_driveway_id: Option<u64>,
}

/// One solved off-street parking garage portal: depressed curb apron across level sidewalk,
/// retaining cheek walls, overhead `MAX HT` clearance bar, center gate island, and
/// RHT/LHT-mirrored entry/exit ramp lanes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GaragePortalSpec {
    pub id: u64,
    pub source_id: String,
    pub corridor_idx: Option<usize>,
    pub driveway_id: Option<u64>,
    pub curb_point: P2,
    pub portal_center: P2,
    pub inward_dir: P2,
    pub width_m: f64,
    pub max_height_m: f64,
    pub apron_polygon: Vec<P2>,
    pub cheek_wall_polygons: [Vec<P2>; 2],
    pub center_gate_island: Option<Vec<P2>>,
    pub clearance_bar_line: [P2; 2],
    pub entry_lane_points: Vec<P2>,
    pub exit_lane_points: Vec<P2>,
    pub ramp_slope: f64,
}

/// One solved commercial drive-through layout: wide flared entry/exit aprons, exit stop bar
/// behind the level sidewalk, one-way stacking loop (CCW in RHT, CW in LHT) + outer bypass lane,
/// and driver-side menu & pickup stations.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DriveThroughSpec {
    pub id: u64,
    pub source_id: String,
    pub corridor_idx: Option<usize>,
    pub entry_driveway_id: Option<u64>,
    pub exit_driveway_id: Option<u64>,
    pub entry_apron_polygon: Vec<P2>,
    pub exit_apron_polygon: Vec<P2>,
    pub exit_stop_bar: [P2; 2],
    pub stacking_loop_points: Vec<P2>,
    pub stacking_polygon: Vec<P2>,
    pub bypass_lane_points: Vec<P2>,
    /// Driver-side menu board station `(pos_xz, arc_s)`.
    pub menu_zone: (P2, f64),
    /// Driver-side pickup window station `(pos_xz, arc_s)`.
    pub pickup_zone: (P2, f64),
    /// True for CCW circulation (RHT driver on left), false for CW (LHT driver on right).
    pub ccw_circulation: bool,
    pub max_height_m: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoadsideZoneKind {
    PlantingStrip,
    GrassVerge,
    Ditch,
    TreeWell,
    Hedge,
    Fence,
    GardenWall,
    RetainingWall,
    SoundWall,
    Guardrail,
    Bollard,
    FrontYard,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoadsideZone {
    pub id: u64,
    pub kind: RoadsideZoneKind,
    pub corridor_idx: Option<usize>,
    pub level_id: i8,
    pub polygon: Vec<P2>,
    pub height_m: f64,
    pub provenance: ProvenanceKind,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TreePlacement {
    pub id: u64,
    pub pos: P2,
    pub basin_width_m: f64,
    pub basin_length_m: f64,
    pub provenance: ProvenanceKind,
}

/// Authoritative roadside furnishing/sidewalk band exported for `eo-props` consumption.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorridorRoadsideBand {
    pub corridor_id: u64,
    pub source_way_ids: Vec<String>,
    pub side: i8,
    pub kerb_offset_m: f64,
    pub furnishing_inner_m: f64,
    pub furnishing_outer_m: f64,
    pub throughway_inner_m: f64,
    pub throughway_outer_m: f64,
    pub frontage_outer_m: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AccessAndRoadsideLayout {
    pub driveways: Vec<DrivewaySpec>,
    pub parking_lots: Vec<ParkingLotLayout>,
    #[serde(default)]
    pub garage_portals: Vec<GaragePortalSpec>,
    #[serde(default)]
    pub drive_throughs: Vec<DriveThroughSpec>,
    pub roadside_zones: Vec<RoadsideZone>,
    pub trees: Vec<TreePlacement>,
    pub bands: Vec<CorridorRoadsideBand>,
}

fn rect_poly(center: P2, dir: P2, half_len: f64, half_wid: f64) -> Vec<P2> {
    let rn = right_normal(dir);
    let mut p = vec![
        add(sub(center, scale(dir, half_len)), scale(rn, -half_wid)),
        add(add(center, scale(dir, half_len)), scale(rn, -half_wid)),
        add(add(center, scale(dir, half_len)), scale(rn, half_wid)),
        add(sub(center, scale(dir, half_len)), scale(rn, half_wid)),
    ];
    ensure_positive_winding(&mut p);
    p
}

/// Build an ordered station list covering `[s_wing_lo, s_wing_hi]` along a kerb polyline
/// (`kerb_edge`, `cum`), always containing exact stations `[s_wing_lo, s_throat_lo, s_throat_hi, s_wing_hi]`,
/// any polyline bend vertices inside the window, and <= `max_step_m` subdivision.
pub fn driveway_kerb_stations(
    cum: &[f64],
    s_wing_lo: f64,
    s_throat_lo: f64,
    s_throat_hi: f64,
    s_wing_hi: f64,
    max_step_m: f64,
) -> Vec<f64> {
    let mut raw = vec![s_wing_lo, s_throat_lo, s_throat_hi, s_wing_hi];
    for &cs in cum {
        if cs > s_wing_lo + 1e-3 && cs < s_wing_hi - 1e-3 {
            raw.push(cs);
        }
    }
    raw.sort_by(|a, b| a.total_cmp(b));
    raw.dedup_by(|a, b| (*a - *b).abs() < 1e-4);

    let mut out = Vec::with_capacity(raw.len() * 2);
    for w in raw.windows(2) {
        let (a, b) = (w[0], w[1]);
        out.push(a);
        let span = b - a;
        if max_step_m > 0.05 && span > max_step_m {
            let steps = (span / max_step_m).ceil() as usize;
            for k in 1..steps {
                out.push(a + span * (k as f64 / steps as f64));
            }
        }
    }
    if let Some(&last) = raw.last() {
        out.push(last);
    }
    out
}

/// Build the exact positive-winding 2D apron polygon along `kerb_edge` over
/// `[s_wing_lo..s_wing_hi]` extruded outward by `apron_depth_m`.
fn build_curved_apron_poly(
    kerb_edge: &[P2],
    cum: &[f64],
    side: i8,
    out_hint: P2,
    s_wing_lo: f64,
    s_throat_lo: f64,
    s_throat_hi: f64,
    s_wing_hi: f64,
    apron_depth_m: f64,
) -> Vec<P2> {
    let stations = driveway_kerb_stations(cum, s_wing_lo, s_throat_lo, s_throat_hi, s_wing_hi, 1.5);
    let mut front = Vec::with_capacity(stations.len());
    let mut back = Vec::with_capacity(stations.len());
    for &s in &stations {
        let (kpt, tan) = sample_polyline(kerb_edge, cum, s);
        let mut out_n = if side > 0 { right_normal(tan) } else { left_normal(tan) };
        if dot(out_n, out_hint) < 0.0 {
            out_n = [-out_n[0], -out_n[1]];
        }
        front.push(kpt);
        back.push(add(kpt, scale(out_n, apron_depth_m)));
    }
    let mut poly = Vec::with_capacity(front.len() + back.len());
    poly.extend(front);
    poly.extend(back.into_iter().rev());
    ensure_positive_winding(&mut poly);
    poly
}

/// Classify an explicit `SourceDriveway`'s archetype from its ID and optional width.
fn classify_source_driveway(id: &str, width_m: Option<f64>, res_total_max: f64, two_way_max: f64) -> DrivewayArchetype {
    let low = id.to_ascii_lowercase();
    if low.contains("lot") || low.contains("parking") || low.starts_with("entry:") {
        DrivewayArchetype::ParkingLotEntry
    } else if low.contains("drive-through")
        || low.contains("drivethru")
        || low.contains("drive_through")
        || low.contains("service")
        || low.contains("alley")
        || low.contains("loading")
        || low.contains("commercial")
    {
        DrivewayArchetype::CommercialDriveThrough
    } else if width_m.is_some_and(|w| w >= two_way_max * 0.92 && w > res_total_max * 1.4) {
        DrivewayArchetype::ParkingLotEntry
    } else {
        DrivewayArchetype::ResidentialGarage
    }
}

/// Solve S5 (Driveways & Parking Lots) and S6 (Roadside Zones & Trees) strictly from
/// layout geometry and `Rulebook`.
pub fn build_access_and_roadside(
    source: &SourceNetwork,
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    blocks: &BlockLayout,
    rb: &Rulebook,
) -> Result<AccessAndRoadsideLayout> {
    let drv_std_w = rb.driveway_width_standard()?;
    let res_cut_max = rb.metric_key("driveway-width-sf-bsp", "residentialCutMax")?;
    let res_total_max = rb.metric_key("driveway-width-sf-bsp", "residentialTotalMax")?;
    let truck_cut_max = rb.metric_key("driveway-width-sf-bsp", "truckLoadingCutMax")?;
    let two_way_max = rb.metric_key("driveway-width-sf-bsp", "twoWayMax")?;
    let ind_two_way_max = rb.metric_key("driveway-width-sf-bsp", "industrialTwoWayMax")?;
    let drv_wing = rb.driveway_wing_width()?;
    let drv_apron_d = rb.driveway_apron_depth()?;
    let drv_lip = rb.driveway_lip_height()?;
    let full_curb_min = rb.metric_key("driveway-apron-sf", "fullCurbBeforeSawcutMin")?;
    let no_park_drv = rb.no_park_driveway()?;
    let clear_path_min = rb.sidewalk_throughway_min()?;
    let (stall_w, stall_l) = rb.parking_offstreet_stall()?;
    let par_w = rb.parking_parallel_width()?;
    let par_l = rb.parking_parallel_length()?;
    let lane_w = rb.lane_width_urban()?;
    let tree_spacing = rb.tree_spacing_medium()?;
    let (basin_w, basin_l) = rb.tree_basin_size()?;
    let tree_hydrant_clear = rb.tree_hydrant_clearance()?;
    let barrier_h = rb.barrier_height()?;
    let barrier_w = rb.barrier_base_width()?;
    let curb_h = rb.curb_height()?;
    let stop_bar_setback = rb.limit_line_setback()?;
    let ramp_slope_max = rb.ramp_running_slope_max()?;
    let sign_h_urban = rb.sign_mounting_height_urban()?;
    let garage_default_clearance_m = rb
        .metric("parking-vertical-clearance-accessible")
        .unwrap_or(sign_h_urban.min_m);
    let ada_aisle_w_std = rb
        .metric_key("parking-accessible-access-aisle", "width")
        .unwrap_or(clear_path_min);
    let ada_aisle_w_van = rb
        .metric_key("parking-accessible-space", "wideAisleWidth")
        .unwrap_or(ada_aisle_w_std);
    let ada_stall_w = rb
        .metric_key("parking-accessible-space", "carWidth")
        .unwrap_or(stall_w);
    let driving_side = rb.driving_side();
    let side_polarity = driving_side.sign();

    // Commercial single-lane drive-through width strictly between residential cut and two-way lot max.
    let comm_dt_default_w = drv_std_w.max(truck_cut_max);
    // Adjacent curb-return tip length marked `RED_CURB | NO_PARK_ZONE` (strictly from Rulebook).
    let red_tip_default_m = drv_wing.max(no_park_drv.min(drv_wing * 2.0));

    let mut out = AccessAndRoadsideLayout::default();

    // Helper: true if `pt` lies inside any ground carriageway or junction polygon.
    let inside_any_ground_road = |pt: P2| -> bool {
        for tc in &jlayout.trimmed_corridors {
            if tc.level_id == 0 && tc.all_carriageway_polygons().any(|p| point_in_polygon(pt, p)) {
                return true;
            }
        }
        for j in &jlayout.junctions {
            if j.level_id == 0 && j.polygon.len() >= 3 && point_in_polygon(pt, &j.polygon) {
                return true;
            }
        }
        false
    };

    // Helper: measure actual sidewalk depth from `kerb_pt` along `out_n` inside an enclosed
    // `CityBlock` or `ExteriorWalkStrip` (`None` if `mid_probe` does not lie on a ground sidewalk).
    let actual_sidewalk_depth = |kerb_pt: P2, out_n: P2, fallback_total: f64| -> Option<f64> {
        let probe = add(kerb_pt, scale(out_n, (fallback_total * 0.2).clamp(0.15, 0.5)));
        let ray_end = add(kerb_pt, scale(out_n, fallback_total.max(12.0) + 2.0));
        let ray_hit_ring = |ring: &[P2]| -> Option<f64> {
            let n = ring.len();
            let mut best: Option<f64> = None;
            for i in 0..n {
                if let Some((hit, _, _)) =
                    crate::geom2d::intersect_segments(kerb_pt, ray_end, ring[i], ring[(i + 1) % n], 1e-4)
                {
                    let d = dot(sub(hit, kerb_pt), out_n);
                    if d > 0.15 && best.is_none_or(|b| d < b) {
                        best = Some(d);
                    }
                }
            }
            best
        };
        for b in &blocks.blocks {
            if b.kerb_loop.len() >= 3 && point_in_polygon(probe, &b.kerb_loop) {
                let in_core = b
                    .sidewalk_inner_loop
                    .as_ref()
                    .is_some_and(|inner| inner.len() >= 3 && point_in_polygon(probe, inner));
                if !in_core {
                    let depth = b
                        .sidewalk_inner_loop
                        .as_ref()
                        .and_then(|inner| ray_hit_ring(inner))
                        .or_else(|| ray_hit_ring(&b.kerb_loop))
                        .unwrap_or(fallback_total);
                    return Some(depth);
                }
            }
        }
        for ext in &blocks.exterior_strips {
            if ext.kind != StripKind::Verge
                && ext.polygon.len() >= 3
                && point_in_polygon(probe, &ext.polygon)
                && !ext.holes.iter().any(|h| h.len() >= 3 && point_in_polygon(probe, h))
            {
                let mut best = ray_hit_ring(&ext.polygon);
                for h in &ext.holes {
                    if let Some(dh) = ray_hit_ring(h) {
                        best = Some(best.map_or(dh, |b| b.min(dh)));
                    }
                }
                return Some(best.unwrap_or(fallback_total));
            }
        }
        None
    };

    // Precompute ALL same-level ground paving polygons (carriageways, junctions, sidewalks)
    // with AABBs so parking lots, private setback pads, and kerb-free driveways NEVER overlap
    // any road, junction, marking, or sidewalk!
    let mut paving_clip_obstacles: Vec<((P2, P2), Vec<P2>)> = Vec::new();
    for tc in &jlayout.trimmed_corridors {
        if tc.level_id == 0 {
            for p in tc.all_carriageway_polygons() {
                if p.len() >= 3 {
                    let mut poly = p.clone();
                    ensure_positive_winding(&mut poly);
                    paving_clip_obstacles.push((crate::geom2d::bbox(&poly), poly));
                }
            }
        }
    }
    for j in &jlayout.junctions {
        if j.level_id == 0 && j.polygon.len() >= 3 {
            let mut poly = j.polygon.clone();
            ensure_positive_winding(&mut poly);
            paving_clip_obstacles.push((crate::geom2d::bbox(&poly), poly));
        }
    }
    for b in &blocks.blocks {
        if b.kerb_loop.len() < 3 {
            continue;
        }
        if let Some(ref inner) = b.sidewalk_inner_loop {
            if inner.len() >= 3 {
                for sh in poly_difference(&b.kerb_loop, &[inner.clone()]) {
                    if sh.outer.len() >= 3 && polygon_area(&sh.outer) > 0.05 {
                        paving_clip_obstacles.push((crate::geom2d::bbox(&sh.outer), sh.outer));
                    }
                }
                continue;
            }
        }
        let mut poly = b.kerb_loop.clone();
        ensure_positive_winding(&mut poly);
        paving_clip_obstacles.push((crate::geom2d::bbox(&poly), poly));
    }
    for ext in &blocks.exterior_strips {
        if ext.kind != StripKind::Verge && ext.polygon.len() >= 3 {
            let mut poly = ext.polygon.clone();
            ensure_positive_winding(&mut poly);
            paving_clip_obstacles.push((crate::geom2d::bbox(&poly), poly));
        }
    }
    let mut pad_clip_obstacles = paving_clip_obstacles.clone();
    for lot in &source.lots {
        if lot.polygon.len() >= 3 {
            let mut lp = lot.polygon.clone();
            ensure_positive_winding(&mut lp);
            pad_clip_obstacles.push((crate::geom2d::bbox(&lp), lp));
        }
    }
    let clip_against = |raw_poly: &[P2], obs: &[((P2, P2), Vec<P2>)]| -> Vec<crate::geom2d::PolyShape> {
        if raw_poly.len() < 3 {
            return Vec::new();
        }
        let mut subj = raw_poly.to_vec();
        ensure_positive_winding(&mut subj);
        let pbb = crate::geom2d::bbox(&subj);
        let local_obs: Vec<Vec<P2>> = obs
            .iter()
            .filter(|(obb, _)| crate::geom2d::bboxes_overlap(pbb, *obb, 0.05))
            .map(|(_, p)| p.clone())
            .collect();
        if local_obs.is_empty() {
            vec![crate::geom2d::PolyShape { outer: subj, holes: Vec::new() }]
        } else {
            poly_difference(&subj, &local_obs)
        }
    };
    let clip_pad_clear = |raw_pad: Vec<P2>| -> Vec<P2> {
        clip_against(&raw_pad, &pad_clip_obstacles)
            .into_iter()
            .max_by(|a, b| polygon_area(&a.outer).total_cmp(&polygon_area(&b.outer)))
            .filter(|s| s.outer.len() >= 3 && polygon_area(&s.outer) > 0.15)
            .map(|s| s.outer)
            .unwrap_or_default()
    };

    // Helper: build a cleanly attached (carved when on a curbed sidewalk) `DrivewaySpec`!
    // Returns `None` if a curbed street cannot fit a collision-free curb cut (never emits an
    // unclipped grey fallback rectangle over carriageways, junctions, markings, or sidewalks).
    let min_cut_w_global = clear_path_min.min(res_cut_max);
    let make_driveway_spec = |id: u64,
                              source_id: String,
                              archetype: DrivewayArchetype,
                              curb_hint: P2,
                              inner_pt: P2,
                              width_m: f64,
                              max_apron_cap_m: Option<f64>,
                              skip_corridor: Option<usize>|
     -> Option<DrivewaySpec> {
        // Collect all nearby curbed ground candidate corridors (preferring non-service over
        // service, then nearest kerb distance) so a short stub corridor next to a junction
        // falls through cleanly to the adjacent full block frontage (e.g. 5th St lot w33925304).
        let mut candidates: Vec<(u8, usize, i8, f64, f64)> = Vec::new();
        for (ci, (tc, (c, sec))) in jlayout
            .trimmed_corridors
            .iter()
            .zip(net.corridors.iter().zip(sections.iter()))
            .enumerate()
        {
            if Some(ci) == skip_corridor || tc.level_id != 0 || !sec.has_kerb || tc.centerline.len() < 2 {
                continue;
            }
            // Commercial parking lot entries must carve their host public street curb, never an
            // internal `highway=service` aisle running inside the lot!
            if archetype == DrivewayArchetype::ParkingLotEntry && c.highway == "service" {
                continue;
            }
            let Some((_, u_in, _, _)) = project_point_to_polyline(inner_pt, &tc.centerline) else {
                continue;
            };
            let side: i8 = if u_in >= 0.0 { 1 } else { -1 };
            let walk_w = if side > 0 { sec.walk_right_m } else { sec.walk_left_m };
            let kerb_w = if side > 0 { sec.kerb_width_right_m } else { sec.kerb_width_left_m };
            if walk_w <= 0.1 {
                continue;
            }
            let kerb_edge = if side > 0 { &tc.right_kerb_edge } else { &tc.left_kerb_edge };
            if kerb_edge.len() < 2 {
                continue;
            }
            let Some((s_k, _, d_k, _)) = project_point_to_polyline(curb_hint, kerb_edge) else {
                continue;
            };
            let max_snap = if archetype == DrivewayArchetype::ParkingLotEntry {
                kerb_w + walk_w + lane_w * 5.0
            } else {
                kerb_w + walk_w + lane_w * 2.5
            };
            if d_k <= max_snap {
                let tier = if c.highway == "service" { 1u8 } else { 0u8 };
                candidates.push((tier, ci, side, s_k, d_k));
            }
        }
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.4.total_cmp(&b.4)));

        if !candidates.is_empty() {
            // Try requested width first; if a wide commercial cut (`twoWayMax`) clips a corner
            // curb ramp or short block frontage, step down cleanly within standards-compliant
            // widths and try small longitudinal shifts clear of corner ramps before giving up.
            let mut try_widths = vec![width_m];
            for cand_w in [comm_dt_default_w, drv_std_w, res_cut_max] {
                if cand_w < width_m - 0.15 && cand_w >= min_cut_w_global {
                    try_widths.push(cand_w);
                }
            }
            let shift_candidates = [0.0, drv_wing, -drv_wing, drv_wing * 2.0, -drv_wing * 2.0];

            for (_tier, ci, side, s_k, _d_k) in candidates {
                let tc = &jlayout.trimmed_corridors[ci];
                let sec = &sections[ci];
                let kerb_edge = if side > 0 { &tc.right_kerb_edge } else { &tc.left_kerb_edge };
                let cum = arc_lengths(kerb_edge);
                let kerb_len = *cum.last().unwrap_or(&0.0);
                let walk_w = if side > 0 { sec.walk_right_m } else { sec.walk_left_m };
                let kerb_w = if side > 0 { sec.kerb_width_right_m } else { sec.kerb_width_left_m };
                let nominal_walk_total = kerb_w + walk_w;

                for &try_w in &try_widths {
                    let half_total = try_w * 0.5 + drv_wing;
                    if kerb_len < try_w + 2.0 * drv_wing + 0.05 {
                        continue;
                    }
                    for shift in shift_candidates {
                        let s_req = s_k + shift;
                        if s_req < drv_wing * 0.5 || s_req > kerb_len - drv_wing * 0.5 {
                            continue;
                        }
                        let s_center = s_req.clamp(half_total, kerb_len - half_total);
                        let s_throat_lo = s_center - try_w * 0.5;
                        let s_throat_hi = s_center + try_w * 0.5;
                        let s_wing_lo = s_throat_lo - drv_wing;
                        let s_wing_hi = s_throat_hi + drv_wing;

                        let (kerb_pt, tan) = sample_polyline(kerb_edge, &cum, s_center);
                        let mut out_n = if side > 0 { right_normal(tan) } else { left_normal(tan) };
                        let to_inner = sub(inner_pt, kerb_pt);
                        if dist(inner_pt, kerb_pt) > 0.05 && dot(out_n, to_inner) < 0.0 {
                            out_n = [-out_n[0], -out_n[1]];
                        }
                        if tc.all_carriageway_polygons().any(|p| point_in_polygon(add(kerb_pt, scale(out_n, 0.2)), p)) {
                            out_n = [-out_n[0], -out_n[1]];
                        }

                        // Measure the real sidewalk depth (from `CityBlock` or `ExteriorWalkStrip`) so
                        // the inner ADA clear path (`>= sidewalk_throughway_min`) is exact on every block!
                        let host_walk_total_m = actual_sidewalk_depth(kerb_pt, out_n, nominal_walk_total)
                            .unwrap_or(0.0);
                        let max_apron_for_ada = (host_walk_total_m - clear_path_min).max(kerb_w);
                        let mut eff_apron_d = drv_apron_d.min(max_apron_for_ada);
                        if let Some(cap) = max_apron_cap_m {
                            eff_apron_d = eff_apron_d.min(cap);
                        }

                        // Verify the cut window does not collide with a junction polygon, curb ramp,
                        // sharp hairpin switchback (> 55 deg bend), or another ground carriageway,
                        // and actually lands on a ground sidewalk.
                        let mut blocked = host_walk_total_m <= kerb_w + 0.05 || eff_apron_d <= kerb_w + 0.02;
                        if !blocked {
                            let (_, t_lo) = sample_polyline(kerb_edge, &cum, s_wing_lo);
                            let (_, t_hi) = sample_polyline(kerb_edge, &cum, s_wing_hi);
                            if dot(t_lo, t_hi) < 0.55 {
                                blocked = true;
                            }
                        }
                        if !blocked {
                            for &s_probe in &[s_wing_lo, s_throat_lo, s_center, s_throat_hi, s_wing_hi] {
                                let (kp, t_dir) = sample_polyline(kerb_edge, &cum, s_probe);
                                let mut on = if side > 0 { right_normal(t_dir) } else { left_normal(t_dir) };
                                if dot(on, out_n) < 0.0 {
                                    on = [-on[0], -on[1]];
                                }
                                let p_near = add(kp, scale(on, kerb_w.max(0.15)));
                                let p_mid = add(kp, scale(on, eff_apron_d * 0.55));
                                let p_back = add(kp, scale(on, eff_apron_d));
                                if inside_any_ground_road(p_near)
                                    || inside_any_ground_road(p_mid)
                                    || inside_any_ground_road(p_back)
                                {
                                    blocked = true;
                                    break;
                                }
                                for j in &jlayout.junctions {
                                    if j.level_id != 0 {
                                        continue;
                                    }
                                    if j.curb_ramps.iter().any(|r| dist(kp, r.kerb_point) < r.width_m * 0.5 + drv_wing) {
                                        blocked = true;
                                        break;
                                    }
                                }
                                if blocked {
                                    break;
                                }
                            }
                        }

                        if !blocked {
                            let apron_poly = build_curved_apron_poly(
                                kerb_edge,
                                &cum,
                                side,
                                out_n,
                                s_wing_lo,
                                s_throat_lo,
                                s_throat_hi,
                                s_wing_hi,
                                eff_apron_d,
                            );
                            // Also verify the full curved apron polygon does not overlap any ground
                            // carriageway or junction (e.g. tight curved alleys or acute merges).
                            let abb = crate::geom2d::bbox(&apron_poly);
                            let apron_hits_road = jlayout
                                .trimmed_corridors
                                .iter()
                                .filter(|otc| otc.level_id == 0)
                                .flat_map(|otc| otc.all_carriageway_polygons())
                                .chain(
                                    jlayout
                                        .junctions
                                        .iter()
                                        .filter(|j| j.level_id == 0 && j.polygon.len() >= 3)
                                        .map(|j| &j.polygon),
                                )
                                .any(|rp| {
                                    crate::geom2d::bboxes_overlap(abb, crate::geom2d::bbox(rp), 0.02)
                                        && polygons_strictly_overlap(&apron_poly, rp, 0.05)
                                });
                            if apron_hits_road {
                                continue;
                            }
                            let inner_depth = dot(sub(inner_pt, kerb_pt), out_n);
                            let final_inner = if inner_depth >= host_walk_total_m {
                                inner_pt
                            } else {
                                add(kerb_pt, scale(out_n, host_walk_total_m))
                            };
                            // Private pad sits strictly behind the sidewalk back edge (`host_walk_total_m`),
                            // clipped clear of all roads, sidewalks, and parking-lot polygons (zero overlap!).
                            let pad_poly = if inner_depth > host_walk_total_m + 0.15 {
                                let pad_len = inner_depth - host_walk_total_m;
                                let pad_mid = add(kerb_pt, scale(out_n, host_walk_total_m + pad_len * 0.5));
                                clip_pad_clear(rect_poly(pad_mid, out_n, pad_len * 0.5, try_w * 0.5))
                            } else {
                                Vec::new()
                            };

                            return Some(DrivewaySpec {
                                id,
                                source_id,
                                corridor_idx: Some(ci),
                                curb_point: kerb_pt,
                                inner_point: final_inner,
                                width_m: try_w,
                                wing_m: drv_wing,
                                lip_height_m: drv_lip,
                                apron_polygon: apron_poly,
                                pad_polygon: pad_poly,
                                archetype,
                                side,
                                s_wing_lo,
                                s_throat_lo,
                                s_throat_hi,
                                s_wing_hi,
                                apron_depth_m: eff_apron_d,
                                host_walk_total_m,
                                red_tip_m: red_tip_default_m,
                                outward_normal: out_n,
                                carved: true,
                            });
                        }
                    }
                }
            }
            // A curbed street was matched, but no collision-free curb cut fits (too close to a
            // junction, curb ramp, or narrow/blocked walk): drop cleanly instead of pasting an
            // overlapping uncarved rectangle onto paving or markings!
            return None;
        }

        // Unattached / kerb-free rural fallback (no curbed sidewalk nearby): clip BOTH apron and
        // pad strictly outside all same-level ground roads, junctions, and sidewalks so an
        // uncarved driveway can NEVER overlap paving or markings!
        let dir = normalize(sub(inner_pt, curb_hint));
        let len_m = dist(curb_hint, inner_pt).max(drv_apron_d + clear_path_min);
        let apron_mid = add(curb_hint, scale(dir, drv_apron_d * 0.5));
        let raw_apron = rect_poly(apron_mid, dir, drv_apron_d * 0.5, (width_m + 2.0 * drv_wing) * 0.5);
        let apron_poly = clip_against(&raw_apron, &paving_clip_obstacles)
            .into_iter()
            .max_by(|a, b| polygon_area(&a.outer).total_cmp(&polygon_area(&b.outer)))
            .filter(|s| s.outer.len() >= 3 && polygon_area(&s.outer) > 0.25)
            .map(|s| s.outer)
            .unwrap_or_default();
        if apron_poly.is_empty() {
            return None;
        }
        let pad_len = (len_m - drv_apron_d).max(0.0);
        let pad_poly = if pad_len > 0.2 {
            let pad_mid = add(curb_hint, scale(dir, drv_apron_d + pad_len * 0.5));
            clip_pad_clear(rect_poly(pad_mid, dir, pad_len * 0.5, width_m * 0.5))
        } else {
            Vec::new()
        };
        Some(DrivewaySpec {
            id,
            source_id,
            corridor_idx: None,
            curb_point: curb_hint,
            inner_point: inner_pt,
            width_m,
            wing_m: drv_wing,
            lip_height_m: drv_lip,
            apron_polygon: apron_poly,
            pad_polygon: pad_poly,
            archetype,
            side: 0,
            s_wing_lo: 0.0,
            s_throat_lo: 0.0,
            s_throat_hi: 0.0,
            s_wing_hi: 0.0,
            apron_depth_m: drv_apron_d,
            host_walk_total_m: drv_apron_d + clear_path_min,
            red_tip_m: red_tip_default_m,
            outward_normal: dir,
            carved: false,
        })
    };

    // 1. S5 Driveways (explicit source driveways: residential garages, double garages, drive-throughs).
    for d in &source.driveways {
        let archetype = classify_source_driveway(&d.id, d.width_m, res_total_max, two_way_max);
        let min_cut_w = clear_path_min.min(res_cut_max);
        let w = match d.width_m {
            Some(explicit) if explicit.is_finite() && explicit > 0.1 => {
                explicit.clamp(min_cut_w, ind_two_way_max)
            }
            _ => match archetype {
                DrivewayArchetype::ResidentialGarage => {
                    let low = d.id.to_ascii_lowercase();
                    if low.contains("double") || low.contains("2car") {
                        (res_cut_max * 2.0).min(two_way_max)
                    } else {
                        res_cut_max
                    }
                }
                DrivewayArchetype::CommercialDriveThrough => comm_dt_default_w,
                DrivewayArchetype::ParkingLotEntry => two_way_max,
            },
        };
        if let Some(spec) = make_driveway_spec(
            stable_id("driveway", &d.id),
            d.id.clone(),
            archetype,
            d.curb_point,
            d.inner_point,
            w,
            None,
            None,
        ) {
            out.driveways.push(spec);
        }
    }

    // 2. S5 Surface Parking Lots: clip strictly outside all same-level ground roads & sidewalks,
    //    fit aisle(s) along long axis, lay out 90/60/45/parallel stalls, accessible stalls,
    //    end islands, and commercial `twoWayMax` entry driveway curb cut.
    for lot in &source.lots {
        if lot.polygon.len() < 3 || polygon_area(&lot.polygon) < stall_w * stall_l {
            continue;
        }
        let lot_id = stable_id("lot", &lot.id);
        let mut raw_poly = lot.polygon.clone();
        ensure_positive_winding(&mut raw_poly);
        let raw_center = polygon_centroid(&raw_poly);

        // Clip parking lot polygon strictly clear of all ground carriageways, junctions, and
        // sidewalks so OSM surface lots enclosing service aisles or bleeding across curbs NEVER
        // create road/sidewalk/marking overlaps!
        let mut clipped_shapes: Vec<(Vec<P2>, Vec<Vec<P2>>)> = clip_against(&raw_poly, &paving_clip_obstacles)
            .into_iter()
            .filter(|sh| sh.outer.len() >= 3 && polygon_area(&sh.outer) >= stall_w * stall_l)
            .map(|sh| (sh.outer, sh.holes))
            .collect();
        if clipped_shapes.is_empty() {
            continue;
        }
        clipped_shapes.sort_by(|a, b| polygon_area(&b.0).total_cmp(&polygon_area(&a.0)));
        let poly = clipped_shapes[0].0.clone();
        let (mn, mx) = crate::geom2d::bbox(&poly);
        let dx = mx[0] - mn[0];
        let dz = mx[1] - mn[1];
        let long_x = dx >= dz;
        let aisle_dir = if long_x { [1.0, 0.0] } else { [0.0, 1.0] };
        let cross_dir = right_normal(aisle_dir);
        let center = polygon_centroid(&poly);

        // Two-way aisle width = 2 * urban lane width (from rulebook!).
        let aisle_w = (lane_w * 2.0).min((if long_x { dz } else { dx }) * 0.4);
        let long_span = if long_x { dx } else { dz };
        let half_span = (long_span * 0.5 - stall_w).max(stall_w);

        let aisles = if !lot.aisles.is_empty() {
            lot.aisles.clone()
        } else {
            vec![vec![
                sub(center, scale(aisle_dir, half_span)),
                add(center, scale(aisle_dir, half_span)),
            ]]
        };

        let (eff_w, eff_l, angle_rad) = match lot.stall_angle {
            LotStallAngle::Parallel => (par_w, par_l, 0.0),
            LotStallAngle::Deg45 => (stall_w, stall_l, std::f64::consts::FRAC_PI_4),
            LotStallAngle::Deg60 => (stall_w, stall_l, std::f64::consts::FRAC_PI_3),
            LotStallAngle::Deg90 => (stall_w, stall_l, std::f64::consts::FRAC_PI_2),
        };
        let pitch = match lot.stall_angle {
            LotStallAngle::Parallel => par_l,
            LotStallAngle::Deg90 => stall_w,
            LotStallAngle::Deg45 | LotStallAngle::Deg60 => stall_w / angle_rad.sin().max(0.5),
        };
        let bay_depth = match lot.stall_angle {
            LotStallAngle::Parallel => par_w,
            LotStallAngle::Deg90 => stall_l,
            LotStallAngle::Deg45 | LotStallAngle::Deg60 => {
                stall_l * angle_rad.sin() + stall_w * angle_rad.cos()
            }
        };

        let mut stalls = Vec::new();
        let mut end_islands = Vec::new();
        let mut ada_access_aisles = Vec::new();
        let mut ada_sign_posts = Vec::new();
        for (ai, aisle) in aisles.iter().enumerate() {
            if aisle.len() < 2 {
                continue;
            }
            let ad = normalize(sub(*aisle.last().unwrap(), aisle[0]));
            let cn = right_normal(ad);
            let alen = dist(aisle[0], *aisle.last().unwrap());
            let usable = (alen - 2.0 * stall_w).max(0.0);
            let base_heading = ad[1].atan2(ad[0]);
            let sin_ang = if lot.stall_angle == LotStallAngle::Parallel {
                1.0
            } else {
                angle_rad.sin().max(0.5)
            };

            for side_sgn in [-1.0f64, 1.0] {
                let row_offset = aisle_w * 0.5 + bay_depth * 0.5;
                for end_s in [stall_w * 0.5, alen - stall_w * 0.5] {
                    let ic = add(add(aisle[0], scale(ad, end_s)), scale(cn, side_sgn * row_offset));
                    let island = rect_poly(ic, ad, stall_w * 0.45, bay_depth * 0.45);
                    if island.iter().all(|&pt| point_in_polygon(pt, &poly)) {
                        end_islands.push(island);
                    }
                }
                let mut cursor_s = stall_w;
                let mut k = 0usize;
                let row_end_s = stall_w + usable;
                while cursor_s + pitch <= row_end_s + 1e-4 {
                    let is_ada = ai == 0 && side_sgn < 0.0 && k == 0;
                    let this_w = if is_ada && lot.stall_angle != LotStallAngle::Parallel {
                        eff_w.max(ada_stall_w)
                    } else {
                        eff_w
                    };
                    let this_pitch = match lot.stall_angle {
                        LotStallAngle::Parallel => par_l,
                        LotStallAngle::Deg90 => this_w,
                        LotStallAngle::Deg45 | LotStallAngle::Deg60 => this_w / sin_ang,
                    };
                    if cursor_s + this_pitch > row_end_s + 1e-4 {
                        break;
                    }
                    let s_mid = cursor_s + this_pitch * 0.5;
                    let sc = add(add(aisle[0], scale(ad, s_mid)), scale(cn, side_sgn * row_offset));
                    let stall_heading = base_heading + side_sgn * angle_rad;
                    let sdir = [stall_heading.cos(), stall_heading.sin()];
                    let spoly = rect_poly(sc, sdir, eff_l * 0.5, this_w * 0.5);
                    if spoly.iter().all(|&pt| point_in_polygon(pt, &poly)) {
                        stalls.push(LotStallSpec {
                            id: stable_id("lotstall", &format!("{lot_id}:{ai}:{side_sgn}:{k}")),
                            lot_id,
                            angle: lot.stall_angle,
                            accessible: is_ada,
                            center: sc,
                            heading_rad: stall_heading,
                            width_m: this_w,
                            length_m: eff_l,
                            polygon: spoly,
                        });
                        if is_ada {
                            // Head/front curb sign post: strictly on the far curb side of the ADA
                            // stall away from the driving aisle (`+sdir` for 45/60/90°, `+cn*side_sgn`
                            // for parallel), facing back toward the stall/approaching driver!
                            let head_dir = if lot.stall_angle == LotStallAngle::Parallel {
                                scale(cn, side_sgn)
                            } else {
                                sdir
                            };
                            let head_reach = if lot.stall_angle == LotStallAngle::Parallel {
                                this_w * 0.5 + curb_h * 1.5
                            } else {
                                eff_l * 0.5 + curb_h * 1.5
                            };
                            let sign_pos = add(sc, scale(head_dir, head_reach));
                            // World yaw convention `atan2(dx, dz)` facing back toward the stall (`-head_dir`).
                            let face_yaw = (-head_dir[0]).atan2(-head_dir[1]);
                            ada_sign_posts.push((sign_pos, face_yaw));

                            // Reserve a striped 5-8 ft ADA access aisle strictly beside the ADA stall
                            // before the next stall starts (zero overlap with stall 0 or stall 1).
                            let want_aisle_w = if cursor_s + this_pitch + ada_aisle_w_van / sin_ang + pitch <= row_end_s {
                                ada_aisle_w_van
                            } else {
                                ada_aisle_w_std
                            };
                            let aisle_pitch = want_aisle_w / sin_ang;
                            if cursor_s + this_pitch + aisle_pitch <= row_end_s + 1e-4 {
                                let a_mid = cursor_s + this_pitch + aisle_pitch * 0.5;
                                let ac = add(add(aisle[0], scale(ad, a_mid)), scale(cn, side_sgn * row_offset));
                                let apoly = if lot.stall_angle == LotStallAngle::Parallel {
                                    rect_poly(ac, ad, want_aisle_w * 0.5, this_w * 0.5)
                                } else {
                                    rect_poly(ac, sdir, eff_l * 0.5, want_aisle_w * 0.5)
                                };
                                if apoly.iter().all(|&pt| point_in_polygon(pt, &poly)) {
                                    ada_access_aisles.push(apoly);
                                    cursor_s += aisle_pitch;
                                }
                            }
                        }
                    }
                    cursor_s += this_pitch;
                    k += 1;
                }
            }
        }

        // Commercial `twoWayMax` entry driveway linking lot `entry_point` to nearest ground curbed street
        // (unless an explicit mouth driveway already serves this lot entry!).
        let mut entry_driveway_id = out
            .driveways
            .iter()
            .find(|d| dist(d.curb_point, lot.entry_point) < two_way_max || dist(d.inner_point, lot.entry_point) < two_way_max)
            .map(|d| d.id);
        if entry_driveway_id.is_none() {
            let mut nearest_curb: Option<(usize, P2, f64)> = None;
            for (ci, (tc, sec)) in jlayout.trimmed_corridors.iter().zip(sections.iter()).enumerate() {
                if tc.level_id != 0 || tc.centerline.len() < 2 {
                    continue;
                }
                if let Some((_, u_in, d_c, _)) = project_point_to_polyline(raw_center, &tc.centerline) {
                    let kerb_edge = if u_in >= 0.0 { &tc.right_kerb_edge } else { &tc.left_kerb_edge };
                    if kerb_edge.len() >= 2 {
                        if let Some((_, _, d_k, k_pt)) = project_point_to_polyline(lot.entry_point, kerb_edge) {
                            if nearest_curb.is_none_or(|b| d_k < b.2) {
                                nearest_curb = Some((ci, k_pt, d_k));
                            }
                        }
                    } else if nearest_curb.is_none_or(|b| d_c < b.2) {
                        let (_, _, _, q) = project_point_to_polyline(lot.entry_point, &tc.centerline).unwrap();
                        let toward = normalize(sub(raw_center, q));
                        nearest_curb = Some((ci, add(q, scale(toward, sec.max_carriage_half())), d_c));
                    }
                }
            }
            if let Some((_, kerb_hint, _)) = nearest_curb {
                let did = stable_id("lotentry", &lot.id);
                let inner_target = if point_in_polygon(lot.entry_point, &raw_poly) {
                    lot.entry_point
                } else {
                    raw_center
                };
                if let Some(spec) = make_driveway_spec(
                    did,
                    format!("entry:{}", lot.id),
                    DrivewayArchetype::ParkingLotEntry,
                    kerb_hint,
                    inner_target,
                    two_way_max,
                    None,
                    None,
                ) {
                    out.driveways.push(spec);
                    entry_driveway_id = Some(did);
                }
            }
        }

        let _ = cross_dir;
        out.parking_lots.push(ParkingLotLayout {
            id: lot_id,
            source_id: lot.id.clone(),
            polygon: poly,
            clipped_shapes,
            aisles,
            stalls,
            end_islands,
            ada_access_aisles,
            ada_sign_posts,
            entry_driveway_id,
        });
    }

    // 2b. S5 Parking Garage Portals (`source.garages`): depressed curb apron across level sidewalk,
    //     retaining cheek walls, overhead `MAX HT` clearance bar, center gate island, and
    //     RHT/LHT-mirrored entry/exit ramp lanes!
    let find_nearest_ground_kerb = |pt: P2, skip_service: bool| -> Option<(usize, P2, P2, f64)> {
        let mut best: Option<(usize, P2, P2, f64, f64)> = None;
        for (ci, (tc, (c, sec))) in jlayout
            .trimmed_corridors
            .iter()
            .zip(net.corridors.iter().zip(sections.iter()))
            .enumerate()
        {
            if tc.level_id != 0 || tc.centerline.len() < 2 || c.is_pedestrian_only() {
                continue;
            }
            if skip_service && c.highway == "service" {
                continue;
            }
            let Some((_, u_in, _, q_cl)) = project_point_to_polyline(pt, &tc.centerline) else {
                continue;
            };
            let side: i8 = if u_in >= 0.0 { 1 } else { -1 };
            let kerb_edge = if side > 0 { &tc.right_kerb_edge } else { &tc.left_kerb_edge };
            let walk_w = if side > 0 { sec.walk_right_m } else { sec.walk_left_m };
            let kerb_w = if side > 0 { sec.kerb_width_right_m } else { sec.kerb_width_left_m };
            let (k_pt, d_k) = if kerb_edge.len() >= 2 {
                let Some((_, _, dk, kp)) = project_point_to_polyline(pt, kerb_edge) else {
                    continue;
                };
                (kp, dk)
            } else {
                let toward = normalize(sub(pt, q_cl));
                let kp = add(q_cl, scale(toward, sec.max_carriage_half()));
                (kp, dist(pt, kp))
            };
            let max_reach = kerb_w + walk_w + lane_w * 8.0;
            if d_k <= max_reach && best.is_none_or(|b| d_k < b.4) {
                let mut in_dir = normalize(sub(pt, k_pt));
                if dist(pt, k_pt) < 0.2 {
                    in_dir = normalize(sub(k_pt, q_cl));
                }
                best = Some((ci, k_pt, in_dir, kerb_w + walk_w, d_k));
            }
        }
        best.map(|(ci, kp, dir, wt, _)| (ci, kp, dir, wt))
    };

    for g in &source.garages {
        let gid = stable_id("garage-portal", &g.id);
        let host = find_nearest_ground_kerb(g.pos, true)
            .or_else(|| find_nearest_ground_kerb(g.pos, false));
        let (corridor_idx, curb_hint, inward_hint, fallback_walk_tot) = match host {
            Some((ci, kp, dir, wt)) => (Some(ci), kp, dir, wt.max(drv_apron_d + clear_path_min)),
            None => (None, g.pos, [0.0, 1.0], drv_apron_d + clear_path_min),
        };
        let want_w = two_way_max;
        let inner_target = add(curb_hint, scale(inward_hint, fallback_walk_tot + lane_w * 2.5));
        let did = stable_id("garage-drv", &g.id);
        let (driveway_id, curb_pt, inward_dir, eff_w, host_walk_tot, apron_poly) =
            if let Some(spec) = make_driveway_spec(
                did,
                format!("garage:{}", g.id),
                DrivewayArchetype::ParkingLotEntry,
                curb_hint,
                inner_target,
                want_w,
                None,
                None,
            ) {
                let c_pt = spec.curb_point;
                let in_d = spec.outward_normal;
                let w = spec.width_m;
                let wt = spec.host_walk_total_m;
                let ap = spec.apron_polygon.clone();
                out.driveways.push(spec);
                (Some(did), c_pt, in_d, w, wt, ap)
            } else {
                let ap = clip_pad_clear(rect_poly(
                    add(curb_hint, scale(inward_hint, fallback_walk_tot + drv_apron_d * 0.5)),
                    inward_hint,
                    drv_apron_d * 0.5,
                    want_w * 0.5,
                ));
                (None, curb_hint, inward_hint, want_w, fallback_walk_tot, ap)
            };

        let rn = right_normal(inward_dir);
        let ramp_len = (par_l * 1.6).max(lane_w * 2.6);
        let wall_thick = barrier_w.max(curb_h * 2.0);
        let wall_start = host_walk_tot;
        let wall_mid = add(curb_pt, scale(inward_dir, wall_start + ramp_len * 0.5));
        let half_throat = eff_w * 0.5;
        let left_cheek = clip_pad_clear(rect_poly(
            add(wall_mid, scale(rn, -(half_throat + wall_thick * 0.5))),
            inward_dir,
            ramp_len * 0.5,
            wall_thick * 0.5,
        ));
        let right_cheek = clip_pad_clear(rect_poly(
            add(wall_mid, scale(rn, half_throat + wall_thick * 0.5)),
            inward_dir,
            ramp_len * 0.5,
            wall_thick * 0.5,
        ));

        let center_gate_island = if eff_w >= lane_w * 1.6 {
            let isl_len = (ramp_len * 0.45).max(curb_h * 8.0);
            let isl_w = (curb_h * 3.0).min(eff_w * 0.14);
            let isl_c = add(curb_pt, scale(inward_dir, wall_start + isl_len * 0.5 + 0.4));
            let poly = clip_pad_clear(rect_poly(isl_c, inward_dir, isl_len * 0.5, isl_w * 0.5));
            if poly.len() >= 3 { Some(poly) } else { None }
        } else {
            None
        };

        let bar_c = add(curb_pt, scale(inward_dir, wall_start + 0.5));
        let clearance_bar_line = [
            add(bar_c, scale(rn, -half_throat)),
            add(bar_c, scale(rn, half_throat)),
        ];
        let max_height_m = g
            .maxheight_m
            .filter(|h| h.is_finite() && *h > 1.5)
            .unwrap_or(garage_default_clearance_m);

        // Mirror entry/exit ramp lanes via `DrivingSide::sign()`:
        // RHT (`+1`): entry on right (`+rn`), exit on left (`-rn`).
        // LHT (`-1`): entry on left (`-rn`), exit on right (`+rn`).
        let lane_off = (half_throat * 0.5).max(curb_h * 3.0);
        let entry_off = side_polarity * lane_off;
        let exit_off = -side_polarity * lane_off;
        let p_entry_0 = add(curb_pt, scale(rn, entry_off));
        let p_entry_1 = add(p_entry_0, scale(inward_dir, wall_start + ramp_len));
        let p_exit_1 = add(curb_pt, scale(rn, exit_off));
        let p_exit_0 = add(p_exit_1, scale(inward_dir, wall_start + ramp_len));
        let portal_center = add(curb_pt, scale(inward_dir, wall_start + 0.5));

        out.garage_portals.push(GaragePortalSpec {
            id: gid,
            source_id: g.id.clone(),
            corridor_idx,
            driveway_id,
            curb_point: curb_pt,
            portal_center,
            inward_dir,
            width_m: eff_w,
            max_height_m,
            apron_polygon: apron_poly,
            cheek_wall_polygons: [left_cheek, right_cheek],
            center_gate_island,
            clearance_bar_line,
            entry_lane_points: vec![p_entry_0, p_entry_1],
            exit_lane_points: vec![p_exit_0, p_exit_1],
            ramp_slope: ramp_slope_max,
        });
    }

    // 2c. S5 Commercial Drive-Throughs (`source.drive_throughs`): wide flared entry/exit aprons,
    //     exit stop bar behind the level sidewalk, one-way stacking loop (CCW in RHT so driver's
    //     left window faces building; CW in LHT so driver's right window faces building) + outer
    //     bypass lane + driver-side menu & pickup stations!
    let ccw_circulation = driving_side == eo_data::standards::DrivingSide::Right;
    for dt in &source.drive_throughs {
        let dt_id = stable_id("drive-through", &dt.id);
        let host = find_nearest_ground_kerb(dt.entry_pos, true)
            .or_else(|| find_nearest_ground_kerb(dt.entry_pos, false));
        let (corridor_idx, entry_kerb_hint, in_n_hint, fallback_walk_tot) = match host {
            Some((ci, kp, dir, wt)) => (Some(ci), kp, dir, wt.max(drv_apron_d + clear_path_min)),
            None => {
                let d = if dt.points.len() >= 2 {
                    normalize(sub(dt.points[1], dt.points[0]))
                } else {
                    [0.0, 1.0]
                };
                (None, dt.entry_pos, d, drv_apron_d + clear_path_min)
            }
        };
        let dt_lane_w = comm_dt_default_w.min(two_way_max);
        let loop_span = (par_l * 2.4).max(lane_w * 4.5);
        let loop_depth = (par_l * 2.2).max(lane_w * 4.0);
        // RHT CCW turns LEFT (`left_normal(in_n)`); LHT CW turns RIGHT (`right_normal(in_n)`).
        let turn_dir = if ccw_circulation {
            left_normal(in_n_hint)
        } else {
            right_normal(in_n_hint)
        };
        let exit_pos_hint = dt
            .exit_pos
            .or_else(|| dt.points.last().copied().filter(|&p| dist(p, dt.entry_pos) > 3.0))
            .unwrap_or_else(|| add(entry_kerb_hint, scale(turn_dir, loop_span)));
        let exit_kerb_hint = find_nearest_ground_kerb(exit_pos_hint, true)
            .or_else(|| find_nearest_ground_kerb(exit_pos_hint, false))
            .map(|(_, kp, _, _)| kp)
            .unwrap_or(exit_pos_hint);

        let entry_drv_id = stable_id("dt-entry-drv", &dt.id);
        let exit_drv_id = stable_id("dt-exit-drv", &dt.id);
        let entry_inner_hint = add(entry_kerb_hint, scale(in_n_hint, fallback_walk_tot + lane_w));
        let (entry_driveway_id, entry_curb, in_n, host_walk_tot, entry_apron_polygon) =
            if let Some(spec) = make_driveway_spec(
                entry_drv_id,
                format!("drivethru-entry:{}", dt.id),
                DrivewayArchetype::CommercialDriveThrough,
                entry_kerb_hint,
                entry_inner_hint,
                dt_lane_w,
                None,
                None,
            ) {
                let c_pt = spec.curb_point;
                let on = spec.outward_normal;
                let wt = spec.host_walk_total_m;
                let ap = spec.apron_polygon.clone();
                out.driveways.push(spec);
                (Some(entry_drv_id), c_pt, on, wt, ap)
            } else {
                let ap = clip_pad_clear(rect_poly(
                    add(entry_kerb_hint, scale(in_n_hint, fallback_walk_tot + drv_apron_d * 0.5)),
                    in_n_hint,
                    drv_apron_d * 0.5,
                    dt_lane_w * 0.5,
                ));
                (None, entry_kerb_hint, in_n_hint, fallback_walk_tot, ap)
            };

        let turn_n = if ccw_circulation {
            left_normal(in_n)
        } else {
            right_normal(in_n)
        };
        let exit_inner_hint = add(exit_kerb_hint, scale(in_n, host_walk_tot + lane_w));
        let (exit_driveway_id, exit_curb, exit_in_n, exit_walk_tot, exit_apron_polygon) =
            if let Some(spec) = make_driveway_spec(
                exit_drv_id,
                format!("drivethru-exit:{}", dt.id),
                DrivewayArchetype::CommercialDriveThrough,
                exit_kerb_hint,
                exit_inner_hint,
                dt_lane_w,
                None,
                None,
            ) {
                let c_pt = spec.curb_point;
                let on = spec.outward_normal;
                let wt = spec.host_walk_total_m;
                let ap = spec.apron_polygon.clone();
                out.driveways.push(spec);
                (Some(exit_drv_id), c_pt, on, wt, ap)
            } else {
                let ap = clip_pad_clear(rect_poly(
                    add(exit_kerb_hint, scale(in_n, host_walk_tot + drv_apron_d * 0.5)),
                    in_n,
                    drv_apron_d * 0.5,
                    dt_lane_w * 0.5,
                ));
                (None, exit_kerb_hint, in_n, host_walk_tot, ap)
            };

        // Exit stop bar strictly behind the level sidewalk clear path.
        let stop_back = exit_walk_tot + stop_bar_setback.min(0.6).max(0.3);
        let stop_c = add(exit_curb, scale(exit_in_n, stop_back));
        let exit_perp = right_normal(exit_in_n);
        let exit_stop_bar = [
            add(stop_c, scale(exit_perp, -dt_lane_w * 0.45)),
            add(stop_c, scale(exit_perp, dt_lane_w * 0.45)),
        ];

        // One-way stacking loop (respecting explicit points if >= 3, else rulebook-sized loop
        // oriented CCW for RHT and CW for LHT so the building sits on the driver's window side!).
        let stacking_loop_points = if dt.points.len() >= 3 {
            dt.points.clone()
        } else {
            let p0 = add(entry_curb, scale(in_n, host_walk_tot + 0.5));
            let p1 = add(p0, scale(in_n, loop_depth));
            let span_eff = dist(entry_curb, exit_curb).max(loop_span);
            let p2 = add(p1, scale(turn_n, span_eff));
            let p3 = stop_c;
            vec![p0, p1, p2, p3]
        };

        // Bypass / escape lane runs along the outer perimeter of the stacking loop (offset away
        // from the building side by `lane_w` so drivers can exit without waiting in queue).
        let outer_offset_sign = if ccw_circulation { 1.0 } else { -1.0 };
        let bypass_lane_points = crate::geom2d::offset_polyline(
            &stacking_loop_points,
            outer_offset_sign * lane_w,
        );

        let loop_cum = arc_lengths(&stacking_loop_points);
        let loop_len = *loop_cum.last().unwrap_or(&1.0);
        let s_menu = loop_len * 0.40;
        let s_pickup = loop_len * 0.72;
        let (pm, dm) = sample_polyline(&stacking_loop_points, &loop_cum, s_menu);
        let (pp, dp) = sample_polyline(&stacking_loop_points, &loop_cum, s_pickup);
        // Driver window faces LEFT of travel in RHT (`left_normal`), RIGHT in LHT (`right_normal`).
        let driver_normal = |tan: P2| {
            if ccw_circulation {
                left_normal(tan)
            } else {
                right_normal(tan)
            }
        };
        let window_off = dt_lane_w * 0.5 + 0.45;
        let menu_zone = (add(pm, scale(driver_normal(dm), window_off)), s_menu);
        let pickup_zone = (add(pp, scale(driver_normal(dp), window_off)), s_pickup);

        let raw_stack_poly = crate::geom2d::strip_polygon(
            &stacking_loop_points,
            |_| -dt_lane_w * 0.5,
            |_| dt_lane_w * 0.5,
        );
        let stacking_polygon = clip_pad_clear(raw_stack_poly);

        out.drive_throughs.push(DriveThroughSpec {
            id: dt_id,
            source_id: dt.id.clone(),
            corridor_idx,
            entry_driveway_id,
            exit_driveway_id,
            entry_apron_polygon,
            exit_apron_polygon,
            exit_stop_bar,
            stacking_loop_points,
            stacking_polygon,
            bypass_lane_points,
            menu_zone,
            pickup_zone,
            ccw_circulation,
            max_height_m: dt.maxheight_m,
        });
    }

    // Also emit `DriveThroughSpec` for any OSM `service=drive-through` corridor (`c.drive_through`)
    // not already represented in `source.drive_throughs`.
    for (ci, (tc, c)) in jlayout.trimmed_corridors.iter().zip(&net.corridors).enumerate() {
        if !c.drive_through || tc.level_id != 0 || tc.centerline.len() < 2 {
            continue;
        }
        let p_entry = tc.centerline[0];
        if out.drive_throughs.iter().any(|existing| {
            existing
                .stacking_loop_points
                .first()
                .is_some_and(|&p| dist(p, p_entry) < lane_w * 2.0)
        }) {
            continue;
        }
        let dt_lane_w = comm_dt_default_w.min(two_way_max);
        let loop_pts = tc.centerline.clone();
        let loop_cum = arc_lengths(&loop_pts);
        let loop_len = *loop_cum.last().unwrap_or(&1.0);
        let s_menu = loop_len * 0.40;
        let s_pickup = loop_len * 0.72;
        let (pm, dm) = sample_polyline(&loop_pts, &loop_cum, s_menu);
        let (pp, dp) = sample_polyline(&loop_pts, &loop_cum, s_pickup);
        let (pe, de) = sample_polyline(&loop_pts, &loop_cum, (loop_len - stop_bar_setback).max(0.0));
        let driver_normal = |tan: P2| {
            if ccw_circulation {
                left_normal(tan)
            } else {
                right_normal(tan)
            }
        };
        let window_off = dt_lane_w * 0.5 + 0.45;
        let exit_perp = right_normal(de);
        let outer_offset_sign = if ccw_circulation { 1.0 } else { -1.0 };
        out.drive_throughs.push(DriveThroughSpec {
            id: stable_id("drive-through-corr", &c.id.to_string()),
            source_id: c.source_way_ids.first().cloned().unwrap_or_else(|| c.id.to_string()),
            corridor_idx: Some(ci),
            entry_driveway_id: None,
            exit_driveway_id: None,
            entry_apron_polygon: Vec::new(),
            exit_apron_polygon: Vec::new(),
            exit_stop_bar: [
                add(pe, scale(exit_perp, -dt_lane_w * 0.45)),
                add(pe, scale(exit_perp, dt_lane_w * 0.45)),
            ],
            stacking_loop_points: loop_pts.clone(),
            stacking_polygon: Vec::new(), // corridor carriageway already meshes this surface!
            bypass_lane_points: crate::geom2d::offset_polyline(&loop_pts, outer_offset_sign * lane_w),
            menu_zone: (add(pm, scale(driver_normal(dm), window_off)), s_menu),
            pickup_zone: (add(pp, scale(driver_normal(dp), window_off)), s_pickup),
            ccw_circulation,
            max_height_m: c.maxheight_m,
        });
    }

    // 3. S5 Commercial Drive-Throughs & Alleys: automatically detect dead-end `highway=service`
    //    corridors terminating cleanly at/behind a curbed through-street's sidewalk and carve
    //    a matching 3D commercial curb cut!
    for (sci, (tc_srv, (c_srv, sec_srv))) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
        .enumerate()
    {
        if tc_srv.level_id != 0 || c_srv.highway != "service" || tc_srv.centerline.len() < 2 {
            continue;
        }
        let n_pts = tc_srv.centerline.len();
        let motor_lanes = sec_srv
            .strips
            .iter()
            .filter(|s| s.kind.is_drivable_motor_lane())
            .count();
        let srv_w = sec_srv.carriage_left_m + sec_srv.carriage_right_m;
        let comm_cap = if motor_lanes <= 1 {
            (two_way_max - drv_wing).max(comm_dt_default_w)
        } else {
            two_way_max
        };
        let dt_width = srv_w.clamp(comm_dt_default_w, comm_cap);

        for (at_start, cluster_idx, end_pt, approach_dir) in [
            (
                true,
                c_srv.start_cluster,
                tc_srv.centerline[0],
                normalize(sub(tc_srv.centerline[0], tc_srv.centerline[1])),
            ),
            (
                false,
                c_srv.end_cluster,
                tc_srv.centerline[n_pts - 1],
                normalize(sub(tc_srv.centerline[n_pts - 1], tc_srv.centerline[n_pts - 2])),
            ),
        ] {
            if net.clusters.get(cluster_idx).is_none_or(|cl| cl.legs.len() != 1) {
                continue;
            }
            // Find nearest curbed non-service through-street kerb edge that this dead-end faces.
            let mut best_host: Option<(usize, P2, f64)> = None;
            for (hci, (tc_h, (c_h, sec_h))) in jlayout
                .trimmed_corridors
                .iter()
                .zip(net.corridors.iter().zip(sections.iter()))
                .enumerate()
            {
                if hci == sci || tc_h.level_id != 0 || c_h.highway == "service" || !sec_h.has_kerb {
                    continue;
                }
                let Some((_, u_in, _, _)) = project_point_to_polyline(end_pt, &tc_h.centerline) else {
                    continue;
                };
                let side: i8 = if u_in >= 0.0 { 1 } else { -1 };
                let walk_w = if side > 0 { sec_h.walk_right_m } else { sec_h.walk_left_m };
                let kerb_w = if side > 0 { sec_h.kerb_width_right_m } else { sec_h.kerb_width_left_m };
                if walk_w <= 0.1 {
                    continue;
                }
                let kerb_edge = if side > 0 { &tc_h.right_kerb_edge } else { &tc_h.left_kerb_edge };
                if kerb_edge.len() < 2 {
                    continue;
                }
                let Some((_, _, d_k, k_pt)) = project_point_to_polyline(end_pt, kerb_edge) else {
                    continue;
                };
                let reach = kerb_w + walk_w + drv_apron_d + lane_w;
                if d_k < kerb_w + 0.05 || d_k > reach {
                    continue;
                }
                let to_kerb = normalize(sub(k_pt, end_pt));
                if dot(approach_dir, to_kerb) < 0.35 {
                    continue;
                }
                if best_host.is_none_or(|b| d_k < b.2) {
                    best_host = Some((hci, k_pt, d_k));
                }
            }
            if let Some((_, kerb_hint, d_k)) = best_host {
                // Skip if an explicit driveway already occupies this curb point.
                let already_covered = out
                    .driveways
                    .iter()
                    .any(|d| dist(d.curb_point, kerb_hint) < (d.width_m + dt_width) * 0.5 + drv_wing);
                if already_covered {
                    continue;
                }
                let tag = if at_start { "s" } else { "e" };
                let src_id = format!("service-cut:{}:{tag}", c_srv.id);
                if let Some(spec) = make_driveway_spec(
                    stable_id("driveway-service", &src_id),
                    src_id,
                    DrivewayArchetype::CommercialDriveThrough,
                    kerb_hint,
                    end_pt,
                    dt_width,
                    Some((d_k - 0.02).max(0.0)),
                    Some(sci),
                ) {
                    if spec.carved {
                        out.driveways.push(spec);
                    }
                }
            }
        }
    }

    // 4. Coalesce overlapping / too-close carved cuts on the same `(corridor_idx, side)` whenever
    //    their flare wings come closer than `fullCurbBeforeSawcutMin` so adjacent cuts share one
    //    continuous depressed apron with zero overlapping triangles or sliver curbs!
    let mut uncarved: Vec<DrivewaySpec> = Vec::new();
    let mut grouped: BTreeMap<(usize, i8), Vec<DrivewaySpec>> = BTreeMap::new();
    for d in out.driveways.drain(..) {
        if d.carved {
            if let Some(ci) = d.corridor_idx {
                grouped.entry((ci, d.side)).or_default().push(d);
                continue;
            }
        }
        uncarved.push(d);
    }
    let mut id_remap: BTreeMap<u64, u64> = BTreeMap::new();
    let mut merged_carved: Vec<DrivewaySpec> = Vec::new();
    for ((ci, side), mut list) in grouped {
        list.sort_by(|a, b| a.s_wing_lo.total_cmp(&b.s_wing_lo));
        let tc = &jlayout.trimmed_corridors[ci];
        let kerb_edge = if side > 0 { &tc.right_kerb_edge } else { &tc.left_kerb_edge };
        let cum = arc_lengths(kerb_edge);

        let mut acc: Vec<DrivewaySpec> = Vec::with_capacity(list.len());
        for d in list {
            if let Some(prev) = acc.last_mut() {
                if d.s_wing_lo - prev.s_wing_hi < full_curb_min {
                    id_remap.insert(d.id, prev.id);
                    prev.s_throat_hi = prev.s_throat_hi.max(d.s_throat_hi);
                    prev.s_wing_hi = prev.s_wing_hi.max(d.s_wing_hi);
                    prev.width_m = prev.s_throat_hi - prev.s_throat_lo;
                    prev.apron_depth_m = prev.apron_depth_m.min(d.apron_depth_m);
                    prev.archetype = prev.archetype.max(d.archetype);
                    let s_mid = 0.5 * (prev.s_throat_lo + prev.s_throat_hi);
                    let (kpt, tan) = sample_polyline(kerb_edge, &cum, s_mid);
                    let mut out_n = if side > 0 { right_normal(tan) } else { left_normal(tan) };
                    if dot(out_n, prev.outward_normal) < 0.0 {
                        out_n = [-out_n[0], -out_n[1]];
                    }
                    prev.curb_point = kpt;
                    prev.outward_normal = out_n;
                    let inner_d = dot(sub(prev.inner_point, kpt), out_n)
                        .max(dot(sub(d.inner_point, kpt), out_n))
                        .max(prev.host_walk_total_m);
                    prev.inner_point = add(kpt, scale(out_n, inner_d));
                    prev.apron_polygon = build_curved_apron_poly(
                        kerb_edge,
                        &cum,
                        side,
                        out_n,
                        prev.s_wing_lo,
                        prev.s_throat_lo,
                        prev.s_throat_hi,
                        prev.s_wing_hi,
                        prev.apron_depth_m,
                    );
                    if inner_d > prev.host_walk_total_m + 0.15 {
                        let pad_len = inner_d - prev.host_walk_total_m;
                        let pad_mid = add(kpt, scale(out_n, prev.host_walk_total_m + pad_len * 0.5));
                        prev.pad_polygon = clip_pad_clear(rect_poly(pad_mid, out_n, pad_len * 0.5, prev.width_m * 0.5));
                    } else {
                        prev.pad_polygon.clear();
                    }
                    continue;
                }
            }
            acc.push(d);
        }
        merged_carved.extend(acc);
    }
    for lot in &mut out.parking_lots {
        if let Some(eid) = lot.entry_driveway_id {
            if let Some(&mapped) = id_remap.get(&eid) {
                lot.entry_driveway_id = Some(mapped);
            }
        }
    }
    for gp in &mut out.garage_portals {
        if let Some(did) = gp.driveway_id {
            if let Some(&mapped) = id_remap.get(&did) {
                gp.driveway_id = Some(mapped);
            }
        }
    }
    for dt in &mut out.drive_throughs {
        if let Some(did) = dt.entry_driveway_id {
            if let Some(&mapped) = id_remap.get(&did) {
                dt.entry_driveway_id = Some(mapped);
            }
        }
        if let Some(did) = dt.exit_driveway_id {
            if let Some(&mapped) = id_remap.get(&did) {
                dt.exit_driveway_id = Some(mapped);
            }
        }
    }
    out.driveways = merged_carved;
    out.driveways.extend(uncarved);
    // Clip any overlapping private setback pads against earlier pads so adjacent driveways
    // behind a sidewalk never produce z-fighting pad triangles.
    let mut emitted_pads: Vec<((P2, P2), Vec<P2>)> = Vec::new();
    for d in &mut out.driveways {
        if d.pad_polygon.len() < 3 {
            continue;
        }
        if !emitted_pads.is_empty() {
            d.pad_polygon = clip_against(&d.pad_polygon, &emitted_pads)
                .into_iter()
                .max_by(|a, b| polygon_area(&a.outer).total_cmp(&polygon_area(&b.outer)))
                .filter(|s| s.outer.len() >= 3 && polygon_area(&s.outer) > 0.15)
                .map(|s| s.outer)
                .unwrap_or_default();
        }
        if d.pad_polygon.len() >= 3 {
            let mut p = d.pad_polygon.clone();
            ensure_positive_winding(&mut p);
            emitted_pads.push((crate::geom2d::bbox(&p), p));
        }
    }

    // 5. S6 Corridor Roadside Bands (consumed directly by `eo-props`!) + Planting Strips & Verges.
    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if tc.level_id != 0 {
            continue;
        }
        for side_sgn in [-1i8, 1i8] {
            let walk_w = if side_sgn > 0 { sec.walk_right_m } else { sec.walk_left_m };
            let kerb_w = if side_sgn > 0 { sec.kerb_width_right_m } else { sec.kerb_width_left_m };
            let car_h = if side_sgn > 0 { sec.carriage_right_m } else { sec.carriage_left_m };
            if walk_w <= 0.1 {
                continue;
            }
            let furn_w = sec
                .strips
                .iter()
                .filter(|s| s.kind == StripKind::FurnishingPlanting && ((s.center_u() >= 0.0) == (side_sgn > 0)))
                .map(|s| s.width())
                .sum::<f64>();
            let edge_w = sec
                .strips
                .iter()
                .filter(|s| s.kind == StripKind::EdgeZone && ((s.center_u() >= 0.0) == (side_sgn > 0)))
                .map(|s| s.width())
                .sum::<f64>();
            let through_w = sec
                .strips
                .iter()
                .filter(|s| s.kind == StripKind::SidewalkThroughway && ((s.center_u() >= 0.0) == (side_sgn > 0)))
                .map(|s| s.width())
                .sum::<f64>();
            let furn_in = car_h + kerb_w + edge_w;
            let furn_out = furn_in + furn_w;
            let th_out = furn_out + through_w;
            out.bands.push(CorridorRoadsideBand {
                corridor_id: c.id,
                source_way_ids: c.source_way_ids.clone(),
                side: side_sgn,
                kerb_offset_m: car_h,
                furnishing_inner_m: furn_in,
                furnishing_outer_m: furn_out,
                throughway_inner_m: furn_out,
                throughway_outer_m: th_out,
                frontage_outer_m: car_h + kerb_w + walk_w,
            });
        }
    }

    // Emit exterior verge/ditch strips as explicit GrassVerge / Ditch roadside zones.
    for ext in &blocks.exterior_strips {
        if ext.kind == StripKind::Verge {
            out.roadside_zones.push(RoadsideZone {
                id: stable_id("verge", &ext.id.to_string()),
                kind: RoadsideZoneKind::GrassVerge,
                corridor_idx: Some(ext.corridor_idx),
                level_id: 0,
                polygon: ext.polygon.clone(),
                height_m: 0.0,
                provenance: ProvenanceKind::Rulebook,
            });
        }
    }

    // 6. S6 Mapped barriers (hedges, fences, walls, retaining walls, sound walls, guardrails, bollards).
    for b in &source.barriers {
        if b.points.len() < 2 {
            continue;
        }
        let kind = match b.kind {
            BarrierKind::Hedge => RoadsideZoneKind::Hedge,
            BarrierKind::FenceWood | BarrierKind::FenceChainLink | BarrierKind::FenceIron => RoadsideZoneKind::Fence,
            BarrierKind::GardenWall => RoadsideZoneKind::GardenWall,
            BarrierKind::RetainingWall => RoadsideZoneKind::RetainingWall,
            BarrierKind::SoundWall => RoadsideZoneKind::SoundWall,
            BarrierKind::Guardrail => RoadsideZoneKind::Guardrail,
            BarrierKind::BollardRow => RoadsideZoneKind::Bollard,
        };
        let half_thick = (barrier_w * 0.5).max(0.15);
        for (wi, pair) in b.points.windows(2).enumerate() {
            let d = dist(pair[0], pair[1]);
            if d < 0.05 {
                continue;
            }
            let dir = normalize(sub(pair[1], pair[0]));
            let mid = [(pair[0][0] + pair[1][0]) * 0.5, (pair[0][1] + pair[1][1]) * 0.5];
            out.roadside_zones.push(RoadsideZone {
                id: stable_id("barrier", &format!("{}:{wi}", b.id)),
                kind,
                corridor_idx: None,
                level_id: 0,
                polygon: rect_poly(mid, dir, d * 0.5, half_thick),
                height_m: if b.height_m > 0.0 { b.height_m } else { barrier_h },
                provenance: ProvenanceKind::OsmTag,
            });
        }
    }

    // 7. S6 Street trees & tree wells: survey trees FIRST, then rulebook-spaced fallback
    //    strictly inside furnishing/planting zones and clear of driveways (aprons, wings,
    //    clear-path crossings, red curb return tips, and pads), ramps, hydrants, and lanes!
    let is_tree_clear = |pt: P2, driveways: &[DrivewaySpec]| -> bool {
        for tc in &jlayout.trimmed_corridors {
            if tc.level_id == 0 && tc.all_carriageway_polygons().any(|p| point_in_polygon(pt, p)) {
                return false;
            }
        }
        for j in &jlayout.junctions {
            if j.level_id == 0 && point_in_polygon(pt, &j.polygon) {
                return false;
            }
            for r in &j.curb_ramps {
                if dist(pt, r.kerb_point) < r.width_m + basin_l {
                    return false;
                }
            }
        }
        if source.hydrants.iter().any(|&h| dist(pt, h) < tree_hydrant_clear) {
            return false;
        }
        for d in driveways {
            let clear_half = d.width_m * 0.5 + d.wing_m + d.red_tip_m + basin_l * 0.5;
            if dist(pt, d.curb_point) < clear_half {
                return false;
            }
            if d.apron_polygon.len() >= 3 && point_in_polygon(pt, &d.apron_polygon) {
                return false;
            }
            if d.pad_polygon.len() >= 3 && point_in_polygon(pt, &d.pad_polygon) {
                return false;
            }
            // Also exclude the entire driveway crossing strip across the sidewalk throughway.
            let rel = sub(pt, d.curb_point);
            let along_in = dot(rel, d.outward_normal);
            let perp = dot(rel, right_normal(d.outward_normal)).abs();
            if along_in >= -basin_w * 0.5 && along_in <= d.host_walk_total_m + basin_w * 0.5 && perp < clear_half {
                return false;
            }
        }
        true
    };

    for st in &source.trees {
        if is_tree_clear(st.pos, &out.driveways) {
            let tid = stable_id("tree", &st.id);
            out.trees.push(TreePlacement {
                id: tid,
                pos: st.pos,
                basin_width_m: basin_w,
                basin_length_m: basin_l,
                provenance: st.provenance,
            });
            out.roadside_zones.push(RoadsideZone {
                id: stable_id("treewell", &st.id),
                kind: RoadsideZoneKind::TreeWell,
                corridor_idx: None,
                level_id: 0,
                polygon: rect_poly(st.pos, [1.0, 0.0], basin_l * 0.5, basin_w * 0.5),
                height_m: 0.0,
                provenance: st.provenance,
            });
        }
    }

    // Rulebook-spaced trees along curbed corridors with a furnishing zone.
    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if tc.level_id != 0 || !sec.has_kerb || tc.centerline.len() < 2 {
            continue;
        }
        let cum = arc_lengths(&tc.centerline);
        let len_m = *cum.last().unwrap();
        if len_m < tree_spacing * 1.2 {
            continue;
        }
        let mut s = tree_spacing * 0.6;
        let mut idx = 0usize;
        while s < len_m - tree_spacing * 0.6 {
            let (p, dir) = sample_polyline(&tc.centerline, &cum, s);
            let rn = right_normal(dir);
            for (side_sgn, walk_w) in [(-1.0f64, sec.walk_left_m), (1.0f64, sec.walk_right_m)] {
                if walk_w < basin_w + clear_path_min {
                    continue;
                }
                let car_h = if side_sgn > 0.0 {
                    sec.carriageway_half_right_at(tc.trim_start_m + s)
                } else {
                    sec.carriageway_half_left_at(tc.trim_start_m + s)
                };
                let tree_pos = add(p, scale(rn, side_sgn * (car_h + curb_h + basin_w * 0.6)));
                if !is_tree_clear(tree_pos, &out.driveways) {
                    continue;
                }
                if out.trees.iter().any(|t| dist(t.pos, tree_pos) < tree_spacing * 0.65) {
                    continue;
                }
                let well = rect_poly(tree_pos, dir, basin_l * 0.5, basin_w * 0.5);
                if out.driveways.iter().any(|d| {
                    polygons_strictly_overlap(&well, &d.apron_polygon, 0.02)
                        || (!d.pad_polygon.is_empty() && polygons_strictly_overlap(&well, &d.pad_polygon, 0.02))
                }) {
                    continue;
                }
                let key = format!("{}:{side_sgn}:{idx}", c.id);
                out.trees.push(TreePlacement {
                    id: stable_id("tree", &key),
                    pos: tree_pos,
                    basin_width_m: basin_w,
                    basin_length_m: basin_l,
                    provenance: ProvenanceKind::Rulebook,
                });
                out.roadside_zones.push(RoadsideZone {
                    id: stable_id("treewell", &key),
                    kind: RoadsideZoneKind::TreeWell,
                    corridor_idx: Some(tc.corridor_idx),
                    level_id: 0,
                    polygon: well,
                    height_m: 0.0,
                    provenance: ProvenanceKind::Rulebook,
                });
            }
            s += tree_spacing;
            idx += 1;
        }
    }

    // Planted boulevard median islands (`CityBlock::planted_median_bed`): emit explicit
    // `RoadsideZoneKind::PlantingStrip` landscape beds + rulebook-spaced median avenue trees!
    let med_tree_step = (tree_spacing * 0.75).max(basin_l * 3.0);
    for b in &blocks.blocks {
        let Some(ref bed) = b.planted_median_bed else {
            continue;
        };
        if bed.len() < 3 {
            continue;
        }
        out.roadside_zones.push(RoadsideZone {
            id: stable_id("median-bed", &b.id.to_string()),
            kind: RoadsideZoneKind::PlantingStrip,
            corridor_idx: None,
            level_id: 0,
            polygon: bed.clone(),
            height_m: 0.0,
            provenance: ProvenanceKind::Rulebook,
        });
        // Find principal longitudinal axis of the planted median bed and space trees along its spine.
        let mut best_d2 = 0.0f64;
        let mut best_pair = (bed[0], bed[1]);
        for i in 0..bed.len() {
            for j in (i + 1)..bed.len() {
                let d2 = (bed[j][0] - bed[i][0]).powi(2) + (bed[j][1] - bed[i][1]).powi(2);
                if d2 > best_d2 {
                    best_d2 = d2;
                    best_pair = (bed[i], bed[j]);
                }
            }
        }
        let span = best_d2.sqrt();
        if span < med_tree_step {
            continue;
        }
        let dir = [
            (best_pair.1[0] - best_pair.0[0]) / span,
            (best_pair.1[1] - best_pair.0[1]) / span,
        ];
        let perp = right_normal(dir);
        let mut s = med_tree_step * 0.5;
        let mut tidx = 0usize;
        while s < span - med_tree_step * 0.4 {
            let base = add(best_pair.0, scale(dir, s));
            // Find cross-section chord across `bed` at `base` perpendicular to `dir`, and center tree!
            let mut hits: Vec<f64> = Vec::new();
            let n = bed.len();
            for k in 0..n {
                let a = sub(bed[k], base);
                let c = sub(bed[(k + 1) % n], base);
                let sa = dot(a, dir);
                let sc = dot(c, dir);
                if (sa <= 0.0 && sc > 0.0) || (sc <= 0.0 && sa > 0.0) {
                    let t = -sa / (sc - sa);
                    let u = dot(a, perp) + t * (dot(c, perp) - dot(a, perp));
                    hits.push(u);
                }
            }
            if hits.len() >= 2 {
                hits.sort_by(|a, b| a.total_cmp(b));
                let u_mid = 0.5 * (hits[0] + *hits.last().unwrap());
                let tree_pos = add(base, scale(perp, u_mid));
                if point_in_polygon(tree_pos, bed)
                    && is_tree_clear(tree_pos, &out.driveways)
                    && !out
                        .trees
                        .iter()
                        .any(|t| dist(t.pos, tree_pos) < med_tree_step * 0.6)
                {
                    let key = format!("med:{}:{tidx}", b.id);
                    out.trees.push(TreePlacement {
                        id: stable_id("tree", &key),
                        pos: tree_pos,
                        basin_width_m: basin_w,
                        basin_length_m: basin_l,
                        provenance: ProvenanceKind::Rulebook,
                    });
                    out.roadside_zones.push(RoadsideZone {
                        id: stable_id("treewell", &key),
                        kind: RoadsideZoneKind::TreeWell,
                        corridor_idx: None,
                        level_id: 0,
                        polygon: rect_poly(tree_pos, dir, basin_l * 0.5, basin_w * 0.5),
                        height_m: 0.0,
                        provenance: ProvenanceKind::Rulebook,
                    });
                }
            }
            s += med_tree_step;
            tidx += 1;
        }
    }

    Ok(out)
}

/// Append universal S6 terraced planting zones (`RoadsideZoneKind::Hedge` along curved
/// retaining-wall/curb/stair borders and `RoadsideZoneKind::PlantingStrip` inside every
/// teardrop terrace bed) emitted by solved `SwitchbackCorridor`s.
pub fn append_switchback_roadside_zones(
    access: &mut AccessAndRoadsideLayout,
    switchbacks: &crate::switchback::SwitchbackLayout,
) {
    for sb in &switchbacks.corridors {
        for hr in &sb.hedge_runs {
            if hr.footprint_polygon.len() < 3 {
                continue;
            }
            access.roadside_zones.push(RoadsideZone {
                id: stable_id("sb-zone-hedge", &hr.id.to_string()),
                kind: RoadsideZoneKind::Hedge,
                corridor_idx: Some(sb.corridor_idx),
                level_id: 0,
                polygon: hr.footprint_polygon.clone(),
                height_m: hr.height_m,
                provenance: ProvenanceKind::Rulebook,
            });
        }
        for ter in &sb.terraces {
            for (pi, poly) in ter.planting_polygons.iter().enumerate() {
                if poly.len() < 3 {
                    continue;
                }
                access.roadside_zones.push(RoadsideZone {
                    id: stable_id("sb-zone-bed", &format!("{}:{pi}", ter.id)),
                    kind: RoadsideZoneKind::PlantingStrip,
                    corridor_idx: Some(sb.corridor_idx),
                    level_id: 0,
                    polygon: poly.clone(),
                    height_m: 0.0,
                    provenance: ProvenanceKind::Rulebook,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::build_blocks_and_sidewalks;
    use crate::ingest::build_world_hardset_network;
    use crate::junction::build_junctions;
    use crate::network::clean_network;
    use crate::section::build_sections;

    #[test]
    fn builds_suburban_driveways_angled_and_90deg_parking_lots_and_clear_trees() {
        let src = build_world_hardset_network("suburban-culdesac-parking-lot").unwrap();
        let rb = Rulebook::bundled(&src.rulebook_id).unwrap();
        let net = clean_network(&src, &rb).unwrap();
        let secs = build_sections(&net, &rb).unwrap();
        let jl = build_junctions(&net, &secs, &rb).unwrap();
        let bl = build_blocks_and_sidewalks(&net, &secs, &jl, &rb).unwrap();
        let acc = build_access_and_roadside(&src, &net, &secs, &jl, &bl, &rb).unwrap();

        assert!(acc.driveways.len() >= 3, "expected explicit driveway + 2 lot entry driveways");
        assert!(acc.driveways.iter().all(|d| d.carved), "expected all suburban driveways carved into curbs");
        assert_eq!(acc.parking_lots.len(), 2, "expected 90-deg and 60-deg surface parking lots");
        for lot in &acc.parking_lots {
            assert!(!lot.stalls.is_empty(), "lot {} must generate stalls", lot.source_id);
            assert!(!lot.end_islands.is_empty(), "lot {} must generate end islands", lot.source_id);
        }
        for tree in &acc.trees {
            for tc in &jl.trimmed_corridors {
                assert!(!point_in_polygon(tree.pos, &tc.carriageway_polygon), "tree must never sit in a lane");
            }
        }
    }
}
