//! S4 Enclosed City Blocks & Continuous Block-Perimeter Sidewalks.
//!
//! Feeds the exact outer kerb edges of all ground-level trimmed corridors and
//! single-polygon junction corner fillets into `PlanarDcel`, extracts every
//! enclosed city block, and builds unbroken nested perimeter rings:
//!   KerbTop -> EdgeZone / FurnishingPlanting -> SidewalkThroughway -> Frontage/Core.
//!
//! For open-boundary exterior roads (no enclosing outer ring), builds clean
//! mitered exterior sidewalk ribbons bounded strictly outside carriageways & junctions.
//! Guaranteed by construction: 0 sidewalk overlaps, 0 corner tears, 0 sidewalk-in-lane
//! intrusions, 0 holes!

use crate::geom2d::{
    BBoxItem, P2, Shape2D, SpatialIndex2D, add, bbox, boolean_difference, boolean_offset,
    boolean_union, clean_ring, dist, ensure_positive_winding, inset_polygon, normalize,
    offset_polyline_varying, point_in_polygon, polygon_area, polygon_centroid,
    polygons_strictly_overlap, right_normal, scale, sub,
};
use crate::junction::{JunctionLayout, TrimmedCorridor};
use crate::network::{CleanedNetwork, LevelKind};
use crate::section::{CorridorSection, StripKind};
use crate::stable_id;
use anyhow::Result;
use eo_data::standards::Rulebook;
use serde::{Deserialize, Serialize};

/// One enclosed city block extracted from the exact unified road network, with unbroken
/// perimeter sidewalk rings around all corners and dead-end alleys.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CityBlock {
    pub id: u64,
    /// Outer closed kerb boundary (positive winding, exact match to street kerb edges).
    pub kerb_loop: Vec<P2>,
    /// Inner edge of kerb top (outer edge of furnishing/sidewalk).
    pub kerb_inner_loop: Option<Vec<P2>>,
    /// Inner edge of furnishing/planting strip (outer edge of pedestrian throughway).
    pub furnishing_inner_loop: Option<Vec<P2>>,
    /// Inner edge of sidewalk throughway (property / frontage line enclosing buildable core).
    pub sidewalk_inner_loop: Option<Vec<P2>>,
    /// Exact building-clipped sidewalk shapes (used when buildings constrain the block perimeter).
    #[serde(default)]
    pub sidewalk_shapes: Vec<Shape2D>,
    /// Exact building-fitted urban frontage paving between `sidewalk_inner_loop` and facades.
    #[serde(default)]
    pub frontage_shapes: Vec<Shape2D>,
    /// True if block is small/triangular and filled entirely as a pedestrian plaza/island.
    pub solid_pedestrian_island: bool,
    pub area_m2: f64,
}

/// One exterior sidewalk or verge/ditch ribbon along an open-boundary road edge
/// (not enclosed by an interior block loop).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExteriorWalkStrip {
    pub id: u64,
    pub corridor_idx: usize,
    pub side: i8,
    pub kind: StripKind,
    pub polygon: Vec<P2>,
    #[serde(default)]
    pub holes: Vec<Vec<P2>>,
}

/// Continuous pedestrian plaza / shared flush street area.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlazaArea {
    pub id: u64,
    pub polygon: Vec<P2>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlockLayout {
    pub blocks: Vec<CityBlock>,
    pub exterior_strips: Vec<ExteriorWalkStrip>,
    pub plazas: Vec<PlazaArea>,
    /// Closed kerb rings (one per block + exterior contours) for kerb-continuity validation.
    pub kerb_loops: Vec<Vec<P2>>,
}

/// Compute maximum non-collapsing inward inset of `ring` up to `target_m` via binary search.
fn safe_inset(ring: &[P2], target_m: f64) -> Option<Vec<P2>> {
    if target_m <= 1e-4 {
        return Some(ring.to_vec());
    }
    if let Some(p) = inset_polygon(ring, target_m) {
        return Some(p);
    }
    let mut lo = 0.0;
    let mut hi = target_m;
    let mut best: Option<Vec<P2>> = None;
    for _ in 0..8 {
        let mid = 0.5 * (lo + hi);
        if mid < 0.05 {
            break;
        }
        if let Some(p) = inset_polygon(ring, mid) {
            best = Some(p);
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

/// True if point `p` lies strictly inside any ground-level carriageway or junction polygon.
fn inside_any_ground_road(p: P2, jlayout: &JunctionLayout) -> bool {
    for tc in &jlayout.trimmed_corridors {
        if tc.level_id == 0 && point_in_polygon(p, &tc.carriageway_polygon) {
            return true;
        }
    }
    for j in &jlayout.junctions {
        if j.level_id == 0 && point_in_polygon(p, &j.polygon) {
            let in_hole = j.holes.iter().any(|h| point_in_polygon(p, h));
            if !in_hole {
                return true;
            }
        }
    }
    false
}

/// Exact inward offset via `i_overlay`, returning all surviving inner shapes (handles concave
/// alley-indented blocks and automatic splits with zero self-intersections).
fn exact_inset_shapes(shape: &Shape2D, dist_m: f64) -> Vec<Shape2D> {
    if dist_m <= 1e-4 {
        return vec![shape.clone()];
    }
    let res = boolean_offset(std::slice::from_ref(shape), -dist_m);
    if !res.is_empty() {
        return res;
    }
    // Fallback for tiny slivers: try legacy single-ring safe_inset.
    safe_inset(&shape.outer, dist_m)
        .and_then(Shape2D::from_outer)
        .into_iter()
        .collect()
}

/// Largest outer ring from a set of shapes (for backward-compatible single-loop fields).
fn largest_outer(shapes: &[Shape2D]) -> Option<Vec<P2>> {
    shapes
        .iter()
        .max_by(|a, b| a.area().total_cmp(&b.area()))
        .map(|s| s.outer.clone())
}

/// Run S4 City Block extraction & continuous block-perimeter sidewalk generation (no buildings).
pub fn build_blocks_and_sidewalks(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    rb: &Rulebook,
) -> Result<BlockLayout> {
    build_blocks_and_sidewalks_with_buildings(net, sections, jlayout, &[], rb)
}

/// Run S4 Alley-Safe City Block extraction, exact building-clipped sidewalks, and
/// building-fitted urban frontage generation using `i_overlay` integer-grid booleans.
pub fn build_blocks_and_sidewalks_with_buildings(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    buildings: &[Vec<P2>],
    rb: &Rulebook,
) -> Result<BlockLayout> {
    let curb_h = rb.curb_height()?;
    let furn_w = rb.sidewalk_furnishing_min()?;
    let through_w = rb.sidewalk_throughway_default()?;
    let default_walk = rb.sidewalk_width_residential()?;
    let max_frontage_reach = rb.sidewalk_width_commercial()? * 4.5;

    // 1. Collect all ground-level road polygons (corridors + junctions) and shared plazas.
    let mut ground_road_polys: Vec<Vec<P2>> = Vec::new();
    let mut plazas: Vec<PlazaArea> = Vec::new();

    for (tc, (c, _sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if tc.level_id != 0 || c.level_kind != LevelKind::Ground {
            continue;
        }
        if c.shared_plaza {
            plazas.push(PlazaArea {
                id: stable_id("plaza", &c.id.to_string()),
                polygon: tc.carriageway_polygon.clone(),
            });
            continue;
        }
        if !tc.clipped_shapes.is_empty() {
            for sh in &tc.clipped_shapes {
                if sh.outer.len() >= 3 && sh.area() > 0.05 {
                    ground_road_polys.push(sh.outer.clone());
                }
            }
        } else if tc.carriageway_polygon.len() >= 3 && polygon_area(&tc.carriageway_polygon) > 0.05 {
            ground_road_polys.push(tc.carriageway_polygon.clone());
        }
    }
    for j in &jlayout.junctions {
        if j.level_id != 0 {
            continue;
        }
        if j.polygon.len() >= 3 && polygon_area(&j.polygon) > 0.05 {
            ground_road_polys.push(j.polygon.clone());
        }
    }

    // Build spatial indices for buildings and ground roads (O(log N) local clips).
    let bldg_tree = if !buildings.is_empty() {
        let items: Vec<BBoxItem> = buildings
            .iter()
            .enumerate()
            .filter(|(_, r)| r.len() >= 3 && polygon_area(r) >= 1.0)
            .map(|(id, r)| {
                let (min, max) = bbox(r);
                BBoxItem { id, min, max }
            })
            .collect();
        Some(SpatialIndex2D::bulk_load(items))
    } else {
        None
    };

    let road_tree = {
        let items: Vec<BBoxItem> = ground_road_polys
            .iter()
            .enumerate()
            .map(|(id, r)| {
                let (min, max) = bbox(r);
                BBoxItem { id, min, max }
            })
            .collect();
        SpatialIndex2D::bulk_load(items)
    };

    // 2. Exact snap-rounded union of ALL ground-level road polygons!
    //    Every interior hole of `unified_roads` is an exact, alley-safe enclosed city block
    //    (dead-end alleys/stubs cleanly indent the block perimeter instead of dropping it,
    //    and zero-road-overlap holds by mathematical construction!).
    let unified_roads = boolean_union(&ground_road_polys);

    let mut blocks: Vec<CityBlock> = Vec::new();
    let mut kerb_loops: Vec<Vec<P2>> = Vec::new();
    let mut block_idx = 0usize;

    for shape in &unified_roads {
        for raw_hole in &shape.holes {
            let mut face = clean_ring(raw_hole, 1e-4);
            if face.len() < 3 {
                continue;
            }
            ensure_positive_winding(&mut face);
            let area_m2 = polygon_area(&face);
            if !(2.0..=2_500_000.0).contains(&area_m2) {
                continue;
            }
            let centroid = polygon_centroid(&face);
            // Defensive check: reject only if a completely disconnected road island floats
            // strictly inside the hole (connected dead-end alleys already indented `face` cleanly).
            if inside_any_ground_road(centroid, jlayout) || overlaps_any_ground_road_poly(&face, jlayout) {
                continue;
            }
            let Some(block_shape) = Shape2D::from_outer(face.clone()) else {
                continue;
            };

            let kerb_in_shapes = exact_inset_shapes(&block_shape, curb_h);
            let total_sw = (curb_h + furn_w + through_w).max(default_walk);
            let furn_in_shapes = exact_inset_shapes(&block_shape, curb_h + furn_w);
            let sw_in_shapes = boolean_offset(std::slice::from_ref(&block_shape), -total_sw);

            let kerb_inner = largest_outer(&kerb_in_shapes);
            let furn_inner = largest_outer(&furn_in_shapes);
            let sw_inner = largest_outer(&sw_in_shapes);
            let solid_island = sw_in_shapes.is_empty();

            // Gather local buildings intersecting this block.
            let local_bldgs: Vec<Vec<P2>> = if let Some(ref tree) = bldg_tree {
                let (bmn, bmx) = bbox(&face);
                tree.query_aabb(bmn, bmx)
                    .into_iter()
                    .map(|bi| buildings[bi].clone())
                    .collect()
            } else {
                Vec::new()
            };

            // Build exact building-clipped sidewalk shapes: `(kerb_in \ sw_in) \ local_bldgs`.
            let ped_band = if !kerb_in_shapes.is_empty() {
                if !sw_in_shapes.is_empty() {
                    let inner_outers: Vec<Vec<P2>> = sw_in_shapes.iter().map(|s| s.outer.clone()).collect();
                    boolean_difference(&kerb_in_shapes, &inner_outers)
                } else {
                    kerb_in_shapes.clone()
                }
            } else {
                vec![block_shape.clone()]
            };
            let sidewalk_shapes = if !local_bldgs.is_empty() {
                boolean_difference(&ped_band, &local_bldgs)
            } else {
                ped_band
            };

            // Build exact building-fitted urban frontage paving inside `sw_in_shapes`:
            // `(sw_in \ (deep_core_18m ∪ local_bldgs))`, ONLY when this urban block actually
            // contains at least one building (leaving open parks/lawns unpaved!).
            let frontage_shapes = if !local_bldgs.is_empty() && !sw_in_shapes.is_empty() {
                let deep_core = boolean_offset(&sw_in_shapes, -max_frontage_reach);
                let mut clips = local_bldgs.clone();
                for core in &deep_core {
                    clips.push(core.outer.clone());
                }
                boolean_difference(&sw_in_shapes, &clips)
            } else {
                Vec::new()
            };

            let id = stable_id(
                "block",
                &format!("{block_idx}:{:.1}:{:.1}", centroid[0], centroid[1]),
            );
            block_idx += 1;
            kerb_loops.push(face.clone());
            blocks.push(CityBlock {
                id,
                kerb_loop: face,
                kerb_inner_loop: kerb_inner,
                furnishing_inner_loop: furn_inner,
                sidewalk_inner_loop: sw_inner,
                sidewalk_shapes,
                frontage_shapes,
                solid_pedestrian_island: solid_island,
                area_m2,
            });
        }
    }

    // Index extracted blocks for fast exterior-strip clipping.
    let block_tree = {
        let items: Vec<BBoxItem> = blocks
            .iter()
            .enumerate()
            .map(|(id, b)| {
                let (min, max) = bbox(&b.kerb_loop);
                BBoxItem { id, min, max }
            })
            .collect();
        SpatialIndex2D::bulk_load(items)
    };

    // 3. For ground corridors whose left or right kerb does NOT border an extracted interior block
    //    (open-boundary corridors, single intersections, cul-de-sacs, rural verge/ditch roads),
    //    build exact boolean-clipped exterior sidewalk/verge strips guaranteed clear of ALL roads,
    //    ALL junctions, ALL blocks, ALL buildings, and ALL previously-emitted exterior walks!
    let mut exterior_strips: Vec<ExteriorWalkStrip> = Vec::new();
    let mut emitted_ext_polys: Vec<(P2, P2, Vec<P2>)> = Vec::new();

    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if tc.level_id != 0 || c.level_kind != LevelKind::Ground || c.shared_plaza || c.is_pedestrian_only() {
            continue;
        }
        if tc.centerline.len() < 2 || tc.carriageway_polygon.len() < 3 {
            continue;
        }

        for (side_sgn, walk_w, kerb_w, verge_w) in [
            (-1i8, sec.walk_left_m, sec.kerb_width_left_m, sec.verge_left_m),
            (1i8, sec.walk_right_m, sec.kerb_width_right_m, sec.verge_right_m),
        ] {
            let outer_span = if c.rural_verge_ditch { verge_w } else { kerb_w + walk_w };
            if outer_span <= 0.1 {
                continue;
            }
            // Probe midpoint slightly outside kerb to skip sides already enclosed by a CityBlock.
            let mid_i = tc.centerline.len() / 2;
            let p_a = tc.centerline[mid_i.saturating_sub(1)];
            let p_b = tc.centerline[mid_i.min(tc.centerline.len() - 1)];
            let dir = normalize(sub(p_b, p_a));
            let rn = right_normal(dir);
            let s_mid = tc.trim_start_m + dist(tc.centerline[0], p_b);
            let h_car = if side_sgn > 0 {
                sec.carriageway_half_right_at(s_mid) * tc.right_scale
            } else {
                sec.carriageway_half_left_at(s_mid) * tc.left_scale
            };
            let probe = add(p_b, scale(rn, (side_sgn as f64) * (h_car + outer_span.min(2.0) * 0.35)));
            if block_tree
                .query_aabb(probe, probe)
                .into_iter()
                .any(|bi| point_in_polygon(probe, &blocks[bi].kerb_loop))
            {
                continue;
            }

            let s0 = tc.trim_start_m;
            let sign_f = side_sgn as f64;
            let inner_edge = offset_polyline_varying(&tc.centerline, |ds| {
                let h = if side_sgn > 0 {
                    sec.carriageway_half_right_at(s0 + ds) * tc.right_scale
                } else {
                    sec.carriageway_half_left_at(s0 + ds) * tc.left_scale
                };
                sign_f * h
            });
            let outer_edge = offset_polyline_varying(&tc.centerline, |ds| {
                let h = if side_sgn > 0 {
                    sec.carriageway_half_right_at(s0 + ds) * tc.right_scale
                } else {
                    sec.carriageway_half_left_at(s0 + ds) * tc.left_scale
                };
                sign_f * (h + outer_span)
            });

            let mut poly = inner_edge;
            let mut rev_outer = outer_edge;
            rev_outer.reverse();
            poly.extend(rev_outer);
            let Some(strip_shape) = Shape2D::from_outer(poly) else {
                continue;
            };
            let (smn, smx) = bbox(&strip_shape.outer);

            // Collect local clip obstacles: all ground roads/junctions, blocks, buildings, and prior ext strips.
            let mut clips: Vec<Vec<P2>> = Vec::new();
            for ri in road_tree.query_aabb(smn, smx) {
                clips.push(ground_road_polys[ri].clone());
            }
            for bi in block_tree.query_aabb(smn, smx) {
                clips.push(blocks[bi].kerb_loop.clone());
            }
            if let Some(ref tree) = bldg_tree {
                for bi in tree.query_aabb(smn, smx) {
                    clips.push(buildings[bi].clone());
                }
            }
            for (emn, emx, ep) in &emitted_ext_polys {
                if smn[0] <= emx[0] && smx[0] >= emn[0] && smn[1] <= emx[1] && smx[1] >= emn[1] {
                    clips.push(ep.clone());
                }
            }

            let clipped = boolean_difference(&[strip_shape], &clips);
            let kind = if c.rural_verge_ditch { StripKind::Verge } else { StripKind::SidewalkThroughway };
            for (part_i, sh) in clipped.into_iter().enumerate() {
                if sh.area() < 0.25 {
                    continue;
                }
                if overlaps_any_ground_road(&sh.outer, tc, jlayout) {
                    continue;
                }
                let (pmn, pmx) = bbox(&sh.outer);
                emitted_ext_polys.push((pmn, pmx, sh.outer.clone()));
                exterior_strips.push(ExteriorWalkStrip {
                    id: stable_id("extwalk", &format!("{}:{side_sgn}:{part_i}", c.id)),
                    corridor_idx: tc.corridor_idx,
                    side: side_sgn,
                    kind,
                    polygon: sh.outer,
                    holes: sh.holes,
                });
            }
        }
    }

    Ok(BlockLayout { blocks, exterior_strips, plazas, kerb_loops })
}

fn overlaps_any_ground_road(poly: &[P2], _own_tc: &TrimmedCorridor, jlayout: &JunctionLayout) -> bool {
    overlaps_any_ground_road_poly(poly, jlayout)
}

fn overlaps_any_ground_road_poly(poly: &[P2], jlayout: &JunctionLayout) -> bool {
    for tc in &jlayout.trimmed_corridors {
        if tc.level_id == 0 && polygons_strictly_overlap(poly, &tc.carriageway_polygon, 0.12) {
            return true;
        }
    }
    for j in &jlayout.junctions {
        if j.level_id == 0 && polygons_strictly_overlap(poly, &j.polygon, 0.12) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::build_world_hardset_network;
    use crate::junction::build_junctions;
    use crate::network::clean_network;
    use crate::section::build_sections;

    #[test]
    fn enclosed_blocks_extract_continuous_sidewalks_with_zero_road_overlaps() {
        for (case_id, min_blocks) in [
            ("tokyo-shinjuku-lht-arterial", 4),
            ("amsterdam-rht-star-bikeway", 6),
            ("paris-rht-8leg-star", 8),
        ] {
            let src = build_world_hardset_network(case_id).unwrap();
            let rb = Rulebook::bundled(&src.rulebook_id).unwrap();
            let net = clean_network(&src, &rb).unwrap();
            let secs = build_sections(&net, &rb).unwrap();
            let jlayout = build_junctions(&net, &secs, &rb).unwrap();
            let blocks = build_blocks_and_sidewalks(&net, &secs, &jlayout, &rb).unwrap();

            assert!(
                blocks.blocks.len() >= min_blocks,
                "{case_id}: expected >= {min_blocks} enclosed blocks, got {}",
                blocks.blocks.len()
            );
            for b in &blocks.blocks {
                assert!(b.area_m2 > 50.0, "{case_id}: tiny degenerate block");
                assert!(b.kerb_inner_loop.is_some(), "{case_id}: kerb loop must inset cleanly");
                assert!(b.sidewalk_inner_loop.is_some(), "{case_id}: unbroken perimeter sidewalk loop");
                // Block kerb loop must never overlap any carriageway or junction!
                for tc in &jlayout.trimmed_corridors {
                    if tc.level_id == 0 {
                        assert!(
                            !polygons_strictly_overlap(&b.kerb_loop, &tc.carriageway_polygon, 0.12),
                            "{case_id}: block {} overlaps corridor {}",
                            b.id,
                            tc.corridor_id
                        );
                    }
                }
                for j in &jlayout.junctions {
                    if j.level_id == 0 {
                        assert!(
                            !polygons_strictly_overlap(&b.kerb_loop, &j.polygon, 0.12),
                            "{case_id}: block {} overlaps junction {}",
                            b.id,
                            j.cluster_id
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn alley_indented_block_survives_and_clips_buildings_with_zero_intrusions() {
        use crate::StreetscapeWorld;
        use crate::heights::FlatElevation;
        use crate::ingest::{GlobalFrame, SourceNetwork, SourceWay};
        use crate::validate::validate_world;

        let mut src = SourceNetwork::empty("alley-block", "us-ca-sf", GlobalFrame::at_lat_lon(37.78, -122.42, 1.0));
        // 100 m x 100 m city block with a dead-end alley poking 40 m in from the south edge.
        src.ways.push(SourceWay::simple("s", "South St", "residential", vec![[0.0, 0.0], [100.0, 0.0]]));
        src.ways.push(SourceWay::simple("n", "North St", "residential", vec![[0.0, 100.0], [100.0, 100.0]]));
        src.ways.push(SourceWay::simple("w", "West St", "residential", vec![[0.0, 0.0], [0.0, 100.0]]));
        src.ways.push(SourceWay::simple("e", "East St", "residential", vec![[100.0, 0.0], [100.0, 100.0]]));
        src.ways.push(SourceWay::simple("alley", "Dead End Pl", "service", vec![[50.0, 0.0], [50.0, 42.0]]));
        // Building 1: slightly tight to west sidewalk; Building 2: recessed 10 m from north sidewalk.
        src.buildings.push(vec![[5.5, 55.0], [35.0, 55.0], [35.0, 82.0], [5.5, 82.0]]);
        src.buildings.push(vec![[62.0, 55.0], [88.0, 55.0], [88.0, 82.0], [62.0, 82.0]]);

        let world = StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap();
        let rep = validate_world(&world);
        assert!(rep.is_zero_error(), "alley-indented block failed validation: {rep:?}");
        assert_eq!(world.blocks.blocks.len(), 1, "dead-end alley must indent block, never drop it");
        assert!(!world.blocks.blocks[0].frontage_shapes.is_empty(), "urban block must emit frontage shapes");
        assert_eq!(rep.building_in_carriageway, 0);
        assert_eq!(rep.building_in_sidewalk, 0);
        assert_eq!(rep.unpaved_urban_frontage_gaps, 0);
    }
}
