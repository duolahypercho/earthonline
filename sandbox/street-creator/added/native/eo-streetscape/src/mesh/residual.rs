//! A divided pair can leave a broad but very short median between two
//! intersection mouths. Keep the section and routing, but surface that
//! residual like the adjoining junctions when it supports nothing.
use crate::access::AccessAndRoadsideLayout;
use crate::contract::StreetContract;
use crate::geom2d::{P2, point_in_polygon, polyline_length, strip_polygon};
use crate::junction::{JunctionLayout, TrimmedCorridor};
use crate::network::{Corridor, JunctionKind};
use crate::section::{CorridorSection, StripKind};

pub(super) fn flush_median(
    c: &Corridor,
    tc: &TrimmedCorridor,
    sec: &CorridorSection,
    layout: &JunctionLayout,
    access: &AccessAndRoadsideLayout,
    contract: &StreetContract,
) -> bool {
    // A single source way can carry an explicit median. Paired one-way
    // records instead derive their separation from carriageway spacing.
    if c.level_id != 0
        || c.source_way_ids.len() != 2
        || c.divided_median_m <= 0.0
        || c.refuge_island
        || c.railway.is_some()
        || tc.seam_clipped
        || tc.trim_start_m <= 0.0
        || tc.trim_end_m <= 0.0
        || !sec.has_kerb
        || tc.centerline.len() < 2
    {
        return false;
    }
    let mut strips = sec.strips.iter().filter(|s| s.kind.is_carriageway());
    let Some(median) = strips.clone().find(|s| s.kind == StripKind::Median) else {
        return false;
    };
    let length = polyline_length(&tc.centerline);
    if length <= 0.0 || length >= median.width() {
        return false;
    }
    // A short link at a bus platform, turn pocket, protected cycleway or
    // other nonstandard approach may still require a raised separator.
    if !strips.all(|s| match s.kind {
        StripKind::Travel => length < 0.5 * s.width(),
        StripKind::Gutter | StripKind::Median => true,
        _ => false,
    }) {
        return false;
    }
    let mut start = None;
    let mut end = None;
    for junction in &layout.junctions {
        for mouth in &junction.leg_mouths {
            if mouth.corridor_idx != tc.corridor_idx {
                continue;
            }
            if junction.kind != JunctionKind::Standard
                || !junction.holes.is_empty()
                || !junction.splitter_islands.is_empty()
                || !junction.corner_refuge_islands.is_empty()
                || junction.truck_apron_ring.is_some()
            {
                return false;
            }
            let slot = if mouth.at_start { &mut start } else { &mut end };
            if slot.replace(junction.cluster_id).is_some() {
                return false;
            }
        }
    }
    if start.is_none() || end.is_none() || start == end {
        return false;
    }

    let patch = strip_polygon(&tc.centerline, |_| median.u_lo, |_| median.u_hi);
    let contains = |p: P2| {
        point_in_polygon(p, &patch)
            || patch
                .iter()
                .zip(patch.iter().cycle().skip(1))
                .any(|(&a, &b)| crate::geom2d::project_point_to_segment(p, a, b).2 <= 0.05)
    };
    if contract
        .signs
        .iter()
        .any(|s| s.level_id == c.level_id && contains([s.pos_3d[0], s.pos_3d[2]]))
        || contract
            .signal_heads
            .iter()
            .any(|s| contains([s.pole_pos_3d[0], s.pole_pos_3d[2]]))
        || access.trees.iter().any(|tree| contains(tree.pos))
    {
        return false;
    }
    !access.roadside_zones.iter().any(|z| {
        z.level_id == c.level_id
            && z.polygon.len() >= 3
            && crate::geom2d::bboxes_overlap(
                crate::geom2d::bbox(&patch),
                crate::geom2d::bbox(&z.polygon),
                0.0,
            )
            && crate::geom2d::poly_overlap_area(&patch, &z.polygon) > 1e-5
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access::TreePlacement;
    use crate::heights::FlatElevation;
    use crate::ingest::{GlobalFrame, ProvenanceKind, SourceNetwork, SourceOneway, SourceWay};
    use crate::{StreetscapeWorld, SurfaceKind};
    use eo_data::standards::Rulebook;

    #[test]
    fn short_divided_link_is_flush_unless_it_carries_a_support() {
        let mut source = SourceNetwork::empty(
            "short-link",
            "us-ca-sf",
            GlobalFrame::at_lat_lon(37.778, -122.4194, 1.0),
        );
        let mut forward =
            SourceWay::simple("first", "Link", "primary", vec![[0.0, 5.0], [10.5, 5.0]]);
        let mut backward =
            SourceWay::simple("second", "Link", "primary", vec![[10.5, -5.0], [0.0, -5.0]]);
        for way in [&mut forward, &mut backward] {
            way.lanes = Some(2);
            way.oneway = SourceOneway::Forward;
        }
        source.ways.extend([forward, backward]);
        for (id, a, b) in [
            ("west", [-60.0, 0.0], [0.0, 0.0]),
            ("east", [10.5, 0.0], [70.5, 0.0]),
            ("north", [0.0, 0.0], [0.0, 60.0]),
            ("south", [10.5, 0.0], [10.5, -60.0]),
        ] {
            source
                .ways
                .push(SourceWay::simple(id, id, "secondary", vec![a, b]));
        }
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let terrain = FlatElevation(10.0);
        let mut world = StreetscapeWorld::build_with_rulebook(&source, &rb, &terrain).unwrap();
        let idx = world
            .network
            .corridors
            .iter()
            .position(|c| c.source_way_ids.len() == 2)
            .unwrap();
        let section = &world.sections[idx];
        let corridor = &world.network.corridors[idx];
        let tc = &world.junctions.trimmed_corridors[idx];
        let median = section
            .strips
            .iter()
            .find(|s| s.kind == StripKind::Median)
            .unwrap();
        let patch = strip_polygon(&tc.centerline, |_| median.u_lo, |_| median.u_hi);
        let center = crate::geom2d::polygon_centroid(&patch);
        let under = |meshes: &super::super::MeshWorld| {
            meshes
                .tiles
                .values()
                .flat_map(|tile| {
                    tile.indices
                        .chunks_exact(3)
                        .zip(&tile.surface_kinds)
                        .filter_map(|(t, &kind)| {
                            let tri = [t[0], t[1], t[2]].map(|i| {
                                let p = tile.positions[i as usize];
                                [f64::from(p[0]), f64::from(p[2])]
                            });
                            point_in_polygon(crate::geom2d::polygon_centroid(&tri), &patch)
                                .then_some(kind)
                        })
                })
                .collect::<Vec<_>>()
        };
        let surfaces = under(&world.meshes);
        assert!(
            surfaces.contains(&SurfaceKind::Asphalt) && !surfaces.contains(&SurfaceKind::Median)
        );
        assert_eq!(
            world
                .contract
                .traffic_graph
                .lanes
                .iter()
                .filter(|lane| lane.corridor_id == corridor.id && lane.kind == StripKind::Travel)
                .count(),
            4
        );

        world.access.trees.push(TreePlacement {
            id: 1,
            pos: center,
            basin_width_m: 0.5,
            basin_length_m: 0.5,
            provenance: ProvenanceKind::Survey,
        });
        let supported = super::super::build_meshes(
            &world.network,
            &world.sections,
            &world.junctions,
            &world.blocks,
            &world.access,
            &world.contract,
            &world.heights,
            &terrain,
            &mut Default::default(),
        );
        assert!(under(&supported).contains(&SurfaceKind::Median));
    }
}
