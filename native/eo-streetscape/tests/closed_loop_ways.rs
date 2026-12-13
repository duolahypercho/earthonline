//! A closed way (a turnaround loop or a lollipop's ring, first point = last point) is a
//! street like any other: the creator keeps its corridor and paves its whole ring.
//! Written 2026-12-10 for the SF service loops (OSM ways 1134623559 near Point Lobos,
//! 565104077) that draw no paving under `--streetscape`: the loop alone, with its stems as
//! OSM and the survey give them, is kept through both the whole build and the tile cook, so
//! the city's loss comes from the tile's wider solve (its 33 corridors fold 1134623558 into
//! 158603629 and drop the ring), not from closed ways as such.

use eo_data::standards::Rulebook;
use eo_streetscape::geom2d::{P2, point_in_polygon};
use eo_streetscape::heights::FlatElevation;
use eo_streetscape::ingest::{GlobalFrame, SourceNetwork, SourceWay};
use eo_streetscape::StreetscapeWorld;

/// The loop at OSM node (-7922.8, 846.1) in today's SF frame (ways 1134623558, 158603629,
/// 1134623559), moved to the origin: one stem meets the ring at its first point, the other at
/// its second (8.6 m on), all `highway=service`.
fn lollipop() -> SourceNetwork {
    let mut src = SourceNetwork::empty("closed-loop", "us-ca-sf", GlobalFrame::at_lat_lon(37.7780, -122.4194, 1.0));
    // the ring as `roads` holds it (the 9-point `detailRoads` copy solves the same)
    let ring: Vec<P2> = vec![[0.0, 0.0], [-6.4, -5.7], [-6.3, -14.7], [6.8, -20.2], [13.5, -6.8], [0.0, 0.0]];
    for (id, pts) in [
        ("stem-a", vec![[2.1, 17.1], [5.2, 6.9], [0.0, 0.0]]),
        ("stem-b", vec![[-6.8, 34.9], [2.3, 14.4], [-6.4, -5.7]]),
        ("ring", ring),
    ] {
        // as OSM tags them: one lane, asphalt
        let mut w = SourceWay::simple(id, "", "service", pts);
        w.lanes = Some(1);
        w.sidewalk_left_m = Some(1.8);
        w.sidewalk_right_m = Some(1.8);
        src.ways.push(w);
    }
    src
}

#[test]
fn a_closed_service_loop_is_kept_and_paved_round_its_ring() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let w = StreetscapeWorld::build_with_rulebook(&lollipop(), &rb, &FlatElevation(5.0)).unwrap();
    let ring_corridors: Vec<usize> = (0..w.network.corridors.len())
        .filter(|&ci| w.network.corridors[ci].source_way_ids.iter().any(|s| s == "ring"))
        .collect();
    assert!(!ring_corridors.is_empty(), "the ring's corridor was dropped: {:?}", w.network.corridors.iter().map(|c| &c.source_way_ids).collect::<Vec<_>>());
    // points on the ring's centreline, far from the node where it meets the stems
    let paved = |p: P2| {
        w.junctions.trimmed_corridors.iter().any(|tc| tc.all_carriageway_polygons().any(|q| q.len() >= 3 && point_in_polygon(p, q)))
            || w.junctions.junctions.iter().any(|j| j.polygon.len() >= 3 && point_in_polygon(p, &j.polygon))
    };
    for p in [[-6.35, -10.2], [0.25, -17.45], [10.15, -13.5], [6.75, -3.4]] {
        assert!(paved(p), "ring centreline point {p:?} is not paved");
    }
    // the ring's island (its middle, 6 m from every side) stays unpaved
    assert!(!paved([3.5, -10.0]), "the ring's island is paved over");
}

/// The same through the game's path: the city topology, then one tile's cook.
#[test]
fn a_closed_service_loop_survives_the_tile_cook() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let src = lollipop();
    let terrain = FlatElevation(5.0);
    let topo = StreetscapeWorld::build_topology(&src, &rb, &terrain, true).unwrap();
    for key in [(0, -1), (-1, -1)] {
        let opts = eo_streetscape::StreetscapeBuildOptions { real_paving: true, auto_merge_gaps: true, ..Default::default() };
        let w = StreetscapeWorld::build_tile_from_topology(&topo, &src, key, &rb, &terrain, opts).unwrap();
        assert!(
            w.network.corridors.iter().any(|c| c.source_way_ids.iter().any(|s| s == "ring")),
            "tile {key:?}: the ring's corridor was dropped"
        );
    }
}
