//! A pair of mapped two-way tracks retains continuous guidance across
//! a side driveway, on shared pavement and without a raised divider.
use eo_data::standards::Rulebook;
use eo_data::street_contract::BikeSeparationKind;
use eo_streetscape::contract::{MarkingKind, TurnMovement};
use eo_streetscape::geom2d::{P2, dist, point_in_polygon, project_point_to_segment};
use eo_streetscape::heights::FlatElevation;
use eo_streetscape::ingest::{GlobalFrame, SourceNetwork, SourceOneway, SourceWay};
use eo_streetscape::section::StripKind;
use eo_streetscape::validate::validate_world;
use eo_streetscape::{StreetscapeWorld, SurfaceKind};

fn scene(continuation: bool) -> StreetscapeWorld {
    let frame = GlobalFrame::at_lat_lon(37.778, -122.4194, 1.);
    let mut source = SourceNetwork::empty("access", "us-ca-sf", frame);
    for (id, points) in [
        ("in", vec![[-100., -8.], [0., 0.]]),
        ("out", vec![[0., 0.], [100., 0.]]),
    ] {
        let mut way = SourceWay::simple(id, "Main", "secondary", points);
        way.lanes = Some(2);
        way.bike_right = true;
        way.bike_separated = true;
        way.bike_sep_right = BikeSeparationKind::ConcreteCurb;
        way.bike_two_way_right = continuation || id == "in";
        source.ways.push(way);
    }
    let mut access = SourceWay::simple("access", "", "service", vec![[0., 0.], [0., 65.]]);
    access.oneway = SourceOneway::Forward;
    access.lanes = Some(1);
    source.ways.push(access);
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    StreetscapeWorld::build_with_rulebook(&source, &rb, &FlatElevation(0.)).unwrap()
}

fn guides(w: &StreetscapeWorld) -> Vec<&[P2]> {
    w.contract
        .markings
        .iter()
        .filter(|m| {
            m.kind == MarkingKind::CrossoverGuideDotted
                && m.dashed
                && m.points.first().unwrap()[0].abs() < 40.
                && m.points.last().unwrap()[0].abs() < 40.
                && m.points.first().unwrap()[0] * m.points.last().unwrap()[0] < 0.
        })
        .map(|m| m.points.as_slice())
        .collect()
}

#[test]
fn shared_access_retains_two_tracks_and_motor_pavement() {
    let w = scene(true);
    let report = validate_world(&w);
    assert!(report.is_zero_error(), "{report:?}");
    let lines = guides(&w);
    assert_eq!(lines.len(), 2, "missing paired bike guides: {lines:?}");
    let j = w
        .junctions
        .junctions
        .iter()
        .find(|j| j.leg_mouths.len() == 3)
        .unwrap();
    let g = &w.contract.traffic_graph;
    let mut directions = Vec::new();
    for arc in &g.turn_arcs {
        if arc.junction_id != j.cluster_id || !arc.legal || arc.movement != TurnMovement::Through {
            continue;
        }
        let from = g.lanes.iter().find(|l| l.id == arc.from_lane_id).unwrap();
        if from.kind != StripKind::BikeOnly {
            continue;
        }
        directions.push(from.direction);
        let a = arc.points_3d.first().unwrap();
        let b = arc.points_3d.last().unwrap();
        let (p, q) = ([a[0], a[2]], [b[0], b[2]]);
        for x in &arc.points_3d[1..arc.points_3d.len() - 1] {
            let xy = [x[0], x[2]];
            assert!(point_in_polygon(xy, &j.polygon), "cycle path leaves road");
            assert!(project_point_to_segment(xy, p, q).2 < 0.01);
            for line in &lines {
                let distance = line
                    .windows(2)
                    .map(|e| project_point_to_segment(xy, e[0], e[1]).2)
                    .fold(f64::INFINITY, f64::min);
                assert!(distance < from.width_m * 2.);
            }
        }
    }
    directions.sort_unstable();
    assert_eq!(directions, vec![-1, 1]);
    let center = |line: &[P2]| {
        let (a, b) = (line[0], *line.last().unwrap());
        [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
    };
    let (a, b) = (center(lines[0]), center(lines[1]));
    assert!(dist(a, b) > 1.);
    let p = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
    let mut support = Vec::new();
    let mut paint = [0; 2];
    for tile in w.meshes.tiles.values() {
        for (tri, kind) in tile.indices.chunks_exact(3).zip(&tile.surface_kinds) {
            let points: Vec<_> = tri
                .iter()
                .map(|&i| {
                    let x = tile.positions[i as usize];
                    [x[0] as f64, x[2] as f64]
                })
                .collect();
            if matches!(kind, SurfaceKind::Marking) {
                let midpoint = [
                    (points[0][0] + points[1][0] + points[2][0]) / 3.,
                    (points[0][1] + points[1][1] + points[2][1]) / 3.,
                ];
                for (i, line) in lines.iter().enumerate() {
                    if line.windows(2).any(|pair| {
                        let (_, t, d) = project_point_to_segment(midpoint, pair[0], pair[1]);
                        d < 0.08 && t > 0.2 && t < 0.8
                    }) {
                        paint[i] += 1;
                    }
                }
                continue;
            }
            if point_in_polygon(p, &points) {
                support.push(*kind);
            }
        }
    }
    assert_eq!(support, vec![SurfaceKind::JunctionPad]);
    assert!(paint.iter().all(|&n| n > 0), "unpainted guides: {paint:?}");
}

#[test]
fn missing_opposing_track_cannot_invent_a_crossing() {
    assert!(guides(&scene(false)).is_empty());
}
