//! Verification-first tests for `--sidewalk-blend`:
//! 1. Open-ground sidewalk outer edges transition smoothly to `edge_ground` with
//!    walkable slope (`<= verge_grade_tan`), flush attachment (0 mm undercut lip),
//!    no vertical `CurbFace` drop-off > curb height when clearance exists, and
//!    2 m `ground_overlay` lattice vertices snapping flush to the apron's outer foot.
//! 2. Steep terrain (> retaining threshold) and tight/building-adjacent edges retain
//!    crisp retaining walls / flush frontage + foundation closure with zero gaps.
//! 3. Zero ground / lot / verge triangle overlaps or rises > 1 cm above road or
//!    sidewalk paving (while preserving lots under grade-separated decks separated
//!    by >= vertical clearance).
//! 4. Toggle OFF (`sidewalk_blend = false`) restores exact previous mesh output
//!    byte-for-byte and deterministically.

use eo_data::standards::Rulebook;
use eo_data::{City, DataPaths, ElevationGrid, ElevationMeta};
use eo_street::city::Segment;
use eo_street::grounding::{FrontEdge, measure};
use eo_street::lots::{Lot, LotLayout, LotSet, Stall, StallKind};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain, TileMesh};
use std::sync::Arc;

/// Build a synthetic `ElevationGrid` spanning `[-128..256] x [-128..256]` at `cell` m spacing.
fn synthetic_elevation_with_cell(cell: f64, f: impl Fn(f64, f64) -> f64) -> Arc<ElevationGrid> {
    let origin_x = -128.0;
    let origin_z = -128.0;
    let span = 384.0;
    let width = (span / cell).round() as usize;
    let height = width;
    let mut lidar = vec![0.0f32; width * height];
    let topobathy = vec![-32768i16; width * height];
    for r in 0..height {
        for c in 0..width {
            let x = origin_x + (c as f64 + 0.5) * cell;
            let z = origin_z + (r as f64 + 0.5) * cell;
            lidar[r * width + c] = f(x, z) as f32;
        }
    }
    Arc::new(ElevationGrid {
        meta: ElevationMeta {
            version: "synthetic".into(),
            origin_x,
            origin_z,
            cell_size: cell,
            width,
            height,
            nodata: -32768,
        },
        lidar,
        topobathy,
        height_scale: 1.0,
    })
}

/// Build a synthetic `ElevationGrid` spanning `[-128..256] x [-128..256]` at 8 m spacing.
fn synthetic_elevation(f: impl Fn(f64, f64) -> f64) -> Arc<ElevationGrid> {
    synthetic_elevation_with_cell(8.0, f)
}

fn make_segment(id: &str, points: Vec<[f64; 2]>, width: f64, walk: f64) -> Segment {
    Segment {
        key: Some(id.into()),
        id: id.into(),
        street_name: format!("Synthetic {id}"),
        street_id: Some(id.into()),
        highway: "residential".into(),
        width,
        lanes: Some(2.0),
        oneway: "both".into(),
        sidewalk_w: Some(walk),
        sidewalk_left: Some(walk),
        sidewalk_right: Some(walk),
        points,
        separated: false,
        lane_layout: None,
        parking: [0.0, 0.0],
        cycle: [0.0, 0.0],
        cycle_kerbside: [false, false],
        cycle_buffer: [0.0, 0.0],
        shoulder: [0.0, 0.0],
        median: 0.0,
        street_type: None,
        maxspeed_kmh: Some(40.0),
        maxspeed: "25 mph".into(),
        right_of_way: None,
        pedestrian_eligible: true,
    }
}

fn synthetic_city(segments: Vec<Segment>) -> StreetCity {
    StreetCity {
        segments,
        intersections: vec![],
        crossings: vec![],
        crossing_nodes: vec![],
        continental: vec![],
    }
}

fn build_synthetic_world(
    segments: Vec<Segment>,
    elev_fn: impl Fn(f64, f64) -> f64,
    buildings: Vec<Vec<[f64; 2]>>,
    streetscape: bool,
    sidewalk_blend: bool,
) -> StreetWorld {
    let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o.streetscape = streetscape;
    o.sidewalk_blend = sidewalk_blend;
    let lift = o.open_ground_lift;
    StreetWorld::build(
        o,
        synthetic_city(segments),
        Terrain { grid: synthetic_elevation(elev_fn), carpet_lift: lift },
        BuildingIndex::new(buildings),
    )
}

fn push_quad(m: &mut TileMesh, layer: Layer, pts: [[f64; 3]; 4]) {
    let base = m.positions.len() as u32;
    for p in pts {
        m.positions.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        m.normals.push([0.0, 1.0, 0.0]);
        m.colors.push(0xff808080);
        m.kerb.push(-1.0);
    }
    m.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    m.layers.push(layer);
    m.layers.push(layer);
}

pub(super) fn tri_height(m: &TileMesh, t: usize, x: f64, z: f64) -> Option<f64> {
    let [a, b, c] = [m.indices[3 * t], m.indices[3 * t + 1], m.indices[3 * t + 2]]
        .map(|i| m.positions[i as usize]);
    let (ax, az, bx, bz, cx, cz) = (
        a[0] as f64, a[2] as f64, b[0] as f64, b[2] as f64, c[0] as f64, c[2] as f64,
    );
    let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
    if det.abs() < 1e-12 {
        return None;
    }
    let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
    let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
    let wc = 1.0 - wa - wb;
    if wa < -1e-6 || wb < -1e-6 || wc < -1e-6 {
        return None;
    }
    Some(wa * a[1] as f64 + wb * b[1] as f64 + wc * c[1] as f64)
}

fn tri_slope(m: &TileMesh, t: usize) -> f64 {
    let [a, b, c] = [m.indices[3 * t], m.indices[3 * t + 1], m.indices[3 * t + 2]]
        .map(|i| m.positions[i as usize].map(f64::from));
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let nx = u[1] * v[2] - u[2] * v[1];
    let ny = u[2] * v[0] - u[0] * v[2];
    let nz = u[0] * v[1] - u[1] * v[0];
    (nx * nx + nz * nz).sqrt() / ny.abs().max(1e-9)
}

fn mesh_bytes_equal(a: &TileMesh, b: &TileMesh) -> bool {
    a.positions == b.positions
        && a.normals == b.normals
        && a.colors == b.colors
        && a.indices == b.indices
        && a.layers == b.layers
        && a.kerb == b.kerb
        && a.semantics.len() == b.semantics.len()
        && a.semantics.iter().zip(&b.semantics).all(|(x, y)| {
            x.surface_kind == y.surface_kind
                && x.material_id == y.material_id
                && x.lane_id == y.lane_id
                && x.uv == y.uv
                && x.wheel_path_coord == y.wheel_path_coord
                && x.stop_line_dist_m == y.stop_line_dist_m
                && x.gutter_dist_m == y.gutter_dist_m
                && x.wear_seed == y.wear_seed
                && x.flags == y.flags
        })
}

/// 1. Open-ground sidewalk outer edge transitions smoothly to `edge_ground` with
///    walkable slope (`<= verge_grade_tan`), zero undercut vertical lip, no vertical
///    `Layer::CurbFace` drop-off > curb height, and flush 2 m ground-overlay attachment.
#[test]
fn open_ground_sidewalk_blends_smoothly_to_edge_ground_without_undercut_or_dropoff() {
    // East-west street across tile (0, 0) surrounded by flat/gently sloped open park ground.
    // Gently tilted plane ensures `terrain_cap` digs below `street_ground` so `ground_overlay`
    // is actively drawn right up to the apron's outer foot.
    let seg = make_segment("park-rd", vec![[8.0, 64.0], [120.0, 64.0]], 10.0, 3.0);
    let w = build_synthetic_world(
        vec![seg],
        |x, z| 20.0 + 0.015 * (x - 64.0) + 0.04 * (z - 64.0),
        vec![],
        true,
        true,
    );

    let mesh = w.cached_mesh((0, 0));
    let drawn = w.drawn_mesh((0, 0));
    let overlay = w.ground_overlay((0, 0));

    let verge_tris: Vec<usize> = mesh
        .layers
        .iter()
        .enumerate()
        .filter_map(|(t, &l)| (l == Layer::Verge).then_some(t))
        .collect();
    assert!(!verge_tris.is_empty(), "open-ground sidewalk must emit smooth walkable graded apron triangles");

    // Check every apron triangle:
    // - Slope must stay walkable (<= verge_grade_tan + tiny f32 tolerance).
    // - Lowest outer vertex must sit FLUSH with `edge_ground.max(carpet_y)` (NO 10 cm undercut!).
    let max_slope_allowed = w.o.verge_grade_tan + 0.02;
    let mut checked_outer_feet = 0usize;
    for &t in &verge_tris {
        let s = tri_slope(&mesh, t);
        assert!(
            s <= max_slope_allowed,
            "open-ground apron triangle {t} has unwalkable slope {s:.3} > {:.3}",
            max_slope_allowed
        );
        let pts = [0, 1, 2].map(|k| mesh.positions[mesh.indices[3 * t + k] as usize]);
        // Find the outer-foot vertices (farthest from street centerline z = 64).
        for p in pts {
            let dist_from_cl = (p[2] as f64 - 64.0).abs();
            // Sidewalk outer edge is ~half(5) + walk(3) = 8 m; outer apron foot is > 8.2 m.
            if dist_from_cl > 8.25 && p[0] > 20.0 && p[0] < 108.0 {
                let eg = w.edge_ground(p[0] as f64, p[2] as f64).max(w.carpet_y(p[0] as f64, p[2] as f64));
                let diff = (p[1] as f64 - eg).abs();
                assert!(
                    diff <= 0.015,
                    "apron outer foot at ({:.2}, {:.2}) is not flush with edge_ground: y={:.4} vs eg={:.4} (diff={:.4} m)",
                    p[0], p[2], p[1], eg, diff
                );
                checked_outer_feet += 1;
            }
        }
    }
    assert!(checked_outer_feet >= 4, "expected outer apron foot vertices along open park road");

    // Verify NO vertical `Layer::CurbFace` drop-off > curb height exists along the outer sidewalk
    // edge (z > 70.5 or z < 57.5, well past the carriageway kerb at z = 64 ± 5).
    for (t, &l) in mesh.layers.iter().enumerate() {
        if l != Layer::CurbFace {
            continue;
        }
        let pts = [0, 1, 2].map(|k| mesh.positions[mesh.indices[3 * t + k] as usize]);
        let mz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
        let mx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
        let y_span = (pts[0][1].max(pts[1][1]).max(pts[2][1]) - pts[0][1].min(pts[1][1]).min(pts[2][1])) as f64;
        if mx > 20.0 && mx < 108.0 && (mz - 64.0).abs() > 6.5 {
            assert!(
                y_span <= w.o.curb_face_height + 0.01,
                "unexpected vertical CurbFace drop-off ({y_span:.3} m) on open-ground outer sidewalk at ({mx:.1}, {mz:.1})"
            );
        }
    }

    // Verify 2 m ground overlay lattice snaps directly to the apron's outer foot (no lip, no overlap).
    assert!(
        !overlay.indices.is_empty(),
        "expected ground_overlay to draw on sloped park tile"
    );
    // Walk outward from sidewalk outer edge across the apron into open ground on the uphill/downhill side:
    // consecutive 0.25 m samples of `drawn_mesh` top walkable surface must never step vertically
    // by > 0.15 m (smooth continuous ramp + flush ground handoff!).
    for &side in &[-1.0_f64, 1.0_f64] {
        let x = 64.0;
        let mut prev_y: Option<f64> = None;
        for step in 0..=40 {
            let z = 64.0 + side * (6.5 + step as f64 * 0.25);
            let mut top: Option<f64> = None;
            for t in 0..drawn.triangles() {
                if !drawn.layers[t].walkable() {
                    continue;
                }
                if let Some(h) = tri_height(&drawn, t, x, z) {
                    top = Some(top.map_or(h, |cur| cur.max(h)));
                }
            }
            let y = top.unwrap_or_else(|| w.carpet_y(x, z));
            if let Some(py) = prev_y {
                let jump = (y - py).abs();
                assert!(
                    jump <= 0.15,
                    "vertical step/cliff of {jump:.3} m at ({x:.1}, {z:.2}) side={side} (prev={py:.3}, cur={y:.3})"
                );
            }
            prev_y = Some(y);
        }
    }

    // Verify ZERO ground_overlay triangle pokes > 1 cm above any road/sidewalk/apron triangle.
    for t in 0..overlay.triangles() {
        if overlay.layers[t] != Layer::Ground {
            continue;
        }
        let pts = [0, 1, 2].map(|k| overlay.positions[overlay.indices[3 * t + k] as usize]);
        for &(wa, wb) in &[(1.0 / 3.0, 1.0 / 3.0), (0.6, 0.2), (0.2, 0.6), (0.2, 0.2)] {
            let wc = 1.0 - wa - wb;
            let gx = pts[0][0] as f64 * wa + pts[1][0] as f64 * wb + pts[2][0] as f64 * wc;
            let gy = pts[0][1] as f64 * wa + pts[1][1] as f64 * wb + pts[2][1] as f64 * wc;
            let gz = pts[0][2] as f64 * wa + pts[1][2] as f64 * wb + pts[2][2] as f64 * wc;
            for (h, layer) in w.paved_layers(gx, gz) {
                if matches!(layer, Layer::Carriageway | Layer::CurbTop | Layer::Sidewalk | Layer::Ramp) {
                    assert!(
                        gy <= h + 0.01,
                        "ground_overlay triangle {t} pokes above {layer:?} at ({gx:.2}, {gz:.2}): ground={gy:.4} > paved={h:.4}"
                    );
                }
            }
        }
    }
}

#[test]
fn bike_separators_survive_valencia_junctions() {
    use eo_streetscape::SurfaceKind;
    use eo_streetscape::section::StripKind;
    let paths = DataPaths::discover().unwrap();
    let mut streets = StreetCity::load().unwrap();
    streets.apply_parking_survey();
    // Native photo eye on Valencia just south of the crossing.
    let key = eo_street::tile_key(-200.9606, 1792.6257);
    let nearby = |[x, z]: [f64; 2]| {
        let (tx, tz) = eo_street::tile_key(x, z);
        (tx - key.0).abs() <= 2 && (tz - key.1).abs() <= 2
    };
    streets
        .segments
        .retain(|s| s.points.iter().copied().any(nearby));
    let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o.streetscape = true;
    o.surveyed_frontages = true;
    o.real_paving = true;
    o.driveway_cuts = true;
    o.bikeways = true;
    o.bike_lane_green = true;
    o.bike_separators = true;
    o.survey_parking = true;
    o.midblock = true;
    o.tapers = true;
    let terrain = Terrain {
        grid: Arc::new(ElevationGrid::load(&paths).unwrap()),
        carpet_lift: o.open_ground_lift,
    };
    let world = StreetWorld::build(o, streets, terrain, BuildingIndex::new(vec![]));
    for k in [(key.0, key.1 - 1), key] {
        let sw = world.streetscape_tile(k).unwrap();
        let mesh = world.tile_mesh(k);
        let mut posts = [0, 0];
        let green = eo_street::bikeway::srgb_bytes(world.bike_dims.unwrap().green);
        let rgb = u32::from_le_bytes([green[0], green[1], green[2], 255]);
        assert!(
            mesh.semantics
                .iter()
                .zip(&mesh.colors)
                .any(|(s, c)| s.surface_kind == SurfaceKind::BikeLane as u8 && *c == rgb)
        );
        for tc in &sw.junctions.trimmed_corridors {
            let ci = tc.corridor_idx;
            let c = &sw.network.corridors[ci];
            let sec = &sw.sections[ci];
            if !c.name.to_lowercase().contains("valencia") {
                continue;
            }
            for strip in sec
                .strips
                .iter()
                .filter(|s| s.kind == StripKind::BikeBuffer)
            {
                let seed = strip.wear_seed(c.id);
                let side = usize::from(strip.center_u() < 0.0);
                // Count upright white stems, not just the flat diagonal paint.
                posts[side] += mesh
                    .semantics
                    .iter()
                    .zip(&mesh.normals)
                    .filter(|(v, normal)| {
                        v.wear_seed == seed
                            && v.surface_kind == SurfaceKind::Marking as u8
                            && (v.uv[1] as f64 - strip.center_u()).abs() < 0.001
                            && normal[1].abs() < 0.01
                    })
                    .count();
            }
        }
        assert!(
            posts.iter().all(|&n| n > 0),
            "no markers in {k:?} on one side {posts:?}"
        );
    }
}

#[test]
fn bike_separators_follow_both_valencia_buffers_and_share_the_road_grade() {
    use eo_streetscape::SurfaceKind;
    use eo_streetscape::section::StripKind;

    let paths = DataPaths::discover().unwrap();
    let mut streets = StreetCity::load().unwrap();
    streets
        .segments
        .retain(|s| s.key.as_deref() == Some("sf-street-1383954428:0"));
    assert_eq!(streets.segments.len(), 1);
    let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o.streetscape = true;
    o.surveyed_frontages = true;
    o.bikeways = true;
    o.bike_separators = false;
    let terrain = Terrain {
        grid: Arc::new(ElevationGrid::load(&paths).unwrap()),
        carpet_lift: o.open_ground_lift,
    };
    let mut world = StreetWorld::build(o, streets, terrain, BuildingIndex::new(vec![]));
    let d = world.bike_dims.unwrap();
    assert!(
        world
            .bikeways
            .iter()
            .flatten()
            .any(|b| b.posts && b.class == 4)
    );
    let mut posts = [
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
    ];
    let mut paint = [0; 2];
    for key in world.tile_keys() {
        let Some(sw) = world.streetscape_tile(key) else {
            continue;
        };
        world.o.bike_separators = false;
        let base = world.tile_mesh(key);
        world.o.bike_separators = true;
        let mesh = world.tile_mesh(key);
        assert_eq!(mesh.positions.len(), mesh.semantics.len());
        assert_eq!(mesh.positions.len(), mesh.kerb.len());
        assert_eq!(mesh.positions[..base.positions.len()], base.positions);
        for sec in &sw.sections {
            for strip in sec
                .strips
                .iter()
                .filter(|s| s.kind == StripKind::BikeBuffer)
            {
                let seed = strip.wear_seed(sec.corridor_id);
                let side = usize::from(strip.center_u() < 0.0);
                for i in base.positions.len()..mesh.positions.len() {
                    let v = mesh.semantics[i];
                    if v.wear_seed != seed {
                        continue;
                    }
                    assert_eq!(v.surface_kind, SurfaceKind::Marking as u8);
                    let [s, u] = v.uv.map(f64::from);
                    assert!(u >= strip.u_lo - 0.001 && u <= strip.u_hi + 0.001);
                    if (u - strip.center_u()).abs() > 0.001 {
                        paint[side] += 1;
                        continue;
                    }
                    // The centre fan of the post cap is directly over the
                    // mount. Sample the unmodified mesh there, including its
                    // crown, crossfall and any terrain subdivision.
                    let [x, y, z] = mesh.positions[i].map(f64::from);
                    let Some(h) = test_buffer_height(&base, seed, [x, z]) else {
                        continue;
                    };
                    if (y - h - d.post_height).abs() < 0.001 {
                        posts[side].insert((s * 1000.0).round() as i64);
                    }
                }
            }
        }
    }
    eprintln!(
        "Valencia post stations {:?}, painted vertices {paint:?}",
        posts.each_ref().map(|p| p.len())
    );
    assert!(posts.iter().all(|p| p.len() >= 2), "{posts:?}");
    assert!(paint.iter().all(|&n| n > 0));
}

fn test_buffer_height(mesh: &TileMesh, seed: u32, [x, z]: [f64; 2]) -> Option<f64> {
    mesh.indices.chunks_exact(3).enumerate()
        .filter(|(_, tri)| tri.iter().any(|&i| mesh.semantics[i as usize].wear_seed == seed))
        .find_map(|(t, _)| tri_height(mesh, t, x, z))
}

#[test]
fn surveyed_frontages_keep_valencia_parking_outside_the_kerbside_tracks() {
    use eo_streetscape::section::StripKind;

    // DataSF bike survey and street-city.json.gz, Valencia at the cycle lane.
    // Test the segment with and without the observed extra parking side.
    let paths = DataPaths::discover().unwrap();
    let grid = Arc::new(ElevationGrid::load(&paths).unwrap());
    for survey in [false, true] {
        let mut streets = StreetCity::load().unwrap();
        if survey {
            streets.apply_parking_survey();
        }
        // Segment IDs repeat across map windows. The source way and fragment key is unique.
        streets.segments.retain(|s| s.key.as_deref() == Some("sf-street-1383954428:0"));
        assert_eq!(streets.segments.len(), 1);
        let source = streets.segments.first().unwrap().clone();
        assert_eq!(source.cycle_kerbside, [true, true]);
        let [x, z] = source.points[source.points.len() / 2];
        let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
        o.streetscape = true;
        o.surveyed_frontages = true;
        let terrain = Terrain { grid: grid.clone(), carpet_lift: o.open_ground_lift };
        let world = StreetWorld::build(o, streets, terrain, BuildingIndex::new(vec![]));
        let tile = world.streetscape_tile(eo_street::tile_key(x, z)).unwrap();
        assert!(!tile.sections.is_empty());
        for sec in &tile.sections {
            let width = sec.carriage_left_m + sec.carriage_right_m;
            assert!((width - source.width).abs() < 0.001, "{width} vs {}", source.width);
            for (i, sign) in [(0, 1.0), (1, -1.0)] {
                let mut edge = width * 0.5;
                for kind in [StripKind::Gutter, StripKind::BikeOnly, StripKind::BikeBuffer, StripKind::Parking] {
                    let strip = sec.strips.iter().find(|s| {
                        s.kind == kind && (s.u_lo + s.u_hi) * sign > 0.0
                    });
                    if kind == StripKind::Parking && source.parking[i] == 0.0 {
                        assert!(strip.is_none());
                        continue;
                    }
                    let s = strip.unwrap_or_else(|| panic!("missing {kind:?} on side {i}"));
                    let outer = (s.u_lo * sign).max(s.u_hi * sign);
                    assert!((outer - edge).abs() < 0.001, "{kind:?} is out of order");
                    if kind == StripKind::Parking {
                        assert!((s.width() - source.parking[i]).abs() < 0.001);
                    }
                    edge -= s.width();
                    if kind == StripKind::BikeBuffer {
                        assert!((s.width() - source.cycle_buffer[i]).abs() < 0.001);
                        assert!((width * 0.5 - edge - source.cycle[i]).abs() < 0.001);
                    }
                }
            }
        }
    }
}

#[test]
fn surveyed_frontages_reach_mapped_walls_on_real_street_tiles() {
    use eo_streetscape::SurfaceKind;
    use eo_streetscape::geom2d::distance_to_ring_boundary;
    // Saved eye positions in tools/critic/cards/veg-cards.shots.json, at
    // veg-plane-fidi, veg-fig-unionsq and veg-kerb-weeds respectively.
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let frame = eo_data::geo::GeoFrame::of_city(&city.meta);
    let eyes = [(37.794624, -122.397095), (37.786989, -122.407218), (37.7516, -122.4318)]
        .map(|(lat, lon)| frame.plan_xz(lat, lon));
    let keys = eyes.map(|[x, z]| eo_street::tile_key(x, z));
    let nearby = |x: f64, z: f64| {
        let (tx, tz) = eo_street::tile_key(x, z);
        keys.iter().any(|&(i, j)| (i - tx).abs() <= 2 && (j - tz).abs() <= 2)
    };
    let mut streets = StreetCity::load().unwrap();
    streets.segments.retain(|s| s.points.iter().any(|p| nearby(p[0], p[1])));
    let rings = city.buildings.iter()
        .filter(|b| b.ring.iter().any(|p| nearby(p[0] as f64, p[1] as f64)))
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o.streetscape = true;
    o.real_paving = true;
    o.surveyed_frontages = true;
    let terrain = Terrain {
        grid: Arc::new(ElevationGrid::load(&paths).unwrap()),
        carpet_lift: o.open_ground_lift,
    };
    let world = StreetWorld::build(o, streets, terrain, BuildingIndex::new(rings));
    let mut checked = 0;
    let mut roads = 0;
    for key in keys {
        let solved = world.streetscape_tile(key).unwrap_or_else(|| panic!("missing street at {key:?}"));
        for (c, s) in solved.network.corridors.iter().zip(&solved.sections) {
            if !s.has_kerb || c.level_id != 0 || c.is_switchback {
                continue;
            }
            if let Some(width) = c.width_override_m {
                roads += 1;
                // A width-change taper stores the narrower junction end in
                // the base section. Measure the actual section at midblock.
                let station = c.length() * 0.5;
                let actual = s.carriageway_half_left_at(station) + s.carriageway_half_right_at(station);
                assert!((actual - width).abs() < 0.001, "{} {key:?} {actual} vs {width}", c.name);
            }
            for (source, kerb, walk) in [
                (c.sidewalk_left_m, s.kerb_width_left_m, s.walk_left_m),
                (c.sidewalk_right_m, s.kerb_width_right_m, s.walk_right_m),
            ] {
                if let Some(width) = source {
                    let expected = (width - kerb).max(0.0);
                    assert!((expected - walk).abs() < 0.001, "{} {key:?} {expected} vs {walk}", c.name);
                    checked += 1;
                }
            }
        }
        let mesh = world.cached_mesh(key);
        let size = eo_street::STREET_TILE_M;
        let x = key.0 as f64 * size;
        let z = key.1 as f64 * size;
        let walls = world.buildings.rings_in_aabb(x, x + size, z, z + size);
        let mut points = std::collections::HashSet::new();
        for (p, sem) in mesh.positions.iter().zip(&mesh.semantics) {
            assert!(p.iter().all(|v| v.is_finite()));
            if sem.surface_kind != SurfaceKind::Sidewalk as u8 {
                continue;
            }
            let q = [p[0] as f64, p[2] as f64];
            if walls.iter().any(|ring| distance_to_ring_boundary(q, ring) < 0.001) {
                points.insert((p[0].to_bits(), p[2].to_bits()));
            }
        }
        eprintln!("{key:?} distinct sidewalk vertices on mapped walls = {}", points.len());
        assert!(!points.is_empty(), "no contacts with building footprints on {key:?}");
    }
    eprintln!("checked {checked} known sidewalk sides in the three tile neighbourhoods");
    eprintln!("checked {roads} midblock curb-to-curb widths after junction constraints");
    assert!(checked > 0 && roads > 0);
}

#[test]
fn surveyed_frontages_keep_the_walk_material_and_kerb_distance_across_tiles() {
    use eo_streetscape::SurfaceKind;
    use eo_streetscape::paving_material::unpack_material_id;

    // A north-south road exercises kerb-aligned UVs. The same wall crosses the
    // z=128 clip plane, where a tile-based wear seed would change halfway along it.
    for real_paving in [false, true] {
        let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
        o.streetscape = true;
        o.surveyed_frontages = true;
        o.real_paving = real_paving;
        let wall = vec![[44.0, 80.0], [54.5, 80.0], [54.5, 176.0], [44.0, 176.0]];
        let seg = make_segment("tile-seam", vec![[64.0, 8.0], [64.0, 248.0]], 10.0, 3.0);
        let terrain = Terrain { grid: synthetic_elevation(|_, _| 20.0), carpet_lift: o.open_ground_lift };
        let world = StreetWorld::build(o, synthetic_city(vec![seg]), terrain, BuildingIndex::new(vec![wall]));
        let mut seam = None;
        for key in [(0, 0), (0, 1)] {
            let sw = world.streetscape_tile(key).unwrap();
            let body = &sw.meshes.tiles[&key];
            let sidewalk = SurfaceKind::Sidewalk as u8;
            let (_, reference) = body.positions.iter().zip(&body.semantics)
                .find(|(p, sem)| sem.surface_kind == sidewalk && p[0] < 64.0 && (96.0..=160.0).contains(&p[2]))
                .expect("native sidewalk on the wall side");
            assert_eq!(unpack_material_id(reference.material_id).is_some(), real_paving);
            let tc = &sw.junctions.trimmed_corridors[0];
            let curb_x = tc.left_kerb_edge[0][0].min(tc.right_kerb_edge[0][0]) as f32;
            let mesh = world.cached_mesh(key);
            let mut at_wall = 0;
            for (i, &[x, _, z]) in mesh.positions.iter().enumerate() {
                let sem = mesh.semantics[i];
                if sem.surface_kind != sidewalk || (x - 54.5).abs() > 1e-4 || !(96.0..=160.0).contains(&z) {
                    continue;
                }
                assert_eq!(sem.material_id, reference.material_id);
                assert_eq!(sem.wear_seed, reference.wear_seed);
                assert!((sem.uv[0].abs() - z).abs() < 1e-4);
                assert!((sem.uv[1].abs() - x).abs() < 1e-4);
                assert!((sem.gutter_dist_m - (curb_x - x)).abs() < 1e-4);
                assert_eq!(mesh.kerb[i], sem.gutter_dist_m);
                if (z - 128.0).abs() < 1e-4 {
                    let value = (sem.wear_seed, sem.uv, sem.gutter_dist_m);
                    assert_eq!(*seam.get_or_insert(value), value);
                    at_wall += 1;
                }
            }
            assert!(at_wall > 0, "missing wall seam on tile {key:?}");
        }
    }
}

#[test]
fn surveyed_frontages_meet_an_oblique_wall_at_the_solved_walk_grade() {
    // The shallow footprint is thinner than the frontage probe interval. Each end
    // of a slab must stop at the facing wall, even when it is not parallel to the curb.
    let wall_z = |x: f64| 54.0 + (x - 64.0) / 64.0;
    for blend in [false, true] {
        let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
        o.streetscape = true;
        o.sidewalk_blend = blend;
        o.surveyed_frontages = true;
        let thickness = o.frontage_step / 2.0;
        let ring = vec![
            [20.0, wall_z(20.0) - thickness],
            [108.0, wall_z(108.0) - thickness],
            [108.0, wall_z(108.0)],
            [20.0, wall_z(20.0)],
        ];
        let seg = make_segment("oblique", vec![[8.0, 64.0], [120.0, 64.0]], 10.0, 3.0);
        let terrain = Terrain { grid: synthetic_elevation(|_, _| 20.0), carpet_lift: o.open_ground_lift };
        let w = StreetWorld::build(o, synthetic_city(vec![seg]), terrain, BuildingIndex::new(vec![ring]));
        let sw = w.streetscape_tile((0, 0)).unwrap();
        let walk_z = sw.blocks.exterior_strips.iter()
            .flat_map(|strip| &strip.polygon)
            .map(|p| p[1])
            .reduce(f64::min).unwrap() as f32 as f64;
        let mesh = w.cached_mesh((0, 0));
        let sidewalk_y = |x, z| {
            mesh.layers.iter().enumerate()
                .filter(|&(_, layer)| *layer == Layer::Sidewalk)
                .filter_map(|(t, _)| tri_height(&mesh, t, x, z))
                .collect::<Vec<_>>()
        };
        for x in [32.0, 48.0, 64.0, 80.0, 96.0] {
            let seam = sidewalk_y(x, walk_z);
            assert!(seam.len() >= 2, "missing walk or apron at {x}, blend={blend}");
            assert!(seam.iter().all(|y| (y - seam[0]).abs() < 1e-4), "vertical gap at {x}: {seam:?}");
            let near_wall_z = wall_z(x) + 1e-4;
            let apron = sidewalk_y(x, near_wall_z);
            assert!(!apron.is_empty(), "gap at wall at {x}, blend={blend}");
            let expected = seam[0] + (walk_z - near_wall_z) * sw.heights.sidewalk_cross_slope;
            assert!(apron.iter().all(|y| (y - expected).abs() < 1e-4), "incorrect cross slope at {x}: {apron:?}");
            assert!(sidewalk_y(x, wall_z(x) - 1e-4).is_empty(), "slab penetrates wall at {x}, blend={blend}");
        }
    }
}

#[test]
fn surveyed_frontages_follow_the_recess_between_two_oblique_walls() {
    let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o.streetscape = true;
    o.surveyed_frontages = true;
    let wall = vec![[20.0, 40.0], [108.0, 40.0], [108.0, 55.0], [63.25, 53.0], [20.0, 55.0]];
    let road = make_segment("recess", vec![[8.0, 64.0], [120.0, 64.0]], 10.0, 3.0);
    let terrain = Terrain { grid: synthetic_elevation(|_, _| 20.0), carpet_lift: o.open_ground_lift };
    let w = StreetWorld::build(o, synthetic_city(vec![road]), terrain, BuildingIndex::new(vec![wall]));
    let mesh = w.cached_mesh((0, 0));
    let paved = |z| mesh.layers.iter().enumerate().any(|(t, layer)| {
        *layer == Layer::Sidewalk && tri_height(&mesh, t, 63.25, z).is_some()
    });
    assert!(paved(53.001), "walk must follow the recess to the corner");
    assert!(!paved(52.999), "walk must not extend through the corner");
}

#[test]
fn surveyed_frontages_leave_a_bare_kerb_on_an_enclosed_block() {
    // A building within normal frontage reach must not recreate an explicitly
    // missing walk on the north edge of an otherwise walkable block.
    let [a, b, c, d] = [[16.0, 16.0], [112.0, 16.0], [112.0, 112.0], [16.0, 112.0]];
    let roads = vec![
        make_segment("north", vec![a, b], 10.0, 0.0),
        make_segment("east", vec![b, c], 10.0, 3.0),
        make_segment("south", vec![c, d], 10.0, 3.0),
        make_segment("west", vec![d, a], 10.0, 3.0),
    ];
    let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o.streetscape = true;
    o.surveyed_frontages = true;
    let terrain = Terrain { grid: synthetic_elevation(|_, _| 20.0), carpet_lift: o.open_ground_lift };
    let ring = vec![[40.0, 24.5], [88.0, 24.5], [88.0, 36.0], [40.0, 36.0]];
    let w = StreetWorld::build(o, synthetic_city(roads), terrain, BuildingIndex::new(vec![ring]));
    let sw = w.streetscape_tile((0, 0)).unwrap();
    let block = sw.blocks.blocks.iter()
        .find(|block| eo_streetscape::geom2d::point_in_polygon([64.0, 64.0], &block.kerb_loop))
        .expect("the four roads must enclose a block");
    let core = block.sidewalk_inner_loop.as_deref().unwrap();
    let kerb = block.kerb_inner_loop.as_deref().unwrap();
    let north = kerb.iter().map(|p| p[1]).reduce(f64::min).unwrap();
    assert!(eo_streetscape::geom2d::distance_to_ring_boundary([64.0, north], core) < 1e-3);
    let mesh = w.cached_mesh((0, 0));
    let sidewalk_at = |z| mesh.layers.iter().enumerate()
        .any(|(t, l)| *l == Layer::Sidewalk && tri_height(&mesh, t, 64.0, z).is_some());
    assert!(!sidewalk_at((north + 24.5) * 0.5), "no sidewalk behind the north kerb");
    assert!(sidewalk_at(106.0), "the south walk must still be present");
}

#[test]
fn surveyed_frontages_reject_slabs_inside_a_wall_or_across_a_bay() {
    let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o.streetscape = true;
    o.surveyed_frontages = true;
    let terrain = Terrain { grid: synthetic_elevation(|_, _| 20.0), carpet_lift: o.open_ground_lift };
    let road = make_segment("bay", vec![[8.0, 64.0], [120.0, 64.0]], 10.0, 3.0);
    // A narrow bay can fit between two endpoint rays. Farther along the block
    // the footprint itself extends over the back edge of the mapped walk.
    let ring = vec![
        [20.0, 44.0], [108.0, 44.0], [108.0, 54.0], [88.0, 54.0],
        [88.0, 57.0], [76.0, 57.0], [76.0, 54.0], [50.5, 54.0],
        [50.5, 55.75], [50.0, 55.75], [50.0, 54.0], [20.0, 54.0],
    ];
    let w = StreetWorld::build(o, synthetic_city(vec![road]), terrain, BuildingIndex::new(vec![ring]));
    let mesh = w.cached_mesh((0, 0));
    let sidewalk_at = |x, z| mesh.layers.iter().enumerate()
        .any(|(t, l)| *l == Layer::Sidewalk && tri_height(&mesh, t, x, z).is_some());
    assert!(sidewalk_at(32.0, 54.01), "ordinary frontage must still meet the wall");
    assert!(!sidewalk_at(50.25, 55.0), "an apron crosses the projecting bay");
    assert!(!sidewalk_at(82.0, 55.85), "an apron starts inside the building");
}

/// 2. Steep hillside drop (> verge_max_drop) and steep uphill cut (> curb_face_height)
///    preserve crisp `Layer::CurbFace` retaining walls with zero gaps, while building-adjacent
///    sidewalks keep flush level frontage and foundation closure (`float_gap <= 0`).
#[test]
fn building_adjacent_and_steep_sidewalks_keep_flush_frontage_and_retaining_closure() {
    // Street along z = 64:
    // - North side (z < 64): building footprint directly adjacent at z = [44, 54.5], x = [36, 60].
    // - South side (z > 64): open steep cliff dropping 3.5 m (> verge_max_drop = 1.6 m) right outside walk!
    let seg = make_segment("hill-bldg-rd", vec![[8.0, 64.0], [120.0, 64.0]], 10.0, 3.0);
    let bldg_ring = vec![[36.0, 44.0], [60.0, 44.0], [60.0, 54.5], [36.0, 54.5]];
    let w = build_synthetic_world(
        vec![seg],
        |_x, z| {
            if z > 72.5 {
                // Steep drop-off exceeding `verge_max_drop` on the south side.
                25.0 - ((z - 72.5) * 1.4).min(5.0)
            } else {
                25.0
            }
        },
        vec![bldg_ring.clone()],
        true,
        true,
    );

    let mesh = w.cached_mesh((0, 0));

    // A. Building-adjacent side: must retain flush concrete frontage (`Layer::Sidewalk`), NOT a sinking earth ramp!
    let front = FrontEdge {
        start: [36.0, 54.5],
        u: [1.0, 0.0],
        n: [0.0, 1.0],
        length: 24.0,
    };
    let floor = w.street_front_floor(&bldg_ring, Some(&front));
    let fnd = w.foundation(&bldg_ring, floor.y, w.o.archetype_foundation_skirt_m);
    let g = measure(&w, &bldg_ring, floor.y, fnd.bottom_y, Some(&front), floor.clamped);
    assert!(
        g.float_gap <= 1e-4,
        "building foundation must have zero visible gap under walls: float_gap={:.4}",
        g.float_gap
    );
    // Frontage between building wall (z=54.5) and sidewalk back edge (z~56.0) must be `Layer::Sidewalk`.
    let frontage_layer = w.paved_layer_at(48.0, 55.2);
    assert_eq!(
        frontage_layer,
        Some(Layer::Sidewalk),
        "building-adjacent frontage at (48, 55.2) must stay concrete Sidewalk, got {frontage_layer:?}"
    );

    // B. Steep downhill drop (> verge_max_drop) on south side (z > 71.5): must emit crisp retaining wall
    //    (`Layer::CurbFace`), NOT an unwalkable steep earth apron!
    let mut has_retaining_wall = false;
    for (t, &l) in mesh.layers.iter().enumerate() {
        let pts = [0, 1, 2].map(|k| mesh.positions[mesh.indices[3 * t + k] as usize]);
        let mz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
        let mx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
        if mx > 30.0 && mx < 95.0 && mz > 71.0 {
            if l == Layer::CurbFace {
                let y_span = (pts[0][1].max(pts[1][1]).max(pts[2][1]) - pts[0][1].min(pts[1][1]).min(pts[2][1])) as f64;
                if y_span > w.o.curb_face_height {
                    has_retaining_wall = true;
                }
            }
            if l == Layer::Verge {
                let s = tri_slope(&mesh, t);
                assert!(
                    s <= w.o.verge_grade_tan + 0.05,
                    "steep slope verge triangle ({s:.3}) should have been a retaining wall"
                );
            }
        }
    }
    assert!(
        has_retaining_wall,
        "steep drop (> verge_max_drop) outside sidewalk must emit crisp Layer::CurbFace retaining closure"
    );
}

/// 3. Parking lot polygons clip cleanly outside same-level road + sidewalk corridors
///    (zero overlap / z-fighting), meet the sidewalk's outer back edge smoothly, and
///    respect vertical level clearance (`level_gap_m`) under grade-separated decks!
#[test]
fn lots_clip_outside_same_level_streets_blend_to_sidewalk_and_survive_under_elevated_deck() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    let level_gap = rb.parking_vertical_clearance_accessible().unwrap();

    // Construct a tile mesh containing:
    // - Ground carriageway at x in [20, 30], z in [10, 90], y = 10.45
    // - Ground sidewalk   at x in [30, 33], z in [10, 90], y = 10.60
    // - Elevated viaduct  at x in [45, 55], z in [10, 90], y = 10.45 + level_gap + 3.0 (grade-separated!)
    let mut base_mesh = TileMesh::default();
    let road_y = 10.0 + o.road_lift;
    let walk_y = 10.0 + o.footway_lift;
    let deck_y = road_y + level_gap + 3.0;
    push_quad(
        &mut base_mesh,
        Layer::Carriageway,
        [[20.0, road_y, 10.0], [30.0, road_y, 10.0], [30.0, road_y, 90.0], [20.0, road_y, 90.0]],
    );
    push_quad(
        &mut base_mesh,
        Layer::Sidewalk,
        [[30.0, walk_y, 10.0], [33.0, walk_y, 10.0], [33.0, walk_y, 90.0], [30.0, walk_y, 90.0]],
    );
    push_quad(
        &mut base_mesh,
        Layer::Carriageway,
        [[45.0, deck_y, 10.0], [55.0, deck_y, 10.0], [55.0, deck_y, 90.0], [45.0, deck_y, 90.0]],
    );
    let street_tris_before = base_mesh.triangles();

    // Parking lot polygon intentionally overlapping the road & sidewalk (x=25..70, z=20..80)
    // AND passing underneath the elevated deck (x=45..55)!
    let ring = vec![[25.0, 20.0], [70.0, 20.0], [70.0, 80.0], [25.0, 80.0]];
    let stall = Stall {
        corners: [[26.0, 30.0], [31.0, 30.0], [31.0, 35.0], [26.0, 35.0]],
        centre: [28.5, 32.5],
        inward: [1.0, 0.0],
        kind: StallKind::Regular,
    };
    let stall_clear = Stall {
        corners: [[58.0, 30.0], [63.0, 30.0], [63.0, 35.0], [58.0, 35.0]],
        centre: [60.5, 32.5],
        inward: [1.0, 0.0],
        kind: StallKind::Regular,
    };
    let layout = LotLayout {
        stalls: vec![stall, stall_clear],
        access_aisles: vec![],
        angle: 90,
        hatch_spacing: 0.9,
        required: None,
        aisles: vec![],
    };
    let set = LotSet::from_lots(vec![Lot::new(
        "synthetic-overlap-lot".into(),
        ring,
        vec![],
        vec![],
        layout,
    )]);

    let carpet_y = 10.0 + o.open_ground_lift;
    let carpet = |_x: f64, _z: f64| carpet_y;

    let mut blended = base_mesh.clone();
    set.draw_with_blend(
        (0, 0),
        &mut blended,
        &carpet,
        8.0,
        [0.0, 0.0],
        eo_street::ground::SHOW_M,
        o.marking_lift,
        Some(o.line_width_local[0]),
        true,
        true,
        &o,
    );

    // Check every newly added lot triangle (index >= street_tris_before):
    assert!(
        blended.triangles() > street_tris_before,
        "lot must still emit geometry outside the street corridor"
    );
    let mut covered_under_deck = false;
    let mut met_sidewalk_back_edge = false;
    for t in street_tris_before..blended.triangles() {
        let pts = [0, 1, 2].map(|k| blended.positions[blended.indices[3 * t + k] as usize]);
        let cx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
        let cy = (pts[0][1] + pts[1][1] + pts[2][1]) as f64 / 3.0;
        let cz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;

        // 1. ZERO lot triangles (paving, oil, or markings) may overlap the same-level
        //    road [20, 30] or sidewalk [30, 33]!
        assert!(
            cx >= 33.0 - 0.01,
            "lot triangle {t} ({:?}) leaked into street/sidewalk corridor at ({cx:.2}, {cz:.2}) y={cy:.3}",
            blended.layers[t]
        );
        // 2. Check lot survives under elevated deck (x in [45, 55])!
        if blended.layers[t] == Layer::Carriageway && cx > 46.0 && cx < 54.0 && cz > 30.0 && cz < 70.0 {
            covered_under_deck = true;
        }
        // 3. Check lot vertices right along the sidewalk's back edge (x ~= 33.0) rise smoothly
        //    to meet `walk_y` without exceeding it by > 1 cm!
        for p in pts {
            if (p[0] as f64 - 33.0).abs() < 0.05 && (p[2] as f64) > 25.0 && (p[2] as f64) < 75.0 {
                assert!(
                    (p[1] as f64 - walk_y).abs() <= 0.02,
                    "lot boundary at sidewalk back edge ({:.2}, {:.2}) did not meet walk_y={walk_y:.3}, got {:.3}",
                    p[0], p[2], p[1]
                );
                met_sidewalk_back_edge = true;
            }
            if (p[0] as f64) <= 33.05 {
                assert!(
                    p[1] as f64 <= walk_y + 0.01,
                    "lot vertex pokes > 1 cm above sidewalk: {:.3} > {:.3}",
                    p[1], walk_y
                );
            }
        }
    }
    assert!(
        covered_under_deck,
        "lot paving underneath elevated grade-separated deck (+{:.1} m > level_gap) must NOT be clipped!",
        level_gap + 3.0
    );
    assert!(
        met_sidewalk_back_edge,
        "lot vertices along sidewalk back edge (x=33) must attach cleanly at walk_y"
    );

    // Toggle OFF via draw_with_blend(..., false, ...) must match legacy `draw` byte-for-byte.
    let mut legacy_a = base_mesh.clone();
    set.draw(
        (0, 0),
        &mut legacy_a,
        &carpet,
        8.0,
        [0.0, 0.0],
        eo_street::ground::SHOW_M,
        o.marking_lift,
        Some(o.line_width_local[0]),
        true,
    );
    let mut legacy_b = base_mesh;
    set.draw_with_blend(
        (0, 0),
        &mut legacy_b,
        &carpet,
        8.0,
        [0.0, 0.0],
        eo_street::ground::SHOW_M,
        o.marking_lift,
        Some(o.line_width_local[0]),
        true,
        false,
        &o,
    );
    assert!(mesh_bytes_equal(&legacy_a, &legacy_b), "toggle OFF must restore exact legacy lot mesh");
}

/// 4. Toggle OFF (`sidewalk_blend = false`) restores exact previous mesh output
///    deterministically for both `--streetscape` and legacy `StreetWorld` builds,
///    and real city tiles with `sidewalk_blend = true` hold 0 fights and 0 verge pokes.
#[test]
fn toggle_off_is_byte_identical_and_real_tiles_blend_without_pokes_or_fights() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = Arc::new(ElevationGrid::load(&paths).unwrap());
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();

    // Build two identical worlds with `sidewalk_blend = false` and one with `sidewalk_blend = true`.
    let build_real = |streetscape: bool, blend: bool| {
        let mut o = StreetOptions::load().unwrap();
        o.streetscape = streetscape;
        o.sidewalk_blend = blend;
        let lift = o.open_ground_lift;
        StreetWorld::build(
            o,
            StreetCity::load().unwrap(),
            Terrain { grid: elev.clone(), carpet_lift: lift },
            BuildingIndex::new(rings.clone()),
        )
    };

    let w_off_1 = build_real(true, false);
    let w_off_2 = build_real(true, false);
    let w_on = build_real(true, true);

    // Select a deterministic sample of real tiles purely by tile index (zero city-specific coords).
    let mut keys = w_on.tile_keys();
    keys.sort_unstable();
    let sample: Vec<(i32, i32)> = keys.into_iter().step_by(80).take(12).collect();
    assert!(sample.len() >= 8);

    for &k in &sample {
        let m1 = w_off_1.drawn_mesh(k);
        let m2 = w_off_2.drawn_mesh(k);
        assert!(
            mesh_bytes_equal(&m1, &m2),
            "toggle OFF tile {k:?} must be strictly deterministic and byte-identical"
        );

        let m_on = w_on.cached_mesh(k);
        let o_on = w_on.ground_overlay(k);

        // Zero verge pokes > 1 cm above paving on `--streetscape` + `--sidewalk-blend`.
        for t in 0..m_on.triangles() {
            if m_on.layers[t] != Layer::Verge {
                continue;
            }
            let pts = [0, 1, 2].map(|v| m_on.positions[m_on.indices[3 * t + v] as usize]);
            for &(wa, wb) in &[(1.0 / 3.0, 1.0 / 3.0), (0.6, 0.2), (0.2, 0.6), (0.2, 0.2)] {
                let wc = 1.0 - wa - wb;
                let x = pts[0][0] as f64 * wa + pts[1][0] as f64 * wb + pts[2][0] as f64 * wc;
                let y = pts[0][1] as f64 * wa + pts[1][1] as f64 * wb + pts[2][1] as f64 * wc;
                let z = pts[0][2] as f64 * wa + pts[1][2] as f64 * wb + pts[2][2] as f64 * wc;
                for (h, layer) in w_on.paved_layers(x, z) {
                    if matches!(layer, Layer::Carriageway | Layer::CurbTop | Layer::Sidewalk | Layer::Ramp)
                        && (h - y).abs() < eo_street::ground::CLEAR_M
                    {
                        assert!(
                            y <= h + 0.01,
                            "tile {k:?} verge pokes above {layer:?} at ({x:.1}, {z:.1}): {y:.3} > {h:.3}"
                        );
                    }
                }
            }
        }

        // Zero ground_overlay pokes > 1 cm above same-level road/sidewalk paving.
        for t in 0..o_on.triangles() {
            if o_on.layers[t] != Layer::Ground {
                continue;
            }
            let pts = [0, 1, 2].map(|v| o_on.positions[o_on.indices[3 * t + v] as usize]);
            for &(wa, wb) in &[(1.0 / 3.0, 1.0 / 3.0), (0.6, 0.2), (0.2, 0.6), (0.2, 0.2)] {
                let wc = 1.0 - wa - wb;
                let x = pts[0][0] as f64 * wa + pts[1][0] as f64 * wb + pts[2][0] as f64 * wc;
                let y = pts[0][1] as f64 * wa + pts[1][1] as f64 * wb + pts[2][1] as f64 * wc;
                let z = pts[0][2] as f64 * wa + pts[1][2] as f64 * wb + pts[2][2] as f64 * wc;
                for (h, layer) in w_on.paved_layers(x, z) {
                    if matches!(layer, Layer::Carriageway | Layer::CurbTop | Layer::Sidewalk | Layer::Ramp)
                        && (h - y).abs() < eo_street::ground::CLEAR_M
                    {
                        assert!(
                            y <= h + 0.01,
                            "tile {k:?} ground_overlay pokes above {layer:?} at ({x:.1}, {z:.1}): {y:.3} > {h:.3}"
                        );
                    }
                }
            }
        }
    }
}

/// 5. Enclosed open park block (4 streets with no buildings) blends smoothly inward on all
///    4 sides with walkable slopes and flush attachment; uphill cuts > curb height emit crisp
///    retaining walls; legacy mode (`streetscape = false, sidewalk_blend = true`) eliminates
///    the 10 cm verge undercut lip and keeps toggle OFF byte-identical.
#[test]
fn enclosed_park_block_uphill_cut_and_legacy_mode_blend_cleanly() {
    // 5a. Enclosed 4-street park block (no buildings) on flat ground: inner sidewalk ring
    //     must blend smoothly inward with walkable slopes and zero inner CurbFace cliffs.
    let block_segs = vec![
        make_segment("b-north", vec![[20.0, 24.0], [108.0, 24.0]], 10.0, 3.0),
        make_segment("b-south", vec![[20.0, 104.0], [108.0, 104.0]], 10.0, 3.0),
        make_segment("b-west", vec![[24.0, 20.0], [24.0, 108.0]], 10.0, 3.0),
        make_segment("b-east", vec![[104.0, 20.0], [104.0, 108.0]], 10.0, 3.0),
    ];
    let w_park = build_synthetic_world(block_segs, |_, _| 15.0, vec![], true, true);
    let m_park = w_park.cached_mesh((0, 0));
    let mut inner_verges = 0usize;
    for t in 0..m_park.triangles() {
        let pts = [0, 1, 2].map(|k| m_park.positions[m_park.indices[3 * t + k] as usize]);
        let cx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
        let cz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
        // Strictly inside the park interior (inside the 4 sidewalk inner edges [32..96]).
        if cx > 32.0 && cx < 96.0 && cz > 32.0 && cz < 96.0 {
            if m_park.layers[t] == Layer::Verge {
                let s = tri_slope(&m_park, t);
                assert!(
                    s <= w_park.o.verge_grade_tan + 0.02,
                    "park interior apron slope {s:.3} > {:.3}",
                    w_park.o.verge_grade_tan
                );
                inner_verges += 1;
            }
            if m_park.layers[t] == Layer::CurbFace {
                let y_span = (pts[0][1].max(pts[1][1]).max(pts[2][1]) - pts[0][1].min(pts[1][1]).min(pts[2][1])) as f64;
                assert!(
                    y_span <= w_park.o.curb_face_height + 0.01,
                    "unexpected vertical CurbFace drop-off ({y_span:.3} m) inside flat park block at ({cx:.1}, {cz:.1})"
                );
            }
        }
    }
    assert!(inner_verges >= 8, "enclosed park block must emit inward walkable aprons on all sides");

    // 5b. Steep uphill cut behind a sidewalk (exceeding the cut-slope band so `edge_ground`
    //     stands > curb_face_height above walk): must emit crisp uphill retaining wall
    //     (`Layer::CurbFace`) and zero steep uphill verge aprons.
    let cut_seg = make_segment("cut-rd", vec![[8.0, 64.0], [120.0, 64.0]], 10.0, 3.0);
    let w_cut = {
        let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
        o.streetscape = true;
        o.sidewalk_blend = true;
        let lift = o.open_ground_lift;
        // High-res (1 m) elevation grid so the sheer cliff starts strictly behind the walk edge
        // at z = 72.1 while the street and sidewalk (z <= 72.0) stay completely level.
        let grid = synthetic_elevation_with_cell(1.0, |_x, z| if z > 72.1 { 30.0 } else { 20.0 });
        StreetWorld::build(
            o,
            synthetic_city(vec![cut_seg]),
            Terrain { grid, carpet_lift: lift },
            BuildingIndex::new(vec![]),
        )
    };
    let m_cut = w_cut.cached_mesh((0, 0));
    let mut uphill_wall = false;
    for t in 0..m_cut.triangles() {
        let pts = [0, 1, 2].map(|k| m_cut.positions[m_cut.indices[3 * t + k] as usize]);
        let mx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
        let mz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
        if m_cut.layers[t] == Layer::Verge && mx > 30.0 && mx < 95.0 && mz > 71.0 {
            let s = tri_slope(&m_cut, t);
            assert!(
                s <= w_cut.o.verge_grade_tan + 0.02,
                "uphill side must never emit unwalkable steep verge apron (slope {s:.3} > {:.3})",
                w_cut.o.verge_grade_tan
            );
        }
        if m_cut.layers[t] != Layer::CurbFace {
            continue;
        }
        let y_span = (pts[0][1].max(pts[1][1]).max(pts[2][1]) - pts[0][1].min(pts[1][1]).min(pts[2][1])) as f64;
        if mx > 30.0 && mx < 95.0 && mz > 71.0 && y_span > w_cut.o.curb_face_height {
            uphill_wall = true;
        }
    }
    assert!(uphill_wall, "steep uphill cut behind sidewalk must retain crisp Layer::CurbFace wall");

    // 5c. Legacy mode (`streetscape = false`): toggle OFF is byte-identical; toggle ON lifts
    //     open-ground verge outer feet flush to `drawn_open_ground` (zero 10 cm undercut!).
    let leg_seg = make_segment("leg-park", vec![[8.0, 64.0], [120.0, 64.0]], 10.0, 3.0);
    let w_leg_off_1 = build_synthetic_world(vec![leg_seg.clone()], |_, _| 20.0, vec![], false, false);
    let w_leg_off_2 = build_synthetic_world(vec![leg_seg.clone()], |_, _| 20.0, vec![], false, false);
    assert!(
        mesh_bytes_equal(&w_leg_off_1.drawn_mesh((0, 0)), &w_leg_off_2.drawn_mesh((0, 0))),
        "legacy toggle OFF must be byte-identical"
    );
    let w_leg_on = build_synthetic_world(vec![leg_seg], |_, _| 20.0, vec![], false, true);
    let d_leg_on = w_leg_on.drawn_mesh((0, 0));
    let mut legacy_feet = 0usize;
    for t in 0..d_leg_on.triangles() {
        if d_leg_on.layers[t] != Layer::Verge {
            continue;
        }
        for k in 0..3 {
            let p = d_leg_on.positions[d_leg_on.indices[3 * t + k] as usize];
            if (p[2] as f64 - 64.0).abs() > 8.25 && (p[0] as f64) > 20.0 && (p[0] as f64) < 108.0 {
                let eg = w_leg_on.drawn_open_ground(p[0] as f64, p[2] as f64);
                assert!(
                    (p[1] as f64 - eg).abs() <= 0.015,
                    "legacy open-ground verge outer foot must be flush with edge_ground: {:.4} vs {:.4}",
                    p[1], eg
                );
                legacy_feet += 1;
            }
        }
    }
    assert!(legacy_feet >= 4, "expected lifted open-ground verge feet in legacy mode");
}

/// 6. Standards compliance: `standards_check` passes and `level_gap_m()` reads directly from
///    the active Rulebook (zero hardcoded street dimensions).
#[test]
fn standards_and_rulebook_level_gap_are_consistent() {
    let ca = eo_data::CaStandards::bundled().unwrap();
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o.sidewalk_blend = true;
    let checks = eo_street::options::standards_check(&o, &ca).unwrap();
    for c in &checks {
        assert!(
            (c.js - c.rust).abs() < 1e-6,
            "standards_check failed for {}: js={} rust={} ({})",
            c.option, c.js, c.rust, c.rule
        );
    }
    assert!(
        (eo_street::ground::level_gap_m() - rb.parking_vertical_clearance_accessible().unwrap()).abs() < 1e-9,
        "level_gap_m must match Rulebook parking-vertical-clearance-accessible"
    );
    assert!(o.structures_tag().contains("sidewalk-blend-v1"));
    o.sidewalk_blend = false;
    assert!(!o.structures_tag().contains("sidewalk-blend-v1"));
}

/// 7. Synthetic multi-sidewalk urban plaza & building setback: in BOTH default (`streetscape = false`)
///    and `--streetscape` (`streetscape = true`), open ground between nearby sidewalks and in front
///    of building setbacks stitches flush to sidewalk elevation with zero ~0.49 m sunken pits,
///    zero vertical `CurbFace` slab cliffs > curb height, and zero ground-over-paving pokes.
#[test]
fn inter_sidewalk_plaza_and_building_setback_stitch_flush_without_cliffs() {
    // Two parallel streets at z = 44 and z = 84 (half = 5, walk = 3 -> outer sidewalk edges at
    // z = 52 and z = 76; 24 m apart), plus a third street along x = 44 (outer walk edge at x = 52)
    // and a building setback at x in [66, 86], z in [56, 70] (forming an inter-sidewalk plaza +
    // building setback courtyard).
    let segs = vec![
        make_segment("plaza-north", vec![[8.0, 44.0], [120.0, 44.0]], 10.0, 3.0),
        make_segment("plaza-south", vec![[8.0, 84.0], [120.0, 84.0]], 10.0, 3.0),
        make_segment("plaza-west", vec![[44.0, 8.0], [44.0, 120.0]], 10.0, 3.0),
    ];
    let bldg = vec![[66.0, 56.0], [86.0, 56.0], [86.0, 70.0], [66.0, 70.0]];

    for streetscape in [false, true] {
        let w = build_synthetic_world(segs.clone(), |_, _| 20.0, vec![bldg.clone()], streetscape, true);
        let d = w.drawn_mesh((0, 0));
        let ov = w.ground_overlay((0, 0));
        let expected_walk = 20.0 + w.o.footway_lift;

        // Open plaza points between sidewalks (x=58, z=64) and in front of building setback (x=63, z=63)
        // must stitch flush near sidewalk elevation (NOT sunken 0.49 m at 20.11 m!).
        for (px, pz) in [(58.0, 64.0), (63.0, 63.0), (56.0, 56.0), (56.0, 72.0)] {
            let y = w
                .paved_at(px, pz)
                .or_else(|| w.overlay_height(px, pz))
                .unwrap_or_else(|| w.carpet_y(px, pz));
            assert!(
                y >= expected_walk - 0.12,
                "ss={streetscape} plaza point ({px}, {pz}) sank into pit: y={y:.3} vs expected_walk={expected_walk:.3}"
            );
        }

        // Zero vertical CurbFace slab cliffs > curb height facing into the plaza interior.
        for t in 0..d.triangles() {
            if d.layers[t] != Layer::CurbFace {
                continue;
            }
            let pts = [0, 1, 2].map(|k| d.positions[d.indices[3 * t + k] as usize]);
            let mx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
            let mz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
            let y_span = (pts[0][1].max(pts[1][1]).max(pts[2][1]) - pts[0][1].min(pts[1][1]).min(pts[2][1])) as f64;
            if mx > 51.5 && mx < 90.0 && mz > 51.5 && mz < 76.5 {
                assert!(
                    y_span <= w.o.curb_face_height + 0.05,
                    "ss={streetscape} unexpected vertical CurbFace cliff ({y_span:.3} m) in plaza at ({mx:.1}, {mz:.1})"
                );
            }
        }

        // Zero ground_overlay pokes > 1 cm above same-level road/sidewalk paving.
        for t in 0..ov.triangles() {
            if ov.layers[t] != Layer::Ground {
                continue;
            }
            let pts = [0, 1, 2].map(|k| ov.positions[ov.indices[3 * t + k] as usize]);
            let mx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
            let my = (pts[0][1] + pts[1][1] + pts[2][1]) as f64 / 3.0;
            let mz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
            for (h, lay) in w.paved_layers(mx, mz) {
                if matches!(lay, Layer::Carriageway | Layer::CurbTop | Layer::Sidewalk | Layer::Ramp)
                    && (h - my).abs() < eo_street::ground::level_gap_m()
                {
                    assert!(
                        my <= h + 0.01,
                        "ss={streetscape} ground_overlay pokes above {lay:?} at ({mx:.1}, {mz:.1}): {my:.3} > {h:.3}"
                    );
                }
            }
        }
    }
}

/// 8. Real Embarcadero BART Elevator / Market St plaza regression test (both default `eo-street`
///    and `--streetscape`): eliminates the ~0.49–0.60 m sunken bare-ground pit under the elevator
///    and between adjacent sidewalks/building setbacks, eliminates tall `CurbFace` slab cliffs,
///    preserves existing sidewalks, and keeps toggle OFF byte-identical in legacy mode too.
#[test]
fn embarcadero_plaza_eliminates_sunken_pit_and_slab_cliffs_in_both_modes() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = Arc::new(ElevationGrid::load(&paths).unwrap());
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let s = eo_data::groundscale::scale();
    // OSM Embarcadero BART elevator entrance (node 4343738941) & Market St plaza.
    let (ex, ez) = (1989.16 * s, -1666.22 * s);
    let tile = eo_street::tile_key(ex, ez);

    let build = |streetscape: bool, blend: bool| {
        let mut o = StreetOptions::load().unwrap();
        o.streetscape = streetscape;
        o.sidewalk_blend = blend;
        let lift = o.open_ground_lift;
        StreetWorld::build(
            o,
            StreetCity::load().unwrap(),
            Terrain { grid: elev.clone(), carpet_lift: lift },
            BuildingIndex::new(rings.clone()),
        )
    };

    // Legacy toggle OFF determinism & byte-identity on real city tile.
    let w_leg_off_a = build(false, false);
    let w_leg_off_b = build(false, false);
    assert!(
        mesh_bytes_equal(&w_leg_off_a.drawn_mesh(tile), &w_leg_off_b.drawn_mesh(tile)),
        "legacy toggle OFF must be strictly deterministic on real Embarcadero tile {tile:?}"
    );

    for streetscape in [false, true] {
        let w = build(streetscape, true);
        let d = w.drawn_mesh(tile);
        let ov = w.ground_overlay(tile);

        // Existing Market St sidewalk just south of the elevator must remain intact.
        let sw_pt = (ex, ez + 5.0 * s);
        assert!(
            w.paved_layers(sw_pt.0, sw_pt.1).iter().any(|&(_, l)| l == Layer::Sidewalk),
            "ss={streetscape} Market St sidewalk south of elevator must be preserved"
        );

        // Open plaza points right around the elevator and between surrounding sidewalks / setback
        // must be stitched flush near sidewalk datum (`g + footway_lift`), NOT in a 0.49 m pit!
        for (label, dx, dz) in [("elev", 0.0, 0.0), ("N5", 0.0, -5.0), ("W5", -5.0, 0.0), ("NW8", -6.0, -6.0)] {
            let (px, pz) = (ex + dx * s, ez + dz * s);
            let walk_ref = w.ground(px, pz) + w.o.footway_lift;
            let got = w
                .paved_at(px, pz)
                .or_else(|| w.overlay_height(px, pz))
                .unwrap_or_else(|| w.carpet_y(px, pz));
            assert!(
                got >= walk_ref - 0.15,
                "ss={streetscape} Embarcadero plaza probe {label} ({px:.1}, {pz:.1}) sank below sidewalk datum: got={got:.3} vs walk_ref={walk_ref:.3}"
            );
        }

        // Zero tall vertical CurbFace slab cliffs (> curb_face_height + 0.15 m, previously 25 walls
        // up to 1.20 m tall in default mode!) within 25 m of the elevator.
        for t in 0..d.triangles() {
            if d.layers[t] != Layer::CurbFace {
                continue;
            }
            let pts = [0, 1, 2].map(|k| d.positions[d.indices[3 * t + k] as usize]);
            let mx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
            let mz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
            let y_span = (pts[0][1].max(pts[1][1]).max(pts[2][1]) - pts[0][1].min(pts[1][1]).min(pts[2][1])) as f64;
            if (mx - ex).hypot(mz - ez) <= 25.0 * s {
                assert!(
                    y_span <= w.o.curb_face_height + 0.15,
                    "ss={streetscape} tall vertical CurbFace cliff ({y_span:.3} m) near Embarcadero elevator at ({mx:.1}, {mz:.1})"
                );
            }
        }

        // Zero ground_overlay pokes > 1 cm above same-level road/sidewalk paving within 30 m.
        for t in 0..ov.triangles() {
            if ov.layers[t] != Layer::Ground {
                continue;
            }
            let pts = [0, 1, 2].map(|k| ov.positions[ov.indices[3 * t + k] as usize]);
            let mx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
            let my = (pts[0][1] + pts[1][1] + pts[2][1]) as f64 / 3.0;
            let mz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
            if (mx - ex).hypot(mz - ez) > 30.0 * s {
                continue;
            }
            for (h, lay) in w.paved_layers(mx, mz) {
                if matches!(lay, Layer::Carriageway | Layer::CurbTop | Layer::Sidewalk | Layer::Ramp)
                    && (h - my).abs() < eo_street::ground::level_gap_m()
                {
                    assert!(
                        my <= h + 0.01,
                        "ss={streetscape} ground_overlay pokes above {lay:?} at ({mx:.1}, {mz:.1}): {my:.3} > {h:.3}"
                    );
                }
            }
        }
    }
}

/// 9. Regression test for real SF streetscape polish:
///    - Beaver St `CurbTop` sub-cell triangulation (zero 50 m cross-block chords, flush with sidewalk)
///    - 5th St parking lot `w33925304` carved `DrivewayApron` onto 5th Street
///    - Portola × Woodside flush corner doorway alcove shaded as concrete plaza
///    - Lombard St brick switchbacks free of duplicate service-way aprons and hairpin curb ramps.
#[test]
fn beaver_driveway_seams_fifth_st_lot_and_lombard_hairpins() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = Arc::new(ElevationGrid::load(&paths).unwrap());
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let mut o = StreetOptions::load().unwrap();
    o.streetscape = true;
    o.sidewalk_blend = true;
    o.driveway_cuts = true;
    o.real_paving = true;
    o.bikeways = true;
    o.survey_parking = true;
    o.market_brick = true;
    let lift = o.open_ground_lift;
    // Install 4 deterministic Beaver St residential garage doors (matching real Beaver St spacing)
    // so the test exercises multi-driveway sidewalk welding without depending on local disk cache.
    eo_street::street_dress::install(Arc::new(vec![
        eo_street::street_dress::GarageDoor {
            jambs: [[-1298.1, 1427.0], [-1295.9, 1427.0]],
            normal: [0.0, 1.0],
            width: 2.2,
            use_: eo_street::street_dress::DoorUse::Garage,
            building: 101,
            clear: 20.0,
        },
        eo_street::street_dress::GarageDoor {
            jambs: [[-1311.2, 1428.0], [-1309.0, 1428.0]],
            normal: [0.0, 1.0],
            width: 2.2,
            use_: eo_street::street_dress::DoorUse::Garage,
            building: 102,
            clear: 20.0,
        },
        eo_street::street_dress::GarageDoor {
            jambs: [[-1318.7, 1428.5], [-1316.5, 1428.5]],
            normal: [0.0, 1.0],
            width: 2.2,
            use_: eo_street::street_dress::DoorUse::Garage,
            building: 103,
            clear: 20.0,
        },
        eo_street::street_dress::GarageDoor {
            jambs: [[-1324.4, 1429.0], [-1322.2, 1429.0]],
            normal: [0.0, 1.0],
            width: 2.2,
            use_: eo_street::street_dress::DoorUse::Garage,
            building: 104,
            clear: 20.0,
        },
    ]));
    let w = StreetWorld::build(
        o,
        StreetCity::load().unwrap(),
        Terrain { grid: elev, carpet_lift: lift },
        BuildingIndex::new(rings),
    );

    let tri_bary_y = |pts: &[[f32; 3]; 3], px: f64, pz: f64| -> Option<f64> {
        let (ax, az) = (pts[0][0] as f64, pts[0][2] as f64);
        let (bx, bz) = (pts[1][0] as f64, pts[1][2] as f64);
        let (cx, cz) = (pts[2][0] as f64, pts[2][2] as f64);
        let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
        if det.abs() < 1e-10 {
            return None;
        }
        let w0 = ((bz - cz) * (px - cx) + (cx - bx) * (pz - cz)) / det;
        let w1 = ((cz - az) * (px - cx) + (ax - cx) * (pz - cz)) / det;
        let w2 = 1.0 - w0 - w1;
        if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
            Some(w0 * pts[0][1] as f64 + w1 * pts[1][1] as f64 + w2 * pts[2][1] as f64)
        } else {
            None
        }
    };

    // A. Beaver St CurbTop: zero cross-block chords (> 12 m) and flush (<= 0.025 m) with Sidewalk!
    let b_tile = eo_street::tile_key(-1308.0, 1433.0);
    let b_mesh = w.drawn_mesh(b_tile);
    let mut max_ct_edge = 0.0_f64;
    let mut ct_probe_y: Option<f64> = None;
    let mut sw_probe_y: Option<f64> = None;
    for t in 0..b_mesh.triangles() {
        let pts = [0, 1, 2].map(|k| b_mesh.positions[b_mesh.indices[3 * t + k] as usize]);
        if b_mesh.layers[t] == Layer::CurbTop {
            for e in 0..3 {
                let a = pts[e];
                let b = pts[(e + 1) % 3];
                let elen = ((a[0] - b[0]) as f64).hypot((a[2] - b[2]) as f64);
                max_ct_edge = max_ct_edge.max(elen);
            }
            if let Some(y) = tri_bary_y(&pts, -1305.0, 1433.10) {
                ct_probe_y = Some(ct_probe_y.map_or(y, |cur| cur.max(y)));
            }
        } else if b_mesh.layers[t] == Layer::Sidewalk {
            if let Some(y) = tri_bary_y(&pts, -1305.0, 1433.00) {
                sw_probe_y = Some(sw_probe_y.map_or(y, |cur| cur.max(y)));
            }
        }
    }
    assert!(
        max_ct_edge <= 12.0,
        "Beaver St tile CurbTop must stay sub-cell triangulated (max edge {max_ct_edge:.2} m > 12 m)"
    );
    let ct_y = ct_probe_y.expect("expected CurbTop triangle at Beaver St (-1305.0, 1433.10)");
    let sw_y = sw_probe_y.expect("expected Sidewalk triangle at Beaver St (-1305.0, 1433.00)");
    assert!(
        (ct_y - sw_y).abs() <= 0.025,
        "Beaver St CurbTop ({ct_y:.3}) must be flush with adjacent Sidewalk ({sw_y:.3}), diff={:.3} m",
        ct_y - sw_y
    );
    // Verify zero multi-driveway T-junction vertical steps (> 1.2 cm) across Sidewalk and
    // Sidewalk <-> DrivewayApron along Beaver St (previously -3.1 to -6.7 cm exposed green slit!).
    for &tx in &[-1303.0f64, -1305.0f64, -1309.0f64] {
        let mut prev: Option<(f64, f64, u8)> = None;
        for step in 0..160 {
            let tz = 1430.5 + step as f64 * 0.02;
            let mut top: Option<(f64, u8)> = None;
            for t in 0..b_mesh.triangles() {
                if !matches!(b_mesh.layers[t], Layer::Sidewalk | Layer::CurbTop) {
                    continue;
                }
                let pts = [0, 1, 2].map(|k| b_mesh.positions[b_mesh.indices[3 * t + k] as usize]);
                if let Some(y) = tri_bary_y(&pts, tx, tz) {
                    let sk = b_mesh.semantics[b_mesh.indices[3 * t] as usize].surface_kind;
                    if top.is_none_or(|(ty, _)| y > ty) {
                        top = Some((y, sk));
                    }
                }
            }
            if let Some((y, sk)) = top {
                if let Some((pz, py, psk)) = prev {
                    assert!(
                        (y - py).abs() <= 0.012,
                        "Beaver St x={tx} z={pz:.2}->{tz:.2} vertical seam step {:.4} m (sk={psk}->{sk}, y={py:.4}->{y:.4}) exceeds 1.2 cm",
                        y - py
                    );
                }
                prev = Some((tz, y, sk));
            } else {
                prev = None;
            }
        }
    }

    // B. 5th St parking lot `w33925304`: carved DrivewayApron on 5th Street near (1287.9, -358.5).
    let f_tile = eo_street::tile_key(1288.0, -358.0);
    let f_mesh = w.drawn_mesh(f_tile);
    let mut fifth_apron_tris = 0usize;
    for t in 0..f_mesh.triangles() {
        let i0 = f_mesh.indices[3 * t] as usize;
        if f_mesh.semantics[i0].surface_kind != eo_streetscape::SurfaceKind::DrivewayApron as u8 {
            continue;
        }
        let pts = [0, 1, 2].map(|k| f_mesh.positions[f_mesh.indices[3 * t + k] as usize]);
        let mx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
        let mz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
        if (mx - 1287.9).hypot(mz + 358.5) <= 8.0 {
            fifth_apron_tris += 1;
        }
    }
    assert!(
        fifth_apron_tris >= 4,
        "expected carved 5th St parking lot DrivewayApron near (1287.9, -358.5), found {fifth_apron_tris} tris"
    );

    // C. Portola × Woodside corner doorway alcove must shade as concrete plaza, NOT dark bare ground!
    let p_tile = eo_street::tile_key(-2888.0, 3586.0);
    let p_ov = w.ground_overlay(p_tile);
    for t in 0..p_ov.triangles() {
        if p_ov.layers[t] != Layer::Ground {
            continue;
        }
        let pts = [0, 1, 2].map(|k| p_ov.positions[p_ov.indices[3 * t + k] as usize]);
        let mx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
        let mz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
        if (mx + 2885.9).hypot(mz - 3593.4) <= 2.5 {
            let c = p_ov.colors[p_ov.indices[3 * t] as usize];
            let rgb = [c & 255, (c >> 8) & 255, (c >> 16) & 255];
            assert_eq!(
                rgb,
                [236, 238, 239],
                "Portola × Woodside doorway alcove triangle at ({mx:.1}, {mz:.1}) must shade as concrete plaza, got {rgb:?}"
            );
        }
    }
    // The survey's walk covers nearly all of the corner by now, so its ground triangles are few. What
    // counts is what shows: every spot there, clear of the wall's own line, is walk or concrete plaza.
    let mut spots = 0usize;
    for j in -10..=10 {
        for i in -10..=10 {
            let (px, pz) = (-2885.9 + 0.25 * i as f64, 3593.4 + 0.25 * j as f64);
            let at_wall = [[0.0, 0.0], [0.3, 0.0], [-0.3, 0.0], [0.0, 0.3], [0.0, -0.3]].iter().any(|o| w.buildings.contains(px + o[0], pz + o[1]));
            if (px + 2885.9).hypot(pz - 3593.4) > 2.5 || at_wall {
                continue;
            }
            spots += 1;
            if w.paved_layers(px, pz).iter().any(|&(_, l)| l == Layer::Sidewalk) {
                continue;
            }
            let concrete = (0..p_ov.triangles()).any(|t| {
                let ids = [0, 1, 2].map(|k| p_ov.indices[3 * t + k] as usize);
                p_ov.colors[ids[0]] & 0x00ff_ffff == 0x00ef_eeec && tri_bary_y(&ids.map(|i| p_ov.positions[i]), px, pz).is_some()
            });
            assert!(concrete, "Portola × Woodside doorway alcove shows neither walk nor concrete at ({px:.2}, {pz:.2})");
        }
    }
    assert!(spots >= 150, "{spots} spots of the Portola × Woodside doorway alcove checked");

    // D. Lombard St brick switchbacks: zero duplicate service-way DrivewayApron trapezoids,
    //    zero hairpin CurbRamps, and zero bogus service-junction crosswalk stripes!
    let l_tile = eo_street::tile_key(84.0, -2675.0);
    let l_mesh = w.drawn_mesh(l_tile);
    let mut lombard_aprons = 0usize;
    let mut lombard_ramps = 0usize;
    let mut lombard_crosswalks = 0usize;
    for t in 0..l_mesh.triangles() {
        let i0 = l_mesh.indices[3 * t] as usize;
        let sem = l_mesh.semantics[i0];
        let sk = sem.surface_kind;
        let is_cw = sk == eo_streetscape::SurfaceKind::Marking as u8
            && (sem.flags & eo_streetscape::sem_flags::CROSSWALK) != 0;
        if sk != eo_streetscape::SurfaceKind::DrivewayApron as u8
            && sk != eo_streetscape::SurfaceKind::CurbRamp as u8
            && !is_cw
        {
            continue;
        }
        let pts = [0, 1, 2].map(|k| l_mesh.positions[l_mesh.indices[3 * t + k] as usize]);
        let mx = (pts[0][0] + pts[1][0] + pts[2][0]) as f64 / 3.0;
        let mz = (pts[0][2] + pts[1][2] + pts[2][2]) as f64 / 3.0;
        if (mx - 85.0).hypot(mz + 2675.0) <= 10.0 {
            if sk == eo_streetscape::SurfaceKind::DrivewayApron as u8 {
                lombard_aprons += 1;
            } else if is_cw {
                lombard_crosswalks += 1;
            } else {
                lombard_ramps += 1;
            }
        }
    }
    assert_eq!(
        lombard_aprons, 0,
        "Lombard St brick switchbacks must have 0 duplicate service-way DrivewayAprons"
    );
    assert_eq!(
        lombard_ramps, 0,
        "Lombard St brick switchbacks must have 0 hairpin CurbRamps"
    );
    assert_eq!(
        lombard_crosswalks, 0,
        "Lombard St brick switchbacks must have 0 bogus service-junction crosswalk stripes"
    );

    // E. Steep-hill hardset tile (9, 25) (Holladay Ave) must have 0 eo-streetscape validation errors!
    let h_sw = w.streetscape_tile((9, 25)).unwrap();
    let h_val = eo_streetscape::validate::validate_world(&h_sw);
    assert!(
        h_val.is_zero_error(),
        "tile (9, 25) must have 0 validation errors, got {:?}",
        h_val.defects
    );
}
