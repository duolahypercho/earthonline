//! Verification-first integration tests for Step 1 universal Z-style serpentine
//! switchback roadways, concentric rounded curb rims, curved retaining walls,
//! watertight teardrop planter terraces, and exported Step 2 / Step 3 metadata
//! across worldwide rulebooks (`us-ca-sf`, `jp-tokyo`, `nl-amsterdam`,
//! `un-vienna-baseline`) and real San Francisco sites (Lombard St & Vermont St).

use eo_data::standards::Rulebook;
use eo_streetscape::geom2d::{
    P2, dist, distance_to_ring_boundary, point_in_polygon, poly_overlap_area,
    polygon_centroid, polygons_strictly_overlap, project_point_to_polyline,
    segments_strictly_cross, signed_area,
};
use eo_streetscape::heights::{ElevationSampler, GridElevationSampler};
use eo_streetscape::ingest::{GlobalFrame, SourceNetwork, SourceOneway, SourceWay};
use eo_streetscape::paving_material::{PavingMaterial, unpack_material_id};
use eo_streetscape::switchback::{
    SwitchbackCorridor, SwitchbackDetectConfig, detect_switchback_polyline,
};
use eo_streetscape::validate::validate_world;
use eo_streetscape::{StreetscapeBuildOptions, StreetscapeWorld, SurfaceKind};

#[derive(Clone, Copy, Debug)]
struct SlopedHillTerrain {
    base_y: f64,
    grade_x: f64,
    grade_z: f64,
}

impl ElevationSampler for SlopedHillTerrain {
    fn sample_ground(&self, x: f64, z: f64) -> f64 {
        self.base_y + self.grade_x * x + self.grade_z * z
    }
}

fn make_network(name: &str, rulebook_id: &str) -> SourceNetwork {
    let (lat, lon) = match rulebook_id {
        "jp-tokyo" => (35.6895, 139.6917),
        "nl-amsterdam" => (52.3676, 4.9041),
        _ => (37.7780, -122.4194),
    };
    SourceNetwork::empty(name, rulebook_id, GlobalFrame::at_lat_lon(lat, lon, 1.0))
}

/// Build a synthetic Z-style serpentine switchback running along +X from `x = 0` to `x = span_x`
/// with `num_turns` alternating hairpin bends of transverse half-amplitude `amp_z` plus straight
/// cross streets at both ends.
fn build_synthetic_switchback_network(
    name: &str,
    rulebook_id: &str,
    num_turns: usize,
    span_x: f64,
    amp_z: f64,
    surface: Option<&str>,
) -> SourceNetwork {
    let mut net = make_network(name, rulebook_id);
    let lead = 11.0;
    let body = span_x - 2.0 * lead;
    let mut pts: Vec<P2> = Vec::with_capacity(num_turns + 4);
    pts.push([0.0, 0.0]);
    pts.push([lead, 0.0]);
    for k in 0..num_turns {
        let frac = (k as f64 + 0.5) / (num_turns as f64);
        let x = lead + body * frac;
        let z = if k % 2 == 0 { -amp_z } else { amp_z };
        pts.push([x, z]);
    }
    pts.push([span_x - lead, 0.0]);
    pts.push([span_x, 0.0]);

    let mut sb = SourceWay::simple("sb-main", "Serpentine Way", "residential", pts);
    sb.oneway = SourceOneway::Forward;
    sb.lanes = Some(1);
    sb.sidewalk_left_m = Some(5.5);
    sb.sidewalk_right_m = Some(5.5);
    sb.surface = surface.map(str::to_string);

    // Top cross street at x = 0 and bottom cross street at x = span_x
    let mut top_cross =
        SourceWay::simple("cross-top", "Summit St", "tertiary", vec![[0.0, -45.0], [0.0, 45.0]]);
    top_cross.lanes = Some(2);
    let mut bot_cross = SourceWay::simple(
        "cross-bot",
        "Valley St",
        "residential",
        vec![[span_x, -45.0], [span_x, 45.0]],
    );
    bot_cross.lanes = Some(2);

    // Straight continuations past top and bottom cross streets
    let west_cont =
        SourceWay::simple("cont-west", "Summit Approach", "tertiary", vec![[-45.0, 0.0], [0.0, 0.0]]);
    let east_cont = SourceWay::simple(
        "cont-east",
        "Valley Continuation",
        "residential",
        vec![[span_x, 0.0], [span_x + 45.0, 0.0]],
    );

    net.ways.extend([sb, top_cross, bot_cross, west_cont, east_cont]);
    net
}

fn ring_self_intersects(ring: &[P2]) -> bool {
    let n = ring.len();
    if n < 4 {
        return false;
    }
    for i in 0..n {
        let a1 = ring[i];
        let a2 = ring[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j + 1 == n {
                continue;
            }
            let b1 = ring[j];
            let b2 = ring[(j + 1) % n];
            if segments_strictly_cross(a1, a2, b1, b2, 1e-3) {
                return true;
            }
        }
    }
    false
}

fn tri_y_at(a: [f32; 3], b: [f32; 3], c: [f32; 3], x: f64, z: f64, eps: f64) -> Option<f64> {
    let (ax, az) = (a[0] as f64, a[2] as f64);
    let (bx, bz) = (b[0] as f64, b[2] as f64);
    let (cx, cz) = (c[0] as f64, c[2] as f64);
    let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
    if det.abs() < 1e-10 {
        return None;
    }
    let w0 = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
    let w1 = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
    let w2 = 1.0 - w0 - w1;
    if w0 >= -eps && w1 >= -eps && w2 >= -eps {
        Some(w0 * a[1] as f64 + w1 * b[1] as f64 + w2 * c[1] as f64)
    } else {
        None
    }
}

fn sample_surface_ys(world: &StreetscapeWorld, kind: SurfaceKind, p: P2) -> Vec<f64> {
    let mut ys = Vec::new();
    for tile in world.meshes.tiles.values() {
        for (ti, &sk) in tile.surface_kinds.iter().enumerate() {
            if sk != kind {
                continue;
            }
            let a = tile.positions[tile.indices[3 * ti] as usize];
            let b = tile.positions[tile.indices[3 * ti + 1] as usize];
            let c = tile.positions[tile.indices[3 * ti + 2] as usize];
            if let Some(y) = tri_y_at(a, b, c, p[0], p[1], 1e-4) {
                ys.push(y);
            }
        }
    }
    ys
}

fn min_vertex_dist_to_surface(world: &StreetscapeWorld, kind: SurfaceKind, pos: [f64; 3]) -> f64 {
    let mut best = f64::INFINITY;
    for tile in world.meshes.tiles.values() {
        for (vi, p) in tile.positions.iter().enumerate() {
            if tile.semantics[vi].surface_kind != kind as u8 {
                continue;
            }
            let dx = p[0] as f64 - pos[0];
            let dy = p[1] as f64 - pos[1];
            let dz = p[2] as f64 - pos[2];
            best = best.min((dx * dx + dy * dy + dz * dz).sqrt());
        }
    }
    best
}

fn assert_switchback_invariants(world: &StreetscapeWorld, sb: &SwitchbackCorridor, terrain: &dyn ElevationSampler) {
    assert!(sb.carriageway_polygon.len() >= 12);
    assert!(signed_area(&sb.carriageway_polygon) > 0.0, "carriageway must have positive winding");
    assert!(!ring_self_intersects(&sb.carriageway_polygon), "carriageway must not self-intersect");

    // ZERO miter pie-wedge overshoots: every carriageway vertex stays within half_w + 0.12 m of smoothed centerline.
    let max_cw_off = sb.carriageway_half_w + 0.12;
    for &pt in &sb.carriageway_polygon {
        let (_, _, d, _) = project_point_to_polyline(pt, &sb.smoothed_centerline).unwrap();
        assert!(
            d <= max_cw_off,
            "carriageway vertex {pt:?} overshoots smoothed centerline by {d:.3} m > {max_cw_off:.3} m (miter spike/pie-wedge)"
        );
    }

    // Concentric curb rim shapes: strictly disjoint from carriageway, no self-intersections, concentric radius.
    assert!(!sb.curb_rim_shapes.is_empty(), "switchback must emit concentric curb rim shapes");
    let max_rim_off = sb.carriageway_half_w + sb.curb_rim_width + 0.15;
    for rim in &sb.curb_rim_shapes {
        assert!(signed_area(&rim.outer) > 0.0, "curb rim must have positive winding");
        assert!(!ring_self_intersects(&rim.outer), "curb rim must not self-intersect");
        assert!(
            poly_overlap_area(&rim.outer, &sb.carriageway_polygon)
                - rim.holes.iter().map(|h| poly_overlap_area(h, &sb.carriageway_polygon)).sum::<f64>()
                < 0.05,
            "curb rim must not overlap carriageway"
        );
        for &pt in &rim.outer {
            let (_, _, d, _) = project_point_to_polyline(pt, &sb.smoothed_centerline).unwrap();
            assert!(
                d <= max_rim_off,
                "curb rim vertex {pt:?} overshoots centerline by {d:.3} m > {max_rim_off:.3} m"
            );
        }
    }

    // ZERO wide folded sidewalks inside the Z-curve pockets!
    for ext in &world.blocks.exterior_strips {
        assert_ne!(
            ext.corridor_idx, sb.corridor_idx,
            "switchback corridor must NOT emit folded inner exterior sidewalk strips"
        );
    }
    for j in &world.junctions.junctions {
        for r in &j.curb_ramps {
            assert_ne!(
                r.corridor_idx, sb.corridor_idx,
                "switchback corridor must NOT emit mid-switchback yellow CurbRamps"
            );
        }
    }

    // Terraces strictly disjoint from carriageway & curb rim, zero holes, valid sloped elevation!
    assert!(!sb.terraces.is_empty(), "switchback must produce enclosed teardrop planter terraces");
    for ter in &sb.terraces {
        assert!(ter.area_m2 >= 0.75, "terrace {} degenerate area {:.2}", ter.id, ter.area_m2);
        assert!(signed_area(&ter.polygon) > 0.0, "terrace {} non-positive winding", ter.id);
        assert!(!ring_self_intersects(&ter.polygon), "terrace {} self-intersects", ter.id);
        assert!(
            !polygons_strictly_overlap(&ter.polygon, &sb.carriageway_polygon, 0.05),
            "terrace {} overlaps carriageway",
            ter.id
        );
        let probe = if point_in_polygon(ter.centroid_3d_xz(), &ter.polygon)
            && distance_to_ring_boundary(ter.centroid_3d_xz(), &ter.polygon) > 0.25
        {
            ter.centroid_3d_xz()
        } else {
            let c = polygon_centroid(&ter.polygon);
            c
        };
        if point_in_polygon(probe, &ter.polygon)
            && distance_to_ring_boundary(probe, &ter.polygon) > 0.25
        {
            let ys = sample_surface_ys(world, SurfaceKind::Grass, probe);
            assert!(
                !ys.is_empty(),
                "terrace {} has a hole at interior point {probe:?} (0 SurfaceKind::Grass tris)",
                ter.id
            );
            let g = terrain.sample_ground(probe[0], probe[1]);
            for y in ys {
                assert!(y.is_finite(), "terrace {} non-finite y", ter.id);
                assert!(
                    y >= g + 0.01,
                    "terrace {} dips below terrain at {probe:?}: y={y:.3} < ground={g:.3}",
                    ter.id
                );
            }
        }
    }

    // Exported Step 2 outer flank corridors present!
    assert!(!sb.flanks.is_empty(), "switchback must export outer flank corridors for Step 2 stairs");
}

#[test]
fn pure_geometric_detector_classifies_synthetic_and_real_sf_switchbacks_and_rejects_normal_hills() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let cfg = SwitchbackDetectConfig::from_rulebook(&rb).unwrap();

    // 1. Synthetic 8-turn Z-switchback (27% slope)
    let syn8 = build_synthetic_switchback_network("syn-8turn", "us-ca-sf", 8, 145.0, 8.0, Some("bricks"));
    let hill27 = SlopedHillTerrain { base_y: 60.0, grade_x: -0.27, grade_z: 0.0 };
    let det8 = detect_switchback_polyline(&syn8.ways[0].points, Some(&hill27), &cfg);
    assert!(det8.is_some(), "synthetic 8-turn 27% Z-switchback must be detected");
    let m8 = det8.unwrap();
    assert!(m8.sinuosity >= 1.18, "sinuosity={:.3}", m8.sinuosity);
    assert!(m8.reversals >= 6, "reversals={}", m8.reversals);
    assert!(m8.turn_density_deg_per_m >= 2.0, "turn_density={:.2}", m8.turn_density_deg_per_m);

    // 2. Synthetic 6-turn concrete switchback (14% slope)
    let syn6 = build_synthetic_switchback_network("syn-6turn", "us-ca-sf", 6, 115.0, 8.5, None);
    let hill14 = SlopedHillTerrain { base_y: 40.0, grade_x: -0.14, grade_z: 0.0 };
    let det6 = detect_switchback_polyline(&syn6.ways[0].points, Some(&hill14), &cfg);
    assert!(det6.is_some(), "synthetic 6-turn 14% switchback must be detected");
    let m6 = det6.unwrap();
    assert!(m6.reversals >= 4, "reversals={}", m6.reversals);

    // 3. Normal gently winding hillside road (~0.5 deg/m like Corbett Ave / Twin Peaks Blvd) -> REJECTED!
    let mut gentle_pts = Vec::new();
    for i in 0..=40 {
        let x = i as f64 * 10.0;
        let z = 18.0 * (x / 110.0 * std::f64::consts::PI).sin();
        gentle_pts.push([x, z]);
    }
    assert!(
        detect_switchback_polyline(&gentle_pts, Some(&hill14), &cfg).is_none(),
        "gently winding hillside road (~0.5 deg/m) must NOT be misclassified as switchback"
    );

    // 4. Straight road -> REJECTED!
    let straight = vec![[0.0, 0.0], [50.0, 0.0], [100.0, 0.0], [150.0, 0.0]];
    assert!(detect_switchback_polyline(&straight, Some(&hill27), &cfg).is_none());

    // 5. Real SF Lombard St (id=402111597) AND Vermont St (id=799023220) from SimSource!
    let paths = eo_data::DataPaths::discover().unwrap();
    let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let sampler = GridElevationSampler(&elev);

    let lomb = sim.roads.iter().find(|r| r.id == "402111597").expect("Lombard St 402111597 in SimSource");
    let det_lomb = detect_switchback_polyline(&lomb.points, Some(&sampler), &cfg);
    assert!(det_lomb.is_some(), "real SF Lombard St (402111597) must be detected purely geometrically");
    let ml = det_lomb.unwrap();
    assert!(ml.reversals >= 6 && ml.sinuosity >= 1.18 && ml.turn_density_deg_per_m >= 2.0, "Lombard metrics: {ml:?}");

    let verm = sim.roads.iter().find(|r| r.id == "799023220").expect("Vermont St 799023220 in SimSource");
    let det_verm = detect_switchback_polyline(&verm.points, Some(&sampler), &cfg);
    assert!(det_verm.is_some(), "real SF Vermont St (799023220) must be detected purely geometrically");
    let mv = det_verm.unwrap();
    assert!(mv.reversals >= 4 && mv.sinuosity >= 1.18 && mv.turn_density_deg_per_m >= 2.0, "Vermont metrics: {mv:?}");
}

#[test]
fn concentric_shell_curved_retaining_walls_and_station_coherent_elevation_pass_zero_error() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let hill27 = SlopedHillTerrain { base_y: 65.0, grade_x: -0.27, grade_z: 0.0 };
    let net = build_synthetic_switchback_network("syn-lombard", "us-ca-sf", 8, 145.0, 8.0, Some("bricks"));

    // Kill switch OFF (default): must emit 0 switchback overrides (exact legacy output).
    let world_off = StreetscapeWorld::build_with_build_options(
        &net,
        &rb,
        &hill27,
        StreetscapeBuildOptions {
            surveyed_frontages: false,
            paving_overlay: None,
            real_paving: true,
            switchback_streets: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(world_off.switchbacks.corridors.is_empty(), "switchback_streets=false must keep switchbacks empty");

    // Kill switch ON:
    let world = StreetscapeWorld::build_with_build_options(
        &net,
        &rb,
        &hill27,
        StreetscapeBuildOptions {
            surveyed_frontages: false,
            paving_overlay: None,
            real_paving: true,
            switchback_streets: true,
            ..Default::default()
        },
    )
    .unwrap();
    let rep = validate_world(&world);
    assert!(rep.is_zero_error(), "8-turn 27% switchback failed validation: {rep:?} ({:?})", rep.defects);
    assert_eq!(world.switchbacks.corridors.len(), 1, "expected 1 detected switchback corridor");

    let sb = &world.switchbacks.corridors[0];
    assert_switchback_invariants(&world, sb, &hill27);

    // Station-coherent elevation: monotonically non-increasing down the 27% hill (no cross-leg snapping spikes!).
    assert!(sb.profile_y.len() == sb.smoothed_centerline.len());
    for w in sb.profile_y.windows(2) {
        assert!(
            w[1] <= w[0] + 0.15,
            "station elevation jumped uphill unexpectedly ({:.3} -> {:.3}), indicating cross-leg snap",
            w[0],
            w[1]
        );
    }

    // Curved retaining walls close 100% of vertical drops with < 2 mm weld to CurbTop!
    assert!(!sb.retaining_walls.is_empty(), "27% sloped switchback must emit curved retaining walls");
    let mut rw_tris = 0usize;
    for tile in world.meshes.tiles.values() {
        rw_tris += tile
            .surface_kinds
            .iter()
            .filter(|&&sk| sk == SurfaceKind::RetainingWall)
            .count();
    }
    assert!(rw_tris >= 40, "expected >= 40 curved retaining wall triangles, got {rw_tris}");

    for rw in &sb.retaining_walls {
        assert_eq!(rw.points_top.len(), rw.points_bot.len());
        assert!(rw.points_top.len() >= 2);
        for (&top, &bot) in rw.points_top.iter().zip(rw.points_bot.iter()) {
            assert!(top[1] > bot[1] + 0.05, "retaining wall top {:.3} must exceed bot {:.3}", top[1], bot[1]);
            let weld_d = min_vertex_dist_to_surface(&world, SurfaceKind::CurbTop, top);
            assert!(
                weld_d < 0.002,
                "retaining wall top vertex {top:?} not welded within 2 mm of CurbTop (dist={weld_d:.4} m)"
            );
            let g = hill27.sample_ground(bot[0], bot[2]);
            assert!(
                bot[1] <= g + 0.50,
                "retaining wall bottom {:.3} floats above ground {:.3}",
                bot[1],
                g
            );
        }
    }

    // Real-paving preservation: explicit OSM `surface=bricks` stays BrickRunningBond on the Z-roadway!
    let mid_p = sb.smoothed_centerline[sb.smoothed_centerline.len() / 2];
    let mut found_brick = false;
    for tile in world.meshes.tiles.values() {
        for (vi, p) in tile.positions.iter().enumerate() {
            if tile.semantics[vi].surface_kind == SurfaceKind::Asphalt as u8
                && dist([p[0] as f64, p[2] as f64], mid_p) < 3.0
            {
                if let Some((mat, _)) = unpack_material_id(tile.semantics[vi].material_id) {
                    if matches!(mat, PavingMaterial::BrickRunningBond | PavingMaterial::BrickHerringbone) {
                        found_brick = true;
                    }
                }
            }
        }
    }
    assert!(found_brick, "switchback roadway must preserve --real-paving brick material");
}

#[test]
fn teardrop_terraces_and_switchbacks_pass_zero_error_across_all_four_worldwide_rulebooks() {
    let hill14 = SlopedHillTerrain { base_y: 45.0, grade_x: -0.14, grade_z: 0.0 };
    for rb_id in ["us-ca-sf", "jp-tokyo", "nl-amsterdam", "un-vienna-baseline"] {
        let rb = Rulebook::bundled(rb_id).unwrap();
        let net = build_synthetic_switchback_network(&format!("worldwide-{rb_id}"), rb_id, 6, 115.0, 8.5, None);
        let world = StreetscapeWorld::build_with_build_options(
            &net,
            &rb,
            &hill14,
            StreetscapeBuildOptions {
                surveyed_frontages: false,
                paving_overlay: None,
                real_paving: true,
                switchback_streets: true,
                ..Default::default()
            },
        )
        .unwrap();
        let rep = validate_world(&world);
        assert!(
            rep.is_zero_error(),
            "worldwide switchback failed under {rb_id}: {rep:?} ({:?})",
            rep.defects
        );
        assert_eq!(world.switchbacks.corridors.len(), 1, "{rb_id}: expected 1 switchback");
        let sb = &world.switchbacks.corridors[0];
        assert_switchback_invariants(&world, sb, &hill14);
        assert!(!sb.retaining_walls.is_empty(), "{rb_id}: 14% switchback must emit curved retaining walls");
        assert!(sb.terraces.len() >= 4, "{rb_id}: expected >= 4 teardrop terraces, got {}", sb.terraces.len());
    }
}

#[test]
fn real_sf_lombard_and_vermont_switchbacks_and_segmented_chains_pass_zero_error() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let sampler = GridElevationSampler(&elev);
    let rb = Rulebook::bundled("us-ca-sf").unwrap();

    // Real SF Lombard St (centered mid-block at x=52, z=-2666, radius 115 m)
    let lomb_src = SourceNetwork::from_sf_sim_source(
        "sf-lombard-switchback",
        &sim,
        None,
        Some(([52.0, -2666.0], 115.0)),
    );
    let w_lomb = StreetscapeWorld::build_with_build_options(
        &lomb_src,
        &rb,
        &sampler,
        StreetscapeBuildOptions {
            surveyed_frontages: false,
            paving_overlay: None,
            real_paving: true,
            switchback_streets: true,
            ..Default::default()
        },
    )
    .unwrap();
    let rep_lomb = validate_world(&w_lomb);
    assert!(
        rep_lomb.is_zero_error(),
        "real SF Lombard St failed validation: {rep_lomb:?} ({:?})",
        rep_lomb.defects
    );
    assert!(
        !w_lomb.switchbacks.corridors.is_empty(),
        "real SF Lombard St must be detected and built as a switchback corridor"
    );
    for sb in &w_lomb.switchbacks.corridors {
        assert_switchback_invariants(&w_lomb, sb, &sampler);
    }

    // Real SF Vermont St (centered mid-block at x=1360, z=2155, radius 115 m)
    let verm_src = SourceNetwork::from_sf_sim_source(
        "sf-vermont-switchback",
        &sim,
        None,
        Some(([1360.0, 2155.0], 115.0)),
    );
    let w_verm = StreetscapeWorld::build_with_build_options(
        &verm_src,
        &rb,
        &sampler,
        StreetscapeBuildOptions {
            surveyed_frontages: false,
            paving_overlay: None,
            real_paving: true,
            switchback_streets: true,
            ..Default::default()
        },
    )
    .unwrap();
    let rep_verm = validate_world(&w_verm);
    assert!(
        rep_verm.is_zero_error(),
        "real SF Vermont St failed validation: {rep_verm:?} ({:?})",
        rep_verm.defects
    );
    assert!(
        !w_verm.switchbacks.corridors.is_empty(),
        "real SF Vermont St must be detected and built as a switchback corridor"
    );
    for sb in &w_verm.switchbacks.corridors {
        assert_switchback_invariants(&w_verm, sb, &sampler);
    }

    // Segmented 2-point chain (matching `street-city.json.gz` per-leg splitting) must ALSO
    // stitch and detect purely topologically with zero street names!
    let mut seg_net = make_network("segmented-chain", "us-ca-sf");
    let raw_pts = [
        [0.0, 0.0],
        [10.0, 0.0],
        [22.0, -8.5],
        [38.0, 8.5],
        [52.0, -8.5],
        [68.0, 8.5],
        [82.0, -8.5],
        [98.0, 8.5],
        [110.0, 0.0],
        [120.0, 0.0],
    ];
    for (k, w) in raw_pts.windows(2).enumerate() {
        let mut sw = SourceWay::simple(&format!("seg-{k}"), "", "residential", vec![w[0], w[1]]);
        sw.oneway = SourceOneway::Forward;
        sw.lanes = Some(1);
        seg_net.ways.push(sw);
    }
    let hill18 = SlopedHillTerrain { base_y: 50.0, grade_x: -0.18, grade_z: 0.0 };
    let w_seg = StreetscapeWorld::build_with_build_options(
        &seg_net,
        &rb,
        &hill18,
        StreetscapeBuildOptions {
            surveyed_frontages: false,
            paving_overlay: None,
            real_paving: true,
            switchback_streets: true,
            ..Default::default()
        },
    )
    .unwrap();
    let rep_seg = validate_world(&w_seg);
    assert!(rep_seg.is_zero_error(), "segmented switchback chain failed: {rep_seg:?}");
    assert_eq!(
        w_seg.switchbacks.corridors.len(),
        1,
        "unnamed segmented 2-point switchback chain must stitch and detect cleanly"
    );
    assert_switchback_invariants(&w_seg, &w_seg.switchbacks.corridors[0], &hill18);
}

fn assert_stairway_rulebook_invariants(
    world: &StreetscapeWorld,
    rb: &Rulebook,
    label: &str,
) {
    let st = rb.stair_standards().unwrap();
    assert!(
        !world.switchbacks.stairways.is_empty(),
        "{label}: expected at least 1 emitted StairwayRun"
    );
    let mut handrail_tris = 0usize;
    for tile in world.meshes.tiles.values() {
        handrail_tris += tile
            .surface_kinds
            .iter()
            .filter(|&&sk| sk == SurfaceKind::Handrail)
            .count();
    }
    assert!(
        handrail_tris >= 48,
        "{label}: expected >= 48 tubular SurfaceKind::Handrail triangles, got {handrail_tris}"
    );

    for run in &world.switchbacks.stairways {
        assert!(!run.flights.is_empty(), "{label}: stairway {} has 0 flights", run.id);
        assert_eq!(
            run.landings.len(),
            run.flights.len() + 1,
            "{label}: stairway {} must have flights + 1 landings",
            run.id
        );
        assert!(run.step_count >= 3, "{label}: stairway {} step_count={}", run.id, run.step_count);
        assert!(run.footprint_polygon.len() >= 4 && signed_area(&run.footprint_polygon) > 0.0);
        assert!(run.clear_polygon.len() >= 4 && signed_area(&run.clear_polygon) > 0.0);

        for (fi, f) in run.flights.iter().enumerate() {
            let rise = f.y_end - f.y_start;
            assert!(
                rise <= st.flight_rise_max_m + 1e-3,
                "{label}: flight {fi} rise {rise:.3}m exceeds Rulebook max {:.3}m",
                st.flight_rise_max_m
            );
            assert!(
                f.riser_h >= st.riser_min_m - 1e-3 && f.riser_h <= st.riser_max_m + 1e-3,
                "{label}: flight {fi} riser {:.4}m outside Rulebook [{:.4}, {:.4}]",
                f.riser_h,
                st.riser_min_m,
                st.riser_max_m
            );
            if f.steps.len() > 1 {
                assert!(
                    f.tread_d >= st.tread_min_m - 2e-3,
                    "{label}: flight {fi} tread {:.4}m < Rulebook min {:.4}m",
                    f.tread_d,
                    st.tread_min_m
                );
            }
            for step in &f.steps {
                if step.tread_d > 1e-3 {
                    let s_mid = 0.5 * (step.s_riser + step.s_tread_end);
                    let (p_mid, _, _, _) = run.sample_frame(s_mid);
                    let ys = sample_surface_ys(world, SurfaceKind::Sidewalk, p_mid);
                    assert!(
                        !ys.is_empty(),
                        "{label}: missing walkable tread triangle at s={s_mid:.2}"
                    );
                    for y in ys {
                        assert!(
                            (y - step.y_top).abs() <= 0.015,
                            "{label}: overlapping/misaligned Sidewalk surface y={y:.3} vs step tread {:.3} at s={s_mid:.2}",
                            step.y_top
                        );
                    }
                }
            }
        }
        for l in &run.landings {
            if l.role == 1 {
                let depth = l.s_end - l.s_start;
                assert!(
                    depth >= st.landing_depth_m - 2e-3,
                    "{label}: intermediate landing depth {depth:.3}m < Rulebook min {:.3}m",
                    st.landing_depth_m
                );
            }
        }

        // Continuous tubular steel handrails on both cheek-walls with zero floating posts!
        assert_eq!(run.handrails.len(), 2, "{label}: expected left & right handrails");
        for hr in &run.handrails {
            assert!(hr.top_rail_pts.len() >= 2 && hr.mid_rail_pts.len() == hr.top_rail_pts.len());
            assert!(hr.posts.len() >= 2, "{label}: handrail needs >= 2 stanchion posts");
            assert!(
                hr.height_above_nosing_m >= st.handrail_height_min_m - 1e-4
                    && hr.height_above_nosing_m <= st.handrail_height_max_m + 1e-4,
                "{label}: handrail height {:.3}m outside Rulebook [{:.3}, {:.3}]",
                hr.height_above_nosing_m,
                st.handrail_height_min_m,
                st.handrail_height_max_m
            );
            let diam = hr.top_radius_m * 2.0;
            assert!(
                diam >= st.handrail_diameter_min_m - 1e-4
                    && diam <= st.handrail_diameter_max_m + 1e-4,
                "{label}: handrail diameter {:.4}m outside Rulebook [{:.4}, {:.4}]",
                diam,
                st.handrail_diameter_min_m,
                st.handrail_diameter_max_m
            );
            assert!(
                hr.bottom_extension_m >= st.handrail_extension_min_m - 0.02,
                "{label}: handrail bottom ext {:.3}m < Rulebook min {:.3}m",
                hr.bottom_extension_m,
                st.handrail_extension_min_m
            );
            assert!(
                hr.top_extension_m >= st.handrail_extension_min_m - 0.02,
                "{label}: handrail top ext {:.3}m < Rulebook min {:.3}m",
                hr.top_extension_m,
                st.handrail_extension_min_m
            );
            for &(base, coping_y, top) in &hr.posts {
                assert!(
                    base[1] <= coping_y - 0.02,
                    "{label}: floating stanchion post base {:.3} above coping {:.3}",
                    base[1],
                    coping_y
                );
                assert!(
                    top[1] > coping_y + 0.45,
                    "{label}: stanchion post top {:.3} too short above coping {:.3}",
                    top[1],
                    coping_y
                );
            }
        }

        // Smooth monotonic walkable centerline profile (zero > 0.22 m jumps, zero NaNs).
        assert!(run.centerline_3d.len() >= 4);
        for w in run.centerline_3d.windows(2) {
            assert!(w[0][1].is_finite() && w[1][1].is_finite());
            let dy = w[1][1] - w[0][1];
            assert!(
                dy >= -0.005 && dy <= 0.25,
                "{label}: non-monotonic or cliff centerline step dy={dy:.3}m"
            );
        }
    }
}

#[test]
fn an_uphill_edge_clears_the_treads_without_moving_the_landing_heights() {
    struct Crest {
        ground: SlopedHillTerrain,
        x: f64,
        y: f64,
    }
    impl ElevationSampler for Crest {
        fn sample_ground(&self, x: f64, z: f64) -> f64 {
            self.ground.sample_ground(x, z)
        }
        fn paving_floor(&self, x: f64, z: f64) -> Option<f64> {
            ((x - self.x).abs() < 0.1 && z > 0.1).then_some(self.y)
        }
    }
    let rb = Rulebook::bundled("un-vienna-baseline").unwrap();
    let mut net = make_network("rising-edge", "un-vienna-baseline");
    net.ways.push(SourceWay::simple("steps", "Steps", "steps", vec![[0.0, 0.0], [48.0, 0.0]]));
    let solve = |terrain: &dyn ElevationSampler| {
        StreetscapeWorld::build_with_build_options(&net, &rb, terrain, StreetscapeBuildOptions {
            switchback_streets: true,
            ..Default::default()
        }).unwrap()
    };
    let hill = SlopedHillTerrain { base_y: 10.0, grade_x: 0.20, grade_z: 0.0 };
    let plain = solve(&hill);
    let stairs = &plain.switchbacks.stairways[0];
    let flight = &stairs.flights[0];
    let step = &flight.steps[flight.steps.len() / 2];
    let station = (step.s_riser + step.s_tread_end) * 0.5;
    let (p, _, _, _) = stairs.sample_frame(station);
    let crest = Crest { ground: hill, x: p[0], y: step.y_top + 0.5 * step.riser_h };
    assert!(stairs.walk_y_at(station) < crest.y);
    let fitted = solve(&crest);
    let run = &fitted.switchbacks.stairways[0];
    assert!(run.walk_y_at(station) >= crest.y);
    assert_eq!(run.step_count, stairs.step_count);
    assert_eq!(run.total_length_m, stairs.total_length_m);
    assert_eq!(run.landings.len(), stairs.landings.len());
    for (a, b) in run.landings.iter().zip(&stairs.landings) {
        assert_eq!(a.elevation_y, b.elevation_y);
        assert!(a.s_end - a.s_start >= b.s_end - b.s_start);
    }
    assert_stairway_rulebook_invariants(&fitted, &rb, "rising edge");
}

#[test]
fn stepped_stairways_flights_landings_and_handrails_comply_across_all_four_worldwide_rulebooks() {
    let hill22 = SlopedHillTerrain { base_y: 55.0, grade_x: -0.22, grade_z: 0.0 };
    let hill30 = SlopedHillTerrain { base_y: 35.0, grade_x: -0.30, grade_z: 0.0 };

    for rb_id in ["us-ca-sf", "jp-tokyo", "nl-amsterdam", "un-vienna-baseline"] {
        let rb = Rulebook::bundled(rb_id).unwrap();

        // 1. Steep Z-style switchback outer flank stairways across all 4 worldwide rulebooks.
        let sb_net = build_synthetic_switchback_network(
            &format!("stairs-sb-{rb_id}"),
            rb_id,
            6,
            115.0,
            8.0,
            None,
        );
        let w_sb = StreetscapeWorld::build_with_build_options(
            &sb_net,
            &rb,
            &hill22,
            StreetscapeBuildOptions {
                surveyed_frontages: false,
                paving_overlay: None,
                real_paving: true,
                switchback_streets: true,
                ..Default::default()
            },
        )
        .unwrap();
        let rep_sb = validate_world(&w_sb);
        assert!(
            rep_sb.is_zero_error(),
            "switchback stairs {rb_id} failed validation: {:?}",
            rep_sb.defects
        );
        assert_eq!(
            w_sb.switchbacks.stairways.len(),
            2,
            "{rb_id}: open synthetic switchback should emit both left & right flank stairways"
        );
        assert_stairway_rulebook_invariants(&w_sb, &rb, &format!("switchback-{rb_id}"));

        // 2. Standalone `highway=steps` corridor across all 4 worldwide rulebooks.
        let mut st_net = make_network(&format!("standalone-steps-{rb_id}"), rb_id);
        let steps_way = SourceWay::simple(
            "steps-1",
            "Hillside Steps",
            "steps",
            vec![[0.0, 0.0], [32.0, 0.0]],
        );
        assert!(steps_way.stairway, "SourceWay::simple must flag highway=steps");
        let top_rd = SourceWay::simple("top-rd", "Upper St", "residential", vec![[0.0, -30.0], [0.0, 30.0]]);
        let bot_rd = SourceWay::simple("bot-rd", "Lower St", "residential", vec![[32.0, -30.0], [32.0, 30.0]]);
        st_net.ways.extend([steps_way, top_rd, bot_rd]);

        // Kill switch OFF: 0 stepped stairways emitted.
        let w_off = StreetscapeWorld::build_with_build_options(
            &st_net,
            &rb,
            &hill30,
            StreetscapeBuildOptions {
                surveyed_frontages: false,
                paving_overlay: None,
                real_paving: true,
                switchback_streets: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(w_off.switchbacks.stairways.is_empty());

        // Kill switch ON: full 3D stepped stairway + handrails emitted cleanly!
        let w_steps = StreetscapeWorld::build_with_build_options(
            &st_net,
            &rb,
            &hill30,
            StreetscapeBuildOptions {
                surveyed_frontages: false,
                paving_overlay: None,
                real_paving: true,
                switchback_streets: true,
                ..Default::default()
            },
        )
        .unwrap();
        let rep_st = validate_world(&w_steps);
        assert!(
            rep_st.is_zero_error(),
            "standalone steps {rb_id} failed validation: {:?}",
            rep_st.defects
        );
        assert_eq!(
            w_steps.switchbacks.stairways.len(),
            1,
            "{rb_id}: expected 1 standalone highway=steps stairway"
        );
        assert_stairway_rulebook_invariants(&w_steps, &rb, &format!("steps-{rb_id}"));
    }
}

#[test]
fn single_sided_building_context_suppresses_bare_cliff_stairs_and_gentle_grade_skips_stairs() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let hill22 = SlopedHillTerrain { base_y: 55.0, grade_x: -0.22, grade_z: 0.0 };
    let mut net = build_synthetic_switchback_network("one-sided-bldg", "us-ca-sf", 6, 115.0, 8.0, None);
    // Place residential buildings ONLY along `side = -1` (z < 0); leave `side = +1` (z > 0) as bare park cliff.
    for x0 in [15.0, 35.0, 55.0, 75.0, 95.0] {
        net.buildings.push(vec![
            [x0, -24.0],
            [x0 + 14.0, -24.0],
            [x0 + 14.0, -14.5],
            [x0, -14.5],
        ]);
    }
    let w = StreetscapeWorld::build_with_build_options(
        &net,
        &rb,
        &hill22,
        StreetscapeBuildOptions {
            surveyed_frontages: false,
            paving_overlay: None,
            real_paving: true,
            switchback_streets: true,
            ..Default::default()
        },
    )
    .unwrap();
    let rep = validate_world(&w);
    assert!(rep.is_zero_error(), "one-sided building switchback failed: {:?}", rep.defects);
    assert_eq!(
        w.switchbacks.stairways.len(),
        1,
        "only the built flank side must emit a stairway, not the bare cliff side"
    );
    assert_eq!(
        w.switchbacks.stairways[0].flank_side,
        -1,
        "stairway must sit on the built side (-1)"
    );

    // Gentle 4% grade (< 8.33% ramp-to-stair threshold) must emit 0 stairways!
    let flat_hill = SlopedHillTerrain { base_y: 20.0, grade_x: -0.04, grade_z: 0.0 };
    let w_gentle = StreetscapeWorld::build_with_build_options(
        &net,
        &rb,
        &flat_hill,
        StreetscapeBuildOptions {
            surveyed_frontages: false,
            paving_overlay: None,
            real_paving: true,
            switchback_streets: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        w_gentle.switchbacks.stairways.is_empty(),
        "4% gentle switchback (< 8.33% threshold) must not convert flanks into stairs"
    );
}

#[test]
fn terraced_hedge_runs_and_planting_zones_comply_across_all_four_worldwide_rulebooks() {
    use eo_streetscape::access::RoadsideZoneKind;
    use eo_streetscape::geom2d::{distance_to_ring_boundary, point_in_polygon, polygon_area};
    use eo_streetscape::switchback::SwitchbackGardenStyle;

    let hill22 = SlopedHillTerrain { base_y: 55.0, grade_x: -0.22, grade_z: 0.0 };

    for rb_id in ["us-ca-sf", "jp-tokyo", "nl-amsterdam", "un-vienna-baseline"] {
        let rb = Rulebook::bundled(rb_id).unwrap();

        // 1. Dual-flank urban switchback -> `FormalOrnamental` with continuous border hedges + beds.
        let net_formal = build_synthetic_switchback_network(
            &format!("plant-formal-{rb_id}"),
            rb_id,
            6,
            115.0,
            8.0,
            Some("brick"),
        );
        let w_formal = StreetscapeWorld::build_with_build_options(
            &net_formal,
            &rb,
            &hill22,
            StreetscapeBuildOptions {
                surveyed_frontages: false,
                paving_overlay: None,
                real_paving: true,
                switchback_streets: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(validate_world(&w_formal).is_zero_error());
        assert_eq!(w_formal.switchbacks.corridors.len(), 1);
        let sb_f = &w_formal.switchbacks.corridors[0];
        assert_eq!(
            sb_f.garden_style,
            SwitchbackGardenStyle::FormalOrnamental,
            "{rb_id}: dual-flank masonry switchback must select FormalOrnamental"
        );
        assert!(
            !sb_f.hedge_runs.is_empty(),
            "{rb_id}: formal switchback must emit inset border hedge runs"
        );
        let total_beds_f: usize = sb_f.terraces.iter().map(|t| t.planting_polygons.len()).sum();
        assert!(
            total_beds_f >= 3,
            "{rb_id}: formal switchback must emit interior shrub planting zones, got {total_beds_f}"
        );
        let s6_hedges = w_formal
            .access
            .roadside_zones
            .iter()
            .filter(|z| z.kind == RoadsideZoneKind::Hedge)
            .count();
        let s6_beds = w_formal
            .access
            .roadside_zones
            .iter()
            .filter(|z| z.kind == RoadsideZoneKind::PlantingStrip)
            .count();
        assert!(s6_hedges >= 1 && s6_beds >= 3, "{rb_id}: expected S6 Hedge ({s6_hedges}) and PlantingStrip ({s6_beds}) zones");

        let stair_fps = w_formal.switchbacks.all_stairway_footprints();
        for hr in &sb_f.hedge_runs {
            let ter = sb_f
                .terraces
                .iter()
                .find(|t| t.id == hr.terrace_id)
                .expect("hedge run terrace must exist");
            assert!(hr.points_3d.len() >= 2, "{rb_id}: hedge run needs >= 2 pts");
            for &p3 in &hr.points_3d {
                let p2 = [p3[0], p3[2]];
                assert!(
                    point_in_polygon(p2, &ter.polygon),
                    "{rb_id}: hedge point {p2:?} must lie strictly inside terrace"
                );
                assert!(
                    !point_in_polygon(p2, &sb_f.outer_rim_polygon)
                        && distance_to_ring_boundary(p2, &sb_f.outer_rim_polygon) >= 0.22,
                    "{rb_id}: hedge point {p2:?} intrudes/overhangs roadway outer_rim"
                );
                for sf in &stair_fps {
                    assert!(
                        !point_in_polygon(p2, sf) && distance_to_ring_boundary(p2, sf) >= 0.22,
                        "{rb_id}: hedge point {p2:?} intrudes/overhangs stairway footprint"
                    );
                }
            }
        }
        for ter in &sb_f.terraces {
            for poly in &ter.planting_polygons {
                assert!(polygon_area(poly) >= 0.20);
                for &v in poly {
                    assert!(
                        !point_in_polygon(v, &sb_f.outer_rim_polygon),
                        "{rb_id}: planting polygon vertex {v:?} inside roadway"
                    );
                    for sf in &stair_fps {
                        assert!(
                            !point_in_polygon(v, sf),
                            "{rb_id}: planting polygon vertex {v:?} inside stairway"
                        );
                    }
                }
            }
        }

        // 2. Single-flank open-hillside concrete switchback -> `HillsideNatural`!
        let mut net_hill = build_synthetic_switchback_network(
            &format!("plant-hill-{rb_id}"),
            rb_id,
            6,
            115.0,
            8.0,
            Some("concrete"),
        );
        for x0 in [15.0, 35.0, 55.0, 75.0, 95.0] {
            net_hill.buildings.push(vec![
                [x0, -24.0],
                [x0 + 14.0, -24.0],
                [x0 + 14.0, -14.5],
                [x0, -14.5],
            ]);
        }
        let w_hill = StreetscapeWorld::build_with_build_options(
            &net_hill,
            &rb,
            &hill22,
            StreetscapeBuildOptions {
                surveyed_frontages: false,
                paving_overlay: None,
                real_paving: true,
                switchback_streets: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(validate_world(&w_hill).is_zero_error());
        let sb_h = &w_hill.switchbacks.corridors[0];
        assert_eq!(
            sb_h.garden_style,
            SwitchbackGardenStyle::HillsideNatural,
            "{rb_id}: single-flank open-hillside concrete switchback must select HillsideNatural"
        );
        assert!(
            !sb_h.hedge_runs.is_empty(),
            "{rb_id}: hillside switchback must emit border shrub runs along curved walls"
        );
    }
}
