//! Citywide inland water bodies (`eo_landmarks::inland_water`): all 72 mapped SF
//! lakes, lagoons, ponds, reservoirs and basins load cleanly, emit valid littoral
//! water meshes with island cutouts and finite DEM elevations, exclude GGP cleanly
//! when `exclude_ggp` is set, and wire cleanly into `LandmarkSet::build_with`.

use eo_data::{CaStandards, DataPaths, ElevationGrid};
use eo_landmarks::inland_water::{
    InlandWater, STRUCTURE_NAME_LITTORAL, WATER_CLEARANCE_M,
};
use eo_landmarks::park::Park;
use eo_landmarks::set::{LandmarkSet, Options};
use eo_landmarks::waterfront::ring_distance;
use std::collections::HashSet;

#[test]
fn all_72_sf_inland_water_bodies_build_valid_littoral_meshes_and_spatial_queries() {
    eo_data::groundscale::pin(1.0);
    let paths = DataPaths::discover().expect("repo data");
    let elevation = ElevationGrid::load(&paths).expect("elevation grid");

    let t0 = std::time::Instant::now();
    let all = InlandWater::load(&paths.repo_root, &elevation, false).expect("load all 72");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(all.len(), 72, "expected all 72 SF inland water polygons");
    let (merced, bank) = all.inland_body_at(-6900.0, 6120.0).expect("Lake Merced camera");
    assert_eq!(merced.id, "osm-water-r16308125");
    assert!(bank > 15.0 && merced.water_area_m2 > 100_000.0);
    let floor = all.ground_under_water(-6900.0, 6120.0, elevation.ground(-6900.0, 6120.0));
    assert!(floor < 3.90 && 3.90 < merced.level);

    let t1 = std::time::Instant::now();
    let structs = all.structures();
    let mesh_ms = t1.elapsed().as_secs_f64() * 1e3;
    assert_eq!(structs.len(), 72);

    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let mut with_holes = 0usize;

    for (body, st) in all.bodies().iter().zip(&structs) {
        assert!(body.level.is_finite(), "{} level not finite", body.id);
        assert_eq!(st.name, STRUCTURE_NAME_LITTORAL);
        assert_eq!(st.material.surface.as_deref(), Some("lake-littoral"));
        assert!(!st.cast && !st.footway && st.kit.is_none());
        assert_eq!(st.mesh.name, body.id);

        let m = &st.mesh;
        let nv = m.positions.len() / 3;
        let nt = m.indices.len() / 3;
        assert!(nv >= 3 && nt >= 1, "{} produced empty mesh ({nv}v, {nt}t)", body.id);
        assert_eq!(m.positions.len(), nv * 3);
        assert_eq!(m.normals.len(), nv * 3);
        assert_eq!(m.colors.len(), nv * 3);
        assert_eq!(m.indices.len(), nt * 3);
        total_verts += nv;
        total_tris += nt;

        for v in 0..nv {
            let x = m.positions[3 * v];
            let y = m.positions[3 * v + 1];
            let z = m.positions[3 * v + 2];
            assert!(x.is_finite() && y.is_finite() && z.is_finite(), "{} non-finite vertex", body.id);
            assert!((y as f64 - body.level).abs() < 1e-3, "{} vertex y={y} != level={}", body.id, body.level);
            assert_eq!(&m.normals[3 * v..3 * v + 3], &[0.0, 1.0, 0.0]);
            let bf = m.colors[3 * v];
            assert!((0.0..=1.0).contains(&bf), "{} bank_fraction out of range: {bf}", body.id);
            assert_eq!(m.colors[3 * v + 1], 0.0);
            assert_eq!(m.colors[3 * v + 2], 0.0);
        }

        // Every triangle must face strictly upward (+Y) and its centroid must lie inside the water
        // body (never inside an island hole).
        for tri in m.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| {
                let k = i as usize * 3;
                [m.positions[k] as f64, m.positions[k + 2] as f64]
            });
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!(cross < 0.0, "{} triangle has inverted/degenerate winding: {cross}", body.id);
            let gx = (a[0] + b[0] + c[0]) / 3.0;
            let gz = (a[1] + b[1] + c[1]) / 3.0;
            assert!(
                body.contains(gx, gz),
                "{} triangle centroid ({gx:.2}, {gz:.2}) fell outside water or inside an island",
                body.id
            );
        }

        // Verify island cutouts: island centroids must NOT be in water and ground_under_water must
        // leave island terrain untouched.
        if !body.holes().is_empty() {
            with_holes += 1;
            for hole in body.holes() {
                let [hx, hz] = eo_landmarks::geometry::ring_centroid(hole);
                if eo_landmarks::waterfront::point_in_ring(hole, hx, hz) {
                    assert!(
                        !body.contains(hx, hz),
                        "{} island centroid ({hx:.1}, {hz:.1}) erroneously reported as water",
                        body.id
                    );
                    assert!(
                        all.inland_water_at(hx, hz).is_none(),
                        "{} inland_water_at returned Some on island centroid",
                        body.id
                    );
                    let raw = 99.0;
                    assert_eq!(
                        all.ground_under_water(hx, hz, raw),
                        raw,
                        "{} ground_under_water lowered island terrain",
                        body.id
                    );
                }
            }
        }
    }
    assert_eq!(with_holes, 11, "expected 11 SF water bodies with island holes");

    // Verify iconic named SF water bodies (Palace of Fine Arts Lagoon, Lake Merced,
    // Mountain Lake, Blue Heron Lake) have both shore (0.0) and open-water (>0.8) littoral vertices,
    // and fast BVH edge distances match brute-force ring_distance.
    for (id, label) in [
        ("osm-water-r7471537", "Palace of Fine Arts Lagoon"),
        ("osm-water-r16308125", "Lake Merced South"),
        ("osm-water-r16308125-1", "Lake Merced North"),
        ("osm-water-w16650677", "Mountain Lake"),
        ("osm-water-r12908", "Blue Heron Lake"),
    ] {
        let body = all.by_id(id).unwrap_or_else(|| panic!("{label} ({id}) missing"));
        let st = structs.iter().find(|s| s.mesh.name == id).unwrap();
        let has_shore = st.mesh.colors.chunks_exact(3).any(|c| c[0] == 0.0);
        let has_mid = st.mesh.colors.chunks_exact(3).any(|c| c[0] > 0.05 && c[0] < 0.95);
        let has_deep = st.mesh.colors.chunks_exact(3).any(|c| c[0] >= 0.95);
        assert!(
            has_shore && has_mid && has_deep,
            "{label} ({id}) missing littoral gradient bands (shore={has_shore}, mid={has_mid}, deep={has_deep})"
        );
        // Check a deep interior vertex against inland_water_at, ground_under_water, and brute-force ring_distance.
        let deep_idx = st.mesh.colors.chunks_exact(3).position(|c| c[0] >= 0.95).unwrap();
        let px = st.mesh.positions[3 * deep_idx] as f64;
        let pz = st.mesh.positions[3 * deep_idx + 2] as f64;
        let (wy, sdf) = all
            .inland_water_at(px, pz)
            .unwrap_or_else(|| panic!("{label} deep vertex not found by inland_water_at"));
        assert!((wy as f64 - body.level).abs() < 1e-3);
        let brute = std::iter::once(body.polygon())
            .chain(body.holes().iter().map(Vec::as_slice))
            .map(|r| ring_distance(r, px, pz))
            .fold(f64::INFINITY, f64::min);
        assert!(
            (sdf as f64 - brute).abs() < 1e-3,
            "{label} BVH bank_sdf={sdf} disagrees with brute-force={brute}"
        );
        let lowered = all.ground_under_water(px, pz, body.level + 0.5);
        assert!(
            (lowered - (body.level - WATER_CLEARANCE_M)).abs() < 1e-9,
            "{label} ground_under_water did not lower terrain: {lowered}"
        );
    }

    // Dry downtown point (Market & 4th) must return None and leave elevation untouched.
    assert!(all.inland_water_at(1200.0, 200.0).is_none());
    assert_eq!(all.ground_under_water(1200.0, 200.0, 15.0), 15.0);

    println!(
        "citywide inland water: 72 bodies, {total_verts} verts, {total_tris} tris (load {load_ms:.1} ms, mesh {mesh_ms:.1} ms)"
    );
}

#[test]
fn exclude_ggp_partitions_cleanly_with_zero_overlap_against_park() {
    eo_data::groundscale::pin(1.0);
    let paths = DataPaths::discover().expect("repo data");
    let elevation = ElevationGrid::load(&paths).expect("elevation grid");

    let all = InlandWater::load(&paths.repo_root, &elevation, false).unwrap();
    let non_ggp = InlandWater::load(&paths.repo_root, &elevation, true).unwrap();
    let park = Park::load(&paths.repo_root, &elevation, vec![], vec![]).unwrap();

    assert_eq!(all.len(), 72);
    assert_eq!(non_ggp.len(), 43, "72 total - 29 GGP = 43 non-GGP");
    assert!(non_ggp.bodies().iter().all(|b| !b.in_ggp));

    // Zero overlap: no non-GGP water body's interior water point may also lie in Park::lake_level_at,
    // and every GGP lake (e.g. Blue Heron) must be absent from `non_ggp`.
    assert!(non_ggp.by_id("osm-water-r12908").is_none());
    assert!(non_ggp.by_id("osm-water-r7471537").is_some(), "Palace of Fine Arts Lagoon kept");
    assert!(non_ggp.by_id("osm-water-r16308125").is_some(), "Lake Merced kept");
    assert!(non_ggp.by_id("osm-water-w16650677").is_some(), "Mountain Lake kept");

    let non_ggp_ids: HashSet<&str> = non_ggp.bodies().iter().map(|b| b.id.as_str()).collect();
    let ggp_only_count = all
        .bodies()
        .iter()
        .filter(|b| !non_ggp_ids.contains(b.id.as_str()))
        .count();
    assert_eq!(ggp_only_count, 29);

    for body in non_ggp.bodies() {
        let st = body.surface(true);
        for tri in st.mesh.indices.chunks_exact(3).take(8) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| {
                let k = i as usize * 3;
                [st.mesh.positions[k] as f64, st.mesh.positions[k + 2] as f64]
            });
            let gx = (a[0] + b[0] + c[0]) / 3.0;
            let gz = (a[1] + b[1] + c[1]) / 3.0;
            assert!(
                park.lake_level_at(gx, gz).is_none(),
                "non-GGP body {} overlapped GGP Park lake at ({gx:.1}, {gz:.1})",
                body.id
            );
        }
    }
}

#[test]
fn landmark_set_wires_citywide_lakes_with_clean_opt_out_and_ggp_filter() {
    eo_data::groundscale::pin(1.0);
    let paths = DataPaths::discover().expect("repo data");
    let elevation = ElevationGrid::load(&paths).expect("elevation grid");
    let ca = CaStandards::load(&paths).expect("CA standards");
    let height = |x: f64, z: f64| elevation.sample(x, z);

    // Default citywide_lakes = true (all 72 water bodies emitted as structures).
    let on = LandmarkSet::build_with(
        &paths.repo_root,
        &height,
        &ca,
        Options {
            citywide_lakes: true,
            ..Options::off()
        },
    )
    .unwrap();
    let iw_on = on.inland_water.as_ref().expect("inland_water populated");
    assert_eq!(iw_on.len(), 72);
    let water_structs = on
        .structures
        .iter()
        .filter(|s| s.name == STRUCTURE_NAME_LITTORAL)
        .count();
    assert_eq!(water_structs, 72);

    // Opt-out (`--no-citywide-lakes` -> citywide_lakes = false).
    let off = LandmarkSet::build_with(&paths.repo_root, &height, &ca, Options::off()).unwrap();
    assert!(off.inland_water.is_none());
    assert_eq!(
        off.structures
            .iter()
            .filter(|s| s.name == STRUCTURE_NAME_LITTORAL)
            .count(),
        0
    );

    // GGP-excluded mode (for Wave 2 when --golden-gate-park-all is active).
    let non_ggp = LandmarkSet::build_with(
        &paths.repo_root,
        &height,
        &ca,
        Options {
            citywide_lakes: true,
            citywide_lakes_exclude_ggp: true,
            ..Options::off()
        },
    )
    .unwrap();
    assert_eq!(non_ggp.inland_water.as_ref().unwrap().len(), 43);
    assert_eq!(
        non_ggp
            .structures
            .iter()
            .filter(|s| s.name == STRUCTURE_NAME_LITTORAL)
            .count(),
        43
    );
}
