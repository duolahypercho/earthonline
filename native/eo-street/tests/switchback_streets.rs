//! End-to-end integration tests for `--switchback-streets` (`EO_SWITCHBACK_STREETS=1|0`)
//! through `eo-street::StreetWorld` on live San Francisco data (`street-city.json.gz`,
//! real DEM, real building footprints, `--real-paving`, and `--sidewalk-blend`):
//! 1. Detects BOTH Lombard St (`(-1, -21)` & `(0, -21)`) and Vermont St (`(10, 16)` & `(10, 17)`)
//!    purely geometrically from segmented `street-city.json.gz` with ZERO street-name/coord hacks.
//! 2. Rejects normal gently winding SF hills (Corbett Ave / Twin Peaks).
//! 3. Preserves curved retaining walls under `--sidewalk-blend`, stamps `TERRACE_GROUND_MARK`
//!    for 4K CC0 PBR turf on teardrop terraces, preserves Lombard brick + Vermont concrete under
//!    `--real-paving`, and passes `validate_world().is_zero_error()` on all switchback tiles.
//! 4. Toggle OFF (`switchback_streets = false`, the default) preserves exact previous output.

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::streetscape_adapter::TERRACE_GROUND_MARK;
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain};
use eo_streetscape::paving_material::{PavingMaterial, unpack_material_id};
use eo_streetscape::validate::validate_world;
use eo_streetscape::{SurfaceKind, sem_flags};
use std::sync::Arc;
use std::time::Instant;

fn assert_stairs_clear_terrain(world: &StreetWorld, mesh: &eo_street::TileMesh) {
    let mut count = 0;
    for tri in mesh.indices.chunks_exact(3) {
        let sem = &mesh.semantics[tri[0] as usize];
        if sem.flags & (sem_flags::STAIR_TREAD | sem_flags::STAIR_LANDING) == 0 {
            continue;
        }
        let points = [0, 1, 2].map(|i| mesh.positions[tri[i] as usize].map(f64::from));
        let [a, b, c] = points;
        let center = [0, 1, 2].map(|i| (a[i] + b[i] + c[i]) / 3.0);
        for [x, y, z] in [a, b, c, center] {
            assert!((y - a[1]).abs() <= 0.001, "sloping stair surface at {points:?}");
            assert!(y > world.carpet_y(x, z), "terrain pokes through stair at {x}, {y}, {z}");
        }
        count += 1;
    }
    assert!(count > 0, "expected stepped surfaces in the drawn tile");
}

fn count_coplanar_curb_top_overlaps(tris: &[([[f64; 2]; 3], f64)]) -> usize {
    let mut overlaps = 0usize;
    for i in 0..tris.len() {
        let (a, ya) = tris[i];
        let pa = vec![a[0], a[1], a[2]];
        let bba = eo_streetscape::geom2d::bbox(&pa);
        for j in (i + 1)..tris.len() {
            let (b, yb) = tris[j];
            if (ya - yb).abs() > 0.15 {
                continue;
            }
            let pb = vec![b[0], b[1], b[2]];
            let bbb = eo_streetscape::geom2d::bbox(&pb);
            if !eo_streetscape::geom2d::bboxes_overlap(bba, bbb, 0.0) {
                continue;
            }
            if eo_streetscape::geom2d::poly_overlap_area(&pa, &pb) > 0.005 {
                overlaps += 1;
            }
        }
    }
    overlaps
}

#[test]
fn real_sf_lombard_vermont_switchbacks_and_kill_switch_end_to_end() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = Arc::new(ElevationGrid::load(&paths).unwrap());
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    // Verify default opt-in is strictly OFF.
    let base_opts = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    assert!(!base_opts.switchback_streets, "switchback_streets must default to false");
    assert!(
        !base_opts.structures_tag().contains("switchback-streets"),
        "structures_tag must not include switchback tag when off"
    );

    let mut o_off = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o_off.streetscape = true;
    o_off.sidewalk_blend = true;
    o_off.driveway_cuts = true;
    o_off.real_paving = true;
    o_off.switchback_streets = false;

    let mut o_on = o_off.clone();
    o_on.switchback_streets = true;
    assert!(
        o_on.structures_tag().contains("switchback-streets-v1"),
        "structures_tag must bump when switchback_streets is on: {}",
        o_on.structures_tag()
    );

    let lift = o_on.open_ground_lift;
    let w_on = StreetWorld::build(
        o_on,
        StreetCity::load().unwrap(),
        Terrain { grid: elev.clone(), carpet_lift: lift },
        BuildingIndex::new(rings.clone()),
    );

    // The game builds the city network once before asking for individual
    // tiles (eo-app/src/streets.rs). Measure both stages without cooking a tile.
    let prepare = |world: &StreetWorld, label: &str| {
        let start = Instant::now();
        world.prebuild_streetscape_topology(Some(&city));
        let (topology, source) = world.streetscape_topology().expect("city street network");
        let ms = start.elapsed().as_secs_f64() * 1e3;
        println!(
            "City network ({label}) = {ms:.1} ms, {} source ways, {} corridors",
            source.ways.len(),
            topology.network.corridors.len()
        );
        assert!(!source.ways.is_empty());
        assert_eq!(source.rulebook_id, topology.rulebook_id);
        for key in [(-1, -21), (0, -21), (10, 16), (10, 17)] {
            let corridors = &topology.tile_corridors[&key];
            assert!(!corridors.is_empty(), "missing streets at {key:?}");
            assert!(corridors.iter().all(|&i| i < topology.network.corridors.len()));
        }
    };
    prepare(&w_on, "on");
    // Drawing a seam asks for neighbouring meshes. Time every tile on its
    // first request, before a draw can turn the next measurement into a hit.
    let cook = |key| {
        let start = Instant::now();
        let sw = w_on.streetscape_tile(key).unwrap_or_else(|| panic!("missing streetscape tile {key:?}"));
        (key, sw, start.elapsed().as_secs_f64() * 1e3)
    };
    let lombard = [(-1, -21), (0, -21)].map(cook);
    let vermont = [(10, 16), (10, 17)].map(cook);

    // 1. Lombard St: tiles (-1, -21) and (0, -21) straddling x = 0.0!
    for (key, sw, cook_ms) in lombard {
        println!("Lombard tile {:?} streetscape_tile cook = {:.1} ms", key, cook_ms);
        assert!(
            cook_ms < 1000.0,
            "Lombard tile {key:?} cook took {cook_ms:.1} ms (>= 1000 ms budget)"
        );
        let val = validate_world(&sw);
        assert!(
            val.is_zero_error(),
            "Lombard tile {key:?} must pass zero-error validation, got {:?}",
            val.defects
        );
        assert_eq!(
            sw.switchbacks.corridors.len(),
            1,
            "expected exactly 1 detected switchback on Lombard tile {key:?}, got {}",
            sw.switchbacks.corridors.len()
        );
        let sb = &sw.switchbacks.corridors[0];
        println!(
            "Lombard tile {:?}: hairpins={}, terraces={} (area={:.1}m2), walls={} (primary={}), flanks={}, width={:.2}m",
            key,
            sb.hairpins.len(),
            sb.terraces.len(),
            sb.terraces.iter().map(|t| t.area_m2).sum::<f64>(),
            sb.retaining_walls.len(),
            sb.retaining_walls.iter().filter(|w| w.is_primary_wall).count(),
            sb.flanks.len(),
            sb.carriageway_half_w * 2.0,
        );
        assert!(sb.terraces.len() >= 3, "Lombard tile {key:?} needs >= 3 teardrop terraces");
        assert_eq!(
            sb.garden_style,
            eo_streetscape::switchback::SwitchbackGardenStyle::FormalOrnamental,
            "Lombard tile {key:?} dual-flank brick switchback must select FormalOrnamental style"
        );
        assert!(
            !sb.hedge_runs.is_empty(),
            "Lombard tile {key:?} must export inset border hedge runs"
        );
        assert!(
            sb.terraces.iter().any(|t| !t.planting_polygons.is_empty()),
            "Lombard tile {key:?} must export interior shrub planting polygons"
        );
        assert!(
            w_on.has_switchback_candidate_tile(key),
            "Lombard tile {key:?} must pass fast switchback candidate pre-check"
        );
        assert!(
            sb.retaining_walls.iter().any(|w| w.is_primary_wall),
            "Lombard tile {key:?} needs primary curved retaining walls"
        );

        let drawn = w_on.drawn_mesh(key);
        assert_stairs_clear_terrain(&w_on, &drawn);
        let mut brick_tris = 0usize;
        let mut rw_tris = 0usize;
        let mut grass_marked_tris = 0usize;
        let mut curb_top_tris = 0usize;
        let mut sb_ramps = 0usize;
        let mut sb_markings = 0usize;
        let mut sidewalk_in_env = 0usize;
        let mut red_curbs_in_env = 0usize;
        let mut curb_top_in_env: Vec<([[f64; 2]; 3], f64)> = Vec::new();
        let surviving_service_in_sb = sw
            .network
            .corridors
            .iter()
            .filter(|c| {
                c.highway == "service"
                    && c.points.iter().any(|&p| {
                        eo_streetscape::geom2d::point_in_polygon(p, &sb.envelope_polygon)
                            || eo_streetscape::geom2d::distance_to_ring_boundary(p, &sb.envelope_polygon) <= 1.5
                    })
            })
            .count();
        assert_eq!(
            surviving_service_in_sb, 0,
            "Lombard tile {key:?} must strip all short crossing highway=service driveway spurs, found {surviving_service_in_sb}"
        );
        for t in 0..drawn.triangles() {
            let i0 = drawn.indices[3 * t] as usize;
            let p0 = drawn.positions[i0];
            let p1 = drawn.positions[drawn.indices[3 * t + 1] as usize];
            let p2 = drawn.positions[drawn.indices[3 * t + 2] as usize];
            let mid = [
                (p0[0] + p1[0] + p2[0]) as f64 / 3.0,
                (p0[2] + p1[2] + p2[2]) as f64 / 3.0,
            ];
            let in_env = eo_streetscape::geom2d::point_in_polygon(mid, &sb.envelope_polygon);
            if !sb.envelope_polygon.is_empty()
                && !in_env
                && eo_streetscape::geom2d::distance_to_ring_boundary(mid, &sb.envelope_polygon) > 2.0
            {
                continue;
            }
            if drawn.layers[t] == Layer::Ramp && in_env {
                sb_ramps += 1;
            }
            if drawn.layers[t] == Layer::Marking && in_env {
                sb_markings += 1;
            }
            if drawn.layers[t] == Layer::CurbTop {
                curb_top_tris += 1;
                if in_env {
                    let y_avg = (p0[1] + p1[1] + p2[1]) as f64 / 3.0;
                    curb_top_in_env.push((
                        [
                            [p0[0] as f64, p0[2] as f64],
                            [p1[0] as f64, p1[2] as f64],
                            [p2[0] as f64, p2[2] as f64],
                        ],
                        y_avg,
                    ));
                }
            }
            if i0 < drawn.semantics.len() {
                let sem = drawn.semantics[i0];
                if in_env && sem.surface_kind == SurfaceKind::Sidewalk as u8 {
                    sidewalk_in_env += 1;
                }
                if in_env
                    && (sem.surface_kind == SurfaceKind::CurbFace as u8
                        || sem.surface_kind == SurfaceKind::CurbTop as u8)
                    && (sem.flags & (sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE)) != 0
                {
                    red_curbs_in_env += 1;
                }
                if sem.surface_kind == SurfaceKind::Asphalt as u8 {
                    if let Some((PavingMaterial::BrickHerringbone | PavingMaterial::BrickRunningBond, _)) =
                        unpack_material_id(sem.material_id)
                    {
                        brick_tris += 1;
                    }
                } else if sem.surface_kind == SurfaceKind::RetainingWall as u8 {
                    rw_tris += 1;
                } else if sem.surface_kind == SurfaceKind::Grass as u8
                    && (drawn.colors[i0] >> 24) == TERRACE_GROUND_MARK
                {
                    grass_marked_tris += 1;
                }
            }
        }
        let ct_overlaps = count_coplanar_curb_top_overlaps(&curb_top_in_env);
        assert!(brick_tris >= 20, "Lombard tile {key:?} must preserve brick roadway paving, got {brick_tris}");
        assert!(rw_tris >= 20, "Lombard tile {key:?} must preserve curved retaining walls under --sidewalk-blend, got {rw_tris}");
        assert!(grass_marked_tris >= 20, "Lombard tile {key:?} must emit TERRACE_GROUND_MARK turf terraces, got {grass_marked_tris}");
        assert!(curb_top_tris >= 20, "Lombard tile {key:?} must emit concentric CurbTop rim, got {curb_top_tris}");
        assert_eq!(sb_ramps, 0, "Lombard tile {key:?} must have 0 CurbRamps inside switchback envelope");
        assert_eq!(sb_markings, 0, "Lombard tile {key:?} must have 0 double-yellow/crosswalk markings inside switchback envelope");
        assert_eq!(sidewalk_in_env, 0, "Lombard tile {key:?} must have 0 flanking Sidewalk triangles inside switchback envelope");
        assert_eq!(ct_overlaps, 0, "Lombard tile {key:?} must have 0 coplanar overlapping CurbTop triangles inside switchback envelope");
        assert_eq!(red_curbs_in_env, 0, "Lombard tile {key:?} switchback curbs must have 0 RED_CURB/NO_PARK_ZONE paint flags");

        // Step 2: Verify universal stepped outer pedestrian stairways, landings, cheek-walls,
        // continuous steel handrails, strict boolean clipping, and smooth walkable collision!
        let north_runs: Vec<_> = sw
            .switchbacks
            .stairways
            .iter()
            .filter(|s| s.flank_side == -1)
            .collect();
        let south_runs: Vec<_> = sw
            .switchbacks
            .stairways
            .iter()
            .filter(|s| s.flank_side == 1)
            .collect();
        let total_steps: usize = sw.switchbacks.stairways.iter().map(|s| s.step_count).sum();
        println!(
            "Lombard tile {:?} stairways: total={} (north={}, south={}), total_steps={}",
            key,
            sw.switchbacks.stairways.len(),
            north_runs.len(),
            south_runs.len(),
            total_steps
        );
        for s in &sw.switchbacks.stairways {
            println!(
                "  Lombard stair side={}: len={:.1}m rise={:.1}m flights={} steps={} handrails={} posts={}",
                s.flank_side,
                s.total_length_m,
                s.total_rise_m,
                s.flights.len(),
                s.step_count,
                s.handrails.len(),
                s.handrails.iter().map(|h| h.posts.len()).sum::<usize>(),
            );
        }
        assert!(
            !north_runs.is_empty() && !south_runs.is_empty(),
            "Lombard tile {key:?} must emit stepped stairways on BOTH north and south flanks (north={}, south={})",
            north_runs.len(),
            south_runs.len()
        );
        assert!(
            total_steps > 100,
            "Lombard tile {key:?} must emit > 100 stepped risers across the block, got {total_steps}"
        );

        let mut handrail_tris = 0usize;
        let mut ramp_in_stair = 0usize;
        let mut brick_stair_treads = 0usize;
        for t in 0..drawn.triangles() {
            let i0 = drawn.indices[3 * t] as usize;
            let p0 = drawn.positions[i0];
            let p1 = drawn.positions[drawn.indices[3 * t + 1] as usize];
            let p2 = drawn.positions[drawn.indices[3 * t + 2] as usize];
            let mid = [
                (p0[0] + p1[0] + p2[0]) as f64 / 3.0,
                (p0[2] + p1[2] + p2[2]) as f64 / 3.0,
            ];
            if i0 < drawn.semantics.len()
                && drawn.semantics[i0].surface_kind == SurfaceKind::Handrail as u8
            {
                assert_eq!(
                    drawn.layers[t],
                    Layer::CurbFace,
                    "Handrail triangle must map to non-walkable Layer::CurbFace"
                );
                handrail_tris += 1;
            }
            if drawn.layers[t] == Layer::Ramp
                && sw.switchbacks.point_near_any_stairway(mid, 1.5)
            {
                ramp_in_stair += 1;
            }
            if i0 < drawn.semantics.len()
                && drawn.semantics[i0].surface_kind == SurfaceKind::Sidewalk as u8
                && sw.switchbacks.point_in_any_stairway(mid)
            {
                if let Some((
                    PavingMaterial::BrickHerringbone | PavingMaterial::BrickRunningBond,
                    _,
                )) = unpack_material_id(drawn.semantics[i0].material_id)
                {
                    brick_stair_treads += 1;
                }
            }
        }
        assert!(
            handrail_tris >= 200,
            "Lombard tile {key:?} must emit continuous tubular steel handrails (>= 200 tris), got {handrail_tris}"
        );
        assert_eq!(
            ramp_in_stair, 0,
            "Lombard tile {key:?} must have 0 CurbRamps inside or bordering stairway footprints"
        );
        assert!(
            brick_stair_treads >= 40,
            "Lombard tile {key:?} stair treads must use Lombard brick paving, got {brick_stair_treads}"
        );

        // Verify zero floating handrail posts and smooth monotonic walkable collision profile!
        for run in &sw.switchbacks.stairways {
            assert_eq!(run.handrails.len(), 2);
            for hr in &run.handrails {
                assert!(hr.posts.len() >= 2);
                for &(base, coping_y, top) in &hr.posts {
                    assert!(
                        base[1] <= coping_y - 0.02,
                        "Lombard tile {key:?}: floating handrail post base {:.3} > coping {:.3}",
                        base[1],
                        coping_y
                    );
                    assert!(
                        top[1] > coping_y + 0.50,
                        "Lombard tile {key:?}: handrail post top {:.3} too low over coping {:.3}",
                        top[1],
                        coping_y
                    );
                }
            }
            let x0_t = key.0 as f64 * eo_street::STREET_TILE_M;
            let x1_t = x0_t + eo_street::STREET_TILE_M;
            let z0_t = key.1 as f64 * eo_street::STREET_TILE_M;
            let z1_t = z0_t + eo_street::STREET_TILE_M;
            let mut prev_y: Option<f64> = None;
            let mut prev_s: Option<f64> = None;
            let samples = (run.total_length_m / 0.20).ceil().max(4.0) as usize;
            for k in 1..samples {
                let s = run.total_length_m * (k as f64 / samples as f64);
                let (c, _, _, _) = run.sample_frame(s);
                if c[0] <= x0_t + 0.2 || c[0] >= x1_t - 0.2 || c[1] <= z0_t + 0.2 || c[1] >= z1_t - 0.2 {
                    prev_y = None;
                    prev_s = None;
                    continue;
                }
                let expected_y = run.walk_y_at(s);
                let paved = w_on
                    .paved_at(c[0], c[1])
                    .unwrap_or_else(|| panic!("Lombard tile {key:?}: walkable hole on stair centerline at {c:?} (s={s:.2})"));
                assert!(paved.is_finite(), "Lombard stair paved_at NaN at {c:?}");
                assert!(
                    (paved - expected_y).abs() <= 0.12,
                    "Lombard tile {key:?}: paved_at={paved:.3} diverges from tread y={expected_y:.3} at s={s:.2} (handrail/cheek-wall or overlapping sidewalk intrusion!)"
                );
                // Confirm no duplicate overlapping flat sidewalk slab exists inside the stairway clear zone!
                let all_sw_ys: Vec<f64> = w_on
                    .paved_layers(c[0], c[1])
                    .into_iter()
                    .filter(|&(_, l)| l == Layer::Sidewalk)
                    .map(|(h, _)| h)
                    .collect();
                for h in all_sw_ys {
                    assert!(
                        (h - expected_y).abs() <= 0.20,
                        "Lombard tile {key:?}: overlapping flat Sidewalk slab y={h:.3} vs stair tread {expected_y:.3} at {c:?}"
                    );
                }
                if let (Some(py), Some(ps)) = (prev_y, prev_s) {
                    if (s - ps) <= 0.35 {
                        let dy = paved - py;
                        assert!(
                            dy >= -0.04 && dy <= 0.25,
                            "Lombard tile {key:?}: cliff or dip dy={dy:.3}m along stair centerline s={ps:.2}->{s:.2}"
                        );
                    }
                }
                prev_y = Some(paved);
                prev_s = Some(s);
            }
        }
    }

    // 2. Vermont St: tiles (10, 16) and (10, 17) straddling z = 2176.0!
    for (key, sw, cook_ms) in vermont {
        println!("Vermont tile {:?} streetscape_tile cook = {:.1} ms", key, cook_ms);
        assert!(
            cook_ms < 1000.0,
            "Vermont tile {key:?} cook took {cook_ms:.1} ms (>= 1000 ms budget)"
        );
        let val = validate_world(&sw);
        assert!(
            val.is_zero_error(),
            "Vermont tile {key:?} must pass zero-error validation, got {:?}",
            val.defects
        );
        assert_eq!(
            sw.switchbacks.corridors.len(),
            1,
            "expected exactly 1 detected switchback on Vermont tile {key:?}, got {}",
            sw.switchbacks.corridors.len()
        );
        let sb = &sw.switchbacks.corridors[0];
        println!(
            "Vermont tile {:?}: hairpins={}, terraces={} (area={:.1}m2), walls={} (primary={}), flanks={}, width={:.2}m",
            key,
            sb.hairpins.len(),
            sb.terraces.len(),
            sb.terraces.iter().map(|t| t.area_m2).sum::<f64>(),
            sb.retaining_walls.len(),
            sb.retaining_walls.iter().filter(|w| w.is_primary_wall).count(),
            sb.flanks.len(),
            sb.carriageway_half_w * 2.0,
        );
        assert!(sb.terraces.len() >= 3, "Vermont tile {key:?} needs >= 3 teardrop terraces");
        assert_eq!(
            sb.garden_style,
            eo_streetscape::switchback::SwitchbackGardenStyle::HillsideNatural,
            "Vermont tile {key:?} single-flank concrete switchback must select HillsideNatural style"
        );
        assert!(
            !sb.hedge_runs.is_empty(),
            "Vermont tile {key:?} must export inset border hedge runs"
        );
        assert!(
            sb.terraces.iter().any(|t| !t.planting_polygons.is_empty()),
            "Vermont tile {key:?} must export interior shrub planting polygons"
        );
        assert!(
            w_on.has_switchback_candidate_tile(key),
            "Vermont tile {key:?} must pass fast switchback candidate pre-check"
        );
        let drawn = w_on.drawn_mesh(key);
        assert_stairs_clear_terrain(&w_on, &drawn);
        let mut concrete_tris = 0usize;
        let mut rw_tris = 0usize;
        let mut grass_marked_tris = 0usize;
        let mut sidewalk_in_env = 0usize;
        let mut red_curbs_in_env = 0usize;
        let mut curb_top_in_env: Vec<([[f64; 2]; 3], f64)> = Vec::new();
        for t in 0..drawn.triangles() {
            let i0 = drawn.indices[3 * t] as usize;
            let p0 = drawn.positions[i0];
            let p1 = drawn.positions[drawn.indices[3 * t + 1] as usize];
            let p2 = drawn.positions[drawn.indices[3 * t + 2] as usize];
            let mid = [
                (p0[0] + p1[0] + p2[0]) as f64 / 3.0,
                (p0[2] + p1[2] + p2[2]) as f64 / 3.0,
            ];
            let in_env = eo_streetscape::geom2d::point_in_polygon(mid, &sb.envelope_polygon);
            if !in_env
                && eo_streetscape::geom2d::distance_to_ring_boundary(mid, &sb.envelope_polygon) > 2.0
            {
                continue;
            }
            if in_env && drawn.layers[t] == Layer::CurbTop {
                let y_avg = (p0[1] + p1[1] + p2[1]) as f64 / 3.0;
                curb_top_in_env.push((
                    [
                        [p0[0] as f64, p0[2] as f64],
                        [p1[0] as f64, p1[2] as f64],
                        [p2[0] as f64, p2[2] as f64],
                    ],
                    y_avg,
                ));
            }
            if i0 < drawn.semantics.len() {
                let sem = drawn.semantics[i0];
                if in_env && sem.surface_kind == SurfaceKind::Sidewalk as u8 {
                    sidewalk_in_env += 1;
                }
                if in_env
                    && (sem.surface_kind == SurfaceKind::CurbFace as u8
                        || sem.surface_kind == SurfaceKind::CurbTop as u8)
                    && (sem.flags & (sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE)) != 0
                {
                    red_curbs_in_env += 1;
                }
                if sem.surface_kind == SurfaceKind::Asphalt as u8 {
                    if let Some((PavingMaterial::ConcreteBroom, _)) = unpack_material_id(sem.material_id) {
                        concrete_tris += 1;
                    }
                } else if sem.surface_kind == SurfaceKind::RetainingWall as u8 {
                    rw_tris += 1;
                } else if sem.surface_kind == SurfaceKind::Grass as u8
                    && (drawn.colors[i0] >> 24) == TERRACE_GROUND_MARK
                {
                    grass_marked_tris += 1;
                }
            }
        }
        let ct_overlaps = count_coplanar_curb_top_overlaps(&curb_top_in_env);
        assert!(concrete_tris >= 20, "Vermont tile {key:?} must render poured concrete roadway, got {concrete_tris}");
        assert!(rw_tris >= 20, "Vermont tile {key:?} must preserve curved retaining walls, got {rw_tris}");
        assert!(grass_marked_tris >= 20, "Vermont tile {key:?} must emit TERRACE_GROUND_MARK turf terraces, got {grass_marked_tris}");
        assert_eq!(sidewalk_in_env, 0, "Vermont tile {key:?} must have 0 flanking Sidewalk triangles inside switchback envelope");
        assert_eq!(ct_overlaps, 0, "Vermont tile {key:?} must have 0 coplanar overlapping CurbTop triangles inside switchback envelope");
        assert_eq!(red_curbs_in_env, 0, "Vermont tile {key:?} switchback curbs must have 0 RED_CURB/NO_PARK_ZONE paint flags");

        // Step 2: Vermont St East residential flank (`side = -1`) emits concrete stairs + handrails;
        // West McKinley Square park cliff (`side = +1`) emits 0 stairs!
        let v_east: Vec<_> = sw.switchbacks.stairways.iter().filter(|s| s.flank_side == -1).collect();
        let v_west: Vec<_> = sw.switchbacks.stairways.iter().filter(|s| s.flank_side == 1).collect();
        let v_steps: usize = v_east.iter().map(|s| s.step_count).sum();
        println!(
            "Vermont tile {:?} stairways: east={} (steps={}), west={}",
            key,
            v_east.len(),
            v_steps,
            v_west.len()
        );
        assert!(!v_east.is_empty(), "Vermont tile {key:?} east residential flank must emit concrete stairs");
        assert!(v_west.is_empty(), "Vermont tile {key:?} west bare park cliff must NOT emit stairs into open hillside");
        assert!(v_steps >= 50, "Vermont tile {key:?} east stairway must emit >= 50 steps, got {v_steps}");
        let v_handrail_tris = (0..drawn.triangles())
            .filter(|&t| {
                let i0 = drawn.indices[3 * t] as usize;
                i0 < drawn.semantics.len()
                    && drawn.semantics[i0].surface_kind == SurfaceKind::Handrail as u8
            })
            .count();
        assert!(
            v_handrail_tris >= 100,
            "Vermont tile {key:?} must emit tubular steel handrails (>= 100 tris), got {v_handrail_tris}"
        );
        for run in &v_east {
            let x0_t = key.0 as f64 * eo_street::STREET_TILE_M;
            let x1_t = x0_t + eo_street::STREET_TILE_M;
            let z0_t = key.1 as f64 * eo_street::STREET_TILE_M;
            let z1_t = z0_t + eo_street::STREET_TILE_M;
            let mut prev_y: Option<f64> = None;
            let samples = (run.total_length_m / 0.20).ceil().max(4.0) as usize;
            for k in 1..samples {
                let s = run.total_length_m * (k as f64 / samples as f64);
                let (c, _, _, _) = run.sample_frame(s);
                if c[0] <= x0_t + 0.2 || c[0] >= x1_t - 0.2 || c[1] <= z0_t + 0.2 || c[1] >= z1_t - 0.2 {
                    prev_y = None;
                    continue;
                }
                let expected_y = run.walk_y_at(s);
                let paved = w_on
                    .paved_at(c[0], c[1])
                    .unwrap_or_else(|| panic!("Vermont tile {key:?}: walkable hole on stair centerline at {c:?}"));
                assert!(
                    (paved - expected_y).abs() <= 0.12,
                    "Vermont tile {key:?}: paved_at={paved:.3} vs tread y={expected_y:.3} at s={s:.2}"
                );
                if let Some(py) = prev_y {
                    let dy = paved - py;
                    assert!(
                        dy >= -0.04 && dy <= 0.25,
                        "Vermont tile {key:?}: cliff/dip dy={dy:.3}m along stair centerline at s={s:.2}"
                    );
                }
                prev_y = Some(paved);
            }
        }
    }

    // 3. Cross-tile seam weld on Lombard St across x = 0.0 (`(-1, -21)` vs `(0, -21)`):
    let lm = w_on.drawn_mesh((-1, -21));
    let rm = w_on.drawn_mesh((0, -21));
    let seam_pts = |m: &eo_street::TileMesh| -> Vec<[f32; 3]> {
        m.positions
            .iter()
            .enumerate()
            .filter(|&(vi, p)| {
                p[0].abs() < 0.02
                    && p[2] > -2695.0
                    && p[2] < -2655.0
                    && vi < m.semantics.len()
                    && m.semantics[vi].surface_kind == SurfaceKind::Asphalt as u8
            })
            .map(|(_, &p)| p)
            .collect()
    };
    let lp = seam_pts(&lm);
    let rp = seam_pts(&rm);
    assert!(!lp.is_empty() && !rp.is_empty(), "expected Lombard roadway vertices on x=0 tile seam");
    let mut max_seam_dy = 0.0f32;
    for a in &lp {
        let best_dy = rp
            .iter()
            .filter(|b| (a[2] - b[2]).abs() < 0.08)
            .map(|b| (a[1] - b[1]).abs())
            .fold(f32::INFINITY, f32::min);
        if best_dy.is_finite() {
            max_seam_dy = max_seam_dy.max(best_dy);
        }
    }
    println!("Lombard x=0.0 cross-tile roadway max_seam_dy = {:.4} m ({} left / {} right seam verts)", max_seam_dy, lp.len(), rp.len());
    assert!(
        max_seam_dy <= 0.005,
        "Lombard St x=0.0 tile seam step {max_seam_dy:.4} m exceeds 5 mm"
    );

    // Also verify cross-tile seam continuity < 5 mm on Lombard stair treads (`Sidewalk`) across x = 0.0!
    let stair_seam_pts = |m: &eo_street::TileMesh| -> Vec<[f32; 3]> {
        m.positions
            .iter()
            .enumerate()
            .filter(|&(vi, p)| {
                p[0].abs() < 0.02
                    && p[2] > -2685.0
                    && p[2] < -2635.0
                    && vi < m.semantics.len()
                    && m.semantics[vi].surface_kind == SurfaceKind::Sidewalk as u8
            })
            .map(|(_, &p)| p)
            .collect()
    };
    let slp = stair_seam_pts(&lm);
    let srp = stair_seam_pts(&rm);
    assert!(!slp.is_empty() && !srp.is_empty(), "expected Lombard stair/sidewalk vertices on x=0 tile seam");
    let mut max_stair_seam_dy = 0.0f32;
    for a in &slp {
        let best_dy = srp
            .iter()
            .filter(|b| (a[2] - b[2]).abs() < 0.08)
            .map(|b| (a[1] - b[1]).abs())
            .fold(f32::INFINITY, f32::min);
        if best_dy.is_finite() {
            max_stair_seam_dy = max_stair_seam_dy.max(best_dy);
        }
    }
    println!(
        "Lombard x=0.0 cross-tile stair/walk max_seam_dy = {:.4} m ({} left / {} right)",
        max_stair_seam_dy,
        slp.len(),
        srp.len()
    );
    assert!(
        max_stair_seam_dy <= 0.005,
        "Lombard St x=0.0 stair/walk seam step {max_stair_seam_dy:.4} m exceeds 5 mm"
    );

    // And verify Vermont St z = 2176.0 cross-tile continuity < 5 mm!
    let v_top = w_on.drawn_mesh((10, 16));
    let v_bot = w_on.drawn_mesh((10, 17));
    // Where a snapped chord crosses the verge, the soil used to disappear down to
    // the terrain under the street. Test both sides of the tile boundary and the
    // kerb at the lower bend. A second layer or an invisible floor also fails.
    for (mesh, x, z) in [
        // Sightlines under the bank from the uphill stairs and the crossing.
        (&v_top, 1353.1327, 2156.4363),
        (&v_top, 1354.7976, 2156.4539),
        (&v_bot, 1366.9679, 2198.3785),
        (&v_top, 1355.933, 2164.422),
        (&v_top, 1357.796, 2175.040),
        (&v_bot, 1358.133, 2176.613),
        (&v_bot, 1361.469, 2185.329),
        (&v_bot, 1361.966, 2186.666),
        (&v_bot, 1364.808, 2197.730),
        (&v_bot, 1366.304, 2197.137),
        (&v_bot, 1359.898, 2199.162),
    ] {
        let faces: Vec<_> = mesh.layers.iter().enumerate()
            .filter(|(_, layer)| **layer == Layer::Ground)
            .filter_map(|(t, _)| super::sidewalk_ground_blend::tri_height(mesh, t, x, z))
            .collect();
        assert_eq!(faces.len(), 1, "expected one ground surface at ({x}, {z}), got {faces:?}");
        let ground = w_on.ground_at(x, z);
        assert_eq!(ground.class, eo_street::GroundClass::StreetGround, "at ({x}, {z})");
        assert!((faces[0] - ground.y).abs() < 0.001, "contact disagrees with soil at ({x}, {z})");
        assert!(ground.y > w_on.carpet_y(x, z), "exposed buried terrain at ({x}, {z})");
    }
    let v_seam_pts = |m: &eo_street::TileMesh, sk: SurfaceKind| -> Vec<[f32; 3]> {
        m.positions
            .iter()
            .enumerate()
            .filter(|&(vi, p)| {
                (p[2] - 2176.0).abs() < 0.02
                    && p[0] > 1345.0
                    && p[0] < 1390.0
                    && vi < m.semantics.len()
                    && m.semantics[vi].surface_kind == sk as u8
            })
            .map(|(_, &p)| p)
            .collect()
    };
    for (label, sk) in [("roadway", SurfaceKind::Asphalt), ("stair/walk", SurfaceKind::Sidewalk)] {
        let a_pts = v_seam_pts(&v_top, sk);
        let b_pts = v_seam_pts(&v_bot, sk);
        assert!(!a_pts.is_empty() && !b_pts.is_empty(), "expected Vermont {label} verts on z=2176 seam");
        let mut max_dy = 0.0f32;
        for a in &a_pts {
            let best_dy = b_pts
                .iter()
                .filter(|b| (a[0] - b[0]).abs() < 0.08)
                .map(|b| (a[1] - b[1]).abs())
                .fold(f32::INFINITY, f32::min);
            if best_dy.is_finite() {
                max_dy = max_dy.max(best_dy);
            }
        }
        println!("Vermont z=2176.0 cross-tile {label} max_seam_dy = {max_dy:.4} m");
        assert!(max_dy <= 0.005, "Vermont z=2176.0 {label} seam step {max_dy:.4} m > 5 mm");
    }

    // 4. Negative control: Twin Peaks / Corbett Ave winding hillside tile must detect 0 switchbacks.
    let tp_key = eo_street::tile_key(-2350.0, 2250.0);
    if let Some(tp_sw) = w_on.streetscape_tile(tp_key) {
        assert!(
            tp_sw.switchbacks.is_empty(),
            "Twin Peaks winding hillside tile {tp_key:?} must NOT trigger switchback detector"
        );
    }

    // 5. Kill switch OFF (`switchback_streets = false`) preserves exact previous state (0 switchbacks, 0 terrace marks)
    //    and non-switchback dense urban tiles pay near-zero overhead when `switchback_streets = true`.
    let w_off = StreetWorld::build(
        o_off,
        StreetCity::load().unwrap(),
        Terrain { grid: elev, carpet_lift: lift },
        BuildingIndex::new(rings),
    );
    prepare(&w_off, "off");
    let sw_off = w_off.streetscape_tile((0, -21)).unwrap();
    assert!(sw_off.switchbacks.is_empty(), "switchback_streets=false must produce empty switchbacks");
    let drawn_off = w_off.drawn_mesh((0, -21));
    assert!(
        drawn_off.colors.iter().all(|&c| (c >> 24) != TERRACE_GROUND_MARK),
        "switchback_streets=false must emit 0 TERRACE_GROUND_MARK vertices"
    );
    assert!(
        drawn_off
            .semantics
            .iter()
            .all(|s| s.surface_kind != SurfaceKind::Handrail as u8),
        "switchback_streets=false must emit 0 SurfaceKind::Handrail vertices"
    );

    // Measure 8 diverse dense non-switchback SF tiles (Financial District, SoMa, Mission,
    // Marina, Pacific Heights, Sunset, Castro, North Beach) ON vs OFF.
    let normal_tiles = [
        (8, -10),
        (5, -4),
        (2, 12),
        (-12, -20),
        (-6, -15),
        (-28, 8),
        (-10, 11),
        (3, -20),
    ];
    let t_off0 = Instant::now();
    for &k in &normal_tiles {
        let _ = w_off.streetscape_tile(k);
    }
    let off_ms = t_off0.elapsed().as_secs_f64() * 1e3;

    let t_on0 = Instant::now();
    for &k in &normal_tiles {
        if let Some(sw) = w_on.streetscape_tile(k) {
            assert!(
                sw.switchbacks.is_empty(),
                "normal SF tile {k:?} must detect 0 switchbacks"
            );
        }
    }
    let on_ms = t_on0.elapsed().as_secs_f64() * 1e3;
    let delta_per_tile_ms = (on_ms - off_ms) / normal_tiles.len() as f64;
    println!(
        "Non-switchback 8-tile bench: OFF={:.1} ms ({:.1} ms/tile), ON={:.1} ms ({:.1} ms/tile), delta={:+.2} ms/tile",
        off_ms,
        off_ms / normal_tiles.len() as f64,
        on_ms,
        on_ms / normal_tiles.len() as f64,
        delta_per_tile_ms
    );
    assert!(
        on_ms <= off_ms * 1.25 + 40.0,
        "non-switchback tiles must have near-zero switchback overhead (ON={on_ms:.1} ms vs OFF={off_ms:.1} ms)"
    );
}

#[test]
fn localized_real_switchbacks_activates_lombard_hyde_and_leavenworth_only() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = Arc::new(ElevationGrid::load(&paths).unwrap());
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o.streetscape = false;
    o.real_switchbacks = true;
    let lift = o.open_ground_lift;
    let w = StreetWorld::build(
        o,
        StreetCity::load().unwrap(),
        Terrain { grid: elev, carpet_lift: lift },
        BuildingIndex::new(rings),
    );
    for key in [(-1, -21), (0, -21), (1, -21)] {
        let uses = w.uses_streetscape_for_tile(key);
        let mesh = w.tile_mesh(key);
        let has_sem = !mesh.semantics.is_empty();
        println!(
            "tile {key:?}: uses_streetscape={uses}, verts={}, sem={}, tris={}",
            mesh.positions.len(),
            mesh.semantics.len(),
            mesh.indices.len() / 3
        );
        assert!(uses, "Lombard tile {key:?} must activate localized streetscape under --real-switchbacks");
        assert!(has_sem, "Lombard tile {key:?} must emit VertexSemantics under --real-switchbacks");
    }
    let hyde_y = w.paved_at(-13.20, -2650.46);
    let hyde_layer = w.paved_layer_at(-13.20, -2650.46);
    println!("Hyde/Lombard SE (-13.20, -2650.46): paved_at={hyde_y:?}, layer={hyde_layer:?}");
    for normal in [(8, -10), (5, -4), (2, 12), (-12, -20)] {
        assert!(
            !w.uses_streetscape_for_tile(normal),
            "non-switchback tile {normal:?} must stay legacy under --real-switchbacks"
        );
    }

    // NW corner of Lombard & Leavenworth invariants (`(0, -21)` & `(0, -22)` straddling z = -2688):
    // 1. Sidewalk cross-slope stays clamped (no +1.38 m ski-ramp bulge at back of walk).
    // 2. Zero degenerate hairpin needle spikes in `sidewalk_inner_loop`.
    // 3. Continuous uphill `RetainingWall` across z = -2685.5..-2704.0 with upward coping cap
    //    normals (`n.y > 0.8`) and zero `Layer::Verge` cutout gap in z = -2689..-2696.5.
    // 4. Zero unpainted grey `CurbFace` along the red-curb zone z = -2688.0..-2690.5 and zero
    //    `CurbFace` walling off the yellow ADA `Layer::Ramp` mouth.
    let curb_y = w.paved_at(119.5, -2692.5).expect("Leavenworth west kerb paved");
    let back_y = w.paved_at(113.8, -2692.5).expect("Leavenworth west back-of-walk paved");
    assert!(
        (back_y - curb_y).abs() <= 0.65,
        "Leavenworth NW sidewalk must stay level without hillside ski-ramp bulge: curb={curb_y:.2}m, back={back_y:.2}m"
    );

    let mut nw_wall_z_bins = [false; 4]; // [-2688..-2685.5], [-2692..-2688], [-2696..-2692], [-2700..-2696]
    let mut nw_coping_caps = 0usize;
    let mut nw_verge_gap_tris = 0usize;
    let mut nw_unpainted_red_curb_faces = 0usize;
    for key in [(0, -21), (0, -22)] {
        let sw = w.streetscape_tile(key).expect("switchback streetscape tile");
        for b in &sw.blocks.blocks {
            if let Some(ir) = &b.sidewalk_inner_loop {
                let n = ir.len();
                for i in 0..n {
                    let prev = ir[(i + n - 1) % n];
                    let curr = ir[i];
                    let next = ir[(i + 1) % n];
                    if curr[0] >= 105.0 && curr[0] <= 125.0 && curr[1] >= -2708.0 && curr[1] <= -2680.0 {
                        let d_pn = (next[0] - prev[0]).hypot(next[1] - prev[1]);
                        let d_pc = (curr[0] - prev[0]).hypot(curr[1] - prev[1]);
                        assert!(
                            !(d_pn <= 0.10 && d_pc >= 0.50),
                            "degenerate hairpin spike at {curr:?} in {key:?} sidewalk_inner_loop"
                        );
                    }
                }
            }
        }
        let mesh = w.tile_mesh(key);
        for (t, &lay) in mesh.layers.iter().enumerate() {
            let i0 = mesh.indices[3 * t] as usize;
            let i1 = mesh.indices[3 * t + 1] as usize;
            let i2 = mesh.indices[3 * t + 2] as usize;
            let ps = [mesh.positions[i0], mesh.positions[i1], mesh.positions[i2]];
            let cx = (ps[0][0] + ps[1][0] + ps[2][0]) / 3.0;
            let cz = (ps[0][2] + ps[1][2] + ps[2][2]) / 3.0;
            let sem = mesh.semantics[i0];
            if (110.0..=115.5).contains(&cx) && (-2700.5..=-2685.5).contains(&cz) {
                if lay == Layer::Verge {
                    nw_verge_gap_tris += 1;
                }
                if sem.surface_kind == SurfaceKind::RetainingWall as u8 {
                    let n = mesh.normals[i0];
                    if n[1] > 0.8 {
                        nw_coping_caps += 1;
                    } else if n[0] > 0.5 {
                        if cz >= -2688.0 { nw_wall_z_bins[0] = true; }
                        else if cz >= -2692.0 { nw_wall_z_bins[1] = true; }
                        else if cz >= -2696.0 { nw_wall_z_bins[2] = true; }
                        else { nw_wall_z_bins[3] = true; }
                    }
                }
            }
            if lay == Layer::CurbFace
                && sem.surface_kind == SurfaceKind::CurbFace as u8
                && (119.3..=120.2).contains(&cx)
                && (-2690.5..=-2688.0).contains(&cz)
                && (sem.flags & eo_streetscape::sem_flags::RED_CURB) == 0
            {
                nw_unpainted_red_curb_faces += 1;
            }
        }
    }
    assert_eq!(nw_verge_gap_tris, 0, "NW corner retaining wall must not be broken by Layer::Verge");
    assert!(
        nw_wall_z_bins.iter().all(|&b| b),
        "NW retaining wall must span continuously across z = -2700..-2685.5: bins={nw_wall_z_bins:?}"
    );
    assert!(nw_coping_caps >= 4, "NW retaining wall must carry upward concrete coping caps, got {nw_coping_caps}");
    assert_eq!(
        nw_unpainted_red_curb_faces, 0,
        "red-curb zone z = -2690.5..-2688.0 must have zero unpainted grey CurbFace patches"
    );
}

#[test]
fn a_switchback_junction_has_a_face_between_the_road_and_the_lower_bank() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let grid = Arc::new(ElevationGrid::load(&paths).unwrap());
    let rings = city.buildings.iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect::<Vec<Vec<_>>>();
    for whole_city in [false, true] {
        let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
        o.real_switchbacks = true;
        o.urban_curb_edges = true;
        o.streetscape = whole_city;
        o.sidewalk_blend = whole_city;
        o.driveway_cuts = whole_city;
        o.real_paving = whole_city;
        o.switchback_streets = whole_city;
        let terrain = Terrain { grid: grid.clone(), carpet_lift: o.open_ground_lift };
        let w = StreetWorld::build(o, StreetCity::load().unwrap(), terrain, BuildingIndex::new(rings.clone()));
        w.prebuild_streetscape_topology(Some(&city));
        // Look horizontally under the lower crossing. Project the mesh into
        // x,y so that the existing triangle query returns depth along z.
        let mut section = (*w.drawn_mesh((10, 17))).clone();
        for p in &mut section.positions {
            p.swap(1, 2);
        }
        // Sample the actual pavement at bends in the road profile. The
        // wall should stop at the road in either street configuration.
        let drawn = w.drawn_mesh((10, 17));
        let bends = [(1360.26, 2205.94), (1360.55, 2205.695), (1362.12, 2204.371), (1363.2, 2203.462)];
        // Both ends can disappear where the last two ground samples are
        // under paving. Probe 2 cm into the road along the surveyed edge.
        let (x0, z0) = (1359.791748046875_f64, 2206.310546875_f64);
        let (dx, dz) = (1364.454345703125 - x0, 2202.37744140625 - z0);
        let len = dx.hypot(dz);
        let ends = [0.05, 0.18, 0.32, 4.8, 5.25, 5.8, 6.04, 6.07].map(|s| {
            (x0 + (dx * s - dz * 0.02) / len, z0 + (dz * s + dx * 0.02) / len)
        });
        for (x, z) in bends.into_iter().chain(ends) {
            let road = drawn.layers.iter().enumerate()
                .filter(|(_, layer)| **layer == Layer::Carriageway)
                .filter_map(|(t, _)| super::sidewalk_ground_blend::tri_height(&drawn, t, x, z))
                .min_by(f64::total_cmp)
                .expect("road above the exposed bank");
            if x == 1363.2 {
                // The last fixed ray below straddles the two road profiles.
                assert_eq!(road < 52.38, whole_city, "unexpected pavement height {road}");
            }
            for (height, count) in [(road - 0.001, 1), (road + 0.001, 0)] {
                let hits = section.layers.iter().enumerate()
                    .filter(|(_, layer)| **layer == Layer::CurbFace)
                    .filter_map(|(t, _)| super::sidewalk_ground_blend::tri_height(&section, t, x, height))
                    .filter(|&d| (d - z).abs() < 0.05)
                    .count();
                assert_eq!(hits, count, "edge at ({x}, {height}, {z}), road={road}, streetscape={whole_city}");
            }
        }
        for (x, y, z, count) in [
            (1361.51, 52.09, 2204.88, 1), (1361.94, 51.94, 2204.51, 1),
            // Follow the exposed edge until the bank reaches the road.
            (1362.42, 51.85, 2204.09, 1), (1362.72, 52.125, 2203.84, 1),
            (1363.2, 52.38, 2203.44, usize::from(!whole_city)),
        ] {
            let hits = section.layers.iter().enumerate()
                .filter(|(_, layer)| **layer == Layer::CurbFace)
                .filter_map(|(t, _)| super::sidewalk_ground_blend::tri_height(&section, t, x, y))
                .filter(|&d| (d - z).abs() < 0.05)
                .count();
            assert_eq!(hits, count, "unexpected junction wall at ({x}, {y}, {z}), streetscape={whole_city}");
        }
    }
}

#[test]
fn a_bank_crossing_a_tile_boundary_stops_at_the_other_tiles_sidewalk() {
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let grid = Arc::new(ElevationGrid::load(&paths).unwrap());
    let rings = city.buildings.iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let mut o = StreetOptions::parse(eo_street::options::OPTIONS_JSON).unwrap();
    o.real_switchbacks = true;
    o.urban_curb_edges = true;
    o.tapers = true;
    o.bikeways = true;
    o.bike_lane_green = true;
    o.survey_parking = true;
    o.midblock = true;
    o.lot_surface = true;
    let terrain = Terrain { grid, carpet_lift: o.open_ground_lift };
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), terrain, BuildingIndex::new(rings));
    w.prebuild_streetscape_topology(Some(&city));
    // The west side of the boundary runs under the next tile's sidewalk.
    let (x, z) = (-0.10416667, -2666.5376);
    assert_eq!(w.paved_layer_at(x, z), Some(Layer::Sidewalk));
    let mesh = w.drawn_mesh((0, -21));
    for (i, layer) in mesh.layers.iter().enumerate() {
        if *layer == Layer::Ground {
            assert!(super::sidewalk_ground_blend::tri_height(&mesh, i, x, z).is_none(),
                    "soil from the east tile extends under the sidewalk at {x}, {z}");
        }
    }
}
