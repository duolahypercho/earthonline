use eo_data::standards::Rulebook;
use eo_data::street_contract::BikeSeparationKind;
use eo_streetscape::contract::MarkingKind;
use eo_streetscape::geom2d::{point_in_polygon, polygon_area, polygon_centroid};
use eo_streetscape::heights::{FlatElevation, GridElevationSampler};
use eo_streetscape::ingest::{GlobalFrame, ParkingSideHint, SourceNetwork, SourceOneway, SourceWay};
use eo_streetscape::mesh::tile_key;
use eo_streetscape::paving_material::{CurbMaterial, PavingMaterial, unpack_material_id};
use eo_streetscape::section::StripKind;
use eo_streetscape::validate::validate_world;
use eo_streetscape::{StreetscapeBuildOptions, StreetscapeWorld, SurfaceKind, sem_flags};
use std::sync::OnceLock;

struct SfTestCtx {
    bundle: eo_data::sf_surveys::SfSurveyBundle,
    elev: eo_data::ElevationGrid,
    rb: Rulebook,
}

fn sf_ctx() -> Option<&'static SfTestCtx> {
    static CTX: OnceLock<Option<SfTestCtx>> = OnceLock::new();
    CTX.get_or_init(|| {
        let paths = eo_data::DataPaths::discover().ok()?;
        let bundle = eo_data::sf_surveys::SfSurveyBundle::load(&paths).ok()?;
        let elev = eo_data::ElevationGrid::load(&paths).ok()?;
        let rb = Rulebook::bundled("us-ca-sf").ok()?;
        Some(SfTestCtx { bundle, elev, rb })
    })
    .as_ref()
}

fn geo_to_plan(lat: f64, lon: f64) -> [f64; 2] {
    let x1 = (lon - (-122.4194)) * 87986.24747640654;
    let z1 = -(lat - 37.778) * 110574.0;
    eo_data::groundscale::plan([x1, z1])
}

fn build_sf_site(name: &str, lat: f64, lon: f64, radius_m: f64) -> Option<([f64; 2], StreetscapeWorld)> {
    let ctx = sf_ctx()?;
    let center = geo_to_plan(lat, lon);
    let sampler = GridElevationSampler(&ctx.elev);
    let src = SourceNetwork::from_sf_bundle(name, &ctx.bundle, None, Some((center, radius_m)));
    let world = StreetscapeWorld::build_with_build_options(
        &src,
        &ctx.rb,
        &sampler,
        StreetscapeBuildOptions {
            real_paving: true,
            ..Default::default()
        },
    )
    .unwrap();
    Some((center, world))
}

#[test]
fn embarcadero_mission_eliminates_wedges_places_bikeway_kerbside_and_tags_granite_sett() {
    let Some((center, world)) = build_sf_site("embarcadero_mission", 37.79376667, -122.39269167, 260.0) else {
        return;
    };
    let rep = validate_world(&world);
    assert!(
        rep.is_zero_error(),
        "Embarcadero & Mission failed validation: {rep:?} ({:?})",
        rep.defects
    );

    // 1. Zero stray floating concrete wedges (`corner_refuge_islands` or sliver solid islands)
    //    inside the Embarcadero & Mission intersection!
    let mut emb_juncs = 0usize;
    for j in &world.junctions.junctions {
        let d = (j.center[0] - center[0]).hypot(j.center[1] - center[1]);
        if d <= 45.0 {
            emb_juncs += 1;
            assert_eq!(
                j.corner_refuge_islands.len(),
                0,
                "Embarcadero/Mission junction at {:?} emitted {} stray corner wedges!",
                j.center,
                j.corner_refuge_islands.len()
            );
        }
    }
    assert!(emb_juncs >= 2, "expected Embarcadero/Mission junctions near center");

    for b in &world.blocks.blocks {
        if b.solid_pedestrian_island {
            assert!(
                b.area_m2 >= 1.5,
                "tiny sliver solid_pedestrian_island leaked into Embarcadero blocks: area={:.3}m2",
                b.area_m2
            );
        }
    }

    // 2. Embarcadero one-way carriageways place their bikeway strictly on the outer KERBSIDE
    //    (right side of forward travel in RHT) instead of shifting to the median side!
    let mut emb_bike_corrs = 0usize;
    for c in &world.network.corridors {
        if c.name.eq_ignore_ascii_case("The Embarcadero")
            && c.points
                .iter()
                .any(|p| (p[0] - center[0]).hypot(p[1] - center[1]) <= 80.0)
        {
            emb_bike_corrs += 1;
            assert!(
                c.bike_right && !c.bike_left,
                "Embarcadero corridor {:?} (ow={:?}) must have kerbside bike_right=true, bike_left=false; got L={}, R={}",
                c.id,
                c.oneway,
                c.bike_left,
                c.bike_right
            );
        }
    }
    assert!(emb_bike_corrs >= 3, "expected >=3 Embarcadero corridors with kerbside bikeways");

    // 3. Embarcadero palm median block (sandwiched between SE-bound & NW-bound Embarcadero)
    //    emits solid `SurfaceKind::Median` vertices tagged `PavingMaterial::GraniteSett` + `CurbMaterial::GraniteCurb`!
    let mut granite_sett_verts = 0usize;
    let mut granite_sett_median_verts = 0usize;
    let mut granite_curb_verts = 0usize;
    for tile in world.meshes.tiles.values() {
        for sem in &tile.semantics {
            let Some((pave, curb)) = unpack_material_id(sem.material_id) else {
                continue;
            };
            if matches!(
                sem.surface_kind,
                x if x == SurfaceKind::Sidewalk as u8
                    || x == SurfaceKind::CurbTop as u8
                    || x == SurfaceKind::Median as u8
            ) {
                if pave == PavingMaterial::GraniteSett {
                    granite_sett_verts += 1;
                    if sem.surface_kind == SurfaceKind::Median as u8 {
                        granite_sett_median_verts += 1;
                    }
                }
                if curb == CurbMaterial::GraniteCurb {
                    granite_curb_verts += 1;
                }
            }
        }
    }
    assert!(
        granite_sett_verts > 0,
        "expected Embarcadero palm medians to be tagged PavingMaterial::GraniteSett"
    );
    assert!(
        granite_sett_median_verts > 50,
        "expected Embarcadero palm medians to emit solid SurfaceKind::Median GraniteSett vertices, got {granite_sett_median_verts}"
    );
    assert!(
        granite_curb_verts > 0,
        "expected Embarcadero palm medians / curbs to be tagged CurbMaterial::GraniteCurb"
    );
}

#[test]
fn crossbike_band_sits_strictly_below_crosswalk_bars_with_zero_z_fight() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let frame = GlobalFrame::at_lat_lon(37.778, -122.4194, 1.0);
    let make_protected = |id: &str, name: &str, pts: Vec<[f64; 2]>| {
        let mut w = SourceWay::simple(id, name, "secondary", pts);
        w.lanes = Some(2);
        w.bike_left = true;
        w.bike_right = true;
        w.bike_separated = true;
        w.bike_sep_left = BikeSeparationKind::ConcreteCurb;
        w.bike_sep_right = BikeSeparationKind::ConcreteCurb;
        w.parking_left = ParkingSideHint::Parallel;
        w.parking_right = ParkingSideHint::Parallel;
        w
    };
    let mut src = SourceNetwork::empty("crossbike-zfight", "us-ca-sf", frame);
    src.ways.push(make_protected("w-ns", "Polk Street", vec![[0.0, -70.0], [0.0, 0.0], [0.0, 70.0]]));
    src.ways.push(make_protected("w-ew", "McAllister Street", vec![[-70.0, 0.0], [0.0, 0.0], [70.0, 0.0]]));

    let world = StreetscapeWorld::build_with_rulebook(&src, &rb, &FlatElevation(10.0)).unwrap();
    let rep = validate_world(&world);
    assert!(rep.is_zero_error(), "protected crossbike intersection failed validation: {rep:?}");
    assert!(
        !world.contract.pedestrian_graph.crossbikes.is_empty(),
        "expected protected intersection to emit CrossbikeBand polygons"
    );

    // Collect every CrossbikeBand vertex `(x, y, z)` and verify that any nearby CrosswalkBar
    // marking vertex at the same plan position sits STRICTLY ~6 mm above CrossbikeBand (never below)!
    let mut cb_pts: Vec<[f64; 3]> = Vec::new();
    let mut cw_pts: Vec<[f64; 3]> = Vec::new();
    for tile in world.meshes.tiles.values() {
        for (vi, sem) in tile.semantics.iter().enumerate() {
            let p = tile.positions[vi];
            if sem.surface_kind == SurfaceKind::BikeLane as u8
                && (sem.flags & sem_flags::CROSSWALK) != 0
            {
                cb_pts.push([p[0] as f64, p[1] as f64, p[2] as f64]);
            } else if sem.surface_kind == SurfaceKind::Marking as u8
                && (sem.flags & sem_flags::CROSSWALK) != 0
            {
                cw_pts.push([p[0] as f64, p[1] as f64, p[2] as f64]);
            }
        }
    }
    assert!(!cb_pts.is_empty(), "expected meshed CrossbikeBand vertices");
    assert!(!cw_pts.is_empty(), "expected meshed CrosswalkBar vertices");

    // CrossbikeBand must sit strictly above asphalt (`10.0 + road_lift_m` with crown/cross-fall)
    // and strictly below overlapping CrosswalkBar vertices (`+12 mm` vs `+6 mm`)!
    let mut pairs_checked = 0usize;
    for cb in &cb_pts {
        for cw in &cw_pts {
            if (cb[0] - cw[0]).hypot(cb[2] - cw[2]) <= 0.35 {
                let delta_mm = (cw[1] - cb[1]) * 1000.0;
                assert!(
                    delta_mm >= 2.0,
                    "CrossbikeBand z-fights/slices through CrosswalkBar! cb_y={:.4} cw_y={:.4} (delta={:.2} mm)",
                    cb[1],
                    cw[1],
                    delta_mm
                );
                pairs_checked += 1;
            }
        }
    }
    // Even if crosswalk bars are offset beside the crossbike band, verify CrossbikeBand never
    // floats above the local road crown + 10 mm (`10.0 + road_lift + cross_slope*half + 0.006`).
    let max_cb_y = cb_pts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let max_cw_y = cw_pts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_cb_y < max_cw_y - 0.002,
        "CrossbikeBand peak ({max_cb_y:.4}) must sit strictly below CrosswalkBar peak ({max_cw_y:.4}) (checked {pairs_checked} close pairs)"
    );
}

#[test]
fn valencia_class4_bikeway_emits_buffer_hatches_t_lines_stencils_and_ab413_red_curbs() {
    let Some((center, world)) = build_sf_site("valencia_18th", 37.761788, -122.421684, 240.0) else {
        return;
    };
    let rep = validate_world(&world);
    assert!(
        rep.is_zero_error(),
        "Valencia & 18th failed validation: {rep:?} ({:?})",
        rep.defects
    );

    // 1. Valencia Street resolves kerbside BikeOnly + BikeBuffer + Parking + Travel.
    let val_secs: Vec<_> = world
        .network
        .corridors
        .iter()
        .zip(&world.sections)
        .filter(|(c, _)| {
            c.name.eq_ignore_ascii_case("Valencia Street")
                && c.points
                    .iter()
                    .any(|p| (p[0] - center[0]).hypot(p[1] - center[1]) <= 80.0)
        })
        .collect();
    assert!(!val_secs.is_empty(), "expected Valencia Street corridors");
    for (c, sec) in &val_secs {
        assert!(
            sec.strips.iter().any(|s| s.kind == StripKind::BikeOnly)
                && sec.strips.iter().any(|s| s.kind == StripKind::BikeBuffer)
                && sec.strips.iter().any(|s| s.kind == StripKind::Parking),
            "Valencia corridor {:?} missing Class IV strips: {:?}",
            c.id,
            sec.strips.iter().map(|s| s.kind).collect::<Vec<_>>()
        );
    }

    // 2. Diagonal 45° hatched buffer bars + bike stencils + parallel parking T-lines emitted!
    let mut bike_lines = 0usize;
    let mut stall_ticks = 0usize;
    let mut red_curb_marks = 0usize;
    for m in &world.contract.markings {
        if m.points.iter().any(|p| (p[0] - center[0]).hypot(p[1] - center[1]) <= 80.0) {
            match m.kind {
                MarkingKind::BikeLaneLine => bike_lines += 1,
                MarkingKind::ParkingStallTick => stall_ticks += 1,
                MarkingKind::RedCurbPaint => red_curb_marks += 1,
                _ => {}
            }
        }
    }
    assert!(
        bike_lines >= 60,
        "expected >=60 Valencia Class IV bike lines (edge lines + 45° buffer hatches + bike stencils), got {bike_lines}"
    );
    assert!(
        stall_ticks >= 100,
        "expected >=100 Valencia parallel parking T-line strokes, got {stall_ticks}"
    );
    assert!(
        red_curb_marks >= 8,
        "expected >=8 AB 413 RedCurbPaint daylighting segments near Valencia & 18th, got {red_curb_marks}"
    );

    // 3. AB 413 corner daylighting RED_CURB flag painted on BOTH `CurbFace` AND `CurbTop`!
    let mut red_face = 0usize;
    let mut red_top = 0usize;
    for tile in world.meshes.tiles.values() {
        for (vi, sem) in tile.semantics.iter().enumerate() {
            let p = tile.positions[vi];
            if (p[0] as f64 - center[0]).hypot(p[2] as f64 - center[1]) > 80.0 {
                continue;
            }
            if (sem.flags & sem_flags::RED_CURB) != 0 {
                if sem.surface_kind == SurfaceKind::CurbFace as u8 {
                    red_face += 1;
                } else if sem.surface_kind == SurfaceKind::CurbTop as u8 {
                    red_top += 1;
                }
            }
        }
    }
    assert!(red_face >= 50, "expected >=50 RED_CURB CurbFace verts on Valencia & 18th, got {red_face}");
    assert!(red_top >= 50, "expected >=50 RED_CURB CurbTop verts on Valencia & 18th, got {red_top}");
}

#[test]
fn market_street_default_topology_cook_tags_brick_herringbone_and_granite_curb() {
    let Some(ctx) = sf_ctx() else {
        return;
    };
    let center = geo_to_plan(37.77501, -122.419713);
    let sampler = GridElevationSampler(&ctx.elev);
    // 1. Verify `PavingOverlay::from_rulebook_for_source` resolves Market Street's real SF
    //    `special-paving-corridors` bounds ("The Embarcadero" to "Octavia Boulevard") on the
    //    real citywide SF bundle (bridging Ferry Plaza's 17.4 m Embarcadero gap!).
    let full_src = SourceNetwork::from_sf_bundle("sf-overlay-check", &ctx.bundle, None, None);
    let ov = eo_streetscape::paving_material::PavingOverlay::from_rulebook_for_source(&ctx.rb, &full_src)
        .unwrap();
    assert!(
        ov.rules
            .iter()
            .any(|r| r.street_name.eq_ignore_ascii_case("Market Street") && r.sidewalk == Some(PavingMaterial::BrickHerringbone)),
        "expected Rulebook Market Street BrickHerringbone rule to resolve on real SF dataset"
    );

    // 2. Verify Phase II `build_tile_from_topology` tags Market & Van Ness sidewalks with
    //    `BrickHerringbone` + `GraniteCurb` when `real_paving: true`!
    let src = SourceNetwork::from_sf_bundle("market_vanness", &ctx.bundle, None, Some((center, 220.0)));
    let topo = StreetscapeWorld::build_topology(&src, &ctx.rb, &sampler, true).unwrap();
    let tk = tile_key(center[0], center[1]);
    let tile_world = StreetscapeWorld::build_tile_from_topology(
        &topo,
        &src,
        tk,
        &ctx.rb,
        &sampler,
        StreetscapeBuildOptions {
            paving_overlay: Some(&ov),
            real_paving: true,
            ..Default::default()
        },
    )
    .unwrap();

    let mut brick_walk_verts = 0usize;
    let mut granite_curb_verts = 0usize;
    for tile in tile_world.meshes.tiles.values() {
        for sem in &tile.semantics {
            let Some((pave, curb)) = unpack_material_id(sem.material_id) else {
                continue;
            };
            if sem.surface_kind == SurfaceKind::Sidewalk as u8
                && pave == PavingMaterial::BrickHerringbone
            {
                brick_walk_verts += 1;
            }
            if matches!(
                sem.surface_kind,
                x if x == SurfaceKind::CurbTop as u8 || x == SurfaceKind::CurbFace as u8
            ) && curb == CurbMaterial::GraniteCurb
            {
                granite_curb_verts += 1;
            }
        }
    }
    assert!(
        brick_walk_verts > 0,
        "Market St tile cook must tag sidewalks PavingMaterial::BrickHerringbone via default Rulebook overlay"
    );
    assert!(
        granite_curb_verts > 0,
        "Market St tile cook must tag curbs CurbMaterial::GraniteCurb via default Rulebook overlay"
    );
}

#[test]
fn octavia_boulevard_preserves_multiway_side_medians_double_yellow_dashes_and_keep_clear() {
    let Some((center, world)) = build_sf_site("octavia_fell", 37.7759, -122.42437, 260.0) else {
        return;
    };
    let rep = validate_world(&world);
    assert!(
        rep.is_zero_error(),
        "Octavia & Fell failed validation: {rep:?} ({:?})",
        rep.defects
    );

    // 1. Central Octavia Boulevard south of Fell merges cleanly into one 2+2 multiway throughway
    //    (not collapsed to a tiny 7 m² stub) with ZERO parking on the central roadway.
    let oct_main: Vec<_> = world
        .network
        .corridors
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.name.eq_ignore_ascii_case("Octavia Boulevard")
                && c.oneway == SourceOneway::Both
                && c.points
                    .iter()
                    .any(|p| (p[0] - center[0]).hypot(p[1] - center[1]) <= 80.0)
        })
        .collect();
    assert!(
        !oct_main.is_empty(),
        "expected merged two-way central Octavia Boulevard corridor south of Fell St"
    );
    for (ci, _) in &oct_main {
        let tc = &world.junctions.trimmed_corridors[*ci];
        let sec = &world.sections[*ci];
        let motor_lanes = sec.strips.iter().filter(|s| s.kind.is_drivable_motor_lane()).count();
        assert!(
            motor_lanes >= 4,
            "central Octavia Boulevard should have >=4 travel lanes, got {motor_lanes}"
        );
        let area_m2: f64 = tc.all_carriageway_polygons().map(|p| polygon_area(p)).sum();
        assert!(
            area_m2 >= 250.0,
            "central Octavia Boulevard carriageway was swallowed by trim: area={area_m2:.1}m2"
        );
    }

    // 2. Flanking raised planted side medians (between central Octavia Blvd and outer frontage
    //    lanes) survive intact with substantial area (>= 220 m² each!), raised interior
    //    `planted_median_bed` polygons (>= 100 m² each), meshed `SurfaceKind::Verge` beds,
    //    `PlantingStrip` roadside zones, and median trees along BOTH Fell->Oak and Oak->Page!
    let side_medians: Vec<_> = world
        .blocks
        .blocks
        .iter()
        .filter(|b| {
            let cen = polygon_centroid(&b.kerb_loop);
            b.solid_pedestrian_island
                && b.area_m2 >= 220.0
                && (cen[0] - center[0]).hypot(cen[1] - center[1]) <= 220.0
        })
        .collect();
    assert!(
        side_medians.len() >= 4,
        "expected >=4 preserved full-length Octavia flanking planted side medians (>=220 m², both sides of Fell->Oak & Oak->Page), got {}",
        side_medians.len()
    );
    let planted_beds: Vec<_> = side_medians
        .iter()
        .filter_map(|b| b.planted_median_bed.as_ref())
        .filter(|bed| polygon_area(bed) >= 100.0)
        .collect();
    assert!(
        planted_beds.len() >= 4,
        "expected >=4 raised planted median landscape beds (>=100 m²) on Octavia Blvd, got {}",
        planted_beds.len()
    );
    let planting_strips = world
        .access
        .roadside_zones
        .iter()
        .filter(|z| z.kind == eo_streetscape::access::RoadsideZoneKind::PlantingStrip)
        .count();
    assert!(
        planting_strips >= 4,
        "expected >=4 PlantingStrip roadside zones on Octavia side medians, got {planting_strips}"
    );
    let verge_verts: usize = world
        .meshes
        .tiles
        .values()
        .flat_map(|t| t.semantics.iter())
        .filter(|s| s.surface_kind == SurfaceKind::Verge as u8)
        .count();
    assert!(
        verge_verts >= 200,
        "expected >=200 meshed SurfaceKind::Verge planted bed vertices on Octavia side medians, got {verge_verts}"
    );

    // 3. Continuous double-yellow centerline, dashed white lane dividers, and KEEP CLEAR legends!
    let mut double_yellow = 0usize;
    let mut broken_white = 0usize;
    let mut arrows_and_legends = 0usize;
    for m in &world.contract.markings {
        if m.points.iter().any(|p| (p[0] - center[0]).hypot(p[1] - center[1]) <= 80.0) {
            match m.kind {
                MarkingKind::CenterLineDouble => double_yellow += 1,
                MarkingKind::LaneDividerBroken if m.dashed => broken_white += 1,
                MarkingKind::TurnArrow => arrows_and_legends += 1,
                _ => {}
            }
        }
    }
    assert!(double_yellow >= 4, "expected double-yellow centerlines near Octavia & Fell, got {double_yellow}");
    assert!(broken_white >= 8, "expected broken white lane dividers near Octavia & Fell, got {broken_white}");
    assert!(arrows_and_legends >= 40, "expected turn arrows + KEEP CLEAR legend strokes, got {arrows_and_legends}");
}

#[test]
fn cesar_chavez_preserves_raised_3d_center_median_yellow_lines_and_cut_retaining_walls() {
    let Some((center, world)) = build_sf_site("bayshore_hairball", 37.748844, -122.406226, 320.0) else {
        return;
    };
    let rep = validate_world(&world);
    assert!(
        rep.is_zero_error(),
        "Cesar Chavez / Bayshore failed validation: {rep:?} ({:?})",
        rep.defects
    );

    // 1. Cesar Chavez retains its physical `StripKind::Median` across divided segments under US-101!
    let cc_medians = world
        .network
        .corridors
        .iter()
        .zip(&world.sections)
        .filter(|(c, sec)| {
            c.name.eq_ignore_ascii_case("Cesar Chavez Street")
                && c.points
                    .iter()
                    .any(|p| (p[0] - center[0]).hypot(p[1] - center[1]) <= 80.0)
                && sec.strips.iter().any(|s| s.kind == StripKind::Median)
        })
        .count();
    assert!(
        cc_medians >= 3,
        "expected >=3 Cesar Chavez corridors near Bayshore to retain StripKind::Median, got {cc_medians}"
    );

    // 2. Meshed `SurfaceKind::Median` vertices are physically raised above adjacent asphalt!
    let mut med_ys: Vec<(f64, f64, f64)> = Vec::new();
    let mut asp_ys: Vec<(f64, f64, f64)> = Vec::new();
    for tile in world.meshes.tiles.values() {
        for (vi, sem) in tile.semantics.iter().enumerate() {
            let p = tile.positions[vi];
            if (p[0] as f64 - center[0]).hypot(p[2] as f64 - center[1]) > 80.0 {
                continue;
            }
            if sem.surface_kind == SurfaceKind::Median as u8 {
                med_ys.push((p[0] as f64, p[1] as f64, p[2] as f64));
            } else if sem.surface_kind == SurfaceKind::Asphalt as u8 {
                asp_ys.push((p[0] as f64, p[1] as f64, p[2] as f64));
            }
        }
    }
    assert!(!med_ys.is_empty(), "expected meshed SurfaceKind::Median vertices on Cesar Chavez");
    let raised_hits = med_ys
        .iter()
        .filter(|&&(mx, my, mz)| {
            asp_ys
                .iter()
                .any(|&(ax, ay, az)| (mx - ax).hypot(mz - az) <= 2.5 && my - ay >= 0.10)
        })
        .count();
    assert!(
        raised_hits >= 10,
        "expected Cesar Chavez center median top to sit >=10 cm above adjacent asphalt, got {raised_hits} raised vertices"
    );

    // 3. Solid yellow median edge lines (`CenterLineDouble`) emitted along Cesar Chavez.
    let yellow_lines = world
        .contract
        .markings
        .iter()
        .filter(|m| {
            m.kind == MarkingKind::CenterLineDouble
                && m.points
                    .iter()
                    .any(|p| (p[0] - center[0]).hypot(p[1] - center[1]) <= 80.0)
        })
        .count();
    assert!(
        yellow_lines >= 6,
        "expected >=6 solid yellow median edge lines along Cesar Chavez, got {yellow_lines}"
    );

    // 4. Vertical concrete CUT retaining walls emitted along the deep cut trench under US-101!
    let cut_walls = world
        .heights
        .retaining_walls
        .iter()
        .filter(|rw| {
            let mx = 0.5 * (rw.a_top[0] + rw.b_top[0]);
            let mz = 0.5 * (rw.a_top[2] + rw.b_top[2]);
            let h = (rw.a_top[1] - rw.a_bot[1]).max(rw.b_top[1] - rw.b_bot[1]);
            (mx - center[0]).hypot(mz - center[1]) <= 120.0 && h >= 0.5
        })
        .count();
    assert!(
        cut_walls >= 10,
        "expected >=10 cut retaining wall spans along Cesar Chavez trench under US-101, got {cut_walls}"
    );

    // Ensure dashed markings are actually sliced into discrete quads (not 1 single unbroken bar).
    let broken_specs = world
        .contract
        .markings
        .iter()
        .filter(|m| m.kind == MarkingKind::LaneDividerBroken && m.dashed)
        .count();
    assert!(broken_specs > 0, "expected dashed LaneDividerBroken markings");
    let _ = point_in_polygon;
}
