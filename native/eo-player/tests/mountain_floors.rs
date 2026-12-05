//! Automated physics & elevation integrity tests for:
//! 1. Farshore mountains (Marin Headlands / Hawk Hill, Angel Island, San Bruno
//!    Mountain, Mount Tamalpais, East Bay hills): character & vehicle drops
//!    settle within ±0.15 m of the rendered mountain surface with zero plunges
//!    to `SEA_FLOOR_Y`.
//! 2. In-city 2 m hill relief (Twin Peaks, Bernal Heights, Mount Davidson,
//!    Corona Heights, Telegraph Hill, Glen Canyon, Lands End) & scanned CC0
//!    rock outcrops (`OutcropColliders`): heightfield tiles match rendered 2 m
//!    relief to centimetres, characters stand on boulders/ledges, and steep
//!    rock cliffs block passage.
//! 3. Multi-level seam recovery (`floor_under` never returns `NEG_INFINITY`),
//!    steep 30-45 deg mountain slopes without kerb-hop jitter, cliff walls
//!    without teleportation, and fast-travel drops without prior `load_blocking`.
//! 4. Steep Nob Hill & Russian Hill building entrances sitting flush with
//!    sidewalks with solid retaining foundations.

use std::sync::Arc;

use eo_data::{DataPaths, ElevationGrid, Frame, SEA_FLOOR_Y};
use eo_landmarks::rocks::scan::{self, BOULDER, COAST_ROCKS, FACE_1, Piece, Placed, Source};
use eo_player::vehicle::VehicleConfig;
use eo_player::world::{
    BuildingSet, CollisionWorld, ElevationGround, GroundProvider, LEVEL_REACH_M, SurfaceMesh,
    TILE_SIZE_M, TileKey, cook_tile, layer,
};
use eo_player::world_ground::{HillRelief, OutcropColliders, WorldGround};
use eo_player::{Player, StepInput};
use glam::DVec3;

fn game_xz_from_lat_lon(lat: f64, lon: f64) -> (f64, f64) {
    let f = Frame::sf();
    let sx = (lon - f.center_lon) * f.m_per_deg_lon;
    let sz = -(lat - f.center_lat) * f.m_per_deg_lat;
    let s = eo_data::groundscale::scale();
    (sx * s, sz * s)
}

/// Exact vertical clearance (metres) between the bottom hemisphere of the
/// standing capsule (`radius = R`) at `feet` and the ground surface `ground_fn`
/// over the capsule's footprint disk `r <= R`. Zero means the rounded sole is
/// touching the rendered ground (works identically on flats, steep slopes,
/// ridges, and concave gullies).
fn sole_clearance_m(feet: DVec3, ground_fn: impl Fn(f64, f64) -> f64) -> f64 {
    let r = eo_player::tuning::capsule::RADIUS_M;
    let cy = feet.y + r;
    let mut min_gap = f64::INFINITY;
    for ring in 0..=4 {
        let rad = r * (ring as f64 / 4.0);
        let spokes = if ring == 0 { 1 } else { 12 };
        let dy_sphere = (r * r - rad * rad).max(0.0).sqrt();
        for s in 0..spokes {
            let a = s as f64 * std::f64::consts::TAU / spokes as f64;
            let (px, pz) = (feet.x + rad * a.cos(), feet.z + rad * a.sin());
            let gy = ground_fn(px, pz);
            let gap = (cy - dy_sphere) - gy;
            min_gap = min_gap.min(gap);
        }
    }
    min_gap
}

fn cache_dir() -> std::path::PathBuf {
    eo_hills::cache_dir()
}

#[test]
fn farshore_mountains_hold_character_and_car_within_15cm() {
    let paths = DataPaths::discover().expect("discover repo");
    let elevation = Arc::new(ElevationGrid::load(&paths).expect("load SF elevation"));
    let cache = cache_dir();
    let Some(farshore) = eo_farshore::load_or_bake(&paths.repo_root, Some(&cache))
        .expect("load farshore")
        .map(Arc::new)
    else {
        eprintln!("farshore_mountains test skipped: no farshore DEM or cache at {}", cache.display());
        return;
    };

    let inner: Arc<dyn GroundProvider> = Arc::new(ElevationGround(elevation.clone()));
    let wg = Arc::new(WorldGround::with_farshore(inner, elevation.clone(), Some(farshore.clone())));
    let plan = eo_data::groundscale::scale();
    let hs = eo_data::groundscale::height_scale();

    // Five iconic regional peaks outside the SF elevation grid (each returned SEA_FLOOR_Y before),
    // plus Hawk Hill in the Marin Headlands / Golden Gate transition zone.
    let peaks = [
        ("Marin Headlands / Wolf Ridge", 37.8550, -122.5250, 100.0, true),
        ("Marin Headlands / Hawk Hill", 37.8266, -122.4994, 150.0, false),
        ("Angel Island / Mt. Livermore", 37.8616, -122.4312, 150.0, true),
        ("San Bruno Mountain", 37.6866, -122.4342, 200.0, true),
        ("Mount Tamalpais East Peak", 37.9293, -122.5776, 500.0, true),
        ("East Bay Hills / Grizzly Peak", 37.8819, -122.2328, 300.0, true),
    ];

    for (i, &(name, lat, lon, min_expected_y, outside_sf_grid)) in peaks.iter().enumerate() {
        let (x, z) = game_xz_from_lat_lon(lat, lon);
        if outside_sf_grid {
            // Confirm the legacy grid returned SEA_FLOOR_Y here.
            let legacy_y = elevation.ground(x, z);
            assert!(
                legacy_y <= SEA_FLOOR_Y + 0.5,
                "{name}: expected outside SF grid (legacy_y={legacy_y:.2})"
            );
        }
        let rendered_y = if outside_sf_grid {
            farshore.sample_game(x, z, plan, hs)
        } else {
            wg.ground_y(x, z)
        };
        assert!(
            rendered_y >= min_expected_y,
            "{name}: rendered farshore height {rendered_y:.2} below expected {min_expected_y}"
        );

        let mut cw = CollisionWorld::new(wg.clone(), Arc::new(BuildingSet::empty()), 2);
        // For Wolf Ridge (i == 0), deliberately skip `load_blocking` to prove fast-travel
        // residency (`prepare_support`) catches vertical falls on tick 0 without void drops.
        if i > 0 {
            cw.load_blocking(DVec3::new(x, rendered_y, z), 140.0);
        }

        // 1. Drop a character 3 m above the rendered mountain surface.
        let mut player = Player::new(DVec3::new(x, rendered_y + 3.0, z), 0.0);
        for _ in 0..180 {
            player.fixed_step(&mut cw, &StepInput::default());
        }
        let feet = player.character.feet();
        let rendered_at_feet = if outside_sf_grid {
            farshore.sample_game(feet.x, feet.z, plan, hs)
        } else {
            wg.ground_y(feet.x, feet.z)
        };
        assert!(
            feet.y > SEA_FLOOR_Y + 5.0,
            "{name}: character plunged to sea floor! feet={feet:?}"
        );
        assert!(
            player.character.grounded,
            "{name}: character not grounded after 3 s drop (feet={feet:?}, rendered={rendered_at_feet:.3})"
        );
        // Exact clearance between the capsule's rounded sole and the rendered mountain surface.
        let err = sole_clearance_m(feet, |px, pz| {
            if outside_sf_grid {
                farshore.sample_game(px, pz, plan, hs)
            } else {
                wg.ground_y(px, pz)
            }
        })
        .abs();
        assert!(
            err <= 0.15,
            "{name}: character sole clearance {err:.3} m from rendered mountain (feet={feet:?}, rendered={rendered_at_feet:.3})"
        );

        // 2. Spawn and settle a vehicle on the same mountain with handbrake/service brake held.
        let mut car_cw = CollisionWorld::new(wg.clone(), Arc::new(BuildingSet::empty()), 2);
        car_cw.load_blocking(DVec3::new(x, rendered_y, z), 140.0);
        let mut driver = Player::new(DVec3::new(x, rendered_y, z), 0.0);
        let cfg = VehicleConfig::default();
        let datum0 = DVec3::new(x, car_cw.floor_y(x, z), z);
        driver.spawn_vehicle_with_config(&mut car_cw, cfg, datum0, 0.0);
        assert!(driver.try_enter(&mut car_cw), "{name}: failed to enter vehicle");
        let hold_brake = StepInput { brake: 1.0, handbrake: true, ..Default::default() };
        for _ in 0..180 {
            driver.fixed_step(&mut car_cw, &hold_brake);
        }
        let datum = driver.vehicles[0].datum(&car_cw);
        let rendered_at_car = if outside_sf_grid {
            farshore.sample_game(datum.x, datum.z, plan, hs)
        } else {
            wg.ground_y(datum.x, datum.z)
        };
        let car_floor = car_cw.floor_y(datum.x, datum.z);
        assert!(
            datum.y > SEA_FLOOR_Y + 5.0,
            "{name}: car plunged to sea floor! datum={datum:?}"
        );
        assert!(
            (car_floor - rendered_at_car).abs() <= 0.15,
            "{name}: car tile floor {car_floor:.3} != rendered {rendered_at_car:.3}"
        );
        assert!(
            (datum.y - rendered_at_car).abs() <= 0.35,
            "{name}: car datum y={:.3} drifted from rendered mountain {:.3}",
            datum.y,
            rendered_at_car
        );
    }
}

#[test]
fn in_city_hill_relief_matches_heightfield_to_centimetres() {
    let paths = DataPaths::discover().expect("discover repo");
    let elevation = Arc::new(ElevationGrid::load(&paths).expect("load SF elevation"));
    let Some(hill_relief) = HillRelief::open_cached().map(Arc::new) else {
        eprintln!("in_city_hill_relief test skipped: no relief-v1.bin in {}", cache_dir().display());
        return;
    };
    assert!(hill_relief.kept_blocks() > 50, "expected kept city hill relief blocks");

    let inner: Arc<dyn GroundProvider> = Arc::new(ElevationGround(elevation.clone()));
    let wg = Arc::new(WorldGround::new(inner, elevation.clone(), None).with_hill_relief(hill_relief.clone()));
    let expected_sp = eo_player::world::relief_spacing_m();

    let hills = [
        ("Twin Peaks", 37.7544, -122.4477),
        ("Bernal Heights", 37.7430, -122.4150),
        ("Mount Davidson", 37.7383, -122.4533),
        ("Corona Heights", 37.7654, -122.4383),
        ("Telegraph Hill", 37.8024, -122.4058),
        ("Glen Canyon", 37.7405, -122.4426),
        ("Lands End", 37.7878, -122.5055),
    ];

    let mut relief_hits = 0usize;
    for &(name, lat, lon) in &hills {
        let (cx, cz) = game_xz_from_lat_lon(lat, lon);
        // Find the strongest relief sample within 120 m of the hill landmark.
        let mut best: Option<(f64, f64, f64)> = None;
        for dz in -12..=12 {
            for dx in -12..=12 {
                let x = cx + dx as f64 * 10.0;
                let z = cz + dz as f64 * 10.0;
                let delta = hill_relief.delta_y(x, z);
                if best.is_none_or(|b| delta.abs() > b.2.abs()) {
                    best = Some((x, z, delta));
                }
            }
        }
        let (x, z, delta) = best.unwrap();
        let expected_y = wg.ground_y(x, z);
        let key = TileKey::of(x, z);
        let tile = cook_tile(key, wg.as_ref(), &BuildingSet::empty());
        if delta.abs() >= 0.05 {
            relief_hits += 1;
            assert!(
                (tile.heights.spacing - expected_sp).abs() < 1e-9,
                "{name}: expected adaptive relief spacing {expected_sp}, got {}",
                tile.heights.spacing
            );
        }
        let hf_y = tile.heights.height_at(x, z).expect("point inside cooked tile");
        assert!(
            (hf_y - expected_y).abs() <= 0.15,
            "{name}: heightfield {hf_y:.3} != relief ground {expected_y:.3} (delta={delta:+.3})"
        );

        // Drop a character onto the relief spot and verify contact within ±0.15 m.
        let mut cw = CollisionWorld::new(wg.clone(), Arc::new(BuildingSet::empty()), 2);
        cw.load_blocking(DVec3::new(x, expected_y, z), 140.0);
        let mut player = Player::new(DVec3::new(x, expected_y + 2.5, z), 0.0);
        for _ in 0..180 {
            player.fixed_step(&mut cw, &StepInput::default());
        }
        let feet = player.character.feet();
        let clearance = sole_clearance_m(feet, |px, pz| wg.ground_y(px, pz)).abs();
        assert!(
            player.character.grounded && clearance <= 0.15,
            "{name}: character failed to settle on 2 m hill relief (feet={feet:?}, sole_clearance={clearance:.3} m)"
        );
    }
    assert!(
        relief_hits >= 4,
        "expected >= 4 SF hills with active 2 m relief, found {relief_hits}"
    );
}

#[test]
fn scanned_rock_outcrops_support_standing_and_block_cliffs() {
    let Some(lib) = scan::library() else {
        eprintln!("scanned_rock_outcrops test skipped: no S1 rock scan library");
        return;
    };

    // Flat 10 m ground inside a small synthetic elevation grid.
    let grid = Arc::new(ElevationGrid {
        meta: eo_data::ElevationMeta {
            version: eo_data::SF_ELEVATION_GRID_VERSION.into(),
            origin_x: -256.0,
            origin_z: -256.0,
            cell_size: 8.0,
            width: 64,
            height: 64,
            nodata: -32768,
        },
        lidar: vec![10.0; 64 * 64],
        topobathy: vec![-32768; 64 * 64],
        height_scale: 1.0,
    });

    let boulder_kind = &lib.kinds[BOULDER as usize];
    let boulder_scale = [2.0, 2.0, 2.0];
    let boulder_pos = [20.0, 10.0 - f64::from(boulder_kind.min[1]) * boulder_scale[1], 20.0];
    let boulder_piece = Piece {
        kind: BOULDER,
        pos: boulder_pos,
        rot: [0.0, 0.0, 0.0, 1.0],
        scale: boulder_scale,
        tint: [1.0; 3],
        wet: 0.0,
        source: Source::Hill,
    };
    let (_, boulder_hi) = scan::piece_world_bounds(&boulder_piece, boulder_kind);

    // Place a steep vertical rock face at z = 60 facing -z to block a walker moving +z.
    let face_kind = &lib.kinds[FACE_1 as usize];
    let face_scale = [2.0, 2.0, 2.0];
    let face_pos = [60.0, 10.0 - f64::from(face_kind.min[1]) * face_scale[1], 60.0];
    let face_piece = Piece {
        kind: FACE_1,
        pos: face_pos,
        rot: [0.0, 0.0, 0.0, 1.0],
        scale: face_scale,
        tint: [1.0; 3],
        wet: 0.0,
        source: Source::Hill,
    };

    // Also include a Role::Patch (`coast_rocks_05`) to verify clipped ground is excluded cleanly.
    let patch_piece = Piece {
        kind: COAST_ROCKS,
        pos: [-20.0, 10.0, -20.0],
        rot: [0.0, 0.0, 0.0, 1.0],
        scale: [1.5, 1.5, 1.5],
        tint: [1.0; 3],
        wet: 0.0,
        source: Source::Hill,
    };

    let placed = Arc::new(Placed {
        pieces: vec![boulder_piece, face_piece, patch_piece],
        claims: scan::Claims::default(),
    });
    let outcrops = Arc::new(OutcropColliders::new(lib.clone(), placed, None));
    assert!(outcrops.tile_count() >= 1);

    let inner: Arc<dyn GroundProvider> = Arc::new(ElevationGround(grid.clone()));
    let wg = Arc::new(WorldGround::new(inner, grid, None).with_outcrops(Some(outcrops)));
    let mut cw = CollisionWorld::new(wg, Arc::new(BuildingSet::empty()), 2);
    cw.load_blocking(DVec3::new(30.0, 10.0, 30.0), 180.0);

    // 1. Drop a character directly onto the boulder top: must land solidly on top of it!
    let boulder_cx = boulder_pos[0] + 0.5 * f64::from(boulder_kind.min[0] + boulder_kind.max[0]) * boulder_scale[0];
    let boulder_cz = boulder_pos[2] + 0.5 * f64::from(boulder_kind.min[2] + boulder_kind.max[2]) * boulder_scale[2];
    let mut climber = Player::new(DVec3::new(boulder_cx, boulder_hi[1] + 2.0, boulder_cz), 0.0);
    for _ in 0..180 {
        climber.fixed_step(&mut cw, &StepInput::default());
    }
    let feet = climber.character.feet();
    assert!(
        climber.character.grounded,
        "character dropped on boulder was not grounded: feet={feet:?}"
    );
    assert!(
        feet.y > 10.8,
        "character fell through boulder onto bare ground! feet.y={:.3}, boulder_hi={:.3}",
        feet.y,
        boulder_hi[1]
    );
    let top_hit = cw
        .raycast(DVec3::new(feet.x, boulder_hi[1] + 2.0, feet.z), DVec3::NEG_Y, 10.0, layer::WORLD | layer::STREET, None)
        .expect("boulder top hit");
    assert!(
        (feet.y - top_hit.point.y).abs() <= 0.15,
        "character feet {:.3} differed from boulder surface {:.3}",
        feet.y,
        top_hit.point.y
    );

    // 2. Walk horizontally into the steep rock face: collider must block passage!
    let (face_lo, face_hi) = scan::piece_world_bounds(&face_piece, face_kind);
    let mut walker = Player::new(DVec3::new(60.0, 10.0, face_lo[2] - 2.0), 0.0);
    for _ in 0..180 {
        walker.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
    }
    assert!(
        walker.character.feet().z < face_hi[2] + 0.25,
        "walker clipped cleanly through rock face! feet={:?}, face_z=[{:.2}, {:.2}]",
        walker.character.feet(),
        face_lo[2],
        face_hi[2]
    );
}

/// Multi-level synthetic terrain with:
/// - a 38 deg mountain slope along +z for x in [-40, 40],
/// - a sheer 6 m cliff wall at z = 60 for x in [80, 120],
/// - an underground tunnel deck at y = 0 with a 4 cm hairline seam at x = -100,
///   beneath overhead terrain at y = 12.
struct SteepAndSeamGround;

impl GroundProvider for SteepAndSeamGround {
    fn ground_y(&self, x: f64, z: f64) -> f64 {
        if x < -50.0 {
            return 12.0; // overhead terrain above the tunnel
        }
        if x > 60.0 {
            return if z >= 60.0 { 16.0 } else { 10.0 }; // sheer 6 m cliff
        }
        // Smooth 38 deg mountain slope (tan 38 deg ≈ 0.781) rising with z.
        let slope = 38.0_f64.to_radians().tan();
        (z * slope).clamp(-20.0, 60.0)
    }

    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        let (x0, z0) = key.origin();
        let (x1, z1) = (x0 + TILE_SIZE_M, z0 + TILE_SIZE_M);
        if x0 > -50.0 {
            return None;
        }
        // Tunnel floor at y = 0 split by a 4 cm hairline gap at x = -100.0.
        let mut s = SurfaceMesh::default();
        let quad = |ax: f64, bx: f64| {
            let a = [ax, 0.0, z0];
            let b = [ax, 0.0, z1];
            let c = [bx, 0.0, z1];
            let d = [bx, 0.0, z0];
            [[a, b, c], [a, c, d]]
        };
        let seam = -100.0;
        let gap = 0.02;
        if x0 < seam - gap {
            s.street.extend(quad(x0, x1.min(seam - gap)));
        }
        if x1 > seam + gap {
            s.street.extend(quad(x0.max(seam + gap), x1));
        }
        Some(s)
    }

    fn multi_level(&self) -> bool {
        true
    }
}

#[test]
fn steep_slopes_tunnel_seams_and_cliffs_have_zero_void_falls_or_kerb_jitter() {
    let mut cw = CollisionWorld::new(Arc::new(SteepAndSeamGround), Arc::new(BuildingSet::empty()), 2);
    cw.load_blocking(DVec3::new(0.0, 0.0, 0.0), 160.0);

    // 1. 38 deg mountain slope: walk uphill AND downhill with zero false kerb-lift hops.
    let mut hiker = Player::new(DVec3::new(0.0, cw.floor_y(0.0, 0.0) + 0.15, 0.0), 0.0);
    let mut grounded_ticks = 0usize;
    for _ in 0..180 {
        hiker.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        let f = hiker.character.feet();
        let g = cw.floor_y(f.x, f.z);
        assert!(f.y >= g - 0.20, "clipped under 38 deg slope uphill: feet={f:?}, floor={g:.3}");
        if hiker.character.grounded {
            grounded_ticks += 1;
        }
    }
    let summit_z = hiker.character.feet().z;
    assert!(summit_z > 4.0, "hiker failed to climb 38 deg mountain slope: z={summit_z:.2}");
    assert_eq!(hiker.character.kerb_steps, 0, "false kerb-lift hops on 38 deg mountain slope");
    assert!(grounded_ticks >= 150, "too many airborne jitter ticks uphill: {grounded_ticks}/180");

    // Walk back downhill on the 38 deg slope.
    let mut down_grounded = 0usize;
    for _ in 0..180 {
        hiker.fixed_step(&mut cw, &StepInput { move_y: -1.0, ..Default::default() });
        let f = hiker.character.feet();
        let g = cw.floor_y(f.x, f.z);
        assert!(f.y >= g - 0.25, "clipped under 38 deg slope downhill: feet={f:?}, floor={g:.3}");
        if hiker.character.grounded {
            down_grounded += 1;
        }
    }
    assert!(hiker.character.feet().z < summit_z - 3.0, "hiker failed to descend 38 deg slope");
    assert_eq!(hiker.character.kerb_steps, 0, "false kerb-lift hops descending 38 deg slope");
    assert!(down_grounded >= 150, "downhill jitter on 38 deg slope: {down_grounded}/180");

    // 2. Hairline 4 cm tunnel seam at x = -100 under overhead ground at y = 12:
    //    `floor_under` must bridge the seam to y = 0.0 (NEVER NEG_INFINITY and NEVER +12.0!).
    cw.load_blocking(DVec3::new(-100.0, 0.0, 0.0), 140.0);
    let seam_floor = cw.floor_under(-100.0, 0.0, 0.91);
    assert!(seam_floor.is_finite(), "floor_under returned non-finite {seam_floor} at tunnel seam!");
    assert!(
        seam_floor.abs() < 0.05,
        "floor_under failed to bridge tunnel seam to y=0.0 (got {seam_floor:.3})"
    );
    // Walk straight across the hairline seam at x = -100 (yaw = +pi/2 moves +x).
    let mut tunnel_walker = Player::new(DVec3::new(-103.0, 0.0, 0.0), std::f64::consts::FRAC_PI_2);
    for _ in 0..240 {
        tunnel_walker.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        let f = tunnel_walker.character.feet();
        assert!(f.y.abs() < 0.15, "tunnel walker fell or popped at seam: feet={f:?}");
    }
    assert!(tunnel_walker.character.feet().x > -98.0, "tunnel walker stuck at seam: {:?}", tunnel_walker.character.feet());

    // 3. Sheer 6 m cliff wall at z = 60, x = 100: walking into it must NOT teleport up or drop into void.
    cw.load_blocking(DVec3::new(100.0, 10.0, 56.0), 140.0);
    let mut cliff_walker = Player::new(DVec3::new(100.0, 10.0, 54.0), 0.0);
    for _ in 0..180 {
        cliff_walker.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        let f = cliff_walker.character.feet();
        assert!(f.y >= 9.75, "cliff walker fell into void: feet={f:?}");
        assert!(f.y <= 11.5, "cliff walker teleported up 6 m cliff wall: feet={f:?}");
    }
    // Also verify `floor_under` never returns NEG_INFINITY even when queried deep under bare terrain.
    let under_bare = cw.floor_under(0.0, 0.0, -5.0);
    assert!(
        under_bare.is_finite() && under_bare >= -LEVEL_REACH_M,
        "floor_under returned {under_bare} under bare terrain"
    );
}

#[test]
fn steep_nob_and_russian_hill_buildings_sit_flush_with_sidewalks() {
    let paths = DataPaths::discover().expect("discover repo");
    let city = eo_data::City::load(&paths).expect("load city");
    let elev = Arc::new(ElevationGrid::load(&paths).expect("load elevation"));
    let o = eo_street::StreetOptions::load().expect("street options");
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let sw = eo_street::StreetWorld::build(
        o,
        eo_street::StreetCity::load().expect("street city"),
        eo_street::Terrain { grid: elev, carpet_lift: lift },
        eo_street::BuildingIndex::new(rings.clone()),
    );

    // Steep hillside neighbourhoods: Nob Hill (Jones/California) and Russian Hill (Filbert/Hyde).
    let sites = [
        ("Nob Hill", 37.7916, -122.4136),
        ("Russian Hill", 37.8005, -122.4184),
    ];
    let mut checked = 0usize;
    for &(name, lat, lon) in &sites {
        let (cx, cz) = game_xz_from_lat_lon(lat, lon);
        for (i, ring) in rings.iter().enumerate() {
            if ring.len() < 3 {
                continue;
            }
            if (ring[0][0] - cx).hypot(ring[0][1] - cz) > 120.0 {
                continue;
            }
            let Some(front) = eo_street::grounding::record_edge(ring, 0) else {
                continue;
            };
            let floor = sw.street_front_floor(ring, Some(&front));
            let found = sw.foundation(ring, floor.y, sw.o.archetype_foundation_skirt_m);
            let m = eo_street::grounding::measure(&sw, ring, floor.y, found.bottom_y, Some(&front), floor.clamped);
            let front_gap = m.front_gap.expect("street front gap");
            assert!(
                front_gap.abs() <= 0.02,
                "{name} building {} front_gap={front_gap:.3} m (clamped={})",
                city.buildings[i].id,
                floor.clamped
            );
            assert!(
                m.float_gap <= 0.02,
                "{name} building {} floating wall float_gap={:.3} m",
                city.buildings[i].id,
                m.float_gap
            );
            checked += 1;
        }
    }
    assert!(checked >= 40, "expected >= 40 Nob/Russian Hill buildings checked, got {checked}");
}
