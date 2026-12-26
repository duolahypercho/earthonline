//! Generic highway, bridge, tunnel, and 3D vertical-transition Rapier driving
//! regressions (Hatchback, Sedan, 600 kg Delivery Van, plus 40 ft City Bus &
//! 20 ft Box Truck vertical clearance envelopes).

use std::sync::Arc;

use eo_data::{
    CaStandards, City, CityCounts, CityMeta, DataPaths, ElevationGrid, ElevationMeta, LatLon,
    MergeReport, Projection, Road,
};
use eo_player::routes::DrivePilot;
use eo_player::street_ground::StreetGround;
use eo_player::vehicle::{VehicleConfig, VehicleModel};
use eo_player::world::{
    BuildingSet, CollisionWorld, GroundProvider, LOAD_RADIUS_M, SurfaceMesh, TileKey, layer,
};
use eo_player::{Player, StepInput};
use eo_street::city::Segment;
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use eo_structures::streetscape_input::{
    BarrierKind, CorridorSectionSpec, GoreJoinSpec, GoreKind, SectionLane, SectionStation,
    build_funnel_mesh_with_standards,
};
use eo_structures::{ChainKind, StructureClass, StructureOptions, StructureWorld};
use glam::DVec3;

const CELL: f64 = 8.0;
const ORIGIN: f64 = -600.0;
const CELLS: usize = 150;

fn synth_grid(ground: &dyn Fn(f64, f64) -> f64) -> Arc<ElevationGrid> {
    let mut lidar = vec![0.0f32; CELLS * CELLS];
    for j in 0..CELLS {
        for i in 0..CELLS {
            let (x, z) = (
                ORIGIN + (i as f64 + 0.5) * CELL,
                ORIGIN + (j as f64 + 0.5) * CELL,
            );
            lidar[j * CELLS + i] = ground(x, z) as f32;
        }
    }
    let nodata = -32768;
    Arc::new(ElevationGrid {
        meta: ElevationMeta {
            version: "synthetic".into(),
            origin_x: ORIGIN,
            origin_z: ORIGIN,
            cell_size: CELL,
            width: CELLS,
            height: CELLS,
            nodata,
        },
        lidar,
        topobathy: vec![nodata as i16; CELLS * CELLS],
        height_scale: 1.0,
    })
}

fn push_way(
    segs: &mut Vec<Segment>,
    roads: &mut Vec<Road>,
    id: &str,
    highway: &str,
    width: f64,
    walk: f64,
    a: [f64; 2],
    b: [f64; 2],
    layer_id: i32,
    bridge: bool,
    tunnel: bool,
) {
    let separated = bridge || tunnel;
    let len = (b[0] - a[0]).hypot(b[1] - a[1]);
    let n = ((len / 40.0).ceil() as usize).max(1);
    let mut pts = Vec::with_capacity(n + 1);
    let mut pts64 = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = k as f64 / n as f64;
        let q = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        pts.push([q[0] as f32, q[1] as f32]);
        pts64.push(q);
    }
    for k in 0..n {
        segs.push(Segment {
            key: Some(format!("sf-street-{id}:{k}")),
            id: format!("sf-seg-{id}-{k}"),
            street_name: format!("Way {id}"),
            street_id: Some(format!("sf-street-{id}")),
            highway: highway.into(),
            width,
            lanes: Some(2.0),
            oneway: "both".into(),
            sidewalk_w: Some(walk),
            sidewalk_left: Some(walk),
            sidewalk_right: Some(walk),
            points: vec![pts64[k], pts64[k + 1]],
            separated,
            lane_layout: None,
            parking: [0.0; 2],
            cycle: [0.0; 2],
            cycle_kerbside: [false; 2],
            cycle_buffer: [0.0; 2],
            shoulder: [0.0; 2],
            median: 0.0,
            street_type: None,
            maxspeed_kmh: None,
            maxspeed: String::new(),
            right_of_way: None,
            pedestrian_eligible: true,
        });
    }
    roads.push(Road {
        id: id.into(),
        name: format!("Way {id}"),
        highway: highway.into(),
        lanes: 2,
        maxspeed: String::new(),
        bridge,
        tunnel,
        layer: layer_id,
        points: pts,
        points64: pts64,
    });
}

fn synth_ground(
    segs: Vec<Segment>,
    roads: Vec<Road>,
    terrain: &dyn Fn(f64, f64) -> f64,
    opts: StructureOptions,
) -> Arc<StreetGround> {
    let paths = DataPaths::discover().expect("repository");
    let ca = CaStandards::load(&paths).expect("standards");
    let o = StreetOptions::load().expect("street options");
    let lift = o.open_ground_lift;
    let grid = synth_grid(terrain);
    let sc = StreetCity {
        segments: segs,
        intersections: vec![],
        crossings: vec![],
        crossing_nodes: vec![],
        continental: vec![],
    };
    let streets = Arc::new(StreetWorld::build(
        o,
        sc,
        Terrain {
            grid,
            carpet_lift: lift,
        },
        BuildingIndex::new(vec![]),
    ));
    let city = City {
        meta: CityMeta {
            center: LatLon { lat: 0.0, lon: 0.0 },
            projection: Projection {
                meters_per_degree_lat: 111_000.0,
                meters_per_degree_lon: 111_000.0,
                axes: "+x east, +z south".into(),
            },
            counts: CityCounts {
                roads: roads.len(),
                detail_buildings: 0,
                coarse_buildings: 0,
                signals: 0,
            },
            street_design: None,
        },
        buildings: vec![],
        roads,
        signals: 0,
        merge: MergeReport::default(),
        ground_plan: None,
    };
    let sw = Arc::new(
        StructureWorld::build(&streets, &city, &ca, eo_landmarks::LandmarksJs::get(), opts)
            .expect("synthetic structures"),
    );
    if !sw.is_empty() {
        let s = sw.clone();
        streets.set_ground_cut(Arc::new(move |x, z| s.terrain_cut_at(x, z).map(|c| c.floor)));
    }
    Arc::new(StreetGround::new(streets, Some(sw)))
}

struct StaticMeshGround {
    mesh: SurfaceMesh,
    base_y: f64,
}

impl GroundProvider for StaticMeshGround {
    fn ground_y(&self, _x: f64, _z: f64) -> f64 {
        self.base_y
    }
    fn multi_level(&self) -> bool {
        true
    }
    fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
        // Place the synthetic test funnel inside tiles around the origin.
        if key.x.abs() <= 2 && key.z.abs() <= 2 {
            Some(self.mesh.clone())
        } else {
            None
        }
    }
}

fn drive_course(
    ground: Arc<dyn GroundProvider>,
    start: DVec3,
    path: Vec<[f64; 2]>,
    speed_mps: f64,
    config: VehicleConfig,
    max_ticks: usize,
) -> (usize, usize, f64, DVec3) {
    let mut world = CollisionWorld::new(ground, Arc::new(BuildingSet::empty()), 2);
    world.load_blocking(start, LOAD_RADIUS_M);
    let yaw = (path[1][0] - path[0][0]).atan2(path[1][1] - path[0][1]);
    let mut player = Player::new(start + DVec3::Y * 0.3, yaw);
    player.spawn_config = config;
    let car = player.spawn_vehicle_below(&mut world, start + DVec3::Y * 0.4, yaw);
    player.enter_vehicle(car);
    for _ in 0..90 {
        player.fixed_step(
            &mut world,
            &StepInput {
                handbrake: true,
                ..Default::default()
            },
        );
    }
    let mut pilot = DrivePilot::new(path, speed_mps);
    let mut ticks = 0usize;
    let mut airborne = 0usize;
    let mut max_err = 0.0f64;
    while !pilot.done() && ticks < max_ticks {
        let p = player.position(&world);
        world.ensure_step_tiles(p);
        let input = pilot.input(&player, &world);
        player.fixed_step(&mut world, &input);
        ticks += 1;
        let v = &player.vehicles[car];
        let d = v.datum(&world);
        if v.wheels_in_contact() == 0 {
            airborne += 1;
        }
        if let Some(hit) = world.raycast(d + DVec3::Y * 0.7, DVec3::NEG_Y, 1.8, layer::STREET, None) {
            max_err = max_err.max((hit.point.y - d.y).abs());
        }
    }
    let end = player.vehicles[car].datum(&world);
    (ticks, airborne, max_err, end)
}

/// Case 5 driving regression: asymmetric 3-lane -> 8-lane toll-plaza width taper
/// funnel over a crest and dip with welded carriageway normals, driven by
/// Hatchback, Sedan, and 600 kg Delivery Van.
#[test]
fn funnel_taper_crest_dip_rapier_drive() {
    let paths = DataPaths::discover().expect("repository");
    let ca = CaStandards::load(&paths).expect("standards");
    let req_freeway = ca.metric("structure-vertical-clearance-freeway").unwrap();

    let narrow = SectionStation {
        s_m: 0.0,
        half_left_m: 6.0,
        half_right_m: 6.0,
        crown_m: 0.08,
        cross_fall: 0.0,
        lanes: vec![
            SectionLane { lane_id: 1, lateral_center_m: -3.6, width_m: 3.6, dir: 1, role: 0 },
            SectionLane { lane_id: 2, lateral_center_m: 0.0, width_m: 3.6, dir: 1, role: 0 },
            SectionLane { lane_id: 3, lateral_center_m: 3.6, width_m: 3.6, dir: 1, role: 0 },
        ],
        shoulder_left_m: 0.4,
        shoulder_right_m: 0.4,
        barrier_left: BarrierKind::ConcreteBarrier,
        barrier_right: BarrierKind::ConcreteBarrier,
        walkway_left_m: 0.0,
        walkway_right_m: 0.0,
        min_headroom_m: req_freeway,
        max_bank_slope: 0.5,
    };
    let wide = SectionStation {
        s_m: 140.0,
        half_left_m: 16.0,
        half_right_m: 12.0,
        crown_m: 0.14,
        cross_fall: 0.012,
        ..narrow.clone()
    };
    let spec = CorridorSectionSpec {
        way_id: "funnel-1".into(),
        corridor_id: 1,
        level_id: 1,
        regime: eo_structures::streetscape_input::StructureRegime::Deck,
        driving_side_sign: 1,
        stations: vec![narrow, wide.clone()],
    };
    let gore = GoreJoinSpec {
        node_id: 1,
        level_id: 1,
        major_way: "funnel-1".into(),
        minor_way: "funnel-2".into(),
        kind: GoreKind::TollFunnel,
        gore_nose_xz: [0.0, 20.0],
        taper_start_s: 0.0,
        taper_end_s: 140.0,
        shared_seam_y: Some(10.0),
        abutment_cross_profile: wide.abutment_profile(7),
    };
    let centerline: Vec<[f64; 3]> = (0..=70)
        .map(|i| {
            let s = i as f64 * 2.0;
            let y = 10.0 + 1.2 * (s * std::f64::consts::TAU / 140.0).sin();
            [0.0, y, s]
        })
        .collect();
    let mesh = build_funnel_mesh_with_standards(&spec, Some(&gore), &centerline, &ca, 8)
        .expect("funnel mesh");

    let mut surf = SurfaceMesh::default();
    for tri in mesh.indices.chunks_exact(3) {
        let pts = [tri[0], tri[1], tri[2]].map(|i| {
            let p = mesh.positions[i as usize];
            [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
        });
        if mesh.classes[tri[0] as usize] == StructureClass::DeckSurface as u8 {
            surf.street.push(pts);
        } else if mesh.classes[tri[0] as usize] == StructureClass::Concrete as u8 {
            surf.barrier.push(pts);
        }
    }
    let ground: Arc<dyn GroundProvider> = Arc::new(StaticMeshGround {
        mesh: surf,
        base_y: 0.0,
    });
    // Drive slightly off-center (+2.0 m lateral) across the flaring apron crest & dip.
    let path: Vec<[f64; 2]> = (2..=68)
        .map(|i| {
            let s = i as f64 * 2.0;
            [2.0 * (s / 140.0), s]
        })
        .collect();

    for (name, config) in [
        ("hatchback", VehicleConfig { model: VehicleModel::Hatchback, ..Default::default() }),
        ("sedan", VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }),
        (
            "van_600kg",
            VehicleConfig {
                model: VehicleModel::DeliveryVan,
                occupants_kg: 80,
                cargo_kg: 600,
                ..Default::default()
            },
        ),
    ] {
        let start = DVec3::new(path[0][0], 10.3, path[0][1]);
        let (ticks, airborne, max_err, end) =
            drive_course(ground.clone(), start, path.clone(), 14.0, config, 60 * 25);
        assert!(
            end.z >= 115.0,
            "{name} failed to finish toll funnel crest/dip drive (stopped at z={:.1} in {ticks} ticks)",
            end.z
        );
        assert_eq!(airborne, 0, "{name} went airborne ({airborne} ticks) over welded funnel crest");
        assert!(
            max_err < 0.20,
            "{name} wheel-datum error {max_err:.3} m exceeded tolerance on toll funnel"
        );
    }
}

/// Cases 2, 3, and 4 Rapier driving regressions:
/// - Direct Bridge <-> Tunnel portal handoff drive + 40 ft bus & 20 ft box truck
///   vertical raycast clearance throughout the bore.
/// - 3-level stacked crossing isolation drive on both Level 1 and Level 2 decks.
#[test]
fn bridge_tunnel_handoff_and_stacked_crossing_rapier_drive() {
    let paths = DataPaths::discover().expect("repository");
    let ca = CaStandards::load(&paths).expect("standards");
    let req_freeway = ca.metric("structure-vertical-clearance-freeway").unwrap();
    let req_local = ca.metric("structure-vertical-clearance-local").unwrap();

    // 1. Direct Bridge <-> Tunnel portal handoff drive.
    {
        let mut segs = vec![];
        let mut roads = vec![];
        push_way(&mut segs, &mut roads, "500", "motorway", 12.0, 0.0, [0.0, -320.0], [0.0, -180.0], 0, false, false);
        push_way(&mut segs, &mut roads, "501", "motorway", 12.0, 0.0, [0.0, -180.0], [0.0, 0.0], 1, true, false);
        push_way(&mut segs, &mut roads, "502", "motorway", 12.0, 0.0, [0.0, 0.0], [0.0, 220.0], -1, false, true);
        push_way(&mut segs, &mut roads, "503", "motorway", 12.0, 0.0, [0.0, 220.0], [0.0, 360.0], 0, false, false);

        let cliff = |_x: f64, z: f64| -> f64 {
            if z < -150.0 {
                10.0
            } else if z < 0.0 {
                let t = ((z + 150.0) / 150.0).clamp(0.0, 1.0);
                10.0 * (1.0 - (t * std::f64::consts::PI).sin())
            } else if z < 190.0 {
                let ramp = (z / 8.0).clamp(0.0, 1.0);
                let taper = ((190.0 - z) / 25.0).clamp(0.0, 1.0);
                10.0 + 28.0 * ramp * taper
            } else {
                10.0
            }
        };
        let ground = synth_ground(segs, roads, &cliff, StructureOptions { tunnels: true });
        let sw = ground.decks().expect("structures");
        let bridge = sw.chains().iter().find(|c| c.ways().contains(&"501")).unwrap();
        let tunnel = sw.chains().iter().find(|c| c.ways().contains(&"502")).unwrap();

        // Check Rapier vertical clearance along the entire tunnel bore for both
        // 40 ft city bus (3.35 m H x 2.59 m W) and 20 ft box truck (3.66 m H x 2.44 m W).
        let mut check_world = CollisionWorld::new(ground.clone(), Arc::new(BuildingSet::empty()), 2);
        let solid = layer::WORLD | layer::STREET;
        for z_i in 0..=16 {
            let z = 10.0 + z_i as f64 * 10.0;
            let y = tunnel.y_at(z);
            check_world.load_blocking(DVec3::new(0.0, y, z), LOAD_RADIUS_M);
            for lat in [-3.5, 0.0, 3.5] {
                let floor = check_world
                    .raycast(DVec3::new(lat, y + 0.6, z), DVec3::NEG_Y, 1.5, layer::STREET, None)
                    .unwrap_or_else(|| panic!("missing tunnel floor at ({lat}, {z})"));
                if let Some(ceil) = check_world.raycast(
                    floor.point + DVec3::Y * 0.2,
                    DVec3::Y,
                    12.0,
                    solid,
                    None,
                ) {
                    let clear = ceil.point.y - floor.point.y;
                    assert!(
                        clear >= 3.66,
                        "tunnel bore at ({lat}, {z}) headroom {clear:.2} m fails 20 ft box truck (3.66 m) / 40 ft bus (3.35 m)"
                    );
                }
            }
        }

        // Drive Sedan and 600 kg Van from bridge (z = -60) straight across the
        // z = 0 portal threshold deep into the tunnel bore (z = +100).
        let path: Vec<[f64; 2]> = (-15..=28).map(|i| [0.0, i as f64 * 4.0]).collect();
        let start_y = bridge.y_at(bridge.length() - 60.0);
        for (name, cfg) in [
            ("sedan", VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }),
            (
                "van_600kg",
                VehicleConfig {
                    model: VehicleModel::DeliveryVan,
                    occupants_kg: 80,
                    cargo_kg: 600,
                    ..Default::default()
                },
            ),
        ] {
            let (ticks, airborne, max_err, end) = drive_course(
                ground.clone(),
                DVec3::new(0.0, start_y, -60.0),
                path.clone(),
                15.0,
                cfg,
                60 * 25,
            );
            assert!(
                end.z >= 90.0,
                "{name} blocked at bridge-to-tunnel portal handoff (reached z={:.1} in {ticks} ticks)",
                end.z
            );
            assert_eq!(airborne, 0, "{name} went airborne across bridge-to-tunnel handoff");
            assert!(
                max_err < 0.25,
                "{name} vertical jolt {max_err:.3} m across bridge-to-tunnel handoff"
            );
        }
    }

    // 2. Stacked 3-level crossing isolation drive (Level 1 + Level 2 over Level 0).
    {
        let mut segs = vec![];
        let mut roads = vec![];
        push_way(&mut segs, &mut roads, "600", "primary", 12.0, 3.5, [-260.0, 0.0], [260.0, 0.0], 0, false, false);
        push_way(&mut segs, &mut roads, "601", "motorway", 10.0, 0.0, [0.0, -340.0], [0.0, -180.0], 0, false, false);
        push_way(&mut segs, &mut roads, "602", "motorway", 10.0, 0.0, [0.0, -180.0], [0.0, 180.0], 1, true, false);
        push_way(&mut segs, &mut roads, "603", "motorway", 10.0, 0.0, [0.0, 180.0], [0.0, 340.0], 0, false, false);
        push_way(&mut segs, &mut roads, "611", "motorway", 10.0, 0.0, [-420.0, -420.0], [-280.0, -280.0], 0, false, false);
        push_way(&mut segs, &mut roads, "612", "motorway", 10.0, 0.0, [-280.0, -280.0], [280.0, 280.0], 2, true, false);
        push_way(&mut segs, &mut roads, "613", "motorway", 10.0, 0.0, [280.0, 280.0], [420.0, 420.0], 0, false, false);

        let ground = synth_ground(segs, roads, &|_, _| 0.0, StructureOptions::default());
        let sw = ground.decks().expect("structures");
        let envs = sw.level_envelopes_at(0.0, 0.0);
        assert_eq!(envs.len(), 2);
        let y1 = envs[0].deck_y;

        // Verify Rapier raycast clearance from Level 0 -> Level 1 soffit and Level 1 -> Level 2 soffit.
        let mut cw = CollisionWorld::new(ground.clone(), Arc::new(BuildingSet::empty()), 2);
        cw.load_blocking(DVec3::new(0.0, y1, 0.0), LOAD_RADIUS_M);
        let solid = layer::WORLD | layer::STREET;
        let l0_floor = cw.raycast(DVec3::new(0.0, 1.0, 0.0), DVec3::NEG_Y, 2.0, layer::STREET, None).unwrap();
        let l1_soffit = cw.raycast(l0_floor.point + DVec3::Y * 0.2, DVec3::Y, 25.0, solid, None).unwrap();
        assert!(
            l1_soffit.point.y - l0_floor.point.y >= req_local - 0.1,
            "Level 0->1 clearance {:.2} m < local standard {:.2} m",
            l1_soffit.point.y - l0_floor.point.y, req_local
        );
        let l1_floor = cw.raycast(DVec3::new(0.0, y1 + 0.6, 0.0), DVec3::NEG_Y, 1.5, layer::STREET, None).unwrap();
        let l2_soffit = cw.raycast(l1_floor.point + DVec3::Y * 0.2, DVec3::Y, 25.0, solid, None).unwrap();
        assert!(
            l2_soffit.point.y - l1_floor.point.y >= req_freeway - 0.1,
            "Level 1->2 clearance {:.2} m < freeway standard {:.2} m",
            l2_soffit.point.y - l1_floor.point.y, req_freeway
        );

        // Drive Sedan on Level 1 through (0, 0) — must stay strictly on Level 1.
        let l1_chain = sw.chains().iter().find(|c| c.ways().contains(&"602")).unwrap();
        let l1_path: Vec<[f64; 2]> = (-12..=15).map(|i| [0.0, i as f64 * 4.0]).collect();
        let l1_start_y = l1_chain.y_at(l1_chain.project(0.0, -48.0).0);
        let (_, air1, _, end1) = drive_course(
            ground.clone(),
            DVec3::new(0.0, l1_start_y, -48.0),
            l1_path,
            14.0,
            VehicleConfig::default(),
            60 * 20,
        );
        assert_eq!(air1, 0, "Level 1 car went airborne");
        assert!(end1.z >= 40.0 && (end1.y - y1).abs() < 2.5, "Level 1 car left its level: {end1:?}");

        // Drive 600 kg Van on Level 2 through (0, 0) — must stay strictly on Level 2.
        let l2_chain = sw.chains().iter().find(|c| c.ways().contains(&"612")).unwrap();
        let l2_path: Vec<[f64; 2]> = (-12..=15).map(|i| [i as f64 * 3.0, i as f64 * 3.0]).collect();
        let l2_start_y = l2_chain.y_at(l2_chain.project(-36.0, -36.0).0);
        let (_, air2, _, end2) = drive_course(
            ground.clone(),
            DVec3::new(-36.0, l2_start_y, -36.0),
            l2_path,
            14.0,
            VehicleConfig {
                model: VehicleModel::DeliveryVan,
                occupants_kg: 80,
                cargo_kg: 600,
                ..Default::default()
            },
            60 * 20,
        );
        assert_eq!(air2, 0, "Level 2 van went airborne");
        assert!(end2.x >= 30.0 && end2.y > y1 + 4.0, "Level 2 van dropped to lower level: {end2:?}");
    }
}

/// Citywide verification: every built city tunnel clears the 40 ft city bus
/// (3.35 m H x 2.59 m W) & 20 ft box truck (3.66 m H x 2.44 m W) envelopes,
/// and `StructureWorld::traffic_deck_surfaces()` exports contiguous `DeckRibbon`s
/// for all built decks, ramps, and tunnels.
#[test]
fn citywide_tunnel_headroom_and_deck_ribbons() {
    let paths = DataPaths::discover().expect("repository");
    let city = City::load(&paths).expect("city");
    let elevation = Arc::new(ElevationGrid::load(&paths).expect("elevation"));
    let ground = StreetGround::build_joined(
        &city,
        elevation,
        Some(StructureOptions { tunnels: true }),
    )
    .expect("joined city ground");
    let sw = ground.decks().expect("structures");

    // 1. All built city tunnels must clear 40 ft city bus (3.35 m x 2.59 m)
    //    and 20 ft box truck (3.66 m x 2.44 m).
    let bus_audits = sw.audit_tunnel_headroom(3.35, 2.59);
    let truck_audits = sw.audit_tunnel_headroom(3.66, 2.44);
    assert!(!bus_audits.is_empty(), "expected built city tunnels");
    for a in truck_audits.iter().filter(|a| a.min_headroom_m < 4.2) {
        println!("low bore: chain {} way {}: {:.3} m at s={:.1}, u={:.2}", a.chain_id, a.way, a.min_headroom_m, a.worst_s, a.worst_u);
    }
    for a in &bus_audits {
        assert!(
            a.clears_vehicle,
            "40 ft city bus failed headroom in city tunnel chain {} (way {}): min {:.2} m at s={:.1}, u={:.2}",
            a.chain_id, a.way, a.min_headroom_m, a.worst_s, a.worst_u
        );
    }
    for a in &truck_audits {
        assert!(
            a.clears_vehicle,
            "20 ft box truck failed headroom in city tunnel chain {} (way {}): min {:.2} m at s={:.1}, u={:.2}",
            a.chain_id, a.way, a.min_headroom_m, a.worst_s, a.worst_u
        );
    }

    // 2. Generic all-deck TrafficDeckSurface + DeckRibbon export covers built
    //    bridges/viaducts AND tunnels citywide.
    let surfaces = sw.traffic_deck_surfaces();
    let deck_count = surfaces.iter().filter(|s| s.kind == ChainKind::Deck).count();
    let tunnel_count = surfaces.iter().filter(|s| s.kind == ChainKind::Tunnel).count();
    let with_ribbon = surfaces.iter().filter(|s| s.ribbon.is_some()).count();
    assert!(deck_count > 50, "expected citywide DeckTrafficSurface exports for built decks, got {deck_count}");
    assert!(tunnel_count > 0, "expected DeckTrafficSurface exports for built tunnels");
    assert!(with_ribbon > 50, "expected contiguous DeckRibbon exports across built decks, got {with_ribbon}");
    for s in &surfaces {
        if let Some(r) = &s.ribbon {
            assert!(r.columns >= 3, "way {} ribbon columns < 3", s.way);
            assert!(
                r.runs.iter().all(|run| run.len() >= 2 * r.columns),
                "way {} ribbon has malformed run",
                s.way
            );
        }
    }
}
