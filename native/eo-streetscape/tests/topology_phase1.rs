//! Wave 2A (`topo-network`) integration tests verifying:
//! 1. All 5 true cul-de-sac / non-merge preservation guards (`#6` §3):
//!    - Explicit `cul_de_sac` / `noexit` 3.0 m from cross street
//!    - Building-separated residential court (3.5 m across a building footprint)
//!    - Hillside cliff dead end (3.5 m horizontal, 8.0 m vertical drop)
//!    - Cross-modal boundaries (`motorway_link` <-> `residential`, `residential` <-> `footway`)
//!    - Parallel frontage road / alley (`dot(approach_dir, to_target) < 0.25`)
//! 2. Safe auto-merge closing converging `DeadEnd -> carriageway` kerb gaps (`<= 4.5 m`)
//!    and facing `deg1-to-deg1` pairs (`<= 6.0 m`), plus `--no-auto-merge` kill switch and
//!    Step 3b interior divided-boulevard T-anchor reconnection.
//! 3. Generalized `LevelSeam` welding (`|y_upper - y_lower| <= 0.01 m`):
//!    - 3+-leg ground junctions (Rincon I-80 / Presidio Pkwy style)
//!    - Mid-block T-touchdowns & `L-1 <-> L0` tunnel portals (while never false-welding
//!      a residential ground dead-end under an elevated mid-span viaduct!)
//!    - Multi-level `L3 <-> L2 <-> L1 <-> L0` chains
//!    - Real SF Octavia Blvd, Bayshore US-101, and Rincon I-80 sites
//! 4. Tile-origin-invariant `corridor.id` across shifted halos & Phase I/II `CityStreetTopology`
//!    with `build_tile_from_topology` and planar half-edge `corridor_enclosed_sides`.
//! 5. `SlipLaneTriangle` (pork-chop), `DivergingDiamond` (DDI), and `MergeGore` vs `DivergeGore`
//!    handoff preservation.
//! 6. S0 `SourceWay::apply_osm_tags` and `SourceNetwork::from_sf_bundle` on real `public/data/sf/`.

use eo_data::standards::Rulebook;
use eo_data::street_contract::{BikeSeparationKind, RoundaboutKind};
use eo_streetscape::heights::{ElevationSampler, FlatElevation, GridElevationSampler};
use eo_streetscape::ingest::{
    CurbZoneKind, GlobalFrame, LaneRoleHint, ParkingSideHint, PlacementHint, RailwayKind,
    SourceNetwork, SourceOneway, SourceWay,
};
use eo_streetscape::network::{
    JunctionKind, LevelSeamKind, clean_network_full, compute_planar_enclosed_sides,
};
use eo_streetscape::structures_handoff::GoreKind;
use eo_streetscape::validate::validate_world;
use eo_streetscape::{StreetscapeBuildOptions, StreetscapeWorld};
use std::collections::{HashMap, HashSet};

fn sf_net(name: &str) -> SourceNetwork {
    SourceNetwork::empty(name, "us-ca-sf", GlobalFrame::at_lat_lon(37.778, -122.4194, 1.0))
}

/// Steep step-cliff terrain: flat `y = 10.0` for `x < 0.0`, sudden 8.0 m drop to `y = 2.0` for `x >= 0.0`.
#[derive(Clone, Copy, Debug)]
struct CliffTerrain {
    cliff_x: f64,
    high_y: f64,
    low_y: f64,
}

impl ElevationSampler for CliffTerrain {
    fn sample_ground(&self, x: f64, _z: f64) -> f64 {
        if x < self.cliff_x {
            self.high_y
        } else {
            self.low_y
        }
    }
}

/// Assert every `LevelSeam` in a solved `StreetscapeWorld` welds `|y_upper - y_lower| <= 0.01 m`.
fn assert_all_level_seams_welded(label: &str, world: &StreetscapeWorld) {
    for seam in &world.network.level_seams {
        let y_upper_cl = world.heights.cluster_datums[seam.upper_cluster_idx];
        let y_lower_cl = world.heights.cluster_datums[seam.lower_cluster_idx];
        let dy_cl = (y_upper_cl - y_lower_cl).abs();
        assert!(
            dy_cl <= 0.01,
            "{label}: seam {} ({:?}, L{}<->L{}) cluster datum step {:.4} m > 0.01 m",
            seam.id,
            seam.kind,
            seam.upper_level,
            seam.lower_level,
            dy_cl
        );

        let prof_u = &world.heights.profiles[seam.upper_corridor_idx];
        let y_u = if seam.upper_at_start {
            *prof_u.datums_y.first().unwrap()
        } else {
            *prof_u.datums_y.last().unwrap()
        };
        let prof_l = &world.heights.profiles[seam.lower_corridor_idx];
        let y_l = if seam.lower_at_start {
            *prof_l.datums_y.first().unwrap()
        } else {
            *prof_l.datums_y.last().unwrap()
        };
        // Check against the welded anchor cluster datum (for 3+-leg trimmed ground junctions,
        // `y_upper` meets the ground junction center datum `y_lower_cl`, while for 1- or 2-leg
        // transitions both corridor profile endpoints meet directly!).
        let anchor_y = world.heights.cluster_datums[seam.cluster_idx];
        let dy_u = (y_u - anchor_y).abs();
        let dy_l = (y_l - anchor_y).abs();
        let lower_legs = world.network.clusters[seam.lower_cluster_idx].legs.len();
        assert!(
            dy_u <= 0.01,
            "{label}: seam {} upper profile end y={y_u:.3} differs from anchor_y={anchor_y:.3} by {dy_u:.4} m",
            seam.id
        );
        if lower_legs <= 2 {
            assert!(
                dy_l <= 0.01 && (y_u - y_l).abs() <= 0.01,
                "{label}: seam {} lower profile end y={y_l:.3} vs upper y={y_u:.3} (dy={:.4} m)",
                seam.id,
                (y_u - y_l).abs()
            );
        }
    }
}

// ============================================================================
// 1. All 5 True Cul-de-Sac / Non-Merge Preservation Tests (`#6` §3)
// ============================================================================

#[test]
fn preserves_explicit_cul_de_sac_and_noexit_near_cross_street() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("preserve-culdesac-noexit");
    // Cross street along x = 0
    src.ways
        .push(SourceWay::simple("cross", "Cross St", "residential", vec![[0.0, -50.0], [0.0, 50.0]]));
    // Explicit cul_de_sac ending 3.0 m away from cross street
    let mut cul = SourceWay::simple("cul", "Maple Ct", "residential", vec![[-45.0, -15.0], [-3.0, -15.0]]);
    cul.cul_de_sac = true;
    src.ways.push(cul);
    // Explicit noexit ending 3.0 m away from cross street
    let mut noex = SourceWay::simple("noex", "Dead Alley", "residential", vec![[-45.0, 15.0], [-3.0, 15.0]]);
    noex.noexit = true;
    src.ways.push(noex);

    let net = clean_network_full(&src, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), true).unwrap();
    assert_eq!(net.auto_merged_gaps, 0, "explicit cul_de_sac / noexit must NEVER auto-merge");
    // Cross street must remain unsplit (1 corridor) and cul/noex must keep their terminal clusters!
    assert_eq!(net.corridors.len(), 3);
    assert!(
        net.clusters.iter().any(|cl| cl.kind == JunctionKind::CulDeSac && cl.legs.len() == 1),
        "cul_de_sac must stay CulDeSac"
    );
    let noex_ci = net.corridors.iter().position(|c| c.source_way_ids.contains(&"noex".to_string())).unwrap();
    let noex_end_cl = &net.clusters[net.corridors[noex_ci].end_cluster];
    assert_eq!(noex_end_cl.kind, JunctionKind::DeadEnd, "noexit must stay DeadEnd");
    assert_eq!(noex_end_cl.legs.len(), 1);
}

#[test]
fn preserves_building_separated_residential_court() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("preserve-building-occluded");
    // Main street along x = 0 (half-width ~3.3 m, kerb at x = -3.3)
    src.ways
        .push(SourceWay::simple("main", "Valencia St", "residential", vec![[0.0, -50.0], [0.0, 50.0]]));
    // Residential court stopping at x = -6.8 (3.5 m outside kerb of main street), converging toward main
    src.ways
        .push(SourceWay::simple("court", "Hillside Ct", "residential", vec![[-50.0, 0.0], [-6.8, 0.0]]));
    // Building footprint sitting squarely between x = -6.0 and x = -4.0!
    src.buildings.push(vec![
        [-6.0, -8.0],
        [-4.0, -8.0],
        [-4.0, 8.0],
        [-6.0, 8.0],
    ]);

    let net = clean_network_full(&src, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), true).unwrap();
    assert_eq!(net.auto_merged_gaps, 0, "building-occluded dead end must NEVER merge");
    assert_eq!(net.corridors.len(), 2);
    let court_ci = net.corridors.iter().position(|c| c.source_way_ids.contains(&"court".to_string())).unwrap();
    assert_eq!(net.clusters[net.corridors[court_ci].end_cluster].kind, JunctionKind::DeadEnd);
}

#[test]
fn preserves_hillside_cliff_dead_end() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("preserve-hillside-cliff");
    // Lower street along x = 0.0 at y = 2.0 m
    src.ways
        .push(SourceWay::simple("lower", "Taylor St", "residential", vec![[0.0, -50.0], [0.0, 50.0]]));
    // Upper Russian Hill dead end stopping at x = -3.5 m at y = 10.0 m (8.0 m cliff drop over 3.5 m!)
    src.ways
        .push(SourceWay::simple("upper", "Macondray Ln", "residential", vec![[-45.0, 0.0], [-3.5, 0.0]]));

    let cliff = CliffTerrain {
        cliff_x: -1.5,
        high_y: 10.0,
        low_y: 2.0,
    };
    let net = clean_network_full(&src, &rb, Some(&cliff), &HashSet::new(), true).unwrap();
    assert_eq!(net.auto_merged_gaps, 0, "hillside cliff (8 m drop over 3.5 m) must NEVER merge");
    assert_eq!(net.corridors.len(), 2);
    let upper_ci = net.corridors.iter().position(|c| c.source_way_ids.contains(&"upper".to_string())).unwrap();
    assert_eq!(net.clusters[net.corridors[upper_ci].end_cluster].kind, JunctionKind::DeadEnd);
}

#[test]
fn preserves_cross_modal_boundaries() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("preserve-cross-modal");
    // Case A: motorway_link 3.0 m from residential
    src.ways
        .push(SourceWay::simple("res1", "Residential Ave", "residential", vec![[0.0, -50.0], [0.0, 50.0]]));
    let mut ramp = SourceWay::simple("mwl", "Freeway Ramp", "motorway_link", vec![[-50.0, 0.0], [-3.0, 0.0]]);
    ramp.oneway = SourceOneway::Forward;
    src.ways.push(ramp);

    // Case B: residential 2.0 m from footway (well separated in x so independent of Case A)
    src.ways
        .push(SourceWay::simple("res2", "Oak St", "residential", vec![[100.0, 0.0], [148.0, 0.0]]));
    src.ways
        .push(SourceWay::simple("fw", "Park Path", "footway", vec![[150.0, -40.0], [150.0, 40.0]]));

    let net = clean_network_full(&src, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), true).unwrap();
    assert_eq!(net.auto_merged_gaps, 0, "cross-modal motorway_link<->residential and residential<->footway must NEVER merge");
    let mwl_ci = net.corridors.iter().position(|c| c.source_way_ids.contains(&"mwl".to_string())).unwrap();
    assert_eq!(net.clusters[net.corridors[mwl_ci].end_cluster].legs.len(), 1);
    let res2_ci = net.corridors.iter().position(|c| c.source_way_ids.contains(&"res2".to_string())).unwrap();
    assert_eq!(net.clusters[net.corridors[res2_ci].end_cluster].legs.len(), 1);
}

#[test]
fn preserves_parallel_frontage_road_and_alley() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("preserve-parallel-frontage");
    // Main road running east-west along z = 0
    src.ways
        .push(SourceWay::simple("main", "Arterial Blvd", "secondary", vec![[-60.0, 0.0], [60.0, 0.0]]));
    // Parallel frontage road running east-west at z = 7.5 (3 m outside kerb, dot(approach, to_target) == 0.0 < 0.25!)
    src.ways
        .push(SourceWay::simple("frontage", "Frontage Rd", "residential", vec![[-40.0, 7.5], [20.0, 7.5]]));
    // Also a parallel alley ending at x = 60, z = 3.0 right beside main's end (dot == 0.0)
    src.ways
        .push(SourceWay::simple("alley", "Side Alley", "service", vec![[30.0, 3.0], [60.0, 3.0]]));

    let net = clean_network_full(&src, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), true).unwrap();
    assert_eq!(net.auto_merged_gaps, 0, "parallel frontage road / alley (dot < 0.25) must NEVER merge");
    for wid in ["frontage", "alley"] {
        let ci = net.corridors.iter().position(|c| c.source_way_ids.contains(&wid.to_string())).unwrap();
        assert_eq!(net.clusters[net.corridors[ci].end_cluster].kind, JunctionKind::DeadEnd);
        assert_eq!(net.clusters[net.corridors[ci].end_cluster].legs.len(), 1);
    }
}

// ============================================================================
// 2. Auto-Merge Closing Converging Near-Misses + Step 3b Interior T-Anchors
// ============================================================================

#[test]
fn auto_merge_closes_converging_dead_end_kerb_gap_and_respects_kill_switch() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("automerge-kerb-gap");
    // 2-lane arterial along x = 0 (half-width ~3.4 m -> kerb at x = -3.4 m)
    let mut art = SourceWay::simple("art", "Mission St", "secondary", vec![[0.0, -60.0], [0.0, 60.0]]);
    art.lanes = Some(2);
    src.ways.push(art);
    // Converging side street stopping at x = -6.9 m (~3.5 m kerb gap, <= 4.5 m!)
    let mut side = SourceWay::simple("side", "18th St", "residential", vec![[-55.0, 0.0], [-6.9, 0.0]]);
    side.lanes = Some(2);
    src.ways.push(side);

    // With `auto_merge_gaps = true`: must merge into a 3-leg T-junction and pass zero-error validation!
    let world_on = StreetscapeWorld::build_with_build_options(
        &src,
        &rb,
        &FlatElevation(0.0),
        StreetscapeBuildOptions {
            auto_merge_gaps: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(world_on.network.auto_merged_gaps >= 1, "expected auto-merge to close 3.5 m kerb gap");
    assert!(
        world_on.network.clusters.iter().any(|cl| cl.legs.len() == 3),
        "merged T-junction must have 3 legs"
    );
    let rep = validate_world(&world_on);
    assert!(rep.is_zero_error(), "auto-merged T-junction failed validation: {rep:?} ({:?})", rep.defects);

    // With `auto_merge_gaps = false` (`--no-auto-merge` kill switch): stays disconnected!
    let net_off = clean_network_full(&src, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), false).unwrap();
    assert_eq!(net_off.auto_merged_gaps, 0, "--no-auto-merge must leave 3.5 m kerb gap untouched");
    assert!(
        !net_off.clusters.iter().any(|cl| cl.legs.len() == 3),
        "--no-auto-merge must not create 3-leg junction"
    );
}

#[test]
fn auto_merge_closes_facing_deg1_to_deg1_gap_within_6m() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("automerge-deg1-pair");
    // Two facing residential segments separated by 5.0 m (<= 6.0 m)
    src.ways
        .push(SourceWay::simple("w_west", "Fulton St", "residential", vec![[-55.0, 0.0], [-2.5, 0.0]]));
    src.ways
        .push(SourceWay::simple("w_east", "Fulton St", "residential", vec![[2.5, 0.0], [55.0, 0.0]]));
    // Two facing residential segments separated by 7.5 m (> 6.0 m, must NOT merge!)
    src.ways
        .push(SourceWay::simple("far_w", "Far St", "residential", vec![[-55.0, 40.0], [-3.75, 40.0]]));
    src.ways
        .push(SourceWay::simple("far_e", "Far St", "residential", vec![[3.75, 40.0], [55.0, 40.0]]));

    let net = clean_network_full(&src, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), true).unwrap();
    assert_eq!(net.auto_merged_gaps, 1, "must merge the 5.0 m facing pair and NOT the 7.5 m pair");
    assert!(
        net.clusters.iter().any(|cl| cl.kind == JunctionKind::ThroughJoint && cl.center[1].abs() < 1.0),
        "5.0 m facing pair must become a ThroughJoint"
    );
    let far_w = net.corridors.iter().position(|c| c.source_way_ids.contains(&"far_w".to_string())).unwrap();
    assert_eq!(net.clusters[net.corridors[far_w].end_cluster].kind, JunctionKind::DeadEnd);
}

#[test]
fn divided_boulevard_interior_t_anchor_reconnects_in_step_3b() {
    let mut src = sf_net("divided-interior-t");
    let mut eb = SourceWay::simple("blvd-eb", "Geary Blvd", "primary", vec![[-80.0, 6.0], [80.0, 6.0]]);
    eb.oneway = SourceOneway::Forward;
    eb.lanes = Some(2);
    let mut wb = SourceWay::simple("blvd-wb", "Geary Blvd", "primary", vec![[80.0, -6.0], [-80.0, -6.0]]);
    wb.oneway = SourceOneway::Forward;
    wb.lanes = Some(2);
    // Side street originally anchored at `[10.0, 6.0]` on the interior of `blvd-eb`!
    let mut side = SourceWay::simple("side-st", "10th Ave", "residential", vec![[10.0, 6.0], [10.0, 65.0]]);
    side.lanes = Some(2);
    src.ways.extend([eb, wb, side]);

    let world = StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap();
    assert_eq!(world.network.merged_divided_pairs, 1);
    assert!(
        world.network.clusters.iter().any(|cl| cl.legs.len() == 3 && (cl.center[0] - 10.0).abs() < 2.0),
        "side street originally anchored on divided boulevard interior must reconnect as a 3-leg T-junction!"
    );
    let rep = validate_world(&world);
    assert!(rep.is_zero_error(), "divided interior T failed validation: {rep:?} ({:?})", rep.defects);
}

// ============================================================================
// 3. Generalized LevelSeam Welding (`dy <= 0.01 m`)
// ============================================================================

#[test]
fn level_seam_welds_3plus_leg_ground_junction_rincon_style() {
    let _rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("rincon-3plus-leg-touchdown");
    // 4-leg ground intersection at `(0, 0)` on level 0 (like Rincon I-80 / Harrison & Fremont)
    src.ways
        .push(SourceWay::simple("g-ew", "Harrison St", "primary", vec![[-70.0, 0.0], [70.0, 0.0]]));
    src.ways
        .push(SourceWay::simple("g-ns", "Fremont St", "primary", vec![[0.0, -70.0], [0.0, 70.0]]));
    // Elevated L1 motorway_link off-ramp descending from `[-80, -60]` and touching down within 1.5 m of `(0, 0)`!
    let mut ramp = SourceWay::simple("i80-off", "I-80 Off-Ramp", "motorway_link", vec![[-80.0, -60.0], [-1.2, -0.8]]);
    ramp.oneway = SourceOneway::Forward;
    ramp.bridge = true;
    ramp.layer = 1;
    ramp.lanes = Some(2);
    src.ways.push(ramp);

    let world = StreetscapeWorld::build(&src, &FlatElevation(12.0)).unwrap();
    assert_eq!(world.network.level_seams.len(), 1, "expected 1 LevelSeam at 4-leg ground junction");
    let seam = &world.network.level_seams[0];
    assert_eq!(seam.kind, LevelSeamKind::RampTouchdown);
    assert_eq!((seam.upper_level, seam.lower_level), (1, 0));
    assert_eq!(world.network.clusters[seam.cluster_idx].legs.len(), 4);
    assert_eq!(world.network.clusters[seam.upper_cluster_idx].kind, JunctionKind::LevelTransition);
    assert_eq!(world.network.corridors[seam.upper_corridor_idx].end_levels, [1, 0]);
    assert_all_level_seams_welded("rincon-3plus-leg", &world);

    // Handoff must export a GoreJoinSpec with populated `shared_seam_y`!
    assert!(
        world
            .handoff
            .gores
            .iter()
            .any(|g| g.shared_seam_y.is_some() && g.minor_way == "i80-off"),
        "StructuresHandoff must contain welded GoreJoinSpec for i80-off"
    );
    let rep = validate_world(&world);
    assert!(rep.is_zero_error(), "rincon 3+-leg touchdown failed validation: {rep:?} ({:?})", rep.defects);
}

#[test]
fn level_seam_welds_midblock_t_touchdown_tunnel_portal_and_l2_l1_l3_chain() {
    let _rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("multilevel-chain-and-overpass");
    // Ground arterial running x = -150..250 along z = 0
    src.ways
        .push(SourceWay::simple("g-art", "Bayshore Blvd", "primary", vec![[-150.0, 0.0], [250.0, 0.0]]));
    // Mid-block L1 ramp touching down at `[20.0, 1.5]` (1.5 m off ground arterial mid-block!)
    let mut r1 = SourceWay::simple("ramp-l1", "US-101 Ramp", "motorway_link", vec![[20.0, 1.5], [20.0, 75.0]]);
    r1.oneway = SourceOneway::Forward;
    r1.bridge = true;
    r1.layer = 1;
    r1.lanes = Some(2);
    // L2 connector meeting L1 ramp at `[20.0, 75.0]` -> extending to `[20.0, 150.0]`
    let mut r2 = SourceWay::simple("conn-l2", "I-280 Flyover", "motorway_link", vec![[20.0, 76.2], [20.0, 150.0]]);
    r2.oneway = SourceOneway::Forward;
    r2.bridge = true;
    r2.layer = 2;
    r2.lanes = Some(2);
    // L3 upper deck meeting L2 connector at `[20.0, 150.0]` -> extending to `[20.0, 225.0]`
    let mut r3 = SourceWay::simple("deck-l3", "Upper Skyway", "motorway", vec![[20.0, 150.5], [20.0, 225.0]]);
    r3.oneway = SourceOneway::Forward;
    r3.bridge = true;
    r3.layer = 3;
    r3.lanes = Some(2);
    // L-1 tunnel portal emerging mid-block onto ground arterial at `[-80.0, 0.8]`!
    let mut tun = SourceWay::simple("tun-l-1", "Presidio Tunnel", "primary", vec![[-80.0, 0.8], [-80.0, -80.0]]);
    tun.tunnel = true;
    tun.layer = -1;
    tun.lanes = Some(2);
    // Unrelated residential ground dead-end ending right UNDER the L1 bridge at `[20.0, 45.0]` — MUST NOT false-weld!
    let under_res = SourceWay::simple("under-alley", "Underpass Ct", "residential", vec![[-25.0, 45.0], [20.0, 45.0]]);
    src.ways.extend([r1, r2, r3, tun, under_res]);

    let world = StreetscapeWorld::build(&src, &FlatElevation(5.0)).unwrap();
    // Expect 4 seams: L1<->L0, L2<->L1, L3<->L2, and L0<->L-1 — and ZERO seam for `under-alley`!
    assert!(
        world.network.level_seams.iter().any(|s| (s.upper_level, s.lower_level) == (1, 0)),
        "missing L1<->L0 mid-block T-touchdown seam"
    );
    assert!(
        world.network.level_seams.iter().any(|s| (s.upper_level, s.lower_level) == (2, 1)),
        "missing L2<->L1 seam"
    );
    assert!(
        world.network.level_seams.iter().any(|s| (s.upper_level, s.lower_level) == (3, 2)),
        "missing L3<->L2 seam"
    );
    assert!(
        world.network.level_seams.iter().any(|s| s.kind == LevelSeamKind::TunnelPortal && (s.upper_level, s.lower_level) == (0, -1)),
        "missing L-1<->L0 tunnel portal seam"
    );
    assert!(
        !world.network.level_seams.iter().any(|s| {
            world.network.corridors[s.lower_corridor_idx]
                .source_way_ids
                .contains(&"under-alley".to_string())
        }),
        "residential dead end under elevated L1 viaduct must NEVER false-weld upward!"
    );
    assert_all_level_seams_welded("multilevel-chain", &world);
}

#[test]
fn level_seam_welds_real_sf_octavia_bayshore_and_rincon_sites() {
    let Ok(paths) = eo_data::DataPaths::discover() else { return };
    let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let sampler = GridElevationSampler(&elev);

    let target_ids = [
        "rincon-lower-i80-inlets",
        "bayshore-us101-merge",
        "i80-downtown-offramp-terminals",
    ];
    let mut total_seams = 0usize;
    for site in eo_streetscape::hardset::SF_HARD_SET {
        if !target_ids.contains(&site.id) {
            continue;
        }
        let src = SourceNetwork::from_sf_sim_source(site.id, &sim, None, Some((site.game_xz(), site.radius_m)));
        let world = StreetscapeWorld::build(&src, &sampler).unwrap();
        total_seams += world.network.level_seams.len();
        assert_all_level_seams_welded(site.id, &world);
    }
    assert!(
        total_seams >= 3,
        "expected >= 3 welded real SF LevelSeams across Rincon/Bayshore/I-80 sites, got {total_seams}"
    );
}

// ============================================================================
// 4. Tile-Invariant `corridor.id`, Phase I/II `CityStreetTopology`, Face Enclosure
// ============================================================================

#[test]
fn corridor_ids_are_tile_origin_invariant_and_phase1_phase2_match_across_seams() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("tile-invariance-grid");
    // 4x2 city block grid spanning x = -120..360, z = -80..160 crossing tile border x = 128!
    for (k, &z) in [-80.0, 0.0, 80.0, 160.0].iter().enumerate() {
        src.ways.push(SourceWay::simple(
            &format!("ew-{k}"),
            &format!("Street {k}"),
            "residential",
            vec![[-120.0, z], [360.0, z]],
        ));
    }
    for (k, &x) in [-120.0, 0.0, 120.0, 240.0, 360.0].iter().enumerate() {
        src.ways.push(SourceWay::simple(
            &format!("ns-{k}"),
            &format!("Ave {k}"),
            "residential",
            vec![[x, -80.0], [x, 160.0]],
        ));
    }

    // (a) Two shifted window extracts where way `ew-1` is split into different numbers of
    //     pieces on the left edge -> shared interior pieces `[0..120]` & `[120..240]` must
    //     produce BIT-FOR-BIT IDENTICAL `corridor.id`s (no `piece_k` dependency)!
    let mut halo_a = src.clone();
    halo_a.ways.retain(|w| w.id != "ns-4"); // drops x=360
    let mut halo_b = src.clone();
    halo_b.ways.retain(|w| w.id != "ns-0"); // drops x=-120 so piece_k shifts by -1!

    let net_a = clean_network_full(&halo_a, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), true).unwrap();
    let net_b = clean_network_full(&halo_b, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), true).unwrap();

    let find_piece_id = |net: &eo_streetscape::network::CleanedNetwork, wid: &str, mid_x: f64, mid_z: f64| -> u64 {
        net.corridors
            .iter()
            .find(|c| {
                c.source_way_ids.contains(&wid.to_string())
                    && ((c.points[0][0] + c.points.last().unwrap()[0]) * 0.5 - mid_x).abs() < 1.0
                    && ((c.points[0][1] + c.points.last().unwrap()[1]) * 0.5 - mid_z).abs() < 1.0
            })
            .expect("shared corridor piece must exist")
            .id
    };
    for &mid_x in &[60.0, 180.0] {
        for &(wid, z) in &[("ew-0", -80.0), ("ew-1", 0.0), ("ew-2", 80.0)] {
            assert_eq!(
                find_piece_id(&net_a, wid, mid_x, z),
                find_piece_id(&net_b, wid, mid_x, z),
                "corridor.id drifted across shifted halos for {wid} @ ({mid_x}, {z})"
            );
        }
    }

    // (b) Phase I `build_topology` + planar half-edge `corridor_enclosed_sides` + Phase II `build_tile_from_topology`
    let topo = StreetscapeWorld::build_topology(&src, &rb, &FlatElevation(0.0), true).unwrap();
    assert_eq!(topo.corridor_enclosed_sides.len(), topo.network.corridors.len());
    // Interior horizontal piece `ew-1` (`z = 0`, `x = 0..120`) borders blocks on BOTH sides!
    let inner_ci = topo
        .network
        .corridors
        .iter()
        .position(|c| {
            c.source_way_ids.contains(&"ew-1".to_string())
                && ((c.points[0][0] + c.points.last().unwrap()[0]) * 0.5 - 60.0).abs() < 1.0
        })
        .unwrap();
    let [left_face, right_face] = topo.corridor_enclosed_sides[inner_ci];
    assert!(left_face.is_some() && right_face.is_some(), "interior street must be enclosed on BOTH sides");
    assert_ne!(left_face, right_face, "north and south blocks must have distinct face IDs");

    // Outer northern perimeter `ew-0` (`z = -80`, heading east -> left is north/unbounded `None`, right is south/block `Some`)!
    let north_ci = topo
        .network
        .corridors
        .iter()
        .position(|c| {
            c.source_way_ids.contains(&"ew-0".to_string())
                && ((c.points[0][0] + c.points.last().unwrap()[0]) * 0.5 - 60.0).abs() < 1.0
        })
        .unwrap();
    let [n_left, n_right] = topo.corridor_enclosed_sides[north_ci];
    assert!(n_left.is_none(), "north outer edge of perimeter street must be open (None)");
    assert!(n_right.is_some(), "south interior edge of perimeter street must be enclosed (Some)");

    // Also verify `compute_planar_enclosed_sides` directly matches `topo.corridor_enclosed_sides`.
    assert_eq!(compute_planar_enclosed_sides(&topo.network), topo.corridor_enclosed_sides);

    // Phase II adjacent tiles `(0, 0)` and `(1, 0)` crossing `x = 128 m` must share exact `corridor.id`s!
    let tile_0 = StreetscapeWorld::build_tile_from_topology(
        &topo,
        &src,
        (0, 0),
        &rb,
        &FlatElevation(0.0),
        StreetscapeBuildOptions::default(),
    )
    .unwrap();
    let tile_1 = StreetscapeWorld::build_tile_from_topology(
        &topo,
        &src,
        (1, 0),
        &rb,
        &FlatElevation(0.0),
        StreetscapeBuildOptions::default(),
    )
    .unwrap();
    let ids_0: HashSet<u64> = tile_0.network.corridors.iter().map(|c| c.id).collect();
    let ids_1: HashSet<u64> = tile_1.network.corridors.iter().map(|c| c.id).collect();
    let shared_ids: Vec<u64> = ids_0.intersection(&ids_1).copied().collect();
    assert!(
        !shared_ids.is_empty(),
        "adjacent tiles (0,0) and (1,0) must share frozen border corridor IDs"
    );
    assert!(validate_world(&tile_0).is_zero_error());
    assert!(validate_world(&tile_1).is_zero_error());
}

// ============================================================================
// 5. SlipLaneTriangle (Pork-Chop), DivergingDiamond (DDI), Merge vs Diverge Gore
// ============================================================================

#[test]
fn preserves_slip_lane_triangle_ddi_and_merge_vs_diverge_gores() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();

    // (a) Pork-chop right-turn slip lane triangle (25 m x 25 m corner triangle -> area = 312.5 m^2)
    let mut slip_src = sf_net("pork-chop-slip");
    slip_src.ways.push(SourceWay::simple("ew", "Geary Blvd", "primary", vec![[-70.0, 0.0], [70.0, 0.0]]));
    slip_src.ways.push(SourceWay::simple("ns", "Masonic Ave", "primary", vec![[0.0, -70.0], [0.0, 70.0]]));
    let mut slip = SourceWay::simple("slip", "Right Turn Slip", "primary_link", vec![[-25.0, 0.0], [0.0, 25.0]]);
    slip.oneway = SourceOneway::Forward;
    slip.lanes = Some(1);
    slip_src.ways.push(slip);

    let slip_net = clean_network_full(&slip_src, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), true).unwrap();
    assert!(
        slip_net.corridors.iter().any(|c| c.source_way_ids.contains(&"slip".to_string())),
        "pork-chop slip lane must be preserved (NOT absorbed into a single cluster!)"
    );
    assert!(
        slip_net.clusters.iter().any(|cl| cl.kind == JunctionKind::SlipLaneTriangle),
        "slip lane triangle nose clusters must be classified as SlipLaneTriangle"
    );

    // (b) Diverging Diamond Interchange (DDI) pair of X-crossovers
    let mut ddi_src = sf_net("ddi-crossover");
    // Two opposite one-way roadways crossing at x = -30 and x = +30 (swapping sides in between)
    let mut eb = SourceWay::simple(
        "ddi-eb",
        "Bridge EB",
        "primary",
        vec![[-90.0, 10.0], [-30.0, 0.0], [30.0, 0.0], [90.0, 10.0]],
    );
    eb.oneway = SourceOneway::Forward;
    eb.lanes = Some(2);
    // Split middle into two separated opposite decks curving north/south between (-30,0) and (+30,0)
    let mut eb1 = SourceWay::simple("ddi-eb-in", "Bridge EB", "primary", vec![[-90.0, 12.0], [-30.0, 0.0]]);
    eb1.oneway = SourceOneway::Forward;
    let mut eb2 = SourceWay::simple("ddi-eb-mid", "Bridge EB", "primary", vec![[-30.0, 0.0], [0.0, -10.0], [30.0, 0.0]]);
    eb2.oneway = SourceOneway::Forward;
    let mut eb3 = SourceWay::simple("ddi-eb-out", "Bridge EB", "primary", vec![[30.0, 0.0], [90.0, 12.0]]);
    eb3.oneway = SourceOneway::Forward;

    let mut wb1 = SourceWay::simple("ddi-wb-in", "Bridge WB", "primary", vec![[90.0, -12.0], [30.0, 0.0]]);
    wb1.oneway = SourceOneway::Forward;
    let mut wb2 = SourceWay::simple("ddi-wb-mid", "Bridge WB", "primary", vec![[30.0, 0.0], [0.0, 10.0], [-30.0, 0.0]]);
    wb2.oneway = SourceOneway::Forward;
    let mut wb3 = SourceWay::simple("ddi-wb-out", "Bridge WB", "primary", vec![[-30.0, 0.0], [-90.0, -12.0]]);
    wb3.oneway = SourceOneway::Forward;
    let _ = eb;
    ddi_src.ways.extend([eb1, eb2, eb3, wb1, wb2, wb3]);

    let ddi_net = clean_network_full(&ddi_src, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), true).unwrap();
    let ddi_count = ddi_net
        .clusters
        .iter()
        .filter(|cl| cl.kind == JunctionKind::DivergingDiamond)
        .count();
    assert_eq!(ddi_count, 2, "DDI must preserve both X-crossover clusters as DivergingDiamond");

    // (c) MergeGore vs DivergeGore distinction in CleanedNetwork & StructuresHandoff
    let mut gore_src = sf_net("merge-and-diverge-gores");
    let mut main = SourceWay::simple("mw-main", "I-80 EB", "motorway", vec![[-120.0, 0.0], [120.0, 0.0]]);
    main.oneway = SourceOneway::Forward;
    main.lanes = Some(3);
    main.bridge = true;
    main.layer = 1;
    // Incoming on-ramp merging at `[-40, 0]` (acute angle ~22 deg)
    let mut on_ramp = SourceWay::simple("mw-on", "On-Ramp", "motorway_link", vec![[-90.0, 20.0], [-40.0, 0.0]]);
    on_ramp.oneway = SourceOneway::Forward;
    on_ramp.lanes = Some(1);
    on_ramp.bridge = true;
    on_ramp.layer = 1;
    // Outgoing off-ramp diverging at `[40, 0]` (acute angle ~22 deg)
    let mut off_ramp = SourceWay::simple("mw-off", "Off-Ramp", "motorway_link", vec![[40.0, 0.0], [90.0, 20.0]]);
    off_ramp.oneway = SourceOneway::Forward;
    off_ramp.lanes = Some(1);
    off_ramp.bridge = true;
    off_ramp.layer = 1;
    gore_src.ways.extend([main, on_ramp, off_ramp]);

    let topo = StreetscapeWorld::build_topology(&gore_src, &rb, &FlatElevation(0.0), true).unwrap();
    assert!(
        topo.network.clusters.iter().any(|cl| cl.kind == JunctionKind::MergeGore),
        "incoming on-ramp must classify as MergeGore"
    );
    assert!(
        topo.network.clusters.iter().any(|cl| cl.kind == JunctionKind::DivergeGore),
        "outgoing off-ramp must classify as DivergeGore"
    );
    assert!(
        topo.handoff.gores.iter().any(|g| g.kind == GoreKind::Merge && g.minor_way == "mw-on"),
        "StructuresHandoff must emit GoreKind::Merge for on-ramp"
    );
    assert!(
        topo.handoff.gores.iter().any(|g| g.kind == GoreKind::Diverge && g.minor_way == "mw-off"),
        "StructuresHandoff must emit GoreKind::Diverge for off-ramp"
    );
}

// ============================================================================
// 6. S0 OSM Tag Parsing & Real `public/data/sf/` `SfSurveyBundle` Ingest
// ============================================================================

#[test]
fn apply_osm_tags_parses_all_multimodal_tags() {
    let mut w = SourceWay::simple("osm-1", "Market St", "primary", vec![[0.0, 0.0], [100.0, 0.0]]);
    let mut tags = HashMap::new();
    tags.insert("lanes".into(), "5".into());
    tags.insert("lanes:forward".into(), "2".into());
    tags.insert("lanes:backward".into(), "2".into());
    tags.insert("lanes:both_ways".into(), "1".into());
    tags.insert("turn:lanes:forward".into(), "left|through;right".into());
    tags.insert("placement".into(), "right_of:1".into());
    tags.insert("cycleway:right".into(), "track".into());
    tags.insert("cycleway:right:separation".into(), "parking".into());
    tags.insert("cycleway:left:separation".into(), "flex_post".into());
    tags.insert("parking:right".into(), "lane".into());
    tags.insert("parking:right:orientation".into(), "diagonal".into());
    tags.insert("parking:right:direction".into(), "back_in".into());
    tags.insert("sidewalk:left:width".into(), "3.5 m".into());
    tags.insert("sidewalk:right".into(), "no".into());
    tags.insert("kerb".into(), "flush".into());
    tags.insert("surface".into(), "cobblestone".into());
    tags.insert("railway".into(), "tram".into());
    tags.insert("maxheight".into(), "14'6\"".into());
    tags.insert("noexit".into(), "yes".into());
    tags.insert("oneway".into(), "-1".into());
    tags.insert("maxspeed".into(), "25 mph".into());
    tags.insert("service".into(), "drive-through".into());
    w.apply_osm_tags(&tags);

    assert_eq!(w.lanes, Some(5));
    assert_eq!(w.lanes_forward, Some(2));
    assert_eq!(w.lanes_backward, Some(2));
    assert_eq!(w.lanes_both_ways, Some(1));
    assert_eq!(w.turn_lanes_forward, vec![LaneRoleHint::LeftTurnOnly, LaneRoleHint::ThroughRight]);
    assert_eq!(w.placement, PlacementHint::RightOf(1));
    assert_eq!(w.bike_sep_right, BikeSeparationKind::ParkingProtected);
    assert_eq!(w.bike_sep_left, BikeSeparationKind::FlexPosts);
    assert!(w.bike_separated);
    assert_eq!(w.parking_right, ParkingSideHint::Angled45);
    assert!(w.parking_back_in_right);
    assert_eq!(w.sidewalk_left_m, Some(3.5));
    assert_eq!(w.sidewalk_right_m, Some(0.0));
    assert!(w.kerb_free);
    assert_eq!(w.surface.as_deref(), Some("cobblestone"));
    assert_eq!(w.railway, Some(RailwayKind::Tram));
    assert!((w.maxheight_m.unwrap() - (14.0 * 0.3048 + 6.0 * 0.0254)).abs() < 1e-4);
    assert!(w.noexit);
    assert_eq!(w.oneway, SourceOneway::Reverse);
    assert!(w.drive_through);
    assert!(w.maxspeed_mps.unwrap() > 10.5 && w.maxspeed_mps.unwrap() < 11.6);

    let mut mini = SourceWay::simple("osm-mini", "Mini", "residential", vec![[0.0, 0.0], [10.0, 0.0]]);
    let mut mtags = HashMap::new();
    mtags.insert("highway".into(), "mini_roundabout".into());
    mini.apply_osm_tags(&mtags);
    assert!(mini.roundabout && mini.roundabout_kind == RoundaboutKind::Mini);

    let mut rb = SourceWay::simple("osm-rb", "Circus", "primary", vec![[0.0, 0.0], [20.0, 0.0]]);
    let mut rtags = HashMap::new();
    rtags.insert("junction".into(), "roundabout".into());
    rb.apply_osm_tags(&rtags);
    assert!(rb.roundabout && rb.roundabout_kind == RoundaboutKind::Standard);
}

#[test]
fn from_sf_bundle_ingests_real_sf_bikeways_garages_lots_stops_and_curb_zones() {
    let Ok(paths) = eo_data::DataPaths::discover() else { return };
    let bundle = eo_data::sf_surveys::SfSurveyBundle::load(&paths).unwrap();
    // Sample central SoMa / Financial District / Market St (radius 1800 m covers Folsom, Howard,
    // Embarcadero, garages, surface lots, B_PARKING/B_CONCRETE/B_POSTS bikeways, stops, turns & blue/yellow curbs).
    let center = eo_data::groundscale::plan([1400.0, -350.0]);
    let net = SourceNetwork::from_sf_bundle("sf-soma-bundle", &bundle, None, Some((center, 1800.0)));

    assert!(net.ways.len() > 500, "ways={}", net.ways.len());
    let has_parking_protected = net.ways.iter().any(|w| {
        w.bike_sep_left == BikeSeparationKind::ParkingProtected
            || w.bike_sep_right == BikeSeparationKind::ParkingProtected
    });
    let has_concrete = net.ways.iter().any(|w| {
        w.bike_sep_left == BikeSeparationKind::ConcreteCurb
            || w.bike_sep_right == BikeSeparationKind::ConcreteCurb
    });
    let has_posts = net.ways.iter().any(|w| {
        w.bike_sep_left == BikeSeparationKind::FlexPosts
            || w.bike_sep_right == BikeSeparationKind::FlexPosts
    });
    assert!(has_parking_protected, "expected SF Class IV B_PARKING -> ParkingProtected bikeways in SoMa/Downtown");
    assert!(has_concrete, "expected SF B_CONCRETE -> ConcreteCurb bikeways (e.g. Folsom St)");
    assert!(has_posts, "expected SF B_POSTS -> FlexPosts bikeways");
    assert!(!net.garages.is_empty(), "expected sf-garages portals");
    assert!(!net.lots.is_empty(), "expected sf-lots-parks surface lots");
    assert!(!net.stops.is_empty(), "expected sf-traffic-stops controls");
    assert!(!net.turn_restrictions.is_empty(), "expected sf-traffic-turns restrictions");
    assert!(
        net.curb_zones.iter().any(|z| z.kind == CurbZoneKind::BlueAccessible),
        "expected BlueAccessible zones from sf-parking"
    );
    assert!(
        net.curb_zones.iter().any(|z| z.kind == CurbZoneKind::YellowCommercialLoading),
        "expected YellowCommercialLoading zones from sf-parking"
    );
}

#[test]
fn real_sf_presidio_pkwy_5leg_taper_passes_zero_error_and_welds_level_seams() {
    let Ok(paths) = eo_data::DataPaths::discover() else {
        return;
    };
    let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let sampler = GridElevationSampler(&elev);
    let site = eo_streetscape::hardset::SF_HARD_SET
        .iter()
        .find(|s| s.id == "presidio-pkwy-5leg-taper")
        .unwrap();
    let src = SourceNetwork::from_sf_sim_source(
        site.id,
        &sim,
        None,
        Some((site.game_xz(), site.radius_m)),
    );
    let world = StreetscapeWorld::build(&src, &sampler).unwrap();
    let rep = validate_world(&world);
    assert!(
        rep.is_zero_error(),
        "presidio-pkwy-5leg-taper failed validation: {:?} ({:?})",
        rep,
        rep.defects
    );
    assert!(
        !world.network.level_seams.is_empty(),
        "presidio-pkwy-5leg-taper must weld its bridge/tunnel LevelSeams"
    );
    assert_all_level_seams_welded("presidio-pkwy-5leg-taper", &world);
}

// ============================================================================
// 7. Wave 3B Residual Regression Tests
// ============================================================================

/// Smoothly sloped hillside terrain for testing cross-tile elevation parity.
#[derive(Clone, Copy, Debug)]
struct SlopedTerrain {
    base_y: f64,
    slope_x: f64,
    slope_z: f64,
}

impl ElevationSampler for SlopedTerrain {
    fn sample_ground(&self, x: f64, z: f64) -> f64 {
        self.base_y + x * self.slope_x + z * self.slope_z
    }
}

#[test]
fn merges_unsplit_short_stub_dead_ends_and_gates_auto_merged_telemetry() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("unsplit-short-stub");

    // Passing arterial (`North Point St`) already split internally by a cross street at x = -40,
    // plus a converging short stub (`Webster St`, `m_start == false`) ending 0.65 m short of the
    // arterial at x = 20 (reproduces the Wave 3 `split_params.last_mut()` corruption & unsplit
    // short-stub residual while keeping a guarded `noexit` stub 0.65 m away at x = 60!).
    src.ways.push(SourceWay::simple(
        "north-point",
        "North Point St",
        "secondary",
        vec![[-80.0, 0.0], [90.0, 0.0]],
    ));
    src.ways.push(SourceWay::simple(
        "cross-west",
        "Fillmore St",
        "residential",
        vec![[-40.0, -45.0], [-40.0, 45.0]],
    ));
    src.ways.push(SourceWay::simple(
        "webster-stub",
        "Webster St",
        "residential",
        vec![[20.0, -35.0], [20.0, -0.65]],
    ));
    let mut guarded = SourceWay::simple(
        "guarded-noexit",
        "Guarded Ct",
        "residential",
        vec![[60.0, -35.0], [60.0, -0.65]],
    );
    guarded.noexit = true;
    src.ways.push(guarded);

    // 1. With `auto_merge = false`: telemetry MUST report `auto_merged_gaps == 0`!
    let net_off =
        clean_network_full(&src, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), false).unwrap();
    assert_eq!(
        net_off.auto_merged_gaps, 0,
        "auto_merged_gaps telemetry must stay 0 when auto_merge_gaps == false"
    );

    // 2. With `auto_merge = true`: `Webster St` merges into `North Point St` (>= 3-leg T-junction),
    //    while `Guarded Ct` (`noexit = true`) stays an unmerged deg-1 terminal!
    let net_on =
        clean_network_full(&src, &rb, Some(&FlatElevation(0.0)), &HashSet::new(), true).unwrap();
    assert!(
        net_on.auto_merged_gaps >= 1,
        "expected unsplit short stub to increment auto_merged_gaps"
    );
    let webster = net_on
        .corridors
        .iter()
        .find(|c| c.source_way_ids.contains(&"webster-stub".to_string()))
        .expect("Webster St corridor must exist");
    assert!(
        net_on.clusters[webster.end_cluster].legs.len() >= 3,
        "Webster St end cluster must weld into North Point St T-junction (got {} legs)",
        net_on.clusters[webster.end_cluster].legs.len()
    );
    let guarded_c = net_on
        .corridors
        .iter()
        .find(|c| c.source_way_ids.contains(&"guarded-noexit".to_string()))
        .expect("Guarded Ct corridor must exist");
    assert_eq!(
        net_on.clusters[guarded_c.end_cluster].legs.len(),
        1,
        "noexit preservation guard must prevent false merge even at 0.65 m"
    );
}

#[test]
fn welds_direct_tunnel_to_ground_level_2_portal_and_rejects_far_or_non_tunnel() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("stockton-tunnel-dl2");

    // Stockton Tunnel pattern: `level = -2` tunnel way meeting a `level = 0` ground street
    // directly at `d = 0.25 m <= 0.5 m`.
    src.ways.push(SourceWay::simple(
        "stockton-ground",
        "Stockton St",
        "secondary",
        vec![[0.0, -50.0], [0.0, 0.0]],
    ));
    let mut tunnel = SourceWay::simple(
        "stockton-tunnel",
        "Stockton Tunnel",
        "secondary",
        vec![[0.0, 0.25], [0.0, 60.0]],
    );
    tunnel.layer = -2;
    tunnel.tunnel = true;
    src.ways.push(tunnel);

    // Negative guard 1: non-tunnel `level = 2` bridge way meeting ground at `d = 0.25 m` must NOT weld.
    src.ways.push(SourceWay::simple(
        "ground-under-bridge",
        "Surface St",
        "secondary",
        vec![[80.0, -50.0], [80.0, 0.0]],
    ));
    let mut bridge = SourceWay::simple(
        "high-bridge",
        "High Viaduct",
        "secondary",
        vec![[80.0, 0.25], [80.0, 60.0]],
    );
    bridge.layer = 2;
    bridge.bridge = true;
    src.ways.push(bridge);

    // Negative guard 2: `level = -2` tunnel ending 2.0 m (> 0.5 m) away from ground must NOT weld.
    src.ways.push(SourceWay::simple(
        "ground-far",
        "Far Ground St",
        "secondary",
        vec![[160.0, -50.0], [160.0, 0.0]],
    ));
    let mut far_tun = SourceWay::simple(
        "far-tunnel",
        "Far Tunnel",
        "secondary",
        vec![[160.0, 2.0], [160.0, 60.0]],
    );
    far_tun.layer = -2;
    far_tun.tunnel = true;
    src.ways.push(far_tun);

    let world = StreetscapeWorld::build_with_rulebook(&src, &rb, &FlatElevation(0.0)).unwrap();
    let portal_seams: Vec<_> = world
        .network
        .level_seams
        .iter()
        .filter(|s| (s.upper_level - s.lower_level).abs() == 2)
        .collect();
    assert_eq!(
        portal_seams.len(),
        1,
        "only the direct L0<->L-2 tunnel portal at d <= 0.5 m should emit a |dL|==2 seam, got {:?}",
        portal_seams
    );
    assert_eq!(portal_seams[0].kind, LevelSeamKind::TunnelPortal);
    assert_all_level_seams_welded("stockton-tunnel-dl2", &world);
    assert!(
        world
            .contract
            .traffic_graph
            .turn_arcs
            .iter()
            .any(|a| a.junction_id == world.network.clusters[portal_seams[0].cluster_idx].id),
        "direct L0<->L-2 tunnel portal must emit navigable cross-level TurnArcs"
    );
}

#[test]
fn welds_5m_aligned_level_seam_and_rejects_unaligned_overpass() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let mut src = sf_net("level-seam-5m-radius");

    // 1. Aligned elevated L1 touchdown 4.2 m from ground L0 street -> MUST weld!
    src.ways.push(SourceWay::simple(
        "third-ground",
        "Third St",
        "primary",
        vec![[0.0, -60.0], [0.0, 0.0]],
    ));
    let mut bridge = SourceWay::simple(
        "third-bridge",
        "Third St",
        "primary",
        vec![[0.0, 4.2], [0.0, 70.0]],
    );
    bridge.layer = 1;
    bridge.bridge = true;
    src.ways.push(bridge);

    // 2. Unrelated perpendicular L1 overpass ending 4.2 m from a different-name ground street
    //    (poor alignment & different street name) -> MUST NOT falsely weld!
    src.ways.push(SourceWay::simple(
        "under-local",
        "Folsom St",
        "secondary",
        vec![[100.0, -50.0], [100.0, 50.0]],
    ));
    let mut unrelated = SourceWay::simple(
        "perp-overpass",
        "Skyway Ramp",
        "primary",
        vec![[104.2, 0.0], [160.0, 0.0]],
    );
    unrelated.layer = 1;
    unrelated.bridge = true;
    src.ways.push(unrelated);

    let world = StreetscapeWorld::build_with_rulebook(&src, &rb, &FlatElevation(0.0)).unwrap();
    assert_eq!(
        world.network.level_seams.len(),
        1,
        "only the aligned 4.2 m Third St touchdown should create a LevelSeam, got {:?}",
        world.network.level_seams
    );
    let seam = &world.network.level_seams[0];
    assert_eq!(world.network.corridors[seam.upper_corridor_idx].name, "Third St");
    assert_all_level_seams_welded("level-seam-5m-radius", &world);
}

#[test]
fn phase2_tile_cook_clips_to_target_tile_and_holds_sub_2mm_cross_tile_height_parity() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let terrain = SlopedTerrain { base_y: 12.0, slope_x: 0.06, slope_z: -0.04 };
    let mut src = sf_net("tile-height-parity-and-clip");

    // 3x2 grid crossing the x = 128 m tile border between tile (0, 0) and tile (1, 0),
    // PLUS a 4-leg junction right on the border (x = 128.0) and an L1<->L0 ramp chain!
    for (k, &z) in [10.0, 64.0, 118.0].iter().enumerate() {
        src.ways.push(SourceWay::simple(
            &format!("ew-{k}"),
            &format!("Cross St {k}"),
            "secondary",
            vec![[10.0, z], [246.0, z]],
        ));
    }
    for (k, &x) in [20.0, 128.0, 236.0].iter().enumerate() {
        src.ways.push(SourceWay::simple(
            &format!("ns-{k}"),
            &format!("Ave {k}"),
            "residential",
            vec![[x, 10.0], [x, 118.0]],
        ));
    }
    let mut ramp = SourceWay::simple(
        "elev-ramp",
        "Hill Ramp",
        "primary_link",
        vec![[95.0, 64.0], [160.0, 64.0]],
    );
    ramp.layer = 1;
    ramp.bridge = true;
    src.ways.push(ramp);

    let topo = StreetscapeWorld::build_topology(&src, &rb, &terrain, true).unwrap();
    let t0 = StreetscapeWorld::build_tile_from_topology(
        &topo,
        &src,
        (0, 0),
        &rb,
        &terrain,
        StreetscapeBuildOptions::default(),
    )
    .unwrap();
    let t1 = StreetscapeWorld::build_tile_from_topology(
        &topo,
        &src,
        (1, 0),
        &rb,
        &terrain,
        StreetscapeBuildOptions::default(),
    )
    .unwrap();

    // 1. S9 mesh clipping: each cooked tile must ONLY emit its own target tile mesh!
    assert_eq!(t0.meshes.tiles.len(), 1, "tile (0,0) must only mesh its own tile");
    assert!(t0.meshes.tiles.contains_key(&(0, 0)));
    assert_eq!(t1.meshes.tiles.len(), 1, "tile (1,0) must only mesh its own tile");
    assert!(t1.meshes.tiles.contains_key(&(1, 0)));

    // 2. Shared cluster height datums pinned identically from Phase I across both tiles!
    let datums_0: HashMap<u64, f64> = t0
        .network
        .clusters
        .iter()
        .enumerate()
        .map(|(i, cl)| (cl.id, t0.heights.cluster_datums[i]))
        .collect();
    let mut shared_clusters = 0usize;
    for (i, cl) in t1.network.clusters.iter().enumerate() {
        if let Some(&y0) = datums_0.get(&cl.id) {
            let dy = (y0 - t1.heights.cluster_datums[i]).abs();
            assert!(
                dy <= 1e-4,
                "shared cluster {} datum drifted by {:.6} m across tile border",
                cl.id,
                dy
            );
            shared_clusters += 1;
        }
    }
    assert!(shared_clusters >= 3, "expected >= 3 shared border clusters, got {shared_clusters}");

    // 3. Shared border mesh vertices along x = 128 m must match within <= 2 mm!
    let m0 = &t0.meshes.tiles[&(0, 0)];
    let m1 = &t1.meshes.tiles[&(1, 0)];
    let mut by_z0: HashMap<(i64, u8), Vec<f64>> = HashMap::new();
    for (vi, p) in m0.positions.iter().enumerate() {
        let sk = m0.semantics[vi].surface_kind;
        if sk == eo_streetscape::SurfaceKind::CurbFace as u8
            || sk == eo_streetscape::SurfaceKind::RetainingWall as u8
            || sk == eo_streetscape::SurfaceKind::Handrail as u8
        {
            continue;
        }
        if (p[0] as f64 - 128.0).abs() <= 0.01 {
            by_z0.entry(((p[2] as f64 * 100.0).round() as i64, sk)).or_default().push(p[1] as f64);
        }
    }
    let mut matched = 0usize;
    let mut max_dy = 0.0f64;
    for (vi, p) in m1.positions.iter().enumerate() {
        let sk = m1.semantics[vi].surface_kind;
        if sk == eo_streetscape::SurfaceKind::CurbFace as u8
            || sk == eo_streetscape::SurfaceKind::RetainingWall as u8
            || sk == eo_streetscape::SurfaceKind::Handrail as u8
        {
            continue;
        }
        if (p[0] as f64 - 128.0).abs() <= 0.01 {
            if let Some(ys) = by_z0.get(&((p[2] as f64 * 100.0).round() as i64, sk)) {
                let d = ys.iter().map(|&y0| (y0 - p[1] as f64).abs()).fold(f64::INFINITY, f64::min);
                max_dy = max_dy.max(d);
                matched += 1;
            }
        }
    }
    assert!(matched > 10, "expected >10 matched border vertices along x = 128 m, got {matched}");
    assert!(
        max_dy <= 0.002,
        "cross-tile border height step {:.4} m exceeds 2 mm target",
        max_dy
    );
    assert!(validate_world(&t0).is_zero_error());
    assert!(validate_world(&t1).is_zero_error());
}

#[test]
fn prevents_micro_span_inverted_quad_minimum_walk_corner_gap_and_freeway_refuge_slivers() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();

    // 1. Micro-span polyline bend (reproduces `(-1,3)` / `(16,-14)` INVERTED_QUAD)
    let mut bend_src = sf_net("micro-span-bend");
    bend_src.ways.push(SourceWay::simple(
        "bend-art",
        "Drumm St",
        "secondary",
        vec![[0.0, 0.0], [20.0, 0.0], [20.25, 0.08], [35.0, 12.0]],
    ));
    let bend_w = StreetscapeWorld::build_with_rulebook(&bend_src, &rb, &FlatElevation(0.0)).unwrap();
    let bend_rep = validate_world(&bend_w);
    assert_eq!(bend_rep.inverted_quads, 0, "micro-span bend must produce 0 inverted quads: {:?}", bend_rep.defects);

    // 2. 2-leg residential L-bend with ADA minimum 1.22 m walk on one side (reproduces Haight/Octavia EXTERIOR_WALK_GAP)
    let mut corner_src = sf_net("min-walk-l-bend");
    let mut w_a = SourceWay::simple("mccoppin", "McCoppin St", "residential", vec![[0.0, 0.0], [-45.0, 0.0]]);
    w_a.sidewalk_left_m = Some(3.5);
    w_a.sidewalk_right_m = Some(0.0);
    let mut w_b = SourceWay::simple("elgin", "Elgin Park", "residential", vec![[0.0, 60.0], [0.0, 0.0]]);
    w_b.sidewalk_left_m = Some(1.79);
    w_b.sidewalk_right_m = Some(1.22);
    corner_src.ways.extend([w_a, w_b]);
    let corner_w = StreetscapeWorld::build_with_rulebook(&corner_src, &rb, &FlatElevation(0.0)).unwrap();
    let corner_rep = validate_world(&corner_w);
    assert_eq!(
        corner_rep.exterior_walk_gaps, 0,
        "ADA minimum 1.22 m outer L-corner apron must not be dropped as gore sliver: {:?}",
        corner_rep.defects
    );

    // 3. Protected-bike arterial meeting a motorway_link touchdown (Octavia/Market pattern)
    let mut oct_src = sf_net("octavia-touchdown");
    let mut m_west = SourceWay::simple("mkt-w", "Market St", "primary", vec![[-70.0, 0.0], [0.0, 0.0]]);
    m_west.bike_sep_left = BikeSeparationKind::ConcreteCurb;
    m_west.bike_sep_right = BikeSeparationKind::ConcreteCurb;
    m_west.bike_separated = true;
    let mut m_east = SourceWay::simple("mkt-e", "Market St", "primary", vec![[0.0, 0.0], [70.0, 0.0]]);
    m_east.bike_sep_left = BikeSeparationKind::ConcreteCurb;
    m_east.bike_sep_right = BikeSeparationKind::ConcreteCurb;
    m_east.bike_separated = true;
    let mut ramp = SourceWay::simple("fwy-ramp", "Central Freeway", "motorway_link", vec![[0.0, 0.0], [25.0, -55.0]]);
    ramp.oneway = SourceOneway::Forward;
    oct_src.ways.extend([m_west, m_east, ramp]);
    let oct_w = StreetscapeWorld::build_with_rulebook(&oct_src, &rb, &FlatElevation(0.0)).unwrap();
    let touch_j = oct_w
        .junctions
        .junctions
        .iter()
        .find(|j| j.leg_mouths.len() == 3)
        .expect("3-leg touchdown junction");
    assert!(
        touch_j.corner_refuge_islands.is_empty(),
        "motorway_link touchdown corners must emit 0 concrete bike refuge islands, got {}",
        touch_j.corner_refuge_islands.len()
    );
}

#[test]
fn wide_section_dead_ends_snap_cleanly_while_preserving_all_5_guards_and_tile_m5_7() {
    use eo_streetscape::ingest::ParkingSideHint;
    use eo_streetscape::network::JunctionKind;

    let rb = Rulebook::bundled("us-ca-sf").unwrap();

    // 1. Wide 5-lane Angled45 + Class IV parking-protected bikeway arterial (Bay St pattern,
    //    S2 half-width ~14.99 m): converging service approach terminating at raw_d = 16.2 m
    //    (actual kerb gap ~1.2 m) MUST snap cleanly when auto_merge_gaps = true.
    let mut bay_src = sf_net("wide-bay-st");
    let mut bay = SourceWay::simple("bay-main", "Bay Street", "tertiary", vec![[-60.0, 0.0], [60.0, 0.0]]);
    bay.lanes = Some(5);
    bay.parking_left = ParkingSideHint::Angled45;
    bay.parking_right = ParkingSideHint::Parallel;
    bay.bike_left = true;
    bay.bike_right = true;
    bay.bike_sep_left = BikeSeparationKind::ParkingProtected;
    bay.bike_sep_right = BikeSeparationKind::ParkingProtected;
    bay_src.ways.push(bay);
    bay_src.ways.push(SourceWay::simple(
        "bay-alley-snap",
        "Access Alley",
        "service",
        vec![[-20.0, -55.0], [-20.0, -16.2]],
    ));
    // Guard 1 (noexit) & Guard 3 (building-occluded) approaches at the same distance MUST NOT merge!
    let mut noexit_way = SourceWay::simple(
        "bay-noexit",
        "Private Court",
        "service",
        vec![[0.0, -55.0], [0.0, -16.2]],
    );
    noexit_way.noexit = true;
    bay_src.ways.push(noexit_way);
    bay_src.ways.push(SourceWay::simple(
        "bay-bldg-blocked",
        "Blocked Court",
        "service",
        vec![[25.0, -55.0], [25.0, -16.2]],
    ));
    bay_src.buildings.push(vec![
        [20.0, -15.5],
        [30.0, -15.5],
        [30.0, -10.0],
        [20.0, -10.0],
    ]);

    let w_bay = StreetscapeWorld::build_with_rulebook(&bay_src, &rb, &FlatElevation(0.0)).unwrap();
    let rep_bay = validate_world(&w_bay);
    assert_eq!(
        rep_bay.near_miss_dead_ends, 0,
        "wide-section Bay St approach must snap cleanly: {:?}",
        rep_bay.defects
    );
    assert!(rep_bay.is_zero_error(), "wide Bay St scene failed validation: {rep_bay:?}");
    // Verify the unobstructed alley snapped into Bay St while both protected ways stayed DeadEnds!
    let dead_way_ids: Vec<String> = w_bay
        .network
        .clusters
        .iter()
        .filter(|cl| cl.legs.len() == 1 && cl.kind == JunctionKind::DeadEnd)
        .flat_map(|cl| w_bay.network.corridors[cl.legs[0].corridor_idx].source_way_ids.clone())
        .collect();
    assert!(
        dead_way_ids.iter().any(|id| id == "bay-noexit"),
        "Guard 1 violated: noexit way was falsely merged!"
    );
    assert!(
        dead_way_ids.iter().any(|id| id == "bay-bldg-blocked"),
        "Guard 3 violated: building-occluded court was falsely merged!"
    );
    // The snapped tip of `bay-alley-snap` must NOT remain a DeadEnd at y = -16.2.
    let snapped_still_dead = w_bay.network.clusters.iter().any(|cl| {
        cl.legs.len() == 1
            && cl.kind == JunctionKind::DeadEnd
            && (cl.center[0] + 20.0).abs() < 1.0
            && (cl.center[1] + 16.2).abs() < 1.0
    });
    assert!(!snapped_still_dead, "unobstructed wide-section Bay St dead end failed to snap!");

    // 2. Real SF production tiles `(-5, 7)` (corridor 14422361193137224606), `(-11, -22)` (Bay St),
    //    `(7, 5)` (Bryant St), and `(-15, -6)` (Post St) MUST validate with 0 errors!
    let Ok(paths) = eo_data::DataPaths::discover() else {
        return;
    };
    let Ok(bundle) = eo_data::sf_surveys::SfSurveyBundle::load(&paths) else {
        return;
    };
    let Ok(city) = eo_data::City::load(&paths) else {
        return;
    };
    let Ok(elev) = eo_data::ElevationGrid::load(&paths) else {
        return;
    };
    let sampler = eo_streetscape::heights::GridElevationSampler(&elev);
    let full_src = SourceNetwork::from_sf_bundle("sf-wide-deadend-check", &bundle, Some(&city), None);
    let topo = StreetscapeWorld::build_topology(&full_src, &rb, &sampler, true).unwrap();
    for tk in [(-5, 7), (-11, -22), (7, 5), (-15, -6)] {
        let tw = StreetscapeWorld::build_tile_from_topology(
            &topo,
            &full_src,
            tk,
            &rb,
            &sampler,
            StreetscapeBuildOptions {
                real_paving: true,
                ..Default::default()
            },
        )
        .unwrap();
        let rep = validate_world(&tw);
        assert!(
            rep.is_zero_error(),
            "real SF tile {tk:?} failed validate_world: {rep:?} ({:?})",
            rep.defects
        );
    }
}

#[test]
fn m9_cooked_tile_bundle_real_sf_determinism_budgets_and_coverage_report() {
    use eo_streetscape::cook::{
        CookConfig, CoverageReport, TileCookBudget, cook_tile_bundle_from_topology,
        coverage_report, coverage_report_for_tile, decode_tile_bundle, encode_tile_bundle,
        read_tile_bundle_header,
    };

    let Ok(paths) = eo_data::DataPaths::discover() else {
        return;
    };
    let Ok(bundle) = eo_data::sf_surveys::SfSurveyBundle::load(&paths) else {
        return;
    };
    let Ok(elev) = eo_data::ElevationGrid::load(&paths) else {
        return;
    };
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let sampler = eo_streetscape::heights::GridElevationSampler(&elev);

    // Local real SF extract around Market & Van Ness / Octavia Blvd.
    let center = [-250.0, 250.0];
    let src = SourceNetwork::from_sf_bundle("sf-m9-test", &bundle, None, Some((center, 320.0)));
    let topo = StreetscapeWorld::build_topology(&src, &rb, &sampler, true).unwrap();

    let reg_cov = coverage_report(&topo);
    assert_eq!(reg_cov.rulebook_id, "us-ca-sf");
    assert_eq!(reg_cov.tile_key, None);
    assert!(reg_cov.corridors.total > 20);
    assert!(reg_cov.corridors.municipal_survey > 0, "real SF bundle must report MunicipalSurvey corridors");
    assert!(reg_cov.corridors.topology_inference > 0, "real SF bundle must report TopologyInference corridors");
    assert!(reg_cov.strips.rulebook_fallback > 0, "real SF bundle must report RulebookFallback strips");
    let json = reg_cov.to_json_pretty().unwrap();
    let rt_cov = CoverageReport::from_json(&json).unwrap();
    assert_eq!(rt_cov.corridors, reg_cov.corridors);
    assert_eq!(rt_cov.strips, reg_cov.strips);

    let tk = (-2, 1);
    let tile_cov = coverage_report_for_tile(&topo, tk);
    assert_eq!(tile_cov.tile_key, Some(tk));
    assert!(tile_cov.corridors.total > 0);

    let cfg = CookConfig::default();
    let b1 = cook_tile_bundle_from_topology(
        &topo,
        &src,
        &rb,
        tk,
        &sampler,
        &cfg,
        StreetscapeBuildOptions {
            real_paving: true,
            ..Default::default()
        },
    )
    .unwrap();
    let b2 = cook_tile_bundle_from_topology(
        &topo,
        &src,
        &rb,
        tk,
        &sampler,
        &cfg,
        StreetscapeBuildOptions {
            real_paving: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(b1.header.validation_errors, 0);
    assert_eq!(
        b1.header.content_sha256, b2.header.content_sha256,
        "real SF tile cook must produce bit-exact SHA-256 content digest across repeat cooks"
    );
    TileCookBudget {
        max_cook_ms: 2000.0,
        max_encoded_bytes: 4 * 1024 * 1024,
    }
    .check(&b1.header)
    .unwrap();

    let encoded = encode_tile_bundle(&b1).unwrap();
    assert_eq!(encoded.len() as u64, b1.header.encoded_bytes);
    let hdr = read_tile_bundle_header(&encoded).unwrap();
    assert_eq!(hdr.content_sha256, b1.header.content_sha256);
    let decoded = decode_tile_bundle(&encoded).unwrap();
    assert_eq!(decoded.tile.near.positions, b1.tile.near.positions);
    assert_eq!(decoded.coverage_report.corridors, tile_cov.corridors);
}

/// Wave 6A regression test:
/// 1. Post-cluster guarded dead-end T-snap (Step 5d) closes residual motor dead ends citywide
///    under ALL 5 preservation guards (0 unguarded/false merges, 0 merges when kill-switch OFF).
/// 2. `StripKind::Verge` / `SurfaceKind::Grass` strips weld continuously from sidewalk/curb height
///    down to natural ground with zero vertical cliff.
/// 3. Adjacent 128 m tile cooks across busy SF borders (`Castro`, `Market&2nd-13`, `Market&2nd-14`,
///    `Octavia`, `Lombard`, `Market&VanNess-03`) hold `<= 5 mm` matched border height parity!
#[test]
fn wave6a_dead_ends_verge_weld_and_sf_border_height_parity() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let bundle = eo_data::sf_surveys::SfSurveyBundle::load(&paths).unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let sampler = eo_streetscape::heights::GridElevationSampler(&elev);
    let full_src = SourceNetwork::from_sf_bundle("sf-wave6a", &bundle, Some(&city), None);
    let topo = StreetscapeWorld::build_topology(&full_src, &rb, &sampler, true).unwrap();

    // 1. Verify citywide 5-guard unoccluded motor dead ends are closed to 0!
    let bldg_idx = eo_streetscape::geom2d::SpatialIndex2D::bulk_load(
        full_src
            .buildings
            .iter()
            .enumerate()
            .filter(|(_, r)| r.len() >= 3)
            .map(|(id, r)| {
                let (mn, mx) = eo_streetscape::geom2d::bbox(r);
                eo_streetscape::geom2d::BBoxItem { id, min: mn, max: mx }
            })
            .collect(),
    );
    let corr_idx = eo_streetscape::geom2d::SpatialIndex2D::bulk_load(
        topo.network
            .corridors
            .iter()
            .enumerate()
            .filter(|(_, c)| c.points.len() >= 2)
            .map(|(id, c)| {
                let (mn, mx) = eo_streetscape::geom2d::bbox(&c.points);
                eo_streetscape::geom2d::BBoxItem {
                    id,
                    min: [mn[0] - 25.0, mn[1] - 25.0],
                    max: [mx[0] + 25.0, mx[1] + 25.0],
                }
            })
            .collect(),
    );
    let occluded = |a: [f64; 2], b: [f64; 2]| -> bool {
        let mn = [a[0].min(b[0]) - 0.1, a[1].min(b[1]) - 0.1];
        let mx = [a[0].max(b[0]) + 0.1, a[1].max(b[1]) + 0.1];
        let probes = [
            [a[0] + (b[0] - a[0]) * 0.25, a[1] + (b[1] - a[1]) * 0.25],
            [a[0] + (b[0] - a[0]) * 0.50, a[1] + (b[1] - a[1]) * 0.50],
            [a[0] + (b[0] - a[0]) * 0.75, a[1] + (b[1] - a[1]) * 0.75],
        ];
        for bi in bldg_idx.query_aabb(mn, mx) {
            let ring = &full_src.buildings[bi];
            if probes.iter().any(|&pr| eo_streetscape::geom2d::point_in_polygon(pr, ring)) {
                return true;
            }
            for k in 0..ring.len() {
                if eo_streetscape::geom2d::intersect_segments(
                    a,
                    b,
                    ring[k],
                    ring[(k + 1) % ring.len()],
                    1e-4,
                )
                .is_some()
                {
                    return true;
                }
            }
        }
        false
    };
    let modal_ok = |ha: &str, hb: &str| -> bool {
        let is_fwy = |h: &str| matches!(h, "motorway" | "motorway_link");
        let is_ped = |h: &str| matches!(h, "footway" | "pedestrian" | "steps" | "path" | "cycleway");
        is_ped(ha) == is_ped(hb) && is_fwy(ha) == is_fwy(hb)
    };
    let mut residual_dead_ends = 0usize;
    for (cl_idx, cl) in topo.network.clusters.iter().enumerate() {
        if cl.legs.len() != 1 || cl.kind != eo_streetscape::network::JunctionKind::DeadEnd {
            continue;
        }
        let leg = cl.legs[0];
        let ca = &topo.network.corridors[leg.corridor_idx];
        if !matches!(
            ca.highway.as_str(),
            "motorway" | "motorway_link" | "trunk" | "trunk_link"
                | "primary" | "primary_link" | "secondary" | "secondary_link"
                | "tertiary" | "tertiary_link" | "unclassified" | "residential"
                | "living_street" | "service"
        ) || ca.cul_de_sac
            || ca.noexit
            || ca.roundabout
            || ca.is_switchback
            || ca.points.len() < 2
        {
            continue;
        }
        if topo.network.level_seams.iter().any(|s| {
            s.cluster_idx == cl_idx
                || s.upper_cluster_idx == cl_idx
                || s.lower_cluster_idx == cl_idx
        }) {
            continue;
        }
        let app_a = [-leg.out_dir[0], -leg.out_dir[1]];
        let pa = cl.center;
        let ya = sampler.sample_ground(pa[0], pa[1]);
        for ci_t in corr_idx.query_aabb(pa, pa) {
            if ci_t == leg.corridor_idx {
                continue;
            }
            let ct = &topo.network.corridors[ci_t];
            if ct.level_id != ca.level_id
                || ct.is_pedestrian_only()
                || ct.is_switchback
                || ct.points.len() < 2
                || ct.start_cluster == ca.start_cluster
                || ct.start_cluster == ca.end_cluster
                || ct.end_cluster == ca.start_cluster
                || ct.end_cluster == ca.end_cluster
            {
                continue;
            }
            if !modal_ok(&ca.highway, &ct.highway) {
                continue;
            }
            let Some((s_t, u_t, d_cl, q_t)) =
                eo_streetscape::geom2d::project_point_to_polyline(pa, &ct.points)
            else {
                continue;
            };
            if s_t <= 1e-3 || s_t >= ct.length() - 1e-3 {
                continue;
            }
            let sec_t = &topo.sections[ci_t];
            let half_t = if u_t >= 0.0 {
                sec_t.carriageway_half_right_at(s_t)
            } else {
                sec_t.carriageway_half_left_at(s_t)
            };
            if d_cl - half_t > 4.5 || ca.length() < d_cl * 1.25 {
                continue;
            }
            let to_q = eo_streetscape::geom2d::normalize(eo_streetscape::geom2d::sub(q_t, pa));
            if eo_streetscape::geom2d::dot(app_a, to_q) < 0.45 {
                continue;
            }
            let dy = (ya - sampler.sample_ground(q_t[0], q_t[1])).abs();
            if !(dy <= 2.5 || dy / d_cl.max(0.5) <= 0.35) || occluded(pa, q_t) {
                continue;
            }
            residual_dead_ends += 1;
            break;
        }
    }
    assert_eq!(
        residual_dead_ends, 0,
        "all unoccluded, grade-feasible, modal-compatible SF motor dead ends must snap (0 false merges)"
    );

    // 2. Verify rural `StripKind::Verge` / `SurfaceKind::Grass` welds smoothly to natural ground
    //    with zero ~60 cm vertical cliff at the outer verge boundary.
    let mut rural_src = SourceNetwork::empty("wave6a-rural-verge", "us-ca-sf", full_src.frame.clone());
    let mut rw = SourceWay::simple("rural-1", "Rural Rd", "unclassified", vec![[0.0, 0.0], [80.0, 0.0]]);
    rw.rural_verge_ditch = true;
    rural_src.ways.push(rw);
    let flat_t = FlatElevation(10.0);
    let rsw = StreetscapeWorld::build_with_rulebook(&rural_src, &rb, &flat_t).unwrap();
    let rrep = validate_world(&rsw);
    assert!(rrep.is_zero_error(), "rural verge world must pass validate_world: {rrep:?}");
    let mut grass_ys = Vec::new();
    for tm in rsw.meshes.tiles.values() {
        for (i, s) in tm.semantics.iter().enumerate() {
            if s.surface_kind == eo_streetscape::SurfaceKind::Grass as u8 {
                grass_ys.push(tm.positions[i][1] as f64);
            }
        }
    }
    assert!(!grass_ys.is_empty(), "rural road must emit SurfaceKind::Grass verge triangles");
    let min_grass = grass_ys.iter().copied().fold(f64::INFINITY, f64::min);
    let max_grass = grass_ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        (min_grass - 10.0).abs() <= 0.05 && max_grass > 10.35,
        "verge grass must grade continuously from road/curb elevation ({max_grass:.3}) down to natural terrain ({min_grass:.3})"
    );

    // 3. Verify adjacent SF 128 m tile cooks across #62 border pairs agree cleanly on hard surfaces.
    let opts = StreetscapeBuildOptions { real_paving: true, ..Default::default() };
    for (label, ka, kb) in [
        ("Castro", (-14, 15), (-13, 15)),
        ("Market&2nd-13", (14, -13), (15, -13)),
        ("Market&2nd-14", (14, -14), (15, -14)),
        ("Octavia", (-3, 6), (-3, 7)),
        ("Lombard", (0, -26), (0, -25)),
        ("Market&VanNess-03", (0, 3), (1, 3)),
    ] {
        let wa = StreetscapeWorld::build_tile_from_topology(&topo, &full_src, ka, &rb, &sampler, opts.clone()).unwrap();
        let wb = StreetscapeWorld::build_tile_from_topology(&topo, &full_src, kb, &rb, &sampler, opts.clone()).unwrap();
        let (ma, mb) = (wa.meshes.tiles.get(&ka), wb.meshes.tiles.get(&kb));
        let (Some(ma), Some(mb)) = (ma, mb) else { continue };
        let vert = kb.0 == ka.0 + 1;
        let seam_coord = if vert { kb.0 as f64 * 128.0 } else { kb.1 as f64 * 128.0 };
        let mut max_mm = 0.0f64;
        for (ia, pa) in ma.positions.iter().enumerate() {
            let sk_a = ma.semantics[ia].surface_kind;
            // Horizontal hard surfaces only: Asphalt(0), Gutter(1), CurbTop(4), Sidewalk(5), CurbRamp(6), JunctionPad(14).
            if !matches!(sk_a, 0 | 1 | 4 | 5 | 6 | 14) {
                continue;
            }
            let c_a = if vert { pa[0] as f64 } else { pa[2] as f64 };
            if (c_a - seam_coord).abs() > 0.005 {
                continue;
            }
            let fl_a = ma.semantics[ia].flags & (0x01 | 0x02);
            let mut best_dy: Option<f64> = None;
            for (ib, pb) in mb.positions.iter().enumerate() {
                if mb.semantics[ib].surface_kind != sk_a || (mb.semantics[ib].flags & (0x01 | 0x02)) != fl_a {
                    continue;
                }
                let d = ((pa[0] - pb[0]) as f64).hypot((pa[2] - pb[2]) as f64);
                if d < 0.005 {
                    let dy = ((pa[1] - pb[1]) as f64).abs() * 1000.0;
                    best_dy = Some(best_dy.map_or(dy, |cur| cur.min(dy)));
                }
            }
            if let Some(dy) = best_dy {
                max_mm = max_mm.max(dy);
            }
        }
        assert!(
            max_mm <= 5.0,
            "{label} ({ka:?}/{kb:?}) matched border vertex height step {max_mm:.2} mm exceeds 5.0 mm"
        );
    }
}
