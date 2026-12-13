//! Integration tests for Wave 2B-1 (`geom-multimodal`):
//! - S2 policy-driven bike+parking order, TWLTL, tramway+platform, floating bus islands,
//!   angled back-in bays, bulb-outs, mid-block refuge islands, parallel acceleration lanes,
//!   and universal post-trim/post-shedding carriageway & sidewalk/verge tapers.
//! - S3 post-shedding taper refresh and multimodal junctions (protected intersections with
//!   corner refuge islands, SlipLaneTriangle pork-chop islands, Standard/Mini/Turbo roundabouts,
//!   and DivergingDiamond crossovers).
//! - S4 continuous mitered corner sidewalks (0 `dot >= 0.998` holes), rural `StripKind::Verge`
//!   T-corner aprons, smooth exterior walk tapers, and block-vs-exterior tile-seam parity.

use eo_data::standards::Rulebook;
use eo_data::street_contract::{BikeSeparationKind, RoundaboutKind};
use eo_streetscape::blocks::build_blocks_and_sidewalks_with_enclosure;
use eo_streetscape::geom2d::{
    P2, add, dist, distance_to_ring_boundary, dot, left_normal, normalize, point_in_polygon,
    polygon_area, scale, sub,
};
use eo_streetscape::hardset::SF_HARD_SET;
use eo_streetscape::heights::{FlatElevation, GridElevationSampler};
use eo_streetscape::ingest::{
    GlobalFrame, ParkingSideHint, PlacementHint, RailwayKind, SourceNetwork, SourceOneway,
    SourceWay,
};
use eo_streetscape::network::{JunctionKind, clean_network};
use eo_streetscape::section::{LaneRole, StripKind, TaperKind, build_sections, solve_joint_tapers};
use eo_streetscape::validate::validate_world;
use eo_streetscape::{StreetscapeBuildOptions, StreetscapeWorld};

fn blank_source(name: &str, rb_id: &str) -> SourceNetwork {
    SourceNetwork::empty(name, rb_id, GlobalFrame::at_lat_lon(37.7749, -122.4194, 1.0))
}

/// Measure max post-trim collinear 2-leg carriageway step and sidewalk/verge step across `world`.
fn max_collinear_post_trim_steps(world: &StreetscapeWorld) -> (f64, f64, usize) {
    let mut max_carr = 0.0f64;
    let mut max_walk = 0.0f64;
    let mut joints_checked = 0usize;
    for cl in &world.network.clusters {
        if cl.legs.len() != 2 {
            continue;
        }
        let a = cl.legs[0];
        let b = cl.legs[1];
        if a.corridor_idx == b.corridor_idx {
            continue;
        }
        let ca = &world.network.corridors[a.corridor_idx];
        let cb = &world.network.corridors[b.corridor_idx];
        if ca.is_pedestrian_only() || cb.is_pedestrian_only() {
            continue;
        }
        if dot(a.out_dir, b.out_dir) > -0.75 {
            continue;
        }
        let tca = &world.junctions.trimmed_corridors[a.corridor_idx];
        let tcb = &world.junctions.trimmed_corridors[b.corridor_idx];
        let sa = if a.at_start {
            tca.trim_start_m
        } else {
            (ca.length() - tca.trim_end_m).max(0.0)
        };
        let sb = if b.at_start {
            tcb.trim_start_m
        } else {
            (cb.length() - tcb.trim_end_m).max(0.0)
        };
        let seca = &world.sections[a.corridor_idx];
        let secb = &world.sections[b.corridor_idx];
        let swap = a.at_start == b.at_start;

        let ca_l = seca.carriageway_half_left_at(sa);
        let ca_r = seca.carriageway_half_right_at(sa);
        let cb_l = secb.carriageway_half_left_at(sb);
        let cb_r = secb.carriageway_half_right_at(sb);
        let (cb_ml, cb_mr) = if swap { (cb_r, cb_l) } else { (cb_l, cb_r) };
        let c_step = (ca_l - cb_ml).abs().max((ca_r - cb_mr).abs());
        max_carr = max_carr.max(c_step);

        let wa_l = seca.walk_left_at(sa);
        let wa_r = seca.walk_right_at(sa);
        let wb_l = secb.walk_left_at(sb);
        let wb_r = secb.walk_right_at(sb);
        let (wb_ml, wb_mr) = if swap { (wb_r, wb_l) } else { (wb_l, wb_r) };
        let w_step = (wa_l - wb_ml).abs().max((wa_r - wb_mr).abs());
        max_walk = max_walk.max(w_step);

        joints_checked += 1;
    }
    (max_carr, max_walk, joints_checked)
}

/// Count uncovered ground junction `CornerFillet` midpoints probed `0.65 m` outward
/// (matching `@gap-auditor` `#6` §3 `exterior_walk_gaps` acceptance gate).
fn count_uncovered_corner_fillets(world: &StreetscapeWorld) -> usize {
    let inside_road = |p: P2| -> bool {
        for tc in &world.junctions.trimmed_corridors {
            if tc.level_id == 0 && tc.all_carriageway_polygons().any(|poly| point_in_polygon(p, poly)) {
                return true;
            }
        }
        for j in &world.junctions.junctions {
            if j.level_id == 0
                && point_in_polygon(p, &j.polygon)
                && !j.holes.iter().any(|h| point_in_polygon(p, h))
            {
                return true;
            }
        }
        false
    };
    let covered_by_walk = |p: P2| -> bool {
        if world
            .blocks
            .blocks
            .iter()
            .any(|b| point_in_polygon(p, &b.kerb_loop) || distance_to_ring_boundary(p, &b.kerb_loop) <= 0.08)
        {
            return true;
        }
        world.blocks.exterior_strips.iter().any(|ext| {
            (point_in_polygon(p, &ext.polygon) || distance_to_ring_boundary(p, &ext.polygon) <= 0.08)
                && !ext.holes.iter().any(|h| point_in_polygon(p, h))
        })
    };

    let mut uncovered = 0usize;
    for j in &world.junctions.junctions {
        if j.level_id != 0 || j.polygon.len() < 3 || j.leg_mouths.len() < 2 {
            continue;
        }
        for f in &j.corner_fillets {
            if f.kerb_points.len() < 2 || f.leg_a >= j.leg_mouths.len() || f.leg_b >= j.leg_mouths.len() {
                continue;
            }
            let la = &j.leg_mouths[f.leg_a];
            let lb = &j.leg_mouths[f.leg_b];
            let ca = &world.network.corridors[la.corridor_idx];
            let cb = &world.network.corridors[lb.corridor_idx];
            if matches!(ca.highway.as_str(), "motorway" | "motorway_link")
                && matches!(cb.highway.as_str(), "motorway" | "motorway_link")
            {
                continue;
            }
            if ca.is_switchback || cb.is_switchback {
                continue;
            }
            let sa = &world.sections[la.corridor_idx];
            let sb = &world.sections[lb.corridor_idx];
            let tca = &world.junctions.trimmed_corridors[la.corridor_idx];
            let tcb = &world.junctions.trimmed_corridors[lb.corridor_idx];
            let s_a = if la.at_start {
                tca.trim_start_m
            } else {
                (ca.length() - tca.trim_end_m).max(0.0)
            };
            let s_b = if lb.at_start {
                tcb.trim_start_m
            } else {
                (cb.length() - tcb.trim_end_m).max(0.0)
            };
            let wa_face = if la.at_start { sa.walk_right_at(s_a) } else { sa.walk_left_at(s_a) };
            let wb_face = if lb.at_start { sb.walk_left_at(s_b) } else { sb.walk_right_at(s_b) };
            let va_face = if ca.rural_verge_ditch {
                if la.at_start { sa.verge_right_at(s_a) } else { sa.verge_left_at(s_a) }
            } else {
                0.0
            };
            let vb_face = if cb.rural_verge_ditch {
                if lb.at_start { sb.verge_left_at(s_b) } else { sb.verge_right_at(s_b) }
            } else {
                0.0
            };
            let expects_cover = wa_face > 0.1 || wb_face > 0.1 || va_face > 0.1 || vb_face > 0.1;
            if !expects_cover {
                continue;
            }
            let mid_idx = f.kerb_points.len() / 2;
            let (p0, p1) = if mid_idx > 0 {
                (f.kerb_points[mid_idx - 1], f.kerb_points[mid_idx])
            } else {
                (f.kerb_points[0], f.kerb_points[1])
            };
            let d = sub(p1, p0);
            if d[0].hypot(d[1]) < 1e-4 {
                continue;
            }
            let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
            let mut out_n = left_normal(normalize(d));
            let in_pos = point_in_polygon(add(mid, scale(out_n, 0.04)), &j.polygon)
                || point_in_polygon(add(mid, scale(out_n, 0.20)), &j.polygon);
            let in_neg = point_in_polygon(sub(mid, scale(out_n, 0.04)), &j.polygon)
                || point_in_polygon(sub(mid, scale(out_n, 0.20)), &j.polygon);
            if in_pos && !in_neg {
                out_n = scale(out_n, -1.0);
            }
            let probe = add(mid, scale(out_n, 0.65));
            let probe_far = add(mid, scale(out_n, 1.35));
            if inside_road(probe) || inside_road(probe_far) {
                continue;
            }
            // Skip pinched interior gore pockets surrounded by ground carriageways on opposing
            // sides within 1.4 m (which `blocks.rs` intentionally keeps unpaved per `multi_road_merge`).
            let mut road_dirs: Vec<P2> = Vec::new();
            for k in 0..8 {
                let a = k as f64 * std::f64::consts::FRAC_PI_4;
                let dir = [a.cos(), a.sin()];
                if inside_road(add(probe, scale(dir, 0.70))) || inside_road(add(probe, scale(dir, 1.40))) {
                    road_dirs.push(dir);
                }
            }
            let pinched_gore = road_dirs.iter().enumerate().any(|(i, &da)| {
                road_dirs[i + 1..].iter().any(|&db| dot(da, db) < -0.45)
            });
            if pinched_gore {
                continue;
            }
            if !covered_by_walk(probe) {
                uncovered += 1;
            }
        }
    }
    uncovered
}

#[test]
fn universal_post_trim_tapers_close_motorway_cross_class_both_ends_and_reversed_parity_steps() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();

    // 1. Motorway 4-lane -> 1-lane motorway_link (diff > 5.0 m!) + slight 18 deg bend (non-zero trim!).
    let mut src_fwy = blank_source("fwy-step", "us-ca-sf");
    let mut mway = SourceWay::simple("mway-1", "US 101", "motorway", vec![[0.0, 0.0], [90.0, 0.0]]);
    mway.oneway = SourceOneway::Forward;
    mway.lanes = Some(4);
    let mut ramp = SourceWay::simple("ramp-1", "Off Ramp", "motorway_link", vec![[90.0, 0.0], [170.0, 22.0]]);
    ramp.oneway = SourceOneway::Forward;
    ramp.lanes = Some(1);
    src_fwy.ways.extend([mway, ramp]);
    let w_fwy = StreetscapeWorld::build_with_rulebook(&src_fwy, &rb, &FlatElevation(0.0)).unwrap();
    let rep_fwy = validate_world(&w_fwy);
    assert!(rep_fwy.is_zero_error(), "motorway taper validation failed: {rep_fwy:?}");
    let (mc_fwy, mw_fwy, jc_fwy) = max_collinear_post_trim_steps(&w_fwy);
    assert_eq!(jc_fwy, 1);
    assert!(mc_fwy <= 0.02, "motorway post-trim carriageway step {mc_fwy:.4}m > 0.02m");
    assert!(mw_fwy <= 0.05, "motorway post-trim walk step {mw_fwy:.4}m > 0.05m");

    // 2. Cross-class + Both-ends-tapered corridor (`residential 2.2m walk -> primary 5.0m walk -> rural 0m walk`)!
    let mut src_chain = blank_source("both-ends-cross-class", "us-ca-sf");
    let mut w_res = SourceWay::simple("seg-res", "Side St", "residential", vec![[0.0, 0.0], [60.0, 0.0]]);
    w_res.lanes = Some(2);
    w_res.sidewalk_left_m = Some(2.2);
    w_res.sidewalk_right_m = Some(2.2);

    let mut w_pri = SourceWay::simple("seg-pri", "Market Corridor", "primary", vec![[60.0, 0.0], [140.0, 8.0]]);
    w_pri.lanes = Some(4);
    w_pri.sidewalk_left_m = Some(5.0);
    w_pri.sidewalk_right_m = Some(5.0);
    w_pri.parking_left = ParkingSideHint::Parallel;
    w_pri.parking_right = ParkingSideHint::Parallel;

    let mut w_rur = SourceWay::simple("seg-rur", "Coast Hwy", "unclassified", vec![[140.0, 8.0], [210.0, 8.0]]);
    w_rur.lanes = Some(2);
    w_rur.kerb_free = true;
    w_rur.rural_verge_ditch = true;
    src_chain.ways.extend([w_res, w_pri, w_rur]);

    let w_chain = StreetscapeWorld::build_with_rulebook(&src_chain, &rb, &FlatElevation(0.0)).unwrap();
    let rep_chain = validate_world(&w_chain);
    assert!(rep_chain.is_zero_error(), "chain validation failed: {rep_chain:?}");
    let (mc_ch, mw_ch, jc_ch) = max_collinear_post_trim_steps(&w_chain);
    assert_eq!(jc_ch, 2, "expected 2 collinear joints across res->pri->rural");
    assert!(mc_ch <= 0.02, "cross-class/both-ends carriageway step {mc_ch:.4}m > 0.02m");
    assert!(mw_ch <= 0.05, "cross-class/both-ends sidewalk step {mw_ch:.4}m > 0.05m");

    // Verify middle primary corridor actually received BOTH independent start and end tapers!
    let pri_idx = w_chain
        .network
        .corridors
        .iter()
        .position(|c| c.highway == "primary")
        .unwrap();
    let pri_sec = &w_chain.sections[pri_idx];
    let wc_tapers: Vec<_> = pri_sec
        .tapers
        .iter()
        .filter(|t| t.kind == TaperKind::WidthChange && !t.is_bulbout)
        .collect();
    assert_eq!(wc_tapers.len(), 2, "middle wide corridor must carry independent start + end tapers");
    assert!(
        wc_tapers.iter().any(|t| !t.expanding) && wc_tapers.iter().any(|t| t.expanding),
        "must have one start taper (expanding=false) and one end taper (expanding=true)"
    );
    let s_taper = wc_tapers.iter().find(|t| !t.expanding).unwrap();
    let e_taper = wc_tapers.iter().find(|t| t.expanding).unwrap();
    assert!(
        s_taper.s_end <= e_taper.s_start + 1e-6,
        "start taper end {:.3} must not overlap end taper start {:.3}",
        s_taper.s_end,
        e_taper.s_start
    );
    assert!(pri_sec.walk_tapers.len() >= 2, "middle corridor must taper sidewalks at both ends");

    // 3. Reversed lateral parity (`a.at_start == b.at_start`, BOTH corridors start at the shared joint!)
    //    with asymmetric sidewalks and asymmetric carriageway placement!
    let mut src_rev = blank_source("reversed-parity", "us-ca-sf");
    let mut a_way = SourceWay::simple("rev-a", "Asym Ave", "primary", vec![[0.0, 0.0], [-70.0, 0.0]]);
    a_way.lanes = Some(4);
    a_way.placement = PlacementHint::LeftOf(2);
    a_way.sidewalk_left_m = Some(5.2);
    a_way.sidewalk_right_m = Some(2.0);
    let mut b_way = SourceWay::simple("rev-b", "Asym Ave", "secondary", vec![[0.0, 0.0], [70.0, 0.0]]);
    b_way.lanes = Some(2);
    b_way.sidewalk_left_m = Some(4.8);
    b_way.sidewalk_right_m = Some(2.1);
    src_rev.ways.extend([a_way, b_way]);

    let w_rev = StreetscapeWorld::build_with_rulebook(&src_rev, &rb, &FlatElevation(0.0)).unwrap();
    let rep_rev = validate_world(&w_rev);
    assert!(rep_rev.is_zero_error(), "reversed parity validation failed: {rep_rev:?}");
    let cl_rev = w_rev.network.clusters.iter().find(|c| c.legs.len() == 2).unwrap();
    assert_eq!(
        cl_rev.legs[0].at_start, cl_rev.legs[1].at_start,
        "test must exercise a.at_start == b.at_start reversed parity"
    );
    let (mc_rev, mw_rev, _) = max_collinear_post_trim_steps(&w_rev);
    assert!(mc_rev <= 0.02, "reversed parity carriageway step {mc_rev:.4}m > 0.02m");
    assert!(mw_rev <= 0.05, "reversed parity sidewalk step {mw_rev:.4}m > 0.05m");

    // 4. Idempotency check on `solve_joint_tapers`.
    let mut secs_clone = w_chain.sections.clone();
    let ts: Vec<f64> = w_chain.junctions.trimmed_corridors.iter().map(|tc| tc.trim_start_m).collect();
    let te: Vec<f64> = w_chain.junctions.trimmed_corridors.iter().map(|tc| tc.trim_end_m).collect();
    solve_joint_tapers(&w_chain.network, &mut secs_clone, &ts, &te, &rb).unwrap();
    let len_after_1: Vec<usize> = secs_clone.iter().map(|s| s.tapers.len() + s.walk_tapers.len()).collect();
    solve_joint_tapers(&w_chain.network, &mut secs_clone, &ts, &te, &rb).unwrap();
    let len_after_2: Vec<usize> = secs_clone.iter().map(|s| s.tapers.len() + s.walk_tapers.len()).collect();
    assert_eq!(len_after_1, len_after_2, "solve_joint_tapers must be strictly idempotent");
}

#[test]
fn real_sf_market_5th_peralta_presidio_have_zero_post_trim_steps_and_zero_corner_holes() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let sampler = GridElevationSampler(&elev);

    // Check ALL 33 real SF hard-set sites (including Market/Van Ness, Presidio Pkwy 12.8m step,
    // Octavia, 5th/Harrison, Bayshore, Castro, Taraval/Sunset, Geary/Masonic, Peralta)!
    let mut checked_sites = 0usize;
    let mut total_joints = 0usize;
    let mut total_uncovered = 0usize;
    for site in SF_HARD_SET {
        let src = SourceNetwork::from_sf_sim_source(
            site.id,
            &sim,
            None,
            Some((site.game_xz(), site.radius_m)),
        );
        if src.ways.is_empty() {
            continue;
        }
        let world = StreetscapeWorld::build(&src, &sampler).unwrap();
        let rep = validate_world(&world);
        assert!(
            rep.is_zero_error(),
            "real SF site {} failed validate_world: {rep:?}",
            site.id
        );
        let (max_c, max_w, jc) = max_collinear_post_trim_steps(&world);
        assert!(
            max_c <= 0.20,
            "real SF site {} had post-trim carriageway step {:.3}m > 0.20m",
            site.id,
            max_c
        );
        assert!(
            max_w <= 0.25,
            "real SF site {} had post-trim sidewalk step {:.3}m > 0.25m",
            site.id,
            max_w
        );
        let corner_gaps = count_uncovered_corner_fillets(&world);
        if corner_gaps > 0 {
            eprintln!("SF site {} has {corner_gaps} uncovered corner fillets", site.id);
        }
        total_uncovered += corner_gaps;
        total_joints += jc;
        checked_sites += 1;
    }
    assert_eq!(checked_sites, SF_HARD_SET.len());
    assert!(total_joints >= 10, "expected >= 10 collinear 2-leg joints across SF_HARD_SET");
    assert_eq!(
        total_uncovered, 0,
        "SF_HARD_SET had {total_uncovered} uncovered curbed corner fillets!"
    );
}

#[test]
fn curbed_fillet_high_dot_chords_and_rural_t_corners_have_zero_sidewalk_or_verge_gaps() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();

    // 1. Curved T-junction whose circular corner fillets have dense chords (`dot >= 0.998`)!
    let mut src_t = blank_source("curbed-t-fillet", "us-ca-sf");
    let mut main = SourceWay::simple("t-main", "Taraval St", "secondary", vec![[-60.0, 0.0], [60.0, 0.0]]);
    main.lanes = Some(2);
    main.sidewalk_left_m = Some(3.2);
    main.sidewalk_right_m = Some(3.2);
    let mut stem = SourceWay::simple("t-stem", "15th Ave", "residential", vec![[0.0, 0.0], [0.0, 55.0]]);
    stem.lanes = Some(2);
    stem.sidewalk_left_m = Some(2.4);
    stem.sidewalk_right_m = Some(2.4);
    src_t.ways.extend([main, stem]);

    let w_t = StreetscapeWorld::build_with_rulebook(&src_t, &rb, &FlatElevation(0.0)).unwrap();
    assert!(validate_world(&w_t).is_zero_error());
    assert_eq!(
        count_uncovered_corner_fillets(&w_t),
        0,
        "curbed T-junction must have ZERO corner sidewalk holes across curved fillets"
    );

    // 2. Real World Hard Set `rural-kerb-free-verge-ditch`: all 3 rural T-corners covered by `StripKind::Verge`!
    let src_rural = eo_streetscape::ingest::build_world_hardset_network("rural-kerb-free-verge-ditch").unwrap();
    let w_rural = StreetscapeWorld::build(&src_rural, &FlatElevation(0.0)).unwrap();
    assert!(validate_world(&w_rural).is_zero_error());
    assert_eq!(
        count_uncovered_corner_fillets(&w_rural),
        0,
        "rural-kerb-free-verge-ditch must have 0 uncovered rural T-corner notches!"
    );
    let rural_verge_corners = w_rural
        .blocks
        .exterior_strips
        .iter()
        .filter(|e| e.kind == StripKind::Verge)
        .count();
    assert!(
        rural_verge_corners >= 3,
        "expected continuous StripKind::Verge strips + corner aprons, got {rural_verge_corners}"
    );
}

#[test]
fn policy_driven_bike_parking_orders_and_all_s2_multimodal_cross_sections() {
    let rb_sf = Rulebook::bundled("us-ca-sf").unwrap();
    let rb_ams = Rulebook::bundled("nl-amsterdam").unwrap();

    // 1. SF Class II (`Painted` + `Parallel`): Travel -> BikeOnly -> Parking -> Curb
    let mut src_c2 = blank_source("sf-class2", "us-ca-sf");
    let mut w_c2 = SourceWay::simple("c2", "Valencia Class II", "secondary", vec![[0.0, 0.0], [80.0, 0.0]]);
    w_c2.lanes = Some(2);
    w_c2.bike_left = true;
    w_c2.bike_right = true;
    w_c2.bike_sep_left = BikeSeparationKind::Painted;
    w_c2.bike_sep_right = BikeSeparationKind::Painted;
    w_c2.parking_left = ParkingSideHint::Parallel;
    w_c2.parking_right = ParkingSideHint::Parallel;
    src_c2.ways.push(w_c2);
    let secs_c2 = build_sections(&clean_network(&src_c2, &rb_sf).unwrap(), &rb_sf).unwrap();
    let right_kinds_c2: Vec<StripKind> = secs_c2[0]
        .strips
        .iter()
        .filter(|s| s.center_u() > 0.0 && matches!(s.kind, StripKind::Travel | StripKind::BikeOnly | StripKind::Parking))
        .map(|s| s.kind)
        .collect();
    assert_eq!(
        right_kinds_c2,
        vec![StripKind::Travel, StripKind::BikeOnly, StripKind::Parking],
        "SF Class II must order Travel -> BikeOnly -> Parking -> Curb"
    );

    // 2. SF Class IV `B_PARKING` (`ParkingProtected` + `Parallel`): Travel -> Parking -> BikeBuffer -> BikeOnly -> Curb
    let mut src_c4 = blank_source("sf-class4-bparking", "us-ca-sf");
    let mut w_c4 = SourceWay::simple("c4", "Polk B_PARKING", "secondary", vec![[0.0, 0.0], [80.0, 0.0]]);
    w_c4.lanes = Some(2);
    w_c4.bike_left = true;
    w_c4.bike_right = true;
    w_c4.bike_sep_left = BikeSeparationKind::ParkingProtected;
    w_c4.bike_sep_right = BikeSeparationKind::ParkingProtected;
    w_c4.parking_left = ParkingSideHint::Parallel;
    w_c4.parking_right = ParkingSideHint::Parallel;
    src_c4.ways.push(w_c4);
    let secs_c4 = build_sections(&clean_network(&src_c4, &rb_sf).unwrap(), &rb_sf).unwrap();
    let right_kinds_c4: Vec<StripKind> = secs_c4[0]
        .strips
        .iter()
        .filter(|s| {
            s.center_u() > 0.0
                && matches!(
                    s.kind,
                    StripKind::Travel | StripKind::Parking | StripKind::BikeBuffer | StripKind::BikeOnly
                )
        })
        .map(|s| s.kind)
        .collect();
    assert_eq!(
        right_kinds_c4,
        vec![StripKind::Travel, StripKind::Parking, StripKind::BikeBuffer, StripKind::BikeOnly],
        "SF Class IV B_PARKING must order Travel -> Floating Parking -> Buffer -> Curbside BikeOnly -> Curb"
    );

    // 3. Amsterdam (`CurbsideSeparated` policy) with `ConcreteCurb` + `Parallel`
    let mut src_ams = blank_source("ams-sep", "nl-amsterdam");
    let mut w_ams = SourceWay::simple("ams1", "Weesperstraat", "secondary", vec![[0.0, 0.0], [80.0, 0.0]]);
    w_ams.lanes = Some(2);
    w_ams.bike_left = true;
    w_ams.bike_right = true;
    w_ams.bike_sep_left = BikeSeparationKind::ConcreteCurb;
    w_ams.bike_sep_right = BikeSeparationKind::ConcreteCurb;
    w_ams.parking_left = ParkingSideHint::Parallel;
    w_ams.parking_right = ParkingSideHint::Parallel;
    src_ams.ways.push(w_ams);
    let secs_ams = build_sections(&clean_network(&src_ams, &rb_ams).unwrap(), &rb_ams).unwrap();
    let right_kinds_ams: Vec<StripKind> = secs_ams[0]
        .strips
        .iter()
        .filter(|s| {
            s.center_u() > 0.0
                && matches!(
                    s.kind,
                    StripKind::Travel | StripKind::Parking | StripKind::BikeBuffer | StripKind::BikeOnly
                )
        })
        .map(|s| s.kind)
        .collect();
    assert_eq!(
        right_kinds_ams,
        vec![StripKind::Travel, StripKind::Parking, StripKind::BikeBuffer, StripKind::BikeOnly]
    );

    // 4. TWLTL (`lanes_both_ways = 1`) + Angled 45° back-in parking + Bulb-outs
    let mut src_twltl = blank_source("twltl-angled-bulbout", "us-ca-sf");
    let mut w_tw = SourceWay::simple("tw1", "Geary TWLTL", "primary", vec![[0.0, 0.0], [100.0, 0.0]]);
    w_tw.lanes = Some(5);
    w_tw.lanes_both_ways = Some(1);
    w_tw.parking_right = ParkingSideHint::Angled45;
    w_tw.parking_back_in_right = true;
    w_tw.parking_left = ParkingSideHint::Parallel;
    w_tw.bulbout_start = true;
    w_tw.bulbout_end = true;
    src_twltl.ways.push(w_tw);
    let secs_tw = build_sections(&clean_network(&src_twltl, &rb_sf).unwrap(), &rb_sf).unwrap();
    let s_tw = &secs_tw[0];
    assert!(
        s_tw.strips
            .iter()
            .any(|s| s.kind == StripKind::TwoWayLeftTurn && s.role == Some(LaneRole::TwoWayLeftTurn) && s.direction == 0),
        "must emit centered TwoWayLeftTurn strip"
    );
    let angled = s_tw
        .strips
        .iter()
        .find(|s| s.kind == StripKind::Parking && s.parking_hint == ParkingSideHint::Angled45)
        .expect("must emit Angled45 parking strip");
    assert!(angled.parking_back_in, "parking_back_in must be preserved on StripSpec");
    assert!(
        s_tw.strips.iter().any(|s| s.kind == StripKind::BulbOut),
        "bulbout_start/end must emit StripKind::BulbOut"
    );
    assert!(
        s_tw.walk_left_at(0.0) > s_tw.walk_left_at(50.0) + 0.5,
        "bulb-out must widen sidewalk at start approach"
    );
    assert!(
        s_tw.carriageway_half_left_at(0.0) < s_tw.carriageway_half_left_at(50.0) - 0.5,
        "bulb-out must narrow carriageway into parking zone at start approach"
    );

    // 5. Tramway + TransitPlatform + Floating Bus Island (bike behind platform!)
    let mut src_tram = blank_source("tram-floating-bus", "us-ca-sf");
    let mut w_tram = SourceWay::simple("tr1", "Market Tram", "primary", vec![[0.0, 0.0], [90.0, 0.0]]);
    w_tram.lanes = Some(2);
    w_tram.railway = Some(RailwayKind::Tram);
    w_tram.floating_bus_island_right = true;
    w_tram.bike_right = true;
    w_tram.bike_sep_right = BikeSeparationKind::ConcreteCurb;
    src_tram.ways.push(w_tram);
    let secs_tr = build_sections(&clean_network(&src_tram, &rb_sf).unwrap(), &rb_sf).unwrap();
    let s_tr = &secs_tr[0];
    assert!(
        s_tr.strips.iter().any(|s| s.kind == StripKind::Tramway && s.role == Some(LaneRole::TramOnly)),
        "must emit Tramway with LaneRole::TramOnly"
    );
    assert!(
        s_tr.strips.iter().any(|s| s.kind == StripKind::TransitPlatform),
        "must emit TransitPlatform"
    );
    let float_plat = s_tr
        .strips
        .iter()
        .filter(|s| s.kind == StripKind::TransitPlatform && s.center_u() > 0.5)
        .next()
        .expect("floating bus island TransitPlatform on right side");
    let bike_r = s_tr
        .strips
        .iter()
        .find(|s| s.kind == StripKind::BikeOnly && s.center_u() > 0.0)
        .expect("curbside BikeOnly behind floating bus island");
    assert!(
        float_plat.center_u() < bike_r.center_u(),
        "floating bus island ({:.2}) must sit INBOARD of curbside bikeway ({:.2})",
        float_plat.center_u(),
        bike_r.center_u()
    );

    // 6. Mid-block Refuge Island
    let mut src_ref = blank_source("refuge-island", "us-ca-sf");
    let mut w_ref = SourceWay::simple("ref1", "Fulton St", "secondary", vec![[0.0, 0.0], [80.0, 0.0]]);
    w_ref.lanes = Some(4);
    w_ref.refuge_island = true;
    src_ref.ways.push(w_ref);
    let secs_ref = build_sections(&clean_network(&src_ref, &rb_sf).unwrap(), &rb_sf).unwrap();
    let ref_strip = secs_ref[0]
        .strips
        .iter()
        .find(|s| s.kind == StripKind::RefugeIsland)
        .expect("must emit mid-block RefugeIsland strip");
    assert!(
        ref_strip.width() >= rb_sf.pedestrian_refuge_min_width().unwrap().min_width_m - 1e-4,
        "RefugeIsland width must satisfy Rulebook pedestrian-refuge-island-min-width"
    );

    // 7. Parallel Acceleration Lane on MergeGore
    let mut src_mg = blank_source("merge-gore-accel", "us-ca-sf");
    let mut m_in = SourceWay::simple("m-in", "I-280", "motorway", vec![[-80.0, 0.0], [0.0, 0.0]]);
    m_in.oneway = SourceOneway::Forward;
    m_in.lanes = Some(3);
    let mut m_out = SourceWay::simple("m-out", "I-280", "motorway", vec![[0.0, 0.0], [110.0, 0.0]]);
    m_out.oneway = SourceOneway::Forward;
    m_out.lanes = Some(3);
    let mut on_ramp = SourceWay::simple("on-ramp", "On Ramp", "motorway_link", vec![[-60.0, 22.0], [0.0, 0.0]]);
    on_ramp.oneway = SourceOneway::Forward;
    on_ramp.lanes = Some(1);
    src_mg.ways.extend([m_in, m_out, on_ramp]);
    let w_mg = StreetscapeWorld::build_with_rulebook(&src_mg, &rb_sf, &FlatElevation(0.0)).unwrap();
    assert!(validate_world(&w_mg).is_zero_error());
    assert!(
        w_mg.network.clusters.iter().any(|c| c.kind == JunctionKind::MergeGore),
        "expected MergeGore cluster"
    );
    assert!(
        w_mg.sections.iter().any(|s| {
            s.strips
                .iter()
                .any(|st| st.kind == StripKind::AccelerationLane && st.role == Some(LaneRole::AccelerationMerge))
        }),
        "entering MergeGore ramp must emit StripKind::AccelerationLane"
    );
    assert!(
        w_mg.sections
            .iter()
            .any(|s| s.tapers.iter().any(|t| t.kind == TaperKind::ParallelAccelLane)),
        "receiving MergeGore mainline must emit TaperKind::ParallelAccelLane"
    );
}

#[test]
fn multimodal_s3_junctions_emit_protected_refuges_porkchop_roundabouts_and_ddi_islands() {
    let rb_sf = Rulebook::bundled("us-ca-sf").unwrap();

    // 1. Protected Intersection (`corner_refuge_islands` strictly inside bike ring!)
    let mut src_pi = blank_source("protected-intersection", "us-ca-sf");
    let mut ns = SourceWay::simple("ns", "Polk St", "secondary", vec![[0.0, -70.0], [0.0, 70.0]]);
    ns.lanes = Some(2);
    ns.bike_left = true;
    ns.bike_right = true;
    ns.bike_sep_left = BikeSeparationKind::ParkingProtected;
    ns.bike_sep_right = BikeSeparationKind::ParkingProtected;
    ns.parking_left = ParkingSideHint::Parallel;
    ns.parking_right = ParkingSideHint::Parallel;
    let mut ew = SourceWay::simple("ew", "McAllister St", "secondary", vec![[-70.0, 0.0], [70.0, 0.0]]);
    ew.lanes = Some(2);
    ew.bike_left = true;
    ew.bike_right = true;
    ew.bike_sep_left = BikeSeparationKind::ConcreteCurb;
    ew.bike_sep_right = BikeSeparationKind::ConcreteCurb;
    src_pi.ways.extend([ns, ew]);

    let w_pi = StreetscapeWorld::build_with_rulebook(&src_pi, &rb_sf, &FlatElevation(0.0)).unwrap();
    assert!(validate_world(&w_pi).is_zero_error());
    let j_pi = w_pi
        .junctions
        .junctions
        .iter()
        .find(|j| j.leg_mouths.len() == 4)
        .expect("4-leg protected intersection");
    assert!(
        !j_pi.corner_refuge_islands.is_empty(),
        "protected intersection must emit raised corner_refuge_islands"
    );
    let bike_min = rb_sf.bike_lane_width_min().unwrap();
    for isl in &j_pi.corner_refuge_islands {
        assert!(polygon_area(isl) >= 0.45);
        for &v in isl {
            assert!(point_in_polygon(v, &j_pi.polygon), "refuge island vertex must lie inside junction");
            assert!(
                distance_to_ring_boundary(v, &j_pi.polygon) >= bike_min * 0.65,
                "corner refuge island must stay strictly inside bike ring"
            );
        }
    }

    // 2. Channelized Slip Lane (`JunctionKind::SlipLaneTriangle` with raised pork-chop island!)
    let mut src_slip = blank_source("slip-lane-porkchop", "us-ca-sf");
    let mut ew_a = SourceWay::simple("sl-ew1", "Main Ave", "primary", vec![[-80.0, 0.0], [0.0, 0.0]]);
    ew_a.lanes = Some(2);
    let mut ew_b = SourceWay::simple("sl-ew2", "Main Ave", "primary", vec![[0.0, 0.0], [80.0, 0.0]]);
    ew_b.lanes = Some(2);
    let mut ns_a = SourceWay::simple("sl-ns1", "Cross Blvd", "primary", vec![[0.0, -80.0], [0.0, 0.0]]);
    ns_a.lanes = Some(2);
    let mut ns_b = SourceWay::simple("sl-ns2", "Cross Blvd", "primary", vec![[0.0, 0.0], [0.0, 80.0]]);
    ns_b.lanes = Some(2);
    let mut slip = SourceWay::simple("sl-conn", "Right Turn Slip", "primary_link", vec![[-26.0, 0.0], [0.0, 26.0]]);
    slip.oneway = SourceOneway::Forward;
    slip.lanes = Some(1);
    src_slip.ways.extend([ew_a, ew_b, ns_a, ns_b, slip]);
    let w_slip = StreetscapeWorld::build_with_rulebook(&src_slip, &rb_sf, &FlatElevation(0.0)).unwrap();
    assert!(validate_world(&w_slip).is_zero_error());
    let slip_js: Vec<_> = w_slip
        .junctions
        .junctions
        .iter()
        .filter(|j| j.kind == JunctionKind::SlipLaneTriangle)
        .collect();
    assert!(!slip_js.is_empty(), "expected preserved SlipLaneTriangle junction(s)");
    assert!(
        slip_js.iter().any(|j| !j.splitter_islands.is_empty()),
        "SlipLaneTriangle must emit raised triangular pork-chop refuge island in splitter_islands"
    );

    // 3. Roundabouts: Standard (`london-lht-roundabout`), Mini (`<= 4.0 m` dome, 0 holes), Turbo (`spiral_curbs`)
    let src_std = eo_streetscape::ingest::build_world_hardset_network("london-lht-roundabout").unwrap();
    let w_std = StreetscapeWorld::build(&src_std, &FlatElevation(0.0)).unwrap();
    assert!(validate_world(&w_std).is_zero_error());
    assert!(
        w_std
            .junctions
            .junctions
            .iter()
            .any(|j| j.roundabout_kind == RoundaboutKind::Standard && j.truck_apron_ring.is_some()),
        "Standard roundabout must emit RoundaboutKind::Standard and mountable truck_apron_ring"
    );

    // Mini roundabout (4 approaches meeting a single mini_roundabout hub)
    let mut src_mini = blank_source("mini-rb", "us-ca-sf");
    for (id, pts) in [
        ("m-e", vec![[0.0, 0.0], [50.0, 0.0]]),
        ("m-w", vec![[0.0, 0.0], [-50.0, 0.0]]),
        ("m-n", vec![[0.0, 0.0], [0.0, -50.0]]),
        ("m-s", vec![[0.0, 0.0], [0.0, 50.0]]),
    ] {
        let mut w = SourceWay::simple(id, "Mini Circle", "residential", pts);
        w.lanes = Some(2);
        w.roundabout_kind = RoundaboutKind::Mini;
        src_mini.ways.push(w);
    }
    let w_mini = StreetscapeWorld::build_with_rulebook(&src_mini, &rb_sf, &FlatElevation(0.0)).unwrap();
    assert!(validate_world(&w_mini).is_zero_error());
    let j_mini = w_mini
        .junctions
        .junctions
        .iter()
        .find(|j| j.roundabout_kind == RoundaboutKind::Mini)
        .expect("Mini roundabout junction");
    assert!(j_mini.holes.is_empty(), "Mini roundabout dome must be traversable (no interior hole)");
    let dome = j_mini.truck_apron_ring.as_ref().expect("Mini roundabout dome ring");
    let max_d = dome.iter().map(|&p| dist(p, j_mini.center) * 2.0).fold(0.0f64, f64::max);
    assert!(max_d <= 4.05, "Mini roundabout dome diameter {max_d:.2}m exceeds 4.0m standard");

    // Turbo roundabout (CROW spiral raised lane dividers!)
    let mut src_turbo = eo_streetscape::ingest::build_world_hardset_network("london-lht-roundabout").unwrap();
    src_turbo.rulebook_id = "nl-amsterdam".to_string();
    for w in &mut src_turbo.ways {
        if w.roundabout {
            w.roundabout_kind = RoundaboutKind::Turbo;
        }
    }
    let w_turbo = StreetscapeWorld::build(&src_turbo, &FlatElevation(0.0)).unwrap();
    assert!(validate_world(&w_turbo).is_zero_error());
    assert!(
        w_turbo
            .sections
            .iter()
            .any(|s| s.strips.iter().any(|st| st.kind == StripKind::SpiralDivider)),
        "Turbo roundabout ring corridor must emit StripKind::SpiralDivider"
    );
    assert!(
        w_turbo
            .junctions
            .junctions
            .iter()
            .any(|j| j.roundabout_kind == RoundaboutKind::Turbo && !j.spiral_curbs.is_empty()),
        "Turbo roundabout must emit raised spiral_curbs"
    );

    // 4. Diverging Diamond (`JunctionKind::DivergingDiamond`) crossover pair with raised center pedestrian island
    let mut src_ddi = blank_source("ddi-crossover", "us-ca-sf");
    let make_ow = |id: &str, pts: Vec<P2>| {
        let mut w = SourceWay::simple(id, "DDI Arterial", "primary", pts);
        w.oneway = SourceOneway::Forward;
        w.lanes = Some(2);
        w
    };
    // Left crossover at (-35, 0), right crossover at (+35, 0), swapped interior lanes between them!
    src_ddi.ways.extend([
        make_ow("ddi-in-w", vec![[-95.0, 8.0], [-35.0, 0.0]]),
        make_ow("ddi-out-w", vec![[-35.0, 0.0], [-95.0, -8.0]]),
        make_ow("ddi-mid-eb", vec![[-35.0, 0.0], [0.0, -14.0], [35.0, 0.0]]),
        make_ow("ddi-mid-wb", vec![[35.0, 0.0], [0.0, 14.0], [-35.0, 0.0]]),
        make_ow("ddi-out-e", vec![[35.0, 0.0], [95.0, 8.0]]),
        make_ow("ddi-in-e", vec![[95.0, -8.0], [35.0, 0.0]]),
    ]);
    let w_ddi = StreetscapeWorld::build_with_rulebook(&src_ddi, &rb_sf, &FlatElevation(0.0)).unwrap();
    assert!(validate_world(&w_ddi).is_zero_error());
    let ddi_js: Vec<_> = w_ddi
        .junctions
        .junctions
        .iter()
        .filter(|j| j.kind == JunctionKind::DivergingDiamond)
        .collect();
    assert_eq!(ddi_js.len(), 2, "expected pair of DivergingDiamond crossover junctions");
    assert!(
        ddi_js.iter().all(|j| !j.splitter_islands.is_empty()),
        "each DivergingDiamond crossover must emit raised center pedestrian island"
    );
}

#[test]
fn block_vs_exterior_sidewalk_width_matches_exactly_across_tile_border() {
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let curb_h = rb.curb_height().unwrap();

    // Long 200m x 70m block spanning x = [0..200], z = [0..70]:
    // - North edge (z = 0): wide commercial boulevard (`walk = 5.5 m`)
    // - South edge (z = 70): narrow residential street (`walk = 2.2 m`)
    // - West (x = 0) & East (x = 200): residential cross streets (`walk = 2.2 m`)
    let mut src_full = blank_source("block-parity-full", "us-ca-sf");
    let mut north = SourceWay::simple("p-n", "Market Blvd", "primary", vec![[-20.0, 0.0], [220.0, 0.0]]);
    north.lanes = Some(4);
    north.sidewalk_left_m = Some(5.5);
    north.sidewalk_right_m = Some(5.5);

    let mut south = SourceWay::simple("p-s", "Minna St", "residential", vec![[-20.0, 70.0], [220.0, 70.0]]);
    south.lanes = Some(2);
    south.sidewalk_left_m = Some(2.2);
    south.sidewalk_right_m = Some(2.2);

    let mut west = SourceWay::simple("p-w", "West St", "residential", vec![[0.0, -20.0], [0.0, 90.0]]);
    west.lanes = Some(2);
    west.sidewalk_left_m = Some(2.2);
    west.sidewalk_right_m = Some(2.2);

    let mut east = SourceWay::simple("p-e", "East St", "residential", vec![[200.0, -20.0], [200.0, 90.0]]);
    east.lanes = Some(2);
    east.sidewalk_left_m = Some(2.2);
    east.sidewalk_right_m = Some(2.2);

    src_full.ways.extend([north.clone(), south.clone(), west.clone(), east]);

    // Build Phase I topology + enclosed full-block S4 using `corridor_enclosed_sides`!
    let topo = StreetscapeWorld::build_topology(&src_full, &rb, &FlatElevation(0.0), true).unwrap();
    let w_full = StreetscapeWorld::build_with_build_options(
        &src_full,
        &rb,
        &FlatElevation(0.0),
        StreetscapeBuildOptions::default(),
    )
    .unwrap();
    assert!(validate_world(&w_full).is_zero_error());

    let bl_enc = build_blocks_and_sidewalks_with_enclosure(
        &w_full.network,
        &w_full.sections,
        &w_full.junctions,
        &rb,
        Some(&topo.corridor_enclosed_sides),
    )
    .unwrap();
    assert_eq!(bl_enc.blocks.len(), 1, "expected 1 enclosed asymmetric city block");
    let blk = &bl_enc.blocks[0];
    let sw_in = blk.sidewalk_inner_loop.as_ref().expect("block must have sidewalk_inner_loop");

    // Measure actual block sidewalk depth along North (z ~ 0) vs South (z ~ 70) at x = 100
    // by intersecting the vertical line `x = 100` with the polygon edges!
    let z_extents_at_x = |ring: &[P2], x_q: f64| -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for i in 0..ring.len() {
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            if (a[0] <= x_q && b[0] >= x_q) || (b[0] <= x_q && a[0] >= x_q) {
                let dx = b[0] - a[0];
                if dx.abs() > 1e-6 {
                    let t = ((x_q - a[0]) / dx).clamp(0.0, 1.0);
                    let z = a[1] + (b[1] - a[1]) * t;
                    lo = lo.min(z);
                    hi = hi.max(z);
                }
            }
        }
        (lo, hi)
    };
    let (k_min_z, k_max_z) = z_extents_at_x(&blk.kerb_loop, 100.0);
    let (i_min_z, i_max_z) = z_extents_at_x(sw_in, 100.0);
    let block_north_depth = i_min_z - k_min_z;
    let block_south_depth = k_max_z - i_max_z;
    assert!(
        (block_north_depth - (5.5 + curb_h)).abs() <= 0.10,
        "North edge of block should have 5.5m + kerb depth ({:.2}m), got {:.2}m",
        5.5 + curb_h,
        block_north_depth
    );
    assert!(
        (block_south_depth - (2.2 + curb_h)).abs() <= 0.10,
        "South edge of block must keep its OWN 2.2m + kerb depth ({:.2}m, NOT 5.5m max!), got {:.2}m",
        2.2 + curb_h,
        block_south_depth
    );

    // Now build an open-ended tile view (dropping the East street past x = 128 m) so the South
    // street is emitted as an open `ExteriorWalkStrip` instead of an enclosed `CityBlock`!
    let mut src_open = blank_source("block-parity-open-tile", "us-ca-sf");
    src_open.ways.extend([north, south, west]);
    let w_open = StreetscapeWorld::build_with_rulebook(&src_open, &rb, &FlatElevation(0.0)).unwrap();
    assert!(validate_world(&w_open).is_zero_error());
    assert!(w_open.blocks.blocks.is_empty(), "open tile view has no closed block");

    let south_ext = w_open
        .blocks
        .exterior_strips
        .iter()
        .find(|e| {
            let c = &w_open.network.corridors[e.corridor_idx];
            c.name == "Minna St" && point_in_polygon([100.0, k_max_z - 1.0], &e.polygon)
        })
        .expect("South street must emit ExteriorWalkStrip on open side");
    let (e_min_z, e_max_z) = z_extents_at_x(&south_ext.polygon, 100.0);
    let ext_south_depth = e_max_z - e_min_z;
    assert!(
        (block_south_depth - ext_south_depth).abs() <= 0.05,
        "Block South walk ({block_south_depth:.3}m) and open ExteriorWalkStrip ({ext_south_depth:.3}m) must match across tile border!"
    );
}
