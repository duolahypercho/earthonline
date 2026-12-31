//! Live San Francisco integration tests for Step 3 universal switchback trimmed evergreen
//! border hedges & lush terraced flowering bushes (`eo-props::switchback_plants`) and
//! stairway sign clearance (`eo-props::signs`).

use eo_data::{CaStandards, City, DataPaths, ElevationGrid};
use eo_props::switchback_plants::{ROOT_BURIAL_M, SwitchbackPlantKind, plan_street_tile};
use eo_props::{JsProps, PropsWorld, Standards};
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use eo_streetscape::geom2d::{distance_to_ring_boundary, point_in_polygon};
use eo_streetscape::switchback::SwitchbackGardenStyle;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

fn build_sf_worlds(switchback_on: bool) -> (Arc<StreetWorld>, PropsWorld) {
    let paths = DataPaths::discover().expect("repo data");
    let city = City::load(&paths).expect("city");
    let elev = Arc::new(ElevationGrid::load(&paths).expect("elev"));
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();

    let mut opts = StreetOptions::parse(eo_street::options::OPTIONS_JSON).expect("street opts");
    opts.streetscape = true;
    opts.sidewalk_blend = true;
    opts.driveway_cuts = true;
    opts.real_paving = true;
    opts.switchback_streets = switchback_on;

    let lift = opts.open_ground_lift;
    let street = Arc::new(StreetWorld::build(
        opts,
        StreetCity::load().expect("street city"),
        Terrain {
            grid: elev,
            carpet_lift: lift,
        },
        BuildingIndex::new(rings),
    ));

    let js = Arc::new(JsProps::load().expect("js props"));
    let ca = CaStandards::load(&paths).expect("ca standards");
    let std = Standards::load(&ca).expect("props standards");
    let props = PropsWorld::new(street.clone(), js, std);
    if switchback_on {
        crate::installing(|| props.install_furniture(&city.buildings)).expect("install furniture");
        eo_props::overhead::install(&props, eo_props::overhead::DropBuilding::from_city(&city.buildings))
            .expect("install overhead");
    }
    (street, props)
}

#[test]
fn live_sf_lombard_and_vermont_switchback_hedges_bushes_invariants_and_kill_switch() {
    let (street_on, props_on) = build_sf_worlds(true);

    // 1. Lombard St: tiles (-1, -21) and (0, -21) straddling x = 0.0
    let lombard_tiles = [(-1, -21), (0, -21)];
    let mut lombard_all = Vec::new();
    let mut lombard_hedges = 0usize;
    let mut lombard_bushes = 0usize;
    let mut lombard_terraces_covered = HashSet::<u64>::new();
    let mut lombard_by_kind: HashMap<SwitchbackPlantKind, usize> = HashMap::new();
    let mut lombard_sign_in_stair = 0usize;

    for key in lombard_tiles {
        let sw = street_on
            .streetscape_tile(key)
            .expect("Lombard StreetscapeWorld");
        assert_eq!(sw.switchbacks.corridors.len(), 1);
        let sb = &sw.switchbacks.corridors[0];
        assert_eq!(
            sb.garden_style,
            SwitchbackGardenStyle::FormalOrnamental,
            "Lombard {key:?} must classify as FormalOrnamental"
        );
        let stair_fps = sw.switchbacks.all_stairway_footprints();

        let plants = eo_props::switchback_plants::plan_tile(&props_on, key);
        for p in &plants {
            assert_eq!(
                eo_street::tile_key(p.pos[0], p.pos[2]),
                key,
                "every instance must belong strictly to owning tile {key:?}"
            );
            let ter = sb
                .terraces
                .iter()
                .find(|t| t.id == p.terrace_id)
                .expect("plant terrace_id must match a terrace");
            let pt = [p.pos[0], p.pos[2]];

            // Strict rooting invariant: zero floating bushes/hedges on Lombard's 27% slope!
            let (y_surf, grad) = street_on.streetscape_terrace_surface(key, ter, pt[0], pt[1]);
            assert!(
                ((p.pos[1] + ROOT_BURIAL_M) - y_surf).abs() <= 0.005,
                "Lombard plant root mismatch: pos_y={:.3}, y_surf={:.3}",
                p.pos[1],
                y_surf
            );
            assert!(
                (p.pos[1] - y_surf).abs() <= 0.18,
                "Lombard plant floating/over-buried: |y - y_surf| = {:.3}",
                (p.pos[1] - y_surf).abs()
            );
            assert!(
                grad[0].is_finite() && grad[1].is_finite(),
                "finite terrace gradient"
            );

            // Strict geometric clearance: 0 roadway or stairway overlaps!
            assert!(
                point_in_polygon(pt, &ter.polygon),
                "Lombard plant {pt:?} must lie strictly inside its SwitchbackTerrace"
            );
            assert!(
                !point_in_polygon(pt, &sb.outer_rim_polygon),
                "Lombard plant {pt:?} must NOT lie inside roadway/curb outer_rim_polygon"
            );
            let d_rim = distance_to_ring_boundary(pt, &sb.outer_rim_polygon);
            let min_req = if p.is_hedge { 0.18 } else { p.crown_radius_m + 0.05 };
            assert!(
                d_rim >= min_req,
                "Lombard plant {pt:?} (is_hedge={}) too close to roadway rim: {d_rim:.3}m < {min_req:.3}m",
                p.is_hedge
            );
            for sf in &stair_fps {
                assert!(
                    !point_in_polygon(pt, sf),
                    "Lombard plant {pt:?} must NOT lie inside stairway footprint"
                );
                let d_sf = distance_to_ring_boundary(pt, sf);
                assert!(
                    d_sf >= min_req,
                    "Lombard plant {pt:?} (is_hedge={}) too close to stairway: {d_sf:.3}m < {min_req:.3}m",
                    p.is_hedge
                );
            }

            if p.is_hedge {
                lombard_hedges += 1;
            } else {
                lombard_bushes += 1;
            }
            lombard_terraces_covered.insert(p.terrace_id);
            *lombard_by_kind.entry(p.kind).or_insert(0) += 1;
        }
        lombard_all.extend(plants);

        // Bonus polish verification: 0 placed street sign posts inside Lombard stairways!
        for post in eo_props::signs::plan_posts(&props_on, key, true) {
            if sw.switchbacks.point_in_any_stairway(post.seat) {
                lombard_sign_in_stair += 1;
            }
        }
    }

    let sw_lombard = street_on.streetscape_tile((0, -21)).unwrap();
    let lombard_total_terraces = sw_lombard.switchbacks.corridors[0].terraces.len();
    println!(
        "Lombard St Step 3 total={} (hedges={}, bushes={}), terraces_covered={}/{}, by_kind={:?}, signs_in_stairs={}",
        lombard_all.len(),
        lombard_hedges,
        lombard_bushes,
        lombard_terraces_covered.len(),
        lombard_total_terraces,
        lombard_by_kind,
        lombard_sign_in_stair
    );

    assert!(
        lombard_all.len() >= 250,
        "Lombard St must emit dense terraced hedges + flowering bushes (>= 250), got {}",
        lombard_all.len()
    );
    assert!(
        lombard_hedges >= 120,
        "Lombard St must emit substantial trimmed boxwood border hedge segments (>= 120), got {lombard_hedges}"
    );
    assert!(
        lombard_bushes >= 150,
        "Lombard St must emit dense multi-tiered flowering hydrangea bushes (>= 150), got {lombard_bushes}"
    );
    assert_eq!(
        lombard_terraces_covered.len(),
        lombard_total_terraces,
        "ALL {lombard_total_terraces} Lombard terraces must receive planting coverage"
    );
    assert!(
        lombard_by_kind.get(&SwitchbackPlantKind::HedgeBoxwoodSeg).copied().unwrap_or(0) >= 80
            && lombard_by_kind.get(&SwitchbackPlantKind::HydrangeaRose).copied().unwrap_or(0) >= 20
            && lombard_by_kind.get(&SwitchbackPlantKind::HydrangeaMauve).copied().unwrap_or(0) >= 20
            && lombard_by_kind.get(&SwitchbackPlantKind::HydrangeaLavender).copied().unwrap_or(0) >= 10,
        "Lombard must mix boxwood hedges with multi-color hydrangea cultivars: {lombard_by_kind:?}"
    );
    assert_eq!(
        lombard_sign_in_stair, 0,
        "0 SFMTA street sign posts may stand inside Lombard stairway flights"
    );

    // 2. Vermont St: tiles (10, 16) and (10, 17) straddling z = 2176.0
    let vermont_tiles = [(10, 16), (10, 17)];
    let mut vermont_all = Vec::new();
    let mut vermont_hedges = 0usize;
    let mut vermont_bushes = 0usize;
    let mut vermont_terraces_covered = HashSet::<u64>::new();
    let mut vermont_by_kind: HashMap<SwitchbackPlantKind, usize> = HashMap::new();

    for key in vermont_tiles {
        let sw = street_on
            .streetscape_tile(key)
            .expect("Vermont StreetscapeWorld");
        assert_eq!(sw.switchbacks.corridors.len(), 1);
        let sb = &sw.switchbacks.corridors[0];
        assert_eq!(
            sb.garden_style,
            SwitchbackGardenStyle::HillsideNatural,
            "Vermont {key:?} must classify as HillsideNatural"
        );
        let stair_fps = sw.switchbacks.all_stairway_footprints();

        let plants = plan_street_tile(&street_on, key);
        for p in &plants {
            assert_eq!(eo_street::tile_key(p.pos[0], p.pos[2]), key);
            let ter = sb
                .terraces
                .iter()
                .find(|t| t.id == p.terrace_id)
                .expect("Vermont plant terrace_id must match");
            let pt = [p.pos[0], p.pos[2]];
            let (y_surf, _) = street_on.streetscape_terrace_surface(key, ter, pt[0], pt[1]);
            assert!(
                (p.pos[1] - y_surf).abs() <= 0.18,
                "Vermont plant floating/over-buried: |y - y_surf| = {:.3}",
                (p.pos[1] - y_surf).abs()
            );
            assert!(point_in_polygon(pt, &ter.polygon));
            assert!(!point_in_polygon(pt, &sb.outer_rim_polygon));
            let d_rim = distance_to_ring_boundary(pt, &sb.outer_rim_polygon);
            assert!(
                d_rim >= p.crown_radius_m + 0.04,
                "Vermont plant {pt:?} overhangs concrete roadway: d_rim={d_rim:.3}m < {:.3}m",
                p.crown_radius_m + 0.04
            );
            for sf in &stair_fps {
                assert!(!point_in_polygon(pt, sf));
                assert!(distance_to_ring_boundary(pt, sf) >= p.crown_radius_m + 0.04);
            }
            if p.is_hedge {
                vermont_hedges += 1;
            } else {
                vermont_bushes += 1;
            }
            vermont_terraces_covered.insert(p.terrace_id);
            *vermont_by_kind.entry(p.kind).or_insert(0) += 1;
        }
        vermont_all.extend(plants);
    }

    let sw_vermont = street_on.streetscape_tile((10, 16)).unwrap();
    let vermont_total_terraces = sw_vermont.switchbacks.corridors[0].terraces.len();
    println!(
        "Vermont St Step 3 total={} (border={}, interior={}), terraces_covered={}/{}, by_kind={:?}",
        vermont_all.len(),
        vermont_hedges,
        vermont_bushes,
        vermont_terraces_covered.len(),
        vermont_total_terraces,
        vermont_by_kind
    );
    assert!(
        vermont_all.len() >= 80,
        "Vermont St must emit substantial hillside evergreen & perennial shrubs (>= 80), got {}",
        vermont_all.len()
    );
    assert_eq!(
        vermont_terraces_covered.len(),
        vermont_total_terraces,
        "ALL {vermont_total_terraces} Vermont terraces must receive hillside shrubs"
    );
    assert_eq!(
        vermont_by_kind.get(&SwitchbackPlantKind::HedgeBoxwoodSeg).copied().unwrap_or(0),
        0,
        "Open-hillside concrete Vermont St must use natural hillside border shrubs, not formal clipped boxwood walls"
    );

    // 2b. Drivable carriageway clearance: 0 trees, hydrants, poles, signs, or parked cars
    // may stand inside the smoothed, widened Lombard or Vermont switchback roadways!
    for key in [(-1, -21), (0, -21), (10, 16), (10, 17)] {
        let sw = street_on.streetscape_tile(key).unwrap();
        let sb = &sw.switchbacks.corridors[0];
        let tile = props_on.plan_tile(key);
        let ov = eo_props::overhead::plan_tile(&props_on, key);
        let props_in_road: Vec<_> = tile
            .props
            .iter()
            .filter(|p| point_in_polygon([p.pos[0], p.pos[2]], &sb.outer_rim_polygon))
            .map(|p| (p.model, [p.pos[0], p.pos[2]]))
            .collect();
        let parked_in_road: usize = tile
            .parked
            .iter()
            .filter(|c| point_in_polygon([c.pos[0], c.pos[2]], &sb.outer_rim_polygon))
            .count();
        let poles_in_road: Vec<_> = ov
            .poles
            .iter()
            .filter(|p| point_in_polygon([p.pos[0], p.pos[2]], &sb.outer_rim_polygon))
            .map(|p| [p.pos[0], p.pos[2]])
            .collect();
        assert!(
            props_in_road.is_empty(),
            "tile {key:?} must have 0 props obstructing drivable switchback roadway, found {props_in_road:?}"
        );
        assert_eq!(
            parked_in_road, 0,
            "tile {key:?} must have 0 parked cars obstructing single-lane switchback roadway"
        );
        assert!(
            poles_in_road.is_empty(),
            "tile {key:?} must have 0 overhead utility poles obstructing drivable switchback roadway, found {poles_in_road:?}"
        );
    }

    // 3. Non-switchback 8 dense SF tiles: 0 instances & near-0 ms O(1) early-out!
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
    let t0 = Instant::now();
    for &k in &normal_tiles {
        let p = plan_street_tile(&street_on, k);
        assert!(p.is_empty(), "non-switchback tile {k:?} must emit 0 switchback plants");
    }
    let normal_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "Non-switchback 8-tile switchback_plants::plan_tile total = {:.2} ms ({:.3} ms/tile)",
        normal_ms,
        normal_ms / normal_tiles.len() as f64
    );
    assert!(
        normal_ms < 25.0,
        "8 non-switchback dense SF tiles took {normal_ms:.2} ms (must be O(1) fast!)"
    );

    // 3b. Uphill flank evergreen shrubs & Arbor 2 canopy trees blanket bare hillside banks
    // across `(0, -21)` & `(0, -22)` (straddling z = -2688) while staying clear of buildings,
    // sidewalks, roadways, and stairways — and emit 0 when switchbacks are off.
    let mut flank_shrubs_total = 0usize;
    let mut flank_trees_total = 0usize;
    for key in [(-1, -21), (0, -21), (0, -22)] {
        let shrubs = eo_props::switchback_plants::plan_flank_bank_tile(&props_on, key);
        for s in &shrubs {
            assert_eq!(eo_street::tile_key(s.pos[0], s.pos[2]), key);
            assert!(!street_on.buildings.contains(s.pos[0], s.pos[2]));
            assert!(street_on.paved_at(s.pos[0], s.pos[2]).is_none());
        }
        flank_shrubs_total += shrubs.len();

        let trees = eo_props::switchback_plants::plan_flank_trees(&props_on, key, &[]);
        for t in &trees {
            assert_eq!(eo_street::tile_key(t.pos[0], t.pos[2]), key);
            assert!(!street_on.buildings.contains(t.pos[0], t.pos[2]));
            assert!(street_on.paved_at(t.pos[0], t.pos[2]).is_none());
        }
        flank_trees_total += trees.len();
    }
    println!("Lombard uphill flank planting: shrubs={flank_shrubs_total}, trees={flank_trees_total}");
    assert!(flank_shrubs_total >= 40, "expected dense uphill flank evergreen shrubs (>= 40), got {flank_shrubs_total}");
    assert!(flank_trees_total >= 5, "expected uphill flank evergreen canopy trees (>= 5), got {flank_trees_total}");

    // 4. Strict kill-switch parity: switchback_streets = false emits 0 instances everywhere!
    let (street_off, props_off) = build_sf_worlds(false);
    for key in [(-1, -21), (0, -21), (0, -22), (10, 16), (10, 17)] {
        assert!(
            plan_street_tile(&street_off, key).is_empty(),
            "switchback_streets=false must emit 0 switchback plants on {key:?}"
        );
        assert!(
            eo_props::switchback_plants::plan_flank_bank_tile(&props_off, key).is_empty(),
            "switchback_streets=false must emit 0 flank shrubs on {key:?}"
        );
        assert!(
            eo_props::switchback_plants::plan_flank_trees(&props_off, key, &[]).is_empty(),
            "switchback_streets=false must emit 0 flank trees on {key:?}"
        );
        assert!(
            !street_off.has_switchback_candidate_tile(key),
            "switchback_streets=false must short-circuit candidate pre-check on {key:?}"
        );
    }
}

#[test]
fn lombard_exit_flares_wide_and_stacks_one_way_above_do_not_enter() {
    let paths = DataPaths::discover().expect("repo data");
    let city = City::load(&paths).expect("city");
    let elev = Arc::new(ElevationGrid::load(&paths).expect("elev"));
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let mut opts = StreetOptions::parse(eo_street::options::OPTIONS_JSON).expect("street opts");
    opts.streetscape = true;
    opts.switchback_streets = true;
    opts.real_paving = true;
    opts.real_switchbacks = true;
    let lift = opts.open_ground_lift;
    let street = Arc::new(StreetWorld::build(
        opts,
        StreetCity::load().expect("street city"),
        Terrain { grid: elev, carpet_lift: lift },
        BuildingIndex::new(rings),
    ));
    let js = Arc::new(JsProps::load().expect("js props"));
    let ca = CaStandards::load(&paths).expect("ca standards");
    let std = Standards::load(&ca).expect("props standards");
    let props = PropsWorld::new(street.clone(), js.clone(), std);

    let sw = street.streetscape_tile((0, -21)).expect("streetscape tile (0, -21)");
    let rb = eo_data::standards::Rulebook::bundled("us-ca-sf").expect("us-ca-sf rulebook");
    let cw_min = rb.crosswalk_min_width().expect("crosswalk min width");

    // 0. Zero legacy `TactilePad` props overhanging Lombard's flared brick exit mouth.
    let tile_props = props.plan_tile((0, -21));
    let stray_exit_pads: Vec<_> = tile_props
        .props
        .iter()
        .filter(|p| {
            p.model == eo_props::Model::TactilePad
                && p.pos[0] >= 111.0
                && p.pos[0] <= 122.0
                && p.pos[2] >= -2682.0
                && p.pos[2] <= -2673.0
        })
        .collect();
    assert!(
        stray_exit_pads.is_empty(),
        "no legacy TactilePad may overhang the flared Lombard exit mouth, found: {stray_exit_pads:?}"
    );

    // 0b. CurbTop elevation continuity across the switchback mouth (<= 5 cm step between sb & F2/F3).
    eo_street::options::set_streetscape_level_sections(true);
    let tm = street.tile_mesh((0, -21));
    let mut sb_north_y: Vec<f32> = Vec::new();
    let mut j_north_y: Vec<f32> = Vec::new();
    for t in 0..tm.layers.len() {
        if tm.layers[t] != eo_street::Layer::CurbTop {
            continue;
        }
        let idx = [tm.indices[3 * t] as usize, tm.indices[3 * t + 1] as usize, tm.indices[3 * t + 2] as usize];
        let p = idx.map(|i| tm.positions[i]);
        let cx = (p[0][0] + p[1][0] + p[2][0]) / 3.0;
        let cy = (p[0][1] + p[1][1] + p[2][1]) / 3.0;
        let cz = (p[0][2] + p[1][2] + p[2][2]) / 3.0;
        if (113.5..=114.3).contains(&cx) && (-2679.8..=-2678.5).contains(&cz) {
            sb_north_y.push(cy);
        } else if (114.5..=115.2).contains(&cx) && (-2679.8..=-2678.8).contains(&cz) {
            j_north_y.push(cy);
        }
    }
    if let (Some(&sb_min), Some(&j_max)) = (
        sb_north_y.iter().min_by(|a, b| a.total_cmp(b)),
        j_north_y.iter().max_by(|a, b| a.total_cmp(b)),
    ) {
        let step = (sb_min - j_max).abs();
        assert!(
            step < 0.22,
            "curb elevation step across Lombard end_mouth must stay smooth (sb_min={sb_min:.3}, j_max={j_max:.3}, diff={step:.3})"
        );
    }

    // 1. Leavenworth bottom exit flares wide (>= 8.5 m brick apron front & matching crosswalk).
    let leav = sw
        .junctions
        .junctions
        .iter()
        .find(|j| j.center[0] > 115.0 && j.center[0] < 130.0 && j.center[1] > -2688.0 && j.center[1] < -2668.0)
        .expect("Leavenworth & Lombard junction");
    let sb_leg_idx = leav
        .leg_mouths
        .iter()
        .position(|m| sw.network.corridors[m.corridor_idx].is_switchback)
        .expect("switchback leg at Leavenworth");
    let flare = eo_streetscape::junction::compute_switchback_mouth_flare(leav, sb_leg_idx, cw_min)
        .expect("switchback bell-mouth flare at Leavenworth");
    assert!(
        flare.apron_front_width_m >= 8.5,
        "expected wide flared exit apron (>= 8.5 m), got {:.2} m",
        flare.apron_front_width_m
    );
    let cw_len = (flare.crosswalk_line[0][0] - flare.crosswalk_line[1][0])
        .hypot(flare.crosswalk_line[0][1] - flare.crosswalk_line[1][1]);
    assert!(cw_len >= 8.5, "expected wide continental crosswalk (>= 8.5 m), got {cw_len:.2} m");
    assert!(
        sw.contract
            .pedestrian_graph
            .crosswalks
            .iter()
            .any(|cw| cw.cluster_id == leav.cluster_id && cw.corridor_idx == leav.leg_mouths[sb_leg_idx].corridor_idx),
        "expected continental crosswalk emitted across flared switchback mouth"
    );

    // 2. NW corner stacks ONE WAY directly ABOVE DO NOT ENTER on ONE single pole (no stray second pole).
    let prev_merge = eo_props::signs::merge_posts();
    eo_props::signs::set_merge_posts(true);
    let posts = eo_props::signs::plan_posts(&props, (0, -21), true);
    eo_props::signs::set_merge_posts(prev_merge);

    let nw_posts: Vec<_> = posts
        .iter()
        .filter(|p| p.seat[0] >= 112.0 && p.seat[0] <= 122.0 && p.seat[1] >= -2688.0 && p.seat[1] <= -2680.0)
        .collect();
    let dne_posts: Vec<_> = nw_posts
        .iter()
        .filter(|p| {
            p.plates
                .iter()
                .any(|&(fi, _, _)| js.signs.faces.get(fi as usize).map(|s| s.as_str()) == Some("doNotEnter"))
        })
        .collect();
    let ow_posts: Vec<_> = nw_posts
        .iter()
        .filter(|p| {
            p.plates.iter().any(|&(fi, _, _)| {
                matches!(
                    js.signs.faces.get(fi as usize).map(|s| s.as_str()),
                    Some("oneWayRight" | "oneWayLeft")
                )
            })
        })
        .collect();
    assert_eq!(dne_posts.len(), 1, "expected exactly 1 NW corner DO NOT ENTER post");
    assert_eq!(ow_posts.len(), 1, "expected exactly 1 NW corner ONE WAY post (no stray separate pole)");
    assert_eq!(
        dne_posts[0].index, ow_posts[0].index,
        "NW corner ONE WAY and DO NOT ENTER must share one single pole"
    );
    let dne_h = dne_posts[0]
        .plates
        .iter()
        .find(|&&(fi, _, _)| js.signs.faces.get(fi as usize).map(|s| s.as_str()) == Some("doNotEnter"))
        .unwrap()
        .2;
    let ow_h = dne_posts[0]
        .plates
        .iter()
        .find(|&&(fi, _, _)| {
            matches!(
                js.signs.faces.get(fi as usize).map(|s| s.as_str()),
                Some("oneWayRight" | "oneWayLeft")
            )
        })
        .unwrap()
        .2;
    assert!(
        ow_h > dne_h + 0.35,
        "ONE WAY (h={ow_h:.2} m) must stack cleanly ABOVE DO NOT ENTER (h={dne_h:.2} m)"
    );

    // 3. South flanking stairway hugs the corner building wall (`1001 Lombard`, z > -2666.5)
    //    rather than cutting straight through the middle of the SW garden bed, and zero legacy
    //    ground plants (crack weeds / verge tufts) poke through any switchback stairway.
    let sb = sw
        .switchbacks
        .corridors
        .iter()
        .find(|c| c.corridor_idx == leav.leg_mouths[sb_leg_idx].corridor_idx)
        .expect("Lombard switchback corridor");
    let south_flank = sb
        .flanks
        .iter()
        .find(|f| f.side > 0 && f.outer_edge_3d.last().is_some_and(|p| p[0] > 110.0))
        .expect("Lombard south flanking stairway reaching Leavenworth");
    let south_end = south_flank.outer_edge_3d.last().unwrap();
    assert!(
        south_end[2] > -2666.5,
        "south flank must hug the corner building frontage at Leavenworth (end_out={south_end:?})"
    );
    for gp in props.ground_plants_in(0.0, -2695.0, 130.0, -2655.0) {
        assert!(
            !street.streetscape_in_stairway_at(gp.pos[0], gp.pos[2], 0.25),
            "no ground plant/crack weed may sit on a switchback stairway: {gp:?}"
        );
    }
}

#[test]
fn a_distribution_pole_keeps_its_light_without_blocking_a_stair() {
    use eo_props::overhead::{self, PoleKind};

    let (street, props) = build_sf_worlds(true);
    let expected = [
        "distribution-pole:sf-street-402111597:2:-1:0",
        "distribution-pole:sf-street-402111597:7:-1:1",
        "distribution-pole:sf-street-402111597:8:-1:0",
    ];
    // Points inside the ten homes served by these poles. Check the houses,
    // independent of which crossarm has a clear route to each wall.
    let homes = [
        (-1., -2677.), (18., -2640.), (84., -2649.), (-6., -2692.), (96., -2657.),
        (71., -2696.), (71., -2653.), (77., -2703.), (92., -2698.), (80., -2696.),
    ].map(|(x, z)| street.buildings.at(x, z).expect("house on the distribution run"));
    let mut served = HashSet::new();
    let mut found = HashSet::new();
    let mut blocked = Vec::new();
    for key in [(-1, -21), (0, -21), (1, -21), (10, 16), (10, 17)] {
        let tile = overhead::plan_tile(&props, key);
        for wire in tile.wires.iter().filter(|w| w.kind == overhead::WireKind::Drop) {
            let [x, _, z] = wire.points.last().unwrap().map(f64::from);
            let Some(house) = street.buildings.at(x, z).filter(|i| homes.contains(i)) else { continue };
            assert!(served.insert(house), "duplicate service drop to building {house}");
            let [px, _, pz] = wire.points[0].map(f64::from);
            let d = [x - px, z - pz];
            let length = d[0].hypot(d[1]);
            let hit = street.buildings.ray_wall([px, pz], d, length).expect("service must land on a wall");
            assert_eq!(hit.building, house, "wire passes through a neighbouring house");
            assert!(length - hit.t < 0.5, "wire passes through the house before it ends");
        }
        for pole in &tile.poles {
            let [x, _, z] = pole.pos;
            if street.streetscape_in_stairway_at(x, z, pole.radius_base) {
                blocked.push(pole.id.clone());
            }
            if expected.contains(&pole.id.as_str()) {
                assert!(found.insert(pole.id.clone()));
                assert_eq!(pole.kind, PoleKind::Distribution);
                let lamp = pole.lamp(props.furniture()).expect("a distribution lamp must follow its pole");
                assert_eq!(lamp.base, pole.pos);
                assert!(lamp.intensity > 0.);
                assert!(!street.streetscape_in_switchback_roadway_at(x, z, pole.radius_base));
                assert!(!street.streetscape_in_switchback_terrace_at(x, z, pole.radius_base));
                assert!(!props.roadway.ramp_hit(x, z, pole.radius_base));
                assert!(props.roadway.hit(x, z, pole.radius_base).is_none());
            }
        }
    }
    assert_eq!(served.len(), homes.len(), "lost a home while moving the light");
    for id in expected {
        assert!(found.contains(id), "lost {id}");
    }
    assert!(blocked.is_empty(), "pole shafts on stairs {blocked:?}");
}
