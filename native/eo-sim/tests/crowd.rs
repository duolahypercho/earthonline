//! The crowd by place and hour (`RegionConfig::crowd`, eo-app `--crowd`):
//! the density model's shape, the disc's clipping, the frontage survey and
//! walks of their own on a natively built network, and the resident disc
//! holding what its footways hold, cuts included.

use eo_sim::consts::{self, CrowdDensity, FootActivity, footway_density, footway_density_with, hour_footfall, night_footfall, shop_footfall};
use eo_sim::geom::length_in_disc;
use eo_sim::native::{self, FrontEdge, NativeSource, PathWay};
use eo_sim::region::{Focus, Region, RegionConfig};
use eo_sim::{Network, World};

/// SoMa on the shipped (scaled) plan (tests/world.rs's bench spawn on Folsom Street's walk).
static SOMA: std::sync::LazyLock<[f64; 2]> = std::sync::LazyLock::new(|| eo_data::groundscale::plan([1539.0, -366.0]));

#[test]
fn a_walker_clears_the_crossing_before_retiring_past_the_keep_radius() {
    use eo_sim::network::{FootEndBuild, FootwayBuild, NetworkBuild};
    use eo_sim::pedestrians::{Leg, Walker};
    use eo_sim::region::People;

    let paths = eo_data::DataPaths::discover().unwrap();
    let source = native::load(&paths).unwrap();
    let mut net = Network::new(source.timing);
    let mut bubble = consts::CrowdBubble::for_level(consts::DEFAULT_PEOPLE_LEVEL);
    bubble.max_bodies = 0;
    let from = bubble.keep_radius_m - 1.0;
    let to = bubble.keep_radius_m + 7.0;
    let sidewalk = |x: f64| FootwayBuild {
        points: vec![[x, 0.0], [x, 20.0]], highway: "residential".into(), segment: "street".into(),
        road_side: 1, normal: [1.0, 0.0], cross_index: [None; 2], original_arc_start: None,
        node_keys: None, tile: None,
        ends: std::array::from_fn(|_| FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false }),
    };
    net.add(NetworkBuild { footways: vec![sidewalk(from), sidewalk(to)], ..Default::default() });
    let focus = Focus { x: 0.0, z: 0.0, yaw: 0.0 };
    let density = CrowdDensity { max_bodies: 0, radius_m: bubble.radius_m, keep_radius_m: bubble.keep_radius_m, ..CrowdDensity::standard(1.0) };
    for (shared, dense) in [(false, false), (true, false), (false, true)] {
        let mut cfg = RegionConfig::js_pool(7, 0);
        cfg.vehicle_pool = 0;
        cfg.people = People::Bubble(bubble);
        cfg.crowd = dense.then_some(density);
        let mut region = Region::new(&net, 0, cfg, focus);
        region.viewers = shared.then_some(vec![focus]);
        let mut walker = Walker::new(7, 0, 2.0, 1, 1.0, 0.0, 1, false, 0.0);
        walker.leg = Some(Leg::new_crossing([from, 0.0], [to, 0.0], 1, 0, 0.0, 1));
        region.crowd.push(walker);
        region.crowd.refresh_positions(&net);
        assert!(region.crowd.x[0] > bubble.keep_radius_m);
        let dt = consts::FIXED_STEP_S;
        for step in 1..=480 {
            if region.crowd.stats.crossings_completed > 0 { break; }
            region.step(&net, f64::from(step) * dt, dt);
            assert_eq!(region.crowd.walkers[0].key, 7, "shared {shared}, dense {dense}, step {step}");
        }
        assert_eq!(region.crowd.stats.crossings_completed, 1);
        assert_eq!(region.crowd.walkers[0].footway, 1);
        region.step(&net, 8.0 + dt, dt);
        assert!(region.crowd.walkers.is_empty());
    }
}

#[test]
fn a_line_is_clipped_to_the_disc() {
    let r = 150.0;
    assert!((length_in_disc(&[[-500.0, 0.0], [500.0, 0.0]], [0.0, 0.0], r) - 2.0 * r).abs() < 1e-9, "through the centre");
    assert_eq!(length_in_disc(&[[-500.0, 200.0], [500.0, 200.0]], [0.0, 0.0], r), 0.0, "outside");
    assert!((length_in_disc(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], [0.0, 0.0], r) - 20.0).abs() < 1e-9, "inside");
    let half = length_in_disc(&[[0.0, 90.0], [500.0, 90.0]], [0.0, 0.0], r);
    assert!((half - (r * r - 90.0f64 * 90.0).sqrt()).abs() < 1e-9, "a chord's half");
}

#[test]
fn density_follows_the_place_and_the_hour() {
    let none = FootActivity::default();
    let towers = FootActivity { shops: 0.5, night: 0.1, storeys: 15.0, place: 0.0, ..none };
    let bars = FootActivity { shops: 0.3, night: 0.5, storeys: 3.0, place: 0.0, ..none };
    let plaza = FootActivity { place: consts::PLACE_PEDESTRIAN, ..none };
    let per100 = |w: f64, a: FootActivity, h: f64| footway_density(w, a, h) * 100.0;
    // a residential street at noon: a person or two every 100 m; a service lane less.
    let res = per100(consts::sidewalk_class_weight("residential"), FootActivity { storeys: 2.5, ..none }, 12.0);
    assert!((0.5..3.0).contains(&res), "residential {res}");
    assert!(per100(consts::sidewalk_class_weight("service"), none, 12.0) < res);
    // a downtown block of towers and shops at its peak: 10-20 every 100 m.
    let dt = per100(1.0, towers, 12.0);
    assert!((10.0..20.0).contains(&dt), "downtown {dt}");
    // the night: a street of bars outlives the towers' evening, and both thin out before dawn.
    assert!(per100(0.95, bars, 21.0) > per100(1.0, FootActivity { night: 0.0, shops: 0.0, ..towers }, 21.0));
    assert!(per100(0.95, bars, 4.0) < 0.25 * per100(0.95, bars, 21.0));
    assert!(night_footfall(21.0) > night_footfall(13.0) && night_footfall(13.0) > night_footfall(4.0));
    // a plaza is busy of its own.
    assert!(per100(consts::sidewalk_class_weight("pedestrian"), plaza, 13.0) > 5.0);
    // more of any input is never fewer people.
    for h in [3.0, 9.0, 12.0, 18.5, 21.0, 23.5] {
        let base = footway_density(0.8, bars, h);
        for more in [FootActivity { shops: 0.9, ..bars }, FootActivity { night: 0.9, ..bars }, FootActivity { storeys: 9.0, ..bars }, FootActivity { place: 1.0, ..bars }] {
            assert!(footway_density(0.8, more, h) >= base, "{h} h");
        }
        assert!(footway_density(0.8, bars, h) > 0.0 && hour_footfall(h) > 0.0);
    }
}

/// A network round SoMa with one building front along every footway's outer
/// side (six storeys, shops all along, or bars with `night`) and one plaza
/// path through the focus.
fn soma(frontage: bool, path: bool) -> (Network, NativeSource) {
    soma_with(frontage, path, false)
}

fn soma_with(frontage: bool, path: bool, night: bool) -> (Network, NativeSource) {
    let base = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let tiles = native::tiles_around(SOMA[0], SOMA[1], 600.0);
    // the fronts: each built footway's line pushed out 3 m (its outer side).
    let plain = base.build(&tiles);
    let mut edges = vec![];
    for f in &plain.footways {
        let out = [f.normal[0] * f.road_side as f64 * 3.0, f.normal[1] * f.road_side as f64 * 3.0];
        for w in f.points.windows(2) {
            edges.push(FrontEdge { a: [w[0][0] + out[0], w[0][1] + out[1]], b: [w[1][0] + out[0], w[1][1] + out[1]], storeys: 6.0, shops: !night, night });
        }
    }
    let mut src = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    if frontage {
        src = src.with_frontage(edges);
    }
    if path {
        let p = vec![[SOMA[0] - 40.0, SOMA[1] + 7.0], [SOMA[0], SOMA[1] + 9.0], [SOMA[0] + 40.0, SOMA[1] + 7.0]];
        src = src.with_paths(vec![PathWay::standard("test".into(), "pedestrian".into(), p)]);
    }
    let mut net = Network::new(src.timing.clone());
    net.add(src.build(&tiles));
    (net, src)
}

#[test]
fn a_walker_waits_behind_a_paused_stranger_then_follows_them() {
    use eo_sim::pedestrians::Walker;
    let (net, _) = soma(false, false);
    let path = net.alive_footways().find(|&id| net.footways[id as usize].length > 80.0).unwrap();
    let run = |reverse_order: bool| {
        let mut cfg = RegionConfig::js_pool(7, 0);
        cfg.vehicle_pool = 0;
        cfg.crowd = Some(CrowdDensity::standard(1.0));
        let focus = Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 };
        let mut r = Region::new(&net, 0, cfg, focus);
        r.viewers = Some(vec![focus]); // fixed pool, no local density refill
        let walkers = [(1, 42.0, 0.0), (2, 40.0, 0.0), (3, 40.0, 0.8)];
        for i in 0..walkers.len() {
            let (key, s, lateral) = walkers[if reverse_order { 2 - i } else { i }];
            let mut w = Walker::new(key, path, s, 1, 1.5, lateral, 1, false, 0.0);
            w.activity_timer = 120.0;
            if key == 1 { w.activity = consts::Activity::Stand; }
            r.crowd.push(w);
        }
        r.crowd.refresh_positions(&net);
        let mut trace = Vec::new();
        for frame in 0..360 {
            let at = |id| r.crowd.walkers.iter().position(|w| w.key == id).unwrap();
            let (leader, follower, passing) = (at(1), at(2), at(3));
            if frame == 180 { r.crowd.walkers[leader].activity = consts::Activity::Walk; }
            r.step(&net, frame as f64 / 60.0, 1.0 / 60.0);
            let w = &r.crowd.walkers;
            assert!(w[leader].s - w[follower].s >= 0.59, "overlap on step {frame}");
            if frame == 179 {
                assert!(w[follower].s > 41.0 && w[follower].ground_speed < 0.1);
                assert!(w[passing].s > w[leader].s + 2.0);
            }
            trace.push((w[follower].s, w[follower].gait));
        }
        assert!(trace.last().unwrap().0 > 44.0, "the follower stayed blocked");
        trace
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn head_on_walkers_make_room_and_both_continue_on_their_original_path() {
    use eo_sim::pedestrians::Walker;
    let (net, _) = soma(false, false);
    let path = net.alive_footways().find(|&id| net.footways[id as usize].length > 80.0).unwrap();
    let run = |reverse_order: bool| {
        let mut cfg = RegionConfig::js_pool(7, 0);
        cfg.vehicle_pool = 0;
        cfg.crowd = Some(CrowdDensity::standard(1.0));
        let focus = Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 };
        let mut r = Region::new(&net, 0, cfg, focus);
        r.viewers = Some(vec![focus]);
        let mut walkers = [(1, 40.0, 1), (2, 44.0, -1)];
        if reverse_order { walkers.reverse(); }
        for (id, s, dir) in walkers {
            let mut w = Walker::new(id, path, s, dir, 1.5, 0.0, 1, false, 0.0);
            w.activity_timer = 120.0;
            r.crowd.push(w);
        }
        r.crowd.refresh_positions(&net);
        let mut trace = Vec::new();
        for frame in 1..=360 {
            r.step(&net, frame as f64 / 60.0, 1.0 / 60.0);
            let i = usize::from(reverse_order);
            let separation = (r.crowd.x[i] - r.crowd.x[1-i]).hypot(r.crowd.z[i] - r.crowd.z[1-i]);
            assert!(separation >= consts::WALKER_WIDTH_M, "frame {frame}, separation {separation}");
            trace.push((r.crowd.x[i], r.crowd.z[i]));
        }
        let i = usize::from(reverse_order);
        assert!(r.crowd.walkers[i].s > 46.0 && r.crowd.walkers[1-i].s < 38.0);
        trace
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn the_survey_measures_fronts_and_adds_walks_of_their_own() {
    let (plain, _) = soma(false, false);
    assert!(plain.footways.iter().all(|f| f.activity == FootActivity::default()), "no survey, no activity");
    let (net, _) = soma(true, true);
    let alive: Vec<_> = net.footways.iter().filter(|f| f.alive).collect();
    assert_eq!(alive.len(), plain.footways.iter().filter(|f| f.alive).count() + 1, "one walk of its own more");
    // most footways find their front along most of their length (corners and short stubs less).
    let fronted = alive.iter().filter(|f| f.activity.shops > 0.8 && (f.activity.storeys - 6.0).abs() < 1.5).count();
    assert!(fronted * 10 > alive.len() * 7, "{fronted} of {} fronted", alive.len());
    assert!(alive.iter().all(|f| f.activity.night == 0.0));
    let walk = alive.iter().find(|f| f.activity.place > 0.0).expect("the plaza path");
    assert_eq!(walk.activity.place, consts::PLACE_PEDESTRIAN);
    assert!(walk.routable);
}

#[test]
fn the_disc_holds_what_its_footways_hold_and_a_cut_rebuilds_it() {
    let (net, _) = soma(true, true);
    let mut world = World::new(net);
    let mut cfg = RegionConfig::game_default(1);
    cfg.hour = 12.0;
    cfg.crowd = Some(CrowdDensity::standard(1.0));
    let d = cfg.crowd.unwrap();
    let focus = Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 };
    world.regions.push(Region::new(&world.net, 0, cfg, focus));
    for _ in 0..120 {
        world.step();
    }
    let r = &world.regions[0];
    let want = r.crowd_census(&world.net, d, 12.0 + world.time / 3600.0);
    let n = r.crowd.walkers.len();
    assert!(want.people > 20.0, "{want:?}");
    assert!((n as f64 - want.people.min(d.max_bodies as f64)).abs() <= 3.0 + 0.05 * want.people, "{n} walkers for {:.1} expected", want.people);
    assert!(n <= d.max_bodies);
    // every walker inside the keep radius.
    for i in 0..n {
        assert!((r.crowd.x[i] - SOMA[0]).hypot(r.crowd.z[i] - SOMA[1]) <= d.keep_radius_m);
    }
    // the same disc at 03:00 holds far fewer: the hour, through a cut (a fresh region there).
    let mut night_cfg = cfg;
    night_cfg.hour = 3.0;
    let mut night = Region::new(&world.net, 0, night_cfg, focus);
    for s in 1..=120 {
        night.step(&world.net, s as f64 / 60.0, 1.0 / 60.0);
    }
    assert!((night.crowd.walkers.len() as f64) < 0.3 * n as f64, "{} at 03:00 against {n} at noon", night.crowd.walkers.len());
    // the JS disc without the crowd: its own fixed count, whatever the footways.
    let mut js = Region::new(&world.net, 0, RegionConfig::game_default(1), focus);
    for s in 1..=120 {
        js.step(&world.net, s as f64 / 60.0, 1.0 / 60.0);
    }
    assert!(js.crowd.walkers.len() <= consts::CrowdBubble::for_level(consts::DEFAULT_PEOPLE_LEVEL).max_bodies);
}

/// At a street of bars in the evening many walkers stand at the doors (the
/// door gathering); the same street of shops at noon keeps the JS pauses.
#[test]
fn nightlife_fronts_gather_people_at_their_doors() {
    let standing = |night: bool, hour: f64| {
        let (net, _) = soma_with(true, false, night);
        let mut cfg = RegionConfig::game_default(1);
        cfg.hour = hour;
        cfg.crowd = Some(CrowdDensity::standard(1.0));
        let mut r = Region::new(&net, 0, cfg, Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 });
        for s in 1..=(240 * 60) {
            r.step(&net, s as f64 / 60.0, 1.0 / 60.0);
        }
        let n = r.out.walkers.len().max(1);
        r.out.walkers.iter().filter(|w| w.speed <= 0.0).count() as f64 / n as f64
    };
    let bars = standing(true, 21.0);
    let shops = standing(false, 21.0);
    assert!(bars > shops + 0.15, "standing share: bars {bars:.2}, shops {shops:.2}");
}

/// (`with_sections`) The footways stand on the drawn walks: each street drawn
/// wider than the class model (here every street's carriageway 3 m wider a
/// side, its walks 4 m) moves its walking lines out onto the drawn walk, a
/// line half a throughway in from the frontage zone, and its kerb trims to
/// the drawn kerbs; a walk of its own over a drawn carriageway is cut there.
#[test]
fn the_footways_stand_on_the_drawn_walks() {
    let base = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let tiles = native::tiles_around(SOMA[0], SOMA[1], 600.0);
    let plain = base.build(&tiles);
    // the drawn street: every built carriageway, 3 m wider a side, walks of 4 m.
    let pieces: Vec<native::DrawnSection> = plain
        .segments
        .iter()
        .flat_map(|s| s.points.windows(2).map(move |w| native::DrawnSection { a: w[0], b: w[1], half: s.half + 3.0, walks: [4.0, 4.0] }))
        .collect();
    let dims = base.dims.clone();
    let path = vec![[SOMA[0] - 60.0, SOMA[1] - 60.0], [SOMA[0] + 60.0, SOMA[1] + 60.0]];
    let drawn = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap().with_sections(pieces.clone()).with_paths(vec![PathWay::standard("diag".into(), "footway".into(), path)]).build(&tiles);
    // each street's pair of footways (each the other's far kerb): half their
    // separation at their middles is the drawn kerb (the class half + 3 m)
    // plus the walking line's place on the 4 m walk.
    let line = (4.0 - dims.frontage_zone_m - dims.throughway_m / 2.0).max(2.0);
    let mid = |f: &eo_sim::network::FootwayBuild| {
        let cum = eo_sim::geom::cumulative(&f.points);
        let (x, z, _, _, _) = eo_sim::geom::at_arc(&f.points, &cum, cum[cum.len() - 1] / 2.0);
        [x, z]
    };
    let (mut on, mut all) = (0, 0);
    for (i, f) in drawn.footways.iter().enumerate() {
        let Some(j) = f.cross_index[0].map(|j| j as usize).filter(|&j| j > i) else { continue };
        let (p, q) = (mid(f), mid(&drawn.footways[j]));
        let c = [(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0];
        let Some(seg) = plain.segments.iter().find(|s| eo_sim::geom::dist_to_polyline(&s.points, c[0], c[1]) < 0.3) else { continue };
        all += 1;
        let half_sep = (p[0] - q[0]).hypot(p[1] - q[1]) / 2.0;
        if (half_sep - (seg.half + 3.0 + line)).abs() < 0.3 {
            on += 1;
        }
    }
    assert!(all > 100 && on * 10 > all * 8, "{on} of {all} street pairs on the drawn walks' walking line");
    let on_walk = |p: [f64; 2]| {
        // the distance from the nearest drawn centreline past its kerb, as a share of the 4 m walk
        let mut best = f64::INFINITY;
        let mut half = 0.0;
        for s in &pieces {
            let (dx, dz) = (s.b[0] - s.a[0], s.b[1] - s.a[1]);
            let l2 = dx * dx + dz * dz;
            if l2 < 1e-9 {
                continue;
            }
            let t = (((p[0] - s.a[0]) * dx + (p[1] - s.a[1]) * dz) / l2).clamp(0.0, 1.0);
            let d = (s.a[0] + dx * t - p[0]).hypot(s.a[1] + dz * t - p[1]);
            if d < best {
                best = d;
                half = s.half;
            }
        }
        (best - half) / 4.0
    };
    // the kerb trims are the drawn kerbs: the class model's plus the drawn street's 3 m.
    let mut more: Vec<f64> = vec![];
    for (a, b) in plain.footways.iter().zip(drawn.footways.iter()).filter(|(a, _)| !a.segment.starts_with('p')) {
        for e in 0..2 {
            if a.ends[e].kerb_trim > 0.0 {
                more.push(b.ends[e].kerb_trim - a.ends[e].kerb_trim);
            }
        }
    }
    more.sort_by(|a, b| a.total_cmp(b));
    assert!(!more.is_empty() && (more[more.len() / 2] - 3.0).abs() < 0.5, "kerb trims {} more", more.get(more.len() / 2).copied().unwrap_or(f64::NAN));
    // the diagonal walk across the blocks is cut at every carriageway it crosses: no piece on one.
    let walks: Vec<_> = drawn.footways.iter().filter(|f| f.segment.starts_with("pdiag")).collect();
    assert!(walks.len() >= 2, "{} pieces", walks.len());
    for w in walks {
        for p in &w.points {
            assert!(on_walk(*p) > -0.75 / 4.0 - 1e-6, "a walk's point on a carriageway");
        }
    }
}

#[test]
fn a_divided_road_preserves_sidewalks_and_links_on_each_side_of_a_cut() {
    use eo_data::sim_source::{Oneway, SimRoad, SimSource, TrafficLane, TrafficSection};

    let base = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let half = base.dims.city_lane_m / 2.0;
    let width = base.dims.throughway_m;
    let cut_z = 100.0 - half - width / 2.0;
    let road = |id: &str, points| SimRoad {
        id: id.into(), name: "Boulevard".into(), highway: "secondary".into(),
        oneway: Oneway::Forward, lanes: Some(1), maxspeed: String::new(),
        sidewalk: "both".into(), bridge: false, tunnel: false, layer: 0, points,
    };
    let main = road("main", vec![[20.0, 100.0], [120.0, 100.0]]);
    let opposing = road("opposing", vec![[85.0, cut_z], [55.0, cut_z]]);
    let section = |road: &SimRoad| TrafficSection {
        way: road.id.clone(), points: road.points.clone(), half, walks: [width; 2], walk_gaps: [vec![], vec![]],
        lanes: vec![TrafficLane { direction: 1, width: 2.0 * half, lateral: 0.0 }],
        shared_bidirectional: false, paint_span: None, paint: vec![], crosses_road: false, surface: vec![], ribbon: None, carriageway_spans: vec![],
    };
    let sections = vec![section(&main), section(&opposing)];
    let source = native::NativeSource::new(SimSource { roads: vec![main, opposing], signals: vec![] }, base.dims, base.timing)
        .with_traffic_sections(sections);
    let tiles = [eo_sim::network::TileKey { x: 0, z: 0 }];
    let built = source.build(&tiles);
    let on_main: Vec<_> = built.footways.iter().enumerate().filter(|(_, f)| f.segment == "nmain:0").collect();
    let [(left, start), (right, finish), (outside, far)] = on_main.as_slice() else {
        panic!("the median walk should be split and the outside walk should be continuous");
    };
    assert_eq!(start.points[0][0], 20.0);
    assert!(start.points.last().unwrap()[0] < 55.0);
    assert!(finish.points[0][0] > 85.0);
    assert_eq!(finish.points.last().unwrap()[0], 120.0);
    assert_eq!(start.cross_index, [Some(*outside as u32), None]);
    assert_eq!(finish.cross_index, [None, Some(*outside as u32)]);
    assert_eq!(far.cross_index, [Some(*left as u32), Some(*right as u32)]);
    assert_eq!(far.original_arc_start, None);

    let above = source.with_levels([("opposing".into(), 1)].into());
    assert_eq!(above.build(&tiles).footways.iter().filter(|f| f.segment == "nmain:0").count(), 2);
}

#[test]
fn painted_sidewalk_gaps_match_both_section_directions_and_keep_the_kerbs() {
    use eo_data::sim_source::{Oneway, SimRoad, SimSource, TrafficSection};
    let base = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let half = base.dims.city_lane_m;
    let width = base.dims.throughway_m;
    let road = SimRoad {
        id: "street".into(), name: "Street".into(), highway: "residential".into(),
        oneway: Oneway::Both, lanes: Some(2), maxspeed: String::new(),
        sidewalk: "both".into(), bridge: false, tunnel: false, layer: 0,
        points: vec![[20.0, 100.0], [120.0, 100.0]],
    };
    let section = |points, walk_gaps| TrafficSection {
        way: road.id.clone(), points, half, walks: [width; 2], walk_gaps,
        lanes: vec![], shared_bidirectional: false, paint_span: None, paint: vec![],
        crosses_road: false, surface: vec![], ribbon: None, carriageway_spans: vec![],
    };
    let sections = vec![
        section(vec![[20.0, 100.0], [70.0, 100.0]], [vec![], vec![[25.0, 50.0]]]),
        section(vec![[120.0, 100.0], [70.0, 100.0]], [vec![[35.0, 50.0]], vec![]]),
    ];
    let source = native::NativeSource::new(SimSource { roads: vec![road], signals: vec![] }, base.dims, base.timing)
        .with_traffic_sections(sections);
    let tile = eo_sim::network::TileKey::of(70.0, 100.0);
    let build = source.build(&[tile]);
    let [start, finish, opposite] = build.footways.as_slice() else {
        panic!("the two gaps should cut the same sidewalk into two walks");
    };
    assert_eq!(start.points[0][0], 20.0);
    assert!(start.points.last().unwrap()[0] < 45.0);
    assert!(finish.points[0][0] > 85.0);
    assert_eq!(finish.points.last().unwrap()[0], 120.0);
    assert_eq!(opposite.original_arc_start, None);
    assert_eq!(start.cross_index, [Some(2), None]);
    assert_eq!(finish.cross_index, [None, Some(2)]);
    assert_eq!(opposite.cross_index, [Some(0), Some(1)]);
    assert!(start.ends[1].no_crossing && finish.ends[0].no_crossing);
}

#[test]
fn an_adjacent_motor_lane_cuts_a_walk_without_cutting_transverse_or_elevated_lanes() {
    use eo_data::sim_source::{Oneway, SimRoad, SimSource, TrafficLane, TrafficSection};
    let base = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let half = base.dims.city_lane_m;
    let width = base.dims.throughway_m;
    let walk_z = 100.0 - half - width / 2.0;
    let make_road = |id: &str, points, sidewalk: &str| SimRoad {
        id: id.into(), name: id.into(), highway: "residential".into(),
        oneway: Oneway::Both, lanes: Some(2), maxspeed: String::new(),
        sidewalk: sidewalk.into(), bridge: false, tunnel: false, layer: 0, points,
    };
    let roads = vec![
        make_road("street", vec![[20.0, 100.0], [120.0, 100.0]], "both"),
        make_road("parallel", vec![[45.0, walk_z], [85.0, walk_z]], "separate"),
        make_road("crossing", vec![[95.0, 60.0], [95.0, 140.0]], "separate"),
    ];
    let sections = roads.iter().map(|road| TrafficSection {
        way: road.id.clone(), points: road.points.clone(), half, walks: [width; 2], walk_gaps: Default::default(),
        lanes: if road.id == "street" { vec![] } else {
            vec![TrafficLane { direction: 1, lateral: 0.0, width: half }]
        },
        shared_bidirectional: false, paint_span: None, paint: vec![], crosses_road: false, surface: vec![], ribbon: None, carriageway_spans: vec![],
    }).collect();
    let source = native::NativeSource::new(SimSource { roads, signals: vec![] }, base.dims, base.timing)
        .with_traffic_sections(sections);
    let tile = eo_sim::network::TileKey::of(70.0, 100.0);
    let build = source.build(&[tile]);
    let [start, finish, opposite] = build.footways.as_slice() else {
        panic!("only the adjacent lane should cut the walk");
    };
    assert!(start.points.last().unwrap()[0] < 45.0);
    assert!(finish.points[0][0] > 85.0 && finish.points[0][0] < 95.0);
    assert_eq!(finish.points.last().unwrap()[0], 120.0);
    assert_eq!(opposite.cross_index, [Some(0), Some(1)]);

    let above = source.with_levels([("parallel".into(), 1)].into()).build(&[tile]);
    assert_eq!(above.footways.len(), 2);
    assert!(above.footways.iter().all(|f| f.original_arc_start.is_none()));
}

#[test]
fn a_skewed_junction_lane_ends_the_sidewalk_before_its_motor_lanes() {
    use eo_data::sim_source::{Oneway, SimRoad, SimSource, TrafficLane, TrafficSection};
    use eo_sim::network::TileKey;
    let base = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let half = base.dims.city_lane_m;
    let width = base.dims.throughway_m;
    let road = |id: &str, points, sidewalk: &str| SimRoad {
        id: id.into(), name: id.into(), highway: "residential".into(),
        oneway: Oneway::Both, lanes: Some(2), maxspeed: String::new(),
        sidewalk: sidewalk.into(), bridge: false, tunnel: false, layer: 0, points,
    };
    for approach in [
        vec![[20.0, 100.0], [120.0, 100.0]],
        // A short final piece leaves the lane conflict on the preceding piece.
        vec![[20.0, 100.0], [119.5, 100.0], [120.0, 100.0]],
    ] {
        let roads = vec![
            road("sidewalk", approach, "both"),
            road("skew", vec![[120.0, 100.0], [80.0, 130.0]], "separate"),
        ];
        let sections = roads.iter().map(|road| TrafficSection {
            way: road.id.clone(), points: road.points.clone(), half, walks: [width; 2],
            walk_gaps: Default::default(), lanes: if road.id == "skew" {
                vec![TrafficLane { direction: 1, lateral: 0.0, width: half }]
            } else { vec![] },
            shared_bidirectional: false, paint_span: None, paint: vec![], crosses_road: false,
            surface: vec![], ribbon: None, carriageway_spans: vec![],
        }).collect();
        let source = native::NativeSource::new(SimSource { roads, signals: vec![] }, base.dims.clone(), base.timing.clone())
            .with_traffic_sections(sections);
        let tile = [TileKey::of(70.0, 100.0)];
        let build = source.build(&tile);
        let [south, north] = build.footways.as_slice() else {
            panic!("a separated approach must leave two usable sidewalks");
        };
        let endpoint = north.points.last().unwrap();
        assert!(endpoint[0] < 120.0 - half && endpoint[1] > 100.0, "approach endpoint {endpoint:?}, other sidewalk {:?}", south.points);
        assert_eq!(north.cross_index, [Some(0), None]);
        assert_eq!(south.cross_index, [Some(1), None]);
        assert_eq!(south.points.last().unwrap()[0], 120.0);
        let crossing = [[120.0, 100.0], [80.0, 130.0]];
        let clearance = eo_sim::geom::dist_to_polyline(&crossing, endpoint[0], endpoint[1]);
        assert!(clearance >= half / 2.0 + eo_sim::consts::PERSON_CAPSULE_R_M);

        let above = source.with_levels([("skew".into(), 1)].into()).build(&tile);
        assert_eq!(above.footways.len(), 2);
        assert!(above.footways.iter().all(|f| f.original_arc_start.is_none()));
    }
}

#[test]
fn a_separate_at_grade_lane_cuts_the_sidewalk_only_inside_paved_bounds() {
    use eo_data::sim_source::{Oneway, SimRoad, SimSource, TrafficLane, TrafficSection};
    use eo_sim::network::TileKey;

    let base = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let half = base.dims.city_lane_m;
    let width = base.dims.throughway_m;
    let road = |id: &str, points, sidewalk: &str| SimRoad {
        id: id.into(), name: String::new(), highway: "residential".into(),
        oneway: Oneway::Both, lanes: Some(2), maxspeed: String::new(),
        sidewalk: sidewalk.into(), bridge: false, tunnel: false, layer: 0, points,
    };
    let roads = vec![
        road("sidewalk", vec![[20.0, 100.0], [120.0, 100.0]], "both"),
        // The motor approach begins inside the sidewalk and the extracts
        // have no common road vertex or drawn junction.
        road("separate", vec![[100.0, 100.0 + half], [100.0, 150.0]], "separate"),
    ];
    let sections = roads.iter().map(|road| TrafficSection {
        way: road.id.clone(), points: road.points.clone(), half, walks: [width; 2],
        walk_gaps: Default::default(), lanes: if road.id == "separate" {
            vec![TrafficLane { direction: 1, lateral: 0.0, width: half }]
        } else { vec![] },
        shared_bidirectional: false, paint_span: None, paint: vec![], crosses_road: false,
        surface: vec![], ribbon: None, carriageway_spans: vec![],
    }).collect();
    let source = native::NativeSource::new(SimSource { roads, signals: vec![] }, base.dims, base.timing)
        .with_traffic_sections(sections);
    let tile = [TileKey::of(70.0, 100.0)];
    let build = source.build(&tile);
    let [south, west, east] = build.footways.as_slice() else {
        panic!("the lane should split only the north sidewalk");
    };
    assert_eq!(south.road_side, 1);
    assert_eq!(west.road_side, -1);
    assert_eq!(east.road_side, -1);
    let west_gap = 100.0 - west.points.last().unwrap()[0];
    let east_gap = east.points[0][0] - 100.0;
    for gap in [west_gap, east_gap] {
        assert!((half / 2.0..half / 2.0 + eo_sim::consts::WALKER_LATERAL_LIMIT_M).contains(&gap));
    }
    assert_eq!(west.cross_index, [Some(0), None]);
    assert_eq!(east.cross_index, [None, Some(0)]);

    let above = source.with_levels([("separate".into(), 1)].into()).build(&tile);
    assert_eq!(above.footways.len(), 2);
    assert!(above.footways.iter().all(|foot| foot.original_arc_start.is_none()));
}

#[test]
fn a_shared_service_road_does_not_route_walkers_through_a_crossing_motor_lane() {
    use eo_data::sim_source::{Oneway, SimRoad, SimSource, TrafficLane, TrafficSection};
    use eo_sim::network::TileKey;

    let base = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let width = base.dims.city_lane_m;
    let make_road = |id: &str, highway: &str, points, lanes, sidewalk: &str| SimRoad {
        id: id.into(), name: id.into(), highway: highway.into(), points,
        oneway: Oneway::Both, lanes: Some(lanes), maxspeed: String::new(), sidewalk: sidewalk.into(),
        bridge: false, tunnel: false, layer: 0,
    };
    let roads = vec![
        make_road("service", "service", vec![[20.0, 100.0], [120.0, 100.0]], 1, "both"),
        make_road("through", "tertiary", vec![[70.0, 40.0], [70.0, 160.0]], 2, "separate"),
    ];
    let build = |crosses_road, elevated| {
        let sections = roads.iter().map(|road| {
            let shared = road.id == "service";
            TrafficSection {
                way: road.id.clone(), points: road.points.clone(),
                half: if shared { width / 2.0 } else { width },
                walks: [base.dims.throughway_m; 2], walk_gaps: Default::default(),
                lanes: if shared { vec![] } else { vec![
                    TrafficLane { direction: 1, lateral: -width / 2.0, width },
                    TrafficLane { direction: -1, lateral: width / 2.0, width },
                ] },
                shared_bidirectional: shared, paint_span: None, paint: vec![],
                crosses_road: shared && crosses_road, surface: vec![], ribbon: None, carriageway_spans: vec![],
            }
        }).collect();
        let levels = if elevated { [("through".into(), 1)].into() } else { Default::default() };
        native::NativeSource::new(SimSource { roads: roads.clone(), signals: vec![] }, base.dims.clone(), base.timing.clone())
            .with_levels(levels).with_traffic_sections(sections).build(&[TileKey::of(70.0, 100.0)])
    };
    let crossed = build(true, false);
    assert!(crossed.lanes.iter().all(|lane| lane.segment == "nthrough:0"));
    assert_eq!(crossed.footways.len(), 4);
    for sidewalk in &crossed.footways {
        let start = sidewalk.points[0][0];
        let end = sidewalk.points.last().unwrap()[0];
        assert!(end <= 70.0 - width || start >= 70.0 + width);
    }
    for compared in [build(false, false), build(true, true)] {
        assert_eq!(compared.footways.len(), 2);
        assert!(compared.footways.iter().all(|walk| walk.original_arc_start.is_none()));
    }
}

#[test]
fn matched_street_sections_only_route_pedestrians_on_drawn_sides() {
    use eo_data::sim_source::{Oneway, SimRoad, SimSource, TrafficLane, TrafficSection};

    let base = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let half = base.dims.city_lane_m;
    let width = base.dims.throughway_m;
    let road = SimRoad {
        id: "connector".into(), name: String::new(), highway: "tertiary_link".into(),
        oneway: Oneway::Both, lanes: Some(2), maxspeed: String::new(),
        sidewalk: String::new(), bridge: false, tunnel: false, layer: 0,
        points: vec![[20.0, 100.0], [120.0, 100.0]],
    };
    let section = |walks| TrafficSection {
        way: road.id.clone(), points: road.points.iter().rev().copied().collect(),
        half, walks, walk_gaps: Default::default(),
        lanes: vec![
            TrafficLane { direction: 1, lateral: -half / 2.0, width: half },
            TrafficLane { direction: -1, lateral: half / 2.0, width: half },
        ],
        shared_bidirectional: false, paint_span: None, paint: vec![], crosses_road: false, surface: vec![], ribbon: None, carriageway_spans: vec![],
    };
    let tile = eo_sim::network::TileKey::of(70.0, 100.0);
    let build = |sections| {
        native::NativeSource::new(SimSource { roads: vec![road.clone()], signals: vec![] }, base.dims.clone(), base.timing.clone())
            .with_traffic_sections(sections).build(&[tile])
    };
    assert_eq!(build(vec![]).footways.len(), 2);
    let closed = build(vec![section([0.0, 0.0])]);
    assert_eq!(closed.lanes.len(), 2);
    assert!(closed.footways.is_empty());
    let open = build(vec![section([width, 0.0])]);
    let [walk] = open.footways.as_slice() else { panic!("only one side has a drawn walk"); };
    assert_eq!(walk.road_side, 1);
    assert_eq!(walk.cross_index, [None; 2]);
}

#[test]
fn adjoining_kerbs_can_consume_the_whole_sidewalk_of_a_short_connector() {
    use eo_data::sim_source::{Oneway, SimRoad, SimSource, TrafficSection};
    use eo_sim::network::TileKey;
    let base = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let half = 2.0 * base.dims.city_lane_m;
    let width = base.dims.throughway_m;
    let roads: Vec<_> = [
        ("connector", [20.0, 100.0], [30.0, 100.0]),
        ("west", [20.0, 100.0], [20.0, 160.0]),
        ("east", [30.0, 100.0], [30.0, 40.0]),
    ].into_iter().map(|(id, start, end)| SimRoad {
        id: id.into(), name: id.into(), highway: "residential".into(),
        oneway: Oneway::Both, lanes: Some(4), maxspeed: String::new(), sidewalk: "both".into(),
        bridge: false, tunnel: false, layer: 0, points: vec![start, end],
    }).collect();
    let sections = roads.iter().map(|road| TrafficSection {
        way: road.id.clone(), points: road.points.clone(), half, walks: [width; 2], walk_gaps: Default::default(),
        lanes: vec![],
        shared_bidirectional: false, paint_span: None, paint: vec![], crosses_road: false, surface: vec![], ribbon: None, carriageway_spans: vec![],
    }).collect();
    let source = native::NativeSource::new(SimSource { roads, signals: vec![] }, base.dims, base.timing)
        .with_traffic_sections(sections);
    let tiles = [TileKey::of(20.0, 100.0)];
    let build = source.build(&tiles);
    assert!(build.lanes.iter().any(|lane| lane.segment == "nconnector:0"));
    assert_eq!(build.footways.len(), 4);
    for (i, walk) in build.footways.iter().enumerate() {
        assert_ne!(walk.segment, "nconnector:0");
        for (end, other) in walk.cross_index.iter().enumerate() {
            let other = other.expect("each remaining kerb still has its paired approach");
            assert_eq!(build.footways[other as usize].cross_index[end], Some(i as u32));
        }
    }
}

/// (`with_crossings`) With the crosswalks known, a walker crosses an
/// unsignalled junction's street only where one is mapped: none mapped, no
/// footway end may be crossed but at a signal; every band mapped, all may.
#[test]
fn walkers_cross_where_a_crosswalk_is_mapped() {
    let tiles = native::tiles_around(SOMA[0], SOMA[1], 600.0);
    let load = || native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let plain = load().build(&tiles);
    assert!(plain.footways.iter().all(|f| !f.ends[0].no_crossing && !f.ends[1].no_crossing), "as before without the survey");
    let far = load().with_crossings(vec![[1.0e7, 1.0e7]]).build(&tiles);
    let street_ends = far.footways.iter().filter(|f| !f.segment.starts_with('p')).count() * 2;
    let refused = far.footways.iter().map(|f| f.ends.iter().filter(|e| e.no_crossing).count()).sum::<usize>();
    assert_eq!(refused, street_ends, "nothing mapped near: every band refused");
    // a crosswalk mapped across every street's end at its band (the middle of
    // the band's two kerbs): nearly every end may be crossed.
    let band = |f: &eo_sim::network::FootwayBuild, e: usize| {
        let cum = eo_sim::geom::cumulative(&f.points);
        let len = cum[cum.len() - 1];
        let s = if e == 0 { f.ends[0].crossing_arc } else { len - f.ends[1].crossing_arc };
        let (x, z, _, _, _) = eo_sim::geom::at_arc(&f.points, &cum, s.clamp(0.0, len));
        [x, z]
    };
    let mut mapped = vec![];
    for f in &plain.footways {
        for e in 0..2 {
            let Some(j) = f.cross_index[e] else { continue };
            let (p, q) = (band(f, e), band(&plain.footways[j as usize], e));
            mapped.push([(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0]);
        }
    }
    let all = load().with_crossings(mapped).build(&tiles);
    let near = all.footways.iter().filter(|f| !f.segment.starts_with('p')).map(|f| f.ends.iter().filter(|e| !e.no_crossing).count()).sum::<usize>();
    assert!(near * 10 > street_ends * 9, "{near} of {street_ends} bands near their crosswalk");
}

/// (`plaza_walks`) A plaza is crossed by straight walks wholly inside it,
/// joined at their ends to its outline cut there: one routable network.
#[test]
fn a_plaza_is_crossed_by_walks_inside_it() {
    // an L-shaped plaza, 120 x 80 m less a 60 x 40 m corner
    let ring = vec![[0.0, 0.0], [120.0, 0.0], [120.0, 40.0], [60.0, 40.0], [60.0, 80.0], [0.0, 80.0], [0.0, 0.0]];
    let walks = native::plaza_walks("t", &ring);
    let chords: Vec<_> = walks.iter().filter(|w| w.id.starts_with("tw")).collect();
    let edges: Vec<_> = walks.iter().filter(|w| w.id.starts_with("te")).collect();
    assert!(chords.len() >= 3, "{} walks across", chords.len());
    assert_eq!(edges.len(), chords.len() * 2, "the outline cut at each walk's two ends");
    let inside = |x: f64, z: f64| !(x > 60.0 + 1e-6 && z > 40.0 + 1e-6) && (-1e-6..=120.0 + 1e-6).contains(&x) && (-1e-6..=80.0 + 1e-6).contains(&z);
    for c in &chords {
        let (a, b) = (c.points[0], c.points[1]);
        for k in 0..=20 {
            let t = k as f64 / 20.0;
            assert!(inside(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t), "{} leaves the plaza", c.id);
        }
    }
    // every walk's ends are an outline piece's ends (shared nodes), and the pieces close the ring.
    let key = |p: [f64; 2]| ((p[0] * 100.0).round() as i64, (p[1] * 100.0).round() as i64);
    let ends: std::collections::HashSet<_> = edges.iter().flat_map(|e| [key(e.points[0]), key(e.points[e.points.len() - 1])]).collect();
    for c in &chords {
        assert!(ends.contains(&key(c.points[0])) && ends.contains(&key(c.points[1])));
    }
    let around: f64 = edges.iter().map(|e| e.points.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum::<f64>()).sum();
    assert!((around - 400.0).abs() < 1.0, "the outline's pieces are its 400 m: {around}");
    // deterministic, and nothing for a plaza too small to cross.
    assert_eq!(native::plaza_walks("t", &ring).len(), walks.len());
    assert!(native::plaza_walks("s", &[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]).is_empty());
}

/// (`--people-groups`, `RegionConfig::groups`) A social group keeps
/// together: after four minutes every member still stands within its
/// formation's reach of its leader (none further than a talking circle's
/// width and a side step), walks, waits and stops with it, and the groups'
/// members are flagged with their places; strangers are left as they were.
/// Without the option nobody is in a party (the JS spawn, as before).
#[test]
fn social_groups_keep_together() {
    use eo_sim::output::{FLAG_PARTY, FLAG_PARTY_SLOT_MASK, FLAG_PARTY_SLOT_SHIFT};
    let run = |groups: bool| {
        let (net, _) = soma(true, false);
        let mut cfg = RegionConfig::game_default(1);
        cfg.hour = 13.0;
        cfg.crowd = Some(CrowdDensity::standard(1.0));
        cfg.groups = groups;
        let mut r = Region::new(&net, 0, cfg, Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 });
        let mut apart = 0.0f64;
        let mut together = 0usize;
        let mut split_moving = 0usize;
        for s in 1..=(240 * 60) {
            r.step(&net, s as f64 / 60.0, 1.0 / 60.0);
            if s % 60 != 0 {
                continue;
            }
            let at: std::collections::HashMap<u32, usize> = r.crowd.walkers.iter().enumerate().map(|(i, w)| (w.key, i)).collect();
            for (i, w) in r.crowd.walkers.iter().enumerate() {
                let Some(p) = w.party.filter(|p| p.slot > 0) else { continue };
                let Some(&li) = at.get(&p.leader) else { continue };
                let d = (r.crowd.x[i] - r.crowd.x[li]).hypot(r.crowd.z[i] - r.crowd.z[li]);
                apart = apart.max(d);
                together += 1;
                let (a, b) = (w.ground_speed > 0.0, r.crowd.walkers[li].ground_speed > 0.0);
                if a != b {
                    split_moving += 1;
                }
            }
        }
        let flagged = r.out.walkers.iter().filter(|w| w.flags & FLAG_PARTY != 0).count();
        let slots_ok = r.out.walkers.iter().filter(|w| w.flags & FLAG_PARTY != 0).all(|w| ((w.flags & FLAG_PARTY_SLOT_MASK) >> FLAG_PARTY_SLOT_SHIFT) < 3);
        (r.crowd.walkers.iter().filter(|w| w.party.is_some()).count(), apart, together, split_moving, flagged, slots_ok, r.crowd.walkers.len())
    };
    let (off_parties, _, _, _, off_flagged, _, _) = run(false);
    assert_eq!((off_parties, off_flagged), (0, 0), "no parties without the option");
    let (parties, apart, together, split, flagged, slots_ok, n) = run(true);
    println!("{parties} of {n} walkers in groups, {together} member samples, farthest from the leader {apart:.2} m, {split} moving apart");
    assert!(parties * 4 > n, "about half the walkers walk with company: {parties} of {n}");
    assert!(together > 100 && flagged > 0 && slots_ok);
    // the widest place: three abreast end to end, or a trio's circle across
    // (two of its radius), plus a step in transit.
    let reach = (2.0 * consts::GROUP_ABREAST_M).max(2.0 * consts::GROUP_TALK_GAP_M / (2.0 * (std::f64::consts::PI / 3.0).sin())) + 0.2;
    assert!(apart <= reach, "a member {apart:.2} m from its leader");
    assert_eq!(split, 0, "members walk and stop with their leader");
}

/// (`--people-crosswalks`, `NativeSource::with_zebras`) The crossing bands
/// move onto the drawn zebras: a zebra drawn 2 m further out than each
/// street end's class band moves the band there; a street end with no zebra
/// drawn near it is not crossed, at a signal too. Without zebras, as before.
#[test]
fn walkers_cross_on_the_drawn_zebras() {
    let tiles = native::tiles_around(SOMA[0], SOMA[1], 600.0);
    let load = || native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let plain = load().build(&tiles);
    assert!(plain.footways.iter().all(|f| !f.ends[0].zebra_only && !f.ends[1].zebra_only), "as before without zebras");
    // the zebra of each street end: on the street's centreline (the middle of
    // the two footways' bands), 2 m further from the node.
    let point = |f: &eo_sim::network::FootwayBuild, e: usize, extra: f64| {
        let cum = eo_sim::geom::cumulative(&f.points);
        let len = cum[cum.len() - 1];
        let s = if e == 0 { f.ends[0].crossing_arc + extra } else { len - f.ends[1].crossing_arc - extra };
        let (x, z, _, _, _) = eo_sim::geom::at_arc(&f.points, &cum, s.clamp(0.0, len));
        [x, z]
    };
    let mut zebras = vec![];
    for f in &plain.footways {
        for e in 0..2 {
            let Some(j) = f.cross_index[e] else { continue };
            let (p, q) = (point(f, e, 2.0), point(&plain.footways[j as usize], e, 2.0));
            zebras.push([(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0]);
        }
    }
    let on = load().with_zebras(zebras).build(&tiles);
    let mut moved = 0;
    let mut ends = 0;
    for (f, g) in plain.footways.iter().zip(&on.footways) {
        if f.segment.starts_with('p') {
            continue;
        }
        for e in 0..2 {
            if f.cross_index[e].is_none() { continue; }
            ends += 1;
            assert!(g.ends[e].zebra_only);
            if !g.ends[e].no_crossing && (g.ends[e].crossing_arc - f.ends[e].crossing_arc - 2.0).abs() < 0.5 {
                moved += 1;
            }
        }
    }
    assert!(moved * 10 > ends * 8, "{moved} of {ends} bands on their zebra");
    let none = load().with_zebras(vec![[1.0e7, 1.0e7]]).build(&tiles);
    assert!(none.footways.iter().filter(|f| !f.segment.starts_with('p') && f.cross_index.iter().any(Option::is_some)).all(|f| f.ends.iter().all(|e| e.no_crossing && e.zebra_only)), "no zebra drawn: no crossing");
}

/// (`--people-crosswalks`) With the drawn zebras known a corner leg keeps to
/// its corner: none of the corner legs walked in four minutes round SoMa
/// crosses the centreline of a street with walks (without them the JS joins
/// every footway end at a junction's node, and most do: a walker steps off
/// one corner across the road to another, with no crosswalk or signal). A
/// walk going on across the mouth of a lane with no walks, or round a dead
/// end's last point, is not a crossing.
#[test]
fn corner_legs_keep_to_their_corner() {
    use eo_sim::pedestrians::LegKind;
    let tiles = native::tiles_around(SOMA[0], SOMA[1], 600.0);
    let load = || native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    // a zebra at every street end's class band (so every end keeps its crossings).
    let plain = load().build(&tiles);
    let point = |f: &eo_sim::network::FootwayBuild, e: usize| {
        let cum = eo_sim::geom::cumulative(&f.points);
        let len = cum[cum.len() - 1];
        let s = if e == 0 { f.ends[0].crossing_arc } else { len - f.ends[1].crossing_arc };
        let (x, z, _, _, _) = eo_sim::geom::at_arc(&f.points, &cum, s.clamp(0.0, len));
        [x, z]
    };
    let mut zebras = vec![];
    for f in &plain.footways {
        for e in 0..2 {
            let Some(j) = f.cross_index[e] else { continue };
            let (p, q) = (point(f, e), point(&plain.footways[j as usize], e));
            zebras.push([(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0]);
        }
    }
    // leg a-b crosses centreline piece c-d, more than 0.75 m from c and d (round
    // a dead end's last point, where the street stops, a walk turns about).
    let crosses = |a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]| {
        let o = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
        if !(o(a, b, c) * o(a, b, d) < 0.0 && o(c, d, a) * o(c, d, b) < 0.0) {
            return false;
        }
        let t = o(a, b, c) / (o(a, b, c) - o(a, b, d));
        let len = (d[0] - c[0]).hypot(d[1] - c[1]);
        t * len > 0.75 && (1.0 - t) * len > 0.75
    };
    let run = |src: NativeSource| {
        let mut net = Network::new(src.timing.clone());
        net.add(src.build(&tiles));
        let mut cfg = RegionConfig::game_default(1);
        cfg.hour = 13.0;
        cfg.crowd = Some(CrowdDensity::standard(1.0));
        let mut r = Region::new(&net, 0, cfg, Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 });
        // the centrelines of the streets that have walks (the middle of each
        // footway and the one across its street): a walk continuing across
        // the mouth of a lane with no walks of its own is the walk going on.
        let mut centre: Vec<[[f64; 2]; 2]> = vec![];
        for (i, f) in net.footways.iter().enumerate() {
            let Some(c) = net.footways.get(f.cross[0] as usize).filter(|c| f.alive && c.alive && (f.cross[0] as usize) > i && c.pts.len() == f.pts.len()) else { continue };
            let mid: Vec<[f64; 2]> = f.pts.iter().zip(&c.pts).map(|(a, b)| [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]).collect();
            centre.extend(mid.windows(2).map(|w| [w[0], w[1]]));
        }
        let mut legs = std::collections::HashSet::new();
        for s in 1..=(240 * 60) {
            r.step(&net, s as f64 / 60.0, 1.0 / 60.0);
            for w in &r.crowd.walkers {
                if let Some(l) = w.leg.filter(|l| l.kind == LegKind::Corner && l.n == 2) {
                    legs.insert(((l.pts[0][0] * 10.0) as i64, (l.pts[0][1] * 10.0) as i64, (l.pts[1][0] * 10.0) as i64, (l.pts[1][1] * 10.0) as i64));
                }
            }
        }
        let over = legs.iter().filter(|&&(a, b, c, d)| {
            let (p, q) = ([a as f64 / 10.0, b as f64 / 10.0], [c as f64 / 10.0, d as f64 / 10.0]);
            centre.iter().any(|s| crosses(p, q, s[0], s[1]))
        }).count();
        (legs.len(), over)
    };
    let (before, over_before) = run(load());
    let (after, over_after) = run(load().with_zebras(zebras));
    println!("corner legs: {before} walked, {over_before} across a street; with the zebras {after}, {over_after}");
    assert!(after > 20, "corner legs are still walked: {after}");
    assert_eq!(over_after, 0, "a corner leg crossed a street");
    assert!(over_before > 0, "the JS routing does cross some (the test sees them)");
}

/// (`--people-windows`, `RegionConfig::windows`) A window-shopping stop only
/// in front of a shop's window: round SoMa with every footway's front a shop
/// on one stretch of its line and a house on the next (fronts alternating
/// every 12 m), every walker stopped to look in a window over four minutes
/// stands where a shop fronts its walk (`FootActivity::shop_fronts`), and
/// the masks hold both uses. Without the option browsers stand anywhere on
/// such a walk, a house's front too (the JS's pause table).
#[test]
fn window_shoppers_stand_at_shop_windows() {
    let base = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let tiles = native::tiles_around(SOMA[0], SOMA[1], 600.0);
    let plain = base.build(&tiles);
    let mut edges = vec![];
    for f in &plain.footways {
        let out = [f.normal[0] * f.road_side as f64 * 3.0, f.normal[1] * f.road_side as f64 * 3.0];
        for w in f.points.windows(2) {
            let (a, b) = ([w[0][0] + out[0], w[0][1] + out[1]], [w[1][0] + out[0], w[1][1] + out[1]]);
            let n = ((b[0] - a[0]).hypot(b[1] - a[1]) / 12.0).ceil().max(1.0) as usize;
            for k in 0..n {
                let (t0, t1) = (k as f64 / n as f64, (k + 1) as f64 / n as f64);
                let at = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                edges.push(FrontEdge { a: at(t0), b: at(t1), storeys: 3.0, shops: k % 2 == 0, night: false });
            }
        }
    }
    let src = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap().with_frontage(edges);
    let mut net = Network::new(src.timing.clone());
    net.add(src.build(&tiles));
    let mixed = net.footways.iter().filter(|f| f.alive && f.length > 30.0).filter(|f| f.activity.shop_fronts != 0 && f.activity.shop_fronts != u64::MAX).count();
    let long = net.footways.iter().filter(|f| f.alive && f.length > 30.0).count();
    assert!(mixed * 10 > long * 7, "{mixed} of {long} long footways hold both uses");
    let run = |windows: bool| {
        let mut cfg = RegionConfig::game_default(1);
        cfg.hour = 13.0;
        cfg.crowd = Some(CrowdDensity::standard(1.0));
        cfg.windows = windows;
        let mut r = Region::new(&net, 0, cfg, Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 });
        let (mut at_shop, mut elsewhere) = (0usize, 0usize);
        for s in 1..=(240 * 60) {
            r.step(&net, s as f64 / 60.0, 1.0 / 60.0);
            if s % 30 != 0 {
                continue;
            }
            for w in &r.crowd.walkers {
                if w.activity != consts::Activity::Browse || w.leg.is_some() || w.ground_speed > 0.0 {
                    continue;
                }
                let f = &net.footways[w.footway as usize];
                if f.activity.shop_front_at(w.s, f.length) { at_shop += 1 } else { elsewhere += 1 }
            }
        }
        (at_shop, elsewhere)
    };
    let (off_shop, off_else) = run(false);
    let (on_shop, on_else) = run(true);
    println!("browsing samples: without {off_shop} at a shop, {off_else} elsewhere; with {on_shop} at a shop, {on_else} elsewhere");
    assert!(off_else > 0, "without the option some look into a house's front");
    assert!(on_shop > 0 && on_else == 0, "with it every browser stands at a shop's window");
}

/// (`--people-stagger`, `RegionConfig::stagger`) A walking group's line is
/// turned from square by its own angle: a pair keeps its 0.75 m apart, but
/// one walks up to `GROUP_STAGGER_RAD` out of level, each pair its own way
/// (both ways among the pairs, none past the limit); without the option every
/// pair walks level. Measured on pairs walking with their leader, 0.75 m
/// apart within 5 cm.
#[test]
fn walking_pairs_walk_a_shoulder_apart() {
    let (net, _) = soma(true, false);
    let run = |stagger: bool| {
        let mut cfg = RegionConfig::game_default(1);
        cfg.hour = 13.0;
        cfg.crowd = Some(CrowdDensity::standard(1.0));
        cfg.groups = true;
        cfg.stagger = stagger;
        let mut r = Region::new(&net, 0, cfg, Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 });
        let mut offs = vec![];
        for s in 1..=(120 * 60) {
            r.step(&net, s as f64 / 60.0, 1.0 / 60.0);
            if s % 60 != 0 {
                continue;
            }
            let at: std::collections::HashMap<u32, usize> = r.crowd.walkers.iter().enumerate().map(|(i, w)| (w.key, i)).collect();
            for (i, w) in r.crowd.walkers.iter().enumerate() {
                let Some(p) = w.party.filter(|p| p.slot == 1 && p.size == 2 && p.at[0].is_finite()) else { continue };
                let Some(&li) = at.get(&p.leader) else { continue };
                let lead = &r.crowd.walkers[li];
                if lead.ground_speed <= 0.0 || lead.leg.is_some() {
                    continue;
                }
                // the member's place against the leader's, ahead along the frame's heading
                let (fs, fc) = p.frame.sin_cos();
                let (dx, dz) = (r.crowd.x[i] - r.crowd.x[li], r.crowd.z[i] - r.crowd.z[li]);
                let d = dx.hypot(dz);
                if (d - consts::GROUP_ABREAST_M).abs() < 0.05 {
                    offs.push(dx * fs + dz * fc);
                }
            }
        }
        offs
    };
    let level = run(false);
    let turned = run(true);
    let most = consts::GROUP_ABREAST_M * consts::GROUP_STAGGER_RAD.sin();
    println!("{} level samples, {} turned; turned out of level {:.2} to {:.2} m", level.len(), turned.len(), turned.iter().cloned().fold(f64::MAX, f64::min), turned.iter().cloned().fold(f64::MIN, f64::max));
    assert!(level.len() > 50 && turned.len() > 50);
    // (a pair re-forming after a stop, or turning a corner, steps through
    // other places for a moment: the shares below are of every sample)
    let share = |v: &[f64], f: &dyn Fn(f64) -> bool| v.iter().filter(|o| f(**o)).count() as f64 / v.len() as f64;
    assert!(share(&level, &|o| o.abs() < 0.02) > 0.9, "level without the option");
    assert!(share(&turned, &|o| o.abs() <= most + 0.02) > 0.9, "within the turn's limit");
    assert!(share(&turned, &|o| o > 0.1) > 0.15 && share(&turned, &|o| o < -0.1) > 0.15, "each pair its own way");
}

/// (`--people-evening`, `CrowdDensity::evening`) A street of shops holds its
/// walkers into the evening as San Francisco Planning's 2008 counts of 9th
/// and Irving found (20:00-23:00 at 0.8-1.0 of the day's mean): with the
/// option a shop-fronted walk at 21:00 and 22:00 holds at least 0.75 of its
/// noon walkers, the day (9:00-17:00) is unchanged, and the small hours stay
/// small; without it the walk follows the offices' day (a third of noon at
/// 22:00). Fronts with no shops are the same either way.
#[test]
fn a_shopping_street_keeps_its_evening() {
    let none = FootActivity::default();
    let shops = FootActivity { shops: 0.8, storeys: 3.0, ..none };
    let homes = FootActivity { storeys: 3.0, ..none };
    let w = consts::sidewalk_class_weight("tertiary");
    let noon = footway_density_with(w, shops, 12.0, true);
    for h in [21.0, 22.0] {
        let on = footway_density_with(w, shops, h, true);
        let off = footway_density_with(w, shops, h, false);
        assert!(on >= 0.65 * noon, "{h} h: {on} of {noon}");
        assert!(off < 0.6 * noon, "{h} h without: {off} of {noon}");
        assert_eq!(footway_density_with(w, homes, h, true), footway_density_with(w, homes, h, false));
    }
    for h in 9..=17 {
        assert_eq!(shop_footfall(h as f64), 1.0);
        assert!((footway_density_with(w, shops, h as f64, true) - footway_density(w, shops, h as f64)).abs() <= footway_density(w, shops, h as f64) * (1.0 - hour_footfall(h as f64)) + 1e-12);
    }
    for h in [2.0, 3.0, 4.0] {
        assert!(shop_footfall(h) <= hour_footfall(h) + 1e-12);
    }
    assert_eq!(footway_density_with(w, shops, 15.5, false), footway_density(w, shops, 15.5));
}

#[test]
fn a_walker_passes_a_player_standing_on_the_footway() {
    use eo_sim::pedestrians::Walker;
    use eo_sim::vehicles::TrafficObstacle;
    let (net,_) = soma(false,false);
    let path = net.alive_footways().find(|&id| net.footways[id as usize].length > 80.0).unwrap();
    let way = &net.footways[path as usize];
    let (x,z,_,_,_) = eo_sim::geom::at_arc(&way.pts,&way.cum,43.0);
    let mut cfg = RegionConfig::js_pool(7,0);
    cfg.vehicle_pool = 0;
    cfg.crowd = Some(CrowdDensity::standard(1.0));
    let focus = Focus {x,z,yaw:0.0};
    let mut r = Region::new(&net,0,cfg,focus);
    r.viewers = Some(vec![focus]);
    r.on_foot_player = Some(TrafficObstacle {pos:[x,z],level:0,length:0.70,width:0.70,yaw:0.0});
    let mut w = Walker::new(1,path,40.0,1,1.5,0.0,1,false,0.0);
    w.activity_timer = 120.0;
    r.crowd.push(w);
    r.crowd.refresh_positions(&net);
    for frame in 1..=360 {
        r.step(&net,frame as f64/60.0,1.0/60.0);
        let distance = (r.crowd.x[0]-x).hypot(r.crowd.z[0]-z);
        assert!(distance >= 0.60,"frame {frame}: distance {distance}");
    }
    assert!(r.crowd.walkers[0].s > 46.0);
}

#[test]
fn transit_platform_riders_wait_facing_track_and_stay_inside_curb() {
    use eo_sim::consts::{PLATFORM_LATERAL_LIMIT_M, WalkwayRole};
    let tiles = native::tiles_around(SOMA[0], SOMA[1], 180.0);
    // A 24 m north-south transit boarding island with a drawn carriageway running right across it.
    let island = vec![[SOMA[0], SOMA[1] - 12.0], [SOMA[0], SOMA[1] + 12.0]];
    let section = native::DrawnSection { a: [SOMA[0] - 2.0, SOMA[1] - 40.0], b: [SOMA[0] - 2.0, SOMA[1] + 40.0], half: 6.0, walks: [3.0, 3.0] };
    // Normal for a->b along +Z is (dz, -dx) = (+1, 0) = +X; view_side = +1 faces +X (yaw = +pi/2).
    let src = native::load(&eo_data::DataPaths::discover().unwrap())
        .unwrap()
        .with_sections(vec![section])
        .with_paths(vec![PathWay {
            id: "test-island".into(),
            highway: "pedestrian".into(),
            points: island,
            role: WalkwayRole::TransitPlatform,
            view_side: 1,
            shop_share: 0.0,
            place_weight: 1.0,
            deck_height_m: 0.0,
        }]);
    let mut net = Network::new(src.timing.clone());
    net.add(src.build(&tiles));
    let pf_id = net
        .alive_footways()
        .find(|&id| net.footways[id as usize].activity.role == WalkwayRole::TransitPlatform)
        .expect("TransitPlatform must survive off_carriageway clipping");
    assert!((net.footways[pf_id as usize].length - 24.0).abs() < 0.2);

    // Run 600 steps (10 s) at noon with groups & stagger ON.
    let mut cfg = RegionConfig::js_pool(11, 0);
    cfg.vehicle_pool = 0;
    cfg.hour = 13.0;
    cfg.crowd = Some(CrowdDensity { evening: true, ..CrowdDensity::standard(1.0) });
    cfg.groups = true;
    cfg.windows = true;
    cfg.stagger = true;
    let mut r = Region::new(&net, 0, cfg, Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 });
    for s in 1..=600 {
        r.step(&net, s as f64 / 60.0, 1.0 / 60.0);
    }
    let riders: Vec<(usize, &eo_sim::pedestrians::Walker)> = r
        .crowd
        .walkers
        .iter()
        .enumerate()
        .filter(|(_, w)| w.footway == pf_id)
        .collect();
    assert!(riders.len() >= 5, "expected lively boarding island crowd (>=5 riders on 24 m island), got {}", riders.len());
    let mut waiting = 0usize;
    let mut facing_track = 0usize;
    for &(i, w) in &riders {
        let lat_err = (r.crowd.x[i] - SOMA[0]).abs();
        assert!(
            lat_err <= PLATFORM_LATERAL_LIMIT_M + 0.55,
            "rider {} lateral offset {lat_err:.3} m risked stepping off 2.7 m boarding island curb",
            w.key
        );
        if w.ground_speed <= 0.01 {
            waiting += 1;
            // Facing +X means sin(yaw) > 0.7 (within ~45 deg of track normal).
            if w.yaw.sin() > 0.70 {
                facing_track += 1;
            }
        }
    }
    assert!(waiting >= 2, "expected waiting riders on boarding island, got {waiting}/{}", riders.len());
    assert!(facing_track >= 1, "expected waiting riders facing the boarding track (+X), got {facing_track}/{waiting}");
}

#[test]
fn scenic_waterfront_strollers_pause_facing_view_and_civic_marketplace_boosts_footfall() {
    use eo_sim::consts::{FootActivity, WalkwayRole, footway_density_with};
    let std_act = FootActivity { shops: 0.0, night: 0.0, storeys: 0.0, place: 1.0, shop_fronts: 0, role: WalkwayRole::Standard, view_side: 0, deck_height_m: 0.0 };
    let wf_act = FootActivity { role: WalkwayRole::ScenicWaterfront, view_side: 1, ..std_act };
    let mk_act = FootActivity { shops: 0.9, shop_fronts: u64::MAX, role: WalkwayRole::CivicMarketplace, view_side: 1, ..std_act };
    let pf_act = FootActivity { role: WalkwayRole::TransitPlatform, view_side: 1, ..std_act };
    // Daytime & dusk/evening footfall hierarchy and diurnal drop at 03:00.
    assert!(footway_density_with(1.15, pf_act, 14.0, true) > footway_density_with(1.15, std_act, 14.0, true) * 2.5);
    assert!(footway_density_with(1.15, mk_act, 14.0, true) > footway_density_with(1.15, std_act, 14.0, true) * 2.0);
    assert!(footway_density_with(1.15, mk_act, 21.0, true) > footway_density_with(1.15, std_act, 21.0, true) * 2.0);
    assert!(footway_density_with(1.15, wf_act, 14.0, true) > footway_density_with(1.15, std_act, 14.0, true));
    assert!(footway_density_with(1.15, mk_act, 3.0, true) < footway_density_with(1.15, mk_act, 14.0, true) * 0.15);

    // ScenicWaterfront walkers pause facing the Bay (+X when path runs +Z and view_side = +1).
    let tiles = native::tiles_around(SOMA[0], SOMA[1], 180.0);
    let pier = vec![[SOMA[0], SOMA[1] - 70.0], [SOMA[0], SOMA[1] + 70.0]];
    let src = native::load(&eo_data::DataPaths::discover().unwrap())
        .unwrap()
        .with_paths(vec![PathWay {
            id: "test-pier".into(),
            highway: "pedestrian".into(),
            points: pier,
            role: WalkwayRole::ScenicWaterfront,
            view_side: 1,
            shop_share: 0.0,
            place_weight: 1.0,
            deck_height_m: 0.0,
        }]);
    let mut net = Network::new(src.timing.clone());
    net.add(src.build(&tiles));
    let pier_id = net
        .alive_footways()
        .find(|&id| net.footways[id as usize].activity.role == WalkwayRole::ScenicWaterfront)
        .expect("ScenicWaterfront footway");
    let mut cfg = RegionConfig::js_pool(17, 0);
    cfg.vehicle_pool = 0;
    cfg.hour = 13.0;
    cfg.crowd = Some(CrowdDensity { evening: true, ..CrowdDensity::standard(1.0) });
    cfg.groups = true;
    cfg.windows = true;
    let mut r = Region::new(&net, 0, cfg, Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 });
    for s in 1..=600 {
        r.step(&net, s as f64 / 60.0, 1.0 / 60.0);
    }
    let on_pier: Vec<&eo_sim::pedestrians::Walker> = r.crowd.walkers.iter().filter(|w| w.footway == pier_id).collect();
    let gazers = on_pier.iter().filter(|w| w.ground_speed <= 0.01 && w.yaw.sin() > 0.70).count();
    let strollers = on_pier.iter().filter(|w| w.ground_speed > 0.3).count();
    assert!(on_pier.len() >= 10, "expected >=10 walkers on 140 m waterfront pier, got {}", on_pier.len());
    assert!(gazers >= 2, "expected tourists paused facing the Bay (+X), got {gazers}/{}", on_pier.len());
    assert!(strollers >= 3, "expected strollers walking along the pier, got {strollers}/{}", on_pier.len());
    // ScenicWaterfront spreads walkers laterally beyond a narrow 0.2 m single-rail centerline.
    let min_lat = on_pier.iter().map(|w| w.lateral).fold(f64::INFINITY, f64::min);
    let max_lat = on_pier.iter().map(|w| w.lateral).fold(f64::NEG_INFINITY, f64::max);
    assert!(max_lat - min_lat >= 0.85, "expected wide lateral scatter on waterfront pier, got span {:.2} m ({min_lat:.2}..{max_lat:.2})", max_lat - min_lat);
}

#[test]
fn market_counter_shoppers_browse_facing_stalls_and_parties_do_not_clone_phone_calls() {
    use eo_sim::consts::{Activity, FootActivity, MARKET_COUNTER_LATERAL_LIMIT_M, WalkwayRole, footway_density_with};
    let std_act = FootActivity { shops: 0.0, night: 0.0, storeys: 0.0, place: 1.0, shop_fronts: 0, role: WalkwayRole::Standard, view_side: 0, deck_height_m: 0.0 };
    let ctr_act = FootActivity { shops: 1.0, shop_fronts: u64::MAX, role: WalkwayRole::MarketCounter, view_side: -1, ..std_act };
    assert!(footway_density_with(1.15, ctr_act, 13.0, true) > footway_density_with(1.15, std_act, 13.0, true) * 2.0);

    let tiles = native::tiles_around(SOMA[0], SOMA[1], 180.0);
    let counter_aisle = vec![[SOMA[0], SOMA[1] - 60.0], [SOMA[0], SOMA[1] + 60.0]];
    let src = native::load(&eo_data::DataPaths::discover().unwrap())
        .unwrap()
        .with_paths(vec![PathWay {
            id: "test-market-counter".into(),
            highway: "pedestrian".into(),
            points: counter_aisle,
            role: WalkwayRole::MarketCounter,
            view_side: -1, // faces -X into the artisan stall counter
            shop_share: 1.0,
            place_weight: 1.0,
            deck_height_m: 0.0,
        }]);
    let mut net = Network::new(src.timing.clone());
    net.add(src.build(&tiles));
    let ctr_id = net
        .alive_footways()
        .find(|&id| net.footways[id as usize].activity.role == WalkwayRole::MarketCounter)
        .expect("MarketCounter footway");
    let mut cfg = RegionConfig::js_pool(29, 0);
    cfg.vehicle_pool = 0;
    cfg.hour = 13.0;
    cfg.crowd = Some(CrowdDensity { evening: true, ..CrowdDensity::standard(1.0) });
    cfg.groups = true;
    cfg.windows = true;
    cfg.stagger = true;
    let mut r = Region::new(&net, 0, cfg, Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 });
    for s in 1..=600 {
        r.step(&net, s as f64 / 60.0, 1.0 / 60.0);
    }
    let shoppers: Vec<&eo_sim::pedestrians::Walker> = r.crowd.walkers.iter().filter(|w| w.footway == ctr_id).collect();
    let browsing = shoppers.iter().filter(|w| w.ground_speed <= 0.01 && w.yaw.sin() < -0.70).count();
    assert!(shoppers.len() >= 10, "expected >=10 shoppers on 120 m MarketCounter aisle, got {}", shoppers.len());
    assert!(browsing >= 3, "expected shoppers paused/queuing facing the stall counter (-X), got {browsing}/{}", shoppers.len());
    for w in &shoppers {
        assert!(w.lateral.abs() <= MARKET_COUNTER_LATERAL_LIMIT_M + 1e-6, "counter shopper lateral {:.2} exceeded limit", w.lateral);
        if w.party.is_some_and(|p| p.slot > 0) {
            assert_ne!(w.activity, Activity::Phone, "companion in party must not clone leader's phone call");
        }
    }
}

#[test]
fn mezzanine_gallery_visitors_stay_isolated_elevated_and_face_view_balustrades() {
    use eo_sim::consts::{Activity, FootActivity, MEZZANINE_LATERAL_LIMIT_M, WalkwayRole, footway_density_with};
    use eo_sim::output::level_of_flags;

    let mezz_act = FootActivity { place: 1.0, role: WalkwayRole::MezzanineGallery, view_side: 1, deck_height_m: 5.20, ..Default::default() };
    let mezz_low = FootActivity { place: 0.25, ..mezz_act };
    assert!(footway_density_with(1.0, mezz_act, 13.5, true) > footway_density_with(1.0, mezz_low, 13.5, true) * 3.0);
    assert!(footway_density_with(1.0, mezz_act, 13.5, true) > footway_density_with(1.0, mezz_act, 21.0, true));

    // Stack a 1F marketplace concourse and a 2F mezzanine gallery at the EXACT same (x, z)
    // endpoints to prove 100% topological isolation (ZERO 1F<->2F crossover) and elevated output.
    let tiles = native::tiles_around(SOMA[0], SOMA[1], 180.0);
    let span = vec![[SOMA[0], SOMA[1] - 50.0], [SOMA[0], SOMA[1] + 50.0]];
    let src = native::load(&eo_data::DataPaths::discover().unwrap())
        .unwrap()
        .with_paths(vec![
            PathWay {
                id: "test-1f-concourse".into(),
                highway: "pedestrian".into(),
                points: span.clone(),
                role: WalkwayRole::CivicMarketplace,
                view_side: -1,
                shop_share: 0.9,
                place_weight: 1.0,
                deck_height_m: 0.0,
            },
            PathWay {
                id: "test-2f-mezzanine".into(),
                highway: "pedestrian".into(),
                points: span,
                role: WalkwayRole::MezzanineGallery,
                view_side: 1, // faces +X toward balustrade / medallion view
                shop_share: 0.0,
                place_weight: 1.0,
                deck_height_m: 5.20,
            },
        ]);
    let mut net = Network::new(src.timing.clone());
    net.add(src.build(&tiles));
    let f1_id = net
        .alive_footways()
        .find(|&id| net.footways[id as usize].activity.role == WalkwayRole::CivicMarketplace)
        .expect("1F concourse footway");
    let f2_id = net
        .alive_footways()
        .find(|&id| net.footways[id as usize].activity.role == WalkwayRole::MezzanineGallery)
        .expect("2F mezzanine footway");
    assert_ne!(f1_id, f2_id);
    assert_eq!(net.footways[f1_id as usize].activity.deck_height_m, 0.0);
    assert!((net.footways[f2_id as usize].activity.deck_height_m - 5.20).abs() < 1e-4);

    // Endpoints of 1F and 2F must NEVER share foot_nodes!
    for end in 0..2 {
        let n1 = net.footways[f1_id as usize].ends[end].node;
        let n2 = net.footways[f2_id as usize].ends[end].node;
        assert_ne!(n1, n2, "1F and 2F stacked footways must use disjoint foot_nodes");
        let node2 = &net.foot_nodes[n2 as usize];
        assert!(
            node2.ends.iter().all(|&(fid, _)| net.footways[fid as usize].activity.deck_height_m > 1.5),
            "2F foot node {} must never link to a ground/1F footway",
            node2.key
        );
    }

    let mut cfg = RegionConfig::js_pool(31, 0);
    cfg.vehicle_pool = 0;
    cfg.hour = 13.5;
    cfg.crowd = Some(CrowdDensity { evening: true, ..CrowdDensity::standard(1.0) });
    cfg.groups = true;
    cfg.windows = true;
    cfg.stagger = true;
    let mut r = Region::new(&net, 0, cfg, Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 });
    for s in 1..=600 {
        r.step(&net, s as f64 / 60.0, 1.0 / 60.0);
    }

    let visitors_2f: Vec<&eo_sim::pedestrians::Walker> = r.crowd.walkers.iter().filter(|w| w.footway == f2_id).collect();
    assert!(visitors_2f.len() >= 3, "expected 2F mezzanine visitors on 100 m gallery, got {}", visitors_2f.len());
    let admiring = visitors_2f.iter().filter(|w| w.ground_speed <= 0.01 && w.yaw.sin() > 0.70).count();
    assert!(admiring >= 1, "expected 2F visitors pausing facing view_side (+X), got {admiring}/{}", visitors_2f.len());
    for w in &visitors_2f {
        assert!(w.lateral.abs() <= MEZZANINE_LATERAL_LIMIT_M + 1e-6, "2F visitor lateral {:.2} exceeded mezzanine rail limit", w.lateral);
        if w.party.is_some_and(|p| p.slot > 0) {
            assert_ne!(w.activity, Activity::Phone, "2F mezzanine companion must not clone leader phone call");
        }
    }

    // Verify AgentInstance output flags & elevated pos[1] = 5.20 ONLY on 2F visitors (0.0 on 1F).
    let elevated_out: Vec<_> = r.out.walkers.iter().filter(|a| level_of_flags(a.flags) > 0).collect();
    let ground_out: Vec<_> = r.out.walkers.iter().filter(|a| level_of_flags(a.flags) == 0).collect();
    assert_eq!(elevated_out.len(), visitors_2f.len(), "every 2F visitor must emit level_flags(1)");
    assert!(!ground_out.is_empty(), "1F/ground walkers must still emit level 0");
    for a in &elevated_out {
        assert!((a.pos[1] - 5.20).abs() < 1e-3, "2F visitor must emit deck_height_m = 5.20, got {}", a.pos[1]);
    }
    for a in &ground_out {
        assert_eq!(a.pos[1], 0.0, "ground/1F walker must keep pos[1] == 0.0");
    }
}

/// (`--people-loose`, `RegionConfig::loose`) The crowd ten seconds after it
/// appears: walkers spread across the walk instead of one line, partners at
/// uneven distances, more people stopped, and no two bodies in one place.
#[test]
fn a_loose_crowd_is_not_in_rows() {
    let spread = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
    };
    let run = |loose: bool| {
        let (net, _) = soma(true, false);
        let mut cfg = RegionConfig::game_default(1);
        cfg.hour = 13.0;
        cfg.crowd = Some(CrowdDensity::standard(1.0));
        (cfg.groups, cfg.stagger, cfg.loose) = (true, true, loose);
        let mut r = Region::new(&net, 0, cfg, Focus { x: SOMA[0], z: SOMA[1], yaw: 0.0 });
        for s in 1..=600 {
            r.step(&net, s as f64 / 60.0, 1.0 / 60.0);
        }
        let w = &r.crowd.walkers;
        let lanes: Vec<f64> = w.iter().map(|w| w.lateral).collect();
        let at: std::collections::HashMap<u32, usize> = w.iter().enumerate().map(|(i, w)| (w.key, i)).collect();
        let mut gaps = vec![];
        for (i, a) in w.iter().enumerate() {
            let Some(p) = a.party.filter(|p| p.slot == 1) else { continue };
            let Some(&li) = at.get(&p.leader) else { continue };
            if a.ground_speed > 0.0 {
                gaps.push((r.crowd.x[i] - r.crowd.x[li]).hypot(r.crowd.z[i] - r.crowd.z[li]));
            }
        }
        let stopped = w.iter().filter(|w| w.ground_speed == 0.0).count() as f64 / w.len() as f64;
        let speeds: Vec<f64> = w.iter().filter(|w| w.ground_speed > 0.0).map(|w| w.ground_speed).collect();
        let closest = gaps.iter().copied().fold(f64::INFINITY, f64::min);
        (spread(&lanes), spread(&gaps), closest, stopped, spread(&speeds), w.len(), gaps.len())
    };
    let (off, on) = (run(false), run(true));
    println!("loose off: lane spread {:.2} m, partner gap spread {:.3} m (closest {:.2}), stopped {:.0} %, speed spread {:.2} m/s, {} walkers, {} pairs", off.0, off.1, off.2, off.3 * 100.0, off.4, off.5, off.6);
    println!("loose on:  lane spread {:.2} m, partner gap spread {:.3} m (closest {:.2}), stopped {:.0} %, speed spread {:.2} m/s, {} walkers, {} pairs", on.0, on.1, on.2, on.3 * 100.0, on.4, on.5, on.6);
    assert!(on.0 > 1.3 * off.0, "lanes across the walk");
    assert!(on.1 > off.1 + 0.05, "uneven partner gaps");
    assert!(on.2 > 0.4, "no two partners in one place: {:.2} m", on.2);
    assert!(on.3 > off.3 + 0.08 && on.3 < 0.6, "some stopped, most walking");
}

/// (`--busy-streets`) The crooked block of Lombard Street is found on the real
/// network and holds a queue; a straight street does not; shop streets thicken
/// in shop hours only.
#[test]
fn busy_streets_know_the_crooked_block_and_the_shop_streets() {
    use eo_sim::region::is_crooked;
    let at = [60.0, -2676.0];
    let source = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let mut net = Network::new(source.timing.clone());
    net.add(source.build(&native::tiles_around(at[0], at[1], 250.0)));
    let near: Vec<_> = net.lanes.iter().filter(|l| l.alive && l.pts.iter().any(|p| (p[0] - at[0]).hypot(p[1] - at[1]) < 80.0)).collect();
    let crooked = near.iter().filter(|l| is_crooked(&l.highway, &l.pts)).count();
    println!("{} lanes by the crooked block, {crooked} crooked", near.len());
    // the walks beside it draw sightseers.
    let region = Region::new(&net, 0, RegionConfig::game_default(1), Focus { x: at[0], z: at[1], yaw: 0.0 });
    let plain = CrowdDensity::standard(1.0);
    let (off, on) = (region.crowd_census(&net, plain, 13.0).people, region.crowd_census(&net, CrowdDensity { busy: true, ..plain }, 13.0).people);
    println!("people about the crooked block at 13:00: {off:.0} without, {on:.0} with --busy-streets");
    assert!(on > off + 20.0, "{off:.0} -> {on:.0}");
    // the listed sights sit on real walks and draw people to them.
    let source = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    for sight in eo_sim::region::listed_sights() {
        let mut net = Network::new(source.timing.clone());
        net.add(source.build(&native::tiles_around(sight.at[0], sight.at[1], 250.0)));
        let region = Region::new(&net, 0, RegionConfig::game_default(1), Focus { x: sight.at[0], z: sight.at[1], yaw: 0.0 });
        let (off, on) = (region.crowd_census(&net, plain, 13.0).people, region.crowd_census(&net, CrowdDensity { busy: true, ..plain }, 13.0).people);
        println!("sight at {:.0},{:.0}: {off:.0} people without, {on:.0} with", sight.at[0], sight.at[1]);
        assert!(on > off + 4.0, "a sight no walk runs by: {off:.0} -> {on:.0}");
    }
    // the crooked block holds its queue.
    let cars = |scenic: bool| {
        let mut cfg = RegionConfig::game_default(1);
        cfg.vehicle_pool = consts::DENSE_VEHICLE_POOL;
        cfg.traffic = Some(eo_sim::region::TrafficDensity { scenic, ..eo_sim::region::TrafficDensity::standard(12.0) });
        let mut r = Region::new(&net, 0, cfg, Focus { x: at[0], z: at[1], yaw: 0.0 });
        r.step(&net, 1.0 / 60.0, 1.0 / 60.0);
        r.fleet.cars.iter().filter(|c| is_crooked(&net.lanes[c.lane as usize].highway, &net.lanes[c.lane as usize].pts)).count()
    };
    let (off, on) = (cars(false), cars(true));
    println!("cars on the crooked block: {off} without, {on} with --busy-streets");
    assert!(on >= off + 3, "{off} -> {on}");
    assert!(crooked >= 1 && crooked < near.len());
    let straight = [[0.0, 0.0], [30.0, 0.0], [60.0, 0.0], [90.0, 0.0]];
    assert!(!is_crooked("residential", &straight));
    let shops = FootActivity { shops: 0.9, ..FootActivity::default() };
    let homes = FootActivity { shops: 0.1, ..FootActivity::default() };
    assert!(consts::busy_gain(shops, 18.0) > 2.0 && consts::busy_gain(shops, 4.0) < 1.3);
    assert_eq!(consts::busy_gain(homes, 18.0), 1.0);
}
#[test]
fn tmp_rain_count() {
    use eo_sim::region::is_crooked;
    let _ = is_crooked;
    let source = native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
    let mut net = Network::new(source.timing.clone());
    for (name, eye, look, hour) in [("dragon", [1216.25, -1385.55], [1209.04, -1444.285], 19.25), ("mission", [-200.961, 1792.626], [-204.089, 1772.875], 19.2), ("northbeach", [1096.0, -2178.0], [1091.857, -2197.489], 19.2)] {
        let tiles = native::tiles_around(eye[0], eye[1], 260.0);
        let mut net = Network::new(source.timing.clone());
        net.add(source.build(&tiles));
        let mut cfg = RegionConfig::game_default(1);
        cfg.hour = hour;
        for busy in [false, true] {
            cfg.crowd = Some(CrowdDensity { evening: true, busy, ..CrowdDensity::standard(1.0) });
            (cfg.groups, cfg.stagger) = (true, true);
            let r0 = Region::new(&net, 0, cfg.clone(), Focus { x: eye[0], z: eye[1], yaw: 0.0 });
            let census = r0.crowd_census(&net, cfg.crowd.unwrap(), hour);
            let mut r = Region::new(&net, 0, cfg.clone(), Focus { x: eye[0], z: eye[1], yaw: 0.0 });
            for s in 1..=600 { r.step(&net, s as f64 / 60.0, 1.0 / 60.0); }
            let dir = [look[0] - eye[0], look[1] - eye[1]];
            let l = (dir[0] as f64).hypot(dir[1]);
            let seen = |d: f64| (0..r.crowd.walkers.len()).filter(|&i| {
                let v = [r.crowd.x[i] - eye[0], r.crowd.z[i] - eye[1]];
                let along = (v[0] * dir[0] + v[1] * dir[1]) / l;
                along > 5.0 && along < d && ((v[0] * dir[1] - v[1] * dir[0]) / l).abs() < along * 0.6
            }).count();
            println!("COUNT {name} busy={busy} census {:.0} footway_m {:.0} shops {:.2} walkers {} in view <40m {} <80m {}", census.people, census.length_m, census.shops, r.crowd.walkers.len(), seen(40.0), seen(80.0));
        }
    }
    let _ = &mut net;
}
