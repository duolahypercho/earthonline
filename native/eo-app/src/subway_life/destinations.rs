//! Convert measured station circulation and fixtures into citizen destinations.
//! Neither the clock nor the old route phase determines a person's position.
use super::*;
use eo_sim::{
    activities::{Pose, Site},
    navigation::WalkMap,
    network::Network,
};

fn activity(p: SubwayPose) -> Pose {
    match p {
        SubwayPose::Idle => Pose::Idle,
        SubwayPose::Wait => Pose::Wait,
        SubwayPose::Talk => Pose::Talk,
        SubwayPose::Call => Pose::Call,
        SubwayPose::PhoneBrowse => Pose::Browse,
        SubwayPose::SitBench => Pose::Sit,
        SubwayPose::SitBenchPhone => Pose::SitPhone,
        SubwayPose::SitDown => Pose::SitDown,
        SubwayPose::StandUp => Pose::StandUp,
        SubwayPose::LeanWall => Pose::Lean,
        SubwayPose::FaregateTap => Pose::Tap,
        SubwayPose::TvmUse => Pose::Ticket,
    }
}

fn ends(segment: &Segment) -> (DVec3, DVec3) {
    match *segment {
        Segment::Walk { a, b, .. } | Segment::RideEscalator { a, b, .. } => (a, b),
        Segment::Dwell { pos, .. } => (pos, pos),
        Segment::Transition { pos, front, pose: SubwayPose::SitDown, .. } => (pos + front, pos),
        Segment::Transition { pos, front, .. } => (pos, pos + front),
    }
}

fn clear(map: &WalkMap, a: [f64; 2], b: [f64; 2]) -> bool {
    if !map.clear(a, b) {
        return false;
    }
    let count = ((a[0] - b[0]).hypot(a[1] - b[1]) / 0.35).ceil().max(1.) as usize;
    (1..=count).all(|i| {
        let p = [0, 1].map(|j| a[j] + (b[j] - a[j]) * i as f64 / count as f64);
        !map.blocked.as_ref().is_some_and(|f| f(p)) && map.pavement.as_ref().is_none_or(|f| f(p))
    })
}

// A platform access may project onto the section of a footway removed
// for the stairwell. Walk out along the actual entrance bearing before
// searching for a clear connection. The apron itself is a meeting place.
fn street(site: &mut Site, mouth: usize, p: DVec3, inward: DVec3, net: &Network, map: &WalkMap) {
    let height = |q: [f64; 2]| map.elevation.as_ref().map_or(p.y, |h| h(q));
    use glam::DVec2;
    let dir = DVec2::new(-inward.x, -inward.z).normalize_or_zero();
    if dir.length_squared() < 0.5 {
        return;
    }
    let across = dir.perp();
    let start = DVec2::new(p.x, p.z);
    let mut landing = vec![(mouth, start, p.y)];
    for k in 1..=10 {
        let (last, prev, py) = *landing.last().unwrap();
        let at = start + dir * k as f64;
        let h = height(at.to_array());
        if !h.is_finite() || (py - h).abs() > 0.38 || !clear(map, prev.to_array(), at.to_array()) {
            break;
        }
        let node = site.point([at.x, h, at.y]);
        site.path(last, node, 1.27);
        landing.push((node, at, h));
    }
    let yaw = dir.x.atan2(dir.y);
    if landing.len() >= 4 {
        let (node, at, h) = landing[3];
        // Step aside from the centre of the stair approach to meet a friend.
        for side in [1., -1.] {
            let mut pair = vec![];
            for delta in [-0.78, 0.78] {
                let q = at + across * side * 1.05 + dir * delta;
                let y = height(q.to_array());
                if !clear(map, at.to_array(), q.to_array()) || (y - h).abs() > 0.25 {
                    break;
                }
                pair.push([q.x, y, q.y]);
            }
            if pair.len() == 2 {
                for (i, q) in pair.into_iter().enumerate() {
                    let wait = site.point(q);
                    site.path(node, wait, 1.16);
                    let (pose, facing) = if i == 0 {
                        (Pose::Talk, yaw)
                    } else {
                        (Pose::Listen, yaw + std::f64::consts::PI)
                    };
                    site.action(wait, pose, facing, 5.5, [0., 24.]);
                    site.start(wait);
                }
                break;
            }
        }
    }
    if landing.len() > 5 {
        let (end, _, _) = *landing.last().unwrap();
        site.action(end, Pose::Browse, yaw, 4.6, [0., 24.]);
        site.start(end);
    }
    let Some((hit, apron)) = landing
        .iter()
        .filter_map(|&(node, at, py)| {
            let hit = eo_sim::routing::nearest_footway(net, at.to_array(), 9.)?;
            let h = height(hit.pos);
            if net.footways[hit.footway as usize].activity.deck_height_m > 0.05
                || !h.is_finite()
                || (h - py).abs() > 0.65
                || !clear(map, at.to_array(), hit.pos)
            {
                return None;
            }
            Some((hit, node))
        })
        .min_by(|a, b| a.0.dist.total_cmp(&b.0.dist))
    else {
        return;
    };
    let f = &net.footways[hit.footway as usize];
    let y = height(hit.pos);
    let root = site.point([hit.pos[0], y, hit.pos[1]]);
    site.path(apron, root, 1.33);
    for direction in [-1., 1.] {
        let mut prev = hit.pos;
        let mut from = root;
        let mut end = None;
        let mut previous_y = y;
        let mut started = 0;
        let mut previous_arc = hit.arc;
        for k in 1..=24 {
            let arc = hit.arc + direction * k as f64;
            if arc < f.ends[0].kerb_trim || arc > f.length - f.ends[1].kerb_trim {
                break;
            }
            let (x, z, dx, dz, _) = eo_sim::geom::at_arc(&f.pts, &f.cum, arc);
            let q = [x, z];
            let h = height(q);
            if (h - previous_y).abs() > 0.38 || !clear(map, prev, q) {
                break;
            }
            let node = site.point([x, h, z]);
            site.path(from, node, 1.28);
            if let Some(v) = f.visits.iter().find(|v| {
                (v.arc - previous_arc) * direction > 0. && (v.arc - arc) * direction <= 0.
            }) {
                let facing = (v.stop.at[0] - x).atan2(v.stop.at[1] - z);
                let pose = match v.stop.action {
                    eo_sim::navigation::Action::Transit => Pose::Wait,
                    eo_sim::navigation::Action::Park => Pose::Photo,
                    _ => Pose::Browse,
                };
                site.action(node, pose, facing, 5.2, v.stop.hours);
            }
            if (k == 5 || k == 14 || k == 22)
                && site
                    .starting_points()
                    .all(|p| (p[0] - x).hypot(p[2] - z) > 1.4 || (p[1] - h).abs() > 1.)
            {
                site.start(node);
                started += 1;
            }
            previous_arc = arc;
            end = Some((node, (direction * dx).atan2(direction * dz)));
            from = node;
            prev = q;
            previous_y = h;
        }
        if let Some((node, yaw)) = end {
            if started == 0 && (prev[0] - p.x).hypot(prev[1] - p.z) > 2.5 {
                site.start(node);
            }
            site.action(node, Pose::Wait, yaw, 2.7, [0., 24.]);
        }
    }
}

pub(crate) fn register(net: &Network, focus: [f64; 2]) -> Result<()> {
    let Some(map) = net.walk_map.as_deref() else {
        return Ok(());
    };
    if !eo_landmarks::features::subway()
        || !active_near([focus[0], focus[1], 0.])
        || map.activities.has("station")
    {
        return Ok(());
    }
    let dims = eo_landmarks::subway::dimensions()?;
    let station = eo_landmarks::subway::station(crate::station::STATION)?;
    let built = eo_landmarks::subway_deck::build_on_terrain(station, dims, &|x, z| {
        map.terrain.as_ref().map_or(0., |h| h([x, z]))
    })?;
    map.activities
        .publish("station", vec![station_site(&built, dims, net, map)]);
    Ok(())
}

fn station_site(
    built: &StationBuild,
    dims: &eo_landmarks::subway::Dimensions,
    net: &Network,
    map: &WalkMap,
) -> Site {
    let roster = build_roster_from_station(built, dims);
    let levels = parse_levels_from_layout(&built.layout());
    let wells = build_well_routes(
        built,
        &levels,
        dims.get("escalatorSpeed").unwrap_or(0.50),
        &mut 0,
        true,
    );
    let mut site = Site::new(crate::station::STATION);
    site.radius = 290.;
    let mut junctions = Vec::new();
    let mut bystanders = Vec::new();
    let mut approaches = vec![];
    let conc_y = roster.concourse.level_y;
    let mut all = roster
        .routes
        .into_iter()
        .filter(|r| {
            !matches!(
                r.role,
                CommuterRole::StreetStair | CommuterRole::StreetEscalator
            )
        })
        .collect::<Vec<_>>();
    all.extend(wells);
    for route in &all {
        if route.segments.is_empty() {
            continue;
        }
        // Where the paid-side circulation cannot reach a second gate, the
        // trip returns through the same single lane. Keep that lane exclusive
        // to its traveller. Join the stairs to through lanes with distinct exits.
        let mut gates = route.segments.iter().filter_map(|seg| {
            let Segment::Transition {
                pos,
                pose: SubwayPose::FaregateTap,
                ..
            } = seg
            else {
                return None;
            };
            let distance = |g: &GateLayout| (g.center[0] - pos.x).hypot(g.center[1] - pos.z);
            roster
                .concourse
                .fare_lines
                .iter()
                .flat_map(|fl| &fl.gates)
                .min_by(|a, b| distance(a).total_cmp(&distance(b)))
                .map(|g| g.id.as_str())
        });
        let through_gate = route.role == CommuterRole::ConcourseFaregate
            && matches!((gates.next(),gates.next()),(Some(a),Some(b)) if a!=b);
        let first = ends(&route.segments[0]).0;
        let first_node = site.point(first.to_array());
        if route.role == CommuterRole::PhoneBrowse && route.level == -1 {
            bystanders.push((first_node, first));
        }
        let mut last = first_node;
        let mut prev = first;
        let mut start = first_node;
        let mut dwell = false;
        let mut remaining = route.phase_offset_s;
        let is_stair = route.role == CommuterRole::StreetStair;
        let is_well = is_stair || route.role == CommuterRole::StreetEscalator;
        if is_stair {
            approaches.push((first_node, first, ends(&route.segments[0]).1 - first));
        }
        for seg in &route.segments {
            let (a, b) = ends(seg);
            if prev.distance(a) > 0.001 || dwell {
                let next = site.point(a.to_array());
                if prev.distance(a) < 0.8 {
                    site.walk(last, next, 1.15);
                }
                last = next;
            }
            if remaining >= 0. {
                start = last;
                remaining -= seg.duration();
            }
            // The landing is shared concourse floor. Only the flight is
            // single file. The flat approach still needs its passing space.
            if is_well && (a.y - conc_y).abs() > 0.1 {
                site.entrance(last);
            }
            dwell = false;
            match *seg {
                Segment::Dwell {
                    yaw,
                    duration_s,
                    pose,
                    ..
                }
                | Segment::Transition {
                    yaw,
                    duration_s,
                    pose,
                    ..
                } => {
                    site.action(last, activity(pose), yaw as f64, duration_s, [0., 24.]);
                    dwell = true;
                }
                _ => {
                    if (a.y - conc_y).abs() < 0.1
                        && !route.is_agent
                        && (is_well
                            || through_gate
                            || route.role == CommuterRole::InteriorStair
                            || route.role == CommuterRole::InteriorEscalator)
                    {
                        junctions.push((last, a, route.role));
                    }
                    let next = site.point(b.to_array());
                    match *seg {
                        Segment::Walk { speed, .. } => site.walk(last, next, speed),
                        Segment::RideEscalator {
                            speed, yaw, pose, ..
                        } => site.conveyor(last, next, speed, yaw as f64, activity(pose)),
                        _ => unreachable!(),
                    }
                    last = next;
                }
            }
            prev = b;
        }
        if prev.distance(first) < 0.8 && last != first_node {
            site.walk(last, first_node, 1.15);
        }
        site.start(start);
    }
    // Join a landing to a walkable concourse approach. Keep the paid and
    // unpaid sides separate. Gate crossing links above carry the tap action.
    for &(i, a, role) in &junctions {
        if role == CommuterRole::ConcourseFaregate {
            continue;
        }
        let mut candidates: Vec<_> = junctions
            .iter()
            .filter(|&&(_, b, r)| r == CommuterRole::ConcourseFaregate && a.distance(b) < 36.)
            .collect();
        candidates.sort_by(|x, y| a.distance_squared(x.1).total_cmp(&a.distance_squared(y.1)));
        let clear_floor = |a: DVec3, b: DVec3| {
            let start = [a.x, a.z];
            let end = [b.x, b.z];
            concourse_segment_clear(built, &levels, &roster.concourse, start, end, true)
                && roster
                    .concourse
                    .fare_lines
                    .iter()
                    .flat_map(|fl| &fl.gates)
                    .all(|g| seg_dist_2d(g.center, start, end) > 1.25)
        };
        // A single centreline would put people coming from a gate on a
        // collision course with everyone heading to it. Fan out at *both*
        // ends, measuring clearance for the whole approach in each direction.
        for &(j, b, _) in candidates.into_iter().take(8) {
            let span = a.distance(b);
            if span < 2. || !clear_floor(a, b) {
                continue;
            }
            let right = DVec3::new(b.z - a.z, 0., a.x - b.x).normalize_or_zero();
            let lead = (1.1 / span).min(0.3);
            let lane = |from: DVec3, to: DVec3, width: f64| {
                let x = from.lerp(to, lead) + right * width;
                let y = from.lerp(to, 1. - lead) + right * width;
                (clear_floor(from, x) && clear_floor(x, y) && clear_floor(y, to)).then_some((x, y))
            };
            if let Some((out, back)) = [0.62, 0.45, 0.32]
                .into_iter()
                .find_map(|w| lane(a, b, w).zip(lane(b, a, -w)))
            {
                for (start, (x, y), end) in [(i, out, j), (j, back, i)] {
                    let u = site.point(x.to_array());
                    let v = site.point(y.to_array());
                    site.walk(start, u, 1.32);
                    site.walk(u, v, 1.32);
                    site.walk(v, end, 1.32);
                }
                break;
            }
        }
    }
    for (node, p, inward) in approaches {
        street(&mut site, node, p, inward, net, map);
    }
    // The kiosk queue and the links from the stairs were not known when
    // the lobby waiting spots were chosen. Keep the through route clear.
    for (node, p) in bystanders {
        let start = [p.x, p.z];
        let candidates = std::iter::once(p.to_array())
            .chain((1..=8).flat_map(|ring| {
                (0..16).map(move |i| {
                    let angle = f64::from(i) * std::f64::consts::TAU / 16.;
                    let d = f64::from(ring) * 0.5;
                    [p.x + angle.cos() * d, p.y, p.z + angle.sin() * d]
                })
            }))
            .filter(|q| {
                let to = [q[0], q[2]];
                concourse_segment_clear(built, &levels, &roster.concourse, start, to, true)
                    && roster.concourse.fare_lines.iter().all(|fl| {
                        fl.gates
                            .iter()
                            .all(|g| seg_dist_2d(g.center, start, to) > 1.8)
                            && fl
                                .tvms
                                .iter()
                                .all(|t| (t.center[0] - to[0]).hypot(t.center[1] - to[1]) > 1.35)
                    })
            });
        site.place_bystander(node, candidates);
    }
    site.passing_space(|a, b| {
        let (from, to) = ([a[0], a[2]], [b[0], b[2]]);
        if (a[1] - conc_y).abs() < 0.1 {
            return concourse_segment_clear(built, &levels, &roster.concourse, from, to, true)
                && roster
                    .concourse
                    .fare_lines
                    .iter()
                    .flat_map(|fl| &fl.gates)
                    .all(|g| seg_dist_2d(g.center, from, to) > 1.25);
        }
        a[1] > conc_y
            && clear(map, from, to)
            && [a, b].iter().all(|p| {
                map.elevation
                    .as_ref()
                    .is_none_or(|f| (f([p[0], p[2]]) - p[1]).abs() < 0.08)
            })
    });
    site
}

#[test]
fn daily_walk_embarcadero_trips_cross_levels_without_jumps() {
    use eo_sim::{life::LifeSim, vehicles::Fleet};
    let paths = eo_data::DataPaths::discover().unwrap();
    let source = eo_sim::native::load(&paths).unwrap();
    let mut net = source.new_network();
    let mut map = WalkMap::default();
    let dims = eo_landmarks::subway::dimensions().unwrap();
    let station = eo_landmarks::subway::station(crate::station::STATION).unwrap();
    let built = eo_landmarks::subway_deck::build(station, dims, &|_, _| 2.5).unwrap();
    let (eye, _) = built.deck.deck_camera;
    let focus = [eye[0], eye[2]];
    for ring in eo_landmarks::subway_deck::all_opening_rings().unwrap() {
        map.add_barrier(&ring, 0.95);
    }
    map.elevation = Some(std::sync::Arc::new(|_| 2.5));
    net.walk_map = Some(std::sync::Arc::new(map));
    net.add(source.build(&source.resident_tiles(focus[0], focus[1], 400.)));
    let map = net.walk_map.as_ref().unwrap();
    let site = station_site(&built, dims, &net, map);
    let surface: Vec<_> = site
        .starting_points()
        .filter(|p| (p[1] - 2.5).abs() < 0.2 && map.clear([p[0], p[2]], [p[0], p[2]]))
        .collect();
    eprintln!(
        "Embarcadero {:?}, {} starts, surface {:?}",
        focus,
        site.population(),
        surface
    );
    assert!(site.valid());
    assert!(
        surface.len() >= 12,
        "commuters on the street outside station entrances"
    );
    let count = site.population();
    map.activities.publish("station", vec![site]);
    let mut life = LifeSim::standalone_for_network(19, &net, true, false, true, false);
    let fleet = Fleet::default();
    let mut previous = Vec::<DVec3>::new();
    let mut exterior = Vec::new();
    let mut went_down = false;
    let mut tap = false;
    for frame in 0..1200 {
        life.step(&net, &fleet, focus, 13., frame as f64 * 0.05, 0.05, &[]);
        assert_eq!(life.citizens.len(), count);
        for (i, c) in life.citizens.iter().enumerate() {
            let p = DVec3::new(c.pos[0], c.y, c.pos[1]);
            assert!(p.is_finite());
            if frame == 0 {
                previous.push(p);
                exterior.push((p.y - 2.5).abs() < 0.2 && map.clear(c.pos, c.pos));
            }
            assert!(
                previous[i].distance(p) < 0.15,
                "jump from {:?} to {:?}",
                previous[i],
                p
            );
            previous[i] = p;
            went_down |= exterior[i] && p.y < 0.;
            if let eo_sim::life::CitizenLeg::Visit(v) = &c.leg {
                tap |= v.performance.pose == Pose::Tap;
            }
        }
    }
    assert!(
        went_down && tap,
        "surface to concourse {went_down}, gate tap {tap}"
    );
    assert!(life.stats.friendly_encounters > 0);
}

/// The station as it stands, its people on their walks, and its gates.
#[cfg(test)]
fn station_net() -> (Network, [f64; 2], f64, Vec<GateLayout>) {
    use std::sync::Arc;
    let paths = eo_data::DataPaths::discover().unwrap();
    let source = eo_sim::native::load(&paths).unwrap();
    let dims = eo_landmarks::subway::dimensions().unwrap();
    let station = eo_landmarks::subway::station(crate::station::STATION).unwrap();
    let built = eo_landmarks::subway_deck::build(station, dims, &|_, _| 2.5).unwrap();
    let (eye, _) = built.deck.deck_camera;
    let focus = [eye[0], eye[2]];
    let mut map = WalkMap::default();
    for ring in eo_landmarks::subway_deck::all_opening_rings().unwrap() {
        map.add_barrier(&ring, 0.95);
    }
    map.elevation = Some(Arc::new(|_| 2.5));
    let mut net = source.new_network();
    net.walk_map = Some(Arc::new(map));
    net.add(source.build(&source.resident_tiles(focus[0], focus[1], 400.)));
    let map = net.walk_map.as_ref().unwrap();
    let site = station_site(&built, dims, &net, map);
    map.activities.publish("station", vec![site]);
    let hall = build_roster_from_station(&built, dims).concourse;
    (net, focus, hall.level_y, hall.fare_lines.into_iter().flat_map(|f| f.gates).collect())
}

/// Whoever comes the other way through a gate backs out of the lane and stands beside it for a
/// player who walks in: a lane has no room to pass, and both stood there for ever.
#[test]
fn daily_walk_nobody_holds_a_player_in_a_fare_gate() {
    use eo_sim::{life::LifeSim, vehicles::Fleet};
    let (net, focus, y, gates) = station_net();
    let fleet = Fleet::default();
    let dt = 1. / 30.;
    let mut worst = (0f64, String::new());
    let mut met = 0;
    for (g, gate) in gates.iter().enumerate() {
        for (inward, start_s) in [(1., 2.), (1., 21.), (-1., 9.), (-1., 33.)] {
            let mut life = LifeSim::standalone_for_network(19, &net, true, false, true, false);
            let dir = gate.paid_dir.map(|d| d * inward);
            let mut feet = [0, 1].map(|j| gate.center[j] - dir[j] * 3.2);
            let (mut held, mut longest) = (0f64, 0f64);
            for tick in 0..(60. / dt) as usize {
                let t = tick as f64 * dt;
                let there = t >= start_s;
                life.player_pos = there.then_some([feet[0], y, feet[1]]);
                life.step(&net, &fleet, focus, 13., t, dt, &[]);
                if !there {
                    continue;
                }
                let next = [0, 1].map(|j| feet[j] + dir[j] * 1.1 * dt);
                let blocked = life.citizens.iter().any(|c| {
                    let d = |p: [f64; 2]| (p[0] - c.pos[0]).hypot(p[1] - c.pos[1]);
                    c.materialized && (c.y - y).abs() < 0.9 && d(next) < 0.6 && d(next) < d(feet)
                });
                if blocked {
                    held += dt;
                    longest = longest.max(held);
                } else {
                    held = 0.;
                    feet = next;
                }
                if (feet[0] - gate.center[0]) * dir[0] + (feet[1] - gate.center[1]) * dir[1] > 3.2 {
                    break;
                }
            }
            met += usize::from(longest > 0.);
            if longest > worst.0 {
                worst = (longest, format!("gate {g} ({}) {inward:+} from {start_s} s, at {feet:?}", gate.id));
            }
        }
    }
    eprintln!("{met} meetings in the lanes, the longest {:.1} s: {}", worst.0, worst.1);
    assert!(met > 3, "nobody met");
    assert!(worst.0 < 5., "held {:.1} s: {}", worst.0, worst.1);
}

#[test]
fn daily_walk_embarcadero_queues_keep_moving() {
    use eo_sim::{
        life::{CitizenLeg, LifeSim},
        vehicles::Fleet,
    };
    use std::sync::Arc;
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let elev = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
    let o = eo_street::StreetOptions::load().unwrap();
    let sc = eo_street::StreetCity::load().unwrap();
    let plan = eo_street::plan::build_plan(&sc, &o);
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let lift = o.open_ground_lift;
    let sw = Arc::new(eo_street::StreetWorld::from_plan(
        o,
        sc,
        plan,
        eo_street::Terrain {
            grid: elev.clone(),
            carpet_lift: lift,
        },
        eo_street::BuildingIndex::new(rings),
    ));
    let dims = eo_landmarks::subway::dimensions().unwrap();
    let station = eo_landmarks::subway::station(crate::station::STATION).unwrap();
    let built = eo_landmarks::subway_deck::build_on_terrain(station, dims, &|x, z| {
        elev.sample(x, z).unwrap_or(0.)
    })
    .unwrap();
    let (eye, _) = built.deck.deck_camera;
    let focus = [eye[0], eye[2]];
    let mut map = WalkMap::default();
    for ring in eo_landmarks::subway_deck::all_opening_rings().unwrap() {
        map.add_barrier(&ring, 0.95);
    }
    let st = sw.clone();
    map.elevation = Some(Arc::new(move |p| st.surface_at(p[0], p[1], None)));
    let st = sw.clone();
    map.pavement = Some(Arc::new(move |p| {
        !matches!(
            st.paved_layer_at(p[0], p[1]),
            Some(
                eo_street::Layer::Carriageway
                    | eo_street::Layer::CurbFace
                    | eo_street::Layer::Marking
            )
        )
    }));
    map.blocked = Some(Arc::new(move |p| sw.buildings.contains(p[0], p[1])));
    let source = eo_sim::native::load(&paths).unwrap();
    let mut net = source.new_network();
    net.walk_map = Some(Arc::new(map));
    net.add(source.build(&source.resident_tiles(focus[0], focus[1], 400.)));
    let map = net.walk_map.as_ref().unwrap();
    let site = station_site(&built, dims, &net, map);
    assert!(site.valid());
    let count = site.population();
    map.activities.publish("station", vec![site]);
    for dt in [0.05, eo_sim::consts::FIXED_STEP_S] {
        let mut life = LifeSim::standalone_for_network(19, &net, true, false, true, false);
        let fleet = Fleet::default();
        let mut longest = 0f64;
        let mut tickets = 0;
        let mut gates = 0;
        let mut last = vec![Pose::Wait; count];
        // Check net displacement too. A step in place or repeated reversals
        // must not fool a timer into reporting a moving queue.
        let mut anchor = vec![(DVec3::ZERO, 0); count];
        let mut stalled = 0;
        let mut at = DVec3::ZERO;
        let mut stuck = String::new();
        for tick in 0..(180. / dt) as usize {
            life.step(&net, &fleet, focus, 13., tick as f64 * dt, dt, &[]);
            assert_eq!(life.citizens.len(), count);
            for (i, c) in life.citizens.iter().enumerate() {
                let CitizenLeg::Visit(v) = &c.leg else {
                    panic!("lost visitor")
                };
                longest = longest.max(v.blocked_for());
                let pose = v.performance.pose;
                let feet = DVec3::new(c.pos[0], c.y, c.pos[1]);
                let (p, start) = &mut anchor[i];
                if p.distance(feet) > 0.65 || (v.blocked_for() == 0. && pose != Pose::Walk) {
                    *p = feet;
                    *start = tick;
                }
                if tick - *start > stalled {
                    stalled = tick - *start;
                    at = feet;
                    if stalled as f64 * dt >= 8. {
                        stuck = format!(
                            "visitor {i} at {feet:?}, {pose:?} with {:?}",
                            life.citizens
                                .iter()
                                .enumerate()
                                .filter_map(|(j, other)| {
                                    let pos = DVec3::new(other.pos[0], other.y, other.pos[1]);
                                    (pos.distance(feet) < 1.2).then_some((j, pos, other.speed))
                                })
                                .collect::<Vec<_>>()
                        );
                    }
                }
                if last[i] != pose {
                    if pose == Pose::Ticket {
                        tickets += 1;
                    }
                    if pose == Pose::Tap {
                        gates += 1;
                    }
                    last[i] = pose;
                }
            }
        }
        let stalled = stalled as f64 * dt;
        eprintln!(
            "{count} people, {tickets} ticket visits, {gates} taps, longest queue {longest:.2} s, longest time within 65 cm {stalled:.2} s at {at:?}"
        );
        assert!(tickets > 1 && gates > 10);
        assert!(
            stalled < 8.,
            "shuffling at {at:?} for {stalled:.2} s. {stuck}"
        );
        assert!(longest < 8., "unresolved bottleneck, {longest:.2} s");
    }
}
