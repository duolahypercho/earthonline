//! The station's walkable blockout (subway_deck.rs): levels at their derived
//! depths, ramps that join them, street openings, and a walkable path from the
//! street to both platforms.

use eo_landmarks::subway::{self, Station};
use eo_landmarks::subway_deck::{self, Ramp, StationBuild, walk_height};
use eo_landmarks::subway_well;
use std::collections::BTreeSet;

const STREET_Y: f64 = 3.0;

fn build() -> (&'static Station, StationBuild) {
    let s = subway::station("Embarcadero").unwrap();
    let b = subway_deck::build(s, subway::dimensions().unwrap(), &|_, _| STREET_Y).unwrap();
    (s, b)
}

/// A point `d` m out past a ramp's end, along its run (the floor a body steps onto).
fn past(r: &Ramp, top: bool, d: f64) -> [f64; 2] {
    let n = r.line.len();
    let (a, b) = if top { (r.line[1], r.line[0]) } else { (r.line[n - 2], r.line[n - 1]) };
    let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
    let l = dx.hypot(dz).max(1e-9);
    [b[0] + dx / l * d, b[2] + dz / l * d]
}

#[test]
fn levels_stand_at_their_depths_on_the_scaled_plan() {
    let (_, b) = build();
    let k = eo_data::groundscale::scale();
    let d = subway::dimensions().unwrap();
    let depths = subway::station("Embarcadero").unwrap().level_depths(d.get("escalatorSlopeDeg").unwrap()).unwrap();
    for (l, depth) in depths {
        assert!((b.level_y[&l] - (b.datum_y - depth * k)).abs() < 1e-9, "level {l}");
    }
    assert!(b.level_y[&-1] > b.level_y[&-2] && b.level_y[&-2] > b.level_y[&-3]);
    // track beds a platform's height (to the top of rail) and a rail's height under the platform, by railway
    let rail = d.get("railTopAboveBed").unwrap();
    assert!((b.level_y[&-3] - b.trackbed_y[&-3] - d.get("bartPlatformAboveRail").unwrap() - rail).abs() < 1e-9);
    assert!((b.level_y[&-2] - b.trackbed_y[&-2] - d.get("muniPlatformAboveRail").unwrap() - rail).abs() < 1e-9);
    // the rails' heads at the platform's height under the platform
    for (l, r) in &b.rails {
        let above = if *l == -3 { d.get("bartPlatformAboveRail").unwrap() } else { d.get("muniPlatformAboveRail").unwrap() };
        assert!((b.level_y[l] - r[0][1] - above).abs() < 1e-9, "level {l}: top of rail {:.3}", r[0][1]);
    }
}

#[test]
fn every_ramp_runs_at_thirty_degrees_between_its_levels() {
    let (_, b) = build();
    assert!(b.ramps.len() >= 20, "{} ramps", b.ramps.len());
    for r in &b.ramps {
        let (top, bot) = (r.line[0], r.line[r.line.len() - 1]);
        let run: f64 = r.line.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][2] - w[0][2])).sum();
        let deg = ((top[1] - bot[1]) / run).atan().to_degrees();
        let want_top = if r.upper == 0 { STREET_Y } else { b.level_y[&r.upper] };
        assert!((top[1] - want_top).abs() < 1e-9 && (bot[1] - b.level_y[&r.lower]).abs() < 1e-9, "ramp {} ends", r.osm);
        // a flat street: the derived depths make each mapped run's slope near 30 degrees
        assert!((20.0..=40.0).contains(&deg), "ramp {} ({}) runs at {deg:.1} degrees", r.osm, r.kind);
    }
}

#[test]
fn the_street_entrances_open_over_their_stairs() {
    let (s, b) = build();
    let street_ramps = b.ramps.iter().filter(|r| r.upper == 0).count();
    assert_eq!(b.openings.len(), street_ramps);
    let lettered: BTreeSet<&str> = s.entrances.iter().map(|e| e.reference.as_str()).filter(|r| !r.is_empty()).collect();
    let opened: BTreeSet<&str> = b.openings.iter().map(|o| o.entrance.as_str()).collect();
    assert_eq!(lettered, opened, "every lettered entrance has an opening");
    for (o, w) in b.openings.iter().zip(&b.wells) {
        // a stadium: its cross-sections' ends in pairs (eo-street), the open end first, as wide as the well and its walls
        let n = o.ring.len();
        assert!(n >= 6 && n % 2 == 0, "{} corners", n);
        let open_end = (o.ring[0][0] - o.ring[n - 1][0]).hypot(o.ring[0][1] - o.ring[n - 1][1]);
        assert!((open_end - 2.0 * (w.half + subway_well::WALL_M)).abs() < 1e-6, "{} m across", open_end);
        assert!((o.top_y - STREET_Y).abs() < 1e-9 && (o.floor_y - b.level_y[&-1]).abs() < 1e-9);
    }
}

#[test]
fn a_walker_reaches_both_platforms_from_the_street() {
    let (_, b) = build();
    // floor pieces reachable from the street through the ramps (either way: stairs and escalators are walkable both ways here)
    let mut reach: BTreeSet<(i32, u32)> = BTreeSet::new();
    for r in b.ramps.iter().filter(|r| r.upper == 0) {
        let p = past(r, false, 0.6);
        if let Some(c) = b.component(r.lower, p[0], p[1]) {
            reach.insert((r.lower, c));
        }
    }
    assert!(!reach.is_empty(), "no street stair lands on the concourse");
    loop {
        let before = reach.len();
        for r in b.ramps.iter().filter(|r| r.upper < 0) {
            let (t, d) = (past(r, true, 0.6), past(r, false, 0.6));
            let (ct, cd) = (b.component(r.upper, t[0], t[1]), b.component(r.lower, d[0], d[1]));
            if let (Some(ct), Some(cd)) = (ct, cd) {
                if reach.contains(&(r.upper, ct)) {
                    reach.insert((r.lower, cd));
                }
                if reach.contains(&(r.lower, cd)) {
                    reach.insert((r.upper, ct));
                }
            }
        }
        if reach.len() == before {
            break;
        }
    }
    for level in [-2, -3] {
        let biggest = b.components(level).into_iter().max_by_key(|c| c.1).unwrap();
        assert!(reach.contains(&(level, biggest.0)), "level {level}'s platform ({} cells) is not reachable; reached {reach:?}", biggest.1);
    }
}

#[test]
fn the_walk_surface_carries_each_level() {
    let (s, b) = build();
    let k = eo_data::groundscale::scale();
    for level in [-2, -3] {
        let p = s.platforms_on(level).next().unwrap().points();
        let c = p.iter().fold([0.0, 0.0], |a, q| [a[0] + q[0], a[1] + q[1]]);
        let (x, z) = (c[0] / p.len() as f64 * k, c[1] / p.len() as f64 * k);
        let y = walk_height(&b.deck.walk, x, z, b.level_y[&level] + 0.01).unwrap();
        assert!((y - b.level_y[&level]).abs() < 1e-6, "platform {level} walks at {y:.2}");
    }
    assert!(!b.deck.barrier.is_empty() && !b.deck.structures.is_empty() && !b.deck.lights.is_empty());
    // each island keeps its track beds: boarding edges down both long sides (a platform's length each)
    let layout = b.layout();
    let platform = subway::dimensions().unwrap().get("platformLengthBart").unwrap();
    for lv in layout["levels"].as_array().unwrap().iter().filter(|lv| lv["level"].as_i64().unwrap() < -1) {
        let run: f64 = lv["track_edges"].as_array().unwrap().iter().map(|e| (e[2].as_f64().unwrap() - e[0].as_f64().unwrap()).hypot(e[3].as_f64().unwrap() - e[1].as_f64().unwrap())).sum();
        assert!(run >= 2.0 * platform, "level {}: {run:.0} m of boarding edge", lv["level"]);
        assert!(!lv["trackbed"].as_array().unwrap().is_empty());
    }
}

/// Whether the segment p..q crosses a triangle (Möller-Trumbore on the segment).
fn crosses(p: [f64; 3], q: [f64; 3], t: &[[f64; 3]; 3]) -> bool {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (d, e1, e2) = (sub(q, p), sub(t[1], t[0]), sub(t[2], t[0]));
    let h = cross(d, e2);
    let a = dot(e1, h);
    if a.abs() < 1e-12 {
        return false;
    }
    let s = sub(p, t[0]);
    let u = dot(s, h) / a;
    let qv = cross(s, e1);
    let v = dot(d, qv) / a;
    let w = dot(e2, qv) / a;
    (0.0..=1.0).contains(&u) && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&w)
}

fn blocked(b: &StationBuild, p: [f64; 3], q: [f64; 3]) -> bool {
    b.deck.barrier.iter().any(|t| crosses(p, q, t))
}

#[test]
fn the_concourse_opens_over_the_muni_platform_and_guards_the_void() {
    let (_, b) = build();
    let stairs: Vec<&Ramp> = b.ramps.iter().filter(|r| r.kind == "steps" && r.upper == -1 && r.lower == -2).collect();
    assert!(!stairs.is_empty());
    let y = b.level_y[&-1];
    for r in stairs {
        let (a, z) = (r.line[0], r.line[r.line.len() - 1]);
        let (dx, dz) = (z[0] - a[0], z[2] - a[2]);
        let l = dx.hypot(dz);
        let (mx, mz, nx, nz) = ((a[0] + z[0]) * 0.5, (a[2] + z[2]) * 0.5, -dz / l, dx / l);
        for side in [1.0, -1.0] {
            // beside the stair, over the platform: no concourse floor (the mapped void, not only the stair's well)
            let p = [mx + nx * side * 3.0, mz + nz * side * 3.0];
            assert!(b.component(-1, p[0], p[1]).is_none(), "ramp {}: concourse floor over the Muni platform at {p:?}", r.osm);
            assert!(b.component(-2, p[0], p[1]).is_some(), "ramp {}: {p:?} is not over the Muni platform", r.osm);
            // out across the void to its edge: a body walking off the edge meets the guard
            let s = (12..120).map(|k| k as f64 * 0.25).find(|s| b.component(-1, mx + nx * side * s, mz + nz * side * s).is_some()).expect("the void has an edge");
            let at = |d: f64| [mx + nx * side * (s + d), y + 0.5, mz + nz * side * (s + d)];
            assert!(blocked(&b, at(0.6), at(-1.0)), "ramp {}: the void's edge {s:.2} m out is not guarded", r.osm);
        }
    }
}

#[test]
fn ramp_mouths_are_open_where_floors_meet_them() {
    let (_, b) = build();
    let slope = 30f64.to_radians().tan();
    for r in b.ramps.iter().filter(|r| r.upper < 0) {
        let n = r.line.len();
        let along = |p: [f64; 3], q: [f64; 3], d: f64| {
            let l = (q[0] - p[0]).hypot(q[2] - p[2]);
            [p[0] + (q[0] - p[0]) / l * d, p[2] + (q[2] - p[2]) / l * d]
        };
        // the top: from the floor 0.4 m short of the top end, 1.2 m down the run
        let t = past(r, true, 0.4);
        let d = along(r.line[0], r.line[1], 1.2);
        let top = r.line[0][1];
        assert!(!blocked(&b, [t[0], top + 0.5, t[1]], [d[0], top - 1.2 * slope + 0.5, d[1]]), "ramp {} ({}): its top is guarded shut", r.osm, r.kind);
        // the bottom: from 1.2 m up the run onto the floor past the end
        let t = past(r, false, 0.4);
        let d = along(r.line[n - 1], r.line[n - 2], 1.2);
        let bot = r.line[n - 1][1];
        assert!(!blocked(&b, [d[0], bot + 1.2 * slope + 0.5, d[1]], [t[0], bot + 0.5, t[1]]), "ramp {} ({}): its bottom is guarded shut", r.osm, r.kind);
    }
}

#[test]
fn the_concourse_rooms_are_walled_off() {
    let (s, b) = build();
    let k = eo_data::groundscale::scale();
    let y = b.level_y[&-1];
    let rooms: Vec<_> = s.level(-1).unwrap().floors.iter().filter(|f| f.kind == "room" && f.closed).collect();
    assert!(!rooms.is_empty());
    let mut walled = 0;
    for r in rooms {
        let p = r.points();
        let c = p.iter().fold([0.0, 0.0], |a, q| [a[0] + q[0] * k, a[1] + q[1] * k]);
        let c = [c[0] / p.len() as f64, c[1] / p.len() as f64];
        assert!(b.component(-1, c[0], c[1]).is_none(), "room {} is walkable floor", r.osm);
        // from the room's middle out each way to the concourse floor: walking back in meets its wall
        for (dx, dz) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            if let Some(s) = (1..80).map(|i| i as f64 * 0.25).find(|s| b.component(-1, c[0] + dx * s, c[1] + dz * s).is_some()) {
                let at = |d: f64| [c[0] + dx * (s + d), y + 1.0, c[1] + dz * (s + d)];
                assert!(blocked(&b, at(0.6), at(-0.8)), "room {}: open to the concourse {s:.2} m out along ({dx}, {dz})", r.osm);
                walled += 1;
            }
        }
    }
    assert!(walled > 0);
}

#[test]
fn the_lift_core_is_a_shaft_from_the_lowest_platform_with_a_car_to_every_level() {
    let (_, b) = build();
    assert_eq!(b.lift_cores.len(), 1, "one lift lobby juts into the void");
    let (ring, y0, y1) = &b.lift_cores[0];
    assert!((y0 - b.level_y[&-3]).abs() < 1e-9 && *y1 > b.level_y[&-1], "the shaft runs {y0:.2}..{y1:.2}");
    let c = ring.iter().fold([0.0, 0.0], |a, q| [a[0] + q[0] / 4.0, a[1] + q[1] / 4.0]);
    for l in [-1, -2, -3] {
        assert!(b.component(l, c[0], c[1]).is_none(), "a floor in the shaft on level {l}");
    }
    // walking into it from the platforms round it is blocked, on each side and level (the car carries a body in)
    for l in [-2, -3] {
        for k in 0..4 {
            let (a, d) = (ring[k], ring[(k + 1) % 4]);
            let m = [(a[0] + d[0]) / 2.0, (a[1] + d[1]) / 2.0];
            let (dx, dz) = (m[0] - c[0], m[1] - c[1]);
            let len = dx.hypot(dz);
            let out = [m[0] + dx / len * 0.8, b.level_y[&l] + 1.0, m[1] + dz / len * 0.8];
            let inn = [m[0] - dx / len * 0.8, b.level_y[&l] + 1.0, m[1] - dz / len * 0.8];
            assert!(blocked(&b, out, inn), "side {k} of the core is open on level {l}");
        }
    }
    // one car to every level: three lifts sharing its stops, each stop on its level's floor in front of the doors
    let lifts = &b.deck.lifts;
    assert_eq!(lifts.len(), 3, "{:?}", lifts.iter().map(|l| &l.id).collect::<Vec<_>>());
    for l in lifts {
        assert!(l.landing_doors && l.speed > 0.0 && l.accel > 0.0);
        for s in [&l.bottom, &l.top] {
            let lv = *b.level_y.iter().find(|(_, y)| (**y - s.feet[1]).abs() < 1e-9).expect("a stop off every level").0;
            assert!(b.component(lv, s.feet[0], s.feet[2]).is_some(), "{}: its stop on level {lv} stands on no floor", l.id);
        }
    }
    let stops: Vec<[f64; 3]> = lifts.iter().flat_map(|l| [l.bottom.feet, l.top.feet]).collect();
    let distinct = stops.iter().filter(|p| stops.iter().filter(|q| (p[0] - q[0]).hypot(p[2] - q[2]) < 1e-6 && (p[1] - q[1]).abs() < 1e-6).count() == 2).count();
    assert_eq!(distinct, 6, "the three lifts share three stops, two each");
}

#[test]
fn the_track_levels_end_at_their_track_walls() {
    let (_, b) = build();
    let d = subway::dimensions().unwrap();
    let wall = d.get("trackCentreToWall").unwrap();
    for level in [-3, -2] {
        let rails: Vec<_> = b.rails.iter().filter(|(l, _)| *l == level).map(|(_, r)| *r).collect();
        assert!(!rails.is_empty());
        let gauge = if level == -3 { d.get("bartGauge").unwrap() } else { d.get("muniGauge").unwrap() };
        let ty = b.trackbed_y[&level];
        // the platform's middle, then each rail's outward normal; the outermost rail on each side
        let c = rails.iter().fold([0.0, 0.0], |a, r| [a[0] + (r[0][0] + r[1][0]) / 2.0 / rails.len() as f64, a[1] + (r[0][2] + r[1][2]) / 2.0 / rails.len() as f64]);
        let mut checked = 0;
        for r in &rails {
            let (dx, dz) = (r[1][0] - r[0][0], r[1][2] - r[0][2]);
            let l = dx.hypot(dz);
            if l < 2.0 {
                continue;
            }
            // the rail's point abreast of the platform's middle (a segment's own middle may lie past the box)
            let t = (((c[0] - r[0][0]) * dx + (c[1] - r[0][2]) * dz) / (l * l)).clamp(0.0, 1.0);
            let m = [r[0][0] + dx * t, r[0][2] + dz * t];
            if t <= 0.0 || t >= 1.0 {
                continue;
            }
            let mut n = [-dz / l, dx / l];
            if (m[0] - c[0]) * n[0] + (m[1] - c[1]) * n[1] < 0.0 {
                n = [-n[0], -n[1]];
            }
            // only an outer rail: nothing of this level's rails further out
            let off = |p: [f64; 2]| (p[0] - m[0]) * n[0] + (p[1] - m[1]) * n[1];
            let abreast = |q: &[[f64; 3]; 2]| {
                let (qx, qz) = (q[1][0] - q[0][0], q[1][2] - q[0][2]);
                let ql = (qx * qx + qz * qz).max(1e-9);
                let s = (((c[0] - q[0][0]) * qx + (c[1] - q[0][2]) * qz) / ql).clamp(0.0, 1.0);
                [q[0][0] + qx * s, q[0][2] + qz * s]
            };
            if rails.iter().any(|q| off(abreast(q)) > 0.5) {
                continue;
            }
            let to_wall = wall - (gauge + 0.07) / 2.0; // the outer rail to the wall
            let at = |s: f64| (m[0] + n[0] * s, m[1] + n[1] * s);
            let (inx, inz) = at(to_wall - 0.6);
            let (outx, outz) = at(to_wall + 0.6);
            assert!(walk_height(&b.deck.walk, inx, inz, ty + 0.01).is_some_and(|h| (h - ty).abs() < 1e-6), "level {level}: no track bed inside its wall");
            assert!(walk_height(&b.deck.walk, outx, outz, ty + 0.01).is_none_or(|h| h < ty - 1.0), "level {level}: track bed past its wall");
            checked += 1;
        }
        assert!(checked >= 2, "level {level}: {checked} outer rails checked");
    }
}

#[test]
fn each_track_stands_half_a_car_and_the_gap_off_its_platform_edge() {
    let (_, b) = build();
    let d = subway::dimensions().unwrap();
    for (level, car) in [(-3, d.get("bartCarWidth").unwrap()), (-2, d.get("muniCarWidth").unwrap())] {
        let want = car * 0.5 + d.get("platformGap").unwrap();
        let y = b.level_y[&level];
        let rails: Vec<[[f64; 3]; 2]> = b.rails.iter().filter(|(l, _)| *l == level).map(|(_, r)| *r).collect();
        let c = rails.iter().fold([0.0, 0.0], |a, r| [a[0] + (r[0][0] + r[1][0]) / 2.0 / rails.len() as f64, a[1] + (r[0][2] + r[1][2]) / 2.0 / rails.len() as f64]);
        let mut checked = 0;
        // the layout lists each track's two rails in turn
        for pair in rails.chunks(2) {
            let (r0, r1) = (pair[0], pair[1]);
            let (dx, dz) = (r0[1][0] - r0[0][0], r0[1][2] - r0[0][2]);
            let l = dx.hypot(dz);
            let t = (((c[0] - r0[0][0]) * dx + (c[1] - r0[0][2]) * dz) / (l * l)).clamp(0.0, 1.0);
            if l < 2.0 || t <= 0.0 || t >= 1.0 {
                continue;
            }
            // the track's centre abreast of the platform's middle, then toward the platform until it starts
            let m = [(r0[0][0] + r1[0][0]) / 2.0 + dx * t, (r0[0][2] + r1[0][2]) / 2.0 + dz * t];
            let mut n = [-dz / l, dx / l];
            if (c[0] - m[0]) * n[0] + (c[1] - m[1]) * n[1] < 0.0 {
                n = [-n[0], -n[1]];
            }
            let edge = (1..200).map(|k| k as f64 * 0.02).find(|s| walk_height(&b.deck.walk, m[0] + n[0] * s, m[1] + n[1] * s, y + 0.01).is_some_and(|h| (h - y).abs() < 1e-6));
            let edge = edge.expect("a platform beside the track");
            assert!((edge - want).abs() <= 0.03, "level {level}: the platform edge is {edge:.2} m from its track's centre, want {want:.2}");
            checked += 1;
        }
        assert!(checked >= 2, "level {level}: {checked} tracks checked");
    }
}
