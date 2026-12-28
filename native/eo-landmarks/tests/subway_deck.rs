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
    b.deck.barrier.iter().chain(&b.deck.guard).any(|t| crosses(p, q, t))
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
    // Non-doorway sides are solid across all 3 levels; `door_face` has clean `CAR_DOOR_M x CAR_DOOR_H_M`
    // (`1.10 x 2.13 m`) openings at every landing (-1, -2, -3) with solid piers and solid spandrels.
    let (door_face, _) = &b.lift_doors[0];
    let dw = eo_landmarks::access::CAR_DOOR_M;
    let dh = eo_landmarks::access::CAR_DOOR_H_M;
    for l in [-1, -2, -3] {
        let fy = b.level_y[&l];
        for k in 0..4 {
            let (a, d) = (ring[k], ring[(k + 1) % 4]);
            let elen = (d[0] - a[0]).hypot(d[1] - a[1]);
            let tang = [(d[0] - a[0]) / elen, (d[1] - a[1]) / elen];
            let m = [(a[0] + d[0]) / 2.0, (a[1] + d[1]) / 2.0];
            let (dx, dz) = (m[0] - c[0], m[1] - c[1]);
            let len = dx.hypot(dz);
            let n = [dx / len, dz / len];
            let ray = |t_off: f64, y_r: f64| {
                let p = [m[0] + tang[0] * t_off, m[1] + tang[1] * t_off];
                ([p[0] + n[0] * 0.8, y_r, p[1] + n[1] * 0.8], [p[0] - n[0] * 0.8, y_r, p[1] - n[1] * 0.8])
            };
            if k != *door_face {
                let (out, inn) = ray(0.0, fy + 1.0);
                assert!(blocked(&b, out, inn), "non-doorway side {k} of the core is open on level {l}");
            } else {
                // Open doorway across center and ±0.38 m shoulders, heights 0.50 m and 1.70 m
                for t_off in [-0.38, 0.0, 0.38] {
                    for y_off in [0.50, 1.70] {
                        let (out, inn) = ray(t_off, fy + y_off);
                        assert!(!blocked(&b, out, inn), "lift core doorway blocked on level {l} at t={t_off:+.2}, y+{y_off:.2}");
                    }
                }
                // Solid piers left & right of doorway (`|t| > CAR_DOOR_M * 0.5`)
                for t_off in [-(dw * 0.5 + 0.25), dw * 0.5 + 0.25] {
                    let (out, inn) = ray(t_off, fy + 1.0);
                    assert!(blocked(&b, out, inn), "lift core pier missing collision on level {l} at t={t_off:+.2}");
                }
                // Solid head spandrel directly above doorway (`fy + CAR_DOOR_H_M + 0.40`)
                let (out, inn) = ray(0.0, fy + dh + 0.40);
                assert!(blocked(&b, out, inn), "lift core head spandrel open on level {l}");
                // Flush walkable threshold apron right across doorway sill
                let sill_y = walk_height(&b.deck.walk, m[0] + n[0] * 0.05, m[1] + n[1] * 0.05, fy + 0.05).expect("lift core sill walk");
                assert!((sill_y - fy).abs() < 1e-4, "lift core sill height {sill_y:.4} != {fy:.4} on level {l}");
            }
        }
    }
    // Solid shaft pit floor at lowest landing (`-3`)
    let pit_y = walk_height(&b.deck.walk, c[0], c[1], b.level_y[&-3] + 0.05).expect("lift core pit floor");
    assert!((pit_y - b.level_y[&-3]).abs() < 1e-4, "lift core pit floor {pit_y:.4} != {:.4}", b.level_y[&-3]);
    // one car to every underground level: three atrium lifts sharing its stops, each stop on its level's floor in front of the doors
    let atrium_lifts: Vec<_> = b.deck.lifts.iter().filter(|l| l.id != "subway-embarcadero-street-lift").collect();
    assert_eq!(atrium_lifts.len(), 3, "{:?}", atrium_lifts.iter().map(|l| &l.id).collect::<Vec<_>>());
    for l in &atrium_lifts {
        assert!(l.landing_doors && l.speed > 0.0 && l.accel > 0.0);
        for s in [&l.bottom, &l.top] {
            let lv = *b.level_y.iter().find(|(_, y)| (**y - s.feet[1]).abs() < 1e-9).expect("a stop off every level").0;
            assert!(b.component(lv, s.feet[0], s.feet[2]).is_some(), "{}: its stop on level {lv} stands on no floor", l.id);
        }
    }
    let stops: Vec<[f64; 3]> = atrium_lifts.iter().flat_map(|l| [l.bottom.feet, l.top.feet]).collect();
    let distinct = stops.iter().filter(|p| stops.iter().filter(|q| (p[0] - q[0]).hypot(p[2] - q[2]) < 1e-6 && (p[1] - q[1]).abs() < 1e-6).count() == 2).count();
    assert_eq!(distinct, 6, "the three lifts share three stops, two each");
}

#[test]
fn the_street_elevator_connects_market_street_to_the_unpaid_concourse() {
    let (_, b) = build();
    assert_eq!(b.street_lifts.len(), 1, "Embarcadero must expose its Market Street <-> Concourse elevator shaft");
    assert_eq!(b.deck.lifts.len(), 4, "3 atrium pairs + 1 street-to-concourse lift");
    assert_eq!(b.deck.openings.len(), b.openings.len() + 1, "street elevator must cut a GroundOpening in the sidewalk");

    let shaft = &b.street_lifts[0];
    let lift = b.deck.lifts.iter().find(|l| l.id == "subway-embarcadero-street-lift").expect("street lift");
    assert!(lift.landing_doors && lift.speed > 0.0 && lift.accel > 0.0);
    assert_eq!(lift.name, "Market Street");
    assert_eq!(lift.bottom_name, "concourse");
    assert!((lift.bottom.feet[1] - b.level_y[&-1]).abs() < 1e-9);
    assert!((lift.top.feet[1] - STREET_Y).abs() < 1e-9);

    // Shaft center has no concourse floor; concourse stop sits solidly on walkable concourse floor!
    let c = shaft.ring.iter().fold([0.0, 0.0], |acc, q| [acc[0] + q[0] * 0.25, acc[1] + q[1] * 0.25]);
    assert!(b.component(-1, c[0], c[1]).is_none(), "no concourse floor inside street elevator shaft");
    assert!(
        b.component(-1, lift.bottom.feet[0], lift.bottom.feet[2]).is_some(),
        "street elevator concourse stop must sit on walkable concourse floor"
    );

    // Non-doorway sides are solid on both Concourse (-1) and Market St (0); `door_face` has clean
    // `CAR_DOOR_M x CAR_DOOR_H_M` openings with solid piers, solid inter-floor & head spandrels, and pit floor.
    let dw = eo_landmarks::access::CAR_DOOR_M;
    let dh = eo_landmarks::access::CAR_DOOR_H_M;
    for &fy in &[b.level_y[&-1], STREET_Y] {
        for k in 0..4 {
            let (a, d) = (shaft.ring[k], shaft.ring[(k + 1) % 4]);
            let elen = (d[0] - a[0]).hypot(d[1] - a[1]);
            let tang = [(d[0] - a[0]) / elen, (d[1] - a[1]) / elen];
            let m = [(a[0] + d[0]) * 0.5, (a[1] + d[1]) * 0.5];
            let (dx, dz) = (m[0] - c[0], m[1] - c[1]);
            let len = dx.hypot(dz);
            let n = [dx / len, dz / len];
            let ray = |t_off: f64, y_r: f64| {
                let p = [m[0] + tang[0] * t_off, m[1] + tang[1] * t_off];
                ([p[0] + n[0] * 0.7, y_r, p[1] + n[1] * 0.7], [p[0] - n[0] * 0.7, y_r, p[1] - n[1] * 0.7])
            };
            if k != shaft.door_face {
                let (out, inn) = ray(0.0, fy + 1.0);
                assert!(blocked(&b, out, inn), "street lift non-doorway side {k} open at y={:.2}", fy + 1.0);
            } else {
                for t_off in [-0.38, 0.0, 0.38] {
                    for y_off in [0.50, 1.70] {
                        let (out, inn) = ray(t_off, fy + y_off);
                        assert!(!blocked(&b, out, inn), "street lift doorway blocked at y={fy:.2}, t={t_off:+.2}, y+{y_off:.2}");
                    }
                }
                for t_off in [-(dw * 0.5 + 0.30), dw * 0.5 + 0.30] {
                    let (out, inn) = ray(t_off, fy + 1.0);
                    assert!(blocked(&b, out, inn), "street lift pier open at y={fy:.2}, t={t_off:+.2}");
                }
                let (out, inn) = ray(0.0, fy + dh + 0.35);
                assert!(blocked(&b, out, inn), "street lift head spandrel open above y={fy:.2}");
            }
        }
    }
    let pit_y = walk_height(&b.deck.walk, c[0], c[1], b.level_y[&-1] + 0.05).expect("street lift pit floor");
    assert!((pit_y - b.level_y[&-1]).abs() < 1e-4, "street lift pit floor {pit_y:.4} != {:.4}", b.level_y[&-1]);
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

#[test]
fn internal_ramps_have_zero_floor_or_balustrade_intersections() {
    let (_, b) = build();
    let layout = b.layout();
    let levels = layout["levels"].as_array().unwrap();
    let well_edges_of = |lvl: i32| -> Vec<[f64; 4]> {
        levels
            .iter()
            .find(|lv| lv["level"].as_i64().unwrap() == lvl as i64)
            .unwrap()["well_edges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| [e[0].as_f64().unwrap(), e[1].as_f64().unwrap(), e[2].as_f64().unwrap(), e[3].as_f64().unwrap()])
            .collect()
    };
    for r in b.ramps.iter().filter(|r| r.upper < 0) {
        let p0 = [r.line[0][0], r.line[0][2]];
        let p1 = [r.line[r.line.len() - 1][0], r.line[r.line.len() - 1][2]];
        let (dx, dz) = (p1[0] - p0[0], p1[1] - p0[1]);
        let run = dx.hypot(dz);
        let (ux, uz) = (dx / run, dz / run);
        let (nx, nz) = (-uz, ux);
        let half_chk = r.width * 0.5 + 0.35;
        // Dense check across the upper level's floor grid inside the ramp + balustrade envelope
        let steps_s = ((run - 0.25) / 0.15).ceil() as usize;
        for si in 0..=steps_s {
            let s = 0.25 + (run - 0.25) * (si as f64 / steps_s.max(1) as f64);
            for ti in -6..=6 {
                let t = ti as f64 * half_chk / 6.0;
                let wx = p0[0] + ux * s + nx * t;
                let wz = p0[1] + uz * s + nz * t;
                assert!(
                    b.component(r.upper, wx, wz).is_none(),
                    "ramp {} ({}, {}->{}) intersects upper floor at s={s:.2}, t={t:.2}",
                    r.osm,
                    r.kind,
                    r.upper,
                    r.lower
                );
            }
        }
        // Zero well_edges (endpoints or midpoint) inside any interior ramp's balustrade envelope
        for e in well_edges_of(r.upper) {
            for frac in [0.0, 0.5, 1.0] {
                let ex = e[0] + (e[2] - e[0]) * frac;
                let ez = e[1] + (e[3] - e[1]) * frac;
                let s = (ex - p0[0]) * ux + (ez - p0[1]) * uz;
                let t = ((ex - p0[0]) * nx + (ez - p0[1]) * nz).abs();
                assert!(
                    !((0.25..=run + 0.25).contains(&s) && t <= half_chk),
                    "ramp {} ({}, {}->{}) has well_edge inside footprint at s={s:.2}, t={t:.2}",
                    r.osm,
                    r.kind,
                    r.upper,
                    r.lower
                );
            }
        }
    }
}

#[test]
fn street_stairwells_seal_side_voids_and_clear_bottom_escalator_pits() {
    let (_, b) = build();
    let frame_v = {
        let layout = b.layout();
        let o = [layout["frame"]["origin"][0].as_f64().unwrap(), layout["frame"]["origin"][1].as_f64().unwrap()];
        let v = [layout["frame"]["v"][0].as_f64().unwrap(), layout["frame"]["v"][1].as_f64().unwrap()];
        move |p: [f64; 2]| (p[0] - o[0]) * v[0] + (p[1] - o[1]) * v[1]
    };
    assert_eq!(b.wells.len(), 6);
    for (idx, w) in b.wells.iter().enumerate() {
        let c = w.conveyor(-0.5);
        // 1. ZERO concourse floor cells under the bottom moving escalator flat steps (no Z-fighting)
        for si in 0..8 {
            let s = w.s_foot + (c.s1 - w.s_foot) * (si as f64 / 7.0);
            for xi in -3..=3 {
                let x = c.x + (xi as f64 / 3.0) * (c.half - 0.05);
                let q = w.xz(s, x);
                assert!(
                    b.component(-1, q[0], q[1]).is_none(),
                    "well {idx}: concourse floor pokes through bottom escalator steps at s={s:.2}, x={x:.2}"
                );
            }
        }
        // 2. Continuous concourse floor right past the bottom landing lip (zero front gap)
        for xi in -6..=6 {
            let x = xi as f64 * (w.half - 0.15) / 6.0;
            let q = w.xz(w.s_end + 0.10, x);
            assert!(
                b.component(-1, q[0], q[1]).is_some(),
                "well {idx}: missing concourse floor at bottom landing lip x={x:.2}"
            );
        }
        // 3. Zero open floor void beside the concourse-facing thickened side wall: every point outside
        //    the retaining wall is either solid walkable concourse floor (where facing the open lobby)
        //    or solidly walled off inside a back-of-house room (never an open unguarded floor void!).
        let end_v = frame_v(w.xz(w.s_end, 0.0));
        let plus_v = frame_v(w.xz(w.s_end, 1.0));
        let concourse_side = if plus_v.abs() < end_v.abs() { 1.0 } else { -1.0 };
        let wall_outer = w.half + subway_well::WALL_M + 0.08;
        let y_conc = b.level_y[&-1];
        let landing = w.xz(w.s_end + 0.6, concourse_side * wall_outer);
        for si in 2..(w.s_end as usize) {
            let q = w.xz(si as f64, concourse_side * wall_outer);
            if b.component(-1, q[0], q[1]).is_none() {
                // Must be solidly enclosed behind a full-height room wall (not reachable from the concourse landing)
                assert!(
                    blocked(&b, [landing[0], y_conc + 1.0, landing[1]], [q[0], y_conc + 1.0, q[1]]),
                    "well {idx}: open floor void (not walled room) beside stairwell wall at s={si}"
                );
            }
        }
    }
}

#[test]
fn station_headroom_meets_one_to_one_scale_and_bart_depth_holds() {
    let (s, b) = build();
    let d = subway::dimensions().unwrap();
    let min_clear = d.get("ceilingClearMin").unwrap();
    for lvl in [-1, -2, -3] {
        let clear = b.ceiling_y[&lvl] - b.level_y[&lvl];
        assert!(clear >= min_clear, "level {lvl} clear headroom {clear:.3} m < ceilingClearMin ({min_clear:.3} m)");
    }
    // Concourse keeps its full structural roof clearance (~4.68 m; art/app drop the coffered ceiling to 4.55 m),
    // Muni (-2) and BART (-3) uncap to their full structural slab clearances (~4.38 m and ~4.36 m under 0.90 m `levelSlab`).
    let conc_clear = b.ceiling_y[&-1] - b.level_y[&-1];
    let muni_clear = b.ceiling_y[&-2] - b.level_y[&-2];
    let bart_clear = b.ceiling_y[&-3] - b.level_y[&-3];
    assert!(conc_clear >= 4.0, "concourse structural clear headroom {conc_clear:.3} m < 4.0 m");
    assert!((4.30..=4.70).contains(&muni_clear), "Muni clear ceiling {muni_clear:.3} m outside 4.30..=4.70 m");
    assert!((4.30..=4.55).contains(&bart_clear), "BART clear ceiling {bart_clear:.3} m outside 4.30..=4.55 m");
    // BART platform depth below street stays faithful to the published 54 ft (16.46 m)
    let depths = s.level_depths(d.get("escalatorSlopeDeg").unwrap()).unwrap();
    let published = d.get("checkBartPlatformBelowStreet").unwrap();
    assert!((depths[&-3] - published).abs() < 0.5, "BART depth {:.2} m vs {published:.2} m", depths[&-3]);
}

#[test]
fn interior_escalators_emit_running_conveyors_both_directions() {
    let (_, b) = build();
    let interior_escs: Vec<&Ramp> = b.ramps.iter().filter(|r| r.upper < 0 && r.kind == "escalator").collect();
    assert_eq!(interior_escs.len(), 16, "Embarcadero has 16 interior escalators");
    assert_eq!(b.interior_conveyors.len(), interior_escs.len());
    let up_count = b.interior_conveyors.iter().filter(|c| c.speed < 0.0).count();
    let down_count = b.interior_conveyors.iter().filter(|c| c.speed > 0.0).count();
    assert!(up_count > 0 && down_count > 0, "need both UP ({up_count}) and DOWN ({down_count}) escalators");
    assert_eq!(up_count, down_count, "paired escalators alternate UP and DOWN");
    // Layout JSON exports the exact same interior_conveyors array
    let layout = b.layout();
    assert_eq!(layout["interior_conveyors"].as_array().unwrap().len(), interior_escs.len());
    // Deck conveyors include all 6 street wells + all 16 interior escalators
    assert_eq!(b.deck.conveyors.len(), b.wells.len() + b.interior_conveyors.len());
    for ic in &b.interior_conveyors {
        let c = ic.to_conveyor();
        assert!((c.pitch - 0.40).abs() < 1e-9);
        assert!((c.s_top - c.s0 - 1.20).abs() < 1e-6, "3 flat steps at top");
        assert!((c.s1 - c.s_foot - 1.20).abs() < 1e-6, "3 flat steps at bottom");
        // Non-zero velocity returned on top flat steps, mid-incline, and bottom flat steps
        for s in [c.s0 + 0.4, 0.5 * (c.s_top + c.s_foot), c.s1 - 0.4] {
            let feet = [c.p[0] + c.u[0] * s, c.y_at(s), c.p[1] + c.u[1] * s];
            let vel = c.velocity_at(feet).unwrap_or_else(|| panic!("no belt velocity on osm {} at s={s:.2}", ic.osm));
            let mag = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();
            assert!(mag > 0.3, "zero/tiny belt velocity {vel:?} on osm {}", ic.osm);
            // Walkable ramp height matches Conveyor::y_at(s) cleanly
            let wh = walk_height(&b.deck.walk, feet[0], feet[2], feet[1] + 0.15).expect("walk surface on escalator");
            assert!((wh - feet[1]).abs() < 0.05, "walk height {wh:.3} vs belt y {:.3} on osm {}", feet[1], ic.osm);
        }
    }
}

/// 2D segment intersection check for horizontal barrier walls.
fn segs_intersect(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let cross = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    let d1 = cross(c, d, a);
    let d2 = cross(c, d, b);
    let d3 = cross(a, b, c);
    let d4 = cross(a, b, d);
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0)) {
        return true;
    }
    let on_seg = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        r[0] >= p[0].min(q[0]) - 1e-9
            && r[0] <= p[0].max(q[0]) + 1e-9
            && r[1] >= p[1].min(q[1]) - 1e-9
            && r[1] <= p[1].max(q[1]) + 1e-9
    };
    (d1.abs() < 1e-9 && on_seg(c, d, a))
        || (d2.abs() < 1e-9 && on_seg(c, d, b))
        || (d3.abs() < 1e-9 && on_seg(a, b, c))
        || (d4.abs() < 1e-9 && on_seg(a, b, d))
}

#[test]
fn concourse_infra_seals_paid_zone_with_zero_bypass_around_faregates() {
    let (_, b) = build();
    let d = subway::dimensions().unwrap();
    let infra = &b.concourse_infra;
    let infra_helper = subway_deck::embarcadero_infra(&|_, _| STREET_Y).unwrap();
    assert_eq!(infra.fare_lines.len(), 2);
    assert_eq!(infra_helper.fare_lines.len(), 2);
    assert!(infra.fare_lines.iter().any(|fl| fl.id == "west"));
    assert!(infra.fare_lines.iter().any(|fl| fl.id == "east"));

    let y = b.level_y[&-1];
    assert!((infra.level_y - y).abs() < 1e-9);
    assert!((infra.muni_y - b.level_y[&-2]).abs() < 1e-9);
    assert!((infra.bart_y - b.level_y[&-3]).abs() < 1e-9);

    // Check layout JSON schema presence
    let layout = b.layout();
    assert_eq!(layout["concourse_infra"]["fare_lines"].as_array().unwrap().len(), 2);

    // Check faregate counts, ADA width, booth solid collision, TVMs on floor & solid collision,
    // and open walk lane centers (reserved for dynamic doors in eo-app).
    let ada_min = d.get("accessibleGateClearOpening").unwrap();
    let mut gate_door_segs: Vec<([f64; 2], [f64; 2])> = vec![];
    for fl in &infra.fare_lines {
        assert!((6..=8).contains(&fl.gates.len()), "line {} has {} gates", fl.id, fl.gates.len());
        assert!(fl.gates.iter().any(|g| g.ada && g.lane_w >= ada_min - 1e-6), "line {} missing ADA wide gate", fl.id);
        assert!((3..=4).contains(&fl.tvms.len()), "line {} has {} TVMs", fl.id, fl.tvms.len());
        // True 1:1 compact Station Agent Booth (2.25 x 3.40 m) & Clipper TVM (0.86 x 0.62 m, 1.02 m pitch)
        assert!((fl.booth.len_u - 2.25).abs() < 1e-6 && (fl.booth.len_v - 3.40).abs() < 1e-6, "booth {} dims {:.2}x{:.2}", fl.id, fl.booth.len_u, fl.booth.len_v);
        for w in fl.tvms.windows(2) {
            let pitch = (w[1].center[0] - w[0].center[0]).hypot(w[1].center[1] - w[0].center[1]);
            assert!((pitch - 1.02).abs() < 1e-6, "TVM pitch {:.3} m != 1.02 m", pitch);
        }
        // Booth is walled solid
        let bc = fl.booth.center;
        let outside = [bc[0] + fl.booth.front_dir[0] * (fl.booth.len_u * 0.5 + 0.8), y + 1.0, bc[1] + fl.booth.front_dir[1] * (fl.booth.len_u * 0.5 + 0.8)];
        let inside_b = [bc[0], y + 1.0, bc[1]];
        assert!(blocked(&b, outside, inside_b), "booth {} is not walled solid", fl.id);
        // Every TVM stands on solid concourse floor and blocks walkthrough
        for tvm in &fl.tvms {
            assert!((tvm.width - 0.86).abs() < 1e-6 && (tvm.depth - 0.62).abs() < 1e-6, "TVM {} dims {:.2}x{:.2}", tvm.id, tvm.width, tvm.depth);
            assert!(b.component(-1, tvm.center[0], tvm.center[1]).is_some(), "TVM {} off concourse floor", tvm.id);
            let front = [tvm.center[0] + tvm.front_dir[0] * (tvm.depth * 0.5 + 0.6), y + 1.0, tvm.center[1] + tvm.front_dir[1] * (tvm.depth * 0.5 + 0.6)];
            assert!(blocked(&b, front, [tvm.center[0], y + 1.0, tvm.center[1]]), "TVM {} missing static collision", tvm.id);
        }
        // Every faregate lane clears the 0.70 m player capsule (+ skin offset = 0.72 m) with zero static b.wall
        // blocking center or ±0.36 m capsule shoulders, while adjacent consoles block walkthrough.
        for g in &fl.gates {
            assert!(g.lane_w >= 0.84, "faregate lane {} width {:.2} m too narrow for 0.70 m player capsule", g.id, g.lane_w);
            for off in [-0.36, 0.0, 0.36] {
                let p_unpaid = [g.center[0] - g.paid_dir[0] * 1.0 + g.across_dir[0] * off, y + 1.0, g.center[1] - g.paid_dir[1] * 1.0 + g.across_dir[1] * off];
                let p_paid = [g.center[0] + g.paid_dir[0] * 1.0 + g.across_dir[0] * off, y + 1.0, g.center[1] + g.paid_dir[1] * 1.0 + g.across_dir[1] * off];
                assert!(!blocked(&b, p_unpaid, p_paid), "faregate lane {} statically blocked at shoulder offset {off:+.2} m", g.id);
            }
            // Adjacent console (on low side of lane) IS statically solid
            let con = [g.center[0] - g.across_dir[0] * (g.lane_w * 0.5 + 0.14), g.center[1] - g.across_dir[1] * (g.lane_w * 0.5 + 0.14)];
            let c_in = [con[0] - g.paid_dir[0] * 1.0, y + 1.0, con[1] - g.paid_dir[1] * 1.0];
            let c_out = [con[0] + g.paid_dir[0] * 1.0, y + 1.0, con[1] + g.paid_dir[1] * 1.0];
            assert!(blocked(&b, c_in, c_out), "faregate console beside {} missing static collision", g.id);
            // Record the dynamic door segment closing this lane (slightly overlapped into adjacent consoles)
            let half = g.lane_w * 0.5 + 0.05;
            let a = [g.center[0] - g.across_dir[0] * half, g.center[1] - g.across_dir[1] * half];
            let c = [g.center[0] + g.across_dir[0] * half, g.center[1] + g.across_dir[1] * half];
            gate_door_segs.push((a, c));
        }
    }

    // Build 2D concourse navigation graph directly from concourse floor grid + all static barriers at concourse height
    let fr = &layout["frame"];
    let o = [fr["origin"][0].as_f64().unwrap(), fr["origin"][1].as_f64().unwrap()];
    let u = [fr["u"][0].as_f64().unwrap(), fr["u"][1].as_f64().unwrap()];
    let v = [fr["v"][0].as_f64().unwrap(), fr["v"][1].as_f64().unwrap()];
    let to_xz = |qu: f64, qv: f64| [o[0] + qu * u[0] + qv * v[0], o[1] + qu * u[1] + qv * v[1]];
    let to_uv = |p: [f64; 2]| [(p[0] - o[0]) * u[0] + (p[1] - o[1]) * u[1], (p[0] - o[0]) * v[0] + (p[1] - o[1]) * v[1]];

    // Extract 2D wall segments from what holds a body (b.deck.barrier and guard) that span y + 0.5 .. y + 1.0 (a rail's drawn part stands to 1.067, its guard on it)
    let mut static_walls: Vec<([f64; 2], [f64; 2])> = vec![];
    for t in b.deck.barrier.iter().chain(&b.deck.guard) {
        let lo = t[0][1].min(t[1][1]).min(t[2][1]);
        let hi = t[0][1].max(t[1][1]).max(t[2][1]);
        if lo > y + 0.5 || hi < y + 1.0 {
            continue;
        }
        // Horizontal span of this vertical wall triangle
        let pts = [[t[0][0], t[0][2]], [t[1][0], t[1][2]], [t[2][0], t[2][2]]];
        let mut best = (0.0, pts[0], pts[1]);
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let d = (pts[i][0] - pts[j][0]).hypot(pts[i][1] - pts[j][1]);
            if d > best.0 {
                best = (d, pts[i], pts[j]);
            }
        }
        if best.0 > 1e-4 {
            static_walls.push((best.1, best.2));
        }
    }

    // Build a 0.5 m grid over the entire concourse box and run BFS with and without closed gate doors!
    let (u0, u1, v0, v1, step) = (-110.0f64, 126.0f64, -14.5f64, 13.5f64, 0.5f64);
    let nu = ((u1 - u0) / step).ceil() as usize;
    let nv = ((v1 - v0) / step).ceil() as usize;
    let cell_of = |p: [f64; 2]| -> Option<(usize, usize)> {
        let q = to_uv(p);
        let i = ((q[0] - u0) / step).floor() as isize;
        let j = ((q[1] - v0) / step).floor() as isize;
        (i >= 0 && j >= 0 && (i as usize) < nu && (j as usize) < nv).then_some((i as usize, j as usize))
    };
    let center_of = |i: usize, j: usize| to_xz(u0 + (i as f64 + 0.5) * step, v0 + (j as f64 + 0.5) * step);
    let mut walkable = vec![false; nu * nv];
    for j in 0..nv {
        for i in 0..nu {
            let p = center_of(i, j);
            walkable[j * nu + i] = b.component(-1, p[0], p[1]).is_some();
        }
    }

    // Spatial bin walls by integer u-bucket (2 m wide) so BFS stays instantaneous (<20 ms)
    let bfs = |extra_walls: &[([f64; 2], [f64; 2])], seeds: &[[f64; 2]]| -> Vec<bool> {
        let all_walls: Vec<([f64; 2], [f64; 2])> = static_walls.iter().chain(extra_walls.iter()).copied().collect();
        let mut buckets: Vec<Vec<usize>> = vec![vec![]; nu + 2];
        for (wi, &(wa, wb)) in all_walls.iter().enumerate() {
            let (ua, ub) = (to_uv(wa)[0], to_uv(wb)[0]);
            let i0 = (((ua.min(ub) - u0) / step).floor() as isize - 1).clamp(0, nu as isize) as usize;
            let i1 = (((ua.max(ub) - u0) / step).ceil() as isize + 1).clamp(0, nu as isize) as usize;
            for bi in i0..=i1 {
                buckets[bi].push(wi);
            }
        }
        let mut seen = vec![false; nu * nv];
        let mut q = std::collections::VecDeque::new();
        for &s in seeds {
            if let Some((i, j)) = cell_of(s) {
                if walkable[j * nu + i] && !seen[j * nu + i] {
                    seen[j * nu + i] = true;
                    q.push_back((i, j));
                }
            }
        }
        while let Some((i, j)) = q.pop_front() {
            let p = center_of(i, j);
            for (di, dj) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let (ni, nj) = (i as isize + di, j as isize + dj);
                if ni < 0 || nj < 0 || ni as usize >= nu || nj as usize >= nv {
                    continue;
                }
                let (ni, nj) = (ni as usize, nj as usize);
                let idx = nj * nu + ni;
                if !walkable[idx] || seen[idx] {
                    continue;
                }
                let np = center_of(ni, nj);
                let hit = buckets[i].iter().any(|&wi| segs_intersect(p, np, all_walls[wi].0, all_walls[wi].1));
                if !hit {
                    seen[idx] = true;
                    q.push_back((ni, nj));
                }
            }
        }
        seen
    };

    // Seeds: all 6 street stairwell bottom landings (0.6 m past s_end on the concourse)
    let street_landings: Vec<[f64; 2]> = b.wells.iter().map(|w| w.xz(w.s_end + 0.6, 0.0)).collect();
    assert_eq!(street_landings.len(), 6);
    for (idx, &p) in street_landings.iter().enumerate() {
        assert!(b.component(-1, p[0], p[1]).is_some(), "street landing {idx} not on concourse floor");
        // Ample circulation clearance (>= 3.0 m) from every street landing to both fare lines
        let lu = to_uv(p)[0];
        for fl in &infra.fare_lines {
            if (fl.id == "west" && lu < fl.u) || (fl.id == "east" && lu > fl.u) {
                assert!((lu - fl.u).abs() >= 3.0, "street landing {idx} too close ({:.2} m) to {} fare line", (lu - fl.u).abs(), fl.id);
            }
        }
    }

    // Paid-zone targets: every interior ramp top on level -1 AND the concourse elevator stop!
    let mut paid_targets: Vec<(String, [f64; 2])> = b
        .ramps
        .iter()
        .filter(|r| r.upper == -1)
        .map(|r| (format!("ramp {}", r.osm), past(r, true, 0.75)))
        .collect();
    let lift_concourse = b
        .deck
        .lifts
        .iter()
        .flat_map(|l| [l.bottom.feet, l.top.feet])
        .find(|p| (p[1] - y).abs() < 1e-6)
        .expect("concourse lift stop");
    paid_targets.push(("concourse elevator".into(), [lift_concourse[0], lift_concourse[2]]));

    // 1. WITH FAREGATES CLOSED: ZERO paid targets may be reachable from ANY street entrance!
    let reached_closed = bfs(&gate_door_segs, &street_landings);
    for (name, pt) in &paid_targets {
        let (i, j) = cell_of(*pt).expect("paid target in grid");
        assert!(walkable[j * nu + i], "{name} not on walkable concourse floor");
        assert!(
            !reached_closed[j * nu + i],
            "BYPASS DETECTED: {name} at uv={:?} is reachable from street entrances even with all faregates CLOSED!",
            to_uv(*pt)
        );
    }

    // 2. WITH FAREGATES OPEN: EVERY paid target MUST be reachable from the street entrances!
    let reached_open = bfs(&[], &street_landings);
    for (name, pt) in &paid_targets {
        let (i, j) = cell_of(*pt).expect("paid target in grid");
        assert!(
            reached_open[j * nu + i],
            "{name} at uv={:?} is UNREACHABLE even when faregates are OPEN!",
            to_uv(*pt)
        );
    }
}

/// 2D point-to-segment distance.
fn pt_seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = (dx * dx + dz * dz).max(1e-12);
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0);
    (a[0] + t * dx - p[0]).hypot(a[1] + t * dz - p[1])
}

/// Minimum 2D distance from a point `p` to an oriented rectangle `(c, u, v, hu, hv)`.
fn pt_obb_dist(p: [f64; 2], c: [f64; 2], u: [f64; 2], v: [f64; 2], hu: f64, hv: f64) -> f64 {
    let dx = p[0] - c[0];
    let dz = p[1] - c[1];
    let lu = (dx * u[0] + dz * u[1]).abs() - hu;
    let lv = (dx * v[0] + dz * v[1]).abs() - hv;
    lu.max(0.0).hypot(lv.max(0.0))
}

#[test]
fn platform_benches_stand_clear_and_block_walkthrough_with_open_aisles() {
    let (_, b) = build();
    let d = subway::dimensions().unwrap();
    let warn_w = d.get("platformEdgeWarningWidth").unwrap();
    let benches = &b.concourse_infra.benches;

    // 1. Authoritative bench counts across Muni (-2) and BART (-3) and 1:1 JSON export
    assert!(benches.len() >= 10, "expected >= 10 platform benches, got {}", benches.len());
    let muni_count = benches.iter().filter(|bn| bn.level == -2).count();
    let bart_count = benches.iter().filter(|bn| bn.level == -3).count();
    assert!((6..=8).contains(&muni_count), "expected 6..=8 Muni (-2) benches, got {muni_count}");
    assert!((8..=10).contains(&bart_count), "expected 8..=10 BART (-3) benches, got {bart_count}");
    assert_eq!(muni_count + bart_count, benches.len(), "benches only on levels -2 and -3");

    let layout = b.layout();
    let json_benches = layout["concourse_infra"]["benches"].as_array().expect("concourse_infra.benches in layout_json");
    assert_eq!(json_benches.len(), benches.len());
    for (jb, bn) in json_benches.iter().zip(benches.iter()) {
        assert_eq!(jb["id"].as_str().unwrap(), bn.id);
        assert_eq!(jb["level"].as_i64().unwrap(), bn.level as i64);
        assert!((jb["seat_y"].as_f64().unwrap() - bn.seat_y).abs() < 1e-9);
    }

    // Track boarding edges per platform level for exact tactile-strip aisle clearance
    let levels_json = layout["levels"].as_array().unwrap();
    let track_edges_of = |lvl: i32| -> Vec<([f64; 2], [f64; 2])> {
        levels_json
            .iter()
            .find(|lv| lv["level"].as_i64().unwrap() == lvl as i64)
            .unwrap()["track_edges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| ([e[0].as_f64().unwrap(), e[1].as_f64().unwrap()], [e[2].as_f64().unwrap(), e[3].as_f64().unwrap()]))
            .collect()
    };

    for (idx, bn) in benches.iter().enumerate() {
        let y = b.level_y[&bn.level];
        assert!((bn.floor_y - y).abs() < 1e-9, "{} floor_y mismatch", bn.id);
        assert!((bn.seat_y - (y + 0.455)).abs() < 1e-9, "{} seat_y {:.4} != floor_y + 0.455", bn.id, bn.seat_y);
        assert!((bn.len_u - 2.46).abs() < 1e-9 && (bn.len_v - 1.12).abs() < 1e-9, "{} dims {:.2}x{:.2}", bn.id, bn.len_u, bn.len_v);
        assert!((bn.u_axis[0].hypot(bn.u_axis[1]) - 1.0).abs() < 1e-9, "{} u_axis not unit", bn.id);
        assert!((bn.v_axis[0].hypot(bn.v_axis[1]) - 1.0).abs() < 1e-9, "{} v_axis not unit", bn.id);
        assert!((bn.u_axis[0] * bn.v_axis[0] + bn.u_axis[1] * bn.v_axis[1]).abs() < 1e-9, "{} axes not orthogonal", bn.id);

        let hu = bn.len_u * 0.5;
        let hv = bn.len_v * 0.5;
        let pt = |su: f64, sv: f64| [bn.center[0] + bn.u_axis[0] * su + bn.v_axis[0] * sv, bn.center[1] + bn.u_axis[1] * su + bn.v_axis[1] * sv];
        let corners = [pt(-hu, -hv), pt(hu, -hv), pt(hu, hv), pt(-hu, hv)];

        // 2. Bench stands entirely on walkable platform floor
        for p in std::iter::once(bn.center).chain(corners) {
            assert!(b.component(bn.level, p[0], p[1]).is_some(), "{} corner {:?} off platform floor", bn.id, p);
            let wh = walk_height(&b.deck.walk, p[0], p[1], y + 0.05).expect("walkable floor under bench");
            assert!((wh - y).abs() < 1e-6, "{} floor height {wh:.3} != {y:.3}", bn.id);
        }

        // 3. Strictly >= 3.0 m (design target >= 3.2 m) clear of every ramp mouth/balustrade on this level
        for r in b.ramps.iter().filter(|r| r.upper == bn.level || r.lower == bn.level) {
            let bal_r = r.width * 0.5 + 0.25;
            for w in r.line.windows(2) {
                let a = [w[0][0], w[0][2]];
                let c = [w[1][0], w[1][2]];
                let min_d = corners
                    .iter()
                    .map(|&p| pt_seg_dist(p, a, c))
                    .chain([pt_obb_dist(a, bn.center, bn.u_axis, bn.v_axis, hu, hv), pt_obb_dist(c, bn.center, bn.u_axis, bn.v_axis, hu, hv)])
                    .fold(f64::MAX, f64::min)
                    - bal_r;
                assert!(min_d >= 3.0, "{} is only {min_d:.2} m clear of ramp {} ({})", bn.id, r.osm, r.kind);
            }
        }

        // 4. Strictly >= 3.0 m (design target >= 3.2 m) clear of every lift core
        for (ring, _, _) in &b.lift_cores {
            let mut min_d = f64::MAX;
            for k in 0..ring.len() {
                let (a, c) = (ring[k], ring[(k + 1) % ring.len()]);
                for &p in &corners {
                    min_d = min_d.min(pt_seg_dist(p, a, c));
                }
                min_d = min_d.min(pt_obb_dist(a, bn.center, bn.u_axis, bn.v_axis, hu, hv));
            }
            assert!(min_d >= 3.0, "{} is only {min_d:.2} m clear of lift core", bn.id);
        }

        // 5. Solid static b.wall collision blocks walking into or across the bench from every side
        for y_ray in [y + 0.50, y + 0.85] {
            let ctr = [bn.center[0], y_ray, bn.center[1]];
            for (su, sv, side_name) in [(0.0, hv + 0.6, "+v"), (0.0, -(hv + 0.6), "-v"), (hu + 0.6, 0.0, "+u"), (-(hu + 0.6), 0.0, "-u")] {
                let out = pt(su, sv);
                assert!(blocked(&b, [out[0], y_ray, out[1]], ctr), "{} missing solid static collision on {side_name} face at y+{:.2}", bn.id, y_ray - y);
            }
            let a = pt(0.0, -(hv + 0.6));
            let c = pt(0.0, hv + 0.6);
            assert!(blocked(&b, [a[0], y_ray, a[1]], [c[0], y_ray, c[1]]), "{} allows walk-through across seat", bn.id);
        }

        // 6. Walking aisles on BOTH sides (+v and -v) stay >= 1.8 m (design >= 2.2 m) clear to tactile strips & open
        let t_edges = track_edges_of(bn.level);
        for side in [-1.0, 1.0] {
            let edge_mid = pt(0.0, side * hv);
            let mut best_board = f64::MAX;
            for &(ea, eb) in &t_edges {
                let mid_e = [(ea[0] + eb[0]) * 0.5, (ea[1] + eb[1]) * 0.5];
                let dv_side = (mid_e[0] - bn.center[0]) * bn.v_axis[0] + (mid_e[1] - bn.center[1]) * bn.v_axis[1];
                if dv_side * side > 0.0 {
                    best_board = best_board.min(pt_seg_dist(edge_mid, ea, eb));
                }
            }
            let clear_to_tactile = best_board - warn_w;
            assert!(clear_to_tactile >= 1.8, "{} side {side:+.0} aisle clear {clear_to_tactile:.2} m to tactile strip (< 1.8 m)", bn.id);
            let aisle_a = pt(-(hu + 0.8), side * (hv + 0.90));
            let aisle_b = pt(hu + 0.8, side * (hv + 0.90));
            assert!(b.component(bn.level, aisle_a[0], aisle_a[1]).is_some() && b.component(bn.level, aisle_b[0], aisle_b[1]).is_some(), "{} side {side:+.0} aisle off floor", bn.id);
            assert!(!blocked(&b, [aisle_a[0], y + 0.85, aisle_a[1]], [aisle_b[0], y + 0.85, aisle_b[1]]), "{} side {side:+.0} walking aisle is blocked", bn.id);
        }

        // 7. Clean separation between adjacent benches on the same level
        for other in benches.iter().skip(idx + 1).filter(|o| o.level == bn.level) {
            let d_cc = (bn.center[0] - other.center[0]).hypot(bn.center[1] - other.center[1]);
            assert!(d_cc >= bn.len_u + 2.0, "{} and {} too close ({d_cc:.2} m center-to-center)", bn.id, other.id);
        }
    }
}

#[test]
fn lift_core_is_compact_centered_with_zero_trackbed_or_warning_strips() {
    let (_, b) = build();
    let d = subway::dimensions().unwrap();
    let warn_w = d.get("platformEdgeWarningWidth").unwrap();
    let layout = b.layout();
    let fr = &layout["frame"];
    let o = [fr["origin"][0].as_f64().unwrap(), fr["origin"][1].as_f64().unwrap()];
    let u = [fr["u"][0].as_f64().unwrap(), fr["u"][1].as_f64().unwrap()];
    let v = [fr["v"][0].as_f64().unwrap(), fr["v"][1].as_f64().unwrap()];
    let to_uv = |p: [f64; 2]| [(p[0] - o[0]) * u[0] + (p[1] - o[1]) * u[1], (p[0] - o[0]) * v[0] + (p[1] - o[1]) * v[1]];

    assert_eq!(b.lift_cores.len(), 1);
    let (ring, _, _) = &b.lift_cores[0];
    let (door_face, _) = &b.lift_doors[0];
    let door_len = (ring[(*door_face + 1) % 4][0] - ring[*door_face][0]).hypot(ring[(*door_face + 1) % 4][1] - ring[*door_face][1]);
    let side_len = (ring[(*door_face + 2) % 4][0] - ring[(*door_face + 1) % 4][0]).hypot(ring[(*door_face + 2) % 4][1] - ring[(*door_face + 1) % 4][1]);
    assert!((door_len - 2.50).abs() < 1e-6, "lift_core doorway face width {door_len:.3} m != 2.50 m");
    assert!((side_len - 2.00).abs() < 1e-6, "lift_core shaft depth {side_len:.3} m != 2.00 m");

    let uvs: Vec<[f64; 2]> = ring.iter().map(|&p| to_uv(p)).collect();
    let (cu0, cu1) = (uvs.iter().map(|q| q[0]).fold(f64::MAX, f64::min), uvs.iter().map(|q| q[0]).fold(f64::MIN, f64::max));
    let (cv0, cv1) = (uvs.iter().map(|q| q[1]).fold(f64::MAX, f64::min), uvs.iter().map(|q| q[1]).fold(f64::MIN, f64::max));
    let (ccu, ccv) = (0.5 * (cu0 + cu1), 0.5 * (cv0 + cv1));

    let levels = layout["levels"].as_array().unwrap();
    for lv in levels {
        let lvl = lv["level"].as_i64().unwrap() as i32;
        if lvl < -1 {
            // 1. >= 2.8 m clear walkway past the 0.61 m yellow tactile strip on BOTH sides (+v and -v)
            let fl_vs: Vec<f64> = lv["floor"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|q| [0, 2, 4, 6].map(|k| to_uv([q[k].as_f64().unwrap(), q[k + 1].as_f64().unwrap()])[1]))
                .collect();
            let pv0 = fl_vs.iter().copied().fold(f64::MAX, f64::min);
            let pv1 = fl_vs.iter().copied().fold(f64::MIN, f64::max);
            let clear_south = (cv0 - pv0) - warn_w;
            let clear_north = (pv1 - cv1) - warn_w;
            assert!(clear_south >= 2.8, "level {lvl}: south walkway past tactile is only {clear_south:.2} m (< 2.8 m)");
            assert!(clear_north >= 2.8, "level {lvl}: north walkway past tactile is only {clear_north:.2} m (< 2.8 m)");

            // 2. ZERO trackbed quads overlapping the lift core interior
            for q in lv["trackbed"].as_array().unwrap() {
                let q_uv: Vec<[f64; 2]> = [0, 2, 4, 6].map(|k| to_uv([q[k].as_f64().unwrap(), q[k + 1].as_f64().unwrap()])).into();
                let (qu0, qu1) = (q_uv.iter().map(|p| p[0]).fold(f64::MAX, f64::min), q_uv.iter().map(|p| p[0]).fold(f64::MIN, f64::max));
                let (qv0, qv1) = (q_uv.iter().map(|p| p[1]).fold(f64::MAX, f64::min), q_uv.iter().map(|p| p[1]).fold(f64::MIN, f64::max));
                let overlaps = qu1 > cu0 + 1e-4 && qu0 < cu1 - 1e-4 && qv1 > cv0 + 1e-4 && qv0 < cv1 - 1e-4;
                assert!(!overlaps, "level {lvl}: trackbed quad [{qu0:.2}..{qu1:.2}, {qv0:.2}..{qv1:.2}] overlaps lift_core!");
            }

            // 3. ZERO track_edges (yellow warning strips / platform-end railings) adjacent to lift_core
            for e in lv["track_edges"].as_array().unwrap() {
                let a = to_uv([e[0].as_f64().unwrap(), e[1].as_f64().unwrap()]);
                let c = to_uv([e[2].as_f64().unwrap(), e[3].as_f64().unwrap()]);
                let (mu, mv) = (0.5 * (a[0] + c[0]), 0.5 * (a[1] + c[1]));
                let near_core = mu >= cu0 - 1.5 && mu <= cu1 + 1.5 && mv >= cv0 - 1.5 && mv <= cv1 + 1.5;
                assert!(!near_core, "level {lvl}: stray track_edge at uv=({mu:.2}, {mv:.2}) beside lift_core!");
            }
        }
        // 4. ZERO well_edges (unintended glass guardrails) across lift_core doorway face on any level
        let (da, dc) = (ring[*door_face], ring[(*door_face + 1) % 4]);
        let d_mid = to_uv([(da[0] + dc[0]) * 0.5, (da[1] + dc[1]) * 0.5]);
        for e in lv["well_edges"].as_array().unwrap() {
            let a = to_uv([e[0].as_f64().unwrap(), e[1].as_f64().unwrap()]);
            let c = to_uv([e[2].as_f64().unwrap(), e[3].as_f64().unwrap()]);
            let (mu, mv) = (0.5 * (a[0] + c[0]), 0.5 * (a[1] + c[1]));
            let blocks_door = (mu - d_mid[0]).abs() < 1.20 && (mv - d_mid[1]).abs() < 0.25;
            assert!(!blocks_door, "level {lvl}: stray well_edge at uv=({mu:.2}, {mv:.2}) across lift doorway!");
        }
        let _ = (ccu, ccv);
    }
}

#[test]
fn opposing_series_escalators_keep_spacious_transfer_landing_and_clean_lower_step_troughs() {
    let (_, b) = build();
    let layout = b.layout();
    let levels = layout["levels"].as_array().unwrap();
    let fr = &layout["frame"];
    let o = [fr["origin"][0].as_f64().unwrap(), fr["origin"][1].as_f64().unwrap()];
    let u = [fr["u"][0].as_f64().unwrap(), fr["u"][1].as_f64().unwrap()];
    let v = [fr["v"][0].as_f64().unwrap(), fr["v"][1].as_f64().unwrap()];
    let to_uv = |p: [f64; 2]| [(p[0] - o[0]) * u[0] + (p[1] - o[1]) * u[1], (p[0] - o[0]) * v[0] + (p[1] - o[1]) * v[1]];

    // 1. All 8 series (-1->-2 followed by -2->-3) escalator pairs have >= 4.15 m comb-to-comb
    //    spacing (>= 2.2 m clear walkway between opposing heavy-duty bullnose newels) and solid floor!
    let escs: Vec<&Ramp> = b.ramps.iter().filter(|r| r.upper < 0 && r.kind == "escalator").collect();
    let mut series_pairs = 0usize;
    for r1 in escs.iter().filter(|r| r.upper == -1 && r.lower == -2) {
        let p1 = to_uv([r1.line[r1.line.len() - 1][0], r1.line[r1.line.len() - 1][2]]);
        let r2 = escs
            .iter()
            .filter(|r| r.upper == -2 && r.lower == -3)
            .min_by(|a, c| {
                let qa = to_uv([a.line[0][0], a.line[0][2]]);
                let qc = to_uv([c.line[0][0], c.line[0][2]]);
                (qa[0] - p1[0]).hypot(qa[1] - p1[1]).total_cmp(&(qc[0] - p1[0]).hypot(qc[1] - p1[1]))
            })
            .expect("matching -2->-3 series escalator");
        let p2 = to_uv([r2.line[0][0], r2.line[0][2]]);
        let comb_dist = (p2[0] - p1[0]).hypot(p2[1] - p1[1]);
        assert!(comb_dist >= 4.15, "series {} -> {} comb-to-comb is only {comb_dist:.2} m (< 4.15 m)", r1.osm, r2.osm);
        let clear_between_newels = comb_dist - 2.0 * 0.90;
        assert!(clear_between_newels >= 2.20, "series {} -> {} newel clearance {clear_between_newels:.2} m < 2.20 m", r1.osm, r2.osm);
        // Walkable Muni (-2) floor halfway between the opposing combs
        let mid_xz = [0.5 * (r1.line[r1.line.len() - 1][0] + r2.line[0][0]), 0.5 * (r1.line[r1.line.len() - 1][2] + r2.line[0][2])];
        assert!(b.component(-2, mid_xz[0], mid_xz[1]).is_some(), "series {} -> {} missing Muni transfer landing floor", r1.osm, r2.osm);
        series_pairs += 1;
    }
    assert_eq!(series_pairs, 8, "expected 8 series escalator pairs");

    // 2. Every interior escalator's bottom 3 flat steps (s_foot..s1) are cleanly carved out of
    //    floors[&r.lower], with ZERO stray track_edges / well_edges / trackbeds around the pit,
    //    and continuous walkable collision across the flat steps & bottom comb apron!
    let level_json = |lvl: i32| levels.iter().find(|lv| lv["level"].as_i64().unwrap() == lvl as i64).unwrap();
    for ic in &b.interior_conveyors {
        let r_dir = [-ic.u[1], ic.u[0]];
        let pt = |s: f64, x: f64| [ic.p[0] + ic.u[0] * s + r_dir[0] * x, ic.p[1] + ic.u[1] * s + r_dir[1] * x];
        for si in 0..=6 {
            let s = ic.s_foot + (ic.s1 - ic.s_foot) * (si as f64 / 6.0);
            for xi in -3..=3 {
                let x = (xi as f64 / 3.0) * (ic.half - 0.04);
                let q = pt(s, x);
                assert!(
                    b.component(ic.lower, q[0], q[1]).is_none(),
                    "escalator {} lower floor slab pokes through bottom flat steps at s={s:.2}, x={x:.2}",
                    ic.osm
                );
                let wh = walk_height(&b.deck.walk, q[0], q[1], ic.floor_y + 0.05)
                    .unwrap_or_else(|| panic!("escalator {} missing walkable floor on bottom flat step s={s:.2}", ic.osm));
                assert!((wh - ic.floor_y).abs() < 0.02, "escalator {} walk height {wh:.3} != {:.3}", ic.osm, ic.floor_y);
            }
        }
        // Bottom comb apron (`s1 + 0.60`) sits cleanly on walkable lower-level floor
        let off = pt(ic.s1 + 0.60, 0.0);
        assert!(b.component(ic.lower, off[0], off[1]).is_some(), "escalator {} missing lower floor past bottom comb", ic.osm);
        // Zero track_edges or well_edges around the lower flat-step pit
        let lv_lo = level_json(ic.lower);
        let pit_mid = pt(0.5 * (ic.s_foot + ic.s1), 0.0);
        for key in ["track_edges", "well_edges"] {
            for e in lv_lo[key].as_array().unwrap() {
                let mx = 0.5 * (e[0].as_f64().unwrap() + e[2].as_f64().unwrap());
                let mz = 0.5 * (e[1].as_f64().unwrap() + e[3].as_f64().unwrap());
                let ds = (mx - pit_mid[0]) * ic.u[0] + (mz - pit_mid[1]) * ic.u[1];
                let dt = ((mx - pit_mid[0]) * r_dir[0] + (mz - pit_mid[1]) * r_dir[1]).abs();
                assert!(
                    !(ds.abs() < 0.55 && dt < ic.half + 0.40),
                    "escalator {} spawned stray {key} inside lower flat-step pit (ds={ds:.2}, dt={dt:.2})",
                    ic.osm
                );
            }
        }
    }
}

#[test]
fn behind_stairs_concourse_alleys_are_solidly_enclosed_with_full_entrance_connectivity() {
    let (_, b) = build();
    let layout = b.layout();
    let fr = &layout["frame"];
    let o = [fr["origin"][0].as_f64().unwrap(), fr["origin"][1].as_f64().unwrap()];
    let u = [fr["u"][0].as_f64().unwrap(), fr["u"][1].as_f64().unwrap()];
    let v = [fr["v"][0].as_f64().unwrap(), fr["v"][1].as_f64().unwrap()];
    let to_xz = |qu: f64, qv: f64| [o[0] + qu * u[0] + qv * v[0], o[1] + qu * u[1] + qv * v[1]];
    let y = b.level_y[&-1];

    // Previously hollow dead-end alleys & behind-stairs pockets beside/behind all 6 street stairwells
    // MUST now be non-walkable enclosed rooms separated from the concourse by solid full-height `b.wall`.
    let enclosed_spots = [
        ("A1 south alley behind West TVM wall", (-104.0, 8.0), (-97.0, 6.0)),
        ("A1 north outer sliver", (-98.0, 12.8), (-93.5, 11.5)),
        ("B1 north alley behind West TVM wall", (-104.0, -9.2), (-97.0, -6.0)),
        ("B1 west behind-stairs pocket", (-109.2, -12.0), (-92.0, -12.0)),
        ("A3 south alley behind East TVM wall", (118.0, 8.0), (110.0, 6.0)),
        ("A3 east behind-stairs pocket", (123.0, 11.0), (103.5, 10.5)),
        ("B3 north alley behind East TVM wall", (118.0, -9.2), (110.0, -6.0)),
        ("B3 east behind-stairs pocket", (123.0, -12.0), (103.5, -12.0)),
        ("A2 south dead-end alley", (23.0, 8.2), (33.0, 10.5)),
        ("B2 north dead-end alley", (-4.0, -9.2), (-14.0, -11.5)),
    ];
    for (name, alley_uv, conc_uv) in enclosed_spots {
        let alley_xz = to_xz(alley_uv.0, alley_uv.1);
        let conc_xz = to_xz(conc_uv.0, conc_uv.1);
        assert!(b.component(-1, alley_xz[0], alley_xz[1]).is_none(), "{name} at uv={alley_uv:?} is still walkable floor!");
        assert!(b.component(-1, conc_xz[0], conc_xz[1]).is_some(), "concourse probe for {name} off floor");
        assert!(
            blocked(&b, [conc_xz[0], y + 1.0, conc_xz[1]], [alley_xz[0], y + 1.0, alley_xz[1]]),
            "{name} at uv={alley_uv:?} lacks a solid collision wall from concourse uv={conc_uv:?}"
        );
    }

    // All 6 street entrances remain 100% connected to the concourse floor, open at both street & concourse mouths,
    // AND their exposed concrete retaining walls are solid floor-to-ceiling at concourse walking height!
    assert_eq!(b.wells.len(), 6);
    for (idx, w) in b.wells.iter().enumerate() {
        let land = w.xz(w.s_end + 0.6, 0.0);
        assert!(b.component(-1, land[0], land[1]).is_some(), "street entrance {idx} landing disconnected from concourse");
        // Street entry mouth (`s = -0.5 .. +1.0` at `STREET_Y + 0.8`) & concourse exit mouth open on stair side
        let sx = 0.5 * (w.half + 0.2);
        let st_out = w.xz(-0.5, sx);
        let st_in = w.xz(1.0, sx);
        assert!(!blocked(&b, [st_out[0], STREET_Y + 0.8, st_out[1]], [st_in[0], STREET_Y + 0.8, st_in[1]]), "well {idx} street mouth blocked");
        let co_in = w.xz(w.s_end - 1.0, sx);
        let co_out = w.xz(w.s_end + 1.0, sx);
        assert!(!blocked(&b, [co_in[0], y + 0.8, co_in[1]], [co_out[0], y + 0.8, co_out[1]]), "well {idx} concourse mouth blocked");
        // Exposed concrete side walls block walking through into the hollow space under the upper stairs
        for side in [-1.0, 1.0] {
            let p_out = w.xz(w.s_top + 2.0, side * (w.half + subway_well::WALL_M + 0.6));
            let p_in = w.xz(w.s_top + 2.0, 0.0);
            assert!(
                blocked(&b, [p_out[0], y + 1.0, p_out[1]], [p_in[0], y + 1.0, p_in[1]]),
                "well {idx} concrete retaining wall (side {side:+.0}) non-solid at concourse height under stairs!"
            );
        }
    }
}
