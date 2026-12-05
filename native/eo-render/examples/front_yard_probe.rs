//! The ground in front of the kit's houses around a point: for each house with
//! a street front, its floor (eo-street `street_front_floor`), the walk level
//! drawn in front of it, the distance from the wall to the walk's outer edge,
//! and the surface the floor probes read (paving at the walk, or the carpet).
//! A diagnostic for "the floor is disconnected" (houses sunk below the walk).
//!   cargo run --release -p eo-render --example front_yard_probe -- <lat> <lon> [half m=120]

use eo_kit::city::KitCity;
use eo_render::kit::kit_floor;
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

fn pct(v: &[f64], p: f64) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((p / 100.0) * (v.len() - 1) as f64).round() as usize]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let lat: f64 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(37.752461);
    let lon: f64 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(-122.495712);
    let half: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(120.0);
    // EO_PROBE_WALK_FLOOR=1: with `--front-walk-floor`
    eo_street::grounding::set_front_walk_floor(std::env::var("EO_PROBE_WALK_FLOOR").ok().as_deref() == Some("1"));
    println!("front walk floor: {}", eo_street::grounding::front_walk_floor());
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = Arc::new(eo_data::City::load(&paths).unwrap());
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let sw = Arc::new(StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev.clone()), carpet_lift: lift }, BuildingIndex::new(rings)));
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let kc = KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
    let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    let (cx, cz) = pf.to_plan(lon, lat);
    let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
    let (mut gap, mut setback, mut probe_below, mut no_walk, mut contains, mut n) = (vec![], vec![], vec![], 0, 0, 0);
    let mut aprons = 0;
    let (mut worst, mut no_front): (Vec<(f64, String, [f64; 2], f64)>, Vec<(String, [f64; 2], Option<(f64, f64)>)>) = (vec![], vec![]);
    for b in 0..kc.records.len() {
        let rec = &kc.records[b];
        if kc.excluded.contains(&b) || !rec.polygon.iter().all(|p| (p.x - cx).abs() < half && (p.z - cz).abs() < half) {
            continue;
        }
        let (floor, _, front) = kit_floor(&kc, &sw, b as u32);
        let Some(e) = front else {
            // no street front: the floor is the lowest corner of the surface grade
            let c = rec.polygon.iter().fold([0.0, 0.0], |a, p| [a[0] + p.x, a[1] + p.z]);
            let c = [c[0] / rec.polygon.len() as f64, c[1] / rec.polygon.len() as f64];
            let near = (0..72).filter_map(|k| {
                let t = k as f64 * std::f64::consts::PI / 36.0;
                (1..120).find_map(|s| sw.walk_level_beside(c[0] + t.cos() * s as f64 * 0.25, c[1] + t.sin() * s as f64 * 0.25, None).map(|w| (s as f64 * 0.25, w)))
            }).min_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            no_front.push((rec.id.clone(), c, near.map(|(d, w)| (d, w - floor.y))));
            continue;
        };
        n += 1;
        let mid = [e.start[0] + e.u[0] * e.length * 0.5, e.start[1] + e.u[1] * e.length * 0.5];
        // inside the wall: is the house in the street pass's building index?
        if sw.buildings.contains(mid[0] - e.n[0] * 0.3, mid[1] - e.n[1] * 0.3) {
            contains += 1;
        }
        // out from the wall to the first point on a walk
        let mut d = 0.0;
        let mut walk = None;
        while d < 25.0 {
            if let Some(w) = sw.walk_level_beside(mid[0] + e.n[0] * d, mid[1] + e.n[1] * d, None) {
                walk = Some(w);
                break;
            }
            d += 0.1;
        }
        let Some(w) = walk else {
            no_walk += 1;
            continue;
        };
        setback.push(d);
        gap.push(w - floor.y);
        worst.push((w - floor.y, rec.id.clone(), mid, d));
        if eo_render::kit::footprint_slab(&rec.polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>()).is_some() {
            aprons += 1;
        }
        if let Some((nx, nz)) = std::env::var("EO_PROBE_NEAR").ok().and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.parse::<f64>().ok()?, b.parse::<f64>().ok()?)))) {
            if ((mid[0] - nx).powi(2) + (mid[1] - nz).powi(2)).sqrt() < 12.0 {
                println!("  near: {} front mid ({:.1}, {:.1}) floor {:.3} walk {:.3} apron {}", rec.id, mid[0], mid[1], floor.y, w, eo_render::kit::footprint_slab(&rec.polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>()).map(|a| format!("{:?}", a.iter().map(|q| [(q[0] * 100.0).round() / 100.0, (q[1] * 100.0).round() / 100.0]).collect::<Vec<_>>())).unwrap_or("none".into()));
            }
        }
        if std::env::var("EO_PROBE_TRACE").ok().as_deref() == Some(rec.id.as_str()) {
            // the drawn surface along the wall's normal, from the wall out past the walk
            let mut t = 0.1;
            while t < d + 2.0 {
                let (x, z) = (mid[0] + e.n[0] * t, mid[1] + e.n[1] * t);
                println!("    trace {t:4.1} m: surface {:7.3}  walk {:?}  carpet {:7.3}  in building {}", sw.surface_at(x, z, Some(e.n)), sw.walk_level_beside(x, z, None).map(|v| (v * 1000.0).round() / 1000.0), sw.ground(x, z), sw.buildings.contains(x, z));
                t += 0.2;
            }
            for q in &rec.polygon {
                let (dx, dz) = (q.x - e.start[0], q.z - e.start[1]);
                println!("    ring point: along {:6.2}  out {:6.2}", dx * e.u[0] + dz * e.u[1], dx * e.n[0] + dz * e.n[1]);
            }
            for t in [0.05, 0.25, 0.5, 0.75, 0.95] {
                let (x, z) = (e.start[0] + e.u[0] * e.length * t, e.start[1] + e.u[1] * e.length * t);
                let out = (0..40).map(|k| k as f64 * 0.1).find(|o| !sw.buildings.contains(x + e.n[0] * o, z + e.n[1] * o)).unwrap_or(9.9);
                println!("    station {t:.2}: street index building ends {out:.1} m out");
            }
            println!("    floor {:.3}, front edge n ({:.3}, {:.3}) length {:.1}", floor.y, e.n[0], e.n[1], e.length);
        }
        let probes = sw.front_probes(&e);
        let mean = probes.iter().map(|p| p.1).sum::<f64>() / probes.len() as f64;
        probe_below.push(w - mean);
    }
    // EO_PROBE_AT=x,z: the kit building standing there, its front, floor and apron
    if let Some((ax, az)) = std::env::var("EO_PROBE_AT").ok().and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.parse::<f64>().ok()?, b.parse::<f64>().ok()?)))) {
        for b in 0..kc.records.len() {
            let rec = &kc.records[b];
            let ring: Vec<eo_kit::frame::P2> = rec.polygon.clone();
            if rec.polygon.len() < 3 || !eo_kit::frame::point_in_polygon(ax, az, &ring) {
                continue;
            }
            let (floor, f, front) = kit_floor(&kc, &sw, b as u32);
            let r: Vec<[f64; 2]> = rec.polygon.iter().map(|p| [p.x, p.z]).collect();
            println!("  at: {} excluded {} floor {:.3} (from front {}) skirt bottom {:.3}", rec.id, kc.excluded.contains(&b), floor.y, floor.from_front, f.bottom_y);
            match front {
                Some(e) => {
                    println!("    front start ({:.2}, {:.2}) n ({:.3}, {:.3}) length {:.2}; apron {:?}", e.start[0], e.start[1], e.n[0], e.n[1], e.length, eo_render::kit::footprint_slab(&r).map(|a| a.len()));
                    for q in &r {
                        let (dx, dz) = (q[0] - e.start[0], q[1] - e.start[1]);
                        println!("    ring point: along {:6.2}  out {:6.2}", dx * e.u[0] + dz * e.u[1], dx * e.n[0] + dz * e.n[1]);
                    }
                }
                None => println!("    no street front"),
            }
        }
    }
    // EO_PROBE_LINE=x0,z0,x1,z1: the drawn surface along a line (every 0.1 m)
    if let Some(v) = std::env::var("EO_PROBE_LINE").ok() {
        let q: Vec<f64> = v.split(',').filter_map(|t| t.parse().ok()).collect();
        if q.len() == 4 {
            let l = ((q[2] - q[0]).powi(2) + (q[3] - q[1]).powi(2)).sqrt();
            let steps = (l / 0.1) as usize;
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let (x, z) = (q[0] + (q[2] - q[0]) * t, q[1] + (q[3] - q[1]) * t);
                println!("    line {:5.2} m ({x:.2}, {z:.2}): paved {:?}  layer {:?}  carpet {:.3}  in building {}", t * l, sw.paved_at(x, z).map(|y| (y * 1000.0).round() / 1000.0), sw.paved_layer_at(x, z), sw.ground(x, z), sw.buildings.contains(x, z));
            }
        }
    }
    println!("{n} kit houses with a street front within {half} m of ({lat}, {lon}); {contains} found in the street pass's building index; {no_walk} with no walk within 25 m");
    let show = |name: &str, v: &[f64]| {
        if !v.is_empty() {
            println!("  {name:44} p10 {:6.2}  p50 {:6.2}  p90 {:6.2}  max {:6.2}", pct(v, 10.0), pct(v, 50.0), pct(v, 90.0), pct(v, 100.0));
        }
    };
    println!("  street-front houses more than 5 cm below their walk: {} of {}", gap.iter().filter(|g| **g > 0.05).count(), gap.len());
    show("wall to the walk's outer edge (m)", &setback);
    show("walk level minus the floor (m)", &gap);
    show("walk level minus the probes' surface (m)", &probe_below);
    println!("  frontage reach (street options): {} m; foundation slabs drawn by --front-walk-floor: {aprons}", sw.o.frontage_reach);
    worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    for (g, id, m, d) in worst.iter().take(8) {
        println!("  sunk {g:5.2} m  {id}  front mid ({:.1}, {:.1})  wall to walk {d:.1} m", m[0], m[1]);
    }
    println!("{} houses without a street front (floor = lowest corner):", no_front.len());
    for (id, c, near) in &no_front {
        match near {
            Some((d, g)) => println!("  {id}  centre ({:.1}, {:.1})  nearest walk {d:.1} m, walk minus floor {g:5.2} m", c[0], c[1]),
            None => println!("  {id}  centre ({:.1}, {:.1})  no walk within 30 m", c[0], c[1]),
        }
    }
}
