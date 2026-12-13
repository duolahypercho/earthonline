//! PR1/PR2 check for `--standpipes-from-facades`: the walk's free-standing `standpipe` items
//! against the height of the building each stands in front of.
//!
//!   cargo run --release -p eo-props --example standpipes -- [--at LAT,LON,RADIUS_M] [--json out.json]
//!
//! A standpipe system (and so a fire department connection) is required where the highest floor
//! is more than 30 ft (9.14 m) above fire department access (California Fire Code 2022
//! 905.3.1). Each walk standpipe is matched to the nearest building footprint edge within 12 m;
//! its height is the record's. A building under 9.14 m + one storey (3.5 m, the kit's storey)
//! has no floor that high, so a connection in front of it has no system behind it. The default
//! disc is the Ferry Building corridor (300 m round 37.7952, -122.3940); `--at 0,0,0` the city.
fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
    ((p[0] - a[0] - t * dx).powi(2) + (p[1] - a[1] - t * dz).powi(2)).sqrt()
}

/// The height above which a building has a floor more than 30 ft over the street: 9.14 m plus a
/// storey of 3.5 m (eo-kit's storey height), approximate.
const NEEDS_STANDPIPE_M: f64 = 9.144 + 3.5;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let at: Vec<f64> = opt("--at").unwrap_or_else(|| "37.7952,-122.3940,300".into()).split(',').map(|s| s.parse().unwrap()).collect();
    eo_props::props_v2::set_street_props_v2(true);
    // the play look's furniture switches (as the inventory example's --play)
    eo_props::furniture::set_surveyed_first(true);
    eo_props::basins::set_tree_basins(true);
    eo_props::overhead::set_one_cabinet(true);
    eo_props::wall_meter::set_enabled(true);
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let geo = eo_data::geo::GeoFrame::of_city(&city.meta);
    let whole = at[2] <= 0.0;
    let c = geo.plan_xz(at[0], at[1]);
    let r2 = at[2] * at[2];
    let near = |x: f64, z: f64| whole || (x - c[0]).powi(2) + (z - c[1]).powi(2) <= r2;
    // building edges in 25 m cells
    let cell = 25.0;
    let mut grid: std::collections::HashMap<(i32, i32), Vec<(usize, [f64; 2], [f64; 2])>> = Default::default();
    for (bi, b) in city.buildings.iter().enumerate() {
        let r = &b.ring;
        for i in 0..r.len() {
            let (a, q) = ([r[i][0] as f64, r[i][1] as f64], [r[(i + 1) % r.len()][0] as f64, r[(i + 1) % r.len()][1] as f64]);
            let (x0, x1) = ((a[0].min(q[0]) / cell).floor() as i32, (a[0].max(q[0]) / cell).floor() as i32);
            let (z0, z1) = ((a[1].min(q[1]) / cell).floor() as i32, (a[1].max(q[1]) / cell).floor() as i32);
            for gx in x0..=x1 {
                for gz in z0..=z1 {
                    grid.entry((gx, gz)).or_default().push((bi, a, q));
                }
            }
        }
    }
    let w = eo_props::load_world(&paths).unwrap();
    w.install_furniture(&city.buildings).unwrap();
    let plan = &w.street.plan;
    let f = w.furniture().clone();
    let mut items = vec![];
    for (ei, e) in plan.entries.iter().enumerate() {
        if !e.points.iter().any(|p| near(p[0], p[1])) {
            continue;
        }
        let fe = f.entry(&w, ei);
        for it in &fe.items {
            if f.kind_id(it.kind) != "standpipe" || !near(it.x, it.z) {
                continue;
            }
            let p = [it.x, it.z];
            let (gx, gz) = ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32);
            let mut best: Option<(usize, f64)> = None;
            for dx in -1..=1 {
                for dz in -1..=1 {
                    for &(bi, a, q) in grid.get(&(gx + dx, gz + dz)).map(Vec::as_slice).unwrap_or(&[]) {
                        let d = seg_dist(p, a, q);
                        if d <= 12.0 && best.is_none_or(|b| d < b.1) {
                            best = Some((bi, d));
                        }
                    }
                }
            }
            let ll = geo.lat_lon(it.x, it.z);
            let (h, d) = best.map(|(bi, d)| (Some(city.buildings[bi].height as f64), Some(d))).unwrap_or((None, None));
            items.push(serde_json::json!({ "x": it.x, "z": it.z, "lat": ll.0, "lon": ll.1, "yaw": it.rotation, "phase": it.phase.name(), "building_height_m": h, "building_distance_m": d }));
        }
    }
    let hs: Vec<f64> = items.iter().filter_map(|i| i["building_height_m"].as_f64()).collect();
    let low = hs.iter().filter(|&&h| h < NEEDS_STANDPIPE_M).count();
    let out = serde_json::json!({
        "what": "walk standpipe items vs the height of the building behind them (eo-props examples/standpipes.rs)",
        "disc": { "lat": at[0], "lon": at[1], "radius_m": at[2], "whole_city": whole },
        "needs_standpipe_height_m": NEEDS_STANDPIPE_M,
        "walk_standpipes": items.len(),
        "with_a_building_within_12_m": hs.len(),
        "in_front_of_buildings_too_low_to_need_one": low,
        "items": items,
    });
    if let Some(p) = opt("--json") {
        std::fs::write(&p, serde_json::to_string_pretty(&out).unwrap()).unwrap();
    }
    let mut head = out.clone();
    head.as_object_mut().unwrap().remove("items");
    println!("{}", serde_json::to_string_pretty(&head).unwrap());
}
