//! Which ground ways the street plan draws but the global creator's Phase I topology holds no
//! corridor for (`--streetscape` draws nothing there), counted by highway class and listed by
//! drawn length: the "street missing in the creator" faults, one line a way.
//!
//! ```sh
//! cargo run --release -p eo-street --example streetscape_dropped_ways > dropped.txt
//! ```

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

fn main() {
    eo_street::options::set_streetscape(true);
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let mut o = StreetOptions::load().unwrap();
    o.streetscape = true;
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));
    // as eo-app builds it: with the city's buildings
    w.prebuild_streetscape_topology(Some(&city));
    let Some((topo, source)) = w.streetscape_topology() else {
        eprintln!("no topology");
        return;
    };
    let norm = |s: &str| s.strip_prefix("sf-street-").unwrap_or(s).split(':').next().unwrap_or("").to_string();
    let in_corridors: HashSet<String> = topo.network.corridors.iter().flat_map(|c| c.source_way_ids.iter().map(|s| norm(s))).collect();
    let in_source: HashSet<String> = source.ways.iter().map(|wy| norm(&wy.id)).collect();
    // drawn length of each ground way in the street plan
    let mut plan_len: HashMap<String, (f64, String, String, [f64; 2])> = HashMap::new();
    for e in &w.plan.entries {
        let seg = &w.city.segments[e.road];
        if e.structure_leg.is_some() || seg.separated {
            continue;
        }
        let Some(sid) = seg.street_id.as_deref() else { continue };
        let id = norm(sid);
        if id.is_empty() {
            continue;
        }
        let slot = plan_len.entry(id).or_insert((0.0, seg.street_name.clone(), seg.highway.clone(), e.points[0]));
        slot.0 += e.length;
    }
    let mut by_class: BTreeMap<String, (usize, f64, usize, f64)> = BTreeMap::new();
    let mut missing: Vec<(f64, String, String, String, bool, [f64; 2])> = Vec::new();
    for (id, (len, name, hw, at)) in &plan_len {
        let c = by_class.entry(hw.clone()).or_default();
        c.0 += 1;
        c.1 += len;
        if !in_corridors.contains(id) {
            c.2 += 1;
            c.3 += len;
            missing.push((*len, id.clone(), name.clone(), hw.clone(), in_source.contains(id), *at));
        }
    }
    println!("source ways {}, corridors {}, ways in corridors {}", source.ways.len(), topo.network.corridors.len(), in_corridors.len());
    // `--ids=a,b`: the corridors holding these ways, with how far each corridor's centreline
    // runs from the way's own points (a way folded into another corridor is held far off)
    if let Some(ids) = std::env::args().find_map(|a| a.strip_prefix("--ids=").map(str::to_string)) {
        for id in ids.split(',') {
            let way = source.ways.iter().find(|wy| norm(&wy.id) == id);
            for (ci, c) in topo.network.corridors.iter().enumerate() {
                if !c.source_way_ids.iter().any(|s| norm(s) == id) {
                    continue;
                }
                let off = way.map(|wy| {
                    wy.points
                        .iter()
                        .map(|&p| {
                            eo_streetscape::geom2d::project_point_to_polyline(p, &c.points).map_or(f64::INFINITY, |r| r.2)
                        })
                        .fold(0.0f64, f64::max)
                });
                let len: f64 = c.points.windows(2).map(|q| (q[1][0] - q[0][0]).hypot(q[1][1] - q[0][1])).sum();
                let mut tiles: Vec<_> = topo.tile_corridors.iter().filter(|(_, v)| v.contains(&ci)).map(|(k, _)| *k).collect();
                tiles.sort();
                println!("  corridor {ci} in tiles {tiles:?}, clusters {} -> {}, section half {:.2}+{:.2}", c.start_cluster, c.end_cluster, topo.sections[ci].carriage_left_m, topo.sections[ci].carriage_right_m);
                println!(
                    "way {id}: corridor {ci} '{}' {} level {} ways {:?} centreline {:.0} m, way points up to {:.1} m off it",
                    c.name,
                    c.highway,
                    c.level_id,
                    c.source_way_ids,
                    len,
                    off.unwrap_or(f64::NAN)
                );
            }
        }
    }
    println!("{:<16} {:>6} {:>10} {:>8} {:>10}", "highway", "ways", "km", "missing", "km missing");
    for (hw, (n, l, m, ml)) in &by_class {
        println!("{hw:<16} {n:>6} {:>10.2} {m:>8} {:>10.2}", l / 1000.0, ml / 1000.0);
    }
    missing.sort_by(|a, b| b.0.total_cmp(&a.0));
    // `--all`: every missing way, else the 80 longest
    let shown = if std::env::args().any(|a| a == "--all") { missing.len() } else { 80 };
    for (len, id, name, hw, src, at) in missing.iter().take(shown) {
        println!("missing {id} '{name}' {hw} {len:.0} m, in source {src}, at {:.0},{:.0}", at[0], at[1]);
    }
}
