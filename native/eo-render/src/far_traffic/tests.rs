use super::*;
use eo_structures::{StructureOptions, StructureWorld};
use std::collections::BTreeMap;

/// A two-way street drives on the right, a one-way street only its own way.
#[test]
fn far_traffic_drives_on_the_right() {
    let north = [[0.0, 0.0], [0.0, -100.0]];
    let mut out = vec![];
    road_lanes(&north, "no", None, "residential", &|_, _| Some(0.0), false, 0.0, &mut out);
    assert_eq!(out.len(), 2);
    for l in &out {
        let (a, b) = (l.points[0], l.points[1]);
        assert_eq!(a[0] > 0.0, b[2] < a[2], "{:?}", l.points);
    }
    out.clear();
    road_lanes(&north, "decreasing", Some(3.0), "secondary", &|_, _| Some(0.0), false, 0.0, &mut out);
    assert_eq!(out.len(), 3);
    assert!(out.iter().all(|l| l.points[1][2] > l.points[0][2]) && (out.iter().map(|l| l.peak_vph).sum::<f32>() - 600.0).abs() < 0.1);
    out.clear();
    road_lanes(&north, "no", None, "footway", &|_, _| Some(0.0), false, 0.0, &mut out);
    assert!(out.is_empty());
}

/// Every far car light stands within 1 m of a drawn road surface and none is over water
/// without a deck, over the whole city's roads, bridges, ramps and viaducts.
#[test]
#[ignore = "a two-minute census over the whole city's structures: run with --ignored"]
fn far_car_lights_stand_on_the_drawn_road() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let streets = eo_props::load_street_world(&paths).unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let js = eo_landmarks::LandmarksJs::get();
    let st = StructureWorld::build(&streets, &city, &ca, js, StructureOptions::default()).unwrap();
    let grid = eo_data::ElevationGrid::load(&paths).unwrap();
    let ground = |x: f64, z: f64| grid.ground(x, z);
    let sea = js.sea_level_y;
    let lift = city.meta.street_design.as_ref().and_then(|d| d.road_surface_lift).unwrap_or(0.0);
    let deck = |way: &str, x: f64, z: f64| st.deck_surface_at(way, x, z).map(|d| d.0);
    let roads = Roads { segments: &streets.city.segments, ground: &ground, sea, lift, deck: &deck };
    let after = lanes(&roads);
    // as it was: the two bridges left out by name only, the corners alone, any level-1 deck,
    // and the ground under water too
    let mut before = vec![];
    bridge_lanes(&ground, &mut before);
    let bridges = before.len();
    let mut names: Vec<(usize, String)> = vec![];
    for g in &streets.city.segments {
        if BRIDGES.contains(&g.street_name.as_str()) {
            continue;
        }
        let y = |x: f64, z: f64| if g.separated { st.deck_at(x, z, 1).map(|d| d.y) } else { Some(ground(x, z) + lift) };
        let from = before.len();
        road_lanes(&g.points, &g.oneway, g.lanes, &g.highway, &y, g.separated, 0.0, &mut before);
        names.extend((from..before.len()).map(|i| (i, g.street_name.clone())));
    }
    let name_of: BTreeMap<usize, String> = names.into_iter().collect();
    // every metre a car's lamps pass, as the shader carries them (straight between samples)
    let along = |p: [f64; 3], a: [f64; 2], b: [f64; 2]| {
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let t = (((p[0] - a[0]) * dx + (p[2] - a[1]) * dz) / (dx * dx + dz * dz).max(1e-9)).clamp(0.0, 1.0);
        (p[0] - a[0] - dx * t).hypot(p[2] - a[1] - dz * t)
    };
    let judge = |lanes: &[FarLane], step: f64, old: bool| {
        let (mut all, mut off, mut wet) = (0u64, 0u64, 0u64);
        let mut by_name = BTreeMap::<String, u64>::new();
        for (i, l) in lanes.iter().enumerate() {
            let mut cum = vec![0.0];
            for w in l.points.windows(2) {
                cum.push(cum.last().unwrap() + (w[1][0] - w[0][0]).hypot(w[1][2] - w[0][2]));
            }
            let len = *cum.last().unwrap();
            let n = (len / step).ceil().max(1.0) as usize + 1;
            let at = |s: f64| {
                let k = cum.partition_point(|c| *c < s).clamp(1, l.points.len() - 1);
                let t = ((s - cum[k - 1]) / (cum[k] - cum[k - 1]).max(1e-9)).clamp(0.0, 1.0);
                [0, 1, 2].map(|c| l.points[k - 1][c] + (l.points[k][c] - l.points[k - 1][c]) * t)
            };
            let carried: Vec<[f64; 3]> = if old { (0..n).map(|j| at(len * j as f64 / (n - 1) as f64)).collect() } else { crate::far_cars::resample(&l.points).0 };
            for w in carried.windows(2) {
                let m = ((w[1][0] - w[0][0]).hypot(w[1][2] - w[0][2]) / 2.5).ceil().max(1.0) as usize;
                for j in 0..m {
                    let p = [0, 1, 2].map(|c| w[0][c] + (w[1][c] - w[0][c]) * j as f64 / m as f64);
                    all += 1;
                    if i < bridges {
                        continue; // the bridges' lanes are their decks' own tops
                    }
                    let mut surfaces: Vec<f64> = st.decks_at(p[0], p[2]).into_iter().map(|d| d.1.y).collect();
                    let g = ground(p[0], p[2]);
                    let dry = g > sea + DRY_M;
                    if dry {
                        surfaces.push(g + lift);
                    }
                    let bad = !surfaces.iter().any(|y| (p[1] - y).abs() <= 1.0);
                    let over_water = !dry && st.decks_at(p[0], p[2]).is_empty();
                    off += u64::from(bad);
                    wet += u64::from(over_water);
                    if bad && old {
                        *by_name.entry(name_of.get(&i).cloned().unwrap_or_default()).or_default() += 1;
                    }
                    if (bad || over_water) && !old {
                        let near = surfaces.iter().map(|y| p[1] - y).min_by(|a, b| a.abs().total_cmp(&b.abs()));
                        let seg = streets.city.segments.iter().filter(|s| l.deck == s.separated).min_by(|a, b| {
                            let d = |s: &eo_street::city::Segment| s.points.windows(2).map(|w| along(p, w[0], w[1])).fold(f64::MAX, f64::min);
                            d(a).total_cmp(&d(b))
                        });
                        let key = format!("{} [{}] deck={} dy={:.0?} g={:.1} at ({:.0},{:.0})", seg.map_or("", |s| &s.street_name), seg.map_or("", |s| &s.id), l.deck, near, g - sea, p[0], p[2]);
                        if by_name.len() < 400 { *by_name.entry(key).or_default() += 1; }
                    }
                }
            }
        }
        (all, off, wet, by_name)
    };
    let b = judge(&before, 20.0, true);
    let a = judge(&after, STEP_M, false);
    // was the mapped I-80 a second set over the bridge's own lanes? every 10 m of its ways
    let second = |name: &str| {
        let (mut on, mut total) = (0, 0);
        for g in streets.city.segments.iter().filter(|g| g.street_name == name) {
            for w in g.points.windows(2) {
                let n = ((w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]) / 10.0).ceil().max(1.0) as usize;
                for i in 0..n {
                    let p = [0, 1].map(|k| w[0][k] + (w[1][k] - w[0][k]) * i as f64 / n as f64);
                    total += 10;
                    on += 10 * u32::from(along_any(p, &before[..bridges], BRIDGE_REACH_M));
                }
            }
        }
        (on, total)
    };
    let mut worst: Vec<(u64, String)> = b.3.into_iter().map(|(n, c)| (c, n)).collect();
    worst.sort_by(|a, b| b.cmp(a));
    worst.truncate(12);
    let mut left: Vec<(u64, String)> = a.3.iter().map(|(n, c)| (*c, n.clone())).collect();
    left.sort_by(|a, b| b.cmp(a));
    left.truncate(100);
    let report = format!(
        "before: {} light places, {} more than 1 m off any road surface, {} over water with no deck\nafter: {} light places, {} off, {} over water\nI-80 (Dwight D. Eisenhower Highway): (metres along a bridge's own lanes, metres mapped) = {:?}\nworst before, by road: {:?}\nleft after: {:#?}\n",
        b.0, b.1, b.2, a.0, a.1, a.2, second("Dwight D. Eisenhower Highway"), worst, left
    );
    if let Ok(path) = std::env::var("EO_FAR_TRAFFIC_REPORT") {
        std::fs::write(path, &report).unwrap();
    }
    println!("{report}");
    assert_eq!((a.1, a.2), (0, 0), "{report}");
}
