//! Every fault the closed-surface test counts under `--streetscape`, listed one by one: the
//! same sample (every 20th street tile), the same probes (7 across each kept span's
//! carriageway, the middle of each footway) and the same rules as
//! `surface::streetscape_surface_is_closed_zero_fights_and_populates_semantics`, run on
//! several threads, with the drawn triangles under each fight named by layer, `eo-streetscape`
//! surface kind and semantic flags, so a fault can be traced to the part of the creator that
//! drew it.
//!
//! ```sh
//! cargo run --release -p eo-street --example surface_faults -- [--threads=N] [--step=20] [--no-<switch>] > faults.txt
//! ```
//!
//! It also says how far each ground marking's corners stand over the carriageway under them
//! (`paint float`): the paint-over lift raises a paint triangle whole, so its corners may stand
//! clear of the asphalt by up to the lift.

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain, TileMesh};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[path = "street_scan.rs"]
#[allow(dead_code)]
mod street_scan;

/// A carriageway this far under or over a marking's corner is another level's, not the paving
/// it is painted on (the adapter's `MARKING_LEVEL_BAND_M`), metres.
const PAINT_LEVEL_BAND_M: f64 = 1.5;
/// A marking triangle whose normal's |y| is under this stands (a post, not paint): cos 25 deg,
/// past the steepest SF street grade (31.5 %, 17.5 deg) with margin.
const PAINT_FLAT_NY: f64 = 0.906;
/// The paint-float histogram's upper bounds, metres (the last bucket is everything past 0.12 m,
/// the paint-over lift's cap).
const PAINT_FLOAT_BOUNDS_M: [f64; 5] = [0.005, 0.02, 0.05, 0.12, f64::INFINITY];

/// For each ground marking corner over the carriageway in `m`: how far it stands over the
/// highest carriageway within `PAINT_LEVEL_BAND_M` under it (negative: under the asphalt).
fn paint_floats(m: &TileMesh) -> Vec<(f64, [f64; 3], u8, u32)> {
    let tri = |t: usize| [m.indices[3 * t], m.indices[3 * t + 1], m.indices[3 * t + 2]].map(|i| m.positions[i as usize].map(|v| v as f64));
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (t, layer) in m.layers.iter().enumerate() {
        if *layer != Layer::Carriageway {
            continue;
        }
        let p = tri(t);
        let (x0, x1) = (p[0][0].min(p[1][0]).min(p[2][0]), p[0][0].max(p[1][0]).max(p[2][0]));
        let (z0, z1) = (p[0][2].min(p[1][2]).min(p[2][2]), p[0][2].max(p[1][2]).max(p[2][2]));
        for gx in (x0 / 2.0).floor() as i32..=(x1 / 2.0).floor() as i32 {
            for gz in (z0 / 2.0).floor() as i32..=(z1 / 2.0).floor() as i32 {
                grid.entry((gx, gz)).or_default().push(t);
            }
        }
    }
    let height = |p: &[[f64; 3]; 3], x: f64, z: f64| -> Option<f64> {
        let det = (p[1][2] - p[2][2]) * (p[0][0] - p[2][0]) + (p[2][0] - p[1][0]) * (p[0][2] - p[2][2]);
        if det.abs() < 1e-12 {
            return None;
        }
        let wa = ((p[1][2] - p[2][2]) * (x - p[2][0]) + (p[2][0] - p[1][0]) * (z - p[2][2])) / det;
        let wb = ((p[2][2] - p[0][2]) * (x - p[2][0]) + (p[0][0] - p[2][0]) * (z - p[2][2])) / det;
        let wc = 1.0 - wa - wb;
        (wa >= -1e-6 && wb >= -1e-6 && wc >= -1e-6).then(|| wa * p[0][1] + wb * p[1][1] + wc * p[2][1])
    };
    let mut out = Vec::new();
    for (t, layer) in m.layers.iter().enumerate() {
        if *layer != Layer::Marking {
            continue;
        }
        // paint lies flat: the marking layer's standing hardware (delineator posts and the like)
        // is not paint, so a triangle whose normal leans past `PAINT_FLAT_NY` is left out
        let p = tri(t);
        let (u, w) = ([p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]], [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]]);
        let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
        let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if nl < 1e-12 || (n[1] / nl).abs() < PAINT_FLAT_NY {
            continue;
        }
        for v in p {
            let Some(list) = grid.get(&((v[0] / 2.0).floor() as i32, (v[2] / 2.0).floor() as i32)) else { continue };
            let under = list
                .iter()
                .filter_map(|&c| height(&tri(c), v[0], v[2]))
                .filter(|h| (h - v[1]).abs() <= PAINT_LEVEL_BAND_M)
                .reduce(f64::max);
            if let Some(h) = under {
                let i0 = m.indices[3 * t] as usize;
                let (sk, fl) = m.semantics.get(i0).map_or((255, 0), |s| (s.surface_kind, s.flags));
                out.push((v[1] - h, v, sk, fl));
            }
        }
    }
    out
}

/// Two surfaces closer than this at one probe are one surface's shared edge (the test's rule), m.
const SHARED_EDGE_M: f64 = 0.0005;
/// Two surfaces farther apart than this depth-sort cleanly at street range (the test's rule), m.
const FIGHT_MAX_M: f64 = 0.008;

/// The walkable triangles of `m` over (x, z): (height, layer, surface kind, flags).
fn covering(m: &TileMesh, x: f64, z: f64) -> Vec<(f64, Layer, u8, u32)> {
    let mut out = Vec::new();
    for (t, layer) in m.layers.iter().enumerate() {
        if !layer.walkable() {
            continue;
        }
        let ix = [m.indices[3 * t], m.indices[3 * t + 1], m.indices[3 * t + 2]].map(|i| i as usize);
        let [a, b, c] = ix.map(|i| m.positions[i]);
        let (ax, az, bx, bz, cx, cz) = (a[0] as f64, a[2] as f64, b[0] as f64, b[2] as f64, c[0] as f64, c[2] as f64);
        let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
        if det.abs() < 1e-12 {
            continue;
        }
        let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
        let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
        let wc = 1.0 - wa - wb;
        if wa < -1e-6 || wb < -1e-6 || wc < -1e-6 {
            continue;
        }
        let h = wa * a[1] as f64 + wb * b[1] as f64 + wc * c[1] as f64;
        let (sk, fl) = m.semantics.get(ix[0]).map_or((255, 0), |s| (s.surface_kind, s.flags));
        out.push((h, *layer, sk, fl));
    }
    out
}

/// Rings round a hole searched for paving, metres: a hole whose street is drawn a little
/// narrower or off the plan's line finds paving within a metre; a street the creator does
/// not draw finds none.
const HOLE_SEARCH_RADII_M: [f64; 6] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];

/// The smallest of `HOLE_SEARCH_RADII_M` at which any of 8 points round `p` is paved.
fn paving_within(w: &StreetWorld, p: [f64; 2]) -> Option<f64> {
    HOLE_SEARCH_RADII_M.into_iter().find(|&r| {
        (0..8).any(|q| {
            let a = q as f64 * std::f64::consts::FRAC_PI_4;
            !w.paved_heights(p[0] + r * a.cos(), p[1] + r * a.sin()).is_empty()
        })
    })
}

fn main() {
    street_scan::streetscape_switches(true);
    println!("{}", street_scan::switch_line(false, None));
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str| args.iter().find_map(|a| a.strip_prefix(k)).and_then(|s| s.parse::<usize>().ok());
    let threads = arg("--threads=").unwrap_or(6).max(1);
    let step = arg("--step=").unwrap_or(20).max(1);
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let mut o = StreetOptions::load().unwrap();
    o.streetscape = true;
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));
    let keys: Vec<_> = w.tile_keys().into_iter().step_by(step).collect();
    let next = Mutex::new(0usize);
    // (probes, holes, fights, walk probes, walk holes) and the fault lines
    let totals = Mutex::new([0usize; 5]);
    let lines = Mutex::new(Vec::<String>::new());
    let floats = Mutex::new(Vec::<(f64, [f64; 3], u8, u32)>::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let ki = {
                    let mut n = next.lock().unwrap();
                    let i = *n;
                    *n += 1;
                    i
                };
                let Some(k) = keys.get(ki).copied() else { break };
                floats.lock().unwrap().extend(paint_floats(&w.cached_mesh(k)));
                let refs = w.tiles[&k].clone();
                let mut t = [0usize; 5];
                let mut out = Vec::new();
                for (ei, i) in refs.spans {
                    let (ei, i) = (ei as usize, i as usize);
                    let e = &w.plan.entries[ei];
                    let g = &w.geoms[ei];
                    let s = (g.stations[i].s + g.stations[i + 1].s) / 2.0;
                    if s < e.s0() + 1.0 || s > e.s1() - 1.0 || e.in_yield_span(s) {
                        continue;
                    }
                    let f = e.frame(s, false);
                    let name = &w.city.segments[e.road].street_name;
                    let hw = &w.city.segments[e.road].highway;
                    for kk in -3..=3 {
                        let p = f.at(e.half * 0.9 * kk as f64 / 3.0);
                        t[0] += 1;
                        let mut hs = w.paved_heights(p[0], p[1]);
                        if hs.is_empty() {
                            t[1] += 1;
                            let near = paving_within(&w, p);
                            let near = near.map_or("none within 8 m".to_string(), |r| format!("paving within {r} m"));
                            out.push(format!("hole tile {k:?} at {:.2},{:.2} entry {ei} '{name}' {hw} u {:.2} of half {:.2}; {near}", p[0], p[1], e.half * 0.9 * kk as f64 / 3.0, e.half));
                            continue;
                        }
                        hs.sort_by(|x, y| x.partial_cmp(y).unwrap());
                        if hs.windows(2).any(|q| q[1] - q[0] > SHARED_EDGE_M && q[1] - q[0] < FIGHT_MAX_M) {
                            t[2] += 1;
                            let pk = eo_street::tile_key(p[0], p[1]);
                            let cov = covering(&w.cached_mesh(pk), p[0], p[1]);
                            let desc: Vec<String> = cov.iter().map(|(h, l, sk, fl)| format!("{h:.4} {l:?} kind {sk} flags {fl}")).collect();
                            out.push(format!("fight tile {k:?} at {:.3},{:.3} entry {ei} '{name}' {hw}: {}", p[0], p[1], desc.join(" | ")));
                        }
                    }
                    for (kk, side) in [(0usize, 1.0f64), (1, -1.0)] {
                        let walk = e.walks[kk];
                        if walk < w.o.min_sidewalk_width || e.walk_yield_spans[kk].iter().any(|sp| s >= sp[0] && s <= sp[1]) {
                            continue;
                        }
                        let p = f.at(side * (e.half + walk * 0.5));
                        t[3] += 1;
                        if w.paved_heights(p[0], p[1]).is_empty() {
                            t[4] += 1;
                            out.push(format!("walk-hole tile {k:?} at {:.2},{:.2} entry {ei} '{name}' {hw} side {kk} walk {walk:.2}", p[0], p[1]));
                        }
                    }
                }
                let mut tt = totals.lock().unwrap();
                for (a, b) in tt.iter_mut().zip(t) {
                    *a += b;
                }
                lines.lock().unwrap().extend(out);
            });
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    for l in &lines {
        println!("{l}");
    }
    let mut fl_at = floats.into_inner().unwrap();
    fl_at.sort_by(|a, b| a.0.total_cmp(&b.0));
    // `--float-examples=N`: N marking corners standing over 0.12 m, spread through the list,
    // with the marking's surface kind and flags
    if let Some(n) = arg("--float-examples=") {
        let high: Vec<_> = fl_at.iter().filter(|f| f.0 > 0.12).collect();
        for k in 0..n.min(high.len()) {
            let (f, v, sk, flags) = high[k * high.len() / n.min(high.len()).max(1)];
            println!("paint-float {f:.3} m at {:.2},{:.2} y {:.2} tile {:?} kind {sk} flags {flags}", v[0], v[2], v[1], eo_street::tile_key(v[0], v[2]));
        }
    }
    let fl: Vec<f64> = fl_at.iter().map(|f| f.0).collect();
    let mut lo = f64::NEG_INFINITY;
    let mut buckets = vec![format!("under the asphalt {}", fl.iter().filter(|&&f| f < 0.0).count())];
    for hi in PAINT_FLOAT_BOUNDS_M {
        let n = fl.iter().filter(|&&f| f >= lo.max(0.0) && f < hi).count();
        buckets.push(format!("{}-{} m {n}", lo.max(0.0), hi));
        lo = hi;
    }
    let pct = |q: f64| fl.get(((fl.len() as f64 - 1.0) * q).round() as usize).copied().unwrap_or(f64::NAN);
    println!(
        "paint float: {} marking corners over the carriageway; {}; p50 {:.4} p99 {:.4} max {:.4} m",
        fl.len(),
        buckets.join(", "),
        pct(0.5),
        pct(0.99),
        pct(1.0)
    );
    let t = totals.into_inner().unwrap();
    println!(
        "--streetscape {} tiles: probes {}, holes {}, fights {}; walk probes {}, walk holes {}",
        keys.len(),
        t[0],
        t[1],
        t[2],
        t[3],
        t[4]
    );
}
