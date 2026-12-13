//! What the near street level draws round a few points: per layer, the
//! triangles within the radius and their heights; the faces standing more
//! than `TALL_FACE_M` (with their layer and span); and the 1 m grid points
//! holding more than one walkable surface, or paving far over the drawn ground.
//!
//! ```sh
//! cargo run --release -p eo-street --example street_probe -- [--streetscape] [--r=20] x,z [x,z ...]
//! ```

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

#[path = "street_scan.rs"]
#[allow(dead_code)]
mod street_scan;

/// A face standing taller than this is listed (a kerb is 0.15 m).
const TALL_FACE_M: f64 = 0.5;
/// A triangle whose normal's y is under this stands as a face.
const FACE_NY: f64 = 0.3;
/// Two surfaces at one grid point closer than this are one surface's shared edge, not an
/// overlap (a pair of triangles meeting on the grid line), metres.
const SHARED_EDGE_M: f64 = 0.002;

fn main() {
    street_scan::streetscape_switches(street_scan::streetscape_arg());
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r: f64 = args.iter().find_map(|a| a.strip_prefix("--r=")).and_then(|s| s.parse().ok()).unwrap_or(20.0);
    // `--with-verge`: the banks count among the surfaces two of which may cover a point
    let with_verge = args.iter().any(|a| a == "--with-verge");
    let pts: Vec<[f64; 2]> = args
        .iter()
        .filter(|a| !a.starts_with("--"))
        .filter_map(|a| {
            let mut it = a.split(',').map(|s| s.trim().parse::<f64>());
            Some([it.next()?.ok()?, it.next()?.ok()?])
        })
        .collect();
    println!("{}", street_scan::switch_line(false, None));
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));
    street_scan::streetscape_topology(&w, &city);
    for p in pts {
        let key = eo_street::tile_key(p[0], p[1]);
        println!("\n=== ({:.1}, {:.1}) r {r} m, tile {key:?}; survey ground {:.2}, carpet {:.2}", p[0], p[1], w.ground(p[0], p[1]), w.carpet_y(p[0], p[1]));
        legacy_caps(&w, p);
        if args.iter().any(|a| a == "--cover") {
            covering(&w, p[0], p[1], with_verge);
        }
        if args.iter().any(|a| a == "--tris") {
            // every triangle of the point's tile with a corner within r
            let m = w.cached_mesh(key);
            for (t, l) in m.layers.iter().enumerate() {
                let v = [0, 1, 2].map(|q| m.positions[m.indices[3 * t + q] as usize].map(f64::from));
                if v.iter().all(|q| (q[0] - p[0]).hypot(q[2] - p[1]) > r) {
                    continue;
                }
                let sem = m.semantics.get(m.indices[3 * t] as usize).map(|s| s.surface_kind);
                println!(
                    "    tri {t} {l:?} kind {sem:?} {:?} kerb {:?}",
                    v.map(|q| [(q[0] * 100.0).round() / 100.0, (q[1] * 1000.0).round() / 1000.0, (q[2] * 100.0).round() / 100.0]),
                    [0, 1, 2].map(|q| m.kerb.get(m.indices[3 * t + q] as usize).map(|k| (k * 100.0).round() / 100.0))
                );
            }
        }
        if let Some(sw) = w.streetscape_tile(key) {
            // `--ways=a,b`: every corridor of this tile's solve holding one of these source ways,
            // with its trimmed centreline and carriageway area (a way drawn as nothing shows here)
            if let Some(ids) = args.iter().find_map(|a| a.strip_prefix("--ways=")) {
                for id in ids.split(',') {
                    let hits: Vec<usize> = (0..sw.network.corridors.len())
                        .filter(|&ci| sw.network.corridors[ci].source_way_ids.iter().any(|s| s.trim_start_matches(|ch: char| !ch.is_ascii_digit()) == id))
                        .collect();
                    println!("  way {id}: {} corridors of {} in the solve ({} trimmed)", hits.len(), sw.network.corridors.len(), sw.junctions.trimmed_corridors.len());
                    for ci in hits {
                        let c = &sw.network.corridors[ci];
                        let tc = sw.junctions.trimmed_corridors.iter().find(|t| t.corridor_idx == ci);
                        println!(
                            "    corridor {ci} clusters {} -> {}, {} points, length {:.1} m; trimmed {:?}",
                            c.start_cluster,
                            c.end_cluster,
                            c.points.len(),
                            c.length(),
                            tc.map(|t| (t.trim_start_m, t.trim_end_m, t.centerline.len(), t.all_carriageway_polygons().map(|q| eo_streetscape::geom2d::polygon_area(q).abs()).sum::<f64>()))
                        );
                    }
                }
            }
            for (ci, (c, tc)) in sw.network.corridors.iter().zip(&sw.junctions.trimmed_corridors).enumerate() {
                let Some((s_at, _, dist, _)) = eo_streetscape::geom2d::project_point_to_polyline(p, &tc.centerline) else { continue };
                if dist > r + 10.0 {
                    continue;
                }
                let sec = &sw.sections[ci];
                let prof = sw.heights.profiles.iter().find(|q| q.corridor_idx == ci);
                println!(
                    "  corridor {ci} '{}' {} {:?} level {} median {:.1} m: d {dist:.1} m, carriage {:.1}+{:.1}, kerb {}, walks {:.1}/{:.1}, datum {:?}",
                    c.name, c.highway, c.level_kind, c.level_id, c.divided_median_m, sec.carriage_left_m, sec.carriage_right_m, sec.has_kerb, sec.walk_left_m, sec.walk_right_m,
                    prof.map(|q| (q.datum_at_s(s_at) * 100.0).round() / 100.0)
                );
            }
            println!("  retaining walls within r: {}", sw.heights.retaining_walls.iter().filter(|rw| (rw.a_top[0] - p[0]).hypot(rw.a_top[2] - p[1]) < r).count());
        }
        let mut stats: std::collections::BTreeMap<String, (usize, f64, f64)> = Default::default();
        let mut faces = vec![];
        for dj in -1..=1 {
            for di in -1..=1 {
                let k = (key.0 + di, key.1 + dj);
                let m = w.cached_mesh(k);
                for (t, l) in m.layers.iter().enumerate() {
                    let v = [0, 1, 2].map(|q| m.positions[m.indices[3 * t + q] as usize].map(f64::from));
                    let c = [(v[0][0] + v[1][0] + v[2][0]) / 3.0, (v[0][2] + v[1][2] + v[2][2]) / 3.0];
                    if (c[0] - p[0]).hypot(c[1] - p[1]) > r {
                        continue;
                    }
                    let (lo, hi) = (v.iter().map(|q| q[1]).fold(f64::MAX, f64::min), v.iter().map(|q| q[1]).fold(f64::MIN, f64::max));
                    let e = stats.entry(format!("{l:?}")).or_insert((0, f64::MAX, f64::MIN));
                    e.0 += 1;
                    e.1 = e.1.min(lo);
                    e.2 = e.2.max(hi);
                    let ab = [v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]];
                    let ac = [v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2]];
                    let n = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
                    let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
                    if (n[1] / nl).abs() < FACE_NY && hi - lo > TALL_FACE_M {
                        let sem = m.semantics.get(m.indices[3 * t] as usize).map(|s| s.surface_kind).unwrap_or(255);
                        faces.push((hi - lo, *l, sem, c, lo, hi, k));
                    }
                }
            }
        }
        for (l, (n, lo, hi)) in &stats {
            println!("  {l:>12}: {n:>6} tris, y {lo:.2}..{hi:.2}");
        }
        faces.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("  faces over {TALL_FACE_M} m: {}", faces.len());
        for f in faces.iter().take(12) {
            println!("    {:.2} m {:?} (kind {}) at ({:.1}, {:.1}) y {:.2}..{:.2} tile {:?}", f.0, f.1, f.2, f.3[0], f.3[1], f.4, f.5, f.6);
        }
        let mut multi = 0;
        let mut floating = vec![];
        let step = 1.0;
        let n = (r / step) as i32;
        for j in -n..=n {
            for i in -n..=n {
                let (x, z) = (p[0] + i as f64 * step, p[1] + j as f64 * step);
                if (x - p[0]).hypot(z - p[1]) > r {
                    continue;
                }
                let ls: Vec<(f64, Layer)> = w.paved_layers(x, z).into_iter().filter(|(_, l)| *l != Layer::Ground && (with_verge || *l != Layer::Verge)).collect();
                // two surfaces apart by more than a shared edge's f32 crumbs (a triangle pair's
                // common edge on the grid line holds the point twice at one height)
                let spread = ls.iter().map(|q| q.0).fold(f64::MIN, f64::max) - ls.iter().map(|q| q.0).fold(f64::MAX, f64::min);
                if ls.len() > 1 && spread > SHARED_EDGE_M {
                    multi += 1;
                    if multi <= 8 {
                        println!("    multi at ({x:.1}, {z:.1}): {ls:?}");
                        if multi <= 3 {
                            covering(&w, x, z, with_verge);
                        }
                    }
                }
                if let Some(top) = ls.iter().map(|q| q.0).reduce(f64::max) {
                    let g = w.carpet_y(x, z).max(w.overlay_height(x, z).unwrap_or(f64::MIN));
                    if top - g > 1.0 {
                        floating.push((top - g, x, z));
                    }
                }
            }
        }
        floating.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("  grid points with 2+ paving: {multi}; paving > 1 m over the drawn ground: {} (worst {:?})", floating.len(), floating.first());
    }
}

/// Every walkable triangle of the 3 x 3 near meshes round (x, z) holding the
/// point: its tile, index, layer, the global creator's surface kind and flags
/// (under `--streetscape`), and its corners.
fn covering(w: &StreetWorld, x: f64, z: f64, with_verge: bool) {
    let key = eo_street::tile_key(x, z);
    for dj in -1..=1 {
        for di in -1..=1 {
            let k = (key.0 + di, key.1 + dj);
            let m = w.cached_mesh(k);
            for (t, l) in m.layers.iter().enumerate() {
                if !l.walkable() || *l == Layer::Ground || (!with_verge && *l == Layer::Verge) {
                    continue;
                }
                let v = [0, 1, 2].map(|q| m.positions[m.indices[3 * t + q] as usize].map(f64::from));
                let d = (v[1][2] - v[2][2]) * (v[0][0] - v[2][0]) + (v[2][0] - v[1][0]) * (v[0][2] - v[2][2]);
                if d.abs() < 1e-12 {
                    continue;
                }
                let a = ((v[1][2] - v[2][2]) * (x - v[2][0]) + (v[2][0] - v[1][0]) * (z - v[2][2])) / d;
                let b = ((v[2][2] - v[0][2]) * (x - v[2][0]) + (v[0][0] - v[2][0]) * (z - v[2][2])) / d;
                if a < -1e-6 || b < -1e-6 || 1.0 - a - b < -1e-6 {
                    continue;
                }
                let sem = m.semantics.get(m.indices[3 * t] as usize);
                println!(
                    "      tile {k:?} tri {t} {l:?} kind {:?} flags {:?} lane {:?} uv {:?} corners {:?}",
                    sem.map(|s| s.surface_kind),
                    sem.map(|s| s.flags),
                    sem.map(|s| s.lane_id),
                    sem.map(|s| s.uv),
                    v.map(|q| [(q[0] * 100.0).round() / 100.0, (q[1] * 1000.0).round() / 1000.0, (q[2] * 100.0).round() / 100.0])
                );
                println!(
                    "        carpet at the corners {:?}, survey {:?}, kerb {:?}",
                    v.map(|q| (w.carpet_y(q[0], q[2]) * 1000.0).round() / 1000.0),
                    v.map(|q| (w.ground(q[0], q[2]) * 1000.0).round() / 1000.0),
                    [0, 1, 2].map(|q| m.kerb.get(m.indices[3 * t + q] as usize).copied())
                );
            }
        }
    }
}

/// The default builder's runs and junctions that may hold the ground carpet
/// down at p (`terrain_cap`'s reach rules): a run's corridor (carriageway and
/// wider footway, plus a terrain cell), or a junction's disc (its widest
/// approach's trim plus half), with the survey at each.
fn legacy_caps(w: &StreetWorld, p: [f64; 2]) {
    println!("  terrain cap {:?}", w.terrain_cap(p[0], p[1]).map(|c| (c * 100.0).round() / 100.0));
    for e in &w.plan.entries {
        let reach = e.half + e.walks[0].max(e.walks[1]) + 8.0;
        let mut best = f64::MAX;
        let mut at = p;
        for q in e.points.windows(2) {
            let (dx, dz) = (q[1][0] - q[0][0], q[1][1] - q[0][1]);
            let l2 = (dx * dx + dz * dz).max(1e-12);
            let t = (((p[0] - q[0][0]) * dx + (p[1] - q[0][1]) * dz) / l2).clamp(0.0, 1.0);
            let c = [q[0][0] + dx * t, q[0][1] + dz * t];
            let d = (c[0] - p[0]).hypot(c[1] - p[1]);
            if d < best {
                best = d;
                at = c;
            }
        }
        if best < reach {
            println!("    run {} '{}' {} half {:.1} walks {:?}: {best:.1} m off, survey there {:.2}", e.id, w.city.segments[e.road].street_name, e.highway, e.half, e.walks, w.ground(at[0], at[1]));
        }
    }
    for n in &w.plan.nodes {
        let r = n.approaches.iter().map(|a| a.trim + a.half).fold(0.0, f64::max);
        let d = (n.position[0] - p[0]).hypot(n.position[1] - p[1]);
        if d <= r {
            let ends: Vec<String> = n
                .approaches
                .iter()
                .map(|a| {
                    let f = eo_street::plan::approach_end_frame(&w.plan.entries, a);
                    format!("{} {:.2}", w.plan.entries[a.entry].highway, w.ground(f.x, f.z))
                })
                .collect();
            println!("    junction {} at {:?} r {r:.1} ({d:.1} m off): approach ends {ends:?}", n.id, n.position);
        }
    }
}
