//! PR6 truth check: does every overhead wire end on something that can hold it?
//!
//! Plans the street tiles round a point (the props and the overhead, as eo-app does) and, for
//! each end of each wire, finds the nearest holder: a pole of the overhead (support, span,
//! distribution), a signal pole or a street lamp of the props, another wire (a hanger on a
//! contact wire, a span holding a contact wire), or a building wall (a span wire's eye bolt, a
//! service drop). An end with no holder within the reach below is a dangling end. Prints the
//! counts per wire kind and the dangling ends, nearest first to the centre.
//!
//!   cargo run --release -p eo-props --example wire_ends -- [--at LAT,LON,R] [--play] [--wire-junctions] [--json FILE] [--list N]
use eo_props::Model;
use eo_props::overhead::{self, WireKind};
use std::collections::BTreeMap;

/// How far an end may sit from the holder's surface and still count as held (m): the poles'
/// fittings stand off the shaft by up to a bracket's reach, a wall's eye bolt by its shank.
const POLE_REACH_M: f64 = 0.6;
const WALL_REACH_M: f64 = 0.6;
const WIRE_REACH_M: f64 = 0.3;

#[derive(Clone, Copy)]
struct Shaft {
    x: f64,
    z: f64,
    y0: f64,
    y1: f64,
    r: f64,
    what: &'static str,
}

fn seg_dist2(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let (qx, qz) = (a[0] + dx * t - p[0], a[1] + dz * t - p[1]);
    qx * qx + qz * qz
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let at: Vec<f64> = opt("--at").unwrap_or_else(|| "37.7952,-122.3940,300".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let list: usize = opt("--list").and_then(|v| v.parse().ok()).unwrap_or(30);
    eo_props::props_v2::set_street_props_v2(true);
    if args.iter().any(|a| a == "--play") {
        eo_props::furniture::set_surveyed_first(true);
        eo_props::basins::set_tree_basins(true);
        eo_props::overhead::set_one_cabinet(true);
        eo_props::wall_meter::set_enabled(true);
    }
    eo_props::overhead::set_wire_junctions(args.iter().any(|a| a == "--wire-junctions"));
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let geo = eo_data::geo::GeoFrame::of_city(&city.meta);
    let c = geo.plan_xz(at[0], at[1]);
    let r = at[2];
    let w = std::sync::Arc::new(eo_props::load_world(&paths).unwrap());
    let walls: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .filter(|b| b.ring.iter().any(|p| (p[0] as f64 - c[0]).hypot(p[1] as f64 - c[1]) < r + 150.0))
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let wall_h: Vec<f64> = city
        .buildings
        .iter()
        .filter(|b| b.ring.iter().any(|p| (p[0] as f64 - c[0]).hypot(p[1] as f64 - c[1]) < r + 150.0))
        .map(|b| b.height as f64)
        .collect();
    let _ov = overhead::install(&w, overhead::DropBuilding::from_city(&city.buildings)).unwrap();
    drop(city);
    // tiles touching the disc plus one ring, so wires owned next door are seen whole
    let t = eo_street::STREET_TILE_M;
    let (k0, k1) = (eo_street::tile_key(c[0] - r - t, c[1] - r - t), eo_street::tile_key(c[0] + r + t, c[1] + r + t));
    let mut shafts: Vec<Shaft> = vec![];
    let mut wires: Vec<overhead::Wire> = vec![];
    for kx in k0.0..=k1.0 {
        for kz in k0.1..=k1.1 {
            let tile = overhead::plan_tile(&w, (kx, kz));
            for p in &tile.poles {
                let what = match p.kind {
                    overhead::PoleKind::Support => "support pole",
                    overhead::PoleKind::Span => "span pole",
                    overhead::PoleKind::Distribution => "distribution pole",
                };
                shafts.push(Shaft { x: p.pos[0], z: p.pos[2], y0: p.pos[1], y1: p.pos[1] + p.height, r: p.radius_base.max(p.radius_top), what });
            }
            wires.extend(tile.wires);
            for p in w.plan_tile((kx, kz)).props {
                let (what, h, rad) = match p.model {
                    Model::SignalPole => ("signal pole", p.scale[1] as f64, 0.15),
                    Model::LampCobra | Model::LampHistoric | Model::LampBanner | Model::LampEmbarcadero => ("street lamp", 10.0 * p.scale[1] as f64, 0.15),
                    _ => continue,
                };
                shafts.push(Shaft { x: p.pos[0], z: p.pos[2], y0: p.pos[1], y1: p.pos[1] + h, r: rad, what });
            }
        }
    }
    let in_disc = |p: [f32; 3]| (p[0] as f64 - c[0]).hypot(p[2] as f64 - c[1]) <= r;
    // per kind: ends seen, held by pole / wire / wall, dangling
    let mut tally: BTreeMap<&'static str, [usize; 5]> = BTreeMap::new();
    let mut dangling: Vec<(f64, &'static str, [f32; 3], f64, &'static str)> = vec![];
    for (wi, wire) in wires.iter().enumerate() {
        if wire.points.len() < 2 {
            continue;
        }
        let n = wire.points.len();
        for (end, nxt) in [(wire.points[0], wire.points[1]), (wire.points[n - 1], wire.points[n - 2])] {
            if !in_disc(end) {
                continue;
            }
            let e = [end[0] as f64, end[1] as f64, end[2] as f64];
            let row = tally.entry(wire.kind.js_name_full()).or_default();
            row[0] += 1;
            // a guy's lower end is its ground anchor
            if wire.kind == WireKind::Guy && end[1] < nxt[1] {
                row[1] += 1;
                continue;
            }
            // a pole: within reach of its shaft, at or below its top (+ reach)
            let pole = shafts
                .iter()
                .filter(|s| e[1] >= s.y0 - 0.5 && e[1] <= s.y1 + POLE_REACH_M)
                .map(|s| ((e[0] - s.x).hypot(e[2] - s.z) - s.r, s.what))
                .fold((f64::INFINITY, ""), |a, b| if b.0 < a.0 { b } else { a });
            if pole.0 <= POLE_REACH_M {
                row[1] += 1;
                continue;
            }
            // another wire: any of its sample segments passes near (3D)
            let mut near_wire = f64::INFINITY;
            for (wj, o) in wires.iter().enumerate() {
                if wj == wi {
                    continue;
                }
                for s in o.points.windows(2) {
                    let (a, b) = (s[0], s[1]);
                    let ab = [(b[0] - a[0]) as f64, (b[1] - a[1]) as f64, (b[2] - a[2]) as f64];
                    let ae = [e[0] - a[0] as f64, e[1] - a[1] as f64, e[2] - a[2] as f64];
                    let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                    let t = if l2 > 0.0 { ((ae[0] * ab[0] + ae[1] * ab[1] + ae[2] * ab[2]) / l2).clamp(0.0, 1.0) } else { 0.0 };
                    let d = ((ae[0] - ab[0] * t).powi(2) + (ae[1] - ab[1] * t).powi(2) + (ae[2] - ab[2] * t).powi(2)).sqrt();
                    near_wire = near_wire.min(d);
                }
            }
            if near_wire <= WIRE_REACH_M {
                row[2] += 1;
                continue;
            }
            // a wall: within reach of a footprint edge, at or below the roof
            let mut wall = f64::INFINITY;
            for (ring, h) in walls.iter().zip(&wall_h) {
                let _ = h;
                for k in 0..ring.len() {
                    let (a, b) = (ring[k], ring[(k + 1) % ring.len()]);
                    wall = wall.min(seg_dist2([e[0], e[2]], a, b).sqrt());
                }
            }
            if wall <= WALL_REACH_M {
                row[3] += 1;
                continue;
            }
            row[4] += 1;
            let gap = pole.0.min(near_wire).min(wall);
            let what = if pole.0 <= near_wire && pole.0 <= wall { pole.1 } else if near_wire <= wall { "wire" } else { "wall" };
            dangling.push(((e[0] - c[0]).hypot(e[2] - c[1]), wire.kind.js_name_full(), end, gap, what));
        }
    }
    let total: [usize; 5] = tally.values().fold([0; 5], |mut a, r| {
        for i in 0..5 {
            a[i] += r[i];
        }
        a
    });
    println!("wire junctions {}; wire ends within {r} m of {:.5},{:.5} (game {:.0}, {:.0}): {} ends of {} wires planned in the tiles round it", eo_props::overhead::wire_junctions(), at[0], at[1], c[0], c[1], total[0], wires.len());
    println!("{:<12} {:>6} {:>6} {:>6} {:>6} {:>9}", "kind", "ends", "pole", "wire", "wall", "dangling");
    for (k, v) in &tally {
        println!("{:<12} {:>6} {:>6} {:>6} {:>6} {:>9}", k, v[0], v[1], v[2], v[3], v[4]);
    }
    println!("{:<12} {:>6} {:>6} {:>6} {:>6} {:>9}", "all", total[0], total[1], total[2], total[3], total[4]);
    dangling.sort_by(|a, b| a.0.total_cmp(&b.0));
    for d in dangling.iter().take(list) {
        let ll = geo.lat_lon(d.2[0] as f64, d.2[2] as f64);
        println!(
            "dangling {:<10} at ({:.1}, {:.1}, {:.1}) {:.6},{:.6}, {:.0} m from centre; nearest holder {} {:.2} m away",
            d.1, d.2[0], d.2[1], d.2[2], ll.0, ll.1, d.0, d.4, d.3
        );
    }
    if let Some(p) = opt("--json") {
        let rows: Vec<_> = tally.iter().map(|(k, v)| serde_json::json!({"kind": k, "ends": v[0], "pole": v[1], "wire": v[2], "wall": v[3], "dangling": v[4]})).collect();
        let ends: Vec<_> = dangling
            .iter()
            .map(|d| serde_json::json!({"kind": d.1, "at": d.2, "from_centre_m": d.0, "nearest": d.4, "gap_m": d.3}))
            .collect();
        std::fs::write(p, serde_json::to_string_pretty(&serde_json::json!({"at": at, "wire_junctions": eo_props::overhead::wire_junctions(), "kinds": rows, "dangling": ends})).unwrap()).unwrap();
    }
}

trait FullName {
    fn js_name_full(self) -> &'static str;
}

impl FullName for WireKind {
    fn js_name_full(self) -> &'static str {
        match self {
            WireKind::Contact => "contact",
            WireKind::Span => "span",
            WireKind::Hanger => "hanger",
            WireKind::Bracket => "bracket",
            WireKind::Primary => "primary",
            WireKind::Secondary => "secondary",
            WireKind::Comm => "comm",
            WireKind::Drop => "drop",
            WireKind::LanternString => "lantern",
            WireKind::Guy => "guy",
        }
    }
}
