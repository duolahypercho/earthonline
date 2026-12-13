//! What the near street level draws, by layer, on the scorecard's sample:
//! plan area of every layer (faces: their vertical area too), and the verge
//! banks the surface test samples (`surface::verge_banks_stay_off_the_paving`
//! and its `--streetscape` twin): bank samples with paving under them and how
//! many stand more than 1 cm over it.
//!
//! ```sh
//! EO_SCAN_STEP=32 cargo run --release -p eo-street --example street_layers -- [--streetscape]
//! ```
//!
//! `--streetscape`: the global street creator, as `street_scan --streetscape`
//! builds it (`street_scan::streetscape_switches`).

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain, TileMesh};
use std::sync::Arc;

#[path = "street_scan.rs"]
#[allow(dead_code)]
mod street_scan;

/// A verge sample stands over the paving under it by more than this to count
/// as a poke (the surface tests' threshold).
const POKE_M: f64 = 0.01;

const LAYERS: [Layer; 8] = [Layer::Carriageway, Layer::CurbFace, Layer::CurbTop, Layer::Sidewalk, Layer::Ramp, Layer::Verge, Layer::Marking, Layer::Ground];

fn tri_h(m: &TileMesh, t: usize, x: f64, z: f64) -> Option<f64> {
    let [a, b, c] = [m.indices[3 * t], m.indices[3 * t + 1], m.indices[3 * t + 2]].map(|i| m.positions[i as usize]);
    let (ax, az, bx, bz, cx, cz) = (a[0] as f64, a[2] as f64, b[0] as f64, b[2] as f64, c[0] as f64, c[2] as f64);
    let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
    if det.abs() < 1e-12 {
        return None;
    }
    let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
    let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
    let wc = 1.0 - wa - wb;
    if wa < -1e-6 || wb < -1e-6 || wc < -1e-6 {
        return None;
    }
    Some(wa * a[1] as f64 + wb * b[1] as f64 + wc * c[1] as f64)
}

fn main() {
    street_scan::streetscape_switches(street_scan::streetscape_arg());
    println!("{}", street_scan::switch_line(false, None));
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let elev = ElevationGrid::load(&paths).unwrap();
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));
    street_scan::streetscape_topology(&w, &city);
    let step = std::env::var("EO_SCAN_STEP").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).max(1);
    let keys = street_scan::sample_keys(&w.tile_keys(), step);
    println!("sample (EO_SCAN_STEP={step}): {} tiles", keys.len());
    let mut plan = [0.0f64; 8];
    let mut face = [0.0f64; 8];
    let (mut samples, mut pokes) = (0usize, 0usize);
    for &k in &keys {
        let center = w.cached_mesh(k);
        for (t, l) in center.layers.iter().enumerate() {
            let [a, b, c] = [center.indices[3 * t], center.indices[3 * t + 1], center.indices[3 * t + 2]].map(|i| center.positions[i as usize].map(f64::from));
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
            let li = *l as usize;
            plan[li] += n[1].abs() * 0.5;
            face[li] += (n[0] * n[0] + n[2] * n[2]).sqrt() * 0.5;
        }
        let around: Vec<_> = (-1..=1).flat_map(|j| (-1..=1).map(move |i| (k.0 + i, k.1 + j))).map(|kk| w.cached_mesh(kk)).collect();
        for (t, layer) in center.layers.iter().enumerate() {
            if *layer != Layer::Verge {
                continue;
            }
            let [a, b, c] = [center.indices[3 * t], center.indices[3 * t + 1], center.indices[3 * t + 2]].map(|i| center.positions[i as usize]);
            for (wa, wb) in [(1.0 / 3.0, 1.0 / 3.0), (0.6, 0.2), (0.2, 0.6), (0.2, 0.2)] {
                let wc = 1.0 - wa - wb;
                let x = a[0] as f64 * wa + b[0] as f64 * wb + c[0] as f64 * wc;
                let z = a[2] as f64 * wa + b[2] as f64 * wb + c[2] as f64 * wc;
                let vy = a[1] as f64 * wa + b[1] as f64 * wb + c[1] as f64 * wc;
                let mut paved: Option<f64> = None;
                for m in &around {
                    for (u, l2) in m.layers.iter().enumerate() {
                        if matches!(l2, Layer::Sidewalk | Layer::CurbTop | Layer::Ramp | Layer::Carriageway) {
                            if let Some(h) = tri_h(m, u, x, z) {
                                paved = Some(paved.map_or(h, |p: f64| p.max(h)));
                            }
                        }
                    }
                }
                let Some(p) = paved else { continue };
                samples += 1;
                if vy > p + POKE_M {
                    pokes += 1;
                }
            }
        }
    }
    for l in LAYERS {
        println!("{:>12}: plan {:>12.0} m2, faces {:>10.0} m2", format!("{l:?}"), plan[l as usize], face[l as usize]);
    }
    println!("verge samples over paving {samples}: above it by > {:.0} cm {pokes}", POKE_M * 100.0);
}
