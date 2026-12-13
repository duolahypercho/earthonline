//! The hero corridor's street floor, measured: the geometry gate's scorecard
//! (`street_scan::measure`) on every street tile within `EO_CORRIDOR_R` m
//! (default 400) of a centre (`EO_CORRIDOR_LAT`/`_LON`, default the corridor
//! pose list's centre), and the kerb and gutter section across every run of
//! one street there (`EO_CORRIDOR_STREET`, default "Embarcadero"), held
//! against the standards table (`eo_data::standards`).
//!
//! ```sh
//! cargo run --release -p eo-street --example corridor_section -- <out_dir>
//! EO_GUTTER_PAN=1 cargo run ...   # with --gutter-pan
//! ```
//!
//! Per transect, every `EO_CORRIDOR_STEP` m (default 10) along the run, each
//! side where the carriageway meets a kerb:
//!   kerb face   kerb top (first CurbTop or Sidewalk sample) over the gutter
//!               invert (last Carriageway sample): SF 87,170 says 6 in
//!   gutter drop the invert under the lane's own cross slope carried out to
//!               the kerb line: the pan's depression, Caltrans gutter pan
//!               2 ft at 8.33 % gives 51 mm
//!   gutter run  the width over which the profile leaves the lane's slope
//!   lane slope  the outer lane's cross slope (Caltrans 2 %)
//! Writes `scorecard.txt`, `sections.csv` (one row per transect side) and
//! `profiles.csv` (every sample of the first 3 transects).

use eo_data::standards::Rulebook;
use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::fmt::Write as _;
use std::sync::Arc;

#[path = "street_scan.rs"]
#[allow(dead_code)]
mod street_scan;

fn env_f(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// The walkable surface nearest `near` (a bridge deck over a road is skipped).
fn top_near(w: &StreetWorld, x: f64, z: f64, near: f64) -> Option<(f64, Layer)> {
    w.paved_layers(x, z)
        .into_iter()
        .filter(|q| matches!(q.1, Layer::Carriageway | Layer::CurbTop | Layer::Sidewalk | Layer::Ramp))
        .filter(|q| (q.0 - near).abs() < 1.5)
        .reduce(|a, b| if a.0 > b.0 { a } else { b })
}

struct Side {
    u_edge: f64,
    kerb_face: f64,
    gutter_drop: f64,
    gutter_run: f64,
    lane_slope: f64,
    walk_slope: f64,
}

/// One side of a transect: samples `prof` (u outward from the centreline, y, layer).
fn read_side(prof: &[(f64, f64, Layer)]) -> Option<Side> {
    // the kerb: the first non-carriageway sample after a carriageway run.
    let k = prof.iter().position(|q| matches!(q.2, Layer::CurbTop | Layer::Sidewalk))?;
    if k < 60 || prof[k - 1].2 != Layer::Carriageway {
        return None; // a ramp, a driveway or a junction: not a kerb
    }
    let (u_edge, y_inv) = (prof[k - 1].0, prof[k - 1].1);
    let y_top = prof[k].1;
    // the outer lane's slope, fitted 1.5-3.0 m in from the kerb line.
    let lane: Vec<&(f64, f64, Layer)> = prof[..k].iter().filter(|q| u_edge - q.0 >= 1.5 && u_edge - q.0 <= 3.0).collect();
    if lane.len() < 10 {
        return None;
    }
    let n = lane.len() as f64;
    let (mu, my) = (lane.iter().map(|q| q.0).sum::<f64>() / n, lane.iter().map(|q| q.1).sum::<f64>() / n);
    let sxy: f64 = lane.iter().map(|q| (q.0 - mu) * (q.1 - my)).sum();
    let sxx: f64 = lane.iter().map(|q| (q.0 - mu) * (q.0 - mu)).sum();
    let slope = sxy / sxx.max(1e-9);
    let lane_at = |u: f64| my + slope * (u - mu);
    let gutter_drop = lane_at(u_edge) - y_inv;
    // gutter run: from the kerb line inward, the last sample more than 5 mm under the lane line.
    let mut run = 0.0;
    for q in prof[..k].iter().rev() {
        if lane_at(q.0) - q.1 > 0.005 {
            run = u_edge - q.0;
        } else {
            break;
        }
    }
    // the walk's slope, 0.5-2.0 m past the kerb line.
    let walk: Vec<&(f64, f64, Layer)> = prof[k..].iter().filter(|q| q.0 - u_edge >= 0.5 && q.0 - u_edge <= 2.0 && q.2 == Layer::Sidewalk).collect();
    let walk_slope = if walk.len() >= 10 { (walk[walk.len() - 1].1 - walk[0].1) / (walk[walk.len() - 1].0 - walk[0].0) } else { f64::NAN };
    Some(Side { u_edge, kerb_face: y_top - y_inv, gutter_drop, gutter_run: run, lane_slope: -slope, walk_slope })
}

fn main() {
    if std::env::var("EO_GUTTER_PAN").ok().as_deref() == Some("1") {
        eo_street::set_gutter_pan(true);
    }
    let out = std::path::PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "corridor-section".into()));
    std::fs::create_dir_all(&out).unwrap();
    let (lat, lon, r) = (env_f("EO_CORRIDOR_LAT", 37.7950), env_f("EO_CORRIDOR_LON", -122.3942), env_f("EO_CORRIDOR_R", 400.0));
    let step = env_f("EO_CORRIDOR_STEP", 10.0);
    let street = std::env::var("EO_CORRIDOR_STREET").unwrap_or_else(|_| "Embarcadero".into());
    let paths = DataPaths::discover().unwrap();
    let city = City::load(&paths).unwrap();
    let frame = eo_data::geo::GeoFrame::of_city(&city.meta);
    let c = frame.plan_xz(lat, lon);
    let elev = ElevationGrid::load(&paths).unwrap();
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings));

    let mut card = String::new();
    writeln!(card, "corridor centre lat {lat} lon {lon} = game x {:.1} z {:.1}, radius {r} m; gutter_pan {}", c[0], c[1], eo_street::gutter_pan()).unwrap();
    writeln!(card, "options: gutter_width {:.4} m, gutter_depth {:.4} m, curb_face_height {:.4} m, cross_slope {:.4}, footway_lift {:.4} m", w.o.gutter_width, w.o.gutter_depth, w.o.curb_face_height, w.o.cross_slope, w.o.footway_lift).unwrap();
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let (std_curb, std_gw, std_gs, std_cs) = (rb.curb_height().unwrap(), rb.gutter_width().unwrap(), rb.gutter_cross_slope().unwrap(), rb.carriageway_cross_slope().unwrap());
    writeln!(
        card,
        "standards: curb-height-sf-standard {std_curb:.4} m; gutter-pan-state-highway {std_gw:.4} m at {std_gs:.4} (drop {:.4} m); traveled-way-cross-slope-new {std_cs:.4}",
        std_gw * std_gs
    )
    .unwrap();

    // 1. the geometry gate's scorecard on the corridor's tiles.
    let keys: Vec<(i32, i32)> = w
        .tile_keys()
        .into_iter()
        .filter(|k| {
            let (cx, cz) = ((k.0 as f64 + 0.5) * 128.0, (k.1 as f64 + 0.5) * 128.0);
            ((cx - c[0]).powi(2) + (cz - c[1]).powi(2)).sqrt() <= r + 64.0
        })
        .collect();
    let sc = street_scan::measure(&w, &keys, true);
    let km2 = sc.t.paving_m2 / 1e6;
    let per_j = |v: f64| v / sc.junctions.max(1) as f64;
    writeln!(card, "\nscorecard: {} tiles, {:.3} km2 of paving, {} junctions", sc.tiles, km2, sc.junctions).unwrap();
    for (name, v, limit) in [
        ("stacked paving m2/km2", sc.t.stack_m2 / km2, 2400.0),
        ("ground poking m2/km2", sc.t.poking_m2 / km2, 330.0),
        ("cliff edges m/km2", sc.t.cliff2_m / km2, 1850.0),
        ("sunken gaps m2/km2", sc.t.sunk_m2 / km2, 1460.0),
        ("junction holes per 1000 junctions", 1000.0 * per_j(sc.junction_hole as f64), 0.5),
        ("junction steps per 1000 junctions", 1000.0 * per_j(sc.junction_step as f64), 72.0),
        ("junction stacks m2 per junction", per_j(sc.junction_stack_m2), 3.3),
        ("floating >1 m m2/km2", sc.t.floating1_m2 / km2, f64::NAN),
        ("pits >2 m m2/km2 of paving", sc.t.pit2_m2 / km2, f64::NAN),
    ] {
        writeln!(card, "  {name:36} {v:10.2}   limit {limit:10.2} {}", if v > limit { "OVER" } else { "" }).unwrap();
    }
    street_scan::print_card(&sc, Some(out.join("hits.csv").to_string_lossy().into_owned()));

    // 2. the kerb and gutter section across every run of the street in the corridor.
    let mut csv = String::from("entry,segment,street,s,x,z,side,kerb_lat,kerb_lon,heading_deg,kerb_face_m,gutter_drop_m,gutter_run_m,lane_slope,walk_slope\n");
    let mut prof_csv = String::from("transect,u,y,layer\n");
    let (mut sides, mut tried, mut transects) = (vec![], 0usize, 0usize);
    for (ei, e) in w.plan.entries.iter().enumerate() {
        let seg = &w.city.segments[e.road];
        if !seg.street_name.contains(&street) || seg.separated {
            continue;
        }
        let mut s = e.trim_start + step * 0.5;
        while s < e.length - e.trim_end {
            let i = e.cum.partition_point(|&q| q <= s).clamp(1, e.points.len() - 1);
            let (a, b) = (e.points[i - 1], e.points[i]);
            let t = (s - e.cum[i - 1]) / (e.cum[i] - e.cum[i - 1]).max(1e-9);
            let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            s += step;
            if ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt() > r {
                continue;
            }
            let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt().max(1e-9);
            let nrm = [-(b[1] - a[1]) / len, (b[0] - a[0]) / len];
            let Some((y0, Layer::Carriageway)) = top_near(&w, p[0], p[1], w.street_datum(p[0], p[1])) else { continue };
            transects += 1;
            let reach = e.half + e.walks[0].max(e.walks[1]) + 2.0;
            for side in [1.0f64, -1.0] {
                tried += 1;
                let mut prof = vec![];
                let mut u = 0.0;
                let mut y_prev = y0;
                while u <= reach {
                    let (x, z) = (p[0] + nrm[0] * u * side, p[1] + nrm[1] * u * side);
                    if let Some((y, l)) = top_near(&w, x, z, y_prev) {
                        prof.push((u, y, l));
                        y_prev = y;
                    }
                    u += 0.02;
                }
                if transects <= 3 {
                    for q in &prof {
                        writeln!(prof_csv, "{}{},{:.3},{:.4},{:?}", transects, if side > 0.0 { "L" } else { "R" }, q.0, q.1, q.2).unwrap();
                    }
                }
                if let Some(sd) = read_side(&prof) {
                    let kerb = frame.lat_lon(p[0] + nrm[0] * sd.u_edge * side, p[1] + nrm[1] * sd.u_edge * side);
                    // the run's heading, degrees clockwise from north (x east, z south).
                    let heading = ((b[0] - a[0]).atan2(-(b[1] - a[1])).to_degrees() + 360.0) % 360.0;
                    writeln!(
                        csv,
                        "{ei},{},{},{:.1},{:.1},{:.1},{},{:.7},{:.7},{:.1},{:.4},{:.4},{:.3},{:.4},{:.4}",
                        seg.id,
                        seg.street_name,
                        s - step,
                        p[0],
                        p[1],
                        side,
                        kerb.0,
                        kerb.1,
                        heading,
                        sd.kerb_face, sd.gutter_drop, sd.gutter_run, sd.lane_slope, sd.walk_slope
                    )
                    .unwrap();
                    sides.push(sd);
                }
            }
        }
    }
    let stat = |f: &dyn Fn(&Side) -> f64| {
        let mut v: Vec<f64> = sides.iter().map(f).filter(|x| x.is_finite()).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if v.is_empty() {
            return "none".to_string();
        }
        let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
        format!("n {:4}  p10 {:8.4}  median {:8.4}  p90 {:8.4}", v.len(), q(0.1), q(0.5), q(0.9))
    };
    writeln!(card, "\nsection across \"{street}\": {transects} transects, {} of {tried} sides read as a kerb", sides.len()).unwrap();
    writeln!(card, "  kerb face m      {}   standard {std_curb:.4}", stat(&|s| s.kerb_face)).unwrap();
    writeln!(card, "  gutter drop m    {}   standard {:.4}", stat(&|s| s.gutter_drop), std_gw * std_gs).unwrap();
    writeln!(card, "  gutter run m     {}   standard {std_gw:.4}", stat(&|s| s.gutter_run)).unwrap();
    writeln!(card, "  lane slope       {}   standard {std_cs:.4}", stat(&|s| s.lane_slope)).unwrap();
    writeln!(card, "  walk slope       {}   standard (toward the kerb) {:.4}", stat(&|s| s.walk_slope), rb.sidewalk_cross_slope().unwrap()).unwrap();
    // 3. a top-down raster of the corridor at 1 m: the top paving's layer (255 open ground),
    // and the drawn ground under the open cells less the lowest paving within 4 m.
    if std::env::var("EO_CORRIDOR_RASTER").ok().as_deref() == Some("1") {
        let n = (2.0 * r) as usize;
        let mut lay = vec![255u8; n * n];
        let mut dip = vec![f32::NAN; n * n];
        for j in 0..n {
            for i in 0..n {
                let (x, z) = (c[0] - r + i as f64 + 0.5, c[1] - r + j as f64 + 0.5);
                if let Some(l) = w.paved_layer_at(x, z) {
                    lay[j * n + i] = l as u8;
                } else if w.buildings.contains(x, z) {
                    lay[j * n + i] = 254;
                } else {
                    let g = w.overlay_height(x, z).unwrap_or_else(|| w.carpet_y(x, z));
                    let mut lo = f64::INFINITY;
                    for (dx, dz) in [(4.0, 0.0), (-4.0, 0.0), (0.0, 4.0), (0.0, -4.0), (2.8, 2.8), (-2.8, -2.8), (2.8, -2.8), (-2.8, 2.8)] {
                        if let Some(p) = w.paved_at(x + dx, z + dz) {
                            lo = lo.min(p);
                        }
                    }
                    if lo.is_finite() {
                        dip[j * n + i] = (g - lo) as f32;
                    }
                }
            }
        }
        let mut bytes = Vec::with_capacity(n * n * 5);
        for k in 0..n * n {
            bytes.push(lay[k]);
            bytes.extend_from_slice(&dip[k].to_le_bytes());
        }
        std::fs::write(out.join(format!("raster-{n}.bin")), bytes).unwrap();
    }
    print!("{card}");
    std::fs::write(out.join("scorecard.txt"), card).unwrap();
    std::fs::write(out.join("sections.csv"), csv).unwrap();
    std::fs::write(out.join("profiles.csv"), prof_csv).unwrap();
}
