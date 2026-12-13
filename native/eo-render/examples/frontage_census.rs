//! The street-to-house frontage census (frontage design v2, section 11): per
//! kit building on a key-hashed sample of the city, the drawn geometry where
//! the house meets its street, against the standards rows. Headless, no GPU.
//!
//!   EO_SCAN_STEP=16 cargo run --release -p eo-render --example frontage_census -- [out-dir]
//!
//! Sample: the kit tiles (128 m, a building in the tile of its ring's vertex
//! mean, as `KitSet::prepare`) whose key hashes to 0 mod `EO_SCAN_STEP`
//! (splitmix64 of (x as u32) << 32 | (z as u32), `street_scan`'s
//! `sample_keys`), so a run before and a run after a change measure the same
//! buildings. Every kit record in them with a street or service front is
//! planned as its tile cooks it (`kit_floor`, then `plan_kit_building` at that
//! floor), with play's High-tier kit switches (detail, facade clutter 1,
//! relief) and play's street switches, as the collision census sets them.
//!
//! Gates measured (the design's numbering; values from
//! `Rulebook::frontage_standards`, tolerances named below):
//! * G1 stairs: every stair part (`stoop`, `entry-stoop`, `entry-steps`
//!   profiles; `stoop-step` and `entry-step` boxes grouped by edge and span):
//!   its drawn top surface scanned every `SCAN_M` from the foot to the far
//!   end; risers (the first one from the drawn ground outside its foot) and
//!   treads against the occupancy's rows, uniformity, the bottom riser's
//!   change across the stair's width (1:12), a rail where the riser count
//!   needs a handrail;
//! * G2 doors: each storey-0 `entrance` on a front: its sill against the
//!   stair top that serves it, else the drawn ground outside (`OUT_M`);
//! * G3 garage doors: each storey-0 `roller` on a front: its sill step over
//!   the ground outside, and whether the kerb out along its normal is a ramp
//!   (a cut), a full kerb, or out of reach;
//! * G4 base: the foundation skirt's bottom against the drawn ground at
//!   every `STATION_M` along the front edges; storey-0 openings whose sill is
//!   under the ground outside;
//! * G6 one ground: at stations along the front, the step between the walk
//!   and the drawn ground just inside its back edge;
//! * G7 guards: stairs whose top stands more than the guard drop over their
//!   foot with no rail drawn;
//! * G8 public way: stairs reaching past the lot's property line
//!   (`sf-parcel-fronts-v1`), their share of the lot's front, and their area
//!   on drawn public paving;
//! * G13 roof: the roof top over the base and the base datum per building,
//!   recorded for the after-run (a difference gate);
//! * F0: the time to plan each building, summed per kit tile.
//! G5 (collision) is `eo-player/examples/frontage_collision_census.rs`. G14
//! needs frontage polygons, which today's game has none of: recorded as such.
//!
//! Writes `<out-dir>/frontage.json` (summary and one record per building) and
//! `<out-dir>/frontage-worst.csv` (gate, building, plan x/z, lat/lon,
//! magnitude, note). Default out-dir:
//! `~/Code/earth/streets-ground-evidence/tracks/frontage-data/census`.
//! `EO_SCAN_THREADS` (default 6).

use eo_data::standards::{FrontageOccupancy, FrontageStandards, FrontageStairRows, Rulebook};
use eo_kit::elevation::{Part, Shape};
use eo_kit::frame::Basis;
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Stations along a front: the footprint data's own simplification
/// (Douglas-Peucker 0.25 m, `sf-footprints.NOTICE.txt`; design 8.4).
const STATION_M: f64 = 0.25;
/// A stair's top surface is scanned at this step (m): under a tenth of the
/// smallest tread row, so no tread is missed.
const SCAN_M: f64 = 0.01;
/// A change of the scanned top over this is a riser, not the profile's own
/// rounding (m): a millimetre over f64 noise, far under any riser row.
const RISER_FLOOR_M: f64 = 0.005;
/// The drawn ground outside a door, a riser's foot or a base station is read
/// this far out of the wall or the riser (m): clear of the wall's own skirt
/// and inside the first DEM metre.
const OUT_M: f64 = 0.15;
/// How far out of a front the walk is looked for (m), and the step (front_yard_scan's).
const WALK_SEARCH_M: f64 = 25.0;
const WALK_STEP_M: f64 = 0.1;
/// A rail serves a stair when it stands within this of the stair's span (m):
/// a handrail's own projection allowance, 4.5 in (`dwelling-stair-guard-crc`)
/// rounded up to the kit's rail offset.
const RAIL_REACH_M: f64 = 0.3;
/// A part this close to a door's span (m) covers it.
const COVER_M: f64 = 0.05;

const ZERO_STAIR: &[&str] = &["stoop", "entry-stoop", "entry-steps"];

fn key_hash(k: (i32, i32)) -> u64 {
    let mut z = ((k.0 as u32 as u64) << 32 | k.1 as u32 as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((p / 100.0) * (v.len() - 1) as f64).round() as usize]
}

fn quant(v: &[f64]) -> Value {
    if v.is_empty() {
        return json!(null);
    }
    json!({"n": v.len(), "p5": r3(pct(v, 5.0)), "p50": r3(pct(v, 50.0)), "p95": r3(pct(v, 95.0)), "min": r3(pct(v, 0.0)), "max": r3(pct(v, 100.0))})
}

// ---------------------------------------------------------------- parcel fronts

struct Lots {
    rings: Vec<Vec<[f64; 2]>>,
    runs: Vec<Vec<Vec<[f64; 2]>>>,
    grid: HashMap<(i32, i32), Vec<u32>>,
}

const LOT_CELL_M: f64 = 32.0;

impl Lots {
    fn load(repo: &std::path::Path) -> Option<Lots> {
        let b = eo_data::read_maybe_gzip(&repo.join("public/data/sf/sf-parcel-fronts-v1.bin.gz")).ok()?;
        if &b[..8] != b"EOPFRNT1" {
            return None;
        }
        let rd_u16 = |o: &mut usize| {
            let v = u16::from_le_bytes([b[*o], b[*o + 1]]);
            *o += 2;
            v as usize
        };
        let rd_pt = |o: &mut usize| {
            let x = i32::from_le_bytes(b[*o..*o + 4].try_into().unwrap()) as f64 / 100.0;
            let z = i32::from_le_bytes(b[*o + 4..*o + 8].try_into().unwrap()) as f64 / 100.0;
            *o += 8;
            [x, z]
        };
        let n = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        let mut o = 12;
        let (mut rings, mut runs) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for _ in 0..n {
            o += 1 + b[o] as usize;
            let nv = rd_u16(&mut o);
            rings.push((0..nv).map(|_| rd_pt(&mut o)).collect::<Vec<_>>());
            let nr = b[o] as usize;
            o += 1;
            let mut rs = vec![];
            for _ in 0..nr {
                let np = rd_u16(&mut o);
                rs.push((0..np).map(|_| rd_pt(&mut o)).collect::<Vec<_>>());
                o += 2;
            }
            runs.push(rs);
        }
        let mut grid: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (i, r) in rings.iter().enumerate() {
            let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
            for p in r {
                lo = [lo[0].min(p[0]), lo[1].min(p[1])];
                hi = [hi[0].max(p[0]), hi[1].max(p[1])];
            }
            for gx in (lo[0] / LOT_CELL_M).floor() as i32..=(hi[0] / LOT_CELL_M).floor() as i32 {
                for gz in (lo[1] / LOT_CELL_M).floor() as i32..=(hi[1] / LOT_CELL_M).floor() as i32 {
                    grid.entry((gx, gz)).or_default().push(i as u32);
                }
            }
        }
        Some(Lots { rings, runs, grid })
    }

    fn at(&self, x: f64, z: f64) -> Option<usize> {
        self.grid.get(&((x / LOT_CELL_M).floor() as i32, (z / LOT_CELL_M).floor() as i32))?.iter().map(|&i| i as usize).find(|&i| inside(&self.rings[i], x, z))
    }
}

fn inside(r: &[[f64; 2]], x: f64, z: f64) -> bool {
    let mut c = false;
    let mut j = r.len() - 1;
    for i in 0..r.len() {
        let (a, b) = (r[i], r[j]);
        if (a[1] > z) != (b[1] > z) && x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
        j = i;
    }
    c
}

fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
    ((a[0] + t * dx - p[0]).powi(2) + (a[1] + t * dz - p[1]).powi(2)).sqrt()
}

fn ring_dist(r: &[[f64; 2]], p: [f64; 2]) -> f64 {
    (0..r.len()).map(|i| seg_dist(p, r[i], r[(i + 1) % r.len()])).fold(f64::MAX, f64::min)
}

fn poly_len(p: &[[f64; 2]]) -> f64 {
    p.windows(2).map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt()).sum()
}

// ---------------------------------------------------------------- stairs

/// One stair: its parts' top surface in their shared basis.
struct Stair<'a> {
    kind: String,
    edge: Option<usize>,
    basis: Basis,
    s0: f64,
    s1: f64,
    parts: Vec<&'a Part>,
}

/// The highest drawn top of `p` over the line `w` (None: the part does not reach it).
fn top_at(p: &Part, w: f64) -> Option<f64> {
    match &p.shape {
        Shape::Box => (w >= p.w0.min(p.w1) - 1e-9 && w <= p.w0.max(p.w1) + 1e-9).then_some(p.y1),
        Shape::Profile(pts) => {
            let mut best: Option<f64> = None;
            for i in 0..pts.len() {
                let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
                let (lo, hi) = (a[0].min(b[0]), a[0].max(b[0]));
                if hi - lo < 1e-9 || w < lo - 1e-9 || w > hi + 1e-9 {
                    continue;
                }
                let y = a[1] + (b[1] - a[1]) * (w - a[0]) / (b[0] - a[0]);
                best = Some(best.map_or(y, |v: f64| v.max(y)));
            }
            best
        }
        _ => None,
    }
}

fn w_range(p: &Part) -> (f64, f64) {
    match &p.shape {
        Shape::Profile(pts) => pts.iter().fold((f64::MAX, f64::MIN), |a, q| (a.0.min(q[0]), a.1.max(q[0]))),
        _ => (p.w0.min(p.w1), p.w0.max(p.w1)),
    }
}

struct StairOut {
    rec: Value,
    worst: Vec<(String, f64, String)>,
}

struct Ctx<'a> {
    sw: &'a StreetWorld,
    rows: &'a FrontageStandards,
    t_lvl: f64,
    lots: Option<&'a Lots>,
}

fn measure_stair(ctx: &Ctx, st: &Stair, rows: &FrontageStairRows, rails: &[&Part], lot: Option<usize>, out_n: [f64; 2]) -> StairOut {
    let sw = ctx.sw;
    let mut worst = vec![];
    let (mut wlo, mut whi) = (f64::MAX, f64::MIN);
    for p in &st.parts {
        let (a, b) = w_range(p);
        wlo = wlo.min(a);
        whi = whi.max(b);
    }
    let h = |w: f64| st.parts.iter().filter_map(|p| top_at(p, w)).reduce(f64::max);
    let n = ((whi - wlo) / SCAN_M).round().max(1.0) as usize;
    let samples: Vec<(f64, Option<f64>)> = (0..=n).map(|k| {
        let w = wlo + (whi - wlo) * k as f64 / n as f64;
        (w, h(w))
    }).collect();
    // the foot: the lower end
    let first = samples.iter().find_map(|s| s.1).unwrap_or(f64::NAN);
    let last = samples.iter().rev().find_map(|s| s.1).unwrap_or(f64::NAN);
    let from_lo = first <= last;
    let seq: Vec<(f64, f64)> = if from_lo {
        samples.iter().filter_map(|s| s.1.map(|y| (s.0, y))).collect()
    } else {
        samples.iter().rev().filter_map(|s| s.1.map(|y| (s.0, y))).collect()
    };
    let dir = if from_lo { -1.0 } else { 1.0 }; // out of the foot, away from the stair
    let w_foot = seq.first().map_or(f64::NAN, |s| s.0);
    // the levels and where each begins
    let mut levels: Vec<(f64, f64)> = vec![]; // (w where it begins, level)
    for &(w, y) in &seq {
        match levels.last() {
            Some(&(_, l)) if (y - l).abs() <= RISER_FLOOR_M => {}
            _ => levels.push((w, y)),
        }
    }
    let s_mid = 0.5 * (st.s0 + st.s1);
    let width = (st.s1 - st.s0).abs();
    let ground = |s: f64| {
        let (x, z) = st.basis.at(s, w_foot + dir * OUT_M);
        sw.surface_at(x, z, None)
    };
    let (g_mid, g_a, g_b) = (ground(s_mid), ground(st.s0 + 0.1f64.min(width / 2.0)), ground(st.s1 - 0.1f64.min(width / 2.0)));
    let mut risers: Vec<f64> = vec![];
    let mut treads: Vec<f64> = vec![];
    if let Some(&(_, l1)) = levels.first() {
        risers.push(l1 - g_mid);
    }
    for k in 1..levels.len() {
        risers.push(levels[k].1 - levels[k - 1].1);
        if k + 1 < levels.len() {
            treads.push((levels[k + 1].0 - levels[k].0).abs());
        }
    }
    if levels.len() >= 2 {
        treads.insert(0, (levels[1].0 - levels[0].0).abs());
    }
    let top = levels.last().map_or(f64::NAN, |l| l.1);
    let landing = levels.last().map_or(0.0, |l| (seq.last().map_or(l.0, |s| s.0) - l.0).abs());
    let n_risers = risers.len();
    let t = ctx.t_lvl;
    let mut fails: Vec<&str> = vec![];
    let first_r = risers.first().copied().unwrap_or(f64::NAN);
    let cross = (g_a - g_b).abs();
    let sloped = cross > t;
    // the bottom riser: in the rows, or reduced along a sloping walk within 1:12 of the width
    if !(first_r <= rows.riser_max_m + t) {
        fails.push("first-riser-tall");
    }
    if !(first_r >= rows.riser_min_m - t) && !sloped {
        fails.push("first-riser-short");
    }
    if first_r < -t {
        fails.push("first-riser-buried");
    }
    if sloped && cross > ctx.rows.bottom_riser_slope_max * width + t {
        fails.push("bottom-riser-slope");
    }
    for r in risers.iter().skip(1) {
        if *r > rows.riser_max_m + t || *r < rows.riser_min_m - t {
            fails.push("riser-out-of-rows");
            break;
        }
    }
    for tr in &treads {
        if *tr < rows.tread_min_m - t {
            fails.push("tread-short");
            break;
        }
    }
    let uni: Vec<f64> = if sloped { risers.iter().skip(1).copied().collect() } else { risers.clone() };
    let spread = if uni.len() >= 2 { pct(&uni, 100.0) - pct(&uni, 0.0) } else { 0.0 };
    if spread > rows.variation_max_m + 1e-9 {
        fails.push("risers-not-uniform");
    }
    let tspread = if treads.len() >= 2 { pct(&treads, 100.0) - pct(&treads, 0.0) } else { 0.0 };
    if tspread > rows.variation_max_m + 1e-9 {
        fails.push("treads-not-uniform");
    }
    let need_rail = n_risers >= rows.handrail_risers_min.max(2) as usize;
    let rail = rails.iter().any(|r| r.edge == st.edge && r.s0.min(r.s1) <= st.s0.max(st.s1) + RAIL_REACH_M && r.s0.max(r.s1) >= st.s0.min(st.s1) - RAIL_REACH_M);
    if need_rail && !rail {
        fails.push("no-handrail");
    }
    // G7: a top over the guard drop with nothing drawn at its open sides
    let drop = top - g_mid;
    let g7 = if drop > ctx.rows.guard_drop_m && !rail { "fail" } else { "pass" };
    // G8: the foot past the lot's property line; share of the lot's front; on public paving
    let (fx, fz) = st.basis.at(s_mid, w_foot);
    let (mut past_pl, mut lot_front, mut share) = (json!(null), json!(null), json!(null));
    if let (Some(lots), Some(li)) = (ctx.lots, lot) {
        let outside = !inside(&lots.rings[li], fx, fz);
        let d = ring_dist(&lots.rings[li], [fx, fz]);
        past_pl = json!(if outside { r3(d) } else { 0.0 });
        // the lot's open run nearest the stair
        if let Some(run) = lots.runs[li].iter().min_by(|a, b| {
            let da = a.windows(2).map(|w| seg_dist([fx, fz], w[0], w[1])).fold(f64::MAX, f64::min);
            let db = b.windows(2).map(|w| seg_dist([fx, fz], w[0], w[1])).fold(f64::MAX, f64::min);
            da.partial_cmp(&db).unwrap()
        }) {
            let lf = poly_len(run);
            lot_front = json!(r3(lf));
            share = json!(r3(width / lf.max(1e-6)));
        }
    }
    let mut on_paving = 0usize;
    let mut cells = 0usize;
    let (ns, nw) = (((width / 0.1).ceil() as usize).max(1), (((whi - wlo) / 0.1).ceil() as usize).max(1));
    for i in 0..ns {
        for j in 0..nw {
            let (x, z) = st.basis.at(st.s0.min(st.s1) + (i as f64 + 0.5) * width / ns as f64, wlo + (j as f64 + 0.5) * (whi - wlo) / nw as f64);
            cells += 1;
            if matches!(sw.paved_layer_at(x, z), Some(Layer::Sidewalk | Layer::CurbTop | Layer::Carriageway | Layer::Ramp)) {
                on_paving += 1;
            }
        }
    }
    let paving_share = on_paving as f64 / cells.max(1) as f64;
    let past = past_pl.as_f64().unwrap_or(0.0);
    let g8 = if past > t || paving_share > 0.0 || share.as_f64().is_some_and(|s| s > ctx.rows.setback_stair_width_share_max + 1e-9) { "fail" } else { "pass" };
    let g1 = if fails.is_empty() { "pass" } else { "fail" };
    let _ = out_n;
    if g1 == "fail" {
        worst.push(("G1".into(), first_r.abs().max(spread), fails.join("+")));
    }
    if g7 == "fail" {
        worst.push(("G7".into(), drop, "stair top over the guard drop, no rail".into()));
    }
    if g8 == "fail" {
        worst.push(("G8".into(), past.max(paving_share), format!("past PL {past:.2} m, on paving {:.0} %", paving_share * 100.0)));
    }
    StairOut {
        rec: json!({
            "kind": st.kind, "edge": st.edge, "width": r3(width), "risers": risers.iter().map(|v| r3(*v)).collect::<Vec<_>>(),
            "treads": treads.iter().map(|v| r3(*v)).collect::<Vec<_>>(), "top": r3(top), "foot_ground": r3(g_mid), "landing": r3(landing),
            "ground_across_width": r3(cross), "rail": rail, "g1": g1, "g1_fails": fails, "g7": g7, "drop": r3(drop),
            "past_pl": past_pl, "lot_front": lot_front, "width_share": share, "on_paving_share": r3(paving_share), "g8": g8,
            "foot": [r3(fx), r3(fz)],
        }),
        worst,
    }
}

fn group_stairs<'a>(parts: &[&'a Part]) -> Vec<Stair<'a>> {
    let mut out: Vec<Stair<'a>> = vec![];
    for &p in parts {
        let profile = matches!(p.shape, Shape::Profile(_)) && ZERO_STAIR.contains(&p.kind.as_str());
        let step = matches!(p.shape, Shape::Box) && (p.kind == "stoop-step" || (p.kind == "canopy" && p.meta.get("part").and_then(|v| v.as_str()) == Some("entry-step")));
        if profile {
            out.push(Stair { kind: p.kind.clone(), edge: p.edge, basis: p.basis.clone(), s0: p.s0.min(p.s1), s1: p.s0.max(p.s1), parts: vec![p] });
        } else if step {
            if let Some(s) = out.iter_mut().find(|s| s.kind == p.kind && s.edge == p.edge && (s.s0 - p.s0.min(p.s1)).abs() < 0.01 && (s.s1 - p.s0.max(p.s1)).abs() < 0.01) {
                s.parts.push(p);
            } else {
                out.push(Stair { kind: p.kind.clone(), edge: p.edge, basis: p.basis.clone(), s0: p.s0.min(p.s1), s1: p.s0.max(p.s1), parts: vec![p] });
            }
        }
    }
    out
}

// ---------------------------------------------------------------- per building

struct BOut {
    rec: Value,
    worst: Vec<(String, f64, String)>,
    plan_ms: f64,
    tile: (i32, i32),
}

fn env_num(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    let t_all = Instant::now();
    let step = env_num("EO_SCAN_STEP", 16).max(1);
    let threads = env_num("EO_SCAN_THREADS", 6).max(1);
    let out_dir = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join("Code/earth/streets-ground-evidence/tracks/frontage-data/census")
    });
    std::fs::create_dir_all(&out_dir).unwrap();
    // play's street switches and the High tier's kit (as the collision census sets them)
    eo_street::options::set_tapers(true);
    eo_street::options::set_bikeways(true);
    eo_street::options::set_bike_lane_green(true);
    eo_street::options::set_survey_parking(true);
    eo_street::options::set_midblock(true);
    eo_street::options::set_market_brick(true);
    eo_street::options::set_urban_curb_edges(true);
    eo_kit::typology::set_detail(true);
    eo_kit::clutter::set_level(1);
    eo_kit::relief::set_enabled(true);

    let paths = eo_data::DataPaths::discover().unwrap();
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    let rows = rb.frontage_standards().unwrap();
    let t_lvl = rows.level_change_max_m;
    let city = Arc::new(eo_data::City::load(&paths).unwrap());
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let places = eo_data::places::PlaceIndex::load(&paths, &city).ok();
    let lots = Lots::load(&paths.repo_root);
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let sw = Arc::new(StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev.clone()), carpet_lift: lift }, BuildingIndex::new(rings)));
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let kc = Arc::new(eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions()));
    eo_render::ground_level::set_city(kc.clone());
    let setup_s = t_all.elapsed().as_secs_f64();
    eprintln!("frontage census: setup {setup_s:.1} s; lots {}", lots.as_ref().map_or(0, |l| l.rings.len()));

    // the sample: kit tiles by key, a building in its ring's vertex-mean tile
    let mut by_tile: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
    for (i, b) in city.buildings.iter().enumerate() {
        if b.ring.is_empty() {
            continue;
        }
        let (cx, cz) = b.ring.iter().fold((0.0f64, 0.0f64), |a, p| (a.0 + p[0] as f64, a.1 + p[1] as f64));
        let n = b.ring.len() as f64;
        let k = ((cx / n / eo_render::kit::KIT_TILE_M).floor() as i32, (cz / n / eo_render::kit::KIT_TILE_M).floor() as i32);
        by_tile.entry(k).or_default().push(i);
    }
    let all_tiles = by_tile.len();
    let sample: Vec<(i32, i32, usize)> = by_tile.iter().filter(|(k, _)| step <= 1 || key_hash(**k) % step as u64 == 0).flat_map(|(k, v)| v.iter().map(move |&b| (k.0, k.1, b))).collect();
    let tiles_kept = by_tile.keys().filter(|k| step <= 1 || key_hash(**k) % step as u64 == 0).count();
    eprintln!("frontage census: step {step}: {tiles_kept} of {all_tiles} kit tiles, {} records", sample.len());
    let ctx = Ctx { sw: &sw, rows: &rows, t_lvl, lots: lots.as_ref() };
    let next = AtomicUsize::new(0);
    let results: Vec<BOut> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                let (ctx, kc, sample, next, places) = (&ctx, &kc, &sample, &next, places.as_ref());
                sc.spawn(move || {
                    let mut out = vec![];
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(tx, tz, b)) = sample.get(i) else { break };
                        if let Some(r) = building(ctx, kc, b, places) {
                            out.push(BOut { tile: (tx, tz), ..r });
                        }
                        if i % 500 == 0 {
                            eprintln!("frontage census: {i} / {}", sample.len());
                        }
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let mut results = results;
    results.sort_by(|a, b| a.rec["index"].as_u64().cmp(&b.rec["index"].as_u64()));

    // ---- summary
    let mut gate: BTreeMap<&str, [usize; 3]> = BTreeMap::new(); // elements, fails, buildings with a fail
    let mut fail_kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut per_tile_ms: BTreeMap<(i32, i32), f64> = BTreeMap::new();
    let (mut first_r, mut risers, mut treads, mut door_gap, mut roller_step, mut float_m, mut pl_step, mut roof) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut kerb: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_arch: BTreeMap<String, usize> = BTreeMap::new();
    let mut occ: BTreeMap<String, usize> = BTreeMap::new();
    let mut opening_types: BTreeMap<String, usize> = BTreeMap::new();
    for r in &results {
        *per_tile_ms.entry(r.tile).or_default() += r.plan_ms;
        let v = &r.rec;
        *by_arch.entry(v["archetype"].as_str().unwrap_or("?").to_string()).or_default() += 1;
        *occ.entry(v["occupancy"].as_str().unwrap_or("?").to_string()).or_default() += 1;
        for (k, n) in v["opening_types"].as_object().into_iter().flatten() {
            *opening_types.entry(k.clone()).or_default() += n.as_u64().unwrap_or(0) as usize;
        }
        let mut bump = |g: &'static str, n: usize, f: usize| {
            let e = gate.entry(g).or_default();
            e[0] += n;
            e[1] += f;
            e[2] += (f > 0) as usize;
        };
        let stairs = v["stairs"].as_array().cloned().unwrap_or_default();
        for g in ["g1", "g7", "g8"] {
            let f = stairs.iter().filter(|s| s[g] == "fail").count();
            bump(match g { "g1" => "G1", "g7" => "G7", _ => "G8" }, stairs.len(), f);
        }
        for s in &stairs {
            for f in s["g1_fails"].as_array().into_iter().flatten() {
                *fail_kinds.entry(format!("G1 {}", f.as_str().unwrap_or("?"))).or_default() += 1;
            }
            let rs: Vec<f64> = s["risers"].as_array().into_iter().flatten().filter_map(|x| x.as_f64()).collect();
            if let Some(f) = rs.first() {
                first_r.push(*f);
            }
            risers.extend(rs.iter().skip(1));
            treads.extend(s["treads"].as_array().into_iter().flatten().filter_map(|x| x.as_f64()));
        }
        let doors = v["doors"].as_array().cloned().unwrap_or_default();
        bump("G2", doors.len(), doors.iter().filter(|d| d["g2"] == "fail").count());
        for d in &doors {
            door_gap.extend(d["gap"].as_f64());
            if d["g2"] == "fail" {
                *fail_kinds.entry(format!("G2 {}", d["why"].as_str().unwrap_or("?"))).or_default() += 1;
            }
        }
        let rollers = v["rollers"].as_array().cloned().unwrap_or_default();
        bump("G3", rollers.len(), rollers.iter().filter(|d| d["g3"] == "fail").count());
        for d in &rollers {
            roller_step.extend(d["step"].as_f64());
            *kerb.entry(d["kerb"].as_str().unwrap_or("?").to_string()).or_default() += 1;
        }
        let base = &v["base"];
        bump("G4", base["stations"].as_u64().unwrap_or(0) as usize, (base["float_stations"].as_u64().unwrap_or(0) + base["buried_openings"].as_u64().unwrap_or(0)) as usize);
        float_m.extend(base["max_float"].as_f64().filter(|f| *f > 0.0));
        let g6 = &v["one_ground"];
        bump("G6", g6["stations"].as_u64().unwrap_or(0) as usize, g6["steps_over_t"].as_u64().unwrap_or(0) as usize);
        pl_step.extend(g6["max_step"].as_f64());
        roof.extend(v["roof_over_base"].as_f64());
    }
    let tile_ms: Vec<f64> = per_tile_ms.values().copied().collect();
    let gates: Value = gate
        .iter()
        .map(|(g, [n, f, b])| (g.to_string(), json!({"elements": n, "fail": f, "buildings_with_fail": b, "pass_share": if *n > 0 { json!(r3(1.0 - *f as f64 / *n as f64)) } else { json!(null) }})))
        .collect::<serde_json::Map<_, _>>()
        .into();
    let summary = json!({
        "tool": "native/eo-render/examples/frontage_census.rs",
        "step": step, "tiles_kept": tiles_kept, "tiles_all": all_tiles, "records_sampled": sample.len(), "buildings_measured": results.len(),
        "ground_plan_scale": eo_data::groundscale::scale(),
        "tolerances": {"T_lvl (level-change-vertical-max, row)": r3(t_lvl), "STATION_M": STATION_M, "SCAN_M": SCAN_M, "RISER_FLOOR_M": RISER_FLOOR_M, "OUT_M": OUT_M},
        "rows": {
            "dwelling": {"riser": [r3(rows.dwelling.riser_min_m), r3(rows.dwelling.riser_max_m)], "tread_min": r3(rows.dwelling.tread_min_m), "handrail_risers_min": rows.dwelling.handrail_risers_min, "guard": r3(rows.dwelling.guard_height_m), "landing_drop_max": r3(rows.landing_drop_dwelling_m)},
            "other": {"riser": [r3(rows.other.riser_min_m), r3(rows.other.riser_max_m)], "tread_min": r3(rows.other.tread_min_m), "guard": r3(rows.other.guard_height_m), "threshold_max": r3(rows.threshold_max_m)},
            "variation_max": r3(rows.dwelling.variation_max_m), "guard_drop": r3(rows.guard_drop_m), "bottom_riser_slope_max": r3(rows.bottom_riser_slope_max), "setback_stair_width_share_max": r3(rows.setback_stair_width_share_max),
        },
        "gates": gates,
        "fail_kinds": fail_kinds,
        "not_measured": {
            "G5": "collision: eo-player/examples/frontage_collision_census.rs",
            "G9-G12, G15-G17": "need the frontage planner (W2-2) and its switches",
            "G13": "a difference gate: roof_over_base and base_y are recorded per building for the after-run",
            "G14": "props anchored inside a frontage polygon: today's game draws no frontage polygons"
        },
        "distributions_m": {
            "first_riser_over_ground": quant(&first_r), "risers_after_first": quant(&risers), "treads": quant(&treads),
            "door_sill_minus_approach": quant(&door_gap), "roller_sill_minus_ground": quant(&roller_step),
            "base_float_max_per_building": quant(&float_m), "walk_minus_ground_inside_max_per_building": quant(&pl_step), "roof_over_base": quant(&roof),
        },
        "garage_kerbs": kerb,
        "archetypes": by_arch,
        "occupancy": occ,
        "front_opening_types_storey0": opening_types,
        "f0": {
            "plan_ms_per_tile": quant(&tile_ms), "street_tile_median_ms_reference": 757.0,
            "note": "plan_kit_building per building, summed over the sampled buildings of each kit tile, on 6 threads of a loaded machine (each call timed on its own thread)"
        },
        "seconds": {"setup": r3(setup_s), "total": r3(t_all.elapsed().as_secs_f64())},
    });
    let mut worst: Vec<(String, f64, String, String, f64, f64)> = vec![];
    for r in &results {
        let c = &r.rec["front_mid"];
        for (g, mag, note) in &r.worst {
            worst.push((g.clone(), *mag, note.clone(), r.rec["id"].as_str().unwrap_or("?").to_string(), c[0].as_f64().unwrap_or(0.0), c[1].as_f64().unwrap_or(0.0)));
        }
    }
    worst.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)));
    let s = eo_data::groundscale::scale();
    let mut csv = String::from("gate,building,x,z,lat,lon,mag,note\n");
    let mut per_gate: BTreeMap<String, usize> = BTreeMap::new();
    for (g, mag, note, id, x, z) in &worst {
        let k = per_gate.entry(g.clone()).or_default();
        *k += 1;
        if *k > 300 {
            continue;
        }
        csv.push_str(&format!("{g},{id},{x:.2},{z:.2},{:.6},{:.6},{mag:.3},\"{note}\"\n", 37.778 - z / s / 110574.0, -122.4194 + x / s / 87986.24747640654));
    }
    let doc = json!({"summary": summary, "buildings": results.iter().map(|r| r.rec.clone()).collect::<Vec<_>>()});
    std::fs::write(out_dir.join("frontage.json"), serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    std::fs::write(out_dir.join("frontage-worst.csv"), csv).unwrap();
    println!("{}", serde_json::to_string_pretty(&doc["summary"]).unwrap());
}

fn building(ctx: &Ctx, kc: &eo_kit::city::KitCity, b: usize, places: Option<&eo_data::places::PlaceIndex>) -> Option<BOut> {
    if kc.excluded.contains(&b) {
        return None;
    }
    let rec = &kc.records[b];
    let c = eo_kit::pipeline::classify_loaded(rec)?;
    // R0: a parking structure has its own decks and drives
    if c.archetype == eo_kit::classify::PARKING_STRUCTURE {
        return None;
    }
    let (_, front, _) = eo_kit::pipeline::resolve_frame(rec, &c, &kc.world, b as u32)?;
    if front.source != "street" && front.source != "service" {
        return None;
    }
    let sw = ctx.sw;
    let t0 = Instant::now();
    let (floor, foundation, _) = eo_render::kit::kit_floor(kc, sw, b as u32);
    let planned = eo_render::kit::plan_kit_building(kc, Some(sw), b as u32, floor.y)?;
    let plan_ms = t0.elapsed().as_secs_f64() * 1e3;
    let plan = &planned.plan;
    let base_y = if plan.base_y.is_nan() { floor.y } else { plan.base_y };
    // occupancy: the assessor's dwelling units (building metadata through the place index)
    let units = places.map(|p| p.by_building(&rec.key).iter().filter_map(|id| p.get(*id)).map(|pl| pl.residential_units).max().unwrap_or(0));
    let (occupancy, occ_name) = match units {
        Some(u) if u > 0 => (FrontageOccupancy::from_units(u), if u <= 2 { "dwelling" } else { "other" }),
        _ => (FrontageOccupancy::Other, "unknown (other rows)"),
    };
    let rows = ctx.rows.stair(occupancy);
    let t = ctx.t_lvl;
    let edge = |i: usize| planned.frame.edges.iter().find(|e| e.index == i);
    let fronts: Vec<&eo_kit::frame::Edge> = planned.frame.edges.iter().filter(|e| e.role == "front" || e.role == "front-secondary").collect();
    let all_parts: Vec<&Part> = plan.parts.iter().chain(&plan.stoop_parts).collect();
    let rails: Vec<&Part> = all_parts.iter().copied().filter(|p| p.kind.contains("rail") || p.kind.contains("guard") || p.kind.contains("balustrade")).collect();
    let stairs = group_stairs(&all_parts);
    let mut worst = vec![];
    // the lot the front stands in (a point a little inside the wall)
    let main_front = fronts.first().copied().or_else(|| planned.frame.edges.first())?;
    let (mx, mz) = main_front.basis.at(main_front.length * 0.5, -0.3);
    let lot = ctx.lots.and_then(|l| l.at(mx, mz));
    let (fmx, fmz) = main_front.basis.at(main_front.length * 0.5, 0.0);
    let stair_recs: Vec<Value> = stairs
        .iter()
        .map(|st| {
            let n = st.edge.and_then(edge).map(|e| [e.n.x, e.n.z]).unwrap_or([0.0, 0.0]);
            let o = measure_stair(ctx, st, rows, &rails, lot, n);
            worst.extend(o.worst);
            o.rec
        })
        .collect();
    // doors and garage doors on the fronts, storey 0
    let mut doors = vec![];
    let mut rollers = vec![];
    let mut opening_types: BTreeMap<String, usize> = BTreeMap::new();
    let mut buried = 0usize;
    for er in &plan.edges {
        let Some(e) = edge(er.index) else { continue };
        if !(e.role == "front" || e.role == "front-secondary") {
            continue;
        }
        for op in er.openings.iter().filter(|o| o.storey == 0) {
            *opening_types.entry(op.type_.clone()).or_default() += 1;
            let sm = 0.5 * (op.s0 + op.s1);
            let (ox, oz) = e.basis.at(sm, OUT_M);
            let outside = sw.surface_at(ox, oz, None);
            if op.y0 < outside - t && op.type_ != "roller" && op.type_ != "portal" && op.type_ != "open" {
                buried += 1;
                worst.push(("G4".into(), outside - op.y0, format!("{} sill under the ground outside", op.type_)));
            }
            if op.type_ == "entrance" {
                // a stair serving the door: on its edge, over its span; its top level
                let covering = stairs.iter().filter(|st| st.edge == Some(er.index) && st.s0 <= op.s1 + COVER_M && st.s1 >= op.s0 - COVER_M).map(|st| {
                    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
                    for p in &st.parts {
                        let (a, b) = w_range(p);
                        lo = lo.min(a);
                        hi = hi.max(b);
                    }
                    let h = |w: f64| st.parts.iter().filter_map(|p| top_at(p, w)).reduce(f64::max).unwrap_or(f64::MIN);
                    h(lo + 0.02).max(h(hi - 0.02))
                }).reduce(f64::max);
                // a passage mouth (a tunnel entry): the stair in it climbs over the opening's own
                // head to a door of its own, so the mouth's sill meets the ground outside
                let passage = covering.is_some_and(|top| top > op.y1);
                let served = covering.filter(|_| !passage);
                let approach = served.unwrap_or(outside);
                let gap = op.y0 - approach;
                let max_gap = if occupancy == FrontageOccupancy::Dwelling { ctx.rows.landing_drop_dwelling_m } else { ctx.rows.threshold_max_m };
                let why = if gap < -t {
                    Some("approach-over-sill")
                } else if gap > max_gap + t {
                    Some(if served.is_some() { "stair-top-under-sill" } else { "door-over-ground-no-stair" })
                } else {
                    None
                };
                if let Some(w) = why {
                    worst.push(("G2".into(), gap.abs(), w.into()));
                }
                doors.push(json!({"s": [r3(op.s0), r3(op.s1)], "sill": r3(op.y0), "approach": r3(approach), "stair": served.is_some(), "passage": passage, "gap": r3(gap), "outside_layer": format!("{:?}", sw.paved_layer_at(ox, oz)), "g2": if why.is_some() { "fail" } else { "pass" }, "why": why}));
            } else if op.type_ == "roller" {
                let step = op.y0 - outside;
                // the kerb out along the normal: the layers met before the carriageway
                let mut seen: Vec<Layer> = vec![];
                let mut kerb = "no-kerb-in-reach";
                let mut d = OUT_M;
                while d <= WALK_SEARCH_M {
                    let (x, z) = e.basis.at(sm, d);
                    match sw.paved_layer_at(x, z) {
                        Some(Layer::Carriageway) => {
                            kerb = if seen.iter().rev().take(15).any(|l| *l == Layer::Ramp) { "cut" } else if seen.iter().rev().take(15).any(|l| matches!(l, Layer::CurbTop | Layer::CurbFace)) { "full-kerb" } else { "no-kerb-drawn" };
                            break;
                        }
                        Some(l) => seen.push(l),
                        None => {}
                    }
                    d += WALK_STEP_M;
                }
                let step_ok = step.abs() <= rows.riser_max_m + t;
                let g3 = if step_ok && kerb != "full-kerb" { "pass" } else { "fail" };
                if g3 == "fail" {
                    worst.push(("G3".into(), step.abs(), format!("{kerb}, sill step {step:.3} m")));
                }
                rollers.push(json!({"s": [r3(op.s0), r3(op.s1)], "sill": r3(op.y0), "step": r3(step), "kerb": kerb, "g3": g3}));
            }
        }
    }
    // G4 base and G6 one ground at stations along the fronts
    let (mut stations, mut float_n, mut max_float) = (0usize, 0usize, 0.0f64);
    let (mut g6_n, mut g6_steps, mut g6_max) = (0usize, 0usize, 0.0f64);
    let mut walk_mid: Option<(f64, f64)> = None;
    for e in &fronts {
        let n_st = (e.length / STATION_M).floor() as usize;
        for k in 0..=n_st {
            let s = (k as f64 * STATION_M).min(e.length);
            let (x, z) = e.basis.at(s, OUT_M);
            let g = sw.surface_at(x, z, None);
            stations += 1;
            let fl = foundation.bottom_y - g;
            if fl > t {
                float_n += 1;
                max_float = max_float.max(fl);
            }
            // the walk's back edge out of the wall, and the ground just inside it
            let mut d = WALK_STEP_M * 0.5;
            let mut found = None;
            while d < WALK_SEARCH_M {
                let (x, z) = e.basis.at(s, d);
                if let Some(w) = sw.walk_level_beside(x, z, None) {
                    found = Some((d, w));
                    break;
                }
                d += WALK_STEP_M;
            }
            if let Some((dw, wy)) = found {
                if std::ptr::eq(*e, main_front) && (s - e.length * 0.5).abs() < STATION_M {
                    walk_mid = Some((dw, wy));
                }
                if dw > 2.0 * WALK_STEP_M {
                    let (ix, iz) = e.basis.at(s, dw - WALK_STEP_M);
                    let inside_y = sw.surface_at(ix, iz, None);
                    let step = wy - inside_y;
                    g6_n += 1;
                    if step.abs() > t {
                        g6_steps += 1;
                    }
                    g6_max = g6_max.max(step.abs());
                }
            }
        }
    }
    if float_n > 0 {
        worst.push(("G4".into(), max_float, format!("{float_n} stations with the base over the ground")));
    }
    if g6_steps > 0 {
        worst.push(("G6".into(), g6_max, format!("{g6_steps} of {g6_n} stations step at the walk's back edge")));
    }
    Some(BOut {
        rec: json!({
            "index": b, "id": rec.id, "key": rec.key, "archetype": c.archetype, "front_source": front.source, "occupancy": occ_name, "units": units,
            "year_built": if rec.year_built.is_finite() && rec.year_built > 0.0 { json!(rec.year_built) } else { json!(null) },
            "front_mid": [r3(fmx), r3(fmz)], "lot": lot.is_some(),
            "floor_y": r3(floor.y), "base_y": r3(base_y), "foundation_bottom": r3(foundation.bottom_y),
            // (the envelope is planned over the base: its roof top is a height over base_y)
            "roof_over_base": r3(plan.envelope.roof_top), "roof_top": r3(base_y + plan.envelope.roof_top),
            "parts_top": r3(all_parts.iter().map(|p| p.y1).fold(f64::MIN, f64::max)),
            "walk_mid": walk_mid.map(|(d, y)| json!({"distance": r3(d), "level": r3(y), "minus_floor": r3(y - floor.y)})),
            "plan_ms": r3(plan_ms),
            "stairs": stair_recs, "doors": doors, "rollers": rollers, "opening_types": opening_types,
            "base": {"stations": stations, "float_stations": float_n, "max_float": r3(max_float), "buried_openings": buried},
            "one_ground": {"stations": g6_n, "steps_over_t": g6_steps, "max_step": r3(g6_max)},
        }),
        worst,
        plan_ms,
        tile: (0, 0),
    })
}
