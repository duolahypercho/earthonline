//! Citywide, by sampling: the ground in front of the kit's residential houses.
//! For every `step`-th kit record of a residential archetype with a street (or
//! service) front, measured at the planned frame's own front edge (the real
//! front, whatever `--row-front-floor` says), out along its normal:
//!
//! * the walk level (the first drawn walk within 25 m) minus the floor the kit
//!   cooks the house on (`kit::kit_floor`, with the switches as set);
//! * the bare ground in front: metres of drawn ground that is neither hard
//!   street surface (carriageway, kerb top, ramp, or sidewalk: the walk, the
//!   frontage, and with `--front-yards` the front yard; a bank or the street
//!   ground's lattice is bare) nor a building, between the wall and the walk,
//!   at the front's middle and, the worst, at five stations along it;
//! * the wall to the walk's back edge.
//!
//! `EO_SCAN_ROW_FRONT`, `EO_SCAN_WALK_FLOOR`, `EO_SCAN_YARDS` = 0 or 1 set
//! `--row-front-floor`, `--front-walk-floor` and `--front-yards` (unset: their
//! defaults); `EO_SCAN_GROUND_LEVEL=1` sets `--ground-level` (its planned
//! fronts from this scan's own planner city; the yard's planted ground, a
//! street `Layer::Ground` in the street tiles, counts as covered). No GPU.
//!   cargo run --release -p eo-render --example front_yard_scan -- [step=11]

use eo_kit::city::KitCity;
use eo_render::kit::kit_floor;
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::collections::BTreeMap;
use std::sync::Arc;

const RESIDENTIAL: &[&str] = &["stucco-row", "victorian-row", "edwardian-flats", "cottage-garage", "midcentury-stucco", "period-paint", "bay-window-apartment"];
const WALK_SEARCH_M: f64 = 25.0;
const STEP_M: f64 = 0.1;

fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((p / 100.0) * (v.len() - 1) as f64).round() as usize]
}

fn env_switch(name: &str) -> Option<bool> {
    std::env::var(name).ok().and_then(|v| match v.as_str() {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    })
}

#[derive(Default)]
struct Tally {
    n: usize,
    no_walk: usize,
    gap: Vec<f64>,
    bare_mid: Vec<f64>,
    bare_worst: Vec<f64>,
    wall_walk: Vec<f64>,
    bare_drop: Vec<f64>,
}

fn main() {
    let step: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(11);
    if let Some(on) = env_switch("EO_SCAN_ROW_FRONT") {
        eo_kit::pipeline::set_row_front_floor(on);
    }
    if let Some(on) = env_switch("EO_SCAN_WALK_FLOOR") {
        eo_street::grounding::set_front_walk_floor(on);
    }
    if let Some(on) = env_switch("EO_SCAN_YARDS") {
        eo_street::grounding::set_front_yards(on);
    }
    if let Some(on) = env_switch("EO_SCAN_GROUND_LEVEL") {
        eo_render::ground_level::set(on);
    }
    // (`--one-ground`, on in the play look) `EO_SCAN_ONE_GROUND=1` / `0`; unset: off, as before
    eo_street::StreetOptions::publish_street_fill().unwrap();
    eo_data::one_ground::set(env_switch("EO_SCAN_ONE_GROUND").unwrap_or(false));
    println!(
        "row-front-floor {}  front-walk-floor {}  front-yards {}  ground-level {}  one-ground {}  ground plan x{}",
        eo_kit::pipeline::row_front_floor(),
        eo_street::grounding::front_walk_floor(),
        eo_street::grounding::front_yards(),
        eo_street::grounding::ground_level(),
        eo_data::one_ground::on(),
        eo_data::groundscale::scale()
    );
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = Arc::new(eo_data::City::load(&paths).unwrap());
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let sw = Arc::new(StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev.clone()), carpet_lift: lift }, BuildingIndex::new(rings)));
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let kc = KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
    // (`--ground-level`) the planned fronts from this city (outside eo-app no kit city is spawned)
    let kc = Arc::new(kc);
    eo_render::ground_level::set_city(kc.clone());
    // (only the street tiles' own surfaces are read here: their `Layer::Ground` is a yard's planting)
    let planted = eo_street::grounding::ground_level();
    let mut by: BTreeMap<&'static str, Tally> = BTreeMap::new();
    let mut worst: Vec<(f64, String, [f64; 2])> = vec![];
    // garages, driveways, entrances, paths, bed m, lawn m, yard m, houses dressed, quads
    let mut dress = [0.0f64; 9];
    // bare > 2 m at the middle: the walk past the yard reach, a carriageway crossed first, other
    let mut causes = [0usize; 3];
    // bare: no hard street surface drawn (a bank or the street ground's lattice is bare ground)
    let bare_at = |x: f64, z: f64| {
        let layer = sw.paved_layer_at(x, z);
        !(matches!(layer, Some(Layer::Sidewalk | Layer::Carriageway | Layer::CurbTop | Layer::Ramp)) || (planted && layer == Some(Layer::Ground))) && !sw.buildings.contains(x, z)
    };
    for b in (0..kc.records.len()).step_by(step) {
        if kc.excluded.contains(&b) {
            continue;
        }
        let rec = &kc.records[b];
        let Some(c) = eo_kit::pipeline::classify_loaded(rec) else { continue };
        if !RESIDENTIAL.contains(&c.archetype) {
            continue;
        }
        let Some((frame, front, _)) = eo_kit::pipeline::resolve_frame(rec, &c, &kc.world, b as u32) else { continue };
        if front.source != "street" && front.source != "service" {
            continue;
        }
        let e = &frame.edges[frame.front_edge_index];
        let t = by.entry(c.archetype).or_default();
        t.n += 1;
        let (o, n) = ([e.start.x, e.start.z], [e.n.x, e.n.z]);
        let at = |s: f64, d: f64| (o[0] + e.u.x * s + n[0] * d, o[1] + e.u.z * s + n[1] * d);
        // the walk before the front's middle
        let mid = e.length * 0.5;
        let walk = (0..=(WALK_SEARCH_M / STEP_M) as usize).find_map(|k| {
            let d = k as f64 * STEP_M;
            let (x, z) = at(mid, d);
            sw.walk_level_beside(x, z, None).map(|w| (d, w))
        });
        let Some((walk_d, walk_y)) = walk else {
            t.no_walk += 1;
            continue;
        };
        let (floor, _, _) = kit_floor(&kc, &sw, b as u32);
        t.gap.push(walk_y - floor.y);
        // (`--front-yards`) what the kit dresses the yard with
        if eo_street::grounding::front_yards() {
            if let Some(y) = eo_kit::pipeline::plan_building(rec, &kc.world, b as u32, floor.y).and_then(|p| eo_render::front_yard::plan(&p, &sw, b as u32)) {
                dress[0] += y.garages as f64;
                dress[1] += y.driveways as f64;
                dress[2] += y.entries as f64;
                dress[3] += y.paths as f64;
                dress[4] += y.bed_m;
                dress[5] += y.lawn_m;
                dress[6] += y.yard_m;
                dress[7] += 1.0;
                dress[8] += y.quads.len() as f64;
            }
        }
        t.wall_walk.push(walk_d);
        // the bare ground between the wall and the walk, at five stations
        let mut bare_mid = 0.0;
        let mut bare_worst: f64 = 0.0;
        for (k, f) in [0.1, 0.3, 0.5, 0.7, 0.9].iter().enumerate() {
            let s = e.length * f;
            let mut bare = 0.0;
            let mut d = STEP_M * 0.5;
            while d < WALK_SEARCH_M {
                let (x, z) = at(s, d);
                if sw.walk_level_beside(x, z, None).is_some() {
                    break;
                }
                if bare_at(x, z) {
                    bare += STEP_M;
                    if k == 2 {
                        t.bare_drop.push(walk_y - sw.surface_at(x, z, None));
                    }
                }
                d += STEP_M;
            }
            if k == 2 {
                bare_mid = bare;
            }
            bare_worst = bare_worst.max(bare);
        }
        t.bare_mid.push(bare_mid);
        t.bare_worst.push(bare_worst);
        if bare_mid > 2.0 {
            let (x, z) = at(mid, 0.0);
            worst.push((bare_mid, format!("{} {}", rec.id, c.archetype), [x, z]));
            // why: the walk past the street pass's yard reach, a carriageway before the walk
            // (the house's side of the street has no walk drawn), or neither
            let crossed = (1..(walk_d / STEP_M) as usize).any(|k| {
                let (x, z) = at(mid, k as f64 * STEP_M);
                sw.paved_layer_at(x, z) == Some(Layer::Carriageway)
            });
            let why = if crossed { 1 } else if walk_d > eo_street::mesh::FRONT_YARD_REACH_M { 0 } else { 2 };
            causes[why] += 1;
        }
    }
    let share = |v: &[f64], f: &dyn Fn(f64) -> bool| 100.0 * v.iter().filter(|g| f(**g)).count() as f64 / v.len().max(1) as f64;
    let line = |name: &str, t: &Tally| {
        println!(
            "{name:22} n {:5}  no walk in 25 m {:4.1} %  walk-floor p10 {:6.3} p50 {:6.3} p90 {:6.3} m, > 5 cm under the walk {:4.1} %, > 5 cm over {:4.1} %  wall->walk p50 {:5.2} p90 {:5.2} m  bare ground mid p50 {:4.2} p90 {:4.2} m, > 2 m {:4.1} %  worst of 5 stations p90 {:4.2} m, > 2 m {:4.1} %  bare ground under the walk p50 {:5.2} m",
            t.n,
            100.0 * t.no_walk as f64 / t.n.max(1) as f64,
            pct(&t.gap, 10.0),
            pct(&t.gap, 50.0),
            pct(&t.gap, 90.0),
            share(&t.gap, &|g| g > 0.05),
            share(&t.gap, &|g| g < -0.05),
            pct(&t.wall_walk, 50.0),
            pct(&t.wall_walk, 90.0),
            pct(&t.bare_mid, 50.0),
            pct(&t.bare_mid, 90.0),
            share(&t.bare_mid, &|g| g > 2.0),
            pct(&t.bare_worst, 90.0),
            share(&t.bare_worst, &|g| g > 2.0),
            pct(&t.bare_drop, 50.0),
        );
    };
    println!("every {step}th kit record; residential houses with a street or service front, measured at the frame's own front:");
    let mut all = Tally::default();
    for (a, t) in &by {
        line(a, t);
        all.n += t.n;
        all.no_walk += t.no_walk;
        all.gap.extend(&t.gap);
        all.bare_mid.extend(&t.bare_mid);
        all.bare_worst.extend(&t.bare_worst);
        all.wall_walk.extend(&t.wall_walk);
        all.bare_drop.extend(&t.bare_drop);
    }
    line("ALL", &all);
    println!(
        "wall->walk > {} m (the street pass's yard reach): {:.1} %",
        eo_street::mesh::FRONT_YARD_REACH_M,
        100.0 * all.wall_walk.iter().filter(|d| **d > eo_street::mesh::FRONT_YARD_REACH_M).count() as f64 / all.wall_walk.len().max(1) as f64
    );
    let ww = &all.wall_walk;
    println!(
        "wall->walk p92 {:.1} p94 {:.1} p95 {:.1} p96 {:.1} p98 {:.1} m; bare > 2 m at the middle: {} with the walk past the yard reach, {} with a carriageway before the walk (no walk drawn on the house's side), {} other",
        pct(ww, 92.0), pct(ww, 94.0), pct(ww, 95.0), pct(ww, 96.0), pct(ww, 98.0), causes[0], causes[1], causes[2]
    );
    if dress[7] > 0.0 {
        println!(
            "front-yard dressing: {} houses dressed; garage doors {} with a driveway {} ({:.1} %); entrances {} with a path {} ({:.1} %); of {:.0} m of yard front, beds {:.0} m ({:.1} %), lawn {:.0} m ({:.1} %); {:.0} quads a house",
            dress[7], dress[0], dress[1], 100.0 * dress[1] / dress[0].max(1.0), dress[2], dress[3], 100.0 * dress[3] / dress[2].max(1.0), dress[6], dress[4], 100.0 * dress[4] / dress[6].max(1.0), dress[5], 100.0 * dress[5] / dress[6].max(1.0), dress[8] / dress[7]
        );
    }
    worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let s = eo_data::groundscale::scale();
    for (bare, id, p) in worst.iter().take(12) {
        println!("  bare {bare:5.1} m  {id}  front mid ({:.1}, {:.1})  lat {:.6} lon {:.6}", p[0], p[1], 37.778 - p[1] / s / 110574.0, -122.4194 + p[0] / s / 87986.24747640654);
    }
}
