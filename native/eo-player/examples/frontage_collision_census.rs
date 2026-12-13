//! The street-to-house frontage collision census (frontage design v2, gate
//! G5): what the body stands on where the house meets its street, against
//! what is drawn there. Headless, no GPU.
//!
//!   EO_SCAN_STEP=16 cargo run --release -p eo-player --example frontage_collision_census -- [out-dir]
//!
//! Sample: the kit tiles (128 m, a building in the tile of its ring's vertex
//! mean) whose key hashes to 0 mod `EO_SCAN_STEP` (splitmix64 of the packed
//! key, `street_scan`'s `sample_keys`): the same buildings as
//! `eo-render/examples/frontage_census.rs`. The kit's street-front floor is
//! eo-render's `kit_floor` (the street world's `street_front_floor` at the
//! frame's front edge), the plan `eo_kit::pipeline::plan_building` at it, with
//! the High tier's kit switches.
//!
//! The world: the street as the frontage census builds it
//! (`StreetWorld::build` on `StreetCity::load`, play's street switches), its
//! ground through `StreetGround` and, when mountain collision is on, the
//! cooked relief over it (`WorldGround::with_detail_or_cached_relief`, as the
//! collision census); every `City.buildings` record as `BuildingSet::from_city`
//! with the construction lift. Each sampled tile is cooked with
//! `eo_player::world::cook_tile`, its eight neighbours with it, and rays are
//! cast down at the colliders in each collider's own frame (as the collision
//! census). Not built here (they stand on few fronts): the grade-separated
//! structures, landmark decks and Golden Gate Park's ground.
//!
//! Measured per building:
//! * frontage stations: every `STATION_M` along each front and every
//!   `STATION_M` out from `OUT_M` to `WALK_PAST_M` past the walk's back edge,
//!   a ray down from over the drawn surface: no collider within reach (a
//!   hole), the collider over the drawn surface (a lid or step the eye does
//!   not see) or under it (the body sinks) by more than `T_COL`, a hit on a
//!   building prism, and the drawn sidewalk inside a building prism;
//! * stair treads: a ray down at the middle of each drawn tread: the tread
//!   collided (within `T_COL`), or the body falls through it to the ground
//!   or stands on a prism over it.
//!
//! Writes `<out-dir>/frontage-collision.json` and
//! `<out-dir>/frontage-collision-worst.csv`. Default out-dir:
//! `~/Code/earth/streets-ground-evidence/tracks/frontage-data/census`.
//! `EO_SCAN_THREADS` (default 6).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use eo_kit::elevation::{Part, Shape as PShape};
use eo_player::street_ground::StreetGround;
use eo_player::world::{self, BuildingSet, GroundProvider, TileKey};
use eo_player::WorldGround;
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain};
use glam::DVec3;
use rapier3d::prelude::*;
use serde_json::{Value, json};

/// The character controller's own ground contact tolerance (design 8.4).
const T_COL: f64 = eo_player::tuning::kerb::GROUND_CONTACT_TOLERANCE_M;
/// Stations along and out of a front: the footprint data's simplification
/// (Douglas-Peucker 0.25 m, `sf-footprints.NOTICE.txt`; design 8.4).
const STATION_M: f64 = 0.25;
/// The first station out of the wall (m): the frontage census's `OUT_M`.
const OUT_M: f64 = 0.15;
/// Stations go this far past the walk's back edge (m): the walk's first two
/// stations, where the frontage meets the public walk.
const WALK_PAST_M: f64 = 0.5;
/// The walk is looked for this far out of a front (m), and the step.
const WALK_SEARCH_M: f64 = 25.0;
const WALK_STEP_M: f64 = 0.1;
/// A ray starts this far over the drawn surface and reaches this far under
/// it (m): the collision census's `RAY_START_ABOVE_M` and `FLOOR_REACH_M`.
const RAY_START_ABOVE_M: f64 = 0.5;
const FLOOR_REACH_M: f64 = 2.0;

fn key_hash(k: (i32, i32)) -> u64 {
    let mut z = ((k.0 as u32 as u64) << 32 | k.1 as u32 as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn env_num(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// A collider and its box (the collision census's `Shape`, casting only).
struct Shape {
    c: Collider,
    prism: bool,
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Shape {
    fn new(c: Collider, prism: bool) -> Self {
        let a = c.compute_aabb();
        Self { lo: [a.mins.x as f64, a.mins.y as f64, a.mins.z as f64], hi: [a.maxs.x as f64, a.maxs.y as f64, a.maxs.z as f64], c, prism }
    }

    fn cast(&self, o: DVec3, dir: DVec3, max: f64) -> Option<f64> {
        let e = o + dir * max;
        let (lo, hi) = (o.min(e), o.max(e));
        if lo.x > self.hi[0] || hi.x < self.lo[0] || lo.y > self.hi[1] || hi.y < self.lo[1] || lo.z > self.hi[2] || hi.z < self.lo[2] {
            return None;
        }
        let pose = self.c.position();
        let off = o - DVec3::new(pose.translation.x as f64, pose.translation.y as f64, pose.translation.z as f64);
        let inv = pose.rotation.inverse();
        let ray = Ray::new(inv * Vector::new(off.x as f32, off.y as f32, off.z as f32), inv * Vector::new(dir.x as f32, dir.y as f32, dir.z as f32));
        self.c.shape().cast_local_ray(&ray, max as f32, true).map(f64::from)
    }
}

/// The first collider met going down from `top` within `reach`: (its height, a prism?).
fn down(shapes: &[Shape], x: f64, z: f64, top: f64, reach: f64) -> Option<(f64, bool)> {
    let mut best: Option<(f64, bool)> = None;
    for s in shapes {
        let limit = best.map_or(reach, |b| b.0);
        if let Some(t) = s.cast(DVec3::new(x, top, z), DVec3::NEG_Y, limit) {
            if best.is_none_or(|b| t < b.0) {
                best = Some((t, s.prism));
            }
        }
    }
    best.map(|(t, p)| (top - t, p))
}

fn in_prism(prisms: &[world::Prism], x: f64, y: f64, z: f64) -> bool {
    prisms.iter().any(|p| x >= p.min[0] && x <= p.max[0] && z >= p.min[1] && z <= p.max[1] && y > p.base_y && y < p.top_y && world::point_in_ring(x, z, &p.ring))
}

/// The highest drawn top of a stair part over the line `w`.
fn top_at(p: &Part, w: f64) -> Option<f64> {
    match &p.shape {
        PShape::Box => (w >= p.w0.min(p.w1) - 1e-9 && w <= p.w0.max(p.w1) + 1e-9).then_some(p.y1),
        PShape::Profile(pts) => {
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

fn is_stair(p: &Part) -> bool {
    (matches!(p.shape, PShape::Profile(_)) && ["stoop", "entry-stoop", "entry-steps"].contains(&p.kind.as_str()))
        || (matches!(p.shape, PShape::Box) && (p.kind == "stoop-step" || (p.kind == "canopy" && p.meta.get("part").and_then(|v| v.as_str()) == Some("entry-step"))))
}

fn kit_floor(kc: &eo_kit::city::KitCity, sw: &StreetWorld, b: u32) -> eo_street::grounding::Floor {
    let rec = &kc.records[b as usize];
    let ring: Vec<[f64; 2]> = rec.polygon.iter().map(|p| [p.x, p.z]).collect();
    let front = eo_kit::pipeline::classify_loaded(rec).and_then(|c| eo_kit::pipeline::resolve_frame(rec, &c, &kc.world, b)).and_then(|(frame, front, _)| {
        if front.source != "street" && front.source != "service" {
            return None;
        }
        let fi = eo_kit::pipeline::front_edge_index(&frame, &front);
        frame.edges.iter().find(|e| e.index == fi).map(|e| eo_street::grounding::FrontEdge { start: [e.start.x, e.start.z], u: [e.u.x, e.u.z], n: [e.n.x, e.n.z], length: e.length })
    });
    sw.street_front_floor(&ring, front.as_ref())
}

#[derive(Default, Clone)]
struct Tot {
    stations: usize,
    hole: usize,
    over: usize,
    over_paved: usize,
    under: usize,
    under_paved: usize,
    on_prism: usize,
    sidewalk: usize,
    sidewalk_in_prism: usize,
    treads: usize,
    tread_collided: usize,
    tread_falls: usize,
    tread_on_prism: usize,
}

impl Tot {
    fn add(&mut self, o: &Tot) {
        self.stations += o.stations;
        self.hole += o.hole;
        self.over += o.over;
        self.over_paved += o.over_paved;
        self.under += o.under;
        self.under_paved += o.under_paved;
        self.on_prism += o.on_prism;
        self.sidewalk += o.sidewalk;
        self.sidewalk_in_prism += o.sidewalk_in_prism;
        self.treads += o.treads;
        self.tread_collided += o.tread_collided;
        self.tread_falls += o.tread_falls;
        self.tread_on_prism += o.tread_on_prism;
    }
    fn json(&self) -> Value {
        let share = |a: usize, b: usize| if b > 0 { json!(r3(a as f64 / b as f64)) } else { json!(null) };
        json!({
            "stations": self.stations, "hole": self.hole, "collider_over_drawn": self.over, "of_it_on_paving": self.over_paved, "collider_under_drawn": self.under, "of_it_on_paving_under": self.under_paved, "on_prism": self.on_prism,
            "pass_share": share(self.stations - self.hole - self.over - self.under, self.stations),
            "sidewalk_stations": self.sidewalk, "sidewalk_in_prism": self.sidewalk_in_prism, "sidewalk_in_prism_share": share(self.sidewalk_in_prism, self.sidewalk),
            "treads": self.treads, "tread_collided": self.tread_collided, "tread_falls_through": self.tread_falls, "tread_on_prism": self.tread_on_prism,
            "tread_collided_share": share(self.tread_collided, self.treads),
        })
    }
}

fn main() {
    let t_all = Instant::now();
    let step = env_num("EO_SCAN_STEP", 16).max(1);
    let threads = env_num("EO_SCAN_THREADS", 6).max(1);
    let out_dir = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join("Code/earth/streets-ground-evidence/tracks/frontage-data/census")
    });
    std::fs::create_dir_all(&out_dir).unwrap();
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
    let city = eo_data::City::load(&paths).unwrap();
    let elevation = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let sw = Arc::new(StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: elevation.clone(), carpet_lift: lift }, BuildingIndex::new(rings)));
    let sg = Arc::new(StreetGround::new(sw.clone(), None));
    let mountain = eo_player::world_ground::mountain_collision_enabled();
    let relief_cached = eo_hills::relief::file_path(&eo_hills::cache_dir()).is_file();
    let ground: Arc<dyn GroundProvider> = if mountain {
        Arc::new(WorldGround::with_farshore(sg.clone(), elevation.clone(), None).with_detail_or_cached_relief().with_outcrops(None))
    } else {
        sg.clone()
    };
    let terrain = match (mountain, relief_cached) {
        (false, _) => "street carpet (mountain collision off)",
        (true, true) => "cooked relief over the street carpet",
        (true, false) => "street carpet and elevation (no relief in the cache)",
    };
    let placement: serde_json::Value = serde_json::from_str(include_str!("../../eo-assets/data/authored-placement.json")).unwrap();
    let construction_lift = placement["constructionLiftM"].as_f64().expect("constructionLiftM");
    let buildings = BuildingSet::from_city(&city, construction_lift);
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let kc = eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
    let setup_s = t_all.elapsed().as_secs_f64();
    eprintln!("frontage collision census: setup {setup_s:.1} s ({terrain})");

    // the sample (as the frontage census)
    let mut by_tile: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
    for (i, b) in city.buildings.iter().enumerate() {
        if b.ring.is_empty() {
            continue;
        }
        let (cx, cz) = b.ring.iter().fold((0.0f64, 0.0f64), |a, p| (a.0 + p[0] as f64, a.1 + p[1] as f64));
        let n = b.ring.len() as f64;
        by_tile.entry(((cx / n / 128.0).floor() as i32, (cz / n / 128.0).floor() as i32)).or_default().push(i);
    }
    let tiles: Vec<((i32, i32), Vec<usize>)> = by_tile.into_iter().filter(|(k, _)| step <= 1 || key_hash(*k) % step as u64 == 0).collect();
    eprintln!("frontage collision census: step {step}: {} kit tiles", tiles.len());
    let next = AtomicUsize::new(0);
    let results: Vec<(Value, Tot, Vec<(String, f64, f64, f64, String)>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                let (tiles, next, sw, ground, buildings, kc) = (&tiles, &next, &sw, &ground, &buildings, &kc);
                sc.spawn(move || {
                    let mut out = vec![];
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((key, bs)) = tiles.get(i) else { break };
                        // the tile's world: its colliders and its eight neighbours' (the kit tile is the player tile)
                        let mut shapes: Vec<Shape> = vec![];
                        let mut prisms: Vec<world::Prism> = vec![];
                        for dz in -1..=1 {
                            for dx in -1..=1 {
                                let t = world::cook_tile(TileKey { x: key.0 + dx, z: key.1 + dz }, ground.as_ref(), buildings);
                                let pc: HashSet<usize> = t.building_colliders.iter().map(|(_, k)| *k).collect();
                                shapes.extend(t.colliders.iter().enumerate().map(|(k, c)| Shape::new(c.clone(), pc.contains(&k))));
                                prisms.extend(t.prisms.iter().cloned());
                            }
                        }
                        for &b in bs {
                            if let Some(r) = building(sw, kc, b, &shapes, &prisms) {
                                out.push(r);
                            }
                        }
                        if i % 50 == 0 {
                            eprintln!("frontage collision census: tile {i} / {}", tiles.len());
                        }
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let mut all = Tot::default();
    let mut by_arch: BTreeMap<String, Tot> = BTreeMap::new();
    let mut worst: Vec<(String, f64, f64, f64, String)> = vec![];
    let mut recs = vec![];
    for (rec, t, w) in results {
        all.add(&t);
        by_arch.entry(rec["archetype"].as_str().unwrap_or("?").to_string()).or_default().add(&t);
        worst.extend(w);
        recs.push(rec);
    }
    recs.sort_by_key(|r| r["index"].as_u64());
    worst.sort_by(|a, b| a.0.cmp(&b.0).then(b.4.cmp(&a.4)).then(b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal)));
    // one site per 4 m cell per kind, the largest
    let mut seen: HashMap<(String, i64, i64), ()> = HashMap::new();
    let mut csv = String::from("kind,building,x,z,lat,lon,mag\n");
    let mut per_kind: BTreeMap<String, usize> = BTreeMap::new();
    for (kind, x, z, mag, id) in &worst {
        if seen.insert((kind.clone(), (x / 4.0).floor() as i64, (z / 4.0).floor() as i64), ()).is_some() {
            continue;
        }
        let k = per_kind.entry(kind.clone()).or_default();
        *k += 1;
        if *k > 300 {
            continue;
        }
        csv.push_str(&format!("{kind},{id},{x:.2},{z:.2},{:.6},{:.6},{mag:.3}\n", 37.778 - z / 110574.0, -122.4194 + x / 87986.24747640654));
    }
    let summary = json!({
        "tool": "native/eo-player/examples/frontage_collision_census.rs",
        "step": step, "kit_tiles": tiles.len(), "buildings_measured": recs.len(), "terrain": terrain,
        "tolerances": {"T_COL (GROUND_CONTACT_TOLERANCE_M)": T_COL, "STATION_M": STATION_M, "OUT_M": OUT_M, "WALK_PAST_M": WALK_PAST_M, "RAY_START_ABOVE_M": RAY_START_ABOVE_M, "FLOOR_REACH_M": FLOOR_REACH_M},
        "g5": all.json(),
        "by_archetype": by_arch.iter().map(|(k, v)| (k.clone(), v.json())).collect::<serde_json::Map<_, _>>(),
        "not_built": "grade-separated structures, landmark decks, Golden Gate Park's ground (as the collision census lists them, they stand on few fronts)",
        "drawn_off_paving": "off the street paving the drawn surface is read as the street world's ground carpet (surface_at); play draws the detail ground there, which headless is not installed, so mismatches off paving (collider_over_drawn less of_it_on_paving) measure the relief against the carpet, not a verified visible gap",
        "seconds": {"setup": r3(setup_s), "total": r3(t_all.elapsed().as_secs_f64())},
    });
    let doc = json!({"summary": summary, "buildings": recs});
    std::fs::write(out_dir.join("frontage-collision.json"), serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    std::fs::write(out_dir.join("frontage-collision-worst.csv"), csv).unwrap();
    println!("{}", serde_json::to_string_pretty(&doc["summary"]).unwrap());
}

fn building(sw: &StreetWorld, kc: &eo_kit::city::KitCity, b: usize, shapes: &[Shape], prisms: &[world::Prism]) -> Option<(Value, Tot, Vec<(String, f64, f64, f64, String)>)> {
    if kc.excluded.contains(&b) {
        return None;
    }
    let rec = &kc.records[b];
    let c = eo_kit::pipeline::classify_loaded(rec)?;
    if c.archetype == eo_kit::classify::PARKING_STRUCTURE {
        return None;
    }
    let (frame, front, _) = eo_kit::pipeline::resolve_frame(rec, &c, &kc.world, b as u32)?;
    if front.source != "street" && front.source != "service" {
        return None;
    }
    let floor = kit_floor(kc, sw, b as u32);
    let planned = eo_kit::pipeline::plan_building(rec, &kc.world, b as u32, floor.y)?;
    let mut t = Tot::default();
    let mut worst = vec![];
    let id = rec.id.clone();
    for e in frame.edges.iter().filter(|e| e.role == "front" || e.role == "front-secondary") {
        let n_st = (e.length / STATION_M).floor() as usize;
        for k in 0..=n_st {
            let s = (k as f64 * STATION_M).min(e.length);
            // the walk's back edge out of this station
            let mut d = WALK_STEP_M * 0.5;
            let mut back = None;
            while d < WALK_SEARCH_M {
                let (x, z) = e.basis.at(s, d);
                if sw.walk_level_beside(x, z, None).is_some() {
                    back = Some(d);
                    break;
                }
                d += WALK_STEP_M;
            }
            let reach = back.map_or(OUT_M, |b| b + WALK_PAST_M);
            let mut w = OUT_M;
            while w <= reach + 1e-9 {
                let (x, z) = e.basis.at(s, w);
                w += STATION_M;
                if sw.buildings.contains(x, z) {
                    continue; // a neighbour's footprint: not this front's ground
                }
                let drawn = sw.surface_at(x, z, None);
                t.stations += 1;
                let layer = sw.paved_layer_at(x, z);
                if layer == Some(Layer::Sidewalk) {
                    t.sidewalk += 1;
                    if in_prism(prisms, x, drawn + 0.05, z) {
                        t.sidewalk_in_prism += 1;
                        worst.push(("sidewalk_in_prism".into(), x, z, 1.0, id.clone()));
                    }
                }
                match down(shapes, x, z, drawn + RAY_START_ABOVE_M, RAY_START_ABOVE_M + FLOOR_REACH_M) {
                    None => {
                        t.hole += 1;
                        worst.push(("hole".into(), x, z, 1.0, id.clone()));
                    }
                    Some((y, prism)) => {
                        if prism {
                            t.on_prism += 1;
                        }
                        let dy = y - drawn;
                        if dy > T_COL {
                            t.over += 1;
                            t.over_paved += layer.is_some() as usize;
                            worst.push((format!("collider_over_drawn:{}", if prism { "prism".to_string() } else { layer.map_or("ground".to_string(), |l| format!("{l:?}")) }), x, z, dy, id.clone()));
                        } else if dy < -T_COL {
                            t.under += 1;
                            t.under_paved += layer.is_some() as usize;
                            worst.push(("collider_under_drawn".into(), x, z, -dy, id.clone()));
                        }
                    }
                }
            }
        }
    }
    // the drawn stair treads: a ray at the middle of each tread
    for p in planned.plan.parts.iter().chain(&planned.plan.stoop_parts).filter(|p| is_stair(p)) {
        let (lo, hi) = match &p.shape {
            PShape::Profile(pts) => pts.iter().fold((f64::MAX, f64::MIN), |a, q| (a.0.min(q[0]), a.1.max(q[0]))),
            _ => (p.w0.min(p.w1), p.w0.max(p.w1)),
        };
        let sm = 0.5 * (p.s0 + p.s1);
        // tread middles: the scanned top's flat runs
        let n = ((hi - lo) / 0.01).round().max(1.0) as usize;
        let mut runs: Vec<(f64, f64, f64)> = vec![]; // (w0, w1, y)
        for k in 0..=n {
            let w = lo + (hi - lo) * k as f64 / n as f64;
            let Some(y) = top_at(p, w) else { continue };
            match runs.last_mut() {
                Some(r) if (r.2 - y).abs() < 0.005 => r.1 = w,
                _ => runs.push((w, w, y)),
            }
        }
        for (w0, w1, y) in runs.into_iter().filter(|r| r.1 - r.0 >= 0.05) {
            let (x, z) = p.basis.at(sm, 0.5 * (w0 + w1));
            t.treads += 1;
            match down(shapes, x, z, y + RAY_START_ABOVE_M, RAY_START_ABOVE_M + FLOOR_REACH_M) {
                Some((hy, prism)) if (hy - y).abs() <= T_COL => {
                    t.tread_collided += 1;
                    let _ = prism;
                }
                Some((hy, true)) if hy > y => {
                    t.tread_on_prism += 1;
                    worst.push(("tread_under_prism_top".into(), x, z, hy - y, id.clone()));
                }
                other => {
                    t.tread_falls += 1;
                    let fall = other.map_or(FLOOR_REACH_M, |(hy, _)| y - hy);
                    worst.push(("tread_not_collided".into(), x, z, fall, id.clone()));
                }
            }
        }
    }
    let rec = json!({"index": b, "id": rec.id, "archetype": c.archetype, "floor_y": r3(floor.y), "g5": t.json()});
    Some((rec, t, worst))
}
