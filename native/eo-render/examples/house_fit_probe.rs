//! CPU-only survey of buildings' walk-in geometry, for sizing an interior that many share:
//! one JSON line per building, from the game's own kit plan and `kit_entry`, with the play
//! look's geometry switches. Draws nothing, needs no GPU.
//!
//! cargo run --release -p eo-render --example house_fit_probe -- \
//!     (--at LAT,LON [--half M] | --all) [--archetype NAME] [--house-plans ID] [--out FILE] [--threads N] [--variety] [--no-relief]
//!
//! `--at` takes the buildings within `--half` (120 m) each way; `--archetype` only that kind
//! of building (`stucco-row`); `--house-plans` asks for one floor plan by id. Door basis: s along the entry wall, w out of it (the house lies
//! at w < 0), y in world metres. `inner_box` and `storey_floors` are copies of the
//! crate-private functions in `enterable_plans.rs` and `enterable.rs`.
#![recursion_limit = "256"]

use eo_kit::city::KitCity;
use eo_kit::doors::FrontDoor;
use eo_kit::elevation::{Part, Plan, Shape};
use eo_street::StreetWorld;
use serde_json::{Value, json};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `enterable.rs` `CHEEK_M`.
const CHEEK_M: f64 = 0.12;
/// How far behind the house the free depth is looked for (m).
const BEHIND_M: f64 = 40.0;

fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Door-basis (s, w) of a world (x, z).
fn sw_of(d: &FrontDoor, p: [f64; 2]) -> [f64; 2] {
    let b = d.basis;
    let (x, z) = (p[0] - b.origin[0], p[1] - b.origin[1]);
    [x * b.u[0] + z * b.u[1], x * b.n[0] + z * b.n[1]]
}

fn world_of(d: &FrontDoor, s: f64, w: f64) -> [f64; 2] {
    let (x, z) = d.basis.at(s, w);
    [x, z]
}

/// The outline's crossings of a line of constant w (`constant_w`) or constant s, as
/// (lowest, highest) of the other coordinate. Ring in (s, w).
fn crossings(ring: &[[f64; 2]], at: f64, constant_w: bool) -> Option<(f64, f64)> {
    let mut xs = vec![];
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        let (ka, kb, va, vb) = if constant_w { (a[1], b[1], a[0], b[0]) } else { (a[0], b[0], a[1], b[1]) };
        if (ka > at) != (kb > at) {
            xs.push(va + (vb - va) * (at - ka) / (kb - ka));
        }
    }
    (xs.len() >= 2).then(|| xs.iter().fold((f64::MAX, f64::MIN), |m, v| (m.0.min(*v), m.1.max(*v))))
}

/// `enterable_plans.rs` `inner_box_for` with `wide_front` on: (s0, s1, rear w).
fn inner_box(ring: &[[f64; 2]]) -> Option<(f64, f64, f64)> {
    let (smin, smax) = ring.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p[0]), a.1.max(p[0])));
    let rear_over = |s0: f64, s1: f64| -> Option<f64> {
        let mut rear = f64::MIN;
        let mut s = s0;
        while s <= s1 + 1e-9 {
            rear = rear.max(crossings(ring, s, false)?.0);
            s += 0.25;
        }
        Some(rear)
    };
    let quarter = (smax - smin) / 4.0;
    let deepest = rear_over(smin + quarter, smax - quarter)?;
    let (mut front_w, mut front) = (-0.3, crossings(ring, -0.3, true)?);
    for probe in [-0.8, -1.3, -1.8] {
        if probe <= deepest + 2.0 {
            break;
        }
        if let Some(span) = crossings(ring, probe, true)
            && (span.1 - span.0) > (front.1 - front.0) + 0.15
        {
            front_w = probe;
            front = span;
        }
    }
    let keep = 0.85 * (front.1 - front.0);
    let (mut lo, mut hi) = front;
    let mut body_rear = deepest;
    let mut w = front_w - 0.25;
    while w >= deepest + 0.3 {
        let (a, b) = crossings(ring, w, true)?;
        if b.min(hi) - a.max(lo) < keep {
            body_rear = w + 0.25;
            break;
        }
        lo = lo.max(a);
        hi = hi.min(b);
        w -= 0.25;
    }
    (hi - lo > 3.0).then_some(())?;
    Some((lo, hi, rear_over(lo + 0.3, hi - 0.3)?.max(body_rear)))
}

/// `enterable.rs` `storey_floors`.
fn storey_floors(plan: &Plan, door: &FrontDoor, floor: f64) -> (Vec<f64>, usize) {
    let sill = door.y0 - 0.02;
    let ys: Vec<f64> = plan.storeys.iter().map(|st| floor + st.y0).collect();
    let ys = if ys.is_empty() { vec![floor] } else { ys };
    let entry = ys.iter().enumerate().min_by(|a, b| (a.1 - sill).abs().total_cmp(&(b.1 - sill).abs())).map_or(0, |e| e.0);
    let lift = if (ys[entry] - sill).abs() < 0.3 { sill - ys[entry] } else { 0.0 };
    let ys = ys.iter().enumerate().map(|(k, y)| if k >= entry && k > 0 { y + lift } else { *y }).collect();
    (ys, entry)
}

/// A part's extent in the door basis: (s0, s1, w0, w1).
fn extent(d: &FrontDoor, p: &Part) -> [f64; 4] {
    let pts: Vec<[f64; 2]> = match &p.shape {
        Shape::Prism(v) if !v.is_empty() => v.iter().map(|q| sw_of(d, [q.x, q.z])).collect(),
        _ => [(p.s0, p.w0), (p.s1, p.w0), (p.s1, p.w1), (p.s0, p.w1)]
            .iter()
            .map(|&(s, w)| {
                let (x, z) = p.basis.at(s, w);
                sw_of(d, [x, z])
            })
            .collect(),
    };
    pts.iter().fold([f64::MAX, f64::MIN, f64::MAX, f64::MIN], |a, q| [a[0].min(q[0]), a[1].max(q[0]), a[2].min(q[1]), a[3].max(q[1])])
}

/// Glass, door leaves and roller doors, one entry per opening, with the wall it faces.
fn openings(plan: &Plan, d: &FrontDoor, sill: f64, floors: &[f64], rear_w: f64) -> Vec<Value> {
    struct Op {
        key: String,
        kind: &'static str,
        face: &'static str,
        bay: bool,
        e: [f64; 4],
        y0: f64,
        y1: f64,
        panes: usize,
    }
    let mut ops: Vec<Op> = vec![];
    for (i, p) in plan.parts.iter().enumerate() {
        let meta = |k: &str| p.meta.get(k).and_then(|v| v.as_str());
        let is_door_glass = meta("close") == Some("door") || meta("part") == Some("door-lite") || p.kind == "transom-glass";
        let kind = if p.kind == "roller-door" {
            "garage"
        } else if p.kind == "door-leaf" {
            "door"
        } else if !is_door_glass && (p.kind == "glass" || p.slot == "glass" || p.slot == "glassBlock") && p.y1 - p.y0 >= 0.35 {
            "window"
        } else {
            continue;
        };
        let e = extent(d, p);
        let facing = p.basis.n[0] * d.basis.n[0] + p.basis.n[1] * d.basis.n[1];
        let w_mid = (e[2] + e[3]) / 2.0;
        let face = if facing > 0.5 && w_mid > rear_w * 0.5 {
            "front"
        } else if facing < -0.5 && w_mid < rear_w * 0.5 {
            "rear"
        } else {
            "other"
        };
        let aligned = (p.basis.u[0] * d.basis.u[0] + p.basis.u[1] * d.basis.u[1]).abs() >= 0.98;
        let bay = kind == "window" && (matches!(p.shape, Shape::Prism(_)) || !aligned || meta("part").is_some_and(|s| s.contains("bay")));
        let key = meta("opening").or_else(|| meta("aperture")).map_or_else(|| format!("part-{i}"), |s| format!("{kind}:{s}"));
        match ops.iter_mut().find(|o| o.key == key && o.face == face) {
            Some(o) => {
                o.e = [o.e[0].min(e[0]), o.e[1].max(e[1]), o.e[2].min(e[2]), o.e[3].max(e[3])];
                o.y0 = o.y0.min(p.y0);
                o.y1 = o.y1.max(p.y1);
                o.bay |= bay;
                o.panes += 1;
            }
            None => ops.push(Op { key, kind, face, bay, e, y0: p.y0, y1: p.y1, panes: 1 }),
        }
    }
    ops.iter()
        .map(|o| {
            let mid = (o.y0 + o.y1) / 2.0;
            let storey = floors.iter().rposition(|y| *y <= mid).unwrap_or(0);
            json!({
                "kind": o.kind, "face": o.face, "bay": o.bay, "storey": storey, "panes": o.panes,
                "s0": r3(o.e[0]), "s1": r3(o.e[1]), "w0": r3(o.e[2]), "w1": r3(o.e[3]),
                "y0": r3(o.y0 - sill), "y1": r3(o.y1 - sill),
            })
        })
        .collect()
}

struct Ctx {
    kc: KitCity,
    sw: Arc<StreetWorld>,
    pf: eo_data::roof_colours::PlanFrame,
}

fn survey(cx: &Ctx, b: usize) -> Value {
    let (kc, sw) = (&cx.kc, &cx.sw);
    let rec = &kc.records[b];
    let n = rec.polygon.len().max(1) as f64;
    let (px, pz) = rec.polygon.iter().fold((0.0, 0.0), |a, p| (a.0 + p.x / n, a.1 + p.z / n));
    let (lon, lat) = cx.pf.drawn_to_lonlat(px, pz, eo_data::groundscale::scale());
    let base = json!({ "id": rec.id, "b": b, "lat": lat, "lon": lon, "record_height": r3(rec.height) });
    let fail = |why: &str| {
        let mut v = base.clone();
        v["status"] = json!(why);
        v
    };
    if kc.excluded.contains(&b) {
        return fail("excluded: an authored build draws it");
    }
    let Some(e) = eo_render::enterable::kit_entry(kc, sw, b as u32) else {
        let (floor, _, _) = eo_render::kit::kit_floor(kc, sw, b as u32);
        return match eo_kit::pipeline::plan_building(rec, &kc.world, b as u32, floor.y) {
            None => fail("no plan"),
            Some(p) if eo_kit::doors::front_door(&p.plan).is_none() => fail("no hinged front door"),
            Some(_) => fail("no walk-in shell"),
        };
    };
    let Some(planned) = eo_kit::pipeline::plan_building(rec, &kc.world, b as u32, e.floor) else {
        return fail("no plan");
    };
    let (d, plan) = (&e.door, &planned.plan);
    let (floors, entry) = storey_floors(plan, d, e.floor);
    let ring: Vec<[f64; 2]> = e.ring.iter().map(|p| sw_of(d, *p)).collect();
    let bbox = ring.iter().fold([f64::MAX, f64::MIN, f64::MAX, f64::MIN], |a, p| [a[0].min(p[0]), a[1].max(p[0]), a[2].min(p[1]), a[3].max(p[1])]);
    let w_leaf = (d.w0 + d.w1) / 2.0;
    let mouth_w = sw_of(d, e.mouth)[1];
    let door_s = (d.s0 + d.s1) / 2.0;
    // +1 when +s is to the right of someone on the street facing the house (forward -n)
    let s_right = if d.basis.u[0] * d.basis.n[1] - d.basis.u[1] * d.basis.n[0] > 0.0 { 1.0 } else { -1.0 };

    let inner = inner_box(&ring);
    let rear_w = inner.map_or(bbox[2], |i| i.2);
    let inner_json = inner.map(|(s0, s1, rear)| {
        // the share of the box's sample points that lie inside the outline
        let (mut inside, mut all) = (0usize, 0usize);
        let mut s = s0 + 0.05;
        while s < s1 {
            let mut w = -0.3;
            while w > rear + 0.05 {
                all += 1;
                if let Some((a, z)) = crossings(&ring, w, true)
                    && s >= a
                    && s <= z
                {
                    inside += 1;
                }
                w -= 0.25;
            }
            s += 0.25;
        }
        let door_side = if (door_s - (s0 + s1) / 2.0) * s_right > 0.0 { "right" } else { "left" };
        json!({
            "s0": r3(s0), "s1": r3(s1), "rear_w": r3(rear), "width": r3(s1 - s0), "depth": r3(-rear),
            "inside_fraction": r3(inside as f64 / all.max(1) as f64),
            "door_from_s0": r3(door_s - s0), "door_from_s1": r3(s1 - door_s), "door_side": door_side,
        })
    });
    // the outline's cross-section at steps back from the front: [w, s_lo, s_hi]
    let mut sections = vec![];
    let mut w = -0.3;
    while w > bbox[2] {
        if let Some((a, z)) = crossings(&ring, w, true) {
            sections.push(json!([r3(w), r3(a), r3(z)]));
        }
        w -= 0.25;
    }
    // the worst angle of a long side wall against the door's normal (deg)
    let mut side_skew: f64 = 0.0;
    for i in 0..ring.len() {
        let (a, c) = (ring[i], ring[(i + 1) % ring.len()]);
        let (ds, dw) = (c[0] - a[0], c[1] - a[1]);
        let len = ds.hypot(dw);
        if len > 2.0 && dw.abs() / len > 0.7 {
            side_skew = side_skew.max(ds.abs().atan2(dw.abs()).to_degrees());
        }
    }
    let rear_width = crossings(&ring, rear_w + 0.3, true).map(|(a, z)| z - a);

    // behind the house: the ground off the outline's own rear wall, and the depth free of
    // another building, at points across the house
    let (s0, s1) = inner.map_or((bbox[0], bbox[1]), |i| (i.0, i.1));
    let mut behind = vec![];
    let mut free: Vec<f64> = vec![];
    for f in [0.2, 0.5, 0.8] {
        let s = s0 + (s1 - s0) * f;
        let wall = crossings(&ring, s, false).map_or(rear_w, |c| c.0);
        let ground: Vec<Value> = [0.3, 1.0, 3.0, 6.0]
            .iter()
            .map(|dist| {
                let p = world_of(d, s, wall - dist);
                json!({
                    "out": dist,
                    "surface": r3(sw.ground_at(p[0], p[1]).y - e.sill),
                    "terrain": r3(sw.terrain.ground(p[0], p[1]) - e.sill),
                    "building": sw.buildings.at(p[0], p[1]).is_some_and(|i| i as usize != b),
                })
            })
            .collect();
        behind.push(json!({ "s": r3(s), "wall_w": r3(wall), "ground_rel_sill": ground }));
        let mut dist = 0.25;
        while dist < BEHIND_M {
            let p = world_of(d, s, wall - dist);
            if sw.buildings.at(p[0], p[1]).is_some_and(|i| i as usize != b) {
                break;
            }
            dist += 0.25;
        }
        free.push(dist);
    }
    free.sort_by(f64::total_cmp);

    let mut levels: Vec<f64> = d.steps.iter().map(|p| p.y1).collect();
    levels.sort_by(f64::total_cmp);
    levels.dedup_by(|a, b| (*a - *b).abs() < 0.01);
    let mut rises = vec![];
    let mut last = e.floor;
    for y in levels.iter().copied().chain(std::iter::once(e.sill)) {
        if y - last > 0.01 {
            rises.push(r3(y - last));
            last = y;
        }
    }
    let steps = d.steps.iter().map(|p| extent(d, p)).fold([f64::MAX, f64::MIN, f64::MAX, f64::MIN], |a, x| [a[0].min(x[0]), a[1].max(x[1]), a[2].min(x[2]), a[3].max(x[3])]);
    let steps_rect = (!d.steps.is_empty()).then(|| [r3(steps[0]), r3(steps[1]), r3(steps[2]), r3(steps[3])]);

    let template = e.interior.template;
    let refusal = template.is_none().then(|| eo_render::enterable_plans::open_plan_reason(&planned, d, e.floor, &e.ring, e.building)).flatten();
    let roof = plan.parts.iter().filter(|p| p.kind == "roof-slab").map(|p| p.y0).fold(f64::INFINITY, f64::min);
    let storey_heights: Vec<f64> = plan.storeys.iter().map(|s| r3(s.height)).collect();

    let mut v = base.clone();
    let more = json!({
        "status": "ok",
        // degrees from north, clockwise (x east, z south): the way the front faces
        "front_azimuth": r3(d.basis.n[0].atan2(-d.basis.n[1]).to_degrees().rem_euclid(360.0)),
        "s_right": s_right,
        "storeys": plan.storeys.len(),
        "entry_storey": entry,
        "floor_y": r3(e.floor),
        "sill_y": r3(e.sill),
        "storey_floor_y": floors.iter().map(|y| r3(*y)).collect::<Vec<_>>(),
        "storey_height": storey_heights,
        "roof_underside_rel_sill": roof.is_finite().then(|| r3(roof - e.sill)),
        "ring_sw": ring.iter().map(|p| [r3(p[0]), r3(p[1])]).collect::<Vec<_>>(),
        "ring_width": r3(bbox[1] - bbox[0]),
        "ring_depth": r3(bbox[3] - bbox[2]),
        "sections": sections,
        "side_skew_deg": r3(side_skew),
        "rear_width": rear_width.map(r3),
        "inner": inner_json,
        "door": {
            "s0": r3(d.s0), "s1": r3(d.s1), "centre_s": r3(door_s), "leaf_w": r3(w_leaf),
            "width": r3(d.s1 - d.s0), "height": r3(d.y1 - d.y0),
        },
        "recess": { "s0": r3(d.recess_s0 - CHEEK_M), "s1": r3(d.recess_s1 + CHEEK_M), "w_leaf": r3(w_leaf), "mouth_w": r3(mouth_w) },
        "steps": { "parts": d.steps.len(), "levels": levels.len(), "rises": rises, "rect_sw": steps_rect },
        "openings": openings(plan, d, e.sill, &floors, rear_w),
        "walk_in_garage": e.interior.garage_opening.as_ref().map(|g| [r3(g.s0), r3(g.s1), r3(g.y0 - e.floor), r3(g.y1 - e.floor)]),
        "entry_gate": e.entry_gate.as_ref().map(|g| json!({ "s0": r3(g.s0), "s1": r3(g.s1), "y0": r3(g.y0 - e.floor), "y1": r3(g.y1 - e.floor) })),
        "template": template,
        // a `fixed` plan's frame here (`PlanPose`): plan metres to world metres
        "plan_frame": e.interior.plan_pose.as_ref().map(|p| json!({
            "origin": p.basis.origin, "u": p.basis.u, "n": p.basis.n, "shift": p.shift, "mirror": p.mirror, "floors": p.floors,
        })),
        "refusal": refusal,
        "behind": behind,
        "free_behind_min": r3(free[0]),
        "free_behind_mid": r3(free[1]),
    });
    if let (Some(o), Value::Object(m)) = (v.as_object_mut(), more) {
        o.extend(m);
    }
    v
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |flag: &str| args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).map(String::as_str);
    let has = |flag: &str| args.iter().any(|a| a == flag);
    let all = has("--all");
    let kind = value("--archetype");
    let at: Option<(f64, f64)> = value("--at").map(|s| {
        let (a, b) = s.split_once(',').expect("--at LAT,LON");
        (a.trim().parse().expect("latitude"), b.trim().parse().expect("longitude"))
    });
    assert!(all || at.is_some(), "--at LAT,LON or --all");
    let half: f64 = value("--half").map_or(120.0, |s| s.parse().expect("--half metres"));
    let threads: usize = value("--threads").map_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).min(6), |s| s.parse().expect("--threads N"));

    // the play look's geometry switches, before any plan or street world is built
    eo_kit::archetypes::stucco_row::set_variety(has("--variety"));
    eo_kit::archetypes::stucco_row::set_storey_heights(true);
    eo_kit::elevation::set_real_doors(true);
    eo_street::grounding::set_front_walk_floor(true);
    eo_street::grounding::set_front_yards(true);
    eo_kit::pipeline::set_row_front_floor(true);
    eo_kit::relief::set_enabled(!has("--no-relief"));
    eo_render::enterable::set_house_plans(true);
    eo_kit::house_plans::set_asked_plan(value("--house-plans"));
    eo_render::enterable::set_house_interior_detail(true);
    eo_kit::house_plans::set_doelger_blueprint(true);
    eo_render::kit::set_enterable_houses(true); // (turns the open bay windows on)

    eprintln!("loading city, tenancy, street world...");
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let kc = KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
    let o = eo_street::StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let sw = Arc::new(StreetWorld::build(o, eo_street::StreetCity::load().unwrap(), eo_street::Terrain { grid: Arc::new(elev), carpet_lift: lift }, eo_street::BuildingIndex::new(rings)));
    let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    let [x, z] = at.map_or([0.0; 2], |(lat, lon)| {
        let (x, z) = pf.to_plan(lon, lat);
        eo_data::groundscale::plan([x, z])
    });

    let picked: Vec<usize> = (0..kc.records.len())
        .filter(|&b| {
            let r = &kc.records[b];
            (all || (!r.polygon.is_empty() && r.polygon.iter().all(|p| (p.x - x).abs() < half && (p.z - z).abs() < half)))
                && eo_kit::pipeline::classify_loaded(r).is_some_and(|c| kind.is_none_or(|k| c.archetype == k))
        })
        .collect();
    eprintln!("{} buildings, {threads} threads", picked.len());

    let mut out: Box<dyn Write> = match value("--out") {
        Some(p) => Box::new(std::io::BufWriter::new(std::fs::File::create(p).expect("--out file"))),
        None => Box::new(std::io::BufWriter::new(std::io::stdout())),
    };
    let cx = Ctx { kc, sw, pf };
    let next = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::channel::<Value>();
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            let (tx, cx, next, picked) = (tx.clone(), &cx, &next, &picked);
            scope.spawn(move || {
                while let Some(&b) = picked.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let line = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| survey(cx, b)))
                        .unwrap_or_else(|_| json!({ "id": cx.kc.records[b].id, "b": b, "status": "panic" }));
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        let started = std::time::Instant::now();
        for (done, line) in rx.iter().enumerate() {
            writeln!(out, "{line}").expect("write");
            if (done + 1) % 200 == 0 || done + 1 == picked.len() {
                eprintln!("{}/{} in {:.0} s", done + 1, picked.len(), started.elapsed().as_secs_f64());
            }
        }
    });
    out.flush().expect("flush");
}
