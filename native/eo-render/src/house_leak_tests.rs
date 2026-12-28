//! Rays from inside a walk-in house: for every plan type a real building takes,
//! rays from a grid of points in each room against the house's triangles (the outside's
//! parts, its glass and doors shut, and the rooms' own walls, floors, ceilings and trim).

use crate::enterable::{BasisBox, Interior};
use eo_kit::mesh::{Clamp, Sink, emit_part};
use std::collections::{BTreeMap, BTreeSet};

type V = [f64; 3];
fn sub(a: V, b: V) -> V { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn cross(a: V, b: V) -> V { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn dot(a: V, b: V) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

fn met(t: &[V; 3], o: V, d: V) -> bool {
    let (e1, e2) = (sub(t[1], t[0]), sub(t[2], t[0]));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-12 {
        return false;
    }
    let s = sub(o, t[0]);
    let u = dot(s, p) / det;
    let q = cross(s, e1);
    let v = dot(d, q) / det;
    u >= -1e-7 && v >= -1e-7 && u + v <= 1.0 + 2e-7 && dot(e2, q) / det > 1e-4
}

fn quad(tris: &mut Vec<[V; 3]>, p: [V; 4]) {
    tris.push([p[0], p[1], p[2]]);
    tris.push([p[0], p[2], p[3]]);
}

fn boxed(tris: &mut Vec<[V; 3]>, b: &BasisBox) {
    let at = |s: f64, w: f64, y: f64| {
        let (x, z) = b.basis.at(s, w);
        [x, y, z]
    };
    let c = [(b.s0, b.w0), (b.s1, b.w0), (b.s1, b.w1), (b.s0, b.w1)];
    for y in [b.y0, b.y1] {
        quad(tris, c.map(|(s, w)| at(s, w, y)));
    }
    for i in 0..4 {
        let (a, z) = (c[i], c[(i + 1) % 4]);
        quad(tris, [at(a.0, a.1, b.y0), at(z.0, z.1, b.y0), at(z.0, z.1, b.y1), at(a.0, a.1, b.y1)]);
    }
}

/// A flat outline at `y` as a fan (the plans' outlines are boxes and near-boxes).
fn flat(tris: &mut Vec<[V; 3]>, ring: &[[f64; 2]], y: f64) {
    for i in 1..ring.len().saturating_sub(1) {
        tris.push([[ring[0][0], y, ring[0][1]], [ring[i][0], y, ring[i][1]], [ring[i + 1][0], y, ring[i + 1][1]]]);
    }
}

/// The house as `kit.rs` draws it near: the kit's parts and the rooms'.
fn triangles(planned: &eo_kit::pipeline::Planned, inner: &Interior, door: &crate::enterable::BasisBox) -> Vec<[V; 3]> {
    let mut sink = Sink::default();
    let mut clamp = Clamp::new(&planned.plan, &planned.frame);
    for part in &planned.plan.parts {
        emit_part(&mut sink, part, &mut clamp);
    }
    let mut tris: Vec<[V; 3]> = sink.indices.chunks_exact(3).map(|t| [0, 1, 2].map(|k| sink.positions[t[k] as usize].map(f64::from))).collect();
    // the declared openings, glazed: the fit's windows and panes and a bay's glass facets
    for b in inner.windows.iter().chain(&inner.panes) {
        boxed(&mut tris, b);
    }
    for f in &inner.bay_glass_facets {
        quad(&mut tris, [[f.p0[0], f.y0, f.p0[1]], [f.p1[0], f.y0, f.p1[1]], [f.p1[0], f.y1, f.p1[1]], [f.p0[0], f.y1, f.p0[1]]]);
    }
    let coloured = [&inner.trim_boxes, &inner.wood_trim, &inner.stair_treads, &inner.stair_risers];
    for b in inner.walls.iter().chain(&inner.leaves).chain(coloured.into_iter().flatten().map(|c| &c.bx)) {
        boxed(&mut tris, b);
    }
    for (y, polys) in &inner.floors {
        polys.iter().for_each(|p| flat(&mut tris, p, *y));
    }
    for (y, _, polys) in &inner.ceilings {
        polys.iter().for_each(|p| flat(&mut tris, p, *y));
    }
    let bs = door.basis;
    for r in &inner.rooms {
        let [s0, s1, w0, w1] = r.rect;
        let ring: Vec<[f64; 2]> = [(s0, w0), (s1, w0), (s1, w1), (s0, w1)].iter().map(|&(s, w)| { let (x, z) = bs.at(s, w); [x, z] }).collect();
        if r.kind != "stair" {
            flat(&mut tris, &ring, r.floor_y);
        }
    }
    tris
}

#[derive(Default)]
struct Count {
    /// Rays from the street whose first hit is a wall of the rooms', with no pane or leaf before.
    seen_from_street: usize,
    rays: usize,
    leaks: usize,
    at: BTreeMap<&'static str, usize>,
}

/// The rays of every room of one fitted house, and those that leave it.
fn rays(planned: &eo_kit::pipeline::Planned, inner: &Interior, door: &eo_kit::doors::FrontDoor, dirs: &[V]) -> Count {
        let frame = BasisBox { basis: door.basis, s0: 0.0, s1: 0.0, y0: 0.0, y1: 0.0, w0: 0.0, w1: 0.0 };
        let mut tris = triangles(&planned, &inner, &frame);
        // the front door, shut: a declared opening
        boxed(&mut tris, &BasisBox { s0: door.s0, s1: door.s1, y0: 39.9, y1: door.y1, w0: door.w0 - 0.01, w1: door.w1 + 0.01, ..frame });
        // only what lies about the rooms can stop a ray before the walls of the house
        let mut count = Count::default();
        // (a tunnel entry stands open to the street behind its iron gate: a declared opening)
        for room in inner.rooms.iter().filter(|r| r.kind != "stair" && r.id != "tunnel_vestibule") {
            let [s0, s1, w0, w1] = room.rect;
            if s1 - s0 < 0.7 || w1 - w0 < 0.7 {
                continue;
            }
            for (fs, fw, h) in [(0.3, 0.3, 0.5), (0.7, 0.3, 1.6), (0.3, 0.7, 1.6), (0.7, 0.7, 0.5)] {
                let (x, z) = door.basis.at(s0 + (s1 - s0) * fs, w0 + (w1 - w0) * fw);
                let o = [x, room.floor_y + h, z];
                for &d in dirs {
                    count.rays += 1;
                    if tris.iter().any(|t| met(t, o, d)) {
                        continue;
                    }
                    count.leaks += 1;
                    // the face of the room's box the ray crosses, and how near an edge
                    let os = (o[0] - door.basis.origin[0]) * door.basis.u[0] + (o[2] - door.basis.origin[1]) * door.basis.u[1];
                    let ow = (o[0] - door.basis.origin[0]) * door.basis.n[0] + (o[2] - door.basis.origin[1]) * door.basis.n[1];
                    let ds = d[0] * door.basis.u[0] + d[2] * door.basis.u[1];
                    let dw = d[0] * door.basis.n[0] + d[2] * door.basis.n[1];
                    let reach = |from: f64, v: f64, lo: f64, hi: f64| if v > 1e-9 { (hi - from) / v } else if v < -1e-9 { (lo - from) / v } else { f64::INFINITY };
                    let t = [reach(os, ds, s0, s1), reach(o[1], d[1], room.floor_y, room.ceiling_y), reach(ow, dw, w0, w1)];
                    let first = t[0].min(t[1]).min(t[2]);
                    let p = [os + ds * first, o[1] + d[1] * first, ow + dw * first];
                    let near = [p[0] - s0, s1 - p[0], p[1] - room.floor_y, room.ceiling_y - p[1], p[2] - w0, w1 - p[2]].map(|v| v < 0.25);
                    let side = usize::from(near[0] || near[1]) + usize::from(near[4] || near[5]);
                    let place = if first == t[1] {
                        if d[1] > 0.0 { "ceiling" } else { "floor" }
                    } else if near[3] {
                        "ceiling edge"
                    } else if near[2] {
                        "sill/floor line"
                    } else if side == 2 {
                        "wall joint"
                    } else if first == t[0] {
                        "party wall"
                    } else {
                        "front/back wall or frame"
                    };
                    *count.at.entry(place).or_default() += 1;
                }
            }
        }
    // from the street: straight in and 25 degrees to each side, over the whole front
    let at = |s: f64, w: f64, y: f64| {
        let (x, z) = door.basis.at(s, w);
        [x, y, z]
    };
    let dir = |ds: f64, dw: f64| [door.basis.u[0] * ds + door.basis.n[0] * dw, 0.0, door.basis.u[1] * ds + door.basis.n[1] * dw];
    let rooms: Vec<_> = inner.rooms.iter().filter(|r| r.storey == 0 || r.storey == 1).collect();
    let (lo, hi) = rooms.iter().fold((f64::MAX, f64::MIN), |m, r| (m.0.min(r.rect[0]), m.1.max(r.rect[1])));
    let floor = rooms.iter().map(|r| r.floor_y).fold(f64::MAX, f64::min);
    let top = rooms.iter().map(|r| r.ceiling_y).fold(floor, f64::max);
    let mut walls = vec![];
    for b in &inner.walls {
        boxed(&mut walls, b);
    }
    let near = |t: &[V; 3], o: V, d: V| -> Option<f64> {
        if !met(t, o, d) {
            return None;
        }
        let (e1, e2) = (sub(t[1], t[0]), sub(t[2], t[0]));
        let det = dot(e1, cross(d, e2));
        Some(dot(e2, cross(sub(o, t[0]), e1)) / det)
    };
    let first = |set: &[[V; 3]], o: V, d: V| set.iter().filter_map(|t| near(t, o, d)).fold(f64::MAX, f64::min);
    for slant in [-0.47_f64, 0.0, 0.47] {
        let mut s = lo + 0.03;
        while s < hi {
            let mut y = floor + 0.05;
            while y < top {
                let (o, d) = (at(s - slant * 8.0, 8.0, y), dir(slant, -1.0));
                let wall = first(&walls, o, d);
                if wall < f64::MAX && wall <= first(&tris, o, d) + 1e-6 {
                    // (the tunnel entry's plaster behind its open gate is the entry's own)
                    let (x, z) = (o[0] + d[0] * wall, o[2] + d[2] * wall);
                    let q = [(x - door.basis.origin[0]) * door.basis.u[0] + (z - door.basis.origin[1]) * door.basis.u[1], (x - door.basis.origin[0]) * door.basis.n[0] + (z - door.basis.origin[1]) * door.basis.n[1]];
                    let entry = inner.template == Some("walk-in-stucco-home-tunnel") && y < floor + 2.7 && q[0] < inner.rooms.iter().filter(|r| r.kind == "garage").map(|r| r.rect[0]).fold(f64::MIN, f64::max) || inner.rooms.iter().any(|r| r.id == "tunnel_vestibule" && q[0] > r.rect[0] - 0.1 && q[0] < r.rect[1] + 0.1 && q[1] > r.rect[2] - 0.1 && y < r.ceiling_y + 0.3);
                    // the front only: a ray that came in over the lot's side met the neighbour in play
                    let front = q[0] + slant * q[1];
                    let side = q[0] < lo + 0.12 || q[0] > hi - 0.12 || front < lo || front > hi;
                    count.seen_from_street += usize::from(!entry && !side);
                }
                y += 0.11;
            }
            s += 0.11;
        }
    }
    count
}

#[test]
fn no_ray_gets_out_of_any_plan_type() {
    eo_kit::house_plans::set_doelger_blueprint(true);
    // (detail first: the walk-in switch opens the bays by it, as in play)
    crate::enterable::set_house_interior_detail(true);
    crate::kit::set_enterable_houses(true);
    crate::enterable::set_house_plans(true);
    let root = eo_kit::repo_root().unwrap();
    let (_, kc) = eo_kit::city::KitCity::load(&root).unwrap();
    let all: BTreeSet<&str> = eo_kit::house_plans::all().iter().map(|p| p.id.as_str()).collect();
    let mut seen: BTreeMap<&str, Count> = BTreeMap::new();
    let dirs: Vec<V> = (0..160)
        .map(|i| {
            let y = 1.0 - 2.0 * (f64::from(i) + 0.5) / 160.0;
            let a = f64::from(i) * 2.399_963;
            let r = (1.0 - y * y).sqrt();
            [r * a.cos(), y, r * a.sin()]
        })
        .collect();
    let started = std::time::Instant::now();
    for (b, rec) in kc.records.iter().enumerate() {
        if seen.len() == all.len() - 3 || started.elapsed().as_secs() > 30 {
            break;
        }
        let Some(planned) = eo_kit::pipeline::plan_building(rec, &kc.world, b as u32, 40.0) else { continue };
        let Some(door) = crate::shopfront_door::street_door(&planned) else { continue };
        let ring: Vec<[f64; 2]> = eo_street::grounding::open_ring(&rec.polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>());
        let Some(inner) = crate::enterable_plans::plan_interior(&planned, &door, 40.0, &ring, b as u32) else { continue };
        let Some(id) = inner.template else { continue };
        if seen.contains_key(id) {
            continue;
        }
        let count = rays(&planned, &inner, &door, &dirs);
        seen.insert(id, count);
    }
    // the plans asked for by name (the two walk-in homes, fitted as in their own test round
    // their street) and the cafe (the first shop front that takes it)
    crate::kit::set_enterable_houses(true);
    let (city, _) = eo_kit::city::KitCity::load(&root).unwrap();
    let frame = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    let (cx, cz) = frame.to_plan(-122.495155, 37.741850);
    let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
    let away = |r: usize| kc.records[r].polygon.iter().map(|p| (p.x - cx).hypot(p.z - cz)).fold(f64::MAX, f64::min);
    let mut near: Vec<(f64, usize)> = (0..kc.records.len()).map(|r| (away(r), r)).collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    for id in ["walk-in-stucco-home", "walk-in-stucco-home-tunnel", "cafe-01"] {
        let hp = eo_kit::house_plans::all().iter().find(|p| p.id == id).unwrap();
        let tried = std::time::Instant::now();
        // (a plan that names its buildings is fitted on one of them)
        let named: Vec<usize> = hp.needs.as_ref().map_or_else(Vec::new, |n| (0..kc.records.len()).filter(|&b| n.records.iter().any(|r| r.ends_with(&format!("-{}", kc.records[b].key)))).collect());
        for b in named.iter().copied().chain(near.iter().filter(|_| named.is_empty()).map(|n| n.1)) {
            if tried.elapsed().as_secs() > 6 {
                break;
            }
            let Some(mut planned) = eo_kit::pipeline::plan_building(&kc.records[b], &kc.world, b as u32, 40.0) else { continue };
            let door = if id == "cafe-01" { crate::shopfront_door::walk_in_door(&planned).or_else(|| crate::shopfront_door::shopfront_door(&planned.plan)) } else { crate::shopfront_door::street_door(&planned) };
            let Some(door) = door else { continue };
            if !hp.goes_into(planned.classified.archetype, &planned.classified.record_id) {
                continue;
            }
            let ring: Vec<[f64; 2]> = eo_street::grounding::open_ring(&kc.records[b].polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>());
            let Ok(inner) = crate::enterable_plans::fit_template(hp, &planned, &door, 40.0, &ring, 1) else { continue };
            crate::enterable_plans::clear_rooms(&mut planned.plan, &inner);
            eprintln!("leak {id} on {}", kc.records[b].key);
            seen.insert(hp.id.as_str(), rays(&planned, &inner, &door, &dirs));
            break;
        }
    }
    for (id, c) in &seen {
        eprintln!("leak {id}: {} rays, {} out, {:?}, plaster from street {}", c.rays, c.leaks, c.at, c.seen_from_street);
    }
    eprintln!("leak not found: {:?}", all.iter().filter(|id| !seen.contains_key(*id)).collect::<Vec<_>>());
    assert!(seen.len() >= 15, "only {} plan types found in time", seen.len());
    for (id, c) in &seen {
        assert!(c.leaks == 0, "{id}: {} rays get out", c.leaks);
        assert!(c.seen_from_street == 0, "{id}: {} street rays meet a room's wall", c.seen_from_street);
    }
}
