//! (`--car-lamp-master`, item 7) The high-mounted stop lamp: finding a body's own, and
//! giving one to a road car whose mesh has none.
//!
//! FMVSS 108 (49 CFR 571.108) asks for one on every passenger car, and on every truck, bus
//! and multipurpose vehicle under 2032 mm wide and 10,000 lb (Table I-a): red, on the
//! vertical centre line seen from behind, the glazing allowed, no part of its lens lower than
//! 77 mm under the rear window (S6.1.4.1.1), its lens at least 2903 mm^2 seen from behind
//! (Table IV-b), lit by the service brakes only. The fleet's bus and box truck are wider and
//! carry none; its pickup and cargo van are too, by 1 to 5 cm, and have one (`WIDEST_M`).
//!
//! [`find`] is what the renderer lights as that lamp (eo-render `car_lamp_master.rs`
//! `lamp_areas`); [`add`] puts the smallest lens the rule allows at the top of the rear
//! window's visible glass, on the glass, where a car's own sits behind it. A body with no
//! glass on its centre line behind (a louvred engine cover) takes it at the end of its roof.

use crate::vehicles::{CookedBody, CornerRun, ROLE_GLASS, ROLE_GLASS_TINT, pack_normal_fine, role_of};
use crate::{AgentMaterial, AgentVertex, F_BLEND, M_BRAKE, M_TAIL};
use glam::Vec3;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The least lens Table IV-b allows, seen from behind (m^2).
pub const LEAST_LENS_M2: f64 = 2903e-6;
/// The widest body given one (m). Table I-a excuses a truck, bus or van from 2.032 m, but the
/// fleet's full-size pickup (2.04 m) and cargo van (2.05 to 2.08 m) have their own at their
/// finest level, which the coarser ones lost: without it the lamp goes out with distance. The
/// box truck and the bus, 2.42 m and over, have none at any level. A width between the two.
pub const WIDEST_M: f32 = 2.2;
/// The lens `add` makes: this wide across the car, and tall enough for `LEAST_LENS_M2`.
pub const WIDTH_M: f32 = 0.25;
const HEIGHT_M: f32 = 0.012;
const _: () = assert!(WIDTH_M as f64 * HEIGHT_M as f64 >= LEAST_LENS_M2);
/// The lens stands this far off the surface it lies on.
const OFF_M: f32 = 0.003;
/// The columns the lens follows the surface's crown with: an even number, so that none meets
/// an aerial standing on the centre line.
const COLUMNS: usize = 4;
/// With no rear glass on the centre line: the steepest surface the lens lies on (m along the
/// car a metre up), so it stands at the end of the roof and not on it.
const ROOF_END_SLOPE: f32 = 4.0;
/// A red stop lens unlit (linear Rec. 709; agents_draw.wgsl `AG_CAR_LENS_RED_BACK`).
const LENS_RED: [f32; 4] = [0.36, 0.006, 0.004, 1.0];

/// A body's high-mounted stop lamp: its triangles (the ids `find` was given), its lens's area
/// projected rearward (m^2), lowest point and half width (m).
#[derive(Clone, Debug)]
pub struct HighStop {
    pub triangles: BTreeSet<usize>,
    pub area: f64,
    pub y_min: f64,
    pub half_width: f64,
}

/// The high-mounted stop lamp among `tris` (an id, the corners in the body's frame, the
/// material's flags): of the rear tail and stop lenses' pieces (triangles joined by a shared
/// corner), the highest one that straddles the centre line no more than 0.5 m to either side,
/// above every piece to the sides. None when there is none.
pub fn find(tris: impl Iterator<Item = (usize, [[f32; 3]; 3], u32)>, centre_z: f32) -> Option<HighStop> {
    // the lenses' triangles, joined into pieces by their corners (to the millimetre)
    let key = |p: [f32; 3]| p.map(|v| (v * 1000.0).round() as i64);
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut parent: Vec<usize> = vec![];
    let mut corner: HashMap<[i64; 3], usize> = HashMap::new();
    let mut lens: Vec<(usize, [[f64; 3]; 3], f64)> = vec![];
    for (id, p, flags) in tris {
        if flags & (M_TAIL | M_BRAKE) == 0 || (p[0][2] + p[1][2] + p[2][2]) / 3.0 > centre_z {
            continue;
        }
        let n = lens.len();
        parent.push(n);
        for q in p {
            match corner.get(&key(q)) {
                Some(&other) => {
                    let (x, y) = (root(&mut parent, n), root(&mut parent, other));
                    parent[x] = y;
                }
                None => {
                    corner.insert(key(q), n);
                }
            }
        }
        let p = p.map(|q| q.map(f64::from));
        let (e1, e2) = ([0, 1, 2].map(|k| p[1][k] - p[0][k]), [0, 1, 2].map(|k| p[2][k] - p[0][k]));
        lens.push((id, p, (-0.5 * (e1[0] * e2[1] - e1[1] * e2[0])).max(0.0)));
    }
    #[derive(Default)]
    struct Piece {
        ids: Vec<usize>,
        area: f64,
        x: Option<(f64, f64)>,
        y_min: f64,
        moment: f64,
    }
    let mut pieces: BTreeMap<usize, Piece> = BTreeMap::new();
    for (n, (id, p, area)) in lens.iter().enumerate() {
        let r = root(&mut parent, n);
        let e = pieces.entry(r).or_insert_with(|| Piece { y_min: f64::MAX, ..Default::default() });
        e.ids.push(*id);
        e.area += area;
        for q in p {
            let (lo, hi) = e.x.unwrap_or((q[0], q[0]));
            e.x = Some((lo.min(q[0]), hi.max(q[0])));
            e.y_min = e.y_min.min(q[1]);
        }
        e.moment += area * (p[0][1] + p[1][1] + p[2][1]) / 3.0;
    }
    let height = |e: &Piece| e.moment / e.area.max(1e-12);
    let centred = |e: &Piece| e.x.is_some_and(|(lo, hi)| lo < 0.0 && hi > 0.0 && lo.abs().max(hi) < 0.5);
    let sides = pieces.values().filter(|e| !centred(e) && e.area > 0.0).map(height).fold(f64::MIN, f64::max);
    let best = pieces.values().filter(|e| centred(e) && e.area > 0.0 && height(e) > sides).max_by(|a, b| height(a).total_cmp(&height(b)))?;
    let (lo, hi) = best.x?;
    Some(HighStop { triangles: best.ids.iter().copied().collect(), area: best.area, y_min: best.y_min, half_width: lo.abs().max(hi) })
}

/// A cooked body's own (`find`), its triangles by their place in the opaque list.
pub fn of_body(body: &CookedBody) -> Option<HighStop> {
    let centre_z = (body.min[2] + body.max[2]) / 2.0;
    let tris = body.opaque.chunks_exact(3).enumerate().map(|(i, t)| {
        let v = [0, 1, 2].map(|k| &body.vertices[t[k] as usize]);
        (i, v.map(|v| v.pos), body.materials[(v[0].tag & 0xffff) as usize].flags)
    });
    find(tris, centre_z)
}

/// Whether a body as wide as this has one (`WIDEST_M`), by its rear half's width: the mirrors,
/// on the front half, do not count to a vehicle's overall width.
pub fn fitted(body: &CookedBody) -> bool {
    let centre_z = (body.min[2] + body.max[2]) / 2.0;
    let x = body.vertices.iter().filter(|v| v.pos[2] < centre_z).map(|v| v.pos[0]);
    let (lo, hi) = x.fold((f32::MAX, f32::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
    hi - lo < WIDEST_M
}

/// Give `body` a high-mounted stop lamp when its width has one (`fitted`) and it has none. Returns
/// whether it did. The lens is the last of the opaque list and of the vertices.
pub fn add(body: &mut CookedBody) -> bool {
    // the stop lamp's material, else the tail lamp's: a body with neither has no rear lamps
    let of = |flag: u32| {
        let i = body.opaque.chunks_exact(3).position(|t| body.materials[(body.vertices[t[0] as usize].tag & 0xffff) as usize].flags & flag != 0)?;
        Some((i, (body.vertices[body.opaque[3 * i] as usize].tag & 0xffff) as usize))
    };
    let Some((lamp_tri, lamp)) = of(M_BRAKE).or_else(|| of(M_TAIL)) else { return false };
    if !fitted(body) || of_body(body).is_some() {
        return false;
    }
    let Some(rows) = place(body) else { return false };
    // a plain red stop lens: the lamp's own row without its maps, lit with the brakes alone
    let mut m = AgentMaterial { base: LENS_RED, layer: -1, ..body.materials[lamp] };
    m.flags = (m.flags & !(M_TAIL | F_BLEND)) | M_BRAKE;
    let local = body.materials.len() as u32;
    body.materials.push(m);
    body.material_names.push("VehicleBrakeLamp".into());
    if !body.extensions.is_empty() {
        body.extensions.push(Default::default());
    }
    if !body.extension_maps.is_empty() {
        body.extension_maps.push(vec![]);
    }
    let first = body.vertices.len() as u32;
    let at = |c: usize, r: usize| rows[r][c];
    for r in 0..2 {
        for c in 0..COLUMNS {
            let across = at((c + 1).min(COLUMNS - 1), r) - at(c.saturating_sub(1), r);
            let n = across.cross(at(c, 1) - at(c, 0)).normalize_or_zero();
            let n = if n.z > 0.0 { -n } else { n };
            body.vertices.push(AgentVertex { pos: (at(c, r) + n * OFF_M).to_array(), normal: pack_normal_fine(n), tag: local, ..Default::default() });
        }
    }
    let start = body.opaque.len() as u32;
    let n = COLUMNS as u32;
    for c in 0..n - 1 {
        // seen from behind (+x on the left): wound to face -z
        let (a, b, d, e) = (first + c, first + c + 1, first + n + c, first + n + c + 1);
        body.opaque.extend([a, b, d, b, e, d]);
    }
    let triangles = body.opaque.len() as u32 / 3 - start / 3;
    body.triangles += triangles;
    // (`--car-wear`) the masks have no place for it: each triangle takes the lamp's own
    let runs = body.corner_runs.take();
    body.corner_runs = runs.map(|mut runs| {
        let i = 3 * lamp_tri as u32;
        let corner = runs.iter().find(|r| !r.glass && (r.start..r.start + r.count).contains(&i)).map_or(0, |r| r.corner + i - r.start);
        runs.extend((0..triangles).map(|t| CornerRun { glass: false, start: start + 3 * t, count: 3, corner }));
        runs
    });
    true
}

/// Where `add`'s lens lies: its lower and upper edge on the body's outermost surface seen from
/// behind, left to right (x falling).
fn place(body: &CookedBody) -> Option<[[Vec3; COLUMNS]; 2]> {
    let centre_z = (body.min[2] + body.max[2]) / 2.0;
    let half = WIDTH_M / 2.0;
    let xs: [f32; COLUMNS] = std::array::from_fn(|c| half - WIDTH_M * c as f32 / (COLUMNS - 1) as f32);
    // the triangles behind the middle that cross the lens's width, and whether each is glass
    let near: Vec<([Vec3; 3], bool)> = body
        .opaque
        .chunks_exact(3)
        .chain(body.glass.chunks_exact(3))
        .filter_map(|t| {
            let v = [0, 1, 2].map(|k| &body.vertices[t[k] as usize]);
            let p = v.map(|v| Vec3::from(v.pos));
            let x = p.map(|q| q.x);
            if p.iter().all(|q| q.z > centre_z) || x.iter().all(|x| *x > half + 0.01) || x.iter().all(|x| *x < -half - 0.01) {
                return None;
            }
            let name = body.material_names.get((v[0].tag & 0xffff) as usize).map_or("", |n| n.split('@').next().unwrap_or(""));
            Some((p, matches!(role_of(name), ROLE_GLASS | ROLE_GLASS_TINT)))
        })
        .collect();
    // the outermost surface behind (x, y)
    let hit = |x: f32, y: f32| -> Option<(f32, bool)> {
        near.iter()
            .filter_map(|(p, glass)| {
                let d = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (p[1].y - p[0].y);
                if d.abs() < 1e-12 {
                    return None;
                }
                let u = ((x - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (y - p[0].y)) / d;
                let v = ((p[1].x - p[0].x) * (y - p[0].y) - (x - p[0].x) * (p[1].y - p[0].y)) / d;
                (u >= 0.0 && v >= 0.0 && u + v <= 1.0).then(|| (p[0].z + u * (p[1].z - p[0].z) + v * (p[2].z - p[0].z), *glass))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
    };
    let strip = |top: f32, glass: bool| -> Option<[[Vec3; COLUMNS]; 2]> {
        let mut rows = [[Vec3::ZERO; COLUMNS]; 2];
        for (r, y) in [top - HEIGHT_M, top].into_iter().enumerate() {
            for (c, &x) in xs.iter().enumerate() {
                let (z, g) = hit(x, y)?;
                if glass && !g {
                    return None;
                }
                rows[r][c] = Vec3::new(x, y, z);
            }
        }
        // one surface: no step between its columns
        let smooth = rows.iter().all(|r| r.windows(2).all(|w| (w[0].z - w[1].z).abs() < 0.03));
        let slope = (rows[1][COLUMNS / 2].z - rows[0][COLUMNS / 2].z) / HEIGHT_M;
        (smooth && (glass || slope <= ROOF_END_SLOPE)).then_some(rows)
    };
    let (low, high) = (body.min[1] + 0.4 * (body.max[1] - body.min[1]), body.max[1]);
    let steps = ((high - low) / 0.005) as usize;
    [true, false].into_iter().find_map(|glass| (0..steps).find_map(|i| strip(high - i as f32 * 0.005, glass)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{AgentsJs, read_verified};
    use crate::vehicles::{LampColours, cook_body_opts};

    /// Every road car of the fleet as the play look draws it (fleet-v4 and the studio cars
    /// over fleet-v3), at every level, has a high-mounted stop lamp the rule allows once
    /// cooked; the bus and the box truck, too wide for one, keep none.
    #[test]
    fn high_stop_every_road_car_has_one_the_rule_allows() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut js = AgentsJs::load_fleet(true).unwrap();
        js.apply_studio_cars().unwrap();
        let lamps = LampColours::from_js(&js);
        let rows: Vec<(String, Vec<(bool, Option<HighStop>, bool, CookedBody)>)> = std::thread::scope(|s| {
            let jobs: Vec<_> = js
                .vehicles
                .iter()
                .filter(|(_, b)| b.lods[0].asset().path(&root).is_file())
                .map(|(id, b)| {
                    let (root, lamps) = (&root, &lamps);
                    s.spawn(move || {
                        let levels = b.lods.iter().map(|l| {
                            let mut body = cook_body_opts(&read_verified(root, &l.asset()).unwrap(), lamps, true, true).unwrap();
                            let before = body.opaque.len();
                            let added = add(&mut body);
                            assert_eq!(added, body.opaque.len() > before);
                            (added, of_body(&body), fitted(&body), body)
                        });
                        (id.clone(), levels.collect())
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        assert!(rows.len() >= 20, "{} bodies", rows.len());
        for (id, levels) in &rows {
            for (k, (added, lamp, fitted, body)) in levels.iter().enumerate() {
                assert_eq!(*fitted, !matches!(id.as_str(), "cityBus" | "boxTruck"), "{id} level {k}: the width");
                let Some(l) = lamp else {
                    assert!(!fitted, "{id} level {k}: no high-mounted stop lamp");
                    continue;
                };
                if k == 0 {
                    eprintln!("high stop {id}: {} {:.4} m^2, from {:.2} m up, half width {:.2} m", if *added { "added" } else { "its own" }, l.area, l.y_min, l.half_width);
                }
                if !added {
                    continue;
                }
                assert!(l.area >= LEAST_LENS_M2 * 0.999, "{id} level {k}: {:.6} m^2 is under the rule's least", l.area);
                assert!((l.half_width - f64::from(WIDTH_M) / 2.0).abs() < 0.01, "{id} level {k}: on the centre line");
                assert_eq!(l.triangles.len(), 2 * (COLUMNS - 1), "{id} level {k}: the lens alone, no other lamp joined to it");
                // the masks' runs still cover the opaque list in order
                if let Some(runs) = &body.corner_runs {
                    let at = runs.iter().filter(|r| !r.glass).fold(0, |at, r| {
                        assert_eq!(r.start, at, "{id} level {k}");
                        at + r.count
                    });
                    assert_eq!(at as usize, body.opaque.len(), "{id} level {k}");
                }
            }
        }
        let added: Vec<_> = rows.iter().filter(|(_, l)| l[0].0).map(|(id, _)| id.as_str()).collect();
        eprintln!("high stop: {} bodies, added to {added:?}", rows.len());
    }
}
