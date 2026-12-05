//! (`--garage-structures`) Export one garage as play plans it (`kit::plan_kit_building`: its
//! ramps, its aprons and driveways, its ground deck raised for its portals), its foundation
//! skirt, and the street surface and ground round it, as Wavefront OBJ with one group per
//! material or street layer, for a look check in Blender before the game's captures (a
//! diagnostic, not a game path). Also writes `cams.json`: eyes on the street at each portal
//! with an apron and at the foot of the first ramp, in Blender's frame.
//!
//! ```text
//! cargo run --release -p eo-render --example garage_scene_obj -- OUT_DIR KEY [MARGIN_M]
//! ```
//! KEY is the building's source key (the sf-garages registry's `building`). Coordinates:
//! metres about the footprint's centre, x east, y up from the ground deck, z south.

use std::fmt::Write as _;
use std::sync::Arc;

use eo_kit::city::KitCity;
use eo_render::kit::{apron_skirt_cuts, kit_floor, plan_kit_building};
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};

/// The street mesh's tiles are looked up on this grid (a lookup step, not their size).
const TILE_PROBE_M: f64 = 20.0;
/// The ground's grid, metres.
const GROUND_STEP_M: f64 = 1.0;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 3, "usage: garage_scene_obj OUT_DIR KEY [MARGIN_M]");
    let out = std::path::PathBuf::from(&a[1]);
    let key = &a[2];
    let margin: f64 = a.get(3).and_then(|m| m.parse().ok()).unwrap_or(30.0);
    std::fs::create_dir_all(&out).expect("out dir");
    eo_kit::garages::pin(true);
    // (`EO_EXPORT_LIGHTS=1`) with the decks' luminaires (`--garage-lights`), and lights.json
    let with_lights = std::env::var("EO_EXPORT_LIGHTS").map(|v| v == "1").unwrap_or(false);
    eo_kit::garages::pin_lights(with_lights);
    // (`EO_EXPORT_CORES=0`) without the stair and elevator cores (`--no-garage-cores`): a before
    if std::env::var("EO_EXPORT_CORES").is_ok_and(|v| v == "0") {
        eo_kit::garages::pin_cores(false);
    }
    // (`EO_EXPORT_CEILING=0`) without the built ceilings (`--no-garage-ceiling`): a before
    if std::env::var("EO_EXPORT_CEILING").is_ok_and(|v| v == "0") {
        eo_kit::garages::pin_ceiling(false);
    }
    eo_kit::typology::set_detail(true);
    let paths = eo_data::DataPaths::discover().expect("paths");
    let city = eo_data::City::load(&paths).expect("city");
    let grid = Arc::new(eo_data::ElevationGrid::load(&paths).expect("elevation"));
    let o = StreetOptions::load().expect("street options");
    let sc = StreetCity::load().expect("street city");
    let plan = eo_street::plan::build_plan(&sc, &o);
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let lift = o.open_ground_lift;
    let sw = Arc::new(StreetWorld::from_plan(o, sc, plan, Terrain { grid, carpet_lift: lift }, BuildingIndex::new(rings)));
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = KitCity::load(&root).expect("kit city");
    let b = kc.records.iter().position(|r| &r.key == key).unwrap_or_else(|| panic!("{key}: not in the city"));
    let (floor, foundation, _) = kit_floor(&kc, &sw, b as u32);
    let planned = plan_kit_building(&kc, Some(&sw), b as u32, floor.y).expect("plans");
    let base = planned.plan.base_y;
    let rec = &kc.records[b];
    let n = rec.polygon.len() as f64;
    let (ox, oz) = rec.polygon.iter().fold((0.0, 0.0), |s, p| (s.0 + p.x / n, s.1 + p.z / n));
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in &rec.polygon {
        lo = [lo[0].min(p.x - margin), lo[1].min(p.z - margin)];
        hi = [hi[0].max(p.x + margin), hi[1].max(p.z + margin)];
    }
    eprintln!("{key}: {} ({} decks), street-front floor {:.2}, ground deck {base:.2}", planned.classified.archetype, planned.classified.storeys, floor.y);

    let mut obj = String::from("mtllib scene.mtl\n");
    let mut mtl = String::new();
    let mut vbase = 1usize;
    let mut group = |obj: &mut String, mtl: &mut String, name: &str, rgb: [f32; 3], pos: &[[f64; 3]], tris: &[[usize; 3]]| {
        if tris.is_empty() {
            return;
        }
        writeln!(mtl, "newmtl {name}\nKd {} {} {}\n", rgb[0], rgb[1], rgb[2]).unwrap();
        writeln!(obj, "o {name}\nusemtl {name}").unwrap();
        for p in pos {
            writeln!(obj, "v {:.3} {:.3} {:.3}", p[0] - ox, p[1] - base, p[2] - oz).unwrap();
        }
        for t in tris {
            writeln!(obj, "f {} {} {}", t[0] + vbase, t[1] + vbase, t[2] + vbase).unwrap();
        }
        vbase += pos.len();
    };
    // the garage, by drawn material
    let mesh = eo_kit::pipeline::build_rung(&planned, 0);
    for (name, _, sink) in &mesh.groups {
        let m = format!("kit-{}", name.replace(['+', ' '], "_"));
        let rgb = if m.contains("membrane") || m.contains("roof") { [0.30, 0.30, 0.29] } else if m.contains("glass") { [0.1, 0.12, 0.14] } else { [0.58, 0.57, 0.54] };
        let pos: Vec<[f64; 3]> = sink.positions.iter().map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).collect();
        let tris: Vec<[usize; 3]> = sink.indices.chunks_exact(3).map(|t| [t[0] as usize, t[1] as usize, t[2] as usize]).collect();
        group(&mut obj, &mut mtl, &m, rgb, &pos, &tris);
    }
    // its foundation skirt, open under the aprons that run down to the street
    let ring: Vec<[f32; 2]> = rec.polygon.iter().map(|p| [p.x as f32, p.z as f32]).collect();
    let (mut sv, mut si) = (vec![], vec![]);
    eo_render::scene::skirt_quads_cut(&ring, base as f32, foundation.bottom_y as f32, &apron_skirt_cuts(&planned), 0, &mut sv, &mut si);
    let pos: Vec<[f64; 3]> = sv.iter().map(|v| [v.pos[0] as f64, v.pos[1] as f64, v.pos[2] as f64]).collect();
    let tris: Vec<[usize; 3]> = si.chunks_exact(3).map(|t| [t[0] as usize, t[1] as usize, t[2] as usize]).collect();
    group(&mut obj, &mut mtl, "skirt", [0.55, 0.54, 0.51], &pos, &tris);
    // the street surface round it, by layer
    let mut keys = std::collections::BTreeSet::new();
    let mut x = lo[0];
    while x <= hi[0] + TILE_PROBE_M {
        let mut z = lo[1];
        while z <= hi[1] + TILE_PROBE_M {
            keys.insert(eo_street::tile_key(x.min(hi[0]), z.min(hi[1])));
            z += TILE_PROBE_M;
        }
        x += TILE_PROBE_M;
    }
    let mut layers: std::collections::BTreeMap<String, (Vec<[f64; 3]>, Vec<[usize; 3]>)> = Default::default();
    for k in keys {
        let tm = sw.tile_mesh(k);
        for (ti, t) in tm.indices.chunks_exact(3).enumerate() {
            let p = [t[0], t[1], t[2]].map(|i| tm.positions[i as usize]);
            let c = [(p[0][0] + p[1][0] + p[2][0]) as f64 / 3.0, (p[0][2] + p[1][2] + p[2][2]) as f64 / 3.0];
            if c[0] < lo[0] || c[0] > hi[0] || c[1] < lo[1] || c[1] > hi[1] {
                continue;
            }
            let (pos, tris) = layers.entry(format!("street-{:?}", tm.layers[ti])).or_default();
            let s = pos.len();
            pos.extend(p.iter().map(|q| [q[0] as f64, q[1] as f64, q[2] as f64]));
            tris.push([s, s + 1, s + 2]);
        }
    }
    for (name, (pos, tris)) in &layers {
        let rgb = match name.as_str() {
            "street-Carriageway" => [0.11, 0.11, 0.115],
            "street-Marking" => [0.8, 0.8, 0.78],
            "street-CurbFace" | "street-CurbTop" => [0.55, 0.55, 0.53],
            "street-Ground" | "street-Verge" => [0.24, 0.23, 0.19],
            _ => [0.50, 0.50, 0.48],
        };
        group(&mut obj, &mut mtl, name, rgb, pos, tris);
    }
    // the ground under it all
    let (nx, nz) = (((hi[0] - lo[0]) / GROUND_STEP_M) as usize + 1, ((hi[1] - lo[1]) / GROUND_STEP_M) as usize + 1);
    let mut pos = vec![];
    for j in 0..nz {
        for i in 0..nx {
            let (x, z) = (lo[0] + i as f64 * GROUND_STEP_M, lo[1] + j as f64 * GROUND_STEP_M);
            pos.push([x, sw.ground(x, z) - 0.02, z]);
        }
    }
    let mut tris = vec![];
    for j in 0..nz - 1 {
        for i in 0..nx - 1 {
            let q = j * nx + i;
            tris.push([q, q + nx, q + 1]);
            tris.push([q + 1, q + nx, q + nx + 1]);
        }
    }
    // the garage's excavation as play cuts it (`kit::garage_terrain_cuts`, the sections' own
    // clipping); `EO_EXPORT_NO_CUT=1` keeps the terrain whole (before)
    let keep_whole = std::env::var("EO_EXPORT_NO_CUT").map(|v| v == "1").unwrap_or(false);
    let cuts = if keep_whole { vec![] } else { eo_render::kit::garage_terrain_cuts(&city, &sw, &|k| k != key) };
    let sections: Vec<_> = cuts.iter().flat_map(|c| c.sections()).collect();
    let (mut pos, tris) = if sections.is_empty() {
        (pos, tris)
    } else {
        let mut out_pos: Vec<[f64; 3]> = vec![];
        let mut out_tris = vec![];
        for t in &tris {
            let mut pieces: Vec<Vec<[f64; 3]>> = vec![t.iter().map(|&i| pos[i]).collect()];
            for sec in &sections {
                let mut next = vec![];
                for poly in pieces {
                    for k in 1..poly.len() - 1 {
                        let tri = [poly[0], poly[k], poly[k + 1]];
                        match sec.shape(tri) {
                            Some(outside) => next.extend(outside),
                            None => next.push(tri.to_vec()),
                        }
                    }
                }
                pieces = next;
            }
            for poly in pieces {
                let s0 = out_pos.len();
                out_pos.extend(poly.iter().copied());
                for k in 1..poly.len() - 1 {
                    out_tris.push([s0, s0 + k, s0 + k + 1]);
                }
            }
        }
        (out_pos, out_tris)
    };
    let _ = &mut pos;
    eprintln!("terrain: {} triangles ({} cut sections)", tris.len(), sections.len());
    group(&mut obj, &mut mtl, "terrain", [0.26, 0.24, 0.2], &pos, &tris);
    std::fs::write(out.join("scene.obj"), obj).expect("obj");
    std::fs::write(out.join("scene.mtl"), mtl).expect("mtl");

    // eyes in Blender's frame (the OBJ imported with -Z forward, Y up: game (x, y, z) -> (x, -z, y))
    let bl = |x: f64, y: f64, z: f64| [x - ox, -(z - oz), y - base];
    let mut cams = vec![];
    for ap in planned.plan.extra["archetype"]["aprons"].as_array().into_iter().flatten() {
        let (Some(edge), Some(s0), Some(s1), Some(out_y)) = (ap["edge"].as_u64(), ap["s"][0].as_f64(), ap["s"][1].as_f64(), ap["outsideY"].as_f64()) else { continue };
        let Some(e) = planned.frame.edges.iter().find(|e| e.index as u64 == edge) else { continue };
        let sc = (s0 + s1) / 2.0;
        let (ex, ez) = e.basis.at(sc, 11.0);
        let (tx, tz) = e.basis.at(sc, -6.0);
        let eye_y = sw.surface_at(ex, ez, None) + 1.6;
        let deck = ap["deck"].as_u64().unwrap_or(0);
        cams.push(serde_json::json!({ "name": format!("portal-e{edge}-s{s0:.0}-deck{deck}"), "eye": bl(ex, eye_y, ez), "at": bl(tx, out_y.max(base) + 0.8, tz), "lens": 24 }));
        // and from across the street, higher: the facade round it
        let (ox2, oz2) = e.basis.at(sc, 45.0);
        cams.push(serde_json::json!({ "name": format!("facade-e{edge}-s{s0:.0}"), "eye": bl(ox2, sw.surface_at(ox2, oz2, None) + 14.0, oz2), "at": bl(tx, out_y + 3.0, tz), "lens": 28 }));
    }
    if let Some(r) = planned.plan.extra["archetype"]["ramp"].as_object() {
        let e = planned.frame.edges.iter().find(|e| Some(e.index as u64) == r["edge"].as_u64()).unwrap();
        let (s0, s1) = (r["s"][0].as_f64().unwrap(), r["s"][1].as_f64().unwrap());
        let w = (r["w"][0].as_f64().unwrap() + r["w"][1].as_f64().unwrap()) / 2.0;
        let (ex, ez) = e.basis.at(s0 - 7.0, w);
        let (tx, tz) = e.basis.at(s1, w);
        let deck1 = base + planned.plan.storeys.get(1).map(|s| s.y0).unwrap_or(0.0);
        cams.push(serde_json::json!({ "name": "ramp-foot", "eye": bl(ex, base + 1.6, ez), "at": bl(tx, deck1 + 0.5, tz), "lens": 18 }));
    }
    // on the ground deck, 12 m from where the terrain stands highest over it inside (the hillside)
    {
        let poly: Vec<[f64; 2]> = planned.frame.polygon.iter().map(|p| [p.x, p.z]).collect();
        let n = poly.len() as f64;
        let c = poly.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n]);
        let mut top = (f64::MIN, c);
        let mut x = lo[0];
        while x < hi[0] {
            let mut z = lo[1];
            while z < hi[1] {
                if eo_street::point_in_ring(x, z, &poly) {
                    let g = sw.ground(x, z) - base;
                    if g > top.0 {
                        top = (g, [x, z]);
                    }
                }
                z += 2.0;
            }
            x += 2.0;
        }
        let (dx, dz) = (c[0] - top.1[0], c[1] - top.1[1]);
        let l = dx.hypot(dz).max(1e-6);
        let eye = [top.1[0] + dx / l * 12.0, top.1[1] + dz / l * 12.0];
        eprintln!("the terrain stands up to {:+.2} over the ground deck inside", top.0);
        cams.push(serde_json::json!({ "name": "hillside-inside", "eye": bl(eye[0], base + 1.6, eye[1]), "at": bl(top.1[0], base + 1.0, top.1[1]), "lens": 18 }));
    }
    // over the garage from its first edge's outside, high: the decks and what stands in them
    if let Some(e) = planned.frame.edges.first() {
        let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
        let (ex, ez) = e.basis.at(e.length / 2.0, margin.max(30.0));
        cams.push(serde_json::json!({ "name": "above", "eye": bl(ex, base + 30.0, ez), "at": bl(c[0], base, c[1]), "lens": 20 }));
    }
    std::fs::write(out.join("cams.json"), serde_json::to_string_pretty(&cams).unwrap()).expect("cams");
    // (`--garage-ceiling`) cams-ceiling.json: in the middle of deck 2's longest aisle, looking
    // down it (the photographs' view), up at its ceiling toward the services' side, and across
    // the stalls along a beam
    {
        let decks = eo_render::garage_stalls::deck_stalls(rec, &planned);
        let mut ceiling_cams = vec![];
        if let Some(d) = decks.iter().find(|d| d.storey == 2).or(decks.get(1)) {
            let longest = d.layout.aisles.iter().max_by(|a, b| {
                let l = |x: &eo_street::lots::Aisle| (x.b[0] - x.a[0]).hypot(x.b[1] - x.a[1]);
                l(a).total_cmp(&l(b))
            });
            if let Some(a) = longest {
                let (dx, dz) = (a.b[0] - a.a[0], a.b[1] - a.a[1]);
                let l = dx.hypot(dz);
                let (t, n) = ([dx / l, dz / l], [-dz / l, dx / l]);
                let at = |s: f64, w: f64| [a.a[0] + t[0] * s + n[0] * w, a.a[1] + t[1] * s + n[1] * w];
                let y = d.y;
                let e = at(l * 0.3, -0.8);
                let f = at(l * 0.95, -0.8);
                ceiling_cams.push(serde_json::json!({ "name": "aisle", "eye": bl(e[0], y + 1.55, e[1]), "at": bl(f[0], y + 1.75, f[1]), "lens": 20, "exposure": 1.5 }));
                let u = at(l * 0.3 + 5.0, a.width / 2.0 - 1.0);
                ceiling_cams.push(serde_json::json!({ "name": "up", "eye": bl(e[0], y + 1.55, e[1]), "at": bl(u[0], y + 2.7, u[1]), "lens": 18, "exposure": 1.5 }));
                let c = at(l * 0.5, 0.0);
                let x = at(l * 0.5 + 2.0, a.width / 2.0 + 6.0);
                ceiling_cams.push(serde_json::json!({ "name": "across", "eye": bl(c[0], y + 1.55, c[1]), "at": bl(x[0], y + 1.9, x[1]), "lens": 20, "exposure": 1.5 }));
                eprintln!("ceiling cameras on storey {}'s aisle {:.0} m long", d.storey, l);
            }
        }
        std::fs::write(out.join("cams-ceiling.json"), serde_json::to_string_pretty(&ceiling_cams).unwrap()).expect("ceiling cams");
    }
    // the frame's origin (game x, z, y of Blender's 0): a game camera (a capture's `resolved` eye) placed in it
    std::fs::write(out.join("origin.json"), serde_json::json!({ "x": ox, "z": oz, "y": base }).to_string()).expect("origin");
    if with_lights {
        // each luminaire in Blender's frame: its lens's middle, its long axis, its peak intensity
        let lights: Vec<_> = eo_kit::archetypes::parking_structure::luminaires(&planned.plan)
            .iter()
            .map(|l| serde_json::json!({ "at": bl(l.pos[0], l.pos[1], l.pos[2]), "along": [l.along[0], -l.along[1]], "candela": l.candela, "storey": l.storey, "lens": l.lens_area }))
            .collect();
        eprintln!("{} luminaires", lights.len());
        std::fs::write(out.join("lights.json"), serde_json::to_string(&lights).unwrap()).expect("lights");
    }
    eprintln!("wrote {} ({} street layers, {} cameras)", out.display(), layers.len(), cams.len());
}
