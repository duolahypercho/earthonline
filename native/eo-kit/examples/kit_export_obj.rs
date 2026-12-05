//! Export the kit's buildings around a point as Wavefront OBJ, for look
//! development outside the game (a diagnostic, not a game path).
//!
//!   cargo run --release -p eo-kit --example kit_export_obj -- <lat> <lon> <half m> <out dir> [rung]
//!
//! Every footprint wholly inside the square (on the drawn plan, at the
//! process's ground scale) is planned as the game plans it
//! (`pipeline::plan_building`, the facade clutter at its default level) and
//! its rung (0, the near one, by default) is written as one OBJ object per
//! building, one group per drawn material. Coordinates are metres about the
//! square's centre: x east, y up (the building's base on the elevation grid
//! under its footprint, less the centre's), z south (the game's own axes).
//! Writes `kit.obj`, `kit.mtl` (each material's colour: the finish's mean
//! colour times the building's paint) and `kit.json` (per building: id,
//! archetype, style, spec summary, materials; the roads' centre lines and
//! the elevation at the centre).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

fn hex_lin(c: u32) -> [f32; 3] {
    let f = |v: u32| {
        let x = v as f32 / 255.0;
        if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
    };
    [f((c >> 16) & 255), f((c >> 8) & 255), f(c & 255)]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: kit_export_obj <lat> <lon> <half m> <out dir> [rung]");
        std::process::exit(2);
    }
    let lat: f64 = a[1].parse().expect("lat");
    let lon: f64 = a[2].parse().expect("lon");
    let half: f64 = a[3].parse().expect("half");
    let out = PathBuf::from(&a[4]);
    let rung: u32 = a.get(5).map(|s| s.parse().expect("rung")).unwrap_or(0);
    // the play look's kit: facade clutter at level 1 and the typology detail on
    // (eo-app main.rs sets both from --facade-clutter / --kit-detail); override
    // with EO_EXPORT_CLUTTER=0 and EO_EXPORT_KIT_DETAIL=0
    let clutter: u8 = std::env::var("EO_EXPORT_CLUTTER").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let detail = std::env::var("EO_EXPORT_KIT_DETAIL").map(|v| v != "0").unwrap_or(true);
    eo_kit::clutter::set_level(clutter);
    eo_kit::typology::set_detail(detail);
    eprintln!("facade clutter {clutter}, kit detail {detail}");
    // the game's opt-in kit look switches: EO_EXPORT_STUCCO_VARIETY=1 (`--stucco-variety`),
    // EO_EXPORT_PALETTE_V2=1 (`--wall-palette-v2`)
    let on = |k: &str| std::env::var(k).map(|v| v == "1").unwrap_or(false);
    eo_kit::archetypes::stucco_row::set_variety(on("EO_EXPORT_STUCCO_VARIETY"));
    eo_kit::wall_paint::set_palette_v2(on("EO_EXPORT_PALETTE_V2"));
    eprintln!("stucco variety {}, palette v2 {}", eo_kit::archetypes::stucco_row::variety(), eo_kit::wall_paint::palette_v2());
    // EO_EXPORT_KIT_RELIEF=1 (`--kit-relief`)
    eo_kit::relief::set_enabled(on("EO_EXPORT_KIT_RELIEF"));
    // look development: EO_EXPORT_STYLES="tract-storybook:1,interwar:0,..." makes every stucco
    // row take these (style, pitched roof) pairs in turn by seed (stucco_row::set_style_override)
    if let Ok(v) = std::env::var("EO_EXPORT_STYLES") {
        let list: Vec<(String, bool)> = v
            .split(',')
            .filter_map(|t| {
                let mut it = t.trim().split(':');
                Some((it.next()?.to_string(), it.next().map(|p| p == "1").unwrap_or(false)))
            })
            .collect();
        eprintln!("stucco-row styles forced in turn: {list:?}");
        eo_kit::archetypes::stucco_row::set_style_override(Some(list));
    }
    std::fs::create_dir_all(&out).expect("out dir");
    let root = eo_kit::repo_root().expect("repo root");
    let (city, kc) = eo_kit::city::KitCity::load(&root).expect("kit city");
    let paths = eo_data::DataPaths { repo_root: root.clone() };
    let elev = eo_data::ElevationGrid::load(&paths).expect("elevation");
    let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    let gs = eo_data::groundscale::scale();
    let (cx, cz) = pf.to_plan(lon, lat);
    let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
    let half = half * gs;
    let y_centre = elev.sample(cx, cz).unwrap_or(0.0);
    let mut obj = String::new();
    let mut mtl = String::new();
    let mut mats: BTreeMap<String, [f32; 3]> = BTreeMap::new();
    let mut rows = vec![];
    let mut vbase = 1usize;
    writeln!(obj, "# eo-kit buildings about lat {lat} lon {lon}, rung {rung}; x east, y up, z south (metres)\nmtllib kit.mtl").unwrap();
    for (i, rec) in kc.records.iter().enumerate() {
        let poly = &rec.polygon;
        if poly.is_empty() || !poly.iter().all(|p| (p.x - cx).abs() < half - 1.0 && (p.z - cz).abs() < half - 1.0) {
            continue;
        }
        if kc.excluded.contains(&i) {
            rows.push(serde_json::json!({ "id": rec.id, "type": "hand-built" }));
            continue;
        }
        // the base: the lowest elevation under the footprint's corners
        let base = poly.iter().filter_map(|p| elev.sample(p.x, p.z)).fold(f64::MAX, f64::min);
        let base = if base == f64::MAX { y_centre } else { base };
        let Some(planned) = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, base) else { continue };
        let mesh = eo_kit::pipeline::build_rung(&planned, rung);
        let name = format!("b{i}_{}_{}", planned.classified.archetype, rec.id);
        writeln!(obj, "o {name}").unwrap();
        let mut tris = 0usize;
        let mut used = vec![];
        for (mname, tint, sink) in &mesh.groups {
            // as the renderer draws it: a painted finish's paint lies on the neutral primer
            // (wall_paint::drawn_base), every other material on its own mean colour
            let own = eo_kit::wall_paint::drawn_base(mname).or_else(|| eo_kit::roof_measured::material_colour(mname)).unwrap_or([0.6; 3]);
            let t = tint.map(hex_lin).unwrap_or([1.0; 3]);
            let colour = [own[0] * t[0], own[1] * t[1], own[2] * t[2]];
            let key = match tint {
                Some(t) => format!("{mname}__{t:06x}"),
                None => mname.clone(),
            };
            mats.insert(key.clone(), colour);
            used.push(serde_json::json!({ "material": mname, "key": key, "tint": tint.map(|t| format!("#{t:06x}")), "linear": colour, "triangles": sink.triangles() }));
            writeln!(obj, "g {name}__{mname}\nusemtl {key}").unwrap();
            for (p, n) in sink.positions.iter().zip(&sink.normals) {
                writeln!(obj, "v {:.4} {:.4} {:.4}\nvn {:.4} {:.4} {:.4}", p[0] - cx, p[1] - y_centre, p[2] - cz, n[0], n[1], n[2]).unwrap();
            }
            for t in sink.indices.chunks_exact(3) {
                let (x, y, z) = (t[0] as usize + vbase, t[1] as usize + vbase, t[2] as usize + vbase);
                writeln!(obj, "f {x}//{x} {y}//{y} {z}//{z}").unwrap();
            }
            vbase += sink.positions.len();
            tris += sink.triangles();
        }
        let sp = &planned.spec;
        let arch = &sp["archetype"];
        let f = &planned.frame;
        rows.push(serde_json::json!({
            "id": rec.id, "object": name, "type": planned.classified.archetype, "index": i,
            "style": arch["style"], "treatment": arch["treatment"], "kinds": arch["kinds"], "pitched": arch["pitched"],
            "curvedBays": arch["curvedBays"], "cantedBays": arch["cantedBays"], "gate": arch["gate"], "wall": arch["wall"],
            "height": sp["height"], "storeys": sp["storeys"], "materials": sp["materials"], "evidence": arch["evidence"],
            "year_built": planned.classified.year_built, "district": planned.classified.civic.as_ref().and_then(|c| c.district.clone()),
            "base_y": base - y_centre, "triangles": tris,
            "front_edge": f.edges.get(f.front_edge_index).map(|e| serde_json::json!({ "a": [e.start.x - cx, e.start.z - cz], "b": [e.end.x - cx, e.end.z - cz], "n": [e.n.x, e.n.z], "length": e.length })),
            "footprint": poly.iter().map(|p| [((p.x - cx) * 100.0).round() / 100.0, ((p.z - cz) * 100.0).round() / 100.0]).collect::<Vec<_>>(),
            "groups": used,
        }));
    }
    for (k, c) in &mats {
        writeln!(mtl, "newmtl {k}\nKd {:.5} {:.5} {:.5}\nillum 1\n", c[0], c[1], c[2]).unwrap();
    }
    let roads: Vec<_> = city
        .roads
        .iter()
        .filter(|r| r.points64.iter().any(|p| (p[0] - cx).abs() < half + 60.0 && (p[1] - cz).abs() < half + 60.0))
        .map(|r| serde_json::json!({ "id": r.id, "name": r.name, "highway": r.highway, "lanes": r.lanes, "points": r.points64.iter().map(|p| [p[0] - cx, p[1] - cz]).collect::<Vec<_>>() }))
        .collect();
    // the ground: the elevation grid sampled every `step` m over the square and a margin
    let step = 4.0;
    let reach = half + 200.0;
    let n = (2.0 * reach / step) as usize + 1;
    let mut heights = Vec::with_capacity(n * n);
    for j in 0..n {
        for i in 0..n {
            let (x, z) = (cx - reach + i as f64 * step, cz - reach + j as f64 * step);
            heights.push(((elev.sample(x, z).unwrap_or(y_centre) - y_centre) * 100.0).round() / 100.0);
        }
    }
    let doc = serde_json::json!({
        "centre": { "lat": lat, "lon": lon, "plan": [cx, cz], "elevation": y_centre }, "ground_scale": gs, "rung": rung,
        "axes": "x east, y up, z south; metres about the centre",
        "ground": { "step": step, "n": n, "x0": -reach, "z0": -reach, "heights": heights, "rows": "z (south) major, x (east) minor" },
        "buildings": rows, "roads": roads,
    });
    std::fs::write(out.join("kit.obj"), obj).unwrap();
    std::fs::write(out.join("kit.mtl"), mtl).unwrap();
    std::fs::write(out.join("kit.json"), serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    let n = doc["buildings"].as_array().map(|v| v.len()).unwrap_or(0);
    println!("{n} buildings, {} materials, {} roads -> {}", mats.len(), roads.len(), out.display());
}
