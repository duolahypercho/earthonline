//! (`--garage-structures`) Export one or more garages as the kit plans them,
//! as Wavefront OBJ with one group per drawn material, for a look check in
//! Blender before the game's captures (a diagnostic, not a game path).
//!
//! ```text
//! cargo run --release -p eo-kit --example garage_obj -- OUT_DIR KEY [KEY ...]
//! ```
//! KEY is the building's source key (the sf-garages registry's `building`).
//! Coordinates: metres about the first building's footprint centre, x east,
//! y up from its base, z south. `EO_EXPORT_OFF=1` plans with the rule off (before).

use std::fmt::Write as _;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 3, "usage: garage_obj OUT_DIR KEY [KEY ...]");
    let out = std::path::PathBuf::from(&a[1]);
    std::fs::create_dir_all(&out).expect("out dir");
    let off = std::env::var("EO_EXPORT_OFF").map(|v| v == "1").unwrap_or(false);
    eo_kit::garages::pin(!off);
    eo_kit::typology::set_detail(true);
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = eo_kit::city::KitCity::load(&root).expect("kit city");
    let mut obj = String::from("mtllib garage.mtl\n");
    let mut mtl = String::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut vbase = 1usize;
    let mut origin: Option<(f64, f64)> = None;
    for key in &a[2..] {
        let Some(i) = kc.records.iter().position(|r| &r.key == key) else {
            eprintln!("{key}: not in the city");
            continue;
        };
        let rec = &kc.records[i];
        let n = rec.polygon.len() as f64;
        let c = rec.polygon.iter().fold((0.0, 0.0), |s, p| (s.0 + p.x / n, s.1 + p.z / n));
        let (ox, oz) = *origin.get_or_insert(c);
        let planned = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, 0.0).expect("plans");
        let mesh = eo_kit::pipeline::build_rung(&planned, 0);
        eprintln!("{key}: {} ({} storeys, {:.1} m), {} groups", planned.classified.archetype, planned.classified.storeys, planned.classified.height, mesh.groups.len());
        writeln!(obj, "o {key}").unwrap();
        for (name, _tint, sink) in &mesh.groups {
            let m = name.replace(['+', ' '], "_");
            if seen.insert(m.clone()) {
                let col = match m.as_str() {
                    s if s.contains("concrete") || s.contains("cast-stone") => "0.62 0.61 0.58",
                    s if s.contains("membrane") || s.contains("roof") => "0.38 0.38 0.37",
                    s if s.contains("glass") => "0.1 0.12 0.14",
                    _ => "0.55 0.55 0.55",
                };
                writeln!(mtl, "newmtl {m}\nKd {col}\n").unwrap();
            }
            writeln!(obj, "usemtl {m}").unwrap();
            for (p, nn) in sink.positions.iter().zip(&sink.normals) {
                writeln!(obj, "v {:.3} {:.3} {:.3}\nvn {:.4} {:.4} {:.4}", p[0] as f64 - ox, p[1], p[2] as f64 - oz, nn[0], nn[1], nn[2]).unwrap();
            }
            for t in sink.indices.chunks_exact(3) {
                let (x, y, z) = (t[0] as usize + vbase, t[1] as usize + vbase, t[2] as usize + vbase);
                writeln!(obj, "f {x}//{x} {y}//{y} {z}//{z}").unwrap();
            }
            vbase += sink.positions.len();
        }
    }
    std::fs::write(out.join("garage.obj"), obj).unwrap();
    std::fs::write(out.join("garage.mtl"), mtl).unwrap();
    eprintln!("written to {}", out.display());
}
