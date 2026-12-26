//! What every material of a car file is taken to be (`automotive::detect`), and what is wrong.
//! `cargo run --release -p eo-agents --example vehicle_audit -- FILE|all [--json]`
//! (`all`: the game's bodies at their finest level, the workshop car, the private coupe and the
//! files under external/vehicles.) Markdown on stdout, or JSON.
use anyhow::{Context, Result};
use eo_agents::automotive::detect::{self, Fix, Report};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// (name, file, the workshop id whose aliases it may use)
type Car = (String, PathBuf, Option<String>);

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let json_out = args.iter().any(|a| a == "--json");
    let what = args.iter().find(|a| !a.starts_with("--")).context("expected FILE.glb or all [--json]")?;
    let root = eo_data::DataPaths::discover()?.repo_root;
    let cars = if what == "all" { everything(&root)? } else { vec![(what.clone(), PathBuf::from(what), None)] };
    // finish name -> surface name, from the car records
    let records: Value = serde_json::from_str(&std::fs::read_to_string(eo_data::native_dir().join("eo-agents/data/car-finishes.json"))?)?;
    let surfaces: BTreeMap<String, String> = records["records"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| Some((r["id"].as_str()?.rsplit('/').next()?.to_owned(), r["params"]["surface"].as_str()?.to_owned())))
        .collect();
    let mut all = vec![];
    if !json_out {
        println!("# Vehicle material audit\n\n{} cars. Confidence: 1.00 a name of ours, 0.85 the material's words, 0.70 the parts' words, 0.60 glTF factors, 0.40 shape, 0.20 not matched.\n", cars.len());
    }
    for (name, path, workshop) in cars {
        let result = std::fs::read(&path).map_err(anyhow::Error::from).and_then(|bytes| {
            let g = eo_assets::material_extensions::parse_glb(&bytes).map_err(|e| anyhow::anyhow!("glTF parse: {e}"))?;
            detect::detect(&g.document, g.blob.as_deref().unwrap_or_default(), workshop.as_deref())
        });
        let shown = path.strip_prefix(&root).unwrap_or(&path).display().to_string();
        match result {
            Ok(r) if json_out => all.push(as_json(&name, &shown, &r, &surfaces)),
            Ok(r) => markdown(&name, &shown, &r, &surfaces),
            Err(e) if json_out => all.push(json!({"vehicle": name, "file": shown, "error": format!("{e:#}")})),
            Err(e) => println!("## {name}\n\n`{shown}` not read: {e:#}\n"),
        }
    }
    if json_out {
        println!("{}", serde_json::to_string_pretty(&all)?);
    }
    Ok(())
}

fn everything(root: &Path) -> Result<Vec<Car>> {
    let mut js = eo_agents::catalog::AgentsJs::load_fleet(true)?;
    js.apply_studio_cars()?;
    js.apply_fleet_v5()?;
    if let Err(e) = js.apply_city_bus() {
        eprintln!("{e:#}");
    }
    js.apply_sf_patrol_sedan()?;
    let mut cars: Vec<Car> = js.vehicles.iter().filter_map(|(id, b)| Some((id.clone(), b.lods.first()?.asset().path(root), None))).collect();
    let workshop = root.join("external/vehicle-workshop");
    if let Ok(text) = std::fs::read_to_string(workshop.join("active.json")) {
        let v: Value = serde_json::from_str(&text)?;
        if let (Some(id), Some(sha)) = (v["id"].as_str(), v["sha256"].as_str()) {
            cars.push((format!("workshop: {id}"), workshop.join(format!("{sha}.glb")), Some(id.to_owned())));
        }
    }
    let coupe = root.join("external/local-coupe/coupe.glb");
    if coupe.is_file() {
        cars.push(("private coupe".into(), coupe, None));
    }
    // the car folders' own files (finest level), where they differ from what was listed
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).ok();
    let mut folders: Vec<PathBuf> = std::fs::read_dir(root.join("external/vehicles")).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    folders.sort();
    for dir in folders {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "glb"))
            .filter(|p| !p.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.ends_with("lod1") || s.ends_with("lod2")))
            .collect();
        files.sort();
        for file in files {
            let same = cars.iter().any(|c| size(&c.1) == size(&file) && std::fs::read(&c.1).ok() == std::fs::read(&file).ok());
            if !same {
                let folder = dir.file_name().unwrap_or_default().to_string_lossy();
                cars.push((format!("external/vehicles: {folder}"), file, None));
            }
        }
    }
    Ok(cars)
}

fn surface<'a>(p: &detect::Part, surfaces: &'a BTreeMap<String, String>) -> Option<&'a str> {
    surfaces.get(p.finish.as_deref()?).map(String::as_str)
}

fn as_json(name: &str, file: &str, r: &Report, surfaces: &BTreeMap<String, String>) -> Value {
    let who = |f: Fix| r.issues.iter().filter(|i| i.0 == f).map(|i| i.1.as_str()).collect::<Vec<_>>();
    json!({
        "vehicle": name,
        "file": file,
        "materials": r.parts.iter().map(|p| json!({
            "material": p.material, "name": p.name, "role": p.role, "finish": p.finish, "own_colour": p.own,
            "surface": surface(p, surfaces), "confidence": p.confidence, "evidence": format!("{:?}", p.evidence),
            "reason": p.reason, "area_share": p.share, "bound_name": p.bound_name(),
        })).collect::<Vec<_>>(),
        "shape_fixes": who(Fix::Shape),
        "material_fixes": who(Fix::Material),
    })
}

fn markdown(name: &str, file: &str, r: &Report, surfaces: &BTreeMap<String, String>) {
    println!("## {name}\n\n`{file}`, {} materials.\n", r.parts.len());
    // materials that came out the same share a line
    let mut rows: BTreeMap<(String, String, String, String, String), Vec<&detect::Part>> = BTreeMap::new();
    for p in &r.parts {
        let role = p.role.unwrap_or("(left as authored)").to_owned();
        let mut finish = p.finish.clone().unwrap_or_else(|| if p.role.is_some() { "(factory surface)".into() } else { "-".into() });
        if p.own {
            finish.push_str(" (own colour)");
        }
        let surface = surface(p, surfaces).unwrap_or("-").to_owned();
        rows.entry((role, finish, surface, format!("{:.2}", p.confidence), p.reason.clone())).or_default().push(p);
    }
    println!("| Materials | Role | Finish | Surface | Conf. | Why |\n|---|---|---|---|---|---|");
    for ((role, finish, surface, confidence, reason), parts) in rows {
        let cell = |s: &str| s.replace('|', "/");
        let mut names: Vec<String> = parts.iter().take(3).map(|p| if p.name.is_empty() { "<none>".into() } else { cell(&p.name) }).collect();
        if parts.len() > 3 {
            names.push(format!("and {} more", parts.len() - 3));
        }
        println!("| {} | {role} | {finish} | {surface} | {confidence} | {reason} |", names.join(", "));
    }
    for (fix, title) in [(Fix::Shape, "Shape session fixes"), (Fix::Material, "We fix (material)")] {
        let list: Vec<&str> = r.issues.iter().filter(|i| i.0 == fix).map(|i| i.1.as_str()).collect();
        println!("\n{title}: {}", if list.is_empty() { "nothing found".into() } else { String::new() });
        for line in list {
            println!("- {line}");
        }
    }
    println!();
}
