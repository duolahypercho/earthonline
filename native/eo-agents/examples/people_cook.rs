//! Inspect the verified MetaHuman library. Use EO_METAHUMAN_ACTOR for the lead,
//! EO_METAHUMAN_FIT for its optional fit, and EO_METAHUMAN_CROWD for residents.
//!
//!   cargo run --release -p eo-agents --example people_cook [-- --no-cache] [--sheet DIR]

use eo_agents::library::{Library, PeopleSource};

fn main() -> anyhow::Result<()> {
    let paths = eo_data::DataPaths::discover()?;
    let args: Vec<String> = std::env::args().collect();
    let no_cache = args.iter().any(|a| a == "--no-cache");
    let cache = (!no_cache).then(eo_assets::default_cache_dir);
    let actor = eo_data::external::METAHUMAN_ACTOR.root().filter(|p| p.join("cast.json").is_file());
    let crowd = std::env::var_os("EO_METAHUMAN_CROWD").map(std::path::PathBuf::from);
    let people = if actor.is_some() || crowd.is_some() { PeopleSource::MetaHuman } else { PeopleSource::Off };
    let t = std::time::Instant::now();
    let mut lib = Library::load_with(&paths.repo_root, cache.as_deref(), &people)?;
    if let Some(root) = actor {
        let fit = std::env::var_os("EO_METAHUMAN_FIT").map(std::path::PathBuf::from);
        lib = lib.with_portrait_build(&root, fit.as_deref(), true, eo_agents::PortraitHair::Source.into(), None)?;
    }
    if let Some(root) = crowd {
        lib = lib.with_resident_profiles(&root, eo_agents::PortraitHair::Source, 37)?;
    }
    let m = &lib.meta;
    println!(
        "people {:?}: {} ({}), {} models, {} meshes, {:.2} M vertices, {:.2} M triangles, bones {:.2} MB ({} people groups, people tables {:.2} MB), {} atlases at {} px ({:.1} MB), {} in {:.0} ms (people cook {:.0} ms)",
        people,
        m.people_source,
        m.people_fallback.as_deref().unwrap_or(if m.people_models.is_empty() { "no actors" } else { "drawn" }),
        lib.models.len(),
        lib.meshes.len(),
        lib.vertices.len() as f64 / 1e6,
        lib.indices.len() as f64 / 3e6,
        lib.bones.len() as f64 * 16.0 / 1e6,
        m.people_groups,
        m.people_bone_bytes as f64 / 1e6,
        lib.atlases.len(),
        m.atlas_res,
        lib.atlases.iter().map(|a| a.maps.iter().chain(a.bc.iter()).map(|v| v.len()).sum::<usize>()).sum::<usize>() as f64 / 1e6,
        if lib.from_cache { "read from the cache" } else { "cooked" },
        t.elapsed().as_secs_f64() * 1e3,
        m.people_cook_ms
    );
    for &pm in &m.people_models {
        let model = lib.models[pm as usize];
        let tris: Vec<u32> = model.meshes.iter().map(|&k| lib.triangles(k)).collect();
        let h = m.family_heights.get(m.people_models.iter().position(|&x| x == pm).unwrap()).copied().unwrap_or(0.0);
        println!("  {:>3} {:<22} height {:.2} m, skeleton {} triangles hero/near/mid/far {:?}", pm, m.model_names[pm as usize], h, model.skeleton, tris);
    }
    if !m.people_models.is_empty() {
        println!("player: {} ({:?} triangles)", m.model_names[m.player_model as usize], lib.models[m.player_model as usize].meshes.map(|k| lib.triangles(k)));
    }
    for n in &m.people_notes {
        println!("note: {n}");
    }
    for miss in &m.missing {
        println!("missing: {miss}");
    }
    // the slots and what fills them.
    let mo = &m.motion;
    println!(
        "motion: walk {} ({} styles, {} frames a loop), standing {} ({} loops); clip frames {:?} base {:?}; people tables {:.2} MB, all joint tables {:.2} MB",
        if mo.walk.is_empty() { "none" } else { &mo.walk },
        mo.styles.len(),
        mo.walk_frames,
        if mo.standing.is_empty() { "none" } else { &mo.standing },
        mo.loops.iter().map(|l| l.len()).sum::<usize>(),
        m.clip_frames,
        m.clip_base,
        m.people_bone_bytes as f64 / 1e6,
        lib.bones.len() as f64 * 16.0 / 1e6
    );
    for (g, row) in mo.group_walk.iter().enumerate() {
        let s: Vec<String> = row.iter().zip(&mo.styles).map(|(w, s)| format!("{} {:.2} m {:.2} m/s", s.name, w[0], w[1])).collect();
        println!("  group {g} ({}): {}", if mo.group_female.get(g) == Some(&true) { "women" } else { "men" }, s.join(", "));
    }
    for n in mo.notes.iter().chain(&mo.fallback) {
        println!("motion note: {n}");
    }
    if args.iter().any(|a| a == "--check-all") {
        anyhow::ensure!(!m.people_models.is_empty(), "no MetaHuman pack installed");
        for &id in &m.people_models {
            let model = lib.models[id as usize];
            anyhow::ensure!(model.class == eo_agents::CLASS_PERSON && model.joints as usize == eo_agents::skeleton::JOINTS.len(),
                "invalid model {id}");
            anyhow::ensure!(model.meshes.iter().all(|&mesh| lib.triangles(mesh) > 0), "missing tier for model {id}");
        }
        println!("checked all {} imported models", m.people_models.len());
    }
    let sheets = if let Some(i) = args.iter().position(|a| a == "--sheet-ids") {
        Some((args.get(i + 2), Some(args.get(i + 1).ok_or_else(|| anyhow::anyhow!("expected IDs and directory"))?)))
    } else {
        args.iter().position(|a| a == "--sheet").map(|i| (args.get(i + 1), None))
    };
    if let Some((dir, ids)) = sheets {
        let dir = std::path::Path::new(dir.ok_or_else(|| anyhow::anyhow!("expected sheet directory"))?);
        std::fs::create_dir_all(dir)?;
        for h in &m.hero_models {
            let name = &m.model_names[h.model as usize];
            if ids.is_some_and(|list| !list.split(',').any(|id| id == name.as_str() || id.parse::<u32>() == Ok(h.model))) {
                continue;
            }
            let Some(hd) = lib.hd_heads.get(h.hd_head_layer as usize) else { continue };
            let side = hd.res.min(256);
            let off: usize = (0..(hd.res / side).ilog2()).map(|l| eo_agents::skeleton::bc_level_bytes(0, hd.res >> l)).sum();
            let size = eo_agents::skeleton::bc_level_bytes(0, side);
            let rgba = eo_agents::skeleton::bc_level_rgba(0, &hd.head_albedo_bc3[off..off + size], side);
            let file = std::io::BufWriter::new(std::fs::File::create(dir.join(format!("head-{}.png", h.model)))?);
            let mut e = png::Encoder::new(file, side, side);
            e.set_color(png::ColorType::Rgba);
            e.set_depth(png::BitDepth::Eight);
            e.write_header()?.write_image_data(&rgba)?;
        }
        println!("wrote head maps to {}", dir.display());
    }
    Ok(())
}
