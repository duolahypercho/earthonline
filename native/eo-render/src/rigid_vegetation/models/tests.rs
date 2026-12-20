use super::*;
use crate::cluster_draw::brick::trace_source::tests::library;
use crate::props_lib::{GpuPropModel, PropVertex};
use crate::props_lib2::{self as lib2, vegetation_models as vm};
use std::collections::BTreeSet;

#[test]
fn all_catalogue_families_keep_their_own_class() -> Result<()> {
    use Class::*;
    for id in 0..veg_family::MODEL_END {
        assert_eq!(class(id).is_some(), veg_family::is_vegetation(id), "{id}");
    }
    for id in [
        eo_props::Model::Tree as u32,
        eo_props::Model::Palm as u32,
        lib2::TREE_BASE,
        vm::V_TREE,
        vm::V_FORK,
        vm::V_GARDEN_TREE,
        vm::V_SPECIMEN,
        lib2::arbor_models::ARBOR_BASE,
    ] {
        assert_eq!(class(id), Some(Tree));
    }
    for id in [
        vm::V_SHRUB,
        vm::V_GARDEN,
        lib2::SWITCHBACK_PLANT_BASE,
        lib2::TEA_TREE_BASE,
    ] {
        assert_eq!(class(id), Some(Shrub));
    }
    for id in [
        vm::V_GRASS,
        vm::V_TUFT,
        vm::V_LAWN,
        vm::V_MEADOW,
        vm::V_FLOWER,
        vm::V_BANK,
    ] {
        assert_eq!(class(id), Some(Groundcover));
    }
    let end = SURVEY_BASE + eo_props::survey_models::model_count()? as u32;
    for id in SURVEY_BASE..end {
        assert_eq!(class(id), Some(Tree));
    }
    for id in [vm::V_ROCK, end, NONE, eo_props::Model::Bench as u32] {
        assert_eq!(class(id), None);
    }
    Ok(())
}

// Compare the full multiset of source addresses, including repeated vertex
// triples. Verify each original triangle is contiguous within its cluster.
fn check_pages(lib: &PropLibrary, mesh_id: u32) -> Result<CookedMesh> {
    let mesh = lib.meshes[mesh_id as usize];
    let cooked = cook_mesh(lib, mesh_id)?;
    assert_eq!(cooked.pages as usize, cooked.page_words.len());
    let (opaque, cut) = cooked.page_words.split_at(cooked.cut_page);
    let mut clusters = 0;
    for (pages, first, count) in [
        (opaque, mesh.first, mesh.count),
        (cut, mesh.cut_first, mesh.cut_count),
    ] {
        let mut seen = vec![false; (count / 3) as usize];
        for page in pages {
            assert!(!page.is_empty() && page.len() <= PAGE_INDICES);
            for (offset, &word) in page.iter().enumerate() {
                assert!((first..first + count).contains(&word));
                assert_eq!((word - first) % 3, 0);
                let tri = ((word - first) / 3) as usize;
                if tri.is_multiple_of(CLUSTER_TRIANGLES) {
                    clusters += 1;
                } else {
                    assert!(offset > 0 && page[offset - 1] + 3 == word);
                }
                assert!(!std::mem::replace(&mut seen[tri], true));
            }
        }
        assert!(seen.iter().all(|v| *v));
    }
    assert_eq!(clusters, cooked.clusters);
    Ok(cooked)
}

#[test]
fn multipage_mesh_keeps_every_face_once_and_respects_cutout_gaps() -> Result<()> {
    let mut lib = library(0);
    let count = (3 * (PAGE_INDICES + 7)) as u32;
    lib.meshes[0] = GpuPropMesh {
        base_vertex: 1,
        first: 3,
        count,
        cut_first: count + 9,
        cut_count: 6,
        ..Default::default()
    };
    lib.vertices.push(PropVertex::default());
    lib.indices
        .extend([2, 1, 0].into_iter().cycle().take(count as usize));
    lib.indices.extend([NONE; 6]);
    lib.indices.extend([0, 2, 1, 2, 1, 0]);
    let plan = check_pages(&lib, 0)?;
    assert_eq!((plan.pages, plan.cut_page), (3, 2));
    lib.meshes[0].count = 0;
    assert_eq!(check_pages(&lib, 0)?.cut_page, 0);
    lib.meshes[0].cut_count = 0;
    assert!(cook_mesh(&lib, 0).is_err());
    Ok(())
}

#[test]
fn bad_mesh_cannot_partially_replace_the_original() {
    let mut lib = library(0);
    assert!(cook_mesh(&lib, NONE).is_err());
    lib.meshes[0].cut_count = 3;
    assert!(cook_mesh(&lib, 0).is_err());
    lib.meshes[0].cut_count = 0;
    lib.meshes[0].first = NONE;
    assert!(cook_mesh(&lib, 0).is_err());
    lib.meshes[0].first = 0;
    lib.vertices[0].pos[0] = f32::NAN;
    assert!(cook_mesh(&lib, 0).is_err());
    lib.vertices[0].pos[0] = 1.0;
    lib.indices[0] = NONE;
    assert!(cook_mesh(&lib, 0).is_err());
    lib.indices[0] = 0;
    lib.vertices[0].material = NONE;
    assert!(cook_mesh(&lib, 0).is_err());
}

#[test]
fn shared_mesh_counts_once_and_missing_levels_are_explicit() {
    let mut lib = library(0);
    lib.models.resize(
        vm::V_TUFT as usize + 1,
        GpuPropModel {
            meshes: [NONE; 4],
            ..Default::default()
        },
    );
    lib.models[vm::V_GRASS as usize].meshes = [0, 0, 0, NONE];
    lib.models[vm::V_TUFT as usize].meshes = [0, 0, 99, NONE];
    let report = Inventory::from_library(&lib).diagnostics();
    let clumps = &report["sources"]["grass_clump"];
    assert_eq!(clumps["bound_models"], 2);
    assert_eq!(clumps["unique_meshes"], 1);
    assert_eq!(clumps["opaque_triangles"], 1);
    assert_eq!(
        clumps["invalid_levels"],
        serde_json::json!([[vm::V_TUFT, 2, 99]])
    );
}

/// One pass over the exported list and optional additions before the street
/// walk. These are eligibility counts. A settled site may have an alley fit,
/// a pollard or an arbor tag, or may not be placed at all.
#[test]
#[ignore = "CPU-only inventory replay, run in isolation for process-wide inventory switch"]
fn every_survey_source_has_a_dense_slot_or_a_generated_form() -> Result<()> {
    use eo_props::{arbor::species, eztree, inventory_trees, survey_models, tree_survey::TreeJoin};
    use std::collections::BTreeMap;

    let paths = eo_data::DataPaths::discover()?;
    let old = inventory_trees::enabled();
    inventory_trees::set_enabled(true);
    let loaded = eo_props::load_world(&paths);
    inventory_trees::set_enabled(old);
    let world = loaded?;
    let join = TreeJoin::new(&world, eo_data::tree_sizes::TreeSizes::load(&paths)?);
    let list = &world.js.trees;
    let exported = list.exported.context("missing inventory additions")?;
    let catalogue = species::SpeciesTable::get()?;
    let forms = eztree::street_tree_species()?;
    let mut survey = BTreeMap::<usize, usize>::new();
    let mut extra = BTreeMap::<(usize, u32), usize>::new();
    let mut generated = BTreeMap::<u32, usize>::new();
    let mut vacant = Vec::new();
    let mut exact = [0usize; 2];
    let mut unmatched = [0usize; 2];
    for (index, data) in list.data.chunks_exact(list.stride).enumerate() {
        let id = u32::try_from(index)?;
        let source = usize::from(index >= exported);
        let row = join.photoreal_row(&world, id);
        if join.vacant(id) {
            assert!(row.is_none());
            vacant.push(id);
            continue;
        }
        if let Some(row) = row {
            assert_eq!(
                catalogue.row_index(join.species(id).context("unjoined species")?),
                Some(row)
            );
            exact[source] += 1;
            if let Some(slot) = survey_models::index(row) {
                let model = SURVEY_BASE + u32::try_from(slot)?;
                assert_eq!(class(model), Some(Class::Tree));
                *survey.entry(row).or_default() += 1;
                continue;
            }
        } else {
            unmatched[source] += 1;
        }
        // Same table-first, station-zero estimate as the walk's arbor fit.
        let form = &list.forms[data[2] as usize];
        let model = if form == "palm" {
            eo_props::Model::Palm as u32
        } else {
            let variant = match join
                .species(id)
                .and_then(|name| species::table_tree_variant(name, forms.len(), None))
            {
                Some(v) => v,
                None => eztree::surveyed_tree_variant(form, forms.len(), 0.0, None)?,
            };
            assert!(variant < forms.len());
            lib2::TREE_BASE + u32::try_from(variant)?
        };
        assert_eq!(class(model), Some(Class::Tree));
        assert!(model < SURVEY_BASE);
        if let Some(row) = row {
            *extra.entry((row, model)).or_default() += 1;
        }
        *generated.entry(model).or_default() += 1;
    }
    let total = list.data.len() / list.stride;
    let gaps: usize = extra.values().sum();
    println!(
        "exported {exported}, appended {}, exact {exact:?}, unmatched {unmatched:?}, vacant {}, generated by model {generated:?}, exact outside dense catalogue {gaps}",
        total - exported,
        vacant.len()
    );
    for ((row, model), count) in extra {
        println!(
            "row {row} {} -> {model} {} ({count})",
            catalogue.rows[row].key,
            forms[(model - lib2::TREE_BASE) as usize]
        );
    }
    println!("matches by survey row {survey:?}");
    assert_eq!(vacant, survey_models::vacant_ids()?);
    assert_eq!(survey.len(), survey_models::model_count()?);
    assert_eq!(
        survey.values().sum::<usize>() + generated.values().sum::<usize>() + vacant.len(),
        total
    );
    assert_eq!(exact[0], 113364);
    assert_eq!(unmatched[0], 16468);
    assert_eq!(exact[1] + unmatched[1], total - exported);
    assert_eq!(
        generated.values().sum::<usize>(),
        unmatched.iter().sum::<usize>() + gaps
    );
    Ok(())
}

#[test]
#[ignore = "CPU-only full prop library cook, run in isolation for process-wide play switches"]
fn every_builtin_foliage_level_round_trips() -> Result<()> {
    use crate::rigid_vegetation::set_foliage_enabled;
    use eo_props::{ground_plants, survey_models, yards};
    let paths = eo_data::DataPaths::discover()?;
    // Match normal play. The old JS manifest points at unshipped palm-v1 files.
    let was_v2 = eo_props::props_v2::active().is_some();
    eo_props::props_v2::set_street_props_v2(true);
    let js = eo_props::JsProps::load()?;
    let ca = eo_data::CaStandards::load(&paths)?;
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces")?;
    let dome = lib2::dome_standards(&ca)?;
    let ez = eo_props::eztree::cook_all(None)?;
    let arbor = eo_props::arbor::cook_all(None)?;
    let heroes = eo_props::arbor::hero3::cook_heroes(None, eo_props::arbor::grow3::Season::May)?;
    let extras = lib2::LibExtras {
        ez: Some(&ez),
        arbor: Some(&arbor),
        heroes: Some(heroes.as_slice()),
        leaf_pbr: true,
        stand_ins: true,
        species_lod: true,
        bedding: true,
        bed_edges: true,
        cycle_verge: true,
        bank_flowers: true,
        polo_hedge: true,
        verge_life: true,
        turf_fibres: true,
        switchback_plants: true,
        ..Default::default()
    };
    yards::set_enabled(true);
    let native_grass = ground_plants::native_grass();
    ground_plants::set_native_grass(true);
    ground_plants::set_switches(ground_plants::ALL);
    survey_models::configure(true, true);
    survey_models::set_natural_leaves(true);
    survey_models::set_leaf_geometry(true);
    set_foliage_enabled(false);
    let base = PropLibrary::key_with(&js, &extras, dome);
    set_foliage_enabled(true);
    let on = PropLibrary::key_with(&js, &extras, dome);
    let result = PropLibrary::cook_full(&paths.repo_root, &js, lens, &extras, dome);
    set_foliage_enabled(false);
    let restored = PropLibrary::key_with(&js, &extras, dome);
    eo_props::props_v2::set_street_props_v2(was_v2);
    survey_models::set_leaf_geometry(false);
    survey_models::set_natural_leaves(false);
    survey_models::configure(false, false);
    ground_plants::set_switches(0);
    ground_plants::set_native_grass(native_grass);
    yards::set_enabled(false);
    assert_ne!(base, on);
    assert_eq!(base, restored);
    let lib = result?;
    // An available mesh alone cannot distinguish the substitute tree from a
    // verified palm. Test the source records, material maps and both UV sets.
    let palm = lib.models[eo_props::Model::Palm as usize].meshes;
    assert_ne!(palm[0], palm[1]);
    assert_eq!(palm[1], palm[2]);
    for (level, name) in ["palm", "palmFar"].iter().copied().enumerate() {
        use crate::props_lib::{P_CUT, P_GLB_MAPS, P_TEX};
        let prop = js.street_prop(name)?;
        assert_eq!(
            prop.path,
            format!("public/assets/street-props/{name}-v2.glb")
        );
        let source = format!("{name}: {} (sha256 {})", prop.path, &prop.sha256[..12]);
        assert!(lib.sources.contains(&source), "missing {source}");
        let mesh = &lib.meshes[palm[level] as usize];
        assert!(mesh.count > 0 && mesh.cut_count == 0);
        let indices = &lib.indices[mesh.first as usize..(mesh.first + mesh.count) as usize];
        let vertex = |i: u32| &lib.vertices[mesh.base_vertex as usize + i as usize];
        let first = vertex(indices[0]);
        assert!(indices.iter().any(|&i| vertex(i).uv != first.uv));
        assert!(
            indices
                .iter()
                .all(|&i| vertex(i).material == first.material)
        );
        let mat = &lib.materials[first.material as usize];
        assert_eq!(mat.flags & (P_TEX | P_GLB_MAPS | P_CUT), P_TEX | P_GLB_MAPS);
        let [albedo, _, orm] = &lib.layers[mat.layer as usize];
        for map in [albedo, orm] {
            assert!(
                map.chunks_exact(4).any(|pixel| pixel[1] != map[1]),
                "flat map for {name}"
            );
        }
        println!("{source}, {} cooked triangles", mesh.count / 3);
    }
    for (id, model) in lib.models.iter().enumerate() {
        if class(id as u32).is_none() || model.meshes == [NONE; 4] {
            continue;
        }
        for (level, &mesh) in model.meshes.iter().enumerate() {
            if level == 3 && mesh == NONE {
                continue;
            }
            if let Err(e) = sections(&lib, mesh) {
                let source = veg_family::row_of(id as u32).map_or("survey", |row| row.what);
                eprintln!("invalid plant model {id} ({source}) level {level} mesh {mesh}: {e:#}");
            }
        }
    }
    let mut limits = wgpu::Limits::default();
    limits.max_buffer_size = u64::MAX;
    limits.max_storage_buffer_binding_size = u64::from(u32::MAX);
    let prepared = crate::rigid_vegetation::population::Prepared::cook(&lib, &limits)?;
    println!("{}", prepared.stream.diagnostics());
    assert_eq!(prepared.meshes.len(), lib.meshes.len());
    assert_eq!(prepared.models.len(), lib.models.len());
    for m in &prepared.meshes {
        for (first, count) in [
            (m.first, m.count),
            (m.cut_first, m.cut_count.max(m.glass_count)),
        ] {
            assert!(first as usize + count as usize <= prepared.indices.len());
        }
    }
    prepared.replay_entire_library(&lib);
    let report = Inventory::from_library(&lib).diagnostics();
    let mut meshes = BTreeSet::new();
    let mut pages = 0u64;
    let mut clusters = 0u64;
    let mut words = 0usize;
    let start = std::time::Instant::now();
    for (id, model) in lib.models.iter().enumerate() {
        if class(id as u32).is_none() {
            continue;
        }
        for &mesh_id in &model.meshes {
            if mesh_id == NONE || !meshes.insert(mesh_id) {
                continue;
            }
            let plan =
                check_pages(&lib, mesh_id).with_context(|| format!("model {id} mesh {mesh_id}"))?;
            pages += u64::from(plan.pages);
            clusters += u64::from(plan.clusters);
            words += plan.page_words.iter().map(Vec::len).sum::<usize>();
        }
    }
    println!(
        "{} unique meshes, {clusters} clusters, {pages} pages, {} reference bytes, cook and verify {:?}",
        meshes.len(),
        words * 4,
        start.elapsed()
    );
    for id in [vm::V_GRASS, vm::V_TUFT] {
        for &m in &lib.models[id as usize].meshes[..3] {
            let mesh = &lib.meshes[m as usize];
            assert!(mesh.count > 0 && mesh.cut_count == 0);
            let mask = vm::P_MEADOW | vm::P_MEADOW_LIVE;
            for &i in &lib.indices[mesh.first as usize..(mesh.first + mesh.count) as usize] {
                let v = &lib.vertices[mesh.base_vertex as usize + i as usize];
                assert_eq!(lib.materials[v.material as usize].flags & mask, mask);
            }
        }
    }
    let ice = vm::V_MEADOW + u32::from(eo_landmarks::vegetation::MEADOW_ICE_PLANT);
    let far = lib.meshes[lib.models[ice as usize].meshes[2] as usize];
    if eo_landmarks::vegetation::grass3().mats_free {
        assert!(
            far.count > 0 && far.cut_count == 0,
            "missing far ice plant leaves"
        );
        let v = lib.vertices[far.base_vertex as usize + lib.indices[far.first as usize] as usize];
        assert_ne!(
            lib.materials[v.material as usize].flags & vm::P_MEADOW_THICK,
            0
        );
    }
    assert_eq!(lib.tree_species, eo_props::eztree::street_tree_species()?);
    for model in (lib2::TREE_BASE..lib2::TREE_BASE + lib.tree_species.len() as u32)
        .chain([eo_props::Model::Palm as u32, eo_props::Model::Tree as u32])
    {
        assert!(
            lib.models[model as usize].meshes[..3]
                .iter()
                .all(|&mesh| meshes.contains(&mesh)),
            "missing fallback {model}"
        );
    }
    let ground_variants: u32 = ground_plants::table().iter().map(|sp| sp.variants).sum();
    assert_eq!(
        report["sources"]["street_planting"]["bound_models"],
        ground_variants
    );
    assert_eq!(report["sources"]["arbor"]["levels"][3], heroes.len());
    let expected = survey_models::model_count()?;
    assert_eq!(
        report["sources"]["survey"]["levels"],
        serde_json::json!([expected, expected, expected, expected])
    );
    for name in ["tree", "shrub", "groundcover"] {
        let counts = &report["classes"][name];
        assert!(counts["unique_meshes"].as_u64().unwrap() > 0);
        assert_eq!(counts["invalid_levels"], serde_json::json!([]), "{name}");
    }
    Ok(())
}
