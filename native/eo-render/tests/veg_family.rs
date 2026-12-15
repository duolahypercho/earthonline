//! Every model of the play look's props library has exactly one vegetation family row
//! (eo-render veg_family.rs), and the rows agree with what the models are made of.
//!
//! It cooks the library as `props_mesh_budget.rs` does with every optional part on (the
//! ez trees with their distant forms, signs, overhead, boats, sign models, signal poles and
//! lamps, the stand-ins, the rear yards, the arbor trees with the leaf pipeline, every
//! ground plant and Golden Gate Park's plants and birds), plus the switchback terraces'
//! plants, which only `--switchback-streets` cooks. The rear yards go on through their
//! setter (`eo_props::yards::set_enabled`), as the play look turns them on. Then:
//! - every cooked model (one with a mesh) is in one row of the table;
//! - every model drawn with a foliage material (`P_LEAF`, `P_CROWN`, the foliage surface
//!   tag, or the meadow's live-plant flags) is in a plant family, save the planted
//!   furniture listed in `PLANTED_FURNITURE`, each with its reason;
//! - the other way round, every model in a plant family draws a plant material (foliage,
//!   the park's botanical cards and bark, or a meadow material), save the rows listed in
//!   `PLANTS_WITHOUT_PLANT_FLAGS` with their reason, so a non-plant range put in a plant
//!   family fails;
//! - no mesh is drawn by two models of different families (or by a plant and a non-plant),
//!   so a per-mesh count gives one family;
//! - every mesh of the library is named by some model, save the meshes the stand-ins
//!   (`props_lib2.rs`, for GLBs absent from the checkout) took a base model's place from:
//!   meshes 4, 5 and 13 on 2026-12-09, with 19 stand-ins. The cull reaches a mesh only
//!   through a model, so those are never drawn and a per-mesh counter has nothing to
//!   attribute for them; the test allows them only beside stand-ins, three at most each.
use eo_render::props_lib::{GpuPropModel, NONE, P_LEAF, P_PARK_BOTANICAL, PropLibrary, SURFACE_TAG_FOLIAGE, surface_tag_of};
use eo_render::props_lib2::vegetation_models::{P_MEADOW, P_MEADOW_LIVE};
use eo_render::props_lib2::{self as lib2, LibExtras, P_CROWN};
use eo_render::veg_family::{self, MODEL_END, VegFamily};
use std::collections::BTreeMap;

/// Models that are not plants but carry living foliage in their own mesh, and why. A
/// per-family count leaves their foliage with the furniture: it cannot be drawn apart.
const PLANTED_FURNITURE: &[(u32, &str)] = &[
    (lib2::FERRY_CAFE_PATIO, "the Ferry Building cafe patio (ferryCafePatio-v1.glb): its planters' foliage is in the patio's one mesh"),
    (lib2::FERRY_BISTRO_SET, "the Ferry Building 1F Parisian bistro dining set (ferryBistroSet-v1.glb): its tabletop flower vase foliage is in the set's one mesh"),
];

/// Plant rows whose models draw no plant flag, and why they are plants all the same. Each is
/// one or more whole rows of the table, named by its constants.
const PLANTS_WITHOUT_PLANT_FLAGS: &[(std::ops::Range<u32>, &str)] = {
    use eo_landmarks::park_verge_life::Form;
    use eo_props::Model;
    const fn verge(f: Form) -> u32 {
        lib2::VERGE_LIFE_BASE + f as u32
    }
    &[
        (Model::Palm as u32..Model::Palm as u32 + 1, "the street palm: palm-v1.glb is not in the checkout, and its stand-in has plain materials"),
        (lib2::BEDDING_BASE..lib2::HUMMINGBIRD, "the Conservatory's bedding annuals: plain vertex-coloured materials"),
        (lib2::CUT_TURF..lib2::TEA_TREE_BASE, "the clipped turf and the seep monkeyflower: plain vertex-coloured materials"),
        (lib2::WORN_TURF_BASE..verge(Form::Paper), "worn turf and the verge's grass, daisies, plantains and clover: plain vertex-coloured materials"),
        (verge(Form::LawnSward)..verge(Form::LawnSward) + 1, "the verge's lawn sward patches: plain vertex-coloured materials"),
        (verge(Form::WoodlandIvy)..verge(Form::Cock), "woodland ivy, fallen logs, leaf litter and mossy root flares: plain vertex-coloured materials"),
    ]
};

fn meshes_of(m: &GpuPropModel) -> impl Iterator<Item = u32> + '_ {
    m.meshes.iter().copied().filter(|&k| k != NONE)
}

fn foliage(flags: u32) -> bool {
    flags & (P_LEAF | P_CROWN) != 0 || surface_tag_of(flags) == SURFACE_TAG_FOLIAGE || flags & (P_MEADOW | P_MEADOW_LIVE) == (P_MEADOW | P_MEADOW_LIVE)
}

/// A material only plants are made of: foliage, the park's botanical cards and bark
/// (`P_PARK_BOTANICAL`) or any meadow material.
fn plant_material(flags: u32) -> bool {
    foliage(flags) || flags & (P_PARK_BOTANICAL | P_MEADOW) != 0
}

/// Whether mesh `k` draws a triangle on a material that passes `test`.
fn draws(lib: &PropLibrary, k: u32, test: fn(u32) -> bool) -> bool {
    let mesh = &lib.meshes[k as usize];
    let runs = [(mesh.first, mesh.count), (mesh.cut_first, mesh.cut_count)];
    runs.iter().any(|&(first, count)| {
        lib.indices[first as usize..(first + count) as usize].iter().any(|&i| {
            let v = &lib.vertices[(mesh.base_vertex + i as i32) as usize];
            lib.materials.get(v.material as usize).is_some_and(|m| test(m.flags))
        })
    })
}

/// Whether mesh `k` draws a triangle on a foliage material.
fn draws_foliage(lib: &PropLibrary, k: u32) -> bool {
    draws(lib, k, foliage)
}

/// The material flags model `m` draws with (a failure's report).
fn flags_of(lib: &PropLibrary, m: &GpuPropModel) -> std::collections::BTreeSet<String> {
    meshes_of(m)
        .flat_map(|k| {
            let mesh = &lib.meshes[k as usize];
            let runs = [mesh.first..mesh.first + mesh.count, mesh.cut_first..mesh.cut_first + mesh.cut_count];
            runs.into_iter().flat_map(move |r| lib.indices[r.start as usize..r.end as usize].iter().map(move |&i| (mesh.base_vertex + i as i32) as usize))
        })
        .filter_map(|v| lib.materials.get(lib.vertices[v].material as usize))
        .map(|mat| format!("{:#010x}", mat.flags))
        .collect()
}

#[test]
fn every_play_look_model_has_one_vegetation_family() {
    let _switches = process_switches_lock();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let cache = eo_assets::default_cache_dir();
    let ez = eo_props::eztree::cook_all(Some(&cache)).unwrap();
    let fonts = eo_props::sign_atlas::Fonts::system().unwrap();
    let (signs, _) = eo_props::sign_atlas::load_or_cook(&cache, &js, &fonts, &[], eo_props::sign_atlas::SIGN_FALLBACK_STREETS).unwrap();
    let overhead = eo_props::overhead::OverheadJs::load().unwrap();
    let bodies = eo_props::boats::load_bodies(&paths.repo_root).unwrap();
    let sign_models = eo_props::sign_models::load(&paths.repo_root, &js.signs.faces).unwrap();
    let poles = eo_props::signal_poles::load(&paths.repo_root).unwrap();
    let arbor = eo_props::arbor::cook_all(Some(&cache)).unwrap();
    let extras = LibExtras {
        ez: Some(&ez),
        signs: Some(&signs),
        overhead: Some(&overhead),
        stand_ins: true,
        species_lod: true,
        boats: Some(&bodies),
        luminaires: true,
        sign_models: Some(&sign_models),
        signal_poles: Some(&poles),
        pole_lamps: true,
        rising_arm_far: true,
        arbor: Some(&arbor),
        leaf_pbr: true,
        bedding: true,
        bed_edges: true,
        cycle_verge: true,
        bank_flowers: true,
        polo_hedge: true,
        verge_life: true,
        turf_fibres: true,
        park_birds: true,
        switchback_plants: true,
        ..Default::default()
    };
    // the rear yards (the play look's `--yard-detail`) and every ground plant, for this cook only
    eo_props::yards::set_enabled(true);
    eo_props::ground_plants::set_switches(eo_props::ground_plants::ALL);
    let lib = PropLibrary::cook_full(&paths.repo_root, &js, lens, &extras, dome);
    eo_props::ground_plants::set_switches(0);
    eo_props::yards::set_enabled(false);
    let lib = lib.unwrap();
    assert!(lib.models.len() as u32 <= MODEL_END, "{} models, the table ends at {MODEL_END}", lib.models.len());

    let mut cooked = 0;
    let mut per_family: BTreeMap<Option<VegFamily>, (u32, u32)> = BTreeMap::new();
    let mut mesh_family: BTreeMap<u32, (Option<VegFamily>, u32)> = BTreeMap::new();
    let mut unlisted_foliage = vec![];
    let mut plants_without = vec![];
    let mut listed_cooked = std::collections::BTreeSet::new();
    for (id, m) in lib.models.iter().enumerate() {
        let id = id as u32;
        if meshes_of(m).next().is_none() {
            continue;
        }
        cooked += 1;
        let row = veg_family::row_of(id).unwrap_or_else(|| panic!("model {id} has no row"));
        let family = row.family;
        let e = per_family.entry(family).or_default();
        e.0 += 1;
        for k in meshes_of(m) {
            assert!((k as usize) < lib.meshes.len(), "model {id} ({}) names mesh {k}", row.what);
            if let Some(&(other, by)) = mesh_family.get(&k) {
                assert_eq!(other, family, "mesh {k} is drawn by model {by} ({:?}) and model {id} ({:?}, {})", other, family, row.what);
            } else {
                mesh_family.insert(k, (family, id));
                e.1 += 1;
            }
        }
        if family.is_none() && meshes_of(m).any(|k| draws_foliage(&lib, k)) && !PLANTED_FURNITURE.iter().any(|(p, _)| *p == id) {
            unlisted_foliage.push(format!("{id} ({})", row.what));
        }
        let plant_flags = meshes_of(m).any(|k| draws(&lib, k, plant_material));
        match PLANTS_WITHOUT_PLANT_FLAGS.iter().find(|(r, _)| r.contains(&id)) {
            Some((_, why)) => {
                assert!(family.is_some(), "{why}: listed as a plant, but model {id} is not in a plant family");
                assert!(!plant_flags, "{why}: listed, but model {id} draws a plant material: take it off the list");
                listed_cooked.insert(why);
            }
            None if family.is_some() && !plant_flags => plants_without.push(format!("{id} ({}; material flags {:?})", row.what, flags_of(&lib, m))),
            None => {}
        }
    }
    // every mesh named by a model, save the meshes the stand-ins took a base model's place from
    let named: std::collections::BTreeSet<u32> = lib.models.iter().flat_map(meshes_of).collect();
    let unnamed: Vec<u32> = (0..lib.meshes.len() as u32).filter(|k| !named.contains(k)).collect();
    let stand_ins: Vec<&String> = lib.sources.iter().filter(|s| s.contains("procedural stand-in")).collect();
    println!("meshes no model names (never drawn): {unnamed:?}; {} stand-ins: {stand_ins:?}", stand_ins.len());
    assert!(unnamed.is_empty() || !stand_ins.is_empty(), "meshes {unnamed:?} are named by no model, and no stand-in replaced a model's meshes");
    assert!(unnamed.len() <= 3 * stand_ins.len(), "{} unnamed meshes for {} stand-ins (three levels each at most)", unnamed.len(), stand_ins.len());
    for (f, (models, meshes)) in &per_family {
        println!("{:>16}: {models} models, {meshes} meshes", f.map_or("not a plant", |f| f.name()));
    }
    println!("{cooked} cooked models of {}, {} meshes", lib.models.len(), lib.meshes.len());
    assert!(unlisted_foliage.is_empty(), "models drawn with foliage materials but not in a plant family: {unlisted_foliage:?}");
    assert!(plants_without.is_empty(), "models in a plant family that draw no plant material: {plants_without:?}");
    for (_, why) in PLANTS_WITHOUT_PLANT_FLAGS {
        assert!(listed_cooked.contains(why), "{why}: listed, but none of its models is cooked: take it off the list");
    }
    for (id, why) in PLANTED_FURNITURE {
        let m = &lib.models[*id as usize];
        assert_eq!(veg_family::family_of(*id), None, "{why}: listed as furniture but in a plant family");
        assert!(meshes_of(m).any(|k| draws_foliage(&lib, k)), "{why}: listed, but no foliage is drawn (or it is not cooked): take it off the list");
    }
    // every family drawn as props models is in the play look's library
    for f in VegFamily::ALL.iter().filter(|f| f.is_props()) {
        assert!(per_family.contains_key(&Some(*f)), "no {} model cooked", f.name());
    }
}

/// The ground plants' and the rear yards' switches are process-wide; this binary's other
/// cook of them (`props_mesh_budget.rs`) takes the same lock.
fn process_switches_lock() -> std::sync::MutexGuard<'static, ()> {
    crate::props_mesh_budget::PROPS_LIBRARY_SWITCHES.lock().unwrap_or_else(|e| e.into_inner())
}
