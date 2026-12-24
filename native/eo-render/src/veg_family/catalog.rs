//! Every plant a cooked props library holds, by name, with its own measured size,
//! and the planters a plant can stand in. The live editor places them as ordinary
//! prop instances (eo-app `props/placed.rs`), so a placed plant is drawn, casts and
//! is lit as any other of its model. Nothing here changes what is drawn.
//!
//! Names come from the species tables that build the models where there is one (a
//! species added there is listed with no change here); any other plant model is
//! listed under its family and id, so none is left out. Sizes are measured from
//! the model's own mesh at scale 1.

use super::{MODEL_END, VegFamily, family_of, row_of};
use crate::props_lib::{GpuPropMesh, GpuPropModel, PropLibrary, PropVertex};
use crate::props_lib2::arbor_models::ARBOR_BASE;
use crate::props_lib2::ground_plant_models::{GP_SLOTS, GROUND_PLANT_BASE};
use crate::props_lib2::vegetation_models as vm;
use crate::props_lib2::{BEDDING_BASE, CUT_TURF, MONKEYFLOWER_BASE, OH_BASE, SURVEY_BASE, SWITCHBACK_PLANT_BASE, TEA_TREE_BASE, TREE_BASE, VERGE_LIFE_BASE, WORN_TURF_BASE, YARD_ITEM_BASE, yard_items};
use eo_landmarks::vegetation as veg;

/// Live plant settings. Declared here: the crate's root is the engine session's file.
#[path = "../plant_settings.rs"]
pub mod plant_settings;

/// A placeable model.
#[derive(Clone, Debug, PartialEq)]
pub struct PlantModel {
    /// `plant/<species or form>` or `planter/<name>`.
    pub asset: String,
    /// A name to read.
    pub label: String,
    /// The props render model.
    pub model: u32,
    /// The instance scale its scale 1 is drawn at. Not 1 for the surveyed trees of
    /// `--tree-forms`, whose meshes share one box: this gives each its own tree's size.
    pub unit: [f32; 3],
    /// Its top over its origin at scale 1 (m).
    pub height_m: f32,
    /// Its width along x and along z at scale 1 (m).
    pub crown_m: [f32; 2],
    /// The camera hands the model to a baked far picture (`--tree-impostors`).
    pub far_picture: bool,
    /// Where it stops being drawn (m from the camera).
    pub draw_distance_m: f32,
    /// A planter's soil top over its origin (m); None for a plant.
    pub soil_m: Option<f32>,
    /// A planter's soil at scale 1: where a plant's foot can stand; None for a plant.
    pub soil_shape: Option<SoilShape>,
    /// The linear leaf tint its species is planted with (1: the model's own colour).
    pub tint: [f32; 3],
    /// A surveyed tree's species, as the city's list names it (each of its shapes is one asset).
    pub species: Option<String>,
}

/// Where a foot can stand on a planter's soil, about its middle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SoilShape {
    /// Within this radius (m).
    Round(f32),
    /// Within these half extents along x and z (m).
    Rect([f32; 2]),
}

/// The soil of the terracotta pot, the glazed pot, the half barrel and the raised
/// bed, in `yard_items::SOIL_TOP_M` order, as `yard_items.rs` builds them (a test
/// holds them to it; that file is in the library's cache key, so it is not edited
/// for this): each pot's and the barrel's soil disc, and the bed's soil sheet along
/// x and the inside of its boards along z.
const SOIL_SHAPE: [SoilShape; 4] = [
    SoilShape::Round(0.195),
    SoilShape::Round(0.19),
    SoilShape::Round(0.3),
    SoilShape::Rect([2.4 / 2.0 * 0.98, (1.2 - 0.038) / 2.0]),
];

/// The planters: asset, label, yard item, index into `yard_items::SOIL_TOP_M` and `SOIL_SHAPE`.
const PLANTERS: [(&str, &str, u32, usize); 4] = [
    ("planter/terracotta-pot", "terracotta pot", yard_items::POT_TERRACOTTA, 0),
    ("planter/glazed-pot", "glazed pot", yard_items::POT_GLAZED, 1),
    ("planter/half-barrel", "half wine barrel", yard_items::BARREL, 2),
    ("planter/raised-bed", "raised bed", yard_items::RAISED_BED, 3),
];

fn slug(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_owned()
}

/// `WaterGum` -> `water-gum`.
fn kebab(s: &str) -> String {
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && c.is_ascii_uppercase() {
            out.push('-');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

/// Plant render model `model`'s name and tint. `trees`: the library's street species.
fn name_of(model: u32, trees: &[String]) -> (String, [f32; 3]) {
    const WHITE: [f32; 3] = [1.0; 3];
    let at = |names: &[&str], base: u32| model.checked_sub(base).and_then(|i| names.get(i as usize)).map(|n| (*n).to_owned());
    // (a family has several rows: the model's id keeps them apart)
    let fallback = || match row_of(model).and_then(|r| r.family) {
        Some(family) => format!("{}-{model}", slug(VegFamily::name(family))),
        None => format!("surveyed-{}", model.saturating_sub(SURVEY_BASE) + 1),
    };
    // a run of one kind's forms, numbered from 1
    let run = |name: &str, base: u32, n: u32| (base..base + n).contains(&model).then(|| format!("{name}-{}", model - base + 1));
    let mut tint = WHITE;
    // (`--grown-palms`) its kind and variant
    if let Some((kind, v)) = crate::props_lib2::grown_palm_at(model) {
        return (format!("{}-{}", eo_props::palm_kinds::table().kinds[kind].id, v + 1), tint);
    }
    let name = if model == eo_props::Model::Palm as u32 {
        Some("street-palm".to_owned())
    } else if (TREE_BASE..OH_BASE).contains(&model) {
        trees.get((model - TREE_BASE) as usize).map(|n| slug(n))
    } else if (vm::V_TREE..vm::V_SHRUB).contains(&model) {
        tint = veg::TREE_LEAF_TINT.get((model - vm::V_TREE) as usize).copied().unwrap_or(WHITE);
        at(&eo_props::eztree::COASTAL_TREES, vm::V_TREE)
    } else if (vm::V_SHRUB..vm::V_GRASS).contains(&model) {
        tint = veg::SHRUB_LEAF_TINT.get((model - vm::V_SHRUB) as usize).copied().unwrap_or(WHITE);
        at(&eo_props::eztree::COASTAL_SHRUBS, vm::V_SHRUB)
    } else if model == vm::V_GRASS {
        Some("grass-bunch".to_owned())
    } else if model == vm::V_TUFT {
        Some("grass-tuft".to_owned())
    } else if (vm::V_FLOWER..vm::V_ROCK).contains(&model) {
        at(&["wildflower-yellow", "wildflower-violet"], vm::V_FLOWER)
    } else if (vm::V_MEADOW..vm::V_GARDEN).contains(&model) {
        // `eo_landmarks::vegetation::MEADOW_*` order.
        at(&["meadow-sward", "meadow-wild-oats", "meadow-fescue", "meadow-clover", "meadow-ice-plant", "meadow-thatch", "coyote-brush-mound", "sagebrush-mound", "bush-lupine-mound", "bare-soil", "poison-oak", "sticky-monkeyflower", "coffeeberry", "toyon", "seed-stalks", "bluff-buckwheat", "bluff-herbs", "mustard", "meadow-bloom", "annual-grass"], vm::V_MEADOW)
    } else if (vm::V_GARDEN..vm::V_GARDEN_TREE).contains(&model) {
        at(&eo_props::eztree::GARDEN_SHRUBS, vm::V_GARDEN)
    } else if (vm::V_GARDEN_TREE..vm::V_LAWN).contains(&model) {
        at(&eo_props::eztree::GARDEN_TREES, vm::V_GARDEN_TREE)
    } else if (vm::V_BANK..vm::V_SPECIMEN).contains(&model) {
        at(&["cattail", "bank-willow", "sword-fern", "lake-rush"], vm::V_BANK)
    } else if (vm::V_SPECIMEN..vm::V_FORK).contains(&model) {
        // `eo_landmarks::vegetation::PARK_*` order.
        at(&["fan-palm", "tall-fan-palm", "canary-island-date-palm", "blossom-plum", "hedge-shrub", "flax-agave", "fan-palm-b", "medium-fan-palm", "weeping-eucalyptus", "fan-palm-c"], vm::V_SPECIMEN)
    } else if (GROUND_PLANT_BASE..BEDDING_BASE).contains(&model) {
        let k = model - GROUND_PLANT_BASE;
        eo_props::ground_plants::table().get((k / GP_SLOTS) as usize).map(|s| match k % GP_SLOTS {
            0 => slug(&s.id),
            v => format!("{}-{}", slug(&s.id), v + 1),
        })
    } else if (VERGE_LIFE_BASE..VERGE_LIFE_BASE + eo_landmarks::park_verge_life::FORMS.len() as u32).contains(&model) {
        Some(slug(eo_landmarks::park_verge_life::FORMS[(model - VERGE_LIFE_BASE) as usize].name()))
    } else if model >= SWITCHBACK_PLANT_BASE && model < SWITCHBACK_PLANT_BASE + crate::props_lib2::switchback_plants::COUNT {
        at(&["boxwood-hedge", "boxwood-hedge-corner", "hydrangea-rose", "hydrangea-lavender", "hydrangea-cream", "hydrangea-mauve", "hillside-evergreen-shrub", "hillside-perennial-bush"], SWITCHBACK_PLANT_BASE)
    } else if (ARBOR_BASE..MODEL_END).contains(&model) {
        let k = (model - ARBOR_BASE) as usize;
        let n = eo_props::arbor::VARIANTS;
        eo_props::arbor::TAXA.get(k / n).map(|t| format!("arbor-{}-{}", kebab(&format!("{t:?}")), k % n + 1))
    } else if model == vm::V_LAWN {
        Some("yard-lawn".to_owned())
    } else if model == CUT_TURF {
        Some("cut-turf".to_owned())
    } else {
        run("worn-turf", WORN_TURF_BASE, 5)
            .or_else(|| run("seep-monkeyflower", MONKEYFLOWER_BASE, 3))
            .or_else(|| run("tea-tree-hedge", TEA_TREE_BASE, WORN_TURF_BASE - TEA_TREE_BASE))
            .or_else(|| run("bedding", BEDDING_BASE, crate::props_lib2::HUMMINGBIRD - BEDDING_BASE))
    };
    (name.unwrap_or_else(fallback), tint)
}

/// The parts of a cooked library the list reads.
struct Cooked<'a> {
    vertices: &'a [PropVertex],
    indices: &'a [u32],
    meshes: &'a [GpuPropMesh],
    models: &'a [GpuPropModel],
    trees: &'a [String],
    /// The surveyed trees: model -> (species, which of its shapes, from 0).
    surveyed: &'a std::collections::BTreeMap<u32, (String, usize)>,
}

/// Each surveyed tree model the library's switches build, by the species table's own names. A
/// species' first shape is the one it has with `--tree-forms` off, so its name holds either way.
fn surveyed_species() -> std::collections::BTreeMap<u32, (String, usize)> {
    let mut out = std::collections::BTreeMap::new();
    let table = match eo_props::arbor::species::SpeciesTable::get() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("plant list: surveyed trees keep their numbers: {e:#}");
            return out;
        }
    };
    for (row, r) in table.rows.iter().enumerate() {
        for (shape, slot) in eo_props::survey_models::slots_of(row).into_iter().enumerate() {
            out.insert(SURVEY_BASE + slot as u32, (r.key.clone(), shape));
        }
    }
    out
}

/// `PlantModel::unit` of a model.
fn unit(model: u32) -> [f32; 3] {
    use eo_props::survey_models::{HEIGHT, WIDTH, forms};
    let own = model.checked_sub(SURVEY_BASE).and_then(|slot| forms::own_size(slot as usize));
    own.map_or([1.0; 3], |[height, width]| [width / WIDTH, height / HEIGHT, width / WIDTH])
}

/// The box of a model's finest level that holds triangles, in its own frame.
fn extent(lib: &Cooked, m: &GpuPropModel) -> Option<([f32; 3], [f32; 3])> {
    for mesh in m.meshes {
        let Some(g) = lib.meshes.get(mesh as usize) else { continue };
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for (first, count) in [(g.first, g.count), (g.cut_first, g.cut_count)] {
            for &i in lib.indices.get(first as usize..(first + count) as usize).unwrap_or_default() {
                let Some(v) = lib.vertices.get((i64::from(i) + i64::from(g.base_vertex)) as usize) else { continue };
                for k in 0..3 {
                    lo[k] = lo[k].min(v.pos[k]);
                    hi[k] = hi[k].max(v.pos[k]);
                }
            }
        }
        if lo[0] <= hi[0] {
            return Some((lo, hi));
        }
    }
    None
}

/// Every plant and planter `lib` holds a drawable model of, by asset name.
pub fn list(lib: &PropLibrary) -> Vec<PlantModel> {
    list_cooked(&Cooked { vertices: &lib.vertices, indices: &lib.indices, meshes: &lib.meshes, models: &lib.models, trees: &lib.tree_species, surveyed: &surveyed_species() })
}

fn list_cooked(lib: &Cooked) -> Vec<PlantModel> {
    let mut out: Vec<PlantModel> = vec![];
    let mut seen = std::collections::BTreeSet::new();
    let mut add = |asset: String, label: String, model: u32, soil: Option<(f32, SoilShape)>, tint: [f32; 3], species: Option<String>| {
        let Some(m) = lib.models.get(model as usize).filter(|m| m.lod[3] > 0.0) else { return };
        // The card tree is a unit mesh the city stretches to each species' size, and
        // without the palm's GLB its slot holds a bare 1 m trunk (one mesh at every
        // level): neither is a plant of the size its mesh has.
        if model == eo_props::Model::Tree as u32 || (model == eo_props::Model::Palm as u32 && m.meshes[0] == m.meshes[1]) {
            return;
        }
        let Some((lo, hi)) = extent(lib, m) else { return };
        if !(hi[1] > 0.0) {
            return;
        }
        let asset = if seen.contains(&asset) { format!("{asset}-m{model}") } else { asset };
        seen.insert(asset.clone());
        let unit = unit(model);
        out.push(PlantModel {
            asset,
            label,
            model,
            unit,
            height_m: hi[1] * unit[1],
            crown_m: [(hi[0] - lo[0]) * unit[0], (hi[2] - lo[2]) * unit[2]],
            far_picture: m.cast[2] != 0,
            draw_distance_m: m.lod[3],
            soil_m: soil.map(|s| s.0),
            soil_shape: soil.map(|s| s.1),
            tint,
            species,
        });
    };
    for model in 0..lib.models.len() as u32 {
        // (past the families' table: the surveyed trees)
        if model < MODEL_END && family_of(model).is_none() {
            continue;
        }
        if let Some((species, shape)) = lib.surveyed.get(&model) {
            let name = slug(species);
            let asset = match shape {
                0 => format!("plant/{name}"),
                k => format!("plant/{name}-{}", k + 1),
            };
            add(asset, species.clone(), model, None, [1.0; 3], Some(species.clone()));
            continue;
        }
        let (name, tint) = name_of(model, lib.trees);
        add(format!("plant/{name}"), name.replace('-', " "), model, None, tint, None);
    }
    for (asset, label, item, soil) in PLANTERS {
        add(asset.to_owned(), label.to_owned(), YARD_ITEM_BASE + item, Some((yard_items::SOIL_TOP_M[soil], SOIL_SHAPE[soil])), [1.0; 3], None);
    }
    out.sort_by(|a, b| a.asset.cmp(&b.asset));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertex(pos: [f32; 3]) -> PropVertex {
        PropVertex { pos, ..bytemuck::Zeroable::zeroed() }
    }

    #[test]
    fn a_plant_is_named_by_its_species_and_sized_by_its_own_mesh() {
        let vertices = [[-2.0, -0.1, -1.0], [3.0, 8.0, 1.0], [0.0, 4.0, 1.5]].map(vertex);
        let meshes = [GpuPropMesh { first: 0, count: 3, ..Default::default() }];
        let trees = ["street-oak".to_owned()];
        let drawn = GpuPropModel { meshes: [0, 0, 0, u32::MAX], lod: [10.0, 20.0, 0.0, 300.0], ..Default::default() };
        let mut models = vec![GpuPropModel::default(); (YARD_ITEM_BASE + yard_items::COUNT) as usize];
        models[TREE_BASE as usize] = drawn;
        models[eo_props::Model::Hydrant as usize] = drawn; // not a plant
        models[(YARD_ITEM_BASE + yard_items::POT_GLAZED) as usize] = drawn;
        let got = list_cooked(&Cooked { vertices: &vertices, indices: &[0, 1, 2], meshes: &meshes, models: &models, trees: &trees, surveyed: &Default::default() });
        assert_eq!(got.iter().map(|p| p.asset.as_str()).collect::<Vec<_>>(), ["plant/street-oak", "planter/glazed-pot"]);
        let oak = &got[0];
        assert_eq!((oak.model, oak.height_m, oak.crown_m, oak.soil_shape), (TREE_BASE, 8.0, [5.0, 2.5], None));
        assert_eq!((oak.far_picture, oak.draw_distance_m, oak.soil_m), (false, 300.0, None));
        assert_eq!((got[1].soil_m, got[1].soil_shape), (Some(yard_items::SOIL_TOP_M[1]), Some(SoilShape::Round(0.19))));
    }

    #[test]
    fn the_soil_shapes_are_the_ones_the_planters_are_built_with() {
        let src = include_str!("../props_lib2/yard_items.rs");
        for built in [
            "(0.195, SOIL_TOP_M[0])",
            "(0.19, SOIL_TOP_M[1])",
            "disc(b, m.soil, 0.3, 0.38,",
            "let (w, d, h) = (2.4f32, 1.2f32, 0.36f32);",
            "(0.0, d / 2.0, w, 0.038)",
            "[x * 0.98, h - 0.04, z * 0.97]",
        ] {
            assert!(src.contains(built), "yard_items.rs no longer builds {built}: update SOIL_SHAPE");
        }
    }

    #[test]
    fn a_unit_sized_stand_in_is_not_listed_as_a_plant_of_that_size() {
        let vertices = [[-0.5, 0.0, -0.5], [0.5, 1.0, 0.5], [0.0, 1.0, 0.5]].map(vertex);
        let meshes = [GpuPropMesh { first: 0, count: 3, ..Default::default() }; 3];
        let drawn = GpuPropModel { meshes: [0, 1, 2, u32::MAX], lod: [10.0, 20.0, 0.0, 300.0], ..Default::default() };
        let palm = eo_props::Model::Palm as usize;
        let mut models = vec![GpuPropModel::default(); palm.max(eo_props::Model::Tree as usize) + 1];
        models[eo_props::Model::Tree as usize] = drawn; // the card tree
        models[palm] = GpuPropModel { meshes: [0, 0, 0, u32::MAX], ..drawn }; // the trunk proxy
        let listed = |models: &[GpuPropModel]| {
            list_cooked(&Cooked { vertices: &vertices, indices: &[0, 1, 2], meshes: &meshes, models, trees: &[], surveyed: &Default::default() })
                .into_iter()
                .map(|p| p.asset)
                .collect::<Vec<_>>()
        };
        assert!(listed(&models).is_empty());
        models[palm] = drawn; // the installed GLB, with its own far mesh
        assert_eq!(listed(&models), ["plant/street-palm"]);
    }

    #[test]
    fn a_surveyed_tree_is_listed_by_its_species_name_and_each_shape() {
        let vertices = [[-2.0, 0.0, -1.0], [3.0, 8.0, 1.0], [0.0, 4.0, 1.5]].map(vertex);
        let meshes = [GpuPropMesh { first: 0, count: 3, ..Default::default() }];
        let drawn = GpuPropModel { meshes: [0, 0, 0, u32::MAX], lod: [10.0, 20.0, 0.0, 300.0], ..Default::default() };
        let mut models = vec![GpuPropModel::default(); SURVEY_BASE as usize + 3];
        models[SURVEY_BASE as usize..].fill(drawn);
        let surveyed = [(0, ("Arbutus 'Marina'", 0)), (1, ("Olea europaea", 0)), (2, ("Arbutus 'Marina'", 1))]
            .map(|(k, (n, s))| (SURVEY_BASE + k, (n.to_owned(), s)))
            .into();
        let got = list_cooked(&Cooked { vertices: &vertices, indices: &[0, 1, 2], meshes: &meshes, models: &models, trees: &[], surveyed: &surveyed });
        let named: Vec<_> = got.iter().map(|p| (p.asset.as_str(), p.species.as_deref())).collect();
        assert_eq!(named, [("plant/arbutus-marina", Some("Arbutus 'Marina'")), ("plant/arbutus-marina-2", Some("Arbutus 'Marina'")), ("plant/olea-europaea", Some("Olea europaea"))]);
    }

    #[test]
    fn the_species_table_names_every_surveyed_slot_once() {
        let surveyed = surveyed_species();
        assert!(!surveyed.is_empty());
        let mut seen = std::collections::BTreeSet::new();
        for (species, shape) in surveyed.values() {
            assert!(seen.insert((slug(species), *shape)), "{species} shape {shape} twice");
        }
    }

    #[test]
    fn every_plant_row_has_a_distinct_name() {
        let trees: Vec<String> = (0..OH_BASE - TREE_BASE).map(|i| format!("species-{i}")).collect();
        let mut seen = std::collections::BTreeSet::new();
        for m in 0..MODEL_END {
            // (the ground plants' unused variant slots cook no model)
            if family_of(m).is_none() || (GROUND_PLANT_BASE..BEDDING_BASE).contains(&m) {
                continue;
            }
            let (name, tint) = name_of(m, &trees);
            assert!(seen.insert(name.clone()), "{name} twice (model {m})");
            assert!(tint.iter().all(|c| *c > 0.0));
        }
        assert_eq!(name_of(vm::V_GARDEN + 1, &trees).0, "garden-boxwood");
        assert_eq!(name_of(ARBOR_BASE, &trees).0, "arbor-london-plane-1");
    }
}
