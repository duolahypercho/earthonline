//! Counters describe source geometry in the loaded library, independent of
//! placement count, admission to the resident set and draw-time visibility.

use super::{Class, NONE, PropLibrary, SURVEY_BASE, class, sections, veg_family};
use crate::props_lib2::ground_plant_models as gp;
use crate::props_lib2::{OH_BASE, TREE_BASE, arbor_models::ARBOR_BASE, vegetation_models as vm};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

fn source(model: u32) -> &'static str {
    match model {
        SURVEY_BASE.. => "survey",
        ARBOR_BASE.. => "arbor",
        id if id == eo_props::Model::Tree as u32 => "card_fallback",
        TREE_BASE..OH_BASE => "street_species",
        vm::V_TREE..vm::V_SHRUB => "coastal_tree",
        vm::V_SHRUB..vm::V_GRASS => "coastal_shrub",
        vm::V_GRASS | vm::V_TUFT => "grass_clump",
        vm::V_GARDEN..vm::V_GARDEN_TREE => "garden_shrub",
        vm::V_GARDEN_TREE..vm::V_LAWN => "garden_tree",
        vm::V_FORK.. if model < vm::V_FORK + vm::V_FORKS => "grove_tree",
        _ => veg_family::family_of(model)
            .expect("classified vegetation")
            .name(),
    }
}

#[derive(Default)]
struct Counts {
    bound: usize,
    levels: [usize; 4],
    meshes: BTreeSet<u32>,
    opaque: u64,
    cut: u64,
    unbound: Vec<u32>,
    invalid: Vec<(u32, usize, u32)>,
}

impl Counts {
    fn add(&mut self, lib: &PropLibrary, model: u32) {
        let slots = lib
            .models
            .get(model as usize)
            .map_or([NONE; 4], |m| m.meshes);
        if slots == [NONE; 4] {
            self.unbound.push(model);
            return;
        }
        self.bound += 1;
        for (level, mesh_id) in slots.into_iter().enumerate() {
            if level == 3 && mesh_id == NONE {
                continue;
            }
            let Ok(mesh) = sections(lib, mesh_id) else {
                self.invalid.push((model, level, mesh_id));
                continue;
            };
            self.levels[level] += 1;
            if self.meshes.insert(mesh_id) {
                self.opaque += u64::from(mesh.count / 3);
                self.cut += u64::from(mesh.cut_count / 3);
            }
        }
    }

    fn report(&self) -> Value {
        json!({
            "bound_models": self.bound,
            "levels": self.levels,
            "unique_meshes": self.meshes.len(),
            "opaque_triangles": self.opaque,
            "cut_triangles": self.cut,
            "unbound_slots": self.unbound,
            "invalid_levels": self.invalid,
        })
    }
}

#[derive(Default)]
pub struct Inventory {
    classes: BTreeMap<Class, Counts>,
    sources: BTreeMap<&'static str, Counts>,
    manifest_error: Option<String>,
    palm_stand_in: bool,
    reserved_slots: usize,
}

impl Inventory {
    pub fn from_library(lib: &PropLibrary) -> Self {
        let mut inventory = Self::default();
        let survey = eo_props::survey_models::model_count().unwrap_or_else(|e| {
            inventory.manifest_error = Some(e.to_string());
            0
        });
        inventory.palm_stand_in = lib
            .sources
            .iter()
            .any(|s| s.starts_with("palm: procedural stand-in"));
        let forms = eo_props::eztree::street_tree_species()
            .map_or(lib.tree_species.len(), |species| species.len());
        let planting = eo_props::ground_plants::table();
        for model in 0..SURVEY_BASE + survey as u32 {
            let Some(class) = class(model) else { continue };
            // Only authorable IDs contribute to coverage. A reserved slot
            // with data is still counted, so new library bindings are visible.
            let reserved =
                if (gp::GROUND_PLANT_BASE..gp::GROUND_PLANT_BASE + gp::COUNT).contains(&model) {
                    let offset = model - gp::GROUND_PLANT_BASE;
                    planting
                        .get((offset / gp::GP_SLOTS) as usize)
                        .is_none_or(|sp| offset % gp::GP_SLOTS >= sp.variants)
                } else {
                    (TREE_BASE..OH_BASE).contains(&model) && (model - TREE_BASE) as usize >= forms
                };
            if reserved
                && lib
                    .models
                    .get(model as usize)
                    .is_none_or(|m| m.meshes == [NONE; 4])
            {
                inventory.reserved_slots += 1;
                continue;
            }
            inventory.classes.entry(class).or_default().add(lib, model);
            inventory
                .sources
                .entry(source(model))
                .or_default()
                .add(lib, model);
        }
        inventory
    }

    pub fn diagnostics(&self) -> Value {
        let classes: BTreeMap<_, _> = self
            .classes
            .iter()
            .map(|(k, v)| (k.name(), v.report()))
            .collect();
        let sources: BTreeMap<_, _> = self.sources.iter().map(|(k, v)| (*k, v.report())).collect();
        json!({
            "classes": classes,
            "reserved_slots": self.reserved_slots,
            "sources": sources,
            "survey_manifest_error": self.manifest_error,
            "procedural_palm_stand_in": self.palm_stand_in,
        })
    }
}
