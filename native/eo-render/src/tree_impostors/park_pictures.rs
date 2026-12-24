//! (`--park-tree-pictures`, off by default; with `--tree-impostors`) The hill, park and
//! woodland trees' far pictures. The near tier draws them as the coastal tree models
//! (`eo_props::eztree::COASTAL_TREES`); past it they were cards drawn in the shader, dark
//! flat outlines of another tree. With the switch each coastal model has a form in the
//! trees' own set (impostor_bake.rs `Layout::coastal`), baked from the level the near tier
//! ends on, and a far tree draws as its model's picture at its own place, turn and size.
//!
//! What differs from a street tree's: it hands over where its mesh ends (`BAND_M`, the
//! vegetation's draw distance), and it keeps the leaf colour its planting gives it (the
//! species' tint is in the bake, the tree's own light in its jitter byte), as its mesh does.
//!
//! The pictures also cast: the meshes' own sun shadows end 145 m out (props_cull.wgsl) and past
//! that only trees of this set are in the far sun map (tree_impostors_shadow.wgsl), so without
//! the switch a park seen from a hill or the air has no tree shadows on its grass.

use crate::hlod_trees::{FarTree, IMPOSTOR_SHIFT, SPECIES_IMPOSTOR};
use crate::impostor_bake::{Layout, form_dims};
use crate::props_lib2::woodland_light::WoodlandLight;
use anyhow::{Context, Result};
use eo_landmarks::vegetation::{FAR_TREE_SIZE, TREE_LEAF_TINT};
use eo_props::crown_light::Table;
use eo_props::eztree::{COASTAL_TREES, EzMesh};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static WANTED: AtomicBool = AtomicBool::new(false);

/// Set with the command line, before the far list is gathered.
pub fn set_enabled(on: bool) {
    WANTED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    WANTED.load(Ordering::Relaxed)
}

/// `TiInfo::flags`: a coastal model's form.
pub const FLAG_PARK: u32 = 32;

/// Where the near tier's mesh fades out and the picture in (m, the props' distance to the
/// model's sphere): the end of the coastal trees' draw distance (props_cull.wgsl `pr_fade`).
pub fn band() -> [f32; 2] {
    let end = crate::props_lib2::vegetation_models::THIN[0].1;
    [end * (1.0 - crate::props_lib2::FADE_BAND), end]
}

/// A tree's own light on its leaves, either way from its species' (the near tier's
/// `0.85 + 0.3 * draw`), carried in the far record's jitter byte.
pub const OWN_LIGHT: f32 = 0.15;

/// The models' forms in `COASTAL_TREES` order: the level drawn where the mesh ends, its
/// leaves in the species' colour.
pub(crate) fn meshes() -> Result<&'static [EzMesh]> {
    static MESHES: OnceLock<Result<Vec<EzMesh>, String>> = OnceLock::new();
    MESHES
        .get_or_init(|| {
            COASTAL_TREES
                .iter()
                .zip(TREE_LEAF_TINT)
                .map(|(id, tint)| {
                    let mut m = crate::park_tree_mesh::single(id, "distant").map_err(|e| format!("{id}: {e:#}"))?;
                    if let Some(l) = light(id) {
                        m = l.even(&m);
                    }
                    m.colors.resize(m.positions.len(), [1.0; 3]);
                    for (c, part) in m.colors.iter_mut().zip(&m.part) {
                        if *part != 0 {
                            *c = std::array::from_fn(|k| c[k] * tint[k]);
                        }
                    }
                    Ok(m)
                })
                .collect()
        })
        .as_deref()
        .map_err(|e| anyhow::anyhow!("{e}"))
        .context("coastal tree forms")
}

/// (`--leaf-light`) Model `id`'s crown light, the mesh's own (vegetation_models.rs).
fn light(id: &str) -> Option<WoodlandLight> {
    if !eo_props::crown_light::enabled() {
        return None;
    }
    let stock = eo_props::eztree::build_ez_tree(id, "near", 0).ok()?;
    WoodlandLight::of(id, &crate::park_tree_mesh::single(id, "near").ok()?, &stock)
}

/// (`--leaf-light`) What the pictures' shader reads of it, in `COASTAL_TREES` order.
pub(crate) fn lights() -> Vec<Option<Box<Table>>> {
    COASTAL_TREES.iter().map(|id| light(id).map(|l| Box::new(l.table()))).collect()
}

/// Each form's top and reach (m at scale 1).
pub(crate) fn dims() -> Result<&'static [[f32; 2]]> {
    static DIMS: OnceLock<Vec<[f32; 2]>> = OnceLock::new();
    let m = meshes()?;
    Ok(DIMS.get_or_init(|| m.iter().map(form_dims).collect()))
}

/// The street forms stand before the coastal ones in the set.
fn first_layer() -> Option<u32> {
    let n = eo_props::eztree::street_tree_species().ok()?.len() as u32;
    Some(n.min(crate::props_lib2::MAX_TREE_SPECIES))
}

/// Coastal model `sp`'s far tree at the near tier's own place, turn and scale; `own` its light
/// (the near tier's 0..1 draw), `tint` its card's colour (the far canopy map's). None without
/// the switch.
pub fn far_tree(sp: u8, pos: [f32; 3], yaw: f32, scale: [f32; 3], own: f32, tint: u32) -> Option<FarTree> {
    if !enabled() { None } else { picture(sp, pos, yaw, scale, own, tint) }
}

fn picture(sp: u8, pos: [f32; 3], yaw: f32, scale: [f32; 3], own: f32, tint: u32) -> Option<FarTree> {
    let dims = *dims().ok()?.get(sp as usize)?;
    Some(FarTree::impostor(pos, yaw, scale, first_layer()? + u32::from(sp), dims, 2.0 * own - 1.0, tint))
}

/// The crown seen from above of a far tree that draws a coastal form (its record holds the
/// farthest sprig's reach, not the crown's): its visible radius over the record's.
pub(crate) fn visible(t: &FarTree) -> Option<f32> {
    if !enabled() || t.species & SPECIES_IMPOSTOR == 0 {
        return None;
    }
    let layout = Layout { street: first_layer()?, coastal: COASTAL_TREES.len() as u32, ..Layout::default() };
    let sp = ((t.species >> IMPOSTOR_SHIFT) & 0xfff).checked_sub(layout.street).filter(|k| *k < layout.coastal)? as usize;
    Some(FAR_TREE_SIZE[sp].1 / dims().ok()?[sp][1])
}

#[cfg(test)]
#[path = "park_pictures_tests.rs"]
mod tests;
