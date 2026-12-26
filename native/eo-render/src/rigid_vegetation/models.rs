//! Reuse one source mesh across every placement and every pass. A page word
//! addresses a triangle's first index in PropLibrary. Resolving that triple
//! against the original base vertex preserves winding, UVs, materials and wind.
//! No position quantization, vertex welding or conversion to a card occurs here.

use crate::cluster_geometry::{CLUSTER_TRIANGLES, PAGE_INDICES, nanite_pages};
use crate::props_lib::{GpuPropMesh, NONE, PropLibrary};
use crate::props_lib2::SURVEY_BASE;
use crate::veg_family::{self, VegFamily};
use anyhow::{Context, Result, anyhow, ensure};

mod inventory;
pub use inventory::Inventory;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Class {
    Tree,
    Shrub,
    Groundcover,
}

impl Class {
    pub fn name(self) -> &'static str {
        match self {
            Self::Tree => "tree",
            Self::Shrub => "shrub",
            Self::Groundcover => "groundcover",
        }
    }
}

pub fn class(model: u32) -> Option<Class> {
    // (`--grown-palms`) the grown palms page as trees
    if crate::props_lib2::grown_palm_at(model).is_some() {
        return Some(Class::Tree);
    }
    if let Some(slot) = model.checked_sub(SURVEY_BASE) {
        // Dense rows are appended after the static vegetation family table.
        // Bound them by the signed-off survey manifest, never by the last
        // model in a library that may also have a separate live assembly.
        return ((slot as usize) < eo_props::survey_models::model_count().ok()?)
            .then_some(Class::Tree);
    }
    Some(match veg_family::family_of(model)? {
        VegFamily::Shrub => Class::Shrub,
        f if f.is_tree() => Class::Tree,
        _ => Class::Groundcover,
    })
}

#[derive(Debug, Default)]
pub struct CookedMesh {
    pub page_words: Vec<Vec<u32>>,
    /// First alpha-tested page. All pages before this use opaque materials.
    pub cut_page: usize,
    pub clusters: u32,
    pub pages: u32,
}

fn sections(lib: &PropLibrary, mesh_id: u32) -> Result<&GpuPropMesh> {
    let mesh = lib
        .meshes
        .get(mesh_id as usize)
        .context("missing prop mesh")?;
    ensure!(
        mesh.glass_count == 0 && mesh.glass_slot == 0,
        "unexpected glass mesh"
    );
    ensure!(mesh.count != 0 || mesh.cut_count != 0, "empty prop mesh");
    ensure!(mesh.base_vertex >= 0, "negative prop vertex base");
    for (first, count) in [(mesh.first, mesh.count), (mesh.cut_first, mesh.cut_count)] {
        if count != 0 {
            ensure!(
                count.is_multiple_of(3)
                    && first
                        .checked_add(count)
                        .is_some_and(|end| end as usize <= lib.indices.len()),
                "invalid prop triangle range {first}+{count}"
            );
        }
    }
    if mesh.count != 0 && mesh.cut_count != 0 {
        ensure!(
            mesh.first + mesh.count <= mesh.cut_first
                || mesh.cut_first + mesh.cut_count <= mesh.first,
            "overlapping opaque and cutout triangles"
        );
    }
    Ok(mesh)
}

/// Cook the authored level selected by the shared prop culler. Reject the
/// complete mesh on bad input so the caller can retain the source draw.
pub fn cook_mesh(lib: &PropLibrary, mesh_id: u32) -> Result<CookedMesh> {
    let mesh = sections(lib, mesh_id)?;
    let mut result = CookedMesh::default();
    for (first, count) in [(mesh.first, mesh.count), (mesh.cut_first, mesh.cut_count)] {
        result.cut_page = result.page_words.len();
        if count == 0 {
            continue;
        }
        let words: Vec<_> = (first..first + count).step_by(3).collect();
        let mut entries = Vec::with_capacity(words.len().div_ceil(CLUSTER_TRIANGLES));
        for chunk in words.chunks(CLUSTER_TRIANGLES) {
            let start = chunk[0];
            let end = start as usize + 3 * chunk.len();
            let mut low = glam::Vec3::splat(f32::INFINITY);
            let mut high = glam::Vec3::splat(f32::NEG_INFINITY);
            for &local in &lib.indices[start as usize..end] {
                let vertex = lib
                    .vertices
                    .get(mesh.base_vertex as usize + local as usize)
                    .context("prop vertex out of bounds")?;
                let p = glam::Vec3::from_array(vertex.pos);
                ensure!(p.is_finite(), "nonfinite prop position");
                ensure!(
                    (vertex.material as usize) < lib.materials.len(),
                    "missing prop material"
                );
                low = low.min(p);
                high = high.max(p);
            }
            let indices = 3 * chunk.len() as u32;
            entries.push(nanite_pages::Entry {
                object_id: mesh_id,
                center: std::array::from_fn(|a| low[a].midpoint(high[a])),
                parent: 0,
                children: 0,
                coarse_count: indices,
                fine_count: indices,
                address: nanite_pages::Address {
                    page: 0,
                    fine_first: (start - first) / 3,
                    coarse_first: start,
                },
            });
        }
        let plan = nanite_pages::plan(
            &entries,
            &[words],
            nanite_pages::Limits {
                bytes: (PAGE_INDICES * size_of::<u32>()) as u32,
                clusters: 128,
            },
        )
        .map_err(|e| anyhow!("prop mesh {mesh_id} page assignment: {e:?}"))?;
        ensure!(
            plan.pages.iter().map(Vec::len).sum::<usize>() == count as usize / 3,
            "incomplete prop page plan"
        );
        result.clusters += entries.len() as u32;
        result.page_words.extend(plan.pages);
    }
    result.pages = u32::try_from(result.page_words.len())?;
    Ok(result)
}

#[cfg(test)]
mod tests;
