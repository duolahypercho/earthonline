//! A temporary specimen display, appended only to a requested preview.
//! Never register these slots with the street survey or its impostor layout.
use crate::props_lib::{
    ALBEDO_RES, AUX_RES, Builder, GpuPropMesh, GpuPropModel, HeroPbrAsset, NONE, P_CUT, P_GLB_MAPS,
    P_PARK_BOTANICAL, P_TEX, PropLibrary, decode_png, dilate_colour, push_mat, resample,
    surface_tag_flags, surface_tag_for_material,
};
use anyhow::{Context, Result, ensure};
use std::path::Path;

const MANIFEST: &str = include_str!("../../../assets/tree-nursery-manifest.json");
const ATLAS: &str = "external/tree-nursery/trees.eopbr";
pub const SPECIMENS: [&str; 4] = ["heartleaf", "cypress", "gum", "coconut"];

fn checked(path: &Path, entry: &serde_json::Value) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("{} missing, run bake-tree-nursery.py", path.display()))?;
    ensure!(
        entry["bytes"] == bytes.len() && entry["sha256"] == eo_assets::glb::sha256_hex(&bytes),
        "tree nursery hash mismatch at {}",
        path.display()
    );
    Ok(bytes)
}

pub(crate) fn maps(repo: &Path) -> Result<[Vec<u8>; 3]> {
    let m: serde_json::Value = serde_json::from_str(MANIFEST)?;
    let data = checked(&repo.join(ATLAS), &m["atlas"])?;
    let mut bytes = data
        .strip_prefix(b"EOTRPBR1")
        .context("invalid nursery atlas")?;
    let mut maps = [Vec::new(), Vec::new(), Vec::new()];
    for map in &mut maps {
        let n =
            u32::from_le_bytes(bytes.get(..4).context("short map header")?.try_into()?) as usize;
        let (w, h, rgba) = decode_png(bytes.get(4..4 + n).context("short nursery map")?)?;
        ensure!((w, h) == (4096, 4096), "wrong nursery texture size");
        *map = rgba;
        bytes = &bytes[4 + n..];
    }
    ensure!(bytes.is_empty(), "trailing bytes in nursery atlas");
    dilate_colour(&mut maps[0], 4096, 4);
    Ok(maps)
}

// Arbor's leaf pipeline covers a contiguous suffix of the mesh list.
// Insert the display immediately before that suffix, preserving model IDs.
pub(crate) fn insert_meshes(lib: &mut PropLibrary, new: Vec<GpuPropMesh>) -> u32 {
    let at = lib
        .arbor
        .as_ref()
        .map_or(lib.meshes.len() as u32, |a| a.first_mesh);
    let count = new.len() as u32;
    if let Some(arbor) = &mut lib.arbor {
        arbor.first_mesh += count;
        for model in &mut lib.models {
            for mesh in &mut model.meshes {
                if *mesh != NONE && *mesh >= at {
                    *mesh += count;
                }
            }
        }
    }
    lib.meshes.splice(at as usize..at as usize, new);
    at
}

pub fn append(lib: &mut PropLibrary, repo: &Path) -> Result<u32> {
    let doc: serde_json::Value = serde_json::from_str(MANIFEST)?;
    let layer = lib.layers.len() as i32;
    let [color, normal, orm] = maps(repo)?;
    let small = |data: &[u8], side| resample(4096, 4096, data, 4, side);
    lib.layers.push([
        small(&color, ALBEDO_RES),
        small(&normal, AUX_RES),
        small(&orm, AUX_RES),
    ]);
    drop((color, normal, orm));
    lib.hero_pbr.push(HeroPbrAsset {
        label: "tree-nursery".into(),
        path: ATLAS.into(),
        sha256: doc["atlas"]["sha256"]
            .as_str()
            .context("missing atlas digest")?
            .into(),
        bytes: doc["atlas"]["bytes"]
            .as_u64()
            .context("missing atlas size")?,
    });
    let mut material = |part: &str, cut| {
        let flags = P_TEX
            | P_GLB_MAPS
            | P_PARK_BOTANICAL
            | cut
            | surface_tag_flags(surface_tag_for_material(part));
        let m = push_mat(&mut lib.materials, [255; 3], 1., 0., flags, layer);
        let mat = &mut lib.materials[m as usize];
        mat.params[2] = 1.;
        mat.params[3] = lib.hero_pbr.len() as f32;
        m
    };
    let bark = material("wood", 0);
    let leaf = material("foliage", P_CUT);
    let base = lib.models.len() as u32;
    let mut meshes = Vec::new();
    let mut models = Vec::new();
    for key in SPECIMENS {
        let path = repo
            .join("external/tree-nursery")
            .join(format!("{key}.eotree"));
        let entry = &doc["models"][key];
        let bytes = checked(&path, entry)?;
        let mut tree = super::decode_tree(&path, &bytes)?;
        drop(bytes);
        ensure!(
            entry["vertices"] == tree.positions.len()
                && entry["triangles"] == tree.indices.len() / 3
                && tree
                    .indices
                    .iter()
                    .all(|i| (*i as usize) < tree.positions.len()),
            "invalid {key} mesh"
        );
        // Twigs use opaque bark, including the small shoots within a spray.
        for (part, rgb) in tree.part.iter_mut().zip(&mut tree.colors) {
            if *part == 3 {
                *part = 0;
                *rgb = [0.55; 3];
            }
        }
        let mut b = Builder::default();
        crate::props_lib2::tree_mesh_bark(&mut b, &tree, bark, leaf, f32::INFINITY);
        let top = tree.positions.iter().map(|p| p[1]).fold(0f32, f32::max);
        let center = [0., top * 0.5, 0.];
        let radius = tree
            .positions
            .iter()
            .map(|p| glam::Vec3::from(*p).distance(center.into()))
            .fold(0f32, f32::max);
        let first = lib.indices.len() as u32;
        let count = b.opaque.len() as u32;
        meshes.push(GpuPropMesh {
            first,
            count,
            cut_first: first + count,
            cut_count: b.cut.len() as u32,
            base_vertex: lib.vertices.len() as i32,
            ..Default::default()
        });
        lib.vertices.extend(b.v);
        lib.indices.extend(b.opaque);
        lib.indices.extend(b.cut);
        models.push(GpuPropModel {
            center,
            radius: radius + 0.5,
            lod: [0., 0., 0., 160.],
            cast: [3, 0, 0, 0],
            ..Default::default()
        });
        eprintln!(
            "tree nursery {key}: {:.2} m, {} triangles",
            top,
            tree.indices.len() / 3
        );
    }
    let first = insert_meshes(lib, meshes);
    for (i, mut model) in models.into_iter().enumerate() {
        let index = first + i as u32;
        model.meshes = [index, index, index, NONE];
        lib.models.push(model);
    }
    Ok(base)
}

/// One standalone copy of each catalogue model for the temporary display.
/// Street slots keep their impostor handoff. The exhibit has no far-list
/// records, so it shares the mesh buffers but uses independent visibility.
pub fn append_collection(lib: &mut PropLibrary) -> Result<Vec<(usize, u32)>> {
    use crate::props_lib2::{SURVEY_BASE, survey_models::has_sprays};
    use eo_props::survey_models as sm;
    ensure!(
        sm::enabled() && sm::natural_leaves() && has_sprays(&lib.big_layers, &lib.materials),
        "the tree collection needs the play look with survey trees and natural leaves"
    );
    let table = eo_props::arbor::species::SpeciesTable::get()?;
    let mut slots = Vec::new();
    // Reuse the exact materials from an actual surveyed tree (including the
    // current atlas and transmission). There is no separate exhibit shader.
    let sample = &lib.models[SURVEY_BASE as usize];
    let mesh = &lib.meshes[sample.meshes[0] as usize];
    let material = |i: u32| {
        lib.vertices[(mesh.base_vertex as usize) + lib.indices[i as usize] as usize].material
    };
    let (bark, leaf) = (material(mesh.first), material(mesh.cut_first));
    let mut meshes = Vec::new();
    let mut added = Vec::new();
    for (row, _, tree) in sm::collection::specimens()? {
        let mut b = Builder::default();
        crate::props_lib2::tree_mesh_bark(&mut b, &tree, bark, leaf, f32::INFINITY);
        ensure!(
            !b.opaque.is_empty() && !b.cut.is_empty(),
            "empty collection crown {row}"
        );
        for (i, v) in b.v.iter_mut().enumerate() {
            if tree.part[i] != 0 {
                let f = (tree.positions[i][1] / sm::HEIGHT).clamp(0., 1.);
                v.pad = (-1. - 0.6 * f * f).to_bits();
            }
        }
        let first = lib.indices.len() as u32;
        let count = b.opaque.len() as u32;
        meshes.push(GpuPropMesh {
            first,
            count,
            cut_first: first + count,
            cut_count: b.cut.len() as u32,
            base_vertex: lib.vertices.len() as i32,
            ..Default::default()
        });
        lib.vertices.extend(b.v);
        lib.indices.extend(b.opaque);
        lib.indices.extend(b.cut);
        added.push(row);
    }
    let first = insert_meshes(lib, meshes);
    for (i, row) in added.into_iter().enumerate() {
        let mesh = first + i as u32;
        slots.push((row, lib.models.len() as u32));
        lib.models.push(GpuPropModel {
            meshes: [mesh, mesh, mesh, NONE],
            lod: [0., 0., 0., 165.],
            center: [0., sm::HEIGHT * 0.5, 0.],
            radius: 8.,
            cast: [3, 0, 0, 0],
        });
    }
    for row in 0..table.rows.len() {
        if let Some(i) = sm::index(row) {
            let mut model = lib.models[(SURVEY_BASE + i as u32) as usize];
            model.cast[2] = 0;
            model.lod[3] = 165.;
            slots.push((row, lib.models.len() as u32));
            lib.models.push(model);
        }
    }
    slots.sort_unstable();
    ensure!(
        slots.len() == 427 && slots.windows(2).all(|w| w[0].0 < w[1].0),
        "expected one display slot per living profile"
    );
    Ok(slots)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nursery_rejects_an_untrusted_mesh() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/tree-nursery-manifest.json");
        let sha = eo_assets::glb::sha256_hex(&std::fs::read(&path).unwrap());
        let size = std::fs::metadata(&path).unwrap().len();
        assert!(checked(&path, &serde_json::json!({"bytes":size,"sha256":sha})).is_ok());
        assert!(checked(&path, &serde_json::json!({"bytes":size,"sha256":"wrong"})).is_err());
    }

    #[test]
    fn nursery_assets_have_complete_geometry_and_cutouts() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !root.join("external/tree-nursery").exists() {
            eprintln!("optional tree nursery assets absent");
            return Ok(());
        }
        let m: serde_json::Value = serde_json::from_str(MANIFEST)?;
        for key in SPECIMENS {
            let path = root.join(format!("external/tree-nursery/{key}.eotree"));
            let tree = super::super::decode_tree(&path, &checked(&path, &m["models"][key])?)?;
            assert!(tree.part.contains(&0) && tree.part.contains(&1));
            assert!(
                tree.normals
                    .iter()
                    .all(|n| glam::Vec3::from(*n).is_normalized())
            );
            assert!(tree.uvs.iter().flatten().all(|x| (0.0..=1.0).contains(x)));
            assert_eq!(
                tree.indices.len() / 3,
                m["models"][key]["triangles"].as_u64().unwrap() as usize
            );
        }
        let [colors, _, orm] = maps(&root)?;
        assert!(colors.chunks_exact(4).any(|p| p[3] == 0));
        assert!(orm.chunks_exact(4).all(|p| p[2] == 0));
        Ok(())
    }
}
