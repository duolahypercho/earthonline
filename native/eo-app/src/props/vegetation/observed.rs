//! What the GPU worker received for the resident plants. Include opaque
//! and cut-out triangles. Counts alone cannot distinguish a leaf recolour.
use super::{Kind, model_of, plant_name};
use eo_landmarks::{park_verge_life::Form, vegetation::BankForm};
use eo_render::props_lib::{GpuPropMesh, P_BIG, P_TEX, PropLibrary, PropMaterial, PropVertex};
use std::collections::BTreeMap;

pub(crate) type Models = BTreeMap<&'static str, Vec<Level>>;

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Level {
    lod: usize,
    triangles: u32,
    pub(crate) atlas_corners: u32,
    mesh_sha256: String,
}

const WOODS: [Kind; 4] = [
    Kind::Bank(BankForm::Fern),
    Kind::Verge(Form::WoodlandIvy),
    Kind::Verge(Form::FallenLog),
    Kind::Verge(Form::MossyRoots),
];

pub(crate) fn labels(feature: &str) -> Option<Vec<&'static str>> {
    let selected = match feature {
        "fern-pinnae" => &WOODS[..1],
        "ivy-albedo" => &WOODS[1..2],
        "verge-bark" => &WOODS[2..],
        _ => return None,
    };
    Some(selected.iter().copied().map(plant_name).collect())
}

pub(crate) fn models(lib: &PropLibrary) -> Models {
    WOODS
        .into_iter()
        .filter_map(|kind| {
            let model = lib.models.get(model_of(kind) as usize)?;
            if model.lod[3] <= 0.0 {
                return None;
            }
            let levels: Vec<_> = model
                .meshes
                .iter()
                .take(eo_render::props_lib::LODS)
                .enumerate()
                .filter_map(|(lod, &id)| {
                    let mesh = lib.meshes.get(id as usize)?;
                    sample(
                        lod,
                        mesh,
                        &lib.indices,
                        &lib.vertices,
                        &lib.materials,
                        &lib.big_layers,
                    )
                })
                .collect();
            (!levels.is_empty()).then(|| (plant_name(kind), levels))
        })
        .collect()
}

fn sample(
    lod: usize,
    mesh: &GpuPropMesh,
    indices: &[u32],
    vertices: &[PropVertex],
    materials: &[PropMaterial],
    atlas: &[Vec<u8>],
) -> Option<Level> {
    let mut bytes = Vec::new();
    let mut atlas_corners = 0;
    let total = mesh.count.checked_add(mesh.cut_count)?;
    if total == 0 {
        return None;
    }
    for (first, count) in [(mesh.first, mesh.count), (mesh.cut_first, mesh.cut_count)] {
        if count % 3 != 0 {
            return None;
        }
        bytes.extend_from_slice(&count.to_le_bytes());
        if count == 0 {
            continue;
        }
        for &index in indices.get(first as usize..first.checked_add(count)? as usize)? {
            let at = i64::from(mesh.base_vertex) + i64::from(index);
            let mut vertex = *vertices.get(usize::try_from(at).ok()?)?;
            let material = materials.get(vertex.material as usize)?;
            if material.flags & (P_TEX | P_BIG) == (P_TEX | P_BIG)
                && atlas
                    .get(material.layer as usize)
                    .is_some_and(|pixels| !pixels.is_empty())
            {
                atlas_corners += 1;
            }
            // A neighbouring prop may have moved this material to another
            // slot. Compare what the vertex reads, independent of its slot.
            vertex.material = 0;
            bytes.extend_from_slice(bytemuck::bytes_of(&vertex));
            bytes.extend_from_slice(bytemuck::bytes_of(material));
        }
    }
    Some(Level {
        lod,
        triangles: total / 3,
        atlas_corners,
        mesh_sha256: eo_assets::glb::sha256_hex(&bytes),
    })
}

#[cfg(test)]
pub(crate) fn test_mesh(atlas: bool) -> Vec<Level> {
    let mesh = GpuPropMesh {
        count: 3,
        ..Default::default()
    };
    let flags = if atlas { P_TEX | P_BIG } else { 0 };
    let material = PropMaterial {
        flags,
        ..Default::default()
    };
    vec![
        sample(
            0,
            &mesh,
            &[0, 1, 2],
            &[PropVertex::default(); 3],
            &[material],
            &[vec![255; 4]],
        )
        .unwrap(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sample_follows_both_index_ranges_and_the_bound_material() {
        let mesh = GpuPropMesh {
            first: 1,
            count: 3,
            cut_first: 5,
            cut_count: 3,
            base_vertex: 1,
            ..Default::default()
        };
        let indices = [99, 0, 1, 2, 99, 1, 3, 2];
        let mut vertices = [PropVertex::default(); 5];
        vertices[4].material = 1;
        let flat = PropMaterial::default();
        let bark = PropMaterial {
            flags: P_TEX | P_BIG,
            ..flat
        };
        let read = |v: &[PropVertex], m: &[PropMaterial], a: &[Vec<u8>]| {
            sample(2, &mesh, &indices, v, m, a)
        };
        let atlas = [vec![255; 4]];
        let original = read(&vertices, &[flat, bark], &atlas).unwrap();
        assert_eq!(
            (original.lod, original.triangles, original.atlas_corners),
            (2, 2, 1)
        );
        assert_eq!(
            read(&vertices, &[flat, bark], &[]).unwrap().atlas_corners,
            0
        );
        assert_eq!(
            read(&vertices, &[flat, flat], &atlas)
                .unwrap()
                .atlas_corners,
            0
        );
        assert!(read(&vertices[..4], &[flat, bark], &atlas).is_none());
        assert!(read(&vertices, &[flat], &atlas).is_none());
        vertices[4].material = 2;
        let inspect = |v: &[PropVertex]| read(v, &[flat, flat, bark], &atlas).unwrap().mesh_sha256;
        assert_eq!(inspect(&vertices), original.mesh_sha256);
        vertices[4].color[1] = 90;
        assert_ne!(inspect(&vertices), original.mesh_sha256);
        vertices[4].color[1] = 0;
        vertices[1].pos[0] += 0.25;
        assert_ne!(inspect(&vertices), original.mesh_sha256);
    }
}
