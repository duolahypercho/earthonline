//! Convert one native rung to a region resource. The producer owns the
//! material groups and identifies which of their parts collide.
use anyhow::{Context, Result, ensure};
use eo_assets::{
    glb::{AlphaMode, CookedMaterial, CookedModel, CookedPart, pack_normal},
    kit::{KitLibrary, hex_to_linear},
};
use eo_kit::pipeline::{self, RungMesh};
use glam::{DVec3, Vec3};
use std::sync::Arc;

pub(super) struct ModelCook {
    materials: KitLibrary,
}

impl ModelCook {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            materials: KitLibrary::load()?,
        })
    }

    pub(super) fn adapt(&self, g: &eo_kit::pcg::Geometry) -> Result<eo_assets::region::Generated> {
        let mut model = self.from_rung(&g.mesh, g.origin)?;
        // Split only UV seams. Reindex before gathering collision ranges so
        // the draw and the static mesh refer to exactly the same vertices.
        let positions = std::mem::take(&mut model.positions);
        let normals = std::mem::take(&mut model.normals);
        // Most kit vertices have one UV. Keep the first emitted corner in
        // source-index order and hash only additional charts at a real seam.
        // from_rung offsets every nonempty group into one index space.
        let mut first = vec![u32::MAX; positions.len()];
        model.positions.reserve_exact(positions.len());
        model.normals.reserve_exact(positions.len());
        model.uv0.reserve_exact(positions.len());
        let mut seams = std::collections::HashMap::new();
        // Flatten exactly as from_rung does. Empty groups have no CookedPart.
        let mut start = Vec::with_capacity(g.mesh.groups.len());
        let mut offset = 0usize;
        for (group, (_, _, sink)) in g.mesh.groups.iter().enumerate() {
            start.push(offset);
            seams.clear();
            let slice = &mut model.indices[offset..offset + sink.indices.len()];
            for (tri, corners) in slice.chunks_exact_mut(3).enumerate() {
                let uv = g
                    .uv0(group, tri)
                    .with_context(|| format!("invalid PCG UV0 group {group} triangle {tri}"))?;
                for (index, texel) in corners.iter_mut().zip(uv) {
                    let texel = texel.map(|v| v as f32);
                    ensure!(texel.iter().all(|v| v.is_finite()), "non-finite PCG UV0");
                    let i = *index as usize;
                    let base = first[i];
                    let next = model.positions.len() as u32;
                    *index = if base == u32::MAX {
                        first[i] = next;
                        next
                    } else if model.uv0[base as usize].map(f32::to_bits) == texel.map(f32::to_bits)
                    {
                        base
                    } else {
                        *seams.entry((i, texel.map(f32::to_bits))).or_insert(next)
                    };
                    if *index == next {
                        model.positions.push(positions[i]);
                        model.normals.push(normals[i]);
                        model.uv0.push(texel);
                    }
                }
            }
            offset += sink.indices.len();
        }
        ensure!(offset == model.indices.len(), "group flattening mismatch");
        let mut indices = Vec::with_capacity(model.indices.len());
        for part in g.parts.iter().filter(|p| p.collision) {
            let i = part.group;
            let n = g
                .mesh
                .groups
                .get(i)
                .context("unknown part group")?
                .2
                .indices
                .len();
            let r = &part.indices;
            ensure!(
                r.start < r.end && r.end <= n && r.start % 3 == 0 && r.end % 3 == 0,
                "invalid group-local triangle range"
            );
            indices.extend_from_slice(&model.indices[start[i] + r.start..start[i] + r.end]);
        }
        Ok(eo_assets::region::Generated {
            model,
            collision: Some(Arc::new(eo_assets::region::GeneratedCollision {
                producer_revision: g.revision,
                origin: g.origin,
                indices: indices.into_boxed_slice(),
                kit_paint: g
                    .mesh
                    .groups
                    .iter()
                    .filter(|(_, _, sink)| !sink.indices.is_empty())
                    .map(|(name, tint, _)| {
                        tint.or_else(|| pipeline::material_tint(name))
                            .unwrap_or(0xffffff)
                    })
                    .collect(),
            })),
        })
    }

    /// Subtract the source site in double precision before indexing any
    /// destination cell. The receiving grade and yaw are applied later.
    pub(super) fn from_rung(&self, mesh: &RungMesh, origin: [f64; 3]) -> Result<CookedModel> {
        let mut model = CookedModel {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
            ..Default::default()
        };
        let (vertices, indices) = mesh
            .groups
            .iter()
            .filter(|(_, _, s)| !s.indices.is_empty())
            .fold((0, 0), |(v, i), (_, _, s)| {
                (v + s.positions.len(), i + s.indices.len())
            });
        model.positions.reserve_exact(vertices);
        model.normals.reserve_exact(vertices);
        model.indices.reserve_exact(indices);
        for (name, tint, sink) in &mesh.groups {
            if sink.indices.is_empty() {
                continue;
            }
            ensure!(
                sink.positions.len() == sink.normals.len()
                    && sink.indices.len() % 3 == 0
                    && sink
                        .indices
                        .iter()
                        .all(|&i| (i as usize) < sink.positions.len()),
                "bad generated part"
            );
            let base = pipeline::base_material_name(name);
            let spec = self
                .materials
                .specs
                .get(base)
                .with_context(|| format!("unregistered kit material {base}"))?;
            let paint = tint
                .or_else(|| pipeline::material_tint(name))
                .and_then(|rgb| hex_to_linear(&format!("{rgb:06x}")));
            let color = paint
                .or_else(|| spec.base_tint.as_deref().and_then(hex_to_linear))
                .or(spec.atlas_mean_linear)
                .unwrap_or([1.; 3]);
            let alpha = spec
                .physical
                .as_ref()
                .filter(|p| p.transparent)
                .map_or(1., |p| p.opacity as f32);
            let material = model.materials.len() as u32;
            model.materials.push(CookedMaterial {
                name: name.clone(),
                base_color: [color[0] as f32, color[1] as f32, color[2] as f32, alpha],
                roughness: spec.rough as f32,
                metallic: spec.metal as f32,
                extensions: Default::default(),
                extension_maps: vec![],
                emissive: [0.; 3],
                emissive_strength: 1.,
                alpha_mode: if alpha < 1. {
                    AlphaMode::Blend
                } else {
                    AlphaMode::Opaque
                },
                alpha_cutoff: 0.5,
                double_sided: false,
            });
            let offset = model.positions.len() as u32;
            let first_index = model.indices.len() as u32;
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for (&pos, &normal) in sink.positions.iter().zip(&sink.normals) {
                let p = (DVec3::from_array(pos) - DVec3::from_array(origin)).as_vec3();
                let n = Vec3::from_array(normal);
                ensure!(
                    p.is_finite() && n.is_finite() && n.length_squared() > 0.,
                    "invalid generated vertex"
                );
                min = min.min(p);
                max = max.max(p);
                model.positions.push(p.to_array());
                model.normals.push(pack_normal(n.normalize()));
            }
            model
                .indices
                .extend(sink.indices.iter().map(|&i| i + offset));
            model.min = Vec3::from_array(model.min).min(min).to_array();
            model.max = Vec3::from_array(model.max).max(max).to_array();
            model.parts.push(CookedPart {
                material,
                first_index,
                index_count: sink.indices.len() as u32,
                min: min.to_array(),
                max: max.to_array(),
            });
            model.primitives += 1;
        }
        ensure!(!model.parts.is_empty(), "empty kit exterior");
        Ok(model)
    }
}

#[cfg(test)]
#[test]
fn pcg_shared_vertices_split_only_at_uv_seams() -> Result<()> {
    use eo_kit::{
        mesh::Sink,
        pcg::{Geometry, PartRange},
    };
    // Two perpendicular faces share a source edge. The repeated chart
    // must reuse its own corners even after the first seam split.
    let sink = Sink {
        positions: vec![[1., 2., 3.], [2., 2., 3.], [1., 3., 3.], [1., 2., 4.]],
        normals: vec![[0., 0.6, 0.8]; 4],
        indices: vec![0, 1, 2, 0, 3, 1, 0, 1, 2, 0, 3, 1],
    };
    let g = Geometry {
        source: "fixture".into(),
        key: 1,
        origin: [0.; 3],
        local_bounds: [[1., 2., 3.], [2., 3., 4.]],
        revision: [1; 32],
        mesh: RungMesh {
            groups: vec![
                ("brick-running-bond".into(), None, sink.clone()),
                ("empty".into(), None, Sink::default()),
                ("glass-shell".into(), None, sink),
            ],
            clamped_vertices: 0,
            glow: vec![],
            letters: vec![],
        },
        parts: vec![
            PartRange {
                id: "wall".into(),
                group: 0,
                indices: 3..9,
                collision: true,
            },
            PartRange {
                id: "glass".into(),
                group: 2,
                indices: 0..12,
                collision: false,
            },
        ],
    };
    let cooked = ModelCook::new()?.adapt(&g)?;
    let m = &cooked.model;
    assert_eq!(m.positions.len(), 12);
    assert_eq!(m.parts.len(), 2);
    assert_eq!(m.indices[..12], [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]);
    for (part, group) in [0, 2].into_iter().enumerate() {
        for tri in 0..4 {
            for (j, uv) in g.uv0(group, tri).unwrap().into_iter().enumerate() {
                let idx = m.indices[part * 12 + tri * 3 + j] as usize;
                assert_eq!(idx, part * 6 + (tri % 2) * 3 + j);
                assert_eq!(m.uv0[idx], uv.map(|x| x as f32));
            }
        }
    }
    assert_eq!(&*cooked.collision.unwrap().indices, &m.indices[3..9]);
    Ok(())
}
