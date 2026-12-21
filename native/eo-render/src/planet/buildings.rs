//! An OSM cut uses the active world's kit palette. Every group has one
//! material and one draw. The kit shader reads tint and palette from color,
//! so keep exact producer UV0 in parallel, indexed by the same vertices.
use super::*;
use crate::{
    authored::{F_GLASS, MaterialTable},
    cluster_geometry::submission::{self, Key, Primitive},
    kit::{GLASS_PART_MARK, KitSet},
    scene::{GpuObject, ObjectKind, Vertex as KitVertex},
};
use anyhow::{Context, Result, ensure};
use eo_assets::glb::{pack_normal, unpack_normal};

pub(super) mod spans;

#[derive(Default)]
pub struct Buildings {
    pub vertices: Vec<KitVertex>,
    pub uv0: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub objects: Vec<GpuObject>,
    pub primitives: Vec<Primitive>,
    /// Aligned with Scene::objects, whose placements carry the model digest.
    pub producer_revisions: Vec<[u8; 32]>,
    /// One local facade row per placement. Never index city appearance data.
    pub appearances: Vec<[f32; 4]>,
}

impl Buildings {
    pub(super) fn push(
        &mut self,
        exterior: &Exterior,
        frame: LocalFrame,
        kit: &KitSet,
        materials: &MaterialTable,
    ) -> Result<()> {
        let m = &exterior.model;
        let placement = &exterior.placement;
        let source = exterior
            .collision
            .as_ref()
            .context("missing generated groups")?;
        ensure!(
            m.uv0.len() == m.positions.len()
                && m.normals.len() == m.positions.len()
                && source.kit_paint.len() == m.parts.len(),
            "incomplete registered geometry"
        );
        self.producer_revisions.push(source.producer_revision);
        let revision = eo_data::tables::sha256(
            &[placement.resource.revision, source.producer_revision].concat(),
        );
        let pose = placement.in_frame(frame);
        let transform = DMat3::from_cols_array_2d(&pose.basis);
        let origin = DVec3::from_array(pose.translation);
        let group = self.appearances.len() as u32;
        // Only the packed wear, paint and seed are used. These extracts
        // contain no historic finish or building-age survey.
        let neutral = eo_kit::appearance::Appearance {
            year_built: 0.,
            year_source: "unknown",
            age_years: 0.,
            maintenance: 0.5,
            coastal: false,
            grime_seed: u32::from(revision[0] & 63),
            wear: 0.5,
            paint: 0.5,
        };
        self.appearances.push(eo_kit::appearance::pack_appearance(
            &neutral,
            origin.y,
            [origin.x, origin.z],
            eo_kit::appearance::APPEARANCE_FIRST_SILL.0,
            eo_kit::appearance::APPEARANCE_PITCH.0,
        ));
        // A site fit changes the triangles but never the building's paint seed.
        let revision = if exterior.geometry_revision() == placement.resource.revision {
            revision
        } else {
            eo_data::tables::sha256(&[revision, exterior.geometry_revision()].concat())
        };
        let base = i32::try_from(self.vertices.len())?;
        self.uv0.extend_from_slice(&m.uv0);
        self.vertices
            .extend(
                exterior
                    .positions()
                    .iter()
                    .zip(exterior.normals())
                    .map(|(&p, &n)| KitVertex {
                        pos: (origin + transform * Vec3::from_array(p).as_dvec3())
                            .as_vec3()
                            .to_array(),
                        normal: pack_normal(
                            (transform * unpack_normal(n).as_dvec3())
                                .as_vec3()
                                .normalize(),
                        ),
                        color: 0,
                    }),
            );
        let vertices = &mut self.vertices[base as usize..];
        for (part_id, part) in m.parts.iter().enumerate() {
            let material = m
                .materials
                .get(part.material as usize)
                .context("missing source material")?;
            let name = eo_kit::pipeline::base_material_name(&material.name);
            let slot = *kit
                .palette_index
                .get(name)
                .with_context(|| format!("missing kit material {name}"))?;
            let resolved = kit.palette_base + u32::from(slot);
            ensure!(
                materials
                    .names
                    .get(resolved as usize)
                    .is_some_and(|n| n == name),
                "stale kit palette for {name}"
            );
            let glass = materials.gpu[resolved as usize].flags & F_GLASS != 0;
            let color = crate::kit::pack_palette_color(source.kit_paint[part_id], slot);
            let first = part.first_index as usize;
            let indices = m
                .indices
                .get(first..first + part.index_count as usize)
                .context("incomplete kit group")?;
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for &index in indices {
                let v = vertices
                    .get_mut(index as usize)
                    .context("kit vertex outside building")?;
                v.color = color;
                min = min.min(Vec3::from(v.pos));
                max = max.max(Vec3::from(v.pos));
            }
            let mut object = GpuObject::new(
                ObjectKind::Kit,
                min.to_array(),
                max.to_array(),
                self.indices.len() as u32,
                part.index_count,
                base,
            );
            object.material = kit.palette_base;
            object.lod_group = group;
            // As in the city kit, opaque glazing keeps its ordinary glass
            // pass. This producer does not emit transparent Tier A interiors.
            if glass {
                object.far_index_count = GLASS_PART_MARK;
            } else {
                // Always-resident kit groups have no far index span. Signal
                // metre UV0 in the cut's own facade binding (draw.wgsl).
                object.far_first_index = u32::MAX;
            }
            self.primitives.push(Primitive {
                key: Key {
                    source: placement.object.source.clone(),
                    object: placement.object.key,
                    part: part_id as u32,
                },
                revision,
                scene_id: self.objects.len() as u32,
                original_material: part.material,
                resolved_material: resolved,
                rigid: true,
            });
            self.objects.push(object);
            self.indices.extend_from_slice(indices);
        }
        Ok(())
    }

    pub(super) fn validate(&self, materials: &MaterialTable) -> Result<()> {
        submission::validate(
            &self.vertices,
            &self.indices,
            &self.objects,
            materials,
            &self.primitives,
        )
        .map_err(anyhow::Error::msg)?;
        Ok(())
    }

    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.vertices[..])
            + std::mem::size_of_val(&self.uv0[..])
            + std::mem::size_of_val(&self.indices[..])
            + std::mem::size_of_val(&self.objects[..])
            + std::mem::size_of_val(&self.appearances[..])
    }
}
