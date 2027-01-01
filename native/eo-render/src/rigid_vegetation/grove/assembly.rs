//! Build an optional voxel source from the exact grove vertices already
//! destined for the prop arena. Object identity follows the source record.
//! Geometry is shared only while a live slot or pending transfer owns it.
use super::{INDICES, LowSource, Materials, Packed};
use crate::{
    cluster_geometry::{
        brick::{
            assembly::{Assembly, Geometry},
            registry::{Registry, Role},
        },
        submission::Primitive,
    },
    rigid_vegetation::assembly::voxel::{Triangle, sampling::Sampling},
};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    sync::{Mutex, Weak},
};

pub(crate) const PITCH_M: f32 = 0.125;
const SAMPLING: Sampling = Sampling {
    pitch_m: PITCH_M,
    rays: 16,
    backup_cells: 0.,
    entry_budget: 8 * INDICES,
};

pub(super) struct Library {
    roles: Vec<Option<[Primitive; 2]>>,
    cache: Mutex<HashMap<[u8; 32], Weak<Geometry>>>,
    pub next: u32,
}

pub(super) struct Source {
    pub assembly: Assembly,
    pub samples: usize,
    pub packet: Option<Result<super::voxels::Packet, &'static str>>,
}

impl Library {
    /// Assign identities once in source order before the first view. A missing
    /// atlas must never turn a tea sprig into an untextured understory blade.
    pub fn new(
        sources: &[LowSource],
        materials: Materials,
        first: u32,
        material_count: usize,
    ) -> Option<Self> {
        let material_count = u32::try_from(material_count).ok()?;
        let mut registry = Registry::new(first);
        let mut order = (0..sources.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&i| (sources[i].site, sources[i].ordinal));
        let mut roles = vec![None; sources.len()];
        let mut next = first;
        for i in order {
            let s = &sources[i];
            let Some(rows) = materials.rows(s) else {
                continue;
            };
            let entries = [0u32, 1].map(|part| Role {
                part,
                original_material: part,
                resolved_material: rows[part as usize],
                rigid: false,
            });
            // Worker supplies the actual content revision before a role is visible.
            let ids: [Primitive; 2] = registry
                .register(
                    &format!("grove/{}", s.site),
                    u64::try_from(s.ordinal).ok()?,
                    [0; 32],
                    &entries,
                    material_count,
                )?
                .try_into()
                .ok()?;
            // Stream rejects duplicate keys. Also fail closed when called on
            // an unvalidated source list, before it can alias two placements.
            if ids[0].scene_id != next {
                return None;
            }
            next = next.checked_add(2)?;
            roles[i] = Some(ids);
        }
        Some(Self {
            roles,
            cache: Mutex::default(),
            next,
        })
    }

    /// The existing single worker does the expensive sampling once per
    /// canonical source. Placement changes and upload addresses are not cooks.
    pub fn cook(&self, i: usize, source: &LowSource, packed: &Packed) -> Result<Source> {
        let mut roles = self
            .roles
            .get(i)
            .and_then(|r| r.clone())
            .context("unregistered grove roles")?;
        ensure!(
            roles[0].key.object == source.ordinal as u64
                && roles[0].key.source.as_ref() == format!("grove/{}", source.site),
            "grove identity changed"
        );
        let revision = revision(source, packed, &roles)?;
        for p in &mut roles {
            p.revision = revision;
        }
        let existing = {
            let mut cache = self
                .cache
                .lock()
                .ok()
                .context("grove geometry cache unavailable")?;
            cache.retain(|_, geometry| geometry.strong_count() > 0);
            cache.get(&revision).and_then(Weak::upgrade)
        };
        let assembly = if let Some(geometry) = existing {
            Assembly::instance(0, &roles, geometry)?
        } else {
            let faces = triangles(packed)?;
            let assembly = Assembly::cook(0, &roles, &faces, SAMPLING, packed.vertices.len())?;
            self.cache
                .lock()
                .ok()
                .context("grove geometry cache unavailable")?
                .insert(revision, std::sync::Arc::downgrade(assembly.geometry()));
            assembly
        };
        let mut present = [false; 2];
        let mut samples = 0;
        for binding in assembly.bindings() {
            let part = binding.cluster.primitive.key.part as usize;
            present[part] = true;
            let n = binding.samples().len();
            ensure!(
                n > 0
                    && binding.first_attribute + n
                        <= crate::cluster_geometry::brick::assembly::CHUNK,
                "invalid grove sample binding"
            );
            samples += n;
        }
        ensure!(
            present == [true, true],
            "incomplete grove wood and blade coverage"
        );
        Ok(Source {
            assembly,
            samples,
            packet: None,
        })
    }
}

// Hash the consumed values in source order. Material rows may be rebound,
// so use the wood/blade role for that lane. Include per-vertex wind weights,
// atlas coordinates and normals, even if the geometry itself is unchanged.
fn revision(source: &LowSource, mesh: &Packed, roles: &[Primitive; 2]) -> Result<[u8; 32]> {
    let mut h = Sha256::new();
    h.update(b"grove/wood-blade/1\0");
    h.update(source.tree.species.name.as_bytes());
    h.update([0]);
    h.update(source.tree.seed.to_le_bytes());
    h.update(PITCH_M.to_le_bytes());
    h.update((SAMPLING.rays as u32).to_le_bytes());
    h.update(mesh.wood_vertices.to_le_bytes());
    h.update(u32::try_from(mesh.vertices.len())?.to_le_bytes());
    h.update(u32::try_from(mesh.indices.len())?.to_le_bytes());
    ensure!(
        mesh.vertices.len() <= usize::from(u16::MAX) && mesh.indices.len().is_multiple_of(3),
        "oversized or incomplete grove geometry"
    );
    for (i, v) in mesh.vertices.iter().enumerate() {
        let role = usize::from(i >= mesh.wood_vertices as usize);
        ensure!(
            roles[role].resolved_material == v.material,
            "grove role/material mismatch"
        );
        for value in v.pos.into_iter().chain([f32::from_bits(v.pad)]) {
            ensure!(value.is_finite(), "nonfinite grove vertex");
            h.update(if value == 0. { 0f32 } else { value }.to_le_bytes());
        }
        h.update(v.normal.map(|x| x as u8));
        for coord in v.uv {
            h.update(coord.to_le_bytes());
        }
        h.update(v.color);
    }
    for &i in &mesh.indices {
        h.update(i.to_le_bytes());
    }
    Ok(h.finalize().into())
}

// Each cell references its dominant support vertex. This is the same
// source-local index the prop arena uses for the vertex's wind weight.
fn triangles(mesh: &Packed) -> Result<Vec<Triangle>> {
    let mut out = Vec::with_capacity(mesh.indices.len() / 3);
    for (i, face) in mesh.indices.chunks_exact(3).enumerate() {
        let vertices: [u32; 3] = face.try_into()?;
        let material = u32::from(vertices[0] >= mesh.wood_vertices);
        ensure!(
            vertices.iter().all(|&v| (v as usize) < mesh.vertices.len()
                && u32::from(v >= mesh.wood_vertices) == material),
            "invalid grove role or address"
        );
        let points = vertices.map(|v| &mesh.vertices[v as usize]);
        out.push(Triangle {
            positions: points.map(|v| v.pos),
            normals: points
                .map(|v| std::array::from_fn(|k| (f32::from(v.normal[k]) / 127.).max(-1.))),
            joints: vertices.map(|v| v as u16),
            material,
            vertices,
            source_triangle: u32::try_from(i)?,
            prototype: None,
            source_blade: None,
        });
    }
    Ok(out)
}
