//! Import opaque source triangles through the same surface sampler, motion
//! packing and page ownership used by surveyed vegetation. Triangle material
//! IDs are source roles. Their resolved scene material may change per asset.
use super::{
    Entry, Hit, MISSING, Page, Primitive, lookup,
    pages::{Cluster, Selection},
};
use crate::rigid_vegetation::assembly::voxel::{
    self, Brick, ClusterBricks, Triangle,
    deformation::{Pose, SurfaceHit},
    sampling::{self, Sampling, SurfaceVoxel},
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeSet, HashMap},
    ops::Range,
};

// One voxel per block is the worst case for sparse or independently moving parts.
pub(crate) const CHUNK: usize = 128;

pub(crate) struct Chunk {
    pub packed: ClusterBricks,
    pub samples: Vec<SurfaceVoxel>,
    pub parents: Vec<u32>,
}

pub(crate) struct Span {
    pub chunk: usize,
    pub range: Range<usize>,
    pub role: u32,
    pub attributes: Range<usize>,
}

/// Callers may compute additional bounds or store source bindings during
/// packing. The callback receives the original surfaces and the indices of
/// this run's attributes in motion order, without another grouping pass.
pub(crate) fn pack(
    samples: &[SurfaceVoxel],
    verify: impl Fn(&SurfaceVoxel) -> Result<()>,
    mut emit: impl FnMut(Span, &[SurfaceVoxel], &[u16]) -> Result<()>,
) -> Result<Vec<Chunk>> {
    ensure!(
        !samples.is_empty() && samples.len() <= u16::MAX as usize * CHUNK,
        "invalid sample extent"
    );
    let mut chunks = Vec::with_capacity(samples.len().div_ceil(CHUNK));
    let mut occupied = BTreeSet::new();
    for (chunk, group) in samples.chunks(CHUNK).enumerate() {
        for s in group {
            verify(s)?;
            ensure!(occupied.insert(s.cell.position), "repeated assembly voxel");
        }
        let packed = voxel::motion_groups(&group.iter().map(|s| s.cell).collect::<Vec<_>>())?;
        ensure!(
            packed.sources.len() == group.len() && packed.materials.len() == packed.blocks.len(),
            "lost voxel records"
        );
        let parents = packed
            .sources
            .iter()
            .map(|&i| u32::try_from(chunk * CHUNK + usize::from(i)))
            .collect::<Result<Vec<_>, _>>()?;
        let mut start = 0;
        let mut attribute = 0;
        while start < packed.blocks.len() {
            let role = packed.materials[start];
            let count = packed.materials[start..]
                .iter()
                .take(CHUNK)
                .take_while(|&&id| id == role)
                .count();
            let range = start..start + count;
            let first = attribute;
            for &block in &packed.blocks[range.clone()] {
                let b = Brick::unpack(block)?;
                ensure!(usize::from(b.first) == attribute, "attribute gap");
                for _ in 0..b.occupied.count_ones() {
                    let id = *packed.sources.get(attribute).context("missing attribute")?;
                    let cell = group.get(usize::from(id)).context("missing sample")?.cell;
                    ensure!(
                        cell.material == role
                            && cell.bone == b.bone
                            && b.vertex(cell.position) == Some(attribute),
                        "motion identity mismatch"
                    );
                    attribute += 1;
                }
            }
            emit(
                Span {
                    chunk,
                    range,
                    role,
                    attributes: first..attribute,
                },
                group,
                &packed.sources[first..attribute],
            )?;
            start += count;
        }
        ensure!(attribute == group.len(), "incomplete motion packet");
        chunks.push(Chunk {
            packed,
            parents,
            samples: group.to_vec(),
        });
    }
    Ok(chunks)
}

/// One immutable source, independent of physical pages and animation state.
pub struct Assembly {
    first: u32,
    roles: HashMap<u32, Primitive>,
    chunks: Vec<Chunk>,
    spans: Vec<Span>,
    pitch: f32,
    joints: usize,
}

impl Assembly {
    pub fn cook(
        first: u32,
        producers: &[Primitive],
        triangles: &[Triangle],
        cfg: Sampling,
        joints: usize,
    ) -> Result<Self> {
        let source = producers.first().context("empty assembly")?;
        let mut roles = HashMap::with_capacity(producers.len());
        let mut scenes = BTreeSet::new();
        for p in producers {
            ensure!(
                p.key.source == source.key.source
                    && !p.key.source.trim().is_empty()
                    && p.key.object == source.key.object
                    && p.revision == source.revision
                    && p.key.part < 64
                    && p.scene_id != MISSING
                    && p.resolved_material != MISSING
                    && scenes.insert(p.scene_id)
                    && roles.insert(p.key.part, p.clone()).is_none(),
                "invalid assembly owner"
            );
        }
        let mut faces = BTreeSet::new();
        for t in triangles {
            let p = roles.get(&t.material).context("unregistered role")?;
            ensure!(
                t.source_triangle != MISSING
                    && faces.insert((t.material, t.source_triangle))
                    && t.joints
                        .iter()
                        .all(|&j| usize::from(j) < joints && (!p.rigid || j == 0)),
                "invalid assembly triangle"
            );
        }
        let samples = sampling::surfaces(triangles, cfg)?;
        let mut spans = Vec::new();
        let chunks = pack(
            &samples,
            |_| Ok(()),
            |span, _, _| {
                spans.push(span);
                Ok(())
            },
        )?;
        first
            .checked_add(u32::try_from(spans.len())?)
            .context("assembly cluster IDs exhausted")?;
        Ok(Self {
            first,
            roles,
            chunks,
            spans,
            pitch: cfg.pitch_m,
            joints,
        })
    }

    /// Combine multiple assets in one Layout::pack call, then use the same
    /// Resident slot budget as other brick producers.
    pub fn clusters(&self) -> impl Iterator<Item = Cluster<'_>> {
        self.spans.iter().enumerate().map(|(i, r)| Cluster {
            cluster_id: self.first + i as u32,
            primitive: &self.roles[&r.role],
            bricks: &self.chunks[r.chunk].packed.blocks[r.range.clone()],
        })
    }

    pub fn selection(&self, deformation_key: u64) -> impl Iterator<Item = Selection<'_>> {
        self.clusters().map(move |c| Selection {
            cluster_id: c.cluster_id,
            primitive: c.primitive,
            deformation_key,
        })
    }

    /// Reject recycled IDs, stale frames, changed motion and partially
    /// installed pages before reconstructing a continuous surface point.
    pub fn resolve(
        &self,
        hit: &Hit<'_>,
        visible: &[Entry],
        resident: &[Page<'_>],
        frame: u64,
        deformation_key: u64,
        pose: Pose<'_>,
    ) -> Option<SurfaceHit<'_>> {
        let entry = hit.entry;
        let r = self
            .spans
            .get(entry.cluster_id.checked_sub(self.first)? as usize)?;
        let producer = self.roles.get(&r.role)?;
        if entry.frame_serial != frame
            || entry.deformation_key != deformation_key
            || usize::from(entry.brick_count) != r.range.len()
        {
            return None;
        }
        if let Pose::Bones { current, previous } = pose
            && (current.len() != self.joints || previous.len() != self.joints)
        {
            return None;
        }
        let i = r.range.clone().nth(usize::from(hit.local_brick))?;
        let chunk = &self.chunks[r.chunk];
        let words = lookup(hit, producer, visible, &[], resident)?;
        if words != chunk.packed.blocks.get(i)? {
            return None;
        }
        let h = chunk
            .packed
            .reconstruct(i, &chunk.samples, self.pitch, hit.position_m, pose)
            .ok()??;
        (h.surface.cell.material == r.role && r.attributes.contains(&h.attribute)).then_some(h)
    }
}

#[cfg(test)]
mod tests;
