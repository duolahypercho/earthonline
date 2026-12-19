//! A vegetation producer for the shared brick visibility and residency contract.
//! Source, samples and bounds stay in Y-up tree-local metres. Site scaling and
//! yaw belong to the caller. No renderer state or page ownership lives here.

use super::{
    assembly::voxel::{
        self, Brick, ClusterBricks,
        deformation::{Pose, SurfaceHit},
        sampling::SurfaceVoxel,
    },
    motion::{Bounds, Joint, subtree_bounds},
    skeleton::{Palette, Skeleton, Transform},
    source::{MANIFEST, Placement, TREE_ID, VerifiedFig},
};
use crate::cluster_geometry::{MISSING, brick, submission};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    array,
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

const SOURCE: &str = "DataSF:Street_Tree_List";
const CHUNK: usize = 128;
const SPATIAL_PAD_M: f32 = 0.001;

struct Chunk {
    packed: ClusterBricks,
    samples: Vec<SurfaceVoxel>,
    parents: Vec<u32>,
}

/// One contiguous material run inside a motion chunk. The block headers
/// retain their original attribute offsets, even if the run starts mid-chunk.
pub struct Run {
    chunk: usize,
    range: Range<usize>,
    role: u32,
    attributes: Range<usize>,
    owners: Vec<(u16, Bounds)>,
    swept: Bounds,
}

impl Run {
    pub fn chunk(&self) -> usize {
        self.chunk
    }
    pub fn range(&self) -> Range<usize> {
        self.range.clone()
    }
    pub fn role(&self) -> u32 {
        self.role
    }
    pub fn first_attribute(&self) -> usize {
        self.attributes.start
    }
    pub fn swept(&self) -> Bounds {
        self.swept
    }
}

/// Immutable data for the verified assembly. Chunk order is the sampler's
/// order and the attribute index is always relative to the original chunk.
pub struct FigBricks {
    chunks: Vec<Chunk>,
    runs: Vec<Run>,
    pitch_m: f32,
    revision: [u8; 32],
    rig: [u8; 32],
    joint_count: usize,
    swept: Bounds,
}

/// Consume only the placement selected from the settled survey join.
#[derive(Clone, Copy)]
pub struct PlacedFig<'a> {
    bricks: &'a FigBricks,
    placement: Placement,
}

#[derive(Clone, Copy)]
pub struct Pages<'a> {
    pub visible: &'a [brick::Entry],
    pub pinned: &'a [u32],
    pub resident: &'a [brick::Page<'a>],
}

/// Snapshot the serial and deformation key with the palette, before the
/// next weather step. Cluster IDs belong to the active cooked batch.
#[derive(Clone, Copy)]
pub struct Active<'a> {
    frame_serial: u64,
    deformation_key: u64,
    cluster_id: u32,
    palette: Option<&'a Palette>,
}

impl<'a> Active<'a> {
    /// Explicitly stationary producer at bind. Never substitute for a
    /// missing animated frame.
    pub fn rest(frame_serial: u64, deformation_key: u64, cluster_id: u32) -> Self {
        Self {
            frame_serial,
            deformation_key,
            cluster_id,
            palette: None,
        }
    }
    pub fn posed(
        frame_serial: u64,
        deformation_key: u64,
        cluster_id: u32,
        palette: &'a Palette,
    ) -> Self {
        Self {
            frame_serial,
            deformation_key,
            cluster_id,
            palette: Some(palette),
        }
    }
    fn pose(self, fig: &FigBricks) -> Option<Pose<'a>> {
        if self.cluster_id == MISSING {
            return None;
        }
        match self.palette {
            None => Some(Pose::Bind),
            Some(p)
                if p.rig_digest() == fig.rig
                    && p.current().len() == fig.joint_count
                    && p.previous().len() == fig.joint_count =>
            {
                Some(Pose::Bones {
                    current: p.current(),
                    previous: p.previous(),
                })
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameBounds {
    pub current: Bounds,
    pub previous: Bounds,
    pub frame_serial: u64,
    pub deformation_key: u64,
}

fn merge(lhs: &mut Bounds, rhs: Bounds) {
    for k in 0..3 {
        lhs.min[k] = lhs.min[k].min(rhs.min[k]);
        lhs.max[k] = lhs.max[k].max(rhs.max[k]);
    }
}

fn union(bounds: impl Iterator<Item = Bounds>) -> Option<Bounds> {
    bounds.reduce(|mut a, b| {
        merge(&mut a, b);
        a
    })
}

fn cell_box(pos: [i32; 3], pitch: f32) -> Bounds {
    let p = f64::from(pitch);
    Bounds {
        min: pos.map(|x| ((f64::from(x) * p) as f32).next_down()),
        max: pos.map(|x| (((f64::from(x) + 1.) * p) as f32).next_up()),
    }
}

fn contains(a: Bounds, b: Bounds) -> bool {
    (0..3).all(|i| a.min[i] <= b.min[i] && b.max[i] <= a.max[i])
}

/// One outward-rounded transformation of an occupied box. Include a
/// roundoff allowance for the individual f32 vertex multiplies on the GPU.
fn transform(b: Bounds, m: &Transform) -> Option<Bounds> {
    let box_axis = |i: usize| {
        let (lo, hi) = (f64::from(b.min[i]), f64::from(b.max[i]));
        ((lo + hi) * 0.5, (hi - lo) * 0.5)
    };
    let mut out = b;
    for (i, row) in m.iter().enumerate() {
        let mut center = f64::from(row[3]);
        let mut extent = 0.;
        let mut magnitude = center.abs();
        for (k, &entry) in row[..3].iter().enumerate() {
            let (c, e) = box_axis(k);
            let coefficient = f64::from(entry);
            center += coefficient * c;
            extent += coefficient.abs() * e;
            magnitude += coefficient.abs() * (c.abs() + e);
        }
        extent += 8. * f64::from(f32::EPSILON) * magnitude;
        out.min[i] = ((center - extent) as f32).next_down();
        out.max[i] = ((center + extent) as f32).next_up();
    }
    out.min
        .iter()
        .chain(&out.max)
        .all(|x| x.is_finite())
        .then_some(out)
}

fn run_bounds(rig: &mut [Joint], owners: &[(u16, Bounds)]) -> Result<Bounds> {
    for &(owner, bounds) in owners {
        rig[usize::from(owner)].geometry = Some(bounds);
    }
    let swept = subtree_bounds(rig, SPATIAL_PAD_M)?[0].context("empty run")?;
    for &(owner, _) in owners {
        rig[usize::from(owner)].geometry = None;
    }
    Ok(swept)
}

fn verify_sample(fig: &VerifiedFig, s: &SurfaceVoxel) -> Result<()> {
    let role = s.cell.material;
    let bone = s.cell.bone;
    ensure!(
        role < 6
            && usize::from(bone) < fig.joints.len()
            && s.hits > 0
            && s.hits <= s.valid_rays
            && s.coverage == f32::from(s.hits) / f32::from(s.valid_rays)
            && s.axis.iter().chain(&s.hit_normal).all(|x| x.is_finite())
            && s.axis_ratio.is_finite(),
        "invalid fig surface"
    );
    let wood = fig.wood.model();
    let offset = (s.source_triangle as usize)
        .checked_mul(3)
        .context("triangle offset")?;
    if role == 5 {
        let leaf = offset
            .checked_sub(wood.indices.len())
            .context("wood triangle labeled blade")?
            / 60;
        ensure!(
            fig.instances
                .get(leaf)
                .is_some_and(|i| i.joint == u32::from(bone) && i.source_blade as usize == leaf),
            "wrong leaf owner"
        );
    } else {
        let part = wood.parts.get(role as usize).context("missing wood role")?;
        let start = part.first_index as usize;
        let end = start
            .checked_add(part.index_count as usize)
            .context("wood overflow")?;
        ensure!(
            offset >= start && offset < end,
            "wood triangle outside role"
        );
        let indices = wood
            .indices
            .get(offset..offset + 3)
            .context("missing triangle")?;
        let w = s.weights();
        let i = (0..3).max_by(|&i, &j| w[i].total_cmp(&w[j])).unwrap();
        ensure!(
            fig.wood_joints.get(indices[i] as usize) == Some(&bone),
            "wrong wood owner"
        );
    }
    Ok(())
}

impl FigBricks {
    /// Fold the activated source sampler's output once during admission.
    /// Inputs are in original sampler order, before motion grouping.
    pub fn from_surfaces(
        fig: &VerifiedFig,
        samples: &[SurfaceVoxel],
        pitch_m: f32,
    ) -> Result<Self> {
        ensure!(
            pitch_m.is_normal()
                && pitch_m > 0.
                && !samples.is_empty()
                && samples.len() <= u16::MAX as usize * CHUNK,
            "invalid sample extent"
        );
        ensure!(
            fig.wood.model().parts.len() == 5
                && fig
                    .wood
                    .model()
                    .parts
                    .iter()
                    .enumerate()
                    .all(|(role, p)| p.material as usize == role)
                && fig.leaves.model().parts.len() == 1
                && fig.leaves.model().parts[0].material == 0,
            "fig roles changed"
        );
        let _ = Skeleton::new(fig.rig_digest, &fig.joints)?;
        let mut rig = fig.joints.clone();
        for j in &mut rig {
            j.geometry = None;
        }
        let mut chunks = Vec::with_capacity(samples.len().div_ceil(CHUNK));
        let mut runs = Vec::new();
        let mut occupied = BTreeSet::new();
        for (chunk, group) in samples.chunks(CHUNK).enumerate() {
            for s in group {
                verify_sample(fig, s)?;
                ensure!(occupied.insert(s.cell.position), "repeated fig voxel");
            }
            let packed = voxel::motion_groups(&group.iter().map(|s| s.cell).collect::<Vec<_>>())?;
            ensure!(
                packed.sources.len() == group.len()
                    && packed.materials.len() == packed.blocks.len(),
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
                let mut boxes: BTreeMap<u16, Bounds> = BTreeMap::new();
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
                        let bounds = cell_box(cell.position, pitch_m);
                        boxes
                            .entry(cell.bone)
                            .and_modify(|prior| merge(prior, bounds))
                            .or_insert(bounds);
                        attribute += 1;
                    }
                }
                let owners: Vec<_> = boxes.into_iter().collect();
                let swept = run_bounds(&mut rig, &owners)?;
                runs.push(Run {
                    chunk,
                    range,
                    role,
                    attributes: first..attribute,
                    owners,
                    swept,
                });
                start += count;
            }
            ensure!(attribute == group.len(), "incomplete motion packet");
            chunks.push(Chunk {
                packed,
                parents,
                samples: group.to_vec(),
            });
        }
        let swept = union(runs.iter().map(Run::swept)).context("missing occupied bounds")?;
        Ok(Self {
            chunks,
            runs,
            pitch_m,
            revision: Sha256::digest(MANIFEST.as_bytes()).into(),
            rig: fig.rig_digest,
            joint_count: fig.joints.len(),
            swept,
        })
    }
    pub fn revision(&self) -> [u8; 32] {
        self.revision
    }
    pub fn swept(&self) -> Bounds {
        self.swept
    }
    pub fn pitch_m(&self) -> f32 {
        self.pitch_m
    }
    pub fn runs(&self) -> &[Run] {
        &self.runs
    }
    pub fn blocks(&self, id: usize) -> Option<&[[u32; 5]]> {
        let r = self.runs.get(id)?;
        self.chunks.get(r.chunk)?.packed.blocks.get(r.range.clone())
    }
    /// Absolute indices into the original surface array, in packed rank order.
    pub fn parent_samples(&self, id: usize) -> Option<&[u32]> {
        let r = self.runs.get(id)?;
        self.chunks.get(r.chunk)?.parents.get(r.attributes.clone())
    }
    pub fn at(&self, p: &Placement) -> Option<PlacedFig<'_>> {
        let placement = Placement::selected(p.tree_id, p.row, p.origin_m, p.yaw, p.scale)?;
        Some(PlacedFig {
            bricks: self,
            placement,
        })
    }
}

impl<'a> PlacedFig<'a> {
    pub fn placement(&self) -> Placement {
        self.placement
    }
    pub fn bounds(&self, id: usize, active: Active<'_>) -> Option<FrameBounds> {
        let run = self.bricks.runs.get(id)?;
        let (current, previous) = match active.pose(self.bricks)? {
            Pose::Bind => {
                let b = union(run.owners.iter().map(|(_, b)| *b))?;
                (b, b)
            }
            Pose::Bones { current, previous } => {
                let cover = |poses: &[Transform]| {
                    let mut boxes = run
                        .owners
                        .iter()
                        .map(|&(j, b)| transform(b, poses.get(usize::from(j))?));
                    let mut result = boxes.next()??;
                    for b in boxes {
                        merge(&mut result, b?);
                    }
                    contains(run.swept, result).then_some(result)
                };
                (cover(current)?, cover(previous)?)
            }
            Pose::Part { .. } => return None,
        };
        Some(FrameBounds {
            current,
            previous,
            frame_serial: active.frame_serial,
            deformation_key: active.deformation_key,
        })
    }

    /// Point-based receipts are intended for unambiguous interior points.
    pub fn resolve(
        &self,
        run_id: usize,
        active: Active<'_>,
        hit: &brick::Hit<'_>,
        producer: &submission::Primitive,
        pages: Pages<'_>,
    ) -> Option<SurfaceHit<'a>> {
        self.checked(run_id, active, hit, producer, pages, None)
    }
    /// Preserve the checked traversal's occupied cell at sub-ULP boundaries.
    pub fn resolve_traced(
        &self,
        run_id: usize,
        active: Active<'_>,
        hit: &brick::Hit<'_>,
        producer: &submission::Primitive,
        pages: Pages<'_>,
        intersection: brick::Intersection,
    ) -> Option<SurfaceHit<'a>> {
        if !intersection.time.is_finite() || intersection.time < 0. || intersection.voxel >= 64 {
            return None;
        }
        self.checked(
            run_id,
            active,
            hit,
            producer,
            pages,
            Some(intersection.voxel),
        )
    }

    fn checked(
        &self,
        id: usize,
        active: Active<'_>,
        hit: &brick::Hit<'_>,
        producer: &submission::Primitive,
        pages: Pages<'_>,
        voxel: Option<u32>,
    ) -> Option<SurfaceHit<'a>> {
        let f = self.bricks;
        let run = f.runs.get(id)?;
        let chunk = f.chunks.get(run.chunk)?;
        if producer.key.source.as_ref() != SOURCE
            || producer.key.object != u64::from(TREE_ID)
            || producer.revision != f.revision
            || producer.key.part != run.role
            || producer.original_material != if run.role == 5 { 0 } else { run.role }
            || (producer.rigid && run.role != 0)
            || hit.entry.frame_serial != active.frame_serial
            || hit.entry.deformation_key != active.deformation_key
            || hit.entry.cluster_id != active.cluster_id
            || usize::from(hit.entry.brick_count) != run.range.len()
        {
            return None;
        }
        let pose = active.pose(f)?;
        let index = run.range.clone().nth(usize::from(hit.local_brick))?;
        let words = brick::lookup(hit, producer, pages.visible, pages.pinned, pages.resident)?;
        if words != chunk.packed.blocks.get(index)?
            || *chunk.packed.materials.get(index)? != run.role
        {
            return None;
        }
        let h = match voxel {
            Some(v) => chunk.packed.reconstruct_voxel(
                index,
                &chunk.samples,
                f.pitch_m,
                hit.position_m,
                pose,
                v,
            ),
            None => {
                chunk
                    .packed
                    .reconstruct(index, &chunk.samples, f.pitch_m, hit.position_m, pose)
            }
        }
        .ok()??;
        (h.surface.cell.material == run.role && run.attributes.contains(&h.attribute)).then_some(h)
    }
}

#[cfg(test)]
mod tests;
