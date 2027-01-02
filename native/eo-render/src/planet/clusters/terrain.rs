//! The existing terrain draw uses one index buffer per immutable regional
//! cut. Derive bounds from every stitched point, including the interior of
//! bends. Fixed exterior previews share the same vertex layout and camera
//! transform. Split at placement boundaries and leave any other suffix direct.
use super::{Gpu, Selection};
use crate::{
    GpuContext,
    cluster_draw::regional::NATIVE_CAP,
    cluster_geometry::{CLUSTER_TRIANGLES, Cluster, MISSING},
    planet::{Scene, Vertex},
    scene::{GpuObject, ObjectKind},
};
use wgpu::util::DeviceExt;

pub(in crate::planet) struct Strip {
    pub(in crate::planet) indices: std::ops::Range<u32>,
    pub(in crate::planet) control: u16,
    pub(in crate::planet) bend: bool,
}

struct Tag {
    slot: usize,
    control: u16,
    bend: bool,
}

pub(in crate::planet) struct Terrain {
    object: GpuObject,
    pub(super) previews: usize,
    strips: Vec<Tag>,
    path_status: &'static str,
    pub(in crate::planet) leaves: Vec<Cluster>,
}

impl Terrain {
    pub(super) fn plan(scene: &Scene) -> Option<Self> {
        let mut plan = if scene.surveyed_paths().is_empty() {
            Self::exact(&scene.vertices, &scene.indices, scene.terrain_indices)?
        } else if let Some(plan) = scene.surveyed_strips(NATIVE_CAP).and_then(|strips| {
            Self::partition(
                &scene.vertices,
                &scene.indices,
                scene.terrain_indices,
                &strips,
            )
        }) {
            plan
        } else {
            // Partial partitions are unusable. Leave the ordinary terrain
            // owner and the exact projected material in place on overflow.
            let mut ordinary = Self::exact(&scene.vertices, &scene.indices, scene.terrain_indices)?;
            ordinary.path_status = "unavailable support or leaf cap exceeded";
            ordinary
        };
        // The registered Kit buffer has its own object IDs and draw owner.
        // Only Scene::new's pretransformed previews live in this index stream.
        for (_, range) in scene.objects.iter().take(scene.fixed_previews) {
            if !plan.append(&scene.vertices, &scene.indices, range.clone()) {
                break;
            }
            plan.previews += 1;
        }
        Some(plan)
    }

    fn exact(vertices: &[Vertex], indices: &[u32], end: usize) -> Option<Self> {
        Self::partition(vertices, indices, end, &[])
    }

    fn partition(
        vertices: &[Vertex],
        indices: &[u32],
        end: usize,
        strips: &[Strip],
    ) -> Option<Self> {
        let count = end.div_ceil(3 * CLUSTER_TRIANGLES);
        if !(2..=NATIVE_CAP).contains(&count) {
            return None;
        }
        let mut plan = Self {
            object: GpuObject::new(
                ObjectKind::Terrain,
                [f32::INFINITY; 3],
                [f32::NEG_INFINITY; 3],
                0,
                0,
                0,
            ),
            leaves: Vec::with_capacity(count),
            previews: 0,
            strips: Vec::new(),
            path_status: "no eligible surveyed support",
        };
        let end = u32::try_from(end).ok()?;
        for strip in strips {
            if strip.indices.end > end || strip.indices.start < plan.count() {
                return None;
            }
            if strip.indices.start > plan.count()
                && !plan.append(vertices, indices, plan.count()..strip.indices.start)
            {
                return None;
            }
            let first = plan.leaves.len();
            if !plan.append(vertices, indices, strip.indices.clone()) {
                return None;
            }
            plan.strips
                .extend((first..plan.leaves.len()).map(|slot| Tag {
                    slot,
                    control: strip.control,
                    bend: strip.bend,
                }));
        }
        if end > plan.count() && !plan.append(vertices, indices, plan.count()..end) {
            return None;
        }
        if !plan.strips.is_empty() {
            plan.path_status = "surveyed terrain support";
        }
        Some(plan)
    }

    pub(super) fn path_bytes(&self) -> usize {
        self.strips.capacity() * size_of::<Tag>()
    }

    pub(super) fn path_status(&self, active: bool) -> serde_json::Value {
        serde_json::json!({
            "route":self.path_status, "encoded":active && !self.strips.is_empty(),
            "leaves":self.strips.len(), "bend_leaves":self.strips.iter().filter(|tag| tag.bend).count(),
            "scope":"On-grade surveyed path footprint on the stitched terrain mesh. No elevated spline or moving fracture geometry."
        })
    }

    pub(super) fn support_receipt(
        &self,
        scene: &Scene,
        selected: &[u8],
    ) -> anyhow::Result<serde_json::Value> {
        use anyhow::{Context, ensure};
        use serde_json::{Value, json};
        ensure!(
            selected.len() == self.leaves.len() * 20,
            "terrain command slot mismatch"
        );
        let mut tags = self.strips.iter().peekable();
        let (mut count, mut bends, mut triangles) = (0usize, 0usize, 0u32);
        let mut sample = Value::Null;
        let mut spline_sample = Value::Null;
        let mut curves = 0usize;
        for (slot, (leaf, cmd)) in self
            .leaves
            .iter()
            .zip(selected.chunks_exact(20))
            .enumerate()
        {
            let tag = tags.next_if(|tag| tag.slot == slot);
            if cmd.iter().all(|&b| b == 0) {
                continue;
            }
            let words: [u32; 5] = std::array::from_fn(|i| {
                u32::from_le_bytes(cmd[4 * i..4 * i + 4].try_into().unwrap())
            });
            ensure!(
                words == [leaf.coarse_count, 1, leaf.coarse_first, 0, 0],
                "terrain command differs from resident leaf"
            );
            let Some(tag) = tag else { continue };
            count += 1;
            triangles += leaf.coarse_count / 3;
            let curved = scene.curved_strip(tag.control).context("path control changed")?;
            curves += usize::from(curved);
            let first = sample.is_null() || (tag.bend && bends == 0);
            if first || (curved && spline_sample.is_null()) {
                let mut row = scene
                    .strip_source(tag.control, tag.bend)
                    .context("path control changed")?;
                row["slot"] = json!(slot);
                row["first_index"] = json!(leaf.coarse_first);
                row["index_count"] = json!(leaf.coarse_count);
                row["min"] = json!(leaf.min);
                row["max"] = json!(leaf.max);
                if curved && spline_sample.is_null() {
                    spline_sample = row.clone();
                }
                if first { sample = row; }
            }
            bends += usize::from(tag.bend);
        }
        ensure!(tags.next().is_none(), "path tag escaped resident terrain");
        Ok(json!({
            "selected_leaves":count,"selected_bend_leaves":bends,"selected_triangles":triangles,
            "selected_spline_leaves":curves, "spline_sample":spline_sample,
            "sample":sample, "scope":"Selected stitched triangles touching the metric ribbons. Does not imply a winning textured pixel."
        }))
    }

    /// Admission is atomic per placement. Never leave a partially covered
    /// piece in the indirect list while also submitting it directly.
    fn append(
        &mut self,
        vertices: &[Vertex],
        indices: &[u32],
        range: std::ops::Range<u32>,
    ) -> bool {
        if range.start != self.count() || range.is_empty() {
            return false;
        }
        let Some(source) = indices.get(range.start as usize..range.end as usize) else {
            return false;
        };
        let chunk = 3 * CLUSTER_TRIANGLES;
        let before = self.leaves.len();
        if !source.len().is_multiple_of(3) || source.len().div_ceil(chunk) > NATIVE_CAP - before {
            return false;
        }
        let mut lo = self.object.min;
        let mut hi = self.object.max;
        for (id, part) in source.chunks(chunk).enumerate() {
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for &index in part {
                let Some(v) = vertices.get(index as usize) else {
                    self.leaves.truncate(before);
                    return false;
                };
                for a in 0..3 {
                    if !v.pos[a].is_finite() {
                        self.leaves.truncate(before);
                        return false;
                    }
                    min[a] = min[a].min(v.pos[a]);
                    max[a] = max[a].max(v.pos[a]);
                }
            }
            for a in 0..3 {
                lo[a] = lo[a].min(min[a]);
                hi[a] = hi[a].max(max[a]);
            }
            self.leaves.push(Cluster {
                min,
                max,
                object_id: 0,
                coarse_first: range.start + (id * chunk) as u32,
                coarse_count: part.len() as u32,
                parent: 0,
                children: 0,
                page: MISSING,
                error_m: 0.,
                fine_first: 0,
                fine_count: 0,
                source_or_cone: 0,
            });
        }
        self.object.min = lo;
        self.object.max = hi;
        self.object.index_count = range.end;
        true
    }

    pub(in crate::planet) fn count(&self) -> u32 {
        self.object.index_count
    }

    pub(in crate::planet) fn attach(
        &self,
        ctx: &GpuContext,
        previous: Option<&Gpu>,
    ) -> Option<Selection> {
        let objects = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("regional terrain bounds"),
                contents: bytemuck::bytes_of(&self.object),
                usage: wgpu::BufferUsages::STORAGE,
            });
        Gpu::new(ctx, &objects, &[self.object], &self.leaves, &[2], previous).map(Selection::new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuOptions;

    fn fixture() -> (Vec<Vertex>, Vec<u32>, usize) {
        // Two stitched strips share x=0. Their interior x excursions exceed
        // the endpoint bounds. A moving piece follows both fixed patches.
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for k in 0..=128 {
            let u = (k as f32 - 64.) / 64.;
            let x = 8. * u + 4. * u * (u * std::f32::consts::PI).sin().abs();
            for y in [0., 1.] {
                vertices.push(Vertex {
                    pos: [x, y, k as f32],
                    normal: [0., 1., 0.],
                    albedo: [1.; 3],
                });
            }
            if k < 128 {
                let i = 2 * k;
                indices.extend([i, i + 1, i + 2, i + 1, i + 3, i + 2]);
            }
        }
        let end = indices.len();
        indices.extend([0, 2, 4]);
        (vertices, indices, end)
    }

    #[test]
    fn nanite_terrain_keeps_stitches_and_bends_outside_the_moving_suffix() {
        let (mut vertices, mut indices, end) = fixture();
        let plan = Terrain::exact(&vertices, &indices, end).unwrap();
        assert_eq!(plan.count(), end as u32);
        assert_eq!(plan.leaves.len(), 2);
        assert!(plan.leaves[0].min[0] < -8.);
        assert!(plan.leaves[1].max[0] > 8.);
        assert_eq!(plan.leaves[0].max[0], plan.leaves[1].min[0]);
        let mut exact = Vec::new();
        for leaf in &plan.leaves {
            let start = leaf.coarse_first as usize;
            exact.extend_from_slice(&indices[start..start + leaf.coarse_count as usize]);
        }
        // The piece is free to change its draw after the terrain plan was made.
        indices[end..].copy_from_slice(&[2, 3, 7]);
        exact.extend_from_slice(&indices[plan.count() as usize..]);
        assert_eq!(exact, indices);
        vertices[128].pos[2] = f32::NAN;
        assert!(Terrain::exact(&vertices, &indices, end).is_none());
        assert!(Terrain::exact(&vertices, &indices, indices.len() + 1).is_none());
    }

    #[test]
    fn nanite_terrain_preview_rebase_and_partial_piece_fallback() {
        let (mut vertices, mut indices, end) = fixture();
        let at = end as u32;
        let mut before = Terrain::exact(&vertices, &indices, end).unwrap();
        assert!(!before.append(&vertices, &indices, at + 1..at + 3));
        assert!(before.append(&vertices, &indices, at..at + 3));
        let old = before.leaves.last().unwrap().min;
        for vertex in &mut vertices {
            vertex.pos[0] += 128.;
        }
        let mut next = Terrain::exact(&vertices, &indices, end).unwrap();
        assert!(next.append(&vertices, &indices, at..at + 3));
        let piece = next.leaves.last().unwrap();
        assert_eq!(piece.coarse_first, at);
        assert_eq!(piece.min[0], old[0] + 128.);
        assert_eq!(before.leaves.last().unwrap().min, old);
        let (first, leaves, bounds) = (next.count(), next.leaves.len(), next.object.max);
        // An invalid final index must also undo the first valid leaf.
        indices.extend(std::iter::repeat_n(0, 3 * CLUSTER_TRIANGLES + 2));
        indices.push(u32::MAX);
        assert!(!next.append(&vertices, &indices, first..indices.len() as u32));
        assert_eq!(
            (next.count(), next.leaves.len(), next.object.max),
            (first, leaves, bounds)
        );
        assert_eq!(indices[first as usize..].len(), 3 * CLUSTER_TRIANGLES + 3);
    }

    #[test]
    fn nanite_terrain_gpu_changes_cuts_without_reusing_stale_commands() {
        let opts = GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP regional terrain GPU readback: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let (vertices, indices, end) = fixture();
        let plan = Terrain::exact(&vertices, &indices, end).unwrap();
        let primary = plan.attach(&ctx, None).unwrap();
        let second = plan.attach(&ctx, Some(&primary.gpu)).unwrap();
        let d = &ctx.device;
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: second.gpu.evidence_bytes(true),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for (x, expected) in [
            (-10., [768, 1, 0, 0, 0]),
            (0., [768, 1, 0, 0, 0]),
            (1., [384, 1, 384, 0, 0]),
            (20., [0; 5]),
            (-10., [768, 1, 0, 0, 0]),
        ] {
            let mut planes = [[0., 0., 0., 1.]; 6];
            primary.gpu.update(&ctx.queue, planes, [0.; 3]);
            planes[0] = [1., 0., 0., -x];
            second.gpu.update(&ctx.queue, planes, [0.; 3]);
            let mut enc = d.create_command_encoder(&Default::default());
            assert!(primary.gpu.encode_pair(&mut enc, None, Some(&second.gpu)));
            assert!(second.gpu.copy_evidence(&mut enc, &read, 0, true));
            assert!(!primary.gpu.encode_pair(&mut enc, None, Some(&second.gpu)));
            ctx.queue.submit([enc.finish()]);
            let words: Vec<u32> =
                bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            let runs = &words[words.len() - 10..];
            let submitted: Vec<_> = runs.chunks_exact(5).filter(|r| r[1] != 0).collect();
            if expected[1] != 0 {
                assert_eq!(submitted, [&expected[..]]);
            } else {
                assert!(submitted.is_empty());
            }
        }

        // A support crossing the old 128-triangle boundary must have its
        // own camera bounds. Read the second selector at a nonzero offset,
        // exactly as in a paired regional Kit plus terrain submission.
        let split = Terrain::partition(
            &vertices,
            &indices,
            end,
            &[Strip {
                indices: 378..390,
                control: 0,
                bend: true,
            }],
        )
        .unwrap();
        assert_eq!(split.strips[0].slot, 1);
        let draw = split.attach(&ctx, Some(&primary.gpu)).unwrap();
        let offset = primary.gpu.evidence_bytes(true);
        let size = draw.gpu.evidence_bytes(true);
        let pair = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: offset + size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for x in [-15., 3., -15.] {
            let mut planes = [[0., 0., 0., 1.]; 6];
            primary.gpu.update(&ctx.queue, planes, [0.; 3]);
            planes[0] = [1., 0., 0., -x];
            draw.gpu.update(&ctx.queue, planes, [0.; 3]);
            let mut enc = d.create_command_encoder(&Default::default());
            assert!(primary.gpu.encode_pair(&mut enc, None, Some(&draw.gpu)));
            assert!(primary.gpu.copy_evidence(&mut enc, &pair, 0, true));
            assert!(draw.gpu.copy_evidence(&mut enc, &pair, offset, true));
            ctx.queue.submit([enc.finish()]);
            let bytes = crate::read_mapped(&ctx, &pair).unwrap();
            let words: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
            let start = offset as usize / 4;
            assert_eq!((words[15], words[18]), (2, 256));
            assert_eq!(
                &words[start + 33..start + 38],
                if x < 0. { &[12, 1, 378, 0, 0] } else { &[0; 5] }
            );
            assert_eq!(words[start + 15], if x < 0. { 3 } else { 1 });
            assert_eq!(words[start + 18], if x < 0. { 256 } else { 126 });
        }

        // A detached preview crosses the camera edge independently of the
        // terrain. The next immutable replacement places it on the other side.
        let (mut vertices, mut indices, end) = fixture();
        let start = vertices.len() as u32;
        indices[end..].copy_from_slice(&[start, start + 1, start + 2]);
        for x in [30., -30., 30.] {
            vertices.truncate(start as usize);
            for (y, z) in [(0., 0.), (1., 0.), (0., 1.)] {
                vertices.push(Vertex {
                    pos: [x, y, z],
                    normal: [1., 0., 0.],
                    albedo: [1.; 3],
                });
            }
            let mut plan = Terrain::exact(&vertices, &indices, end).unwrap();
            assert!(plan.append(&vertices, &indices, end as u32..end as u32 + 3));
            let draw = plan.attach(&ctx, Some(&primary.gpu)).unwrap();
            let read = d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: draw.gpu.evidence_bytes(true),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut planes = [[0., 0., 0., 1.]; 6];
            planes[0] = [1., 0., 0., -20.];
            draw.gpu.update(&ctx.queue, planes, [0.; 3]);
            let mut enc = d.create_command_encoder(&Default::default());
            assert!(draw.gpu.encode_pair(&mut enc, None, None));
            assert!(draw.gpu.copy_evidence(&mut enc, &read, 0, true));
            ctx.queue.submit([enc.finish()]);
            let words: Vec<u32> =
                bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            let runs = &words[words.len() - 15..];
            assert_eq!(runs[..10], [0; 10]);
            assert_eq!(
                runs[10..],
                if x > 0. {
                    [3, 1, end as u32, 0, 0]
                } else {
                    [0; 5]
                }
            );
        }
    }
}
