//! The existing terrain draw uses one index buffer per immutable regional
//! cut. Derive bounds from every stitched point, including the interior of
//! bends. Any exterior preview after this prefix remains a direct draw.
use super::{Gpu, Selection};
use crate::{
    GpuContext,
    cluster_draw::regional::NATIVE_CAP,
    cluster_geometry::{CLUSTER_TRIANGLES, Cluster, MISSING},
    planet::{Scene, Vertex},
    scene::{GpuObject, ObjectKind},
};
use wgpu::util::DeviceExt;

pub(in crate::planet) struct Terrain {
    object: GpuObject,
    pub(super) leaves: Vec<Cluster>,
}

impl Terrain {
    pub(super) fn plan(scene: &Scene) -> Option<Self> {
        let end = scene
            .objects
            .first()
            .map_or(scene.indices.len(), |(_, range)| range.start as usize);
        Self::exact(&scene.vertices, &scene.indices, end)
    }

    fn exact(vertices: &[Vertex], indices: &[u32], end: usize) -> Option<Self> {
        let terrain = indices.get(..end)?;
        let chunk = 3 * CLUSTER_TRIANGLES;
        let count = end.div_ceil(chunk);
        if count < 2 || count > NATIVE_CAP || !end.is_multiple_of(3) {
            return None;
        }
        let mut leaves = Vec::with_capacity(count);
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for (id, part) in terrain.chunks(chunk).enumerate() {
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for &index in part {
                let p = vertices.get(index as usize)?.pos;
                for a in 0..3 {
                    if !p[a].is_finite() {
                        return None;
                    }
                    min[a] = min[a].min(p[a]);
                    max[a] = max[a].max(p[a]);
                }
            }
            for a in 0..3 {
                lo[a] = lo[a].min(min[a]);
                hi[a] = hi[a].max(max[a]);
            }
            leaves.push(Cluster {
                min,
                max,
                object_id: 0,
                coarse_first: (id * chunk) as u32,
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
        Some(Self {
            object: GpuObject::new(ObjectKind::Terrain, lo, hi, 0, end as u32, 0),
            leaves,
        })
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
    }
}
