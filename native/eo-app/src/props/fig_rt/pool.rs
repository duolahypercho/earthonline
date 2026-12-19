//! Snapshot the same dynamic words that the committed hit shader reads.
//! This runs only in the isolated hardware test, never in play or a bench.
use super::{Context, FACES, GpuContext, Probe, Result, RtScene, Vec3, ensure, wgpu};
use eo_render::rt_scene::{DYN_GEO_WORDS, DYN_IDX_BASE_W, DYN_VERT_BASE_W};
use wgpu::util::DeviceExt;

impl Probe {
    pub(super) fn verify_pool(
        &self,
        ctx: &GpuContext,
        scene: &RtScene,
        s: &eo_render::rt_scene::PosedFigStats,
    ) -> Result<()> {
        const FIRST: usize = eo_render::rt_match::SKIN_TOTAL_WORDS.next_multiple_of(DYN_GEO_WORDS);
        const PARTS: usize = 2 + 540 * 4;
        let first_index = s.faces[0] as usize - FACES * 3;
        let words = s.faces[1] as usize - FIRST;
        let bytes = (words.next_multiple_of(4) * 4) as u64;
        ensure!(words > FACES * 4 && bytes <= 32 << 20);
        let d = &ctx.device;
        let limits = [FIRST as u32, words as u32, 0, 0];
        let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("posed index and vertex ranges"),
            contents: bytemuck::bytes_of(&limits),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let alloc = |usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("posed geometry snapshot"),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let output = alloc(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let staging = alloc(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.inspect.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("posed geometry readback"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.inspect);
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &group, &[]);
            pass.dispatch_workgroups((words as u32).div_ceil(256), 1, 1);
        }
        enc.copy_buffer_to_buffer(&output, 0, &staging, 0, bytes);
        ctx.queue.submit([enc.finish()]);
        let raw = eo_render::read_mapped(ctx, &staging)?;
        let data: &[u32] = bytemuck::cast_slice(&raw);
        let mut seen = vec![false; FACES];
        let mut faces = [0; 6];
        let mut unset = [0; 6];
        let mut worst = [0_f32; 6];
        let mut next = first_index;
        for p in 0..PARTS {
            let desc = &data[4 * p..4 * p + 4];
            let vstart = DYN_VERT_BASE_W + 5 * desc[0] as usize;
            let begin = DYN_IDX_BASE_W + desc[1] as usize;
            let end = if p + 1 < PARTS {
                DYN_IDX_BASE_W + data[4 * p + 5] as usize
            } else {
                s.faces[0] as usize
            };
            ensure!(
                begin == next
                    && begin < end
                    && end <= s.faces[0] as usize
                    && (end - begin) % 3 == 0,
                "bad descriptor {p} {desc:?}, expected {next}, end {end}"
            );
            next = end;
            for v in (begin..end).step_by(3) {
                let id = data[s.faces[0] as usize - FIRST + (v - first_index) / 3] as usize;
                let face = self.source.get(id).context("bad face permutation")?;
                ensure!(
                    !std::mem::replace(&mut seen[id], true),
                    "duplicate face {id}"
                );
                let r = face.role as usize;
                ensure!(
                    desc[2] == 4 + r as u32 && desc[3] == s.materials[r],
                    "bad material {desc:?}, face {id} role {r}"
                );
                faces[r] += 1;
                for (j, reference) in face.corners.iter().enumerate() {
                    let at = vstart + 5 * data[v - FIRST + j] as usize;
                    ensure!(at >= FIRST + 4 * PARTS && at + 5 <= first_index);
                    let a = &data[at - FIRST..at - FIRST + 5];
                    if a.iter().all(|&x| x == 0) {
                        unset[r] += 1;
                    }
                    let xyz = Vec3::new(
                        f32::from_bits(a[0]),
                        f32::from_bits(a[1]),
                        f32::from_bits(a[2]),
                    );
                    ensure!(xyz.is_finite(), "nonfinite position {id}, corner {j}");
                    worst[r] = worst[r].max(xyz.distance(*reference));
                }
            }
        }
        eprintln!(
            "fig RT device pool roles {faces:?}, unset corners {unset:?}, max local error {worst:?} m"
        );
        ensure!(
            seen.iter().all(|&v| v) && unset == [0; 6] && worst.iter().all(|&d| d < 0.00001),
            "invalid bind geometry"
        );
        Ok(())
    }
}
