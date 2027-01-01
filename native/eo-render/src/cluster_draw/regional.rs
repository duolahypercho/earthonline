//! Camera-only selection over a resident regional cut. Reuse the cluster
//! selector and original Kit buffers while the city's own stream is parked.
use super::{HEADER_WORDS, Projection, selection_source};
use crate::{
    DRAW_ARGS_BYTES, GpuContext,
    cluster_geometry::{CLUSTER_TRIANGLES, Cluster, MISSING},
    kit::is_glass_part,
    scene::{GpuObject, LOD_ALWAYS, ObjectKind},
};
use std::sync::atomic::{AtomicU8, Ordering};
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

/// Both the route table and the leaf table are capped independently.
pub(crate) const NATIVE_CAP: usize = 32_768;
const HEADER_BYTES: u64 = HEADER_WORDS as u64 * 4;
const CLIP_BYTES: u64 = 7 * 16;
const SCRATCH_BYTES: u64 = 16 * 4;

fn shader() -> String {
    let mut source = selection_source(false, false, false, false);
    source.push_str(crate::wgsl!("regional.wgsl"));
    source
}

// Require a complete, ordered replacement of the non-glass list. An
// incomplete or stale plan must leave the entire direct pass in charge.
fn complete(source: &[GpuObject], leaves: &[Cluster], routes: &[u32]) -> bool {
    if source.len() != routes.len() || source.len() > NATIVE_CAP
        || leaves.is_empty() || leaves.len() > NATIVE_CAP
    {
        return false;
    }
    let mut pending = leaves.iter();
    for (id, object) in source.iter().enumerate() {
        let terrain = source.len() == 1 && object.kind == ObjectKind::Terrain as u32
            && object.first_index == 0 && object.base_vertex == 0;
        if (!terrain && object.kind != ObjectKind::Kit as u32) || object.lod_role != LOD_ALWAYS
            || object.copy != 0
            || !(0..3).all(|a| object.min[a].is_finite() && object.max[a].is_finite()
                && object.min[a] <= object.max[a])
        {
            return false;
        }
        let glass = !terrain && is_glass_part(object);
        let expected = if glass { 0 } else { 2 };
        if routes[id] != expected {
            return false;
        }
        if glass {
            continue;
        }
        let mut first = object.first_index;
        let Some(end) = first.checked_add(object.index_count) else { return false };
        if first == end {
            return false;
        }
        while first < end {
            let Some(c) = pending.next() else { return false };
            if c.object_id != id as u32 || c.coarse_first != first
                || c.coarse_count == 0 || c.coarse_count > end - first
                || c.coarse_count > 3 * CLUSTER_TRIANGLES as u32 || c.coarse_count % 3 != 0
                || c.parent != 0 || c.children != 0 || c.page != MISSING || c.error_m != 0.
                || c.fine_first != 0 || c.fine_count != 0 || c.source_or_cone != 0
                || !(0..3).all(|a| object.min[a] <= c.min[a] && c.min[a] <= c.max[a]
                    && c.max[a] <= object.max[a] && c.min[a].is_finite() && c.max[a].is_finite())
            {
                return false;
            }
            first += c.coarse_count;
        }
    }
    pending.next().is_none()
}

fn supported(l: &wgpu::Limits, count: u32, object_bytes: u64) -> bool {
    let largest = object_bytes.max(u64::from(count) * size_of::<Cluster>() as u64)
        .max(HEADER_BYTES).max(CLIP_BYTES);
    l.max_bind_groups >= 1 && l.max_storage_buffers_per_shader_stage >= 7 && l.max_uniform_buffers_per_shader_stage >= 2
        && l.max_bindings_per_bind_group >= 9 && l.max_uniform_buffer_binding_size >= 112
        && l.max_compute_invocations_per_workgroup >= 64 && l.max_compute_workgroup_size_x >= 64
        && count.div_ceil(64) <= l.max_compute_workgroups_per_dimension
        && largest <= l.max_storage_buffer_binding_size.min(l.max_buffer_size)
}

// Frustum planes are normalized in camera::frustum_planes. Allow rounding
// in both world-space AABB tests and zstab_project's relative projection.
// A cut-wide coordinate bound keeps the shader and its leaf ABI unchanged.
fn conservative_planes(
    mut planes: [[f32; 4]; 6],
    eye: [f32; 3],
    extent: f32,
) -> Option<[[f32; 4]; 6]> {
    if !planes.iter().flatten().chain(&eye).all(|x| x.is_finite()) {
        return None;
    }
    let scale = eye.into_iter().fold(extent.max(1.), |s, v| s.max(v.abs()));
    // Reversed Z: r2 (4) is far. Reducing clip.z for coplanar Kit
    // surfaces can cross r3-r2 (5), so let rasterization clip near.
    planes[5] = [0., 0., 0., 1.];
    for p in &mut planes[..5] {
        p[3] += 32. * f32::EPSILON * scale.max(p[3].abs());
        if !p[3].is_finite() {
            return None;
        }
    }
    Some(planes)
}

const DIRECT: u8 = 0;
const READY: u8 = 1;
const ENCODED: u8 = 2;

// Each selected leaf is still addressable for culling and inspection.
// Merge only adjacent visible triangles of one source draw. Splitting a
// continuous span into many draws can change GPU interpolation at seams,
// including half-float surface shading, even at identical depth and IDs.
struct DrawRuns {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    draws: Buffer,
}

impl DrawRuns {
    fn new(d: &wgpu::Device, commands: &Buffer, previous: Option<&Self>) -> Self {
        let label = Some("regional cluster draw spans");
        let pipeline = previous.map(|r| r.pipeline.clone()).unwrap_or_else(|| {
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label, source: wgpu::ShaderSource::Wgsl(crate::wgsl!("regional_runs.wgsl").into()),
            });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label, layout: None, module: &module, entry_point: Some("regional_runs"),
                compilation_options: Default::default(), cache: None,
            })
        });
        let draws = d.create_buffer(&wgpu::BufferDescriptor {
            label, size: commands.size(), mapped_at_creation: false,
            usage: Usage::STORAGE | Usage::INDIRECT | Usage::COPY_SRC,
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label, layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: commands.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: draws.as_entire_binding() },
            ],
        });
        Self { pipeline, group, draws }
    }

    fn encode(&self, pass: &mut wgpu::ComputePass<'_>, count: u32) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }
}

pub(crate) struct Gpu {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    clip: Buffer,
    commands: Buffer,
    runs: DrawRuns,
    feedback: Buffer,
    scratch: Buffer,
    count: u32,
    bytes: u64,
    extent: f32,
    state: AtomicU8,
}

impl Gpu {
    pub(crate) fn new(
        ctx: &GpuContext,
        objects: &Buffer,
        source: &[GpuObject],
        leaves: &[Cluster],
        routes: &[u32],
        previous: Option<&Self>,
    ) -> Option<Self> {
        let d = &ctx.device;
        if !complete(source, leaves, routes)
            || objects.size() != std::mem::size_of_val(source) as u64
            || !objects.usage().contains(Usage::STORAGE)
            || !d.features().contains(wgpu::Features::INDIRECT_FIRST_INSTANCE)
            || !ctx.adapter.get_downlevel_capabilities().flags.contains(
                wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::INDIRECT_EXECUTION,
            )
            || !supported(&d.limits(), leaves.len() as u32, objects.size())
        {
            return None;
        }
        // complete() bounded N. Each 20N buffer and both compute layouts
        // already fit supported(). Also bound the combined command readback.
        if HEADER_BYTES + 2 * leaves.len() as u64 * DRAW_ARGS_BYTES
            > d.limits().max_buffer_size
        {
            return None;
        }

        // Resolve resource creation failures at attach, never during a frame.
        let oom = d.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal = d.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let candidate = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Self::create(d, objects, leaves, routes, previous)
        }));
        let errors = [
            pollster::block_on(validation.pop()),
            pollster::block_on(internal.pop()),
            pollster::block_on(oom.pop()),
        ];
        if let Some(error) = errors.into_iter().flatten().next() {
            eprintln!("regional cluster attachment failed, retaining direct draws: {error}");
            return None;
        }
        candidate.ok()
    }

    fn create(
        d: &wgpu::Device,
        objects: &Buffer,
        leaves: &[Cluster],
        routes: &[u32],
        previous: Option<&Self>,
    ) -> Self {
        let label = Some("regional cluster selection");
        let pipeline = previous.map(|g| g.pipeline.clone()).unwrap_or_else(|| {
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label, source: wgpu::ShaderSource::Wgsl(shader().into()),
            });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label, layout: None, module: &module, entry_point: Some("select_regional"),
                compilation_options: Default::default(), cache: None,
            })
        });
        let buffer = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
            label, size, usage, mapped_at_creation: false,
        });
        let init = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label, contents, usage,
        });
        let count = leaves.len() as u32;
        let clip = buffer(CLIP_BYTES, Usage::UNIFORM | Usage::COPY_DST);
        // No cone, sub-pixel, sampling or paging decisions on exact leaves.
        let projection = init(bytemuck::bytes_of(&Projection {
            forward: [0., 0., -1.], focal_px: 1., near_m: 1., tolerance_px: 1.,
            pool_first: 0, page_and_cull: 0, sample_info: [0, HEADER_WORDS as u32, count, 0],
        }), Usage::UNIFORM);
        let clusters = init(bytemuck::cast_slice(leaves), Usage::STORAGE);
        let routes = init(bytemuck::cast_slice(routes), Usage::STORAGE);
        let resident = init(bytemuck::bytes_of(&MISSING), Usage::STORAGE);
        // Selection is never a draw source. Only the span buffer has INDIRECT usage.
        let commands = buffer(u64::from(count) * DRAW_ARGS_BYTES, Usage::STORAGE | Usage::COPY_SRC);
        let feedback = buffer(HEADER_BYTES, Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST);
        // select_one records kind-specific counts. Never alias the city's counters.
        let scratch = buffer(SCRATCH_BYTES, Usage::STORAGE | Usage::COPY_DST);
        let bindings = [&clip, &projection, &clusters, objects, &routes, &resident,
            &commands, &feedback, &scratch];
        let entries = std::array::from_fn::<_, 9, _>(|i| wgpu::BindGroupEntry {
            binding: i as u32, resource: bindings[i].as_entire_binding(),
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label, layout: &pipeline.get_bind_group_layout(0), entries: &entries,
        });
        let runs = DrawRuns::new(d, &commands, previous.map(|g| &g.runs));
        let bytes = bindings.iter().map(|b| b.size()).sum::<u64>() - objects.size()
            + runs.draws.size();
        let extent = leaves.iter().flat_map(|c| c.min.into_iter().chain(c.max))
            .fold(1f32, |bound, value| bound.max(value.abs()));
        Self {
            pipeline, group, clip, commands, runs, feedback, scratch, count, bytes, extent,
            state: AtomicU8::new(DIRECT),
        }
    }

    pub(crate) fn bytes(&self) -> u64 { self.bytes }

    pub(crate) fn invalidate_camera(&self) {
        self.state.store(DIRECT, Ordering::Release);
    }

    pub(crate) fn update(&self, queue: &wgpu::Queue, planes: [[f32; 4]; 6], eye: [f32; 3]) {
        self.invalidate_camera();
        let Some(planes) = conservative_planes(planes, eye, self.extent) else { return };
        let mut clip = [[0.; 4]; 7];
        clip[..6].copy_from_slice(&planes);
        clip[6][..3].copy_from_slice(&eye);
        queue.write_buffer(&self.clip, 0, bytemuck::bytes_of(&clip));
        self.state.store(READY, Ordering::Release);
    }

    /// False leaves the caller's empty timing span and direct draw intact.
    pub(crate) fn encode(&self, enc: &mut wgpu::CommandEncoder, ts: crate::lighting::Ts<'_>) -> bool {
        self.encode_pair(enc, ts, None)
    }

    /// Share one timed compute pass for the building and terrain selectors.
    /// Both have independent bind groups, feedback and stale-camera guards.
    pub(crate) fn encode_pair(&self, enc: &mut wgpu::CommandEncoder, ts: crate::lighting::Ts<'_>, other: Option<&Self>) -> bool {
        // Consume one camera update. A repeated encode cannot resurrect
        // either a previous command buffer or its diagnostic readback.
        if self.state.swap(DIRECT, Ordering::AcqRel) != READY {
            return other.is_some_and(|gpu| gpu.encode(enc, ts));
        }
        let other = other.filter(|gpu| gpu.state.swap(DIRECT, Ordering::AcqRel) == READY);
        for gpu in std::iter::once(self).chain(other) {
            enc.clear_buffer(&gpu.feedback, 0, None);
            enc.clear_buffer(&gpu.scratch, 0, None);
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("regional cluster selection"),
            timestamp_writes: crate::lighting::compute_writes(ts, 0),
        });
        for gpu in std::iter::once(self).chain(other) {
            pass.set_pipeline(&gpu.pipeline);
            pass.set_bind_group(0, &gpu.group, &[]);
            pass.dispatch_workgroups(gpu.count.div_ceil(64), 1, 1);
            // Dispatch boundaries make every selection slot visible, including rejected slots.
            gpu.runs.encode(&mut pass, gpu.count);
        }
        drop(pass);
        for gpu in std::iter::once(self).chain(other) {
            gpu.state.store(ENCODED, Ordering::Release);
        }
        true
    }

    /// The caller retains the existing Kit vertex/index buffers and bindings.
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) -> bool {
        if self.state.load(Ordering::Acquire) != ENCODED {
            return false;
        }
        pass.multi_draw_indexed_indirect(&self.runs.draws, 0, self.count);
        true
    }

    pub(crate) fn evidence_bytes(&self, commands: bool) -> u64 {
        if commands {
            HEADER_BYTES + self.commands.size() + self.runs.draws.size()
        } else {
            HEADER_BYTES
        }
    }

    /// Same-encoder diagnostics only. Header words 15 and 18 count selected
    /// leaves and triangles before depth. Optional source-ordered Draw records
    /// include disabled slots. The caller owns all staging and mapping.
    /// With commands=true the copy appends the actual submitted
    /// N Draws after the N raw Draws. Hash each 20N-byte slice independently.
    pub(crate) fn copy_evidence(
        &self, enc: &mut wgpu::CommandEncoder, dst: &Buffer, offset: u64, commands: bool,
    ) -> bool {
        if self.state.load(Ordering::Acquire) != ENCODED || offset % 4 != 0
            || !dst.usage().contains(Usage::COPY_DST)
            || offset.checked_add(self.evidence_bytes(commands)).is_none_or(|end| end > dst.size())
        {
            return false;
        }
        enc.copy_buffer_to_buffer(&self.feedback, 0, dst, offset, HEADER_BYTES);
        if commands {
            enc.copy_buffer_to_buffer(&self.commands, 0, dst, offset + HEADER_BYTES, self.commands.size());
            enc.copy_buffer_to_buffer(
                &self.runs.draws, 0, dst, offset + HEADER_BYTES + self.commands.size(), self.runs.draws.size(),
            );
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> ([GpuObject; 3], Vec<Cluster>, [u32; 3]) {
        let object = |first, count, base| {
            GpuObject::new(ObjectKind::Kit, [-2., -1., -1.], [64., 1., 1.], first, count, base)
        };
        let mut glass = object(0, 3, 0);
        glass.far_index_count = crate::kit::GLASS_PART_MARK;
        let objects = [glass, object(3, 192, -2), object(195, 6, 7)];
        // Cross a workgroup boundary, with two distinct bases after a glass gap.
        let leaves = (0..65).map(|i| {
            let x = i as f32 - 2.;
            Cluster {
                min: [x, -1., -1.], max: [x + 0.5, 1., 1.],
                object_id: if i < 64 { 1 } else { 2 },
                coarse_first: 3 + 3 * i, coarse_count: if i < 64 { 3 } else { 6 },
                fine_first: 0, fine_count: 0, parent: 0, children: 0, source_or_cone: 0,
                page: MISSING, error_m: 0.,
            }
        }).collect();
        (objects, leaves, [0, 2, 2])
    }

    #[test]
    fn regional_selector_rejects_partial_draws_and_over_budget_cuts() {
        let (mut objects, mut leaves, routes) = fixture();
        assert!(complete(&objects, &leaves, &routes));
        objects[1].copy = 1;
        assert!(!complete(&objects, &leaves, &routes));
        objects[1].copy = 0;
        objects[2].min[0] = f32::NEG_INFINITY;
        assert!(!complete(&objects, &leaves, &routes));
        objects[2].min[0] = -2.;
        assert!(!complete(&objects, &leaves, &[2, 2, 2]));
        assert!(!complete(&objects, &leaves[..64], &routes));
        leaves.swap(12, 13);
        assert!(!complete(&objects, &leaves, &routes));
        leaves.swap(12, 13);
        leaves[13].page = 1;
        assert!(!complete(&objects, &leaves, &routes));
        leaves[13].page = MISSING;
        objects[2].first_index = u32::MAX - 2;
        assert!(!complete(&objects, &leaves, &routes));
        let mut limits = wgpu::Limits::default();
        assert!(supported(&limits, 65, 192));
        limits.max_compute_workgroups_per_dimension = 1;
        assert!(!supported(&limits, 65, 192));
        assert!(supported(&limits, 64, 192));
        limits.max_storage_buffer_binding_size = 64 * 64 - 1;
        assert!(!supported(&limits, 64, 192));
    }

    #[test]
    fn regional_selector_keeps_stabilized_near_and_jittered_edge_faces() {
        use crate::camera::{Camera, aabb_visible, frustum_planes};
        use glam::{Vec3, Vec4};

        let mut cam = Camera::new(Vec3::ZERO, 0., 0., 1.);
        cam.fov_y_deg = 90.;
        cam.near = 0.5;
        cam.far = 128.;
        let raw = frustum_planes(cam.view_proj());
        let guarded = conservative_planes(raw.map(|p| p.to_array()), cam.eye.to_array(), 1.)
            .unwrap().map(Vec4::from_array);
        // A depth adjustment smaller than a Kit rank shift puts this
        // fragment inside the near plane. Far geometry must still cull.
        let near = Vec3::new(0., 0., -0.49997);
        let clip = cam.view_proj_rel() * near.extend(1.);
        assert!(clip.z > clip.w && clip.z * 0.9999 < clip.w);
        assert!(!aabb_visible(&raw, near, near));
        assert!(aabb_visible(&guarded, near, near));
        let far = Vec3::new(0., 0., -256.);
        assert!(!aabb_visible(&guarded, far, far));

        cam.eye = Vec3::new(4096., 32., -2048.);
        for sign in [-1f32, 1.] {
            cam.jitter = [sign * 0.5 / 1920., -sign * 0.5 / 1080.];
            let planes = frustum_planes(cam.view_proj());
            let guarded = conservative_planes(planes.map(|p| p.to_array()), cam.eye.to_array(), 4096.)
                .unwrap().map(Vec4::from_array);
            let edge = cam.eye + Vec3::new(8. * (1. - cam.jitter[0]), 0., -8.);
            let fringe = edge + 0.004 * Vec3::X;
            assert!(!aabb_visible(&planes, fringe, fringe));
            assert!(aabb_visible(&guarded, fringe, fringe));
            let outside = edge + 0.25 * Vec3::X;
            assert!(!aabb_visible(&guarded, outside, outside));
        }
    }

    #[test]
    fn regional_selector_shader_validates() {
        use wgpu::naga;
        let src = shader();
        let m = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        ).validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    }

    #[test]
    fn regional_draw_span_shader_validates() {
        use wgpu::naga;
        let src = crate::wgsl!("regional_runs.wgsl");
        let m = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        ).validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    }

    #[test]
    fn regional_selector_gpu_replaces_every_command_across_camera_cuts() {
        let opts = crate::GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP regional selector GPU readback: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let (source, leaves, routes) = fixture();
        let d = &ctx.device;
        let objects = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&source), usage: Usage::STORAGE,
        });
        let gpu = Gpu::new(&ctx, &objects, &source, &leaves, &routes, None).unwrap();
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: gpu.evidence_bytes(true),
            usage: Usage::COPY_DST | Usage::MAP_READ, mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        assert!(!gpu.encode(&mut enc, None));
        // A jump can invalidate a prepared camera or its encoded commands.
        let all = [[0f32, 0., 0., 1.]; 6];
        gpu.update(&ctx.queue, all, [0.; 3]);
        gpu.invalidate_camera();
        assert!(!gpu.encode(&mut enc, None));
        gpu.update(&ctx.queue, all, [0.; 3]);
        assert!(gpu.encode(&mut enc, None));
        assert!(gpu.copy_evidence(&mut enc, &read, 0, true));
        gpu.invalidate_camera();
        assert!(!gpu.copy_evidence(&mut enc, &read, 0, true));
        assert!(!gpu.encode(&mut enc, None));
        ctx.queue.submit([enc.finish()]);
        enc = d.create_command_encoder(&Default::default());
        for (x, selected, triangles) in [(-3., 65, 66), (62., 1, 2), (100., 0, 0), (61., 2, 3)] {
            let mut planes = [[0f32, 0., 0., 1.]; 6];
            planes[0] = [1., 0., 0., -x];
            gpu.update(&ctx.queue, planes, [0.; 3]);
            assert!(!gpu.copy_evidence(&mut enc, &read, 0, false));
            assert!(gpu.encode(&mut enc, None));
            assert!(!gpu.copy_evidence(&mut enc, &read, 4, true));
            assert!(gpu.copy_evidence(&mut enc, &read, 0, true));
            assert!(!gpu.encode(&mut enc, None), "reused a consumed camera");
            assert!(!gpu.copy_evidence(&mut enc, &read, 0, true));
            ctx.queue.submit([enc.finish()]);
            let words: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            assert_eq!((words[15], words[18], words[27]), (selected, triangles, triangles));
            assert_eq!(words.len(), HEADER_WORDS + 10 * leaves.len());
            let (selection, runs) = words[HEADER_WORDS..].split_at(5 * leaves.len());
            for (slot, cmd) in selection.chunks_exact(5).enumerate() {
                let expected = if (slot as f32) - 1.5 < x {
                    [0; 5]
                } else if slot == 64 {
                    [6, 1, 195, 7, 2]
                } else {
                    [3, 1, 3 + 3 * slot as u32, (-2i32) as u32, 1]
                };
                assert_eq!(cmd, &expected, "cut {x} slot {slot}");
            }
            for (slot, run) in runs.chunks_exact(5).enumerate() {
                let expected = match slot {
                    0 if x == -3. => [192, 1, 3, (-2i32) as u32, 1],
                    63 if x == 61. => [3, 1, 192, (-2i32) as u32, 1],
                    64 if x != 100. => [6, 1, 195, 7, 2],
                    _ => [0; 5],
                };
                assert_eq!(run, &expected, "submitted cut {x} slot {slot}");
            }
            enc = d.create_command_encoder(&Default::default());
        }
        gpu.update(&ctx.queue, [[f32::NAN; 4]; 6], [0.; 3]);
        assert!(!gpu.encode(&mut enc, None));
        assert!(!gpu.copy_evidence(&mut enc, &read, 0, true));
    }
}
#[cfg(test)] mod raster;
