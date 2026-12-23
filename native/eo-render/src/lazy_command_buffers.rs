//! `--lazy-command-buffers` (`pipeline_threads`, vendor/wgpu-hal/EARTH-ONLINE.md): the
//! GPU's results with and without it, the Metal buffers it leaves unmade, and what one
//! of them and one empty indirect draw cost the calling thread.

use crate::pipeline_threads::set_lazy_command_buffers;
use crate::{GpuContext, GpuOptions};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use wgpu_hal::metal::frame_timing::Capture;

const SHADER: &str = r#"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 1.3 - 0.9, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(fract(p.x * 0.137), fract(p.y * 0.071), 0.5, 1.0);
}
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    data[id.x] = data[id.x] * 3u + id.x + 1u;
}
"#;

const SIZE: u32 = 64;
const WORDS: u64 = 64;

struct Rig {
    ctx: GpuContext,
    draw: wgpu::RenderPipeline,
    fill: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    data: wgpu::Buffer,
    args: wgpu::Buffer,
    index: wgpu::Buffer,
    target: wgpu::Texture,
}

fn buffer(d: &wgpu::Device, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
}

impl Rig {
    fn new(indirect_validation: bool) -> Self {
        let options = GpuOptions { indirect_validation, ..Default::default() };
        let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options).expect("a GPU");
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("lazy-cb"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let draw = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lazy-cb-draw"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())] }),
            multiview_mask: None,
            cache: None,
        });
        let fill = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("lazy-cb-fill"), layout: None, module: &module, entry_point: Some("cs"), compilation_options: Default::default(), cache: None });
        let data = buffer(d, WORDS * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &fill.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: data.as_entire_binding() }] });
        let args = buffer(d, 4096 * 20, wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST);
        let index = buffer(d, 16, wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST);
        let target = d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        ctx.queue.write_buffer(&index, 0, bytemuck::cast_slice(&[0u32, 1, 2, 0]));
        Self { ctx, draw, fill, bind, data, args, index, target }
    }

    fn encoder(&self, label: &str) -> wgpu::CommandEncoder {
        self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
    }

    /// A render pass of `draws` indirect draws, their arguments at the start of `args`.
    fn render(&self, enc: &mut wgpu::CommandEncoder, draws: u32, ts: Option<&wgpu::QuerySet>) {
        let view = self.target.create_view(&Default::default());
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("lazy-cb-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None,
            timestamp_writes: ts.map(|query_set| wgpu::RenderPassTimestampWrites { query_set, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1) }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.draw);
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        if draws > 0 {
            pass.multi_draw_indexed_indirect(&self.args, 0, draws);
        }
    }

    fn compute(&self, enc: &mut wgpu::CommandEncoder) {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.fill);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Submit, wait for it, and require the queue to have reported it done.
    fn submit(&self, buffers: Vec<wgpu::CommandBuffer>) {
        self.ctx.queue.submit(buffers);
        let done = Arc::new(AtomicBool::new(false));
        let flag = done.clone();
        self.ctx.queue.on_submitted_work_done(move || flag.store(true, Ordering::Release));
        self.ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        assert!(done.load(Ordering::Acquire), "the submission never completed");
    }

    fn read(&self, src: &wgpu::Buffer) -> Vec<u8> {
        let out = buffer(&self.ctx.device, src.size(), wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut enc = self.encoder("lazy-cb-read");
        enc.copy_buffer_to_buffer(src, 0, &out, 0, src.size());
        self.submit(vec![enc.finish()]);
        out.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        self.ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        out.slice(..).get_mapped_range().expect("range").to_vec()
    }

    /// Everything a buffer can be left without: the picture, the compute words and
    /// whether the pass's two timestamps were written.
    fn work(&self) -> (Vec<u8>, Vec<u8>, [u64; 2]) {
        let d = &self.ctx.device;
        self.ctx.queue.write_buffer(&self.data, 0, &[0; WORDS as usize * 4]);
        self.ctx.queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&[3u32, 1, 0, 0, 0]));
        let ts = self.ctx.timestamps.then(|| d.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 }));
        let stamps = buffer(d, 16, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let pixels = buffer(d, (SIZE * SIZE * 4) as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);

        // An encoder dropped half way: none of it may reach the GPU.
        let mut dropped = self.encoder("lazy-cb-dropped");
        self.compute(&mut dropped);
        drop(dropped);

        let mut first = self.encoder("lazy-cb-first");
        self.compute(&mut first);
        self.render(&mut first, 1, ts.as_ref());
        self.compute(&mut first);
        if let Some(ts) = &ts {
            first.resolve_query_set(ts, 0..2, &stamps, 0);
        }
        first.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &pixels, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIZE * 4), rows_per_image: None } },
            wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        );
        let empty = self.encoder("lazy-cb-empty");
        let mut marked = self.encoder("lazy-cb-marked");
        marked.push_debug_group("nothing inside");
        marked.pop_debug_group();
        // Empty buffers before, between and after the ones with work.
        self.submit(vec![empty.finish(), first.finish(), marked.finish(), self.encoder("lazy-cb-last").finish()]);
        // Submits with nothing at all still have to signal.
        self.submit(vec![self.encoder("lazy-cb-alone").finish()]);
        self.submit(Vec::new());

        let t = self.read(&stamps);
        let t: &[u64] = bytemuck::cast_slice(&t);
        (self.read(&pixels), self.read(&self.data), [t[0], t[1]])
    }

    /// A timed pass of some milliseconds and, in the same encoder, a resolve that
    /// touches nothing the pass writes: only the HAL can order the two.
    fn resolved_alone(&self) -> [u64; 2] {
        let d = &self.ctx.device;
        self.ctx.queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&[3u32, 2048, 0, 0, 0]));
        let ts = d.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 });
        let stamps = buffer(d, 16, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let mut enc = self.encoder("lazy-cb-resolve-alone");
        self.render(&mut enc, 1, Some(&ts));
        enc.resolve_query_set(&ts, 0..2, &stamps, 0);
        self.submit(vec![enc.finish()]);
        let t = self.read(&stamps);
        let t: &[u64] = bytemuck::cast_slice(&t);
        [t[0], t[1]]
    }

    /// The Metal buffers one frame of `passes` compute passes commits.
    fn committed(&self, passes: u32) -> usize {
        let capture = Capture::begin();
        capture.begin_encoder();
        let mut enc = self.encoder("lazy-cb-count");
        for _ in 0..passes {
            self.compute(&mut enc);
        }
        let buffers = vec![enc.finish()];
        capture.begin_main_submit();
        self.ctx.queue.submit(buffers);
        capture.end_main_submit();
        let frame = capture.finish();
        self.ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let (_, times) = frame.times().expect("completed buffers with times");
        times.len()
    }
}

/// The calling thread's CPU time, ms: other programs' load is not in it.
fn cpu_ms() -> f64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the call writes one timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    t.tv_sec as f64 * 1e3 + t.tv_nsec as f64 * 1e-6
}

/// Median thread CPU ms of `finish` plus `submit` plus the poll that releases the buffers.
fn frame_cost(rig: &Rig, record: impl Fn(&mut wgpu::CommandEncoder)) -> f64 {
    let mut ms: Vec<f64> = (0..120)
        .map(|_| {
            let mut enc = rig.encoder("lazy-cb-cost");
            record(&mut enc);
            let start = cpu_ms();
            rig.ctx.queue.submit([enc.finish()]);
            let submitted = cpu_ms() - start;
            // The wait itself is the GPU's time; only the release of the buffers counts.
            let start = cpu_ms();
            rig.ctx.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            submitted + (cpu_ms() - start)
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    ms[ms.len() / 2]
}

const RAY: &str = r#"
enable wgpu_ray_query;
@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var<storage, read_write> hit: array<f32>;
@compute @workgroup_size(1) fn main() {
    var q: ray_query;
    rayQueryInitialize(&q, scene, RayDesc(0u, 0xffu, 0.001, 100.0, vec3f(0.0), vec3f(0.0, 0.0, -1.0)));
    while rayQueryProceed(&q) {}
    let h = rayQueryGetCommittedIntersection(&q);
    hit[0] = select(h.t, -1.0, h.kind == RAY_QUERY_INTERSECTION_NONE);
}
"#;

const ROUNDS: u32 = 24;

/// Each round builds one body and the scene again, a triangle at its own depth, and
/// traces it, all rounds in flight at once. A build is the first command of its
/// encoder, so with the switch on the structure encoder makes the buffer.
/// Returns each round's distance.
fn traced(ctx: &GpuContext) -> Vec<f32> {
    let d = &ctx.device;
    let size = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: 3,
        index_format: None,
        index_count: None,
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let body = d.create_blas(
        &wgpu::CreateBlasDescriptor { label: None, flags: wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD, update_mode: wgpu::AccelerationStructureUpdateMode::Build },
        wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
    );
    let mut scene = d.create_tlas(&wgpu::CreateTlasDescriptor { label: None, max_instances: 1, flags: wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD, update_mode: wgpu::AccelerationStructureUpdateMode::Build });
    scene[0] = Some(wgpu::TlasInstance::new(&body, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 0, 0xff));
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("lazy-cb-ray"), source: wgpu::ShaderSource::Wgsl(RAY.into()) });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: None, compilation_options: Default::default(), cache: None });
    let hit = buffer(d, 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let all = buffer(d, u64::from(ROUNDS) * 4, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: scene.as_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: hit.as_entire_binding() },
    ] });
    for round in 0..ROUNDS {
        let z = -1.0 - 0.125 * round as f32;
        let corners = buffer(d, 36, wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST);
        ctx.queue.write_buffer(&corners, 0, bytemuck::cast_slice(&[-1.0, -1.0, z, 1.0, -1.0, z, 0.0, 1.0, z]));
        let entry = wgpu::BlasBuildEntry {
            blas: &body,
            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                size: &size, vertex_buffer: &corners, first_vertex: 0, vertex_stride: 12, index_buffer: None, first_index: None, transform_buffer: None, transform_buffer_offset: None,
            }]),
        };
        let mut build = d.create_command_encoder(&Default::default());
        build.build_acceleration_structures(std::iter::once(&entry), std::iter::once(&scene));
        let mut trace = d.create_command_encoder(&Default::default());
        {
            let mut pass = trace.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        trace.copy_buffer_to_buffer(&hit, 0, &all, u64::from(round) * 4, 4);
        ctx.queue.submit([build.finish(), trace.finish()]);
    }
    all.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    d.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    bytemuck::pod_collect_to_vec(&all.slice(..).get_mapped_range().expect("range"))
}

/// The ordering of rays and structure builds (vendor `structure_order.rs`) with each
/// buffer made late.
fn rays() {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let expected: Vec<f32> = (0..ROUNDS).map(|r| 1.0 + 0.125 * r as f32).collect();
    for lazy in [false, true] {
        set_lazy_command_buffers(lazy);
        let got = traced(&ctx);
        set_lazy_command_buffers(false);
        assert!(got.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-4), "lazy {lazy}: {got:?}");
        println!("lazy {lazy}: {ROUNDS} rounds of build then trace, each hit its own round's triangle");
    }
}

/// One test: the switch is process-wide.
#[test]
#[ignore = "requires a GPU adapter"]
fn the_same_results_from_fewer_buffers() {
    rays();
    let rig = Rig::new(true);
    set_lazy_command_buffers(false);
    let old = rig.work();
    let old_count = rig.committed(20);
    set_lazy_command_buffers(true);
    let new = rig.work();
    let new_count = rig.committed(20);
    set_lazy_command_buffers(false);
    assert!(old.0.iter().any(|&b| b != 0 && b != 255), "the draw drew");
    assert!(old.1.iter().any(|&b| b != 0), "the dispatches ran");
    assert!(old.0 == new.0, "pictures differ");
    assert!(old.1 == new.1, "compute results differ");
    let written = |t: [u64; 2]| t[0] > 0 && t[1] >= t[0];
    let mut stamped = [0; 2];
    for turn in 0..8 {
        for (side, count) in stamped.iter_mut().enumerate() {
            set_lazy_command_buffers(side == 1);
            let t = rig.work().2;
            println!("turn {turn} lazy {}: timestamps {t:?}", side == 1);
            *count += u32::from(written(t));
        }
    }
    set_lazy_command_buffers(true);
    if rig.ctx.timestamps {
        for turn in 0..8 {
            let t = rig.resolved_alone();
            println!("turn {turn}: resolved with nothing between: {t:?}");
            assert!(written(t), "turn {turn}: the resolve ran before the pass ended: {t:?}");
        }
    }
    set_lazy_command_buffers(false);
    assert!(written(old.2) == rig.ctx.timestamps && written(new.2) == rig.ctx.timestamps, "first run: {:?} off, {:?} on", old.2, new.2);
    assert_eq!(stamped, [8 * u32::from(rig.ctx.timestamps); 2], "turns with timestamps written, off and on");
    println!("Metal buffers for 20 compute passes: {old_count} off, {new_count} on");
    assert!(new_count + 20 <= old_count, "{old_count} -> {new_count}");

    // Costs. Alternate the two sides so a change in the machine's load meets both.
    const PASSES: u32 = 200;
    let many = |enc: &mut wgpu::CommandEncoder| (0..PASSES).for_each(|_| rig.compute(enc));
    let mut sides = [f64::MAX; 2];
    for _ in 0..3 {
        for (side, best) in sides.iter_mut().enumerate() {
            set_lazy_command_buffers(side == 1);
            *best = best.min(frame_cost(&rig, many));
        }
    }
    set_lazy_command_buffers(false);
    println!(
        "{PASSES} compute passes, finish+submit+release thread CPU: {:.3} ms off, {:.3} ms on = {:.2} us per empty buffer",
        sides[0], sides[1], (sides[0] - sides[1]) * 1e3 / f64::from(PASSES)
    );

    for validation in [true, false] {
        let rig = Rig::new(validation);
        const DRAWS: u32 = 4096;
        rig.ctx.queue.write_buffer(&rig.args, 0, &vec![0; DRAWS as usize * 20]);
        let mut sides = [f64::MAX; 2];
        for _ in 0..3 {
            for (draws, best) in [1, DRAWS].into_iter().zip(sides.iter_mut()) {
                *best = best.min(frame_cost(&rig, |enc| rig.render(enc, draws, None)));
            }
        }
        println!(
            "indirect validation {validation}: a pass of 1 empty draw {:.3} ms, of {DRAWS} {:.3} ms = {:.3} us per empty indirect draw",
            sides[0], sides[1], (sides[1] - sides[0]) * 1e3 / f64::from(DRAWS - 1)
        );
    }
}

#[test]
fn a_pass_joins_only_where_nothing_can_come_before_it() {
    use wgpu_hal::metal::{Before, Place, Refusal, Work, may_join};
    let clean = Before::default();
    let joins = |level, before| [Work::Run, Work::Compute, Work::Render, Work::Own].map(|w| may_join(level, w, Place::InOrder, before) == Some(Ok(())));
    assert_eq!(joins(0, clean), [false; 4]);
    assert_eq!(joins(1, clean), [true, false, false, false]);
    assert_eq!(joins(2, clean), [true, true, false, false]);
    assert_eq!(joins(3, clean), [true, true, true, false]);
    assert_eq!(joins(3, Before { discarded: true, ..clean }), [true, false, false, false]);
    assert_eq!(joins(3, Before { indirect_checked: true, ..clean }), [true, true, false, false]);
    assert_eq!(joins(3, Before { indirect_commands: true, ..clean }), [true, true, false, false]);
    assert_eq!(may_join(3, Work::Compute, Place::InOrder, Before { discarded: true, ..clean }), Some(Err(Refusal::Discarded)));
    assert_eq!(Place::of(Some("(wgpu internal) Pre Pass")), Place::PrePass);
    assert_eq!(Place::of(Some("(wgpu internal) Deferred query set resolve")), Place::Internal);
    assert_eq!(Place::of(Some("frame")), Place::InOrder);
    assert_eq!(Place::of(None), Place::InOrder);
    for place in [Place::PrePass, Place::Internal] {
        assert_eq!(may_join(3, Work::Run, place, clean), None);
    }
}

const AFTER_DISCARD: &str = r#"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
@group(0) @binding(0) var left: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> seen: array<u32>;
@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    seen[id.x] = seen[id.x] * 7u + u32(textureLoad(left, vec2<u32>(id.x, 0u), 0).r * 255.0) + 1u;
}
"#;

/// A frame with a discarding pass in its middle whose target is read afterwards: wgpu-core
/// clears it in the reading pass' Pre Pass, which a joined pass would run too early.
fn discard_in_the_middle(rig: &Rig) -> Vec<u8> {
    let d = &rig.ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("merge-discard"), source: wgpu::ShaderSource::Wgsl(AFTER_DISCARD.into()) });
    let left = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: WORDS as u32, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = left.create_view(&Default::default());
    let draw = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())] }),
        multiview_mask: None,
        cache: None,
    });
    let read = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("cs"), compilation_options: Default::default(), cache: None });
    let seen = buffer(d, WORDS * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &read.get_bind_group_layout(0), entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
        wgpu::BindGroupEntry { binding: 1, resource: seen.as_entire_binding() },
    ] });
    let mut enc = rig.encoder("merge-middle");
    rig.compute(&mut enc);
    rig.render(&mut enc, 1, None);
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("merge-discards"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Discard } })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&draw);
        pass.draw(0..3, 0..1);
    }
    rig.compute(&mut enc);
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&read);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    rig.compute(&mut enc);
    rig.submit(vec![enc.finish()]);
    rig.read(&seen)
}

/// Picture, compute words and timestamps at every level. The switch is process-wide: alone.
#[test]
#[ignore = "requires a GPU adapter"]
fn the_same_results_from_merged_buffers() {
    use crate::pipeline_threads::set_merge_command_buffers;
    use wgpu_hal::metal::{command_buffer_joins, set_merge_command_buffers as level};
    let rig = Rig::new(false);
    set_merge_command_buffers(false);
    let old = rig.work();
    let old_middle = discard_in_the_middle(&rig);
    let old_count = rig.committed(20);
    // A discarded target reads as zero: each word is 0 * 7 + 0 + 1.
    assert!(bytemuck::pod_collect_to_vec::<u8, u32>(&old_middle).iter().all(|&w| w == 1), "{old_middle:?}");
    for n in 1..=3 {
        level(n);
        for turn in 0..4 {
            let before = command_buffer_joins().0;
            let new = rig.work();
            assert!(old.0 == new.0, "level {n}: pictures differ");
            assert!(old.1 == new.1, "level {n}: compute results differ");
            assert!(!rig.ctx.timestamps || (new.2[0] > 0 && new.2[1] >= new.2[0]), "level {n} turn {turn}: {:?}", new.2);
            assert!(discard_in_the_middle(&rig) == old_middle, "level {n}: the discarded target was read before its clear");
            assert!(command_buffer_joins().0 > before, "level {n}: nothing joined");
        }
        let count = rig.committed(20);
        println!("level {n}: 20 compute passes in {count} Metal buffers, {old_count} without; {:?}", command_buffer_joins());
        assert!(if n >= 2 { count <= 2 } else { count < old_count });
    }
    set_merge_command_buffers(false);
}

#[test]
fn a_resolve_waits_only_for_the_buffers_that_sampled_its_queries() {
    use wgpu_hal::metal::{Outstanding, add_sample};
    let span = |set, queries: &[u32]| {
        let mut ranges = Vec::new();
        queries.iter().for_each(|&q| add_sample(&mut ranges, set, q));
        ranges
    };
    let mut running = Outstanding::default();
    assert_eq!(running.wait_for(1, 0, 8), None);
    // two frames of a ring of two slots, and another set
    let first = running.commit(span(1, &[0, 3]));
    let second = running.commit(span(1, &[4, 7]));
    let other = running.commit(span(2, &[0, 1]));
    assert_eq!(running.wait_for(1, 0, 4), Some(first), "the older slot must not wait for the newer");
    assert_eq!(running.wait_for(1, 4, 8), Some(second));
    assert_eq!(running.wait_for(1, 0, 8), Some(second), "a resolve of both waits for the last");
    assert_eq!(running.wait_for(1, 3, 4), Some(first), "the last query of a span is inside it");
    assert_eq!(running.wait_for(1, 8, 16), None);
    assert_eq!(running.wait_for(2, 0, 2), Some(other));
    assert_eq!(running.wait_for(3, 0, 8), None);
    // The live timer: it resolves a slot after its frame completed.
    running.complete(first);
    assert_eq!(running.wait_for(1, 0, 4), None);
    assert_eq!(running.wait_for(1, 4, 8), Some(second));
    running.complete(other);
    assert_eq!(running.wait_for(1, 0, 8), None, "a later buffer's completion covers the earlier ones");
}
