//! Start-up: the renderer's pipelines built on worker threads (`--no-pipeline-threads`
//! builds them one at a time where they are made, as before).
//!
//! Metal compiles a pipeline in Apple's out-of-process shader compiler, and wgpu waits
//! for it on the thread that creates the pipeline. The renderer makes about 200 at
//! construction, one after another, so on a miss of the system's shader cache (a new
//! build, or another build's shaders pushed ours out) the start waited for every compile
//! in turn: `startup: gpu: renderer` 139 s, with eo-app idle. The compiler takes many
//! requests at once.
//!
//! Inside [`defer`] (eo-app wraps the renderer's construction in it, and the props' and
//! the rocks' builder threads theirs), a pipeline the calling thread creates returns at
//! once and one of [`THREADS`] workers builds it with the same code and descriptor
//! (vendor/wgpu-hal `metal::pipeline_threads`, see vendor/wgpu-hal/EARTH-ONLINE.md);
//! `defer` returns when every pipeline made in it is built. The pipelines, and so the
//! pictures, are the ones the calling thread would have built, and what `defer` returns
//! is ready as before; only the compiles overlap. A pipeline Metal fails to build panics
//! at the scope's end with Metal's message, where without the threads wgpu reported it
//! (and the devlog's handler let the run go on). Off Apple's platforms nothing changes.
//!
//! With the `shader` perf tag (`EO_PERF_TAGS=shader`), every pipeline built logs a
//! `[PERF:SHADER] build` line: its build time, how long it queued, and where it ran.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

/// Worker threads for the pipelines (`EO_PIPELINE_THREADS=<n>` overrides it). On a
/// 36-core Apple M-series Mac, 8 to 32 gave the same start within the noise (the
/// slowest single pipeline, about 25 s, sets it); more only made each compile slower.
pub const THREADS: usize = 12;

static ENABLED: AtomicBool = AtomicBool::new(true);

thread_local! {
    static DEFERRING: Cell<u32> = const { Cell::new(0) };
}

/// `--no-pipeline-threads` (false): every pipeline built where it is made, one at a time.
pub fn set_pipeline_threads(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether [`defer`] builds pipelines on worker threads.
pub fn pipeline_threads() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// The worker count: `EO_PIPELINE_THREADS`, else [`THREADS`] (0 turns the workers off).
pub fn thread_count() -> usize {
    std::env::var("EO_PIPELINE_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(THREADS)
}

/// Run `f` with the pipelines this thread creates inside it built on worker threads
/// (with [`pipeline_threads`] on, on Apple's platforms), returning when they are all
/// built; else just run it.
pub fn defer<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_vendor = "apple")]
    if pipeline_threads() && thread_count() > 0 {
        wgpu_hal::metal::set_pipeline_threads(thread_count());
        DEFERRING.with(|d| d.set(d.get() + 1));
        struct Exit;
        impl Drop for Exit {
            fn drop(&mut self) {
                DEFERRING.with(|d| d.set(d.get() - 1));
            }
        }
        let _exit = Exit;
        return wgpu_hal::metal::defer_pipelines(f);
    }
    f()
}

/// Whether pipelines this thread creates now are built on a worker.
pub fn deferring_here() -> bool {
    DEFERRING.with(|d| d.get() > 0)
}

/// Log every pipeline build under the `shader` perf tag (called when a device is made).
pub(crate) fn observe_builds() {
    #[cfg(target_vendor = "apple")]
    wgpu_hal::metal::set_pipeline_observer(|b| {
        crate::perf_log::log_pipeline_build(b.label, b.kind, b.build_ms, b.queued_ms, b.deferred, b.ok);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `defer` returns its closure's value and defers only inside itself (the switch's
    /// round trip is eo-app's `the_start_up_switches_parse_in_both_launchers`).
    #[test]
    fn the_scope() {
        assert!(pipeline_threads(), "on by default");
        assert!(!deferring_here());
        let inside = defer(|| defer(deferring_here));
        assert_eq!(inside, cfg!(target_vendor = "apple") && thread_count() > 0);
        assert!(!deferring_here());
        assert_eq!(defer(|| 7), 7);
    }

    const SHADER: &str = r#"
override uv_scale: f32 = 1.0;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VOut;
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = p * uv_scale;
    return o;
}
@fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
    return vec4<f32>(fract(v.uv.x * 7.3), fract(v.uv.y * 3.1), sin(v.pos.x * 0.37) * 0.5 + 0.5, 1.0);
}
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    out[id.x] = sin(f32(id.x) * 0.731) * exp2(f32(id.x % 7u));
}
"#;

    /// Draw a picture and fill a buffer with a render and a compute pipeline.
    fn draw(ctx: &crate::GpuContext, variants: bool) -> (Vec<u8>, Vec<u8>) {
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("pipeline-threads-test"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let render = |scale| d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipeline-threads-test-draw"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &[("uv_scale", scale)], ..Default::default() },
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(format.into())] }),
            multiview_mask: None,
            cache: None,
        });
        let main = render(1.0);
        let extra = variants.then(|| [render(0.0), render(1.0)]);
        let compute = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pipeline-threads-test-fill"),
            layout: None,
            module: &module,
            entry_point: Some("cs"),
            compilation_options: Default::default(),
            cache: None,
        });
        let size = 64u32;
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let pixels = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (size * size * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let values = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 256 * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let values_read = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 256 * 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &compute.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: values.as_entire_binding() }] });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                ..Default::default()
            });
            pass.set_pipeline(&main);
            pass.draw(0..3, 0..1);
            if let Some(extra) = &extra {
                for (i, pipeline) in extra.iter().enumerate() {
                    pass.set_scissor_rect(i as u32 * size / 3, 0, size / 3, size);
                    pass.set_pipeline(pipeline);
                    pass.draw(0..3, 0..1);
                }
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&compute);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(4, 1, 1);
        }
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &pixels, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size * 4), rows_per_image: Some(size) } },
            wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        );
        enc.copy_buffer_to_buffer(&values, 0, &values_read, 0, 256 * 4);
        ctx.queue.submit([enc.finish()]);
        (crate::read_mapped(ctx, &pixels).unwrap(), crate::read_mapped(ctx, &values_read).unwrap())
    }

    /// Pipelines built on the workers draw the same bytes as those built where they are
    /// made, and `defer` returns them built.
    #[test]
    fn pipelines_built_on_workers_draw_the_same_bytes() {
        crate::perf_log::init_from_env(); // (`EO_PERF_TAGS=shader`: each build's line, `on=worker` inside `defer`)
        let opts = crate::GpuOptions::default();
        let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
            return;
        };
        let here = draw(&ctx, false);
        let threaded = defer(|| {
            assert_eq!(deferring_here(), cfg!(target_vendor = "apple") && thread_count() > 0);
            draw(&ctx, false)
        });
        assert!(here.0.iter().any(|&b| b != 0) && here.1.iter().any(|&b| b != 0), "the test draws something");
        assert!(here == threaded, "the pictures and buffers differ");
    }

    #[test]
    fn shared_vertex_libraries_keep_pipeline_constants_distinct() {
        let opts = crate::GpuOptions::default();
        let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
            return;
        };
        let reference = draw(&ctx, true).0;
        let threaded = defer(|| draw(&ctx, true)).0;
        assert_eq!(threaded, reference);
        // The left third has zero UVs. The repeated and original variants
        // both draw the normal UV gradient on the remaining two thirds.
        for row in threaded.chunks_exact(64 * 4) {
            for (i, px) in row.chunks_exact(4).enumerate() {
                assert_eq!(px[3], 255);
                assert_eq!(px[0] == 0, i < 64 / 3);
            }
        }
    }
}
