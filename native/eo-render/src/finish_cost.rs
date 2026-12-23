//! What one unit of wgpu-core work costs the calling thread in `finish` and `submit`.
//! wgpu's noop backend runs the same validation, usage scopes, trackers and memory-init
//! checks and does nothing below them, so no GPU is used and the HAL's share (the Metal
//! calls) is not in these numbers.
//!
//! `cargo test --release -p eo-render --lib finish_cost -- --ignored --nocapture`

/// The calling thread's CPU time, ms: other programs' load is not in it.
fn cpu_ms() -> f64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the call writes one timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    t.tv_sec as f64 * 1e3 + t.tv_nsec as f64 * 1e-6
}

const SHADER: &str = r#"
@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
@compute @workgroup_size(1) fn cs() {}
"#;

fn device(indirect_validation: bool) -> (wgpu::Device, wgpu::Queue) {
    let mut flags = wgpu::InstanceFlags::empty();
    flags.set(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL, indirect_validation);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        flags,
        backend_options: wgpu::BackendOptions { noop: wgpu::NoopBackendOptions { enable: true, ..Default::default() }, ..Default::default() },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).expect("the noop adapter");
    pollster::block_on(adapter.request_device(&Default::default())).expect("the noop device")
}

/// Two bind groups of `n` entries (to alternate between) and pipelines that take them:
/// entry 0 a storage buffer the passes write, then uniform buffers and textures.
struct Group {
    binds: [wgpu::BindGroup; 2],
    draw: wgpu::RenderPipeline,
    fill: wgpu::ComputePipeline,
}

struct Rig {
    d: wgpu::Device,
    q: wgpu::Queue,
    module: wgpu::ShaderModule,
    view: wgpu::TextureView,
    args: wgpu::Buffer,
}

impl Rig {
    fn new(indirect_validation: bool) -> Self {
        let (d, q) = device(indirect_validation);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let view = d.create_texture(&texture(wgpu::TextureUsages::RENDER_ATTACHMENT)).create_view(&Default::default());
        let args = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4096 * 20, usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        q.write_buffer(&args, 0, &vec![0; 4096 * 20]);
        Self { d, q, module, view, args }
    }

    fn group(&self, n: u32) -> Group {
        let d = &self.d;
        let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 256, usage, mapped_at_creation: false });
        let uniforms = if n == 0 { 0 } else { (n - 1) / 2 };
        let entries: Vec<_> = (0..n)
            .map(|i| wgpu::BindGroupLayoutEntry {
                binding: i,
                visibility: if i == 0 { wgpu::ShaderStages::COMPUTE } else { wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE },
                ty: if i == 0 {
                    wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }
                } else if i <= uniforms {
                    wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }
                } else {
                    wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }
                },
                count: None,
            })
            .collect();
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let binds = [(); 2].map(|_| {
            let buffers: Vec<_> = (0..=uniforms).map(|i| buffer(if i == 0 { wgpu::BufferUsages::STORAGE } else { wgpu::BufferUsages::UNIFORM })).collect();
            let views: Vec<_> = (0..n).map(|_| d.create_texture(&texture(wgpu::TextureUsages::TEXTURE_BINDING)).create_view(&Default::default())).collect();
            let bound: Vec<_> = (0..n)
                .map(|i| wgpu::BindGroupEntry { binding: i, resource: if i <= uniforms { buffers[i as usize].as_entire_binding() } else { wgpu::BindingResource::TextureView(&views[i as usize]) } })
                .collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &bound })
        });
        let layouts: &[_] = if n == 0 { &[] } else { &[Some(&layout)] };
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: layouts, immediate_size: 0 });
        let draw = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &self.module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &self.module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())] }),
            multiview_mask: None,
            cache: None,
        });
        let fill = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: Some(&pl), module: &self.module, entry_point: Some("cs"), compilation_options: Default::default(), cache: None });
        Group { binds, draw, fill }
    }

    fn render<'e>(&self, enc: &'e mut wgpu::CommandEncoder) -> wgpu::RenderPass<'e> {
        enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &self.view, depth_slice: None, resolve_target: None, ops: Default::default() })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
        .forget_lifetime()
    }

    /// Median thread CPU µs of `finish` and of `submit` over 41 frames.
    fn cost(&self, record: impl Fn(&mut wgpu::CommandEncoder)) -> [f64; 2] {
        let mut ms = [Vec::new(), Vec::new()];
        for _ in 0..41 {
            let mut enc = self.d.create_command_encoder(&Default::default());
            record(&mut enc);
            let start = cpu_ms();
            let buffer = enc.finish();
            let finished = cpu_ms();
            self.q.submit([buffer]);
            ms[1].push((cpu_ms() - finished) * 1e3);
            ms[0].push((finished - start) * 1e3);
            self.d.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        }
        ms.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        })
    }
}

fn texture(usage: wgpu::TextureUsages) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage,
        view_formats: &[],
    }
}

const PASSES: u32 = 100;
const UNITS: u32 = 1000;

fn row(name: &str, units: u32, [finish, submit]: [f64; 2], base: [f64; 2]) {
    let n = f64::from(units);
    println!("{name:<52} {:>8.3} us finish  {:>8.3} us submit  per unit", (finish - base[0]) / n, (submit - base[1]) / n);
}

fn passes(rig: &Rig, g: &Group, tag: &str) {
    let none = [0.0; 2];
    let render = rig.cost(|enc| {
        for _ in 0..PASSES {
            let mut pass = rig.render(enc);
            pass.set_pipeline(&g.draw);
            pass.set_bind_group(0, &g.binds[0], &[]);
            pass.draw(0..3, 0..1);
        }
    });
    row(&format!("render pass, 1 group of 8, 1 draw{tag}"), PASSES, render, none);
    let compute = rig.cost(|enc| {
        for _ in 0..PASSES {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&g.fill);
            pass.set_bind_group(0, &g.binds[0], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    });
    row(&format!("compute pass, 1 group of 8, 1 dispatch{tag}"), PASSES, compute, none);
}

#[test]
#[ignore = "a CPU benchmark: run it alone with --nocapture"]
fn finish_cost() {
    let rig = Rig::new(true);
    let eight = rig.group(8);
    passes(&rig, &eight, "");
    for n in [1, 4, 8, 16, 24] {
        let g = rig.group(n);
        let one = |alternate: bool| {
            rig.cost(|enc| {
                let mut pass = rig.render(enc);
                pass.set_pipeline(&g.draw);
                pass.set_bind_group(0, &g.binds[0], &[]);
                for i in 0..UNITS {
                    if alternate {
                        pass.set_bind_group(0, &g.binds[i as usize & 1], &[]);
                    }
                    pass.draw(0..3, 0..1);
                }
            })
        };
        let draws = one(false);
        row(&format!("draw (group of {n} already set)"), UNITS, draws, [0.0; 2]);
        row(&format!("render set_bind_group + flush, {n} resources"), UNITS, one(true), draws);
        let one = |alternate: bool| {
            rig.cost(|enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&g.fill);
                pass.set_bind_group(0, &g.binds[0], &[]);
                for i in 0..UNITS {
                    if alternate {
                        pass.set_bind_group(0, &g.binds[i as usize & 1], &[]);
                    }
                    pass.dispatch_workgroups(1, 1, 1);
                }
            })
        };
        let dispatches = one(false);
        row(&format!("dispatch with a group of {n} already set"), UNITS, dispatches, [0.0; 2]);
        row(&format!("compute set_bind_group + flush, {n} resources"), UNITS, one(true), dispatches);
    }
    // Resources alive and never bound: each pass clears and refills vectors as long as
    // the highest tracker index ever given out.
    for (buffers, textures) in [(2_500, 0), (5_000, 0), (10_000, 0), (20_000, 0), (0, 2_500), (0, 5_000), (10_000, 5_000), (30_000, 5_000)] {
        let rig = Rig::new(false);
        let _buffers: Vec<_> = (0..buffers).map(|_| rig.d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::UNIFORM, mapped_at_creation: false })).collect();
        let _textures: Vec<_> = (0..textures).map(|_| rig.d.create_texture(&texture(wgpu::TextureUsages::TEXTURE_BINDING))).collect();
        let late = rig.group(8);
        passes(&rig, &late, &format!(", +{buffers} buffers +{textures} textures"));
    }
    for validation in [true, false] {
        let rig = Rig::new(validation);
        let g = rig.group(8);
        let dispatch = |indirect: bool| {
            rig.cost(|enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&g.fill);
                pass.set_bind_group(0, &g.binds[0], &[]);
                for _ in 0..UNITS {
                    if indirect {
                        pass.dispatch_workgroups_indirect(&rig.args, 0);
                    } else {
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                }
            })
        };
        row(&format!("indirect dispatch over direct, validation {validation}"), UNITS, dispatch(true), dispatch(false));
        if validation {
            continue;
        }
        let draws = |count: u32| {
            rig.cost(|enc| {
                let mut pass = rig.render(enc);
                pass.set_pipeline(&g.draw);
                pass.set_bind_group(0, &g.binds[0], &[]);
                pass.multi_draw_indirect(&rig.args, 0, count);
            })
        };
        row(&format!("indirect draw, validation {validation}"), 4095, draws(4096), draws(1));
        let each_pass = rig.cost(|enc| {
            for _ in 0..PASSES {
                let mut pass = rig.render(enc);
                pass.set_pipeline(&g.draw);
                pass.set_bind_group(0, &g.binds[0], &[]);
                pass.draw_indirect(&rig.args, 0);
            }
        });
        row(&format!("render pass with 1 indirect draw, validation {validation}"), PASSES, each_pass, [0.0; 2]);
    }
}
