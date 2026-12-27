//! (`--merge-caster-passes`, shadow_merge.rs) The sun's depth maps with the
//! agents' and props' casters drawn in the city's pass are the maps drawn in
//! passes of their own, byte for byte: every cascade and the virtual page atlas,
//! over frames where a person and a car come in, move and leave, the wind moves a
//! tree, the sun moves and the camera steps and jumps. Needs a GPU, the street
//! props and the agent library with its people.

use std::hash::{DefaultHasher, Hash, Hasher};

use eo_agents::library::Library;
use eo_agents::{CLIP_IDLE, GpuAgent};
use eo_props::Model;
use eo_render::camera::Camera;
use eo_render::look::{LookOptions, ShaderFeatures, with_shader_features};
use eo_render::props::GpuPropInstance;
use eo_render::props_lib::PropLibrary;
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::upload::Target;
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::{Quat, Vec3};

const W: u32 = 640;
const H: u32 = 360;
pub(crate) const SIDE: u32 = 2048;

pub(crate) fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

pub(crate) fn boxed(v: &mut Vec<Vertex>, i: &mut Vec<u32>, o: &mut Vec<GpuObject>, min: Vec3, max: Vec3, kind: ObjectKind) {
    let base = v.len() as i32;
    let first = i.len() as u32;
    for k in 0..8 {
        let p = Vec3::new(if k & 1 != 0 { max.x } else { min.x }, if k & 2 != 0 { max.y } else { min.y }, if k & 4 != 0 { max.z } else { min.z });
        v.push(Vertex { pos: p.to_array(), normal: 0, color: 0xff80_8080 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        i.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    o.push(GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
}

/// The depth of every layer of the shadow array, read with a compute shader
/// (the maps have no `COPY_SRC`).
pub(crate) struct Reader {
    pipe: wgpu::ComputePipeline,
    out: wgpu::Buffer,
    back: wgpu::Buffer,
}

impl Reader {
    pub(crate) fn new(d: &wgpu::Device) -> Self {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var depth: texture_depth_2d;
                 @group(0) @binding(1) var<storage, read_write> out: array<u32>;
                 @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
                     let size = textureDimensions(depth);
                     if (any(id.xy >= size)) { return; }
                     out[id.y * size.x + id.x] = bitcast<u32>(textureLoad(depth, vec2i(id.xy), 0));
                 }"
                    .into(),
            ),
        });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let size = u64::from(SIDE) * u64::from(SIDE) * 4;
        let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        Self { pipe, out: buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC), back: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST) }
    }

    /// The layer's texels as `SIDE` rows of f32.
    pub(crate) fn raw(&self, ctx: &GpuContext, view: &wgpu::TextureView) -> Vec<u8> {
        let d = &ctx.device;
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 1, resource: self.out.as_entire_binding() },
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(SIDE / 8, SIDE / 8, 1);
        }
        enc.copy_buffer_to_buffer(&self.out, 0, &self.back, 0, self.out.size());
        ctx.queue.submit([enc.finish()]);
        read_mapped(ctx, &self.back).unwrap()
    }

    /// (a hash of the layer's bytes, how many texels something was drawn into)
    pub(crate) fn layer(&self, ctx: &GpuContext, view: &wgpu::TextureView) -> (u64, usize) {
        let raw = self.raw(ctx, view);
        let mut h = DefaultHasher::new();
        raw.hash(&mut h);
        let drawn = raw.chunks_exact(4).filter(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) < 1.0).count();
        (h.finish(), drawn)
    }
}

/// One frame of the script: the hour, the eye, the person's and the car's x.
#[derive(Clone, Copy)]
struct Step {
    hour: f64,
    eye: Vec3,
    person: Option<f32>,
    car: Option<f32>,
}

fn script() -> Vec<Step> {
    let at = |hour, x, z, person, car| Step { hour, eye: Vec3::new(x, 1.7, z), person, car };
    let mut s = Vec::new();
    // still: the maps, the votes and the pages settle
    s.extend([at(10.0, 0.0, 0.0, None, None); 6]);
    // a person and a car come in, move across the pages and leave
    for x in [-1.5, -0.5, 0.5, 1.5] {
        s.push(at(10.0, 0.0, 0.0, Some(x), Some(x * 2.0)));
        s.push(at(10.0, 0.0, 0.0, Some(x + 0.3), Some(x * 2.0 + 0.5)));
    }
    s.extend([at(10.0, 0.0, 0.0, None, None); 2]);
    // the sun moves
    s.extend([at(15.5, 0.0, 0.0, Some(0.5), None); 4]);
    // the camera steps (the page origin moves), then jumps (every cascade again)
    for k in 1..5 {
        s.push(at(15.5, k as f32 * 1.7, -(k as f32) * 0.4, Some(0.5), Some(3.0)));
    }
    s.extend([at(15.5, 60.0, -2.0, Some(60.5), Some(63.0)); 4]);
    s
}

/// Per frame, per layer: the layer's hash and drawn texels; and the frames that
/// drew virtual pages.
fn run(ctx: &GpuContext, agents: &Library, props: &PropLibrary, merged: bool) -> (Vec<Vec<(u64, usize)>>, usize) {
    eo_render::lab::set_toggles(Some([("merge_caster_passes".to_string(), u32::from(merged).to_string())].into()));
    let opts = LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: SIDE, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-200.0, -1.0, -200.0), Vec3::new(200.0, 0.0, 200.0), ObjectKind::Terrain);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-7.0, 0.0, -12.0), Vec3::new(-4.0, 6.0, -8.0), ObjectKind::Building);
        boxed(&mut v, &mut i, &mut o, Vec3::new(55.0, 0.0, -14.0), Vec3::new(58.0, 6.0, -10.0), ObjectKind::Building);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: SIDE, ..r.look.options });
        r.attach_agents(ctx, agents).unwrap();
        r.attach_props(ctx, props).unwrap();
        let tree = |x: f32, z: f32| GpuPropInstance { pos: [x, 0.0, z], yaw: 0.3, scale: [3.0, 5.0, 3.0], model: Model::Tree as u32, variant: 0, lamp: 0, slope: 0.0, pad: 0 };
        let planted = [tree(2.5, -5.0), tree(-2.0, -9.0), tree(62.0, -8.0)];
        r.write(&ctx.queue, Target::PropInstances, 0, bytemuck::cast_slice(&planted));
        r.props.get().unwrap().set_high_water(planted.len() as u32);

        let reader = Reader::new(&ctx.device);
        let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
        let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out = out.create_view(&Default::default());
        let sedan = agents.model("sedan").unwrap();
        let walker = *agents.meta.people_models.first().expect("the agent library has no people");
        let (mut maps, mut paged) = (Vec::new(), 0);
        for (k, step) in script().into_iter().enumerate() {
            r.look.set_time_of_day(step.hour);
            r.look.sky.set_clock(k as f64 / 10.0, 0.1);
            let mut list = Vec::new();
            if let Some(x) = step.person {
                list.push(GpuAgent { pos: [x, 0.0, -3.5], model: walker, rot: Quat::IDENTITY.to_array(), color: 0xffff_ffff, speed: 1.2, anim: k as f32 * 0.07, scale: 1.0, clip: CLIP_IDLE, clip_phase: 0.2, ..Default::default() });
            }
            if let Some(x) = step.car {
                list.push(GpuAgent { pos: [x, 0.0, -7.0], model: sedan, rot: Quat::from_rotation_y(1.2).to_array(), color: 0xff2b_33a8, scale: 1.0, ..Default::default() });
            }
            r.agents.get().unwrap().upload(&ctx.queue, &list);
            let cam = Camera::new(step.eye, 0.0, -0.3, W as f32 / H as f32);
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &out, None, &targets.depth, None);
            ctx.queue.submit(r.finish_frame(enc));
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            paged += usize::from(r.virtual_shadow_stats()["active"] == true);
            maps.push(r.look.shadow_layer_views().iter().map(|view| reader.layer(ctx, view)).collect());
        }
        (maps, paged)
    })
}

#[test]
fn merged_caster_passes_draw_the_same_depth_bytes() {
    let ctx = ctx();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let mut agents = Library::load(&paths.repo_root, Some(&eo_assets::default_cache_dir())).expect("agent library");
    crate::agents::add_skinned_fixture(&mut agents);
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let props = PropLibrary::cook(&paths.repo_root, &js, lens).unwrap();
    let (apart, paged) = run(&ctx, &agents, &props, false);
    let (merged, paged_merged) = run(&ctx, &agents, &props, true);
    eo_render::lab::set_toggles(None);
    assert_eq!(apart[0].len(), 4, "three cascades and the page atlas");
    assert!(paged > 10, "virtual pages were drawn in {paged} frames");
    assert_eq!(paged, paged_merged);
    for (k, (a, b)) in apart.iter().zip(&merged).enumerate() {
        eprintln!("frame {k}: drawn texels per layer {:?}", a.iter().map(|l| l.1).collect::<Vec<_>>());
        assert_eq!(a, b, "frame {k}: (hash, drawn texels) per layer");
    }
    // the script's movers reach the maps: cascade 0 differs from frame to frame
    let distinct: std::collections::BTreeSet<u64> = apart.iter().map(|f| f[0].0).collect();
    assert!(distinct.len() > 8, "cascade 0 took {} states over {} frames", distinct.len(), apart.len());
}

/// (`--icb-draws`) The same script with the multi-draws through indirect command
/// buffers: the agents' and the props' casters write the same bytes.
#[cfg(target_vendor = "apple")]
#[test]
#[ignore = "requires a GPU adapter"]
fn indirect_command_draws_cast_the_same_depth_bytes() {
    // before the device's first pipeline and sampler
    wgpu_hal::metal::set_indirect_command_draws(true);
    let ctx = ctx();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let mut agents = Library::load(&paths.repo_root, Some(&eo_assets::default_cache_dir())).expect("agent library");
    crate::agents::add_skinned_fixture(&mut agents);
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let props = PropLibrary::cook(&paths.repo_root, &js, lens).unwrap();
    wgpu_hal::metal::set_indirect_command_draws_active(false);
    let (looped, _) = run(&ctx, &agents, &props, false);
    wgpu_hal::metal::set_indirect_command_draws_active(true);
    let before = wgpu_hal::metal::indirect_command_draws();
    let (commands, _) = run(&ctx, &agents, &props, false);
    let ran = wgpu_hal::metal::indirect_command_draws() - before;
    wgpu_hal::metal::set_indirect_command_draws(false);
    eo_render::lab::set_toggles(None);
    assert!(ran > 0, "no multi-draw went through a command buffer");
    println!("{ran} multi-draws through command buffers over {} frames", commands.len());
    for (k, (a, b)) in looped.iter().zip(&commands).enumerate() {
        assert_eq!(a, b, "frame {k}: (hash, drawn texels) per layer");
    }
}

/// What one more load and store of a 3072 x 3072 cascade costs on this GPU:
/// the same draws in one pass and in three. A timing, printed; nothing asserted
/// but that it ran.
#[test]
fn the_cost_of_a_cascades_extra_passes() {
    let ctx = ctx();
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "@vertex fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f {
                 let t = v / 3u;
                 let h = fract(vec2f(f32(t) * 0.618034, f32(t) * 0.754878)) * 2.0 - 1.0;
                 let o = vec2f(f32(v % 3u == 1u), f32(v % 3u == 2u)) * 0.02;
                 return vec4f(h + o, fract(f32(t) * 0.5698403), 1.0);
             }"
                .into(),
        ),
    });
    let pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState { format: eo_render::look::SHADOW_FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias: Default::default() }),
        multisample: Default::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    });
    let texture = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: 3072, height: 3072, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: eo_render::look::SHADOW_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let run = |passes: u32| {
        let mut enc = d.create_command_encoder(&Default::default());
        // two cascades' worth, as on a frame that refreshes two
        for _ in 0..2 {
            let each = 60_000 / passes;
            for k in 0..passes {
                let load = if k == 0 { wgpu::LoadOp::Clear(1.0) } else { wgpu::LoadOp::Load };
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &view, depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&pipe);
                pass.draw(3 * k * each..3 * (k + 1) * each, 0..1);
            }
        }
        let start = std::time::Instant::now();
        ctx.queue.submit([enc.finish()]);
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        start.elapsed().as_secs_f64() * 1000.0
    };
    let mut times = [Vec::new(), Vec::new()];
    for _ in 0..60 {
        times[0].push(run(1));
        times[1].push(run(3));
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let [one, three] = times.map(|mut v| (median(&mut v), v[v.len() / 10]));
    eprintln!("two cascades, submit to done: one pass each {:.3} ms (p10 {:.3}), three passes each {:.3} ms (p10 {:.3})", one.0, one.1, three.0, three.1);
}
