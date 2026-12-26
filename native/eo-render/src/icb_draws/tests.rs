//! `--icb-draws`: one scene drawn by the loop and through indirect command
//! buffers, colour, depth and object ids compared bit for bit, and the CPU
//! time of encoding it both ways.

#![cfg(target_vendor = "apple")]

use std::time::Instant;
use wgpu::util::DeviceExt as _;

const SIZE: u32 = 256;
/// Index-range, instance and vertex figures of the test meshes.
const MESHES: u32 = 8;
const SEGMENTS: u32 = 24;

const SHADER: &str = r#"
struct Obj { place: vec4<f32>, tint: vec4<f32> }
struct Globals { shift: vec4<f32> }
@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> objects: array<Obj>;
@group(0) @binding(2) var layers: texture_2d_array<f32>;
@group(0) @binding(3) var shade: texture_depth_2d;
@group(0) @binding(4) var smooth_sampler: sampler;
@group(0) @binding(5) var compare_sampler: sampler_comparison;
@group(1) @binding(0) var albedo: texture_2d<f32>;

struct V { @builtin(position) at: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) @interpolate(flat) object: u32 }

@vertex fn vs(@location(0) corner: vec2<f32>, @builtin(instance_index) object: u32) -> V {
    let o = objects[object];
    let nudge = textureSampleLevel(layers, smooth_sampler, corner * 0.37, i32(object & 3u), 0.0).xy * 0.02;
    var v: V;
    v.at = vec4<f32>(corner * o.place.zw + o.place.xy + nudge + globals.shift.xy, o.tint.w, 1.0);
    v.uv = corner * 0.5 + 0.5;
    v.object = object;
    return v;
}

struct F { @location(0) colour: vec4<f32>, @location(1) id: u32 }

@fragment fn fs(v: V) -> F {
    let a = textureSample(albedo, smooth_sampler, v.uv * 2.7);
    let b = textureSample(layers, smooth_sampler, v.uv, i32(v.object & 3u));
    let lit = textureSampleCompare(shade, compare_sampler, v.uv, 0.5);
    let c = a.rgb * objects[v.object].tint.rgb + b.rgb * 0.3;
    return F(vec4<f32>(c, lit), v.object + 1u);
}

// No texture: a pipeline whose argument buffers stay empty.
@fragment fn plain(v: V) -> F {
    return F(vec4<f32>(v.uv, 0.25, 1.0), v.object + 1u);
}

struct Draws { words: array<u32> }
@group(0) @binding(0) var<storage, read> source: Draws;
@group(0) @binding(1) var<storage, read_write> target_draws: Draws;
@compute @workgroup_size(64) fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < arrayLength(&source.words) { target_draws.words[id.x] = source.words[id.x]; }
}
"#;

/// One list of `slots` commands: which draw something, and how.
#[derive(Clone, Copy)]
struct List {
    slots: u32,
    live: fn(u32) -> bool,
    /// Every command names the same mesh (objects sharing it).
    one_mesh: bool,
}

struct Scene {
    name: &'static str,
    lists: [List; 3],
    short_indices: bool,
}

const OBJECTS: u32 = 2048;

/// The commands of a scene's lists, one after another.
fn commands(scene: &Scene) -> Vec<wgpu::util::DrawIndexedIndirectArgs> {
    let mut out = Vec::new();
    for (l, list) in scene.lists.iter().enumerate() {
        for slot in 0..list.slots {
            let mesh = if list.one_mesh { 3 } else { slot % MESHES };
            out.push(if (list.live)(slot) {
                wgpu::util::DrawIndexedIndirectArgs {
                    index_count: 3 * (SEGMENTS - slot % 5),
                    instance_count: 1 + u32::from(slot % 9 == 0),
                    first_index: mesh * SEGMENTS * 3,
                    base_vertex: (mesh * (SEGMENTS + 1)) as i32,
                    first_instance: (slot * 7 + l as u32 * 601) % (OBJECTS - 2),
                }
            } else {
                Default::default()
            });
        }
    }
    out
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn gpu(validation: bool) -> Option<Gpu> {
    // Before the device's first sampler and pipeline.
    wgpu_hal::metal::set_indirect_command_draws(true);
    wgpu_hal::metal::set_indirect_command_colour_draws(true);
    let opts = crate::GpuOptions { indirect_validation: validation, ..Default::default() };
    let instance = crate::GpuContext::create_instance(&opts);
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let features = wgpu::Features::INDIRECT_FIRST_INSTANCE | (adapter.features() & wgpu::Features::MULTIVIEW);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .ok()?;
    Some(Gpu { device, queue })
}

struct Rig {
    textured: wgpu::RenderPipeline,
    plain: wgpu::RenderPipeline,
    fill: wgpu::ComputePipeline,
    globals: wgpu::BindGroup,
    albedo: [wgpu::BindGroup; 2],
    vertices: wgpu::Buffer,
    indices: [wgpu::Buffer; 2],
    plain_globals: wgpu::BindGroup,
}

fn texture(g: &Gpu, layers: u32, seed: u32) -> wgpu::TextureView {
    let data: Vec<u8> = (0..32 * 32 * layers * 4).map(|i| (i.wrapping_add(seed).wrapping_mul(2654435761) >> 11) as u8).collect();
    g.device
        .create_texture_with_data(
            &g.queue,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: 32, height: 32, depth_or_array_layers: layers },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            Default::default(),
            &data,
        )
        .create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(if layers > 1 { wgpu::TextureViewDimension::D2Array } else { wgpu::TextureViewDimension::D2 }),
            ..Default::default()
        })
}

fn rig(g: &Gpu, views: u32) -> Rig {
    let d = &g.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("icb-test"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let pipeline = |fragment: &str| {
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("icb-test"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x2] })],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(fragment),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into()), Some(wgpu::TextureFormat::R32Uint.into())],
            }),
            multiview_mask: std::num::NonZeroU32::new(if views > 1 { (1 << views) - 1 } else { 0 }),
            cache: None,
        })
    };
    let textured = pipeline("fs");
    let plain = pipeline("plain");
    let fill = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("icb-test-fill"), layout: None, module: &module, entry_point: Some("fill"), compilation_options: Default::default(), cache: None });

    let objects: Vec<[f32; 8]> = (0..OBJECTS)
        .map(|i| {
            let h = |k: u32| ((i * 31 + k).wrapping_mul(2654435761) >> 8) as f32 / (1u32 << 24) as f32;
            [h(1) * 1.8 - 0.9, h(2) * 1.8 - 0.9, 0.02 + h(3) * 0.05, 0.02 + h(4) * 0.05, h(5), h(6), h(7), 0.1 + h(8) * 0.8]
        })
        .collect();
    let buffer = |data: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: data, usage });
    let objects = buffer(bytemuck::cast_slice(&objects), wgpu::BufferUsages::STORAGE);
    let shift = buffer(bytemuck::cast_slice(&[0f32; 4]), wgpu::BufferUsages::UNIFORM);
    let layers = texture(g, 4, 5);
    let shade = d.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Depth32Float, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[] }).create_view(&Default::default());
    let smooth = d.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, address_mode_u: wgpu::AddressMode::Repeat, ..Default::default() });
    let compare = d.create_sampler(&wgpu::SamplerDescriptor { compare: Some(wgpu::CompareFunction::LessEqual), ..Default::default() });
    let globals = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &textured.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: shift.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: objects.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&layers) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&shade) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&smooth) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&compare) },
        ],
    });
    // the plain pipeline's own layout: what its two stages read
    let plain_globals = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &plain.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: shift.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: objects.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&layers) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&smooth) },
        ],
    });
    let albedo = [11u32, 977].map(|seed| {
        let view = texture(g, 1, seed);
        d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &textured.get_bind_group_layout(1), entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }] })
    });

    let mut corners = Vec::new();
    let mut indices = Vec::new();
    for m in 0..MESHES {
        corners.push([0.0f32, 0.0]);
        for s in 0..SEGMENTS {
            let a = s as f32 / SEGMENTS as f32 * std::f32::consts::TAU;
            let r = 1.0 - (s % (m + 2)) as f32 * 0.07;
            corners.push([a.cos() * r, a.sin() * r]);
            indices.extend([0, 1 + s, 1 + (s + 1) % SEGMENTS]);
        }
    }
    let short: Vec<u16> = indices.iter().map(|&i| i as u16).collect();
    Rig {
        textured,
        plain,
        fill,
        globals,
        albedo,
        plain_globals,
        vertices: buffer(bytemuck::cast_slice(&corners), wgpu::BufferUsages::VERTEX),
        indices: [buffer(bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX), buffer(bytemuck::cast_slice(&short), wgpu::BufferUsages::INDEX)],
    }
}

struct Targets {
    textures: [wgpu::Texture; 3],
    views: [wgpu::TextureView; 3],
    layers: u32,
}

fn targets(g: &Gpu, layers: u32) -> Targets {
    let textures = [wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::R32Uint, wgpu::TextureFormat::Depth32Float].map(|format| {
        g.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    });
    let views = [0, 1, 2].map(|i: usize| textures[i].create_view(&Default::default()));
    Targets { textures, views, layers }
}

struct Args {
    source: wgpu::Buffer,
    draws: wgpu::Buffer,
    fill: wgpu::BindGroup,
    words: u32,
}

fn args(g: &Gpu, rig: &Rig, scene: &Scene) -> Args {
    let bytes: Vec<u8> = commands(scene).iter().flat_map(|c| c.as_bytes().to_vec()).collect();
    let source = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &bytes, usage: wgpu::BufferUsages::STORAGE });
    let draws = g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes.len() as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT, mapped_at_creation: false });
    let fill = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &rig.fill.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: source.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: draws.as_entire_binding() }],
    });
    Args { source, draws, fill, words: (bytes.len() / 4) as u32 }
}

/// The frame's commands: the arguments written on the GPU, then one pass that
/// mixes multi-draws, single draws, two pipelines and two textures.
fn encode(rig: &Rig, targets: &Targets, scene: &Scene, args: &Args, enc: &mut wgpu::CommandEncoder) {
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&rig.fill);
        pass.set_bind_group(0, &args.fill, &[]);
        pass.dispatch_workgroups(args.words.div_ceil(64), 1, 1);
    }
    let _ = &args.source;
    let clear = |view| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } });
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[clear(&targets.views[0]), clear(&targets.views[1])],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &targets.views[2], depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
        multiview_mask: std::num::NonZeroU32::new(if targets.layers > 1 { (1 << targets.layers) - 1 } else { 0 }),
        ..Default::default()
    });
    let format = if scene.short_indices { wgpu::IndexFormat::Uint16 } else { wgpu::IndexFormat::Uint32 };
    pass.set_vertex_buffer(0, rig.vertices.slice(..));
    pass.set_index_buffer(rig.indices[usize::from(scene.short_indices)].slice(..), format);
    pass.set_pipeline(&rig.textured);
    pass.set_bind_group(0, &rig.globals, &[]);
    pass.set_bind_group(1, &rig.albedo[0], &[]);
    let mut at = 0;
    pass.multi_draw_indexed_indirect(&args.draws, at, scene.lists[0].slots);
    pass.draw_indexed(0..SEGMENTS * 3, 0, 5..9);
    at += u64::from(scene.lists[0].slots) * 20;
    pass.set_bind_group(1, &rig.albedo[1], &[]);
    pass.multi_draw_indexed_indirect(&args.draws, at, scene.lists[1].slots);
    at += u64::from(scene.lists[1].slots) * 20;
    pass.set_pipeline(&rig.plain);
    pass.set_bind_group(0, &rig.plain_globals, &[]);
    pass.multi_draw_indexed_indirect(&args.draws, at, scene.lists[2].slots);
    pass.set_pipeline(&rig.textured);
    pass.set_bind_group(0, &rig.globals, &[]);
    pass.set_bind_group(1, &rig.albedo[0], &[]);
    pass.draw_indexed(SEGMENTS * 3..SEGMENTS * 6, (SEGMENTS + 1) as i32, 40..44);
}

/// Every layer of colour, object ids and depth.
fn picture(g: &Gpu, rig: &Rig, targets: &Targets, scene: &Scene, args: &Args) -> Vec<u8> {
    let mut enc = g.device.create_command_encoder(&Default::default());
    encode(rig, targets, scene, args, &mut enc);
    let layer = u64::from(SIZE * SIZE * 4);
    let read = g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: layer * 3 * u64::from(targets.layers), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    for (i, texture) in targets.textures.iter().enumerate() {
        let mut source = texture.as_image_copy();
        if i == 2 {
            source.aspect = wgpu::TextureAspect::DepthOnly;
        }
        enc.copy_texture_to_buffer(
            source,
            wgpu::TexelCopyBufferInfo { buffer: &read, layout: wgpu::TexelCopyBufferLayout { offset: layer * u64::from(targets.layers) * i as u64, bytes_per_row: Some(SIZE * 4), rows_per_image: Some(SIZE) } },
            wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: targets.layers },
        );
    }
    g.queue.submit([enc.finish()]);
    read.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    read.get_mapped_range(..).unwrap().to_vec()
}

fn scenes() -> Vec<Scene> {
    let all: fn(u32) -> bool = |_| true;
    let none: fn(u32) -> bool = |_| false;
    let list = |slots, live: fn(u32) -> bool| List { slots, live, one_mesh: false };
    vec![
        Scene { name: "empty lists", lists: [list(512, none), list(64, none), list(300, none)], short_indices: false },
        Scene { name: "full lists", lists: [list(512, all), list(64, all), list(300, all)], short_indices: false },
        Scene { name: "compacted", lists: [list(4096, |s| s < 700), list(900, |s| s < 1), list(600, |s| s < 599)], short_indices: false },
        // past 16384 commands (two command buffers), and far past the old bound of a 600-object list
        Scene { name: "long list", lists: [list(40_000, |s| s < 17_000), list(20_000, |s| s >= 19_990), list(1200, |s| s < 900)], short_indices: false },
        Scene { name: "holes", lists: [list(1000, |s| s % 7 == 3), list(500, |s| s % 2 == 0), list(700, |s| s % 97 == 0)], short_indices: false },
        Scene { name: "shared mesh", lists: [List { slots: 800, live: all, one_mesh: true }, List { slots: 200, live: all, one_mesh: true }, List { slots: 100, live: all, one_mesh: true }], short_indices: false },
        Scene { name: "16-bit indices", lists: [list(1024, |s| s < 500), list(128, all), list(256, |s| s < 3)], short_indices: true },
        // under the shortest list the path takes: the loop draws them
        Scene { name: "short lists", lists: [list(8, all), list(40, |s| s < 9), list(63, all)], short_indices: false },
    ]
}

/// Draws `scene` with the path off and on; the images must be the same.
fn compare(g: &Gpu, rig: &Rig, views: u32, scene: &Scene) {
    let targets = targets(g, views);
    let args = args(g, rig, scene);
    wgpu_hal::metal::set_indirect_command_draws_active(false);
    let before = wgpu_hal::metal::indirect_command_draws();
    let loop_picture = picture(g, rig, &targets, scene, &args);
    assert_eq!(wgpu_hal::metal::indirect_command_draws(), before, "{}: the loop uses no command buffer", scene.name);
    wgpu_hal::metal::set_indirect_command_draws_active(true);
    // twice: the second takes the first's command buffers from the pool
    for round in 0..2 {
        let start = wgpu_hal::metal::indirect_command_draws();
        let other = picture(g, rig, &targets, scene, &args);
        let ran = wgpu_hal::metal::indirect_command_draws() - start;
        if scene.lists.iter().all(|l| l.slots >= 64) {
            assert!(ran >= 3, "{}: {ran} multi-draws went through command buffers", scene.name);
        } else {
            assert_eq!(ran, 0, "{}", scene.name);
        }
        let first = loop_picture.iter().zip(&other).position(|(a, b)| a != b);
        assert!(loop_picture.len() == other.len() && first.is_none(), "{} ({views} views, round {round}): first differing byte {first:?}", scene.name);
    }
    let ids = &loop_picture[(SIZE * SIZE * 4 * views) as usize..(SIZE * SIZE * 8 * views) as usize];
    let covered = ids.chunks_exact(4).filter(|p| p.iter().any(|&b| b != 0)).count();
    println!("{} ({views} views): identical, {covered} pixels covered", scene.name);
    assert!(covered > 100, "{}: the single draws alone cover more", scene.name);
}

/// The smallest frame the path takes: one view, one pass, three short lists of
/// 64 slots of which 20 draw. Run this one alone first after a change to the
/// path, with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`.
#[test]
#[ignore = "requires a GPU adapter"]
fn indirect_command_draws_tiny() {
    let Some(g) = gpu(false) else {
        println!("SKIP: no GPU");
        return;
    };
    let rig = rig(&g, 1);
    let list = List { slots: 64, live: |s| s < 20, one_mesh: false };
    compare(&g, &rig, 1, &Scene { name: "tiny", lists: [list, list, list], short_indices: false });
    wgpu_hal::metal::set_indirect_command_draws(false);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn indirect_command_draws_match_the_loop_bit_for_bit() {
    for validation in [false, true] {
        let Some(g) = gpu(validation) else {
            println!("SKIP: no GPU");
            return;
        };
        println!("indirect validation {validation}");
        let multiview = g.device.features().contains(wgpu::Features::MULTIVIEW);
        for views in if multiview { &[1, 2][..] } else { &[1][..] } {
            let rig = rig(&g, *views);
            for scene in scenes() {
                compare(&g, &rig, *views, &scene);
            }
        }
        if !multiview {
            println!("SKIP: no MULTIVIEW, two views not compared");
        }
    }
    wgpu_hal::metal::set_indirect_command_draws(false);
}

/// The CPU time to record and encode the frame's commands, both ways.
#[test]
#[ignore = "requires a GPU adapter"]
fn indirect_command_draws_encoding_time() {
    for validation in [true, false] {
        let Some(g) = gpu(validation) else {
            println!("SKIP: no GPU");
            return;
        };
        let rig = rig(&g, 1);
        let targets = targets(&g, 1);
        for slots in [1000u32, 4000, 16000] {
            let list = |slots| List { slots, live: |s| s % 10 == 0, one_mesh: false };
            let scene = Scene { name: "timing", lists: [list(slots), list(slots), list(64)], short_indices: false };
            let args = args(&g, &rig, &scene);
            let mut times = [Vec::new(), Vec::new()];
            for round in 0..21 {
                for (mode, times) in times.iter_mut().enumerate() {
                    wgpu_hal::metal::set_indirect_command_draws_active(mode == 1);
                    let mut enc = g.device.create_command_encoder(&Default::default());
                    let start = Instant::now();
                    encode(&rig, &targets, &scene, &args, &mut enc);
                    let done = enc.finish();
                    let ms = start.elapsed().as_secs_f64() * 1e3;
                    g.queue.submit([done]);
                    g.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    if round > 0 {
                        times.push(ms);
                    }
                }
            }
            for (mode, times) in times.iter_mut().enumerate() {
                times.sort_by(f64::total_cmp);
                println!(
                    "validation {validation}, {} slots, {}: record + finish least {:.3} median {:.3} ms",
                    2 * slots + 64,
                    ["loop", "icb "][mode],
                    times[0],
                    times[times.len() / 2]
                );
            }
        }
    }
    wgpu_hal::metal::set_indirect_command_draws_active(true);
    wgpu_hal::metal::set_indirect_command_draws(false);
}

/// The lab's toggle is the next frame's level, and every renderer's update asks for it, whatever
/// the view and whether or not it has the emulated counts.
#[test]
fn the_toggle_is_the_next_frames_level() {
    let _toggles = crate::lab::test_toggles();
    let set = |v: Option<&str>| crate::lab::set_toggles(v.map(|v| [("icb_draws".to_string(), v.to_string())].into()));
    for (toggle, colour, want) in [(Some("0"), true, 0), (Some("1"), true, 1), (Some("2"), false, 2), (None, false, 1), (None, true, 2)] {
        set(toggle);
        assert_eq!(super::now(colour), want, "{toggle:?} {colour}");
    }
    set(None);
    let renderer = include_str!("../lib.rs");
    let at = renderer.find("fn update_with(&self").expect("the renderer's update");
    let first = &renderer[at..at + 300];
    assert!(first.contains("icb_draws::frame();"), "{first}");
}
