//! `[early-tests]` on the GPU: a small scene whose fragment shaders count how
//! often they run, drawn with the old and the new pipelines, colour and depth
//! compared bit for bit. Needs a GPU.

use super::*;
use wgpu::util::DeviceExt;

const SIZE: u32 = 64;
const PIXELS: u32 = SIZE * SIZE;

/// Each instance a quad from `rect` (left, right, depth, cut phase: 0 none,
/// 1 or 2 drops one half of a checkerboard) in `tint`.
const WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> ran: atomic<u32>;
struct Out {
    @builtin(position) @invariant clip: vec4f,
    @location(0) @interpolate(flat) tint: vec4f,
    @location(1) @interpolate(flat) phase: u32,
};
@vertex
fn vs(@location(0) rect: vec4f, @location(1) tint: vec4f, @builtin(vertex_index) v: u32) -> Out {
    let x = select(rect.x, rect.y, v == 1u || v == 4u || v == 5u);
    let y = select(-1.0, 1.0, v == 2u || v == 3u || v == 5u);
    return Out(vec4f(x, y, rect.z, 1.0), tint, u32(rect.w));
}
fn holes(in: Out) -> bool {
    return in.phase != 0u && (u32(in.clip.x) + u32(in.clip.y) + in.phase) % 2u == 0u;
}
@fragment fn fs_front(in: Out) -> @location(0) vec4f { return in.tint; }
@fragment fn fs(in: Out) -> @location(0) vec4f {
    atomicAdd(&ran, 1u);
    if (holes(in)) { discard; }
    return in.tint;
}
@fragment fn fs_depth_only(in: Out) -> @location(0) vec4f {
    if (holes(in)) { discard; }
    return vec4f(0.0);
}
struct Deep { @location(0) color: vec4f, @builtin(frag_depth) depth: f32 };
@fragment fn fs_deep(in: Out) -> Deep {
    atomicAdd(&ran, 1u);
    return Deep(in.tint, in.clip.z);
}
"#;

#[derive(Clone, Copy)]
struct Kind {
    fs: &'static str,
    marked: bool,
    write: bool,
    compare: wgpu::CompareFunction,
    blend: bool,
    color: bool,
}

const FRONT: Kind = Kind { fs: "fs_front", marked: false, write: true, compare: wgpu::CompareFunction::Greater, blend: false, color: true };
/// Today's blended glass.
const GLASS: Kind = Kind { fs: "fs", marked: false, write: false, compare: wgpu::CompareFunction::GreaterEqual, blend: true, color: true };
/// Today's cut-out leaves.
const LEAF: Kind = Kind { fs: "fs", marked: false, write: true, compare: wgpu::CompareFunction::Greater, blend: false, color: true };
const LEAF_DEPTH: Kind = Kind { fs: "fs_depth_only", color: false, ..LEAF };
const LEAF_EQUAL: Kind = Kind { fs: "fs", marked: true, write: false, compare: wgpu::CompareFunction::Equal, blend: false, color: true };

type Quad = [f32; 8];

fn quad(left: f32, right: f32, depth: f32, phase: u32, tint: [f32; 4]) -> Quad {
    [left, right, depth, phase as f32, tint[0], tint[1], tint[2], tint[3]]
}

#[derive(Debug, PartialEq)]
struct Frame {
    ran: u32,
    color: Vec<u8>,
    depth: Vec<u8>,
}

fn context() -> Option<crate::GpuContext> {
    let options = crate::GpuOptions::default();
    match crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options) {
        Ok(ctx) => Some(ctx),
        Err(e) if e.to_string().starts_with("no GPU adapter:") => {
            eprintln!("SKIP: {e}");
            None
        }
        Err(e) => panic!("{e:#}"),
    }
}

/// One pass over cleared targets: each entry's instances of `quads` with its pipeline.
fn draw(ctx: &crate::GpuContext, quads: &[Quad], draws: &[(Kind, std::ops::Range<u32>)]) -> Frame {
    let d = &ctx.device;
    let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }],
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
    let pipelines: Vec<_> = draws
        .iter()
        .map(|(kind, _)| {
            let name = label("early tests", kind.marked);
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(&name), source: wgpu::ShaderSource::Wgsl(WGSL.into()) });
            let attributes = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4];
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(kind.fs),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 32, step_mode: wgpu::VertexStepMode::Instance, attributes: &attributes })],
                },
                primitive: Default::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(kind.write),
                    depth_compare: Some(kind.compare),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(kind.fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: kind.blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: if kind.color { wgpu::ColorWrites::ALL } else { wgpu::ColorWrites::empty() },
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
        .collect();
    let counter = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &[0; 4], usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC });
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &bgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: counter.as_entire_binding() }] });
    let vertices = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(quads), usage: wgpu::BufferUsages::VERTEX });
    let target = |format| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let (color, depth) = (target(wgpu::TextureFormat::Rgba16Float), target(wgpu::TextureFormat::Depth32Float));
    let readback = |size| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let (count_out, color_out, depth_out) = (readback(4), readback(u64::from(PIXELS) * 8), readback(u64::from(PIXELS) * 4));
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color.create_view(&Default::default()),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth.create_view(&Default::default()),
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_bind_group(0, &bind, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        for (pipeline, (_, instances)) in pipelines.iter().zip(draws) {
            pass.set_pipeline(pipeline);
            pass.draw(0..6, instances.clone());
        }
    }
    enc.copy_buffer_to_buffer(&counter, 0, &count_out, 0, 4);
    for (texture, buffer, bytes) in [(&color, &color_out, 8), (&depth, &depth_out, 4)] {
        enc.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIZE * bytes), rows_per_image: Some(SIZE) } },
            wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        );
    }
    ctx.queue.submit([enc.finish()]);
    Frame {
        ran: u32::from_le_bytes(crate::read_mapped(ctx, &count_out).unwrap()[..4].try_into().unwrap()),
        color: crate::read_mapped(ctx, &color_out).unwrap(),
        depth: crate::read_mapped(ctx, &depth_out).unwrap(),
    }
}

#[cfg(target_vendor = "apple")]
#[test]
fn the_mark_is_the_one_the_backend_reads() {
    assert_eq!(MARK, wgpu_hal::metal::EARLY_TESTS_LABEL_MARK);
}

/// A wall over the left half, a counting quad behind all of it.
#[cfg(target_vendor = "apple")]
#[test]
fn hidden_fragments_run_unmarked_and_not_marked() {
    let Some(ctx) = context() else { return };
    let quads = [quad(-1.0, 0.0, 0.8, 0, [1.0, 0.0, 0.0, 1.0]), quad(-1.0, 1.0, 0.4, 0, [0.0, 1.0, 0.0, 0.5])];
    let behind = |kind: Kind| draw(&ctx, &quads, &[(FRONT, 0..1), (kind, 1..2)]).ran;
    let marked_before = wgpu_hal::metal::early_tests_marked();
    let unmarked = behind(GLASS);
    assert_eq!(wgpu_hal::metal::early_tests_marked(), marked_before);
    let marked = behind(Kind { marked: true, ..GLASS });
    assert!(wgpu_hal::metal::early_tests_marked() > marked_before);
    // a shader that writes depth and a pipeline that does keep the late test
    let deep = behind(Kind { fs: "fs_deep", marked: true, ..GLASS });
    let writing = behind(Kind { marked: true, write: true, ..GLASS });
    eprintln!("hidden quad, fragments run of {PIXELS}: unmarked {unmarked}, marked {marked}, marked frag_depth {deep}, marked depth write {writing}");
    assert_eq!((unmarked, marked, deep, writing), (PIXELS, PIXELS / 2, PIXELS, PIXELS));
}

/// Glass in front of, behind and on a wall, one pane with holes: the old and
/// the marked pipeline leave the same colour and depth bits.
#[cfg(target_vendor = "apple")]
#[test]
fn marked_glass_draws_the_same_bits() {
    let Some(ctx) = context() else { return };
    let quads = [
        quad(-1.0, 0.0, 0.6, 0, [0.9, 0.1, 0.2, 1.0]),
        quad(-0.8, 0.8, 0.4, 0, [0.1, 0.7, 0.2, 0.37]),
        quad(-1.0, 1.0, 0.6, 1, [0.2, 0.3, 0.9, 0.21]),
        quad(-0.5, 1.0, 0.8, 0, [0.8, 0.8, 0.1, 0.55]),
        quad(-1.0, 0.3, 0.2, 2, [0.3, 0.2, 0.1, 0.8]),
    ];
    let old = draw(&ctx, &quads, &[(FRONT, 0..1), (GLASS, 1..5)]);
    let new = draw(&ctx, &quads, &[(FRONT, 0..1), (Kind { marked: true, ..GLASS }, 1..5)]);
    eprintln!("glass: fragments run {} unmarked, {} marked", old.ran, new.ran);
    assert!(new.ran < old.ran, "{} {}", new.ran, old.ran);
    assert!(old.color == new.color, "colour differs");
    assert!(old.depth == new.depth, "depth differs");
}

/// Cut-out cards drawn back to front: depth first and then one marked shade at
/// equal depth gives today's colour and depth bits and runs once a covered
/// pixel.
#[cfg(target_vendor = "apple")]
#[test]
fn leaves_by_depth_first_draw_the_same_bits() {
    let Some(ctx) = context() else { return };
    let quads = [
        quad(-1.0, 1.0, 0.2, 1, [0.1, 0.4, 0.1, 1.0]),
        quad(-0.7, 1.0, 0.3, 2, [0.2, 0.5, 0.1, 1.0]),
        quad(-1.0, 0.6, 0.5, 1, [0.3, 0.6, 0.2, 1.0]),
        quad(-0.4, 0.4, 0.7, 2, [0.4, 0.7, 0.3, 1.0]),
    ];
    let today = draw(&ctx, &quads, &[(LEAF, 0..4)]);
    let late = draw(&ctx, &quads, &[(LEAF_DEPTH, 0..4), (Kind { marked: false, ..LEAF_EQUAL }, 0..4)]);
    let early = draw(&ctx, &quads, &[(LEAF_DEPTH, 0..4), (LEAF_EQUAL, 0..4)]);
    let covered = early.color.chunks(8).filter(|p| p[6..8] != [0, 0]).count() as u32;
    eprintln!("leaves: {covered} covered pixels; fragments run: today {}, depth first unmarked {}, depth first marked {}", today.ran, late.ran, early.ran);
    assert!(today.color == late.color && today.depth == late.depth);
    assert!(today.color == early.color, "colour differs");
    assert!(today.depth == early.depth, "depth differs");
    assert_eq!(early.ran, covered);
    assert!(late.ran > early.ran && today.ran > early.ran);
}

/// Where the two ways differ: two cards at one depth bit for bit. Today the
/// first drawn keeps the pixel (`Greater`); at equal depth the last one does.
/// The same for a card at the exact depth of what was drawn before it.
#[cfg(target_vendor = "apple")]
#[test]
fn a_tie_in_depth_goes_to_the_last_card() {
    let Some(ctx) = context() else { return };
    let quads = [quad(-1.0, 1.0, 0.5, 0, [1.0, 0.0, 0.0, 1.0]), quad(-1.0, 1.0, 0.5, 0, [0.0, 1.0, 0.0, 1.0])];
    let today = draw(&ctx, &quads, &[(LEAF, 0..2)]);
    let early = draw(&ctx, &quads, &[(LEAF_DEPTH, 0..2), (LEAF_EQUAL, 0..2)]);
    assert!(today.depth == early.depth);
    let red = |f: &Frame| f.color[..2] != [0, 0];
    assert!(red(&today) && !red(&early), "today {:?} depth first {:?}", &today.color[..8], &early.color[..8]);
    let over_wall = draw(&ctx, &quads, &[(FRONT, 0..1), (LEAF_DEPTH, 1..2), (LEAF_EQUAL, 1..2)]);
    let over_wall_today = draw(&ctx, &quads, &[(FRONT, 0..1), (LEAF, 1..2)]);
    assert!(red(&over_wall_today) && !red(&over_wall));
}

/// What the city's glass shaders write besides colour: the page requests and
/// (`--glass-reproject`) the reflection's distance, which the entry's own depth
/// test already keeps a hidden pane from writing.
#[test]
fn the_glass_shaders_write_only_page_requests_and_the_hit_distance() {
    use crate::{look, pbr_pipeline as p};
    use wgpu::naga::{self, valid::GlobalUse};
    let mask = p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES | p::BIT_MATERIAL_PARALLAX;
    p::with_mask(mask, || {
        for reproject in [false, true] {
            let features = look::ShaderFeatures { glass_rt: true, glass_reproject: reproject, rt_reflect: true, rt_gi: true, ..look::ShaderFeatures::ALL };
            look::with_shader_features(features, || {
                let rt = look::city_shader_source_blend_rt(&crate::rt_scene::city_blend_trace_wgsl(2));
                assert_eq!(rt.contains("if (in.clip.z < textureLoad(lk_glass_depth, g_px, 0))"), reproject);
                for (what, source) in [("blend", look::city_shader_source_blend()), ("blend rt", rt)] {
                    let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
                    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap();
                    let entry = module.entry_points.iter().position(|e| e.name == "fs").expect("glass entry");
                    let written: Vec<&str> = module
                        .global_variables
                        .iter()
                        .filter(|(h, v)| v.binding.is_some() && info.get_entry_point(entry)[*h].intersects(GlobalUse::WRITE | GlobalUse::ATOMIC))
                        .filter_map(|(_, v)| v.name.as_deref())
                        .collect();
                    eprintln!("{what}, reproject {reproject}: writes {written:?}");
                    assert!(written.iter().all(|&n| n == "vt_materials" || n == "lk_glass_hit"), "{written:?}");
                }
            });
        }
    });
}
