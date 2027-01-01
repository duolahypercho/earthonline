mod motion;

use super::super::*;
use crate::{
    authored::{F_ALPHA_MASK, F_UV0_MAPS, GpuMaterial},
    scene::Vertex,
};

#[test]
fn nanite_cutout_city_visibility_validates_in_both_atomic_modes() {
    let mut m = GpuMaterial::vertex_colour();
    m.flags = F_UV0_MAPS | F_ALPHA_MASK;
    m.base[3] = 0.5;
    m.layer = 0;
    let mut features = crate::look::shader_features();
    features.park_aaa = true;
    use crate::{pbr_pipeline as p, virtual_texture as vt};
    for mask in [
        0,
        p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY | p::BIT_TAG_MATERIALS,
    ] {
        p::with_mask(mask, || {
            vt::with_shared_city_test(|| {
                assert_eq!(vt::enabled(), mask != 0);
                validate_city_cutout(features, m);
            })
        });
    }
}

fn validate_city_cutout(features: crate::look::ShaderFeatures, m: GpuMaterial) {
    let city = crate::look::with_shader_features(features, || {
        vertex_source(&crate::look::city_material_source(&[m], 0, false))
    });
    for wide in [false, true] {
        let src = super::source(&city, &raster_source(wide)).unwrap();
        let module = wgpu::naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap();
    }
}

// Feed a real alpha texture through the same visibility shader as the city.
// These two oversized triangles cover the full viewport at different depths.
const VS: &str = r#"
const F_UV0_MAPS = 524288u;
const F_ALPHA_MASK = 1048576u;
const CC0_RUN_ON = 1u;
const objects = array<u32, 2>(0u, 1u);
struct Material { flags: u32, base: vec4f, layer: i32 }
const materials = array<Material, 2>(
    Material(0u, vec4f(1.), 0),
    Material(F_UV0_MAPS | F_ALPHA_MASK, vec4f(.5), 0)
);
const cc0_mats = array<vec4f, 8>();
fn cc0_on(bit:u32) -> bool { return false; }
fn cc0_sample_albedo(uv:vec2f, layer:i32, dx:vec2f, dy:vec2f) -> vec4f { return vec4f(0.); }
@group(0) @binding(0) var kit_albedo: texture_2d_array<f32>;
@group(0) @binding(1) var kit_sampler: sampler;
struct VOut {
    @builtin(position) clip: vec4f,
    @location(3) @interpolate(flat) material: u32,
    @location(4) @interpolate(flat) object: u32,
    @location(7) ft: vec2f,
}
@vertex
fn vs(@location(0) pos: vec3f, @builtin(instance_index) inst: u32,) -> VOut {
    let o = objects[inst];
    var out: VOut;
    out.clip = vec4f(pos.xy, select(.25, .75, o == 1u), 1.);
    out.object = inst;
    out.material = o;
    out.ft = pos.xy * vec2f(.5, -.5) + .5;
    return out;
}
fn ordinary_mask(in: VOut, scan_dx: vec2f, m: Material, alb: vec4f) -> bool {
    let uv0_dx = scan_dx;
    let uv4k = cc0_mats[in.material * 4u];
    let park_aaa_discard = alb.a < m.base.a;
    return park_aaa_discard;
}
"#;

#[test]
fn nanite_cutout_holes_show_underlying_surface_and_follow_texture_updates_gpu() {
    let opts = crate::GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite cutout: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    if !d.features().contains(wgpu::Features::PRIMITIVE_INDEX)
        || !ctx
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
    {
        eprintln!("SKIP Nanite cutout: hardware visibility unavailable");
        return;
    }
    for wide in [false, true] {
        if wide && !d.features().contains(ATOMIC64) {
            continue;
        }
        check(&ctx, wide, false);
        if d.limits().max_storage_buffers_per_shader_stage >= 11 {
            check(&ctx, wide, true);
        } else {
            eprintln!("SKIP Nanite quad: camera storage slots unavailable");
        }
    }
}

// Unlike the control below, build a real two-triangle mask through the camera
// cook and registration. Only the tiny test projection and commands are fixed.
fn single_quad(ctx: &GpuContext, wide: bool) -> (Raster, Vec<Vertex>, Vec<u32>) {
    use crate::scene::{GpuObject, ObjectKind};
    let mut m = GpuMaterial::vertex_colour();
    m.flags = F_UV0_MAPS | F_ALPHA_MASK;
    m.base[3] = 0.5;
    m.layer = 0;
    let materials = [GpuMaterial::vertex_colour(), m];
    let mut objects = [
        GpuObject::new(ObjectKind::Model, [-1.; 3], [18.; 3], 0, 12, 0),
        GpuObject::new(ObjectKind::Model, [-1.; 3], [1.; 3], 12, 6, 0),
    ];
    objects[1].material = 1;
    let mut vertices = Vec::new();
    // Opaque backing triangle and three disjoint off-screen triangles.
    for x in [-1., 4., 9., 14.] {
        for pos in [[x, -1., 0.], [x + 4., -1., 0.], [x, 3., 0.]] {
            vertices.push(Vertex {
                pos,
                normal: 0,
                color: 0,
            });
        }
    }
    for [x, y] in [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]] {
        vertices.push(Vertex {
            pos: [x, y, 0.],
            normal: 0,
            color: crate::authored::pack_uv0_f16([0.5 + x * 0.5, 0.5 - y * 0.5]),
        });
    }
    let mut indices: Vec<u32> = (0..12).collect();
    indices.extend([12, 13, 14, 12, 14, 15]);
    let mesh = crate::cluster_geometry::cook_camera_material_pages(
        &vertices,
        &indices,
        &objects,
        &[0, 1],
        None,
        &[1],
        true,
        &materials,
    )
    .unwrap();
    assert_eq!(mesh.object_ids, [0, 1]);
    assert_eq!(mesh.clusters.len(), 2);
    assert_eq!(mesh.clusters[1].coarse_count, 6);
    assert_eq!(mesh.coarse_indices, [0, 3, 6, 9, 0, 3]);
    let init = RendererInit {
        vertices: &vertices,
        indices: &indices,
        objects: &objects,
        extra_vertices: 0,
        extra_indices: 0,
        materials: &materials,
        groups: &[],
        hlod_enter_m: 0.,
        hlod_exit_m: 0.,
        kit_layers: 1,
        kit_res: 32,
        color_format: wgpu::TextureFormat::Rgba8Unorm,
        sample_count: 1,
        multiplier: 1,
        debug_ids: false,
        blend_first_object: 2,
    };
    let mut features = crate::look::shader_features();
    features.park_aaa = true;
    let mut raster = crate::look::with_shader_features(features, || {
        Raster::new(ctx, &init, &mesh.clusters, 2, true).unwrap()
    });
    assert_eq!(raster.slots.as_ref(), &[[0, 0, 0, 0], [1, 1, 1, 0]]);
    raster.atomic64 = wide;
    let commands = [12u32, 1, 0, 0, 0, 6, 1, 12, 0, 1];
    ctx.queue.write_buffer(
        &raster.commands,
        raster.first,
        bytemuck::cast_slice(&commands),
    );
    (raster, vertices, indices)
}

fn check(ctx: &GpuContext, wide: bool, quad: bool) {
    const W: u32 = 32;
    const H: u32 = 8;
    const N: u64 = W as u64 * H as u64 * 8;
    let d = &ctx.device;
    let size = wgpu::Extent3d {
        width: W,
        height: H,
        depth_or_array_layers: 1,
    };
    let texture = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let tex = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let sampler = d.create_sampler(&Default::default());
    let binding = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        ty,
        visibility: wgpu::ShaderStages::FRAGMENT,
        count: None,
    };
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            binding(
                0,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
            ),
            binding(
                1,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
        ],
    });
    let draw = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&tex),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    let lighting = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let empty = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &lighting,
        entries: &[],
    });
    let upload = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let (raster, vertices, indices) = if quad {
        single_quad(ctx, wide)
    } else {
        let slots = [[0, 0, 0, 0], [1, 1, 1, 0]];
        let materials = material_table(&slots, |_| [1, 0]).unwrap();
        let commands = [0u32, 1, 3, 1, 0, 0, 0, 3, 1, 0, 0, 1];
        let raster = Raster {
            commands: upload(
                bytemuck::cast_slice(&commands),
                Usage::INDIRECT | Usage::STORAGE,
            ),
            first: 8,
            records: upload(bytemuck::cast_slice(&slots), Usage::VERTEX | Usage::STORAGE),
            material_words: upload(bytemuck::cast_slice(&materials), Usage::STORAGE),
            streamed: None,
            slots: Arc::from(slots),
            atomic64: wide,
            gpu: OnceLock::new(),
            frame: Mutex::new(None),
        };
        let vertices = [[-1., -1., 0.], [3., -1., 0.], [-1., 3., 0.]].map(|pos| Vertex {
            pos,
            normal: 0,
            color: 0,
        });
        (raster, vertices.to_vec(), vec![0u32, 1, 2])
    };
    raster.install(
        d,
        &layout,
        &lighting,
        VS,
        &wgpu::vertex_attr_array![0 => Float32x3],
    );
    let vb = upload(bytemuck::cast_slice(&vertices), Usage::VERTEX);
    let ib = upload(bytemuck::cast_slice(&indices), Usage::INDEX);
    let stage = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 3 * N,
        usage: Usage::MAP_READ | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    for reverse in [false, true] {
        let solid = |x: u32, y: u32| ((6..25).contains(&x) && (1..6).contains(&y)) == reverse;
        let texels: Vec<[u8; 4]> = (0..W * H)
            .map(|i| [0, 0, 0, if solid(i % W, i / W) { 128 } else { 127 }])
            .collect();
        ctx.queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(W * 4),
                rows_per_image: Some(H),
            },
            size,
        );
        let mut enc = d.create_command_encoder(&Default::default());
        raster.encode_with(
            d,
            &mut enc,
            &draw,
            |p| p.set_bind_group(1, &empty, &[]),
            &vb,
            &ib,
            (W, H),
        );
        let view = raster.view().unwrap();
        enc.copy_buffer_to_buffer(&view.pixels, 0, &stage, 0, N);
        for (texture, aspect, offset) in [
            (&view.ids, wgpu::TextureAspect::All, N),
            (&view.depth, wgpu::TextureAspect::DepthOnly, 2 * N),
        ] {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    aspect,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &stage,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset,
                        bytes_per_row: Some(W * 8),
                        rows_per_image: Some(H),
                    },
                },
                size,
            );
        }
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(ctx, &stage).unwrap();
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
        for i in 0..W * H {
            let id = u32::from(solid(i % W, i / W));
            let z = if id == 1 { 0.75f32 } else { 0.25 };
            let raw = (i * 2) as usize;
            let ids = raw + N as usize / 4;
            let depth = 2 * N as usize / 4 + ((i / W) * W * 2 + i % W) as usize;
            let upper = (2 * (i % W) + 1) * H + (2 * (i / W) + 1) * W < 2 * W * H;
            let triangle = u32::from(quad && id == 1 && upper);
            assert_eq!(
                &words[raw..raw + 2],
                &visibility::pack(id, triangle, z).unwrap(),
                "pixel {i}"
            );
            assert_eq!(&words[ids..ids + 2], &[id, id], "IDs {i}");
            assert_eq!(words[depth], z.to_bits(), "depth {i}");
        }
    }
    if quad {
        motion::check(ctx, wide, &layout, &lighting, &draw, &empty, &stage);
    }
}
