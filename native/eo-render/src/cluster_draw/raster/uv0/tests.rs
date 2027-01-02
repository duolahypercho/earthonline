use super::{super::*, *};
use crate::{
    GpuOptions,
    authored::{F_UV0_MAPS, GpuMaterial},
    scene::{GpuObject, Vertex},
};
use shading::Shading;

fn validate(src: &str) -> wgpu::naga::Module {
    use wgpu::naga::{
        front::wgsl,
        valid::{Capabilities, ValidationFlags, Validator},
    };
    let m = wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&m)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    m
}

fn resident() -> GpuMaterial {
    let mut m = GpuMaterial::vertex_colour();
    m.flags = F_UV0_MAPS;
    m.layer = 0;
    m
}

#[test]
fn nanite_uv0_winner_limits_preserve_ordinary_ownership() {
    let mut l = wgpu::Limits::default();
    l.max_storage_buffers_per_shader_stage = 12;
    l.max_buffer_size = BYTES + 512;
    l.max_storage_buffer_binding_size = BYTES + 512;
    assert!(supported(&l, 64, 512));
    assert!(!supported(&l, 64, 516));
    assert!(!supported(&l, 1 << 17, 512));
    l.max_storage_buffers_per_shader_stage = 11;
    assert!(!supported(&l, 64, 512));
    l.max_storage_buffers_per_shader_stage = 12;
    l.max_sampled_textures_per_shader_stage = 2;
    assert!(!supported(&l, 64, 512));
}

#[test]
fn nanite_uv0_winner_paths_validate_with_cutouts_and_bins() {
    use crate::{
        agents::by_kind::tests::reached,
        city_bins::traced_near::tests::{list_source, play},
        look,
    };
    let module = validate(&compute(shading::material_kernel(true)));
    let info = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    let index = module
        .entry_points
        .iter()
        .position(|e| e.name == "mark_faces")
        .unwrap();
    let usage = info.get_entry_point(index);
    let bindings = module
        .global_variables
        .iter()
        .filter(|(i, _)| !usage[*i].is_empty())
        .filter_map(|(_, v)| v.binding.as_ref())
        .map(|b| (b.group, b.binding))
        .collect::<std::collections::BTreeSet<_>>();
    let expected = [0, 1, 2, 3, 4, 5, 6, 9, 11, 13, 14, 15]
        .map(|b| (0, b))
        .into_iter()
        .chain((0..4).map(|b| (1, b)))
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(bindings, expected);
    for cutouts in [false, true] {
        let mut features = play();
        features.uv0_maps = true;
        features.park_aaa = cutouts;
        features.taau = cutouts;
        look::with_shader_features(features, || {
            let city = vertex_source(&look::city_material_source(&[resident()], 0, false));
            for wide in [false, true] {
                let src = visibility(&city, &raster_source(wide)).expect("resident UV0 visibility");
                validate(&src);
                let entry = if wide { "write_visibility" } else { "write_id" };
                assert!(reached(&src, entry).contains("uv0_capture"));
                if !wide {
                    assert!(!reached(&src, "write_z").contains("uv0_capture"));
                }
                assert_eq!(reached(&src, entry).contains("nanite_covered"), cutouts);
            }
            let camera = crate::rt_composite::ensure_rt_gbuf_wgsl(
                look::city_shader_source_class(look::CITY_GENERAL),
                true,
                true,
                true,
            );
            assert!(!reached(&camera, "fs_rtg").contains("nanite_maps"));
            for src in [
                ownership::source(camera.clone()),
                ownership::camera_source(camera),
                ownership::bin_source(list_source(look::CITY_GENERAL, true)),
            ] {
                validate(&src);
                assert!(reached(&src, "fs_rtg").contains("nanite_maps"));
            }
        });
    }
}

// The test-only reference samples the same maps in the same triangle.
// Shader assembly inserts the production UV0 reader and original fallback.
fn probe() -> String {
    let draw = crate::wgsl!("../../../draw.wgsl");
    let material = &draw[draw.find("struct Material {").unwrap()..];
    let material = &material[..material.find("};").unwrap() + 2];
    let src = r#"
const F_UV0_MAPS = 524288u;
const objects = array<u32, 1>(0u);
const CC0_RUN_ON = 1u;
const cc0_mats = array<vec4f, 1>(vec4f(0.,0.,0.,1.));
@group(0) @binding(0) var<storage, read> materials: array<Material>;
@group(0) @binding(1) var kit_albedo: texture_2d_array<f32>;
@group(0) @binding(2) var kit_normal: texture_2d_array<f32>;
@group(0) @binding(3) var kit_orm: texture_2d_array<f32>;
@group(0) @binding(4) var kit_sampler: sampler;
fn cc0_on(bit: u32) -> bool { return materials[0].thin_absorption == 1.; }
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
    out.clip = vec4f(pos, 1.);
    out.object = inst;
    out.material = o;
    out.ft = pos.xy * vec2f(.5,-.5) + .5;
    return out;
}
fn shade(in: VOut) -> vec4<f32> {
    let m = materials[in.material];
    let scan_dx = dpdx(in.ft);
    let scan_dy = dpdy(in.ft);
    let uv0_dx = scan_dx;
    let uv0_dy = scan_dy;
    let uv4k = cc0_mats[in.material * 4u];
    let uv_base = in.ft;
    var alb: vec4f;
    var orm: vec4f;
    var bump: vec3f;
    // ORDINARY
    let color = textureSampleGrad(kit_albedo, kit_sampler, in.ft, 0, scan_dx, scan_dy);
    let properties = textureSampleGrad(kit_orm, kit_sampler, in.ft, 0, scan_dx, scan_dy);
    let normal = textureSampleGrad(kit_normal, kit_sampler, in.ft, 0, scan_dx, scan_dy).xyz * 2. - 1.;
    let same = all(bitcast<vec4u>(color) == bitcast<vec4u>(alb)) &&
        all(bitcast<vec4u>(properties) == bitcast<vec4u>(orm)) &&
        all(bitcast<vec3u>(normal) == bitcast<vec3u>(bump));
    return vec4f(select(2., 1., same));
}
@fragment
fn fs(in: VOut) -> @location(0) u32 {
    return u32(shade(in).x);
}
"#;
    format!("{material}\n{}", src.replace("// ORDINARY", SAMPLES))
}

fn make_maps(ctx: &GpuContext) -> [wgpu::Texture; 3] {
    [0u32, 1, 2].map(|index| {
        let format = if index == 0 {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let t = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 3,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for mip in 0..3 {
            let n = 32 >> mip;
            let bytes: Vec<_> = (0..4 * n * n)
                .map(|i| (i * 19 + (i / n) * 3 + index * 71 + mip * 53) as u8)
                .collect();
            let mut target = t.as_image_copy();
            target.mip_level = mip;
            ctx.queue.write_texture(
                target,
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(n * 4),
                    rows_per_image: Some(n),
                },
                wgpu::Extent3d {
                    width: n,
                    height: n,
                    depth_or_array_layers: 1,
                },
            );
        }
        t
    })
}

#[test]
fn nanite_uv0_winner_exact_gradients_and_map_fallback_gpu() {
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite UV0: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    if !supported(&d.limits(), 1, 4096)
        || !d.features().contains(wgpu::Features::PRIMITIVE_INDEX)
        || !ctx
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
    {
        eprintln!("SKIP Nanite UV0: camera storage unavailable");
        return;
    }
    let maps = make_maps(&ctx);
    let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
        min_filter: wgpu::FilterMode::Linear,
        mag_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let storage = |words: &[u32], extra| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage: Usage::STORAGE | Usage::COPY_DST | extra,
        })
    };
    let slots = [[0u32; 4]];
    let raster = Raster {
        commands: storage(&[0, 3, 1, 0, 0, 0], Usage::INDIRECT),
        first: 4,
        records: storage(slots.as_flattened(), Usage::VERTEX),
        material_words: storage(&material_table(&slots, |_| [1, 0]).unwrap(), Usage::empty()),
        streamed: None,
        slots: Arc::from(slots),
        atomic64: false,
        gpu: OnceLock::new(),
        frame: Mutex::new(None),
    };
    let vb = storage(
        bytemuck::cast_slice(
            &[[-1., -1., 0.5], [3., -1., 0.5], [-1., 3., 0.5]].map(|pos| Vertex {
                pos,
                normal: 0,
                color: 0,
            }),
        ),
        Usage::VERTEX,
    );
    let ib = storage(&[0, 1, 2, 0, 0, 0], Usage::INDEX);
    let args = [3u32, 1, 0, 0, 0];
    let draw = storage(&args, Usage::INDIRECT);
    let template = storage(&args, Usage::COPY_SRC);
    let materials = storage(bytemuck::cast_slice(&[resident()]), Usage::empty());
    let mut totals = [0u32; 64];
    totals[0] = 1;
    totals[2] = 1;
    totals[4] = 1;
    let counters = storage(&totals, Usage::empty());
    let shading = Shading::create(
        d,
        &raster,
        &[GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], 0, 0, 0)],
        &storage(&[2], Usage::empty()),
        &draw,
        &ib,
        &storage(&[0; 64], Usage::empty()),
        &counters,
        3,
        8,
        true,
    )
    .unwrap();
    let owner = &shading.ownership;
    assert_ne!(owner.uv_start, 0);
    shading.bind_camera_maps(d, &maps, &sampler);
    let frag = wgpu::ShaderStages::FRAGMENT;
    let entries = [0, 1, 2, 3, 4].map(|binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: frag,
        count: None,
        ty: match binding {
            0 => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            4 => wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            _ => wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
        },
    });
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    });
    let views = maps.each_ref().map(crate::array_view);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[0, 1, 2, 3, 4].map(|binding| wgpu::BindGroupEntry {
            binding,
            resource: match binding {
                0 => materials.as_entire_binding(),
                4 => wgpu::BindingResource::Sampler(&sampler),
                _ => wgpu::BindingResource::TextureView(&views[binding as usize - 1]),
            },
        }),
    });
    let empty = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let light = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &empty,
        entries: &[],
    });
    let attrs = wgpu::vertex_attr_array![0=>Float32x3];
    let city = probe();
    raster.install(d, &layout, &empty, &city, &attrs);
    assert!(raster.gpu.get().unwrap().uv0);
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(ownership::camera_source(city).into()),
    });
    let pipe_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout), Some(&empty), Some(&owner.layout)],
        immediate_size: 0,
    });
    let format = wgpu::TextureFormat::R32Uint;
    let pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&pipe_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attrs,
            })],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    const W: u32 = 16;
    const H: u32 = 8;
    const PITCH: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    const BODY: u64 = (PITCH * H) as u64;
    let size = wgpu::Extent3d {
        width: W,
        height: H,
        depth_or_array_layers: 1,
    };
    let target = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color = target.create_view(&Default::default());
    let stage = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: BODY + 4 * u64::from(32 + W * H),
        usage: Usage::MAP_READ | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    let foreign = storage(&[CELLS + 1], Usage::COPY_SRC);
    for mode in [
        "resident",
        "gradient",
        "uv",
        "wrong key",
        "material",
        "layer",
        "collision",
        "override",
        "extension",
        "parallax",
        "mask",
        "overflow",
        "repeat",
        "resident",
    ] {
        let mut m = resident();
        let mut bounds = [u32::MAX; 16];
        match mode {
            "override" => m.thin_absorption = 1.,
            "extension" => m.emissive[3] = -1.,
            "parallax" => m.params[3] = -0.1,
            "mask" => m.flags |= crate::authored::F_ALPHA_MASK,
            "overflow" => bounds[0] = 0,
            _ => {}
        }
        ctx.queue
            .write_buffer(&materials, 0, bytemuck::bytes_of(&m));
        ctx.queue
            .write_buffer(&draw, 0, bytemuck::cast_slice(&args));
        ctx.queue
            .write_buffer(&counters, 0, bytemuck::cast_slice(&totals));
        let mut enc = d.create_command_encoder(&Default::default());
        shading.clear_frame(&mut enc, true);
        raster.encode_camera(
            d,
            &mut enc,
            &group,
            |p| p.set_bind_group(1, &light, &[]),
            &vb,
            &ib,
            (W, H),
            None,
            Some(owner),
        );
        let view = raster.view().unwrap();
        shading.prepare_audit(d, &view, true);
        let audit = shading.audit_buffer();
        if mode == "wrong key" {
            enc.clear_buffer(&owner.data, 4 * u64::from(owner.uv_start), Some(4));
        }
        let replace = match mode {
            "material" => Some(4),
            "layer" => Some(8),
            "collision" => Some(PAYLOAD),
            _ => None,
        };
        if let Some(offset) = replace {
            enc.copy_buffer_to_buffer(
                &foreign,
                0,
                &owner.data,
                4 * u64::from(owner.uv_start) + offset,
                4,
            );
        }
        let resolve = |enc: &mut wgpu::CommandEncoder| {
            shading.encode_surfaces(
                d,
                enc,
                &view,
                bounds,
                Some(&vb),
                true,
                None,
                Some(&materials),
            )
        };
        resolve(&mut enc);
        if matches!(mode, "gradient" | "uv") {
            // Change only a saved input after resolving the first sample.
            let offset = if mode == "gradient" { 5 } else { 3 };
            enc.clear_buffer(&owner.data, 4 * u64::from(owner.uv_start + offset), Some(4));
        }
        if mode == "repeat" {
            enc.copy_buffer_to_buffer(&template, 0, &draw, 0, 20);
            resolve(&mut enc);
        }
        let camera = shading.camera();
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.set_bind_group(1, &light, &[]);
            pass.set_bind_group(2, &camera, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed_indirect(&draw, 0);
        }
        enc.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &stage,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(PITCH),
                    rows_per_image: Some(H),
                },
            },
            size,
        );
        enc.copy_buffer_to_buffer(&audit, 0, &stage, BODY, audit.size());
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(&ctx, &stage).unwrap();
        let result: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
        let stamps = &result[BODY as usize / 4..];
        let computed = match mode {
            "resident" | "gradient" | "uv" | "repeat" => W * H,
            "wrong key" | "layer" | "material" | "collision" => W * H - 1,
            _ => 0,
        };
        assert_eq!(stamps[2], (computed << 2) | 3, "{mode}");
        for p in 0..W * H {
            let index = (p / W * PITCH / 4 + p % W) as usize;
            assert_eq!(result[index], 1, "camera mismatch in {mode} pixel {p}");
            let expected = match mode {
                "gradient" | "uv" if p == 0 => 3,
                "wrong key" | "layer" | "material" | "collision" if p == 0 => 2,
                "override" => 2,
                _ if computed > 0 => 1,
                _ => 0,
            };
            let stamp = stamps[16 + p as usize];
            assert_eq!((stamp >> 25) & 3, expected, "{mode} at {p}");
            if mode == "overflow" {
                assert_eq!(stamp, 0);
            } else {
                assert_eq!(stamp & 0x80000080, 0x80000080);
            }
        }
    }
}
