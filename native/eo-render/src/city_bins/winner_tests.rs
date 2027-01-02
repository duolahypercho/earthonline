//! Use the real bin vertex fetch, face filter and final paint shader in
//! one small render pass. The bin order differs from the source draw.
use super::*;
use crate::{GpuContext, GpuOptions};
use wgpu::util::DeviceExt;

fn shader() -> String {
    let city = r#"
struct Material { flags: u32, emissive: vec4f }
var<private> materials: array<Material, 1>;
struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(1) color: vec3f,
    @location(3) @interpolate(flat) material: u32,
    @location(4) @interpolate(flat) object: u32,
}
@vertex
fn vs(
    @location(0) pos_in: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
    @builtin(instance_index) inst: u32,
    @builtin(vertex_index) vidx: u32,
) -> VOut {
    var out: VOut;
    out.clip = vec4f(pos_in, 1.);
    out.color = color.rgb;
    out.object = inst;
    return out;
}
fn shade(in: VOut) -> vec4<f32> {
    var vcol = in.color;
    if (in.object == 0u) {
        vcol = pow(in.color, vec3<f32>(2.2));
    }
    return vec4f(vcol, 1.);
}
struct RtgOut { @location(0) rgba: vec4f }
@fragment
fn fs_rtg(in: VOut) -> RtgOut {
    return RtgOut(shade(in));
}
"#;
    ownership::bin_source(source(city.into()))
}

#[test]
fn nanite_binned_material_shader_validates() {
    crate::cache_visibility_test::validate(&shader());
}

#[test]
fn nanite_binned_material_follows_real_general_and_landmark_shaders() {
    use crate::city_bins::traced_near::tests::{list_source, play};
    use wgpu::naga::{self, valid::GlobalUse};
    look::with_shader_features(play(), || {
        let general = list_source(look::CITY_GENERAL, true);
        let known = Known {
            kind: crate::scene::ObjectKind::Kit as u32,
            record: 0,
        };
        let kit = signature::source(&general, known, &[GpuMaterial::vertex_colour()]);
        let near = old_light::near_source(&kit, true).expect("near kit");
        for bin in [general, kit, near, list_source(look::CITY_LANDMARK, false)] {
            let src = ownership::bin_source(bin);
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            let entry = |name: &str| {
                module
                    .entry_points
                    .iter()
                    .position(|e| e.name == name)
                    .unwrap()
            };
            let material = info.get_entry_point(entry("fs_rtg"));
            let depth = info.get_entry_point(entry("fs_solid"));
            for binding in [0, 1, 2] {
                let (var, _) = module
                    .global_variables
                    .iter()
                    .find(|(_, v)| {
                        v.binding
                            .is_some_and(|b| b.group == 3 && b.binding == binding)
                    })
                    .unwrap();
                assert!(depth[var].is_empty());
                if binding == 2 {
                    assert!(material[var].intersects(GlobalUse::WRITE | GlobalUse::ATOMIC));
                } else {
                    assert!(material[var].contains(GlobalUse::READ));
                }
            }
        }
    });
}

#[test]
fn nanite_binned_material_stamps_only_the_matching_source_face_gpu() {
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP city-bin material: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    if d.limits().max_bind_groups < 4
        || d.limits().max_inter_stage_shader_variables < 16
        || !ctx
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
    {
        eprintln!("SKIP city-bin material: camera ownership unsupported");
        return;
    }
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(shader().into()),
    });
    let color = wgpu::TextureFormat::Rgba8Unorm;
    let pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_bin"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_rtg"),
            compilation_options: Default::default(),
            targets: &[Some(color.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    const N: usize = 8;
    let size = wgpu::Extent3d {
        width: N as u32,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = |format, usage| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let ids = texture(
        wgpu::TextureFormat::Rg32Uint,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    let target = texture(
        color,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    );
    // One real kit, stale compacted face, hidden, ordinary, retained,
    // tiny, another object and background. Source triangles are 3 and 2.
    let keys = [
        [1u32, 3],
        [1, 3],
        [1, 2],
        [3, 0],
        [2, 2],
        [2, 2],
        [4, 2],
        [0, 0],
    ];
    ctx.queue.write_texture(
        ids.as_image_copy(),
        bytemuck::cast_slice(&keys),
        wgpu::TexelCopyBufferLayout::default(),
        size,
    );
    let storage = |data: &[u32]| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage: Usage::STORAGE | Usage::COPY_SRC,
        })
    };
    let bind = |group, resources: &[wgpu::BindingResource<'_>]| {
        let entries: Vec<_> = resources
            .iter()
            .enumerate()
            .map(|(i, r)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: r.clone(),
            })
            .collect();
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(group),
            entries: &entries,
        })
    };
    let entries = storage(&[0, 3, 0, 0, 1, 2, 0, 0, 2, 0, 0, 0]);
    let indices = storage(&[0, 1, 2]);
    let vertices = storage(
        &[[-1f32, -1.], [3., -1.], [-1., 3.]]
            .map(|[x, y]| [x.to_bits(), y.to_bits(), 0, 0, 0xff00_00ff])
            .concat(),
    );
    let view = ids.create_view(&Default::default());
    let bins = bind(
        2,
        &[
            wgpu::BindingResource::TextureView(&view),
            entries.as_entire_binding(),
            indices.as_entire_binding(),
            vertices.as_entire_binding(),
        ],
    );
    let mut table = [0u32; 16 + 8 + 257];
    table[..12].copy_from_slice(&[3, N as u32, 5, 9, 0, 0, 0, 0, 257, 0, 0, 515]);
    // Slot zero, face one. Exact channel cache for pure red.
    table[20] = 2;
    table[24] = 0x8000_0000;
    table[24 + 255] = 0x8000_0000 | 1f32.to_bits();
    table[24 + 256] = 0x8000_0001;
    let owners = storage(&table);
    let hits = storage(
        &[257, 256, 257, 257, 515, 515, 515, 257]
            .map(|x| [x, 0])
            .concat(),
    );
    let mut words = [0u32; 16 + N + 16];
    words[16..16 + N].copy_from_slice(&[
        257,
        256,
        257,
        257,
        515 | 0x4000_0000,
        515 | 0x6000_0000,
        515,
        257,
    ]);
    let draw = |x: u32, width: u32| {
        let audit = storage(&words);
        let camera = bind(
            3,
            &[
                hits.as_entire_binding(),
                owners.as_entire_binding(),
                audit.as_entire_binding(),
            ],
        );
        let stage = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256 + audit.size(),
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let output = target.create_view(&Default::default());
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output,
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
            pass.set_bind_group(2, &bins, &[]);
            pass.set_bind_group(3, &camera, &[]);
            pass.set_scissor_rect(x, 0, width, 1);
            pass.draw(0..9, 0..1);
        }
        enc.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &stage,
                layout: wgpu::TexelCopyBufferLayout::default(),
            },
            size,
        );
        enc.copy_buffer_to_buffer(&audit, 0, &stage, 256, audit.size());
        ctx.queue.submit([enc.finish()]);
        crate::read_mapped(&ctx, &stage).unwrap()
    };
    // Draw the same lists with only the stale face or the ordinary object
    // exposed. Neither proves a camera material audit, even with kit stamps.
    for x in [1, 3] {
        let bytes = draw(x, 1);
        let result = bytemuck::cast_slice::<u8, u32>(&bytes[256..]);
        assert_eq!(result[0], 0, "unmeasured at pixel {x}");
    }
    // Both the retained and the tiny owner establish measured zero kit
    // calls. No stale entries or returns can carry over between draws.
    for (x, offset) in [(4, 0), (5, 8)] {
        let bytes = draw(x, 1);
        let result = bytemuck::cast_slice::<u8, u32>(&bytes[256..]);
        assert_eq!(&result[..16], &[0; 16], "no kit writes at pixel {x}");
        let start = 16 + N + offset;
        assert_eq!(&result[start + 1..start + 5], &[1, 1, 0, 0]);
        // Place the real entry/return counters in a one-pixel comparison.
        // The production host decoder must distinguish this from no draw.
        let mut stats = crate::cluster_draw::NaniteStats::default();
        stats.cutout_measured = 1;
        stats.kit_audit_measured = result[0];
        let mut w = [0; 96];
        w[..5].copy_from_slice(&[1, 1, 0, 1, 1]);
        let path = 32 + offset * 2;
        w[if offset == 0 { 16 } else { 13 }] = 1;
        w[path] = 1;
        w[path + 1..path + 8].copy_from_slice(&result[start + 1..start + 8]);
        w[path + 8] = 1;
        w[path + 11] = u32::from(result[16 + x as usize] & 0x8000_0080 == 0x8000_0080);
        w[64] = 1;
        w[72] = 1;
        let bin = if offset == 0 { 82 } else { 88 };
        w[bin] = 1;
        w[bin + 3] = w[path + 11];
        let report = stats.zero_kit_report(&w).expect("measured non-kit call");
        assert_eq!(report["material"]["entered"], 0);
        assert_eq!(report["material"]["completed"], 0);
        assert_eq!(report["material"]["zero_from_non_kit"], true);
        w[path + 11] = 0;
        assert!(stats.zero_kit_report(&w).is_none());
    }
    let bytes = draw(0, N as u32);
    let red = 0xff00_00ffu32;
    assert_eq!(
        bytemuck::cast_slice::<u8, u32>(&bytes[..N * 4]),
        &[red, red, 0, red, red, red, 0, 0]
    );
    let result = bytemuck::cast_slice::<u8, u32>(&bytes[256..]);
    assert_eq!(&result[6..9], &[1, 1, 0], "one kit entry and return");
    assert_eq!(
        (result[3], result[12], result[13]),
        (1, 1, 0),
        "one exact kit lookup"
    );
    assert_eq!(&result[11..16], &[0, 1, 0, 0, 0]);
    for i in [0, 4, 5] {
        words[16 + i] |= 0x8000_0080;
    }
    assert_eq!(&result[16..16 + N], &words[16..16 + N]);
    for i in [16 + N, 16 + N + 8] {
        assert_eq!(
            &result[i + 1..i + 5],
            &[1, 1, 0, 0],
            "one non-kit entry and return"
        );
    }
}
