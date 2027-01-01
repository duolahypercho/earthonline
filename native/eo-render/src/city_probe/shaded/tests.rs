use super::*;
use crate::{GpuContext, GpuOptions, cluster_draw::raster::ownership, look, rt_composite};
use wgpu::{naga, util::DeviceExt};

#[test]
fn face_key_budget_honors_attachment_alignment_and_copy_ceiling() {
    let mut limits = wgpu::Limits::default();
    limits.max_color_attachments = 8;
    limits.max_color_attachment_bytes_per_sample = 60;
    for compact in [false, true] {
        let formats: Vec<_> = rt_composite::gbuffer_layout_full(true, true, true, compact, false)
            .into_iter()
            .map(|(_, format)| format)
            .collect();
        assert!(fits(&limits, &formats));
        assert!(!fits(
            &wgpu::Limits {
                max_color_attachments: 7,
                ..limits.clone()
            },
            &formats
        ));
        assert!(!fits(
            &wgpu::Limits {
                max_color_attachment_bytes_per_sample: 59,
                ..limits.clone()
            },
            &formats
        ));
    }
    // HDR, R8Uint, three bytes of padding, R32Uint.
    limits.max_color_attachment_bytes_per_sample = 15;
    assert!(!fits(&limits, &[TextureFormat::R8Uint]));
    assert_eq!(fit_snapshot(100, 100, [16, 8].into_iter()), Some((100, 0)));
    assert_eq!(fit_snapshot(116, 100, [16, 8].into_iter()), Some((100, 1)));
    assert_eq!(fit_snapshot(117, 100, [16, 8].into_iter()), Some((93, 2)));
    assert_eq!(fit_snapshot(125, 100, [16, 8].into_iter()), None);
}

#[test]
fn face_keys_validate_on_real_material_and_vt_reader_variants() {
    use crate::{pbr_pipeline as p, virtual_texture::specialization};
    p::with_mask(p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES, || {
        look::with_shader_features(
            look::ShaderFeatures {
                rt_gi: true,
                rt_reflect: true,
                rt_shadows: false,
                ..look::ShaderFeatures::ALL
            },
            || {
                for class in [
                    look::CITY_GENERAL,
                    look::CITY_STREET,
                    look::CITY_LANDMARK,
                    look::CITY_SPECIAL,
                    look::CITY_GLASS,
                ] {
                    let routed = crate::live_game::owns_camera_faces(class, look::shader_features().park_aaa);
                    let src = rt_composite::ensure_rt_gbuf_wgsl(
                        look::city_shader_source_class(class),
                        true,
                        true,
                        false,
                    );
                    let src = if routed { ownership::class_source(src, class) } else { src };
                    let tagged = source(&src, 6, routed);
                    let module = naga::front::wgsl::parse_str(&tagged).unwrap();
                    let info = naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap();
                    let (_, entry) = module
                        .entry_points
                        .iter()
                        .enumerate()
                        .find(|(_, ep)| ep.name == "fs_rtg")
                        .unwrap();
                    let output = &module.types[entry.function.result.as_ref().unwrap().ty];
                    let naga::TypeInner::Struct { members, .. } = &output.inner else {
                        panic!()
                    };
                    assert_eq!(members.len(), 7);
                    for (slot, member) in members.iter().enumerate() {
                        assert!(
                            matches!(member.binding.as_ref(), Some(naga::Binding::Location { location, .. }) if *location as usize == slot)
                        );
                    }
                    assert!(matches!(
                        module.types[members[6].ty].inner,
                        naga::TypeInner::Scalar(naga::Scalar::U32)
                    ));
                    #[cfg(target_os = "macos")]
                    naga::back::msl::write_string(
                        &module,
                        &info,
                        &naga::back::msl::Options {
                            lang_version: (2, 4),
                            ..Default::default()
                        },
                        &Default::default(),
                    )
                    .expect("Metal translation of early material keys");
                    drop(info);
                    specialization::verify(&source(&specialization::no_feedback(src), 6, routed));
                }
            },
        )
    });
}

// The routed object has two overlapping primitives. The first two pixels
// have exact ties with ordinary surfaces in opposite orders. Then a nearer
// ordinary draw, a material cutout, the second primitive and a missing hit.
#[test]
fn face_keys_follow_color_through_depth_and_cutouts_on_gpu() {
    let options = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&options), None, options) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP material face keys: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    if !d.features().contains(wgpu::Features::PRIMITIVE_INDEX) {
        eprintln!("SKIP material face keys: primitive index unavailable");
        return;
    }
    let src = ownership::source(
        r#"
struct VOut {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(flat) object: u32,
}
@vertex
fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) object: u32) -> VOut {
    let p = array(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.))[vertex % 3u];
    return VOut(vec4f(p, select(0.5, 0.75, object == 3u), 1.), object);
}
struct RtgOut {
    @location(0) color: vec4f,
}
fn rtg_pack(color: vec4f) -> RtgOut {
    var out: RtgOut;
    out.color = color;
    return out;
}
fn shade(in: VOut) -> vec4f {
    if (u32(in.clip.x) == 3u) { discard; }
    return vec4f(f32(in.object + 1u) / 255., 0., 0., 1.);
}
@fragment
fn fs_rtg(in: VOut) -> RtgOut {
    let shaded = shade(in);
    return rtg_pack(shaded);
}
"#
        .to_owned(),
    );
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source(&src, 1, true).into()),
    });
    let color = TextureFormat::Rgba8Unorm;
    let build = || d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_rtg"),
            compilation_options: Default::default(),
            targets: &[Some(color.into()), Some(FORMAT.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let pipeline = build();
    let storage = |data: &[u32]| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let hits = storage(&[256, 0, 256, 0, 256, 0, 256, 0, 257, 0, 0, 0]);
    let owners = storage(&[4, 6, 0, 6, 0, 0, 256, 257]);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(2),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: hits.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: owners.as_entire_binding(),
            },
        ],
    });
    let size = wgpu::Extent3d {
        width: 6,
        height: 1,
        depth_or_array_layers: 1,
    };
    let [hdr, keys, depth] = [color, FORMAT, crate::DEPTH_FORMAT].map(|format| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let colors = [&hdr, &keys].map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &colors,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(2, &group, &[]);
        for (instance, x, width, count) in [(0, 0, 1, 3), (1, 0, 6, 6), (2, 1, 1, 3), (3, 2, 1, 3)]
        {
            pass.set_scissor_rect(x, 0, width, 1);
            pass.draw(0..count, instance..instance + 1);
        }
    }
    let staging = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 512,
        mapped_at_creation: false,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    });
    for (view, offset) in [(&hdr, 0), (&keys, 256)] {
        enc.copy_texture_to_buffer(
            view.texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
            },
            size,
        );
    }
    ctx.queue.submit([enc.finish()]);
    let bytes = crate::read_mapped(&ctx, &staging).unwrap();
    let red: Vec<_> = bytes[..24].chunks_exact(4).map(|c| c[0]).collect();
    assert_eq!(red, [1, 2, 4, 0, 2, 0]);
    let actual: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes[256..280]);
    assert_eq!(actual, [0, 256, 0, 0, 257, 0]);

    // Both lab sides can reuse a face-key texture, never pipeline identity.
    // Give every class of one pass the same tiny shader to isolate handles.
    let classes = |p: &RenderPipeline| ClassPipelines {
        general: p.clone(), street: p.clone(), landmark: p.clone(),
        special: Some(p.clone()), glass: Some(p.clone()),
        general_near: Some(p.clone()), street_near: Some(p.clone()),
    };
    let side = |view: TextureView| {
        let (base, read, writer) = (build(), build(), build());
        let builder = Builder::empty();
        for p in [&base, &read, &writer] {
            builder.register(p, &build);
        }
        let rt = classes(&base);
        let vt = crate::virtual_texture::split::Pipelines {
            read: classes(&read),
            feedback: Some(classes(&writer)),
            combined_special: false,
        };
        let split = crate::virtual_texture::split::Active::new(&rt, vt).unwrap();
        let pairs = builder.finish(d, Some(view)).unwrap();
        (rt, split, pairs)
    };
    let (rt, split, pairs) = side(keys.clone());
    let (other_rt, other_split, other_pairs) = side(pairs.target());
    assert!(other_pairs.owns(keys.texture()));
    assert!(pairs.covers(&rt, Some(&split)));
    assert!(!pairs.covers(&other_rt, Some(&split)));
    assert!(!pairs.covers(&rt, Some(&other_split)));
    assert!(other_pairs.covers(&other_rt, Some(&other_split)));
    assert!(!other_pairs.covers(&rt, Some(&split)));
    assert!(split.matches_classes(&rt) && !split.matches_classes(&other_rt));

    // An explicit Metal fallback uses exactly the combined original once,
    // including its material, mask, attachment and page-vote behavior. The
    // other lanes retain their own split handles and truthful submission mask.
    use crate::virtual_texture::split as vt;
    assert!(vt::status(None)["special_fallback"].is_null());
    assert!(vt::status(Some(&split))["special_fallback"].is_null());
    let word = 24u64 * 4;
    let (normal, vote) = split.pipelines.pair(&rt, vt::PARTIAL, word);
    assert_eq!(normal, split.pipelines.read.special.as_ref().unwrap());
    assert_eq!(vote, split.pipelines.feedback.as_ref().unwrap().special.as_ref());
    assert!(vote.is_some());
    let make = |fallback: bool, missing_glass: bool| {
        let mut writer = classes(&split.pipelines.feedback.as_ref().unwrap().general);
        writer.special = None;
        if missing_glass { writer.glass = None; }
        vt::Active::new(&rt, vt::Pipelines {
            read: classes(&split.pipelines.read.general),
            feedback: Some(writer),
            combined_special: fallback,
        })
    };
    assert!(make(false, false).is_none(), "unknown missing writer");
    assert!(make(true, true).is_none(), "another writer missing");
    let fallback = make(true, false).unwrap();
    for counter in [0, 28, 20, 30, 22, 24, 26] {
        let offset = counter * 4;
        let (base, none) = fallback.pipelines.pair(&rt, 0, offset);
        assert!(none.is_none());
        let routed = fallback.pipelines.pair(&rt, vt::PARTIAL, offset);
        if offset == word {
            assert_eq!(routed, (rt.special.as_ref().unwrap(), None));
            assert_eq!(routed.0, base);
        } else {
            assert_eq!(routed, split.pipelines.pair(&rt, vt::PARTIAL, offset));
        }
        if routed.1.is_some() { fallback.record(offset); }
    }
    let report = vt::status(Some(&fallback));
    assert_eq!(report["compiled"], true);
    assert!(report["special_fallback"].as_str().unwrap().contains("Metal"));
    assert_eq!(report["last_encode_writer_mask"], vt::PARTIAL & !(1u8 << vt::lane(24)));
    assert_eq!(report["writer_lists_encoded"], serde_json::json!([1, 1, 1, 0, 1, 0, 1]));
    fallback.begin_frame();
    assert_eq!(vt::status(Some(&fallback))["last_encode_writer_mask"], 0);
}
