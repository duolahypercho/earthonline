//! The final DI pass reuses the current scene only on surfaces missed by
//! the half-rate grid. Check both final entry points and the actual output.
use super::*;
use crate::look::{ShaderFeatures, with_shader_features};

#[test]
fn direct_edge_samples_validate_current_frame_bindings() {
    use wgpu::naga;
    for (base, sky) in [(ShaderFeatures::NONE, false), (ShaderFeatures::ALL, true)] {
        with_shader_features(
            ShaderFeatures {
                restir_di: true,
                source_lighting: sky,
                ..base
            },
            || {
                for src in [
                    identity_source(false, false, false, false, ""),
                    identity_source(true, false, false, true, ""),
                    identity_source(true, true, true, true, ""),
                    penumbra::source(penumbra::Mode {
                        fresh: true,
                        history: true,
                        tube: false,
                        top: true,
                    }),
                ] {
                    let code = with_edge_samples(sky_window(src, sky));
                    let module = naga::front::wgsl::parse_str(&code)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
                    let info = naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
                    for (i, entry) in module.entry_points.iter().enumerate() {
                        if !matches!(entry.name.as_str(), "restir_bilateral" | "restir_history_resolve") {
                            continue;
                        }
                        for name in ["rdi_depth", "rdi_gb_n", "rdi_gb_b", "rt_acc", "rdi_rad_out"] {
                            let (h, _) = module
                                .global_variables
                                .iter()
                                .find(|(_, v)| v.name.as_deref() == Some(name))
                                .unwrap();
                            assert!(
                                !info.get_entry_point(i)[h].is_empty(),
                                "{} missing {name}",
                                entry.name
                            );
                        }
                    }
                }
            },
        );
    }
}

#[test]
#[ignore = "requires a native inline ray-query GPU"]
fn direct_edge_samples_missed_receivers_and_covered_dark_gpu() {
    let features = ShaderFeatures {
        restir_di: true,
        ..ShaderFeatures::NONE
    };
    with_shader_features(features, edge_grid);
}

fn edge_grid() {
    use crate::rt_scene::exact_tests::visibility::{Scene, scene_lit};
    use wgpu::util::DeviceExt;
    let ctx = crate::rt_scene::test_context().expect("a ray-query GPU adapter is required");
    // A 5x5 active viewport in a larger allocation. Looking along +Z,
    // the opaque wall at -1 blocks rays to the left of X = -4. The lamp
    // ends at 0, before any geometry beyond the opening.
    let eye = [-4., 1., -3., 0.];
    let mut look = vec![0f32; crate::look::LOOK_UNIFORM_BYTES / 4];
    let fwd = crate::look::SAMPLE_FORWARD as usize / 4;
    let inv = crate::look::SAMPLE_INV_VP as usize / 4;
    look[fwd - 4..fwd].copy_from_slice(&eye);
    look[fwd + 2] = 1.;
    look[inv..inv + 16].copy_from_slice(&glam::Mat4::IDENTITY.to_cols_array());
    let lamp = crate::sky::GpuLight {
        pos: [-4., 1., 0.],
        intensity: 8.,
        color: [1., 0.5, 0.25],
        range: 20.,
        dir: [0., 0., -1.],
        cos_outer: 0.,
        cos_inner: 0.5,
        kind: 2,
        ..Default::default()
    };
    let Scene { ctx, scene, bg } = scene_lit(ctx, &[bytemuck::cast(lamp)], &look, false);
    let (d, q) = (&ctx.device, &ctx.queue);
    let di = RestirDi::new_with_sky(d, 7, 7, &scene, None);
    let vp = glam::Mat4::IDENTITY.to_cols_array_2d();
    let params = RestirUniform {
        cur_vp: vp,
        prev_vp: vp,
        cam_pos_valid: eye,
        size: [2, 2, 5, 5],
        params: [1, M_INIT, MAX_TEMPORAL_M, SPATIAL_NEIGHBORS],
        tuning: [SPATIAL_RADIUS_PX, DEPTH_REL_TOL, NORMAL_DOT_MIN, NORMAL_BIAS_M],
    };
    q.write_buffer(&di.uniform_buf, 0, bytemuck::bytes_of(&params));
    let desc = wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 7,
            height: 7,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    };
    let image = |pixels: &[[u8; 4]]| {
        d.create_texture_with_data(
            q,
            &desc,
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(pixels),
        )
        .create_view(&Default::default())
    };
    let depth = d
        .create_texture(&wgpu::TextureDescriptor {
            format: wgpu::TextureFormat::Depth32Float,
            usage: desc.usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
            ..desc.clone()
        })
        .create_view(&Default::default());
    let mut normals = [[128, 128, 255, 170]; 49];
    for (x, y) in [(0, 0), (2, 0), (0, 2), (2, 2), (1, 0)] {
        normals[y * 7 + x][2] = 0; // anchors and a covered dark neighbour
    }
    normals[0][3] = 0; // early return at the anchor must not drop its neighbours
    normals[3][3] = 255;
    normals[2 * 7 + 1][3] = 0;
    normals[3 * 7 + 3][3] = 85; // opaque walker
    let mut gain = [[255; 4]; 49];
    gain[2 * 7 + 3] = [0, 0, 0, 255];
    let (b, n) = (image(&gain), image(&normals));
    use wgpu::BindingResource::TextureView as T;
    let be = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let mut entries = vec![
        be(0, di.uniform_buf.as_entire_binding()),
        be(1, T(&depth)),
        be(2, T(&b)),
        be(3, T(&b)),
        be(4, T(&n)),
    ];
    if let Some(order) = &di.light_identity {
        entries.push(be(5, order.indices.as_entire_binding()));
    }
    let frame = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &di.bgl_frame,
        entries: &entries,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                stencil_ops: None,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.),
                    store: wgpu::StoreOp::Store,
                }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &bg, &[]);
        pass.set_bind_group(1, &frame, &[]);
        if let Some(order) = &di.light_identity {
            pass.set_pipeline(&order.pipe);
            pass.set_bind_group(2, &di.targets.bg_initial[0], &[]);
            pass.dispatch_workgroups(16, 1, 1);
        }
        for (pipe, targets) in [
            (&di.pipe_initial, &di.targets.bg_initial),
            (&di.pipe_temporal, &di.targets.bg_temporal),
            (&di.pipe_spatial, &di.targets.bg_spatial),
            (&di.pipe_bilateral, &di.targets.bg_bilateral),
        ] {
            pass.set_pipeline(pipe);
            pass.set_bind_group(2, &targets[0], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }
    let dst = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 7 * 256,
        mapped_at_creation: false,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    });
    let result = di.view().texture();
    assert_eq!((result.width(), result.height()), (7, 7));
    enc.copy_texture_to_buffer(
        result.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &dst,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        result.size(),
    );
    q.submit([enc.finish()]);
    let bytes = crate::read_mapped(&ctx, &dst).unwrap();
    let sample = |x: usize, y: usize| {
        let slot = |v: usize| v / 2 + (v % 2) * 3;
        let start = slot(y) * 256 + slot(x) * 8;
        bytemuck::pod_read_unaligned::<[u16; 4]>(&bytes[start..start + 8]).map(crate::scene_light::f16_to_f32)
    };
    for (x, y) in [(0, 0), (1, 0), (3, 0), (1, 2), (3, 2)] {
        assert_eq!(sample(x, y), [0.; 4], "unexpected recovery at {x},{y}");
    }
    assert_eq!(sample(1, 1), [0., 0., 0., 1.], "occluder missed");
    for (x, y) in [(3, 1), (3, 3), (4, 1), (3, 4), (4, 4)] {
        let row = sample(x, y);
        let d = Vec3::new(0.4 * (2. - x as f32), 0.4 * (y as f32 - 2.), 2.);
        let nl = Vec3::new(1., 1., 255.).normalize().dot(d.normalize());
        let expected = 8. * nl * (1. - (d.length() / 20.).powi(4)).powi(2) / d.length_squared();
        assert_eq!(row[3], 1., "missing response at {x},{y}");
        for (got, ratio) in row.into_iter().zip([1., 0.5, 0.25]) {
            assert!(
                (got / (expected * ratio) - 1.).abs() < 0.002,
                "pixel {x},{y} returned {row:?}, expected red {expected}"
            );
        }
    }
}
