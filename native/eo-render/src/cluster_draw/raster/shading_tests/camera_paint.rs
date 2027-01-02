//! Native camera, city material shader and final color attachment. Two
//! paints share a slot, a textured kit occupies another, a gradient must
//! stay interpolated, signs carry UVs instead of paint in RGB, and an
//! ordinary draw has no visibility slot.
use crate::{
    CityClasses, DEPTH_FORMAT, GpuContext, GpuOptions, KitUpload, Renderer, RendererInit,
    authored::{F_TEXTURED, GpuMaterial},
    camera::Camera,
    cluster_geometry,
    look::LookOptions,
    read_mapped,
    scene::{GpuObject, ObjectKind, Vertex},
};
use eo_kit::clutter::LetterCode;
use glam::Vec3;

#[test]
fn nanite_shading_mixed_camera_paint_matches_ordinary_color_and_depth_gpu() {
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite camera paint: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    if d.limits().max_storage_buffers_per_shader_stage < 11
        || !d.features().contains(wgpu::Features::PRIMITIVE_INDEX)
        || !ctx
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
    {
        eprintln!("SKIP Nanite camera paint: visibility unsupported");
        return;
    }

    const W: u32 = 256;
    const H: u32 = 128;
    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut objects = Vec::new();
    for (x, colors, material) in [
        (-3.7, [0x0000ff, 0x00ff00], 0),
        (-2.2, [0xff0000, 0xff0000], 1),
        (-0.7, [0xff00ff, 0xff00ff], 0),
        (0.8, [0, 0], 0),
        (0.8, [0, 0], 0),
        (2.3, [0x00ffff, 0x00ffff], 0),
    ] {
        let (bottom, top) = match objects.len() {
            3 => (0.5, 1.45),
            4 => (1.55, 2.5),
            _ => (0.5, 2.5),
        };
        let mut o = GpuObject::new(
            ObjectKind::Kit,
            [x, bottom, 0.],
            [x + 1.4, top, 0.],
            indices.len() as u32,
            12,
            vertices.len() as i32,
        );
        o.material = material;
        objects.push(o);
        for (i, color) in colors.into_iter().enumerate() {
            let l = x + i as f32 * 0.7;
            let r = l + 0.7;
            let corners = [[l, bottom, 0.], [r, bottom, 0.], [r, top, 0.], [l, top, 0.]];
            if matches!(objects.len(), 4 | 5) {
                // Pack the same glyph coordinates over two different fields,
                // exactly as the native kit uploader packs a lettered face.
                let sign = LetterCode {
                    cell: 0,
                    mode: 0,
                    query: 0,
                    ink: 0,
                    // The lower fields need exact division. The upper
                    // fields can use the shared byte cache without drift.
                    field: if objects.len() == 4 { [0, 8][i] } else { [10, 11][i] },
                    emblem: 0,
                };
                let uv = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
                for (pos, [u, v]) in corners.into_iter().zip(uv) {
                    let [r, g, cell, ny, nw] = sign.bytes(u, v);
                    vertices.push(Vertex {
                        pos,
                        normal: u32::from_le_bytes([0, ny, 127, nw]),
                        color: u32::from_le_bytes([r, g, cell, 0]),
                    });
                }
            } else {
                vertices.extend(corners.map(|pos| Vertex {
                    pos,
                    normal: 0x007f0000,
                    color,
                }));
            }
            if objects.len() == 3 {
                // One changed corner in both triangles of this quad.
                let start = vertices.len() - 4;
                vertices[start].color = 0x00ff00;
            }
            indices.extend([0u32, 1, 2, 0, 2, 3].map(|j| j + i as u32 * 4));
        }
    }
    let flat = GpuMaterial::vertex_colour();
    let materials = [
        flat,
        GpuMaterial {
            flags: F_TEXTURED,
            layer: 0,
            params: [0.7, 0., 0.8, 1.],
            ..flat
        },
    ];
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
        kit_res: 2,
        color_format: FORMAT,
        sample_count: 1,
        multiplier: 1,
        debug_ids: false,
        blend_first_object: objects.len() as u32,
    };
    let mesh = cluster_geometry::cook_nanite_cached(
        &vertices,
        &indices,
        &objects,
        &[0, 1, 2, 3, 4],
        None,
        &[],
    )
    .unwrap();
    assert!(mesh.page_report.applied && mesh.page_report.nanite_groups);
    let camera = Camera::new(Vec3::new(0., 1.5, 4.), 0., 0., W as f32 / H as f32);
    let size = wgpu::Extent3d {
        width: W,
        height: H,
        depth_or_array_layers: 1,
    };
    let target = |format| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };
    let color = target(FORMAT);
    let depth = target(DEPTH_FORMAT);
    let cv = color.create_view(&Default::default());
    let dv = depth.create_view(&Default::default());
    let plane = u64::from(W * H * 4);
    let stage = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4 * plane,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut reference = Vec::new();
    for cooked in [None, Some(mesh)] {
        let mut features = crate::look::shader_features();
        features.facade_clutter = true;
        let mut r = crate::look::with_shader_features(features, || {
            CityClasses::with(true, || {
                Renderer::from_init_with_clusters(&ctx, &init, None, None, cooked).unwrap()
            })
        });
        r.set_keep_depth(true);
        r.set_occlusion(false);
        r.look.set_options(
            d,
            LookOptions {
                ao: false,
                shadows: false,
                ..r.look.options
            },
        );
        r.look.set_time_of_day(14.);
        r.upload_kit(
            &ctx.queue,
            &KitUpload {
                res: 2,
                layers: vec![[
                    vec![
                        vec![
                            255, 255, 255, 255, 100, 155, 45, 255, 100, 155, 45, 255, 255, 255,
                            255, 255,
                        ],
                        vec![190, 215, 190, 255],
                    ],
                    vec![[128, 128, 255, 255].repeat(4), vec![128, 128, 255, 255]],
                    vec![[255, 169, 0, 255].repeat(4), vec![255, 169, 0, 255]],
                ]],
            },
        )
        .unwrap();
        // Exercise both transitions. No diagnostic values may survive
        // an off frame, and instrumentation must preserve the final image.
        for (frame, diagnostics) in [true, false, true].into_iter().enumerate() {
            if let Some(c) = &r.cluster_draw {
                c.set_diagnostics(diagnostics);
            }
            r.update(&ctx.queue, &camera);
            let mut enc = d.create_command_encoder(&Default::default());
            r.encode(&mut enc, &cv, None, &dv, None);
            for (tex, offset) in [(&color, 0), (&depth, plane)] {
                enc.copy_texture_to_buffer(
                    tex.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &stage,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset,
                            bytes_per_row: Some(W * 4),
                            rows_per_image: Some(H),
                        },
                    },
                    size,
                );
            }
            let visibility = r
                .cluster_draw
                .as_ref()
                .map(|c| c.visibility().expect("native camera ownership"));
            if let Some(v) = &visibility {
                assert_eq!((v.width, v.height), (W, H));
                enc.copy_buffer_to_buffer(&v.pixels, 0, &stage, 2 * plane, 2 * plane);
            }
            ctx.queue.submit(r.finish_frame(enc));
            let bytes = read_mapped(&ctx, &stage).unwrap();
            let (image, hits) = bytes.split_at(2 * plane as usize);
            let Some(c) = &r.cluster_draw else {
                reference.push(image.to_vec());
                continue;
            };
            c.take_feedback(&ctx.queue);
            let stats = c.stats();
            assert_eq!(stats.consumed_serial, stats.submitted_serial);
            let n = stats.nanite;
            let v = visibility.unwrap();
            let mut pixels = [0u32; 6];
            let mut seen_color = std::collections::BTreeSet::new();
            let mut sign_fields = [false; 2];
            let (rgba, z) = image.split_at(plane as usize);
            for (i, hit) in hits.chunks_exact(8).enumerate() {
                let depth = f32::from_le_bytes(z[4 * i..4 * i + 4].try_into().unwrap());
                let owner = v.decode(bytemuck::pod_read_unaligned(hit));
                if depth == 0. {
                    assert!(owner.is_none());
                    continue;
                }
                let panel = if let Some(([object, material, _, _], _, _)) = owner {
                    assert!(object < 5);
                    assert_eq!(objects[object as usize].material, material);
                    object as usize
                } else {
                    5
                };
                pixels[panel] += 1;
                if panel == 0 {
                    seen_color.insert([rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]]);
                } else if panel == 3 {
                    // Both faces have the same UVs and a zero blue byte.
                    // Check that the actual red and blue fields made it to the camera.
                    let (red, blue) = (rgba[4 * i], rgba[4 * i + 2]);
                    sign_fields[0] |= red > blue;
                    sign_fields[1] |= blue > red;
                }
            }
            assert!(pixels.iter().all(|&n| n > 100), "{pixels:?}");
            assert_eq!(
                sign_fields,
                [true, true],
                "sign field paints must reach camera color"
            );
            assert!(
                seen_color.len() > 1,
                "flat paints must both reach camera color"
            );
            let diff = image
                .iter()
                .zip(&reference[frame])
                .position(|(a, b)| a != b);
            assert_eq!(diff, None, "final camera color/depth changed frame {frame}");
            let runtime = stats.nanite_runtime();
            if diagnostics {
                assert_eq!(n.kit_paint_decodes, 3);
                assert_eq!(n.kit_paint_measured, 1);
                assert_eq!(
                    n.kit_visible_samples,
                    pixels[0] + pixels[1] + pixels[2] + pixels[3] + pixels[4]
                );
                // Flat paint, textured panel and compatible sign fields
                // use compute. The gradient and precision-sensitive
                // fields retain the ordinary expression.
                assert_eq!(n.kit_compute_reads, pixels[0] + pixels[1] + pixels[4]);
                assert_eq!(n.kit_fragment_decodes, pixels[2] + pixels[3]);
                assert_eq!(
                    n.kit_compute_reads + n.kit_fragment_decodes,
                    n.kit_visible_samples
                );
                assert_eq!(n.kit_ordinary_decodes, pixels[5]);
                assert_eq!(n.kit_audit_measured, 1);
                assert_eq!(n.kit_entered, n.kit_visible_samples);
                assert_eq!(n.kit_completed, n.kit_entered);
                assert_eq!(n.kit_duplicate_entries, 0);
                assert_eq!(n.kit_duplicate_returns, 0);
                assert_eq!(n.kit_wrong_owner, 0);
                assert_eq!(n.kit_no_paint, 0);
                assert_eq!((n.kit_replaced_before, n.kit_replaced_after), (0, 0));
                assert_eq!(n.kit_compared, n.kit_compute_reads);
                assert_eq!(n.kit_mismatches, 0);
                let material = &runtime["kit_paint_samples"]["material"];
                assert_eq!(material["never_entered"], 0);
                assert_eq!(material["no_return"], 0);
                assert_eq!(
                    runtime["kit_paint_samples"]["compute_reads"],
                    n.kit_compute_reads
                );
                eprintln!(
                    "Nanite camera frame {frame} coverage {pixels:?} paint {}",
                    runtime["kit_paint_samples"]
                );
            } else {
                assert_eq!(n.kit_paint_measured, 0);
                assert_eq!(n.kit_audit_measured, 0);
                assert_eq!((n.kit_entered, n.kit_completed, n.kit_compared), (0, 0, 0));
                assert!(runtime["kit_paint_samples"].is_null());
            }
        }
    }
}
