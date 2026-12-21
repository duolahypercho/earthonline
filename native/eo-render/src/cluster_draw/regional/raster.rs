//! Opt-in post-depth proof for the regional opaque command stream.
//! Each triangle has a unique vertex tag so two leaves of one Kit object
//! remain distinguishable without changing the production draw bindings.
use super::*;

const W: u32 = 64;
const H: u32 = 8;
const PLANE: u64 = (W * H * 4) as u64;
const ID: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

// Source faces in index order: owner, left edge in pixels, reverse Z.
// The near glass is never submitted. Face 4 loses an exact depth tie
// to face 2. Face 6 is hidden, face 7 is outside the depth clip.
const FACES: [(u32, f32, f32); 9] = [
    (0, 0., 0.984375),
    (1, 0., 0.25),
    (1, 16., 0.5),
    (1, 80., 0.9375),
    (2, 16., 0.5),
    (2, 33., 0.75),
    (3, 48., 0.125),
    (4, 51., -0.25),
    (5, 60., 0.875),
];

fn edge(x: f32) -> f32 { 2. * x / W as f32 - 1. }

fn pipeline(d: &wgpu::Device) -> wgpu::RenderPipeline {
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("regional test face IDs"),
        source: wgpu::ShaderSource::Wgsl(r#"
            struct Hit {
                @builtin(position) clip: vec4f,
                @location(0) @interpolate(flat) id: u32,
            }
            @group(0) @binding(0) var<uniform> camera: vec4f;
            @vertex fn vs(@location(0) v: vec4f, @builtin(instance_index) owner: u32) -> Hit {
                return Hit(vec4f(v.x - camera.x, v.yz, 1.), (owner + 1u) * 16u + u32(v.w));
            }
            @fragment fn fs(hit: Hit) -> @location(0) u32 { return hit.id; }
        "#.into()),
    });
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None, layout: None,
        vertex: wgpu::VertexState {
            module: &module, entry_point: Some("vs"), compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 16, step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x4],
            })],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(), bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module, entry_point: Some("fs"), compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: ID, blend: None, write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None, cache: None,
    })
}

#[test]
#[ignore = "requires the serialized native GPU slot"]
fn regional_selector_post_depth_matches_direct_on_gpu() {
    let opts = crate::GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)
        .expect("regional post-depth proof requires a GPU adapter");
    let d = &ctx.device;
    let object = |first, count, base| GpuObject::new(
        ObjectKind::Kit, [-1., -2., -0.25], [10., 2., 1.], first, count, base,
    );
    let mut source = [
        object(0, 3, 0), object(3, 9, -3), object(12, 6, 3),
        object(18, 3, 3), object(21, 3, 3), object(24, 3, 3),
    ];
    source[0].far_index_count = crate::kit::GLASS_PART_MARK;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (face, (owner, left, z)) in FACES.into_iter().enumerate() {
        let x = edge(left);
        // The right diagonal stays beyond the visible band after clipping.
        for (px, py) in [(x, -2.), (x + 8., -2.), (x, 2.)] {
            let index = vertices.len() as i32 - source[owner as usize].base_vertex;
            indices.push(u32::try_from(index).unwrap());
            vertices.push([px, py, z, face as f32]);
        }
    }
    // One object spans three leaves. Another has two faces in one leaf.
    let leaves = [1usize, 2, 3, 4, 6, 7, 8].map(|face| {
        let (object_id, left, z) = FACES[face];
        let (_, right, far_z) = FACES[if face == 4 { 5 } else { face }];
        Cluster {
            min: [edge(left), -2., z], max: [edge(right) + 8., 2., far_z], object_id,
            coarse_first: face as u32 * 3, coarse_count: if face == 4 { 6 } else { 3 },
            fine_first: 0, fine_count: 0, page: MISSING, error_m: 0.,
            parent: 0, children: 0, source_or_cone: 0,
        }
    });
    let init = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents, usage,
    });
    let vb = init(bytemuck::cast_slice(&vertices), Usage::VERTEX);
    let ib = init(bytemuck::cast_slice(&indices), Usage::INDEX);
    let objects = init(bytemuck::cast_slice(&source), Usage::STORAGE);
    let gpu = Gpu::new(&ctx, &objects, &source, &leaves, &[0, 2, 2, 2, 2, 2], None).unwrap();
    let pipeline = pipeline(d);
    let camera = init(&[0; 16], Usage::UNIFORM | Usage::COPY_DST);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: camera.as_entire_binding() }],
    });
    let size = wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 };
    let texture = |format| d.create_texture(&wgpu::TextureDescriptor {
        label: None, size, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format, view_formats: &[],
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    });
    let (ids, depth) = (texture(ID), texture(crate::DEPTH_FORMAT));
    let color_view = ids.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 4 * PLANE + gpu.evidence_bytes(true),
        usage: Usage::COPY_DST | Usage::MAP_READ, mapped_at_creation: false,
    });

    // Pan right, look away entirely, then restore the exact original view.
    for (shift, selected, submitted, visible) in [
        (0f32, 5u32, 6u32, 4usize), (2., 6, 7, 2), (-4., 0, 0, 0), (0., 5, 6, 4),
    ] {
        let eye = glam::Vec3::new(shift, 0., 0.);
        let planes = crate::frustum_planes(glam::Mat4::from_translation(-eye));
        ctx.queue.write_buffer(&camera, 0, bytemuck::bytes_of(&[shift, 0., 0., 0.]));
        gpu.update(&ctx.queue, planes.map(|p| p.to_array()), eye.to_array());
        let mut enc = d.create_command_encoder(&Default::default());
        assert!(gpu.encode(&mut enc, None));
        for (indirect, offset) in [(false, 0), (true, 2 * PLANE)] {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view, depth_slice: None, resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.), store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            if indirect {
                assert!(gpu.draw(&mut pass));
            } else {
                for (id, o) in source.iter().enumerate() {
                    if !is_glass_part(o) {
                        let id = id as u32;
                        pass.draw_indexed(o.first_index..o.first_index + o.index_count, o.base_vertex, id..id + 1);
                    }
                }
            }
            drop(pass);
            for (image, aspect, at) in [
                (&ids, wgpu::TextureAspect::All, offset),
                (&depth, wgpu::TextureAspect::DepthOnly, offset + PLANE),
            ] {
                let mut src = image.as_image_copy();
                src.aspect = aspect;
                enc.copy_texture_to_buffer(src, wgpu::TexelCopyBufferInfo {
                    buffer: &read,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: at, bytes_per_row: Some(W * 4), rows_per_image: Some(H),
                    },
                }, size);
            }
        }
        assert!(gpu.copy_evidence(&mut enc, &read, 4 * PLANE, true));
        ctx.queue.submit([enc.finish()]);
        let data: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        let n = (W * H) as usize;
        let evidence = &data[4 * n..];
        assert_eq!((evidence[15], evidence[18], evidence[27]), (selected, submitted, submitted));
        assert_eq!(evidence.len(), HEADER_WORDS + 10 * leaves.len());
        let (commands, runs) = evidence[HEADER_WORDS..].split_at(5 * leaves.len());
        for (i, c) in leaves.iter().enumerate() {
            let omitted = shift < 0. || c.coarse_first == 21 || (shift == 0. && c.coarse_first == 9);
            let expected = if omitted {
                [0; 5]
            } else {
                let base = source[c.object_id as usize].base_vertex;
                [c.coarse_count, 1, c.coarse_first, base as u32, c.object_id]
            };
            assert_eq!(&commands[5 * i..5 * i + 5], &expected, "shift {shift}, slot {i}");
            let expected_draw = match i {
                0 if shift >= 0. => [if shift == 0. { 6 } else { 9 }, 1, 3, (-3i32) as u32, 1],
                1 | 2 => [0; 5],
                _ => expected,
            };
            assert_eq!(&runs[5 * i..5 * i + 5], &expected_draw, "submitted shift {shift}, slot {i}");
        }
        let mut winners = std::collections::BTreeSet::new();
        for p in 0..n {
            let x = p % W as usize;
            let face: Option<usize> = if shift < 0. {
                None
            } else if shift > 0. {
                Some(if x < 16 { 8 } else { 3 })
            } else {
                Some(match x { 0..=15 => 1, 16..=32 => 2, 33..=59 => 5, _ => 8 })
            };
            let (tag, z) = face.map_or((0, 0.), |i| {
                let (owner, _, depth) = FACES[i];
                ((owner + 1) * 16 + i as u32, depth)
            });
            let direct = (data[p], data[n + p]);
            let actual = (data[2 * n + p], data[3 * n + p]);
            assert_eq!(actual, direct, "direct mismatch at shift {shift}, pixel {p}");
            assert_eq!(actual.0, tag, "wrong winner at shift {shift}, pixel {p}");
            assert!((f32::from_bits(actual.1) - z).abs() < 1e-6);
            if actual.0 != 0 {
                winners.insert(actual.0);
            }
        }
        assert_eq!(winners.len(), visible);
        eprintln!("regional shift {shift}: {selected} leaves, {submitted} triangles submitted, {visible} post-depth");
    }
}
