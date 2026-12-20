//! Exercise actual production culling, route publication and feedback
//! readback before the separate hardware visibility/material test.
use crate::{
    COUNTER_WORDS, CullParams, RendererInit,
    authored::{GpuLodGroup, GpuMaterial},
    cluster_draw::*,
    cluster_geometry::Storage,
    scene::{BLEND_BIT, GpuObject, LOD_KIT_BOX, LOD_KIT_NEAR, LOD_NEAR, ObjectKind, Vertex},
};
use bytemuck::Zeroable;
use glam::Vec3;
use wgpu::util::DeviceExt;

#[test]
fn nanite_camera_gpu_cull_turns_and_rejects_stale_feedback() {
    let opts = crate::GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP camera GPU cull: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let (d, q) = (&ctx.device, &ctx.queue);
    if d.limits().max_storage_buffers_per_shader_stage < 11
        || !d.features().contains(wgpu::Features::PRIMITIVE_INDEX)
        || !ctx
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
    {
        eprintln!("SKIP camera GPU cull: streamed visibility unavailable");
        return;
    }

    // Cross two bitmap words and a cull workgroup. The three opaque
    // parents occupy disjoint ranges. A fourth blend draw never qualifies.
    const N: usize = 67;
    const KIT: usize = 31;
    const MODEL: usize = 32;
    const BOX: usize = 65;
    let mut objects = [GpuObject::zeroed(); N];
    let mut vertices = Vec::new();
    let mut indices = Vec::<u32>::new();
    for (slot, kind, role, z) in [
        (KIT, ObjectKind::Kit, LOD_KIT_NEAR, -10.),
        (MODEL, ObjectKind::Model, LOD_NEAR, 10.),
        (BOX, ObjectKind::Building, LOD_KIT_BOX, -10.),
    ] {
        let mut o = GpuObject::new(
            kind,
            [-2., -1., z],
            [2., 1., z],
            indices.len() as u32,
            12,
            vertices.len() as i32,
        );
        o.lod_group = 0;
        o.lod_role = role;
        objects[slot] = o;
        vertices.extend(
            [[-2., -1., z], [2., -1., z], [2., 1., z], [-2., 1., z]].map(|pos| Vertex {
                pos,
                normal: 0,
                color: 0,
            }),
        );
        indices.extend([0, 1, 2, 0, 2, 3].repeat(2));
    }
    objects[KIT - 1] = objects[KIT];
    objects[KIT - 1].kind |= BLEND_BIT;
    // An unassigned replacement source, first at the kit limit and then
    // one triangle over it. Both draws retain valid backing geometry.
    let mut wide = objects[KIT];
    wide.first_index = indices.len() as u32;
    wide.base_vertex = vertices.len() as i32;
    for y in 0..=128u32 {
        for x in 0..=128u32 {
            vertices.push(Vertex {
                pos: [x as f32 / 32. - 2., y as f32 / 64. - 1., -10.],
                normal: 0,
                color: 0,
            });
            if x < 128 && y < 128 {
                let i = y * 129 + x;
                indices.extend([i, i + 1, i + 130, i, i + 130, i + 129]);
            }
        }
    }
    wide.index_count = indices.len() as u32 - wide.first_index;
    assert_eq!(wide.index_count, 98_304);
    indices.extend([0, 128, 129 * 128]);

    let mut group = GpuLodGroup {
        ready: 1,
        detailed: 1,
        ..GpuLodGroup::zeroed()
    };
    let materials = [GpuMaterial::vertex_colour()];
    let init = RendererInit {
        vertices: &vertices,
        indices: &indices,
        objects: &objects,
        extra_vertices: 0,
        extra_indices: 0,
        materials: &materials,
        groups: &[group],
        hlod_enter_m: 0.,
        hlod_exit_m: 0.,
        kit_layers: 0,
        kit_res: 0,
        color_format: crate::IDS_FORMAT,
        sample_count: 1,
        multiplier: 1,
        // Requiring a real material path catches debug-only admission.
        debug_ids: false,
        blend_first_object: 0,
    };
    let cooked = Cooked {
        stream_kit: Some(KitConfig {
            camera: true,
            cache_dir: None,
            storage: Storage::Shared,
        }),
        shared: true,
        ..Default::default()
    };
    let plan = arena::Plan::reserve(
        &cooked,
        size_of_val(vertices.as_slice()) as u64,
        size_of_val(indices.as_slice()) as u64,
        &d.limits(),
    )
    .unwrap()
    .unwrap();
    let buffer = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let rw = Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST;
    let ib = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: plan.ib_bytes,
        usage: rw | Usage::INDEX,
        mapped_at_creation: false,
    });
    q.write_buffer(&ib, 0, bytemuck::cast_slice(&indices));
    let vb = buffer(bytemuck::cast_slice(&vertices), Usage::VERTEX);
    let ob = buffer(bytemuck::cast_slice(&objects), Usage::STORAGE | Usage::COPY_DST);
    let params = buffer(
        bytemuck::bytes_of(&CullParams::zeroed()),
        Usage::UNIFORM | Usage::COPY_DST,
    );
    let counts = buffer(bytemuck::cast_slice(&[0u32; COUNTER_WORDS]), rw);
    let commands = buffer(
        bytemuck::cast_slice(&[[0u32; 5]; N * 15]),
        rw | Usage::INDIRECT,
    );
    let draw = ClusterDraw::new(
        &ctx,
        cooked,
        &ob,
        &params,
        &counts,
        1,
        1,
        1.,
        None,
        Some(plan.bind(&vb, &ib, &commands)),
        Some(&init),
    )
    .unwrap();
    assert!(draw.material_layout().is_some());
    let groups = buffer(bytemuck::bytes_of(&group), rw);
    let history = buffer(bytemuck::cast_slice(&[0u32; N]), rw);
    let hlod = buffer(&[0; 16], Usage::STORAGE);
    let hlod_state = buffer(&[0; 16], rw);
    let mat = buffer(bytemuck::cast_slice(&materials), Usage::STORAGE);
    let look = buffer(&[0; crate::look::LOOK_UNIFORM_BYTES], Usage::UNIFORM);
    let volumes = buffer(&[0; 128], Usage::STORAGE);
    let inputs = [
        &params,
        &ob,
        &commands,
        &counts,
        &groups,
        &history,
        &hlod,
        &hlod_state,
        &hlod,
        &mat,
        &look,
        &volumes,
    ];
    let entries = (0..12)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if matches!(binding, 0 | 10) {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage {
                        read_only: matches!(binding, 1 | 6 | 8 | 9 | 11),
                    }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect::<Vec<_>>();
    let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &layout_entries(&entries, Some(&draw)),
    });
    let bindings = inputs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect::<Vec<_>>();
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &bind_entries(&bindings, Some(&draw)),
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let module = crate::pipeline_threads::module(d, None, &crate::city_cull_source(true, true));
    let cull = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&layout),
        module: &module,
        entry_point: Some("cull"),
        compilation_options: Default::default(),
        cache: None,
    });
    let staging = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: draw.routes.size() + DRAW_ARGS_BYTES,
        usage: Usage::COPY_DST | Usage::MAP_READ,
        mapped_at_creation: false,
    });

    // At 90 degrees and 100 px tall, the nearest AABB depth gives
    // 0.8 px, while the projected sphere exceeds 1 px. Only the latter
    // requests the fine page in an otherwise empty startup cell.
    let o = objects[KIT];
    draw.offer_kit(
        12,
        KIT as u32,
        1,
        vec![kit::Candidate {
            object: 0,
            kind: ObjectKind::Kit,
            materials: vec![0],
            vertex_start: 0,
            vertex_count: 4,
            min: o.min.into(),
            max: o.max.into(),
            mesh: Arc::new(Cooked {
                shared: true,
                object_ids: vec![0],
                coarse_indices: vec![0, 1, 2],
                pages: vec![vec![0, 3, 6, 9]],
                clusters: vec![Cluster {
                    min: o.min,
                    max: o.max,
                    error_m: 0.16,
                    coarse_count: 3,
                    fine_count: 12,
                    page: 0,
                    ..Cluster::zeroed()
                }],
                ..Default::default()
            }),
        }],
    );
    let install_model = || {
        draw.queue_model(
            MODEL as u32,
            &objects[MODEL..=MODEL],
            &vertices[4..8],
            &indices[12..24],
            12,
        );
        draw.model_resident(MODEL as u32);
    };
    install_model();
    // A rigid landmark shares the static source arena with the box but
    // occupies its own scene row. Publish that row only after the turn.
    const MARK: usize = 66;
    let mut city = objects;
    let mut mark = objects[BOX];
    mark.kind = ObjectKind::Landmark as u32;
    mark.lod_role = crate::scene::LOD_ALWAYS;
    mark.lod_group = crate::scene::NO_GROUP;
    city[MARK] = mark;
    let mut landmarks = crate::landmarks::LandmarkStatic::default();
    const WIDE_MARK: usize = 64;
    let wide_mark = GpuObject {
        kind: mark.kind, lod_role: mark.lod_role, lod_group: mark.lod_group, ..wide
    };
    const OVERSIZE_MARK: usize = 63;
    let oversize = GpuObject { index_count: wide_mark.index_count + 3, ..wide_mark };
    city[OVERSIZE_MARK] = oversize;
    landmarks.note_rigid(OVERSIZE_MARK);
    city[WIDE_MARK] = wide_mark;
    landmarks.note_rigid(WIDE_MARK);
    landmarks.note_rigid(MARK);
    let check = |id: usize, source: GpuObject, routed: bool, expected: u32, reported: bool| {
        let mut cam = Camera::new(
            Vec3::ZERO,
            if id == MODEL {
                std::f32::consts::PI
            } else {
                0.
            },
            0.,
            1.,
        );
        cam.fov_y_deg = 90.;
        let p = CullParams {
            planes: crate::frustum_planes(cam.view_proj()).map(|v| v.to_array()),
            view_proj: cam.view_proj().to_cols_array_2d(),
            object_count: N as u32,
            compact: 1,
            group_count: 1,
            blend_base: N as u32,
            ..CullParams::zeroed()
        };
        q.write_buffer(&params, 0, bytemuck::bytes_of(&p));
        draw.discover_city(&city, Some(&landmarks), cam.eye);
        draw.update(q, &cam, 100);
        let mut enc = d.create_command_encoder(&Default::default());
        draw.clear(&mut enc);
        enc.clear_buffer(&counts, 0, None);
        enc.clear_buffer(&commands, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&cull);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((N as u32).div_ceil(64), 1, 1);
            draw.encode(&mut pass);
        }
        draw.feedback(&mut enc);
        enc.copy_buffer_to_buffer(&draw.routes, 0, &staging, 0, draw.routes.size());
        enc.copy_buffer_to_buffer(&commands, 0, &staging, draw.routes.size(), DRAW_ARGS_BYTES);
        q.submit([enc.finish()]);
        let result: Vec<u32> =
            bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &staging).unwrap());
        draw.take_feedback(q);
        let (mask, cmd) = result.split_at(draw.routes.size() as usize / 4);
        let mut active = [0u32; N.div_ceil(32)];
        if reported {
            active[id / 32] = 1 << (id % 32);
        }
        assert_eq!(&mask[N * 2..], &active, "actual cull bitmap");
        assert_eq!(mask[id], if routed { 2 } else { 0 });
        assert_eq!(
            (cmd[0], cmd[1], cmd[3] as i32, cmd[4]),
            (expected, 1, source.base_vertex, id as u32)
        );
        assert_eq!(
            cmd[2],
            if routed {
                mask[N + id]
            } else {
                source.first_index
            }
        );
        if routed && source.kind == ObjectKind::Landmark as u32 {
            let bytes = u64::from(expected) * 4;
            let readback = d.create_buffer(&wgpu::BufferDescriptor {
                label: None, size: bytes, usage: Usage::COPY_DST | Usage::MAP_READ,
                mapped_at_creation: false,
            });
            let mut copy = d.create_command_encoder(&Default::default());
            copy.copy_buffer_to_buffer(&ib, u64::from(cmd[2]) * 4, &readback, 0, bytes);
            q.submit([copy.finish()]);
            // Workgroups may finish out of order. Keep face winding and multiplicity.
            let mut got: Vec<[u32; 3]> =
                bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &readback).unwrap());
            let start = source.first_index as usize;
            let mut original: Vec<[u32; 3]> =
                bytemuck::pod_collect_to_vec(&indices[start..start + expected as usize]);
            got.sort_unstable();
            original.sort_unstable();
            assert!(got == original, "landmark {id} must replay the original oriented triangles");
        }
        let stats = draw.stats();
        assert_eq!(stats.consumed_serial, stats.submitted_serial);
        stats
    };
    let frame = |id: usize, routed, expected| check(id, objects[id], routed, expected, true);
    frame(KIT, false, 12);
    // Leave with a real, already collected kit vote and another in flight.
    // No bank may wake from either vote before a new camera cull.
    let mut enc = d.create_command_encoder(&Default::default());
    draw.feedback(&mut enc);
    q.submit([enc.finish()]);
    draw.park();
    d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    draw.capture_feedback(&ctx);
    let parked = draw.stats();
    assert_eq!(parked.consumed_serial + 1, parked.submitted_serial);
    let returned = frame(KIT, false, 12);
    assert_eq!(returned.kit_switches, parked.kit_switches);
    let cold = frame(KIT, true, 3);
    assert_eq!((cold.fallback, cold.uploaded_pages), (1, 1));
    assert_eq!(frame(KIT, true, 12).fine, 1);
    let resident = draw.stats();
    draw.park();
    let warm = frame(KIT, true, 12);
    assert_eq!(warm.fine, 1);
    assert_eq!(warm.kit_switches, resident.kit_switches);
    assert_eq!(warm.uploaded_bytes, resident.uploaded_bytes);
    assert_eq!(warm.evicted_pages, resident.evicted_pages);
    frame(MODEL, false, 12);
    frame(MODEL, true, 12);
    draw.remove_model(q, MODEL as u32);
    install_model();
    // The preceding visibility bit belongs to the old reservation.
    frame(MODEL, false, 12);
    frame(MODEL, true, 12);
    group.level = 2;
    q.write_buffer(&groups, 0, bytemuck::bytes_of(&group));
    frame(BOX, false, 12);
    frame(BOX, true, 12);
    group.level = 0;
    q.write_buffer(&groups, 0, bytemuck::bytes_of(&group));
    assert_eq!(frame(KIT, true, 12).fine, 1);

    // The ordinary draw discovers the 98,304-index source. Adding one
    // triangle must keep the stock draw intact without requesting a bank.
    draw.remove_kit_range(q, KIT as u32, 1);
    let offset = (KIT * size_of::<GpuObject>()) as u64;
    q.write_buffer(&ob, offset, bytemuck::bytes_of(&wide));
    check(KIT, wide, false, wide.index_count, true);
    wide.index_count += 3;
    q.write_buffer(&ob, offset, bytemuck::bytes_of(&wide));
    check(KIT, wide, false, wide.index_count, false);

    q.write_buffer(&ob, offset, bytemuck::bytes_of(&GpuObject::zeroed()));
    q.write_buffer(&ob, (MARK * size_of::<GpuObject>()) as u64, bytemuck::bytes_of(&mark));
    check(MARK, mark, false, mark.index_count, true);
    check(MARK, mark, true, mark.index_count, true);
    assert!(draw.roster()["active"].as_array().unwrap().iter().any(|row| {
        row["object"] == MARK && row["source"] == "Landmark" && row["pages"] == 0
    }));
    q.write_buffer(&ob, (MARK * size_of::<GpuObject>()) as u64, bytemuck::bytes_of(&GpuObject::zeroed()));
    let row = (OVERSIZE_MARK * size_of::<GpuObject>()) as u64;
    q.write_buffer(&ob, row, bytemuck::bytes_of(&oversize));
    check(OVERSIZE_MARK, oversize, false, oversize.index_count, false);
    check(OVERSIZE_MARK, oversize, false, oversize.index_count, false);
    q.write_buffer(&ob, row, bytemuck::bytes_of(&GpuObject::zeroed()));
    q.write_buffer(&ob, (WIDE_MARK * size_of::<GpuObject>()) as u64, bytemuck::bytes_of(&wide_mark));
    check(WIDE_MARK, wide_mark, false, wide_mark.index_count, true);
    check(WIDE_MARK, wide_mark, true, wide_mark.index_count, true);
}
