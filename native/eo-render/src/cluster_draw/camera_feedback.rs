//! Exercise actual production culling, route publication and feedback
//! readback before the separate hardware visibility/material test.
use crate::{
    COUNTER_WORDS, CullParams, RendererInit,
    authored::{GpuLodGroup, GpuMaterial},
    cluster_draw::*,
    cluster_geometry::{MISSING, Storage},
    scene::{BLEND_BIT, GpuObject, LOD_KIT_BOX, LOD_KIT_NEAR, LOD_NEAR, ObjectKind, Vertex},
};
use bytemuck::Zeroable;
use glam::Vec3;
use wgpu::util::DeviceExt;

#[test]
fn nanite_camera_gpu_cull_turns_and_rejects_stale_feedback() {
    camera_gpu_cull(false, false);
}

#[test]
fn nanite_camera_gpu_paged_kit_returns_after_shortlist_eviction() {
    camera_gpu_cull(true, false);
}

#[test]
fn nanite_camera_gpu_model_pages_follow_hlod_and_return_to_footprint() {
    camera_gpu_cull(false, true);
}

#[test]
fn nanite_camera_gpu_records_parent_cuts_without_changing_early_or_late_ownership() {
    camera_gpu_cull_with_causes(false, true, true);
}

fn camera_gpu_cull(pressure: bool, authored: bool) {
    camera_gpu_cull_with_causes(pressure, authored, false);
}

fn camera_gpu_cull_with_causes(pressure: bool, authored: bool, causes: bool) {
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
    const PRESSURE_FIRST: usize = 67;
    const PRESSURE_COUNT: usize = 64;
    const N: usize = PRESSURE_FIRST + PRESSURE_COUNT;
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

    // ID reuse must change both the material and the source indices.
    let replacement_first = indices.len() as u32;
    indices.extend([0, 1, 2].repeat(4));

    let model_upload = if authored {
        let n = 16u32;
        let mut o = GpuObject::new(
            ObjectKind::Model, [-2., -2., -10.], [2., 2., -10.],
            indices.len() as u32, n * n * 6, vertices.len() as i32,
        );
        o.lod_group = 0;
        o.lod_role = LOD_NEAR;
        for y in 0..=n {
            for x in 0..=n {
                vertices.push(Vertex {
                    pos: [x as f32 / 4. - 2., y as f32 / 4. - 2., -10.],
                    normal: 0,
                    color: u32::MAX,
                });
                if x < n && y < n {
                    let i = y * (n + 1) + x;
                    let j = i + n + 1;
                    indices.extend([i, i + 1, j + 1, i, j + 1, j]);
                }
            }
        }
        let mut footprint = objects[BOX];
        footprint.lod_role = crate::scene::LOD_FAR;
        objects.fill(GpuObject::zeroed());
        objects[MODEL] = o;
        objects[BOX] = footprint;
        let mut up = crate::authored::ModelUpload {
            building: 0, objects: vec![o], camera_pages: None,
            vertices: vertices[o.base_vertex as usize..].to_vec(),
            indices: indices[o.first_index as usize..].to_vec(),
            source: eo_assets::LoadSource::Cache, load_ms: 0., triangles: u64::from(o.index_count / 3),
        };
        up.camera_pages = kit::ModelPages::cook(
            &up, o.first_index, &Default::default(), &Default::default(),
            |part| crate::authored::model_primitive("model.glb", "placement", &"a7".repeat(32), part, 4, 0),
        );
        assert!(up.camera_pages.is_some(), "the real worker cook must produce a paged parent");
        Some(up)
    } else {
        None
    };

    let mut group = GpuLodGroup {
        ready: 1,
        detailed: 1,
        ..GpuLodGroup::zeroed()
    };
    let materials = [GpuMaterial::vertex_colour(); 2];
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
    let ob = buffer(bytemuck::cast_slice(&objects), rw);
    let params = buffer(
        bytemuck::bytes_of(&CullParams::zeroed()),
        Usage::UNIFORM | Usage::COPY_DST,
    );
    let counts = buffer(bytemuck::cast_slice(&[0u32; COUNTER_WORDS]), rw);
    let commands = buffer(
        bytemuck::cast_slice(&[[0u32; 5]; N * 15]),
        rw | Usage::INDIRECT,
    );
    let secondary = crate::cluster_geometry::shared::views::table(
        d, &cooked, &objects, false, |_, _, _| {},
    ).unwrap();
    let draw = ClusterDraw::new_with_clip(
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
        causes,
    )
    .unwrap();
    assert!(draw.material_layout().is_some());
    assert_eq!(draw.parent_causes, causes);
    draw.set_diagnostics(causes);
    draw.attach_secondary_views(&secondary);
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

    if let Some(mut up) = model_upload {
        let model = objects[MODEL];
        let footprint = objects[BOX];
        assert!(draw.model_pages_enabled());
        assert_eq!(draw.roster()["secondary_view_banks"], true);
        let view_header = || {
            let read = d.create_buffer(&wgpu::BufferDescriptor {
                label: None, size: 16, usage: Usage::COPY_DST | Usage::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = d.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&secondary, 16 * (MODEL as u64 + 1), &read, 0, 16);
            q.submit([enc.finish()]);
            bytemuck::pod_read_unaligned::<[u32;4]>(&crate::read_mapped(&ctx,&read).unwrap())
        };
        assert_eq!(view_header(), [0;4]);
        draw.queue_model_upload(MODEL as u32, &mut up, model.first_index);
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 2 * DRAW_ARGS_BYTES + draw.routes.size(),
            usage: Usage::COPY_DST | Usage::MAP_READ, mapped_at_creation: false,
        });
        let frame = |ready: u32, detailed: u32, far: u32| {
            let cam = Camera::new(Vec3::ZERO, 0., 0., 1.);
            let p = CullParams {
                planes: crate::frustum_planes(cam.view_proj()).map(|v| v.to_array()),
                view_proj: cam.view_proj().to_cols_array_2d(),
                object_count: N as u32, compact: 1, group_count: 1, blend_base: N as u32,
                ..CullParams::zeroed()
            };
            q.write_buffer(&params, 0, bytemuck::bytes_of(&p));
            q.write_buffer(&groups, 0, bytemuck::bytes_of(&GpuLodGroup { ready, detailed, ..group }));
            q.write_buffer(&hlod_state, 0, bytemuck::bytes_of(&far));
            draw.update(q, &cam, 1024);
            let mut enc = d.create_command_encoder(&Default::default());
            draw.clear(&mut enc);
            enc.clear_buffer(&commands, 0, None);
            enc.clear_buffer(&counts, 0, None);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&cull);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups((N as u32).div_ceil(64), 1, 1);
                draw.encode(&mut pass);
            }
            draw.feedback(&mut enc);
            enc.copy_buffer_to_buffer(&commands, 0, &read, 0, 2 * DRAW_ARGS_BYTES);
            enc.copy_buffer_to_buffer(&draw.routes, 0, &read, 2 * DRAW_ARGS_BYTES, draw.routes.size());
            q.submit([enc.finish()]);
            let words: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            draw.take_feedback(q);
            assert_eq!(words[5..10], [0; 5], "near and footprint both drew");
            let command: [u32; 5] = words[..5].try_into().unwrap();
            (command, words[10 + MODEL])
        };
        let ordinary = |o: GpuObject, id: usize| {
            [o.index_count, 1, o.first_index, o.base_vertex as u32, id as u32]
        };
        let original = ordinary(model, MODEL);
        assert_eq!(frame(0, 1, 0), (ordinary(footprint, BOX), 0));
        draw.model_resident(MODEL as u32);
        assert_eq!(frame(1, 1, 0), (original, 0), "first near vote");
        let (cold, route) = frame(1, 1, 0);
        assert_eq!((route, cold[1], cold[3], cold[4]), (2, 1, original[3], MODEL as u32));
        assert_ne!(cold[2], original[2]);
        assert!(cold[0] > 0 && cold[0] < original[0], "pinned reduced model {cold:?}");
        assert!(draw.stats().uploaded_pages > 0);
        let cold_header = view_header();
        assert!(cold_header[1] > 1);
        let (stats, coverage) = draw.gameplay_coverage();
        assert_eq!(coverage["frame"]["consumed_serial"], stats.consumed_serial);
        assert_eq!(coverage["registered_banks"], 1);
        assert_eq!(coverage["active_banks"]["model"], 1);
        assert_eq!(coverage["active_model_owners"], 1);
        assert_eq!(coverage["active_models_without_ray_export"], 1);
        assert_eq!(coverage["secondary_view_leaves"], cold_header[1]);
        assert_eq!(coverage["active"][0]["object"], MODEL);
        assert_eq!(&cold_header[2..], &[original[2], original[0]]);
        assert!(draw.roster()["active"].as_array().unwrap().iter().any(|row| {
            row["object"] == MODEL && row["source"] == "Model" && row["model_cook"]["path"] == "paged"
                && row["model_cook"]["asset"]["scene_id"] == MODEL
                && row["model_cook"]["asset"]["original_material"] == 4
                && row["model_cook"]["asset"]["resolved_material"] == 0
        }));
        assert_eq!(frame(1, 0, 0), (ordinary(footprint, BOX), 1));
        if causes {
            let rejected = draw.rejected_candidates();
            assert!(!rejected.is_empty());
            assert!(rejected.iter().all(|s| s.object_id == MODEL as u32
                && s.parent_reason == Some("object LOD or disabled")));
        }
        if crate::hlod::HlodOptions::from_env().on {
            assert_eq!(frame(1, 0, 1), ([0; 5], 1), "resident far cell suppresses both city roles");
            let (fade, route) = frame(1, 0, 1 | 4);
            assert_eq!((fade[4], route), (MODEL as u32, 2), "near side of the cell fade");
        }
        let (hot, route) = frame(1, 1, 0);
        assert_eq!((hot[0], hot[4], route), (original[0], MODEL as u32, 2));
        let bytes = u64::from(hot[0]) * 4;
        let exact = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: bytes, usage: Usage::COPY_DST | Usage::MAP_READ, mapped_at_creation: false,
        });
        let mut copy = d.create_command_encoder(&Default::default());
        copy.copy_buffer_to_buffer(&ib, u64::from(hot[2]) * 4, &exact, 0, bytes);
        q.submit([copy.finish()]);
        let mut got: Vec<[u32; 3]> =
            bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &exact).unwrap());
        let mut wanted: Vec<[u32; 3]> = bytemuck::pod_collect_to_vec(&up.indices);
        got.sort_unstable();
        wanted.sort_unstable();
        assert_eq!(got, wanted);
        assert_eq!(view_header(), cold_header);
        if causes {
            let hzb = crate::occlusion::OcclusionGpu::new(d, N as u32, 1);
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bgl), Some(&hzb.late_bgl)],
                immediate_size: 0,
            });
            let late = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&layout),
                module: &module,
                entry_point: Some("cull_late"),
                compilation_options: Default::default(),
                cache: None,
            });
            let depth = d.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: 8, height: 8, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            }).create_view(&Default::default());
            let two_phase = |was: u32, z: f32, yaw: f32| {
                let cam = Camera::new(Vec3::ZERO, yaw, 0., 1.);
                let p = CullParams {
                    planes: crate::frustum_planes(cam.view_proj()).map(|v| v.to_array()),
                    view_proj: cam.view_proj().to_cols_array_2d(),
                    object_count: N as u32,
                    compact: 1,
                    group_count: 1,
                    blend_base: (2 * N) as u32,
                    occ: [1, N as u32, 0, 0],
                    ..CullParams::zeroed()
                };
                q.write_buffer(&params, 0, bytemuck::bytes_of(&p));
                q.write_buffer(&history, MODEL as u64 * 4, bytemuck::bytes_of(&was));
                draw.update(q, &cam, 1024);
                let mut enc = d.create_command_encoder(&Default::default());
                draw.clear(&mut enc);
                enc.clear_buffer(&commands, 0, None);
                enc.clear_buffer(&counts, 0, None);
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&cull);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups((N as u32).div_ceil(64), 1, 1);
                    draw.encode(&mut pass);
                }
                // A uniform reversed depth makes the late visibility decision deterministic.
                drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(z),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                }));
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    hzb.build(&mut pass, &depth, |pass, pyramid| {
                        pass.set_pipeline(&late);
                        pass.set_bind_group(0, &bg, &[]);
                        pass.set_bind_group(1, pyramid, &[]);
                        pass.dispatch_workgroups((N as u32).div_ceil(64), 1, 1);
                        draw.encode(pass);
                    });
                }
                draw.feedback(&mut enc);
                for (dst, index) in [0, N].into_iter().enumerate() {
                    enc.copy_buffer_to_buffer(&commands, index as u64 * DRAW_ARGS_BYTES, &staging,
                        dst as u64 * 4, 4);
                }
                q.submit([enc.finish()]);
                let bytes = crate::read_mapped(&ctx, &staging).unwrap();
                draw.take_feedback(q);
                assert_eq!(draw.stats().submitted_serial, draw.stats().consumed_serial);
                bytemuck::pod_read_unaligned::<[u32; 2]>(&bytes[..8])
            };
            let rejected_by = |cause| {
                let rows = draw.rejected_candidates();
                assert!(!rows.is_empty());
                assert!(rows.iter().all(|s| s.object_id == MODEL as u32 && s.parent_reason == Some(cause)));
                assert!(draw.snapshot().is_empty());
            };
            assert_eq!(two_phase(0, 1., 0.), [0, 0]);
            rejected_by("occluded by HZB");
            let [early, late] = two_phase(0, 0., 0.);
            assert!(early == 0 && late > 0 && !draw.snapshot().is_empty());
            assert!(draw.rejected_candidates().iter().all(|s| s.parent_reason.is_none()));
            let [early, late] = two_phase(1, 1., 0.);
            assert!(early > 0 && late == 0 && !draw.snapshot().is_empty());
            assert!(draw.rejected_candidates().iter().all(|s| s.parent_reason.is_none()));
            assert_eq!(two_phase(1, 0., std::f32::consts::PI), [0, 0]);
            rejected_by("object outside frustum");
        }
        draw.remove_model(q, MODEL as u32);
        assert_eq!(view_header(), [0;4]);
        let (_, coverage) = draw.gameplay_coverage();
        assert_eq!(coverage["registered_banks"], 0);
        assert_eq!(coverage["active_models_without_ray_export"], 0);
        assert_eq!(coverage["secondary_view_leaves"], 0);
        assert!(coverage["active"].as_array().unwrap().is_empty());
        assert_eq!(frame(1, 1, 0), (original, 0));
        return;
    }

    // At 90 degrees and 100 px tall, the nearest AABB depth gives
    // 0.8 px, while the projected sphere exceeds 1 px. Only the latter
    // requests the fine page in an otherwise empty startup cell.
    let o = objects[KIT];
    let paged = kit::Candidate {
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
    };
    if pressure {
        draw.offer_upload(
            12,
            KIT as u32,
            1,
            kit::Upload::test_resident(
                ObjectKind::Kit, o.material, &vertices[..4], &indices[..12], |_| Some(paged),
            ),
        );
    } else {
        draw.offer_kit(12, KIT as u32, 1, vec![paged]);
    }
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
        draw.discover_city(&city, Some(&landmarks), &cam);
        draw.update(q, &cam, 100);
        let mut enc = d.create_command_encoder(&Default::default());
        draw.clear(&mut enc);
        if pressure && id == KIT && routed {
            // A prior owner drew identical triangles. A skipped assembly
            // must not be able to borrow even the end of its index range.
            let arena = draw.arena.as_ref().unwrap();
            for bank in 0..kit::BANKS {
                enc.clear_buffer(&ib, u64::from(arena.kit_output(bank)) * 4, Some(12 * 4));
            }
        }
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
        if routed && (source.kind == ObjectKind::Landmark as u32 || (pressure && id == KIT)) {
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
            assert!(got == original, "object {id} must replay the original oriented triangles");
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
    if pressure {
        let mut row = objects[MODEL];
        row.lod_role = crate::scene::LOD_ALWAYS;
        row.lod_group = crate::scene::NO_GROUP;
        // Each distractor is an independent live parent of the same immutable
        // fixture geometry. Camera feedback must arrive from the city cull.
        q.write_buffer(
            &ob,
            (PRESSURE_FIRST * size_of::<GpuObject>()) as u64,
            bytemuck::cast_slice(&[row; PRESSURE_COUNT]),
        );
        let offer = |id: usize| {
            draw.offer_upload(
                id as u32,
                id as u32,
                1,
                kit::Upload::test_resident(
                    ObjectKind::Model, row.material, &vertices[4..8], &indices[12..24], Some,
                ),
            );
        };
        let back = || {
            let mut cam = Camera::new(Vec3::ZERO, std::f32::consts::PI, 0., 1.);
            cam.fov_y_deg = 90.;
            q.write_buffer(
                &params,
                0,
                bytemuck::bytes_of(&CullParams {
                    planes: crate::frustum_planes(cam.view_proj()).map(|v| v.to_array()),
                    view_proj: cam.view_proj().to_cols_array_2d(),
                    object_count: N as u32,
                    compact: 1,
                    group_count: 1,
                    blend_base: N as u32,
                    ..CullParams::zeroed()
                }),
            );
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
            q.submit([enc.finish()]);
            let words: Vec<u32> =
                bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &staging).unwrap());
            draw.take_feedback(q);
            let mut bits = [0u32; N.div_ceil(32)];
            for id in std::iter::once(MODEL).chain(PRESSURE_FIRST..N) {
                bits[id / 32] |= 1 << (id % 32);
            }
            assert_eq!(&words[2 * N..2 * N + bits.len()], &bits, "turned GPU cull");
            assert!(words[KIT] <= 1, "offscreen Kit must never contribute");
            assert_eq!(draw.stats().consumed_serial, draw.stats().submitted_serial);
            words[KIT]
        };
        let saved = || draw.roster()["kit_returns"].clone();
        let page_state = |bank: usize| {
            let offset = ((draw.static_pages + bank * draw.bank_pages) * 4) as u64;
            let probe = d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 4,
                usage: Usage::COPY_DST | Usage::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = d.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&draw.slots, offset, &probe, 0, 4);
            q.submit([enc.finish()]);
            let bytes = crate::read_mapped(&ctx, &probe).unwrap();
            u32::from_le_bytes(bytes[..4].try_into().unwrap())
        };
        let active_bank = || {
            draw.roster()["active"].as_array().unwrap().iter()
                .find(|item| item["object"] == KIT)
                .map(|item| item["bank"].as_u64().unwrap() as usize)
        };
        let verify_page = || {
            let bank = active_bank().expect("Kit bank must be active");
            let slot = page_state(bank);
            assert!(slot < draw.stats().slots, "current GPU physical page");
            let (_, captured) = draw.coverage_roster();
            let data = captured.iter().find(|item| item.object == KIT as u32).unwrap();
            assert!(!data.exact_replay);
            assert_eq!(&*data.slots, &[slot]);
            assert_eq!(data.clusters[0].fine_count, 12);
            let header = size_of::<Cluster>() as u64;
            let probe = d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: header + 16 + size_of::<GpuObject>() as u64,
                usage: Usage::COPY_DST | Usage::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = d.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(
                &draw.metadata, u64::from(data.cluster_base) * header, &probe, 0, header,
            );
            let first = draw.pool_first + slot * PAGE_INDICES as u32;
            enc.copy_buffer_to_buffer(&draw.indices, u64::from(first) * 4, &probe, header, 16);
            enc.copy_buffer_to_buffer(
                &ob, (KIT * size_of::<GpuObject>()) as u64, &probe,
                header + 16, size_of::<GpuObject>() as u64,
            );
            q.submit([enc.finish()]);
            let bytes = crate::read_mapped(&ctx, &probe).unwrap();
            let current: Cluster = bytemuck::pod_read_unaligned(&bytes[..header as usize]);
            assert_eq!(current.object_id, KIT as u32);
            assert_eq!(current.page as usize, draw.static_pages + bank * draw.bank_pages);
            assert_eq!(current.fine_count, 12);
            let payload: Vec<u32> =
                bytemuck::pod_collect_to_vec(&bytes[header as usize..header as usize + 16]);
            let current_object: GpuObject =
                bytemuck::pod_read_unaligned(&bytes[header as usize + 16..]);
            assert_eq!((current_object.lod_group, current_object.lod_role), (0, LOD_KIT_NEAR));
            assert_eq!(payload, [0, 3, 6, 9], "actual resident page face offsets");
            (bank, data.first_serial)
        };

        let (before_bank, before_serial) = verify_page();
        let pixels = KitPixels::new(&ctx, &draw, &ob, &vb, &ib);
        // Install before the following selection, then resolve its actual GPU cut.
        frame(KIT, true, 12);
        pixels.check(&ctx, &draw, KIT as u32, 0, true, 12);

        let turn_and_evict = || {
            back();
            for id in PRESSURE_FIRST..PRESSURE_FIRST + kit::BANKS {
                offer(id);
            }
            for _ in 0..=kit::BANKS {
                back();
            }
            assert!(active_bank().is_none(), "camera turn displaced the original bank");
            for id in PRESSURE_FIRST..N {
                offer(id);
            }
            assert_eq!(back(), 0, "old Kit must be an ordinary draw");
            assert_eq!(saved()["entries"], 1, "shortlist actually evicted a previously owned Kit");
        };
        turn_and_evict();
        assert_eq!(page_state(before_bank), MISSING, "old physical lease must be invalidated");
        draw.park();
        let parked = draw.stats();
        frame(KIT, false, 12);
        assert_eq!(draw.stats().kit_switches, parked.kit_switches);
        assert_eq!(saved()["restored"], 0, "no restoration from pre-return votes");
        let fallback = frame(KIT, true, 3);
        assert_eq!((fallback.fallback, fallback.uploaded_pages), (1, 1));
        assert_eq!(saved()["restored"], 1);
        pixels.check(&ctx, &draw, KIT as u32, 0, false, 3);
        assert_eq!(frame(KIT, true, 12).fine, 1);
        let (_, returned_serial) = verify_page();
        assert!(returned_serial > before_serial, "fresh bank ownership");
        pixels.check(&ctx, &draw, KIT as u32, 0, true, 12);

        // Produce a real old-generation A vote with no active bank, then
        // release the reservation before the next advance_kit call.
        turn_and_evict();
        frame(KIT, false, 12);
        assert_eq!(saved()["entries"], 1);
        draw.remove_kit_range(q, KIT as u32, 1);
        assert_eq!(saved()["entries"], 0);
        let replacement = GpuObject {
            first_index: replacement_first,
            material: 1,
            ..objects[KIT]
        };
        q.write_buffer(
            &ob,
            (KIT * size_of::<GpuObject>()) as u64,
            bytemuck::bytes_of(&replacement),
        );
        draw.offer_upload(
            12, KIT as u32, 1,
            kit::Upload::test_resident(
                ObjectKind::Kit, 1, &vertices[..4],
                &indices[replacement_first as usize..], |_| None,
            ),
        );
        check(KIT, replacement, false, 12, true);
        assert!(active_bank().is_none(), "old-generation GPU vote admitted replacement");
        let stats = check(KIT, replacement, true, 12, true);
        assert_eq!((stats.fine, stats.uploaded_pages), (0, 0));
        assert_eq!(saved()["restored"], 1, "replacement must use its own exact recipe");
        assert_eq!(page_state(active_bank().unwrap()), MISSING);
        pixels.check(&ctx, &draw, KIT as u32, 1, false, 12);
        return;
    }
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

// Analytical fixture projection; real hardware raster and GPU material
// resolve consume the live city row, selected cut and assembled indices.
const KIT_PIXEL_PROJECTION: &str = r#"
struct Object {
    lo: vec3f, index_count: u32,
    hi: vec3f, first_index: u32,
    base_vertex: i32, kind: u32, copy: u32, material: u32,
    lod: vec4u,
}
@group(0) @binding(0) var<storage, read> objects: array<Object>;
struct VOut {
    @builtin(position) clip: vec4f,
    @location(4) @interpolate(flat) object: u32,
    @location(5) @interpolate(flat) material: u32,
}
@vertex
fn vs(@location(0) pos: vec3f, @location(1) color: u32,
      @builtin(instance_index) inst: u32,) -> VOut {
    let o = objects[inst];
    var out: VOut;
    out.clip = vec4f(pos.x * 0.4, pos.y * 0.8, 0.5, 1.);
    out.object = inst;
    out.material = o.material + (color >> 24u);
    return out;
}
"#;

struct KitPixels {
    scene: wgpu::BindGroup,
    empty: wgpu::BindGroup,
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
}

impl KitPixels {
    fn new(
        ctx: &GpuContext, draw: &ClusterDraw, ob: &wgpu::Buffer,
        vb: &wgpu::Buffer, ib: &wgpu::Buffer,
    ) -> Self {
        let d = &ctx.device;
        let city = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let scene = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &city,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: ob.as_entire_binding() }],
        });
        let light = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[],
        });
        let empty = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &light,
            entries: &[],
        });
        draw.raster.as_ref().unwrap().install(
            d, &city, &light, KIT_PIXEL_PROJECTION,
            &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Uint32, offset: 16, shader_location: 1,
                },
            ],
        );
        Self { scene, empty, vb: vb.clone(), ib: ib.clone() }
    }

    fn check(
        &self, ctx: &GpuContext, draw: &ClusterDraw, id: u32, material: u32,
        both: bool, index_count: u32,
    ) {
        const SIZE: u32 = 8;
        const PITCH: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        const PLANE: u64 = (SIZE * PITCH) as u64;
        const RAW: u64 = (SIZE * SIZE * 8) as u64;
        let d = &ctx.device;
        let raster = draw.raster.as_ref().unwrap();
        let (_, banks) = draw.coverage_roster();
        let bank = banks.iter().find(|b| b.object == id).expect("active visibility owner");
        let ordinal = (bank.cluster_base as usize - draw.static_clusters) / draw.bank_clusters;
        let first = draw.arena.as_ref().unwrap().kit_output(ordinal);
        let mut enc = d.create_command_encoder(&Default::default());
        raster.encode_with(
            d, &mut enc, &self.scene, |p| p.set_bind_group(1, &self.empty, &[]),
            &self.vb, &self.ib, (SIZE, SIZE),
        );
        let view = raster.view().unwrap();
        let probe = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: PLANE + RAW + view.slots.len() as u64 * DRAW_ARGS_BYTES,
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            view.ids.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &probe,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0, bytes_per_row: Some(PITCH), rows_per_image: Some(SIZE),
                },
            },
            wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        );
        enc.copy_buffer_to_buffer(&view.pixels, 0, &probe, PLANE, RAW);
        enc.copy_buffer_to_buffer(
            &view.commands, view.command_offset, &probe, PLANE + RAW,
            view.slots.len() as u64 * DRAW_ARGS_BYTES,
        );
        ctx.queue.submit([enc.finish()]);
        let words: Vec<u32> =
            bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &probe).unwrap());
        for (x, y, hit) in [(0, 0, false), (5, 5, true), (2, 2, both)] {
            let at = (y * (PITCH / 4) + x * 2) as usize;
            let raw = (PLANE / 4) as usize + (y * SIZE * 2 + x * 2) as usize;
            let pixel = [words[raw], words[raw + 1]];
            if hit {
                assert_eq!(&words[at..at + 2], &[id, material], "GPU material winner");
                let (record, primitive, _) = view.decode(pixel).unwrap();
                assert_eq!(record, [id, material, bank.cluster_base, 0]);
                let (slot, _, _) =
                    crate::cluster_geometry::nanite_pages::visibility::unpack(pixel).unwrap();
                let at = ((PLANE + RAW) / 4) as usize + slot as usize * 5;
                let cmd = &words[at..at + 5];
                assert_eq!(cmd, &[index_count, 1, first, 0, slot]);
                assert!(primitive < cmd[0] / 3, "winner must lie in its current GPU slot");
            } else {
                assert_eq!(&words[at..at + 2], &[u32::MAX; 2], "clear GPU material pixel");
                assert!(view.decode(pixel).is_none());
            }
        }
    }
}
