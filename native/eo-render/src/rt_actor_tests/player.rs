//! Exercise real camera scatter and both slot spans with a tiny scene.
//! Nonzero mesh base, first index, agent index, palette and local shift.
use super::*;
use eo_agents::{AGENT_PLAYER, AgentMaterial, AgentVertex, CLASS_PERSON, GpuMesh, GpuModel, M_ATLAS};

fn library() -> Library {
    let mut lib = Library::default();
    lib.meta.clip_frames = [1; 4];
    lib.meta.atlas_res = 4;
    let mut atlas = eo_agents::people::Atlas { res: 4, ..Default::default() };
    for map in &mut atlas.maps { *map = [180, 180, 180, 255].repeat(16); }
    lib.atlases.push(atlas);
    lib.materials.push(AgentMaterial { base: [1.; 4], layer: 0, flags: M_ATLAS, ..Default::default() });
    lib.vertices.resize(5, AgentVertex::default());
    lib.indices.extend([0, 1, 2]);
    for i in 0..65_538u32 {
        let tile = i / 3;
        let x = (tile % 150) as f32 * 0.004 - 0.3;
        let y = (tile / 150) as f32 * 0.004 + 0.75;
        let pos = match i % 3 {
            0 => [x, y, 0.],
            1 => [x + 0.003, y, 0.],
            _ => [x, y + 0.003, 0.],
        };
        lib.vertices.push(AgentVertex {
            pos, normal: [0, 0, 127, 0], joints: [(tile % 2) as u8, 0, 0, 0],
            weights: [255, 0, 0, 0], ..Default::default()
        });
        lib.indices.push(i + 2);
    }
    // Distinct LOD1 starts at the final triangle. Model 0 sets the
    // normal hero capacity and is never shown. Model 1 needs both spans.
    for (first_index, index_count) in [(3, 65_535), (3, 65_538), (65_538, 3), (3, 3)] {
        lib.meshes.push(GpuMesh { first_index, index_count, base_vertex: 3, pad: [1, 2, 1], ..Default::default() });
    }
    for lod0 in [0, 1] {
        lib.models.push(GpuModel {
            meshes: [lod0, 2, 3, 3], center: [0., 1., 0.], radius: 1.,
            skeleton: 1, joints: 2, class: CLASS_PERSON, ..Default::default()
        });
    }
    // The shared high-priority flag also marks unskinned accessories.
    let accessory = lib.meshes.len() as u32;
    lib.meshes.push(GpuMesh {
        first_index: 3, index_count: 3, base_vertex: 3, ..Default::default()
    });
    lib.models.push(GpuModel {
        meshes: [accessory; 4], center: [0., 1., 0.], radius: 1.,
        class: eo_agents::CLASS_VEHICLE, ..Default::default()
    });
    lib.meta.people_models = vec![0];
    lib.meta.player_model = 0;
    lib.meta.model_names = vec!["body".into(), "live".into()];
    lib.player_live_rig = Some(eo_agents::player_rig::PlayerLiveRig {
        model: 1, palette: 1, joints: 2, bind: vec![[0.; 3]; 2],
    });
    lib.bones = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]].repeat(3);
    lib
}

#[test]
fn rt_player_lod_gpu_two_poses_and_fallback() {
    run_player("--rt-player-lod", true);
}

#[test]
fn player_caster_rollback_keeps_the_lower_shadow_tier() {
    run_player("--no-rt-player-lod", false);
}

#[test]
fn rt_skin_pose_publication_is_current_without_other_dirty_geometry() {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let opts = LookOptions { rt_shadows: true, ao: false, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        with_hero_features(HeroPeopleFeatures::NONE, || {
            rt_match::with_enabled(true, || crate::rt_scene::with_test_ray_queries(|| {
                // The ordinary single-slot path must publish even when no
                // optional player upgrade or other scene rebuild is pending.
                rt_match::player::with_player("--no-rt-player-lod", || {
                    skin_pose_publication(&ctx, opts);
                })
            }))
        })
    });
}

fn skin_pose_publication(ctx: &GpuContext, opts: LookOptions) {
    let lib = library();
    let verts = [[-12., 0., -12.], [-12., 0., 12.], [12., 0., 12.], [12., 0., -12.]]
        .map(|pos| Vertex { pos, normal: 0x00007f00, color: 0xff808080 });
    let ground = GpuObject::new(ObjectKind::Terrain, [-12., -0.01, -12.], [12., 0., 12.], 0, 6, 0);
    let d = &ctx.device;
    let q = &ctx.queue;
    let mut r = Renderer::from_parts(ctx, &verts, &[0, 1, 2, 2, 3, 0], &[ground],
        wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    r.attach_agents(ctx, &lib).unwrap();
    r.look.set_options(d, LookOptions { sky: r.look.options.sky, ..opts });
    r.look.set_time_of_day(10.);
    let scene = r.rt_scene().unwrap();
    let gpu = r.agents.get().unwrap();
    let cam = Camera::new(Vec3::new(0., 1., 2.), 0., 0., 16. / 9.);
    gpu.update(q, &cam, &r.look, 0.);

    // The actual production scene update, isolated from other frame work
    // that can accidentally dirty static, vehicle or vegetation geometry.
    let step = || {
        let mut enc = d.create_command_encoder(&Default::default());
        scene.skin_people(&mut enc, gpu, cam.eye, None);
        scene.update(&mut enc, cam.eye);
        q.submit([enc.finish()]);
    };
    let mut quiet = false;
    for _ in 0..16 {
        let before = scene.stats();
        step();
        let after = scene.stats();
        if scene.live() && before.blas_builds == after.blas_builds
            && before.tlas_builds == after.tlas_builds
        {
            quiet = true;
            break;
        }
    }
    assert!(quiet, "static scene and library did not settle");
    assert_eq!(scene.stats().skin_people, 0);

    // The fixture's model 1 LOD1 is exactly one triangle controlled by
    // joint 1. Under the rollback switch it fits the ordinary near slot.
    let mesh = lib.meshes[lib.models[1].meshes[1] as usize];
    assert_eq!(mesh.index_count, 3);
    let mut center = Vec3::ZERO;
    for i in &lib.indices[mesh.first_index as usize..mesh.first_index as usize + 3] {
        let v = &lib.vertices[(mesh.base_vertex as u32 + *i) as usize];
        assert_eq!(v.joints[0], 1);
        center += Vec3::from(v.pos) / 3.;
    }
    let source = format!(r#"
@group(1) @binding(0) var<storage, read_write> out: vec4f;
fn visibility(x: f32, y: f32) -> f32 {{
    return rt_sun_visibility_primary(vec3f(x, y, 1.), vec3f(0., 0., -1.), 0.001, 2.).x;
}}
@compute @workgroup_size(1)
fn probe() {{
    out = vec4f(visibility({x:.9}, {y:.9}), visibility({moved:.9}, {y:.9}),
                visibility({posed:.9}, {y:.9}), 1.);
}}
"#, x = center.x, y = center.y, moved = center.x + 0.75, posed = center.x + 1.);
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("same-membership skin probe"),
        source: wgpu::ShaderSource::Wgsl(crate::rt_scene::module_source(&source).into()),
    });
    let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            count: None,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        }],
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&layout),
        module: &module,
        entry_point: Some("probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 16, usage, mapped_at_creation: false,
    });
    let result = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let staging = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: result.as_entire_binding() }],
    });
    let visibility = || -> [f32; 4] {
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&result, 0, &staging, 0, 16);
        q.submit([enc.finish()]);
        bytemuck::pod_read_unaligned(&read_mapped(ctx, &staging).unwrap())
    };
    assert_eq!(visibility(), [1., 1., 1., 1.]);
    let actor = GpuAgent { model: 1, flags: AGENT_PLAYER, scale: 1., rot: [0., 0., 0., 1.],
        color: u32::MAX, ..Default::default() };
    let mut rows = lib.bones[3..].to_vec();
    let mut slot = None;
    for (i, expected) in [[0., 1., 1., 1.], [1., 0., 1., 1.], [1., 1., 0., 1.]]
        .into_iter().enumerate()
    {
        // First change both the frame upload and live joint; then change
        // only the palette with exactly the same actor index/model/position.
        if i < 2 {
            gpu.upload(q, &[GpuAgent { pos: [if i == 0 { 0. } else { 0.5 }, 0., 0.], ..actor }]);
        }
        rows[3][3] = i as f32 * 0.25;
        assert_eq!(gpu.upload_hero_player(q, &rows), 96);
        gpu.update(q, &cam, &r.look, 0.);
        let before = scene.stats();
        step();
        let after = scene.stats();
        assert_eq!((after.skin_people, after.skin_triangles), (1, 1));
        assert_eq!(after.blas_builds, before.blas_builds + 1, "skin frame {i}");
        assert_eq!(after.built_triangles, before.built_triangles + 1, "skin frame {i}");
        assert_eq!(after.tlas_builds, before.tlas_builds + 1, "skin frame {i}");
        let pick = scene.selected_skin(1).unwrap();
        assert_eq!((pick.agent, pick.model, pick.lod), (0, 1, 1));
        assert_eq!(*slot.get_or_insert(pick.slot), pick.slot);
        assert_eq!(visibility(), expected, "skin frame {i}");
    }

    // Retirement still publishes once to remove the old caster, while
    // an already empty selection introduces no extra BLAS/TLAS work.
    let before = scene.stats();
    gpu.retire_simulation(q);
    gpu.update(q, &cam, &r.look, 0.);
    step();
    let retired = scene.stats();
    assert_eq!(retired.skin_people, 0);
    assert_eq!(retired.skin_triangles, 0);
    assert!(scene.selected_skin(1).is_none());
    assert_eq!(retired.blas_builds, before.blas_builds);
    assert_eq!(retired.tlas_builds, before.tlas_builds + 1);
    assert_eq!(visibility(), [1., 1., 1., 1.]);
    step();
    let idle = scene.stats();
    assert_eq!((idle.blas_builds, idle.tlas_builds), (retired.blas_builds, retired.tlas_builds));
    assert_eq!(visibility(), [1., 1., 1., 1.]);
}

// A one-person library with an unambiguous vehicle-prefix/person-suffix
// split. All LODs use the same four authored vertices. There are no other
// opaque dynamic objects at the test pixel and no hero overlay.
pub(super) fn people_receiver_library() -> Library {
    let mut lib = Library::default();
    lib.meta.clip_frames = [1; 4];
    lib.meta.atlas_res = 4;
    lib.atlases.push(eo_agents::people::Atlas {
        res: 4,
        maps: [
            [190, 125, 80, 255].repeat(16),
            [128, 128, 255, 255].repeat(16),
            [255, 215, 0, 255].repeat(16),
        ],
        ..Default::default()
    });
    lib.materials.push(AgentMaterial {
        base: [1.; 4], layer: -1, params: [0.7, 0.0, 0.0, 0.0],
        ..Default::default()
    });
    lib.materials.push(AgentMaterial {
        base: [1.; 4], layer: 0,
        flags: M_ATLAS | (eo_agents::M_ROLE_CLOTH << eo_agents::M_PERSON_ROLE_SHIFT),
        params: [1.0, 0.0, 0.0, 0.0], ..Default::default()
    });
    // This car mesh provides a real prefix but its model is never uploaded.
    for pos in [[-0.5, 0., 0.], [0.5, 0., 0.], [0., 1., 0.]] {
        lib.vertices.push(AgentVertex { pos, normal: [0, 0, 127, 0], ..Default::default() });
    }
    lib.indices.extend([0, 1, 2]);
    lib.meshes.push(GpuMesh { first_index: 0, index_count: 3, base_vertex: 0, ..Default::default() });
    // Explicit source UVs, authored cloth role, fully weighted live body joint.
    for (pos, uv) in [
        ([-0.5, 0.4, 0.], [0, 0]),
        ([0.5, 0.4, 0.], [65535, 0]),
        ([0.5, 1.6, 0.], [65535, 65535]),
        ([-0.5, 1.6, 0.], [0, 65535]),
    ] {
        lib.vertices.push(AgentVertex {
            pos, normal: [0, 0, 127, 0], uv, joints: [0, 0, 0, 0],
            weights: [255, 0, 0, 0],
            tag: eo_agents::tag_with_role(1, 0, eo_agents::M_ROLE_CLOTH),
        });
    }
    lib.indices.extend([0, 1, 2, 0, 2, 3]);
    lib.meshes.push(GpuMesh {
        first_index: 3, index_count: 6, base_vertex: 3,
        pad: [1, 2, 1], ..Default::default()
    });
    lib.models.push(GpuModel {
        meshes: [0; 4], center: [0., 0.5, 0.], radius: 1.,
        class: eo_agents::CLASS_VEHICLE, ..Default::default()
    });
    lib.models.push(GpuModel {
        meshes: [1; 4], center: [0., 1., 0.], radius: 1.,
        skeleton: 1, joints: 2, class: CLASS_PERSON, ..Default::default()
    });
    lib.meta.people_models = vec![1];
    lib.meta.model_names = vec!["fixture-car".into(), "fixture-live-person".into()];
    lib.meta.player_model = 1;
    lib.player_live_rig = Some(eo_agents::player_rig::PlayerLiveRig {
        model: 1, palette: 1, joints: 2, bind: vec![[0.; 3]; 2],
    });
    lib.bones = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]].repeat(3);
    lib
}

#[test]
fn rt_people_receiver_wins_native_materials_and_draws_one_opaque_path() {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    // The native receiver targets and direct-illumination dispatch must
    // agree on the layout even when this fixture has no artificial lamps.
    let opts = LookOptions {
        physical_materials: true,
        lighting: crate::look::LightingOptions {
            rt_gi: true, rt_reflect: true, ..crate::look::LightingOptions::OFF
        },
        rt_shadows: true, restir_di: true, ao: false, ..Default::default()
    };
    let run = |enabled| {
        with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
            with_hero_features(HeroPeopleFeatures::NONE, || {
                rt_match::with_enabled(true, || crate::rt_scene::with_test_ray_queries(|| {
                    rt_match::player::with_player("--no-rt-player-lod", || {
                        crate::agents::people_receiver::with_setting(enabled, || {
                            people_receiver_frame(&ctx, opts, enabled, false)
                        })
                    })
                }))
            })
        })
    };
    let off = run(false);
    let on = run(true);
    assert_eq!(off.paths, [0, 1], "rollback must draw the ordinary person after the composite");
    assert_eq!(on.paths, [1, 0], "admitted receiver must draw the exact opaque range once");
    assert_eq!(off.depth, on.depth, "receiver routing changed final native depth");
    assert_eq!(off.command, on.command, "the same native camera indirect command must draw");
    assert_eq!(off.normal, 0, "late-only person must leave the early sky G-buffer empty");
    assert_eq!(off.diffuse, [0.; 4]);
    // RGB10A2 alpha is 1 for a person winner. RGB encodes the material
    // normal and the half-float B target contains its Lambertian response.
    assert_eq!(on.normal >> 30, 1);
    let nx = on.normal & 1023;
    let ny = (on.normal >> 10) & 1023;
    let nz = (on.normal >> 20) & 1023;
    assert!((400..=624).contains(&nx) && (400..=624).contains(&ny) && nz > 900,
        "wrong native person normal: {nx} {ny} {nz}");
    assert!(on.diffuse.iter().all(|v| v.is_finite())
        && on.diffuse[..3].iter().all(|v| *v > 0.),
        "missing actual person diffuse factor: {:?}", on.diffuse);
    assert!(on.diffuse[0] > on.diffuse[1] && on.diffuse[1] > on.diffuse[2],
        "lost the uploaded atlas channel ordering: {:?}", on.diffuse);
}

#[test]
#[ignore = "native ray queries, run alone to hold the process-wide people shading switches fixed"]
fn rt_player_sampled_material_roundtrips_k_without_changing_lit_color_gpu() {
    let ctx = crate::rt_scene::test_context().expect("material proof needs native ray queries");
    let cloth_class = if crate::agents::people_shading() || crate::agents::people_lamps() { 2 } else { 0 };
    let opts = LookOptions {
        physical_materials: true,
        lighting: crate::look::LightingOptions {
            rt_gi: true, rt_reflect: true, ..crate::look::LightingOptions::OFF
        },
        rt_shadows: true, restir_di: true, ao: false, ..Default::default()
    };
    // Same admitted player receiver and real sun, GI and reflection passes
    // in both cases. The material witness alone changes.
    let run = |sample| {
        with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
            with_hero_features(HeroPeopleFeatures::NONE, || {
                rt_match::with_enabled(true, || crate::rt_scene::with_test_ray_queries(|| {
                    rt_match::player::with_player("--no-rt-player-lod", || {
                        crate::agents::people_receiver::with_setting(true, || {
                            crate::agents::people_receiver::with_material_samples_setting(sample, || {
                                people_receiver_frame(&ctx, opts, true, true)
                            })
                        })
                    })
                }))
            })
        })
    };
    let off = run(false);
    let on = run(true);
    assert_eq!(off.paths, [1, 0]);
    assert_eq!(on.paths, off.paths);
    assert_eq!(on.depth, off.depth);
    assert_eq!(on.command, off.command);
    assert_eq!(on.normal, off.normal);
    assert_eq!(on.diffuse, off.diffuse);
    let ordinary = off.material.unwrap();
    let sampled = on.material.unwrap();
    assert_eq!(ordinary.body_mask, sampled.body_mask);
    assert!(ordinary.body_mask.iter().filter(|&&is_body| is_body).count() > 16);
    let count = ordinary.body_mask.len();
    for (name, stride, a, b) in [
        ("HDR", 8, &ordinary.hdr, &sampled.hdr),
        ("display", 4, &ordinary.display, &sampled.display),
    ] {
        assert_eq!((a.len(), b.len()), (count * stride, count * stride));
        if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
            panic!("material witness changed {name} pixel {} byte {}: {} vs {}",
                i / stride, i % stride, a[i], b[i]);
        }
    }
    let read_halves = |bytes: &[u8]| {
        [0, 2, 4, 6].map(|i| u16::from_le_bytes([bytes[i], bytes[i + 1]]))
    };
    // The fixture's authored atlas is constant [190,125,80] sRGB
    // and AO=173. Allow hardware sRGB conversion rounding by two
    // 10-bit codes, but require exact integer role and AO packing.
    let pigment = [190., 125., 80.].map(|c| {
        (1023. * eo_agents::srgb_to_linear(c / 255.).sqrt()).round() as u16
    });
    let mut evaluated_key = 0;
    let mut visible = 0;
    let mut tagged = 0;
    let mut legacy = 0;
    for (i, &body) in sampled.body_mask.iter().enumerate() {
        let previous = read_halves(&ordinary.key[i * 8..i * 8 + 8]);
        let current = read_halves(&sampled.key[i * 8..i * 8 + 8]);
        if !body {
            assert_eq!(current, previous, "witness leaked outside person pixel {i}");
            continue;
        }
        assert_eq!(previous, [0; 4], "the original person key target must stay zero");
        assert!(current.iter().all(|w| (0x8800..=0xc7ff).contains(w)),
            "material witness missing or changed by render-target conversion at {i}: {current:x?}");
        let payload = current.map(|w| w - 0x8800);
        let hdr = read_halves(&sampled.hdr[i * 8..i * 8 + 8]).map(crate::scene_light::f16_to_f32);
        assert!(hdr[..3].iter().all(|x| x.is_finite()), "invalid body light at {i}");
        visible += usize::from(hdr[..3].iter().any(|&x| x > 0.) &&
            sampled.display[i * 4..i * 4 + 3].iter().any(|&x| x != 0));
        let vertex_role = u32::from(payload[0] >> 10);
        match vertex_role {
            eo_agents::M_ROLE_CLOTH => tagged += 1,
            eo_agents::M_ROLE_NONE => legacy += 1,
            _ => panic!("unexpected vertex role {vertex_role} at {i}"),
        }
        assert_eq!((payload[2] >> 10) & 3, cloth_class, "wrong resolved class at {i}");
        assert_eq!(payload[1] >> 10, eo_agents::M_ROLE_CLOTH as u16);
        for c in 0..3 {
            assert!((payload[c] & 1023).abs_diff(pigment[c]) <= 2,
                "wrong decoded pigment at pixel {i} channel {c}: {payload:x?}");
        }
        assert_eq!(payload[3] >> 6, 173, "wrong packed authored AO at {i}");
        let key = (payload[2] >> 12) | ((payload[3] & 63) << 2);
        evaluated_key += usize::from(key != 0);
    }
    assert!(visible > 16, "missing actual HDR and display RGB on the receiver");
    assert!(tagged > 16 && legacy > 16, "lost independently packed vertex or atlas role");
    assert!(evaluated_key > 0, "no actual evaluated sun-key material witness");
}

struct MaterialReceiverFixture {
    body_mask: Vec<bool>,
    key: Vec<u8>,
    hdr: Vec<u8>,
    display: Vec<u8>,
}

struct ReceiverFixture {
    paths: [u32; 2],
    depth: Vec<u8>,
    command: [u32; 5],
    normal: u32,
    diffuse: [f32; 4],
    material: Option<MaterialReceiverFixture>,
}

fn people_receiver_frame(ctx: &GpuContext, opts: LookOptions, enabled: bool, capture_material: bool) -> ReceiverFixture {
    use crate::rt_composite::GSlot;
    let mut lib = people_receiver_library();
    if capture_material {
        // Preserve the same two triangles and material. Only the second
        // triangle has legacy vertices with no authored role. Both still
        // use the explicitly tagged cloth atlas, so a swapped or copied
        // pair of role lanes cannot pass this check.
        let corners = [3usize, 5, 6].map(|i| {
            let mut vertex = lib.vertices[i];
            vertex.tag &= !eo_agents::VERTEX_ROLE_MASK;
            vertex
        });
        lib.vertices.truncate(6);
        lib.vertices.extend(corners);
        lib.indices[6..9].copy_from_slice(&[3, 4, 5]);
        for texel in lib.atlases[0].maps[2].chunks_exact_mut(4) {
            texel[0] = 173;
        }
    }
    assert_eq!(crate::agents::person_mesh_split_with(&lib, true), Some(1));
    let d = &ctx.device;
    let q = &ctx.queue;
    let verts = [[-12., 0., -12.], [-12., 0., 12.], [12., 0., 12.], [12., 0., -12.]]
        .map(|pos| Vertex { pos, normal: 0x00007f00, color: 0xff808080 });
    let ground = GpuObject::new(ObjectKind::Terrain, [-12., -0.01, -12.], [12., 0., 12.], 0, 6, 0);
    let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut r = Renderer::from_parts(ctx, &verts, &[0, 1, 2, 2, 3, 0], &[ground], color_format, 1).unwrap();
    r.attach_agents(ctx, &lib).unwrap();
    r.look.set_options(d, LookOptions { sky: r.look.options.sky, ..opts });
    r.look.set_time_of_day(if capture_material { 12. } else { 10. });
    let gpu = r.agents.get().unwrap();
    assert!(gpu.enabled());
    assert_eq!(gpu.compact_pipeline_reason(), None, "ordinary full agent path unavailable");
    assert_eq!(gpu.people_receiver_ranges().len(), usize::from(enabled));
    if enabled {
        assert_eq!(gpu.people_receiver_ranges()[0], 1..2);
    }
    r.set_keep_depth(true);
    assert_eq!(gpu.people_receiver_ready(), enabled, "opaque people receiver failed its requested gate");
    let comp = r.rt_composite.as_ref().expect("actual RT composite");
    assert!(r.rt_receivers && r.rt_scene().is_some(), "native RT scene and receiver targets required");

    const W: u32 = 64;
    const H: u32 = 64;
    let extent = wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 };
    let texture = |label, format, usage| d.create_texture(&wgpu::TextureDescriptor {
        label: Some(label), size: extent, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[],
    });
    let color_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
        | if capture_material { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() };
    let color = texture("people-receiver-output", color_format, color_usage);
    let depth = texture("people-receiver-final-depth", crate::DEPTH_FORMAT,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC);
    let color_view = color.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());
    let cam = Camera::new(Vec3::new(0., 1., 2.), 0., 0., 1.);
    let person = GpuAgent {
        model: 1, flags: AGENT_PLAYER, scale: 1., rot: [0., 0., 0., 1.],
        color: u32::MAX, ..Default::default()
    };
    let di_frame = || r.restir_di.as_ref().expect("receiver DI pass").lock().unwrap().frame_idx;
    let encode = || {
        let mut enc = d.create_command_encoder(&Default::default());
        let paths = gpu.sampled_people_paths(|| r.encode(&mut enc, &color_view, None, &depth_view, None));
        q.submit([enc.finish()]);
        paths
    };
    // Warm without a body. A stale command or previous camera readback
    // cannot have the expected player footprint or scatter entry.
    assert_eq!(gpu.upload(q, &[]), 0);
    r.update(q, &cam);
    encode();
    assert_eq!(gpu.upload(q, &[person]), 1);
    assert_eq!(gpu.upload_hero_player(q, &lib.bones[3..]), 96);
    r.update(q, &cam);
    let before = di_frame();
    let shadow_before = capture_material.then(|| r.rt_shadow().expect("native sun shadow pass").stats().traced_frames);
    let paths = encode();
    assert_eq!(di_frame(), before + 1, "receiver frame must encode DI");
    let routes = r.restir_receiver_report();
    assert_eq!(routes["active"], true, "{routes}");
    assert_eq!(routes["people"]["owner"], if enabled { "megalights" } else { "raster" }, "{routes}");
    if let Some(before) = shadow_before {
        assert_eq!(r.rt_shadow().unwrap().stats().traced_frames, before + 1,
            "sample witness must survive an actual primary sun shadow dispatch");
    }
    assert_eq!(gpu.people_receiver_slots(), u32::from(enabled));
    let scene = r.rt_scene().unwrap();
    assert!(scene.live(), "no live acceleration structure in receiver frame");
    let normal = comp.view(GSlot::N).expect("normal target");
    let diffuse = comp.view(GSlot::B).expect("diffuse target");
    assert_eq!(normal.texture().format(), wgpu::TextureFormat::Rgb10a2Unorm);
    assert_eq!(diffuse.texture().format(), wgpu::TextureFormat::Rgba16Float);
    let copy = |texture: &wgpu::Texture, aspect, bpp: u32| {
        let row = W * bpp;
        assert_eq!(row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
        let dst = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: u64::from(row * H),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect },
            wgpu::TexelCopyBufferInfo {
                buffer: &dst, layout: wgpu::TexelCopyBufferLayout {
                    offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H),
                },
            },
            extent,
        );
        q.submit([enc.finish()]);
        read_mapped(ctx, &dst).unwrap()
    };
    let scene_depth = r.scene_depth(&depth_view);
    for tex in [scene_depth.texture(), normal.texture(), diffuse.texture()] {
        assert_eq!((tex.width(), tex.height(), tex.sample_count()), (W, H, 1));
        assert!(tex.usage().contains(wgpu::TextureUsages::COPY_SRC));
    }
    let depth = copy(scene_depth.texture(), wgpu::TextureAspect::DepthOnly, 4);
    let normals = copy(normal.texture(), wgpu::TextureAspect::All, 4);
    let diffuse = copy(diffuse.texture(), wgpu::TextureAspect::All, 8);
    let material = capture_material.then(|| {
        let key = comp.view(GSlot::K).expect("actual sun direct target");
        let hdr = r.look.hdr_target(W, H);
        for tex in [key.texture(), hdr.texture()] {
            assert_eq!((tex.width(), tex.height(), tex.sample_count()), (W, H, 1));
            assert_eq!(tex.format(), wgpu::TextureFormat::Rgba16Float);
            assert!(tex.usage().contains(wgpu::TextureUsages::COPY_SRC));
        }
        MaterialReceiverFixture {
            body_mask: normals.chunks_exact(4).map(|p| u32::from_le_bytes(p.try_into().unwrap()) >> 30 == 1).collect(),
            key: copy(key.texture(), wgpu::TextureAspect::All, 8),
            hdr: copy(hdr.texture(), wgpu::TextureAspect::All, 8),
            display: copy(&color, wgpu::TextureAspect::All, 4),
        }
    });
    let center = (H as usize / 2) * W as usize + W as usize / 2;
    let z = f32::from_le_bytes(depth[center * 4..center * 4 + 4].try_into().unwrap());
    let projected = cam.view_proj() * Vec3::new(0., 1., 0.).extend(1.);
    assert!(z.is_finite() && (z - projected.z / projected.w).abs() < 1e-4,
        "the sole player at z=0 must actually win final depth: {z}");
    // The upper half sees sky behind the quad. Every player pixel
    // there must carry an opaque normal only on the receiver arm.
    // Ground can legitimately write behind the lower half on rollback.
    let mut hit = 0;
    for i in 0..(W * H / 2) as usize {
        let z = f32::from_le_bytes(depth[i * 4..i * 4 + 4].try_into().unwrap());
        let n = u32::from_le_bytes(normals[i * 4..i * 4 + 4].try_into().unwrap());
        let body = (z - projected.z / projected.w).abs() < 1e-4;
        if body {
            hit += 1;
        } else {
            assert_eq!(z, 0., "unexpected upper background at {i}");
        }
        if enabled && body {
            assert_eq!(n >> 30, 1, "missing opaque normal at {i}");
        } else {
            assert_eq!(n, 0, "spurious early normal at {i}");
            assert_eq!(&diffuse[i * 8..i * 8 + 8], &[0u8; 8], "spurious early diffuse at {i}");
        }
    }
    let corner = cam.view_proj() * Vec3::new(0.5, 1.6, 0.).extend(1.);
    let width = corner.x / corner.w * W as f32;
    let height = corner.y / corner.w * H as f32 * 0.5;
    assert!(width > 4. && height > 4.);
    assert!(((width.floor() * height.floor())..=(width.ceil() * height.ceil())).contains(&(hit as f32)),
        "unexpected upper footprint: {hit} for {width} x {height}");
    let normal = u32::from_le_bytes(normals[center * 4..center * 4 + 4].try_into().unwrap());
    let diffuse = [0, 1, 2, 3].map(|c| {
        let at = center * 8 + c * 2;
        crate::scene_light::f16_to_f32(u16::from_le_bytes(diffuse[at..at + 2].try_into().unwrap()))
    });
    // Actual current camera command, not a registration count. Model 1
    // occupies the sole suffix mesh and no prefix vehicle was uploaded.
    let commands = gpu.commands_readback(ctx).unwrap();
    assert_eq!(commands[0][1], 0);
    assert_eq!(commands[1], [6, 1, 3, 3, 0]);
    let witness = gpu.player_trace_sample().expect("native camera witness");
    assert_eq!(witness["state"], "current", "{witness}");
    assert_eq!(witness["subject_origin"], "live_palette");
    assert_eq!(witness["source"], witness["current"]);
    assert_eq!(witness["model"], 1);
    assert_eq!(witness["camera"]["mesh"], 1);
    assert_eq!(witness["camera"]["scatter_entry"], 0);
    assert_eq!(witness["camera"]["indices"], 6);
    ReceiverFixture { paths, depth, command: commands[1], normal, diffuse, material }
}

fn run_player(switch: &str, enabled: bool) {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let opts = LookOptions { rt_shadows: true, ao: false, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        with_hero_features(HeroPeopleFeatures::NONE, || {
            rt_match::with_enabled(true, || crate::rt_scene::with_test_ray_queries(|| {
                rt_match::player::with_player(switch, || draw_player(&ctx, opts, enabled));
            }))
        })
    });
}

// This compares a mapped GPU command and its packed owner with the joined
// actor report. The readback contains no shaded pixels or ray intersections.
fn submitted_player(report: &serde_json::Value) -> &serde_json::Value {
    let skin = &report["skeletal"];
    assert_eq!(skin["source"], report["current"], "{report}");
    assert_eq!(skin["invalid_commands"], 0, "{report}");
    assert_eq!(skin["invalid_ray_picks"], 0, "{report}");
    let mut players = skin["actors"].as_array().unwrap().iter().filter(|a| a["player"] == true);
    let actor = players.next().expect("player in the camera scatter");
    assert!(players.next().is_none(), "{report}");
    assert_eq!(actor["agent_index"], report["agent_index"]);
    assert_eq!(actor["model"], report["model"]);
    for field in ["mesh", "lod", "instance", "indices", "first_index", "source_first_index", "base_vertex"] {
        assert_eq!(actor[field], report["camera"][field], "{field}: {report}");
    }
    if !actor["velocity"].is_null() {
        assert_eq!(actor["velocity"]["shared_camera_command"], true);
        assert!(actor["velocity"]["pixel_vectors"].is_null());
    }
    actor
}

fn draw_player(ctx: &GpuContext, opts: LookOptions, enabled: bool) {
    let lib = library();
    let verts = [[-12., 0., -12.], [-12., 0., 12.], [12., 0., 12.], [12., 0., -12.]]
        .map(|pos| Vertex { pos, normal: 0x00007f00, color: 0xff808080 });
    let obj = GpuObject::new(ObjectKind::Terrain, [-12., -0.01, -12.], [12., 0., 12.], 0, 6, 0);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut r = Renderer::from_parts(ctx, &verts, &[0, 1, 2, 2, 3, 0], &[obj], format, 1).unwrap();
    r.attach_agents(ctx, &lib).unwrap();
    r.look.set_options(&ctx.device, LookOptions { sky: r.look.options.sky, ..opts });
    r.look.set_time_of_day(10.);
    let scene = r.rt_scene().unwrap();
    let gpu = r.agents.get().unwrap();
    let targets = Targets::new(&ctx.device, 160, 90, format, 1);
    let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None, size: wgpu::Extent3d { width: 160, height: 90, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
    });
    let view = color.create_view(&Default::default());
    let player = GpuAgent { model: 1, flags: AGENT_PLAYER, scale: 1., rot: [0., 0., 0., 1.],
        color: u32::MAX, ..Default::default() };
    let hidden = GpuAgent { model: 0, flags: 0, pos: [500., 0., 0.], ..player };
    let accessory = GpuAgent { model: 2, flags: AGENT_PLAYER, ..hidden };
    gpu.upload(&ctx.queue, &[hidden, player, accessory]);
    // Follow the C0 command's first_instance into the actual scatter buffer.
    // A mesh can serve multiple rows and tiers. Ignore atomic insertion order.
    let c0_entries = |cmd: [u32; 5]| {
        let [_, count, _, _, first] = cmd;
        let cap = crate::agents::AGENT_CAPACITY;
        assert!(count > 0 && count <= cap && first >= cap && first <= 2 * cap - count);
        let size = u64::from(count) * 4;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-c0-scatter"), size, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&gpu.test_visible, u64::from(first) * 4, &staging, 0, size);
        ctx.queue.submit([enc.finish()]);
        let mut entries: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(ctx, &staging).unwrap());
        entries.sort_unstable();
        entries
    };
    if !enabled {
        // Same close rig, palette and camera. A witness alone must not promote C0.
        assert_eq!(gpu.upload_hero_player(&ctx.queue, &lib.bones[3..]), 96);
        let cam = Camera::new(Vec3::new(0., 1., 2.), 0., 0., 16. / 9.);
        r.update(&ctx.queue, &cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &view, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
        assert_ne!(r.look.encoded_shadow_mask() & 1, 0);
        let cmds = gpu.commands_readback(ctx).unwrap();
        let report = gpu.player_trace_sample().unwrap();
        assert_eq!(report["state"], "current", "{report}");
        assert_eq!(report["requested"], false, "{report}");
        assert_eq!(report["camera"]["scatter_entry"], 1, "{report}");
        assert_eq!(report["skin_admission"]["decision"], "rollback");
        let actor = submitted_player(&report);
        assert_ne!(actor["ray"]["same_pose_input"], true, "{report}");
        let mid = lib.models[1].meshes[2] as usize;
        assert_eq!(c0_entries(cmds[2 * lib.meshes.len() + mid]), [1 | (2 << 28)]);
        return;
    }
    let draw = |shift: f32, distance, lod: u32| {
        let mut rows = lib.bones[3..].to_vec();
        rows[3][3] = shift;
        assert_eq!(gpu.upload_hero_player(&ctx.queue, &rows), 96);
        assert!(gpu.player_trace_sample().unwrap()["camera"].is_null());
        let cam = Camera::new(Vec3::new(0., 1., distance), 0., 0., 16. / 9.);
        r.update(&ctx.queue, &cam);
        let before = scene.stats();
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &view, None, &targets.depth, None);
        let after = scene.stats();
        assert_eq!(after.skin_people, 1);
        // Other scene builds can share a frame with this skin dispatch.
        assert!(after.blas_builds > before.blas_builds);
        assert!(after.tlas_builds > before.tlas_builds);
        let p = scene.selected_skin(1).unwrap();
        assert_eq!((p.agent, p.lod), (1, lod));
        let (rt, v, i) = scene.player_ranges(p.slot);
        let mesh = lib.meshes[lib.models[1].meshes[lod as usize] as usize];
        let count = u64::from(mesh.index_count);
        assert_eq!(p.key.vcount, mesh.index_count);
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: count * 24, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        enc.copy_buffer_to_buffer(rt, v, &staging, 0, count * 20);
        enc.copy_buffer_to_buffer(rt, i, &staging, count * 20, count * 4);
        ctx.queue.submit([enc.finish()]);
        let bytes = read_mapped(ctx, &staging).unwrap();
        let report = gpu.player_trace_sample().unwrap();
        assert_eq!(report["state"], "current", "{report}");
        assert_eq!(report["source_age_frames"], 0);
        assert_eq!(report["flagged_upload"]["records"], 2);
        assert_eq!(report["flagged_upload"]["people"], 1);
        assert_eq!(report["flagged_upload"]["nonperson"], 1);
        assert_eq!(report["flagged_upload"]["person_index"], 1);
        assert_eq!(report["subject_origin"], "live_palette");
        assert_eq!(report["camera"]["scatter_entry"], 1 | (lod << 28), "{report}");
        assert_eq!(report["same_indexed_mesh"], true, "{report}");
        let actor = submitted_player(&report);
        assert_eq!(actor["agent_index"], 1);
        assert_eq!(actor["ray"]["slot"], p.slot);
        assert_eq!(actor["ray"]["same_pose_input"], true);
        assert!(actor["ray"]["intersection_pixels"].is_null());
        // Read the actual indirect list shared by cascade zero and its virtual pages.
        assert_ne!(r.look.encoded_shadow_mask() & 1, 0);
        let cmds = gpu.commands_readback(ctx).unwrap();
        let n = lib.meshes.len();
        let id = lib.models[1].meshes[lod as usize] as usize;
        assert_eq!(cmds[2 * n + id][1], 1);
        assert_eq!(&cmds[2 * n + id][..4], &cmds[id][..4]);
        assert_eq!(c0_entries(cmds[2 * n + id]), [1 | (lod << 28)]);
        let (positions, indices) = bytes.split_at(count as usize * 20);
        let mut moving = None;
        for (j, word) in indices.chunks_exact(4).enumerate() {
            let local = u32::from_le_bytes(word.try_into().unwrap());
            let raw = lib.indices[mesh.first_index as usize + j];
            let abs = mesh.base_vertex as u32 + raw;
            assert_eq!(local + p.key.src_first, abs);
            let v = lib.vertices[abs as usize];
            let at = local as usize * 20;
            let got = Vec3::from_array(bytemuck::pod_read_unaligned(&positions[at..at + 12]));
            let mut expected = Vec3::from(v.pos);
            if v.joints[0] == 1 { expected.x += shift; moving = Some(got.x); }
            assert!(got.distance(expected) < 1e-5, "vertex {j}, {got} vs {expected}");
        }
        moving.unwrap()
    };
    let start = draw(0., 2., 0);
    let moved = draw(0.25, 2., 0);
    assert!((moved - start - 0.25).abs() < 1e-5);
    // Repeat the palette-only change on the ordinary LOD1 skin path.
    let far = gpu.tiers().ped_radius[0] + 1.;
    let start = draw(0.1, far, 1);
    let moved = draw(0.35, far, 1);
    assert!((moved - start - 0.25).abs() < 1e-5);
    let previous = gpu.player_trace_sample().unwrap();
    assert_eq!(gpu.upload_hero_player(&ctx.queue, &[]), 0);
    assert_eq!(gpu.player_trace_sample().unwrap(), previous);
    // Leave the camera map in flight across a round trip with no
    // intervening regional encode. Neither a late completion nor the old
    // CPU admission may be published as the returning view.
    let waiting_cam = Camera::new(Vec3::new(0., 1., far), 0., 0., 16. / 9.);
    r.update(&ctx.queue, &waiting_cam);
    let mut pending = ctx.device.create_command_encoder(&Default::default());
    r.encode(&mut pending, &view, None, &targets.depth, None);
    let submission = ctx.queue.submit([pending.finish()]);
    assert!(scene.player_skin_witness().is_some());
    r.invalidate_planet_history();
    assert!(scene.player_skin_witness().is_none());
    r.invalidate_planet_history();
    ctx.device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: None,
    }).unwrap();
    let cut = gpu.player_trace_sample().unwrap();
    assert_eq!(cut["source"]["epoch"], previous["current"]["epoch"], "{cut}");
    assert_eq!(cut["source"]["frame"].as_u64().unwrap(),
        previous["current"]["frame"].as_u64().unwrap() + 1);
    assert_ne!(cut["current"]["epoch"], previous["current"]["epoch"]);
    assert_eq!(cut["state"], "unavailable", "{cut}");
    assert!(cut["source_age_frames"].is_null() && cut["camera"].is_null());
    assert!(cut["skin_admission"].is_null());
    assert!(cut["skeletal"].is_null());
    draw(0.15, 2., 0);
    let fresh = gpu.player_trace_sample().unwrap();
    assert_eq!(fresh["current"]["epoch"], cut["current"]["epoch"]);
    assert_eq!(fresh["current"]["upload"], previous["current"]["upload"]);
    assert_eq!(fresh["state"], "current", "{fresh}");
    assert!(scene.player_skin_witness().is_some());

    gpu.upload(&ctx.queue, &[hidden, player, GpuAgent { model: 0, ..player }]);
    let ambiguous = gpu.player_trace_sample().unwrap();
    assert_eq!(ambiguous["subject_origin"], "multiple_flags");
    assert_eq!(ambiguous["state"], "absent");
    assert!(ambiguous["camera"].is_null());
    assert!(ambiguous["skeletal"].is_null());
    gpu.retire_simulation(&ctx.queue);
    let cam = Camera::new(Vec3::new(0., 1., 2.), 0., 0., 16. / 9.);
    r.update(&ctx.queue, &cam);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    r.encode(&mut enc, &view, None, &targets.depth, None);
    let submission = ctx.queue.submit([enc.finish()]);
    ctx.device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: None,
    }).unwrap();
    assert!(scene.selected_skin(1).is_none());
    let report = gpu.player_trace_sample().unwrap();
    assert_eq!(report["state"], "absent");
    assert!(report["camera"].is_null());
    assert!(report["skeletal"].is_null());

    // Reuse the rows after retirement. Neither a nearby crowd copy of
    // the live model nor a player flag on the wrong rig can promote C0.
    gpu.upload(&ctx.queue, &[GpuAgent { flags: 0, ..player }, GpuAgent { model: 0, ..player }]);
    r.update(&ctx.queue, &cam);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    r.encode(&mut enc, &view, None, &targets.depth, None);
    ctx.queue.submit([enc.finish()]);
    assert_ne!(r.look.encoded_shadow_mask() & 1, 0);
    let cmds = gpu.commands_readback(ctx).unwrap();
    let n = lib.meshes.len();
    let mid = lib.models[1].meshes[2] as usize;
    assert_eq!(cmds[2 * n + mid][1], 2);
    assert_eq!(c0_entries(cmds[2 * n + mid]), [2 << 28, 1 | (2 << 28)]);
}

/// One frame's targets with a person (the early range) and a car (the vehicle prefix) on
/// screen, drawn with the whole receivers or with those compiled for their bodies.
fn receivers_frame(ctx: &GpuContext, opts: LookOptions, by_kind: bool) -> Vec<(&'static str, Vec<u8>)> {
    use crate::rt_composite::GSlot;
    crate::lab::set_toggles(Some([("agent_shaders_by_kind".to_string(), u32::from(by_kind).to_string())].into()));
    let lib = people_receiver_library();
    let d = &ctx.device;
    let q = &ctx.queue;
    let verts = [[-12., 0., -12.], [-12., 0., 12.], [12., 0., 12.], [12., 0., -12.]]
        .map(|pos| Vertex { pos, normal: 0x00007f00, color: 0xff808080 });
    let ground = GpuObject::new(ObjectKind::Terrain, [-12., -0.01, -12.], [12., 0., 12.], 0, 6, 0);
    let color_format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut r = Renderer::from_parts(ctx, &verts, &[0, 1, 2, 2, 3, 0], &[ground], color_format, 1).unwrap();
    r.attach_agents(ctx, &lib).unwrap();
    r.look.set_options(d, LookOptions { sky: r.look.options.sky, ..opts });
    r.look.set_time_of_day(12.);
    r.set_keep_depth(true);
    let gpu = r.agents.get().unwrap();
    assert_eq!(gpu.receivers_by_kind(), [true, true], "both receivers have a version by kind");

    const W: u32 = 64;
    let extent = wgpu::Extent3d { width: W, height: W, depth_or_array_layers: 1 };
    let texture = |format, usage| d.create_texture(&wgpu::TextureDescriptor {
        label: None, size: extent, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[],
    });
    let color = texture(color_format, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
    let depth = texture(crate::DEPTH_FORMAT,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC);
    let (color_view, depth_view) = (color.create_view(&Default::default()), depth.create_view(&Default::default()));
    let cam = Camera::new(Vec3::new(0., 1., 2.), 0., 0., 1.);
    let person = GpuAgent {
        model: 1, flags: AGENT_PLAYER, scale: 1., rot: [0., 0., 0., 1.], color: u32::MAX, ..Default::default()
    };
    let car = GpuAgent { model: 0, flags: 0, pos: [0.8, 0.4, -0.2], color: 0xff2b_33a8, ..person };
    let encode = || {
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode(&mut enc, &color_view, None, &depth_view, None);
        q.submit([enc.finish()]);
    };
    assert_eq!(gpu.upload(q, &[]), 0);
    r.update(q, &cam);
    encode();
    assert_eq!(gpu.upload(q, &[person, car]), 2);
    assert_eq!(gpu.upload_hero_player(q, &lib.bones[3..]), 96);
    for _ in 0..3 {
        r.update(q, &cam);
        encode();
    }
    assert_eq!(gpu.people_receiver_slots(), 1);
    let comp = r.rt_composite.as_ref().expect("actual RT composite");
    let copy = |texture: &wgpu::Texture, aspect, bpp: u32| {
        let row = W * bpp;
        let dst = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: u64::from(row * W),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect },
            wgpu::TexelCopyBufferInfo {
                buffer: &dst, layout: wgpu::TexelCopyBufferLayout {
                    offset: 0, bytes_per_row: Some(row), rows_per_image: Some(W),
                },
            },
            extent,
        );
        q.submit([enc.finish()]);
        read_mapped(ctx, &dst).unwrap()
    };
    let scene_depth = r.scene_depth(&depth_view);
    let mut out = vec![("depth", copy(scene_depth.texture(), wgpu::TextureAspect::DepthOnly, 4))];
    for (name, slot, bpp) in [("normal", GSlot::N, 4), ("diffuse", GSlot::B, 8), ("key", GSlot::K, 8)] {
        out.push((name, copy(comp.view(slot).expect(name).texture(), wgpu::TextureAspect::All, bpp)));
    }
    out.push(("hdr", copy(r.look.hdr_target(W, W).texture(), wgpu::TextureAspect::All, 8)));
    out.push(("display", copy(&color, wgpu::TextureAspect::All, 4)));
    crate::lab::set_toggles(None);
    out
}

#[test]
#[ignore = "requires a GPU with ray queries, run alone (process-wide lab toggles)"]
fn agent_receivers_by_kind_gpu_draw_the_same_bytes_for_a_person_and_a_car() {
    let _toggles = crate::lab::test_toggles();
    let ctx = crate::rt_scene::test_context().expect("a GPU with ray queries");
    let opts = LookOptions {
        physical_materials: true,
        lighting: crate::look::LightingOptions { rt_gi: true, rt_reflect: true, ..crate::look::LightingOptions::OFF },
        rt_shadows: true, restir_di: true, ao: false, ..Default::default()
    };
    let run = |by_kind| {
        with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
            with_hero_features(HeroPeopleFeatures::NONE, || {
                rt_match::with_enabled(true, || crate::rt_scene::with_test_ray_queries(|| {
                    rt_match::player::with_player("--no-rt-player-lod", || {
                        crate::agents::people_receiver::with_setting(true, || {
                            crate::agents::by_kind::with_setting(true, || receivers_frame(&ctx, opts, by_kind))
                        })
                    })
                }))
            })
        })
    };
    let (whole, again, by) = (run(false), run(false), run(true));
    let classes: std::collections::BTreeSet<u32> = whole[1].1.chunks_exact(4)
        .map(|p| u32::from_le_bytes(p.try_into().unwrap()) >> 30).collect();
    assert!(classes.contains(&1) && classes.contains(&2), "a person and a car on screen: {classes:?}");
    for ((name, a), ((_, b), (_, c))) in whole.iter().zip(again.iter().zip(&by)) {
        assert_eq!(a, b, "{name}: two runs with the whole shaders differ");
        let differ = a.iter().zip(c).filter(|(a, b)| a != b).count();
        eprintln!("{name}: {differ} of {} bytes differ", a.len());
        assert_eq!(differ, 0, "{name}");
    }
}

/// A person's receiver targets, written under `EO_PICTURE_OUT`. The HAL reads its compiler
/// rules once a process, so run it twice: as it is (`NOINLINE`), and with
/// `EO_COMPILER_NOINLINE=0` (`agent-people-receiver` built for size), then compare the two.
#[test]
#[ignore = "requires a GPU with ray queries, run alone; writes under EO_PICTURE_OUT"]
fn agent_people_receiver_gpu_pictures_for_a_compiler_rule() {
    let out = std::path::PathBuf::from(std::env::var("EO_PICTURE_OUT").expect("EO_PICTURE_OUT: a folder"));
    std::fs::create_dir_all(&out).unwrap();
    let _toggles = crate::lab::test_toggles();
    let ctx = crate::rt_scene::test_context().expect("a GPU with ray queries");
    let opts = LookOptions {
        physical_materials: true,
        lighting: crate::look::LightingOptions { rt_gi: true, rt_reflect: true, ..crate::look::LightingOptions::OFF },
        rt_shadows: true, restir_di: true, ao: false, ..Default::default()
    };
    let pictures = with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        with_hero_features(HeroPeopleFeatures::NONE, || {
            rt_match::with_enabled(true, || crate::rt_scene::with_test_ray_queries(|| {
                rt_match::player::with_player("--no-rt-player-lod", || {
                    crate::agents::people_receiver::with_setting(true, || {
                        crate::agents::by_kind::with_setting(true, || receivers_frame(&ctx, opts, false))
                    })
                })
            }))
        })
    });
    for (name, bytes) in pictures {
        std::fs::write(out.join(format!("{name}.bin")), bytes).unwrap();
    }
}

#[test]
#[ignore = "requires a GPU with ray queries"]
fn standalone_direct_vehicle_receivers_follow_motion_and_exit_trace_range_gpu() {
    standalone_direct_receiver(false);
}

#[test]
#[ignore = "requires a GPU with ray queries"]
fn standalone_direct_hair_card_receiver_follows_skin_and_exit_trace_range_gpu() {
    standalone_direct_receiver(true);
}

fn standalone_direct_receiver(hair: bool) {
    let ctx = crate::rt_scene::test_context().expect("a GPU with ray queries");
    let opts = LookOptions {
        physical_materials: true, lighting: crate::look::LightingOptions::OFF,
        restir_di: true, ao: false, ..Default::default()
    };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        with_hero_features(HeroPeopleFeatures::NONE, || {
            rt_match::with_enabled(true, || crate::rt_scene::with_test_ray_queries(|| {
                rt_match::player::with_player("--no-rt-player-lod", || {
                    crate::agents::people_receiver::with_setting(hair, || standalone_direct_frame(&ctx, opts, hair))
                });
            }));
        });
    });
}

fn standalone_direct_frame(ctx: &GpuContext, opts: LookOptions, hair: bool) {
    use crate::rt_composite::GSlot;
    use wgpu::TextureUsages as U;
    let d = &ctx.device;
    let q = &ctx.queue;
    let verts = [[-12., 0., -12.], [-12., 0., 12.], [12., 0., 12.], [12., 0., -12.]]
        .map(|pos| Vertex { pos, normal: 0x00007f00, color: 0xff808080 });
    let ground = GpuObject::new(ObjectKind::Terrain, [-12., -0.01, -12.], [12., 0., 12.], 0, 6, 0);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut r = Renderer::from_parts(ctx, &verts, &[0, 1, 2, 2, 3, 0], &[ground], format, 1).unwrap();
    let mut lib = people_receiver_library();
    if hair {
        lib.materials[1].flags = M_ATLAS | (eo_agents::M_ROLE_HAIR << eo_agents::M_PERSON_ROLE_SHIFT);
        for v in &mut lib.vertices[3..] {
            v.tag = eo_agents::tag_with_role(1, 0, eo_agents::M_ROLE_HAIR);
        }
    }
    r.attach_agents(ctx, &lib).unwrap();
    r.look.set_options(d, LookOptions { sky: r.look.options.sky, ..opts });
    let gpu = r.agents.get().unwrap();
    let comp = r.rt_composite.as_ref().unwrap();
    assert!(gpu.car_receiver_ready() && !comp.gi && !comp.refl && comp.compact_ab);
    assert_eq!(gpu.people_receiver_ready(), hair);
    let size = wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 };
    let view = |format, usage| d.create_texture(&wgpu::TextureDescriptor {
        label: None, size, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[],
    }).create_view(&Default::default());
    let color = view(format, U::RENDER_ATTACHMENT | U::COPY_SRC);
    let depth = view(crate::DEPTH_FORMAT, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_SRC);
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 256 * 64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let draw = |height| {
        r.update(q, &Camera::new(Vec3::new(0., height, 2.), 0., 0., 1.));
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode(&mut enc, &color, None, &depth, None);
        q.submit([enc.finish()]);
        r.restir_receiver_report()
    };
    draw(1.);
    for x in [-0.65f32, 0.65] {
        let car = GpuAgent {
            model: 0, scale: 1., rot: [0., 0., 0., 1.], pos: [x, 0.5, -0.2],
            color: u32::MAX, ..Default::default()
        };
        let actor = if hair {
            GpuAgent { model: 1, flags: AGENT_PLAYER, pos: [x, 0., -0.2], ..car }
        } else { car };
        assert_eq!(gpu.upload(q, &[actor]), 1);
        if hair { assert_eq!(gpu.upload_hero_player(q, &lib.bones[3..]), 96); }
        let status = draw(1.);
        assert_eq!(status["vehicles"]["owner"], "megalights", "{status}");
        assert_eq!(status["people"]["owner"], if hair { "megalights" } else { "raster" }, "{status}");
        assert_eq!(status["hair"]["owner"], "material");
        let n = comp.view(GSlot::N).unwrap();
        assert!(comp.view(GSlot::C).is_none() && comp.view(GSlot::D).is_none());
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(n.texture().as_image_copy(), wgpu::TexelCopyBufferInfo {
            buffer: &read, layout: wgpu::TexelCopyBufferLayout {
                offset: 0, bytes_per_row: Some(256), rows_per_image: Some(64),
            },
        }, size);
        q.submit([enc.finish()]);
        // Only the actor faces along Z. Ground faces up, sky has no normal.
        let normals: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(ctx, &read).unwrap());
        let mut count = [0u32; 2];
        for (i, normal) in normals.iter().copied().enumerate() {
            if normal >> 30 != 0 && ((normal >> 20) & 1023).abs_diff(512) > 320 {
                if hair { assert_eq!(normal >> 30, 1, "moving material class"); }
                count[(i % 64) / 32] += 1;
            }
        }
        eprintln!("standalone direct hair={hair} x={x} normals={count:?} {status}");
        assert!(count[usize::from(x > 0.)] > 0);
        assert_eq!(count[usize::from(x < 0.)], 0);
    }
    let outside = draw(crate::rt_scene::RT_OVERVIEW_SKIP_ALT_M + 10.);
    assert_eq!(outside["active"], false, "{outside}");
    assert_eq!(outside["vehicles"]["owner"], "raster");
    assert_eq!(outside["fallback_reason"], "unsupported_view");
    assert_eq!(draw(1.)["vehicles"]["owner"], "megalights");
}

#[test]
#[ignore = "requires a GPU with depth texture copies"]
fn virtual_shadow_actor_atlas_mask_uses_current_pose_and_rolls_back_gpu() {
    let options = crate::GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options).expect("GPU adapter");
    let opts = LookOptions { virtual_shadow_maps: true, shadow_map: 2048, ao: false, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        with_hero_features(HeroPeopleFeatures::NONE, || actor_atlas_shadow(&ctx, opts))
    });
}

fn actor_atlas_shadow(ctx: &GpuContext, opts: LookOptions) {
    let d = &ctx.device;
    let q = &ctx.queue;
    let verts = [[-12., 0., -12.], [-12., 0., 12.], [12., 0., 12.], [12., 0., -12.]]
        .map(|pos| Vertex { pos, normal: 0x00007f00, color: 0xff808080 });
    let ground = GpuObject::new(ObjectKind::Terrain, [-12., -0.01, -12.], [12., 0., 12.], 0, 6, 0);
    let mut r = Renderer::from_parts(ctx, &verts, &[0, 1, 2, 2, 3, 0], &[ground], wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    let mut lib = people_receiver_library();
    // Left half of the unit-wide skinned card is transparent.
    for (i, pixel) in lib.atlases[0].maps[0].chunks_exact_mut(4).enumerate() {
        if i % 4 < 2 { pixel[3] = 0; }
    }
    r.attach_agents(ctx, &lib).unwrap();
    r.look.set_time_of_day(12.);
    let gpu = r.agents.get().unwrap();
    let cam = Camera::new(Vec3::new(0., 1., 2.), 0., 0., 1.);
    let size = wgpu::Extent3d { width: 128, height: 128, depth_or_array_layers: 1 };
    let shadow = d.create_texture(&wgpu::TextureDescriptor {
        label: None, size, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: crate::look::SHADOW_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = shadow.create_view(&Default::default());
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 256 * 128, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    for (pages, x) in [(false, 0.), (true, -0.25), (true, 0.25), (false, 0.)] {
        r.look.set_options(d, LookOptions { virtual_shadow_maps: pages, sky: r.look.options.sky, ..opts });
        let person = GpuAgent {
            model: 1, flags: AGENT_PLAYER, scale: 1., pos: [x, 0., 0.], rot: [0., 0., 0., 1.],
            color: u32::MAX, ..Default::default()
        };
        assert_eq!(gpu.upload(q, &[person]), 1);
        assert_eq!(gpu.upload_hero_player(q, &lib.bones[3..]), 96);
        r.update(q, &cam);
        let mut enc = d.create_command_encoder(&Default::default());
        r.look.encode_shadows(&mut enc, &r.vertex_buf, &r.index_buf, None);
        gpu.encode(&mut enc, &r.look);
        q.submit([enc.finish()]);
        assert!(gpu.shadow_atlas_active());
        // Use the real C0 list and its current feature bits. Replace only
        // the projection to give each texel an exact world-space oracle.
        let vp = [1f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., -1., 0.5, 1.];
        q.write_buffer(r.look.shadow_view_buffer(), 0, bytemuck::cast_slice(&vp));
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("actor mask"), color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &view, stencil_ops: None, depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.), store: wgpu::StoreOp::Store,
                    }),
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
            gpu.draw_page_shadow(&mut pass, None, 0, &r.look);
        }
        enc.copy_texture_to_buffer(wgpu::TexelCopyTextureInfo {
            texture: &shadow, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::DepthOnly,
        }, wgpu::TexelCopyBufferInfo { buffer: &read, layout: wgpu::TexelCopyBufferLayout {
            offset: 0, bytes_per_row: Some(256), rows_per_image: Some(128),
        }}, size);
        q.submit([enc.finish()]);
        let values: Vec<u16> = bytemuck::pod_collect_to_vec(&read_mapped(ctx, &read).unwrap());
        let row = &values[64 * 128..65 * 128];
        for (i, &value) in row.iter().enumerate() {
            let u = (i as f32 + 0.5) / 64. - 1. - x + 0.5;
            assert_eq!(value < u16::MAX, (0.0..1.0).contains(&u) && (!pages || u >= 0.5),
                "pages={pages} x={x} column={i} u={u} depth={value}");
        }
        eprintln!("actor shadow pages={pages} x={x} covered={}", row.iter().filter(|&&d| d < u16::MAX).count());
    }
}
