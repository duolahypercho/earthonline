//! Optional Metal check with a real source pack. Compare the bytes sent
//! to the triangle builder against the same frame's raster skin.
mod player;

use crate::{
    GpuContext, Renderer, Targets,
    camera::Camera,
    look::{LookOptions, ShaderFeatures, with_shader_features},
    pbr_pipeline as pbr,
    people_hero::{HeroPeopleFeatures, HeroSkinnedVertex, with_hero_features},
    read_mapped, rt_match,
    scene::{GpuObject, ObjectKind, Vertex},
};
use eo_agents::{
    CLIP_IDLE, GpuAgent, HeroFrameOutput,
    library::{CookOptions, Library, PeopleSource},
    pose_pool::{LiveHeroRequest, LivePosePool},
};
use glam::Vec3;
use std::path::Path;

#[test]
fn fitted_actor_rt_skin_tracks_current_pose_and_retires() {
    let Some(profile) = std::env::var_os("EO_METAHUMAN_FIT") else {
        eprintln!(
            "SKIP: set EO_METAHUMAN_FIT and EO_METAHUMAN_ACTOR to the matching optional packs"
        );
        return;
    };
    let actor = std::env::var_os("EO_METAHUMAN_ACTOR").expect("missing fitted actor source");
    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let lib = Library::load_opts(
        &root,
        Some(&eo_assets::default_cache_dir()),
        &PeopleSource::Off,
        CookOptions {
            vehicle_poses: true,
            ..Default::default()
        },
    )
    .unwrap();
    let lib = lib
        .with_metahuman_fit(Path::new(&actor), Path::new(&profile))
        .unwrap();
    let look = LookOptions {
        rt_shadows: true,
        ao: false,
        ..Default::default()
    };
    let features = ShaderFeatures {
        npc_hero: true,
        ..ShaderFeatures::of(&look, false, false, false)
    };
    let hero = HeroPeopleFeatures {
        live_pose: true,
        hd_head: true,
        morphs: true,
        ..HeroPeopleFeatures::NONE
    };
    with_shader_features(features, || {
        with_hero_features(hero, || {
            rt_match::with_enabled(true, || {
                crate::rt_scene::with_test_ray_queries(|| {
                    pbr::with_mask(pbr::BIT_METAHUMAN_TRACE_POSE, || exercise(&ctx, &lib, look));
                });
            })
        })
    });
}

fn exercise(ctx: &GpuContext, lib: &Library, opts: LookOptions) {
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    let model = cast.models[0];
    let mesh = lib
        .meta
        .hero_models
        .iter()
        .find(|h| h.model == model)
        .unwrap();
    let remap = cast.actor_lod1_sources(model).unwrap();
    let verts = [
        [-12., 0., -12.],
        [-12., 0., 12.],
        [12., 0., 12.],
        [12., 0., -12.],
    ]
    .map(|pos| Vertex {
        pos,
        normal: 0x00007f00,
        color: 0xff808080,
    });
    let obj = GpuObject::new(
        ObjectKind::Terrain,
        [-12., -0.01, -12.],
        [12., 0., 12.],
        0,
        6,
        0,
    );
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut r = Renderer::from_parts(ctx, &verts, &[0, 1, 2, 2, 3, 0], &[obj], format, 1).unwrap();
    r.attach_agents(ctx, lib).unwrap();
    let on = LookOptions {
        sky: r.look.options.sky,
        ..opts
    };
    r.look.set_options(&ctx.device, on);
    let scene = r.rt_scene().expect("no RT scene");
    let gpu = r.agents.get().unwrap();
    assert_eq!(gpu.compact_pipeline_reason(), None);
    let hero = gpu.hero().unwrap();
    let cam = Camera::new(Vec3::new(0., 1.1, 2.6), 0., -0.08, 16. / 9.);
    let targets = Targets::new(&ctx.device, 320, 180, format, 1);
    let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 320,
            height: 180,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = color.create_view(&Default::default());
    let draw = || {
        r.update(&ctx.queue, &cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &view, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
    };
    let mut pool = LivePosePool::new(1);
    let mut pose = |x, time| {
        let agent = GpuAgent {
            model,
            pos: [x, 0., 0.],
            rot: [0., 0., 0., 1.],
            color: u32::MAX,
            scale: 1.,
            speed: 1.25,
            clip: CLIP_IDLE,
            anim: time,
            steer: 2.,
            ..Default::default()
        };
        let request = LiveHeroRequest {
            citizen_key: 7,
            agent_index: 0,
            agent: &agent,
            rich: None,
            region_origin: [0.; 2],
            dist_to_cam: cam.eye.distance(agent.pos.into()),
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            ev100: 10.,
            cold_fog: 0.,
            rain_wetness: 0.,
            wind_world: Vec3::ZERO,
            emit_strands: false,
            pose_override: None,
        };
        let (mut frame, _) = pool.evaluate(lib, &[request], time as f64, |_, _| 0.);
        assert_eq!(frame.instances.len(), 1);
        frame.morph_weights.fill(0.);
        (agent, frame)
    };
    let (a, idle) = pose(-0.25, 0.12);
    let (b, walk) = pose(0.25, 0.62);
    let check = || {
        draw();
        let pick = scene
            .selected_skin(model)
            .expect("fitted walker not picked");
        assert_eq!((pick.agent, pick.lod), (0, 1));
        let (rt, first, n, base) = scene
            .live_skin_readback(model)
            .expect("skin did not use live pose");
        assert_eq!(n, pick.key.vcount);
        assert!(n > 0);
        let start = usize::try_from(-pick.key.index_shift).unwrap();
        let ids = &remap[start..][..n as usize];
        let stride = std::mem::size_of::<HeroSkinnedVertex>() as u64;
        let skin_bytes = u64::from(mesh.vertex_count) * stride;
        let rt_bytes = u64::from(n) * 20;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compare raster and trace poses"),
            size: skin_bytes + rt_bytes,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(
            hero.skinned_vertex_buffer(),
            u64::from(base) * stride,
            &staging,
            0,
            skin_bytes,
        );
        enc.copy_buffer_to_buffer(rt, first, &staging, skin_bytes, rt_bytes);
        ctx.queue.submit([enc.finish()]);
        let bytes = read_mapped(ctx, &staging).unwrap();
        let (raster, trace) = bytes.split_at(skin_bytes as usize);
        let mut result = Vec::with_capacity(n as usize);
        for (&id, words) in ids.iter().zip(trace.chunks_exact(20)) {
            let start = id as usize * stride as usize;
            let v: HeroSkinnedVertex =
                bytemuck::pod_read_unaligned(&raster[start..start + stride as usize]);
            let pos = Vec3::from_slice(&v.world_thick);
            assert!(pos.is_finite());
            assert_eq!(
                &words[..12],
                bytemuck::bytes_of(&pos.to_array()),
                "LOD0 vertex {id}"
            );
            let normal = Vec3::from_slice(&v.normal_root).normalize_or_zero();
            if normal != Vec3::ZERO {
                let decoded = Vec3::from_array(
                    [words[12], words[13], words[14]].map(|c| c as i8 as f32 / 127.),
                );
                assert!(
                    normal.distance(decoded) < 0.008,
                    "normal {normal} vs {decoded} at {id}"
                );
            }
            result.push(pos);
        }
        assert_eq!(result.len(), n as usize);
        result
    };
    let upload = |agent: &GpuAgent, frame: &HeroFrameOutput| {
        assert_eq!(
            gpu.upload_hero_output(&ctx.queue, std::slice::from_ref(agent), frame),
            (1, 1)
        );
    };
    upload(&a, &idle);
    let initial = check();
    let first = scene.stats();
    assert_eq!(first.skin_people, 1);
    assert!(first.skin_triangles > 0);
    assert_eq!(first.dyn_people, 0, "duplicate quantized body");
    let held = check();
    assert_eq!(held, initial, "held skin changed with no new pose");
    let mut smile = idle.clone();
    for channel in [
        eo_agents::morphs::AK_EYE_BLINK_L,
        eo_agents::morphs::AK_EYE_BLINK_R,
        eo_agents::morphs::AK_MOUTH_SMILE_L,
        eo_agents::morphs::AK_MOUTH_SMILE_R,
    ] {
        smile.morph_weights[channel] = 1.;
    }
    upload(&a, &smile);
    let blink = check();
    let facial = initial
        .iter()
        .zip(&blink)
        .filter(|(a, b)| a.distance(**b) > 0.0001)
        .count();
    assert!(facial > 0, "no facial motion survived reduction");
    // Hold the previous hero rows but replace the agent at that index.
    // Neither the stale world-space pose nor a second body may be used.
    gpu.upload_keeping_heroes(&ctx.queue, std::slice::from_ref(&b));
    draw();
    assert_eq!(scene.selected_skin(model).unwrap().live_vertex_count(), 0);
    upload(&b, &walk);
    let moved = check();
    let delta = Vec3::from(b.pos) - Vec3::from(a.pos);
    let flex = moved
        .iter()
        .zip(&initial)
        .filter(|(m, p)| (**m - **p - delta).length() > 0.03)
        .count();
    assert!(flex > 0, "only translation reached the traced geometry");
    // Retain a real skin dispatch when the frame supplies a crowd row only.
    let empty = HeroFrameOutput::default();
    assert_eq!(
        gpu.upload_hero_output(&ctx.queue, std::slice::from_ref(&b), &empty),
        (1, 0)
    );
    draw();
    assert_eq!(scene.selected_skin(model).unwrap().live_vertex_count(), 0);
    // Other dynamic bodies can wait three frames. An old skinned mesh
    // must leave the acceleration structure on the removal frame.
    let resident = scene.stats();
    assert_eq!(resident.skin_people, 1);
    scene.set_dyn_tlas_min_gap(3);
    assert_eq!(gpu.upload_hero_output(&ctx.queue, &[], &empty), (0, 0));
    draw();
    assert!(scene.selected_skin(model).is_none());
    let retired = scene.stats();
    assert_eq!(retired.skin_people, 0);
    assert_eq!(retired.skin_triangles, 0);
    assert_eq!(retired.dyn_people, 0);
    assert!(retired.tlas_builds > resident.tlas_builds);
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    eprintln!(
        "live RT skin: {} retained positions, {facial} facial changes, {flex} articulated changes, stale frame rejected and empty retired",
        initial.len()
    );
}

#[test]
fn lumen_surface_cache_gpu_receivers_follow_live_skin_rigid_and_leaf_hits() {
    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let opts = LookOptions {
        lighting: crate::look::LightingOptions {
            rt_gi: true,
            ..crate::look::LightingOptions::OFF
        },
        surface_lighting: Some(true),
        rt_shadows: true,
        ao: false,
        ..Default::default()
    };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        with_hero_features(HeroPeopleFeatures::NONE, || {
            rt_match::with_enabled(true, || {
                crate::rt_scene::with_test_ray_queries(|| {
                    rt_match::player::with_player("--no-rt-player-lod", || {
                        crate::rt_gi::with_lumen_surface_cache(true, || {
                            crate::rt_gi::with_lumen_radiosity(false, || {
                                observe_card_receivers(&ctx, opts)
                            });
                        })
                    })
                })
            })
        })
    });
}

fn observe_card_receivers(ctx: &GpuContext, opts: LookOptions) {
    use crate::rt_gi::lumen::scene as cards;
    use crate::rt_scene::{
        RT_DYN_PART_FOLIAGE, RT_DYN_PART_OPAQUE, RtDynLibrary, RtDynModel, RtPropInstance,
    };
    let lib = player::people_receiver_library();
    let d = &ctx.device;
    let q = &ctx.queue;
    let ground = GpuObject::new(
        ObjectKind::Terrain,
        [-12., -0.01, -12.],
        [12., 0., 12.],
        0,
        6,
        0,
    );
    let verts = [
        [-12., 0., -12.],
        [-12., 0., 12.],
        [12., 0., 12.],
        [12., 0., -12.],
    ]
    .map(|pos| Vertex {
        pos,
        normal: 0x00007f00,
        color: 0xff808080,
    });
    let mut r = Renderer::from_parts(
        ctx,
        &verts,
        &[0, 1, 2, 2, 3, 0],
        &[ground],
        wgpu::TextureFormat::Rgba8UnormSrgb,
        1,
    )
    .unwrap();
    r.attach_agents(ctx, &lib).unwrap();
    r.look.set_options(
        d,
        LookOptions {
            sky: r.look.options.sky,
            ..opts
        },
    );
    r.look.set_time_of_day(10.);
    let gpu = r.agents.get().unwrap();
    let scene = r.rt_scene().unwrap();
    let cam = Camera::new(Vec3::new(0., 1., 2.), 0., 0., 1.);
    let models = [RT_DYN_PART_OPAQUE, RT_DYN_PART_FOLIAGE].map(|part| RtDynModel {
        model_id: part,
        vertices: [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]
            .map(|pos| Vertex {
                pos,
                normal: 0x007f0000,
                color: 0x00aaaaaa,
            })
            .to_vec(),
        parts: vec![(vec![0, 1, 2], part)],
        radius: 1.5,
    });
    scene.set_prop_library(RtDynLibrary {
        models: models.into(),
    });
    scene.sync_props(
        cam.eye,
        &[(3., RT_DYN_PART_OPAQUE), (-3., RT_DYN_PART_FOLIAGE)].map(|(x, model)| RtPropInstance {
            orientation: Default::default(),
            pos: [x, 1., 0.],
            yaw: 0.,
            scale: [1.; 3],
            model,
            variant: 0,
            color: [1.; 3],
        }),
    );
    let probe = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Lumen receiver classes"),
        source: wgpu::ShaderSource::Wgsl(
            (cards::capture_source()
                + r#"
@group(1) @binding(0) var<storage, read_write> projected: array<vec4f,2>;
@compute @workgroup_size(1)
fn resolve_receivers() {
    projected[0] = vec4f(0.);
    projected[1] = vec4f(0.);
    // Four authored surfaces and an empty location. Only one of the two
    // possible player locations can be occupied in any frame.
    for(var i=0u;i<5u;i++) {
        var o = vec3f(array<f32,5>(0.,1.25,3.,-3.,6.)[i],.75,1.);
        var d = vec3f(0.,0.,-1.);
        if (i==4u) { d = vec3f(0.,-1.,0.); }
        let h = rt_hit(o,d,0.,2.);
        if (h.hit) {
            let resolved = lc_surface(h,o+d*h.t,1.,bitcast<f32>(lc.settings.w));
            if (lc_receiver(h) == 2u) {
                let slot = lc.mesh_for_instance[h.card.x-1u];
                let original = lc.meshes[slot-1u];
                let posed = lc_pose(original);
                var missing = original;
                missing.center.w = 0.;
                var stale = original;
                stale.center.w += 1.;
                projected[0] = vec4f(posed.center.xy, posed.extent.xy);
                projected[1] = vec4f(lc_pose(missing).extent.x,lc_pose(stale).extent.x,
                                     original.center.w, f32(i));
            }
        }
    }
}

// After the live receivers, isolate the last two centres of a +Z page.
// Only the diagonal texels have hits, on two different primitives.
@compute @workgroup_size(1)
fn resolve_card_edges() {
    lc.settings = vec4u(1u,0u,0u,bitcast<u32>(1.));
    lc.mesh_for_instance[0] = 1u;
    lc.meshes[0] = LcMesh(vec4f(0.), vec4f(1.), vec4u(1u,0u,0u,0u));
    lc.heads[5] = 1u;
    lc.pages[0] = LcPage(vec3f(0.), 5u << 16u, vec3f(1.), 0u);
    var h: RtHit;
    h.hit = true;
    h.n = vec3f(0.,0.,1.);
    h.card = vec4u(1u,0u,0u,9u);
    var t: LcTexel;
    t.lit_depth.w = -1.;
    for (var i=0u; i<LC_WIDTH*LC_WIDTH; i++) { lc.texels[i] = t; }
    t.face = vec4u(lc_encode_normal(h.n),0u,9u,0u);
    t.lit_depth = vec4f(8.,0.,0.,.5);
    lc.texels[lc_texel(0u, vec2u(15u))] = t;
    t.face.z = 7u;
    t.lit_depth.x = 4.;
    lc.texels[lc_texel(0u, vec2u(14u))] = t;
    let last = vec3f(.9375,.9375,0.);
    let prior = vec3f(.8125,.8125,0.);
    let rim = vec3f(1.,1.,0.);
    projected[0] = vec4f(lc_surface(h,rim,0.,1.).x, lc_surface(h,last,0.,1.).w,
        lc_surface(h,prior,0.,1.).w, lc_surface(h,.5*(last+prior),0.,1.).w);
    h.card.w = 7u;
    projected[1] = vec4f(lc_surface(h,prior,0.,1.).x,
        lc_surface(h,prior-vec3f(1./8192.,0.,0.),0.,1.).w,
        lc_surface(h,last,0.,1.).w, lc_surface(h,rim,0.,1.).w);
}
"#)
            .into(),
        ),
    });
    let observed = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 32,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let observation = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry { binding: 0, ..cards::SurfaceCache::layout_entry() }],
    });
    let output = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &observation,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: observed.as_entire_binding() }],
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&observation)],
        immediate_size: 0,
    });
    let probe_pipeline = |name| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&layout),
        module: &probe,
        entry_point: Some(name),
        compilation_options: Default::default(),
        cache: None,
    });
    let pipeline = probe_pipeline("resolve_receivers");
    let counts = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: cards::COUNTER_BYTES + 32,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // Preserve the original root movement and disappearance, then move
    // only a live joint past the old projection. Reuse the slot for an
    // actor at a different agent index and undo its bone translation.
    for (pose, shift, actor) in [
        (Some(0.), 0., 0), (Some(1.25), 0., 0), (None, 0., 0),
        (Some(0.), 1.25, 0), (Some(1.25), -1.25, 1), (Some(1.25), 0., 1), (None, 0., 0),
    ] {
        if let Some(x) = pose {
            let person = GpuAgent {
                model: 1,
                flags: eo_agents::AGENT_PLAYER,
                scale: 1.,
                rot: [0., 0., 0., 1.],
                pos: [x, 0., 0.],
                color: u32::MAX,
                ..Default::default()
            };
            let stream = [GpuAgent::default(), person];
            assert_eq!(gpu.upload(q, &stream[1-actor..]), actor + 1);
            let mut palette = lib.bones[3..].to_vec();
            palette[0][3] = shift;
            assert_eq!(gpu.upload_hero_player(q, &palette), 96);
        } else {
            gpu.retire_simulation(q);
        }
        gpu.update(q, &cam, &r.look, 0.);
        let mut enc = d.create_command_encoder(&Default::default());
        scene.skin_people(&mut enc, gpu, cam.eye, None);
        scene.update(&mut enc, cam.eye);
        scene.observe_lumen_surface_cache(&mut enc);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &output, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        assert!(scene.lumen_surface_cache_counters(&mut enc, &counts, 0));
        enc.copy_buffer_to_buffer(&observed, 0, &counts, cards::COUNTER_BYTES, 32);
        q.submit([enc.finish()]);
        let bytes = read_mapped(ctx, &counts).unwrap();
        let (counts_bytes, pose_bytes) = bytes.split_at(cards::COUNTER_BYTES as usize);
        let projected: [f32;8] = bytemuck::pod_read_unaligned(pose_bytes);
        if let Some(x) = pose {
            let center = x + shift;
            let expected = [center, 1., 0.5, 0.6, 1., 1., (actor + 1) as f32, if center == 0. { 0. } else { 1. }];
            for (a, b) in projected.into_iter().zip(expected) {
                assert!((a-b).abs() < 1e-4, "{projected:?} != {expected:?}");
            }
        } else {
            assert_eq!(projected, [0.;8]);
        }
        let report = scene.lumen_surface_cache_report(Some(counts_bytes));
        let registration = &report["registration_by_class"];
        let classes = &report["counters"]["coverage_by_class"];
        eprintln!("Lumen pose={pose:?} joint={shift} actor={actor} registration={registration} coverage={classes}");
        if pose.is_some() {
            // At least the visible side fills a 16 x 16 page. The former
            // three-radius root box covered only 112 texels across both.
            assert!(classes["skinned"]["captured_texels"].as_u64().unwrap() >= 256);
        }
        let live = u32::from(pose.is_some());
        assert_eq!(registration["skinned"]["admitted"], live);
        assert_eq!(registration["rigid"]["admitted"], 2);
        for (class, lookups, matched) in [
            ("static", 1, 1),
            ("rigid", 1, 1),
            ("skinned", live, live),
            ("leaf", 1, 0),
        ] {
            assert_eq!(classes[class]["lookups"], lookups, "{class} {pose:?}");
            assert_eq!(classes[class]["matched"], matched, "{class} {pose:?}");
            assert_eq!(
                classes[class]["fallback"],
                lookups - matched,
                "{class} {pose:?}"
            );
            assert_eq!(
                classes[class]["captured_texels"].as_u64().unwrap() > 0,
                matched != 0
            );
        }
    }

    // Reuse the scratch output after the last live observation. The test
    // page cannot affect the pose checks or appear in receiver counters.
    let edges = probe_pipeline("resolve_card_edges");
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&edges);
        pass.set_bind_group(0, scene.bind_group(), &[]);
        pass.set_bind_group(1, &output, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&observed, 0, &counts, 0, 32);
    q.submit([enc.finish()]);
    let actual: [f32; 8] = bytemuck::pod_read_unaligned(&read_mapped(ctx, &counts).unwrap()[..32]);
    // Exact dyadic centres and offsets. The right primitive contributes
    // at the rim and the midpoint but never at its neighbour's centre.
    assert_eq!(actual, [8., 1., 0., 0.25, 4., 1. - 1. / 1024., 0., 0.]);
}
