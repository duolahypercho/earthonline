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
    let mut lib = Library::load_opts(
        &root,
        Some(&eo_assets::default_cache_dir()),
        &PeopleSource::Off,
        CookOptions {
            generate_outfits: true,
            vehicle_poses: true,
            human_body: eo_agents::humans::BodyStyle::Fitted,
            ..Default::default()
        },
    )
    .unwrap();
    lib.generator = Some(eo_agents::wardrobe::Generator::new(42));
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
            dna: None,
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
