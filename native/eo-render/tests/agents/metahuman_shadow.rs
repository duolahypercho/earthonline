//! Optional fitted character. There is one light, one slab and one moving
//! caster. No crowd fallback, stand-in body, contact decal or inset shadow.
use super::*;
use eo_agents::HeroFrameOutput;
use eo_agents::library::{CookOptions, PeopleSource};
use eo_agents::pose_pool::{LiveHeroRequest, LivePosePool};
use eo_render::look::{LookOptions, ShaderFeatures, with_shader_features};
use eo_render::people_hero::{HeroPeopleFeatures, HeroSkinnedVertex, with_hero_features};
use std::path::Path;

fn skinned_positions(ctx: &GpuContext, r: &Renderer, count: u32) -> Vec<Vec3> {
    let hero = r.agents.get().unwrap().hero().unwrap();
    let size = u64::from(count) * std::mem::size_of::<HeroSkinnedVertex>() as u64;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fitted caster readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(hero.skinned_vertex_buffer(), 0, &staging, 0, size);
    ctx.queue.submit([enc.finish()]);
    let vertices: Vec<HeroSkinnedVertex> = bytemuck::pod_collect_to_vec(&read_mapped(ctx, &staging).unwrap());
    vertices.iter().map(|v| Vec3::from_slice(&v.world_thick)).collect()
}

#[test]
fn virtual_shadow_maps_move_the_fitted_hero_shadow_on_the_upload_frame() {
    let Some(profile) = std::env::var_os("EO_METAHUMAN_FIT") else {
        eprintln!("skipping optional fitted hero GPU test without EO_METAHUMAN_FIT and EO_METAHUMAN_ACTOR");
        return;
    };
    let actor = std::env::var_os("EO_METAHUMAN_ACTOR").expect("supply the matching fitted actor pack");
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let mut base = Library::load_opts(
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
    base.generator = Some(eo_agents::wardrobe::Generator::new(42));
    let lib = base.with_metahuman_fit(Path::new(&actor), Path::new(&profile)).unwrap();
    let ctx = ctx();
    let opts = LookOptions { virtual_shadow_maps: true, vsm_compact_receivers: true, ao: false, ..Default::default() };
    let features = HeroPeopleFeatures { live_pose: true, hd_head: true, morphs: true, ..HeroPeopleFeatures::NONE };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        with_hero_features(features, || exercise(&ctx, &lib, opts));
    });
}

fn exercise(ctx: &GpuContext, lib: &Library, opts: LookOptions) {
    let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
    let mesh = lib.meta.hero_models.iter().find(|h| h.model == model).unwrap();
    let mut r = renderer(ctx, lib);
    let on = LookOptions { sky: r.look.options.sky, ..opts };
    r.look.set_options(&ctx.device, on);
    r.look.set_time_of_day(10.);
    let [x, y, z] = r.look.frame().key_dir.map(|v| v as f32);
    assert!(y > 0.);
    let away = -Vec3::new(x, 0., z).normalize();
    let mut cam = Camera::new(away * 3.5 + Vec3::Y * 4., (-away.x).atan2(away.z), -0.91, W as f32 / H as f32);
    cam.fov_y_deg = 52.;
    let side = cam.right();
    let mut pool = LivePosePool::new(1);
    let mut pose = |offset: f32, phase: f32| {
        let feet = side * offset;
        let a = GpuAgent {
            model,
            pos: feet.to_array(),
            rot: Quat::from_rotation_y(away.x.atan2(away.z)).to_array(),
            color: u32::MAX,
            scale: 1.,
            speed: 1.25,
            clip: CLIP_IDLE,
            anim: phase,
            steer: 2.,
            ..Default::default()
        };
        let request = LiveHeroRequest {
            citizen_key: 7,
            agent_index: 0,
            agent: &a,
            rich: None,
            region_origin: [0.; 2],
            dist_to_cam: cam.eye.distance(feet),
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
        let (frame, _) = pool.evaluate(lib, &[request], f64::from(phase), |_, _| 0.);
        assert_eq!(frame.instances.len(), 1);
        (a, frame)
    };
    let a = pose(-0.95, 0.12);
    let b = pose(0.95, 0.62);
    let draw = |r: &Renderer| render(ctx, r, &cam, 1);
    let submit = |r: &Renderer, (agent, frame): &(GpuAgent, HeroFrameOutput)| {
        let agents = r.agents.get().unwrap();
        assert_eq!(agents.upload_hero_output(&ctx.queue, std::slice::from_ref(agent), frame), (1, 1));
        let hero = agents.hero().unwrap();
        let (slot, accepted) = hero.uploaded_mesh(mesh.base_vertex).expect("fitted hero rejected");
        assert_eq!(slot, 0);
        assert_eq!(accepted.rig_info[1], 55);
        assert_eq!(accepted.mesh_slice, [mesh.base_vertex, mesh.vertex_count, 0, 0]);
        assert_eq!(hero.claimed_agent_indices(), [0]);
        draw(r)
    };
    // The HDR readback completes each submission. On the next draw, check
    // the ticket from that exact frame, including the first empty upload.
    let receipt = |r: &Renderer, posed: bool| {
        let stats = r.virtual_shadow_stats();
        let samples = &stats["depth_samples"];
        assert_eq!(stats["feedback_age"], 1, "{stats}");
        assert_eq!(stats["active"], true, "{stats}");
        assert_eq!(stats["posed_redraws"], stats["mapped"], "{stats}");
        assert!(samples["fine"].as_u64().unwrap() > 0, "{stats}");
        assert_eq!(samples["overflow"], 0, "{stats}");
        assert_eq!(samples["posed_depth"].as_u64().unwrap() > 0, posed, "{stats}");
        eprintln!("fitted caster {samples}");
    };
    draw(&r);
    let empty = draw(&r);
    let first = submit(&r, &a);
    receipt(&r, false);
    let skin_a = skinned_positions(ctx, &r, mesh.vertex_count);
    let moved = submit(&r, &b);
    receipt(&r, true);
    let skin_b = skinned_positions(ctx, &r, mesh.vertex_count);
    let agents = r.agents.get().unwrap();
    assert_eq!(agents.upload_hero_output(&ctx.queue, &[], &HeroFrameOutput::default()), (0, 0));
    assert_eq!(agents.hero().unwrap().active_count(), 0);
    let gone = draw(&r);
    receipt(&r, true);
    draw(&r);
    receipt(&r, false);

    // Read only the indexed shoes for contact. The final GPU output
    // includes cloth sway, which the CPU joint palette cannot certify.
    let ankle = lib.meta.metahuman_actor.as_ref().unwrap().actor_bind(model).unwrap()[48][1];
    let lod = lib.meshes[mesh.lod0_mesh as usize];
    let indices = &lib.indices[lod.first_index as usize..][..lod.index_count as usize];
    for (agent, skin) in [(&a.0, &skin_a), (&b.0, &skin_b)] {
        let feet = Vec3::from(agent.pos);
        let mut sole = f32::INFINITY;
        for &i in indices {
            let point = skin[i as usize];
            assert!(point.is_finite());
            let source = &lib.vertices[(mesh.base_vertex + i) as usize];
            if eo_agents::vertex_role(source.tag) == eo_agents::M_ROLE_CLOTH && source.pos[1] < ankle {
                assert!((point - feet).dot(side).abs() < 0.5, "shoe left the uploaded lane at {point}");
                sole = sole.min(point.y);
            }
        }
        assert!(sole.abs() < 0.01, "GPU sole at {sole} m above the slab");
    }
    let travel = Vec3::from(b.0.pos) - Vec3::from(a.0.pos);
    let flex = skin_a.iter().zip(&skin_b).filter(|(p, q)| (**q - **p - travel).length() > 0.03).count();
    assert!(flex > 100, "walking did not deform the uploaded body, {flex} moving vertices");

    // Both views must differ from their own cascade-only control on the
    // slab. The camera is on the shadow side, so every ray to the strip
    // beyond the furthest skinned vertex is clear of the actor itself.
    let edge = skin_a.iter().chain(&skin_b).map(|p| p.dot(away)).fold(f32::NEG_INFINITY, f32::max);
    r.look.set_options(&ctx.device, LookOptions { virtual_shadow_maps: false, ..on });
    assert_eq!(r.virtual_shadow_stats()["allocated"], false);
    let inv = cam.view_proj().inverse();
    for (pose, visible, other) in [(&a, &first, &moved), (&b, &moved, &first)] {
        let csm = submit(&r, pose);
        let feet = Vec3::from(pose.0.pos);
        let (mut shadow, mut changed) = (0, 0);
        for i in 0..W * H {
            let u = (i % W) as f32 + 0.5;
            let v = (i / W) as f32 + 0.5;
            let ray = inv.project_point3(Vec3::new(2. * u / W as f32 - 1., 1. - 2. * v / H as f32, 1.)) - cam.eye;
            let ground = cam.eye - ray * (cam.eye.y / ray.y);
            if ground.dot(away) < edge + 0.06 || (ground - feet).dot(side).abs() > 0.4 {
                continue;
            }
            let i = i as usize;
            if visible[i] < 0.8 * empty[i] {
                shadow += 1;
                assert!((other[i] - empty[i]).abs() < 0.05 * empty[i], "shadow in the wrong lane at {ground}");
                assert!((gone[i] - empty[i]).abs() < 0.05 * empty[i], "shadow survived removal at {ground}");
                changed += usize::from((visible[i] - csm[i]).abs() > 0.001);
            }
        }
        eprintln!("fitted hero at {feet}, {shadow} shadow pixels, {changed} differ from CSM, {flex} moving vertices");
        assert!(shadow > 10 && changed > 0, "expected a visible page shadow at {feet}, body edge {edge}");
    }
}
