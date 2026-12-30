//! Optional fitted character. One light and one slab. The moving VSM
//! check excludes inset shadows. A second close view tests those separately.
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

fn fitted_library() -> Option<Library> {
    fitted_library_with_profile(false)
}

fn fitted_library_with_profile(profile_enabled: bool) -> Option<Library> {
    let Some(profile) = std::env::var_os("EO_METAHUMAN_FIT") else {
        eprintln!("skipping optional fitted hero GPU test without EO_METAHUMAN_FIT and EO_METAHUMAN_ACTOR");
        return None;
    };
    let actor = std::env::var_os("EO_METAHUMAN_ACTOR").expect("supply the matching fitted actor pack");
    let root = eo_data::DataPaths::discover().unwrap().repo_root;
    let base = Library::load_opts(
        &root,
        Some(&eo_assets::default_cache_dir()),
        &PeopleSource::Off,
        CookOptions {
            vehicle_poses: true,
            ..Default::default()
        },
    )
    .unwrap();
    if profile_enabled {
        Some(base.with_local_portrait(Path::new(&actor), Some(Path::new(&profile)), true).unwrap())
    } else {
        Some(base.with_metahuman_fit(Path::new(&actor), Path::new(&profile)).unwrap())
    }
}

#[test]
fn virtual_shadow_maps_move_the_fitted_hero_shadow_on_the_upload_frame() {
    let Some(lib) = fitted_library() else { return };
    let ctx = ctx();
    let opts = LookOptions { virtual_shadow_maps: true, vsm_compact_receivers: true, ao: false, ..Default::default() };
    let features = HeroPeopleFeatures { live_pose: true, hd_head: true, morphs: true, ..HeroPeopleFeatures::NONE };
    let shaders = ShaderFeatures { npc_hero: true, ..ShaderFeatures::of(&opts, false, false, false) };
    with_shader_features(shaders, || {
        with_hero_features(features, || exercise(&ctx, &lib, opts));
    });
}

fn assert_exclusive_hero(ctx: &GpuContext, r: &Renderer) {
    // Each indirect list reports pairs of instance and triangle counts.
    // A crowd clone over the hero could supply both its body and shadow.
    let stats = r.agents.get().unwrap().stats_readback(ctx).unwrap();
    assert_eq!([stats[0], stats[2]], [0, 0], "crowd camera or first cascade double-drew the claimed actor");
}

fn exercise(ctx: &GpuContext, lib: &Library, opts: LookOptions) {
    let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
    let mesh = lib.meta.hero_models.iter().find(|h| h.model == model).unwrap();
    let mut r = renderer(ctx, lib);
    assert_eq!(r.agents.get().unwrap().compact_pipeline_reason(), None);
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
        let pixels = draw(r);
        assert_exclusive_hero(ctx, r);
        pixels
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
    let mut indices = lib.indices[lod.first_index as usize..][..lod.index_count as usize].to_vec();
    indices.sort_unstable();
    indices.dedup();
    for (agent, skin) in [(&a.0, &skin_a), (&b.0, &skin_b)] {
        let feet = Vec3::from(agent.pos);
        let mut sole = f32::INFINITY;
        for &i in &indices {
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
    // Motion relative to the lane can still be rigid. A rigid transform
    // preserves every hand-to-shoe distance, even if it turns the whole
    // actor. Use the same indexed points in both frames. Exclude all face,
    // hair and unreferenced vertices from the walking counts.
    let travel = Vec3::from(b.0.pos) - Vec3::from(a.0.pos);
    let source = &lib.vertices[mesh.base_vertex as usize..][..mesh.vertex_count as usize];
    let shoes = [false, true].map(|side| {
        indices.iter().copied().find(|&i| {
            let v = source[i as usize];
            eo_agents::vertex_role(v.tag) == eo_agents::M_ROLE_CLOTH && v.pos[1] < ankle && (v.pos[0] < 0.) == side
        }).expect("missing indexed shoe") as usize
    });
    let mut flex = 0;
    let mut hands = [0; 2];
    let mut span_change = 0f32;
    for &index in &indices {
        let i = index as usize;
        let v = source[i];
        let role = eo_agents::vertex_role(v.tag);
        if !matches!(role, eo_agents::M_ROLE_BODY_SKIN | eo_agents::M_ROLE_CLOTH) {
            continue;
        }
        let moving = (skin_b[i] - skin_a[i] - travel).length() > 0.03;
        flex += usize::from(moving);
        if role != eo_agents::M_ROLE_BODY_SKIN {
            continue;
        }
        for (side, wrist) in [eo_agents::pose_pool::J_L_HAND, eo_agents::pose_pool::J_R_HAND].into_iter().enumerate() {
            let hand_weight: u16 = v.joints.into_iter().zip(v.weights)
                .filter(|&(joint, _)| (wrist..wrist + 16).contains(&(joint as usize)))
                .map(|(_, w)| u16::from(w)).sum();
            if hand_weight <= 127 {
                continue;
            }
            hands[side] += usize::from(moving);
            for foot in shoes {
                span_change = span_change.max((skin_b[i].distance(skin_b[foot]) - skin_a[i].distance(skin_a[foot])).abs());
            }
            // Independently apply the emitted live palette. An animated
            // fallback clip, a stale pose or a swapped hand must also fail.
            for (frame, point) in [(&a.1, skin_a[i]), (&b.1, skin_b[i])] {
                let p = Vec3::from(v.pos).extend(1.);
                let mut local = Vec3::ZERO;
                let mut total = 0.;
                for (joint, w) in v.joints.into_iter().zip(v.weights).filter(|&(_, w)| w != 0) {
                    assert!(joint < 55);
                    let rows = &frame.live_bones[3 * joint as usize..];
                    let q = Vec3::from_array(std::array::from_fn(|j| glam::Vec4::from(rows[j]).dot(p)));
                    local += q * f32::from(w);
                    total += f32::from(w);
                }
                let inst = frame.instances[0];
                let expected = Vec3::from_slice(&inst.pos_scale) + Quat::from_array(inst.rot) * (local * (inst.pos_scale[3] / total));
                assert!(point.distance(expected) < 0.001, "hand vertex {i} expected {expected}, GPU wrote {point}");
            }
        }
    }
    eprintln!("indexed moving body/cloth {flex}, moving hand skin {hands:?}, largest hand-shoe distance change {span_change:.4} m");
    assert!(flex > 100 && hands.into_iter().all(|n| n > 0) && span_change > 0.01, "the indexed body did not articulate");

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

// Keep the final colour and the matching reversed depth. Shadows and
// exposure changes alone cannot put a point on the character's surface.
const PW: u32 = 640;
const PH: u32 = 360;
struct Portrait {
    rgba: Vec<[u8; 4]>,
    depth: Vec<f32>,
}

fn portrait(ctx: &GpuContext, r: &Renderer, cam: &Camera) -> Portrait {
    let size = wgpu::Extent3d { width: PW, height: PH, depth_or_array_layers: 1 };
    let target = |format| ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("fitted portrait"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    }).create_view(&Default::default());
    let color = target(wgpu::TextureFormat::Rgba8UnormSrgb);
    let depth = target(eo_render::DEPTH_FORMAT);
    r.set_keep_depth(true);
    r.update(&ctx.queue, cam);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    r.encode(&mut enc, &color, None, &depth, None);
    let bytes = u64::from(PW * PH * 4);
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fitted portrait readback"),
        size: 2 * bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let scene = r.scene_depth(&depth);
    for (view, offset, aspect) in [(&color, 0, wgpu::TextureAspect::All), (&scene, bytes, wgpu::TextureAspect::DepthOnly)] {
        let mut src = view.texture().as_image_copy();
        src.aspect = aspect;
        enc.copy_texture_to_buffer(src, wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout { offset, bytes_per_row: Some(PW * 4), rows_per_image: Some(PH) },
        }, size);
    }
    ctx.queue.submit([enc.finish()]);
    let data = read_mapped(ctx, &staging).unwrap();
    let (rgba, z) = data.split_at(bytes as usize);
    let depth: Vec<f32> = bytemuck::pod_collect_to_vec(z);
    assert!(depth.iter().all(|d| (0.0..=1.0).contains(d)));
    Portrait { rgba: bytemuck::pod_collect_to_vec(rgba), depth }
}

fn portrait_tsr_confidence(ctx: &GpuContext, r: &Renderer) -> [Vec<u8>; 2] {
    let bytes = u64::from(PW * PH * 2);
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fitted portrait TSR confidence readback"),
        size: 2 * bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    for parity in 0..2 {
        let view = r.look.sky.tsr_conf_view(parity).expect("TSR confidence target");
        let tex = view.texture();
        assert_eq!((tex.width(), tex.height(), tex.format()), (PW, PH, wgpu::TextureFormat::Rg8Unorm));
        enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout { offset: bytes * parity as u64, bytes_per_row: Some(PW * 2), rows_per_image: Some(PH) },
        }, tex.size());
    }
    ctx.queue.submit([enc.finish()]);
    let data = read_mapped(ctx, &staging).unwrap();
    std::array::from_fn(|p| {
        data[p * bytes as usize..][..bytes as usize].chunks_exact(2).map(|pixel| pixel[0]).collect()
    })
}

fn fitted_portrait_pose(
    lib: &Library, r: &Renderer, mesh: &eo_agents::people::HeroModelMeta,
) -> (GpuAgent, HeroFrameOutput, Camera, Vec3) {
    let model = mesh.model;
    let [x, y, z] = r.look.frame().key_dir.map(|v| v as f32);
    assert!(y > 0.);
    let angle = x.atan2(z) + 0.55;
    let rot = Quat::from_rotation_y(angle);
    let a = GpuAgent { model, rot: rot.to_array(), scale: 1., color: u32::MAX, clip: CLIP_IDLE, ..Default::default() };
    let request = LiveHeroRequest {
        citizen_key: 7, agent_index: 0, agent: &a, rich: None, region_origin: [0.; 2],
        dist_to_cam: 1.25, seated_wheel_local: None, seated_steer_rad: 0., ev100: 10.,
        cold_fog: 0., rain_wetness: 0., wind_world: Vec3::ZERO,
        emit_strands: true, pose_override: None,
    };
    let (mut frame, _) = LivePosePool::new(1).evaluate(lib, &[request], 0., |_, _| 0.);
    assert_eq!(frame.instances.len(), 1);
    assert_eq!(frame.strand_instances.len(), 1);
    frame.morph_weights.fill(0.);
    let eyes = (Vec3::from_slice(&mesh.eye_left) + Vec3::from_slice(&mesh.eye_right)) * 0.5;
    let rows = &frame.live_bones[3 * eo_agents::pose_pool::J_HEAD..];
    let head = rot * Vec3::from_array(std::array::from_fn(|i| glam::Vec4::from(rows[i]).dot(eyes.extend(1.))));
    let mut cam = Camera::new(head + rot * Vec3::Z * 1.25, -angle, 0., PW as f32 / PH as f32);
    cam.fov_y_deg = 32.;
    (a, frame, cam, head)
}

fn fitted_portrait_surface_mask(
    lib: &Library, mesh: &eo_agents::people::HeroModelMeta, cam: &Camera,
    empty: &Portrait, neutral: &Portrait, skin: &[Vec3], flexed: &[Vec3],
) -> Vec<u8> {
    let vp = cam.view_proj();
    let inverse = vp.inverse();
    let lod = lib.meshes[mesh.lod0_mesh as usize];
    let indices = &lib.indices[lod.first_index as usize..][..lod.index_count as usize];
    let mut mask = vec![0u8; neutral.depth.len()];
    for &i in indices {
        let v = &lib.vertices[(mesh.base_vertex + i) as usize];
        let role = eo_agents::vertex_role(v.tag);
        let p = skin[i as usize];
        let bit = match role {
            eo_agents::M_ROLE_FACE_SKIN => if p.distance(flexed[i as usize]) > 0.001 { 1 | 4 } else { 1 },
            eo_agents::M_ROLE_BODY_SKIN | eo_agents::M_ROLE_CLOTH => 2,
            _ => continue,
        };
        let ndc = vp.project_point3(p);
        let u = (ndc.x * 0.5 + 0.5) * PW as f32;
        let v = (0.5 - ndc.y * 0.5) * PH as f32;
        if !(0.0..PW as f32).contains(&u) || !(0.0..PH as f32).contains(&v) {
            continue;
        }
        let px = (u as u32 + PW * v as u32) as usize;
        if neutral.depth[px] <= empty.depth[px] {
            continue;
        }
        let hit = inverse.project_point3(Vec3::new(
            2. * (u.floor() + 0.5) / PW as f32 - 1.,
            1. - 2. * (v.floor() + 0.5) / PH as f32, neutral.depth[px],
        ));
        if p.distance(hit) < 0.004 {
            mask[px] |= bit;
        }
    }
    mask
}

#[test]
fn fitted_skin_query_measures_only_the_candidate_with_the_current_camera() {
    let Some(lib) = fitted_library() else { return };
    let ctx = ctx();
    let opts = LookOptions { ao: false, ..Default::default() };
    let features = HeroPeopleFeatures {
        live_pose: true, hd_head: true, morphs: true, sss: true, eyes: true,
        ..HeroPeopleFeatures::NONE
    };
    let shaders = ShaderFeatures { npc_hero: true, ..ShaderFeatures::of(&opts, false, false, false) };
    with_shader_features(shaders, || with_hero_features(features, || {
        let mut r = renderer(&ctx, &lib);
        r.look.set_options(&ctx.device, LookOptions { sky: r.look.options.sky, ..opts });
        r.look.set_time_of_day(10.);
        let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
        let mesh = lib.meta.hero_models.iter().find(|m| m.model == model).unwrap();
        let (a, mut frame, cam, head) = fitted_portrait_pose(&lib, &r, mesh);
        frame.strand_instances.clear();
        let agents = r.agents.get().unwrap();
        let h = agents.hero().unwrap();
        let sample = |eye: &Camera| {
            let (_, query) = h.sample_portrait_skin(model, mesh.base_vertex, || portrait(&ctx, &r, eye));
            query.map(|q| q.read(&ctx).unwrap())
        };
        assert!(sample(&cam).is_none());
        assert_eq!(agents.upload_hero_output(&ctx.queue, &[a], &frame), (1, 1));
        let front = sample(&cam).unwrap();
        eprintln!("visible skin {front}, passes {}", h.portrait_draws());
        assert_eq!(front["skin_visible"], true);
        assert_eq!(front["agent_index"], 0);
        let mut away = cam.clone();
        away.yaw += std::f32::consts::PI;
        let back = sample(&away).unwrap();
        eprintln!("turned away {back}");
        assert_eq!(back["skin_visible"], false);
        let (_, omitted) = h.sample_portrait_skin(model, mesh.base_vertex, || ());
        assert!(omitted.unwrap().read(&ctx).unwrap()["skin_visible"].is_null());
        assert_eq!(sample(&cam).unwrap()["skin_visible"], true);
        agents.upload_heroes(&ctx.queue, Default::default());
        assert!(sample(&cam).is_none());
        assert_eq!(agents.upload_hero_output(&ctx.queue, &[a], &frame), (1, 1));
        assert_eq!(sample(&cam).unwrap()["skin_visible"], true);

        let mut short = frame.clone();
        short.instances[0].mesh_slice[1] -= 1;
        assert_eq!(agents.upload_hero_output(&ctx.queue, &[a], &short), (1, 0));
        assert!(h.claimed_agent_indices().is_empty());
        assert!(sample(&cam).is_none());

        // Lower the camera and the posed walker together. Their projection
        // stays fixed while the opaque slab at y=0 passes between them.
        let mut view = cam.clone();
        view.eye = head - cam.forward() * 2.5 + Vec3::Y * 2.5;
        view.pitch = -std::f32::consts::FRAC_PI_4;
        for blocked in [false, true, false] {
            let drop_m = if blocked { head.y + 1.5 } else { 0. };
            let mut eye = view.clone();
            eye.eye.y -= drop_m;
            let mut walker = a;
            walker.pos[1] -= drop_m;
            let mut pose = frame.clone();
            pose.instances[0].pos_scale[1] -= drop_m;
            h.set_selection_camera(&eye);
            assert_eq!(agents.upload_hero_output(&ctx.queue, &[walker], &pose), (1, 1));
            let (image, query) = h.sample_portrait_skin(model, mesh.base_vertex, || portrait(&ctx, &r, &eye));
            let receipt = query.unwrap().read(&ctx).unwrap();
            let draws = h.portrait_draws();
            assert_eq!(draws[0]["body_in_frustum"], true);
            assert!(draws[0]["encoded"]["skin_cloth_indices"].as_u64().unwrap() > 0);
            assert_eq!(receipt["slot"], front["slot"]);
            assert_eq!(receipt["agent_index"], front["agent_index"]);
            if blocked {
                let ndc = eye.view_proj().project_point3(head - Vec3::Y * drop_m);
                assert!(ndc.x.abs() < 0.001 && ndc.y.abs() < 0.001 && (0.0..1.0).contains(&ndc.z));
                // Reversed Z. The centre ray hits the slab before the face.
                assert!(image.depth[((PH / 2) * PW + PW / 2) as usize] > ndc.z);
            }
            assert_eq!(receipt["skin_visible"], !blocked, "{receipt}, draws {draws}");
        }
    }));
}

/// Change only the lens between uploads. The same live subject must keep
/// moving its mouth and keep the same foot contacts through both switches.
#[test]
fn portrait_detail_preserves_pose_and_speech_across_a_lens_change() {
    let Some(lib) = fitted_library_with_profile(true) else {
        return;
    };
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    let mesh = lib
        .meta
        .hero_models
        .iter()
        .find(|m| m.model == cast.models[0])
        .unwrap();
    let model = lib.models[mesh.model as usize];
    let near = cast.portrait_mesh.expect("live head mesh");
    assert!(!model.meshes.contains(&near));
    assert!(cast.speech_rig);
    assert_eq!(
        cast.eye_overlay(near).len(),
        cast.eye_overlay(model.meshes[0]).len()
    );
    let ctx = ctx();
    let opts = LookOptions {
        ao: false,
        ..Default::default()
    };
    let features = HeroPeopleFeatures {
        people_portrait: true,
        live_pose: true,
        hd_head: true,
        morphs: true,
        eyes: true,
        eye_chart: true,
        hair_hq: true,
        strand_hair: true,
        strand_depth_order: true,
        inset_shadows: true,
        sss: true,
        ..HeroPeopleFeatures::NONE
    };
    let shaders = ShaderFeatures {
        npc_hero: true,
        ..ShaderFeatures::of(&opts, false, false, false)
    };
    with_shader_features(shaders, || {
        with_hero_features(features, || {
            let mut r = renderer(&ctx, &lib);
            r.look.set_options(
                &ctx.device,
                LookOptions {
                    sky: r.look.options.sky,
                    ..opts
                },
            );
            r.look.set_time_of_day(10.);
            let agents = r.agents.get().unwrap();
            assert_eq!(agents.compact_pipeline_reason(), None);
            let hero = agents.hero().unwrap();
            assert!(hero.strands().unwrap().bytes() < 7 * 1024 * 1024);
            let (a, mut frame, mut cam, _) = fitted_portrait_pose(&lib, &r, mesh);
            let mut first = None;
            let mut contact = None;
            for (fov, cheaper, sweat) in [(14., false, 0.), (52., true, 1.), (14., false, 1. / 15.)] {
                eo_render::people_hero::pack_hero_realism(
                    &mut frame.instances[0], sweat, cheaper, Some(0.25),
                );
                cam.fov_y_deg = fov;
                hero.set_selection_camera(&cam);
                if first.is_some() {
                    assert!(hero.selection_changed(&frame.instances));
                }
                let mut neutral = Vec::new();
                for w in [0., 1., 0.] {
                    frame.morph_weights[eo_agents::morphs::VI_AA] = w;
                    assert_eq!(agents.upload_hero_output(&ctx.queue, &[a], &frame), (1, 1));
                    assert!(!hero.selection_changed(&frame.instances));
                    let (slot, active) = hero.uploaded_portrait(mesh.model, mesh.base_vertex).unwrap();
                    assert_eq!(active.mesh_slice[0] != mesh.base_vertex, cheaper);
                    assert_eq!(active.rig_info, frame.instances[0].rig_info);
                    assert!(hero.uploaded_portrait(u32::MAX, mesh.base_vertex).is_none());
                    let (_, query) = hero.sample_portrait_skin(mesh.model, mesh.base_vertex, || {
                        portrait(&ctx, &r, &cam)
                    });
                    let receipt = query.unwrap().read(&ctx).unwrap();
                    assert_eq!(receipt["slot"], slot);
                    assert_eq!(receipt["skin_visible"], true);
                    let status = hero.portrait_draws();
                    let row = &status[0];
                    assert_eq!(row["model"], mesh.model);
                    assert_eq!(row["complete_pose"], true);
                    assert_eq!(row["pose_status"], "complete");
                    assert_eq!(row["speech_rig"], true);
                    assert_eq!(row["reduced_live_mesh"], cheaper);
                    assert_eq!(row["encoded"]["measured_scalp"], !cheaper);
                    assert!(row["encoded"]["opaque_eye_indices"].as_u64().unwrap() > 0);
                    let count = row["mesh_slice"][1].as_u64().unwrap() as u32;
                    assert_eq!(count < mesh.vertex_count, cheaper);
                    let fibres = row["scheduled_strands"].as_u64().unwrap();
                    assert_eq!(fibres == 0, cheaper);
                    assert!(fibres <= 4_608);
                    let feet = &row["pose_upload"]["foot_relative"];
                    assert!(!feet.is_null());
                    assert_eq!(contact.get_or_insert_with(|| feet.clone()), feet);
                    let current = skinned_positions(&ctx, &r, count);
                    assert!(current.iter().all(|p| p.is_finite()));
                    if neutral.is_empty() {
                        if !cheaper {
                            assert_eq!(*first.get_or_insert_with(|| current.clone()), current);
                        }
                        neutral = current;
                    } else if w == 0. {
                        assert_eq!(current, neutral);
                    } else {
                        let moved = current
                            .iter()
                            .zip(&neutral)
                            .filter(|(a, b)| a.distance(**b) > 0.001)
                            .count();
                        assert!(moved > 20, "speech failed on {count} vertices");
                    }
                }
            }
            // A frozen actor must respond to a scoped material edit even when
            // the camera, pose and selected mesh stay exactly the same.
            let pigment = |amount: f32| {
                hero.set_portrait_view(&cam, Some(amount));
                hero.set_selection_camera(&cam);
                assert!(hero.selection_changed(&frame.instances));
                assert_eq!(agents.upload_hero_output(&ctx.queue, &[a], &frame), (1, 1));
                assert!(!hero.selection_changed(&frame.instances));
                let image = portrait(&ctx, &r, &cam);
                let (_, active) = hero.uploaded_portrait(mesh.model, mesh.base_vertex).unwrap();
                assert_eq!(active.rig_info, frame.instances[0].rig_info);
                assert_eq!(hero.portrait_draws()[0]["lip_tint"], amount);
                image
            };
            let clean = portrait(&ctx, &r, &cam);
            let tinted = pigment(1.);
            let cleared = pigment(0.);
            let affected = clean.rgba.iter().enumerate().filter(|(i, base)| {
                let distance = |img: &Portrait| (0..3)
                    .map(|c| i32::from(base[c].abs_diff(img.rgba[*i][c])))
                    .sum::<i32>();
                distance(&tinted) > distance(&cleared) + 6
            }).count();
            assert!(affected > 5 && affected < clean.rgba.len() / 20, "tinted {affected} pixels");
            // A rigid 60-degree knee flexion should keep the patella from
            // shrinking into the joint when blending calf and thigh weights.
            use eo_agents::pose_pool::{J_L_CALF, J_R_CALF};
            for calf in [J_L_CALF, J_R_CALF] {
                let centre = Vec3::from(cast.actor_bind(mesh.model).unwrap()[calf]);
                let flex = Quat::from_rotation_x(60f32.to_radians());
                for (j, rows) in frame.live_bones.chunks_exact_mut(3).enumerate() {
                    let q = if (calf..=calf + 2).contains(&j) {
                        flex
                    } else {
                        Quat::IDENTITY
                    };
                    let rot = glam::Mat3::from_quat(q).transpose();
                    let shift = centre - q * centre;
                    for (i, row) in rows.iter_mut().enumerate() {
                        *row = rot.col(i).extend(shift[i]).to_array();
                    }
                }
                for fov in [14., 52.] {
                    cam.fov_y_deg = fov;
                    hero.set_selection_camera(&cam);
                    assert_eq!(agents.upload_hero_output(&ctx.queue, &[a], &frame), (1, 1));
                    let _ = portrait(&ctx, &r, &cam);
                    let status = hero.portrait_draws();
                    let slice = &status[0]["mesh_slice"];
                    let base = slice[0].as_u64().unwrap() as usize;
                    let count = slice[1].as_u64().unwrap() as u32;
                    let actual = skinned_positions(&ctx, &r, count);
                    let mut samples = 0;
                    let mut linear_loss = 0.;
                    let mut fitted_loss = 0.;
                    for (i, p) in actual.iter().enumerate() {
                        let at = base + i;
                        let v = &lib.vertices[at];
                        if lib.hero_extra[at].attrs[3] != 0x52 {
                            continue;
                        }
                        let weight = |j: usize| {
                            v.joints
                                .iter()
                                .position(|&k| k as usize == j)
                                .map_or(0., |i| v.weights[i] as f32 / 255.)
                        };
                        let w = weight(calf);
                        if !(0.2..=0.8).contains(&w) || weight(calf - 1) + w < 0.999 {
                            continue;
                        }
                        let ray = Vec3::from(v.pos) - centre;
                        if ray.y.abs() > 0.025 || ray.z <= 0.02 {
                            continue;
                        }
                        let linear = ray.lerp(flex * ray, w);
                        let placed = Quat::from_array(a.rot).inverse() * *p - centre;
                        linear_loss += (linear.length() - ray.length()).abs();
                        fitted_loss += (placed.length() - ray.length()).abs();
                        samples += 1;
                    }
                    assert!(samples > 10, "missing knee samples");
                    assert!(
                        fitted_loss < linear_loss * 0.5,
                        "{samples} anterior knee points: fitted error {fitted_loss}, linear {linear_loss}"
                    );
                }
            }
        })
    });
}

#[test]
fn portrait_sky_fill_does_not_draw_lamp_streaks_on_unlit_hair() {
    let Some(lib) = fitted_library_with_profile(true) else {
        return;
    };
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    let mesh = lib
        .meta
        .hero_models
        .iter()
        .find(|m| m.model == cast.models[0])
        .unwrap();
    let ctx = ctx();
    let sky = eo_render::sky::SkyOptions {
        lights: true,
        atmosphere: true,
        ev100: true,
        filmic: true,
        ..eo_render::sky::SkyOptions::off()
    };
    let opts = LookOptions {
        sky,
        physical_materials: true,
        ao: false,
        ..Default::default()
    };
    let features = HeroPeopleFeatures {
        people_portrait: true,
        live_pose: true,
        hd_head: true,
        morphs: true,
        eyes: true,
        eye_chart: true,
        hair_hq: true,
        strand_hair: true,
        strand_depth_order: true,
        inset_shadows: true,
        sss: true,
        ..HeroPeopleFeatures::NONE
    };
    let shaders = ShaderFeatures {
        npc_hero: true,
        ..ShaderFeatures::of(&opts, false, false, false)
    };
    with_shader_features(shaders, || {
        with_hero_features(features, || {
            let mut r = renderer(&ctx, &lib);
            r.look.set_options(&ctx.device, opts);
            r.look.set_time_of_day(10.);
            let agents = r.agents.get().unwrap();
            assert_eq!(agents.compact_pipeline_reason(), None);
            let hero = agents.hero().unwrap();
            let (a, frame, mut cam, head) = fitted_portrait_pose(&lib, &r, mesh);
            use eo_sky::lights::{SegmentIn, place_street_lamps};
            let lamps = place_street_lamps(
                &[SegmentIn {
                    highway: "residential",
                    width: 6.,
                    sidewalk_left: 1.8,
                    sidewalk_right: 0.,
                    points: &[[-13., -3.7], [19., -3.7]],
                }],
                |_, _| 0.,
            );
            cam.fov_y_deg = 7.0;
            cam.yaw -= 13f32.to_radians();
            cam.pitch = -0.046;
            cam.eye = head + Vec3::Y * 0.098 - cam.forward() * 1.25;
            hero.set_selection_camera(&cam);
            assert_eq!(agents.upload_hero_output(&ctx.queue, &[a], &frame), (1, 1));
            assert_eq!(lamps.len(), 1);
            // Keep the crown in the centre. A bright line covers a fraction
            // of a percent of the hair, so a mean alone misses the regression.
            let sample = |hour, sources: &[eo_sky::lights::LampLight]| {
                r.look.set_time_of_day(hour);
                assert_eq!(r.look.sky.set_lamps(&ctx.queue, sources), sources.len());
                let _ = portrait(&ctx, &r, &cam);
                let pic = portrait(&ctx, &r, &cam);
                let status = hero.portrait_draws();
                assert_eq!(status[0]["encoded"]["measured_scalp"], true);
                assert!(status[0]["scheduled_strands"].as_u64().unwrap() > 0);
                let mut values = Vec::new();
                for y in PH / 2 - 40..PH / 2 + 30 {
                    for x in PW / 2 - 70..PW / 2 + 70 {
                        let i = (y * PW + x) as usize;
                        if pic.depth[i] > 0. {
                            let [r, g, b, _] = pic.rgba[i];
                            values.push(r.max(g).max(b));
                        }
                    }
                }
                assert!(values.len() > 9000, "camera missed the crown");
                values.sort_unstable();
                let n = values.len();
                (values[n / 2], values[999 * n / 1000])
            };
            let dusk = sample(19.25, &[]);
            let night = sample(22.25, &[]);
            let lamp = sample(22.25, &lamps);
            let day = sample(9.25, &[]);
            assert!(
                lamp.0 > night.0.saturating_add(10) && day.0 > night.0.saturating_add(10),
                "missing direct light response: {night:?} {lamp:?} {day:?}"
            );
            assert!(
                dusk.1.max(night.1) < day.1.min(lamp.1) / 4,
                "unlit hair glints: dusk {dusk:?}, night {night:?}, lit {lamp:?}, day {day:?}"
            );
            // A nonregional portrait still reads the weather uniform. A
            // clear sky must restore the same receiver after a storm or a
            // night lamp, even when the options disable all sky passes.
            use eo_render::sky::{SkyOptions, WeatherMode};
            let clear = SkyOptions {
                weather: WeatherMode::Preset(eo_sky::Kind::Clear),
                ..SkyOptions::off()
            };
            let repeat = |sky, hour, lamps: &[eo_sky::lights::LampLight]| {
                r.look.set_sky_options(sky);
                r.look.sky.set_clock(0., 0.);
                r.look.invalidate();
                r.look.align_frame_phase(eo_render::CAPTURE_PHASE_PERIOD);
                sample(hour, lamps);
                portrait(&ctx, &r, &cam).rgba
            };
            let normal = repeat(clear, 10., &[]);
            let grey = repeat(SkyOptions {
                clouds: true, cloud_shadows: true,
                weather: WeatherMode::Preset(eo_sky::Kind::Overcast),
                ..clear
            }, 14.5, &[]);
            let after_cloud = repeat(clear, 10., &[]);
            let night = repeat(SkyOptions { lights: true, ..clear }, 23.4, &lamps);
            let after_lamp = repeat(clear, 10., &[]);
            let difference = |image: &[[u8; 4]]| {
                normal.iter().zip(image)
                    .flat_map(|(a, b)| (0..3).map(move |k| u64::from(a[k].abs_diff(b[k]))))
                    .sum::<u64>() as f64 / (3 * normal.len()) as f64
            };
            assert!(difference(&grey) > 3. && difference(&night) > 3.);
            for restored in [after_cloud, after_lamp] {
                let drift = difference(&restored);
                assert!(drift < 1., "clear sky retained prior weather: {drift:.3} levels");
            }
        })
    });
}

#[test]
fn fitted_portrait_pixels_follow_expression_groom_and_inset() {
    let Some(lib) = fitted_library() else { return };
    let ctx = ctx();
    let opts = LookOptions { ao: false, ..Default::default() };
    let features = HeroPeopleFeatures {
        live_pose: true, hd_head: true, morphs: true, eyes: true, hair_hq: true,
        strand_hair: true, inset_shadows: true, ..HeroPeopleFeatures::NONE
    };
    let shaders = ShaderFeatures { npc_hero: true, ..ShaderFeatures::of(&opts, false, false, false) };
    with_shader_features(shaders, || {
        let make = |inset_shadows| with_hero_features(HeroPeopleFeatures { inset_shadows, ..features }, || {
            let mut r = renderer(&ctx, &lib);
            let on = LookOptions { sky: r.look.options.sky, ..opts };
            r.look.set_options(&ctx.device, on);
            r.look.set_time_of_day(10.);
            let agents = r.agents.get().unwrap();
            assert_eq!(agents.compact_pipeline_reason(), None);
            assert_eq!(agents.hero().unwrap().features().inset_shadows, inset_shadows);
            r
        });
        let r = make(true);
        let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
        let mesh = lib.meta.hero_models.iter().find(|m| m.model == model).unwrap();
        let (a, mut frame, cam, head) = fitted_portrait_pose(&lib, &r, mesh);
        let groom = std::mem::take(&mut frame.strand_instances);
        let source = &lib.strand_grooms[groom[0].groom_id as usize];
        assert_eq!(source.strands.len(), 111_789);
        assert_eq!(source.attach_tri_count, mesh.face_tri_count);
        let submit = |r: &Renderer, frame: &HeroFrameOutput| {
            let agents = r.agents.get().unwrap();
            assert_eq!(agents.upload_hero_output(&ctx.queue, &[a], frame), (1, 1));
            let h = agents.hero().unwrap();
            assert_eq!(h.portrait_draws()[0]["encoded"]["skin_cloth_indices"], 0);
            let image = portrait(&ctx, r, &cam);
            assert_exclusive_hero(&ctx, r);
            let status = h.portrait_draws();
            let draw = &status[0];
            eprintln!("fitted portrait {draw}");
            assert_eq!(draw["agent_index"], 0);
            assert_eq!(draw["slot"], 0);
            assert_eq!(draw["lod"], 0);
            assert_eq!(draw["joints"], 55);
            assert_eq!(draw["head_in_frustum"], true);
            assert_eq!(draw["encoded"]["morph_skin"], true);
            assert!(draw["encoded"]["skin_cloth_indices"].as_u64().unwrap() > 0);
            assert!(draw["encoded"]["opaque_eye_indices"].as_u64().unwrap() > 0);
            assert_eq!(draw["encoded"]["inset_shadow"], h.features().inset_shadows);
            let measured = !frame.strand_instances.is_empty();
            assert_eq!(draw["scheduled_strands"], if measured { source.strand_count } else { 0 });
            assert_eq!(draw["encoded"]["measured_scalp"], measured);
            image
        };
        let empty = portrait(&ctx, &r, &cam);
        let neutral = submit(&r, &frame);
        let skin = skinned_positions(&ctx, &r, mesh.vertex_count);
        let mut expressive = frame.clone();
        for channel in [eo_agents::morphs::AK_EYE_BLINK_L, eo_agents::morphs::AK_EYE_BLINK_R,
            eo_agents::morphs::AK_MOUTH_SMILE_L, eo_agents::morphs::AK_MOUTH_SMILE_R] {
            expressive.morph_weights[channel] = 1.;
        }
        let smile = submit(&r, &expressive);
        let flexed = skinned_positions(&ctx, &r, mesh.vertex_count);
        let mut with_hair = frame.clone();
        with_hair.strand_instances = groom;
        let hair = submit(&r, &with_hair);
        let restored = submit(&r, &frame);
        drop(r);
        // Rebuild only for the compiled shadow feature. Compare the
        // same neutral pose after the same empty first frame.
        let control = make(false);
        portrait(&ctx, &control, &cam);
        let cascade = submit(&control, &frame);
        if let Some(dir) = std::env::var_os("EO_PORTRAIT_TEST_FRAMES") {
            std::fs::create_dir_all(&dir).unwrap();
            for (tag, pic) in [("empty", &empty), ("neutral", &neutral), ("smile", &smile),
                ("scalp", &hair), ("restored", &restored), ("cascade", &cascade)] {
                let file = std::fs::File::create(Path::new(&dir).join(format!("{tag}.png"))).unwrap();
                let mut png = png::Encoder::new(file, PW, PH);
                png.set_color(png::ColorType::Rgba);
                png.write_header().unwrap().write_image_data(bytemuck::cast_slice(&pic.rgba)).unwrap();
            }
        }
        let mask = fitted_portrait_surface_mask(&lib, mesh, &cam, &empty, &neutral, &skin, &flexed);
        let head_radius = mesh.head_center[3];
        let extent_px = 0.5 * PH as f32 * head_radius
            / ((cam.eye.distance(head) - head_radius) * (0.5 * cam.fov_y_deg.to_radians()).tan());
        let (mut face, mut body, mut expression, mut scalp, mut inset) = (0, 0, 0, 0, 0);
        for (i, bits) in mask.into_iter().enumerate() {
            let rgb = |pic: &Portrait| pic.rgba[i][..3].iter().map(|&c| i32::from(c)).sum::<i32>();
            let delta = |pic: &Portrait| (rgb(pic) - rgb(&neutral)).abs();
            let noise = delta(&restored);
            if delta(&empty) > noise + 12 {
                face += usize::from(bits & 1 != 0);
                body += usize::from(bits & 2 != 0);
            }
            expression += usize::from(bits & 4 != 0 && delta(&smile) > noise + 9);
            inset += usize::from(bits & 1 != 0 && rgb(&cascade) - rgb(&neutral) > noise + 6);
            // The camera centres the eyes. Count added coverage above
            // them on clear sky only. Hiding the proxy's fringe without
            // drawing the new fibres moves colour towards the empty sky.
            let dx = (i as u32 % PW) as f32 + 0.5 - PW as f32 * 0.5;
            let dy = PH as f32 * 0.5 - (i as u32 / PW) as f32 - 0.5;
            if dx.abs() <= extent_px && (0.0..extent_px).contains(&dy)
                && empty.depth[i] == 0. && neutral.depth[i] == 0. && hair.depth[i] == 0.
                && (rgb(&hair) - rgb(&empty)).abs() > delta(&empty) + noise + 12
            {
                scalp += 1;
            }
        }
        eprintln!("fitted portrait pixels: face {face}, body {body}, expression {expression}, scalp over sky {scalp}, inset {inset}");
        assert!(face > 100 && body > 10 && expression > 10 && scalp > 10 && inset > 5);
    });
}

#[test]
fn fitted_portrait_ordered_groom_survives_sky_temporal_resolve_and_lens_shift() {
    use eo_render::sky::SkyOptions;

    let Some(lib) = fitted_library() else { return };
    let ctx = ctx();
    // Exercise High native-resolution reconstruction with the atmospheric
    // sky. Freeze exposure and weather, and omit unrelated screen effects.
    let sky = SkyOptions {
        atmosphere: true, spectral_sky: true, taa: true, tsr: true,
        taa_polish: true, motion_vectors: true, rcas: true,
        ..SkyOptions::off()
    };
    let opts = LookOptions { ao: false, sky, ..Default::default() };
    let features = HeroPeopleFeatures {
        live_pose: true, hd_head: true, morphs: true, eyes: true, hair_hq: true,
        strand_hair: true, strand_depth_order: true, inset_shadows: true,
        ..HeroPeopleFeatures::NONE
    };
    let shaders = ShaderFeatures { npc_hero: true, ..ShaderFeatures::of(&opts, false, false, false) };
    with_shader_features(shaders, || with_hero_features(features, || {
        let mut r = renderer(&ctx, &lib);
        r.look.set_options(&ctx.device, opts);
        r.look.set_time_of_day(10.);
        assert!(r.look.sky.options().atmosphere && r.look.sky.options().taa && r.look.sky.options().tsr);
        assert!(r.look.tsr_active() && r.look.taa_polish_active());
        let agents = r.agents.get().unwrap();
        assert_eq!(agents.compact_pipeline_reason(), None);
        let h = agents.hero().unwrap();
        let model = lib.meta.metahuman_actor.as_ref().unwrap().models[0];
        let mesh = lib.meta.hero_models.iter().find(|m| m.model == model).unwrap();
        let (a, with_hair, mut cam, head) = fitted_portrait_pose(&lib, &r, mesh);
        let source = &lib.strand_grooms[with_hair.strand_instances[0].groom_id as usize];
        assert_eq!(source.strands.len(), 111_789);
        assert_eq!(source.attach_tri_count, mesh.face_tri_count);
        let mut neutral_frame = with_hair.clone();
        neutral_frame.strand_instances.clear();
        let limits = ctx.device.limits();
        let ordered = limits.max_compute_invocations_per_workgroup >= 256
            && limits.max_compute_workgroup_size_x >= 256
            && limits.max_compute_workgroup_storage_size >= 5120;
        assert_eq!(source.verts_per_strand, 16);
        assert_ne!(source.flags & 2, 0, "expected the measured scalp");
        assert!(h.features().strand_hair);
        assert_eq!(h.features().strand_depth_order, ordered);
        if !ordered {
            eprintln!("adapter does not support section depth ordering; testing the unsorted measured fringe");
        }

        // Move the optical centre by many pixels, keeping the entire close
        // view on screen. Temporal jitter must be removed without losing
        // this persistent camera shift.
        cam.jitter = [0.46, 0.10];
        portrait(&ctx, &r, &cam);
        portrait(&ctx, &r, &cam);
        let matched_samples = std::cell::Cell::new(None);
        let capture = |check_draw: &dyn Fn()| {
            // Start every layer with the same fresh sample, then immediately
            // render its next sample with the shifted camera and history intact.
            r.look.set_sky_options(SkyOptions { taa: false, ..sky });
            r.look.set_sky_options(sky);
            r.look.align_frame_phase(16);
            r.look.sky.set_clock(0., 0.);
            let cold = portrait(&ctx, &r, &cam);
            let cold_sample = r.look.sky.jitter();
            check_draw();
            assert!(!r.look.sky.is_reset_frame());
            assert_eq!(r.look.sky.lighting_state()["history_frames"], 0);
            let cold_frame = r.look.sky.frame_index();
            let accumulated = portrait(&ctx, &r, &cam);
            let accumulated_sample = r.look.sky.jitter();
            check_draw();
            assert_eq!(r.look.sky.frame_index(), cold_frame.wrapping_add(1));
            assert_eq!(r.look.sky.lighting_state()["history_frames"], 1);
            let samples = [cold_sample, accumulated_sample];
            for sample in samples {
                assert_ne!(sample, [0.; 2], "expected a nonzero temporal sample");
            }
            assert_ne!(cold_sample, accumulated_sample);
            if let Some(previous) = matched_samples.replace(Some(samples)) {
                assert_eq!(samples, previous, "unmatched temporal samples");
            }

            // Both consecutive draws have overwritten the confidence targets.
            // One must be the reset frame, the other must accumulate.
            let confidence = portrait_tsr_confidence(&ctx, &r);
            let counts = confidence.each_ref().map(|v| v.iter().filter(|&&n| n > 0).count());
            eprintln!("fitted High TSR confident pixels by parity: {counts:?}");
            assert_eq!(counts.iter().filter(|&&n| n > 0).count(), 1,
                "expected one reset and one accumulated TSR frame");
            let accumulated_confidence = confidence.into_iter().zip(counts)
                .find(|(_, count)| *count > 0).unwrap().0;
            ([cold, accumulated], accumulated_confidence)
        };
        let skin_samples = std::cell::RefCell::new(Vec::with_capacity(2));
        let submit = |frame: &HeroFrameOutput, read_skin: bool| {
            assert_eq!(agents.upload_hero_output(&ctx.queue, &[a], frame), (1, 1));
            let (slot, accepted) = h.uploaded_mesh(mesh.base_vertex).expect("fitted mesh rejected");
            assert_eq!(slot, 0);
            assert_eq!(accepted.rig_info[1], 55);
            assert_eq!(accepted.mesh_slice, [mesh.base_vertex, mesh.vertex_count, 0, 0]);
            assert_eq!(h.claimed_agent_indices(), [0]);
            capture(&|| {
                assert_exclusive_hero(&ctx, &r);
                let status = h.portrait_draws();
                let draw = &status[0];
                assert_eq!(draw["agent_index"], 0);
                assert_eq!(draw["lod"], 0);
                assert_eq!(draw["head_in_frustum"], true);
                assert_eq!(draw["encoded"]["morph_skin"], true);
                assert!(draw["encoded"]["skin_cloth_indices"].as_u64().unwrap() > 0);
                assert!(draw["encoded"]["opaque_eye_indices"].as_u64().unwrap() > 0);
                assert_eq!(draw["encoded"]["inset_shadow"], true);
                let measured = !frame.strand_instances.is_empty();
                assert_eq!(draw["scheduled_strands"], if measured { source.strand_count } else { 0 });
                assert_eq!(draw["encoded"]["measured_scalp"], measured);
                assert_eq!(h.strands().unwrap().ordered_sections() > 0, measured && ordered);
                if read_skin {
                    skin_samples.borrow_mut().push(skinned_positions(&ctx, &r, mesh.vertex_count));
                }
            })
        };
        let (empty, _) = capture(&|| {});
        let (neutral, _) = submit(&neutral_frame, true);
        let (hair, confidence) = submit(&with_hair, false);
        let (restored, _) = submit(&neutral_frame, false);
        let mut common_fringe = 0;
        let mut first_fringe = vec![false; (PW * PH) as usize];
        let skin_samples = skin_samples.into_inner();
        let layers = [empty, neutral, hair, restored];
        let centre = cam.view_proj().project_point3(head);
        let cx = (centre.x * 0.5 + 0.5) * PW as f32;
        let cy = (0.5 - centre.y * 0.5) * PH as f32;
        let radius = mesh.head_center[3];
        let extent = 0.5 * PH as f32 * radius
            / ((cam.eye.distance(head) - radius) * (0.5 * cam.fov_y_deg.to_radians()).tan());
        for (index, temporal) in matched_samples.get().unwrap().into_iter().enumerate() {
            let (phase, prefix) = if index == 0 { ("cold", "high") } else { ("accumulated", "high-accumulated") };
            let [empty, neutral, hair, restored] = layers.each_ref().map(|layer| &layer[index]);
            if let Some(dir) = std::env::var_os("EO_PORTRAIT_TEST_FRAMES") {
                std::fs::create_dir_all(&dir).unwrap();
                for (tag, pic) in [("empty", empty), ("neutral", neutral), ("scalp", hair), ("restored", restored)] {
                    let file = std::fs::File::create(Path::new(&dir).join(format!("{prefix}-{tag}.png"))).unwrap();
                    let mut png = png::Encoder::new(file, PW, PH);
                    png.set_color(png::ColorType::Rgba);
                    png.write_header().unwrap().write_image_data(bytemuck::cast_slice(&pic.rgba)).unwrap();
                }
            }
            // Depth was drawn at the sample position; color was resolved to the
            // real optical centre. Identify skin and cloth independently using
            // the indexed mesh and its GPU-skinned positions.
            let sampled = Camera { jitter: [cam.jitter[0] + temporal[0], cam.jitter[1] + temporal[1]], ..cam };
            let skin = &skin_samples[index];
            let mask = fitted_portrait_surface_mask(&lib, mesh, &sampled, empty, neutral, skin, skin);
            let (mut face, mut body, mut scalp, mut misplaced) = (0, 0, 0, 0);
            let mut face_history = 0;
            for (i, bits) in mask.into_iter().enumerate() {
                let distance = |a: &Portrait, b: &Portrait| {
                    a.rgba[i][..3].iter().zip(&b.rgba[i][..3])
                        .map(|(&a, &b)| i32::from(a.abs_diff(b))).sum::<i32>()
                };
                let noise = distance(neutral, restored);
                if distance(neutral, empty) > noise + 12 {
                    face += usize::from(bits & 1 != 0);
                    face_history += usize::from(index == 1 && bits & 1 != 0 && confidence[i] > 0);
                    body += usize::from(bits & 2 != 0);
                }
                if empty.depth[i] != 0. || neutral.depth[i] != 0. || hair.depth[i] != 0. || restored.depth[i] != 0.
                    || distance(hair, empty) <= distance(neutral, empty).max(distance(restored, empty)) + noise + 12
                {
                    continue;
                }
                // Over uncovered sky, removing a proxy cannot explain pixels
                // that move farther from the empty sky than either control.
                let x = (i as u32 % PW) as f32 + 0.5;
                let y = (i as u32 / PW) as f32 + 0.5;
                if (x - cx).abs() <= extent && (0.0..extent).contains(&(cy - y)) {
                    scalp += 1;
                    if index == 0 {
                        first_fringe[i] = true;
                    } else if first_fringe[i] {
                        common_fringe += 1;
                    }
                }
                // A lost optical-centre shift puts the fringe near the middle
                // of the screen. This clear-sky region excludes the real head.
                if (x - PW as f32 * 0.5).abs() <= extent && (0.0..extent).contains(&(PH as f32 * 0.5 - y))
                    && (x - cx).abs() > extent + 2.
                {
                    misplaced += 1;
                }
            }
            eprintln!("fitted High portrait: {phase}, sample {temporal:?}, ordered {ordered}, face {face}, body {body}, scalp {scalp}, misplaced {misplaced}");
            assert!(face > 100 && body > 10);
            assert!(scalp > 10 && misplaced < scalp, "measured fringe missed the shifted, visible scalp");
            if index == 1 {
                // Skin resolves through TSR. The measured fringe is composited
                // afterwards and must stay in place across jitter samples.
                eprintln!("TSR history on face {face_history}, common fringe {common_fringe}");
                assert!(face_history > 100 && common_fringe > 10);
            }
        }
    }));
}
