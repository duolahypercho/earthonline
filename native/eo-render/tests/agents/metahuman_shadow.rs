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
    let Some(profile) = std::env::var_os("EO_METAHUMAN_FIT") else {
        eprintln!("skipping optional fitted hero GPU test without EO_METAHUMAN_FIT and EO_METAHUMAN_ACTOR");
        return None;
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
    Some(base.with_metahuman_fit(Path::new(&actor), Path::new(&profile)).unwrap())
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
        let [x, y, z] = r.look.frame().key_dir.map(|v| v as f32);
        assert!(y > 0.);
        let angle = x.atan2(z) + 0.55;
        let rot = Quat::from_rotation_y(angle);
        let a = GpuAgent { model, rot: rot.to_array(), scale: 1., color: u32::MAX, clip: CLIP_IDLE, ..Default::default() };
        let request = LiveHeroRequest {
            citizen_key: 7, agent_index: 0, agent: &a, rich: None, region_origin: [0.; 2],
            dist_to_cam: 1.25, seated_wheel_local: None, seated_steer_rad: 0., ev100: 10.,
            cold_fog: 0., rain_wetness: 0., wind_world: Vec3::ZERO, dna: None,
            emit_strands: true, pose_override: None,
        };
        let (mut frame, _) = LivePosePool::new(1).evaluate(&lib, &[request], 0., |_, _| 0.);
        assert_eq!(frame.instances.len(), 1);
        assert_eq!(frame.strand_instances.len(), 1);
        let groom = std::mem::take(&mut frame.strand_instances);
        let source = &lib.strand_grooms[groom[0].groom_id as usize];
        assert_eq!(source.strands.len(), 111_789);
        assert_eq!(source.attach_tri_count, mesh.face_tri_count);
        frame.morph_weights.fill(0.);
        let eyes = (Vec3::from_slice(&mesh.eye_left) + Vec3::from_slice(&mesh.eye_right)) * 0.5;
        let rows = &frame.live_bones[3 * eo_agents::pose_pool::J_HEAD..];
        let head = rot * Vec3::from_array(std::array::from_fn(|i| glam::Vec4::from(rows[i]).dot(eyes.extend(1.))));
        let mut cam = Camera::new(head + rot * Vec3::Z * 1.25, -angle, 0., PW as f32 / PH as f32);
        cam.fov_y_deg = 32.;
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
