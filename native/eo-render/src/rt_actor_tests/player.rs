//! Exercise real camera scatter and both slot spans with a tiny scene.
//! Nonzero mesh base, first index, agent index, palette and local shift.
use super::*;
use eo_agents::{AGENT_PLAYER, AgentMaterial, AgentVertex, CLASS_PERSON, GpuMesh, GpuModel, M_ATLAS};

fn library() -> Library {
    let mut lib = Library::default();
    lib.generator = Some(eo_agents::wardrobe::Generator::new(42));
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
