use super::*;

#[test]
fn timed_proof_requires_the_agent_feed_or_a_terminal_result() {
    assert!(!Session::test_ready(false, false, 0).unwrap());
    assert!(Session::test_ready(true, false, 8).unwrap());
    assert!(Session::test_ready(false, true, 1).is_err());
    assert!(Session::test_ready(true, true, 1).is_err());
    assert!(Session::test_ready(false, false, 1800).is_err());
}

#[test]
fn timed_proof_waits_for_a_resident_prop_tile_or_a_settled_empty_view() {
    assert!(!Session::test_props_ready(false, false, &[], 8).unwrap());
    assert!(Session::test_props_ready(true, false, &[], 9).unwrap());
    assert!(Session::test_props_ready(false, true, &[], 9).unwrap());
    assert!(Session::test_props_ready(true, true, &["upload failed".into()], 9).is_err());
    assert!(Session::test_props_ready(false, true, &["worker stopped".into()], 9).is_err());
    assert!(Session::test_props_ready(false, false, &[], 1800).is_err());
}

#[test]
fn status_feature_survey_is_opt_in() {
    let mut request = json!({"op":"status","actor":"observe"});
    let decode = |input| serde_json::from_value::<Command>(input);
    assert!(matches!(decode(request.clone()), Ok(Command::Status { include_features: false, .. })));
    request["include_features"] = json!(true);
    assert!(matches!(decode(request.clone()), Ok(Command::Status { include_features: true, .. })));
    request["include_features"] = json!("yes");
    assert!(decode(request).is_err());
}

#[test]
fn grove_frames_reject_stale_presentations_and_retire_gaps_and_cut_epochs() {
    let mut frames = GroveFrames::default();
    let sample = |frame: u64, epoch: u64| Some(json!({"frame":frame,"epoch":epoch}));
    for n in 1..=12 {
        frames.push(n, sample(n, 1));
    }
    assert_eq!(frames.history.len(), GroveFrames::CAP);
    assert_eq!(frames.history.front().unwrap()["frame"], 7);
    frames.push(13, sample(12, 1));
    assert!(frames.history.is_empty());
    frames.push(14, sample(14, 1));
    frames.push(16, sample(16, 1));
    assert_eq!(frames.history.len(), 1);
    frames.push(17, sample(17, 2));
    assert_eq!(frames.history.len(), 1);
    frames.push(18, None);
    assert!(frames.history.is_empty());
}

#[test]
fn city_return_keeps_the_first_local_receipt_until_another_park() {
    let mut state = CityReturn::default();
    let unexpected = || -> Value { panic!("unexpected rendering status request") };
    state.presented(false, unexpected);
    state.presented(true, unexpected);
    state.presented(true, unexpected);
    assert!(state.receipt.is_none());
    let first = json!({"presented_frame": 6550, "rendering": {"nanite_observation": null}});
    state.presented(false, || first.clone());
    state.presented(false, unexpected);
    assert_eq!(state.receipt.as_ref(), Some(&first));
    state.presented(false, unexpected);
    assert_eq!(state.receipt.as_ref(), Some(&first));
    state.presented(true, unexpected);
    assert!(state.receipt.is_none());
    state.presented(false, || json!(7000));
    state.presented(true, unexpected);
    assert!(state.receipt.is_none());
    state.presented(false, || json!(7100));
    assert_eq!(state.receipt.take(), Some(json!(7100)));
}

#[test]
fn a_restart_snapshot_gives_back_feet_and_yaw_and_rejects_bad_poses() {
    let dir = std::env::temp_dir().join(format!("eo-resume-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("snap.json");
    std::fs::write(&path, r#"{"player":{"feet":[1.5,20.25,-3],"yaw":0.75},"values":{}}"#).unwrap();
    let ResumePose { feet, yaw, pitch, .. } = resume_pose(&path).unwrap();
    assert_eq!((feet, yaw), (glam::DVec3::new(1.5, 20.25, -3.), 0.75));
    assert_eq!(pitch, None);
    let mut snap = json!({"player":{"feet":[1,2,3],"yaw":0.75},
        "camera":{"forward":[0.,0.6,-0.8]}});
    std::fs::write(&path, snap.to_string()).unwrap();
    let legacy = resume_pose(&path).unwrap().pitch.unwrap();
    assert!((legacy + eo_player::camera::on_foot::rest_elevation() + 0.6_f64.asin()).abs() < 1e-9);
    snap["camera"]["eye_m"] = json!([1.0001,3.7,3.]);
    std::fs::write(&path, snap.to_string()).unwrap();
    assert!((resume_pose(&path).unwrap().pitch.unwrap() + 0.6_f64.asin()).abs() < 1e-9);
    snap["player"]["pitch"] = json!(0.37);
    snap["player"]["first_person"] = json!(true);
    std::fs::write(&path, snap.to_string()).unwrap();
    let pose = resume_pose(&path).unwrap();
    assert_eq!(pose.pitch, Some(0.37));
    assert!(pose.first_person);
    snap["player"]["pitch"] = json!("bad pitch");
    std::fs::write(&path, snap.to_string()).unwrap();
    assert!(resume_pose(&path).is_err());
    std::fs::write(&path, r#"{"player":{"feet":[1,2],"yaw":0}}"#).unwrap();
    assert!(resume_pose(&path).is_err());
    std::fs::write(&path, r#"{"player":null}"#).unwrap();
    assert!(resume_pose(&path).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn restart_snapshot_restores_the_scoped_layer_before_cooking() {
    let bytes = br#"{
        "player":{"feet":[1,2,3],"yaw":0},
        "values":{"paused":true,"at.world":{"npc/portrait.hair":"varied"},
                  "at.city/sf":{"npc/portrait.actor_hair":"bun"}}
    }"#;
    let pose = decode_resume_pose(bytes).unwrap();
    let mut records = eo_assets::material_live::LiveRecords::default();
    records.add_settings().unwrap();
    records.set_layer(pose.layer.unwrap()).unwrap();
    assert_eq!(records.layer().at.len(), 2);
    let city = crate::scoped_settings::in_city(&records);
    let own = eo_assets::material_record::Value::Own;
    let actor = records.resolve("npc/portrait.actor_hair", &city, &own).unwrap();
    assert_eq!(actor.value, eo_assets::material_record::Value::Text("bun".into()));
    assert_eq!(actor.from.as_deref(), Some("city/sf"));
}

fn prefetch_snapshot() -> Value {
    json!({
        "player": {
            "feet": [16.25, 0.0, -4.5], "yaw": 0.75, "pitch": -0.1875,
            "first_person": false, "mode": "OnFoot", "activated": 0,
            "temporary_view": false, "swimming": false, "in_lift": false
        },
        "values": {"paused": true, "hour": 15.0}
    })
}

fn prefetch_world() -> eo_player::CollisionWorld {
    use std::sync::Arc;
    struct Flat;
    impl eo_player::GroundProvider for Flat {
        fn ground_y(&self, _x: f64, _z: f64) -> f64 {
            0.0
        }
    }
    eo_player::CollisionWorld::new(Arc::new(Flat), Arc::new(eo_player::BuildingSet::empty()), 1)
}

#[test]
fn prefetch_resume_holds_before_first_camera_and_unpauses_as_a_normal_edit() {
    use eo_player::Player;
    use glam::DVec3;
    let mut world = prefetch_world();
    let mut player = Player::new(DVec3::ZERO, -2.);
    player.spawn_vehicle(&mut world, -6., 0., 0.);
    let parked = player.state(&world).vehicles[0].translation;
    let mut eye = true;
    let mut scene = Scene::new("fresh".into());
    let mut pending = Some(decode_resume_pose(prefetch_snapshot().to_string().as_bytes()).unwrap());
    control::prefetch_pose(&mut pending, &mut scene, true, &mut player, &mut world, &mut eye).unwrap();
    assert!(scene.paused() && scene.values.is_empty(), "frozen even without an editor request");
    assert!(pending.is_none() && !eye);
    assert_eq!(player.ticks, 0);
    assert_eq!(player.mode, eo_player::Mode::OnFoot);
    assert_eq!(player.state(&world).vehicles[0].translation, parked);
    let mut expected = Player::new(DVec3::new(16.25, 0., -4.5), 0.75);
    expected.pitch = -0.1875;
    assert_eq!(player.position(&world), expected.position(&world));
    let view = player.camera(&world, 0., 16. / 9.);
    let direct = expected.camera(&world, 0., 16. / 9.);
    assert_eq!((view.eye, view.forward), (direct.eye, direct.forward));

    // Initial sync must still populate the real renderer/audio fields. The
    // supervisor restores other settings through its normal revision checks.
    let fields = Patch::from([("hour".into(), json!(9.)), ("music".into(), json!(0.25))]);
    scene.sync_fields(fields.clone());
    assert_eq!(scene.values["hour"], json!(9.));
    assert_eq!(scene.values["paused"], true);
    assert_eq!(scene.revision(), "fresh-0");
    assert!(scene.events.is_empty());
    let unpause = Patch::from([("paused".into(), json!(false))]);
    assert!(scene.apply("owner", "prior-0", &unpause).is_err());
    scene.apply("owner", "fresh-0", &unpause).unwrap();
    scene.sync_fields(fields);
    assert!(!scene.paused());
    assert_eq!(scene.revision(), "fresh-1");
    scene.revert("owner", "fresh-1", false, None).unwrap();
    assert!(scene.paused());
}

#[test]
fn prefetch_resume_cannot_latch_a_read_only_host_or_replay_a_consumed_pose() {
    let mut world = prefetch_world();
    for (editable, held) in [(false, true), (true, false)] {
        let mut snap = prefetch_snapshot();
        snap["values"]["paused"] = json!(held);
        snap["player"]["first_person"] = json!(true);
        let mut pending = Some(decode_resume_pose(snap.to_string().as_bytes()).unwrap());
        let mut player = eo_player::Player::new(glam::DVec3::ZERO, -2.);
        let mut scene = Scene::new("fresh".into());
        let mut eye = false;
        control::prefetch_pose(&mut pending, &mut scene, editable, &mut player, &mut world, &mut eye).unwrap();
        assert!(eye && !scene.paused());
        assert_eq!((player.yaw, player.pitch), (0.75, -0.1875));
        let chase = player.camera(&world, 0., 16. / 9.);
        let view = crate::play::on_foot_eye_view(&player, eye, chase);
        let height = f64::from(crate::bench::EYE_HEIGHT_M);
        assert!(!view.body_visible);
        assert!((view.eye - (player.position(&world) + glam::DVec3::Y * height)).length() < 1e-10);
        let (sy, cy) = 0.75_f64.sin_cos();
        let (sp, cp) = (-0.1875_f64).sin_cos();
        assert!((view.forward - glam::DVec3::new(sy * cp, -sp, cy * cp)).length() < 1e-12);
        player.yaw = -1.;
        control::prefetch_pose(&mut pending, &mut scene, editable, &mut player, &mut world, &mut eye).unwrap();
        scene.sync_fields(Patch::new());
        assert_eq!(player.yaw, -1.);
        assert_eq!(scene.values["paused"], false);
    }
}

#[test]
fn prefetch_resume_rejects_conflicting_starts_only_for_pending_opt_in() {
    let snap = decode_resume_pose(prefetch_snapshot().to_string().as_bytes()).unwrap();
    let flags = ["--play", "--play-prefetch-materials", "--spawn", "16.25,-4.5,0.75"].map(String::from);
    let (mut args, mut opts, _) = crate::play::parse_full(&flags).unwrap();
    validate_prefetch_start(&args, &opts, Some(&snap)).unwrap();
    for case in 0..7 {
        opts.physics_location = (case == 0).then(|| "unused-location".into());
        opts.gate_drive = case == 1;
        opts.boat_drive = case == 2;
        opts.ride_train = (case == 3).then_some(0);
        opts.dive = (case == 4).then(|| "kelp".into());
        args.bicycle = case == 5;
        args.game.tap_script = u32::from(case == 6);
        opts.prefetch_materials = true;
        validate_prefetch_start(&args, &opts, None).unwrap();
        assert!(validate_prefetch_start(&args, &opts, Some(&snap)).is_err(), "case {case}");
        opts.prefetch_materials = false;
        validate_prefetch_start(&args, &opts, Some(&snap)).unwrap();
    }
}

#[test]
fn prefetch_resume_cannot_retain_an_old_tick_swim_or_lift() {
    let mut world = prefetch_world();
    for case in 0..3 {
        let mut scene = Scene::new("fresh".into());
        let mut player = eo_player::Player::new(glam::DVec3::ZERO, -2.);
        match case {
            0 => player.ticks = 1,
            1 => player.swim.phase = 0.25,
            _ => player.active_lift_shaft = Some(0),
        }
        let mut pending = Some(decode_resume_pose(prefetch_snapshot().to_string().as_bytes()).unwrap());
        let mut eye = true;
        assert!(control::prefetch_pose(&mut pending, &mut scene, true, &mut player, &mut world, &mut eye).is_err());
        assert!(pending.is_some() && eye && !scene.paused());
        assert_eq!(player.yaw, -2.);
    }
}

#[test]
fn prefetch_resume_rejects_unresumable_snapshots_before_mutation() {
    let mut world = prefetch_world();
    let mut player = eo_player::Player::new(glam::DVec3::ZERO, -2.);
    let mut scene = Scene::new("fresh".into());
    let mut eye = false;
    for (field, bad) in [
        ("/player/mode", json!("Driving(0)")),
        ("/player/activated", json!(1)),
        ("/player/swimming", json!(true)),
        ("/player/in_lift", json!(true)),
        ("/player/temporary_view", json!(true)),
        ("/player/first_person", Value::Null),
        ("/player/pitch", json!(9.)),
        ("/values/paused", json!("true")),
    ] {
        let mut snap = prefetch_snapshot();
        *snap.pointer_mut(field).unwrap() = bad;
        let mut pending = Some(decode_resume_pose(snap.to_string().as_bytes()).unwrap());
        assert!(control::prefetch_pose(&mut pending, &mut scene, true, &mut player, &mut world, &mut eye).is_err());
        assert!(pending.is_some() && !scene.paused() && !eye);
        assert_eq!(player.yaw, -2.);
    }
}

#[test]
fn restart_snapshot_coordinates_preserve_exact_decimal_roundtrip() {
    use std::io::Write;
    let id = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("eo-resume-decimal-{}-{id}.json", std::process::id()));
    let mut file = std::fs::File::create_new(&path).unwrap();
    file.write_all(br#"{"player":{"feet":[1409.9633429761382,12.342866347256543,-1017.5701929016288],"yaw":0.75,"pitch":0.37},"values":{}}"#).unwrap();
    drop(file);
    let read = resume_pose(&path);
    std::fs::remove_file(path).unwrap();
    let pose = read.unwrap();
    let want = [0x4096_07da_7694_c561, 0x4028_af8c_2d88_bb4e, 0xc08f_cc8f_c14b_c742];
    assert_eq!(pose.feet.to_array().map(f64::to_bits), want);
    // The standing capsule path used by fly::teleport also preserves this pose.
    let capsule = eo_player::character::Character::new(pose.feet);
    assert_eq!(capsule.feet().to_array().map(f64::to_bits), want);
    assert_eq!(pose.yaw.to_bits(), 0x3fe8_0000_0000_0000);
    assert_eq!(pose.pitch.unwrap().to_bits(), 0x3fd7_ae14_7ae1_47ae);
}

#[test]
fn restart_snapshot_decimal_reader_handles_extremes_and_rejects_wrong_types() {
    let pose = decode_resume_pose(
        br#"{"player":{"feet":[-0,5e-324,1.7976931348623157e308],"yaw":-0.0,"pitch":-0,"first_person":true}}"#,
    ).unwrap();
    assert_eq!(pose.feet.to_array().map(f64::to_bits), [0x8000_0000_0000_0000, 1, 0x7fef_ffff_ffff_ffff]);
    assert_eq!(pose.yaw.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(pose.pitch.unwrap().to_bits(), (-0.0_f64).to_bits());
    assert!(pose.first_person);
    let pose = decode_resume_pose(br#"{"player":{"feet":[1e+3,-2E-2,3],"yaw":0,"pitch":999}}"#).unwrap();
    assert_eq!(pose.feet, glam::DVec3::new(1000., -0.02, 3.));
    assert_eq!(pose.pitch, Some(eo_player::camera::WALK_PITCH_MAX));
    for bad in [
        r#"{"player":{"feet":["1",2,3],"yaw":0}}"#,
        r#"{"player":{"feet":[1,2,3,4],"yaw":0}}"#,
        r#"{"player":{"feet":[1,2,1e309],"yaw":0}}"#,
        r#"{"player":{"feet":[1,2,3],"yaw":true}}"#,
        r#"{"player":{"feet":[1,2,3],"yaw":1e309}}"#,
        r#"{"player":{"feet":[1,2,3],"yaw":0,"pitch":null}}"#,
        r#"{"player":{"feet":[1,2,3],"yaw":0,"pitch":-1e309}}"#,
        r#"{"player":{"feet":[01,2,3],"yaw":0}}"#,
        r#"{"player":{"feet":[1,2,3],"yaw":NaN}}"#,
        r#"{"player":{"feet":[1,2,3],"yaw":0}} garbage"#,
        r#"{"player":{"feet":[1,2,3],"yaw":0},"ignored":1e309}"#,
    ] {
        assert!(decode_resume_pose(bad.as_bytes()).is_err(), "accepted {bad}");
    }
}

#[test]
fn restart_snapshot_survives_prefetch_state_and_camera_without_drift() {
    let bytes = br#"{
        "player":{"feet":[1409.9633429761382,12.342866347256543,-1017.5701929016288],
          "yaw":-2.8916321710600306,"pitch":0.0,"first_person":false,
          "mode":"OnFoot","activated":0,"temporary_view":false,"swimming":false,"in_lift":false},
        "values":{"paused":true}
    }"#;
    let foot = glam::DVec3::new(1409.9633429761382, 12.342866347256543, -1017.5701929016288);
    let yaw = -2.8916321710600306;
    let mut reference = eo_player::Player::new(foot, yaw);
    reference.pitch = 0.;
    let mut world = prefetch_world();
    let mut player = eo_player::Player::new(glam::DVec3::ZERO, 0.);
    let mut scene = Scene::new("restarting".into());
    let mut eye = true;
    let mut pending = Some(decode_resume_pose(bytes).unwrap());
    control::prefetch_pose(&mut pending, &mut scene, true, &mut player, &mut world, &mut eye).unwrap();
    assert!(pending.is_none() && scene.paused() && !eye);
    let loaded = player.state(&world);
    assert_eq!(loaded.character.position, reference.state(&world).character.position);
    assert_eq!((loaded.yaw, loaded.pitch), (yaw, 0.));
    assert_eq!(player.position(&world).to_array().map(f64::to_bits), foot.to_array().map(f64::to_bits));
    let camera = player.camera(&world, 0., 16. / 9.);
    let direct = reference.camera(&world, 0., 16. / 9.);
    assert_eq!((camera.eye, camera.forward), (direct.eye, direct.forward));
}

#[test]
fn prefetch_resume_uses_exact_unclamped_pitch_for_startup_guard() {
    let complete = |pitch: &str| format!(r#"{{"player":{{"feet":[1,2,3],"yaw":0,"pitch":{pitch},"first_person":false,"mode":"OnFoot","activated":0,"temporary_view":false,"in_lift":false,"swimming":false}},"values":{{"paused":true}}}}"#);
    let pose = decode_resume_pose(complete("0.95").as_bytes()).unwrap();
    assert!(pose.prefetch_pause().unwrap());
    let pose = decode_resume_pose(complete("0.9500000000000001").as_bytes()).unwrap();
    assert_eq!(pose.pitch, Some(eo_player::camera::WALK_PITCH_MAX));
    assert!(pose.prefetch_pause().is_err());
}

#[test]
fn thirty_connections_share_one_socket_and_receive_their_own_reply() {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixStream;
    use std::time::Duration;
    let dir = std::path::Path::new("/tmp").join(format!(
        "eo-ipc-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let (server, inbox) = bridge::Server::bind(&dir).unwrap();
    assert!(bridge::Server::bind(&dir).is_err());
    let socket = dir.join("game.sock");
    std::thread::scope(|s| {
        for i in 0..30 {
            let path = &socket;
            s.spawn(move || {
                let actor = format!("{i:032x}");
                let mut stream = UnixStream::connect(path).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                writeln!(stream, "{}", json!({"op":"status","actor":actor})).unwrap();
                let mut line = String::new();
                BufReader::new(stream).read_line(&mut line).unwrap();
                let reply: Value = serde_json::from_str(&line).unwrap();
                assert_eq!(reply["result"]["actor"], actor);
            });
        }
        let mut requests = (0..30)
            .map(|_| inbox.recv_timeout(Duration::from_secs(3)).unwrap())
            .collect::<Vec<_>>();
        for req in requests.drain(..).rev() {
            let Command::Status { actor, .. } = req.command else {
                panic!("unexpected command")
            };
            assert!(
                req.reply
                    .send(Ok(Reply {
                        data: json!({"actor":actor}),
                        image: None
                    }))
                    .is_ok()
            );
        }
    });
    drop(server);
    assert!(!socket.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn flag_controller_resolves_all_prefix_and_actual_parameter_forms() {
    let flags: Vec<&str> = crate::flags::names().collect();
    let mut scene = Scene::new("test".into());
    for name in &flags {
        scene.values.insert((*name).into(), json!(false));
    }
    let toggle = Patch::from([(
        "flags".into(),
        json!({"action": "toggle", "prefix": "cloud"}),
    )]);
    let resolved = scene.resolve_patch(&toggle).unwrap();
    let cloud = crate::flags::matching("cloud").len();
    assert!(cloud >= 2);
    assert_eq!(resolved.get("clouds"), Some(&json!(true)));
    assert_eq!(resolved.get("cloud_shadows"), Some(&json!(true)));
    assert_eq!(resolved.len(), cloud);
    let applied = scene.apply("actor", "test-0", &toggle).unwrap();
    assert_eq!(applied.len(), cloud);
    assert_eq!(scene.values["clouds"], json!(true));
    assert_eq!(scene.values["fog"], json!(false));

    let all = Patch::from([("flags".into(), json!("on"))]);
    let resolved = scene.resolve_patch(&all).unwrap();
    assert_eq!(resolved.len(), flags.len());
    assert!(resolved.values().all(|v| v == &json!(true)));

    let params = Patch::from([
        ("--no-fog".into(), json!(true)),
        ("--clouds".into(), json!(true)),
        ("--no-cloud-shadows".into(), json!(false)),
    ]);
    let resolved = scene.resolve_patch(&params).unwrap();
    assert_eq!(resolved.get("fog"), Some(&json!(false)));
    assert_eq!(resolved.get("clouds"), Some(&json!(true)));
    assert_eq!(resolved.get("cloud_shadows"), Some(&json!(true)));

    let off = Patch::from([("flags".into(), json!("off"))]);
    let applied_off = scene.apply("actor", &scene.revision(), &off).unwrap();
    assert_eq!(applied_off.len(), flags.len());
    assert!(flags.iter().all(|f| scene.values[*f] == json!(false)));
    let patch = scene.revert("actor", &scene.revision(), false, None).unwrap();
    assert_eq!(patch.len(), flags.len());
    assert_eq!(scene.values["clouds"], json!(true));
    assert_eq!(scene.values["fog"], json!(false));
}

#[test]
fn game_frame_preview_preserves_colour_across_padded_rows() {
    use eo_render::{GpuContext, GpuOptions};
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)
        .expect("a GPU adapter is required");
    let device = &ctx.device;
    let size = wgpu::Extent3d {
        width: 65,
        height: 3,
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let rows = [[32, 67, 123, 255], [33, 68, 124, 255], [34, 69, 125, 255]];
    let bytes: Vec<u8> = rows.iter().flat_map(|row| row.repeat(65)).collect();
    ctx.queue.write_texture(
        tex.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(260),
            rows_per_image: None,
        },
        size,
    );
    let mut enc = device.create_command_encoder(&Default::default());
    assert!(frame::Readback::shared(device, &mut enc, &tex, true, true, Some("1920")).is_err());
    let capture = frame::Readback::record(device, &mut enc, &tex).unwrap();
    ctx.queue.submit([enc.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let png = capture.png().unwrap();
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png))
        .read_info()
        .unwrap();
    let mut rgb = vec![0; decoder.output_buffer_size().unwrap()];
    let info = decoder.next_frame(&mut rgb).unwrap();
    assert_eq!((info.width, info.height), (65, 3));
    for (data, [b, g, r, _]) in rgb.chunks_exact(65 * 3).zip(rows) {
        assert_eq!(data, [r, g, b].repeat(65));
    }
    // The video worker consumes the padded BGRA bytes and returns each
    // unmapped buffer for reuse, including when a live slot had to repeat.
    let mut recycled = None;
    for count in [2, 1] {
        let mut enc = device.create_command_encoder(&Default::default());
        let capture = frame::Readback::copy(device, &mut enc, &tex, recycled).unwrap();
        ctx.queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mut raw = vec![];
        recycled = Some(capture.stream(&mut raw, count).unwrap());
        assert_eq!(raw.len(), 512 * 3 * count as usize);
        for (row, expected) in raw.chunks_exact(512).zip(rows.iter().cycle()) {
            assert_eq!(&row[..260], expected.repeat(65));
        }
    }

    // The bottom right texel is skipped in the ordinary 2:1 preview.
    let surface = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("live game surface"),
        size: wgpu::Extent3d {
            width: 1920,
            height: 1080,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut corner = surface.as_image_copy();
    corner.origin = wgpu::Origin3d { x: 1919, y: 1079, z: 0 };
    ctx.queue.write_texture(
        corner,
        &[3, 17, 41, 255],
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: None, rows_per_image: None },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    for (hidden, edge) in [(true, None), (false, Some("1920")), (true, Some("4096"))] {
        let mut enc = device.create_command_encoder(&Default::default());
        assert!(frame::Readback::shared(device, &mut enc, &surface, true, hidden, edge).is_err());
    }
    // Alternate requests to one enabled host. The private preview path
    // always uses record(), even for a texture of the same size.
    for request in [Some(false), Some(true), None, Some(true), Some(false)] {
        let mut enc = device.create_command_encoder(&Default::default());
        let readback = match request {
            Some(native) => frame::Readback::shared(device, &mut enc, &surface, native, true, Some("1920")),
            None => frame::Readback::record(device, &mut enc, &surface),
        }.unwrap();
        let native = request == Some(true);
        ctx.queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let png = readback.png().unwrap();
        let mut decoder = png::Decoder::new(std::io::Cursor::new(png)).read_info().unwrap();
        let mut rgb = vec![0; decoder.output_buffer_size().unwrap()];
        let info = decoder.next_frame(&mut rgb).unwrap();
        let size = if native { (1920, 1080) } else { (960, 540) };
        assert_eq!((info.width, info.height), size);
        let expected = if native { [41, 17, 3] } else { [0; 3] };
        assert_eq!(&rgb[rgb.len() - 3..], &expected);
    }
}


#[test]
fn game_hdr_frame_preview_and_stream_tone_map_padded_rows() {
    use eo_render::{GpuContext, GpuOptions};
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)
        .expect("a GPU adapter is required");
    let device = &ctx.device;
    let size = wgpu::Extent3d { width: 65, height: 3, depth_or_array_layers: 1 };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test HDR live readback"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: crate::display::HDR_FORMAT,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let rows = [
        [0x3800_u16, 0x3c00, 0x4000, 0x3c00],
        [0x4000_u16, 0x3800, 0x3400, 0x3c00],
        [0x4400_u16, 0x4000, 0x3c00, 0x3c00],
    ].map(|row| row.map(u16::to_le_bytes).concat());
    let expected = rows.each_ref().map(|pixel| crate::display::preview(pixel));
    let bytes: Vec<u8> = rows.iter().flat_map(|row| row.repeat(65)).collect();
    ctx.queue.write_texture(
        tex.as_image_copy(), &bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(520), rows_per_image: None },
        size,
    );
    let mut enc = device.create_command_encoder(&Default::default());
    let capture = frame::Readback::record(device, &mut enc, &tex).unwrap();
    ctx.queue.submit([enc.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let png = capture.png().unwrap();
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png)).read_info().unwrap();
    let mut rgb = vec![0; decoder.output_buffer_size().unwrap()];
    let info = decoder.next_frame(&mut rgb).unwrap();
    assert_eq!((info.width, info.height), (65, 3));
    for (row, pixel) in rgb.chunks_exact(65 * 3).zip(expected) {
        assert_eq!(row, pixel[..3].repeat(65));
    }
    let mut recycled = None;
    for count in [2, 1] {
        let mut enc = device.create_command_encoder(&Default::default());
        let capture = frame::Readback::copy(device, &mut enc, &tex, recycled).unwrap();
        ctx.queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mut raw = vec![];
        recycled = Some(capture.stream(&mut raw, count).unwrap());
        assert_eq!(raw.len(), 512 * 3 * count as usize);
        for (row, pixel) in raw.chunks_exact(512).zip(expected.iter().cycle()) {
            assert_eq!(&row[..260], &pixel.repeat(65));
        }
    }
}

#[test]
fn animation_scrubs_and_resumes_using_the_simulation_clock() {
    let mut s = scene();
    s.catalog.models.insert("person/example".into(), 7);
    s.catalog.duration = [2.; 4];
    let key = "object.loop";
    let mut obj = json!({"asset":"person/example","position":[0,0,0],"clip":"talk","phase":0.25});
    s.apply("a", &s.revision(), &set(key, obj.clone())).unwrap();
    let still = s.objects[key].instance(&s.catalog, 3.);
    assert_eq!(still.clip, eo_agents::CLIP_TALK);
    assert_eq!(still.clip_phase, 0.25);
    obj["phase"] = Value::Null;
    s.apply("a", &s.revision(), &set(key, obj)).unwrap();
    assert_eq!(s.objects[key].instance(&s.catalog, 3.).clip_phase, 0.5);
}

#[test]
fn placed_live_pose_is_opt_in_scoped_and_reversible() {
    let mut s = scene();
    s.catalog.models.insert("person/example".into(), 7);
    s.catalog.models.insert("vehicle/test".into(), 8);
    s.catalog.live_models.insert(7, true);
    let info = s.catalog.page("person/", 0);
    assert_eq!(info["details"]["person/example"]["live_pose"], true);
    assert_eq!(info["details"]["person/example"]["strand_groom"], true);
    let actor = json!({"asset":"person/example","position":[1,2,3],"clip":"walk","phase":0.25});
    for k in ["object.a", "object.b"] {
        s.apply("owner", &s.revision(), &set(k, actor.clone())).unwrap();
        assert!(!s.objects[k].live_pose);
    }
    let mut edit = actor.clone();
    edit["live_pose"] = json!(true);
    s.apply("owner", &s.revision(), &set("object.a", edit.clone())).unwrap();
    assert!(s.objects["object.a"].live_pose && !s.objects["object.b"].live_pose);
    assert_eq!(s.objects["object.a"].instance(&s.catalog, 4.), s.objects["object.b"].instance(&s.catalog, 4.));
    s.revert("owner", &s.revision(), false, None).unwrap();
    assert!(!s.objects["object.a"].live_pose);
    assert!(s.apply("owner", &s.revision(), &set("object.car", json!({"asset":"vehicle/test","live_pose":true}))).is_err());
    s.catalog.live_models.clear();
    assert_eq!(s.catalog.page("person/", 0)["details"]["person/example"]["live_pose"],false);
    s.apply("owner", &s.revision(), &set("object.a", edit)).unwrap();
    assert_eq!(s.objects["object.a"].instance(&s.catalog, 4.).clip_phase, 0.25);
}

#[test]
fn editor_pause_and_audio_use_validated_state_and_undo() {
    let mut s = scene();
    s.values.insert("paused".into(), json!(false));
    s.values.insert("master".into(), json!(0.9));
    let changes = Patch::from([
        ("paused".to_owned(), json!(true)),
        ("master".to_owned(), json!(0.5)),
    ]);
    s.apply("a", &s.revision(), &changes).unwrap();
    assert_eq!(s.values["paused"], true);
    assert_eq!(s.values["master"], 0.5);
    assert!(
        s.apply("b", &s.revision(), &set("music", json!(-1.0)))
            .is_err()
    );
    s.revert("a", &s.revision(), false, None).unwrap();
    assert_eq!(s.values["paused"], false);
    assert_eq!(s.values["master"], 0.9);
}

#[test]
fn point_lights_validate_and_revert_independently() {
    let mut s = scene();
    s.light_limit = 2;
    let rev = s.revision();
    let lamp = json!({"position":[0.,2.,0.],"candela":800.,"kelvin":3200.,"range":12.});
    s.apply("a", &rev, &set("light.left", lamp.clone()))
        .unwrap();
    s.apply("b", &rev, &set("light.right", lamp.clone()))
        .unwrap();
    assert!(
        s.apply("c", &rev, &set("light.middle", lamp.clone()))
            .is_err()
    );
    assert!(s.lights_dirty);
    let light = s.lights["light.left"].lamp();
    assert_eq!(light.kind, eo_sky::lights::LampKind::Point);
    assert_eq!(light.candela, 800.);
    assert!(light.color[0] > light.color[2]);
    s.revert("a", &s.revision(), false, None).unwrap();
    assert_eq!(s.lights.len(), 1);
    assert!(s.lights.contains_key("light.right"));
    let mut invalid = lamp;
    invalid["kelvin"] = json!(-1);
    assert!(
        s.apply("c", &s.revision(), &set("light.middle", invalid))
            .is_err()
    );
}

#[test]
fn editor_switch_is_accepted_in_play() {
    super::super::parse_args(&["--play".to_owned(), "--no-live-editor".to_owned()]).unwrap();
    super::super::parse_args(&["--play".to_owned(), "--no-hot-reload".to_owned()]).unwrap();
}

#[test]
fn vehicle_transfer_removes_visual_and_cannot_be_duplicated_by_undo() {
    let mut s = scene();
    let key = "object.example";
    s.apply(
        "a",
        &s.revision(),
        &set(key, json!({"asset":"vehicle/test","position":[0,0,1]})),
    )
    .unwrap();
    s.transfer("a", &set(key, Value::Null));
    assert!(s.objects.is_empty());
    assert!(s.revert("a", &s.revision(), false, None).is_err());
    assert!(eo_player::vehicle::profiled::player_spec("sedan").is_ok());
    assert!(eo_player::vehicle::profiled::player_spec("test").is_err());
    // the live editor takes any body whose profile says it can be entered
    for body in ["wagon", "sedanSport", "patrolSedan", "cityBus"] {
        assert!(eo_player::vehicle::profiled::player_spec(body).is_ok(), "{body}");
    }
}

fn scene() -> Scene {
    let mut s = Scene::new("fixture".into());
    s.values.insert("hour".into(), json!(10));
    s.values.insert("fog".into(), json!(false));
    s.catalog.models.insert("vehicle/test".into(), 9);
    s
}

fn set(name: &str, v: Value) -> Patch {
    Patch::from([(name.to_owned(), v)])
}

#[test]
fn simultaneous_sessions_may_place_independent_assets() {
    let mut s = scene();
    let rev = s.revision();
    let obj = json!({"asset":"vehicle/test","position":[1,3,5],"color":"664422"});
    for n in 0..30 {
        s.apply(
            &format!("agent-{n}"),
            &rev,
            &set(&format!("object.unit{n}"), obj.clone()),
        )
        .unwrap();
    }
    assert_eq!(s.objects.len(), 30);
    let instance = s.objects["object.unit4"].instance(&s.catalog, 0.);
    assert_eq!(instance.model, 9);
    assert_eq!(instance.pos, [1., 3., 5.]);
    assert_eq!(instance.color, 0xff224466);
    let conflict = s
        .apply("other", &rev, &set("object.unit4", Value::Null))
        .unwrap_err();
    assert!(conflict.to_string().contains("conflict"));
    s.revert("agent-4", &s.revision(), false, None).unwrap();
    assert!(!s.objects.contains_key("object.unit4"));
    assert_eq!(s.objects.len(), 29);
    s.revert("agent-4", &s.revision(), true, None).unwrap();
    assert_eq!(s.objects.len(), 30);
}

#[test]
fn editor_replay_keeps_original_frame_and_reports_overwritten_fields() {
    let mut s = scene();
    let mut receipts = Receipts::new();
    let mut first = set("hour", json!(11));
    first.insert("fog".into(), json!(true));
    s.apply("first", &s.revision(), &first).unwrap();
    s.apply("second", &s.revision(), &set("hour", json!(12))).unwrap();
    s.apply("third", &s.revision(), &set("hour", json!(13))).unwrap();
    s.presented(31);
    for (id, who, status) in [(1, "first", "partial"), (2, "second", "superseded"), (3, "third", "presented")] {
        let mut reply = json!({"change":id});
        receipts.push_back((who.into(), "edit".into(), "fingerprint".into(), reply.clone()));
        let mut retry = json!({"change":id, "replayed":true});
        present_edit(&s, &mut receipts, who, "edit", &mut reply, 31);
        assert_eq!(reply["presented_frame"], s.events[id - 1]["presented_frame"]);
        assert_eq!(reply["presentation"], status);
        if id < 3 { assert_eq!(reply["superseded"], json!(["hour"])); }
        present_edit(&s, &mut receipts, who, "edit", &mut retry, 31);
        reply["replayed"] = json!(true);
        assert_eq!(retry, reply);
        present_edit(&s, &mut receipts, who, "edit", &mut retry, 80);
        assert_eq!(retry, reply);
    }
}

#[test]
fn engine_dock_history_distinguishes_replaced_and_presented_edits() {
    let mut s = scene();
    s.apply("first", &s.revision(), &set("hour", json!(11))).unwrap();
    s.apply("second", &s.revision(), &set("hour", json!(12))).unwrap();
    assert!(s.events[0].get("presented_frame").is_none());
    s.presented(31);
    s.presented(33);
    assert!(s.events[0]["presented_frame"].is_null());
    assert_eq!(s.events[0]["superseded"], json!(["hour"]));
    assert_eq!(s.events[1]["actor"], "second");
    assert_eq!(s.events[1]["presented_frame"], 31);
    assert!(s.events[1]["changes"][0].as_str().unwrap().contains("11 → 12"));
    assert!(s.apply("third", "bad", &set("hour", json!(13))).is_err());
    assert_eq!(s.events.len(), 2);
    for i in 0..144 {
        s.sync_fields(set("hour", json!(i % 24)));
        s.presented(35 + i);
    }
    assert_eq!(s.recent.len(), 2);
    assert_eq!(s.recent[0]["actor"], "second");
}

#[test]
fn engine_dock_history_keeps_large_edits_vectors_and_non_scene_actions_distinct() {
    let mut s = scene();
    let mut patch = Patch::new();
    for id in 0..6 {
        patch.insert(format!("object.o{id}"), json!({"asset":"vehicle/test","position":[id,0,1]}));
    }
    s.apply("one", &s.revision(), &patch).unwrap();
    s.apply("two", &s.revision(), &set("object.o0", json!({"asset":"vehicle/test","position":[2,0,3]}))).unwrap();
    s.presented(4);
    assert_eq!(s.recent[1]["superseded"], json!(["object.o0"]));
    for key in patch.keys() {
        assert!(s.recent[1]["change_keys"].as_array().unwrap().contains(&json!(key)));
    }
    let text = s.recent[0]["changes"].to_string();
    assert!(text.contains("position") && text.contains('2') && text.contains('3') && !text.contains("record"));
    let revision = s.revision();
    s.operation("one", "Queued", "repair".into());
    s.presented(5);
    assert_eq!(s.revision(), revision);
    assert_eq!(s.recent[0]["operation"], "Queued");
    assert!(s.recent[0].get("presented_frame").is_none());
}

#[test]
fn same_value_from_a_second_writer_is_not_ours_to_undo_or_redo() {
    let mut s = scene();
    for (who, fov) in [("a", 50), ("a", 60), ("b", 70), ("b", 60)] {
        s.apply(who, &s.revision(), &set("fov", json!(fov))).unwrap();
    }
    let revision = s.revision();
    assert!(s.revert("a", &revision, false, None).is_err());
    assert_eq!(s.revision(), revision);
    assert_eq!(s.values["fov"], 60);
    for who in ["b", "b", "a"] {
        s.revert(who, &s.revision(), false, None).unwrap();
    }
    assert_eq!(s.values["fov"], 50);
    s.revert("a", &s.revision(), true, None).unwrap();
    assert_eq!(s.values["fov"], 60);
    s.revert("a", &s.revision(), false, None).unwrap();
    s.apply("b", &s.revision(), &set("fov", json!(50))).unwrap();
    assert!(s.revert("a", &s.revision(), true, None).is_err());
    assert_eq!(s.values["fov"], 50);
}

#[test]
fn stale_edit_and_undo_never_overwrite_a_newer_value() {
    let mut s = scene();
    let rev = s.revision();
    s.apply("first", &rev, &set("hour", json!(15))).unwrap();
    let mut both = set("fog", json!(true));
    both.insert("hour".into(), json!(17));
    assert!(s.apply("second", &rev, &both).is_err());
    assert_eq!(s.values["fog"], false);
    assert!(s.revert("second", &s.revision(), false, Some(1)).is_err());
    s.apply("second", &s.revision(), &both).unwrap();
    assert!(s.revert("first", &s.revision(), false, None).is_err());
    assert_eq!(s.values["hour"], 17);
    assert!(s.apply("first", "oldgame-2", &both).is_err());
}

#[test]
fn reject_invalid_transforms_unknown_fields_and_expired_revisions() {
    let mut s = scene();
    let rev = s.revision();
    for value in [
        json!({"asset":"unknown","position":[0,0,0]}),
        json!({"asset":"vehicle/test","position":[0,0,0],"scale":-1}),
        json!({"asset":"vehicle/test","position":[0,1,2],"color":"00000!"}),
        json!({"asset":"vehicle/test","position":[0,0,0],"other":true}),
    ] {
        assert!(s.apply("a", &rev, &set("object.a", value)).is_err());
    }
    for (name, value) in [
        ("hour", json!(24)),
        ("fog", json!("true")),
        ("panel", json!("unknown")),
        ("foo", json!(22)),
    ] {
        assert!(s.apply("a", &rev, &set(name, value)).is_err());
    }
    assert_eq!(s.revision(), rev);
    for i in 0..130 {
        s.apply("a", &s.revision(), &set("fog", json!(i % 2 == 0)))
            .unwrap();
    }
    assert!(s.apply("b", &rev, &set("hour", json!(12))).is_err());
    assert_eq!(s.events.len(), 128);
}

#[test]
fn keyboard_editor_leaves_play_and_photo_controls_available() {
    use winit::keyboard::KeyCode::*;
    let mut d = panel::Drawer::default();
    assert!(d.key(false, F2, false));
    assert!(!d.key(false, ArrowLeft, false));
    assert!(d.key(true, ArrowLeft, false));
    for key in [KeyW, KeyA, KeyS, KeyD, KeyF, KeyP, Space] {
        assert!(!d.key(true, key, false));
    }
    assert!(d.key(true, Escape, false));
    assert_eq!(d.keys, [F2, ArrowLeft, Escape]);
}

#[test]
fn npc_realism_live_flag_toggles_and_reverts_cleanly_for_f2_panel_and_apply() {
    eo_render::agents::with_npc_realism(false, || {
        assert!(!eo_render::agents::npc_realism());
        assert!(crate::flags::is_live("npc_realism"));
        assert!(crate::flags::prefixes().contains(&"npc"));
        let npc_matches = crate::flags::matching("npc");
        assert_eq!(npc_matches.len(), 1);
        assert_eq!(crate::flags::live_name(npc_matches[0]), Some("npc_realism"));

        let mut s = Scene::new("live-npc".into());
        for name in crate::flags::names() {
            s.values.insert(name.into(), json!(false));
        }

        // Toggle via direct field name (as F2 Flags panel row does).
        let applied = s.apply("player", &s.revision(), &set("npc_realism", json!(true))).unwrap();
        assert_eq!(applied.get("npc_realism"), Some(&json!(true)));
        assert!(editor::apply_runtime_flags(&applied));
        assert!(eo_render::agents::npc_realism());

        // Toggle off via CLI parameter form (as earth_apply `--no-npc-realism` does).
        let applied_off = s
            .apply("player", &s.revision(), &set("--no-npc-realism", json!(true)))
            .unwrap();
        assert_eq!(applied_off.get("npc_realism"), Some(&json!(false)));
        assert!(editor::apply_runtime_flags(&applied_off));
        assert!(!eo_render::agents::npc_realism());

        // Toggle back on via prefix controller (`flags: {action: "toggle", prefix: "npc"}`).
        let toggled = s
            .apply(
                "player",
                &s.revision(),
                &set("flags", json!({"action": "toggle", "prefix": "npc"})),
            )
            .unwrap();
        assert_eq!(toggled.len(), 1);
        assert_eq!(toggled.get("npc_realism"), Some(&json!(true)));
        assert!(editor::apply_runtime_flags(&toggled));
        assert!(eo_render::agents::npc_realism());

        // Undo reverts `npc_realism` cleanly back to false.
        let reverted = s.revert("player", &s.revision(), false, None).unwrap();
        assert_eq!(reverted.get("npc_realism"), Some(&json!(false)));
        assert!(editor::apply_runtime_flags(&reverted));
        assert!(!eo_render::agents::npc_realism());
    });
    assert!(!eo_render::agents::npc_realism());
}

/// A material edit is a scene edit like the others: merged by field, undone to the state
/// before, refused by the record's own checks and by another session's newer edit. The
/// scene holds the values; the store takes them from `send`.
#[test]
fn material_fields_edit_undo_and_refuse_like_other_fields() {
    // (the switch is the process's: a test that reads every switch leaves it on)
    eo_render::car_records::set_live_look(false);
    let key = "material.car/finish/windscreen";
    let mut s = scene();
    let rev = s.revision();
    s.apply("a", &rev, &set(key, json!({"roughness": 0.05}))).unwrap();
    let second = s.apply("a", &s.revision(), &set(key, json!({"absorption": 0.4}))).unwrap();
    assert_eq!(second[key], json!({"roughness": 0.05, "absorption": 0.4}), "merged by field");
    assert!(s.apply("b", &rev, &set(key, json!({"roughness": 0.5}))).is_err(), "changed since that revision");
    s.revert("a", &s.revision(), false, None).unwrap();
    assert_eq!(s.values[key], json!({"roughness": 0.05}));
    s.revert("a", &s.revision(), true, None).unwrap();
    assert_eq!(s.values[key], json!({"roughness": 0.05, "absorption": 0.4}));
    s.apply("a", &s.revision(), &set(key, json!({"roughness": null, "absorption": null}))).unwrap();
    assert!(!s.values.contains_key(key), "back to the table's values");
    s.revert("a", &s.revision(), false, None).unwrap();
    assert_eq!(s.values[key]["absorption"], 0.4);

    for (key, value, says) in [
        ("material.car/finish/none", json!({"roughness": 0.1}), "no material record"),
        ("material.car/finish/windscreen", json!({"gloss": 0.1}), "no field gloss"),
        ("material.car/finish/windscreen", json!({"roughness": 1.5}), "roughness"),
        ("material.car/finish/windscreen", json!(3), "object of fields"),
        ("material.car/finish/metallic-ruby", json!({"color": "#102030"}), "object.<id>.color"),
        ("material.car/paint/flake-layer", json!({"flake_share": 0.2}), "--car-live-look"),
        ("material.car-glass/body/type", json!({"mpv_top": 1.51}), "launch only"),
        ("material.glass/home", json!({"tv_a": 0.8}), "nothing this run draws live uses it"),
        ("material.glass/home", json!({"tv_a": 0.95}), "add up to more than 1"),
    ] {
        let e = format!("{:#}", s.apply("a", &s.revision(), &set(key, value)).unwrap_err());
        assert!(e.contains(says), "{key}: {e}");
    }

    // Every record is listed once, with what an edit needs to know.
    let (mut at, mut n) = (0, 0);
    loop {
        let p = materials::page("material.", at).unwrap();
        n += p["materials"].as_array().unwrap().len();
        let Some(next) = p["next"].as_u64() else {
            assert_eq!(p["total"], n);
            break;
        };
        at = next as usize;
    }
    let p = materials::page("material.car/finish/windscreen", 0).unwrap();
    assert_eq!(p["materials"][0]["values"]["roughness"]["live"], "live");
    let p = materials::page("material.car/paint/flake-layer", 0).unwrap();
    assert_eq!(p["materials"][0]["values"]["flake_share"]["bounds"], json!([0.0, 1.0]));
    s.apply("a", &s.revision(), &set("material.metal/chrome", json!({"roughness": 0.2}))).unwrap();
    let p = &materials::page("material.metal/chrome", 0).unwrap()["materials"][0];
    assert_eq!((&p["used_by"], &p["values"]["roughness"]["live"]), (&json!(["car/finish/chrome"]), &json!("live")));
    let p = &materials::page("material.car/finish/chrome", 0).unwrap()["materials"][0];
    assert_eq!((&p["uses"], &p["values"]["roughness"]["shared"]), (&json!("metal/chrome"), &json!(true)));
    let text = materials::features().to_string();
    assert!(text.contains("car-calipers.json"), "{text}");
    assert!(text.len() < 8192);
}

/// A save names its checkout: another folder and the engine's own checkout are refused.
#[test]
fn material_save_refuses_the_managed_checkout() {
    let host = eo_data::DataPaths::discover().unwrap().repo_root;
    let to = |p: &std::path::Path| set("material.save", json!({"worktree": p}));
    let elsewhere = std::env::temp_dir();
    let e = materials::save(&host, &elsewhere, &to(&host), true).unwrap();
    assert_eq!(e["valid"], true);
    let e = format!("{:#}", materials::save(&host, &host, &to(&host), true).unwrap_err());
    assert!(e.contains("managed checkout"), "{e}");
    assert!(materials::save(&host, &elsewhere, &to(&elsewhere), true).is_err(), "not a checkout of this game");
    let mut two = to(&host);
    two.insert("hour".into(), json!(3));
    assert!(materials::save(&host, &elsewhere, &two, true).is_err());
}

/// A car's driving settings are edited like a material's: merged value by value, undone, and
/// refused by the settings' own checks. The cars take them from `send`.
#[test]
fn vehicle_fields_edit_undo_and_refuse_like_other_fields() {
    let key = "vehicle.sedan";
    let mut s = scene();
    s.apply("a", &s.revision(), &set(key, json!({"power_hp": 300}))).unwrap();
    let second = s.apply("a", &s.revision(), &set(key, json!({"gears": [3.6, 2.0, 1.2]}))).unwrap();
    assert_eq!(second[key], json!({"power_hp": 300, "gears": [3.6, 2.0, 1.2]}));
    s.revert("a", &s.revision(), false, None).unwrap();
    assert_eq!(s.values[key], json!({"power_hp": 300}));
    s.apply("a", &s.revision(), &set(key, Value::Null)).unwrap();
    assert!(!s.values.contains_key(key), "back to the table's values");
    for (key, value, says) in [
        ("vehicle.hovercraft", json!({"power_hp": 300}), "no material record"),
        ("vehicle.sedan", json!({"wings": 2}), "no field wings"),
        ("vehicle.sedan", json!({"curb_lb": 1}), "curb_lb"),
        ("vehicle.sedan", json!({"gears": [1.0, 2.0]}), "gears fall"),
        ("vehicle.sedan", json!(3), "object of fields"),
    ] {
        let e = format!("{:#}", s.apply("a", &s.revision(), &set(key, value)).unwrap_err());
        assert!(e.contains(says), "{key}: {e}");
    }
    let (mut at, mut names) = (0, vec![]);
    loop {
        let p = vehicles::page("vehicle.", at).unwrap();
        assert!(p.to_string().len() < 60_000);
        names.extend(p["vehicles"].as_array().unwrap().iter().map(|v| v["field"].as_str().unwrap().to_owned()));
        let Some(next) = p["next"].as_u64() else { break };
        at = next as usize;
    }
    let features = vehicles::features();
    assert_eq!(features["names"], json!(names));
    assert!(names.len() == 19 && names.contains(&"vehicle.city_bus".to_owned()));
    let taxi = &vehicles::page("vehicle.taxi", 0).unwrap()["vehicles"][0];
    assert_eq!((&taxi["uses"], &taxi["values"]["gears"]["count"]), (&json!("vehicle.sedan"), &json!([1, 12])));

    let host = eo_data::DataPaths::discover().unwrap().repo_root;
    let to = set("vehicle.save", json!({"worktree": host}));
    assert_eq!(vehicles::save(&host, &std::env::temp_dir(), &to, true).unwrap()["valid"], true);
    assert!(vehicles::save(&host, &host, &to, true).is_err(), "the engine's own checkout");
}

#[test]
fn breakaway_fields_edit_undo_and_refuse_like_other_fields() {
    let mut s = scene();
    s.apply("a", &s.revision(), &set("breakaway.wasteBin", json!({"force_n": 20000}))).unwrap();
    let both = s.apply("a", &s.revision(), &set("breakaway.wasteBin", json!({"mass_kg": 90}))).unwrap();
    assert_eq!(both["breakaway.wasteBin"], json!({"force_n": 20000, "mass_kg": 90}));
    s.apply("a", &s.revision(), &set("breakaway.all", json!({"least_speed_mps": 3}))).unwrap();
    for (key, value, says) in [
        ("breakaway.airship", json!({"force_n": 300}), "no material record"),
        ("breakaway.wasteBin", json!({"wings": 2}), "no field wings"),
        ("breakaway.wasteBin", json!({"mass_kg": -1}), "mass_kg"),
        ("breakaway.bollard", json!({"force_n": 300}), "no field force_n"),
    ] {
        let e = format!("{:#}", s.apply("a", &s.revision(), &set(key, value)).unwrap_err());
        assert!(e.contains(says), "{key}: {e}");
    }
    let bin = &breakaway::page("breakaway.wasteBin", 0).unwrap()["props"][0];
    assert_eq!((&bin["field"], &bin["values"]["mass_kg"]["unit"]), (&json!("breakaway.wasteBin"), &json!("kg")));
    let features = breakaway::features();
    let names = features["names"].as_array().unwrap();
    assert!(names.contains(&json!("breakaway.all")) && names.contains(&json!("breakaway.hydrant")));
    assert!(features["holds"].as_array().unwrap().contains(&json!("breakaway.bollard")));
}

#[test]
fn a_placed_car_takes_a_finish_and_its_undo() {
    let mut s = scene();
    let key = "object.car";
    let car = |finish: Value| json!({"asset":"vehicle/test","position":[0,0,1],"color":"664422","finish":finish});
    s.apply("a", &s.revision(), &set(key, car(Value::Null))).unwrap();
    let plain = s.objects[key].instance(&s.catalog, 0.);
    assert_eq!((plain.color, plain.clip >> 24), (0xff224466, 0), "as before with no finish");
    s.apply("a", &s.revision(), &set(key, car(json!("satin")))).unwrap();
    let satin = s.objects[key].instance(&s.catalog, 0.);
    assert_eq!((satin.color, satin.clip >> 24), (0xff224466, 4));
    s.revert("a", &s.revision(), false, None).unwrap();
    assert_eq!(s.objects[key].instance(&s.catalog, 0.).clip >> 24, 0);
    assert!(s.apply("a", &s.revision(), &set(key, car(json!("chrome")))).is_err());
    s.catalog.models.insert("prop/test".into(), 3);
    let prop = json!({"asset":"prop/test","position":[0,0,1],"finish":"satin"});
    assert!(s.apply("a", &s.revision(), &set("object.prop", prop)).is_err());
}

/// A placed car stands with its lamps off, or those it is given lit as the traffic's are.
#[test]
fn a_placed_car_takes_lamps() {
    use eo_sim::output::{FLAG_BRAKING, FLAG_EMERGENCY_STROBE, FLAG_HEADLAMPS, FLAG_STOPPED};
    let mut s = scene();
    let key = "object.car";
    let car = |lamps: Value| json!({"asset":"vehicle/test","position":[0,0,1],"lamps":lamps});
    s.apply("a", &s.revision(), &set(key, car(json!([])))).unwrap();
    assert_eq!(s.objects[key].instance(&s.catalog, 0.).flags, u32::from(FLAG_STOPPED), "as before with none");
    assert!(!serde_json::to_string(&s.objects[key]).unwrap().contains("lamps"));
    s.apply("a", &s.revision(), &set(key, car(json!(["brake", "headlamps", "warning"])))).unwrap();
    let lit = u32::from(FLAG_STOPPED | FLAG_BRAKING | FLAG_HEADLAMPS | FLAG_EMERGENCY_STROBE);
    let at = |t: f64| s.objects[key].instance(&s.catalog, t).flags;
    assert_eq!(at(0.) & 0xffff & !eo_agents::AGENT_STROBE_PHASE & !eo_agents::AGENT_STROBE_KIND_MASK, lit);
    assert_ne!(at(0.) & eo_agents::AGENT_STROBE_PHASE, at(0.3) & eo_agents::AGENT_STROBE_PHASE, "the sides take turns");
    assert!(s.apply("a", &s.revision(), &set(key, car(json!(["neon"])))).is_err());
    s.catalog.models.insert("person/test".into(), 4);
    assert!(s.apply("a", &s.revision(), &set("object.who", json!({"asset":"person/test","position":[0,0,1],"lamps":["brake"]}))).is_err());
}

/// A body's paint is a setting with scope, set by the body's asset or for the world.
#[test]
fn a_bodys_paint_is_set_by_its_asset_and_refused_by_name() {
    let mut s = scene();
    crate::scoped_settings::store().unwrap().set_drawn("car/body");
    let mut edit = |key: &str, v: Value| s.apply("a", &s.revision(), &set(key, v)).map_err(|e| format!("{e:#}"));
    edit("at.asset/vehicle/test", json!({"car/body.finish": "metallic"})).unwrap();
    let both = edit("at.asset/vehicle/test", json!({"car/body.color": "#205087"})).unwrap();
    assert_eq!(both["at.asset/vehicle/test"], json!({"car/body.color": "#205087", "car/body.finish": "metallic"}));
    edit("at.world", json!({"car/body.finish": "pearl"})).unwrap();
    for (key, value, says) in [
        ("at.asset/vehicle/tractor", json!({"car/body.finish": "gloss"}), "no such asset"),
        ("at.asset/vehicle/test", json!({"car/body.finish": "chrome"}), "is not one of metallic, gloss, pearl, satin"),
        ("at.asset/vehicle/test", json!({"car/body.color": "red"}), "car/body.color"),
        ("at.block/37.7599,-122.4215", json!({"car/body.finish": "gloss"}), "only at asset, city, climate, world"),
    ] {
        let e = edit(key, value).unwrap_err();
        assert!(e.contains(says), "{key}: {e}");
    }
}

/// A material of the world is given a record of the shared table by its name, and only one made
/// of plain factors can take it.
#[test]
fn a_worlds_material_takes_a_shared_record_by_name() {
    use eo_render::authored::{F_GLASS, GpuMaterial};
    let names = ["test-door-pull|[0.5]|0|0.7", "test-pane"].map(String::from);
    let plain = GpuMaterial { flags: 0, ..GpuMaterial::vertex_colour() };
    let rows = [plain, GpuMaterial { flags: F_GLASS, ..plain }];
    assert_eq!(*live_surfaces::start(&names, &rows), rows, "unset, each is uploaded as it was");
    let mut s = scene();
    let mut edit = |key: &str, v: Value| s.apply("a", &s.revision(), &set(key, v)).map_err(|e| format!("{e:#}"));
    let steel = json!({"surface/shared.record": "metal/steel"});
    edit("at.material/test-door-pull", steel.clone()).unwrap();
    for (key, value, says) in [
        ("at.material/test-pane", steel.clone(), "no material of that name is made of plain factors"),
        ("at.material/test-door-pull", json!({"surface/shared.record": "glass/clear"}), "is not one of metal/chrome"),
        ("at.world", steel, "only at material"),
    ] {
        let e = edit(key, value).unwrap_err();
        assert!(e.contains(says), "{key}: {e}");
    }
    let page = live_surfaces::page("surface.test-", 0).unwrap();
    assert_eq!((&page["total"], &page["surfaces"][0]["field"]), (&json!(1), &json!("at.material/test-door-pull")));
    assert_eq!(live_surfaces::features()["count"], 1);
}

#[test]
fn walking_hud_live_override_follows_the_launch_flag_again_after_undo() {
    let mut scene = scene();
    let enabled = |name| crate::game_lane::hud_setting(name, false);
    assert!(!enabled("ui/hud.context"));
    let patch = set("at.world", json!({"ui/hud.context": 1, "ui/hud.hold_seconds": 1.25}));
    let applied = scene.apply("a", &scene.revision(), &patch).unwrap();
    settings::send(&applied);
    let active = enabled("ui/hud.context");
    let duration = || crate::game_lane::hud_number("ui/hud.hold_seconds", crate::interaction::HOLD_SECONDS);
    let adjusted = duration();
    let undone = scene.revert("a", &scene.revision(), false, None).unwrap();
    settings::send(&undone);
    assert!(active);
    assert_eq!(adjusted, 1.25);
    assert_eq!(duration(), 0.75);
    assert!(!enabled("ui/hud.context"));
    assert!(crate::game_lane::hud_setting("ui/hud.context", true));
}

/// Scoped settings are scene edits like the others: merged by value, taken together, undone, read
/// back with the scope that gave them, and refused by the settings' own rules.
#[test]
fn scoped_settings_edit_undo_read_and_refuse_like_other_fields() {
    let wear = "wall/weather.wear";
    let mut s = scene();
    let e = format!("{:#}", s.apply("a", &s.revision(), &set("at.world", json!({wear: 0.5}))).unwrap_err());
    assert!(e.contains("nothing in this run reads wall/weather"), "{e}");
    crate::scoped_settings::store().unwrap().set_drawn("wall/weather");

    let edit = |s: &mut Scene, patch: &Patch| -> Result<Patch> {
        let done = s.apply("a", &s.revision(), patch)?;
        settings::send(&done);
        Ok(done)
    };
    let read = |scope: &str| {
        let v = settings::page(&format!("setting.{wear}@{scope}"), 0, None).unwrap();
        (v["value"].clone(), v["from"].as_str().unwrap().to_owned())
    };
    let own = (Value::Null, "each thing's own".to_owned());
    assert_eq!(read("building/b1"), own);
    edit(&mut s, &set("at.world", json!({wear: 0.5}))).unwrap();
    let square = json!([[37.0, -122.0], [37.0, -121.9], [37.1, -121.9], [37.1, -122.0]]);
    let together = Patch::from([("at.building/b1".into(), json!({wear: 0.9})), ("at.area/yard".into(), json!({"outline": square, wear: 0.2}))]);
    edit(&mut s, &together).unwrap();
    assert_eq!(read("building/b1"), (json!(0.9), "building/b1".into()));
    assert_eq!(read("area/yard"), (json!(0.2), "area/yard".into()));
    assert_eq!(read("city/sf"), (json!(0.5), "world".into()));
    assert_eq!(read("object/b1/sofa"), (json!(0.5), "world".into()));
    let sofa = settings::page(&format!("setting.{wear}@object/b1/sofa"), 0, None).unwrap();
    assert!(sofa["note"].as_str().unwrap().contains("place are not known here"), "its building's 0.9 is not hidden: {sofa}");
    edit(&mut s, &set("at.building/b1", json!({"wall/weather.paint_fade": 0.1}))).unwrap();
    assert_eq!(s.values["at.building/b1"], json!({wear: 0.9, "wall/weather.paint_fade": 0.1}), "merged by value");
    edit(&mut s, &set("at.building/b1", json!({wear: null}))).unwrap();
    assert_eq!(read("building/b1"), (json!(0.5), "world".into()), "falls to the next wider scope");
    edit(&mut s, &set("at.climate/Cfb", json!({wear: 0.7}))).unwrap();
    assert_eq!(read("building/b1"), (json!(0.5), "world".into()), "another climate's edit does not reach this city");
    edit(&mut s, &set("at.climate/Csb", json!({wear: 0.6}))).unwrap();
    assert_eq!(read("building/b1"), (json!(0.6), "climate/Csb".into()));
    assert_eq!(read("city/sf"), (json!(0.6), "climate/Csb".into()));
    for _ in 0..3 {
        let back = s.revert("a", &s.revision(), false, None).unwrap();
        settings::send(&back);
    }
    assert_eq!(read("building/b1"), (json!(0.9), "building/b1".into()));

    let far = eo_assets::material_live::scoped_revision();
    for (key, value, says) in [
        ("at.building/b1", json!({wear: 1.5}), "outside its bounds"),
        ("at.building/b1", json!({"wall/weather.shine": 1}), "no setting"),
        ("at.building/b1", json!(3), "object of fields"),
        ("at.material/brick", json!({wear: 0.5}), "only at place, world"),
        ("at.moon/b1", json!({wear: 0.5}), "no kind of scope"),
        ("at.climate/Cs", json!({wear: 0.5}), "no such climate"),
        ("at.area/lawn", json!({wear: 0.5}), "needs an outline"),
        ("at.block/10,10", json!({wear: 0.5}), "no block is known"),
    ] {
        let e = format!("{:#}", s.apply("a", &s.revision(), &set(key, value)).unwrap_err());
        assert!(e.contains(says), "{key}: {e}");
    }
    assert_eq!(eo_assets::material_live::scoped_revision(), far, "a refused edit changes nothing");

    let f = settings::features();
    let one = f["list"].as_array().unwrap().iter().find(|v| v["name"] == wear).unwrap();
    assert_eq!((&one["range"], &one["unit"], &one["scopes"], &one["apply"], &one["default"]), (&json!([0.0, 1.0]), &json!("share"), &json!(["place", "world"]), &json!("live"), &Value::Null));
    assert_eq!(settings::page("setting.", 0, None).unwrap()["total"], f["list"].as_array().unwrap().len());

    let tint = "npc/portrait.actor_lip_tint";
    let lip = f["list"].as_array().unwrap().iter().find(|v| v["name"] == tint).unwrap();
    assert_eq!(lip["range"], json!([0.0, 1.0]));
    assert_eq!(lip["default"], 1.);
    assert_eq!(lip["apply"], "live");
    let mut npc = crate::quality::NpcLifeOptions::OFF;
    npc.resident_seed = 42;
    npc.portrait_hair = Some(false);
    crate::agents::portrait_options(&mut crate::scoped_settings::store().unwrap(), npc, true).unwrap();
    let error = edit(&mut s, &set("at.city/sf", json!({(tint):0.5}))).unwrap_err();
    assert!(format!("{error:#}").contains("nothing in this run reads npc/portrait"));
    npc.people_portrait = true;
    npc.portrait_tint = true;
    crate::agents::portrait_options(&mut crate::scoped_settings::store().unwrap(), npc, true).unwrap();
    let refused = edit(&mut s, &set("at.world", json!({(tint):1.1}))).unwrap_err();
    assert!(format!("{refused:#}").contains("outside its bounds"));
    edit(&mut s, &set("at.city/sf", json!({(tint):0.5}))).unwrap();
    let tint_value = || settings::page(&format!("setting.{tint}@city/sf"), 0, None).unwrap()["value"].clone();
    assert_eq!(tint_value(), json!(0.5));
    edit(&mut s, &set("at.city/sf", json!({(tint):null}))).unwrap();
    assert_eq!(tint_value(), json!(1.0));
    let hair = f["list"].as_array().unwrap().iter().find(|v| v["name"] == "npc/portrait.hair").unwrap();
    assert_eq!(hair["choices"], json!(["source", "bun", "side-part", "crop", "ponytail", "waves", "lob", "varied", "all"]));
    assert_eq!(hair["default"], "source");
    assert_eq!(hair["apply"], "restart");
    for (field, unit, min, max, default) in [
        ("height_m", "m", 1.48, 2.05, 1.64),
        ("frame", "ratio", -1., 1., 0.83),
        ("chest", "ratio", -1., 1., 0.),
        ("waist", "ratio", -1., 1., 0.),
        ("hips", "ratio", -1., 1., 0.),
        ("seat", "ratio", -1., 1., 0.),
        ("shoe", "ratio", -1., 1., 0.),
        ("fat", "share", 0., 1., 0.30),
        ("muscle", "share", 0., 1., 0.32),
        ("definition", "share", 0., 1., 0.),
    ] {
        let key = format!("npc/portrait.actor_{field}");
        let row = f["list"].as_array().unwrap().iter().find(|v| v["name"] == key).unwrap();
        assert_eq!(row["apply"], "restart");
        assert_eq!(row["unit"], unit);
        assert_eq!(row["default"], default);
        assert_eq!(row["range"], json!([min, max]));
        assert_eq!(row["scopes"], json!(["city", "world"]));
        assert!(edit(&mut s, &set("at.city/sf", json!({(key.clone()):max + 0.1}))).is_err());
        edit(&mut s, &set("at.city/sf", json!({(key.clone()):max}))).unwrap();
        assert!(settings::features()["waiting_restart"].as_array().unwrap().contains(&json!(format!("{key} at city/sf"))));
        edit(&mut s, &set("at.city/sf", json!({(key):null}))).unwrap();
    }
    for (key, min, default) in [
        ("npc/portrait.actor_contour", 0., 1.),
        ("npc/portrait.actor_brow_width", 0.5, 0.60),
    ] {
        let row = f["list"].as_array().unwrap().iter().find(|v| v["name"] == key).unwrap();
        assert_eq!(row["apply"], "restart");
        assert_eq!(row["default"], default);
        assert_eq!(row["range"], json!([min, 1.0]));
        assert!(edit(&mut s, &set("at.city/sf", json!({(key):min - 0.1}))).is_err());
        edit(&mut s, &set("at.city/sf", json!({(key):0.75}))).unwrap();
        assert!(settings::features()["waiting_restart"].as_array().unwrap().contains(&json!(format!("{key} at city/sf"))));
    }
    assert!(edit(&mut s, &set("at.city/sf", json!({"npc/portrait.actor_hair":"unknown"}))).is_err());
    edit(&mut s, &set("at.city/sf", json!({"npc/portrait.actor_hair":"bun"}))).unwrap();
    assert!(settings::features()["waiting_restart"].as_array().unwrap().contains(&json!("npc/portrait.actor_hair at city/sf")));

    // Saved as one file, which gives the same edits back; anything else there is left alone.
    let host = eo_data::DataPaths::discover().unwrap().repo_root;
    let name = format!("tmp/settings-test-{}.json", std::process::id());
    let to = |file: &str| set("settings.save", json!({"worktree": host, "file": file}));
    let elsewhere = std::env::temp_dir();
    std::fs::create_dir_all(host.join("tmp")).unwrap();
    assert_eq!(settings::save(&host, &elsewhere, &to(&name), true).unwrap()["valid"], true);
    assert!(!host.join(&name).exists(), "a preview writes nothing");
    settings::save(&host, &elsewhere, &to(&name), false).unwrap();
    let saved = eo_data::scoped::Layer::parse(&std::fs::read_to_string(host.join(&name)).unwrap()).unwrap();
    assert_eq!(saved.at, eo_assets::material_live::store().layer().at);
    let actor = &saved.at["city/sf"].values["npc/portrait.actor_hair"];
    assert_eq!(actor, &eo_assets::material_record::Value::Text("bun".into()));
    std::fs::write(host.join(&name), "{}").unwrap();
    assert!(settings::save(&host, &elsewhere, &to(&name), false).is_err(), "not a layer");
    std::fs::remove_file(host.join(&name)).unwrap();
    for bad in ["native/eo-assets/data/materials.json", "../up.json", "tmp/a.txt"] {
        assert!(settings::save(&host, &elsewhere, &to(bad), true).is_err(), "{bad}");
    }
    assert!(settings::save(&host, &host, &to(&name), true).is_err(), "the engine's own checkout");

    // A new scene, as after a restart, starts with what the store holds.
    let mut again = Scene::new("next".into());
    again.sync_fields(Patch::from([("hour".into(), json!(9.))]));
    assert_eq!(again.values["at.world"], json!({wear: 0.5}));
    let clear = Patch::from(["world", "building/b1", "area/yard", "city/sf"].map(|k| (format!("at.{k}"), Value::Null)));
    edit(&mut s, &clear).unwrap();
    assert_eq!((read("building/b1"), eo_assets::material_live::scoped_revision()), (own, 0));
    // Keep edits to the process's shared settings store in one test.
    check_nanite_page_capacity();
    check_footway_spline_control();

    crate::scoped_settings::store().unwrap().set_drawn("lighting/cards");
    for key in ["lighting/cards.shared_lights", "lighting/cards.multiview"] {
        let mut scoped = scene();
        assert!(edit(&mut scoped, &set("at.city/sf", json!({(key): 0}))).is_err());
        edit(&mut scoped, &set("at.world", json!({(key): 0}))).unwrap();
        assert_eq!(settings::page(&format!("setting.{key}@world"), 0, None).unwrap()["value"], 0.0);
        edit(&mut scoped, &set("at.world", json!({(key): null}))).unwrap();
        assert_eq!(settings::page(&format!("setting.{key}@world"), 0, None).unwrap()["value"], 1.0);
    }

    let key = "lighting/radiosity.filter";
    let features = settings::features();
    let row = features["list"].as_array().unwrap().iter().find(|v| v["name"] == key).unwrap();
    assert_eq!(row["default"], 1.0);
    assert_eq!(row["range"], json!([0.0, 1.0]));
    assert_eq!(row["unit"], "share");
    assert_eq!(row["scopes"], json!(["world"]));
    let mut s = scene();
    crate::scoped_settings::store().unwrap().set_drawn("lighting/radiosity");
    assert!(edit(&mut s, &set("at.city/sf", json!({(key): 0.0}))).is_err());
    assert!(edit(&mut s, &set("at.world", json!({(key): 1.1}))).is_err());
    edit(&mut s, &set("at.world", json!({(key): 0.0}))).unwrap();
    assert_eq!(settings::page(&format!("setting.{key}@world"), 0, None).unwrap()["value"], 0.0);
    edit(&mut s, &set("at.world", json!({(key): null}))).unwrap();
    assert_eq!(settings::page(&format!("setting.{key}@world"), 0, None).unwrap()["value"], 1.0);
}

fn check_footway_spline_control() {
    let key = "geometry/footways.splines";
    assert_eq!(crate::planet::footway_splines(None), Some(true));
    let mut scene = scene();
    let features = settings::features();
    let row = features["list"].as_array().unwrap().iter().find(|v| v["name"] == key).unwrap();
    assert_eq!(row["apply"], "restart");
    assert_eq!(row["range"], json!([0.0, 1.0]));
    assert_eq!(row["default"], 1.);
    assert_eq!(row["scopes"], json!(["world"]));
    assert_eq!(row["unit"], "switch");
    let mut edit = |scope: &str, value: Value| -> Result<()> {
        let done = scene.apply("a", &scene.revision(), &set(scope, json!({(key): value})))?;
        settings::send(&done);
        Ok(())
    };
    assert!(edit("at.city/sf", json!(0)).is_err());
    assert!(edit("at.world", json!(-1)).is_err());
    edit("at.world", json!(0)).unwrap();
    let pending = || settings::features()["waiting_restart"].as_array().unwrap()
        .contains(&json!(format!("{key} at world")));
    assert!(pending());
    let saved = crate::scoped_settings::store().unwrap().layer().text().unwrap();
    let layer = eo_data::scoped::Layer::parse(&saved).unwrap();
    assert_eq!(crate::planet::footway_splines(None), Some(true), "pending edits do not change a new cut");
    assert_eq!(crate::planet::footway_splines(Some(&layer)), Some(false));
    edit("at.world", Value::Null).unwrap();
    assert!(!pending());
}

fn check_nanite_page_capacity() {
    let key = "geometry/nanite.resident_pages";
    let mut s = scene();
    let features = settings::features();
    let row = features["list"].as_array().unwrap().iter().find(|v| v["name"] == key).unwrap();
    assert_eq!(row["apply"], "restart");
    assert_eq!(row["scopes"], json!(["world"]));
    assert_eq!(row["unit"], "pages");
    assert_eq!(row["range"], json!([1.0, 128.0]));
    assert_eq!(row["default"], 128.0);
    let edit = |s: &mut Scene, scope: &str, value: Value| -> Result<()> {
        let done = s.apply("a", &s.revision(), &set(scope, json!({(key): value})))?;
        settings::send(&done);
        Ok(())
    };
    assert!(edit(&mut s, "at.city/sf", json!(4)).is_err());
    for invalid in [json!(0), json!(129), json!("4")] {
        assert!(edit(&mut s, "at.world", invalid).is_err());
    }
    edit(&mut s, "at.world", json!(4)).unwrap();
    let pending = || settings::features()["waiting_restart"].as_array().unwrap()
        .contains(&json!(format!("{key} at world")));
    assert!(pending());
    let saved = crate::scoped_settings::store().unwrap().layer().text().unwrap();
    let layer = eo_data::scoped::Layer::parse(&saved).unwrap();
    assert_eq!(layer.at["world"].values[key], eo_assets::material_record::Value::Number(4.0));
    edit(&mut s, "at.world", Value::Null).unwrap();
    assert!(!pending());
}

fn plant_scene() -> Scene {
    use eo_render::veg_family::catalog::PlantModel;
    let mut s = scene();
    let model = |asset: &str, model: u32, height_m: f32, soil_m: Option<f32>| PlantModel {
        asset: asset.into(),
        label: asset.into(),
        model,
        unit: [1.0; 3],
        height_m,
        crown_m: [1.0, 1.0],
        far_picture: false,
        draw_distance_m: 300.,
        soil_m,
        soil_shape: soil_m.map(|_| eo_render::veg_family::catalog::SoilShape::Round(0.19)),
        tint: [1.0; 3],
        species: None,
    };
    s.catalog.load_plants(&[
        model("plant/street-oak", eo_render::props_lib2::TREE_BASE, 8., None),
        model("planter/glazed-pot", eo_render::props_lib2::YARD_ITEM_BASE + eo_render::props_lib2::yard_items::POT_GLAZED, 0.55, Some(0.5)),
    ]);
    s
}

#[test]
fn the_asset_page_lists_plants_with_their_sizes() {
    let s = plant_scene();
    let page = s.catalog.page("plant/", 0);
    assert_eq!(page["assets"], json!(["plant/street-oak"]));
    assert_eq!(page["total"], 1);
    let d = &page["details"]["plant/street-oak"];
    assert_eq!((&d["height_m"], &d["crown_m"], &d["far_picture"]), (&json!(8.0), &json!([1.0, 1.0]), &json!(false)));
    let pot = &s.catalog.page("planter/", 0)["details"]["planter/glazed-pot"];
    assert_eq!((&pot["soil_m"], &pot["soil_radius_m"]), (&json!(0.5), &json!(0.19)));
    assert!(s.catalog.page("vehicle/", 0).get("details").is_none());
}

#[test]
fn a_placed_plant_takes_its_height_and_stands_in_its_pot() {
    let mut s = plant_scene();
    let pot = json!({"asset":"planter/glazed-pot","position":[10,2,-4],"yaw":90,"scale":2});
    let oak = json!({"asset":"plant/street-oak","on":"pot","position":[0.25,0,0],"height_m":2});
    // (both in one change, the plant first by name)
    let patch = Patch::from([("object.pot".to_owned(), pot.clone()), ("object.oak".to_owned(), oak)]);
    s.apply("a", &s.revision(), &patch).unwrap();
    let placed = s.placements(|_| false);
    assert_eq!(placed.len(), 2);
    let plant = placed.iter().find(|p| p.model == eo_render::props_lib2::TREE_BASE).unwrap();
    assert_eq!(plant.scale, 0.25);
    assert!(!plant.sheltered);
    // the soil is 0.5 m at scale 1; the offset turns with the pot
    for (got, want) in plant.pos.into_iter().zip([10.0_f32, 3.0, -4.25]) {
        assert!((got - want).abs() < 1e-5, "{:?}", plant.pos);
    }
    assert!(s.placements(|_| true).iter().all(|p| p.sheltered));
    // a plant's own `wind` wins over the roof
    let windy = json!({"asset":"plant/street-oak","position":[0,0,0],"wind":true});
    s.apply("a", &s.revision(), &set("object.windy", windy)).unwrap();
    assert!(s.placements(|_| true).iter().any(|p| !p.sheltered));
    // the pot cannot leave its plant behind, and hiding it hides the plant
    assert!(s.apply("a", &s.revision(), &set("object.pot", Value::Null)).is_err());
    let mut hidden = pot;
    hidden["hidden"] = json!(true);
    s.apply("a", &s.revision(), &set("object.pot", hidden)).unwrap();
    assert_eq!(s.placements(|_| false).len(), 1);
}

/// The panel's steps keep a plant with a set height, or in a pot, one the editor takes.
#[test]
fn the_panels_steps_suit_a_sized_and_a_potted_plant() {
    let mut s = plant_scene();
    s.apply("a", &s.revision(), &set("object.pot", json!({"asset":"planter/glazed-pot","position":[0,0,0]}))).unwrap();
    let mut o: editor::Object = serde_json::from_value(json!({"asset":"plant/street-oak","on":"pot","position":[0,0,0],"height_m":2})).unwrap();
    o.grow(0.1, &s.catalog);
    assert!((o.height_m.unwrap() - 2.8).abs() < 1e-5 && o.scale == 1.);
    for _ in 0..200 {
        o.grow(-0.1, &s.catalog);
        for axis in 0..3 {
            o.nudge(axis, 0.25, &s);
        }
        s.apply("a", &s.revision(), &set("object.oak", json!(o))).unwrap();
    }
    assert!((o.height_m.unwrap() - 0.8).abs() < 1e-5 && o.position[0].hypot(o.position[2]) > 0.18, "{o:?}");
    let mut free: editor::Object = serde_json::from_value(json!({"asset":"plant/street-oak","position":[0,0,0]})).unwrap();
    free.nudge(1, 0.1, &s);
    free.grow(0.1, &s.catalog);
    assert_eq!((free.position, free.scale, free.height_m), ([0., 0.1, 0.], 1.1, None));
}

/// A new plant's roof is asked at once; the known ones are asked again a few a turn.
#[test]
fn the_roof_over_a_plant_is_asked_again_a_few_at_a_time() {
    let asked = std::cell::Cell::new(0);
    let roof = std::cell::Cell::new(false);
    let mut roofs = editor::Roofs::default();
    let mut turn = |n: usize| {
        asked.set(0);
        roofs.turn();
        let over = (0..n).filter(|i| roofs.over([*i as f32, 0., 0.], |_| { asked.set(asked.get() + 1); roof.get() })).count();
        (asked.get(), over)
    };
    assert_eq!(turn(200), (200, 0));
    roof.set(true);
    // (each turn's 64 are asked before the first answer is given)
    assert_eq!(turn(200), (64, 64));
    assert_eq!(turn(200), (64, 128));
    assert_eq!(turn(200), (64, 192));
    assert_eq!(turn(200), (64, 200));
    assert_eq!(turn(1), (64, 1));
    assert_eq!(turn(1), (1, 1), "the ones taken away are forgotten");
}

#[test]
fn placed_plants_undo_redo_delete_and_restore() {
    let mut s = plant_scene();
    let oak = json!({"asset":"plant/street-oak","position":[1,0,2],"height_m":4});
    s.apply("a", &s.revision(), &set("object.oak", oak.clone())).unwrap();
    // what a checkpoint saves is the field itself; it applies to a fresh scene
    let saved = s.values["object.oak"].clone();
    assert_eq!(saved, oak);
    let mut fresh = plant_scene();
    fresh.apply("b", &fresh.revision(), &set("object.oak", saved)).unwrap();
    assert_eq!(fresh.placements(|_| false), s.placements(|_| false));
    s.revert("a", &s.revision(), false, None).unwrap();
    assert!(s.objects.is_empty() && s.placements(|_| false).is_empty());
    s.revert("a", &s.revision(), true, None).unwrap();
    assert_eq!(s.placements(|_| false)[0].scale, 0.5);
    s.apply("a", &s.revision(), &set("object.oak", Value::Null)).unwrap();
    assert!(s.placements(|_| false).is_empty());
}

#[test]
fn bad_plant_names_and_values_are_refused_with_a_reason() {
    let mut s = plant_scene();
    let car = json!({"asset":"vehicle/test","position":[0,0,0]});
    s.apply("a", &s.revision(), &set("object.car", car)).unwrap();
    let rev = s.revision();
    for (value, reason) in [
        (json!({"asset":"plant/nothing","position":[0,0,0]}), "unknown plant asset"),
        (json!({"asset":"plant/street-oak"}), "needs a position"),
        (json!({"asset":"plant/street-oak","position":[0,0,0],"height_m":0.5}), "0.800 to 80.000 metres"),
        (json!({"asset":"plant/street-oak","position":[0,0,0],"height_m":4,"scale":2}), "not both"),
        (json!({"asset":"plant/street-oak","position":[0,0,0],"scale":11}), "scale must be"),
        (json!({"asset":"plant/street-oak","position":[0,0,0],"color":"000000"}), "no color"),
        (json!({"asset":"plant/street-oak","position":[0,0,0],"finish":"satin"}), "finish"),
        (json!({"asset":"plant/street-oak","on":"car"}), "not a planter"),
        (json!({"asset":"plant/street-oak","on":"gone"}), "not in the scene"),
        (json!({"asset":"planter/glazed-pot","on":"car"}), "only a plant/"),
        (json!({"asset":"vehicle/test","position":[0,0,0],"wind":false}), "belong to plant/"),
    ] {
        let error = s.apply("a", &rev, &set("object.bad", value.clone())).unwrap_err().to_string();
        assert!(error.contains(reason), "{value}: {error}");
    }
    let pot = json!({"asset":"planter/glazed-pot","position":[0,0,0]});
    s.apply("a", &rev, &set("object.pot", pot)).unwrap();
    // ([0.15, 0, 0.15] is inside the box around the round soil, not on it)
    for position in [json!([0.6, 0, 0]), json!([0.15, 0, 0.15]), json!([0, 1, 0])] {
        let v = json!({"asset":"plant/street-oak","on":"pot","position":position});
        assert!(s.apply("a", &s.revision(), &set("object.bad", v)).is_err());
    }
    // before the props load, a plant is refused and says so
    let mut early = scene();
    let oak = json!({"asset":"plant/street-oak","position":[0,0,0]});
    let error = early.apply("a", &early.revision(), &set("object.a", oak)).unwrap_err().to_string();
    assert!(error.contains("not loaded"), "{error}");
}

#[test]
fn a_plant_setting_at_one_tree_changes_only_that_tree_and_clearing_restores_the_bytes() {
    use eo_assets::material_live::LiveRecords;
    let mut s = plant_scene();
    for (id, x) in [("a", 0), ("b", 5)] {
        let oak = json!({"asset":"plant/street-oak","position":[x,0,0],"height_m":4});
        s.apply("a", &s.revision(), &set(&format!("object.{id}"), oak)).unwrap();
    }
    let settings = |at: Value| {
        let mut r = LiveRecords::default();
        r.add_settings().unwrap();
        r.set_layer(eo_data::scoped::Layer { at: serde_json::from_value(at).unwrap(), ..Default::default() }).unwrap();
        r
    };
    let bytes = |r: Option<&LiveRecords>| {
        s.placements_under(r, |_| false).iter().map(|p| bytemuck::bytes_of(&p.instance()).to_vec()).collect::<Vec<_>>()
    };
    let own = bytes(None);
    assert_eq!(bytes(Some(&settings(json!({})))), own);
    let one = settings(json!({"object/a": {"plant/placed.height_scale": 1.5, "plant/placed.moves": false}}));
    let got = bytes(Some(&one));
    assert_ne!(got[0], own[0]);
    assert_eq!(got[1], own[1]);
    let tree = &s.placements_under(Some(&one), |_| false)[0];
    assert_eq!((tree.scale, tree.sheltered), (0.75, true));
    // the species' own setting reaches both, and one tree's wins over it
    let both = settings(json!({"asset/plant/street-oak": {"plant/placed.height_scale": 2.0}, "object/b": {"plant/placed.height_scale": 1.0}}));
    let got = s.placements_under(Some(&both), |_| false);
    assert_eq!((got[0].scale, got[1].scale), (1.0, 0.5));

    let lookup = |id: &str| settings::page_under(
        &both, &format!("setting.plant/placed.height_scale@object/{id}"), 0, Some(&s)
    ).unwrap();
    let a = lookup("a");
    assert_eq!(a["from"], "asset/plant/street-oak");
    assert_eq!(a["value"], 2.0);
    assert!(a.get("note").is_none());
    let b = lookup("b");
    assert_eq!(b["from"], "object/b");
    assert_eq!(b["value"], 1.0);
    assert!(lookup("missing")["note"].is_string());
}

#[test]
fn a_planted_area_is_added_changed_and_removed_with_undo() {
    let mut s = plant_scene();
    let yard = json!({"outline":[[0,0],[4,0],[4,4]],"plants":[["poa",1]],"cover":0.3});
    // a run that draws none says so
    let refused = s.apply("a", &s.revision(), &set("planting.yard", yard.clone())).unwrap_err();
    assert!(refused.to_string().contains("--planted-areas"), "{refused}");
    s.catalog.planted_areas = true;
    for bad in [json!({"outline":[[0,0],[4,0]],"plants":[["poa",1]],"cover":0.3}), json!({"id":"other","outline":[[0,0],[4,0],[4,4]],"bare":true}), json!(3)] {
        assert!(s.apply("a", &s.revision(), &set("planting.yard", bad)).is_err());
    }
    assert!(s.apply("a", &s.revision(), &set("planting.yard", Value::Null)).is_err(), "nothing to remove");
    assert!(!s.plantings_dirty && s.plantings().is_empty());
    s.apply("a", &s.revision(), &set("planting.yard", yard.clone())).unwrap();
    assert!(std::mem::take(&mut s.plantings_dirty));
    assert_eq!((s.plantings()[0].id.as_str(), s.plantings()[0].cover), ("yard", 0.3));
    let mut thicker = yard.clone();
    thicker["cover"] = json!(0.6);
    s.apply("a", &s.revision(), &set("planting.yard", thicker)).unwrap();
    assert_eq!(s.plantings()[0].cover, 0.6);
    s.revert("a", &s.revision(), false, None).unwrap();
    assert_eq!(s.values["planting.yard"], yard);
    s.apply("a", &s.revision(), &set("planting.yard", Value::Null)).unwrap();
    assert!(s.plantings().is_empty() && !s.values.contains_key("planting.yard"));
    let removed: u64 = s.revision().rsplit_once('-').unwrap().1.parse().unwrap();
    s.plantings_dirty = false;
    s.revert("a", &s.revision(), false, None).unwrap();
    assert!(s.plantings_dirty && s.plantings().len() == 1);
    // (by its number: else the redo takes the oldest change undone, the thicker cover)
    s.revert("a", &s.revision(), true, Some(removed)).unwrap();
    assert!(s.plantings().is_empty());
}

/// A car's parts, by role or by name, on one placed car and on every car of its body: the key
/// keeps the role's own name, undo takes it back, and what the body cannot take is refused.
#[test]
fn a_cars_parts_take_finishes_and_colours_and_undo() {
    use eo_agents::automotive::choose::{PAINT, role};
    let mut s = scene();
    let (seat, dash) = (role("VehicleLeather").unwrap(), role("VehicleInterior").unwrap());
    s.catalog.parts.insert("vehicle/test".into(), [(PAINT, "metallic-ruby"), (seat, "leather"), (dash, "dash")].into());
    s.apply("a", &s.revision(), &set("object.car", json!({"asset":"vehicle/test","position":[0,0,1]}))).unwrap();
    let plain = s.objects["object.car"].instance(&s.catalog, 0.);
    s.apply("a", &s.revision(), &set("object.car.parts.leather", json!("tan-leather #802010"))).unwrap();
    s.apply("a", &s.revision(), &set("object.car.parts.Dashboard", json!("walnut"))).unwrap();
    assert_eq!(s.objects["object.car"].parts, [("VehicleInterior".into(), "walnut".into()), ("VehicleLeather".into(), "tan-leather #802010".into())].into());
    let chosen = s.objects["object.car"].instance(&s.catalog, 0.);
    assert!(chosen.clip >> 24 >= 128 && chosen.color == plain.color, "a profile of its own, the same paint");
    s.apply("a", &s.revision(), &set("object.car.parts.paint", json!("#205087"))).unwrap();
    assert_eq!(s.objects["object.car"].instance(&s.catalog, 0.).color, 0xff87_5020);
    for key in ["object.car.parts.paint", "object.car.parts.Dashboard", "object.car.parts.VehicleLeather"] {
        s.apply("a", &s.revision(), &set(key, Value::Null)).unwrap();
    }
    assert!(!serde_json::to_string(&s.values["object.car"]).unwrap().contains("parts"), "as it was placed");

    let all = s.apply("a", &s.revision(), &set("vehicle.test.parts.leather", json!("ivory-leather"))).unwrap();
    assert_eq!(all.keys().collect::<Vec<_>>(), ["vehicle.test.parts.VehicleLeather"]);
    s.revert("a", &s.revision(), false, None).unwrap();
    assert!(!s.values.keys().any(|k| k.starts_with("vehicle.test")));
    for (key, value, says) in [
        ("vehicle.test.parts.leather", json!("windscreen"), "another draw pass"),
        ("vehicle.test.parts.leather", json!("unobtainium"), "unknown finish"),
        ("vehicle.test.parts.leather", json!(3), "a finish name"),
        ("vehicle.test.parts.wood", json!("walnut"), "has no VehicleWood"),
        ("vehicle.test.parts.bumper", json!("walnut"), "no role or part"),
        ("vehicle.tractor.parts.leather", json!("leather"), "no vehicle"),
        ("object.gone.parts.leather", json!("leather"), "there is no"),
        ("object.car.parts.paint", json!("leather"), "takes a paint"),
    ] {
        let e = format!("{:#}", s.apply("a", &s.revision(), &set(key, value)).unwrap_err());
        assert!(e.contains(says), "{key}: {e}");
    }
    let list = s.catalog.part_list("vehicle/test").unwrap();
    assert_eq!(list["parts"].as_array().unwrap().len(), 3);
}

/// The side panel's part rows: what a part is now with its mark, and the finishes a step either
/// way goes through, ending where it began.
#[test]
fn the_panel_lists_a_cars_parts_and_steps_through_its_finishes() {
    use eo_agents::automotive::choose::{self, role};
    let mut s = scene();
    let seat = role("VehicleLeather").unwrap();
    s.catalog.parts.insert("vehicle/test".into(), [(seat, "leather")].into());
    s.apply("a", &s.revision(), &set("object.car", json!({"asset":"vehicle/test","position":[0,0,1]}))).unwrap();
    let car = |s: &Scene| s.objects["object.car"].clone();
    assert_eq!(panel::part_row(&s.catalog, &car(&s), seat), ("Leather".into(), "leather (detected)".into()));
    let first = panel::next_finish(&car(&s), seat, 1);
    s.apply("player", &s.revision(), &set("object.car.parts.VehicleLeather", first.clone())).unwrap();
    let name = first.as_str().unwrap();
    assert_eq!(panel::part_row(&s.catalog, &car(&s), seat).1, format!("{}: {name}", choose::group(eo_agents::automotive::find(name).unwrap())));
    assert_eq!(panel::next_finish(&car(&s), seat, -1), Value::Null, "back to the detected one");
    let all = choose::finishes(seat);
    assert_eq!(panel::next_finish(&{ let mut c = car(&s); c.parts.clear(); c }, seat, -1), json!(all.last().unwrap().name));
}
