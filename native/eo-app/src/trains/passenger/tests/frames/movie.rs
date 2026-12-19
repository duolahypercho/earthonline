//! Continuous gameplay input, advancing two simulation steps per recorded frame.
//! Reuse the play camera, motion history, light lists and uploaded hero palette.
use super::*;

fn frames(a: &mut Walk, stride: usize, mut capture: impl FnMut(&mut Walk, usize)) {
    let ticket = a.passenger.ticket().unwrap();
    let first = a.player.character.feet();
    let local = a.passenger.cabin.as_ref().unwrap().walk.feet();
    let mut last = first;
    let mut step = 0usize;
    let mut advance = |a: &mut Walk, heading: DVec3, interact: bool| {
        a.run(1, heading, interact);
        step += 1;
        assert_eq!(a.passenger.ticket(), Some(ticket));
        let p = a.player.character.feet();
        assert!(last.distance(p) < 0.60, "passenger jumped at {step}");
        last = p;
        if step % stride == 0 {
            capture(a, step / stride);
        }
    };
    for _ in 0..76 {
        advance(a, DVec3::ZERO, false);
    }
    assert!(a.passenger.rail_grip().is_some());
    // Move past the grip. Look for a reachable seat without moving the
    // live character or their camera until we commit to the turn.
    let mut side = None;
    for _ in 0..168 {
        advance(a, DVec3::Z, false);
        let c = a.passenger.cabin.as_ref().unwrap();
        if c.walk.feet().z < local.z + 1.65 {
            continue;
        }
        for turn in [1., -1.] {
            let mut walk = c.walk.clone();
            walk.look(DVec3::X * turn);
            if walk.can_sit(&c.occupied) {
                side = Some(turn);
                break;
            }
        }
        if side.is_some() {
            break;
        }
    }
    assert!(a.passenger.rail_grip().is_none());
    let turn = side.expect("no reachable free seat on this stretch");
    let aisle = a.passenger.cabin.as_ref().unwrap().walk.feet();
    eprintln!("rail movie walked {local:.3?} to {aisle:.3?} toward {turn}");
    for i in 1..=64 {
        let t = i as f64 / 64.;
        let heading = a.passenger.cabin.as_ref().unwrap().frame.heading();
        a.player.yaw = heading + turn * std::f64::consts::FRAC_PI_2 * (t * t * (3. - 2. * t));
        a.player.pitch = 0.14 * t;
        advance(a, DVec3::ZERO, false);
    }
    for i in 0..164 {
        advance(a, DVec3::ZERO, i == 0);
    }
    assert!(matches!(a.passenger.seat_pose(), PlayerBenchPose::Seated));
    let seated = a.passenger.cabin.as_ref().unwrap().walk.feet();
    let seated_world = a.player.character.feet();
    for i in 0..140 {
        let u = (std::f64::consts::TAU * i as f64 / 140.).cos();
        a.player.yaw += turn * 0.022 * (std::f64::consts::TAU * i as f64 / 140.).sin();
        a.player.pitch = 0.06 + 0.08 * u;
        advance(a, DVec3::ZERO, false);
        assert_eq!(a.passenger.cabin.as_ref().unwrap().walk.feet(), seated);
    }
    let ride = seated_world.distance(a.player.character.feet());
    assert!(ride > 1., "the car must travel while seated");
    for i in 0..166 {
        advance(a, DVec3::ZERO, i == 0);
    }
    assert!(matches!(a.passenger.seat_pose(), PlayerBenchPose::None));
    assert!(aisle.distance(a.passenger.cabin.as_ref().unwrap().walk.feet()) < 0.025);
    eprintln!(
        "rail movie rode {ride:.2} m seated at {seated:.3?}, {} steps, total displacement {:.2} m",
        step,
        first.distance(a.player.character.feet())
    );
}

#[test]
fn train_shoulder_sits_and_returns_without_a_cut_or_a_frozen_stride() {
    let mut a = Walk::new();
    a.passenger.set_shoulder(true, 1.78);
    a.passenger.set_grip(true);
    let (id, frame) = a.net.initial("BART", a.time).unwrap();
    a.player
        .character
        .stand_at(frame.world(DVec3::new(2.1, 0.9906, 0.)));
    a.player.pitch = 0.;
    a.run(41, DVec3::ZERO, true);
    assert_eq!(a.passenger.ticket(), Some(id));
    a.run(48, DVec3::NEG_X, false);
    a.run(27, DVec3::Z, false);
    while a.time < 42. {
        a.run(1, DVec3::ZERO, false);
    }
    let mut view = CameraView {
        eye: DVec3::ZERO,
        forward: DVec3::Z,
        fov_deg: 0.,
        roll: 0.,
        body_visible: false,
    };
    let mut last = [None::<DVec3>; 2];
    let mut visible = true;
    let mut changes = Vec::new();
    let mut shuffles = [0; 2];
    let mut peak = [0.0_f64; 2];
    frames(&mut a, 1, |a, step| {
        let c = a.passenger.cabin.as_ref().unwrap();
        a.passenger.lens(&a.player, false, &mut view);
        let eye = c.frame.local(view.eye);
        let p = c.walk.feet();
        assert!(eye.x.abs() <= id.layout(&a.net).half_width() - 0.225);
        if visible != view.body_visible {
            visible = view.body_visible;
            changes.push(visible);
        }
        for (i, previous) in last.iter().enumerate() {
            if let Some(previous) = previous {
                peak[i] = peak[i].max(previous.distance(eye));
            }
        }
        last = [Some(eye), last[0]];
        if let Some(pose) = c.walk.seat_pose() {
            if pose.progress == 0. && a.player.ground_speed > 0.2 {
                assert_eq!(
                    a.passenger.seat_pose(),
                    PlayerBenchPose::None,
                    "frozen stride at {step}"
                );
                shuffles[usize::from(pose.rising)] += 1;
            }
            if c.walk.is_seated() {
                assert!(!view.body_visible);
                assert!(
                    view.eye.distance(
                        a.player.character.feet()
                            + DVec3::Y * (1.58 - crate::subway_life::BENCH_CAMERA_DROP_M)
                    ) < 1e-5
                );
            }
        }
        if view.body_visible {
            assert!(eye.y - p.y > 1.16);
            assert!((eye.x - p.x).hypot(eye.z - p.z) > 0.44);
        }
    });
    eprintln!("rail camera peak 60/30 Hz {peak:.4?} m, animated shuffles {shuffles:?}");
    assert_eq!(changes, [false, true]);
    assert!(shuffles.iter().all(|n| *n > 10));
    assert!(peak[0] < 0.09 && peak[1] < 0.17, "camera jumped {peak:?} m");
}

// Optional CPU test of the playable identity, including the generated 55-joint
// pack, live palm contact and the baked bench pose used after a moving turn.
#[test]
fn train_rail_identity_survives_a_moving_transfer_with_the_installed_cast() {
    use crate::agents::{PlayerVisual, rail_identity::Passenger};
    use eo_agents::{
        feed::FeedContext,
        library::{CookOptions, PeopleSource},
        motion::Family,
        pose_pool::{J_R_CALF, J_R_THIGH},
    };
    let people = PeopleSource::from_env();
    if matches!(people, PeopleSource::Off) || eo_agents::human_dna::generated_root().is_none() {
        eprintln!("optional people or human DNA set unavailable, skipping digital passenger");
        return;
    }
    let paths = eo_data::DataPaths::discover().unwrap();
    let mut lib = Library::load_opts(
        &paths.repo_root,
        Some(&eo_assets::default_cache_dir()),
        &people,
        CookOptions {
            human_dna: true,
            lounge_motions: true,
            rich_motions: true,
            more_idles: true,
            realistic_gait: true,
            morphs: true,
            hd_head: true,
            ..Default::default()
        },
    )
    .unwrap();
    let catalog = lib
        .human_dna
        .as_ref()
        .expect("installed DNA pack was skipped");
    let dna = catalog
        .resolve_preset(catalog.identities.len().saturating_sub(1))
        .unwrap();
    let mut visual = PlayerVisual::default();
    visual.dna = Some(dna);
    lib.meta.player_model = dna.model;
    assert!(lib.install_player_live_rig().unwrap());
    let mut a = Walk::new();
    a.passenger.set_shoulder(true, visual.stature(&lib));
    a.passenger.set_grip(true);
    let (id, frame) = a.net.initial("BART", a.time).unwrap();
    a.player
        .character
        .stand_at(frame.world(DVec3::new(2.1, 0.9906, 0.)));
    a.player.pitch = 0.;
    a.run(41, DVec3::ZERO, true);
    a.run(48, DVec3::NEG_X, false);
    a.run(27, DVec3::Z, false);
    while a.time < 42. {
        a.run(1, DVec3::ZERO, false);
    }
    let mut identity = Passenger::default();
    let mut body = Vec::new();
    let mut held = false;
    let mut seated = false;
    let mut standing = false;
    let mut stable = 0;
    frames(&mut a, 1, |a, step| {
        body.clear();
        visual.set_rail_passenger(&a.passenger);
        visual.set_bench_sit(a.passenger.seat_pose(), 0.);
        visual.instances(&lib, &a.player, &a.world, true, FIXED_STEP_S, &mut body);
        identity.stage(&visual);
        let out = identity
            .evaluate(&lib, &body, FeedContext::default(), true)
            .expect("player disappeared on transfer");
        let b = &body[0];
        assert_eq!(out.crowd_dedup_indices, [0]);
        assert_eq!(out.instances.len(), 1);
        let inst = out.instances[0];
        assert_eq!(inst.pos_scale[..3], b.pos);
        assert_eq!(inst.rig_info[2], dna.hd_head_layer);
        assert_ne!(inst.rig_info[3] & eo_agents::HERO_FLAG_HUMAN_DNA, 0);
        assert_eq!(inst.rig_info[1], 55);
        assert!(out.strand_instances.iter().all(|g| g.hero_slot == 0));
        assert_eq!(out.morph_weights.len(), eo_agents::HERO_MORPH_WEIGHTS);
        assert!(out.morph_weights.iter().all(|v| v.is_finite()));
        if step == 63 {
            assert!(visual.rail_grip.is_some_and(|(_, w)| w > 0.999));
            probe_rail_grip(&lib, b, &out.live_bones, visual.rail_grip);
            held = true;
        }
        if matches!(a.passenger.seat_pose(), PlayerBenchPose::Seated) {
            let (slot, _) = lib
                .meta
                .motion
                .sample_loop(Family::SitBench, "player-self", visual.time, 0.)
                .unwrap();
            assert_eq!(b.clip, slot);
            let bind = &lib.player_live_rig.as_ref().unwrap().bind;
            let pos = |i: usize| {
                let p = Vec3::from_array(bind[i]).extend(1.);
                let row = |k: usize| glam::Vec4::from_array(out.live_bones[3 * i + k]).dot(p);
                Vec3::new(row(0), row(1), row(2))
            };
            let thigh = (pos(J_R_CALF) - pos(J_R_THIGH)).normalize();
            assert!(thigh.y.abs() < 0.55, "standing during seat loop {thigh:?}");
            if seated {
                stable += 1;
            }
            seated = true;
        } else if seated && matches!(a.passenger.seat_pose(), PlayerBenchPose::None) {
            standing = true;
        }
    });
    eprintln!(
        "rail DNA preset {} model {} head {} sustained {} ticks with body on moving seat",
        dna.identity_idx, dna.model, dna.hd_head_layer, stable
    );
    assert!(held && seated && standing && stable > 120);
}

pub(super) fn record(a: &mut Walk, lib: &Library, ctx: &GpuContext, r: &Renderer, out: &Path) {
    let dir = out.join("motion");
    std::fs::create_dir_all(&dir).unwrap();
    let color = color_target(ctx);
    let target = color.create_view(&Default::default());
    let attachments = Targets::new(&ctx.device, W, H, FORMAT, 1);
    let mut visual = crate::agents::PlayerVisual::default();
    visual.time = a.passenger.sample_time().unwrap() - 0.5;
    let mut body = vec![];
    visual.set_rail_passenger(&a.passenger);
    for _ in 0..30 {
        body.clear();
        visual.instances(lib, &a.player, &a.world, true, FIXED_STEP_S, &mut body);
    }
    let mut agents = vec![];
    let mut rows = vec![];
    let mut previous = a.passenger.sample_time().unwrap();
    let dt = 2. * FIXED_STEP_S;
    frames(a, 2, |a, n| {
        let now = a.passenger.sample_time().unwrap();
        assert!((now - previous - dt).abs() < 1e-7);
        previous = now;
        let mut view = CameraView {
            eye: DVec3::ZERO,
            forward: DVec3::Z,
            fov_deg: 0.,
            roll: 0.,
            body_visible: false,
        };
        a.passenger.lens(&a.player, false, &mut view);
        let mut cam = crate::play::to_camera(&view, W as f32 / H as f32, 1800.);
        cam.near = 0.045;
        let p = a.player.character.feet();
        agents.clear();
        a.net.append([p.x, p.z, 0.], now, &mut agents, Some(lib));
        body.clear();
        visual.set_rail_passenger(&a.passenger);
        visual.set_bench_sit(a.passenger.seat_pose(), 0.);
        visual.instances(lib, &a.player, &a.world, view.body_visible, dt, &mut body);
        let gpu = r.agents.get().unwrap();
        if view.body_visible {
            agents.push(
                *body
                    .iter()
                    .find(|b| b.flags & eo_agents::AGENT_PLAYER != 0)
                    .unwrap(),
            );
            if !visual.hero_rows.is_empty() {
                gpu.upload_hero_player(&ctx.queue, &visual.hero_rows);
            }
        }
        gpu.upload(&ctx.queue, &agents);
        r.look.sky.set_clock(now, dt);
        crate::bench::draw(ctx, r, &target, None, &attachments.depth, &cam);
        crate::bench::write_capture(ctx, &color, &dir.join(format!("{n:04}.png"))).unwrap();
        let c = a.passenger.cabin.as_ref().unwrap();
        let pass = if n == 1 || n % 30 == 0 {
            Some(crate::trains::passenger::capture::rendering(ctx, r, lib, cam.eye).unwrap())
        } else {
            None
        };
        let state = a.net.lines[c.id.route].sample_or_terminus(now, c.id.trip);
        rows.push(serde_json::json!({
            "distance_m":state.distance, "speed_mps":state.speed,
            "route":c.id.route, "trip":c.id.trip, "car":c.id.car,
            "frame":n, "time_s":now, "world_m":p.to_array(), "local_m":c.walk.feet().to_array(),
            "eye_m":view.eye.to_array(),"local_eye_m":c.frame.local(view.eye).to_array(),
            "look":view.forward.to_array(),"grip":visual.rail_grip.map_or(0., |p|p.1),
            "seat":c.walk.seat_pose().map_or(0.,|s| s.progress), "seated":c.walk.is_seated(),
            "body":view.body_visible, "rendering":pass,
        }));
    });
    std::fs::write(
        dir.join("journey.json"),
        serde_json::to_vec_pretty(&rows).unwrap(),
    )
    .unwrap();
}
