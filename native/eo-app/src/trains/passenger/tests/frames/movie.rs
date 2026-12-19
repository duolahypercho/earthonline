//! Continuous gameplay input, advancing two simulation steps per recorded frame.
//! Reuse the play camera, motion history, light lists and uploaded hero palette.
use super::*;

fn frames(a: &mut Walk, mut capture: impl FnMut(&mut Walk, usize)) {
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
        if step % 2 == 0 {
            capture(a, step / 2);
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
    frames(a, |a, n| {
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
        rows.push(serde_json::json!({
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
