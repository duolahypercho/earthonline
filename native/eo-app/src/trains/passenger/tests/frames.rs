//! Optional GPU readback at real controller poses. The city and HUD are
//! absent here. Use shared-engine captures for the full play look.
use super::*;
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, wgpu};
use std::path::Path;

const W: u32 = 1920;
const H: u32 = 1080;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

mod movie;

fn color_target(ctx: &GpuContext) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rail passenger"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn frame(
    a: &mut Walk,
    lib: &Library,
    ctx: &GpuContext,
    r: &mut Renderer,
    out: &Path,
    name: &str,
    first: bool,
) {
    let mut view = CameraView {
        eye: DVec3::ZERO,
        forward: DVec3::Z,
        fov_deg: 0.,
        roll: 0.,
        body_visible: false,
    };
    a.passenger.lens(&a.player, first, &mut view);
    assert!(view.fov_deg > 0.);
    let mut cam = crate::play::to_camera(&view, W as f32 / H as f32, 1800.);
    cam.near = 0.045;
    let now = a.passenger.sample_time().unwrap();
    let p = a.player.character.feet();
    let mut agents = vec![];
    a.net.append([p.x, p.z, 0.], now, &mut agents, Some(lib));
    assert!(!agents.is_empty());
    if view.body_visible {
        // Exercise the exact same rig and hand target as interactive play.
        let mut visual = crate::agents::PlayerVisual::default();
        visual.set_rail_passenger(&a.passenger);
        visual.set_bench_sit(a.passenger.seat_pose(), 0.);
        visual.time = now - 0.5;
        let mut body = vec![];
        for _ in 0..30 {
            body.clear();
            visual.instances(lib, &a.player, &a.world, true, FIXED_STEP_S, &mut body);
        }
        let agent = body
            .into_iter()
            .find(|b| b.flags & eo_agents::AGENT_PLAYER != 0)
            .expect("third person capture needs the people set");
        if visual.rail_grip.is_some() {
            assert!(
                !visual.hero_rows.is_empty(),
                "unable to evaluate the standing grip"
            );
        }
        if !visual.hero_rows.is_empty() {
            r.agents
                .get()
                .unwrap()
                .upload_hero_player(&ctx.queue, &visual.hero_rows);
        }
        eprintln!(
            "rail view {name} height={:.3} eye={:.3?} heading={:.3?} grip={:?} riders={}",
            visual.stature(lib),
            view.eye,
            view.forward,
            visual.rail_grip,
            agents.iter().filter(|p| p.steer == -3.).count()
        );
        probe_rail_grip(lib, &agent, &visual.hero_rows, visual.rail_grip);
        agents.push(agent);
    }
    // Both the camera and world are held at the same instant for the
    // comparison. Record that pose on both sides of the velocity history:
    // without a previous pose the renderer extrapolates the train's line
    // speed against a stationary camera, smearing the interior.
    let gpu = r.agents.get().unwrap();
    gpu.upload(&ctx.queue, &agents);
    gpu.upload(&ctx.queue, &agents);
    let color = color_target(ctx);
    let target = color.create_view(&Default::default());
    let attachments = Targets::new(&ctx.device, W, H, FORMAT, 1);
    let mut baseline = vec![];
    let tracing = r.look.options.rail_rt && ctx.ray_query && r.rt_scene_live();
    if tracing && a.passenger.cabin() {
        r.update(&ctx.queue, &cam);
        let whole = (0..60).any(|_| r.rt_prepare());
        let gpu = r.agents.get().unwrap();
        eprintln!(
            "rail trace: whole={whole}, pipeline={}, inside={}",
            gpu.rail_rt_ready(),
            gpu.inside_train(cam.eye)
        );
        assert!(
            gpu.inside_train(cam.eye),
            "passenger optics missed this car"
        );
        assert!(
            gpu.rail_rt_ready(),
            "passenger rays were requested but no pipeline was installed"
        );
    }
    for on in [false, true] {
        let mut opts = r.look.options.clone();
        opts.rail_lighting = on;
        opts.rail_finish = on;
        opts.rail_cinema = on && std::env::var_os("EO_RAIL_CINEMA").is_some();
        opts.rail_rt = on && tracing;
        opts.anamorphic = on;
        r.look.set_options(&ctx.device, opts);
        let frames = if std::env::var_os("EO_RAIL_FRAME_PLAY").is_some() {
            12
        } else {
            4
        };
        for _ in 0..frames {
            crate::bench::draw(ctx, r, &target, None, &attachments.depth, &cam);
        }
        let side = if on { "on" } else { "off" };
        let (rooms, lamps) = r.look.rail_light_counts();
        eprintln!(
            "rail shared {name}-{side}: rooms={rooms} lights={lamps} volumes={} local={}",
            r.look.options.interior_volumes,
            r.look.in_interior_volume(cam.eye.into())
        );
        if r.look.options.interior_volumes && a.passenger.cabin() && r.look.options.rail_cinema {
            assert!(
                rooms > 0 && lamps >= 16 && r.look.in_interior_volume(cam.eye.into()),
                "unlit rail volume"
            );
        } else if !on {
            assert_eq!((rooms, lamps), (0, 0));
        }
        let rgba = crate::bench::read_color(ctx, &color).unwrap();
        let info = crate::trains::passenger::capture::rendering(ctx, r, lib, cam.eye).unwrap();
        if std::env::var_os("EO_RAIL_FRAME_SCANS").is_some() {
            let bindings = &info["material_bindings"];
            assert_eq!(bindings["enabled"], true);
            for set in super::super::capture::RAIL_SCANS {
                assert_eq!(
                    bindings["layers"][set]["resident_px"], 4096,
                    "{set} missing or reduced"
                );
            }
        }
        eprintln!("rail renderer {name}-{side}: {info}");
        std::fs::write(
            out.join(format!("{name}-{side}.json")),
            serde_json::to_vec_pretty(&info).unwrap(),
        )
        .unwrap();
        if on
            && tracing
            && let Some(scene) = r.rt_scene()
        {
            if std::env::var_os("EO_RAIL_FRAME_PLAY").is_some() {
                assert!(
                    info["compact"].is_null(),
                    "unexpected compact fallback {info}"
                );
                assert!(info["reflection_shader"] == true);
                assert!(
                    info["cars_loaded"] == 5
                        && info["cars_loaded"] == info["cars_registered_with_doors"],
                    "incomplete train ray geometry {info}"
                );
                if name == "center" || name == "tunnel" {
                    for key in [
                        "camera_car_has_cabin",
                        "camera_car_has_glazing",
                        "uniform_lighting",
                        "uniform_finish",
                        "uniform_cinema",
                        "uniform_rays",
                        "submitted_traced_glass",
                    ] {
                        assert!(info["submitted_glass"][key] == true, "no {key} in {info}");
                    }
                    assert!(
                        info["clustered"].as_u64().unwrap() > 0,
                        "no clustered car lamps {info}"
                    );
                    assert_eq!(
                        info["clustered_shadow_slots"], 2,
                        "camera bay needs both strip shadows"
                    );
                    assert!(
                        info["track_cells_built"].as_u64().unwrap() > 0,
                        "no fitted track {info}"
                    );
                }
            }
            let s = scene.stats();
            eprintln!(
                "rail TLAS: live={} dynamic={} skinned={} triangles={}",
                scene.live(),
                s.dyn_people,
                s.skin_people,
                s.skin_triangles
            );
            if a.passenger.cabin() {
                assert!(
                    scene.live() && (s.dyn_people > 0 || s.skin_people > 0),
                    "missing passenger geometry in the ray scene"
                );
            }
            if name == "center" && std::env::var_os("EO_RAIL_LENS_PAIR").is_some() {
                let mut compare = r.look.options.clone();
                let saved = compare.clone();
                for effect in ["no-motion", "no-lens"] {
                    compare.sky.motion_blur = false;
                    if effect == "no-lens" {
                        compare.sky.dof = false;
                    }
                    r.look.set_options(&ctx.device, compare.clone());
                    for _ in 0..frames {
                        crate::bench::draw(ctx, r, &target, None, &attachments.depth, &cam);
                    }
                    let plain = crate::bench::read_color(ctx, &color).unwrap();
                    crate::bench::write_png(
                        &out.join(format!("{name}-{effect}.png")),
                        W,
                        H,
                        &plain,
                    )
                    .unwrap();
                }
                r.look.set_options(&ctx.device, saved);
            }
            if name == "center" && std::env::var_os("EO_RAIL_TRACE_PAIR").is_some() {
                let mut compare = r.look.options.clone();
                compare.rail_rt = false;
                r.look.set_options(&ctx.device, compare.clone());
                for _ in 0..frames {
                    crate::bench::draw(ctx, r, &target, None, &attachments.depth, &cam);
                }
                let plain = crate::bench::read_color(ctx, &color).unwrap();
                let status = r
                    .agents
                    .get()
                    .unwrap()
                    .rail_glass_report(ctx, cam.eye)
                    .unwrap();
                assert!(
                    status["submitted_traced_glass"] == false && status["uniform_rays"] == false
                );
                crate::bench::write_png(&out.join("center-no-trace.png"), W, H, &plain).unwrap();
                compare.rail_rt = true;
                r.look.set_options(&ctx.device, compare);
            }
        }
        crate::bench::write_png(&out.join(format!("{name}-{side}.png")), W, H, &rgba).unwrap();
        let (lo, hi) = rgba
            .chunks_exact(4)
            .map(|c| c[1])
            .fold((255, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
        assert!(hi > lo, "empty {name} frame");
        if !on {
            baseline = rgba;
        } else {
            // Metal can fall back to a smaller shader after an interrupted
            // compile. A nonempty frame alone cannot catch lost train lighting.
            let changed = baseline
                .chunks_exact(4)
                .zip(rgba.chunks_exact(4))
                .filter(|(a, b)| a[1].abs_diff(b[1]) > 12)
                .count();
            assert!(
                // The unlit fallback changed up to 10.2% from temporal
                // sampling alone. A station or cabin should relight broadly.
                changed > (W * H / 5) as usize,
                "{name} ignored the rail light switch ({changed} pixels)"
            );
        }
    }
}

// Load only the station and car layers sampled by the agent shader. This
// fixture has no city materials, decal grid, terrain or drivable vehicles.
fn station_scans(ctx: &GpuContext, r: &Renderer) {
    use eo_assets::cc0 as scans;
    use eo_render::cc0;
    let root = scans::root().expect("rail frame scan directory");
    let cache = eo_assets::default_cache_dir();
    assert!(ctx.bc);
    r.cc0.set_options(cc0::RUN_WALLS | cc0::RUN_STREET);
    r.attach_cc0(ctx);
    let mut layers = vec![cc0::LayerInfo::default(); cc0::material_layers()];
    let decals = vec![cc0::LayerInfo::default(); cc0::decal_layers()];
    let mut count = 0;
    for (kind, layer, def) in cc0::all_sets() {
        if !matches!(kind, scans::SetKind::Material)
            || !super::super::capture::RAIL_SCANS.contains(&def.id)
        {
            continue;
        }
        let mut set = scans::load_cached(&root, &def, Some(&cache)).unwrap();
        assert_eq!(set.res, 4096);
        layers[layer as usize] = cc0::LayerInfo::from_set(&set);
        for write in cc0::set_writes(kind, layer, &mut set) {
            r.cc0
                .write(&ctx.queue, write.target, write.offset, write.data.bytes());
        }
        count += 1;
        eprintln!("rail frames: attached {} at {} px", def.id, set.res);
    }
    assert_eq!(
        count, 11,
        "the station, seat and floor scans must all be bound"
    );
    r.cc0_finish(
        &ctx.queue,
        &[[-1., -1., 0., 0.]; cc0::MAT_VEC4],
        &cc0::layer_table(&layers, &decals),
    );
    assert!(r.cc0.is_on());
}

// Run individually with EO_RAIL_FRAMES set to an output directory.
#[test]
fn train_passenger_gpu_frames() {
    let Some(out) = std::env::var_os("EO_RAIL_FRAMES") else {
        return;
    };
    let out = Path::new(&out);
    std::fs::create_dir_all(out).unwrap();
    let paths = eo_data::DataPaths::discover().unwrap();
    let use_play = std::env::var_os("EO_RAIL_FRAME_PLAY").is_some();
    // Match the game's tone curve, contact shadows, material features,
    // depth effects, temporal resolve and lens. No street or sky proxies.
    let play = use_play.then(|| {
        let mut args = vec![
            "--play-look",
            "--rail-cinema",
            "--subway",
            "--rail-lighting",
            "--people-capsules",
            "--people-depth-contact",
            "--cc0-res",
            "4096",
            "--source-lighting",
            "--light-shadow-moving",
        ];
        if std::env::var_os("EO_RAIL_FULL_RT").is_some() {
            args.extend([
                "--rt-gi",
                "--rt-reflect",
                "--rt-shadows",
                "--rt-underground",
                "--rt-emissive-bounce",
            ]);
        }
        crate::parse_args_from(&args.into_iter().map(String::from).collect::<Vec<_>>()).unwrap()
    });
    let mut lib = Library::load_opts(
        &paths.repo_root,
        Some(&eo_assets::default_cache_dir()),
        &eo_agents::library::PeopleSource::from_env(),
        eo_agents::library::CookOptions {
            lounge_motions: true,
            rich_motions: true,
            more_idles: true,
            steady_heads: true,
            realistic_gait: true,
            handheld_props: true,
            // Cook the same close faces (including subdivision) as this
            // profile uses in play. An isolated test gets no city feeder.
            hd_head: play.as_ref().is_some_and(|a| a.npc.hd_head),
            hd_head_2k: play
                .as_ref()
                .is_some_and(|a| a.npc.hd_head && a.quality == crate::quality::Quality::Hyper),
            morphs: play.as_ref().is_some_and(|a| a.npc.morphs),
            hero_cast: play.as_ref().is_some_and(|a| a.npc.hero_cast),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        lib.meta
            .motion
            .pick_loop(eo_agents::motion::Family::SitBench, "rail-frame")
            .is_some(),
        "rail captures require the seated motion set"
    );
    let cinema = std::env::var_os("EO_RAIL_CINEMA").is_some();
    let mut a = Walk::new();
    if cinema {
        eprintln!(
            "rail cast: {} people, {} close heads, {} hero models",
            lib.meta.people_models.len(),
            lib.meta
                .hero_models
                .iter()
                .filter(|m| m.hd_head_layer != u32::MAX)
                .count(),
            lib.meta.hero_models.len()
        );
        crate::trains::select_jacket(&mut lib);
    }
    let actor = crate::agents::PlayerVisual::default();
    a.passenger.set_actor_height(actor.stature(&lib));
    eprintln!(
        "rail actor {} at {:.3}m",
        lib.meta.model_names[lib.meta.player_model as usize],
        actor.stature(&lib)
    );
    if eo_render::agents::people_capsules() {
        eo_agents::people::add_capsule_anchors(&mut lib);
    } else {
        eo_agents::people::add_contact_anchors(&mut lib);
    }
    if std::env::var_os("EO_RAIL_HERO_MOTION").is_some() {
        assert!(
            lib.install_hero_locomotion(Some(&eo_assets::default_cache_dir()))
                .unwrap(),
            "no hero locomotion set"
        );
    } else {
        assert!(lib.install_player_live_rig().unwrap(), "no live player rig");
    }
    let subway = eo_landmarks::features::subway();
    eo_landmarks::features::set_subway(true);
    // Optional reversible geometry test. Both revisions pass the normal
    // fleet hash check and share the same player, skins, traffic and route.
    let previous = std::env::var_os("EO_RAIL_COMPARE_ROOT").map(|dir| {
        let mut other = lib.clone();
        let path = Path::new(&dir).join("public/assets/trains");
        let files = std::fs::read_dir(path)
            .unwrap()
            .map(|f| f.unwrap().path())
            .filter_map(|file| {
                let key = format!("public/assets/trains/{}", file.file_name()?.to_str()?);
                rail::is_fleet_file(&key).then_some((key, file))
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        assert!(files.contains_key(rail::PROVENANCE));
        let net = network_with_files(&mut other, &files);
        (other, net)
    });
    a.net = network_with(&mut lib);
    eo_landmarks::features::set_subway(subway);
    let scans = std::env::var_os("EO_RAIL_FRAME_SCANS").is_some();
    let old_station = eo_render::cc0::station_sets_on();
    if scans {
        eo_render::cc0::set_station_sets(true);
        eo_render::cc0::set_vehicle_scans(true);
    }
    if let Some(args) = play.as_ref() {
        let look = &args.look;
        let mut features = eo_render::look::ShaderFeatures::of(look, false, false, false);
        // The full city sets this when building its models. Without the
        // source switch the daytime shadow gather skips indoor-only lamps.
        features.source_lighting = args
            .light
            .effective()
            .has(eo_ui::light_switches::SOURCE_LIGHTING);
        eo_render::look::set_shader_features(features);
        eprintln!(
            "rail effects: taa={} ao={} bloom={} camera={} anamorphic={} ssr={} brushed={} cinematic={} capsules={} depth={}",
            look.sky.taa,
            look.ao,
            look.sky.bloom,
            look.sky.cine_camera,
            look.anamorphic,
            look.sky.screen_reflect,
            look.brushed_metal,
            look.cinematic_shaders,
            eo_render::agents::people_capsules(),
            eo_render::agents::people_depth_contact()
        );
    }
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)
        .expect("a GPU adapter is required");
    // Renderer::from_parts needs an object. Keep its bounds below the railway.
    let vertices = [[0., -500., 0.], [1., -500., 0.], [0., -500., 1.]].map(|pos| Vertex {
        pos,
        normal: 0,
        color: 0xff808080,
    });
    let object = GpuObject::new(
        ObjectKind::Terrain,
        [0., -500., 0.],
        [1., -500., 1.],
        0,
        3,
        0,
    );
    let mut r = Renderer::from_parts(&ctx, &vertices, &[0, 1, 2], &[object], FORMAT, 1).unwrap();
    eprintln!("rail adapter: ray query={}", ctx.ray_query);
    if let Some(args) = play {
        r.look.set_options(&ctx.device, args.look);
    }
    r.attach_agents(&ctx, &lib).unwrap();
    if r.look.options.rail_cinema {
        a.net.install_station_lighting(&lib, &ctx.queue, &r);
    }
    if scans {
        station_scans(&ctx, &r);
    }
    r.look.set_time_of_day(13.);
    let mut comparison = previous.map(|(other, net)| {
        assert_eq!(lib.meta.model_names, other.meta.model_names);
        assert_ne!(
            lib.indices.len(),
            other.indices.len(),
            "expected two distinct fleets"
        );
        let gpu = r.agents_set(&ctx, &other, 0).unwrap();
        (other, net, gpu, eo_render::rt_scene::RailSwap::default())
    });
    if cinema {
        for (name, z, across, ahead) in [("center", 0., 48, 27), ("tunnel", -7.202, 33, 9)] {
            if std::env::var_os("EO_RAIL_SINGLE").is_some() && z != 0. {
                continue;
            }
            a.passenger = Journey::new(None, true);
            a.passenger.set_actor_height(actor.stature(&lib));
            a.time = 4.;
            let (id, start) = a.net.initial("BART", a.time).unwrap();
            a.player
                .character
                .stand_at(start.world(DVec3::new(2.1, 0.9906, z)));
            a.player.pitch = 0.;
            while a.net.boardable(a.time, a.player.character.feet()).is_none() {
                a.time += FIXED_STEP_S;
                assert!(a.time < 16., "no boarding interval");
            }
            a.run(41, DVec3::ZERO, true);
            assert_eq!(a.passenger.ticket(), Some(id));
            a.run(across, DVec3::NEG_X, false);
            a.run(ahead, DVec3::Z, false);
            let mut previous = a.player.character.feet();
            while a.time < 42. {
                a.run(1, DVec3::ZERO, false);
                let next = a.player.character.feet();
                assert!(previous.distance(next) < 0.60);
                previous = next;
            }
            assert!(
                a.passenger.rail_grip().is_some(),
                "missed {name} post at {:?}",
                a.passenger.cabin.as_ref().unwrap().walk.feet()
            );
            if name == "center"
                && let Some((old, net, gpu, side)) = &mut comparison
            {
                for _ in 0..2 {
                    r.swap_rail_agents(gpu, side).unwrap();
                    std::mem::swap(&mut a.net, net);
                }
                r.swap_rail_agents(gpu, side).unwrap();
                std::mem::swap(&mut a.net, net);
                frame(&mut a, old, &ctx, &mut r, out, "previous", false);
                r.swap_rail_agents(gpu, side).unwrap();
                std::mem::swap(&mut a.net, net);
            }
            frame(&mut a, &lib, &ctx, &mut r, out, name, false);
            if name == "center" && std::env::var_os("EO_RAIL_MOVIE").is_some() {
                movie::record(&mut a, &lib, &ctx, &r, out);
            } else if name == "center" && std::env::var_os("EO_RAIL_WALK_PROBE").is_some() {
                probe_rail_walk(&mut a, &lib);
            }
        }
        a.passenger = Journey::new(None, true);
        a.passenger.set_actor_height(actor.stature(&lib));
    }
    if std::env::var_os("EO_RAIL_SINGLE").is_none() && std::env::var_os("EO_RAIL_ANGLES").is_none()
    {
        let route = a
            .net
            .lines
            .iter()
            .position(|l| l.r.line == "BART" && l.r.direction == 0)
            .unwrap();
        let line = &a.net.lines[route];
        let stop = line
            .r
            .stops
            .iter()
            .position(|s| s.name == "16th Street Mission")
            .unwrap();
        let (arrival, departure) = line.service.call_times(0, stop).unwrap();
        a.time = arrival + 3.;
        assert!(
            a.passenger
                .start_platform(&a.net, route, stop, &mut a.player)
        );
        a.run(1, DVec3::ZERO, false);
        let facing = a.player.yaw;
        a.player.yaw += 1.2;
        frame(&mut a, &lib, &ctx, &mut r, out, "platform", true);
        a.player.yaw = facing;
        // Alighting passengers have right of way.
        while a.net.boardable(a.time, a.player.character.feet()).is_none() {
            assert!(a.time < departure - 1., "door remained blocked");
            a.run(1, DVec3::ZERO, false);
        }
        a.run(42, DVec3::ZERO, true);
        let x = a.passenger.cabin.as_ref().unwrap().walk.feet().x;
        a.run(
            (x.abs() / 1.48 * 60.).round() as usize,
            DVec3::NEG_X * x.signum(),
            false,
        );
        a.run(91, DVec3::Z, false);
        frame(&mut a, &lib, &ctx, &mut r, out, "aisle", true);
        frame(&mut a, &lib, &ctx, &mut r, out, "third", false);
        // Search both sides, respecting the same seat reservations as the player.
        'aisle: for _ in 0..10 {
            for side in [DVec3::X, DVec3::NEG_X] {
                a.player.yaw = a.passenger.cabin.as_ref().unwrap().frame.heading() + yaw(side);
                a.run(1, DVec3::ZERO, false);
                let c = a.passenger.cabin.as_ref().unwrap();
                if c.walk.can_sit(&c.occupied) {
                    break 'aisle;
                }
            }
            a.run(12, DVec3::Z, false);
        }
        a.run(160, DVec3::ZERO, true);
        assert!(matches!(a.passenger.seat_pose(), PlayerBenchPose::Seated));
        while a.time < departure + 12. {
            a.run(1, DVec3::ZERO, false);
        }
        frame(&mut a, &lib, &ctx, &mut r, out, "seated", true);
    }
    if scans {
        eo_render::cc0::set_station_sets(old_station);
        eo_render::cc0::set_vehicle_scans(false);
    }
}
