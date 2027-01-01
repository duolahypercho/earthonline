//! Opt-in real play renderer, offscreen. Pass the preview arguments after
//! libtest's second -- so the switches read directly by the renderer see
//! exactly the same command line. Run the same case with --no-city-glass
//! before --play for the general-pipeline fallback. No window or game loop.
use super::*;
use anyhow::ensure;

const W: u32 = 512;
const H: u32 = 384;

fn launch() -> Result<Option<(Args, PlayOpts)>> {
    let raw: Vec<_> = std::env::args().skip_while(|a| a != "--play").collect();
    if raw.is_empty() {
        eprintln!("requires isolated play flags and a local Canberra package");
        return Ok(None);
    }
    let mut raw = startup_args(raw, local_drive_enabled);
    apply_population_default(&mut raw);
    let (args, opts, _) = prepare_play(&raw)?;
    ensure!(opts.planet.enabled(crate::fly::enabled()) && opts.planet.package.is_some());
    ensure!(args.geometry == crate::cluster_scene::Geometry::Virtual);
    ensure!(
        crate::last_switch("nanite-pages") == Some(true)
            && crate::last_switch("nanite-lod") == Some(true)
    );
    ensure!(
        args.look.lighting.rt_gi && args.look.lighting.rt_reflect && eo_render::rt_match::enabled()
    );
    ensure!(
        args.props2.photoreal_trees
            && args.props2.fig_assembly
            && args.props2.fig_trace
            && args.props2.fig_visible_normals
    );
    ensure!(
        args.msaa == 1 && eo_render::CityClasses::wanted() && eo_render::VolumeClasses::wanted()
    );
    Ok(Some((args, opts)))
}

/// Exercise the normal play parser, including switches read through std::env::args,
/// in a fresh process. Never start a window, GPU or the full city here.
#[test]
fn planet_package_play_startup() -> Result<()> {
    let raw: Vec<_> = std::env::args().skip_while(|a| a != "--").skip(1).collect();
    if raw.iter().any(|a| a == "--play") {
        eo_builtin::install();
        crate::groundscale_flags()?;
        crate::roofs_flags();
        let mut raw = startup_args(raw, local_drive_enabled);
        enable_local_finishes(&mut raw);
        let mut raw = crate::measured::world_args(raw);
        apply_population_default(&mut raw);
        let (_, opts, _) = prepare_play(&raw)?;
        ensure!(opts.planet.enabled(crate::fly::enabled()));
        ensure!(opts.planet.lumen && opts.planet.clusters && opts.planet.footways);
        eo_data::roof_colours::install(&eo_data::DataPaths::discover()?.repo_root)
            .context("city roof survey was not installed")?;
        let city_profile = || [
            eo_kit::side_walls::on(),
            eo_kit::roof_measured::true_roofs(),
            eo_kit::elevation::smooth_doors(),
        ];
        let expected = ["side-walls", "true-roofs", "smooth-doors"]
            .map(|name| crate::last_switch_in(&raw, name).unwrap_or(false));
        assert_eq!(city_profile(), expected);
        crate::planet::tests::check_startup_package(&opts.planet)?;
        assert_eq!(city_profile(), expected, "the regional cook changed city settings");
        return Ok(());
    }

    crate::planet::tests::with_canberra_recipe("startup", true, |path| {
        let raw = [
            "--play", "--planet", "--planet-at", "-35.2785718,149.1181677,806",
            "--switch-report", "--devlogs", "--play-look", "--quality", "medium",
            "--msaa", "1", "--no-metalfx", "--no-smooth-time", "--planet-clusters",
            "--planet-package", path.to_str().context("package path")?,
            "--planet-surface-detail", "--planet-footways", "--planet-lumen", "--rt-gi",
            "--lumen-screen-probes", "--lumen-surface-cache", "--surface-lighting",
            "--no-photoreal", "--no-sharc", "--no-restir-di", "--no-path-trace",
        ]
        .map(String::from);
        let line = crate::measured::launch_line(&raw, || false).context("missing play defaults")?;
        // These host switches are latched for the process lifetime. Keep the
        // package unchanged across all three starts, including the return.
        let finishes = ["--side-walls", "--true-roofs", "--smooth-doors"];
        for (phase, extra) in [("before", &[][..]), ("city", &finishes[..]), ("after", &[][..])] {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "play::planet_draw::planet_package_play_startup",
                    "--test-threads=1", "--nocapture", "--"])
                .args(&line)
                .args(extra)
                .output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            ensure!(
                output.status.success() && stdout.contains("1 passed; 0 failed"),
                "regional startup ({phase}): {stdout}\n{}", String::from_utf8_lossy(&output.stderr)
            );
        }
        Ok(())
    })
}

#[test]
fn combined_play_options() -> Result<()> {
    if let Some((args, opts)) = launch()? {
        let path = opts.planet.package.unwrap();
        let pkg =
            eo_assets::region::Package::open(&eo_data::DataPaths::discover()?.repo_root, &path)?;
        ensure!(pkg.osm.is_some() && args.kit_detail);
        eprintln!(
            "combined play arguments validated, split requested {}",
            eo_render::CityGlass::wanted()
        );
    }
    Ok(())
}

/// Exercise the full High launch tuple in an isolated test process. This
/// checks parser dependencies and the local package references before a
/// shared preview. It provides no evidence about rendered pixels.
#[test]
fn combined_high_launch_contract() -> Result<()> {
    verify_high_route(false)
}

#[test]
fn combined_high_graded_launch_contract() -> Result<()> {
    verify_high_route(true)
}

fn verify_high_route(graded: bool) -> Result<()> {
    let Some((args, opts)) = launch()? else {
        return Ok(());
    };
    let raw: Vec<_> = std::env::args().skip_while(|a| a != "--play").collect();
    let repo = eo_data::DataPaths::discover()?.repo_root;
    let agent = args.npc.hero_features();
    let look = &args.look;
    let lighting = &look.lighting;
    ensure!(
        args.quality == crate::quality::Quality::High
            && (args.width, args.height) == (1920, 1080)
            && look.sky.drs_target_fps == 0.0
    );
    for (member, requested) in args.lighting_launch.lumen.members() {
        ensure!(requested, "{member} is missing from the launch");
    }
    ensure!(look.rt_shadows && look.virtual_shadow_maps && look.vsm_compact_receivers);
    if raw.iter().any(|s| s == "--rt-wind-leaf-shadows") {
        let compiled = eo_render::look::ShaderFeatures::of(look, false, false, false);
        ensure!(look.rt_leaf_shadows && compiled.rt_wind_leaf_shadows);
    }
    ensure!(lighting.light_shadows > 0 && lighting.headlight_shadows > 0);
    ensure!(look.light_field && look.radiance_cache && look.dynamic_lighting);
    ensure!(look.rt_refine && look.rt_local_lights && lighting.ambient_volume > 0);
    ensure!(look.water_features & eo_render::water::FEAT_WATER_GI != 0);
    ensure!(args.supermarket && look.interior_pbr && look.interior_volumes);
    ensure!(crate::last_switch("nanite-city") == Some(true));
    ensure!(crate::groves_requested(&args, &raw));
    ensure!(eo_kit::pcg::city_infill_enabled());
    use eo_render::pbr_pipeline as p;
    ensure!(p::virtual_texturing() && p::vt_city() && !p::texture_stream());
    ensure!(p::vt_expanded_sources() == crate::last_switch_in(&raw, "vt-expanded-sources").unwrap_or(false));
    ensure!(p::vt_split_feedback() && p::periodic_road_detail());
    ensure!(p::metahuman_trace_pose() && eo_render::rt_match::skin());
    ensure!(agent.live_pose && agent.morphs && agent.eyes && agent.hd_head && agent.sss);
    ensure!(agent.strand_hair && agent.strand_depth_order && agent.inset_shadows);
    args.metahuman_actor.as_ref().context("no cast")?.checked_root(&repo)?;
    let fit = args.metahuman_fit.as_ref().context("no fit")?.fit_root(&repo)?;
    ensure!(fit.is_dir(), "missing fit {}", fit.display());
    if let Some(source) = &args.metahuman_crowd {
        source.crowd_root(&repo).context("missing fitted crowd")?;
    }
    let route = &opts.planet;
    ensure!(route.lumen && route.surface_detail && !route.package_off);
    ensure!(!route.more_packages.is_empty());
    ensure!(route.cover == crate::last_switch_in(&raw, "planet-cover").unwrap_or(false));
    ensure!(route.parking == crate::last_switch_in(&raw, "planet-parking").unwrap_or(false));
    ensure!(route.turf == crate::last_switch_in(&raw, "planet-turf").unwrap_or(false));
    ensure!(!route.turf || route.surveyed_turf(), "turf requires detail, footways and road coverage");
    if let Some(on) = crate::last_switch_in(&raw, "planet-footways") {
        ensure!(route.footways == on);
    }
    if let Some(on) = crate::last_switch_in(&raw, "planet-furniture") {
        ensure!(route.furniture == on);
    }
    if graded {
        ensure!(route.footways && route.furniture);
        ensure!(crate::grove_transmission_requested(&args, &raw));
        ensure!(args.npc.carry_grip && args.npc.props);
    }
    let mut furniture_pinned = false;
    let mut parking_lots = 0;
    for path in route.package.iter().chain(&route.more_packages) {
        let source = eo_assets::region::Package::open(&repo, path)?.osm.context("no regional survey")?;
        furniture_pinned |= source.furniture_sha256.is_some();
        if route.parking {
            parking_lots += crate::planet::surveyed_lots(path, &source)?;
        }
        if graded {
            ensure!(source.graded_roofs.is_some(), "missing terrain bounds in {}", path.display());
            ensure!(source.furniture_sha256.is_some(), "unverified bench recipe in {}", path.display());
        }
        ensure!(source.neighborhood, "missing neighborhood cook in {}", path.display());
        ensure!(!(route.footways || route.cover) || source.footways, "missing footway cook in {}", path.display());
    }
    ensure!(!route.furniture || furniture_pinned, "no package with a furniture cook");
    ensure!(!route.parking || parking_lots > 0, "no verified parking surveys on this route");
    eprintln!("High launch parsed, {} regional packages", route.more_packages.len() + 1);
    Ok(())
}

// Play transfers the index and vertex streams to the renderer. The culling
// bounds persist, so point both comparison frames at a large admitted parent
// that is independent of the model streamer if one is available.
fn survey_camera(
    scene: &eo_render::scene::Scene,
    slots: &[[u32; 4]],
    aspect: f32,
) -> Result<Camera> {
    use eo_render::scene::{LOD_ALWAYS, LOD_LANDMARK_NEAR};
    let (id, o) = slots
        .iter()
        .map(|slot| (slot[0], &scene.objects[slot[0] as usize]))
        .max_by_key(|(_, o)| {
            let size = Vec3::from(o.max) - Vec3::from(o.min);
            (
                matches!(o.lod_role, LOD_ALWAYS | LOD_LANDMARK_NEAR),
                (size.x * size.y).to_bits(),
            )
        })
        .context("empty Nanite slot table")?;
    let size = Vec3::from(o.max) - Vec3::from(o.min);
    let center = (Vec3::from(o.min) + Vec3::from(o.max)) * 0.5;
    let eye = Vec3::new(
        center.x,
        center.y,
        o.max[2] + 1.3 * size.x.max(size.y).max(1.),
    );
    eprintln!(
        "target SF object {id} role {} eye {eye:?} bounds {:?}..{:?}",
        o.lod_role, o.min, o.max
    );
    Ok(Camera {
        fov_y_deg: 52.,
        ..Camera::new(eye, 0., 0., aspect)
    })
}

fn play_context(args: &Args) -> Result<GpuContext> {
    let gpu = GpuOptions {
        indirect_validation: args.indirect_validation,
        force_no_indirect_count: args.no_indirect_count,
        force_no_count_emulation: args.no_count_emulation,
        bounded_draws: args.bounded_draws,
        ..Default::default()
    };
    GpuContext::new(GpuContext::create_instance(&gpu), None, gpu)
}

// WGSL validation cannot catch a platform compiler rejecting the car
// receiver. Use the actual people split, city lighting and materials.
#[test]
fn combined_high_agent_pipelines() -> Result<()> {
    let _guard = world_lock();
    let Some((args, _)) = launch()? else {
        return Ok(());
    };
    ensure!(args.quality == crate::quality::Quality::High && args.agents);
    ensure!(crate::last_switch("car-split") == Some(true));
    let mut world = load_world(&args)?;
    let [x, z] = crate::bench::spawn();
    let focus = [x as f64, z as f64, 0.0];
    let mut agents = crate::agents::AgentRuntime::start(&world, &args, focus);
    let ctx = play_context(&args)?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let (renderer, _) = make_renderer(&ctx, &mut world, &args, format, false)?;
    let features = eo_render::look::shader_features();
    ensure!(features.car_finish && features.car_rt && features.restir_di);
    ensure!(features.virtual_shadow_maps && features.rt_shadows && features.rt_reflect);
    let scopes = [
        wgpu::ErrorFilter::OutOfMemory,
        wgpu::ErrorFilter::Internal,
        wgpu::ErrorFilter::Validation,
    ]
    .map(|filter| ctx.device.push_error_scope(filter));
    let ready = agents.wait_ready(&ctx, &renderer, focus, 60.0);
    let errors = scopes
        .into_iter()
        .rev()
        .filter_map(|s| pollster::block_on(s.pop()))
        .collect::<Vec<_>>();
    ensure!(errors.is_empty(), "agent attachment: {errors:?}");
    ensure!(ready && !agents.startup_failed(), "agent attachment failed");
    let gpu = renderer.agents.get().context("agent renderer missing")?;
    ensure!(gpu.compact_pipeline_reason().is_none(), "compact agent substitution");
    ensure!(gpu.car_receiver_ready(), "missing opaque receiver");
    Ok(())
}

#[test]
fn combined_play_reentry() -> Result<()> {
    play_reentry(false)
}

/// The graded neighborhood has seven additional material groups on the
/// same four buildings. Exercise both packages with the same GPU checks.
#[test]
fn combined_graded_play_reentry() -> Result<()> {
    play_reentry(true)
}

fn play_reentry(graded: bool) -> Result<()> {
    let _guard = world_lock();
    let Some((args, opts)) = launch()? else {
        return Ok(());
    };
    let mut world = load_world(&args)?;
    let terrain = Arc::new(eo_farshore::planet::terrain(
        &world.paths,
        world.farshore.clone(),
    )?);
    let mut fly = crate::fly::FlyMode::default();
    let flight = crate::planet::Flight::in_world(&opts.planet, terrain, &mut world, &mut fly)?;
    let aspect = W as f32 / H as f32;
    let (remote, scene, space) = flight
        .view(&fly, aspect)
        .context("missing regional scene")?;
    let objects = &scene.buildings.objects;
    let glass = objects
        .iter()
        .filter(|o| eo_render::kit::is_glass_part(o))
        .count();
    if graded {
        let package = opts.planet.package.as_deref().context("graded package")?;
        let pkg = eo_assets::region::Package::open(
            &eo_data::DataPaths::discover()?.repo_root, package,
        )?;
        let source = pkg.osm.as_ref().context("missing graded OSM package")?;
        let revision = pkg.revision.iter().map(|b| format!("{b:02x}")).collect::<String>();
        ensure!(flight.live_status(&fly)["package_revision"].as_str() == Some(revision.as_str()));
        for (index, (placement, _)) in scene.objects.iter().enumerate() {
            ensure!(pkg.members(placement.owner()).any(|id| id == &placement.object));
            ensure!(scene.objects[..index].iter().all(|(p, _)| p.object != placement.object));
        }
        ensure!(source.neighborhood && source.graded_roofs.is_some() && source.footways);
        ensure!(scene.objects.len() == 4 && scene.surveyed_paths().len() == 10);
        ensure!(objects.len() == 29 && glass == 4 && !space,
            "graded groups={} glass={glass} space={space}", objects.len());
    } else {
        ensure!(objects.len() == 22 && glass == 4 && !space);
    }
    let ctx = play_context(&args)?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let (mut r, _) = make_renderer(&ctx, &mut world, &args, format, false)?;
    ensure!(
        ctx.compaction() && !ctx.bounded_draws && r.rt_gi().is_some() && r.rt_reflect().is_some()
    );
    let split = eo_render::city_glass_active();
    ensure!(
        split == eo_render::CityGlass::wanted(),
        "unexpected glass pipeline"
    );
    let clusters = r.cluster_draw.as_ref().context("no clustered city")?;
    let stats = clusters.stats();
    ensure!(stats.shared_geometry && stats.page_report.applied && stats.page_report.nanite_lod);
    ensure!(
        clusters.material_visibility_active() == Some(false),
        "missing ownership layout at startup"
    );

    let targets = Targets::new(&ctx.device, W, H, format, 1);
    let extent = wgpu::Extent3d {
        width: W,
        height: H,
        depth_or_array_layers: 1,
    };
    let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("combined planet play"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output = color.create_view(&Default::default());
    let pixels_bytes = u64::from(W * H * 4);
    let city_bytes = r.counter_buffer().size();
    let read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("combined planet readback"),
        size: pixels_bytes + city_bytes + 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let [x, z] = crate::bench::spawn();
    let mut city = Camera::new(Vec3::new(x, 125., z + 95.), 0., -0.85, aspect);
    let y = world.elevation.ground(x as f64, z as f64) as f32 + crate::bench::EYE_HEIGHT_M;
    let street = Camera::new(Vec3::new(x, y, z), 0., -0.35, aspect);
    let mut sf = None;
    let mut sf_casters = false;
    let mut views = vec![
        ("first", true, 0),
        ("locate", false, 0),
        ("sf", false, 0),
        ("region", true, 0),
        ("region-still", true, 0),
        ("return", false, 0),
    ];
    if args.look.virtual_shadow_maps {
        // The survey target may be hundreds of metres away. Use the same
        // street eye on both sides of a second cut for the 18 m receiver pass.
        // First depth votes, then page draws, then their mapped depth receipt.
        views.extend((1..=3).map(|frame| ("street", false, frame)));
        views.push(("street-region", true, 0));
        views.extend((1..=3).map(|frame| ("street-return", false, frame)));
    }
    for (label, regional, street_frame) in views {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let before = r.cluster_draw.as_ref().unwrap().stats();
        r.set_planet(&ctx, regional.then_some(scene), false);
        let lighting = (graded && regional).then(|| r.planet_lighting_status()).flatten();
        let camera = if regional {
            &remote
        } else if street_frame > 0 {
            &street
        } else {
            &city
        };
        r.update(&ctx.queue, camera);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &output, None, &targets.depth, None);
        let draw = r.cluster_draw.as_ref().unwrap();
        assert_eq!(
            draw.material_visibility_active(),
            Some(!regional),
            "{label}"
        );
        enc.copy_texture_to_buffer(
            color.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(W * 4),
                    rows_per_image: Some(H),
                },
            },
            extent,
        );
        enc.copy_buffer_to_buffer(r.counter_buffer(), 0, &read, pixels_bytes, city_bytes);
        enc.copy_buffer_to_buffer(
            r.look.shadow_counter_buffer(),
            0,
            &read,
            pixels_bytes + city_bytes,
            4,
        );
        ctx.queue.submit([enc.finish()]);
        if let Some(error) = pollster::block_on(scope.pop()) {
            anyhow::bail!("{label}: {error}");
        }
        let bytes = eo_render::read_mapped(&ctx, &read)?;
        if graded && regional {
            let prior = lighting.context("missing regional lighting before draw")?;
            let current = r.planet_lighting_status().context("missing regional lighting after draw")?;
            ensure!(current["live"] == true);
            ensure!(current["opaque_submissions"].as_u64().context("after")?
                == prior["opaque_submissions"].as_u64().context("before")? + 1);
            for pass in ["screen_probes", "reflections"] {
                let count = |v: &serde_json::Value| v["submissions_since_attach"][pass].as_u64();
                ensure!(count(&current).context("missing pass")? > count(&prior).context("before")?,
                    "{label}: no {pass} on graded terrain");
            }
        }
        let (rgba, counts) = bytes.split_at(pixels_bytes as usize);
        let (city_counts, c0) = counts.split_at(city_bytes as usize);
        let casters = u32::from_le_bytes(c0.try_into().unwrap());
        let mask = r.look.encoded_shadow_mask();
        if regional {
            // Even a still capture while parked must leave the last real
            // camera's in-flight demand for the returning SF view.
            draw.capture_feedback(&ctx);
            let after = draw.stats();
            ensure!(
                after.submitted_serial == before.submitted_serial
                    && after.consumed_serial == before.consumed_serial
                    && after.missed_copies == before.missed_copies
                    && after.kit_switches == before.kit_switches
                    && after.uploaded_bytes == before.uploaded_bytes
                    && after.evicted_pages == before.evicted_pages
                    && after.resident_pages == before.resident_pages,
                "{label} advanced the parked city stream"
            );
            ensure!(city_counts.iter().all(|&b| b == 0) && mask == 0 && casters == 0);
            ensure!(r.virtual_shadow_stats()["active"] == false);
            ensure!(draw.visibility().is_none() && draw.snapshot().is_empty());
            ensure!(after.visible == 0 && after.nanite.shading_triangles == 0);
        } else {
            let after = draw.stats();
            ensure!(after.submitted_serial == before.submitted_serial + 1);
            ensure!(after.consumed_serial == before.submitted_serial);
            if label == "sf" {
                sf_casters = mask & 1 != 0 && casters > 0;
            } else if label == "return" && sf_casters {
                ensure!(mask & 1 != 0 && casters > 0, "lost SF near casters on return");
            }
        }
        let pixels = rgba.chunks_exact(4).filter(|c| c[..3] != [0; 3]).count();
        ensure!(pixels > 100, "empty {label}");
        eprintln!(
            "{label}: filtered={} split={split} nonblack={pixels} regional_groups={} glass={}",
            !regional,
            if regional { objects.len() } else { 0 },
            if regional { glass } else { 0 }
        );
        if street_frame > 0 {
            ensure!(mask & 1 != 0 && casters > 0, "{label} frame {street_frame}: no C0 casters");
            let pages = r.virtual_shadow_stats();
            if street_frame == 1 && label == "street-return" {
                ensure!(pages["feedback_age"].is_null(), "pre-cut votes survived: {pages}");
            }
            if street_frame == 3 {
                let depth = &pages["depth_samples"];
                ensure!(
                    pages["active"] == true
                        && pages["feedback_age"].as_u64() == Some(1)
                        && pages["receivers"].as_u64().unwrap_or(0) > 0
                        && pages["covered"].as_u64().unwrap_or(0) > 0
                        && depth["mapped"].as_u64().unwrap_or(0) > 0
                        && depth["static_depth"].as_u64().unwrap_or(0) > 0,
                    "{label}: missing mapped SF sun receivers: {pages}"
                );
                eprintln!("{label}: C0 casters={casters} virtual shadows={pages}");
            }
        } else if !regional {
            let view = draw.visibility().context("SF has no visibility output")?;
            if label == "locate" {
                city = survey_camera(&world.scene, &view.slots, aspect)?;
                continue;
            }
            let copy = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("city visibility readback"),
                size: view.pixels.size(),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&view.pixels, 0, &copy, 0, copy.size());
            ctx.queue.submit([enc.finish()]);
            let bytes = eo_render::read_mapped(&ctx, &copy)?;
            let ids: Vec<_> = bytemuck::cast_slice::<u8, [u32; 2]>(&bytes)
                .iter()
                .map(|p| view.decode(*p).map(|(slot, _, _)| (slot[0], slot[1])))
                .collect();
            let hits = ids.iter().filter(|id| id.is_some()).count();
            ensure!(hits > 0, "no SF page hits");
            eprintln!("{label}: {hits} SF page hits");
            if let Some(old) = sf.replace(ids) {
                let same = old
                    .iter()
                    .zip(sf.as_ref().unwrap())
                    .filter(|(a, b)| a.is_some() && a == b)
                    .count();
                ensure!(same > 0, "no overlapping SF owner and material on return");
                eprintln!("{same} SF hits retain the same owner and material after reentry");
            }
        }
    }
    Ok(())
}
