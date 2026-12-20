//! The ordinary flight cut and raster targets, with regional illumination
//! enabled. Debug IDs use a different attachment layout and cannot prove
//! that opaque regional pixels reached a ray dispatch.
use super::*;
use eo_render::{look, radiance_cache, rt_gi, rt_reflect, rt_scene};

#[path = "surface_gpu.rs"]
mod surface_gpu;

#[derive(Clone, Copy)]
enum Check<'a> {
    Comparison,
    Flight,
    Surface(&'a Path),
}

struct RayRequest(bool);
impl Drop for RayRequest {
    fn drop(&mut self) {
        rt_scene::set_wanted(self.0);
    }
}

#[test]
fn planet_lumen_registered_surface_and_retirement() -> Result<()> {
    check_lighting(Check::Comparison)
}

#[test]
fn planet_lumen_one_flight_across_registered_packages() -> Result<()> {
    check_lighting(Check::Flight)
}

fn check_lighting(test: Check<'_>) -> Result<()> {
    let surface = matches!(test, Check::Surface(_));
    let campus = std::env::var_os("EO_PLANET_CANBERRA");
    let berlin = std::env::var_os("EO_PLANET_BERLIN").map(PathBuf::from);
    if !surface && (campus.is_none() || berlin.is_none()) {
        eprintln!("SKIP optional Canberra and Berlin package pair absent");
        return Ok(());
    }
    let campus =
        campus.context("set EO_PLANET_CANBERRA for the isolated regional material check")?;
    let _ray_request = RayRequest(rt_scene::wanted());
    rt_scene::set_wanted(true);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    if !ctx.ray_query {
        anyhow::ensure!(
            !surface,
            "native ray queries required for the regional material check"
        );
        eprintln!("SKIP no native ray queries");
        return Ok(());
    }
    let features = look::ShaderFeatures {
        rt_gi: true,
        rt_reflect: true,
        rt_shadows: true,
        physical_materials: true,
        radiance_cache: true,
        surface_lighting: true,
        ..look::ShaderFeatures::NONE
    };
    let run = || exercise(&ctx, Path::new(&campus), berlin.as_deref(), test);
    let with_refl = || rt_reflect::with_lumen_reflections(true, run);
    let with_cache = || radiance_cache::with_lumen_radiance_cache(true, with_refl);
    let with_bounce = || rt_gi::with_lumen_radiosity(true, with_cache);
    let with_cards = || rt_gi::with_lumen_surface_cache(true, with_bounce);
    let with_screen = || rt_gi::with_lumen_screen_trace(true, with_cards);
    let with_visibility = || rt_gi::with_lumen_probe_visibility(true, with_screen);
    look::with_shader_features(features, || {
        rt_gi::with_lumen_screen_probes(true, with_visibility)
    })
}

fn exercise(ctx: &GpuContext, campus: &Path, berlin: Option<&Path>, test: Check<'_>) -> Result<()> {
    let grid = tests::grid();
    let lib = KitLibrary::load()?;
    let (set, authored) = registry(&grid, &lib)?;
    let (mut renderer, means) = renderer_and_means(ctx, &lib, &authored, false)?;
    renderer.set_keep_depth(true);
    let mut options = renderer.look.options;
    options.lighting.rt_gi = true;
    options.lighting.rt_reflect = true;
    options.shadows = true;
    options.rt_shadows = true;
    options.radiance_cache = true;
    options.physical_materials = true;
    renderer.look.set_options(&ctx.device, options);
    let initial = renderer.rt_scene().context("parked city")?.stats();
    let scaled = std::env::var_os("EO_PLANET_TEST_FRAMES").is_some();
    let (width, height) = if scaled { (1920, 1080) } else { (W, H) };
    if let Check::Surface(cache) = test {
        return surface_gpu::compare(
            ctx,
            &mut renderer,
            (set, authored),
            &means,
            cache,
            campus,
            width,
            height,
        );
    }
    let berlin = berlin.context("set EO_PLANET_BERLIN for the two-stop route")?;
    if matches!(test, Check::Flight) {
        return fly_route(
            ctx,
            &mut renderer,
            &grid,
            campus,
            berlin,
            (set, authored),
            width,
            height,
        );
    }
    for (name, file, pos, way) in [
        ("campus", campus, "-35.278,149.1186,806", 37526820),
        ("berlin", berlin, "52.51994,13.405,100", 1571120657),
    ] {
        let mut opt = tests::region_options(file, false, pos)?;
        opt.lumen = true;
        let mut cook = Cook::new(&opt, None)?;
        cook.palette = Some((set.clone(), authored.clone()));
        let mut fly = FlyMode::default();
        let flight = Flight::start_cooked(
            cook,
            &opt,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fly,
            &grid,
        )?;
        let center = aim(&flight, &mut fly, way)?;
        let aspect = width as f32 / height as f32;
        let (cam, scene, space) = flight.view(&fly, aspect).context("regional view")?;
        assert!(!space && !scene.objects.is_empty());
        let expected = scene.buildings.indices.len() / 3;
        renderer.set_planet(ctx, Some(scene), false);
        let fresh = renderer
            .planet_lighting_status()
            .context("missing regional status")?;
        assert_eq!(fresh["attached"], true, "{fresh}");
        assert_eq!(fresh["building_triangles"], expected, "{fresh}");
        assert_eq!(fresh["opaque_submissions"], 0);
        let gi = renderer.rt_gi().context("GI")?.stats();
        let refl = renderer.rt_reflect().context("reflections")?.stats();
        let shadow = renderer.rt_shadow().context("sun rays")?.stats();
        let probes = renderer.radiance_cache().context("radiance cache")?.stats();
        let lit = draw(
            ctx,
            &mut renderer,
            &cam,
            width,
            height,
            4,
            &format!("{name}-regional-lit"),
        )?;
        let rt = renderer
            .view_rt_scene()
            .context("regional acceleration structure")?;
        let stats = rt.stats();
        let status = renderer.planet_lighting_status().unwrap();
        let cards = rt.lumen_surface_cache_stats();
        let after = renderer.rt_gi().unwrap().stats();
        let reflected = renderer.rt_reflect().unwrap().stats();
        let traced = renderer.rt_shadow().unwrap().stats();
        let cache = renderer.radiance_cache().unwrap().stats();
        eprintln!(
            "regional {name} {status} cards {cards} GI {} rays {} cache {} reflections {}",
            after.screen_probe_frames - gi.screen_probe_frames,
            traced.traced_frames - shadow.traced_frames,
            cache.probes_updated - probes.probes_updated,
            reflected.lumen_reflection_frames - refl.lumen_reflection_frames
        );
        assert!(rt.live() && stats.instances > 0 && stats.instance_triangles > 0);
        assert!(status["opaque_submissions"].as_u64().unwrap() >= 2);
        assert!(rt.lumen_surface_cache_active() && rt.lumen_radiosity_active());
        assert!(cards["frames"].as_u64().unwrap() > 0 && cards["cards"].as_u64().unwrap() > 0);
        assert!(after.screen_probe_frames > gi.screen_probe_frames);
        assert!(after.probe_visibility_frames > gi.probe_visibility_frames);
        assert!(reflected.lumen_reflection_frames > refl.lumen_reflection_frames);
        assert!(traced.traced_frames > shadow.traced_frames);
        assert!(cache.probes_updated > probes.probes_updated);
        assert_eq!(
            renderer.rt_scene().unwrap().stats().updates,
            initial.updates
        );
        renderer.invalidate_planet_history();
        assert!(
            !rt.lumen_surface_cache_stats()["ready"]
                .as_bool()
                .unwrap_or(true)
        );

        let reflection = read_rays(
            ctx,
            renderer
                .rt_reflect()
                .unwrap()
                .result_views()
                .context("reflection results")?,
        )?;
        let reflected = reflection
            .iter()
            .filter(|(rgba, depth)| *depth > 0. && rgba[..3].iter().any(|v| *v > 1e-4))
            .count();
        eprintln!("regional {name} positive-depth reflected samples {reflected}");
        assert!(
            reflected > 8,
            "dispatch had no reflective receivers on {name}"
        );
        // Aim from the shade side so both the ground immediately behind
        // the surveyed building and the sunlit margin stay in view.
        let sun = renderer.look.frame().key_dir;
        let to_sun = glam::Vec3::new(sun[0] as f32, 0., sun[2] as f32).normalize();
        let mut back = cam;
        let side = glam::Vec3::Y.cross(to_sun);
        let distant = name == "berlin";
        let direction = (to_sun + 0.44 * side).normalize();
        back.eye = center - direction * if distant { 210. } else { 70. }
            + glam::Vec3::Y * if distant { 105. } else { 30. };
        let target = center - 6.0 * to_sun;
        let d = target - back.eye;
        back.yaw = d.x.atan2(-d.z);
        back.pitch = d.y.atan2(d.x.hypot(d.z));
        back.fov_y_deg = 52.;
        shadow_pair(ctx, &mut renderer, &back, width, height, name, distant)?;
        // Orbit, then the same package with the lighting switch rolled
        // back. A parked TLAS must never qualify for either of these.
        renderer.set_planet(ctx, Some(scene), true);
        assert!(renderer.view_rt_scene().is_none());
        let since_shadow_pair = renderer.rt_gi().unwrap().stats().screen_probe_frames;
        opt.lumen = false;
        let mut forward = Cook::new(&opt, None)?;
        forward.palette = Some((set.clone(), authored.clone()));
        let off = forward.build(opt.start.unwrap(), None)?;
        assert_eq!(off.scene.triangles(), scene.triangles());
        renderer.set_planet(ctx, Some(&off.scene), false);
        assert!(renderer.view_rt_scene().is_none());
        let original = draw(
            ctx,
            &mut renderer,
            &cam,
            width,
            height,
            4,
            &format!("{name}-regional-forward"),
        )?;
        let changed = lit
            .chunks_exact(4)
            .zip(original.chunks_exact(4))
            .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 3))
            .count();
        eprintln!("regional {name} {width}x{height} changed pixels {changed}");
        assert!(changed > 100);
        assert_eq!(
            since_shadow_pair,
            renderer.rt_gi().unwrap().stats().screen_probe_frames
        );
        renderer.set_planet(ctx, None, false);
        assert!(std::ptr::eq(
            renderer.view_rt_scene().unwrap(),
            renderer.rt_scene().unwrap()
        ));
    }
    Ok(())
}

fn aim(flight: &Flight, fly: &mut FlyMode, way: u64) -> Result<glam::Vec3> {
    let scene = &flight.active().scene;
    let placement = &scene
        .objects
        .iter()
        .find(|(p, _)| p.object.key == way)
        .context("missing registered test way")?
        .0;
    let mut dir = DVec3::from_array(placement.in_frame(scene.frame).translation) - fly.eye;
    dir.y += (placement.local_bounds.max[1] + placement.local_bounds.min[1]) * 0.5;
    fly.yaw = dir.x.atan2(-dir.z);
    fly.pitch = dir.y.atan2(dir.x.hypot(dir.z));
    let center = DVec3::from_array(placement.in_frame(scene.frame).translation).as_vec3();
    Ok(center)
}

fn fly_route(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    grid: &ElevationGrid,
    campus: &Path,
    berlin: &Path,
    palette: (Arc<KitSet>, Arc<AuthoredSet>),
    width: u32,
    height: u32,
) -> Result<()> {
    let sf = Frame::sf();
    let mut opt = tests::region_options(
        campus,
        false,
        &format!("{},{},700", sf.center_lat, sf.center_lon),
    )?;
    opt.add_package(berlin.to_path_buf());
    opt.lumen = true;
    opt.surface_detail = true;
    let mut cook = Cook::new(&opt, None)?;
    cook.palette = Some(palette);
    let mut fly = FlyMode::default();
    let mut flight = Flight::start_cooked(cook, &opt, GeoFrame::new(sf, 1., 1.), &mut fly, grid)?;
    assert!(flight.active.is_none());
    let initial = renderer.rt_scene().context("city trace")?.stats().updates;
    for (key, name, way) in [
        ("Digit6", "campus-a", 37526820),
        ("Digit7", "berlin", 1571120657),
        ("Digit6", "campus-b", 37526820),
    ] {
        let retired = flight
            .active
            .as_ref()
            .map(|cut| (Arc::downgrade(&cut.scene), Arc::downgrade(&cut.ground)));
        assert!(flight.key(key));
        tests::settle(&mut flight, &mut fly, grid);
        aim(&flight, &mut fly, way)?;
        let (cam, scene, space) = flight
            .view(&fly, width as f32 / height as f32)
            .context("regional view after travel")?;
        assert!(!space);
        renderer.set_planet(ctx, Some(scene), space);
        if let Some((old_scene, old_ground)) = retired {
            assert!(old_scene.upgrade().is_none() && old_ground.upgrade().is_none());
        }
        let fresh = renderer
            .planet_lighting_status()
            .context("new trace scene")?;
        assert_eq!(fresh["attached"], true, "{fresh}");
        let submitted = &fresh["submissions_since_attach"];
        assert_eq!(submitted.as_object().unwrap().len(), 7);
        assert!(
            submitted.as_object().unwrap().values().all(|n| n == 0),
            "{fresh}"
        );
        assert!(
            fresh["input_reserved_bytes"].as_u64().unwrap()
                <= fresh["input_limit_bytes"].as_u64().unwrap()
        );
        let worker = &fresh["worker_cards"];
        assert!(worker["registered"].as_u64().unwrap() > 0);
        assert_eq!(worker["registered"], worker["eligible"]);
        let pre = crate::flags::rendering_status(renderer);
        assert!(pre["lumen"]["radiance_coverage"].is_null());
        assert!(pre["nanite_pages"].is_null());
        draw(
            ctx,
            renderer,
            &cam,
            width,
            height,
            3,
            &format!("travel-{name}"),
        )?;
        let live = crate::flags::rendering_status(renderer);
        let lit = &live["planet"]["lighting"];
        let surface = &live["planet"]["surface"];
        assert_eq!(lit["live"], true, "{lit}");
        assert_eq!(
            lit["tlas_triangles"].as_u64().unwrap(),
            lit["ground_triangles"].as_u64().unwrap() + lit["building_triangles"].as_u64().unwrap(),
            "the published cut must include every admitted triangle"
        );
        assert_eq!(live["gpu_passes"]["tlas_live"], true);
        assert_eq!(surface["active"], true, "{surface}");
        assert!(surface["traced_submissions"].as_u64().unwrap() > 0);
        let counts = &lit["submissions_since_attach"];
        assert!(
            counts
                .as_object()
                .unwrap()
                .values()
                .all(|n| n.as_u64().unwrap() > 0),
            "{lit}"
        );
        let cards = renderer
            .view_rt_scene()
            .unwrap()
            .lumen_surface_cache_stats();
        assert_eq!(cards["shared_pipelines"], true);
        assert_eq!(cards["registered_sources"], worker["registered"]);
        assert!(cards["page_budget"]["clustered"].as_u64().unwrap() > 0);
        assert!(
            cards["cards"].as_u64().unwrap() <= cards["page_budget"]["capacity"].as_u64().unwrap()
        );
        assert!(
            live["lumen"]["radiance_coverage"].is_object(),
            "{}",
            live["lumen"]
        );
        eprintln!(
            "travel {name}: {counts}, cards {}, budget {}, surface {surface}",
            cards["cards"], cards["page_budget"]["capacity"]
        );
        if key == "Digit7" {
            // Test a same-cut loss of ray eligibility and a return to
            // exactly the old camera, which defeats motion-only rejection.
            let mut high = cam;
            high.eye.y += 650.;
            draw(ctx, renderer, &high, width, height, 1, "travel-high")?;
            let gap = crate::flags::rendering_status(renderer);
            let paused = &gap["planet"]["lighting"];
            assert_eq!(paused["in_range"], false);
            assert_eq!(paused["live"], false);
            assert_eq!(paused["submissions_since_attach"], *counts);
            assert_eq!(gap["gpu_passes"]["rt_gi"], false);
            assert!(gap["lumen"]["radiance_coverage"].is_null());
            assert_eq!(
                renderer
                    .view_rt_scene()
                    .unwrap()
                    .lumen_surface_cache_stats()["ready"],
                false
            );
            draw(ctx, renderer, &cam, width, height, 2, "travel-reenter")?;
            let resumed = renderer.planet_lighting_status().unwrap();
            assert_eq!(resumed["live"], true);
            for (pass, before) in counts.as_object().unwrap() {
                assert!(
                    resumed["submissions_since_attach"][pass].as_u64().unwrap()
                        > before.as_u64().unwrap(),
                    "{pass}: {resumed}"
                );
            }
        }
    }
    let scene = Arc::downgrade(&flight.active().scene);
    let ground = Arc::downgrade(&flight.active().ground);
    assert!(flight.key("Digit5"));
    tests::settle(&mut flight, &mut fly, grid);
    renderer.set_planet(ctx, None, false);
    assert!(flight.active.is_none() && flight.view(&fly, 1.).is_none());
    assert!(scene.upgrade().is_none() && ground.upgrade().is_none());
    assert!(
        renderer.planet_lighting_status().is_none() && renderer.planet_surface_status().is_none()
    );
    assert_eq!(renderer.rt_scene().unwrap().stats().updates, initial);
    assert!(std::ptr::eq(
        renderer.view_rt_scene().unwrap(),
        renderer.rt_scene().unwrap()
    ));
    Ok(())
}

fn draw(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    cam: &Camera,
    width: u32,
    height: u32,
    frames: u32,
    label: &str,
) -> Result<Vec<u8>> {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = |format| {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            format,
            dimension: wgpu::TextureDimension::D2,
            mip_level_count: 1,
            sample_count: 1,
            view_formats: &[],
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
        })
    };
    let color = texture(FORMAT);
    let depth = texture(eo_render::DEPTH_FORMAT);
    let total = u64::from(width * height * 4);
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: total,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    renderer.look.sky.snap_adaptation();
    for i in 0..frames {
        renderer.update(&ctx.queue, cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        renderer.encode(
            &mut enc,
            &color.create_view(&Default::default()),
            None,
            &depth.create_view(&Default::default()),
            None,
        );
        if i + 1 == frames {
            enc.copy_texture_to_buffer(
                color.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width * 4),
                        rows_per_image: Some(height),
                    },
                },
                size,
            );
        }
        ctx.queue.submit([enc.finish()]);
    }
    let rgba = eo_render::read_mapped(ctx, &buffer)?;
    assert!(
        rgba.chunks_exact(4)
            .any(|p| p[0] > 16 || p[1] > 16 || p[2] > 16)
    );
    if let Some(dir) = std::env::var_os("EO_PLANET_TEST_FRAMES") {
        std::fs::create_dir_all(&dir)?;
        let file = std::fs::File::create(Path::new(&dir).join(format!("{label}.png")))?;
        let mut png = png::Encoder::new(file, width, height);
        png.set_color(png::ColorType::Rgba);
        png.write_header()?.write_image_data(&rgba)?;
    }
    Ok(rgba)
}

fn read_plane(ctx: &GpuContext, view: &wgpu::TextureView, bpp: u32) -> Result<Vec<u8>> {
    let texture = view.texture();
    let row = texture.width() * bpp;
    let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("regional illumination readback"),
        size: u64::from(stride) * u64::from(texture.height()),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    ctx.queue.submit([enc.finish()]);
    Ok(eo_render::read_mapped(ctx, &buffer)?
        .chunks_exact(stride as usize)
        .flat_map(|r| r[..row as usize].iter().copied())
        .collect())
}

/// Only the stored positive-depth results are receivers. Count the
/// actual samples of a pass even when the dispatch covered the whole sky.
fn read_rays(
    ctx: &GpuContext,
    views: (wgpu::TextureView, wgpu::TextureView),
) -> Result<Vec<([f32; 4], f32)>> {
    use eo_farshore::half::f16;
    let (color, depth) = views;
    assert_eq!(color.texture().format(), wgpu::TextureFormat::Rgba16Float);
    assert_eq!(depth.texture().format(), wgpu::TextureFormat::R32Float);
    assert_eq!(color.texture().size(), depth.texture().size());
    let rgba = read_plane(ctx, &color, 8)?;
    let z = read_plane(ctx, &depth, 4)?;
    Ok(rgba
        .chunks_exact(8)
        .zip(z.chunks_exact(4))
        .map(|(c, d)| {
            let depth = f32::from_le_bytes(d.try_into().unwrap());
            let rgba = std::array::from_fn(|i| {
                f16::from_bits(u16::from_le_bytes([c[i * 2], c[i * 2 + 1]])).to_f32()
            });
            assert!(depth.is_finite() && rgba.iter().all(|v| v.is_finite()));
            (rgba, depth)
        })
        .collect())
}

fn shadow_pair(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    cam: &Camera,
    width: u32,
    height: u32,
    name: &str,
    distant: bool,
) -> Result<()> {
    renderer.invalidate_planet_history();
    let lit = draw(
        ctx,
        renderer,
        cam,
        width,
        height,
        3,
        &format!("{name}-shadow"),
    )?;
    let sh = renderer.rt_shadow().context("primary RT sun")?;
    let samples = read_rays(ctx, sh.result_views().context("sun results")?)?;
    let before = sh.stats().traced_frames;
    let options = renderer.look.options;
    let mut unshadowed = options;
    unshadowed.shadows = false;
    renderer.look.set_options(&ctx.device, unshadowed);
    renderer.invalidate_planet_history();
    let control = draw(
        ctx,
        renderer,
        cam,
        width,
        height,
        3,
        &format!("{name}-no-shadow"),
    )?;
    assert_eq!(renderer.rt_shadow().unwrap().stats().traced_frames, before);
    renderer.look.set_options(&ctx.device, options);
    renderer.invalidate_planet_history();
    let mut occluded = 0;
    let mut darkened = 0;
    let mut clear = 0;
    let mut changed_clear = 0;
    let min_depth = if distant { 180. } else { 0. };
    for (i, (rgba, depth)) in samples.into_iter().enumerate() {
        if depth <= min_depth {
            continue;
        }
        let (x, y) = (i % (width / 2) as usize, i / (width / 2) as usize);
        let first = (y * 2 * width as usize + x * 2) * 4;
        let attenuation = (0..3)
            .map(|j| i32::from(control[first + j]) - i32::from(lit[first + j]))
            .sum::<i32>();
        if rgba[0] < 0.35 && rgba[1] > 0.0 {
            occluded += 1;
            darkened += usize::from(attenuation > 12);
        } else if rgba[0] > 0.99 {
            clear += 1;
            changed_clear += usize::from(attenuation > 12);
        }
    }
    eprintln!(
        "regional {name} darkened {darkened}/{occluded} blocked, {changed_clear}/{clear} clear"
    );
    assert!(
        darkened >= 8 && clear >= 32,
        "no visible ray shadow on {name}"
    );
    assert!(
        darkened * clear > changed_clear * occluded,
        "only a global change on {name}"
    );
    Ok(())
}
