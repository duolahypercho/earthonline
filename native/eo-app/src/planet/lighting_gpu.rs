//! The ordinary flight cut and raster targets, with regional illumination
//! enabled. Debug IDs use a different attachment layout and cannot prove
//! that opaque regional pixels reached a ray dispatch.
use super::*;
use eo_render::{look, radiance_cache, rt_gi, rt_reflect, rt_scene};

struct RayRequest(bool);
impl Drop for RayRequest {
    fn drop(&mut self) {
        rt_scene::set_wanted(self.0);
    }
}

#[test]
fn planet_lumen_registered_surface_and_retirement() -> Result<()> {
    let (Some(campus), Some(berlin)) = (
        std::env::var_os("EO_PLANET_CANBERRA"),
        std::env::var_os("EO_PLANET_BERLIN"),
    ) else {
        eprintln!("SKIP optional Canberra and Berlin package pair absent");
        return Ok(());
    };
    let _ray_request = RayRequest(rt_scene::wanted());
    rt_scene::set_wanted(true);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    if !ctx.ray_query {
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
    let run = || exercise(&ctx, Path::new(&campus), Path::new(&berlin));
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

fn exercise(ctx: &GpuContext, campus: &Path, berlin: &Path) -> Result<()> {
    let grid = tests::grid();
    let lib = KitLibrary::load()?;
    let (set, authored) = registry(&grid, &lib)?;
    let mut renderer = registered_renderer(ctx, &lib, &authored, false)?;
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
        let scene = &flight.active.scene;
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
        // Orbit, then the same package with the lighting switch rolled
        // back. A parked TLAS must never qualify for either of these.
        renderer.set_planet(ctx, Some(scene), true);
        assert!(renderer.view_rt_scene().is_none());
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
            after.screen_probe_frames,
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
