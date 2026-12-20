//! Regional surface rollback and wave-motion tests using the real renderer.
//! The optional CC0 test also exercises the reader, upload queue and VT pager.
use super::*;
use eo_render::{cc0, pbr_pipeline as pbr, upload::UploadQueue};
use std::time::{Duration, Instant};

struct Restore((u32, u32), bool);
impl Drop for Restore {
    fn drop(&mut self) {
        pbr::restore(self.0);
        eo_assets::cc0::set_rough_mips(self.1);
    }
}

#[test]
fn planet_regional_surface_uses_city_4k_and_traced_water() -> Result<()> {
    let Some(cache) = std::env::var_os("EO_PLANET_TEST_CC0") else {
        anyhow::ensure!(
            std::env::var_os("EO_PLANET_PATHS").is_none(),
            "EO_PLANET_PATHS requires EO_PLANET_TEST_CC0"
        );
        eprintln!("SKIP optional isolated city and regional CC0 pack absent");
        return Ok(());
    };
    let cache = Path::new(&cache);
    anyhow::ensure!(cache.join("cc0").is_dir(), "expected a prepared CC0 cache");
    anyhow::ensure!(
        std::env::args().any(|s| s == "--test-threads=1"),
        "isolate the city shader profile"
    );
    let _restore = Restore(pbr::snapshot(), eo_assets::cc0::rough_mips());
    eo_assets::cc0::set_rough_mips(true);
    pbr::set_from_args(&[
        "--virtual-texturing",
        "--virtual-texturing-city",
        "--vt-split-feedback",
    ]);
    check_lighting(Check::Surface(cache))
}

/// The shared normal attachment isolates wave motion from cloud, exposure and
/// GI history. This uses the actual Pacific flight cut and requires no CC0 cook.
#[test]
fn planet_pacific_wave_motion_and_rollback() -> Result<()> {
    let _ray_request = RayRequest(rt_scene::wanted());
    rt_scene::set_wanted(true);
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().starts_with("no GPU adapter:") => {
            eprintln!("SKIP Pacific wave receiver: {e}");
            return Ok(());
        }
        Err(e) => return Err(e),
    };
    if !ctx.ray_query {
        eprintln!("SKIP no native ray queries for Pacific wave receiver");
        return Ok(());
    }
    let features = look::ShaderFeatures {
        rt_gi: true,
        rt_reflect: true,
        physical_materials: true,
        surface_lighting: true,
        ..look::ShaderFeatures::NONE
    };
    look::with_shader_features(features, || {
        rt_gi::with_lumen_screen_probes(true, || {
            rt_reflect::with_lumen_reflections(true, || pacific_motion(&ctx))
        })
    })
}

fn pacific_motion(ctx: &GpuContext) -> Result<()> {
    let position = parse_pos("0,180,3")?;
    let opts = Options {
        on: true,
        start: Some(position),
        no_cache: true,
        lumen: true,
        ..Default::default()
    };
    let grid = tests::grid();
    let mut cook = Cook::new(&opts, None)?;
    let legacy = cook.build(position, None)?;
    cook.surface_detail = true;
    let mut fly = FlyMode::default();
    let flight = Flight::start_cooked(
        cook,
        &opts,
        GeoFrame::new(Frame::sf(), 1., 1.),
        &mut fly,
        &grid,
    )?;
    let cut = flight.active();
    assert!(cut.scene.objects.is_empty());
    assert_eq!(legacy.scene.triangles(), cut.scene.triangles());
    let floor = cut
        .ground
        .support(fly.eye.x, fly.eye.z)
        .context("sea datum")?;
    let old_floor = legacy
        .ground
        .support(fly.eye.x, fly.eye.z)
        .context("legacy sea datum")?;
    assert!((floor - old_floor).abs() < 0.001);
    assert!((1.69..=3.5).contains(&(fly.eye.y - floor)));

    // A parked city fixture, as in the other planet GPU tests. The visible
    // receiver is the streamed Pacific cut, including regional trace input.
    let vertices = [[-1., 0., -1.], [1., 0., -1.], [0., 0., 1.]].map(|pos| Vertex {
        pos,
        normal: 0,
        color: u32::MAX,
    });
    let base = GpuObject::new(ObjectKind::Terrain, [-1.; 3], [1.; 3], 0, 3, 0);
    let mut renderer = Renderer::from_parts(ctx, &vertices, &[0, 2, 1], &[base], FORMAT, 1)?;
    renderer.set_keep_depth(true);
    let mut lighting = renderer.look.options;
    lighting.lighting.rt_gi = true;
    lighting.lighting.rt_reflect = true;
    lighting.physical_materials = true;
    renderer.look.set_options(&ctx.device, lighting);
    let mut sky = renderer.look.sky.options();
    sky.taa = false;
    sky.metalfx = false;
    sky.tsr = false;
    sky.render_scale = 1.;
    sky.continuous_weather = false;
    renderer.look.set_sky_options(sky);
    renderer.look.set_time_of_day(13.);

    let (width, height) = if std::env::var_os("EO_PLANET_TEST_FRAMES").is_some() {
        (1920, 1080)
    } else {
        (W, H)
    };
    let mut cameras = Vec::new();
    fly.yaw = 0.42;
    // The central crop of the narrow grazing view is below the horizon and
    // covers longer waves while the near view also resolves short waves.
    for (name, pitch, fov) in [("near", -0.52, 54.), ("grazing", -0.12, 16.)] {
        fly.pitch = pitch;
        fly.fov_y_deg = fov;
        let (camera, scene, space) = flight
            .view(&fly, width as f32 / height as f32)
            .context("Pacific flight view")?;
        assert!(!space && Arc::ptr_eq(scene, &cut.scene));
        cameras.push((name, camera));
    }

    let sample = |renderer: &mut Renderer, cam: &Camera, time: f64, label: &str| {
        renderer.look.sky.set_clock(time, 0.);
        draw(ctx, renderer, cam, width, height, 1, label)?;
        assert_eq!(renderer.look.sky.world_time(), time);
        let lit = renderer
            .planet_lighting_status()
            .context("regional receiver")?;
        assert_eq!(lit["live"], true, "{lit}");
        SeaPatch::read(ctx, renderer, width, height)
    };
    const STILL: f64 = 20.;
    const MOVED: f64 = 20.73;

    renderer.set_planet(ctx, Some(&legacy.scene), false);
    let mut controls = Vec::new();
    for (name, cam) in &cameras {
        let a = sample(&mut renderer, cam, STILL, &format!("waves-{name}-off"))?;
        let b = sample(
            &mut renderer,
            cam,
            MOVED,
            &format!("waves-{name}-off-later"),
        )?;
        assert!(a.changes(&b) <= a.normals.len() / 100, "legacy sea moved");
        controls.push(a);
    }

    renderer.set_planet(ctx, Some(&cut.scene), false);
    for ((name, cam), control) in cameras.iter().zip(&controls) {
        let a = sample(&mut renderer, cam, STILL, &format!("waves-{name}-on"))?;
        let held = sample(&mut renderer, cam, STILL, &format!("waves-{name}-held"))?;
        let moved = sample(&mut renderer, cam, MOVED, &format!("waves-{name}-later"))?;
        let rewound = sample(&mut renderer, cam, STILL, &format!("waves-{name}-rewound"))?;
        let still_noise = a.changes(&held).max(a.changes(&rewound));
        let motion = a.changes(&moved);
        let detail = a.changes(control);
        let spatial = a.spatial_changes();
        let old_spatial = control.spatial_changes();
        let count = a.normals.len();
        eprintln!(
            "Pacific {name}: {motion}/{count} moving normals, {still_noise} held/rewound changes, \
             {detail} changed from legacy, {spatial} spatial changes vs {old_spatial} legacy"
        );
        assert!(
            still_noise <= count / 100,
            "fixed clock or rewind changed the sea"
        );
        assert!(
            motion > count / 20 && motion > 5 * still_noise,
            "no animated sea"
        );
        assert!(
            detail > count / 20,
            "waves did not reach the regional receiver"
        );
        assert!(
            spatial > old_spatial + count / 20,
            "only a uniform surface perturbation"
        );
        let status = renderer
            .planet_surface_status()
            .context("regional surface")?;
        assert_eq!(status["active"], true, "{status}");
        assert!(
            status["traced_submissions"].as_u64().unwrap() > 0,
            "{status}"
        );
        assert!(status["ocean_vertices"].as_u64().unwrap() > 0, "{status}");
    }

    renderer.set_planet(ctx, Some(&legacy.scene), false);
    for ((name, cam), control) in cameras.iter().zip(&controls) {
        let restored = sample(&mut renderer, cam, STILL, &format!("waves-{name}-restored"))?;
        assert!(restored.changes(control) <= control.normals.len() / 100);
    }
    assert_eq!(renderer.planet_surface_status().unwrap()["active"], false);
    renderer.set_planet(ctx, None, false);
    Ok(())
}

struct SeaPatch {
    width: usize,
    normals: Vec<u32>,
}

impl SeaPatch {
    fn read(ctx: &GpuContext, renderer: &Renderer, width: u32, height: u32) -> Result<Self> {
        use eo_render::rt_composite::GSlot;
        let view = renderer
            .rt_composite()
            .and_then(|rt| rt.view(GSlot::N))
            .context("regional normal attachment")?;
        let size = view.texture().size();
        assert_eq!((size.width, size.height), (width, height));
        assert_eq!(view.texture().format(), wgpu::TextureFormat::Rgb10a2Unorm);
        let bytes = read_plane(ctx, &view, 4)?;
        let mut normals = Vec::new();
        for row in bytes
            .chunks_exact(width as usize * 4)
            .skip((height / 4) as usize)
            .take((height / 2) as usize)
        {
            for pixel in row
                .chunks_exact(4)
                .skip((width / 4) as usize)
                .take((width / 2) as usize)
            {
                let packed = u32::from_le_bytes(pixel.try_into().unwrap());
                // Both regional paths write the opaque world tag 0.67
                // (2 in A2). Reject missing or sky pixels in this crop.
                assert_eq!(packed >> 30, 2, "no sea receiver in central crop");
                normals.push(packed);
            }
        }
        assert_eq!(normals.len(), (width * height / 4) as usize);
        Ok(Self {
            width: (width / 2) as usize,
            normals,
        })
    }

    fn changes(&self, other: &Self) -> usize {
        assert_eq!(self.normals.len(), other.normals.len());
        self.normals
            .iter()
            .zip(&other.normals)
            .filter(|(a, b)| Self::different(**a, **b))
            .count()
    }

    fn spatial_changes(&self) -> usize {
        self.normals
            .chunks_exact(self.width)
            .map(|row| {
                row.iter()
                    .zip(&row[8..])
                    .filter(|(a, b)| Self::different(**a, **b))
                    .count()
            })
            .sum()
    }

    fn different(a: u32, b: u32) -> bool {
        // Four steps in a 10-bit component exceed quantization noise.
        [0, 10, 20]
            .into_iter()
            .any(|shift| ((a >> shift) & 1023).abs_diff((b >> shift) & 1023) > 4)
    }
}

pub(super) fn compare(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    palette: (Arc<KitSet>, Arc<AuthoredSet>),
    means: &[[f32; 3]],
    cache: &Path,
    campus: &Path,
    width: u32,
    height: u32,
) -> Result<()> {
    let mut opts = tests::region_options(campus, false, "-35.278,149.1186,806")?;
    opts.lumen = true;
    opts.surface_detail = true;
    let mut cook = Cook::new(&opts, None)?;
    cook.palette = Some(palette.clone());
    let cold = cook.build(opts.start.unwrap(), None)?;
    renderer.set_planet(ctx, Some(&cold.scene), false);
    let pair = cold.scene.direct_ground_layers().context("direct regional pair")?;
    let started = Instant::now();
    assert!(ctx.bc && renderer.attach_cc0(ctx) > 0);
    renderer.cc0.set_options(cc0::RUN_DEFAULT);
    let mut runtime =
        crate::cc0_runtime::Cc0Runtime::start(Some(cache.to_owned()), started, vec![], Some(pair));
    let mut completed = Vec::new();
    let mut early = None;
    let mut uploads = UploadQueue::new(32 << 20);
    // Calibrate a cold upload backlog with a completion fence. Wait for both
    // priority jobs to arrive so the fence can never drain before their enqueue.
    const CITY_FENCE: u64 = 1;
    uploads.push(eo_render::upload::Job::new(CITY_FENCE, vec![], vec![]));
    while !runtime.settled() {
        anyhow::ensure!(
            started.elapsed() < Duration::from_secs(40),
            "city 4K queue did not settle, {:?}",
            runtime.report()
        );
        runtime.pump(
            renderer,
            &ctx.queue,
            &mut uploads,
            &palette.1.materials,
            Some(means),
        );
        if completed.is_empty() && uploads.pending() < 3 {
            std::thread::yield_now();
            continue;
        }
        let (stats, done) = uploads.pump(renderer, &ctx.queue);
        runtime.after_pump(&done);
        if early.is_none() {
            completed.extend_from_slice(&done);
            let surface = renderer.planet_surface_status().unwrap();
            if completed.len() < 2 {
                assert_eq!(surface["ground_ready"], false);
            } else if surface["ground_ready"] == true {
                for layer in pair {
                    assert!(completed[..2].contains(&(crate::cc0_runtime::TAG_CC0 | u64::from(layer))));
                }
                assert_eq!(surface["early_ground"], true);
                assert_eq!(surface["scan_resolution"], 4096);
                assert_eq!(renderer.cc0.run_bits(), 0);
                assert_eq!(renderer.cc0.virtual_report()["active"], false);
                let y = cold.ground.support(-84., 72.).context("missing cold surface")?;
                let mut cam = Camera::new(
                    glam::Vec3::new(-84., y as f32 + 3., 72.),
                    0.42, -1.12, width as f32 / height as f32,
                );
                cam.fov_y_deg = 54.;
                let mut capture = |mask: bool, label: &str| -> Result<Vec<u8>> {
                    renderer.cc0.set_options(if mask {
                        cc0::RUN_DEFAULT & !cc0::RUN_GROUND
                    } else {
                        cc0::RUN_DEFAULT
                    });
                    assert_eq!(renderer.planet_surface_status().unwrap()["ground_ready"], !mask);
                    draw(ctx, renderer, &cam, width, height, 3, label)
                };
                let before = capture(true, "cold-masked-before")?;
                let on = capture(false, "cold-ground")?;
                let after = capture(true, "cold-masked-after")?;
                verify_difference("cold regional maps", width, height, &before, &on, &after);
                renderer.cc0.set_options(cc0::RUN_DEFAULT);
                early = Some((cam, on, before, after));
            }
        }
        if stats.bytes > 0 {
            ctx.queue.submit([]);
            ctx.device.poll(wgpu::PollType::wait_indefinitely())?;
        } else {
            std::thread::yield_now();
        }
    }
    let (cam, cold_draw, before, after) = early.context("ground never became ready before the city")?;
    // Keep this cut attached from the first cold upload through the full
    // publish. Reinstalling it would hide a missed bind-group refresh.
    let ready = draw(ctx, renderer, &cam, width, height, 3, "city-ground")?;
    verify_difference("finished regional maps", width, height, &before, &ready, &after);
    let difference = |a: &[u8], b: &[u8]| {
        a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a, b)| {
            (0..3).any(|c| a[c].abs_diff(b[c]) > 3)
        }).count()
    };
    let drift = difference(&cold_draw, &ready);
    let noise = difference(&before, &after);
    eprintln!("regional cold to full: {drift} changed pixels, {noise} rollback changes");
    assert!(drift <= noise, "the early pair must sample the same layers and UVs as the city");
    let surface = renderer.planet_surface_status().unwrap();
    assert_eq!(surface["early_ground"], false);
    assert_eq!(surface["ground_ready"], true);
    renderer.set_planet(ctx, None, false);
    let report = runtime.report();
    assert_eq!(report["all_sources_loaded"], true, "{report}");
    let vt = renderer.cc0.virtual_report();
    assert_eq!(vt["active"], true, "{vt}");
    assert_eq!(vt["cache"]["all_scans_pageable"], true, "{vt}");
    assert_eq!(vt["cache"]["scans"].as_array().unwrap().len(), 27);
    eprintln!(
        "regional scans {} sets, {} bytes, {} pinned pages in {} atlas layers",
        report["sets"],
        report["gpu_block_bytes"],
        vt["cache"]["pinned_pages"],
        vt["cache"]["atlas_slices"]
    );
    for (name, position, ocean) in [
        ("soil", "-35.278,149.1186,806", false),
        ("pacific", "0,180,50", true),
    ] {
        let mut opts = tests::region_options(campus, false, position)?;
        opts.lumen = true;
        let mut cook = Cook::new(&opts, None)?;
        cook.palette = Some(palette.clone());
        let cut = cook.build(opts.start.unwrap(), None)?;
        let (x, z) = (-84., 72.);
        let y = cut.ground.support(x, z).context("missing local surface")?;
        let mut cam = Camera::new(
            glam::Vec3::new(x as f32, y as f32 + 3.0, z as f32),
            0.42,
            if ocean { -0.52 } else { -1.12 },
            width as f32 / height as f32,
        );
        cam.fov_y_deg = 54.;
        let mut view = |scene: &Arc<Scene>, tag: &str| -> Result<Vec<u8>> {
            renderer.set_planet(ctx, None, false);
            let masked = tag.starts_with("masked");
            renderer.cc0.set_options(if masked {
                cc0::RUN_DEFAULT & !cc0::RUN_GROUND
            } else {
                cc0::RUN_DEFAULT
            });
            renderer.set_planet(ctx, Some(scene), false);
            let image = draw(
                ctx,
                renderer,
                &cam,
                width,
                height,
                3,
                &format!("surface-{name}-{tag}"),
            )?;
            let lit = renderer.planet_lighting_status().unwrap();
            assert_eq!(lit["live"], true, "{lit}");
            let surface = renderer.planet_surface_status().unwrap();
            assert_eq!(surface["active"], tag == "detail" || masked);
            if masked {
                assert_eq!(surface["ground_ready"], false);
            }
            if tag == "detail" {
                assert_eq!(surface["ground_ready"], true, "{surface}");
                assert_eq!(surface["scan_resolution"], 4096);
                let scans = surface["scan_backing"].as_array().unwrap();
                assert_eq!(scans.len(), 2);
                for scan in scans {
                    assert_eq!(scan["source"], "full");
                    assert_eq!(scan["resolution"], 4096);
                    assert_eq!(scan["ready"], true);
                }
                assert!(surface["traced_submissions"].as_u64().unwrap() > 0);
                assert_eq!(surface["surface_bytes"], surface["surface_gpu_bytes"]);
                if ocean {
                    let rays = read_rays(
                        ctx,
                        renderer
                            .rt_reflect()
                            .unwrap()
                            .result_views()
                            .context("ocean reflections")?,
                    )?;
                    let hits = rays
                        .iter()
                        .filter(|(c, depth)| *depth > 0. && c[..3].iter().any(|v| *v > 1e-4))
                        .count();
                    eprintln!("open ocean positive-depth reflection samples {hits}");
                    assert!(hits > 16, "ocean receiver produced no reflected radiance");
                }
            }
            Ok(image)
        };
        let baseline = view(&cut.scene, "before")?;
        cook.surface_detail = true;
        let detail = cook.build(opts.start.unwrap(), None)?;
        assert_eq!(cut.scene.triangles(), detail.scene.triangles());
        let masked = if !ocean {
            Some(view(&detail.scene, "masked-before")?)
        } else {
            None
        };
        let on = view(&detail.scene, "detail")?;
        if let Some(masked) = masked {
            let after = view(&detail.scene, "masked-after")?;
            verify_difference("CC0 ground maps", width, height, &masked, &on, &after);
        }
        let restored = view(&cut.scene, "after")?;
        verify_difference(name, width, height, &baseline, &on, &restored);
        renderer.set_planet(ctx, None, false);
    }
    if let Some(paths) = std::env::var_os("EO_PLANET_PATHS") {
        compare_surveyed_path(
            ctx, renderer, palette, Path::new(&paths), width, height, &mut uploads,
        )?;
    }
    Ok(())
}

fn compare_surveyed_path(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    palette: (Arc<KitSet>, Arc<AuthoredSet>),
    package: &Path,
    width: u32,
    height: u32,
    uploads: &mut UploadQueue,
) -> Result<()> {
    // Canberra OSM way 545136855: its first surveyed segment is an explicit
    // one-metre concrete footway, away from the package's building footprints.
    const WAY: u64 = 545136855;
    let mut opts = tests::region_options(package, false, "-35.2785718,149.1181677,806")?;
    opts.lumen = true;
    opts.surface_detail = true;
    let mut cook = Cook::new(&opts, None)?;
    cook.palette = Some(palette);
    let survey = cook
        .package
        .as_ref()
        .and_then(|p| p.osm.as_ref())
        .context("expected surveyed paths package")?
        .frame()?;
    let way = cook
        .osm
        .as_ref()
        .context("OSM catalog")?
        .footways()
        .iter()
        .find(|w| w.key == WAY)
        .context("Canberra concrete footway missing from pinned source")?;
    assert!(way.ground);
    assert_eq!(way.surface.as_deref(), Some("concrete"));
    assert_eq!(way.width_m, Some(1.));
    let a = glam::DVec2::from_array(way.points[0]);
    let b = glam::DVec2::from_array(way.points[1]);
    let middle = (a + b) * 0.5;
    let along = (b - a).normalize();
    assert!((b - a).length() > 30.);
    let centre = survey
        .world([middle.x, 0., middle.y])
        .geodetic()
        .context("surveyed path position")?;
    let position = GeoPos::new(centre.lat(), centre.lon(), 806.).unwrap();

    cook.footways = false;
    let off = cook.build(position, None)?;
    cook.footways = true;
    let on = cook.build(position, None)?;
    assert!(off.scene.surveyed_paths().is_empty());
    assert!(on.scene.surveyed_paths().contains(&WAY));
    assert_eq!(on.scene.triangles(), off.scene.triangles());
    assert_eq!(on.scene.objects.len(), off.scene.objects.len());
    assert_eq!(on.scene.buildings.objects.len(), off.scene.buildings.objects.len());

    let frame = off.scene.frame;
    let [x, _, z] = frame.local(
        GeoPos::new(centre.lat(), centre.lon(), 0.).unwrap().ecef(),
    );
    let floor = off.ground.support(x, z).context("surveyed path ground")?;
    // Check both along and across the actual footway, including its verges.
    let [dx, _, dz] = survey.rotate_into(frame, [along.x, 0., along.y]);
    for forward in [-1.5, 0., 1.5] {
        for across in [-1., 0., 1.] {
            let px = x + dx * forward - dz * across;
            let pz = z + dz * forward + dx * across;
            let h0 = off.ground.support(px, pz).context("legacy walk support")?;
            let h1 = on.ground.support(px, pz).context("surveyed walk support")?;
            assert!((h0 - h1).abs() < 0.001);
        }
    }
    let mut camera = Camera::new(
        glam::Vec3::new(x as f32, floor as f32 + 4., z as f32),
        (dx.atan2(-dz)) as f32,
        -1.52,
        width as f32 / height as f32,
    );
    camera.fov_y_deg = 54.;

    renderer.cc0.set_options(cc0::RUN_DEFAULT);
    let mut cold = None;
    let mut capture = |scene: &Arc<Scene>, enabled: bool, label: &str| {
        renderer.set_planet(ctx, None, false);
        renderer.set_planet(ctx, Some(scene), false);
        if enabled {
            // Reclaim readback slots from retired cuts. Keep this cut installed
            // from the pinned reference through the resolved capture.
            let _ = uploads.pump(renderer, &ctx.queue);
            cold = Some(survey_frame(
                ctx, renderer, &camera, width, height, "path-concrete-cold", None,
            )?);
            let _ = uploads.pump(renderer, &ctx.queue);
            let (samples, fine, misses) = concrete_feedback(renderer)?;
            assert!(samples > 0 && fine == 0 && misses > 0, "expected cold concrete demand");
        }
        let image = survey_frame(
            ctx, renderer, &camera, width, height, label, enabled.then_some(&mut *uploads),
        )?;
        let surface = renderer.planet_surface_status().context("path ground draw")?;
        assert_eq!(surface["paths_bound"], enabled, "{surface}");
        assert_eq!(surface["ground_ready"], true, "{surface}");
        assert_eq!(surface["scan_resolution"], 4096);
        assert_eq!(surface["early_ground"], false);
        assert!(surface["traced_submissions"].as_u64().unwrap() > 0);
        if enabled {
            let scans = surface["surveyed_paths"]["scans"].as_array().unwrap();
            let concrete = scans.iter()
                .find(|scan| scan["name"] == "concrete_floor_worn_001")
                .context("concrete scan in surveyed paths")?;
            assert_eq!(concrete["backing"]["ready"], true, "{concrete}");
            // Virtual scans keep only the guaranteed 128px tile in the
            // residency receipt. Establish the actual 4K pack identity and
            // its real pinned mips separately from that receipt.
            assert_eq!(concrete["backing"]["source"], "virtual", "{concrete}");
            let vt = renderer.cc0.virtual_report();
            assert_eq!(vt["active"], true);
            let pack = vt["cache"]["scans"].as_array().unwrap().iter()
                .find(|scan| scan["source"] == "concrete_floor_worn_001")
                .context("concrete 4K pack")?;
            assert_eq!(pack["pageable"], true, "{pack}");
            assert_eq!(pack["fallback"], false);
            assert_eq!(
                pack["pinned"].as_u64().unwrap(),
                eo_assets::virtual_texture::PINNED as u64
            );
        }
        Ok::<_, anyhow::Error>(image)
    };

    let before = capture(&off.scene, false, "path-concrete-before")?;
    let detail = capture(&on.scene, true, "path-concrete-on")?;
    let restored = capture(&off.scene, false, "path-concrete-restored")?;
    let cold = cold.context("missing pinned concrete reference")?;
    assert!(cold.depth == detail.depth, "page refinement moved the rasterized surface");
    assert!(before.depth == detail.depth, "path altered the rasterized surface");
    assert!(before.depth == restored.depth, "rollback moved the rasterized surface");

    let inv = camera.view_proj_rel().inverse();
    let mut core = [0usize; 6];
    let mut core_changed = [0usize; 6];
    let mut edges = [0usize; 2];
    let mut color_changed = 0;
    let mut outside = 0;
    let mut leaked = 0;
    let mut rollback = 0;
    for (i, depth) in before.depth.iter().copied().enumerate() {
        assert!(depth.is_finite() && depth > 0.);
        assert_eq!(before.normal[i] >> 30, 2, "expected opaque ground receiver");
        assert_eq!(detail.normal[i] >> 30, 2);
        assert_eq!(restored.normal[i] >> 30, 2);
        let screen_x = (i as u32 % width) as f32 + 0.5;
        let screen_y = (i as u32 / width) as f32 + 0.5;
        let point = camera.eye + inv.project_point3(glam::vec3(
            2. * screen_x / width as f32 - 1.,
            1. - 2. * screen_y / height as f32,
            depth,
        ));
        // Independently recover the ground's geodetic position from the
        // real depth, then project that position at sea level as the source
        // catalog does. Exclude a margin around the feathered edge.
        let ground = frame.world(point.as_dvec3().to_array())
            .geodetic().context("survey pixel position")?;
        let sea = GeoPos::new(ground.lat(), ground.lon(), 0.).unwrap();
        let [east, _, south] = survey.local(sea.ecef());
        let delta = glam::DVec2::new(east, south) - middle;
        let across = delta.perp_dot(along).abs();
        let forward = delta.dot(along);
        let changed = SeaPatch::different(before.normal[i], detail.normal[i]);
        let noisy = SeaPatch::different(before.normal[i], restored.normal[i]);
        rollback += usize::from(noisy);
        if across < 0.35 && (-1.5..1.5).contains(&forward) {
            let bin = ((forward + 1.5) / 0.5) as usize;
            core[bin] += 1;
            core_changed[bin] += usize::from(changed && !noisy);
            // Compare adjacent normal texels well inside the surveyed edge.
            if (i + 1) % width as usize != 0 {
                for (count, shot) in edges.iter_mut().zip([&cold, &detail]) {
                    *count += usize::from(SeaPatch::different(shot.normal[i], shot.normal[i + 1]));
                }
            }
            let j = i * 4;
            let max_delta = |image: &SurveyFrame| {
                (0..3).map(|c| before.color[j + c].abs_diff(image.color[j + c]))
                    .max().unwrap()
            };
            color_changed += usize::from(max_delta(&detail) > max_delta(&restored).saturating_add(3));
        } else if across > 0.75 {
            outside += 1;
            leaked += usize::from(changed && !noisy);
        }
    }

    eprintln!(
        "surveyed path {WAY}: core normal changes {core_changed:?}/{core:?},\
         {color_changed} core color changes above rollback noise,\
         {leaked}/{outside} outside normal changes, {rollback} rollback normal changes"
    );
    for (total, changed) in core.iter().copied().zip(core_changed) {
        assert!(total > 20 && changed > total / 5, "missing continuous path finish");
    }
    eprintln!("concrete core normal edges, pinned {} resolved {}", edges[0], edges[1]);
    assert!(edges[1] > edges[0], "fine pages failed to sharpen the path");
    assert!(color_changed > core.iter().sum::<usize>() / 10, "no visible path");
    assert!(outside > before.depth.len() / 2, "missing adjacent ground");
    assert!(leaked <= outside / 1000, "path finish painted beyond its surveyed width");
    assert!(rollback <= before.depth.len() / 1000, "path normals did not roll back");
    renderer.set_planet(ctx, None, false);
    Ok(())
}

// Hold camera, time and profile across the ordinary (non-ID) draw. The
// raster depth identifies the measured terrain coordinates independently of
// the path shader; the normal attachment isolates its local material effect
// from secondary lighting and post-processing.
struct SurveyFrame {
    color: Vec<u8>,
    depth: Vec<f32>,
    normal: Vec<u32>,
}

// The per-scan miss estimate uses the CPU table at collection time. Use
// actual GPU misses across the entire frame to certify the resolved draw.
fn concrete_feedback(renderer: &Renderer) -> Result<(u64, u64, u64)> {
    let vt = renderer.cc0.virtual_report();
    let cache = &vt["cache"];
    let scan = cache["scans"].as_array().unwrap().iter()
        .find(|scan| scan["source"] == "concrete_floor_worn_001")
        .context("concrete feedback")?;
    Ok((
        scan["samples"].as_u64().unwrap(),
        scan["resident_fine"].as_u64().unwrap(),
        cache["misses"].as_u64().unwrap(),
    ))
}

fn survey_frame(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    camera: &Camera,
    width: u32,
    height: u32,
    label: &str,
    mut warm: Option<&mut UploadQueue>,
) -> Result<SurveyFrame> {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let target = |format| {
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
    let color = target(FORMAT).create_view(&Default::default());
    let depth = target(eo_render::DEPTH_FORMAT).create_view(&Default::default());
    renderer.look.sky.set_clock(20., 0.);
    renderer.look.sky.snap_adaptation();

    let started = Instant::now();
    let mut frames = 0;
    loop {
        frames += 1;
        renderer.update(&ctx.queue, camera);
        assert_eq!(renderer.look.sky.jitter(), [0.; 2]);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        renderer.encode(&mut encoder, &color, None, &depth, None);
        ctx.queue.submit([encoder.finish()]);
        if let Some(uploads) = warm.as_deref_mut() {
            ctx.device.poll(wgpu::PollType::wait_indefinitely())?;
            let (previous, _, previous_misses) = concrete_feedback(renderer)?;
            let _ = uploads.pump(renderer, &ctx.queue);
            let (samples, fine, misses) = concrete_feedback(renderer)?;
            if frames >= 3 && samples > previous && fine > 0 && misses == previous_misses {
                eprintln!(
                    "concrete resolved in {frames} frames, {fine} pages, {} votes, zero misses",
                    samples - previous
                );
                break;
            }
            anyhow::ensure!(
                frames < 96 && started.elapsed() < Duration::from_secs(20),
                "path VT did not resolve after {frames} frames, {samples} votes, {fine} pages, {misses} misses"
            );
        } else if frames == 3 {
            break;
        }
    }

    let z = renderer.scene_depth(&depth);
    assert_eq!(z.texture().size(), size);
    let stride = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("surveyed path depth"),
        size: u64::from(stride) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let depth_texture = z.texture();
    let mut source = depth_texture.as_image_copy();
    source.aspect = wgpu::TextureAspect::DepthOnly;
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        source,
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(height),
            },
        },
        size,
    );
    ctx.queue.submit([encoder.finish()]);
    let depth = eo_render::read_mapped(ctx, &buffer)?
        .chunks_exact(stride as usize)
        .flat_map(|r| r[..(width * 4) as usize].chunks_exact(4))
        .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
        .collect();

    let view = renderer.rt_composite()
        .and_then(|rt| rt.view(eo_render::rt_composite::GSlot::N))
        .context("surveyed path normal attachment")?;
    assert_eq!(view.texture().size(), size);
    assert_eq!(view.texture().format(), wgpu::TextureFormat::Rgb10a2Unorm);
    let normal = read_plane(ctx, &view, 4)?
        .chunks_exact(4)
        .map(|p| u32::from_le_bytes(p.try_into().unwrap()))
        .collect();
    let rgba = read_plane(ctx, &color, 4)?;
    if let Some(dir) = std::env::var_os("EO_PLANET_TEST_FRAMES") {
        std::fs::create_dir_all(&dir)?;
        let file = std::fs::File::create(Path::new(&dir).join(format!("{label}.png")))?;
        let mut png = png::Encoder::new(file, width, height);
        png.set_color(png::ColorType::Rgba);
        png.write_header()?.write_image_data(&rgba)?;
    }
    Ok(SurveyFrame {
        color: rgba,
        depth,
        normal,
    })
}

fn verify_difference(
    name: &str,
    width: u32,
    height: u32,
    baseline: &[u8],
    on: &[u8],
    restored: &[u8],
) {
    let mut changed = 0;
    let mut noise = 0;
    for ((a, b), c) in baseline
        .chunks_exact(4)
        .zip(on.chunks_exact(4))
        .zip(restored.chunks_exact(4))
    {
        let delta = |s: &[u8]| (0..3).map(|i| s[i].abs_diff(a[i])).max().unwrap();
        let n = delta(c);
        changed += u32::from(delta(b) > n.saturating_add(3));
        noise += u32::from(n > 3);
    }
    eprintln!(
        "regional {name} {width}x{height}: {changed} changes above rollback noise, {noise} rollback changes"
    );
    assert!(changed > width * height / 20 && changed > noise);
}
