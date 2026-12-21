//! Regional surface rollback and wave-motion tests using the real renderer.
//! The optional CC0 test also exercises the reader, upload queue and VT pager.
use super::*;
use eo_render::{cc0, pbr_pipeline as pbr, upload::UploadQueue};
use std::time::{Duration, Instant};
use wgpu::util::DeviceExt;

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
    require_serial_gpu_case(false)?;
    let _restore = Restore(pbr::snapshot(), eo_assets::cc0::rough_mips());
    eo_assets::cc0::set_rough_mips(true);
    pbr::set_from_args(&[
        "--virtual-texturing",
        "--virtual-texturing-city",
        "--vt-split-feedback",
    ]);
    check_lighting(Check::Surface(cache))
}

/// The expanded registry freezes process-wide before any receiver pipeline is
/// built. Use a distinct opt-in fixture and a single exact test process.
#[test]
fn planet_regional_surface_uses_expanded_shared_vt() -> Result<()> {
    surveyed_ground_vt(false)
}

#[test]
fn planet_regional_measured_ground_uses_expanded_shared_vt() -> Result<()> {
    surveyed_ground_vt(true)
}

fn surveyed_ground_vt(measured: bool) -> Result<()> {
    let Some(cache) = std::env::var_os("EO_PLANET_TEST_SHARED_VT") else {
        eprintln!("SKIP optional expanded regional VT fixture absent");
        return Ok(());
    };
    let paths = std::env::var_os("EO_PLANET_PATHS")
        .context("EO_PLANET_PATHS must name the surveyed Canberra fixture")?;
    expanded_shared_vt(Path::new(&cache), Path::new(&paths), SharedCase::Paths, measured)
}

#[test]
fn planet_regional_surveyed_asphalt_uses_expanded_shared_vt() -> Result<()> {
    let (Some(cache), Some(berlin)) = (
        std::env::var_os("EO_PLANET_TEST_SHARED_VT"),
        std::env::var_os("EO_PLANET_BERLIN"),
    ) else {
        eprintln!("SKIP optional Berlin surveyed asphalt and expanded VT fixture absent");
        return Ok(());
    };
    expanded_shared_vt(Path::new(&cache), Path::new(&berlin), SharedCase::Asphalt, false)
}

/// Each invocation isolates one original survey edge, including the ground
/// on its far side. A second test in this process would reuse the VT registry.
#[test]
fn planet_regional_bay_parking_uses_expanded_shared_vt() -> Result<()> {
    let (Some(cache), Some(package)) = (
        std::env::var_os("EO_PLANET_TEST_SHARED_VT"),
        std::env::var_os("EO_PLANET_BAY_PARKING"),
    ) else {
        eprintln!("SKIP optional Bay Area parking package and shared VT cache absent");
        return Ok(());
    };
    expanded_shared_vt(Path::new(&cache), Path::new(&package), SharedCase::Parking, false)
}

/// A dedicated exact test invocation; the ordinary raster parking test keeps
/// its own unchanged profile and feedback/resolution assertions.
#[test]
fn planet_regional_bay_parking_secondary_material_hits() -> Result<()> {
    if std::env::var("EO_PLANET_TEST_BAY_TRACE").as_deref() != Ok("1") {
        eprintln!("SKIP optional isolated Bay Area secondary ray fixture");
        return Ok(());
    }
    let cache = std::env::var_os("EO_PLANET_TEST_SHARED_VT").context("prepared shared VT fixture")?;
    let package = std::env::var_os("EO_PLANET_BAY_PARKING").context("Bay parking package")?;
    expanded_shared_vt(Path::new(&cache), Path::new(&package), SharedCase::ParkingTrace, false)
}

#[derive(Clone, Copy)]
enum SharedCase {
    Paths,
    Asphalt,
    Parking,
    ParkingTrace,
}

fn expanded_shared_vt(cache: &Path, package: &Path, case: SharedCase, measured: bool) -> Result<()> {
    let started = Instant::now();
    require_serial_gpu_case(true)?;
    anyhow::ensure!(cache.join("cc0").is_dir(), "expected a prepared CC0 cache");
    let _restore = Restore(pbr::snapshot(), eo_assets::cc0::rough_mips());
    eo_assets::cc0::set_rough_mips(true);
    assert_eq!(eo_assets::cc0::material_res(), 4096);
    pbr::set_from_args(&[
        "--vt-expanded-sources",
        "--virtual-texturing-city",
        "--virtual-texturing",
    ]);
    assert!(pbr::vt_expanded_sources());
    eo_render::virtual_texture::set_upload_budget(4 << 20);
    let _ray_request = RayRequest(rt_scene::wanted());
    rt_scene::set_wanted(true);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    anyhow::ensure!(ctx.bc && ctx.ray_query, "expanded regional proof requires BC and native ray queries");

    let grid = tests::grid();
    let lib = KitLibrary::load()?;
    let (set, authored) = registry(&grid, &lib)?;
    eo_render::virtual_texture::freeze_city_sources_with_shared(authored.materials.gpu.len())?;
    let features = look::ShaderFeatures {
        planet_ground_albedo: measured,
        planet_trace_finishes: matches!(case, SharedCase::ParkingTrace),
        rt_gi: true,
        rt_reflect: true,
        rt_shadows: true,
        physical_materials: true,
        radiance_cache: true,
        surface_lighting: true,
        ..look::ShaderFeatures::NONE
    };
    let run = || {
        let (mut renderer, means) = renderer_and_means(&ctx, &lib, &authored, false)?;
        renderer.set_keep_depth(true);
        let mut options = renderer.look.options;
        options.lighting.rt_gi = true;
        options.lighting.rt_reflect = true;
        options.shadows = true;
        options.rt_shadows = true;
        options.radiance_cache = true;
        options.physical_materials = true;
        renderer.look.set_options(&ctx.device, options);
        let (width, height) = if matches!(case, SharedCase::Asphalt | SharedCase::Parking)
            || std::env::var_os("EO_PLANET_TEST_FRAMES").is_some()
        {
            (1920, 1080)
        } else {
            (W, H)
        };
        compare_shared(
            &ctx, &mut renderer, (set, authored.clone()), &means,
            cache, package, width, height, case, measured, started,
        )
    };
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

const REGIONAL_SCANS: [&str; 2] = ["park_dirt", "gravel_floor_03"];

fn ground_arm(measured: bool) -> &'static str {
    if measured { "ground-measured" } else { "ground-legacy" }
}

fn compare_shared(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    palette: (Arc<KitSet>, Arc<AuthoredSet>),
    means: &[[f32; 3]],
    cache: &Path,
    package: &Path,
    width: u32,
    height: u32,
    case: SharedCase,
    measured: bool,
    started: Instant,
) -> Result<()> {
    use eo_assets::{cc0::Cc0Manifest, virtual_texture as vt};
    assert_eq!(renderer.look.compiled_features().planet_ground_albedo, measured,
        "expanded VT renderer dropped the independently requested ground mode");
    // The source metadata, the content-keyed pager, and the renderer's
    // resident source receipt describe different parts of the same contract.
    let finish = match case {
        SharedCase::Paths => "concrete_floor_worn_001",
        SharedCase::Asphalt | SharedCase::Parking | SharedCase::ParkingTrace => "clean_asphalt",
    };
    for name in REGIONAL_SCANS.into_iter().chain([finish]) {
        let asset = Cc0Manifest::get().asset(name).context("missing scan provenance")?;
        assert_eq!(asset.licence, "CC0-1.0");
        assert!(!asset.page.is_empty() && !asset.authors.is_empty());
        for role in ["albedo", "normal", "arm"] {
            let file = asset.file(role).context("missing regional PBR map")?;
            assert!(eo_assets::cc0::is_4k_resolution(&file.resolution));
            assert_eq!(file.sha256.len(), 64);
        }
        eprintln!("shared regional source {name}: {} {}", asset.page, asset.licence);
        assert!(eo_render::virtual_texture::city_source(name), "{name} was not admitted");
    }

    if matches!(case, SharedCase::ParkingTrace) {
        assert!(!measured, "isolate surveyed secondary finish from base trace repaint");
        assert!(renderer.look.compiled_features().planet_trace_finishes);
        return compare_parking_trace(ctx, renderer, palette, means, cache, package, started);
    }

    // Twin Peaks has surveyed slopes in the planetary detail cut and no
    // package-dependent buildings or footways. Select an actual mixed soil
    // and gravel receiver from its elevation mesh before rendering.
    let position = parse_pos("37.7545,-122.4477,300")?;
    let opts = Options {
        on: true, start: Some(position), no_cache: true, lumen: true,
        surface_detail: true, ..Default::default()
    };
    let mut cook = Cook::new(&opts, None)?;
    let cut = cook.build(position, None)?;
    assert!(cut.scene.objects.is_empty());
    assert!(cut.scene.surveyed_paths().is_empty());
    assert!(cut.scene.direct_ground_layers().is_none());
    let camera = mixed_slope_camera(&cook, &cut, width, height)?;

    renderer.set_planet(ctx, Some(&cut.scene), false);
    assert!(renderer.attach_cc0(ctx) > 0);
    renderer.cc0.set_options(cc0::RUN_DEFAULT);
    assert_shared_ground(renderer, false)?;
    let parking = matches!(case, SharedCase::Parking)
        .then(|| BayParking::prepare(package, palette.clone())).transpose()?;
    let unpublished = if let Some(bay) = &parking {
        assert_eq!((width, height), (1920, 1080));
        bay.unpublished(ctx, renderer)?
    } else {
        survey_frame(ctx, renderer, &camera, width, height, "shared-ground-unpublished", None)?
    };
    let started = Instant::now();
    let mut runtime = crate::cc0_runtime::Cc0Runtime::start(
        Some(cache.to_owned()), started, vec![], cut.scene.direct_ground_layers(),
    );
    if parking.is_some() {
        runtime.hold_backing();
    }
    let mut uploads = UploadQueue::new(32 << 20);
    while !runtime.settled() {
        anyhow::ensure!(
            started.elapsed() < Duration::from_secs(240),
            "expanded city 4K queue did not settle, {}", runtime.report()
        );
        assert_shared_ground(renderer, false)?;
        runtime.pump(renderer, &ctx.queue, &mut uploads, &palette.1.materials, Some(means));
        let (stats, done) = uploads.pump(renderer, &ctx.queue);
        runtime.after_pump(&done);
        if stats.bytes > 0 {
            ctx.queue.submit([]);
            ctx.device.poll(wgpu::PollType::wait_indefinitely())?;
        } else {
            std::thread::yield_now();
        }
    }
    let report = runtime.report();
    eprintln!("expanded regional runtime: {report}");
    assert_eq!(report["all_sources_loaded"], true, "{report}");
    assert_eq!(report["material_res"], vt::SIDE as u64);
    let pinned_soil = parking.as_ref().map(|bay| -> Result<_> {
        let status = renderer.planet_surface_status().context("parking upload")?;
        assert_eq!(status["last_bound_scans"], false, "upload reported as a draw");
        let result = bay.pinned_ground(ctx, renderer)?;
        runtime.release_backing(renderer);
        let status = renderer.planet_surface_status().unwrap();
        assert_eq!(status["surveyed_paths"]["scans"][0]["last_bound"], false);
        assert_eq!(status["surveyed_paths"]["scans"][0]["backing"]["ready"], true);
        Ok(result)
    }).transpose()?;
    assert_shared_ground(renderer, true)?;
    let ready = renderer.cc0.virtual_report();
    let registration = &ready["registration"];
    let paged = &ready["cache"];
    assert_eq!(ready["requested"], true, "{ready}");
    assert_eq!(ready["compiled"], true, "{ready}");
    assert_eq!(ready["active"], true, "{ready}");
    assert_eq!(registration["shared_requested"], true, "{registration}");
    assert_eq!(registration["shared_active"], true, "{registration}");
    assert_eq!(registration["deferred_reason"], serde_json::Value::Null);
    assert_eq!(registration["requested_sources"], registration["admitted_sources"]);
    assert!(registration["deferred_sources"].as_array().unwrap().is_empty());
    let scans = paged["scans"].as_array().context("shared scans")?;
    let admitted = registration["admitted_sources"].as_array().context("shared registration")?;
    assert!(scans.len() > 27);
    assert_eq!(scans.len(), admitted.len());
    assert_eq!(paged["atlas_slices"], 4);
    assert_eq!(paged["all_scans_pageable"], true, "{paged}");
    assert!(paged["fallback_sources"].as_array().unwrap().is_empty());
    assert_eq!(paged["pinned_pages"].as_u64().unwrap(), (scans.len() * vt::PINNED) as u64);
    for (scan, name) in scans.iter().zip(admitted) {
        assert_eq!(&scan["source"], name);
        assert_eq!(scan["pageable"], true, "{scan}");
        assert_eq!(scan["fallback"], false, "{scan}");
        assert_eq!(scan["pinned"].as_u64().unwrap(), vt::PINNED as u64, "{scan}");
        assert_eq!(scan["resident_fine"], 0, "{scan}");
    }
    eprintln!("expanded regional negotiated cache: {ready}");

    if let Some(bay) = parking {
        let (pinned_off, reference) = pinned_soil.context("pinned ground reference")?;
        return bay.compare(ctx, renderer, &mut uploads, &unpublished, pinned_off, reference);
    }
    if matches!(case, SharedCase::Asphalt) {
        renderer.set_planet(ctx, None, false);
        return compare_surveyed_asphalt(ctx, renderer, palette, package, width, height, &mut uploads);
    }

    renderer.cc0.set_options(cc0::RUN_DEFAULT & !cc0::RUN_GROUND);
    assert_shared_ground(renderer, false)?;
    let masked = survey_frame(ctx, renderer, &camera, width, height, "shared-ground-masked", None)?;
    let check_paint = |r: &Renderer, enabled: bool, changes: u64| {
        let surface = r.planet_surface_status().unwrap();
        let a = &surface["ground_albedo"];
        assert_eq!(r.look.compiled_features().planet_ground_albedo, measured);
        assert_eq!(a["requested"], measured);
        assert_eq!(a["transfer_blocked"], false, "{a}");
        assert_eq!(r.cc0.run_bits() & cc0::RUN_GROUND != 0, enabled);
        assert_eq!(a["last_update_measured"], measured && enabled, "{a}");
        assert_eq!(a["trace_repaints"], if measured { changes } else { 0 }, "{a}");
        if measured {
            assert_eq!(a["scan_means_linear"].as_array().unwrap().len(), 2);
        }
    };
    check_paint(renderer, false, 0);
    let _ = uploads.pump(renderer, &ctx.queue);
    let withheld = renderer.cc0.virtual_report();
    for name in REGIONAL_SCANS {
        let scan = feedback_scan(&withheld, name)?;
        assert_eq!(scan["samples"], feedback_scan(&ready, name)?["samples"], "masked {name} votes");
        assert_eq!(scan["resident_fine"], 0, "{scan}");
    }
    renderer.cc0.set_options(cc0::RUN_DEFAULT);
    let pinned = survey_frame(ctx, renderer, &camera, width, height, "shared-ground-pinned", None)?;
    check_paint(renderer, true, 1);
    let _ = uploads.pump(renderer, &ctx.queue);
    let demand = renderer.cc0.virtual_report();
    for name in REGIONAL_SCANS {
        let scan = feedback_scan(&demand, name)?;
        let before = feedback_scan(&withheld, name)?;
        assert!(scan["samples"].as_u64().unwrap() > before["samples"].as_u64().unwrap(),
            "no visible {name} demand: {scan}");
        assert!(scan["estimated_misses"].as_u64().unwrap() > 0, "no cold {name} misses: {scan}");
        assert_eq!(scan["resident_fine"], 0, "{scan}");
    }
    assert!(demand["cache"]["misses"].as_u64().unwrap() > 0, "{demand}");
    eprintln!("expanded regional cold feedback: {demand}");
    let detail = survey_frame_for_scans(
        ctx, renderer, &camera, width, height, "shared-ground-resolved",
        Some(&mut uploads), &REGIONAL_SCANS,
    )?;
    assert_shared_ground(renderer, true)?;
    let surface = renderer.planet_surface_status().unwrap();
    assert!(surface["traced_submissions"].as_u64().unwrap() > 0);
    check_paint(renderer, true, 1);
    // The two exact test processes hold the full scan path on. Read the
    // resolved attachment without another update, encode or VT pump.
    if let Some(root) = std::env::var_os("EO_PLANET_TEST_FRAMES") {
        assert_eq!((width, height), (1920, 1080));
        assert_eq!(renderer.cc0.run_bits(), cc0::RUN_DEFAULT | cc0::RUN_ON);
        let dir = Path::new(&root).join(ground_arm(measured));
        let view = renderer.rt_composite()
            .and_then(|rt| rt.view(eo_render::rt_composite::GSlot::B))
            .context("resolved terrain diffuse response")?;
        let tex = view.texture();
        assert_eq!(tex.format(), wgpu::TextureFormat::Rgba16Float);
        assert_eq!((tex.width(), tex.height()), (width, height));
        let bytes = read_plane(ctx, &view, 8)?;
        assert_eq!(bytes.len(), width as usize * height as usize * 8);
        // ground_receiver writes albedo * (1 - Fresnel) * AO / pi.
        // This is the linear diffuse response, not the post-exposure colour.
        let mut sums = [0.0_f64; 3];
        for pixel in bytes.chunks_exact(8) {
            for (sum, c) in sums.iter_mut().zip(pixel.chunks_exact(2)) {
                let v = eo_render::ambient_bake::f16_value(u16::from_le_bytes([c[0], c[1]]));
                assert!(v.is_finite() && v >= 0., "invalid ground response");
                *sum += f64::from(v);
            }
        }
        let rgb = sums.map(|v| v / f64::from(width * height));
        assert!(rgb.iter().all(|x| *x > 0.));
        let raw = "shared-ground-resolved.rgba16f";
        std::fs::write(dir.join(raw), &bytes)?;
        let receipt = serde_json::json!({
            "width":width, "height":height, "requested":measured,
            "compiled":renderer.look.compiled_features().planet_ground_albedo,
            "ground_albedo":surface["ground_albedo"], "run_bits":renderer.cc0.run_bits(),
            "scans":surface["source"], "backing":surface["scan_backing"],
            "eye":camera.eye.to_array(), "view_projection":camera.view_proj().to_cols_array(),
            "normal_sha256":eo_assets::glb::sha256_hex(bytemuck::cast_slice(&detail.normal)),
            "depth_sha256":eo_assets::glb::sha256_hex(bytemuck::cast_slice(&detail.depth)),
            "rgba8_srgb_sha256":eo_assets::glb::sha256_hex(&detail.color),
            "response_file":raw, "response_sha256":eo_assets::glb::sha256_hex(&bytes),
            "response":"top-down little-endian RGBA16F, RGB = albedo * (1 - Fresnel) * AO / pi",
            "mean_linear_response":rgb
        });
        std::fs::write(dir.join("shared-ground-resolved.json"), serde_json::to_vec_pretty(&receipt)?)?;
    }
    assert_eq!(surface["surface_bytes"], surface["surface_gpu_bytes"]);
    assert_eq!(renderer.planet_lighting_status().unwrap()["live"], true);
    let resolved = renderer.cc0.virtual_report();
    for name in REGIONAL_SCANS {
        let a = feedback_scan(&demand, name)?;
        let b = feedback_scan(&resolved, name)?;
        assert!(b["samples"].as_u64().unwrap() > a["samples"].as_u64().unwrap());
        assert!(b["resident_fine"].as_u64().unwrap() > 0, "{b}");
        assert_eq!(b["pinned"].as_u64().unwrap(), vt::PINNED as u64);
        assert_eq!(b["fallback"], false);
    }
    assert_eq!(resolved["cache"]["failed"], 0, "{resolved}");
    let transfers = &resolved["cache"]["transfers"];
    let start = &demand["cache"];
    let writes = transfers["texture_writes"].as_u64().unwrap()
        - start["transfers"]["texture_writes"].as_u64().unwrap();
    let uploaded = resolved["cache"]["uploaded_pages"].as_u64().unwrap()
        - start["uploaded_pages"].as_u64().unwrap();
    let fills = transfers["fill_frames"].as_u64().unwrap()
        - start["transfers"]["fill_frames"].as_u64().unwrap();
    assert!(writes > 0 && writes <= 3 * uploaded);
    if (width, height) == (1920, 1080) { assert!(fills > 0, "{transfers}"); }
    if fills > 0 {
        assert!(writes < 3 * uploaded, "no adjacent transfers coalesced: {transfers}");
    }
    assert_eq!(resolved["cache"]["atlas_mip1_slots"], 576);
    let need = resolved["cache"]["last_fine_demand"].as_u64().unwrap();
    let got = resolved["cache"]["resident_fine"].as_u64().unwrap();
    assert!(need > 0 && need <= got, "{resolved}");
    if need + resolved["cache"]["pinned_pages"].as_u64().unwrap() > 2500 {
        assert!(resolved["cache"]["atlas_mip1_resident"].as_u64().unwrap() > 0);
    }
    assert!(resolved["cache"]["resident_fine"].as_u64().unwrap()
        <= resolved["cache"]["fine_capacity"].as_u64().unwrap());
    eprintln!("expanded regional resolved feedback: {resolved}");

    renderer.cc0.set_options(cc0::RUN_DEFAULT & !cc0::RUN_GROUND);
    let restored = survey_frame(ctx, renderer, &camera, width, height, "shared-ground-restored", None)?;
    check_paint(renderer, false, 2);
    assert_shared_ground(renderer, false)?;
    let normals = |a: &SurveyFrame, b: &SurveyFrame| {
        a.normal.iter().zip(&b.normal).filter(|(x, y)| SeaPatch::different(**x, **y)).count()
    };
    for frame in [&unpublished, &masked, &pinned, &detail, &restored] {
        assert_eq!(frame.depth, masked.depth, "ground texture residency changed the depth");
        assert!(frame.depth.iter().all(|z| z.is_finite() && *z > 0.));
        assert!(frame.normal.iter().all(|n| n >> 30 == 2), "camera did not see opaque terrain");
    }
    let coarse = normals(&masked, &pinned);
    let refined = normals(&pinned, &detail);
    let rollback = normals(&masked, &restored);
    let cold_rollback = normals(&unpublished, &masked);
    let count = detail.normal.len();
    eprintln!("shared pathless ground: {coarse}/{count} pinned fallback normal changes, {refined}/{count} refined normals, {rollback} mask rollback, {cold_rollback} unpublished-to-mask");
    assert!(coarse > count / 1000 && coarse > rollback, "pinned fallback did not reach the visible receiver");
    assert!(refined > count / 100 && refined > rollback * 5, "fine pages did not change the visible receiver");
    assert!(rollback <= count / 1000 && cold_rollback <= count / 1000);
    verify_difference("expanded soil/gravel", width, height, &masked.color, &detail.color, &restored.color);
    renderer.set_planet(ctx, None, false);
    renderer.cc0.set_options(cc0::RUN_DEFAULT);

    compare_surveyed_path(ctx, renderer, palette, package, width, height, &mut uploads, true)
}

fn assert_shared_ground(renderer: &Renderer, ground_ready: bool) -> Result<()> {
    let surface = renderer.planet_surface_status().context("shared regional receiver")?;
    assert_eq!(surface["active"], true, "{surface}");
    assert_eq!(surface["early_direct_eligible"], false, "{surface}");
    assert_eq!(surface["early_ground"], false, "{surface}");
    assert_eq!(surface["virtual_scans"], serde_json::json!([true, true]), "{surface}");
    assert_eq!(surface["ground_ready"], ground_ready, "{surface}");
    if ground_ready {
        assert_eq!(surface["scan_resolution"], eo_assets::virtual_texture::TILE as u64);
        for scan in surface["scan_backing"].as_array().context("regional backing")? {
            assert_eq!(scan["source"], "virtual", "{scan}");
            assert_eq!(scan["ready"], true, "{scan}");
        }
    } else if !renderer.cc0.is_on() {
        assert_eq!(renderer.cc0.run_bits(), 0);
        assert_eq!(renderer.cc0.virtual_report()["active"], false);
    }
    Ok(())
}

// Use the exact regional stencil on the surveyed mesh. A middle-weight
// mineral slope gives both scans nonzero contributions in the same view.
fn mixed_slope_camera(cook: &Cook, cut: &Cut, width: u32, height: u32) -> Result<Camera> {
    let frame = cut.scene.frame;
    let mut best: Option<(f64, glam::DVec3, f64)> = None;
    for patch in cook.stream.patches().values().filter(|p| p.tile.id.level() == DETAIL_LEVEL) {
        let p = |x, y| glam::DVec3::from_array(frame.local(patch.point(x, y)));
        for y in 1..INTERVALS {
            for x in 1..INTERVALS {
                let point = p(x, y);
                let u = p(x + 1, y) - p(x - 1, y);
                let v = p(x, y + 1) - p(x, y - 1);
                let ny = u.cross(v).normalize().y.abs();
                if !(0.77..0.89).contains(&ny) || patch.tile.height_msl(x, y) < 2. {
                    continue;
                }
                let score = (ny - 0.83).abs() + point.x.hypot(point.z) * 0.00001;
                if best.as_ref().is_none_or(|(old, _, _)| score < *old) {
                    best = Some((score, point, ny));
                }
            }
        }
    }
    let (_, point, ny) = best.context("no mixed soil/gravel slope in surveyed detail cut")?;
    let floor = cut.ground.support(point.x, point.z).context("mixed slope collision")?;
    assert!((floor - point.y).abs() < 0.001);
    eprintln!("shared slope camera point {point:?}, surveyed normal y={ny}");
    let mut camera = Camera::new(
        glam::Vec3::new(point.x as f32, floor as f32 + 3., point.z as f32),
        0.42, -1.52, width as f32 / height as f32,
    );
    camera.fov_y_deg = 54.;
    Ok(camera)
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
            ctx, renderer, palette, Path::new(&paths), width, height, &mut uploads, false,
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
    shared: bool,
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
        assert!(!renderer.set_planet(ctx, None, false));
        let before = renderer.cc0.virtual_report();
        assert!(renderer.set_planet(ctx, Some(scene), false));
        assert!(!renderer.set_planet(ctx, Some(scene), false));
        if shared {
            let after = renderer.cc0.virtual_report();
            let cache = &after["cache"];
            assert_eq!(cache["generation"], before["cache"]["generation"].as_u64().unwrap() + 1);
            assert_eq!(cache["pending"], 0);
            assert_eq!(cache["resident_fine"], before["cache"]["resident_fine"]);
            assert!(cache["transfers"]["retiring_reads"].as_u64().unwrap() <= 48);
        }
        if enabled {
            // Reclaim readback slots from retired cuts. Keep this cut installed
            // from the pinned reference through the resolved capture.
            let _ = uploads.pump(renderer, &ctx.queue);
            let (votes_before, _, misses_before) = concrete_feedback(renderer)?;
            let vt_before = renderer.cc0.virtual_report();
            let previous = feedback_scan(&vt_before, "concrete_floor_worn_001")?;
            cold = Some(survey_frame(
                ctx, renderer, &camera, width, height, "path-concrete-cold", None,
            )?);
            let _ = uploads.pump(renderer, &ctx.queue);
            let (samples, fine, misses) = concrete_feedback(renderer)?;
            assert!(samples > votes_before && fine == 0 && misses > misses_before,
                "expected fresh cold concrete demand");
            let vt_after = renderer.cc0.virtual_report();
            let now = feedback_scan(&vt_after, "concrete_floor_worn_001")?;
            assert!(now["estimated_misses"].as_u64().unwrap()
                > previous["estimated_misses"].as_u64().unwrap(), "expected concrete page misses");
        }
        let image = if shared && !enabled {
            // Both off frames must resolve the soil before comparing the
            // surveyed stripe with the adjacent ground.
            survey_frame_for_scans(
                ctx, renderer, &camera, width, height, label, Some(&mut *uploads), &["park_dirt"],
            )?
        } else {
            survey_frame(
                ctx, renderer, &camera, width, height, label, enabled.then_some(&mut *uploads),
            )?
        };
        let surface = renderer.planet_surface_status().context("path ground draw")?;
        assert_eq!(surface["paths_bound"], enabled, "{surface}");
        assert_eq!(surface["ground_ready"], true, "{surface}");
        if shared {
            assert_shared_ground(renderer, true)?;
        } else {
            assert_eq!(surface["scan_resolution"], 4096);
        }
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


// Read the actual regional scene's ray-query material and an independent
// committed geometry intersection. No synthetic triangle or raster proxy
// can satisfy this check. The case uses the shader's dielectric hit ABI.
const PARKING_RAYS: &str = r#"
@group(1) @binding(0) var<storage, read> parking_rays: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> parking_hits: array<vec4u>;
@compute @workgroup_size(32)
fn parking_probe(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&parking_rays)) { return; }
    let i = id.x * 5u;
    let o = parking_rays[id.x].xyz;
    let d = vec3f(0., -1., 0.);
    parking_hits[i] = vec4u(0xffffffffu);
    for (var j = 1u; j < 5u; j++) { parking_hits[i + j] = vec4u(0u); }
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, 0.001, 6., o, d));
    while (rayQueryProceed(&rq)) {}
    let raw = rayQueryGetCommittedIntersection(&rq);
    if (raw.kind != RAY_QUERY_INTERSECTION_TRIANGLE || (raw.instance_custom_data & RT_DYN_BIT) != 0u) { return; }
    let g = rt_geos[raw.instance_custom_data + raw.geometry_index];
    parking_hits[i] = vec4u(raw.instance_custom_data, raw.geometry_index, raw.primitive_index, g.kind & 255u);
    parking_hits[i + 1u] = vec4u(g.base_vertex, g.first_index, g.material, select(0u, 1u, lk_regional_view()));
    let h = rt_secondary_hit_ex(o, d, 0.001, 6., false, 0.);
    parking_hits[i + 2u] = bitcast<vec4u>(vec4f(h.albedo, h.rough));
    parking_hits[i + 3u] = bitcast<vec4u>(vec4f(h.n, h.t));
    parking_hits[i + 4u] = vec4u(bitcast<u32>(raw.t), h.flags, bitcast<u32>(h.metal), select(0u, 1u, h.hit));
}
"#;

type ParkingHit = [u32; 20];

struct ParkingRayProbe {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    out: wgpu::Buffer,
    read: wgpu::Buffer,
    count: u32,
}

impl ParkingRayProbe {
    fn new(ctx: &GpuContext, renderer: &Renderer, rays: &[[f32; 4]]) -> Result<Self> {
        let scene = renderer.view_rt_scene().context("regional ray scene not attached")?;
        let d = &ctx.device;
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("surveyed parking ray queries"),
            entries: &[true, false].map(|read_only| wgpu::BindGroupLayoutEntry {
                binding: u32::from(!read_only),
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }),
        });
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&layout)],
            immediate_size: 0,
        });
        let src = rt_scene::module_source(PARKING_RAYS);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("real regional parking material queries"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: Some(&pipeline_layout), module: &module,
            entry_point: Some("parking_probe"), compilation_options: Default::default(), cache: None,
        });
        let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(rays), usage: wgpu::BufferUsages::STORAGE,
        });
        let size = (rays.len() * size_of::<ParkingHit>()) as u64;
        let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage, mapped_at_creation: false,
        });
        let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() },
            ],
        });
        Ok(Self { pipeline, group, out, read, count: rays.len() as u32 })
    }

    fn read(&self, ctx: &GpuContext, renderer: &Renderer) -> Result<Vec<ParkingHit>> {
        let scene = renderer.view_rt_scene().context("current regional ray scene")?;
        assert!(scene.live());
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &self.group, &[]);
            pass.dispatch_workgroups(self.count.div_ceil(32), 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.out, 0, &self.read, 0, self.out.size());
        ctx.queue.submit([enc.finish()]);
        let hits: Vec<ParkingHit> = bytemuck::pod_collect_to_vec(&eo_render::read_mapped(ctx, &self.read)?);
        assert_eq!(hits.len(), self.count as usize);
        Ok(hits)
    }
}

fn parking_ground_hit(hit: &ParkingHit) -> bool {
    let f = |i| f32::from_bits(hit[i]);
    hit[3] == ObjectKind::Terrain as u32 && hit[6] == 0 && hit[7] == 1 && hit[19] == 1
        && (f(16) - 3.).abs() < 0.02 && (f(15) - f(16)).abs() < 1e-5
        && f(18) == 0. && f(13) > 0.
        && hit[8..17].iter().all(|v| f32::from_bits(*v).is_finite())
}

fn parking_finish(hit: &ParkingHit) -> [f32; 4] {
    std::array::from_fn(|i| f32::from_bits(hit[8 + i]))
}

fn same_parking_hit(a: &ParkingHit, b: &ParkingHit) {
    assert!(parking_ground_hit(a) && parking_ground_hit(b), "lost terrain hit: {a:?} {b:?}");
    // A replacement TLAS can allocate different instance slots. Its actual
    // triangle, packed terrain range and committed world-space depth must agree.
    assert_eq!(&a[1..8], &b[1..8], "survey changed the intersected geometry");
    assert_eq!(a[17..], b[17..], "survey changed flags/metal/hit");
    for i in 12..=16 {
        assert!((f32::from_bits(a[i]) - f32::from_bits(b[i])).abs() < 1e-5,
            "survey changed the hit depth or normal at channel {i}");
    }
}

fn compare_parking_trace(
    ctx: &GpuContext, renderer: &mut Renderer, palette: (Arc<KitSet>, Arc<AuthoredSet>),
    means: &[[f32; 3]], cache: &Path, package: &Path, started: Instant,
) -> Result<()> {
    let limit = || -> Result<()> {
        anyhow::ensure!(started.elapsed() < Duration::from_secs(55), "parking ray test exceeded its device slot");
        Ok(())
    };
    let bay = BayParking::prepare(package, palette.clone())?;
    // Independently classify a dense set of vertical ground rays near the
    // source edge. Hold their origins across every cut and residency change.
    let mut rays = Vec::new();
    let mut interiors = Vec::new();
    for j in -6..=6 {
        for i in -6..=6 {
            let x = f64::from(bay.camera.eye.x) + (f64::from(i) + 0.23) * 0.36;
            let z = f64::from(bay.camera.eye.z) + (f64::from(j) - 0.17) * 0.36;
            let floor = bay.off.ground.support(x, z).context("parking ray ground support")?;
            assert!((floor - bay.on.ground.support(x, z).context("same parking support")?).abs() < 0.001);
            let geo = bay.off.scene.frame.world([x, floor, z]).geodetic().context("parking ray oracle")?;
            let [e, _, s] = bay.survey.local(GeoPos::new(geo.lat(), geo.lon(), 0.).unwrap().ecef());
            let distance = eo_kit::frame::signed_distance_to_footprint(e, s, &bay.ring);
            if distance.abs() < 0.35 || geo.height() < 0.05 { continue; }
            rays.push([x as f32, (floor + 3.) as f32, z as f32, 0.]);
            interiors.push(distance < 0.);
        }
    }
    assert!(rays.len() >= 20);
    assert!(renderer.set_planet(ctx, Some(&bay.off.scene), false));
    assert!(renderer.attach_cc0(ctx) > 0);
    renderer.cc0.set_options(cc0::RUN_DEFAULT);
    let probe = ParkingRayProbe::new(ctx, renderer, &rays)?;
    let draw = |renderer: &mut Renderer, label: &str, attached: bool, active: bool, changes: u64| -> Result<(Vec<ParkingHit>, serde_json::Value)> {
        limit()?;
        survey_readback(ctx, renderer, &bay.camera, 320, 180, label, None, &[], 1)?;
        let lighting = renderer.planet_lighting_status().context("current regional lighting")?;
        let status = lighting["trace_finishes"].clone();
        assert_eq!(lighting["live"], true, "{label}: {lighting}");
        assert_eq!(status["requested"], true);
        assert_eq!(status["attached"], attached, "{label}: {status}");
        assert_eq!(status["active"], active, "{label}: {status}");
        if attached {
            assert_eq!(status["updates"], changes, "{label}: {status}");
            assert_eq!(status["published_scans"].as_array().unwrap().len(), usize::from(active));
            if active {
                assert!(status["traced_submissions_since_refresh"].as_u64().unwrap() > 0);
                assert!(status["secondary_pass_submissions_since_refresh"].as_u64().unwrap() > 0);
            }
        }
        Ok((probe.read(ctx, renderer)?, status))
    };

    let (cold, _) = draw(renderer, "parking-ray-unpublished-off", false, false, 0)?;
    let ground: Vec<_> = cold.iter().enumerate().filter_map(|(i, h)| parking_ground_hit(h).then_some(i)).collect();
    let inside = ground.iter().filter(|&&i| interiors[i]).count();
    let outside = ground.len() - inside;
    assert!(inside >= 8 && outside >= 8, "missing dry surveyed terrain rays {inside}/{outside}");
    let equivalent = |hits: &[ParkingHit]| {
        for &i in &ground {
            same_parking_hit(&cold[i], &hits[i]);
            assert_eq!(parking_finish(&cold[i]), parking_finish(&hits[i]), "unexpected material at ray {i}");
        }
    };
    assert!(renderer.set_planet(ctx, Some(&bay.on.scene), false));
    let (unpublished, _) = draw(renderer, "parking-ray-unpublished-on", true, false, 0)?;
    bay.check_binding(renderer, false)?;
    equivalent(&unpublished);

    let mut runtime = crate::cc0_runtime::Cc0Runtime::start(
        Some(cache.to_owned()), Instant::now(), vec![], bay.on.scene.direct_ground_layers(),
    );
    let mut uploads = UploadQueue::new(32 << 20);
    while !runtime.settled() {
        limit()?;
        runtime.pump(renderer, &ctx.queue, &mut uploads, &palette.1.materials, Some(means));
        let (stats, done) = uploads.pump(renderer, &ctx.queue);
        runtime.after_pump(&done);
        if stats.bytes != 0 {
            ctx.queue.submit([]);
            ctx.device.poll(wgpu::PollType::wait_indefinitely())?;
        } else { std::thread::yield_now(); }
    }
    assert_eq!(runtime.report()["all_sources_loaded"], true);
    let vt = renderer.cc0.virtual_report();
    assert_eq!(vt["registration"]["shared_active"], true);
    let asphalt = feedback_scan(&vt, "clean_asphalt")?;
    assert_eq!(asphalt["fallback"], false);
    assert_eq!(asphalt["pageable"], true);
    assert_eq!(asphalt["pinned"], eo_assets::virtual_texture::PINNED as u64);
    // Publication has arrived at the renderer, but no new frame has used it.
    assert_eq!(renderer.planet_lighting_status().unwrap()["trace_finishes"]["active"], false);
    assert!(!renderer.set_planet(ctx, Some(&bay.on.scene), false));
    let (mapped, status) = draw(renderer, "parking-ray-published-on", true, true, 1)?;
    bay.check_binding(renderer, true)?;
    let scan = &status["published_scans"][0];
    assert_eq!(scan["name"], "clean_asphalt");
    let emitted: [f32; 4] = serde_json::from_value(scan["linear_rgb_and_roughness"].clone())?;
    // Read the pinned material independently of the renderer's publication
    // path, so a misrouted scan cannot validate its own reported colour.
    let def = eo_assets::cc0::MATERIAL_SETS.into_iter()
        .find(|d| d.id == "clean_asphalt").context("registered asphalt source")?;
    let cpu = eo_assets::virtual_texture::load_city_scan(
        &eo_assets::cc0::root().unwrap_or_default(), &def, Some(cache), false,
    )?;
    assert!(cpu.cached && cpu.pageable() && !cpu.fallback);
    let [r, g, b, rough, ..] = cpu.means;
    let expected = [r, g, b, rough.clamp(0.65, 0.95)];
    assert_eq!(emitted, expected, "secondary table differs from the verified asphalt pack");
    let mut changed = 0;
    let mut rough_changed = 0;
    for &i in &ground {
        same_parking_hit(&cold[i], &mapped[i]);
        let old = parking_finish(&cold[i]);
        let new = parking_finish(&mapped[i]);
        if interiors[i] {
            for (a, b) in new.into_iter().zip(expected) {
                assert!((a - b).abs() < 1e-5, "wrong mapped scan at ray {i}: {new:?} vs {expected:?}");
            }
            changed += usize::from((0..3).any(|c| (new[c] - old[c]).abs() > 1e-4));
            rough_changed += usize::from((new[3] - old[3]).abs() > 1e-5);
        } else {
            assert_eq!(new, old, "surveyed material escaped its source ring at ray {i}");
        }
    }
    assert!(changed > inside / 2, "mapped albedo did not change on the surveyed receivers");
    if (expected[3] - 0.9).abs() > 1e-5 {
        assert_eq!(rough_changed, inside, "mapped dielectric roughness did not reach the hit");
    }
    eprintln!("parking way {}: actual terrain hits inside {inside}, outside {outside}, changed RGB {changed}, roughness {rough_changed}, mean {expected:?}", bay.lot);

    renderer.cc0.set_options(cc0::RUN_DEFAULT & !cc0::RUN_GROUND);
    let (masked, _) = draw(renderer, "parking-ray-ground-off", true, false, 2)?;
    equivalent(&masked);
    renderer.cc0.set_options(cc0::RUN_DEFAULT);
    let matches_mapped = |hits: &[ParkingHit]| {
        for &i in &ground {
            same_parking_hit(&mapped[i], &hits[i]);
            assert_eq!(parking_finish(&mapped[i]), parking_finish(&hits[i]));
        }
    };
    let (again, _) = draw(renderer, "parking-ray-ground-on", true, true, 3)?;
    matches_mapped(&again);

    assert!(renderer.set_planet(ctx, Some(&bay.off.scene), false));
    let (retired, _) = draw(renderer, "parking-ray-cut-retired", false, false, 0)?;
    equivalent(&retired);
    assert!(renderer.set_planet(ctx, Some(&bay.on.scene), false));
    let (fresh, _) = draw(renderer, "parking-ray-cut-fresh", true, true, 1)?;
    matches_mapped(&fresh);
    renderer.set_planet(ctx, None, false);
    limit()
}

struct BayParking {
    off: Cut,
    on: Cut,
    survey: LocalFrame,
    lot: u64,
    ring: Vec<eo_kit::frame::P2>,
    camera: Camera,
}

impl BayParking {
    fn prepare(package: &Path, palette: (Arc<KitSet>, Arc<AuthoredSet>)) -> Result<Self> {
        use eo_kit::frame::P2;
        use std::io::Read;
        let pkg = Package::open(&DataPaths::discover()?.repo_root, package)?;
        let meta = pkg.osm.as_ref().context("Bay Area OSM source")?;
        let (default_lot, expected): (u64, &[u64]) = match meta.sha256.as_str() {
            "111fff17db9f0dc9335d039b5349509005732ee116f896493d5f072baabad237" =>
                (1257062590, &[43676145, 1257062590, 1330449916]),
            "aac9e6cc8d7282aaddfe420458defa3b4245c1967f18083228994fcd9df509cd" =>
                (366411792, &[366411792]),
            _ => anyhow::bail!("unrecognized Bay Area survey"),
        };
        let lot = std::env::var_os("EO_PLANET_TEST_LOT")
            .map(|v| v.to_string_lossy().parse::<u64>()).transpose()?.unwrap_or(default_lot);
        anyhow::ensure!(expected.contains(&lot), "parking way {lot} outside the selected package");
        // Reconstruct the oracle directly from the verified source, without
        // using the cooked polygon, raster grid, winding or admission bounds.
        let survey = meta.frame()?;
        let mut bytes = Vec::new();
        osm::source_file(package)?.take(16 * 1024 * 1024 + 1).read_to_end(&mut bytes)?;
        assert!(bytes.len() <= 16 * 1024 * 1024);
        assert_eq!(eo_assets::glb::sha256_hex(&bytes), meta.sha256, "parking oracle source");
        let source: serde_json::Value = serde_json::from_slice(&bytes)?;
        let elements = source["elements"].as_array().context("Bay Area source elements")?;
        let way = elements.iter().find(|w| w["type"] == "way" && w["id"] == lot)
            .context("missing original parking way")?;
        assert_eq!(way["tags"]["amenity"], "parking");
        assert_eq!(way["tags"]["parking"], "surface");
        assert_eq!(way["tags"]["surface"], "asphalt");
        let ids = way["nodes"].as_array().context("parking ring")?;
        assert!(ids.len() >= 4 && ids.first() == ids.last());
        let ring = ids[..ids.len() - 1].iter().map(|id| -> Result<P2> {
            let node = elements.iter().find(|n| n["type"] == "node" && &n["id"] == id)
                .context("unresolved parking node")?;
            let geo = GeoPos::new(node["lat"].as_f64().unwrap(), node["lon"].as_f64().unwrap(), 0.)
                .context("invalid parking node")?;
            let [x, _, z] = survey.local(geo.ecef());
            Ok(P2::new(x, z))
        }).collect::<Result<Vec<_>>>()?;
        let edge = match lot {
            1257062590 => [11686757038u64, 11686757034],
            43676145 => [552586621, 552586628],
            1330449916 => [12309987792, 12309987787],
            366411792 => [3703970417, 3703970408],
            _ => unreachable!(),
        };
        let i = ids.windows(2).position(|p| p[0] == edge[0] && p[1] == edge[1])
            .context("surveyed camera edge")?;
        let a = &ring[i];
        let b = &ring[(i + 1) % ring.len()];
        // Center the actual package draw and its lighting cut on this edge.
        // Ring coordinates above always stay in the original survey frame.
        let middle = survey.world([(a.x + b.x) / 2., 0., (a.z + b.z) / 2.]);
        let focus = middle.geodetic().context("parking edge focus")?;
        let start = format!("{},{},100", focus.lat(), focus.lon());
        let mut opts = tests::region_options(package, false, &start)?;
        opts.surface_detail = true;
        opts.lumen = true;
        opts.footways = true;
        opts.cover = true;
        opts.parking = true;
        let pos = opts.start.context("Bay Area edge focus")?;
        let mut cook = Cook::new(&opts, None)?;
        let active = cook.package.as_ref().and_then(|p| p.osm.as_ref()).context("active Bay Area source")?;
        assert_eq!(active.sha256, meta.sha256);
        assert_eq!([active.lat, active.lon], [meta.lat, meta.lon]);
        cook.palette = Some(palette);
        cook.parking = false;
        let off = cook.build(pos, None)?;
        cook.parking = true;
        let on = cook.build(pos, None)?;
        assert!(off.scene.surveyed_asphalt_parking().is_empty());
        assert_eq!(on.scene.surveyed_asphalt_parking(), expected);
        for cut in [&off, &on] {
            assert!(cut.scene.surveyed_paths().is_empty());
            assert!(cut.scene.surveyed_asphalt_areas().is_empty());
            assert!(cut.scene.direct_ground_layers().is_none());
        }
        assert_eq!(off.scene.triangles(), on.scene.triangles());
        assert_eq!(off.scene.buildings.objects.len(), on.scene.buildings.objects.len());

        let frame = off.scene.frame;
        let [x, _, z] = frame.local(middle);
        assert!(x.hypot(z) < 0.01, "lighting cut must follow the selected parking edge");
        let [dx, _, dz] = survey.rotate_into(frame, [b.x - a.x, 0., b.z - a.z]);
        let floor = off.ground.support(x, z).context("parking edge ground")?;
        let mut camera = Camera::new(
            glam::vec3(x as f32, floor as f32 + 4., z as f32),
            dx.atan2(-dz) as f32, -1.52, 1920. / 1080.,
        );
        camera.fov_y_deg = 54.;
        Ok(Self { off, on, survey, lot, ring, camera })
    }

    fn check_binding(&self, renderer: &Renderer, ready: bool) -> Result<()> {
        assert_shared_ground(renderer, ready)?;
        let surface = renderer.planet_surface_status().context("parking draw")?;
        assert_eq!(surface["last_bound_scans"], ready, "{surface}");
        assert_eq!(surface["paths_bound"], true, "{surface}");
        assert!(surface["traced_submissions"].as_u64().unwrap() > 0);
        let paths = &surface["surveyed_paths"];
        assert_eq!(paths["asphalt_parking"], serde_json::json!(self.on.scene.surveyed_asphalt_parking()));
        for field in ["ways", "asphalt_areas", "asphalt_centreline_ids", "asphalt_exclusion_rings"] {
            assert_eq!(paths[field], serde_json::json!([]), "{paths}");
        }
        let scans = paths["scans"].as_array().context("parking scans")?;
        assert_eq!(scans.len(), 1);
        assert_eq!(scans[0]["name"], "clean_asphalt");
        assert_eq!(scans[0]["last_bound"], ready);
        assert_eq!(scans[0]["linear"], false);
        let backing = &scans[0]["backing"];
        assert_eq!(backing["ready"], ready, "{backing}");
        assert_eq!(backing["source"], if ready { "virtual" } else { "unavailable" });
        Ok(())
    }

    fn unpublished(&self, ctx: &GpuContext, renderer: &mut Renderer) -> Result<SurveyFrame> {
        assert!(!renderer.cc0.is_on());
        let mut capture = |cut: &Cut, arm: &str| -> Result<SurveyFrame> {
            assert!(renderer.set_planet(ctx, Some(&cut.scene), false));
            survey_frame(ctx, renderer, &self.camera, 1920, 1080,
                &format!("bay-parking-{}-missing-{arm}", self.lot), None)
        };
        let prior = capture(&self.off, "off")?;
        let image = capture(&self.on, "on")?;
        self.check_binding(renderer, false)?;
        assert!(prior.depth == image.depth, "unpublished survey changed terrain depth");
        assert!(prior.normal == image.normal, "unpublished survey changed ground normals");
        Ok(image)
    }

    // Changing the cut retires its feedback generation. Instead, pause
    // between enabling the uploaded arrays and publishing the path layers.
    fn pinned_ground(&self, ctx: &GpuContext, renderer: &mut Renderer)
        -> Result<(SurveyFrame, serde_json::Value)>
    {
        assert!(!renderer.set_planet(ctx, Some(&self.on.scene), false));
        assert!(renderer.cc0.is_on());
        assert_shared_ground(renderer, false)?;
        let start = renderer.cc0.virtual_report();
        let image = survey_readback(
            ctx, renderer, &self.camera, 1920, 1080,
            &format!("bay-parking-{}-pinned-off", self.lot), None, &[], 1,
        )?;
        let surface = renderer.planet_surface_status().unwrap();
        assert_eq!(surface["last_bound_scans"], true, "{surface}");
        assert_eq!(surface["paths_bound"], true);
        let scan = &surface["surveyed_paths"]["scans"][0];
        assert_eq!(scan["last_bound"], false);
        assert_eq!(scan["backing"]["source"], "unavailable");
        assert_eq!(renderer.cc0.pump_virtual(&ctx.queue, 0), (0, 0));
        let reference = renderer.cc0.virtual_report();
        assert_eq!(reference["cache"]["generation"], start["cache"]["generation"]);
        assert_eq!(reference["cache"]["views_read"].as_u64().unwrap(),
            start["cache"]["views_read"].as_u64().unwrap() + 1);
        let samples = |v: &serde_json::Value, name: &str| {
            feedback_scan(v, name).unwrap()["samples"].as_u64().unwrap()
        };
        assert!(samples(&reference, "park_dirt") > samples(&start, "park_dirt"));
        assert_eq!(samples(&reference, "clean_asphalt"), samples(&start, "clean_asphalt"));
        Ok((image, reference))
    }

    fn compare(
        &self, ctx: &GpuContext, renderer: &mut Renderer, uploads: &mut UploadQueue,
        unpublished: &SurveyFrame, pinned_off: SurveyFrame, reference: serde_json::Value,
    ) -> Result<()> {
        const SCAN: &str = "clean_asphalt";
        let label = |arm: &str| format!("bay-parking-{}-{arm}", self.lot);
        // Keep the same installed grid across publication. The first draw
        // must stop using its fallback group without detaching the cut.
        assert!(!renderer.set_planet(ctx, Some(&self.on.scene), false));
        let initial = renderer.cc0.virtual_report();
        let pinned = survey_readback(
            ctx, renderer, &self.camera, 1920, 1080, &label("pinned"), None, &[], 1,
        )?;
        self.check_binding(renderer, true)?;
        assert_eq!(renderer.cc0.pump_virtual(&ctx.queue, 0), (0, 0));
        let cold = renderer.cc0.virtual_report();
        assert_eq!(cold["cache"]["generation"], initial["cache"]["generation"]);
        assert_eq!(cold["cache"]["views_read"].as_u64().unwrap(),
            initial["cache"]["views_read"].as_u64().unwrap() + 1, "expected one first-frame view");
        let demand = feedback_scan(&cold, SCAN)?;
        let idle = feedback_scan(&initial, SCAN)?;
        assert!(demand["samples"].as_u64().unwrap() > idle["samples"].as_u64().unwrap());
        assert!(demand["estimated_misses"].as_u64().unwrap() > idle["estimated_misses"].as_u64().unwrap());
        assert_eq!(demand["resident_fine"], 0, "{demand}");
        assert!(cold["cache"]["misses"].as_u64().unwrap() > initial["cache"]["misses"].as_u64().unwrap());

        // No fine upload or feedback retirement between these two draws.
        assert_eq!(reference["cache"]["generation"], initial["cache"]["generation"]);
        assert!(reference["cache"]["uploaded_pages"].is_number());
        assert_eq!(reference["cache"]["uploaded_pages"], cold["cache"]["uploaded_pages"]);
        assert!(feedback_scan(&cold, "park_dirt")?["samples"].as_u64().unwrap()
            > feedback_scan(&initial, "park_dirt")?["samples"].as_u64().unwrap());
        for name in [SCAN, "park_dirt", "gravel_floor_03"] {
            for state in [&initial, &cold, &reference] {
                assert_eq!(feedback_scan(state, name)?["resident_fine"], 0, "{name}");
            }
        }
        assert!(pinned.depth == pinned_off.depth);
        assert!(renderer.set_planet(ctx, Some(&self.off.scene), false));
        assert_eq!(renderer.planet_surface_status().unwrap()["paths_bound"], false);
        assert!(renderer.set_planet(ctx, Some(&self.on.scene), false));

        let mut draw = |cut: &Cut, enabled: bool, arm: &str| -> Result<SurveyFrame> {
            assert!(renderer.set_planet(ctx, Some(&cut.scene), false));
            let _ = uploads.pump(renderer, &ctx.queue);
            let start = renderer.cc0.virtual_report();
            let sources: &[&str] = if enabled { &[SCAN, "park_dirt"] } else { &["park_dirt"] };
            let image = survey_frame_for_scans(
                ctx, renderer, &self.camera, 1920, 1080, &label(arm), Some(&mut *uploads), sources,
            )?;
            let vt = renderer.cc0.virtual_report();
            let scan = feedback_scan(&vt, SCAN)?;
            let prior = feedback_scan(&start, SCAN)?;
            if enabled {
                self.check_binding(renderer, true)?;
                assert_eq!(scan["fallback"], false);
                assert_eq!(scan["pageable"], true);
                assert_eq!(scan["pinned"], eo_assets::virtual_texture::PINNED as u64);
                assert!(scan["samples"].as_u64().unwrap() > prior["samples"].as_u64().unwrap());
                assert!(scan["resident_fine"].as_u64().unwrap() > 0);
            } else {
                assert_eq!(renderer.planet_surface_status().unwrap()["paths_bound"], false);
                assert_eq!(scan["samples"], prior["samples"], "disabled parking voted for asphalt");
            }
            assert!(image.depth == unpublished.depth, "parking changed depth at {arm}");
            Ok(image)
        };
        let before = draw(&self.off, false, "before")?;
        let detail = draw(&self.on, true, "on")?;
        let restored = draw(&self.off, false, "restored")?;
        assert!(pinned.depth == detail.depth, "fine pages changed depth");

        let inv = self.camera.view_proj_rel().inverse();
        let (mut inside, mut changed, mut colored, mut refined) = (0, 0, 0, 0);
        let (mut outside, mut leaked, mut rollback, mut contact) = (0, 0, 0, 0);
        let (mut near, mut near_effect) = (0, 0);
        let (mut pinned_inside, mut pinned_outside) = (0, 0);
        let (mut color_rollback, mut color_leak) = (0, 0);
        for y in (0..1080).step_by(4) {
            for x in (0..1920).step_by(4) {
                let i = y * 1920 + x;
                let depth = before.depth[i];
                assert!(depth.is_finite() && depth > 0.);
                let p = self.camera.eye + inv.project_point3(glam::vec3(
                    2. * (x as f32 + 0.5) / 1920. - 1.,
                    1. - 2. * (y as f32 + 0.5) / 1080., depth,
                ));
                let support = |cut: &Cut| cut.ground.support(p.x as f64, p.z as f64)
                    .context("parking ground support");
                let floor = support(&self.off)?;
                assert!((floor - support(&self.on)?).abs() < 0.001);
                // An actual building or prop in front cannot count as a
                // measured ground receiver. Demand ground on both sides.
                if (p.y as f64 - floor).abs() >= 0.02 { continue; }
                for shot in [&before, &detail, &restored, &pinned] {
                    assert_eq!(shot.normal[i] >> 30, 2, "expected opaque ground");
                }
                contact += 1;
                let geo = self.off.scene.frame.world(p.as_dvec3().to_array()).geodetic()
                    .context("parking receiver position")?;
                let [east, _, south] = self.survey.local(GeoPos::new(geo.lat(), geo.lon(), 0.).unwrap().ecef());
                let d = eo_kit::frame::signed_distance_to_footprint(east, south, &self.ring);
                let pinned_change = SeaPatch::different(pinned.normal[i], pinned_off.normal[i]);
                let noise = SeaPatch::different(before.normal[i], restored.normal[i]);
                let effect = SeaPatch::different(before.normal[i], detail.normal[i]) && !noise;
                rollback += usize::from(noise);
                let delta = |shot: &SurveyFrame| (4 * i..4 * i + 3)
                    .map(|j| before.color[j].abs_diff(shot.color[j])).max().unwrap();
                let noise_rgb = delta(&restored);
                color_rollback += usize::from(noise_rgb > 8);
                if d < -0.25 {
                    inside += 1;
                    changed += usize::from(effect);
                    if d > -0.75 {
                        near += 1;
                        near_effect += usize::from(effect);
                    }
                    pinned_inside += usize::from(pinned_change);
                    refined += usize::from(SeaPatch::different(pinned.normal[i], detail.normal[i]));
                    colored += usize::from(delta(&detail) > noise_rgb.saturating_add(3));
                } else if d > 0.25 {
                    outside += 1;
                    pinned_outside += usize::from(pinned_change);
                    leaked += usize::from(effect);
                    // Bounce can affect exterior RGB without changing its finish.
                    color_leak += usize::from(delta(&detail) > noise_rgb.saturating_add(8));
                }
            }
        }
        eprintln!("Bay Area way {}: normals {changed}/{inside}, color {colored}, fine {refined}, near {near_effect}/{near}, outside {leaked}/{outside} RGB {color_leak}, rollback {rollback}/{contact} RGB {color_rollback}", self.lot);
        eprintln!("first-view normal changes inside {pinned_inside}, outside {pinned_outside}");
        assert!(contact > 100_000 && inside > 10_000 && outside > 10_000, "missing edge receivers");
        assert!(pinned_inside > inside / 5, "first view lacks pinned asphalt");
        assert!(pinned_outside <= outside / 1000, "first view changes terrain beyond the edge");
        assert!(changed > inside / 5 && colored > inside / 10, "parking material missing");
        assert!(near > 1000 && near_effect > near / 5, "parking edge missing its inner finish");
        assert!(color_leak <= outside / 100, "parking RGB spilled outside its ring");
        assert!(refined > inside / 20, "pinned and resolved asphalt indistinguishable");
        assert!(leaked <= outside / 1000, "parking spilled outside surveyed ring");
        assert!(rollback <= contact / 1000, "ground normals did not roll back");
        assert!(color_rollback <= contact / 100, "ground color did not roll back");
        renderer.set_planet(ctx, None, false);
        Ok(())
    }
}

// Berlin's two adjoining road outlines are mapped, but only the junction
// has sufficiently corroborated asphalt centrelines. Derive an independent
// footprint oracle directly from the pinned OSM source nodes.
fn compare_surveyed_asphalt(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    palette: (Arc<KitSet>, Arc<AuthoredSet>),
    package: &Path,
    width: u32,
    height: u32,
    uploads: &mut UploadQueue,
) -> Result<()> {
    use eo_kit::frame::{P2, signed_distance_to_footprint};
    use glam::DVec2;
    const JUNCTION: u64 = 375901772;
    const NEIGHBOUR: u64 = 375901781;
    const CYCLEWAY: u64 = 5597954;
    const CYCLE_OUTER: u64 = 375901778;
    const CYCLE_HOLES: [u64; 2] = [375901773, 375901785];
    const SOURCES: [u64; 5] = [4790828, 24913523, 72157174, 171826985, 202156994];
    const ASPHALT: &str = "clean_asphalt";

    assert_eq!((width, height), (1920, 1080));
    let mut opts = tests::region_options(package, false, "52.52030,13.40508,100")?;
    opts.lumen = true;
    opts.surface_detail = true;
    opts.cover = true;
    // The mask must coexist with the linear-path switch. This pinned Berlin
    // extract has no measured linear widths, so none may be invented.
    opts.footways = true;
    let pos = opts.start.context("Berlin road cut focus")?;
    let mut cook = Cook::new(&opts, None)?;
    cook.palette = Some(palette);
    let survey = cook.package.as_ref().and_then(|p| p.osm.as_ref())
        .context("Berlin road outline source")?.frame()?;
    let source: serde_json::Value = serde_json::from_reader(osm::source_file(package)?)?;
    let elements = source["elements"].as_array().context("OSM source elements")?;
    let mut nodes = std::collections::BTreeMap::new();
    for node in elements.iter().filter(|e| e["type"] == "node") {
        let p = GeoPos::new(node["lat"].as_f64().unwrap(), node["lon"].as_f64().unwrap(), 0.)
            .context("OSM geodetic node")?;
        let [x, _, z] = survey.local(p.ecef());
        nodes.insert(node["id"].as_u64().unwrap(), P2::new(x, z));
    }
    let polygon = |id: u64| -> Result<Vec<P2>> {
        let way = elements.iter().find(|e| e["type"] == "way" && e["id"] == id)
            .context("missing original OSM road outline")?;
        if id == JUNCTION || id == NEIGHBOUR {
            assert_eq!(way["tags"]["area:highway"], "primary");
            assert!(way["tags"]["surface"].is_null(), "finish is inferred from centrelines");
        }
        let ids = way["nodes"].as_array().context("surveyed ring")?;
        assert_eq!(ids.first(), ids.last());
        ids[..ids.len() - 1].iter().map(|id| {
            nodes.get(&id.as_u64().unwrap()).copied().context("unresolved survey node")
        }).collect()
    };
    let junction = polygon(JUNCTION)?;
    let neighbour = polygon(NEIGHBOUR)?;
    let relation = elements.iter().find(|e| e["type"] == "relation" && e["id"] == CYCLEWAY)
        .context("missing surveyed cycleway relation")?;
    assert_eq!(relation["tags"]["type"], "multipolygon");
    assert_eq!(relation["tags"]["area:highway"], "cycleway");
    assert_eq!(relation["members"], serde_json::json!([
        {"type": "way", "ref": CYCLE_OUTER, "role": "outer"},
        {"type": "way", "ref": CYCLE_HOLES[0], "role": "inner"},
        {"type": "way", "ref": CYCLE_HOLES[1], "role": "inner"}
    ]));
    let outer = polygon(CYCLE_OUTER)?;
    let holes = [polygon(CYCLE_HOLES[0])?, polygon(CYCLE_HOLES[1])?];
    let masks = serde_json::json!([
        [CYCLEWAY, CYCLE_OUTER, false],
        [CYCLEWAY, CYCLE_HOLES[0], true],
        [CYCLEWAY, CYCLE_HOLES[1], true]
    ]);
    for id in SOURCES {
        let line = elements.iter().find(|e| e["type"] == "way" && e["id"] == id)
            .context("missing asphalt centreline witness")?;
        assert_eq!(line["tags"]["highway"], "primary");
        assert_eq!(line["tags"]["surface"], "asphalt");
    }

    cook.cover = false;
    let off = cook.build(pos, None)?;
    cook.cover = true;
    let on = cook.build(pos, None)?;
    assert!(off.scene.surveyed_asphalt_areas().is_empty());
    assert_eq!(on.scene.surveyed_asphalt_areas(), &[JUNCTION]);
    assert_eq!(off.scene.surveyed_paths(), on.scene.surveyed_paths());
    let catalog = cook.osm.as_ref().context("Berlin surveyed paths")?;
    assert_eq!(catalog.footways().len(), 24);
    assert!(catalog.footways().iter().all(|w| w.width_m.is_none()));
    assert!(on.scene.surveyed_paths().is_empty());
    assert_eq!(off.scene.triangles(), on.scene.triangles());
    assert_eq!(off.scene.objects.len(), on.scene.objects.len());
    assert_eq!(off.scene.buildings.objects.len(), on.scene.buildings.objects.len());
    eprintln!("Berlin junction {JUNCTION}: mapped outline, asphalt inferred from {SOURCES:?}; adjacent {NEIGHBOUR} unclassified");

    // The first view crosses the boundary shared with the unsupported
    // neighbouring outline. The second crosses an ordinary perimeter.
    // Near-nadir views isolate ground finish and resolve fine VT demand.
    let frame = off.scene.frame;
    let edge = |endpoints: [u64; 2]| {
        let [a, b] = endpoints.map(|id| {
            let p = nodes[&id];
            DVec2::new(p.x, p.z)
        });
        ((a + b) * 0.5, (b - a).normalize())
    };
    let point = |lat, lon| {
        let [x, _, z] = survey.local(GeoPos::new(lat, lon, 0.).unwrap().ecef());
        DVec2::new(x, z)
    };
    let witness = point(52.5198595, 13.4048296);
    let signed = |p: DVec2, outline: &[P2]| signed_distance_to_footprint(p.x, p.y, outline);
    assert!(signed(witness, &junction) < -1.);
    assert!(signed(witness, &outer) < -1.);
    assert!(holes.iter().all(|h| signed(witness, h) > 1.));
    let tangent = DVec2::new(0.7695, -0.63865).normalize();
    // The first mask view includes the small triangular island. The second
    // crosses the larger island edge and sees the separate cycleway witness.
    for (label, (middle, along), camera_height, mask_view) in [
        ("seam", edge([3792418611, 3792418617]), 4., None),
        ("perimeter", edge([3792418579, 3792411134]), 4., None),
        ("cycle-hole-1", (point(52.5202201, 13.4048461), DVec2::Y), 4., Some(0usize)),
        ("cycle-hole-2", (point(52.5198768, 13.4048060), tangent), 5.5, Some(1usize)),
    ] {
        let seam = label == "seam";
        let crossing_center = middle + tangent * 1.8;
        let into_hole = DVec2::new(tangent.y, -tangent.x);
        let [x, _, z] = frame.local(survey.world([middle.x, 0., middle.y]));
        let [dx, _, dz] = survey.rotate_into(frame, [along.x, 0., along.y]);
        let floor = off.ground.support(x, z).context("surveyed road contact")?;
        for forward in [-1.5, 0., 1.5] {
            for across in [-1.5, 0., 1.5] {
                let px = x + dx * forward - dz * across;
                let pz = z + dz * forward + dx * across;
                let prior = off.ground.support(px, pz).context("legacy road support")?;
                let current = on.ground.support(px, pz).context("surveyed road support")?;
                assert!((prior - current).abs() < 0.001);
            }
        }
        let mut camera = Camera::new(
            glam::Vec3::new(x as f32, floor as f32 + camera_height, z as f32),
            dx.atan2(-dz) as f32,
            -1.52,
            width as f32 / height as f32,
        );
        camera.fov_y_deg = 54.;
        renderer.cc0.set_options(cc0::RUN_DEFAULT);
        assert!(renderer.set_planet(ctx, Some(&off.scene), false));
        let off_start = renderer.cc0.virtual_report();
        let before = survey_frame_for_scans(
            ctx, renderer, &camera, width, height, &format!("berlin-asphalt-{label}-before"),
            Some(&mut *uploads), &["park_dirt"],
        )?;
        let off_vt = renderer.cc0.virtual_report();
        let asphalt_before = feedback_scan(&off_vt, ASPHALT)?;
        let before_votes = asphalt_before["samples"].as_u64().unwrap();
        assert_eq!(asphalt_before["samples"], feedback_scan(&off_start, ASPHALT)?["samples"],
            "disabled area voted for asphalt");
        assert_eq!(renderer.planet_surface_status().unwrap()["paths_bound"], false);

        assert!(renderer.set_planet(ctx, Some(&on.scene), false));
        let _ = uploads.pump(renderer, &ctx.queue);
        assert_shared_ground(renderer, true)?;
        let surface = renderer.planet_surface_status().context("mapped asphalt ground")?;
        assert_eq!(surface["paths_bound"], true, "{surface}");
        let paths = &surface["surveyed_paths"];
        assert_eq!(paths["asphalt_areas"], serde_json::json!([JUNCTION]));
        assert_eq!(paths["asphalt_inferred_from_centrelines"], serde_json::json!([JUNCTION]));
        assert_eq!(paths["asphalt_centreline_ids"], serde_json::json!(SOURCES));
        assert_eq!(paths["asphalt_centreline_ends"], serde_json::json!([SOURCES.len()]));
        assert_eq!(paths["asphalt_exclusion_rings"], masks);
        assert_eq!(paths["ways"], serde_json::json!(off.scene.surveyed_paths()));
        let scan = paths["scans"].as_array().context("area scans")?.iter()
            .find(|s| s["name"] == ASPHALT).context("surveyed asphalt backing")?;
        assert_eq!(scan["backing"]["ready"], true, "{scan}");
        assert_eq!(scan["backing"]["source"], "virtual", "{scan}");
        let cold = if seam {
            assert_eq!(asphalt_before["resident_fine"], 0);
            let image = survey_frame(
                ctx, renderer, &camera, width, height, "berlin-asphalt-seam-pinned", None,
            )?;
            let _ = uploads.pump(renderer, &ctx.queue);
            let vt = renderer.cc0.virtual_report();
            let demand = feedback_scan(&vt, ASPHALT)?;
            assert!(demand["samples"].as_u64().unwrap() > before_votes, "{demand}");
            assert!(demand["estimated_misses"].as_u64().unwrap()
                > asphalt_before["estimated_misses"].as_u64().unwrap(), "{demand}");
            assert_eq!(demand["resident_fine"], 0, "{demand}");
            assert!(vt["cache"]["misses"].as_u64().unwrap() > off_vt["cache"]["misses"].as_u64().unwrap());
            eprintln!("Berlin asphalt pinned demand {demand}");
            Some(image)
        } else {
            None
        };
        let detail = survey_frame_for_scans(
            ctx, renderer, &camera, width, height, &format!("berlin-asphalt-{label}-on"),
            Some(&mut *uploads), &[ASPHALT, "park_dirt"],
        )?;
        let drawn = renderer.planet_surface_status().context("drawn asphalt")?;
        assert!(drawn["traced_submissions"].as_u64().unwrap() > 0, "{drawn}");
        let on_vt = renderer.cc0.virtual_report();
        let resolved = feedback_scan(&on_vt, ASPHALT)?;
        assert_eq!(resolved["pageable"], true, "{resolved}");
        assert_eq!(resolved["fallback"], false, "{resolved}");
        assert_eq!(resolved["pinned"], eo_assets::virtual_texture::PINNED as u64);
        assert!(resolved["samples"].as_u64().unwrap() > before_votes);
        assert!(resolved["resident_fine"].as_u64().unwrap() > 0, "{resolved}");
        eprintln!("Berlin asphalt {label} resolved {resolved}");

        assert!(renderer.set_planet(ctx, Some(&off.scene), false));
        let restored = survey_frame_for_scans(
            ctx, renderer, &camera, width, height, &format!("berlin-asphalt-{label}-restored"),
            Some(&mut *uploads), &["park_dirt"],
        )?;
        let ready = renderer.cc0.virtual_report();
        assert_eq!(feedback_scan(&ready, ASPHALT)?["samples"], resolved["samples"]);
        assert_eq!(renderer.planet_surface_status().unwrap()["paths_bound"], false);
        assert!(before.depth == detail.depth, "surveyed outline moved the terrain");
        assert!(restored.depth == before.depth, "rollback moved terrain");
        if let Some(cold) = &cold {
            assert!(cold.depth == detail.depth, "page refinement moved terrain");
        }

        // Test-only metric ribbons isolate the shared path/area receiver.
        // No linear width is present in the Berlin source. Keep the surveyed
        // cuts intact and compare the same probes with and without the real
        // asphalt polygon and cycleway mask. The second crosses from the
        // exclusion into the larger hole where asphalt is actually eligible.
        const PROBE: u64 = u64::MAX;
        const CROSSING: u64 = u64::MAX - 1;
        const PROBES: [u64; 2] = [CROSSING, PROBE];
        const CONCRETE: &str = "concrete_floor_worn_001";
        let mixed = if mask_view == Some(1) {
            use eo_render::planet::{PathFinish, SurveyedPath};
            let ends = [witness - tangent, witness + tangent];
            let points = ends.map(|p| p.to_array());
            for p in ends {
                assert!(signed(p, &junction) < -0.5 && signed(p, &outer) < -0.5);
                assert!(holes.iter().all(|h| signed(p, h) > 0.5));
            }
            let crossing_ends = [
                crossing_center - into_hole,
                crossing_center + into_hole * 2.9,
            ];
            for p in crossing_ends {
                assert!(signed(p, &junction) < -0.5 && signed(p, &outer) < -0.5);
                assert!(signed(p, &holes[0]) > 0.5);
            }
            assert!(signed(crossing_ends[0], &holes[1]) > 0.5);
            assert!(signed(crossing_ends[1], &holes[1]) < -0.5);
            let crossing_points = crossing_ends.map(|p| p.to_array());
            let ribbons = || vec![
                SurveyedPath {
                    key: PROBE, points: &points, width_m: 0.8, finish: PathFinish::Concrete,
                },
                SurveyedPath {
                    key: CROSSING, points: &crossing_points, width_m: 0.8, finish: PathFinish::Concrete,
                },
            ];
            let extra = cook.build(pos, None)?;
            let scene = Arc::try_unwrap(extra.scene).ok().context("private test cut")?;
            let scene = Arc::new(scene.with_surveyed_finishes(survey, ribbons(), vec![]));
            assert_eq!(scene.surveyed_paths(), &PROBES);
            assert!(scene.surveyed_asphalt_areas().is_empty());
            assert!(renderer.set_planet(ctx, Some(&scene), false));
            let start = renderer.cc0.virtual_report();
            let line = survey_frame_for_scans(
                ctx, renderer, &camera, width, height, "berlin-ribbon-only",
                Some(&mut *uploads), &[CONCRETE, "park_dirt"],
            )?;
            let line_vt = renderer.cc0.virtual_report();
            let concrete = feedback_scan(&line_vt, CONCRETE)?;
            assert!(concrete["samples"].as_u64().unwrap() > feedback_scan(&start, CONCRETE)?["samples"].as_u64().unwrap());
            assert!(concrete["resident_fine"].as_u64().unwrap() > 0);
            assert_eq!(concrete["fallback"], false);
            assert_eq!(feedback_scan(&line_vt, ASPHALT)?["samples"], feedback_scan(&start, ASPHALT)?["samples"]);
            assert!(renderer.set_planet(ctx, None, false));
            let scene = Arc::try_unwrap(scene).ok().context("retired test cut")?;
            let catalog = cook.osm.as_ref().context("Berlin cover")?;
            let scene = Arc::new(scene.with_surveyed_finishes_and_masks(
                survey, ribbons(),
                catalog.asphalt_areas().iter().map(|a| (a.key, a.ring.as_slice(), a.sources.as_slice(), a.inferred)).collect(),
                catalog.road_masks().iter().map(|m| (m.relation, m.way, m.inner, m.ring.as_slice())).collect(),
            ));
            assert_eq!(scene.surveyed_paths(), &PROBES);
            assert_eq!(scene.surveyed_asphalt_areas(), &[JUNCTION]);
            assert!(renderer.set_planet(ctx, Some(&scene), false));
            let shared = survey_frame_for_scans(
                ctx, renderer, &camera, width, height, "berlin-ribbon-and-asphalt",
                Some(&mut *uploads), &[CONCRETE, ASPHALT, "park_dirt"],
            )?;
            let shared_vt = renderer.cc0.virtual_report();
            for name in [CONCRETE, ASPHALT] {
                let scan = feedback_scan(&shared_vt, name)?;
                assert!(scan["samples"].as_u64().unwrap() > feedback_scan(&line_vt, name)?["samples"].as_u64().unwrap());
                assert!(scan["resident_fine"].as_u64().unwrap() > 0);
                assert_eq!(scan["fallback"], false);
            }
            let status = renderer.planet_surface_status().context("mixed regional receiver")?;
            assert_eq!(status["surveyed_paths"]["ways"], serde_json::json!(PROBES));
            assert_eq!(status["surveyed_paths"]["asphalt_areas"], serde_json::json!([JUNCTION]));
            assert_eq!(status["surveyed_paths"]["asphalt_exclusion_rings"], masks);
            assert_eq!(before.depth, line.depth);
            assert_eq!(before.depth, shared.depth);
            renderer.set_planet(ctx, None, false);
            Some((line, shared))
        } else {
            None
        };

        let inv = camera.view_proj_rel().inverse();
        let (mut core, mut changed, mut color_changed) = (0, 0, 0);
        let (mut near_edge, mut edge_changed, mut refined) = (0, 0, 0);
        let (mut outside, mut leaked, mut adjacent, mut adjacent_leaks) = (0, 0, 0, 0);
        let (mut rollback, mut contact, mut color_rollback) = (0, 0, 0);
        let (mut outside_color, mut adjacent_color) = (0, 0);
        let (mut excluded, mut mask_leaks, mut mask_color) = (0, 0, 0);
        let (mut mask_edge, mut mask_edge_leaks, mut mask_edge_color) = (0, 0, 0);
        let (mut island, mut island_changed, mut island_color) = (0, 0, 0);
        let (mut witness_pixels, mut witness_leaks) = (0, 0);
        let (mut ribbon_pixels, mut ribbon_changed, mut ribbon_regressed) = (0, 0, 0);
        let (mut mixed_hole, mut mixed_asphalt) = (0, 0);
        let (mut crossing_mask, mut crossing_mask_changed, mut crossing_mask_regressed) = (0, 0, 0);
        let (mut overlap, mut overlap_line, mut overlap_road, mut overlap_distinct, mut overlap_regressed) = (0, 0, 0, 0, 0);
        let (mut beside, mut beside_road, mut beside_line_leaks, mut beside_regressed) = (0, 0, 0, 0);
        // A spatially uniform sample of the 1080p attachments keeps the
        // independent geometry oracle bounded. Full depth arrays match above.
        for py in (0..height).step_by(4) {
            for px in (0..width).step_by(4) {
                let i = (py * width + px) as usize;
                let depth = before.depth[i];
                assert!(depth.is_finite() && depth > 0.);
                assert_eq!(before.normal[i] >> 30, 2, "expected opaque ground");
                assert_eq!(detail.normal[i] >> 30, 2);
                assert_eq!(restored.normal[i] >> 30, 2);
                let point = camera.eye + inv.project_point3(glam::vec3(
                    2. * (px as f32 + 0.5) / width as f32 - 1.,
                    1. - 2. * (py as f32 + 0.5) / height as f32,
                    depth,
                ));
                let y = off.ground.support(point.x as f64, point.z as f64)
                    .context("raster ground support")?;
                assert!((point.y as f64 - y).abs() < 0.02, "depth versus contact");
                contact += 1;
                let geo = frame.world(point.as_dvec3().to_array()).geodetic()
                    .context("road receiver position")?;
                let [east, _, south] = survey.local(GeoPos::new(geo.lat(), geo.lon(), 0.).unwrap().ecef());
                let distance = signed_distance_to_footprint(east, south, &junction);
                let next = signed_distance_to_footprint(east, south, &neighbour);
                let p = DVec2::new(east, south);
                let outer_distance = signed(p, &outer);
                let hole_distances = holes.each_ref().map(|h| signed(p, h));
                // Negative distance denotes the cycleway, with its two inner
                // members removed. This oracle is independent of GPU winding.
                let exclusion_distance = outer_distance
                    .max(-hole_distances[0]).max(-hole_distances[1]);
                let noise = SeaPatch::different(before.normal[i], restored.normal[i]);
                let effect = SeaPatch::different(before.normal[i], detail.normal[i]) && !noise;
                let j = 4 * i;
                let delta = |shot: &SurveyFrame| {
                    (0..3).map(|c| before.color[j + c].abs_diff(shot.color[j + c])).max().unwrap()
                };
                let color_noise = delta(&restored);
                let color_effect = delta(&detail) > color_noise.saturating_add(3);
                // A wider RGB tolerance for leakage accommodates small
                // indirect-light changes around the material boundary.
                let color_leak = delta(&detail) > color_noise.saturating_add(8);
                rollback += usize::from(noise);
                color_rollback += usize::from(color_noise > 8);
                if distance < -0.25 && exclusion_distance > 0.25 {
                    core += 1;
                    changed += usize::from(effect);
                    color_changed += usize::from(color_effect);
                    if distance > -0.75 {
                        near_edge += 1;
                        edge_changed += usize::from(effect);
                    }
                    if let Some(cold) = &cold {
                        refined += usize::from(SeaPatch::different(cold.normal[i], detail.normal[i]));
                    }
                } else if distance > 0.25 {
                    outside += 1;
                    leaked += usize::from(effect);
                    outside_color += usize::from(color_leak);
                    if next < -0.25 {
                        adjacent += 1;
                        adjacent_leaks += usize::from(effect);
                        adjacent_color += usize::from(color_leak);
                    }
                }
                if distance < -0.25 && exclusion_distance < -0.05 {
                    excluded += 1;
                    mask_leaks += usize::from(effect);
                    mask_color += usize::from(color_leak);
                    if exclusion_distance > -0.10 {
                        mask_edge += 1;
                        mask_edge_leaks += usize::from(effect);
                        mask_edge_color += usize::from(color_leak);
                    }
                    if p.distance(witness) < 0.25 {
                        witness_pixels += 1;
                        witness_leaks += usize::from(effect || color_leak);
                    }
                }
                if let Some(which) = mask_view
                    && distance < -0.25 && outer_distance < -0.25
                    && hole_distances[which] < -0.25
                {
                    island += 1;
                    island_changed += usize::from(effect);
                    island_color += usize::from(color_effect);
                }
                if let Some((line, shared)) = &mixed {
                    let v = p - witness;
                    let across = v.perp_dot(tangent).abs();
                    if v.dot(tangent).abs() < 0.75 && across < 0.2 {
                        assert!(exclusion_distance < -0.25 && distance < -0.25);
                        ribbon_pixels += 1;
                        ribbon_changed += usize::from(SeaPatch::different(before.normal[i], line.normal[i]));
                        ribbon_regressed += usize::from(SeaPatch::different(line.normal[i], shared.normal[i]));
                    }
                    assert_eq!(line.normal[i] >> 30, 2);
                    assert_eq!(shared.normal[i] >> 30, 2);
                    let v = p - crossing_center;
                    let along = v.dot(into_hole);
                    let across = v.dot(tangent).abs();
                    let line_effect = SeaPatch::different(before.normal[i], line.normal[i]);
                    let line_regression = SeaPatch::different(line.normal[i], shared.normal[i]);
                    // Sample well within the 0.8 m ribbon, away from its
                    // ends and the mask's antialiasing fringe. Confirm the
                    // same finish on both sides of the surveyed hole edge.
                    if (-0.75..2.65).contains(&along) && across < 0.2 {
                        assert!(distance < -0.25 && outer_distance < -0.25 && hole_distances[0] > 0.25);
                        if exclusion_distance < -0.35 {
                            crossing_mask += 1;
                            crossing_mask_changed += usize::from(line_effect);
                            crossing_mask_regressed += usize::from(line_regression);
                        }
                        if hole_distances[1] < -0.35 {
                            assert!(exclusion_distance > 0.25);
                            overlap += 1;
                            overlap_line += usize::from(line_effect);
                            overlap_road += usize::from(effect);
                            overlap_distinct += usize::from(SeaPatch::different(detail.normal[i], line.normal[i]));
                            overlap_regressed += usize::from(line_regression);
                        }
                    }
                    // Adjacent pixels in the same hole are outside both
                    // ribbons. Asphalt must equal the road-only draw there.
                    if (1.3..2.65).contains(&along) && (0.6..1.0).contains(&across)
                        && distance < -0.25 && outer_distance < -0.25 && hole_distances[1] < -0.35
                    {
                        assert!(exclusion_distance > 0.25);
                        beside += 1;
                        beside_road += usize::from(effect);
                        beside_line_leaks += usize::from(line_effect);
                        beside_regressed += usize::from(SeaPatch::different(detail.normal[i], shared.normal[i]));
                    }
                    if distance < -0.25 && hole_distances[1] < -0.25 {
                        mixed_hole += 1;
                        mixed_asphalt += usize::from(SeaPatch::different(line.normal[i], shared.normal[i]));
                    }
                }
            }
        }
        eprintln!("Berlin asphalt {label}: core {changed}/{core}, color {color_changed}/{core}, near boundary {edge_changed}/{near_edge}, outside leaks {leaked}/{outside}, unsupported area leaks {adjacent_leaks}/{adjacent}, fine refinement {refined}, rollback {rollback}/{contact}, color rollback {color_rollback}/{contact}, exterior color {outside_color}/{outside}");
        assert!(core > 1000 && changed > core / 5, "mapped asphalt missing in road interior");
        assert!(color_changed > core / 10, "no optical change on the mapped asphalt");
        assert!(rollback <= contact / 1000, "asphalt normals did not roll back");
        assert!(color_rollback <= contact / 100, "asphalt color did not roll back: {color_rollback}/{contact}");
        assert!(leaked <= outside / 1000, "asphalt escaped the surveyed outline");
        assert!(outside_color <= outside / 100, "outside color leakage: {outside_color}/{outside}");
        if mask_view.is_none() {
            assert!(near_edge > 1000 && edge_changed > near_edge / 5, "missing finish along surveyed boundary");
            assert!(outside > 1000);
        }
        if seam {
            assert!(adjacent > 1000 && adjacent_leaks <= adjacent / 1000, "unsupported neighbour received asphalt");
            assert!(adjacent_color <= adjacent / 100, "unsupported neighbour color leakage: {adjacent_color}/{adjacent}");
            assert!(refined > core / 100, "fine asphalt pages failed to alter the visible receiver");
        }
        if let Some(which) = mask_view {
            eprintln!("Berlin mask {label}: excluded normals {mask_leaks}/{excluded}, color {mask_color}/{excluded}, 5–10 cm inside mask {mask_edge_leaks}/{mask_edge}, color {mask_edge_color}/{mask_edge}, retained hole {} normals {island_changed}/{island}, color {island_color}/{island}, witness leaks {witness_leaks}/{witness_pixels}", CYCLE_HOLES[which]);
            assert!(excluded > 1000 && mask_leaks <= excluded / 1000);
            assert!(mask_color <= excluded / 100, "cycleway color leakage");
            assert!(mask_edge > 100 && mask_edge_leaks <= mask_edge / 1000, "asphalt crossed mapped mask");
            assert!(mask_edge_color <= mask_edge / 100, "color crossed mapped mask");
            assert!(island > 1000 && island_changed > island / 5, "no asphalt retained in hole");
            assert!(island_color > island / 10, "hole did not receive asphalt color");
            if which == 1 {
                assert!(witness_pixels > 100 && witness_leaks == 0, "cycleway witness received asphalt");
                eprintln!("Berlin shared receiver: ribbon normal changes {ribbon_changed}/{ribbon_pixels}, with-area regressions {ribbon_regressed}/{ribbon_pixels}, simultaneous asphalt {mixed_asphalt}/{mixed_hole}");
                assert!(ribbon_pixels > 100 && ribbon_changed > ribbon_pixels / 5);
                assert!(ribbon_regressed <= ribbon_pixels / 1000, "asphalt activation disturbed the linear finish");
                assert!(mixed_hole > 1000 && mixed_asphalt > mixed_hole / 5, "linear finish suppressed asphalt");
                eprintln!("Berlin crossing: excluded ribbon changed {crossing_mask_changed}/{crossing_mask}, mixed regressions {crossing_mask_regressed}; over eligible asphalt line {overlap_line}/{overlap}, road-only {overlap_road}/{overlap}, distinct {overlap_distinct}/{overlap}, mixed regressions {overlap_regressed}; beside ribbon asphalt {beside_road}/{beside}, line leaks {beside_line_leaks}, mixed regressions {beside_regressed}");
                assert!(crossing_mask > 100 && crossing_mask_changed > crossing_mask / 5);
                assert!(crossing_mask_regressed <= crossing_mask / 1000, "crossing ribbon changed inside exclusion");
                assert!(overlap > 100 && overlap_line > overlap / 5 && overlap_road > overlap / 5);
                assert!(overlap_distinct > overlap / 5, "road and line controls are indistinguishable");
                assert!(overlap_regressed <= overlap / 1000, "eligible asphalt overrode linear finish");
                assert!(beside > 100 && beside_road > beside / 5);
                assert!(beside_line_leaks <= beside / 1000, "linear finish escaped its ribbon");
                assert!(beside_regressed <= beside / 1000, "linear finish disturbed adjacent asphalt");
            }
        }
        renderer.set_planet(ctx, None, false);
    }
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
    let scan = feedback_scan(&vt, "concrete_floor_worn_001")?;
    Ok((
        scan["samples"].as_u64().unwrap(),
        scan["resident_fine"].as_u64().unwrap(),
        cache["misses"].as_u64().unwrap(),
    ))
}

fn feedback_scan<'a>(vt: &'a serde_json::Value, name: &str) -> Result<&'a serde_json::Value> {
    vt["cache"]["scans"].as_array().context("scan feedback")?.iter()
        .find(|scan| scan["source"] == name)
        .with_context(|| format!("no {name} scan in VT report"))
}

fn survey_frame(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    camera: &Camera,
    width: u32,
    height: u32,
    label: &str,
    warm: Option<&mut UploadQueue>,
) -> Result<SurveyFrame> {
    survey_frame_for_scans(
        ctx, renderer, camera, width, height, label, warm, &["concrete_floor_worn_001"],
    )
}

fn survey_frame_for_scans(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    camera: &Camera,
    width: u32,
    height: u32,
    label: &str,
    warm: Option<&mut UploadQueue>,
    sources: &[&str],
) -> Result<SurveyFrame> {
    survey_readback(ctx, renderer, camera, width, height, label, warm, sources, 3)
}

// All settled probes keep their three-frame minimum. A cold single draw
// captures the exact view before the upload pump can act on its feedback.
fn survey_readback(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    camera: &Camera,
    width: u32,
    height: u32,
    label: &str,
    mut warm: Option<&mut UploadQueue>,
    sources: &[&str],
    unwarmed_draws: u32,
) -> Result<SurveyFrame> {
    assert!(unwarmed_draws == 3 || (unwarmed_draws == 1 && warm.is_none()));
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
        let lighting = pbr::vt_expanded_sources().then(|| renderer.planet_lighting_status().unwrap());
        renderer.encode(&mut encoder, &color, None, &depth, None);
        ctx.queue.submit([encoder.finish()]);
        if let Some(before) = lighting {
            let after = renderer.planet_lighting_status().context("regional trace after encode")?;
            assert_eq!(after["live"], true, "{label}: {after}");
            assert_eq!(after["opaque_submissions"].as_u64().unwrap(),
                before["opaque_submissions"].as_u64().unwrap() + 1, "{label} draw {frames}");
            for pass in ["screen_probes", "reflections"] {
                let n = |v: &serde_json::Value| v["submissions_since_attach"][pass].as_u64().unwrap();
                assert!(n(&after) > n(&before), "{label} draw {frames} missing {pass}: {after}");
            }
        }
        if let Some(uploads) = warm.as_deref_mut() {
            ctx.device.poll(wgpu::PollType::wait_indefinitely())?;
            let previous = renderer.cc0.virtual_report();
            let _ = uploads.pump(renderer, &ctx.queue);
            let current = renderer.cc0.virtual_report();
            let before = &previous["cache"];
            let after = &current["cache"];
            if pbr::vt_expanded_sources() {
                assert_eq!(after["generation"], before["generation"]);
                assert_eq!(after["failed"], 0);
                assert_eq!(after["views_read"].as_u64().unwrap(),
                    before["views_read"].as_u64().unwrap() + 1, "{label} draw {frames}");
                assert!(after["max_upload_bytes"].as_u64().unwrap() <= 3 << 20);
                if frames == 1 || frames % 12 == 0 {
                    let misses = after["misses"].as_u64().unwrap() - before["misses"].as_u64().unwrap();
                    let pages = after["uploaded_pages"].as_u64().unwrap()
                        - before["uploaded_pages"].as_u64().unwrap();
                    eprintln!("{label} draw {frames} demand={} resident={}/{} mip1={} uploaded={pages} pending={} stale={} misses={misses} pump_max_us={}",
                        after["last_fine_demand"], after["resident_fine"], after["fine_capacity"],
                        after["atlas_mip1_resident"], after["pending"], after["stale"], after["max_pump_us"]);
                }
            }
            let mut feedback = Vec::new();
            for name in sources {
                let a = feedback_scan(&previous, name)?;
                let b = feedback_scan(&current, name)?;
                feedback.push((
                    name,
                    b["samples"].as_u64().unwrap() - a["samples"].as_u64().unwrap(),
                    b["resident_fine"].as_u64().unwrap(),
                ));
            }
            if frames >= 3
                && feedback.iter().all(|(_, votes, fine)| *votes > 0 && *fine > 0)
                && current["cache"]["misses"] == previous["cache"]["misses"]
            {
                anyhow::ensure!(started.elapsed() < Duration::from_secs(20),
                    "regional VT resolved after deadline at frame {frames}: {feedback:?}");
                eprintln!("regional VT resolved in {frames} frames: {feedback:?} (scan, votes, fine pages), zero misses");
                break;
            }
            anyhow::ensure!(
                frames < 96 && started.elapsed() < Duration::from_secs(20),
                "regional VT did not resolve after {frames} frames, {feedback:?}, {} total misses, {}",
                current["cache"]["misses"], after["transfers"]
            );
        } else if frames == unwarmed_draws {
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
        let mut dir = std::path::PathBuf::from(dir);
        if label.starts_with("shared-ground-") {
            dir.push(ground_arm(renderer.look.compiled_features().planet_ground_albedo));
        }
        std::fs::create_dir_all(&dir)?;
        let file = std::fs::File::create(dir.join(format!("{label}.png")))?;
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

// Full shared-city registration is process-global. Run this filter by itself
// with the warm CC0 cache and the pinned Canberra package, including its OSM
// sidecar. Isolate the surveyed plates from optional moving blade geometry.
#[test]
#[ignore = "requires BC, ray queries, prepared shared 4K content and Canberra v16"]
fn planet_regional_sward_publishes_verified_plates() -> Result<()> {
    use crate::cc0_runtime::{Cc0Runtime, Uv4kSpec, sward_inputs};
    use eo_kit::frame::P2;
    use serde_json::json;
    use std::path::PathBuf;

    const WAY: u64 = 673882179;
    const SOURCE: &str = "cc3b056e9246c6b49c3b877e234ae4e309d8b9b96f321b40d2f87d18f796c57f";
    const PLATES: [&str; 3] = ["clump-sward/lush", "clump-sward/worn", "clump-sward/mulch"];
    require_serial_gpu_case(true)?;
    let started = Instant::now();
    let limit = || -> Result<()> {
        anyhow::ensure!(started.elapsed() < Duration::from_secs(55), "sward proof exceeded device slot");
        Ok(())
    };
    let cache = PathBuf::from(std::env::var_os("EO_PLANET_TEST_SHARED_VT").context("prepared CC0 cache")?);
    let package = PathBuf::from(std::env::var_os("EO_PLANET_CANBERRA").context("Canberra v16")?);
    anyhow::ensure!(cache.join("cc0").is_dir(), "expected a prepared CC0 cache");
    let root = DataPaths::discover()?.repo_root;
    let mut opts = tests::region_options(&package, false, "-35.27843,149.11899,806")?;
    opts.lumen = true;
    opts.surface_detail = true;
    opts.cover = true;
    opts.footways = true;
    opts.turf = true;
    assert!(opts.surveyed_turf());
    let position = opts.start.context("Canberra ground focus")?;
    let mut cook = Cook::new(&opts, None)?;
    let pkg = cook.package.as_ref().context("active regional package")?;
    let revision: String = pkg.revision.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(revision, "2ee9e536937aa65b2747466864701f06652ce3da8f5f93f5a126fd882bbb5a81");
    let meta = pkg.osm.as_ref().context("Canberra OSM source")?;
    assert_eq!(meta.sha256, SOURCE);
    let survey = meta.frame()?;
    // Classify the probe locations against the authenticated original nodes,
    // independently of the cut's packed footprint and raster coverage table.
    let bytes = std::fs::read(package.with_extension("json"))?;
    assert_eq!(eo_assets::glb::sha256_hex(&bytes), SOURCE);
    let source: serde_json::Value = serde_json::from_slice(&bytes)?;
    let elements = source["elements"].as_array().context("OSM elements")?;
    let way = elements.iter().find(|e| e["type"] == "way" && e["id"] == WAY).context("grass way")?;
    assert_eq!(way["tags"]["landuse"], "grass");
    let nodes = way["nodes"].as_array().context("closed grass ring")?;
    assert!(nodes.len() >= 4 && nodes.first() == nodes.last());
    let ring = nodes[..nodes.len() - 1].iter().map(|id| -> Result<P2> {
        let n = elements.iter().find(|e| e["type"] == "node" && &e["id"] == id).context("grass node")?;
        let geo = GeoPos::new(n["lat"].as_f64().unwrap(), n["lon"].as_f64().unwrap(), 0.)
            .context("finite grass node")?;
        let [e, _, s] = survey.local(geo.ecef());
        Ok(P2::new(e, s))
    }).collect::<Result<Vec<_>>>()?;

    let _restore = Restore(pbr::snapshot(), eo_assets::cc0::rough_mips());
    eo_assets::cc0::set_rough_mips(true);
    assert_eq!(eo_assets::cc0::material_res(), 4096);
    pbr::set_from_args(&[
        "--vt-expanded-sources", "--virtual-texturing-city", "--virtual-texturing",
        "--no-texture-stream",
    ]);
    assert!(pbr::vt_expanded_sources() && !pbr::texture_stream());
    eo_render::virtual_texture::set_upload_budget(4 << 20);
    let _ray_request = RayRequest(rt_scene::wanted());
    rt_scene::set_wanted(true);
    let gpu = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&gpu), None, gpu)?;
    anyhow::ensure!(ctx.bc && ctx.ray_query, "sward proof requires BC and native ray queries");
    let specs: Vec<_> = sward_inputs(&root, true).collect();
    assert!(matches!(specs.as_slice(), [
        Uv4kSpec::Surveyed(_), Uv4kSpec::Surveyed(_), Uv4kSpec::Asset(_)
    ]));
    let keys: Vec<_> = specs.iter().map(|s| s.material_key().to_owned()).collect();
    assert_eq!(keys, PLATES);
    cc0::set_uv4k_materials(keys);
    let lib = KitLibrary::load()?;
    let (set, authored) = registry(&tests::grid(), &lib)?;
    eo_render::virtual_texture::freeze_city_sources_with_shared(authored.materials.gpu.len())?;
    let ids = PLATES.map(|name| cc0::uv4k_layer_of(name).expect("registered grass plate"));
    for (i, id) in ids.into_iter().enumerate() {
        assert!(!ids[..i].contains(&id));
        assert!(eo_render::virtual_texture::index(id).is_none(), "direct plate paged as VT");
    }

    cook.palette = Some((set, authored.clone()));
    let cut = cook.build(position, None)?;
    assert_eq!(cut.scene.surveyed_turf_ways(), &[WAY]);
    assert!(cut.scene.direct_ground_layers().is_none());
    let frame = cut.scene.frame;
    let [x, _, z] = frame.local(GeoPos::new(position.lat(), position.lon(), 0.).unwrap().ecef());
    let floor = cut.ground.support(x, z).context("surveyed ground")?;
    let mut camera = Camera::new(
        glam::vec3(x as f32, floor as f32 + 4., z as f32), 0., -1.52, W as f32 / H as f32,
    );
    camera.fov_y_deg = 54.;
    let mut rays = Vec::new();
    for j in -2..=2 {
        for i in -2..=2 {
            let (px, pz) = (x + 0.51 * f64::from(i), z + 0.43 * f64::from(j));
            let py = cut.ground.support(px, pz).context("grass ray ground")?;
            let geo = frame.world([px, py, pz]).geodetic().context("grass ray origin")?;
            let [e, _, s] = survey.local(GeoPos::new(geo.lat(), geo.lon(), 0.).unwrap().ecef());
            assert!(geo.height() > 0.05 && eo_kit::frame::signed_distance_to_footprint(e, s, &ring) < -3.);
            rays.push([px as f32, (py + 3.) as f32, pz as f32, 0.]);
        }
    }
    // Probe dry terrain beyond every side of the grass way, still inside
    // the authenticated map. Offsets in the current cut are metres east/south.
    // Check the original polygon and the surveyed paving independently of
    // shader mask generation. No selected probe may sit on a measured path.
    let inside = rays.len();
    assert_eq!(inside, 25);
    let catalog = cook.osm.as_ref().context("Canberra survey catalog")?;
    let paving: Vec<Vec<_>> = catalog.asphalt_areas().iter().map(|a| &a.ring)
        .chain(catalog.parking_areas().iter().map(|a| &a.ring))
        .map(|outline| outline.iter().map(|&[x, z]| P2::new(x, z)).collect()).collect();
    let groups = [("west", -27., 0.), ("east", 23., 0.), ("north", -8., -55.), ("south", 13., 14.)];
    for (label, dx, dz) in groups {
        for j in -1..=1 {
            for i in -1..=1 {
                let px = x + dx + 0.61 * f64::from(i);
                let pz = z + dz + 0.73 * f64::from(j);
                let py = cut.ground.support(px, pz).context("exterior terrain support")?;
                let geo = frame.world([px, py, pz]).geodetic().context("exterior terrain")?;
                let [e, _, s] = survey.local(GeoPos::new(geo.lat(), geo.lon(), 0.).unwrap().ecef());
                let bounds = &source["bounds"];
                assert!(geo.height() > 0.05
                    && geo.lat() > bounds["minlat"].as_f64().unwrap()
                    && geo.lat() < bounds["maxlat"].as_f64().unwrap()
                    && geo.lon() > bounds["minlon"].as_f64().unwrap()
                    && geo.lon() < bounds["maxlon"].as_f64().unwrap(), "{label}: outside survey");
                assert!(eo_kit::frame::signed_distance_to_footprint(e, s, &ring) > 3.,
                    "{label}: too close to grass ring");
                assert!(paving.iter().all(|p| eo_kit::frame::signed_distance_to_footprint(e, s, p) > 1.),
                    "{label}: pavement overlap");
                let clear = |points: &[[f64; 2]], radius: f64| {
                    points.windows(2).all(|w| {
                        let [a, b] = w[0];
                        let (u, v) = (w[1][0] - a, w[1][1] - b);
                        let t = (((e - a) * u + (s - b) * v) / (u * u + v * v).max(1e-12)).clamp(0., 1.);
                        (e - a - t * u).hypot(s - b - t * v) > radius + 1.
                    })
                };
                assert!(catalog.footways().iter().filter_map(regional_path)
                    .all(|p| clear(p.points, 0.5 * p.width_m)), "{label}: measured path");
                assert!(catalog.turf().uncertain_paths.iter().all(|(_, p, r)| clear(p, *r)),
                    "{label}: path uncertainty");
                rays.push([px as f32, (py + 3.) as f32, pz as f32, 0.]);
            }
        }
    }
    let features = look::ShaderFeatures {
        clump_sward: true,
        nature: 0,
        planet_trace_finishes: true,
        rt_gi: true,
        rt_reflect: true,
        rt_shadows: true,
        physical_materials: true,
        radiance_cache: true,
        surface_lighting: true,
        ..look::ShaderFeatures::NONE
    };
    let run = || -> Result<()> {
        limit()?;
        let (mut renderer, means) = renderer_and_means(&ctx, &lib, &authored, false)?;
        renderer.set_keep_depth(true);
        let mut options = renderer.look.options;
        options.clump_sward = true;
        options.lighting.rt_gi = true;
        options.lighting.rt_reflect = true;
        options.shadows = true;
        options.rt_shadows = true;
        options.radiance_cache = true;
        options.physical_materials = true;
        renderer.look.set_options(&ctx.device, options);
        let compiled = renderer.look.compiled_features();
        assert!(compiled.clump_sward && compiled.planet_trace_finishes);
        assert!(renderer.set_planet(&ctx, Some(&cut.scene), false));
        assert!(renderer.attach_cc0(&ctx) > 0);
        renderer.cc0.set_options(cc0::RUN_DEFAULT);
        let probe = ParkingRayProbe::new(&ctx, &renderer, &rays)?;
        let mut runtime = Cc0Runtime::start(
            Some(cache), started, specs, cut.scene.direct_ground_layers(),
        );
        runtime.hold_backing();
        let mut uploads = UploadQueue::new(32 << 20);
        while !runtime.settled() {
            limit()?;
            runtime.pump(&renderer, &ctx.queue, &mut uploads, &authored.materials, Some(&means));
            let (stats, done) = uploads.pump(&renderer, &ctx.queue);
            runtime.after_pump(&done);
            if stats.bytes != 0 {
                ctx.queue.submit([]);
                ctx.device.poll(wgpu::PollType::wait_indefinitely())?;
            } else {
                std::thread::yield_now();
            }
        }
        let report = runtime.report();
        assert_eq!(report["all_sources_loaded"], true, "{report}");
        assert_eq!(report["material_res"], 4096);
        assert_eq!(report["texture_stream"], false);
        assert!(renderer.cc0.is_on());
        let vt = renderer.cc0.virtual_report();
        assert_eq!(vt["active"], true);
        let registration = &vt["registration"];
        assert_eq!(registration["shared_active"], true, "{registration}");
        assert_eq!(registration["requested_sources"], registration["admitted_sources"]);
        assert!(registration["admitted_sources"].as_array().unwrap().len() > 27);
        assert_eq!(vt["cache"]["all_scans_pageable"], true);
        assert!(vt["cache"]["fallback_sources"].as_array().unwrap().is_empty());
        assert!(runtime.surveyed_sward_sources_verified(), "{report}");
        assert_eq!(report["surveyed_sward_layers"], json!([ids[0], ids[1]]));
        let witness = |r: &Renderer, published: bool, active: bool, updates: u64| -> Result<()> {
            assert_eq!(r.surveyed_sward_published(), published);
            let backing = if published { cc0::LayerStatus::full(4096) } else { Default::default() };
            for id in ids {
                assert_eq!(r.cc0.material_layer_status(id), backing, "plate {id}");
            }
            let surface = r.planet_surface_status().context("active grass cut")?;
            let grid = &surface["surveyed_paths"]["turf_grid"];
            assert_eq!(grid["areas"], json!([WAY]));
            assert_eq!(grid["source_sha256"], SOURCE);
            let turf = &surface["turf"];
            assert_eq!(turf["source"], json!([PLATES[0], PLATES[1]]));
            assert_eq!(turf["layers"], json!([ids[0], ids[1]]));
            assert_eq!(turf["backing"], json!([backing.json(), backing.json()]));
            assert_eq!(turf["clump_sward"], true);
            assert_eq!(turf["verified_sources"], published, "{turf}");
            assert_eq!(turf["mean"].is_array(), published);
            assert_eq!(turf["last_bound"], active, "{turf}");
            assert_eq!(turf["last_tiling"], active, "{turf}");
            assert!(turf["blades"].is_null(), "ground-only probe contaminated by blades");
            let lighting = r.planet_lighting_status().context("region lighting")?;
            let trace = &lighting["trace_finishes"];
            assert_eq!(lighting["live"], true);
            assert_eq!(trace["requested"], true);
            assert_eq!(trace["attached"], true);
            assert_eq!(trace["turf_attached"], true);
            assert_eq!(trace["turf_source_sha256"], SOURCE);
            assert_eq!(trace["updates"], updates, "{trace}");
            assert_eq!(trace["turf_active"], active, "{trace}");
            if active {
                assert_eq!(trace["turf_mean_linear_rgb_and_roughness"], turf["mean"]);
                for key in ["traced_submissions_since_refresh", "secondary_pass_submissions_since_refresh"] {
                    assert!(trace[key].as_u64().unwrap() > 0, "{trace}");
                }
            } else {
                assert_eq!(trace["turf_mean_linear_rgb_and_roughness"], serde_json::Value::Null);
            }
            Ok(())
        };
        let draw = |r: &mut Renderer, label: &str, published, active, updates| -> Result<_> {
            limit()?;
            assert!(!r.set_planet(&ctx, Some(&cut.scene), false), "cut replaced during publication");
            let before = r.planet_surface_status().unwrap()["submissions"].as_u64().unwrap();
            let image = survey_readback(&ctx, r, &camera, W, H, label, None, &[], 1)?;
            assert_eq!(r.planet_surface_status().unwrap()["submissions"], before + 1);
            witness(r, published, active, updates)?;
            assert_shared_ground(r, active)?;
            Ok((image, probe.read(&ctx, r)?))
        };
        // No more texture pumping, cut swaps or camera changes. The first
        // draw has actual uploaded arrays but no published backing receipts.
        let (held, cold) = draw(&mut renderer, "sward-held", false, false, 0)?;
        runtime.release_backing(&renderer);
        witness(&renderer, true, false, 0)?;
        let mean: [f32; 4] = serde_json::from_value(
            renderer.planet_surface_status().unwrap()["turf"]["mean"].clone(),
        )?;
        assert!(mean.iter().all(|v| v.is_finite() && *v > 0. && *v <= 1.));
        let (on, mapped) = draw(&mut renderer, "sward-mapped", true, true, 1)?;
        limit()?;
        let measured = surveyed_plate_slots(&ctx, &renderer, [ids[0], ids[1]])?;
        assert_eq!(mean, measured, "published turf differs from GPU plate table");
        renderer.cc0.set_options(cc0::RUN_DEFAULT & !cc0::RUN_GROUND);
        let (masked, disabled) = draw(&mut renderer, "sward-masked", true, false, 2)?;
        renderer.cc0.set_options(cc0::RUN_DEFAULT);
        let (restored, again) = draw(&mut renderer, "sward-restored", true, true, 3)?;
        let mut receivers = 0;
        for (i, h) in cold[..inside].iter().enumerate().filter(|(_, h)| parking_ground_hit(h)) {
            for next in [&mapped[i], &disabled[i], &again[i]] {
                same_parking_hit(h, next);
            }
            assert_eq!(parking_finish(h), parking_finish(&disabled[i]), "masked turf at ray {i}");
            let finish = parking_finish(&mapped[i]);
            assert_eq!(finish, parking_finish(&again[i]));
            for (actual, expected) in finish.into_iter().zip(mean) {
                assert!((actual - expected).abs() < 1e-5, "ray {i}: {finish:?} vs {mean:?}");
            }
            assert!((0..3).any(|k| (finish[k] - parking_finish(h)[k]).abs() > 1e-4));
            receivers += 1;
        }
        assert!(receivers >= 16, "insufficient dry terrain rays: {receivers}/{inside}");
        for frame in [&held, &masked, &restored] {
            assert!(frame.depth == on.depth, "sward changed the visible geometry");
        }
        assert!(restored.normal == on.normal, "sward normal restoration failed");
        let changed = |baseline: &SurveyFrame| {
            on.normal.iter().zip(&baseline.normal)
                .filter(|(a, b)| SeaPatch::different(**a, **b)).count()
        };
        let visible = changed(&held);
        assert!(visible > on.normal.len() / 10 && changed(&masked) > on.normal.len() / 10,
            "missing visible surveyed normal detail: {visible}/{}", on.normal.len());
        // Hold the full backing and surveyed paving enabled. Remove only
        // turf in the cook to exclude other newly published ground finishes.
        limit()?;
        cook.turf = false;
        let ordinary = cook.build(position, None)?;
        assert!(ordinary.scene.surveyed_turf_ways().is_empty());
        assert_eq!(ordinary.scene.triangles(), cut.scene.triangles());
        assert!(renderer.set_planet(&ctx, Some(&ordinary.scene), false));
        let off = survey_readback(&ctx, &mut renderer, &camera, W, H, "sward-no-survey", None, &[], 1)?;
        assert_shared_ground(&renderer, true)?;
        assert!(renderer.surveyed_sward_published());
        assert!(off.depth == on.depth, "survey-only rollback changed terrain geometry");
        assert!(changed(&off) > on.normal.len() / 10, "other finishes explain the normal change");
        let ordinary_hits = probe.read(&ctx, &renderer)?;
        for (i, h) in cold[..inside].iter().enumerate().filter(|(_, h)| parking_ground_hit(h)) {
            same_parking_hit(h, &ordinary_hits[i]);
            assert_eq!(parking_finish(h), parking_finish(&ordinary_hits[i]), "other finish at ray {i}");
        }
        // Keep the paving, direct plates and ordinary ground on in the
        // independent no-survey cut. Held/masked hits must also agree, so
        // neither a published path nor an accidentally flat fallback counts.
        let mut outside = [0usize; 4];
        for (side, (label, _, _)) in groups.into_iter().enumerate() {
            let start = inside + 9 * side;
            for i in start..start + 9 {
                let h = &ordinary_hits[i];
                if !parking_ground_hit(h) { continue; }
                for next in [&cold[i], &mapped[i], &disabled[i], &again[i]] {
                    same_parking_hit(h, next);
                    assert_eq!(parking_finish(next), parking_finish(h), "{label}: changed exterior ray {i}");
                }
                assert!((0..3).any(|k| (mean[k] - parking_finish(h)[k]).abs() > 1e-4),
                    "{label}: indistinguishable terrain at ray {i}");
                outside[side] += 1;
            }
            assert!(outside[side] >= 6, "{label}: insufficient exterior terrain rays {outside:?}");
        }
        eprintln!("dry unchanged exterior rays (west, east, north, south) {outside:?} of 9 each");
        eprintln!(
            "Canberra grass {WAY}, direct 4K {ids:?}, {W}x{H}, changed normals {visible}/{}, \
             dry terrain rays {receivers}/{}, verified mean {mean:?}, elapsed {:?}",
            on.normal.len(), inside, started.elapsed(),
        );
        renderer.set_planet(&ctx, None, false);
        limit()
    };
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

// A separate, test-only textureLoad probe. Read actual decoded mip-zero
// channels from each direct slot and the corresponding GPU material rows.
// No second decode of a 4K JPEG, cache parser or production shader variant.
fn surveyed_plate_slots(ctx: &GpuContext, r: &Renderer, ids: [u32; 2]) -> Result<[f32; 4]> {
    const PROBE: &str = r#"
@group(0) @binding(0) var albedo: texture_2d_array<f32>;
@group(0) @binding(1) var normals: texture_2d_array<f32>;
@group(0) @binding(2) var rhm: texture_2d_array<f32>;
@group(0) @binding(3) var<storage, read> roles: array<u32, 2>;
@group(0) @binding(4) var<storage, read_write> pixels: array<vec4f>;
fn occ(p: vec2i, layer: i32) -> f32 { return textureLoad(rhm, p, layer, 0).g; }
@compute @workgroup_size(8, 8)
fn read_slots(@builtin(global_invocation_id) i: vec3u) {
    // One asymmetric interior point per 32x32 cell. Keep the four
    // neighbours in-bounds including the first and last cell.
    let phase = vec2u(17u*i.y + 13u*i.x, 11u*i.y + 23u*i.x) % vec2u(30u);
    let p = vec2i(i.xy * 32u + vec2u(1u) + phase);
    let slot = i32(roles[i.z]);
    let dx = vec2i(1,0);
    let dy = vec2i(0,1);
    let grad = vec2f(occ(p-dx,slot) - occ(p+dx,slot), occ(p+dy,slot) - occ(p-dy,slot));
    let j = 3u * ((i.z * 128u + i.y) * 128u + i.x);
    pixels[j] = textureLoad(albedo, p, slot, 0);
    pixels[j+1u] = textureLoad(rhm, p, slot, 0);
    pixels[j+2u] = vec4f(textureLoad(normals, p, slot, 0).xy * 2. - vec2f(1.), grad);
}
"#;
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("direct surveyed plate channels"),
        source: wgpu::ShaderSource::Wgsl(PROBE.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &module, entry_point: Some("read_slots"),
        compilation_options: Default::default(), cache: None,
    });
    let views = [0u8, 1, 2].map(|k| {
        let tex = r.cc0.array(k).expect("material array");
        assert_eq!(tex.format(), cc0::FORMATS[k as usize]);
        assert_eq!((tex.size().width, tex.size().height), (4096, 4096));
        assert!(ids.iter().all(|&id| id < tex.size().depth_or_array_layers));
        tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default()
        })
    });
    let roles = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::cast_slice(&ids), usage: wgpu::BufferUsages::STORAGE,
    });
    const N: usize = 128 * 128;
    const BYTES: u64 = (2 * N * 3 * 16) as u64;
    let buffer = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage, mapped_at_creation: false,
    });
    let out = buffer(BYTES, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(BYTES + 64, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&views[0]) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[1]) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[2]) },
            wgpu::BindGroupEntry { binding: 3, resource: roles.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: out.as_entire_binding() },
        ],
    });
    let (_, layers) = r.cc0.table_buffers().context("GPU layer means")?;
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(16, 16, 2);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, BYTES);
    for (role, id) in ids.into_iter().enumerate() {
        let source = u64::from(id) * (cc0::LAYER_VEC4 * 16) as u64;
        enc.copy_buffer_to_buffer(layers, source, &read, BYTES + 32 * role as u64, 32);
    }
    ctx.queue.submit([enc.finish()]);
    let floats: Vec<f32> = bytemuck::pod_collect_to_vec(&eo_render::read_mapped(ctx, &read)?);
    assert!(floats.iter().all(|v| v.is_finite()));
    let (samples, table) = floats.split_at(BYTES as usize / 4);
    let rows = [0usize, 8].map(|k| [table[k], table[k+1], table[k+2], table[k+4], table[k+5]]);
    let mut mean = [0.; 4];
    for (slot, row) in rows.iter().enumerate() {
        let mut sum = [0f64; 12];
        let mut cross = [0f64; 3];
        let mut sq = [0f64; 6];
        for p in samples[slot*N*12..(slot+1)*N*12].chunks_exact(12) {
            let v: [f64; 12] = std::array::from_fn(|i| f64::from(p[i]));
            for i in 0..12 { sum[i] += v[i]; }
            // The source generator derives OpenGL +Y normals and AO from
            // the same local relief. Check both signs and spatial alignment.
            let luma = v[0]*0.2126 + v[1]*0.7152 + v[2]*0.0722;
            for (j, (a, b)) in [(v[8], v[10]), (v[9], v[11]), (luma, v[5])].into_iter().enumerate() {
                cross[j] += a*b;
                sq[2*j] += a*a;
                sq[2*j+1] += b*b;
            }
        }
        let avg = sum.map(|v| v / N as f64);
        let luma = avg[0]*0.2126 + avg[1]*0.7152 + avg[2]*0.0722;
        let pairs = [(avg[8], avg[10]), (avg[9], avg[11]), (luma, avg[5])];
        let correlation: [f64; 3] = std::array::from_fn(|k| {
            let (a, b) = pairs[k];
            let scale = ((sq[2*k] / N as f64 - a*a) * (sq[2*k+1] / N as f64 - b*b)).sqrt();
            (cross[k] / N as f64 - a*b) / scale
        });
        let measured = [avg[0], avg[1], avg[2], avg[4], avg[5]];
        eprintln!("plate {}: layer {row:?}, sampled {measured:?}, x/y relief and luma-AO correlation {correlation:?}", ids[slot]);
        assert!(avg[3] > 0.99 && (avg[6]-0.5).abs() < 0.02 && avg[7] < 0.03);
        // 16,384 stratified mip-zero samples. Distinguish a coherent
        // signal from unrelated maps and reject constant or mirrored normals.
        assert!(correlation.iter().all(|v| v.is_finite() && *v > 0.08));
        let error = |target: &[f32; 5]| (0..5).map(|k| (measured[k] - f64::from(target[k])).powi(2)).sum::<f64>();
        assert!(error(row) < error(&rows[1 - slot]), "swapped or repeated direct plate");
        // BC endpoint quantization and the sparse grid preclude exact
        // per-channel equality. Require the exact table-derived ray mean.
        assert!((0..5).all(|k| (measured[k] - f64::from(row[k])).abs() < 0.02));
        for k in 0..3 { mean[k] += 0.5 * row[k]; }
        mean[3] += 0.5 * (0.78 + (row[3] - 0.78) * 1.45).clamp(0.44, 0.97);
    }
    Ok(mean)
}
