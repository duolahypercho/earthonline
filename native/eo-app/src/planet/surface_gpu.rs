//! Optional real CC0 runtime, isolated from other process-wide feature profiles.
//! The test uses the normal reader, upload queue and VT pager, then compares
//! the same cut with surface detail disabled, enabled and disabled again.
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
    let started = Instant::now();
    assert!(ctx.bc && renderer.attach_cc0(ctx) > 0);
    renderer.cc0.set_options(cc0::RUN_DEFAULT);
    let mut runtime =
        crate::cc0_runtime::Cc0Runtime::start(Some(cache.to_owned()), started, vec![]);
    let mut uploads = UploadQueue::new(32 << 20);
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
    Ok(())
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
