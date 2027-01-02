//! The stager submits a kit upload later than the pump which accepts it.
//! Only a submitted write to an eligible albedo layer changes sun depth.

use super::{Data, Job, Target, UploadQueue, Write};
use crate::authored::{F_ALPHA_MASK, F_UV0_MAPS, GpuMaterial, pack_uv0_f16};
use crate::camera::Camera;
use crate::city_bins::gpu_tests::City;
use crate::look::{self, LookOptions, ShaderFeatures};
use crate::scene::ObjectKind;
use crate::sky::{SkyOptions, WeatherMode};
use crate::{GpuContext, GpuOptions, Renderer, RendererInit, Targets, lab};
use glam::Vec3;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const MASK: Target = Target::Texture { map: 0, layer: 1, mip: 0 };
const OTHER: Target = Target::Texture { map: 0, layer: 0, mip: 0 };
const NORMAL: Target = Target::Texture { map: 1, layer: 1, mip: 0 };

fn scene(ctx: &GpuContext) -> anyhow::Result<Renderer> {
    let mut city = City::default();
    city.add(ObjectKind::Building, 0, &[([-200., -1., -200.], [200., 0., 200.], 0xff808080)]);
    city.add(ObjectKind::Model, 1, &[([-2., 0., -8.], [2., 4., -6.], pack_uv0_f16([0.5; 2]))]);
    let mut mask = GpuMaterial::vertex_colour();
    mask.flags = F_UV0_MAPS | F_ALPHA_MASK;
    mask.layer = 1;
    mask.base[3] = 0.5;
    let options = LookOptions {
        ao: false,
        virtual_shadow_maps: true,
        vsm_compact_receivers: true,
        shadow_map: 2048,
        sun_cutout_shadows: true,
        sky: SkyOptions {
            weather: WeatherMode::Preset(eo_sky::Kind::Clear),
            taa: false,
            rain: false,
            wet: false,
            ssr: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut features = ShaderFeatures::of(&options, false, false, false);
    features.park_aaa = true;
    features.uv0_maps = true;
    let mut renderer = look::with_shader_features(features, || {
        Renderer::from_init(
            ctx,
            &RendererInit {
                vertices: &city.vertices,
                indices: &city.indices,
                objects: &city.objects,
                extra_vertices: 0,
                extra_indices: 0,
                materials: &[GpuMaterial::vertex_colour(), mask],
                groups: &[],
                hlod_enter_m: 0.,
                hlod_exit_m: 0.,
                kit_layers: 2,
                kit_res: 1,
                color_format: FORMAT,
                sample_count: 1,
                multiplier: 1,
                debug_ids: false,
                blend_first_object: 0,
            },
        )
    })?;
    renderer.look.set_options(&ctx.device, options);
    renderer.look.set_time_of_day(15.);
    renderer.write(&ctx.queue, MASK, 0, &[255; 4]);
    Ok(renderer)
}

fn write(target: Target, pixel: [u8; 4]) -> Write {
    Write { target, offset: 0, data: Data::Bytes(pixel.to_vec()) }
}

struct ClearToggles;

impl Drop for ClearToggles {
    fn drop(&mut self) {
        lab::set_toggles(None);
    }
}

#[test]
#[ignore = "requires a native GPU and the city sun pipelines"]
fn staged_sun_mask_invalidates_only_when_the_copy_lands_gpu() -> anyhow::Result<()> {
    let _held = lab::test_toggles();
    let _reset = ClearToggles;
    // Ordinary texture streaming keeps sun pages. A changed mask must still evict them.
    lab::set_toggles(Some([("shadow_texture_keep".into(), "1".into())].into()));
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    let r = scene(&ctx)?;
    let (w, h) = (192, 108);
    let camera = Camera::new(Vec3::new(0., 4.5, 2.5), 0., -0.3, w as f32 / h as f32);
    let targets = Targets::new(&ctx.device, w, h, FORMAT, 1);
    let out = ctx
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let draw = || {
        r.update(&ctx.queue, &camera);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &out, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
        ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        r.virtual_shadow_stats()
    };
    // The first draw collects receiver votes, the second fills pages and the third reuses them.
    draw();
    draw();
    let warm = draw();
    let status = r.look.sun_cutout_status();
    assert_eq!(status["active"], true, "{status}");
    assert_eq!(status["layers"], 1);
    assert!(warm["static_reuse"].as_u64().unwrap_or(0) > 0, "{warm}");
    let all = (1u32 << eo_look::shadow::CASCADES) - 1;
    assert_ne!(r.look.encoded_shadow_mask(), all);

    let mut q = UploadQueue::new(4096).with_ring(true);
    q.time_budget = std::time::Duration::MAX;
    q.push(Job::new(1, vec![write(MASK, [0; 4])], vec![]));
    q.push(Job::new(2, vec![write(OTHER, [17; 4]), write(NORMAL, [33; 4])], vec![]));
    let (staged, done) = q.pump_bulk(&r, &ctx.queue);
    assert_eq!(staged.submitted_bytes, 0);
    assert!(done.is_empty());
    assert_eq!(q.stager_stats().unwrap().3, 12);
    assert_eq!(q.cancel(|tag| tag != 1), [1]);
    q.wait_for_copier();
    let (landed, done) = q.pump_bulk(&r, &ctx.queue);
    assert_eq!(done, [2]);
    assert_eq!(landed.submitted_bytes, 8);
    assert_eq!(r.texture_readback(&ctx, MASK)?, [255; 4]);
    assert_eq!(r.texture_readback(&ctx, OTHER)?, [17; 4]);
    assert_eq!(r.texture_readback(&ctx, NORMAL)?, [33; 4]);
    assert_eq!(r.virtual_shadow_stats()["active"], true);
    let kept = draw();
    assert!(kept["static_reuse"].as_u64().unwrap_or(0) > 0, "{kept}");
    assert_ne!(r.look.encoded_shadow_mask(), all);

    // Change only alpha. The pending copy cannot make the previous depth stale.
    let hole = [255, 255, 255, 0];
    // Repeat a normal after the mask so the last piece cannot erase the earlier invalidation.
    q.push(Job::new(3, vec![write(MASK, hole), write(NORMAL, [33; 4])], vec![]));
    let (staged, done) = q.pump_bulk(&r, &ctx.queue);
    assert_eq!(staged.submitted_bytes, 0);
    assert!(done.is_empty());
    assert_eq!(q.stager_stats().unwrap().3, 20);
    q.wait_for_copier();
    assert_eq!(r.texture_readback(&ctx, MASK)?, [255; 4]);
    assert_eq!(r.virtual_shadow_stats()["active"], true);
    let (landed, done) = q.pump_bulk(&r, &ctx.queue);
    assert_eq!(done, [3]);
    assert_eq!(landed.submitted_bytes, 8);
    assert_eq!(r.texture_readback(&ctx, MASK)?, hole);
    let stale = r.virtual_shadow_stats();
    assert_eq!(stale["active"], false, "{stale}");
    assert_eq!(stale["fallback_reason"], "source_changed");
    assert!(stale["c0_table"].is_null() && stale["clipmap_table"].is_null());

    let fresh = draw();
    assert_eq!(r.look.encoded_shadow_mask(), all);
    assert_eq!(fresh["active"], true, "{fresh}");
    assert_eq!(fresh["static_reuse"], 0);
    assert!(fresh["mapped"].as_u64().unwrap_or(0) > 0, "{fresh}");
    assert_eq!(fresh["static_redraws"], fresh["mapped"]);
    let resumed = draw();
    assert!(resumed["static_reuse"].as_u64().unwrap_or(0) > 0, "{resumed}");
    Ok(())
}
