//! Every bind group, layout and pipeline of the ray passes, made with every
//! switch on, on a device that has no card behind it and the buffer limits of a
//! Metal one. wgpu checks them as it does in the game: a number used twice in a
//! group, a stage with more buffers than Metal has, a shader whose binding its
//! layout lacks. Validating the shaders alone shows none of the three.
use super::*;
use lumen::hit_cache::{TestMode, with_test_mode};
use lumen::speed::{with_hit_regions, with_list_once, with_probe_share};

/// Buffers a stage that wgpu-hal's Metal backend offers (`MAX_USABLE_BUFFERS`).
const METAL_BUFFERS: u32 = 29;

fn no_card() -> crate::GpuContext {
    let limits = wgpu::Limits {
        max_storage_buffers_per_shader_stage: METAL_BUFFERS,
        max_buffers_and_acceleration_structures_per_shader_stage: METAL_BUFFERS,
        // (wgpu keeps lists of these two sizes: as Metal has them)
        max_bind_groups: 8,
        max_color_attachments: 8,
        ..wgpu::Limits::unlimited()
    };
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions { enable: true, limits: Some(limits), ..Default::default() },
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    crate::rt_scene::with_test_ray_queries(|| crate::GpuContext::new(instance, None, crate::GpuOptions::default())).expect("a device without a card")
}

fn refused(d: &wgpu::Device, make: impl FnOnce()) -> bool {
    let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
    make();
    pollster::block_on(scope.pop()).is_some()
}

fn layout_of(d: &wgpu::Device, numbers: &[u32]) {
    let entries: Vec<_> = numbers.iter().map(|&n| lumen::waves::storage(n)).collect();
    let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
    d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
}

/// What `make` gives, or the error wgpu has for it and the name of the step.
fn checked<T>(d: &wgpu::Device, step: &str, make: impl FnOnce() -> T) -> T {
    let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
    let made = make();
    if let Some(error) = pollster::block_on(scope.pop()) {
        panic!("{step}: {error}");
    }
    made
}

fn every_switch<R>(body: impl FnOnce() -> R) -> R {
    look::with_shader_features(play_features(), || launch(|| with_hit_regions(|| with_list_once(|| with_probe_share(|| {
        lumen::adaptive::with_adaptive(true, || lumen::jitter::with(true, || with_test_mode(TestMode::Cells, || {
            rt_gi::with_lumen_surface_cache(true, || rt_gi::with_lumen_radiosity(true, || {
                crate::radiance_cache::with_lumen_radiance_cache(true, || crate::light_field::with_link_history(true, body))
            }))
        })))
    })))))
}

#[test]
fn lumen_layouts_of_every_ray_pass_hold_with_every_switch() {
    let ctx = no_card();
    assert!(ctx.ray_query, "the passes are only made with ray queries");
    // The check itself: it must see both faults.
    let most: Vec<u32> = (0..METAL_BUFFERS).collect();
    assert!(!refused(&ctx.device, || layout_of(&ctx.device, &most)));
    let over: Vec<u32> = (0..=METAL_BUFFERS).collect();
    assert!(refused(&ctx.device, || layout_of(&ctx.device, &over)), "too many buffers");
    assert!(refused(&ctx.device, || layout_of(&ctx.device, &[3, 3])), "one number twice");

    let vp = crate::camera::Camera::new(EYE, 0., 0., 1.6).view_proj_rel();
    every_switch(|| {
        let Scene { ctx, scene, bg } = scene_of(ctx, &[[0.; 16]], &look_uniform(vp), true, false, 0.);
        let d = ctx.device.clone();
        let cache = checked(&d, "the radiance cache", || crate::radiance_cache::RadianceCache::new(&ctx.device, &scene));
        let play = Play { ctx, scene, bg, cache, vp };
        // the gather's sets with the cells and their regions, encoded twice so both parities bind
        let gi = checked(&d, "the gather's passes", || play.gather(Some(TestMode::Cells)));
        for frame in 1..=2 {
            checked(&d, "a gathered frame", || play.frame(&gi, Surface::Noise, frame));
        }
        let _reflect = checked(&d, "the reflections", || {
            crate::rt_reflect::RtReflect::new_with_cache(&d, &play.ctx.queue, &play.scene, Some(&play.cache), gi.hit_cells())
        });
        let _feed = checked(&d, "the light field's feed", || {
            crate::light_field::LightField::new(&d, &play.ctx.queue, &play.scene, play.cache.sample_bind_group_layout())
        });
    });
}
