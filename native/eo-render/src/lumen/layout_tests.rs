//! Every bind group, layout and pipeline of the ray passes, made with every
//! switch on, on a device that has no card behind it and the buffer limits of a
//! Metal one. wgpu checks them as it does in the game: a number used twice in a
//! group, a stage with more buffers than Metal has, a shader whose binding its
//! layout lacks. Validating the shaders alone shows none of the three.
use super::*;
use crate::rt_scene::exact_tests::visibility::scene_of;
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

/// The editor lamp series adds a writable fragment buffer to the shared
/// look layout. Check it with the actual scene layouts, including the
/// indoor fixture table. The two owners have different drawing budgets.
#[test]
fn glass_rt_layouts_hold_with_interior_lamps_and_receiver_capture() {
    let f = look::ShaderFeatures {
        glass_rt: true, rt_reflect: true, physical_materials: true,
        restir_di: true, car_rt: true, ..play_features()
    };
    look::with_shader_features(f, || {
        let ctx = no_card();
        assert!(ctx.ray_query);
        let vp = crate::camera::Camera::new(EYE, 0., 0., 1.6).view_proj_rel();
        let Scene { ctx, scene, .. } = scene_of(ctx, &[[0.; 16]], &look_uniform(vp), true, false, 0.);
        let d = &ctx.device;
        checked(d, "a full set of indoor fixtures", || {
            let lights: [crate::rt_scene::RtInteriorLight; crate::rt_scene::MAX_INTERIOR_LIGHTS] =
                bytemuck::Zeroable::zeroed();
            scene.set_interior(None, &lights);
            scene.set_interior(None, &[]);
        });
        let buffer = |size| d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        });
        let empty = buffer(256);
        let receiver = buffer(crate::light_samples::lamp_receivers::BYTES);
        let look = checked(d, "look with a live lamp recorder", || look::LookGpu::new_with_views(
            d,
            look::LookInit {
                object_buf: &empty, group_buf: &empty, object_count: 1, compact: false,
                counts: None, bounded: false, output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
                sample_count: 1, debug_ids: false, vertex_stride: 20,
            },
            None, Default::default(), Ok(Some(receiver)), None,
        ));
        assert!(look.lamp_receivers.is_some());

        // Only fragment buffers count here. Include the car damage buffer
        // and the shared instance table, even when an individual car omits them.
        let draw = |slots: &[u32]| {
            let entries: Vec<_> = slots.iter().map(|&binding| wgpu::BindGroupLayoutEntry {
                visibility: wgpu::ShaderStages::FRAGMENT, ..lumen::waves::storage(binding)
            }).collect();
            d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries })
        };
        let city = draw(&[0, 1, 2, 10, 11, 16, 21, 22, 26, 27]);
        let car = draw(&[0, 1, 2, 16, 22]);
        let data = draw(&[0, 1, 2, 16]);
        let main = look.main_bind_group_layout();
        let test = |label: &str, layouts: &[Option<&wgpu::BindGroupLayout>]| {
            d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label), bind_group_layouts: layouts, immediate_size: 0,
            });
        };
        let city_rt = scene.city_blend_bind_group_layout();
        let car_rt = scene.bind_group_layout();
        checked(d, "general and plain panes", || {
            test("draw-blend-rt-layout", &[Some(&city), Some(main), Some(city_rt)]);
        });
        checked(d, "traced car windows", || {
            test("agent-car-glass-rays-layout", &[Some(&car), Some(main), Some(&data), Some(car_rt)]);
        });
        // Reproduce the old one-buffer excess. Both layouts must be at the
        // actual Metal boundary, so a missing interior or recorder fails too.
        let extra = draw(&[0]);
        let extra_data = draw(&[0, 1, 2, 16, 17]);
        assert!(refused(d, || test("city over", &[Some(&city), Some(main), Some(city_rt), Some(&extra)])));
        assert!(refused(d, || test("cars over", &[Some(&car), Some(main), Some(&extra_data), Some(car_rt)])));
    });
}

#[test]
fn glass_rt_shaders_share_interior_lamps_in_plain_and_car_windows() {
    use crate::cache_visibility_test::validate;
    use crate::look::ShaderFeatures;
    let f = ShaderFeatures {
        glass_rt: true, rt_reflect: true, unified_reflect: true, rt_gi: true,
        supermarket: true, interior_pbr: true, interior_volumes: true, rt_interior_emitters: true,
        physical_materials: true, source_lighting: true, surface_lighting: true, hybrid_rooms: true,
        car_materials: true, car_reflections: true, car_finish: true, car_rt: true,
        ..ShaderFeatures::ALL
    };
    for glass_reproject in [false, true] {
        let general = crate::live_game::CityRecipe::blend_rt_source(
            ShaderFeatures { glass_reproject, ..f }, true,
        );
        validate(&general);
        validate(&crate::glass_runs::source(&general));
    }
    look::with_shader_features(f, || {
        let cars = crate::agents::physical_materials_test_source()
            .replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
        validate(&crate::agents::car_rt_source(&cars).expect("inline car reflections"));
        validate(&crate::agents::car_rt_glass_source(&cars).expect("mapped cars with sharp glass"));
    });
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

/// The gather as the resident game is launched (r38, r39w): probe share, rest and
/// list once, hit cells as the one light cache, lit by cause, ray waves, the moving
/// directions and the spatial filter. The adaptive probes are off there, and
/// with them on the filter is not made, so the test above never builds it.
#[test]
fn lumen_layouts_hold_with_the_probe_filter_as_r38_is_launched() {
    as_r38_is_launched(false);
}

/// (`--probe-aim-rays`) the same launch with the rays aimed: the plan, the
/// aimed ray kernel and the resolve are made and their groups encoded.
#[test]
fn lumen_layouts_hold_with_the_probe_rays_aimed() {
    as_r38_is_launched(true);
}

/// What launch-r32.sh and launch-r32.more name that the ray passes read. Keep it with them.
const LAUNCHED: &[&str] = &[
    "eo-app", "--play", "--play-look", "--quality", "high",
    "--local-ray-structures", "--refit-ray-bodies", "--refit-moved-ray-vertices", "--lumen-probe-cull", "--lumen-fallback-list", "--ray-waves",
    "--lumen-hit-cache", "--rays-in-turn", "--steady-rooms", "--sealed-rooms", "--light-field-link-history", "--refit-ray-scene",
    "--indoor-lamp-table", "--lumen-probe-share", "--lumen-list-once", "--radiance-motion-moving-only", "--real-windows", "--glass-detail",
    "--lamp-kinds", "--quiet-probe-faces", "--car-rt-maps-in-view", "--light-field", "--light-field-receivers", "--light-field-posed-receivers",
    "--light-field-pose-coverage", "--hero-light-field-receivers", "--lf-phase-correct", "--rt-people-receivers",
    "--lumen", "--rt-gi", "--rt-reflect", "--lumen-radiance-cache", "--lumen-radiosity", "--lumen-reflections", "--lumen-reflection-hemisphere",
    "--rt-shadows", "--rt-leaf-shadows", "--rt-wind-leaf-shadows", "--rt-local-lights", "--rt-interior-emitters", "--source-lighting",
    "--restir-final-visibility", "--restir-ordered-proposals", "--restir-split-direct", "--water-gi", "--rt-map-hold", "--rt-scene-match",
    "--probe-direction-jitter", "--probe-share-rest", "--reflect-read-only", "--hero-station-lamps", "--hero-bounce-light", "--hero-bounce-even",
    "--light-by-cause", "--bounce-by-ray", "--probe-spatial-filter", "--probe-direction-r2", "--car-rt-maps-sealed", "--one-light-cache",
    "--open-windows", "--window-glass", "--tower-glass", "--reflected-city", "--facade-sun", "--window-habits",
    "--listed-lamps-once", "--wheel-blur", "--local-light-updates", "--smooth-doors", "--sea-near-fine",
];

/// (`--probe-even-classes`) the same launch with the classes evened: the gather
/// and the trace are made of their texts.
#[test]
fn lumen_layouts_hold_with_the_probe_classes_evened() {
    crate::even_classes::with(true, || as_r38_is_launched(false));
}

/// (`--probe-class-turns`) with the classes evened and turning.
#[test]
fn lumen_layouts_hold_with_the_probe_classes_turning() {
    crate::even_classes::with(true, || crate::class_turns::with(true, || as_r38_is_launched(false)));
}

fn as_r38_is_launched(aimed: bool) {
    let vp = crate::camera::Camera::new(EYE, 0., 0., 1.6).view_proj_rel();
    let features = look::ShaderFeatures {
        rt_reflect: true, rt_shadows: true, rt_leaf_shadows: true, restir_di: true, window_glass: true, glass_rt: true,
        physical_materials: true, structures: true, tunnels: true, landmark_access: true, garage_lights: true, ..play_features()
    };
    let launched = |body: &mut dyn FnMut()| {
        // the command line, the resident lab (it keeps the builders for its toggles) and the
        // shaders' features; then the switches each module reads from the process's own line
        let hooked = || {
            crate::rt_waves::with_test_waves(|| crate::rt_scene::lamp_table::with(true, || crate::one_light_cache::with_launched(|| {
                crate::light_by_cause::with_launched(|| crate::bounce_by_ray::with_launched(|| crate::reflect_read_only::with_asked(true, || {
                    crate::probe_rest::with_built(true, || lumen::jitter::with(true, || lumen::probe_filter::with(true, || {
                        lumen::aim::with(aimed, || with_test_mode(TestMode::Cells, || rt_gi::with_lumen_surface_cache(true, || {
                            rt_gi::with_lumen_radiosity(true, || crate::radiance_cache::with_lumen_radiance_cache(true, || {
                                crate::light_field::with_link_history(true, &mut *body)
                            }))
                        })))
                    })))
                })))
            })))
        };
        rt_gi::with_process_args(LAUNCHED, || crate::lab::with_lab(|| look::with_shader_features(features, || {
            launch(|| with_list_once(|| with_probe_share(hooked)))
        })))
    };
    let mut card = Some(no_card());
    launched(&mut || {
        let Scene { ctx, scene, bg } = scene_of(card.take().expect("once"), &[[0.; 16]], &look_uniform(vp), true, false, 0.);
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cache = crate::radiance_cache::RadianceCache::new(&ctx.device, &scene);
        let play = Play { ctx, scene, bg, cache, vp };
        let gi = play.gather(Some(TestMode::Cells));
        assert!(gi.probe_filter_built(), "the filter's pass is not in the gather");
        assert_eq!(gi.probe_aim_built(), aimed, "the aimed rays' pass");
        if let Some(error) = pollster::block_on(scope.pop()) {
            panic!("pipelines: {error}");
        }
        let _reflect = checked(&play.ctx.device, "the reflections", || {
            crate::rt_reflect::RtReflect::new_with_cache(&play.ctx.device, &play.ctx.queue, &play.scene, Some(&play.cache), gi.hit_cells())
        });
        let _feed = checked(&play.ctx.device, "the light field's feed", || {
            crate::light_field::LightField::new(&play.ctx.device, &play.ctx.queue, &play.scene, play.cache.sample_bind_group_layout())
        });
        // The frames make and encode every bind group, the filter's among them.
        // This device without a card then refuses the submit for the harness's
        // own traced set (as the test above does on this branch's base); any
        // other error, which would come first, fails.
        let scope = play.ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        for frame in 1..=2 {
            play.frame(&gi, Surface::Noise, frame);
        }
        if let Some(error) = pollster::block_on(scope.pop()) {
            let said = error.to_string();
            assert!(said.contains("is used before it is built"), "frames: {said}");
        }
    });
}


/// Build each opt-in receiver and both parities against the same native
/// scene. A refused donor remains in the receiver dispatch for ReSTIR.
#[test]
fn lumen_final_gather_layouts_choose_one_owner_and_bind_the_native_cache() {
    let vp = crate::camera::Camera::new(EYE, 0., 0., 1.6).view_proj_rel();
    let lite = rt_gi::LUMEN_LITE_SWITCHES;
    let restir = rt_gi::LUMEN_RESTIR_GATHER_SWITCHES;
    look::with_shader_features(play_features(), || launch(|| {
        crate::radiance_cache::with_lumen_radiance_cache(true, || rt_gi::with_lumen_surface_cache(true, || {
            let Scene { ctx, scene, .. } = scene_of(no_card(), &[[0.; 16]], &look_uniform(vp), true, false, 0.);
            let d = &ctx.device;
            let cache = checked(d, "native radiance cache", || crate::radiance_cache::RadianceCache::new(d, &scene));
            for (args, field, resample) in [
                (vec![restir[0], lite[0]], true, false),
                (vec![lite[0], restir[0]], false, true),
                (vec![lite[0], restir[0], restir[1]], true, false),
            ] {
                rt_gi::with_process_args(&args, || crate::probe_rest::with_built(true, || {
                    let gi = checked(d, "final gather", || RtGi::new_with_radiance_cache(
                        d, &ctx.queue, &scene, Some(cache.sample_bind_group_layout())));
                    assert_eq!(gi.lumen_lite_active(),field);
                    assert_eq!(gi.lumen_restir_gather_active(),resample);
                    assert_eq!(gi.lumen_screen_probes_active(),resample);
                    assert!(gi.fallback_list.is_none());
                    let targets = checked(d, "final gather parities", || gi.make_targets((32,24),(64,48)));
                    assert_eq!(targets.probes.is_some(),resample);
                    let status = rt_gi::lumen_final_gather_status(Some(&gi),true,true,Some(0));
                    for key in ["lite","restir"] {
                        assert_eq!(status[key]["active"],false);
                    }
                }));
            }
        }))
    }));
}

/// Exercise binding 13 with both trace formats and the actual guarded
/// pipeline that already owns the slot. No shaders run on this device.
#[test]
fn lumen_probe_capture_layouts_use_only_spare_receiver_scratch() {
    let vp = crate::camera::Camera::new(EYE, 0., 0., 1.6).view_proj_rel();
    for (directional, lite, probes) in [
        (false, false, false), (true, false, false),
        (false, true, false), (true, true, false), (true, false, true),
    ] {
        let features = look::ShaderFeatures { surface_lighting: directional, ..play_features() };
        let args = [
            "--clip", "--light-samples", "--scene-light-capture", "--play-look",
            if lite { "--lumen-lite" } else { "--no-lumen-lite" },
            "--no-gi-contact", "--probe-aim-rays", "--lumen-adaptive-probes",
        ];
        crate::rt_scene::lumen_evidence::with_test_observer(|| rt_gi::with_process_args(&args, || {
            look::with_shader_features(features, || launch(|| lumen::adaptive::with_adaptive(probes, || {
                rt_gi::with_lumen_screen_probes(probes, || rt_gi::with_lumen_surface_cache(true, || {
                    rt_gi::with_lumen_radiosity(directional, || {
                        crate::radiance_cache::with_lumen_radiance_cache(true, || {
                            let Scene { ctx, scene, .. } = scene_of(no_card(), &[[0.;16]], &look_uniform(vp), true, false, 0.);
                            let d = &ctx.device;
                            let cache = checked(d, "capture cache", || crate::radiance_cache::RadianceCache::new(d, &scene));
                            let gi = checked(d, "capture pipelines", || RtGi::new_with_radiance_cache(
                                d, &ctx.queue, &scene, Some(cache.sample_bind_group_layout())));
                            assert_eq!(gi.lumen_lite_active(), lite);
                            assert_eq!(gi.lumen_screen_probes_active(), probes);
                            if probes {
                                assert!(gi.probe_aim_built());
                                assert!(gi.fallback_list.is_some());
                            }
                            let t = checked(d, "capture parities", || gi.make_targets((32,24),(65,49)));
                            assert_eq!(t.choice.is_some(), !probes);
                            for p in 0..2 {
                                checked(d, "capture patch copies", || {
                                    let taps = crate::light_samples::Samples::new(d, vec![[0.,0.],[1.,1.]]).unwrap();
                                    let mut enc = d.create_command_encoder(&Default::default());
                                    let raster = rt_gi::target(d, "raster", (65,49), wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::COPY_SRC);
                                    taps.capture(&mut enc, "raster", &raster);
                                    taps.capture_gi(&mut enc, p as u32, (65,49), [&t.gi_view,&t.z_view,&t.moments[p]], t.choice.as_ref());
                                    let _commands = enc.finish();
                                });
                            }
                        });
                    });
                }));
            })));
        }));
    }
}
