//! (stage P1) The opt-in features' shader code compiled out when they are
//! off (look.rs `ShaderFeatures`): a renderer whose pipelines carry none of
//! it draws the default frame bit for bit as one that carries all of it, and a
//! renderer carrying only the lighting additions it is asked for draws them
//! as one carrying every feature. Needs a GPU.

use eo_render::camera::Camera;
use eo_render::look::{self, LightingOptions, LookOptions, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::Vec3;

const W: u32 = 192;
const H: u32 = 108;

fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

fn quad_box(min: Vec3, max: Vec3, kind: ObjectKind, verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let base = verts.len() as i32;
    let first = idx.len() as u32;
    for i in 0..8 {
        let p = Vec3::new(if i & 1 != 0 { max.x } else { min.x }, if i & 2 != 0 { max.y } else { min.y }, if i & 4 != 0 { max.z } else { min.z });
        verts.push(Vertex { pos: p.to_array(), normal: 0, color: 0xff80_8080 });
    }
    let faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
    for f in faces {
        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    objects.push(GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
}

/// A terrain slab and a box that shadows it, seen from above, its pipelines
/// made with `features` compiled in, its look options `lighting`.
fn scene(ctx: &GpuContext, features: ShaderFeatures, lighting: LightingOptions) -> Renderer {
    look::with_shader_features(features, || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        quad_box(Vec3::new(-60.0, -1.0, -60.0), Vec3::new(60.0, 0.0, 60.0), ObjectKind::Terrain, &mut v, &mut i, &mut o);
        quad_box(Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 10.0, 2.0), ObjectKind::Building, &mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        // without the occlusion pass, which differs between two identical frames on its own.
        let opts = LookOptions { ao: false, lighting, ..r.look.options };
        r.look.set_options(&ctx.device, opts);
        r.look.set_time_of_day(15.0);
        r
    })
}

/// Two frames (pipelines made on demand are made in `features`' scope); the HDR target's bytes.
fn render(ctx: &GpuContext, r: &Renderer, features: ShaderFeatures) -> Vec<u8> {
    look::with_shader_features(features, || {
        let d = &ctx.device;
        let out = d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let ov = out.create_view(&Default::default());
        let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
        let cam = Camera::new(Vec3::new(0.0, 40.0, 25.0), 0.0, -1.0, W as f32 / H as f32);
        for _ in 0..2 {
            r.update(&ctx.queue, &cam);
            let mut enc = d.create_command_encoder(&Default::default());
            r.encode(&mut enc, &ov, None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);
        }
        let hdr = r.look.hdr_target(W, H);
        let row = (W * 8).div_ceil(256) * 256;
        let buf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * H) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            hdr.texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) } },
            wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        );
        ctx.queue.submit([enc.finish()]);
        let raw = read_mapped(ctx, &buf).unwrap();
        raw.chunks(row as usize).flat_map(|r| r[..(W * 8) as usize].to_vec()).collect()
    })
}

fn differ(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.chunks(8).zip(b.chunks(8)).filter(|(p, q)| p != q).count()
}

#[test]
fn compiling_the_features_out_leaves_the_default_frame_unchanged() {
    let ctx = ctx();
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let full = scene(&ctx, ShaderFeatures::ALL, LightingOptions::OFF);
    let lean = scene(&ctx, ShaderFeatures::NONE, LightingOptions::OFF);
    let a = render(&ctx, &full, ShaderFeatures::ALL);
    let b = render(&ctx, &lean, ShaderFeatures::NONE);
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("validation error: {e}");
    }
    let n = differ(&a, &b);
    assert_eq!(n, 0, "{n} HDR pixels differ with every feature compiled out");
    assert!(a.chunks(8).any(|p| p.iter().any(|&x| x != 0)), "the frame is drawn");
}

#[test]
fn a_feature_compiled_in_alone_draws_as_with_every_feature_in() {
    let ctx = ctx();
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    // the lighting additions that need no attached resources (their stand-ins are bound).
    for lighting in [
        LightingOptions { cascade_blend: true, ..LightingOptions::OFF },
        LightingOptions { smooth_time: true, ..LightingOptions::OFF },
        LightingOptions { cascade_blend: true, far_shadows: 1, probe_grid: 1, light_shadows: 1, headlight_shadows: 2, lit_fog: 1, smooth_time: true, ..LightingOptions::OFF },
    ] {
        let own = ShaderFeatures::of(&LookOptions { lighting, ..LookOptions::default() }, false, false, false);
        assert_eq!(own.lx_bits, lighting.mask());
        let full = scene(&ctx, ShaderFeatures::ALL, lighting);
        let lean = scene(&ctx, own, lighting);
        let a = render(&ctx, &full, ShaderFeatures::ALL);
        let b = render(&ctx, &lean, own);
        let n = differ(&a, &b);
        assert_eq!(n, 0, "{lighting:?}: {n} HDR pixels differ with only its own code compiled in");
    }
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("validation error: {e}");
    }
}

#[test]
fn unified_reflect_and_window_sunlight_compile_and_render_cleanly_on_gpu() {
    let ctx = ctx();
    for (unified_reflect, window_sunlight, aaa) in [
        (true, false, 0u32),
        (false, true, 0u32),
        (true, true, 0u32),
        (true, true, look::AAA_ALL),
    ] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let f = ShaderFeatures { unified_reflect, window_sunlight, aaa_buildings: aaa, ..ShaderFeatures::ALL };
        let mut r = scene(&ctx, f, LightingOptions::OFF);
        let opts = LookOptions { ao: false, unified_reflect, window_sunlight, aaa_buildings: aaa, ..r.look.options };
        r.look.set_options(&ctx.device, opts);
        let raw = render(&ctx, &r, f);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error (ur={unified_reflect}, ws={window_sunlight}, aaa={aaa}): {e}");
        }
        assert!(raw.chunks(8).any(|p| p.iter().any(|&x| x != 0)), "frame drawn (ur={unified_reflect}, ws={window_sunlight}, aaa={aaa})");
    }
}

#[test]
fn glass_rt_compiles_and_renders_with_fragment_ray_query_on_gpu() {
    eo_render::rt_scene::set_wanted(true);
    let ctx = ctx();
    for aaa in [0u32, look::AAA_ALL] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let opts = LookOptions {
            ao: false,
            glass_rt: true,
            unified_reflect: true,
            window_sunlight: true,
            rt_refine: true,
            aaa_buildings: aaa,
            lighting: LightingOptions { rt_reflect: true, ..LightingOptions::OFF },
            ..LookOptions::default()
        };
        let f = ShaderFeatures::of(&opts, false, false, false);
        assert!(f.glass_rt && f.rt_reflect && f.unified_reflect && f.window_sunlight && !f.rt_gi);
        let mut r = scene(&ctx, f, opts.lighting);
        r.look.set_options(&ctx.device, opts);
        if ctx.ray_query {
            assert!(r.rt_scene_live(), "rt_scene must be live under --glass-rt on ray-query GPU (aaa={aaa})");
            assert!(r.rt_reflect().is_some_and(|rr| rr.glass_rt()), "rt_reflect glass_rt pass must be active (aaa={aaa})");
        }
        let raw = render(&ctx, &r, f);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error under --glass-rt (aaa={aaa}): {e}");
        }
        assert!(raw.chunks(8).any(|p| p.iter().any(|&x| x != 0)), "frame drawn under --glass-rt (aaa={aaa})");
    }
}

#[test]
fn hybrid_rooms_and_glass_rt_compile_and_render_cleanly_on_gpu() {
    eo_render::rt_scene::set_wanted(true);
    let ctx = ctx();
    for (glass_rt, aaa) in [(false, 0u32), (false, look::AAA_ALL), (true, 0u32), (true, look::AAA_ALL)] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let opts = LookOptions {
            ao: false,
            hybrid_rooms: true,
            glass_rt,
            unified_reflect: glass_rt,
            window_sunlight: true,
            aaa_buildings: aaa,
            lighting: LightingOptions { rt_reflect: glass_rt, ..LightingOptions::OFF },
            ..LookOptions::default()
        };
        let f = ShaderFeatures::of(&opts, false, false, false);
        assert!(f.hybrid_rooms && f.window_sunlight && f.glass_rt == glass_rt);
        let mut r = scene(&ctx, f, opts.lighting);
        r.look.set_options(&ctx.device, opts);
        let raw = render(&ctx, &r, f);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error under --hybrid-rooms (glass_rt={glass_rt}, aaa={aaa}): {e}");
        }
        assert!(
            raw.chunks(8).any(|p| p.iter().any(|&x| x != 0)),
            "frame drawn under --hybrid-rooms (glass_rt={glass_rt}, aaa={aaa})"
        );
    }
}

#[test]
fn rt_shadows_and_high_altitude_glass_rt_render_cleanly_on_gpu() {
    eo_render::rt_scene::set_wanted(true);
    let ctx = ctx();
    // Standalone --rt-shadows and full combined (--rt-gi + --rt-reflect + --glass-rt + --rt-shadows),
    // verifying GSlot::K MRT layout (<= 52 B/px) and zero validation errors on GPU.
    for (rt_gi, glass_rt, aaa) in [
        (false, false, 0u32),
        (false, false, look::AAA_ALL),
        (true, true, look::AAA_ALL),
    ] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let opts = LookOptions {
            ao: false,
            rt_shadows: true,
            glass_rt,
            unified_reflect: glass_rt,
            window_sunlight: glass_rt,
            rt_refine: glass_rt,
            aaa_buildings: aaa,
            lighting: LightingOptions { rt_gi, rt_reflect: glass_rt, ..LightingOptions::OFF },
            ..LookOptions::default()
        };
        let f = ShaderFeatures::of(&opts, false, false, false);
        assert!(f.rt_shadows && f.rt_gi == rt_gi && f.glass_rt == glass_rt);
        let mut r = scene(&ctx, f, opts.lighting);
        r.look.set_options(&ctx.device, opts);
        if ctx.ray_query {
            assert!(r.rt_scene_live(), "rt_scene must be live under --rt-shadows (gi={rt_gi}, glass={glass_rt})");
            assert!(r.rt_shadow().is_some(), "rt_shadow pass must be active (gi={rt_gi}, glass={glass_rt})");
        }
        let raw = render(&ctx, &r, f);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error under --rt-shadows (gi={rt_gi}, glass={glass_rt}, aaa={aaa}): {e}");
        }
        assert!(
            raw.chunks(8).any(|p| p.iter().any(|&x| x != 0)),
            "frame drawn under --rt-shadows (gi={rt_gi}, glass={glass_rt}, aaa={aaa})"
        );
        // High-altitude fallback (`eye.y > 420 m`) under `--glass-rt` must fall back to non-RT blend_pipeline
        // cleanly without binding or tracing a stale/unbuilt TLAS.
        if glass_rt {
            let hi_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            look::with_shader_features(f, || {
                let d = &ctx.device;
                let out = d.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let ov = out.create_view(&Default::default());
                let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
                let hi_cam = Camera::new(Vec3::new(0.0, 520.0, 25.0), 0.0, -1.2, W as f32 / H as f32);
                r.update(&ctx.queue, &hi_cam);
                let mut enc = d.create_command_encoder(&Default::default());
                r.encode(&mut enc, &ov, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
            });
            if let Some(e) = pollster::block_on(hi_scope.pop()) {
                panic!("validation error at eye.y > 420 m under --glass-rt: {e}");
            }
        }
    }
}

#[test]
fn pillar_4b_high_hyper_night_wet_tunnels_and_glass_rt_compile_and_render_on_gpu() {
    eo_render::rt_scene::set_wanted(true);
    let ctx = ctx();
    let street_all = look::STREET_WEAR
        | look::STREET_GLARE
        | look::STREET_AGGREGATE
        | look::PLAZA_SETTS
        | look::WALK_RELIEF
        | look::MATTE_WHEEL_PATHS
        | look::AGED_AGGREGATE
        | look::ROAD_WEAR
        | look::PAVEMENT_AGE;
    let high_lit = LightingOptions {
        cascade_blend: true,
        far_shadows: 1,
        ambient_volume: 1,
        probe_grid: 0,
        light_shadows: 1,
        light_shadow_moving: false,
        headlight_shadows: 2,
        lit_fog: 1,
        smooth_time: true,
        ground_bounce: true,
        rt_gi: false,
        rt_reflect: false,
        path_trace: false,
        ..LightingOptions::OFF
    };
    let hyper_lit = LightingOptions {
        far_shadows: 2,
        ambient_volume: 2,
        probe_grid: 2,
        light_shadows: 3,
        light_shadow_moving: true,
        headlight_shadows: 8,
        lit_fog: 2,
        ..high_lit
    };
    let agent_lib = eo_data::DataPaths::discover()
        .ok()
        .and_then(|p| eo_agents::library::Library::load(&p.repo_root, Some(&eo_assets::default_cache_dir())).ok());
    for (label, base_lit, glass_rt, rt_local_lights) in [
        ("high+tunnels+neon+wet", high_lit, false, true),
        ("hyper+tunnels+neon+wet", hyper_lit, false, true),
        ("high+tunnels+neon+wet+glass-rt", high_lit, true, true),
        ("hyper+tunnels+neon+wet+glass-rt+no-rt-local", hyper_lit, true, false),
    ] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let lighting = LightingOptions { rt_reflect: glass_rt, ..base_lit };
        let opts = LookOptions {
            ao: false,
            lighting,
            shadow_slope_bias: true,
            grime: 2,
            street_life: 2,
            photo_finish: 2,
            look: look::LookProfile::Cinematic,
            aaa_buildings: look::AAA_ALL,
            street_pbr: true,
            glass_rt,
            unified_reflect: glass_rt,
            window_sunlight: glass_rt,
            rt_refine: glass_rt,
            rt_local_lights,
            sky: eo_render::sky::SkyOptions {
                shop_light: 2,
                cinematic: true,
                neon_lights: true,
                wet_override: Some(0.8),
                wet_surfaces: true,
                wet_relief: true,
                screen_reflect: true,
                lamp_streaks: true,
                rear_lamps: true,
                signal_spill: true,
                vehicle_signal_lights: true,
                night_photometry: true,
                lit_rooms: true,
                room_depth: true,
                office_floors: true,
                lamp_bounce: true,
                lamp_units: true,
                luminaires: true,
                ..Default::default()
            },
            ..LookOptions::default()
        };
        let mut f = ShaderFeatures::of(&opts, true, true, true);
        f.street = street_all;
        f.car_materials = true;
        f.car_reflections = true;
        f.car_finish = true;
        assert!(f.structures && f.tunnels && f.street_pbr && f.wet_surfaces && f.wet_relief && f.lamp_streaks);
        assert!(f.rear_lamps && f.signal_spill && f.night_photometry && f.lit_rooms && f.room_depth && f.office_floors);
        assert!(!f.car_signals, "{label}: compute vehicle signals stay decoupled from fragment agents_draw");
        let mut r = scene(&ctx, f, opts.lighting);
        r.look.set_options(&ctx.device, opts);
        r.look.set_time_of_day(21.5);
        // Compile real Metal `agents_draw.wgsl` pipelines under `high`/`hyper` + `--structures --tunnels` + `--car-finish`.
        if let Some(lib) = &agent_lib {
            look::with_shader_features(f, || {
                r.attach_agents(&ctx, lib).unwrap_or_else(|e| panic!("attach_agents ({label}): {e:#}"));
            });
        }
        let raw = render(&ctx, &r, f);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error ({label}): {e}");
        }
        assert!(raw.chunks(8).any(|p| p.iter().any(|&x| x != 0)), "night wet frame drawn ({label})");
    }
}

#[test]
fn pillar_4c_high_hyper_god_rays_marine_fog_and_weather_marine_on_gpu() {
    let ctx = ctx();
    let high_lit = LightingOptions {
        cascade_blend: true,
        far_shadows: 1,
        ambient_volume: 1,
        probe_grid: 0,
        light_shadows: 1,
        light_shadow_moving: false,
        headlight_shadows: 2,
        lit_fog: 1,
        smooth_time: true,
        ground_bounce: true,
        rt_gi: false,
        rt_reflect: false,
        path_trace: false,
        ..LightingOptions::OFF
    };
    let hyper_lit = LightingOptions {
        far_shadows: 2,
        ambient_volume: 2,
        probe_grid: 2,
        light_shadows: 3,
        light_shadow_moving: true,
        headlight_shadows: 8,
        lit_fog: 2,
        ..high_lit
    };

    // 1. Medium default (god_rays=false, marine_fog=false, lit_fog=0) must allocate 0 lit_fog bytes and dispatch 0 frames.
    {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let opts = LookOptions { ao: false, ..LookOptions::default() };
        let f = ShaderFeatures::of(&opts, false, false, false);
        let mut r = scene(&ctx, f, opts.lighting);
        r.look.set_options(&ctx.device, opts);
        r.look.set_time_of_day(17.5);
        let raw = render(&ctx, &r, f);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error (medium default): {e}");
        }
        assert!(raw.chunks(8).any(|p| p.iter().any(|&x| x != 0)), "medium default frame drawn");
        assert_eq!(r.lit_fog.bytes(), 0, "medium must allocate 0 lit_fog bytes");
        assert_eq!(r.lit_fog.stats().frames, 0, "medium must dispatch 0 lit_fog frames");
    }

    // 2. High + --no-god-rays during daytime must skip lit_fog froxel dispatch (0 daytime frames).
    {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let opts = LookOptions {
            ao: false,
            lighting: high_lit,
            look: look::LookProfile::Cinematic,
            sky: eo_render::sky::SkyOptions {
                cinematic: true,
                god_rays: false,
                marine_fog: true,
                weather: eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Marine),
                ..Default::default()
            },
            ..LookOptions::default()
        };
        let f = ShaderFeatures::of(&opts, false, false, false);
        let mut r = scene(&ctx, f, opts.lighting);
        r.look.set_options(&ctx.device, opts);
        r.look.set_time_of_day(17.5);
        let raw = render(&ctx, &r, f);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error (high --no-god-rays marine): {e}");
        }
        assert!(raw.chunks(8).any(|p| p.iter().any(|&x| x != 0)));
        assert!(!r.look.sky.god_rays_on());
        assert!(r.look.sky.marine_fog_on());
        assert_eq!(r.lit_fog.stats().frames, 0, "daytime lit_fog must skip when --no-god-rays");
        assert!(r.lit_fog.stats().skipped > 0, "daytime lit_fog skip counter increments when --no-god-rays");
    }

    // 3. High & Hyper with --god-rays + --marine-fog across --weather marine (morning & golden hour)
    //    and --weather fog (golden hour & night) compile and render with zero Metal validation errors.
    for (label, lighting, weather, hour, expect_day_froxels) in [
        ("high+marine+golden", high_lit, eo_sky::Kind::Marine, 17.5, true),
        ("high+marine+morning", high_lit, eo_sky::Kind::Marine, 8.5, true),
        ("hyper+marine+golden", hyper_lit, eo_sky::Kind::Marine, 17.5, true),
        ("high+fog+golden", high_lit, eo_sky::Kind::Fog, 17.8, true),
        ("hyper+fog+night", hyper_lit, eo_sky::Kind::Fog, 21.5, false),
    ] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let opts = LookOptions {
            ao: false,
            lighting,
            shadow_slope_bias: true,
            grime: lighting.lit_fog,
            street_life: lighting.lit_fog,
            photo_finish: lighting.lit_fog,
            look: look::LookProfile::Cinematic,
            aaa_buildings: look::AAA_ALL,
            sky: eo_render::sky::SkyOptions {
                cinematic: true,
                god_rays: true,
                marine_fog: true,
                shop_light: lighting.lit_fog,
                neon_lights: true,
                wet_surfaces: true,
                wet_relief: true,
                screen_reflect: true,
                lamp_streaks: true,
                rear_lamps: true,
                signal_spill: true,
                vehicle_signal_lights: true,
                night_photometry: true,
                lit_rooms: true,
                room_depth: true,
                office_floors: true,
                lamp_bounce: true,
                lamp_units: true,
                luminaires: true,
                weather: eo_render::sky::WeatherMode::Preset(weather),
                ..Default::default()
            },
            ..LookOptions::default()
        };
        let f = ShaderFeatures::of(&opts, true, true, true);
        let mut r = scene(&ctx, f, opts.lighting);
        r.look.set_options(&ctx.device, opts);
        r.look.set_time_of_day(hour);
        let raw = render(&ctx, &r, f);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error ({label}): {e}");
        }
        assert!(raw.chunks(8).any(|p| p.iter().any(|&x| x != 0)), "frame drawn ({label})");
        assert!(r.look.sky.marine_fog_on(), "{label}: marine_fog_on");
        if expect_day_froxels {
            assert!(r.look.sky.god_rays_on(), "{label}: god_rays_on during daylight");
        }
        assert!(r.lit_fog.stats().frames > 0, "{label}: lit_fog froxel pass must dispatch");
    }
}

/// Render `frames` with slight camera motion and return final output (`Rgba8UnormSrgb`) bytes.
fn render_out(ctx: &GpuContext, r: &Renderer, features: ShaderFeatures, frames: u32) -> Vec<u8> {
    look::with_shader_features(features, || {
        let d = &ctx.device;
        let out = d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let ov = out.create_view(&Default::default());
        let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
        for k in 0..frames {
            let cam = Camera::new(Vec3::new(k as f32 * 0.6, 40.0, 25.0), k as f32 * 0.03, -1.0, W as f32 / H as f32);
            r.update(&ctx.queue, &cam);
            let mut enc = d.create_command_encoder(&Default::default());
            r.encode(&mut enc, &ov, None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);
        }
        let row = (W * 4).div_ceil(256) * 256;
        let buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * H) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            out.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) },
            },
            wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        );
        ctx.queue.submit([enc.finish()]);
        let raw = read_mapped(ctx, &buf).unwrap();
        raw.chunks(row as usize).flat_map(|r| r[..(W * 4) as usize].to_vec()).collect()
    })
}

#[test]
fn pillar_5_camera_post_taau_dof_motion_blur_compile_and_render_on_gpu() {
    let ctx = ctx();

    // 1. Default `medium` allocates zero DoF/MotionBlur resources and keeps bit-identical output.
    {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let opts = LookOptions { ao: false, ..LookOptions::default() };
        let f = ShaderFeatures::of(&opts, false, false, false);
        assert!(!f.taa_polish && !f.taau && !f.rcas && !f.auto_exposure_v2 && !f.dof && !f.motion_blur && !f.bloom_karis);
        let full = scene(&ctx, ShaderFeatures::ALL, LightingOptions::OFF);
        let lean = scene(&ctx, ShaderFeatures::NONE, LightingOptions::OFF);
        let a = render(&ctx, &full, ShaderFeatures::ALL);
        let b = render(&ctx, &lean, ShaderFeatures::NONE);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error (medium default): {e}");
        }
        assert_eq!(differ(&a, &b), 0, "medium default frame must stay 0-pixel unchanged");
        assert_eq!(lean.dof_bytes(), 0);
        assert_eq!(lean.motion_blur_bytes(), 0);
        assert!((lean.look.effective_render_scale() - 1.0).abs() < 1e-6);
    }

    // 2. Pillar 5 individual & combined modes (TAA polish, TAAU 0.75, DoF, Motion Blur,
    //    Karis Bloom, Auto-Exposure v2, RCAS, and `--cine-camera` double-metering elimination)
    //    compile & render cleanly on Metal with zero validation errors.
    for (label, render_scale, cine, cine_cam, dof, mb, rcas, karis, exp_v2, taa_polish) in [
        ("taa-polish+rcas+karis+expv2", 1.0_f32, false, false, false, false, true, true, true, true),
        ("taau-0.75-standalone", 0.75_f32, false, false, false, false, true, false, false, true),
        ("dof+motion-blur-standalone", 1.0_f32, false, false, true, true, false, false, false, false),
        ("full-high-cine-camera-taau-0.75", 0.75_f32, true, true, true, true, true, true, true, true),
        ("full-high-cine-camera-native", 1.0_f32, true, true, true, true, true, true, true, true),
    ] {
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let opts = LookOptions {
            ao: false,
            photo_finish: if cine { 1 } else { 0 },
            look: if cine { look::LookProfile::Cinematic } else { look::LookProfile::Default },
            sky: eo_render::sky::SkyOptions {
                cinematic: cine,
                cine_camera: cine_cam,
                cam_bits: if cine_cam { eo_render::cine_post::CAM_BITS_ALL } else { 0 },
                taa_polish,
                render_scale,
                rcas,
                auto_exposure_v2: exp_v2,
                dof,
                motion_blur: mb,
                bloom_karis: karis,
                ..Default::default()
            },
            ..LookOptions::default()
        };
        let f = ShaderFeatures::of(&opts, false, false, false);
        assert_eq!(f.taa_polish, taa_polish, "{label}");
        assert_eq!(f.taau, render_scale < 0.999 || taa_polish, "{label}");
        assert_eq!(f.rcas, rcas, "{label}");
        assert_eq!(f.auto_exposure_v2, exp_v2, "{label}");
        assert_eq!(f.dof, dof, "{label}");
        assert_eq!(f.motion_blur, mb, "{label}");
        assert_eq!(f.bloom_karis, karis, "{label}");

        let mut r = scene(&ctx, f, opts.lighting);
        r.look.set_options(&ctx.device, opts);
        r.look.set_time_of_day(15.0);
        if cine && cine_cam {
            assert!(!r.look.scene_meter_active(), "{label}: SceneMeter must be disabled when --cine-camera is active");
        }
        let rgba = render_out(&ctx, &r, f, 3);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error ({label}): {e}");
        }
        assert!(rgba.chunks(4).any(|p| p[0] != 0 || p[1] != 0 || p[2] != 0), "{label}: frame must be non-black");
        assert_eq!(r.look.out_size(), (W, H), "{label}: native output size preserved");
        if render_scale < 0.999 {
            let rs = r.look.render_size();
            assert!(rs.0 < W && rs.1 < H, "{label}: TAAU internal render_size {rs:?} must be smaller than ({W}, {H})");
        } else {
            assert_eq!(r.look.render_size(), (W, H), "{label}: native render_size");
        }
        if dof {
            assert!(r.dof_bytes() > 0, "{label}: DoF targets allocated after render");
        } else {
            assert_eq!(r.dof_bytes(), 0, "{label}: 0 DoF bytes when off");
        }
        if mb {
            assert!(r.motion_blur_bytes() > 0, "{label}: Motion Blur targets allocated after render");
        } else {
            assert_eq!(r.motion_blur_bytes(), 0, "{label}: 0 Motion Blur bytes when off");
        }
    }

    // 3. Regression guard for P0 Blocker #1 (`prop-opaque` AGX Metal compile under full `high`
    //    Pillar 5 features) and P0 Blocker #2 (`high --no-taa-polish` with landmark wire overlay +
    //    DoF + Motion Blur).
    {
        let high_p5_opts = LookOptions {
            ao: false,
            photo_finish: 1,
            look: look::LookProfile::Cinematic,
            sky: eo_render::sky::SkyOptions {
                cinematic: true,
                cine_camera: true,
                cam_bits: eo_render::cine_post::CAM_BITS_ALL,
                taa_polish: true,
                render_scale: 1.0,
                rcas: true,
                auto_exposure_v2: true,
                dof: true,
                motion_blur: true,
                bloom_karis: true,
                ..Default::default()
            },
            ..LookOptions::default()
        };
        let high_f = ShaderFeatures {
            taa_polish: true,
            taau: true,
            rcas: true,
            auto_exposure_v2: true,
            dof: true,
            motion_blur: true,
            bloom_karis: true,
            ..ShaderFeatures::ALL
        };
        let prop_src = look::with_shader_features(high_f, look::props_city_base_source);
        assert!(!prop_src.contains("lk_spec_aa_var"), "props_city_base_source must omit TAA_POLISH specular-AA private var");
        assert!(prop_src.contains("fn taau_grad_scale"), "props_city_base_source includes lightweight MIP_BIAS helper when TAAU/TSR is active");
        let prop_med = look::with_shader_features(ShaderFeatures::ALL, look::props_city_base_source);
        assert!(!prop_med.contains("fn taau_grad_scale"), "props_city_base_source must omit MIP_BIAS helper on medium (!taau && !tsr)");
        for sf in ["SF_TAA_POLISH", "SF_TAAU", "SF_RCAS", "SF_AUTO_EXP_V2", "SF_DOF", "SF_MOTION_BLUR", "SF_BLOOM_KARIS"] {
            assert!(!prop_src.contains(&format!("const {sf}: bool = true;")), "props_city_base_source must fold {sf} to false");
        }
        let paths = eo_data::DataPaths::discover().expect("repo data");
        let js = eo_props::JsProps::load().unwrap();
        let ca = eo_data::CaStandards::load(&paths).unwrap();
        let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
        let lib = eo_render::props_lib::PropLibrary::cook(&paths.repo_root, &js, lens).unwrap();

        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut r_high = scene(&ctx, high_f, high_p5_opts.lighting);
        r_high.look.set_options(&ctx.device, high_p5_opts);
        look::with_shader_features(high_f, || {
            r_high.attach_props(&ctx, &lib).expect("prop-opaque/prop-cutout must compile cleanly under high Pillar 5 features");
        });
        let wire_v = [
            eo_render::landmarks::WireVertex { pos: [-10.0, 20.0, 0.0], radius: 0.04, axis: [1.0, 0.0, 0.0], group: 0, dir: [0.0, 1.0, 0.0], color: 0xffc0_c0c0, material: 0 },
            eo_render::landmarks::WireVertex { pos: [10.0, 20.0, 0.0], radius: 0.04, axis: [1.0, 0.0, 0.0], group: 0, dir: [0.0, 1.0, 0.0], color: 0xffc0_c0c0, material: 0 },
            eo_render::landmarks::WireVertex { pos: [0.0, 22.0, 0.0], radius: 0.04, axis: [1.0, 0.0, 0.0], group: 0, dir: [0.0, 1.0, 0.0], color: 0xffc0_c0c0, material: 0 },
        ];
        r_high.attach_landmark_wires(&ctx, &wire_v, &[0, 1, 2]);
        let rgba_high = render_out(&ctx, &r_high, high_f, 2);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error (high Pillar 5 + props + wires): {e}");
        }
        assert!(rgba_high.chunks(4).any(|p| p[0] != 0 || p[1] != 0 || p[2] != 0), "high Pillar 5 + props + wires frame must be non-black");

        // Blocker #2: `high --no-taa-polish` (DoF + Motion Blur ON, `post_resolve_wires == false`)
        // with landmark wire overlay attached must render cleanly without RENDER_ATTACHMENT panic.
        let no_taa_polish_opts = LookOptions {
            ao: false,
            photo_finish: 1,
            look: look::LookProfile::Cinematic,
            sky: eo_render::sky::SkyOptions {
                cinematic: true,
                cine_camera: true,
                cam_bits: eo_render::cine_post::CAM_BITS_ALL,
                taa_polish: false,
                render_scale: 1.0,
                rcas: true,
                auto_exposure_v2: true,
                dof: true,
                motion_blur: true,
                bloom_karis: true,
                ..Default::default()
            },
            ..LookOptions::default()
        };
        let no_taa_polish_f = ShaderFeatures::of(&no_taa_polish_opts, false, false, false);
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut r_ntp = scene(&ctx, no_taa_polish_f, no_taa_polish_opts.lighting);
        r_ntp.look.set_options(&ctx.device, no_taa_polish_opts);
        r_ntp.attach_landmark_wires(&ctx, &wire_v, &[0, 1, 2]);
        let rgba_ntp = render_out(&ctx, &r_ntp, no_taa_polish_f, 2);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation error (high --no-taa-polish + wires + dof + motion_blur): {e}");
        }
        assert!(rgba_ntp.chunks(4).any(|p| p[0] != 0 || p[1] != 0 || p[2] != 0), "high --no-taa-polish frame must be non-black");
    }
}

/// Real Metal GPU compile regression test for Phase 3 (`uv0_maps` + `station` +
/// `interior_volumes` + realistic 30-material `st_tex` + multi-kind `st_sign` + 12-belt
/// `escalators` + `lift_car` + `landmark_access` + class-specialized `world_decals` ON
/// and OFF): builds every split city class pipeline (`draw-opaque-general`,
/// `draw-opaque-street`, `draw-opaque-landmark`, and `draw-opaque-special`) on the live
/// GPU adapter so Apple AGX Metal compiler IR bloat (`XPC_ERROR_CONNECTION_INTERRUPTED`)
/// can never recur.
#[test]
fn phase3_station_uv0_maps_and_world_decals_compile_cleanly_on_gpu() {
    let ctx = ctx();
    let prev_wd = eo_render::cc0_decals::world_decals_enabled();

    struct Cleanup(bool);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            eo_render::cc0_decals::set_world_decals_enabled(self.0);
            eo_render::station::clear_textures();
            eo_render::station::clear_signs();
            eo_render::escalators::set_belts(vec![]);
        }
    }
    let _cleanup = Cleanup(prev_wd);

    // Populate a realistic 30-material Embarcadero Station texture table, 4 sign kinds
    // (portrait + landscape), and 12 escalator belts matching real `--subway --subway-art`.
    let textures: Vec<eo_render::station::StationTexture> = (0u32..30)
        .map(|i| eo_render::station::StationTexture {
            material: 10 + i,
            layer: i % 8,
            repeat_m: 0.8 + (i % 5) as f32 * 0.25,
            albedo: [0.35 + (i % 4) as f32 * 0.08, 0.36, 0.38],
            flatten: 0.35,
            saturation: 1.0,
            tile_tone: if i % 2 == 0 { [0.6, 0.6, 0.92] } else { [0.0, 0.0, 1.0] },
            tile_shift: if i % 3 == 0 { [0.6, 0.6] } else { [0.0, 0.0] },
            joints: if i % 2 == 0 { [0.6, 0.6, 0.008] } else { [0.0, 0.0, 0.0] },
            joint_colour: [0.28, 0.28, 0.27],
            rough_base: 0.14 + (i % 5) as f32 * 0.1,
            rough_gain: 1.2,
            normal: 0.9,
        })
        .collect();
    eo_render::station::set_textures([0.7071, -0.7071], textures);
    let signs = [
        (40u32, eo_render::station::SignKind::Poster, 2u32, 4u32),
        (41u32, eo_render::station::SignKind::Wayfinding, 4u32, 2u32),
        (42u32, eo_render::station::SignKind::Led, 4u32, 2u32),
        (43u32, eo_render::station::SignKind::Plaque, 2u32, 4u32),
    ]
    .into_iter()
    .map(|(material, kind, width, height)| eo_render::station::StationSignSlice {
        material,
        kind,
        emissive: kind.default_emissive(),
        width,
        height,
        rgba: vec![200u8; (width * height * 4) as usize],
    })
    .collect();
    eo_render::station::set_signs(signs);
    let belts: Vec<eo_landmarks::access::Conveyor> = (0..12)
        .map(|i| eo_landmarks::access::Conveyor {
            p: [1950.0 + i as f64 * 3.0, -1620.0],
            u: [0.7071, -0.7071],
            x: 0.0,
            half: 0.6,
            s0: 1.6,
            s1: 12.0,
            s_top: 2.8,
            s_foot: 10.8,
            top_y: -3.96,
            floor_y: -9.24,
            tan: 0.57735,
            pitch: 0.4,
            speed: if i % 2 == 0 { -0.5 } else { 0.5 },
        })
        .collect();
    eo_render::escalators::set_belts(belts);

    for world_decals in [true, false] {
        eo_render::cc0_decals::set_world_decals_enabled(world_decals);
        // 1. Full `--subway --subway-art --no-structures --no-tunnels` stack: `station: true`
        //    activates `CITY_SPECIAL` (`draw-opaque-special`) so Embarcadero Station stays out
        //    of `CITY_GENERAL` (`draw-opaque-general`, which runs `uv0_maps` + `cc0_plaza_decals`).
        let subway_f = ShaderFeatures {
            station: true,
            uv0_maps: true,
            interior_volumes: true,
            escalators: true,
            lift_car: true,
            landmark_access: true,
            house: false,
            structures: false,
            tunnels: false,
            seabed: false,
            ..ShaderFeatures::ALL
        };
        // Verify strict compile-time stripping across every city class before GPU compile.
        look::with_shader_features(subway_f, || {
            let general = look::city_shader_source_class(look::CITY_GENERAL);
            let street = look::city_shader_source_class(look::CITY_STREET);
            let landmark = look::city_shader_source_class(look::CITY_LANDMARK);
            let special = look::city_shader_source_class(look::CITY_SPECIAL);
            assert_eq!(general.contains("fn cc0_plaza_decals("), world_decals, "CITY_GENERAL plaza decals toggle (wd={world_decals})");
            assert!(!general.contains("fn cc0_station_decals(") && !general.contains("fn cc0_landmark_decals("), "CITY_GENERAL must never compile station or bridge landmark decals");
            assert!(!street.contains("cc0_station_decals") && !street.contains("cc0_landmark_decals") && !street.contains("cc0_plaza_decals"), "CITY_STREET must strip all world decals");
            assert_eq!(special.contains("fn cc0_station_decals("), world_decals, "CITY_SPECIAL station decals toggle (wd={world_decals})");
            assert!(!special.contains("fn cc0_landmark_decals(") && !special.contains("fn cc0_plaza_decals("), "CITY_SPECIAL must only compile station decals");
            assert_eq!(landmark.contains("fn cc0_landmark_decals("), world_decals, "CITY_LANDMARK landmark decals toggle (wd={world_decals})");
            assert!(!landmark.contains("fn cc0_station_decals(") && !landmark.contains("fn cc0_plaza_decals("), "CITY_LANDMARK must only compile landmark decals");
        });

        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let r_sub = scene(&ctx, subway_f, LightingOptions::default());
        let hdr_sub = render(&ctx, &r_sub, subway_f);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("GPU validation error (subway + 30 station mats + uv0_maps, world_decals={world_decals}): {e}");
        }
        assert!(!hdr_sub.is_empty());

        // 2. Full 4-class stack with `house + structures + tunnels + seabed + station + uv0_maps`.
        let four_class_f = ShaderFeatures {
            station: true,
            uv0_maps: true,
            interior_volumes: true,
            escalators: true,
            lift_car: true,
            landmark_access: true,
            house: true,
            structures: true,
            tunnels: true,
            seabed: true,
            ..ShaderFeatures::ALL
        };
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let r_4 = scene(&ctx, four_class_f, LightingOptions::default());
        let hdr_4 = render(&ctx, &r_4, four_class_f);
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("GPU validation error (full 4-class + station + uv0_maps, world_decals={world_decals}): {e}");
        }
        assert!(!hdr_4.is_empty());
    }
}

/// Phase 3 underground glass & brushed stainless reflection boundary verification:
/// 1. Naga validation + contract assertions across outdoor-default, station+interior_volumes,
///    supermarket+interior_pbr, and `--no-glass-rt` kill-switch permutations.
/// 2. Live Metal GPU pipeline compile & 2-frame render with `station + interior_volumes +
///    glass_rt + rt_reflect + rt_refine + uv0_maps + supermarket + interior_pbr` active
///    (verifying Metal's 29-buffer fragment limit on `draw-blend-rt` and zero validation errors).
#[test]
fn underground_glass_and_brushed_metal_rt_gates_validate_and_render_on_gpu() {
    use eo_render::interior_volumes::{IV_DEPTH_HAZE, IV_MICRO_AO, IV_PARALLAX_PROBE, IV_SEAL_SKY, IV_SEAL_SUN, IV_TUBE_SPEC, InteriorVolume};
    use wgpu::naga;

    fn validate_wgsl(label: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    let outdoor_rt = ShaderFeatures {
        glass_rt: true,
        rt_reflect: true,
        rt_refine: true,
        unified_reflect: true,
        aaa_buildings: look::AAA_ALL,
        ..ShaderFeatures::ALL
    };
    let station_iv_rt = ShaderFeatures {
        station: true,
        interior_volumes: true,
        uv0_maps: true,
        glass_rt: true,
        rt_reflect: true,
        rt_refine: true,
        unified_reflect: true,
        light_balance: true,
        aaa_buildings: look::AAA_ALL,
        ..ShaderFeatures::ALL
    };
    let market_iv_rt = ShaderFeatures {
        supermarket: true,
        interior_pbr: true,
        interior_volumes: true,
        uv0_maps: true,
        glass_rt: true,
        rt_reflect: true,
        rt_refine: true,
        unified_reflect: true,
        ..ShaderFeatures::ALL
    };
    let station_no_glass_rt = ShaderFeatures {
        station: true,
        interior_volumes: true,
        uv0_maps: true,
        glass_rt: false,
        rt_reflect: false,
        ..ShaderFeatures::ALL
    };

    // 1. Outdoor default (`interior_volumes == false, station == false, supermarket == false`):
    //    zero interior-volume code compiled into city/blend-rt/rt_reflect/rt_composite.
    look::with_shader_features(outdoor_rt, || {
        let blend_rt = look::city_shader_source_blend_rt(&eo_render::rt_scene::city_blend_trace_wgsl(2));
        let refl = eo_render::rt_reflect::shader_source();
        let comp = eo_render::rt_composite::shader_source();
        validate_wgsl("outdoor blend-rt", &blend_rt);
        validate_wgsl("outdoor rt-reflect", &refl);
        validate_wgsl("outdoor rt-composite", &comp);
        assert!(!blend_rt.contains("if (iv.seal_sky"), "outdoor blend-rt must compile out iv.seal_sky branches");
        assert!(!blend_rt.contains("fn iv_eval("), "outdoor blend-rt must compile out iv_eval");
        assert!(!refl.contains("iv_tr"), "outdoor rt-reflect must compile out iv_tr");
        assert!(!comp.contains("in_box > 0.5 && n_up.y < 0.70"), "outdoor rt-composite must compile out interior vertical skip");
    });

    // 2. Station + InteriorVolumes + glass_rt + rt_reflect + light_balance:
    //    verify single-rule boundary across look_light.wgsl, BLEND_GLASS_RT_HOOK, rt_reflect.wgsl, and rt_composite.wgsl.
    // Physical conductors retain their reflected lobe. The legacy path
    // below gates all rough vertical surfaces, including metals.
    look::with_shader_features(station_iv_rt, || {
        for class in [look::CITY_GENERAL, look::CITY_SPECIAL] {
            let city = look::city_shader_source_class(class);
            validate_wgsl("station physical material", &city);
            assert!(city.contains("lk_iv_skip_rt = finish_ray_weight <= 0."));
        }
        let refl = eo_render::rt_reflect::shader_source();
        let comp = eo_render::rt_composite::shader_source();
        validate_wgsl("station physical reflections", &refl);
        validate_wgsl("station physical composite", &comp);
        assert!(!refl.contains("if (iv_tr.seal_sky > 0.5 && n.y < 0.70 && rough >= 0.10) {"));
        assert!(comp.contains("all(textureLoad(rc_gb_d, p, 0).rgb == vec3f(0.))"));
    });
    let legacy_station = ShaderFeatures { physical_materials: false, brushed_metal: false, stable_reflections: false, ..station_iv_rt };
    look::with_shader_features(legacy_station, || {
        let blend_rt = look::city_shader_source_blend_rt(&eo_render::rt_scene::city_blend_trace_wgsl(2));
        let general = look::city_shader_source_class(look::CITY_GENERAL);
        let special = look::city_shader_source_class(look::CITY_SPECIAL);
        let props = look::props_city_source(look::city_shader_source_variant_probes(
            eo_render::ambient::ShaderLevels::Plane,
            look::ShadowLevels::Near,
            false,
        ));
        let refl = eo_render::rt_reflect::shader_source();
        let comp = eo_render::rt_composite::shader_source();
        for (label, src) in [
            ("station blend-rt", &blend_rt),
            ("station general", &general),
            ("station special", &special),
            ("station props", &props),
            ("station rt-reflect", &refl),
            ("station rt-composite", &comp),
        ] {
            validate_wgsl(label, src);
            assert!(!src.contains("// sf:"), "{label}: leftover sf directive");
        }
        assert!(blend_rt.contains("if (iv.seal_sky > 0.05 && !lk_room_glass) {\n        lk_blend_rt_skip = true;"), "blend-rt must gate sealed interiors into lk_blend_rt_skip");
        assert!(blend_rt.contains("const ROOM_GLASS: bool = false;") && blend_rt.contains("lk_room_glass = ROOM_GLASS && "), "without --room-glass no sealed interior passes that gate");
        assert_eq!(blend_rt.matches("&& !lk_blend_rt_skip &&").count(), 2, "both lk_rt_blend_cov and BLEND_GLASS_RT_HOOK must share !lk_blend_rt_skip");
        assert!(blend_rt.contains("if (iv_clear_glass) {"), "blend-rt must unify station F_THIN_GLASS and hero GLB clear/smoked glass");
        assert!(blend_rt.contains("let loc_iv_cap = 0.65"), "blend-rt must soft-shoulder nearby tube specular glints on stacked glass");
        assert!(general.contains("if (lk_iv_skip_rt && !lk_rt_is_glass) {"), "CITY_GENERAL must gate vertical brushed indoor metals past max_rough");
        assert!(special.contains("if (lk_iv_skip_rt && !lk_rt_is_glass) {"), "CITY_SPECIAL must gate vertical brushed indoor metals past max_rough");
        assert!(refl.contains("if (iv_tr.seal_sky > 0.5 && n.y < 0.70 && rough >= 0.10) {"), "rt_reflect must skip vertical rough/brushed indoor surfaces");
        assert!(refl.contains("in_int_floor = in_int_floor || (iv_tr.seal_sky > 0.5 && n.y > 0.85);"), "rt_reflect must keep honed interior marble floors");
        assert!(comp.contains("if (!is_person && !is_glass && in_box > 0.5 && n_up.y < 0.70) {"), "rt_composite must prevent floor-to-door seam bleed on vertical indoor surfaces");
        assert!(!props.contains("if (iv.seal_sky") && !props.contains("fn iv_eval("), "props must strip all InteriorVolume code");
    });

    // 3. Supermarket + interior_pbr + interior_volumes + glass_rt:
    //    preserve supermarket bottle Beer-Lambert shading (`iv_in_sm`) while skipping interior bottle BVH traces (`sm_enc > 0.5`).
    look::with_shader_features(market_iv_rt, || {
        let blend_rt = look::city_shader_source_blend_rt(&eo_render::rt_scene::city_blend_trace_wgsl(2));
        let refl = eo_render::rt_reflect::shader_source();
        let comp = eo_render::rt_composite::shader_source();
        validate_wgsl("market blend-rt", &blend_rt);
        validate_wgsl("market rt-reflect", &refl);
        validate_wgsl("market rt-composite", &comp);
        assert!(blend_rt.contains("iv_in_sm = LK_INTERIOR_PBR && sm_enc > 0.05;"), "supermarket bottles must stay on INTERIOR_PBR optics");
        assert!(blend_rt.contains("if (LK_INTERIOR_PBR && sm_enc > 0.5) {\n        lk_blend_rt_skip = true;"), "supermarket interior glass must skip outdoor BVH traces while outer storefront stays traced");
    });

    // 4. `--no-glass-rt` kill-switch with station + interior_volumes: validates cleanly without RT.
    look::with_shader_features(station_no_glass_rt, || {
        let blend = look::city_shader_source_blend();
        let special = look::city_shader_source_class(look::CITY_SPECIAL);
        validate_wgsl("station no-glass-rt blend", &blend);
        validate_wgsl("station no-glass-rt special", &special);
        assert!(blend.contains("const SF_GLASS_RT: bool = false;"));
    });

    // 5. Real Metal GPU compile & 2-frame render with station + supermarket + interior_volumes + glass_rt + rt_reflect + uv0_maps.
    eo_render::rt_scene::set_wanted(true);
    let ctx = ctx();
    let gpu_opts = LookOptions {
        ao: false,
        interior_pbr: true,
        interior_volumes: true,
        glass_rt: true,
        unified_reflect: true,
        window_sunlight: true,
        rt_refine: true,
        aaa_buildings: look::AAA_ALL,
        lighting: LightingOptions { rt_reflect: true, ..LightingOptions::OFF },
        ..LookOptions::default()
    };
    let mut gpu_f = ShaderFeatures::of(&gpu_opts, false, false, false);
    gpu_f.station = true;
    gpu_f.supermarket = true;
    gpu_f.uv0_maps = true;
    gpu_f.interior_volumes = true;
    let iv = InteriorVolume::from_basis(
        [-20.0, -20.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [40.0, 40.0],
        -5.0,
        12.0,
        IV_SEAL_SUN | IV_SEAL_SKY | IV_DEPTH_HAZE | IV_MICRO_AO | IV_PARALLAX_PROBE | IV_TUBE_SPEC,
    )
    .unwrap()
    .with_ambient_floor([0.65, 0.68, 0.72], 0.06);

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut r = scene(&ctx, gpu_f, gpu_opts.lighting);
    r.look.set_options(&ctx.device, gpu_opts);
    r.look.set_interior_volumes(&ctx.queue, &[iv]);
    let raw = render(&ctx, &r, gpu_f);
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("Metal GPU validation error (station+supermarket+iv+glass_rt+rt_reflect): {e}");
    }
    assert!(raw.chunks(8).any(|p| p.iter().any(|&x| x != 0)), "underground glass-rt frame must draw cleanly on GPU");
}

/// (`--glass-reproject`) the transparent panes' mirror-image distance write validates in
/// `draw-blend-rt` (group 3, lib.rs `GlassHit`), and none of it is in the shader without it.
#[test]
fn glass_reproject_blend_rt_validates_and_is_absent_when_off() {
    let base = ShaderFeatures { glass_rt: true, rt_reflect: true, rt_refine: true, unified_reflect: true, ..ShaderFeatures::ALL };
    look::with_shader_features(ShaderFeatures { glass_reproject: true, ..base }, || {
        let src = look::city_shader_source_blend_rt(&eo_render::rt_scene::city_blend_trace_wgsl(2));
        assert!(src.contains("@group(3) @binding(0) var lk_glass_hit: texture_storage_2d<r32float, write>;"), "the binding");
        assert!(src.contains("textureStore(lk_glass_hit,"), "the write");
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("glass_reproject blend-rt: {}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("glass_reproject blend-rt: {}", e.emit_to_string(&src)));
    });
    look::with_shader_features(base, || {
        let src = look::city_shader_source_blend_rt(&eo_render::rt_scene::city_blend_trace_wgsl(2));
        assert!(!src.contains("lk_glass_hit"), "off: none of its code");
    });
}
