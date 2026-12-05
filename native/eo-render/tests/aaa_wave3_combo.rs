//! Combined Wave 0–3 AAA Photorealistic Suite verification:
//! 1. Naga validation across every pipeline variant with ALL 9 Wave 3 switches
//!    (`--shade-fix`, `--light-balance`, `--air-lens`, `--night-light`,
//!    `--window-glass`, `--car-rt`, `--rt-contact`, `--turf-sward`,
//!    `--natural-ground`) enabled simultaneously alongside `--far-city`,
//!    `--rt-shadows`, `--glass-rt`, `--hybrid-rooms`, `AAA_ALL`, `NATURE_ALL`,
//!    `--stable-car-shadows`, and Wave 1 (`station`, `escalators`, `lift_car`).
//! 2. Real Metal GPU pipeline compilation and 2-frame render with every Wave 3
//!    switch active simultaneously to guard against Apple `MTLCompilerService`
//!    IR aborts and binding/layout mismatches.

use eo_render::ambient::ShaderLevels;
use eo_render::camera::Camera;
use eo_render::look::{self, AAA_ALL, CITY_GENERAL, CITY_LANDMARK, CITY_SPECIAL, CITY_STREET, LightingOptions, LookOptions, NATURE_ALL, ShaderFeatures, ShadowLevels};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, wgpu};
use glam::Vec3;
use wgpu::naga;

fn validate(label: &str, src: &str) {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
}

fn full_wave3_features(with_world: bool) -> ShaderFeatures {
    ShaderFeatures {
        aaa_buildings: AAA_ALL,
        nature: NATURE_ALL,
        cinematic: true,
        structures: with_world,
        tunnels: with_world,
        structure_weather: with_world,
        car_materials: true,
        car_reflections: true,
        car_lamps: true,
        car_wet: true,
        car_finish: true,
        car_signals: true,
        rt_gi: true,
        rt_reflect: true,
        rt_refine: true,
        unified_reflect: true,
        window_sunlight: true,
        glass_rt: true,
        hybrid_rooms: true,
        rt_shadows: true,
        turf_sward: true,
        natural_ground: true,
        taa_polish: true,
        taau: true,
        rcas: true,
        auto_exposure_v2: true,
        dof: true,
        motion_blur: true,
        bloom_karis: true,
        station: with_world,
        escalators: with_world,
        lift_car: with_world,
        park_aaa: with_world,
        garage_lights: with_world,
        npc_hero: with_world,
        portrait_dof: with_world,
        far_city: true,
        light_balance: true,
        air_lens: true,
        cinematic_shaders: true,
        night_light: true,
        window_glass: true,
        car_rt: true,
        rt_contact: true,
        ..ShaderFeatures::ALL
    }
}

#[test]
fn all_wave3_switches_validate_together_with_naga() {
    let f = full_wave3_features(true);
    eo_render::shade_fix::with_enabled(true, || {
        look::with_shader_features(f, || {
            let blend_rt = look::city_shader_source_blend_rt(&eo_render::rt_scene::blend_trace_wgsl(2));
            let cases: Vec<(&str, String)> = vec![
                ("city", look::city_shader_source()),
                ("city general", look::city_shader_source_class(CITY_GENERAL)),
                ("city street", look::city_shader_source_class(CITY_STREET)),
                ("city landmark", look::city_shader_source_class(CITY_LANDMARK)),
                ("city special", look::city_shader_source_class(CITY_SPECIAL)),
                ("city blend", look::city_shader_source_blend()),
                ("city blend rt", blend_rt),
                ("far", look::city_shader_source_far()),
                ("props", look::props_city_source(look::city_shader_source_variant_probes(ShaderLevels::Plane, ShadowLevels::Near, false))),
                ("props base", look::props_city_base_source()),
                ("agents", look::city_shader_source_variant_probes(ShaderLevels::Plane, ShadowLevels::Near, false)),
                ("rt-gi", eo_render::rt_gi::shader_source()),
                ("rt-reflect", eo_render::rt_reflect::shader_source()),
                ("rt-shadow", eo_render::rt_shadow::shader_source()),
                ("rt-contact", eo_render::rt_contact::shader_source()),
                ("rt-composite", eo_render::rt_composite::shader_source()),
                ("lawn-sward-cull", eo_render::lawn_blades::sward::cull_plain_wgsl()),
                ("lawn-sward-cull-hzb", eo_render::lawn_blades::sward::cull_hzb_wgsl()),
                ("lawn-sward-draw", eo_render::lawn_blades::sward::draw_wgsl()),
                ("sky-fx", format!("{}\n{}", look::look_common_source(), include_str!("../src/sky_fx.wgsl"))),
            ];
            for (label, src) in &cases {
                validate(&format!("{label} (all-wave3)"), src);
                for marker in [
                    "// sf:SHADE_FIX",
                    "// sf:LIGHT_BALANCE",
                    "// sf:AIR_LENS",
                    "// sf:NIGHT_LIGHT",
                    "// sf:WINDOW_GLASS",
                    "// sf:RT_CONTACT",
                    "// sf:TURF_SWARD",
                    "// sf:NATURAL_GROUND",
                    "// sf:FAR_CITY",
                    "// sf:PARK_AAA",
                    "// sf:UV0_MAPS",
                    "// sf:GARAGE_LIGHTS",
                    "// sf:NPC_HERO",
                    "// sf:PORTRAIT_DOF",
                ] {
                    assert!(
                        !src.lines().any(|line| line.trim_start().starts_with(marker)),
                        "{label}: leftover directive {marker}"
                    );
                }
            }
            // Verify car-rt splice point, stable-car-shadows (bit 5), and hero claim (bit 6) stay disjoint.
            let ad = look::sf_select(include_str!("../src/agents_draw.wgsl"));
            assert!(ad.contains("// AG_CAR_RT_TRACE"));
            assert!(ad.contains("lk_no_contact_shadow = ag_is_car && stable_sh;"));
            assert!(ad.contains("let stable_sh = (ag.misc.z & 32u) != 0u;"));
            let ac = look::sf_select(include_str!("../src/agents_cull.wgsl"));
            assert!(ac.contains("(ag.misc.z & 64u) != 0u"), "hero active must use bit 6 (not collide with stable_car_shadows bit 5)");
            // Verify --cinematic-shaders selects Phase 5/6 cinema-lens bloom weights.
            let w_on = eo_render::cine_post::bloom_level_weights();
            assert!((w_on[0] - 0.32).abs() < 1e-4, "expected cinema bloom weights when cinematic_shaders=true, got {w_on:?}");
        });
        // Verify --no-cinematic-shaders restores legacy bloom weights and validates.
        look::with_shader_features(ShaderFeatures { cinematic: true, cinematic_shaders: false, ..ShaderFeatures::ALL }, || {
            let w_off = eo_render::cine_post::bloom_level_weights();
            assert!((w_off[0] - 0.42).abs() < 1e-4, "expected legacy bloom weights when cinematic_shaders=false, got {w_off:?}");
            assert!(look::look_common_source().contains("const SF_CINEMATIC_SHADERS: bool = false;"));
            validate("city (no-cinematic-shaders)", &look::city_shader_source());
        });
    });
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

#[test]
fn all_wave3_switches_compile_and_draw_on_metal_gpu_without_ir_abort() {
    const W: u32 = 160;
    const H: u32 = 90;
    eo_render::rt_scene::set_wanted(true);
    eo_render::shade_fix::set_enabled(true);
    eo_render::light_balance::set_enabled(true);
    eo_render::agents::set_car_rt(true);
    eo_render::people_hero::set_hero_features(eo_render::people_hero::HeroPeopleFeatures::ALL);

    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let agent_lib = eo_data::DataPaths::discover()
        .ok()
        .and_then(|p| eo_agents::library::Library::load(&p.repo_root, Some(&eo_assets::default_cache_dir())).ok());

    let lighting = LightingOptions {
        cascade_blend: true,
        far_shadows: 1,
        ambient_volume: 1,
        light_shadows: 1,
        headlight_shadows: 2,
        lit_fog: 1,
        smooth_time: true,
        ground_bounce: true,
        rt_reflect: true,
        ..LightingOptions::OFF
    };
    let look_opts = LookOptions {
        ao: true,
        lighting,
        look: look::LookProfile::Cinematic,
        aaa_buildings: AAA_ALL,
        nature: NATURE_ALL,
        car_materials: 1,
        car_reflections: 1,
        car_finish: 1,
        car_signals: true,
        glass_rt: true,
        hybrid_rooms: true,
        unified_reflect: true,
        window_sunlight: true,
        rt_shadows: true,
        rt_contact: true,
        air_lens: true,
        cinematic_shaders: true,
        turf_sward: true,
        natural_ground: true,
        stable_car_shadows: true,
        sky: eo_render::sky::SkyOptions {
            cinematic: true,
            wet_surfaces: true,
            screen_reflect: true,
            night_photometry: true,
            lit_rooms: true,
            office_floors: true,
            room_depth: true,
            lamp_bounce: true,
            lamp_units: true,
            luminaires: true,
            urban_sky: true,
            taa_polish: true,
            rcas: true,
            auto_exposure_v2: true,
            dof: true,
            motion_blur: true,
            bloom_karis: true,
            ..Default::default()
        },
        ..LookOptions::default()
    };

    let f = ShaderFeatures {
        far_city: true,
        night_light: true,
        window_glass: true,
        station: true,
        escalators: true,
        lift_car: true,
        park_aaa: true,
        garage_lights: true,
        npc_hero: true,
        portrait_dof: true,
        ..ShaderFeatures::of(&look_opts, true, true, false)
    };
    assert!(
        f.light_balance && f.air_lens && f.cinematic_shaders && f.park_aaa && f.garage_lights && f.npc_hero && f.portrait_dof && f.night_light && f.window_glass && f.car_rt && f.rt_contact && f.turf_sward && f.natural_ground && f.far_city && f.rt_shadows && f.glass_rt && f.hybrid_rooms,
        "every Wave 3 + Wave 4B + Wave 5B + Wave 5C feature must be enabled simultaneously"
    );

    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let r = look::with_shader_features(f, || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        quad_box(Vec3::new(-60.0, -1.0, -60.0), Vec3::new(60.0, 0.0, 60.0), ObjectKind::Terrain, &mut v, &mut i, &mut o);
        quad_box(Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 10.0, 2.0), ObjectKind::Building, &mut v, &mut i, &mut o);
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, look_opts);
        r.look.set_time_of_day(15.0);
        if let Some(lib) = &agent_lib {
            r.attach_agents(&ctx, lib).unwrap_or_else(|e| panic!("attach_agents (all-wave3): {e:#}"));
            let a = r.agents.get().unwrap();
            assert_eq!(a.car_rt_ready(), ctx.ray_query, "car_rt pipelines must compile alongside all Wave 3 switches");
        }
        r
    });
    look::with_shader_features(f, || {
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
        let cam = Camera::new(Vec3::new(0.0, 4.0, 25.0), 0.0, -0.1, W as f32 / H as f32);
        for _ in 0..2 {
            r.update(&ctx.queue, &cam);
            let mut enc = d.create_command_encoder(&Default::default());
            r.encode(&mut enc, &ov, None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);
        }
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("Metal GPU validation error with ALL Wave 3 switches ON: {e}");
    }

    eo_render::shade_fix::set_enabled(false);
    eo_render::light_balance::set_enabled(false);
    eo_render::agents::set_car_rt(false);
    eo_render::people_hero::set_hero_features(eo_render::people_hero::HeroPeopleFeatures::NONE);
}
