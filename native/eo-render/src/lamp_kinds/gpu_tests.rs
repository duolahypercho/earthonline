//! `--lamp-kinds` off against on: every attachment of the city and its glass under interior tubes.
use crate::authored::{F_BLEND, F_GLASS};
use crate::camera::Camera;
use crate::city_bins::gpu_tests::{SIZE, city, frame, hold, materials, number, settle, step};
use crate::look::ShaderFeatures;
use crate::scene::{BLEND_BIT, ObjectKind};
use crate::shop_lights::{INTERIOR_TUBE_Y_KIND, interior_practical};
use crate::{CityClasses, GpuContext, GpuMaterial, KitUpload, Renderer, RendererInit};
use glam::Vec3;
use std::time::{Duration, Instant};

fn set(on: bool) {
    let toggles = [("city_solid", 1), ("city_bins", 1), ("glass_by_material", 1), ("lamp_kinds", u32::from(on))];
    crate::lab::set_toggles(Some(toggles.map(|(k, v)| (k.to_string(), v.to_string())).into()));
}

fn lamp_glass(r: &Renderer) -> bool {
    r.glass_runs_status()["lamp_shader"].as_bool().unwrap_or(false)
}

/// Frames until the second shaders that are wanted are built.
fn settle_lamps(ctx: &GpuContext, r: &Renderer, cam: &Camera) {
    let start = Instant::now();
    while !(number(r, "lamp_shaders") > 0 && number(r, "lamp_building") == 0 && lamp_glass(r)) {
        frame(ctx, r, cam, 8);
        assert!(number(r, "lamp_failed") == 0, "{}", r.city_bins_status());
        assert!(start.elapsed() < Duration::from_secs(600), "no second shaders: {} {}", r.city_bins_status(), r.glass_runs_status());
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The colour and the G-buffer of the city and the glass with the tube loop are those of the
/// whole loop (to what rounding can do, as between any two shaders of one surface).
#[test]
#[ignore = "requires a ray-query GPU: builds the city's and the glass's shaders twice; run it alone"]
fn the_tube_loop_draws_the_whole_loops_picture_gpu() {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let mut c = city();
    let mut materials = materials();
    let pane = materials.len() as u32;
    materials.push(GpuMaterial { base: [0.5, 0.65, 0.7, 0.25], params: [0.08, 0.0, 0.0, 0.0], flags: F_BLEND | F_GLASS, ..GpuMaterial::vertex_colour() });
    let first = c.objects.len() as u32;
    for k in 0..6u32 {
        let x = k as f32 * 1.1 - 3.2;
        c.add(ObjectKind::Model, pane, &[([x, 0.2, -3.0 - k as f32 * 0.2], [x + 1.0, 2.6, -2.98 - k as f32 * 0.2], 0xffd0_e0e0)]).kind |= BLEND_BIT;
    }
    let features = ShaderFeatures {
        rt_gi: true, rt_reflect: true, rt_shadows: true, glass_rt: true, park_aaa: true, uv0_maps: true,
        source_lighting: true, supermarket: true, interior_volumes: true, interior_pbr: true, ..ShaderFeatures::NONE
    };
    crate::lab::keep_builders(true);
    crate::city_solid::set_on(true);
    crate::city_bins::set_on(true);
    crate::glass_runs::ASKED.set(Some(true));
    set(false);
    let mut wrong = vec![];
    crate::rt_scene::with_test_ray_queries(|| crate::look::with_shader_features(features, || CityClasses::with(true, || {
        let r = Renderer::from_init(&ctx, &RendererInit {
            vertices: &c.vertices, indices: &c.indices, objects: &c.objects, extra_vertices: 0, extra_indices: 0,
            materials: &materials, groups: &[], hlod_enter_m: 0.0, hlod_exit_m: 0.0, kit_layers: 1, kit_res: 1,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, multiplier: 1, debug_ids: false,
            blend_first_object: first,
        }).unwrap();
        assert!(r.city_bins.is_some() && r.glass_runs.is_some(), "no bins or no glass by material");
        r.set_occlusion(true);
        // a renderer made bare has the sky's lamps off (`SkyOptions::off`, as the app never
        // leaves them): without them no shop record is handed to the gather and no tube is lit
        r.look.set_sky_options(crate::sky::SkyOptions { lights: true, ..r.look.options.sky });
        r.look.set_time_of_day(13.0);
        r.look.sky.set_tunnel_prop_lamps(false);
        let tubes: Vec<_> = (0..12).map(|k| {
            let at = [(k % 4) as f32 * 2.0 - 3.0, 3.2, -2.0 - (k / 4) as f32 * 3.0];
            interior_practical(at, [0.0, -1.0, 0.0], [1.0, 0.95, 0.9], 400.0, 8.0, 0.6, INTERIOR_TUBE_Y_KIND, false)
        }).collect();
        r.look.sky.set_shop_lights(&ctx.queue, &tubes);
        r.upload_kit(&ctx.queue, &KitUpload { res: 1, layers: vec![[vec![vec![160, 140, 110, 255]], vec![vec![128, 128, 255, 255]], vec![vec![255, 170, 0, 255]]]] }).unwrap();
        let cam = Camera::new(Vec3::new(0.3, 1.6, 0.0), 0.0, 0.0, SIZE.0 as f32 / SIZE.1 as f32);
        settle(&ctx, &r, &cam);
        set(true);
        settle_lamps(&ctx, &r, &cam);
        hold(&r, true);
        frame(&ctx, &r, &cam, 16);
        let mut runs = [vec![], vec![]];
        for on in [false, true, true, false] {
            set(on);
            // (the list is known to hold tubes alone only after some frames)
            runs[usize::from(on)].push(frame(&ctx, &r, &cam, 16));
        }
        println!("{}\n{}", r.city_bins_status(), r.glass_runs_status());
        let [off, on] = &runs;
        for t in 0..off[0].len() {
            let repeats = [off, on].map(|runs| runs[0][t].0 != runs[1][t].0);
            let bytes = off[0][t].1;
            let (mut pixels, mut most) = (0, 0.0f32);
            for (a, b) in off[0][t].0.chunks(bytes).zip(on[0][t].0.chunks(bytes)).filter(|(a, b)| a != b) {
                pixels += 1;
                for (x, y) in a.chunks(2).zip(b.chunks(2)) {
                    let value = |c: &[u8]| crate::ambient_bake::f16_value(u16::from_le_bytes([c[0], c[1]]));
                    let (x, y) = (value(x), value(y));
                    most = most.max((x - y).abs() / step(x.abs().max(y.abs())));
                }
            }
            println!("attachment {t}: {pixels} pixels differ, by {most:.1} half-float steps; between equal runs {repeats:?}");
            if repeats != [false; 2] || most > 4.0 || pixels > (SIZE.0 * SIZE.1) as usize / 1000 {
                wrong.push(format!("attachment {t}: {pixels} pixels, {most} steps, {repeats:?}"));
            }
        }
        hold(&r, false);
    })));
    crate::glass_runs::ASKED.set(None);
    crate::city_bins::set_on(false);
    crate::city_solid::set_on(false);
    crate::lab::set_toggles(None);
    crate::lab::keep_builders(false);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
