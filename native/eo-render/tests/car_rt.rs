//! (`--car-rt`) The cars' traced reflections (agents_rt.wgsl, agents.rs `car_rt_source`,
//! `AgentsGpu::enable_car_rt`): with the switch the cars' traced pipelines are made on a
//! device with ray queries, in the set the play look compiles (the cinematic look, the cars'
//! finish, the bores, the traced glass and sun shadows), and a frame draws with no
//! validation error; without it none is made and nothing of it is compiled. Needs a GPU
//! (and the agent library for the pipelines; without it only the frame is checked). With
//! `--car-rt-maps` the cars' pipelines are the maps' variant (agents_rt_maps.wgsl) with the
//! maps' compute pass (agents_rt_probe.wgsl), made, dispatched and drawn the same way.

use eo_render::camera::Camera;
use eo_render::look::{self, LightingOptions, LookOptions, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, wgpu};
use glam::Vec3;

const W: u32 = 160;
const H: u32 = 90;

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
fn the_cars_traced_pipelines_are_made_only_with_the_switch_and_draw_cleanly() {
    eo_render::rt_scene::set_wanted(true);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
    let agent_lib = eo_data::DataPaths::discover()
        .ok()
        .and_then(|p| eo_agents::library::Library::load(&p.repo_root, Some(&eo_assets::default_cache_dir())).ok());
    let lighting = LightingOptions { cascade_blend: true, far_shadows: 1, ambient_volume: 1, light_shadows: 1, headlight_shadows: 2, lit_fog: 1, smooth_time: true, ground_bounce: true, rt_reflect: true, ..LightingOptions::OFF };
    let look_opts = LookOptions {
        ao: false,
        lighting,
        look: look::LookProfile::Cinematic,
        aaa_buildings: look::AAA_ALL,
        car_materials: 1,
        car_reflections: 1,
        car_finish: 1,
        glass_rt: true,
        unified_reflect: true,
        window_sunlight: true,
        rt_shadows: true,
        sky: eo_render::sky::SkyOptions { cinematic: true, wet_surfaces: true, screen_reflect: true, ..Default::default() },
        ..LookOptions::default()
    };
    // (`--car-rt-maps`) the maps' variant too, and the maps' switch alone makes nothing
    for (on, maps) in [(false, false), (true, false), (true, true), (false, true)] {
        eo_render::agents::set_car_rt(on);
        eo_render::agents::set_car_rt_maps(maps);
        let f = ShaderFeatures::of(&look_opts, true, true, false);
        assert_eq!(f.car_rt, on);
        assert!(f.car_finish && f.tunnels && f.glass_rt);
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let r = look::with_shader_features(f, || {
            let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
            quad_box(Vec3::new(-60.0, -1.0, -60.0), Vec3::new(60.0, 0.0, 60.0), ObjectKind::Terrain, &mut v, &mut i, &mut o);
            quad_box(Vec3::new(-2.0, 0.0, -2.0), Vec3::new(2.0, 10.0, 2.0), ObjectKind::Building, &mut v, &mut i, &mut o);
            let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
            r.look.set_options(&ctx.device, look_opts);
            r.look.set_time_of_day(15.0);
            if let Some(lib) = &agent_lib {
                r.attach_agents(&ctx, lib).unwrap_or_else(|e| panic!("attach_agents (car-rt {on}, maps {maps}): {e:#}"));
                let a = r.agents.get().unwrap();
                assert_eq!(a.car_rt_ready(), on && ctx.ray_query, "the cars' traced pipelines with the switch (and ray queries) alone");
                let traced = on && ctx.ray_query;
                let forward = traced && !(maps && a.car_receiver_ready());
                assert_eq!(a.car_rt_draws_ready(), [forward, traced], "paint and glass owners with maps={maps}");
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
            panic!("validation error (car-rt {on}, maps {maps}): {e}");
        }
    }
    eo_render::agents::set_car_rt(false);
    eo_render::agents::set_car_rt_maps(false);
}
