//! (`--posed-page-cull`, props_page_cull.rs) Trees swaying in a strong wind and
//! people at their clips, with and without each page's own lists: every cascade and every page the
//! table names holds the same depth.

use eo_agents::GpuAgent;
use eo_agents::library::Library;
use eo_props::Model;
use eo_render::camera::Camera;
use eo_render::look::{LookOptions, ShaderFeatures, with_shader_features};
use eo_render::props::GpuPropInstance;
use eo_render::props_lib::PropLibrary;
use eo_render::props_lib2::{LibExtras, vegetation_models as veg};
use eo_render::scene::ObjectKind;
use eo_render::sky::{SkyOptions, WeatherMode};
use eo_render::upload::Target;
use eo_render::{Renderer, Targets, wgpu};
use glam::Vec3;

use crate::page_compare::{Frame, compare, record};
use crate::shadow_passes::{Reader, SIDE, boxed, ctx};

const W: u32 = 640;
const H: u32 = 360;
const FRAMES: usize = 30;

fn run(ctx: &eo_render::GpuContext, props: &PropLibrary, people: &Library, weather: eo_sky::Kind, cull: bool) -> Vec<Frame> {
    eo_render::lab::set_toggles(Some([("posed_page_cull".to_string(), u32::from(cull).to_string())].into()));
    // wind from the preset: clear air's breeze, or a storm's with its rain
    let sky = SkyOptions { weather_fx: true, weather: WeatherMode::Preset(weather), ..Default::default() };
    let opts = LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: SIDE, sky, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-200.0, -1.0, -200.0), Vec3::new(200.0, 0.0, 200.0), ObjectKind::Terrain);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-7.0, 0.0, -12.0), Vec3::new(-4.0, 6.0, -8.0), ObjectKind::Building);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: SIDE, sky, ..r.look.options });
        r.attach_props(ctx, props).unwrap();
        r.attach_agents(ctx, people).unwrap();
        // people over the same ground, each at another clip, blend, size and heading
        let models = &people.meta.people_models;
        assert!(!models.is_empty(), "no skinned mesh in the test library");
        let crowd: Vec<GpuAgent> = (0..90u32)
            .map(|k| {
                let pos = [(k % 15) as f32 * 2.7 - 19.0, 0.0, (k / 15) as f32 * -4.3 + 4.0];
                let turn = k as f32 * 0.55;
                GpuAgent { pos, model: models[k as usize % models.len()], rot: [0.0, (turn * 0.5).sin(), 0.0, (turn * 0.5).cos()], color: 0xffff_ffff, speed: (k % 4) as f32 * 0.4, anim: k as f32 * 0.13, scale: 0.9 + (k % 3) as f32 * 0.1, clip: k % 4, clip_phase: k as f32 * 0.07, ..Default::default() }
            })
            .collect();
        r.agents.get().unwrap().upload(&ctx.queue, &crowd);
        // street trees and palms over 40 m, many of them far from any one page
        let mut planted: Vec<GpuPropInstance> = (0..120)
            .map(|k| {
                let model = if k % 9 == 0 { Model::Palm } else { Model::Tree };
                let (x, z) = ((k % 12) as f32 * 3.7 - 20.0, (k / 12) as f32 * -3.9 + 6.0);
                GpuPropInstance { pos: [x, 0.0, z], yaw: k as f32 * 0.7, scale: [2.0 + (k % 4) as f32, 3.0 + (k % 5) as f32, 2.0 + (k % 4) as f32], model: model as u32, variant: k, lamp: 0, slope: 0.0, pad: 0 }
            })
            .collect();
        // the vegetation path, 1.3 m apart so that boxes straddle page borders:
        // coastal trees (leaning, half with a shaped crown), shrubs, grass and
        // tufts (sheared by the ground, thinned past 12 m and 7 m), a fork
        let kinds = [veg::VEG_BASE, veg::VEG_BASE + 13, veg::V_SHRUB, veg::V_GRASS, veg::V_TUFT, veg::V_MEADOW, veg::V_FORK, eo_props::Model::UtilityBox as u32];
        planted.extend((0..700u32).map(|k| {
            let model = kinds[k as usize % kinds.len()];
            let (x, z) = ((k % 28) as f32 * 1.3 - 18.0, (k / 28) as f32 * -1.3 + 5.0);
            let big = model < veg::VEG_BASE + veg::V_TREES || model == veg::V_FORK;
            let size = if big { 0.35 + (k % 3) as f32 * 0.15 } else { 0.8 + (k % 3) as f32 * 0.3 };
            // two snorm16 of value / 4: a slope or a lean of up to 0.4
            let g = [((k * 37) % 21) as i32 - 10, ((k * 53) % 21) as i32 - 10].map(|v| (v * 327) as i16 as u16);
            let shaped = if big && k % 2 == 0 { 0x4000_0000 } else { 0 };
            GpuPropInstance { pos: [x, 0.0, z], yaw: k as f32 * 1.1, scale: [size; 3], model, variant: (k % 251) | shaped, lamp: 0, slope: (k % 17) as f32 / 17.0, pad: u32::from(g[0]) | u32::from(g[1]) << 16 }
        }));
        r.write(&ctx.queue, Target::PropInstances, 0, bytemuck::cast_slice(&planted));
        r.props.get().unwrap().set_high_water(planted.len() as u32);
        r.look.set_time_of_day(10.0);
        let reader = Reader::new(&ctx.device);
        let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
        let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out = out.create_view(&Default::default());
        let mut maps = Vec::new();
        for k in 0..=FRAMES {
            // the clock runs on, so the trees are at another pose each frame
            r.look.sky.set_clock(k as f64 * 0.37, 0.37);
            let cam = Camera::new(Vec3::new(k as f32 * 0.05, 1.7, 0.0), 0.0, -0.35, W as f32 / H as f32);
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &out, None, &targets.depth, None);
            ctx.queue.submit(r.finish_frame(enc));
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            record(ctx, &r, &reader, &mut maps, k < FRAMES);
        }
        let status = r.posed_page_cull_status();
        if cull {
            let sum = |key: &str| status["pages"].as_array().unwrap().iter().map(|p| p[key].as_u64().unwrap()).sum::<u64>();
            eprintln!("last read frame: {} instances kept, {} left out", sum("kept"), sum("left_out"));
            assert!(sum("kept") > 0 && sum("left_out") > 0, "{status}");
            let of_people = |key: &str| status["people_pages"].as_array().unwrap().iter().map(|p| p[key].as_u64().unwrap()).sum::<u64>();
            eprintln!("last read frame: {} people kept, {} left out", of_people("kept"), of_people("left_out"));
            assert!(of_people("kept") > 0 && of_people("left_out") > 0, "{status}");
        }
        maps
    })
}

// A play preset may request page lists even when its shadow layout has
// only the three cascades. Attach the actual people pipeline in both layouts.
#[test]
fn people_page_lists_require_virtual_shadow_views() {
    let ctx = ctx();
    let paths = eo_data::DataPaths::discover().unwrap();
    let people = Library::load(&paths.repo_root, Some(&eo_assets::default_cache_dir())).unwrap();
    let mut v = Vec::new();
    let mut i = Vec::new();
    let mut o = Vec::new();
    boxed(&mut v, &mut i, &mut o, Vec3::new(-20.0, -1.0, -20.0), Vec3::new(20.0, 0.0, 20.0), ObjectKind::Terrain);
    let previous = eo_render::props_page_cull::asked();
    for (virtual_shadow_maps, requested) in [(false, true), (true, true), (true, false), (false, false)] {
        let opts = LookOptions { virtual_shadow_maps, ao: false, shadow_map: SIDE, ..Default::default() };
        with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
            let mut r = Renderer::from_parts(&ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
            r.look.set_options(&ctx.device, opts);
            eo_render::props_page_cull::set_asked(requested);
            let result = r.attach_agents(&ctx, &people);
            eo_render::props_page_cull::set_asked(previous);
            result.unwrap();
            let status = r.posed_page_cull_status();
            let pages = &status["people_pages"];
            if virtual_shadow_maps && requested {
                assert_eq!(pages.as_array().unwrap().len(), 8);
            } else {
                assert!(pages.is_null(), "{status}");
            }
            assert_eq!(r.look.shadow_view_buffer().size(), if virtual_shadow_maps { 2816 } else { 768 });
        });
    }
}

#[test]
#[ignore = "requires a GPU"]
fn pages_with_their_own_tree_lists_hold_the_same_depth() {
    eo_render::props_page_cull::set_asked(true); // the lists are made with the props
    let ctx = ctx();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    // the whole library's plants (the vegetation models come with the ez-trees)
    eo_render::park_tree_mesh::set_wind_forms(true);
    let ez = eo_props::eztree::cook_all(Some(&eo_assets::default_cache_dir())).unwrap();
    let extras = LibExtras { ez: Some(&ez), ..Default::default() };
    let props = PropLibrary::cook_full(&paths.repo_root, &js, lens, &extras, eo_render::props_lib2::dome_standards(&ca).unwrap()).unwrap();
    let mut people = Library::load(&paths.repo_root, Some(&eo_assets::default_cache_dir())).expect("agent library");
    crate::agents::add_skinned_fixture(&mut people);
    for weather in [eo_sky::Kind::Clear, eo_sky::Kind::Storm] {
        let all = run(&ctx, &props, &people, weather, false);
        let culled = run(&ctx, &props, &people, weather, true);
        let seen = compare("posed page cull", &all[..FRAMES], &culled[..FRAMES]);
        assert!(seen.pages > 50 && seen.drawn > 0, "{seen:?}: too little compared");
    }
    eo_render::lab::set_toggles(None);
    eo_render::props_page_cull::set_asked(false);
    eo_render::park_tree_mesh::set_wind_forms(false);
}
