//! (`--posed-page-cull`, props_page_cull.rs) Trees swaying in a strong wind,
//! with and without each page's own lists: every cascade and every page the
//! table names holds the same depth.

use eo_props::Model;
use eo_render::camera::Camera;
use eo_render::look::{LookOptions, ShaderFeatures, with_shader_features};
use eo_render::props::GpuPropInstance;
use eo_render::props_lib::PropLibrary;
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

fn run(ctx: &eo_render::GpuContext, props: &PropLibrary, cull: bool) -> Vec<Frame> {
    eo_render::lab::set_toggles(Some([("posed_page_cull".to_string(), u32::from(cull).to_string())].into()));
    // the strongest wind the settings give: a storm's, with its rain
    let sky = SkyOptions { weather_fx: true, weather: WeatherMode::Preset(eo_sky::Kind::Storm), ..Default::default() };
    let opts = LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: SIDE, sky, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-200.0, -1.0, -200.0), Vec3::new(200.0, 0.0, 200.0), ObjectKind::Terrain);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-7.0, 0.0, -12.0), Vec3::new(-4.0, 6.0, -8.0), ObjectKind::Building);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: SIDE, sky, ..r.look.options });
        r.attach_props(ctx, props).unwrap();
        // street trees and palms over 40 m, many of them far from any one page
        let planted: Vec<GpuPropInstance> = (0..120)
            .map(|k| {
                let model = if k % 9 == 0 { Model::Palm } else { Model::Tree };
                let (x, z) = ((k % 12) as f32 * 3.7 - 20.0, (k / 12) as f32 * -3.9 + 6.0);
                GpuPropInstance { pos: [x, 0.0, z], yaw: k as f32 * 0.7, scale: [2.0 + (k % 4) as f32, 3.0 + (k % 5) as f32, 2.0 + (k % 4) as f32], model: model as u32, variant: k, lamp: 0, slope: 0.0, pad: 0 }
            })
            .collect();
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
        maps
    })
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
    let props = PropLibrary::cook(&paths.repo_root, &js, lens).unwrap();
    let all = run(&ctx, &props, false);
    let culled = run(&ctx, &props, true);
    eo_render::lab::set_toggles(None);
    eo_render::props_page_cull::set_asked(false);
    let seen = compare("posed page cull", &all[..FRAMES], &culled[..FRAMES]);
    assert!(seen.pages > 50 && seen.drawn > 0, "{seen:?}: too little compared");
}
