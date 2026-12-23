//! (`--shadow-draw-bounds`, shadow_bounds.rs) The sun's and the far
//! shadow's lists drawn no further than the processor's copy says the culls can
//! fill them give the same depth bytes: every cascade and the virtual page atlas,
//! over frames with camera cuts, a streamed building, props and a sun change.
//!
//! A page's list holds 512 casters. Which survive an overflow is the order of the
//! cull's atomic adds, so an overflowed page's static half is not compared (the
//! receivers never sample it); it is once enough casters have streamed away. Two
//! runs without the bounds are compared first: what they disagree on, no run can
//! be held to.

use eo_props::Model;
use eo_render::camera::Camera;
use eo_render::look::{LookOptions, ShaderFeatures, with_shader_features};
use eo_render::props::GpuPropInstance;
use eo_render::props_lib::PropLibrary;
use eo_render::scene::{GpuObject, ObjectKind};
use eo_render::upload::Target;
use eo_render::{Renderer, Targets, wgpu};
use glam::Vec3;

use crate::page_compare::{Frame, compare, record};
use crate::shadow_passes::{Reader, SIDE, boxed, ctx};

const W: u32 = 640;
const H: u32 = 360;

/// Per frame the cascades and every page the table names, and the slots left out.
fn run(ctx: &eo_render::GpuContext, props: &PropLibrary, bounded: bool) -> (Vec<Frame>, u64) {
    // count every list, however short: the scene is small
    eo_render::lab::set_toggles(Some([("shadow_draw_bounds".to_string(), u32::from(bounded).to_string()), ("shadow_draw_bounds_min".to_string(), "0".to_string())].into()));
    let opts = LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: SIDE, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-900.0, -1.0, -900.0), Vec3::new(900.0, 0.0, 900.0), ObjectKind::Terrain);
        // 1600 buildings over 1.6 km: far more slots than any cascade or page holds casters
        for k in 0..1600 {
            let (x, z) = ((k % 40) as f32 * 40.0 - 800.0, (k / 40) as f32 * 40.0 - 800.0);
            boxed(&mut v, &mut i, &mut o, Vec3::new(x + 3.0, 0.0, z - 9.0), Vec3::new(x + 7.0, 3.0 + (k % 7) as f32, z - 5.0), ObjectKind::Building);
        }
        // one page with more than 512 casters: a heap of small boxes beside the eye
        for k in 0..700 {
            let at = Vec3::new(-3.0 + (k % 10) as f32 * 0.2, (k / 100) as f32 * 0.2, -6.0 + ((k / 10) % 10) as f32 * 0.2);
            boxed(&mut v, &mut i, &mut o, at, at + Vec3::splat(0.15), ObjectKind::Building);
        }
        let moved = o[5];
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: SIDE, ..r.look.options });
        r.attach_props(ctx, props).unwrap();
        let tree = |x: f32, z: f32| GpuPropInstance { pos: [x, 0.0, z], yaw: 0.3, scale: [3.0, 5.0, 3.0], model: Model::Tree as u32, variant: 0, lamp: 0, slope: 0.0, pad: 0 };
        let planted = [tree(2.5, -5.0), tree(-2.0, -9.0), tree(202.0, -8.0)];
        r.write(&ctx.queue, Target::PropInstances, 0, bytemuck::cast_slice(&planted));
        r.props.get().unwrap().set_high_water(planted.len() as u32);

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
        // A frame's overflow mask is read a frame later, and a camera cut throws it
        // away: the last frame before each cut, and of the run, is drawn twice and
        // judged once.
        let mut script: Vec<(u32, bool)> = (0..36).map(|k| (k, true)).collect();
        for (at, k) in [(36, 35), (18, 17), (10, 9)] {
            script.insert(at, (k, false));
        }
        for (k, judged) in script {
            // still, a cut, still, a cut back, then steps with the sun moved
            let x = match k { 0..10 => 0.0, 10..18 => 200.0, 18..26 => 0.0, _ => (k - 26) as f32 * 1.7 };
            r.look.set_time_of_day(if k < 30 { 10.0 } else { 15.5 });
            r.look.sky.set_clock(k as f64 / 10.0, 0.1);
            // a building streams in elsewhere, straight before a frame
            if k == 14 {
                let new = GpuObject { min: [204.0, 0.0, -12.0], max: [208.0, 6.0, -8.0], ..moved };
                r.write(&ctx.queue, Target::Object, 5 * std::mem::size_of::<GpuObject>() as u64, bytemuck::bytes_of(&new));
            }
            // the heap shrinks under a page's capacity
            if k == 22 {
                let gone = vec![GpuObject { index_count: 0, ..moved }; 300];
                let at = (1 + 1600 + 400) * std::mem::size_of::<GpuObject>();
                r.write(&ctx.queue, Target::Object, at as u64, bytemuck::cast_slice(&gone));
            }
            let cam = Camera::new(Vec3::new(x, 1.7, 0.0), 0.0, -0.3, W as f32 / H as f32);
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &out, None, &targets.depth, None);
            ctx.queue.submit(r.finish_frame(enc));
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            record(ctx, &r, &reader, &mut maps, judged);
        }
        (maps, r.shadow_slots_saved())
    })
}

#[test]
#[ignore = "requires a GPU"]
fn bounded_shadow_draws_give_the_same_depth_bytes() {
    eo_render::shadow_bounds::set_asked(true); // the copies are made with the renderer
    let ctx = ctx();
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let props = PropLibrary::cook(&paths.repo_root, &js, lens).unwrap();
    let (full, none) = run(&ctx, &props, false);
    let (control, _) = run(&ctx, &props, false);
    let (bounded, saved) = run(&ctx, &props, true);
    eo_render::lab::set_toggles(None);
    eo_render::shadow_bounds::set_asked(false);
    assert_eq!(none, 0);
    eprintln!("command slots left out over {} frames: {saved}", full.len());
    assert!(saved > 1000, "the bounds left out {saved} slots: the test did not reach them");
    let same = compare("control", &full, &control);
    let seen = compare("bounds", &full, &bounded);
    assert_eq!(same.overflowed, seen.overflowed);
    assert!(seen.overflowed > 0 && seen.recovered > 0, "{seen:?}: no page overflowed and then fitted");
    assert!(seen.pages > 100, "{seen:?}: too few pages compared");
}
