//! (`--keep-sun-pages`, shadow_bounds/keep.rs) A camera walks, turns and stops
//! among buildings while one streams in: every cascade, and every virtual page the
//! table names, is the same with the pages kept as with them always redrawn. A
//! page is found by its level and cell: a kept one stays in its slot of the
//! atlas, a redrawn one takes the slot its vote's rank gives.

use eo_render::camera::Camera;
use eo_render::look::{LookOptions, ShaderFeatures, with_shader_features};
use eo_render::scene::{GpuObject, ObjectKind};
use eo_render::upload::Target;
use eo_render::{Renderer, Targets, wgpu};
use glam::Vec3;

use crate::page_compare::{Frame, compare, record};
use crate::shadow_passes::{Reader, SIDE, boxed, ctx};

const W: u32 = 640;
const H: u32 = 360;
const FRAMES: usize = 160;

fn run(ctx: &eo_render::GpuContext, keep: bool) -> (Vec<Frame>, u64) {
    eo_render::lab::set_toggles(Some([("keep_sun_pages".to_string(), u32::from(keep).to_string())].into()));
    let opts = LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: SIDE, ..Default::default() };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-200.0, -1.0, -200.0), Vec3::new(200.0, 0.0, 200.0), ObjectKind::Terrain);
        // posts and walls all round the path, so that every page has casters
        for k in 0..900 {
            let (x, z) = ((k % 30) as f32 * 3.0 - 45.0, (k / 30) as f32 * 3.0 - 55.0);
            boxed(&mut v, &mut i, &mut o, Vec3::new(x + 0.4, 0.0, z + 0.4), Vec3::new(x + 0.9, 1.0 + (k % 5) as f32, z + 0.9), ObjectKind::Building);
        }
        let moved = o[5];
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
        r.look.set_options(&ctx.device, LookOptions { virtual_shadow_maps: true, ao: false, shadow_map: SIDE, ..r.look.options });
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
        let (mut at, mut yaw) = (Vec3::new(0.3, 1.7, 0.2), 0.0f32);
        // one frame more than is judged: a frame's overflow mask is read a frame later
        for k in 0..FRAMES + 1 {
            // settle, walk, stop, turn, walk on; the sun moves near the end
            match k {
                20..70 => at.z -= 0.023,
                90..120 => yaw += 0.02,
                120..150 => at.x += 0.11,
                _ => {}
            }
            if k == 150 {
                r.look.set_time_of_day(11.0);
            }
            r.look.sky.set_clock(1.0, 0.1);
            if k == 60 {
                let new = GpuObject { min: [1.0, 0.0, -9.0], max: [2.0, 4.0, -8.0], ..moved };
                r.write(&ctx.queue, Target::Object, 5 * std::mem::size_of::<GpuObject>() as u64, bytemuck::bytes_of(&new));
            }
            let cam = Camera::new(at, yaw, -0.35, W as f32 / H as f32);
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &out, None, &targets.depth, None);
            ctx.queue.submit(r.finish_frame(enc));
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            record(ctx, &r, &reader, &mut maps, k < FRAMES);
        }
        let kept = r.keep_sun_pages_status()["kept_total"].as_u64().unwrap();
        (maps, kept)
    })
}

#[test]
#[ignore = "requires a GPU"]
fn kept_sun_pages_give_the_same_depth_bytes() {
    eo_render::shadow_bounds::keep::set_asked(true); // the copies are made with the renderer
    let ctx = ctx();
    let (redrawn, _) = run(&ctx, false);
    let (kept, pages_kept) = run(&ctx, true);
    eo_render::lab::set_toggles(None);
    eo_render::shadow_bounds::keep::set_asked(false);
    eprintln!("{pages_kept} static pages kept over {FRAMES} frames");
    assert!(pages_kept > 100, "{pages_kept} pages kept: the walk did not reach the path under test");
    let seen = compare("keep", &redrawn[..FRAMES], &kept[..FRAMES]);
    assert!(seen.pages > 500 && seen.drawn > 0, "{seen:?}: too little compared");
    assert_eq!(seen.overflowed, 0, "this scene fits its pages");
}
