//! (the live A/B) A second agent set swapped in draws its own model; swapped back, the frame is
//! the first set's again (within the renderer's own frame-to-frame noise).

use crate::camera::Camera;
use crate::scene::{GpuObject, ObjectKind, Vertex};
use crate::{GpuContext, GpuOptions, Renderer, Targets};

const W: u32 = 128;
const H: u32 = 72;

/// One painted vehicle: a quad `height` metres tall.
pub(crate) fn library(height: f32) -> eo_agents::library::Library {
    let mut lib = eo_agents::library::Library::default();
    let mut atlas = eo_agents::people::Atlas { res: 4, ..Default::default() };
    for k in 0..3 {
        atlas.maps[k] = [128u8, 128, 255, 255].repeat(16);
    }
    lib.atlases.push(atlas);
    lib.meta.atlas_res = 4;
    lib.meta.clip_frames = [1, 1, 1, 1];
    lib.meta.clip_base = [0, 1, 2, 3];
    lib.meta.model_names = vec!["car".into()];
    lib.materials.push(eo_agents::AgentMaterial { base: [0.2, 0.3, 0.7, 1.0], params: [0.6, 0.0, 1.0, 0.0], flags: eo_agents::M_PAINT, ..Default::default() });
    for _ in 0..8 {
        lib.bones.extend([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]);
    }
    for p in [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, height, 0.0], [-1.0, height, 0.0]] {
        lib.vertices.push(eo_agents::AgentVertex { pos: p, normal: [0, 0, 127, 0], uv: [0, 0], joints: [0; 4], weights: [255, 0, 0, 0], tag: 0 });
    }
    lib.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
    lib.meshes.push(eo_agents::GpuMesh { first_index: 0, index_count: 6, glass_first: 6, glass_count: 0, base_vertex: 0, pad: [0; 3] });
    lib.models.push(eo_agents::GpuModel { meshes: [0; 4], center: [0.0, height / 2.0, 0.0], radius: height.max(1.0) * 1.2, class: eo_agents::CLASS_VEHICLE, joints: 1, ..Default::default() });
    lib
}

#[test]
fn a_swapped_agent_set_draws_its_model_and_the_first_comes_back_pixel_for_pixel() {
    let opts = GpuOptions::default();
    let Ok(ctx) = GpuContext::new(GpuContext::create_instance(&opts), None, opts) else {
        eprintln!("SKIP: no GPU");
        return;
    };
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    for k in 0..8 {
        let p = [if k & 1 != 0 { 20.0 } else { -20.0 }, if k & 2 != 0 { 0.0 } else { -1.0 }, if k & 4 != 0 { 20.0 } else { -20.0 }];
        v.push(Vertex { pos: p, normal: 0, color: 0xff80_8080 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        i.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    o.push(GpuObject::new(ObjectKind::Terrain, [-20.0, -1.0, -20.0], [20.0, 0.0, 20.0], 0, 36, 0));
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let t = std::time::Instant::now();
    let mut r = crate::pipeline_threads::defer(|| Renderer::from_parts(&ctx, &v, &i, &o, format, 1)).unwrap();
    // (no history carried from frame to frame: a frame is the same however many came before)
    let mut opts = r.look.options;
    opts.sky.taa = false;
    r.look.set_options(&ctx.device, opts);
    r.look.set_time_of_day(14.0);
    let (low, tall) = (library(0.8), library(2.6));
    crate::pipeline_threads::defer(|| r.attach_agents(&ctx, &low)).unwrap();
    let t_first = t.elapsed().as_secs_f64();
    let mut other = crate::pipeline_threads::defer(|| r.agents_set(&ctx, &tall, 0)).unwrap();
    eprintln!("renderer and first set {t_first:.1} s, second set {:.2} s", t.elapsed().as_secs_f64() - t_first);

    let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let ov = out.create_view(&Default::default());
    let targets = Targets::new(&ctx.device, W, H, format, 1);
    let read = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (W * H * 4) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let cam = Camera::new(glam::Vec3::new(0.0, 1.2, 0.0), 0.0, 0.0, W as f32 / H as f32);
    let car = eo_agents::GpuAgent { pos: [0.0, 0.0, -5.0], model: 0, rot: [0.0, 0.0, 0.0, 1.0], color: 0xff2244aa, scale: 1.0, ..Default::default() };
    // what a frame of the game does: the instances into the set drawn, then the frame (a few, so
    // that anything carried from frame to frame has settled).
    let mut frame = |r: &mut Renderer| -> Vec<u8> {
        // (as the bench's captures: the same clock, jitter phase and exposure each time)
        r.look.sky.set_clock(0.0, 0.0);
        r.look.sky.align_frame_phase(1 << 14);
        r.look.sky.snap_adaptation();
        for _ in 0..4 {
            r.agents.get().unwrap().upload(&ctx.queue, &[car]);
            r.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            r.encode(&mut enc, &ov, None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);
        }
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            out.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &read, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) } },
            wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        );
        ctx.queue.submit([enc.finish()]);
        crate::read_mapped(&ctx, &read).unwrap()
    };
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    // (what the first frames build up, settled)
    frame(&mut r);
    let first = frame(&mut r);
    let again = frame(&mut r);
    assert!(r.swap_agents(&mut other));
    let swapped = frame(&mut r);
    assert!(r.swap_agents(&mut other));
    let back = frame(&mut r);
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("GPU validation error: {e}");
    }
    // the renderer's frames differ a little each time (a few levels in some pixels, `noise`):
    // a pixel counts as changed past twice that.
    let most = |a: &[u8], b: &[u8]| a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0);
    let noise = most(&first, &again);
    let past = noise.max(2) * 2;
    let changed = |a: &[u8], b: &[u8]| a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x.iter().zip(*y).any(|(p, q)| p.abs_diff(*q) > past)).count();
    eprintln!("frame noise {noise} levels; pixels changed past {past}: the other set {}, swapped back {} (largest difference {})", changed(&first, &swapped), changed(&first, &back), most(&first, &back));
    assert!(noise <= 16, "the same set drew frames {noise} levels apart");
    assert!(changed(&first, &swapped) > 100, "the tall car's set drew the first set's frame");
    assert_eq!(changed(&first, &back), 0, "swapped back, the frame is not the first set's");
    assert!(most(&first, &back) <= past, "swapped back, the frame is not the first set's");
}
