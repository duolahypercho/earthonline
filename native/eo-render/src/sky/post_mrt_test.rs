//! (`--post-mrt`) The post target and the histories written by one resolve are
//! the same bytes as the history copied into the post target after it, with the
//! temporal upscaler's second target and without, over first frames, a camera
//! cut, an odd size and a resize. Needs a GPU.

use std::collections::HashMap;

use super::SkyOptions;
use crate::camera::Camera;
use crate::look::{LookOptions, ShaderFeatures, with_shader_features};
use crate::scene::{GpuObject, ObjectKind, Vertex};
use crate::{GpuContext, GpuOptions, Renderer, Targets, read_mapped};
use glam::Vec3;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// (width, height, eye x, yaw).
const SCRIPT: [(u32, u32, f32, f32); 8] = [
    (160, 90, 0.0, 0.0),
    (160, 90, 0.2, 0.01),
    (160, 90, 0.4, 0.02),
    (160, 90, 14.0, 1.3), // a cut
    (163, 93, 14.1, 1.3), // odd
    (163, 93, 14.2, 1.31),
    (96, 54, -9.0, -0.7), // a resize and a cut
    (96, 54, -9.1, -0.71),
];

fn boxed(v: &mut Vec<Vertex>, i: &mut Vec<u32>, o: &mut Vec<GpuObject>, min: Vec3, max: Vec3, kind: ObjectKind) {
    let base = v.len() as i32;
    let first = i.len() as u32;
    for k in 0..8 {
        let p = Vec3::new(if k & 1 != 0 { max.x } else { min.x }, if k & 2 != 0 { max.y } else { min.y }, if k & 4 != 0 { max.z } else { min.z });
        v.push(Vertex { pos: p.to_array(), normal: 0, color: 0xff80_60a0 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        i.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    o.push(GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
}

fn bytes(ctx: &GpuContext, textures: &[wgpu::Texture]) -> Vec<Vec<u8>> {
    let d = &ctx.device;
    let mut enc = d.create_command_encoder(&Default::default());
    let buffers: Vec<_> = textures
        .iter()
        .map(|t| {
            let used = t.width() * t.format().block_copy_size(None).unwrap();
            let row = used.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let buffer = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(row * t.height()), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let one_level = wgpu::Extent3d { width: t.width(), height: t.height(), depth_or_array_layers: 1 };
            enc.copy_texture_to_buffer(t.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } }, one_level);
            (buffer, row, used)
        })
        .collect();
    ctx.queue.submit([enc.finish()]);
    buffers.iter().map(|(b, row, used)| read_mapped(ctx, b).unwrap().chunks(*row as usize).flat_map(|r| r[..*used as usize].to_vec()).collect()).collect()
}

/// Each frame's post target, both histories, the upscaler's confidence and the output.
fn run(ctx: &GpuContext, sky: SkyOptions, on: bool) -> Vec<Vec<Vec<u8>>> {
    crate::lab::set_toggles(Some(HashMap::from([("post_mrt".to_string(), u32::from(on).to_string())])));
    let opts = LookOptions { sky, ..LookOptions::default() };
    let features = ShaderFeatures::of(&opts, false, false, false);
    let frames = with_shader_features(features, || {
        let d = &ctx.device;
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-60.0, -1.0, -60.0), Vec3::new(60.0, 0.0, 60.0), ObjectKind::Terrain);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-6.0, 0.0, -3.0), Vec3::new(-2.0, 9.0, 3.0), ObjectKind::Building);
        boxed(&mut v, &mut i, &mut o, Vec3::new(2.0, 0.0, -5.0), Vec3::new(7.0, 6.0, -1.0), ObjectKind::Building);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, FORMAT, 1).unwrap();
        r.look.set_options(d, opts);
        r.look.set_time_of_day(15.0);
        let mut frames = Vec::new();
        for &(w, h, x, yaw) in &SCRIPT {
            let out = d.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: FORMAT, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[] });
            let targets = Targets::new(d, w, h, FORMAT, 1);
            r.update(&ctx.queue, &Camera::new(Vec3::new(x, 2.0, 12.0), yaw, -0.05, w as f32 / h as f32));
            let mut enc = d.create_command_encoder(&Default::default());
            r.encode(&mut enc, &out.create_view(&Default::default()), None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);
            let mut textures = {
                let g = r.look.sky.targets.lock().unwrap();
                let t = g.as_ref().expect("the sky's targets");
                let post = t.post_hdr.as_ref().expect("a post target");
                let mut all = vec![post.texture().clone(), t.hist[0].texture().clone(), t.hist[1].texture().clone()];
                if let Some(conf) = &t.tsr_conf {
                    all.extend(conf.iter().map(|v| v.texture().clone()));
                }
                all
            };
            textures.push(out);
            frames.push(bytes(ctx, &textures));
        }
        frames
    });
    crate::lab::set_toggles(None);
    frames
}

#[test]
fn post_mrt_writes_the_copys_bytes_on_the_gpu() {
    let _toggles = crate::lab::test_toggles();
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP post mrt GPU test: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let blur = SkyOptions { taa: true, motion_blur: true, bloom: true, clouds: true, fog: true, ..SkyOptions::default() };
    for (label, sky) in [("temporal", blur), ("upscaler", SkyOptions { tsr: true, ..blur })] {
        let (copy, one) = (run(&ctx, sky, false), run(&ctx, sky, true));
        for (n, (a, b)) in copy.iter().zip(&one).enumerate() {
            assert_eq!(a.len(), b.len(), "{label}: frame {n}");
            for (k, (a, b)) in a.iter().zip(b).enumerate() {
                let differ = a.iter().zip(b).filter(|(a, b)| a != b).count();
                assert!(a.len() == b.len() && differ == 0, "{label}: frame {n}, texture {k}: {differ} of {} bytes differ", a.len());
            }
        }
        assert!(copy[0][0] != copy[3][0], "{label}: the post target does not change with the camera");
    }
}
