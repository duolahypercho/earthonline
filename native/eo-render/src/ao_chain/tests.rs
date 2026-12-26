//! (`--ao-chain`) The occlusion target, the view depth, the history, its depth
//! and the drawn frame are the same bytes with the chain as with the copies,
//! over first frames, a camera cut, an odd size, a resize and frames that turn
//! the toggle on and off. Needs a GPU with ray queries.

use std::collections::HashMap;

use crate::camera::Camera;
use crate::look::{LookOptions, ShaderFeatures, with_shader_features};
use crate::scene::{GpuObject, ObjectKind, Vertex};
use crate::{GpuContext, GpuOptions, Renderer, Targets, read_mapped};
use glam::Vec3;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// (width, height, eye, yaw): the first frame, a walk, a cut, an odd size, a resize.
const SCRIPT: [(u32, u32, [f32; 3], f32); 11] = [
    (160, 90, [0.0, 2.0, 14.0], 0.0),
    (160, 90, [0.1, 2.0, 13.8], 0.0),
    (160, 90, [0.2, 2.0, 13.6], 0.01),
    (160, 90, [0.3, 2.0, 13.4], 0.02),
    (160, 90, [12.0, 3.0, 2.0], 1.4), // a cut
    (160, 90, [12.0, 3.0, 2.1], 1.4),
    (163, 93, [12.0, 3.0, 2.2], 1.4), // odd
    (163, 93, [12.0, 3.0, 2.3], 1.41),
    (163, 93, [-9.0, 2.0, 9.0], -0.7), // a cut at the odd size
    (96, 54, [-9.0, 2.0, 9.1], -0.7),  // a resize
    (96, 54, [-9.0, 2.0, 9.2], -0.71),
];

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Off,
    On,
    /// On for every other frame.
    Turns,
}

#[derive(Clone, Copy)]
struct Set {
    light_field: bool,
    rt_contact: bool,
}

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
            let px = t.format().block_copy_size(None).unwrap();
            let row = (t.width() * px).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let buffer = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(row * t.height()), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            enc.copy_texture_to_buffer(t.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } }, t.size());
            (buffer, row, t.width() * px)
        })
        .collect();
    ctx.queue.submit([enc.finish()]);
    buffers.iter().map(|(b, row, used)| read_mapped(ctx, b).unwrap().chunks(*row as usize).flat_map(|r| r[..*used as usize].to_vec()).collect()).collect()
}

/// Each frame's occlusion target, view depth, history, history depth and output.
/// `direct`: without the traced passes, the occlusion pass is run once more with
/// the chain requested and nobody taking it, so the closing copy delivers it.
fn run(ctx: &GpuContext, set: Set, mode: Mode, direct: bool) -> Vec<Vec<Vec<u8>>> {
    let opts = LookOptions { ao: true, screen_gi: true, rt_contact: set.rt_contact, ..LookOptions::default() };
    let traced = !direct;
    let features = ShaderFeatures {
        screen_gi: true,
        rt_gi: traced,
        radiance_cache: traced,
        light_field: set.light_field,
        rt_contact: set.rt_contact,
        ..ShaderFeatures::of(&opts, false, false, false)
    };
    with_shader_features(features, || {
        let d = &ctx.device;
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-60.0, -1.0, -60.0), Vec3::new(60.0, 0.0, 60.0), ObjectKind::Terrain);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-6.0, 0.0, -3.0), Vec3::new(-2.0, 9.0, 3.0), ObjectKind::Building);
        boxed(&mut v, &mut i, &mut o, Vec3::new(2.0, 0.0, -5.0), Vec3::new(7.0, 6.0, -1.0), ObjectKind::Building);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-0.5, 0.0, 2.0), Vec3::new(0.5, 1.0, 3.0), ObjectKind::Building);
        let mut r = Renderer::from_parts(ctx, &v, &i, &o, FORMAT, 1).unwrap();
        r.look.set_options(d, opts);
        r.look.set_time_of_day(15.0);
        let mut frames = Vec::new();
        for (n, &(w, h, eye, yaw)) in SCRIPT.iter().enumerate() {
            let on = mode == Mode::On || (mode == Mode::Turns && n % 2 == 1);
            crate::lab::set_toggles(Some(HashMap::from([("ao_chain".to_string(), u32::from(on).to_string())])));
            let texture = |format, usage| {
                d.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[] })
            };
            let out = texture(FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC);
            let targets = Targets::new(d, w, h, FORMAT, 1);
            r.update(&ctx.queue, &Camera::new(Vec3::from(eye), yaw, -0.1, w as f32 / h as f32));
            let mut enc = d.create_command_encoder(&Default::default());
            r.encode(&mut enc, &out.create_view(&Default::default()), None, &targets.depth, None);
            if direct {
                let hdr = texture(crate::look::HDR_FORMAT, wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
                if on {
                    r.look.request_ao_chain(false);
                }
                r.look.encode_ao(&mut enc, &targets.depth, &hdr, None);
                r.look.finish_ao_chain(&mut enc);
            }
            ctx.queue.submit([enc.finish()]);
            let (textures, chain) = r.look.ao_chain_textures().expect("the gather's targets");
            if mode == Mode::On {
                assert!(chain, "frame {n}: the chain's own target was not made");
            }
            let mut all = textures.to_vec();
            all.push(out);
            frames.push(bytes(ctx, &all));
        }
        if set.light_field {
            assert!(r.light_field.as_ref().expect("a light field").frames() > 0, "the feed never ran");
        }
        if set.rt_contact && traced {
            assert!(r.rt_contact().expect("a contact pass").stats().traced_frames > 0, "the contact pass never ran");
        }
        crate::lab::set_toggles(None);
        frames
    })
}

fn same(label: &str, a: &[Vec<Vec<u8>>], b: &[Vec<Vec<u8>>]) {
    for (n, (x, y)) in a.iter().zip(b).enumerate() {
        for (name, (x, y)) in ["occlusion", "view depth", "history", "history depth", "frame"].iter().zip(x.iter().zip(y)) {
            let differ = x.iter().zip(y).filter(|(a, b)| a != b).count();
            assert!(x.len() == y.len() && differ == 0, "{label}: frame {n}, {name}: {differ} of {} bytes differ", x.len());
        }
    }
}

fn gpu() -> Option<GpuContext> {
    crate::rt_scene::set_wanted(true); // before the device: it asks for ray queries
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP ao chain GPU test: {e}");
            return None;
        }
        Err(e) => panic!("{e}"),
    };
    if !ctx.ray_query {
        eprintln!("SKIP ao chain GPU test: no ray queries");
        return None;
    }
    Some(ctx)
}

/// The chain, on and in turns, against the copies; `control`: and the copies twice.
fn check(label: &str, set: Set, control: bool) {
    let Some(ctx) = gpu() else { return };
    let start = std::time::Instant::now();
    let step = |mode| {
        let frames = run(&ctx, set, mode, false);
        eprintln!("{label}: run done at {:.0} s", start.elapsed().as_secs_f32());
        frames
    };
    let off = step(Mode::Off);
    if control {
        same(&format!("{label}, control"), &off, &step(Mode::Off));
    }
    assert!(off[3][0] != off[2][0], "{label}: the occlusion target does not change with the camera");
    same(&format!("{label}, on"), &off, &step(Mode::On));
    same(&format!("{label}, turns"), &off, &step(Mode::Turns));
}

#[test]
fn ao_chain_feed_and_contact_leave_the_copies_bytes_on_the_gpu() {
    let _toggles = crate::lab::test_toggles();
    check("feed and contact", Set { light_field: true, rt_contact: true }, true);
}

#[test]
fn ao_chain_feed_alone_leaves_the_copies_bytes_on_the_gpu() {
    let _toggles = crate::lab::test_toggles();
    check("feed alone", Set { light_field: true, rt_contact: false }, false);
}

#[test]
fn ao_chain_contact_alone_leaves_the_copies_bytes_on_the_gpu() {
    let _toggles = crate::lab::test_toggles();
    check("contact alone", Set { light_field: false, rt_contact: true }, false);
}

#[test]
fn ao_chain_nobody_takes_still_fills_the_target_on_the_gpu() {
    let _toggles = crate::lab::test_toggles();
    let Some(ctx) = gpu() else { return };
    let set = Set { light_field: false, rt_contact: false };
    let off = run(&ctx, set, Mode::Off, true);
    same("nobody takes it", &off, &run(&ctx, set, Mode::On, true));
}
