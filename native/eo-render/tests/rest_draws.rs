//! (`--lawn-depth-first`, `--rest-far-last`) The draws after the opaque city give
//! the same HDR and depth bytes with each switch on as off: a
//! lawn of 3D blades under the eye, far trees behind it and behind a wall, from
//! standing height and from above. The two forms take turns by the lab's toggles
//! in one renderer. Nothing is traced: traced pictures of one build differ among
//! themselves. Needs a GPU.
use eo_render::authored::GpuMaterial;
use eo_render::camera::Camera;
use eo_render::hlod_trees::{FarTree, into_blocks};
use eo_render::look::{self, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, RendererInit, read_mapped, wgpu};
use glam::Vec3;

const W: u32 = 640;
const H: u32 = 360;

fn boxed(v: &mut Vec<Vertex>, i: &mut Vec<u32>, o: &mut Vec<GpuObject>, min: Vec3, max: Vec3) {
    let base = v.len() as i32;
    let first = i.len() as u32;
    for k in 0..8 {
        let p = Vec3::new(if k & 1 != 0 { max.x } else { min.x }, if k & 2 != 0 { max.y } else { min.y }, if k & 4 != 0 { max.z } else { min.z });
        v.push(Vertex { pos: p.to_array(), normal: 0, color: 0xff80_8080 });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        i.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    o.push(GpuObject::new(ObjectKind::Street, min.to_array(), max.to_array(), first, 36, base));
}

/// One 256 m terrain chunk of green ground: the lawn's builder reads its 33 by 33 vertices.
fn lawn(v: &mut Vec<Vertex>, i: &mut Vec<u32>, o: &mut Vec<GpuObject>) {
    const SIDE: u32 = 33;
    let base = v.len() as i32;
    let first = i.len() as u32;
    for z in 0..SIDE {
        for x in 0..SIDE {
            // RGBA from the low byte: (84, 120, 62), a lawn's green.
            v.push(Vertex { pos: [x as f32 * 8.0, 0.0, z as f32 * 8.0], normal: 0, color: 0xff3e_7854 });
        }
    }
    for z in 0..SIDE - 1 {
        for x in 0..SIDE - 1 {
            let a = z * SIDE + x;
            i.extend_from_slice(&[a, a + SIDE, a + 1, a + 1, a + SIDE, a + SIDE + 1]);
        }
    }
    o.push(GpuObject::new(ObjectKind::Terrain, [0.0, 0.0, 0.0], [256.0, 0.0, 256.0], first, i.len() as u32 - first, base));
}

fn texels(ctx: &GpuContext, texture: &wgpu::Texture, aspect: wgpu::TextureAspect, bytes: u32) -> Vec<u8> {
    let row = (W * bytes).div_ceil(256) * 256;
    let b = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(row * H), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: Default::default(), aspect },
        wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) } },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &b).unwrap();
    (0..H as usize).flat_map(|y| raw[y * row as usize..y * row as usize + (W * bytes) as usize].to_vec()).collect()
}

/// The depth and HDR of a frame from a camera cut at the same phase.
fn frame(ctx: &GpuContext, r: &Renderer, cam: &Camera) -> (Vec<u8>, Vec<u8>) {
    let texture = |format, usage| {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let out = texture(wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let depth = texture(eo_render::DEPTH_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC);
    let (ov, dv) = (out.create_view(&Default::default()), depth.create_view(&Default::default()));
    r.look.sky.set_clock(0.0, 0.0);
    r.look.sky.snap_adaptation();
    r.update(&ctx.queue, &Camera { eye: cam.eye + Vec3::Y * 100.0, ..*cam });
    r.look.align_frame_phase(1 << 14);
    r.lab_restart_frames();
    for _ in 0..8 {
        r.update(&ctx.queue, cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &ov, None, &dv, None);
        ctx.queue.submit([enc.finish()]);
    }
    let hdr = r.look.hdr_target(W, H);
    (texels(ctx, &depth, wgpu::TextureAspect::DepthOnly, 4), texels(ctx, hdr.texture(), wgpu::TextureAspect::All, 8))
}

fn set(toggles: &[(&str, u32)]) {
    eo_render::lab::set_toggles(Some(toggles.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()));
}

/// The pixels two frames differ in (colour, depth).
fn differing(a: &(Vec<u8>, Vec<u8>), b: &(Vec<u8>, Vec<u8>)) -> (usize, usize) {
    let count = |a: &[u8], b: &[u8], n| a.chunks(n).zip(b.chunks(n)).filter(|(p, q)| p != q).count();
    (count(&a.1, &b.1, 8), count(&a.0, &b.0, 4))
}

#[test]
fn rest_draw_switches_leave_the_bytes_alone() {
    let options = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options).expect("a GPU adapter is required");
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    lawn(&mut v, &mut i, &mut o);
    // a wall in front of part of the far trees
    boxed(&mut v, &mut i, &mut o, Vec3::new(96.0, 0.0, 30.0), Vec3::new(124.0, 7.0, 32.0));
    let materials = [GpuMaterial::vertex_colour()];
    eo_render::lab::keep_builders(true);
    let features = ShaderFeatures { rt_gi: false, rt_reflect: false, rt_shadows: false, ..ShaderFeatures::ALL };
    look::with_shader_features(features, || {
        let r = Renderer::from_init(&ctx, &RendererInit {
            vertices: &v,
            indices: &i,
            objects: &o,
            extra_vertices: 0,
            extra_indices: 0,
            materials: &materials,
            groups: &[],
            hlod_enter_m: 0.0,
            hlod_exit_m: 0.0,
            kit_layers: 1,
            kit_res: 1,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            sample_count: 1,
            multiplier: 1,
            debug_ids: false,
            blend_first_object: o.len() as u32,
        })
        .unwrap();
        r.look.set_time_of_day(13.0);
        assert!(r.attach_far_trees(&ctx) > 0, "the far trees are on");
        // rows of crowns across the view, 300 m out and on to 700 m
        let trees: Vec<FarTree> = (0..600)
            .map(|k| {
                let (row, col) = (k / 60, k % 60);
                let pos = [-60.0 + col as f32 * 6.0 + (row % 3) as f32 * 2.0, 0.0, -100.0 - row as f32 * 45.0];
                // the round park crown
                FarTree { pos, height: 14.0, crown: 4.0, tint: 0xff33_5a2e, seed: k * 977, species: 0 }
            })
            .collect();
        let far = r.hlod_trees.get().unwrap();
        far.supply(into_blocks(trees));
        while !far.idle() {
            far.pump(&ctx.queue);
        }
        let ratio = W as f32 / H as f32;
        for (name, eye, pitch) in [("standing", Vec3::new(128.0, 1.7, 128.0), -0.16), ("above", Vec3::new(128.0, 40.0, 150.0), -0.32)] {
            let cam = Camera { far: 4200.0, ..Camera::new(eye, 0.0, pitch, ratio) };
            set(&[]);
            for _ in 0..3 {
                frame(&ctx, &r, &cam);
            }
            let mut old: Vec<_> = (0..4).map(|_| frame(&ctx, &r, &cam)).collect();
            // both groups are on screen
            for (what, bit) in [("the far trees", 2u32), ("the ground cover", 16)] {
                set(&[("rest_skip", bit)]);
                let without = frame(&ctx, &r, &cam);
                let (colour, depth) = differing(&old[0], &without);
                assert!(colour > 500 && depth > 100, "{name}: {what} covers {colour} colour and {depth} depth pixels");
            }
            for (switch, toggles) in [
                ("lawn_depth_first", &[("lawn_depth_first", 1)][..]),
                ("rest_far_last", &[("rest_far_last", 1)][..]),
                ("both", &[("lawn_depth_first", 1), ("rest_far_last", 1)][..]),
            ] {
                let before = (eo_render::lawn_blades::depth_first::draws(), eo_render::rest_order::draws());
                set(toggles);
                let mut new: Vec<_> = (0..2).map(|_| frame(&ctx, &r, &cam)).collect();
                assert_eq!(eo_render::lawn_blades::depth_first::draws() > before.0, switch != "rest_far_last", "{name}: {switch}");
                assert_eq!(eo_render::rest_order::draws() > before.1, switch != "lawn_depth_first", "{name}: {switch}");
                set(&[]);
                // some passes take turns over a few pictures: look for the rarer ones longer
                for _ in 0..4 {
                    new.retain(|f| !old.contains(f));
                    if new.is_empty() {
                        break;
                    }
                    old.extend((0..4).map(|_| frame(&ctx, &r, &cam)));
                }
                new.retain(|f| !old.contains(f));
                let closest: Vec<_> = new.iter().map(|f| old.iter().map(|g| differing(f, g)).min().unwrap()).collect();
                assert!(new.is_empty(), "{name}: {switch}: pictures never drawn without it, (colour, depth) pixels off: {closest:?}");
            }
        }
    });
    eo_render::lab::set_toggles(None);
    eo_render::lab::keep_builders(false);
}
