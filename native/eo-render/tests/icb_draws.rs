//! (`--icb-draws`) The traced city draws the same HDR and depth bytes with its
//! multi-draws through indirect command buffers as with the loop: the depth
//! drawn first and the colour draw, the city's own shaders and textures, many
//! walls behind walls, a cut-out with holes and without. The two forms take
//! turns in one renderer. Needs a GPU with ray queries.
#![cfg(target_vendor = "apple")]
use eo_render::authored::{F_ALPHA_MASK, F_UV0_MAPS, GpuMaterial, pack_uv0_f16};
use eo_render::camera::Camera;
use eo_render::look::{self, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{CityClasses, GpuContext, GpuOptions, KitUpload, Renderer, RendererInit, read_mapped, wgpu};
use glam::Vec3;

const W: u32 = 640;
const H: u32 = 360;

fn boxed(v: &mut Vec<Vertex>, i: &mut Vec<u32>, o: &mut Vec<GpuObject>, kind: ObjectKind, min: Vec3, max: Vec3, color: u32) {
    let base = v.len() as i32;
    let first = i.len() as u32;
    for k in 0..8 {
        let p = Vec3::new(if k & 1 != 0 { max.x } else { min.x }, if k & 2 != 0 { max.y } else { min.y }, if k & 4 != 0 { max.z } else { min.z });
        v.push(Vertex { pos: p.to_array(), normal: 0, color });
    }
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        i.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    o.push(GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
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

/// The pixels of two HDR images that differ.
fn apart(a: &[u8], b: &[u8]) -> usize {
    a.chunks(8).zip(b.chunks(8)).filter(|(x, y)| x != y).count()
}

fn set(on: bool) {
    wgpu_hal::metal::set_indirect_command_draws_active(on);
}

/// Where `new` differs from the nearest loop picture, and by how much in half floats.
fn differs(old: &[(Vec<u8>, Vec<u8>)], new: &[u8]) -> String {
    let nearest = old.iter().min_by_key(|o| apart(new, &o.1)).unwrap();
    let (mut min, mut max) = ([W, H], [0, 0]);
    let (mut count, mut steps, mut first) = (0, 0u32, None);
    for (at, (a, b)) in nearest.1.chunks(8).zip(new.chunks(8)).enumerate() {
        if a == b {
            continue;
        }
        let p = [at as u32 % W, at as u32 / W];
        (min, max) = ([min[0].min(p[0]), min[1].min(p[1])], [max[0].max(p[0]), max[1].max(p[1])]);
        count += 1;
        let half = |x: &[u8], c: usize| u16::from_le_bytes([x[2 * c], x[2 * c + 1]]);
        steps = steps.max((0..4).map(|c| u32::from(half(a, c).abs_diff(half(b, c)))).max().unwrap());
        first.get_or_insert((p, [0, 1, 2, 3].map(|c| half(a, c)), [0, 1, 2, 3].map(|c| half(b, c))));
    }
    format!("{count} pixels in {min:?}..{max:?}, at most {steps} half-float steps; first (at, loop, new) {first:x?}")
}

/// (diagnostic) Each pipeline that took the path, alone: through command buffers, and its
/// second build drawn by the loop.
fn tell(ctx: &GpuContext, r: &Renderer, cam: &Camera, old: &[(Vec<u8>, Vec<u8>)], new: &(Vec<u8>, Vec<u8>)) {
    println!("  all pipelines: {}", differs(old, &new.1));
    let corner = |x: f32, y: f32| {
        let p = cam.view_proj().project_point3(Vec3::new(x, y, -4.5));
        [((p.x * 0.5 + 0.5) * W as f32) as i32, ((0.5 - p.y * 0.5) * H as f32) as i32]
    };
    println!("  the cut-out's face stands at {:?}..{:?}", corner(-1.6, 2.4), corner(-0.4, 0.6));
    set(true);
    wgpu_hal::metal::probe_indirect_command_draws(None, false);
    wgpu_hal::metal::indirect_command_pipelines();
    frame(ctx, r, cam);
    for label in wgpu_hal::metal::indirect_command_pipelines() {
        for by_loop in [false, true] {
            wgpu_hal::metal::probe_indirect_command_draws(Some(&label), by_loop);
            let pictures: Vec<_> = (0..2).map(|_| frame(ctx, r, cam)).collect();
            let how = if by_loop { "second build, by the loop" } else { "through command buffers" };
            match pictures.iter().find(|f| !old.contains(f)) {
                Some(f) => println!("  {label:?} alone, {how}: NEW, {}", differs(old, &f.1)),
                None => println!("  {label:?} alone, {how}: as the loop"),
            }
        }
    }
    wgpu_hal::metal::probe_indirect_command_draws(None, false);
    set(false);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn city_through_indirect_command_buffers_draws_the_same_bytes() {
    city(false);
}

/// (`--icb-ray-draws`) The same with the pipelines that trace rays in the command
/// buffers too. Run it alone: the switches are process-wide.
#[test]
#[ignore = "requires a GPU adapter; traces rays through indirect command buffers"]
fn city_through_indirect_command_buffers_that_trace_draws_the_same_bytes() {
    city(true);
}

fn city(rays: bool) {
    // before the device's first pipeline and sampler
    wgpu_hal::metal::set_indirect_command_draws(true);
    wgpu_hal::metal::set_indirect_command_colour_draws(true);
    wgpu_hal::metal::set_indirect_command_ray_draws(rays);
    let wanted = eo_render::rt_scene::wanted();
    eo_render::rt_scene::set_wanted(true); // (the device takes ray queries only when they are wanted)
    let options = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options).expect("a GPU adapter is required");
    assert!(ctx.ray_query, "this test needs ray queries: the depth draw belongs to the traced city");
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    let mut add = |kind, min: [f32; 3], max: [f32; 3], colour: u32| boxed(&mut v, &mut i, &mut o, kind, min.into(), max.into(), colour);
    // the farthest first, so that by the loop each wall is drawn over the last
    for k in (0..12).rev() {
        let z = -6.0 - k as f32 * 3.0;
        let x = (k % 3) as f32 * 1.7 - 2.5;
        add(ObjectKind::Building, [x - 3.0, 0.0, z - 0.3], [x + 3.0, 2.0 + k as f32 * 0.8, z], 0xff40_60a0 + k * 0x0010_0803);
    }
    // rows of low blocks behind them: every list is long enough for the path
    for k in 0..400u32 {
        let (x, z) = ((k % 20) as f32 * 1.1 - 11.0, -8.0 - (k / 20) as f32 * 1.3);
        add(ObjectKind::Building, [x, 0.0, z - 0.6], [x + 0.7, 0.4 + (k % 7) as f32 * 0.3, z], 0xff30_5080 + k * 0x0003_0101);
    }
    // a face on another's plane, and one a tenth of a millimetre before it
    add(ObjectKind::Building, [-1.0, 0.5, -6.2], [0.0, 1.5, -6.0], 0xff20_c0c0);
    add(ObjectKind::Building, [0.5, 0.5, -6.2], [1.5, 1.5, -5.9999], 0xffc0_20c0);
    add(ObjectKind::Terrain, [-300.0, -1.0, -300.0], [300.0, 0.0, 300.0], 0xff80_8080);
    add(ObjectKind::Terrain, [-3.0, -1.0, -5.0], [3.0, 0.02, -4.0], 0xff30_9030);
    add(ObjectKind::Street, [-6.0, -0.5, -5.5], [-3.5, 0.1, 3.0], 0xff80_8080);
    // the cut-out stands before the walls: what lies behind its holes must show
    add(ObjectKind::Model, [-1.6, 0.6, -4.6], [-0.4, 2.4, -4.5], pack_uv0_f16([0.5, 0.5]));
    o.last_mut().unwrap().material = 2;
    o.iter_mut().filter(|o| o.kind & 255 == ObjectKind::Street as u32).for_each(|o| o.material = 1);
    let mut cutout = GpuMaterial::vertex_colour();
    cutout.flags = F_UV0_MAPS | F_ALPHA_MASK;
    cutout.base[3] = 0.5;
    cutout.layer = 0;
    let materials = [GpuMaterial::vertex_colour(), eo_render::street::street_material(), cutout];
    eo_render::lab::keep_builders(true);
    eo_render::city_solid::set_on(true);
    // The cars' own rays make the city pass a traced one, and with no cars nothing traces. Traced
    // shadows, light and reflections keep histories: no two of their pictures are the same.
    let features = ShaderFeatures { car_rt: true, park_aaa: true, uv0_maps: true, ..ShaderFeatures::NONE };
    look::with_shader_features(features, || CityClasses::with(true, || {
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
            blend_first_object: 0,
        })
        .unwrap();
        r.look.set_time_of_day(13.0);
        let walls = Vec3::new(0.3, 1.6, 0.0);
        let mut seen: Option<Vec<u8>> = None;
        for (name, eye, pitch, alpha) in [
            ("walls behind holes", walls, 0.0, 0),
            ("walls behind the cut-out", walls, 0.0, 255),
            ("ground", Vec3::new(-2.0, 0.4, 2.0), -0.05, 0),
            ("above", Vec3::new(4.0, 14.0, 4.0), -0.6, 0),
        ] {
            let maps = KitUpload { res: 1, layers: vec![[vec![vec![160, 140, 110, alpha]], vec![vec![128, 128, 255, 255]], vec![vec![255, 170, 0, 255]]]] };
            r.upload_kit(&ctx.queue, &maps).unwrap();
            let cam = Camera::new(eye, 0.0, pitch, W as f32 / H as f32);
            set(false);
            for _ in 0..3 {
                frame(&ctx, &r, &cam);
            }
            let mut old: Vec<_> = (0..4).map(|_| frame(&ctx, &r, &cam)).collect();
            let before = wgpu_hal::metal::indirect_command_draws();
            assert!(r.city_solid_draws() > 0, "{name}: the depth was not drawn first");
            set(true);
            let mut new: Vec<_> = (0..2).map(|_| frame(&ctx, &r, &cam)).collect();
            let ran = wgpu_hal::metal::indirect_command_draws() - before;
            assert!(ran > 0, "{name}: no multi-draw went through a command buffer");
            println!("{name}: {ran} multi-draws through command buffers in two frames of eight");
            set(false);
            assert!(new.iter().all(|f| f.0 == old[0].0), "{name}: another depth");
            assert!(old[0].0.chunks(4).any(|d| d != [0; 4]), "{name}: nothing was drawn");
            if eye == walls && let Some(holes) = seen.replace(old[0].0.clone()) {
                assert!(holes != old[0].0, "the cut-out's alpha changes nothing");
            }
            // some passes take turns over a few pictures: look for the rarer ones longer
            for _ in 0..4 {
                new.retain(|f| !old.contains(f));
                if new.is_empty() {
                    break;
                }
                old.extend((0..4).map(|_| frame(&ctx, &r, &cam)));
            }
            new.retain(|f| !old.contains(f));
            let nearest = new.iter().flat_map(|n| old.iter().map(|o| apart(&n.1, &o.1))).min().unwrap_or(0);
            let own = (0..old.len()).flat_map(|a| (0..a).map(move |b| (a, b))).map(|(a, b)| apart(&old[a].1, &old[b].1)).min().unwrap_or(0);
            println!("{name}: {} pictures by the loop, the nearest two {own} pixels apart; {} through command buffers are new, {nearest} pixels from the nearest", old.len(), new.len());
            if let Some(picture) = new.first() {
                tell(&ctx, &r, &cam, &old, picture);
            }
            assert!(own == 0 || new.is_empty(), "{name}: the pictures never repeat, so nothing can be compared");
            assert!(new.is_empty(), "{name}: {} of 2 pictures were never drawn by the loop", new.len());
        }
    }));
    eo_render::city_solid::set_on(false);
    wgpu_hal::metal::set_indirect_command_draws(false);
    eo_render::lab::set_toggles(None);
    eo_render::lab::keep_builders(false);
    eo_render::rt_scene::set_wanted(wanted);
}
