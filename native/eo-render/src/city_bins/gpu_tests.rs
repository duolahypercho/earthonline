//! `--city-bins` against the city drawn by class: the depth, the HDR colour and every
//! attachment of the G-buffer, from one renderer whose bins the lab's toggle turns on and off.
//! Runs of the ordinary draw stand beside it, so a pass that takes turns over a few pictures is
//! seen as such. The depth is the same to the bit. A bin's shader is another program with the
//! same formulas, and Metal's fast maths may round the last bit of a sum another way there.
use super::*;
use crate::authored::{F_ALPHA_MASK, F_TEXTURED, F_UV0_MAPS, pack_uv0_f16};
use crate::camera::Camera;
use crate::look::ShaderFeatures;
use crate::scene::{LOD_TERRAIN, ObjectKind, Vertex};
use crate::{CityClasses, GpuContext, KitUpload, Renderer, RendererInit, landmarks, read_mapped};
use glam::Vec3;
use std::time::{Duration, Instant};

const SIZE: (u32, u32) = (640, 360);

const STREET: u32 = 1;
const CUTOUT: u32 = 2;
/// The kit's palette: a tint, a tint of another roughness, a textured wall, a metal.
const KIT: u32 = 3;
const PLAIN: u32 = 7;
const MAPPED: u32 = 8;
const LANDMARK: u32 = 9;

fn materials() -> Vec<GpuMaterial> {
    let of = |flags, layer, base: [f32; 3], params| GpuMaterial {
        base: [base[0], base[1], base[2], 1.0], params, layer, flags, ..GpuMaterial::vertex_colour()
    };
    let mut cutout = of(F_UV0_MAPS | F_ALPHA_MASK, 0, [1.0; 3], [0.9, 0.0, 0.0, 0.0]);
    cutout.base[3] = 0.5;
    vec![
        GpuMaterial::vertex_colour(),
        crate::street::street_material(),
        cutout,
        of(0, -1, [0.7, 0.3, 0.2], [0.8, 0.0, 0.0, 0.0]),
        of(0, -1, [0.2, 0.5, 0.7], [0.4, 0.0, 0.0, 0.0]),
        of(F_TEXTURED, 0, [0.9, 0.8, 0.7], [0.7, 0.0, 1.0, 0.4]),
        of(0, -1, [0.9, 0.9, 0.9], [0.3, 1.0, 0.0, 0.0]),
        of(0, -1, [0.3, 0.6, 0.3], [0.6, 0.0, 0.0, 0.0]),
        of(F_UV0_MAPS, 0, [1.0; 3], [0.9, 0.0, 0.0, 0.0]),
        of(crate::authored::F_VERTEX_COLOUR | landmarks::surface_flags(3), -1, [1.0; 3], [0.7, 0.0, 0.0, 0.0]),
    ]
}

#[derive(Default)]
struct City {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    objects: Vec<GpuObject>,
}

impl City {
    /// Boxes as one object, each with its own colour word, their faces with normals.
    fn add(&mut self, kind: ObjectKind, material: u32, boxes: &[([f32; 3], [f32; 3], u32)]) -> &mut GpuObject {
        let (base, first) = (self.vertices.len(), self.indices.len());
        let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for &(a, b, color) in boxes {
            let (a, b) = (Vec3::from(a), Vec3::from(b));
            (min, max) = (min.min(a), max.max(b));
            for axis in 0..3 {
                for up in [false, true] {
                    let normal = (if up { 127u32 } else { 129 }) << (8 * axis);
                    let at = (self.vertices.len() - base) as u32;
                    for k in 0..4 {
                        let mut p = a;
                        p[axis] = if up { b[axis] } else { a[axis] };
                        for (bit, other) in [(1, (axis + 1) % 3), (2, (axis + 2) % 3)] {
                            p[other] = if k & bit != 0 { b[other] } else { a[other] };
                        }
                        self.vertices.push(Vertex { pos: p.to_array(), normal, color });
                    }
                    self.indices.extend([0, 1, 3, 0, 3, 2].map(|k| at + k));
                }
            }
        }
        let count = (self.indices.len() - first) as u32;
        let mut o = GpuObject::new(kind, min.to_array(), max.to_array(), first as u32, count, base as i32);
        o.material = material;
        self.objects.push(o);
        self.objects.last_mut().unwrap()
    }
}

fn city() -> City {
    let mut c = City::default();
    // walls behind walls, the farthest first
    for k in (0..12).rev() {
        let (z, x) = (-6.0 - k as f32 * 3.0, (k % 3) as f32 * 1.7 - 2.5);
        c.add(ObjectKind::Building, 0, &[([x - 3.0, 0.0, z - 0.3], [x + 3.0, 2.0 + k as f32 * 0.8, z], 0xff40_60a0 + k * 0x0010_0803)]);
    }
    // a face on another object's plane, and one a tenth of a millimetre before it
    c.add(ObjectKind::Building, 0, &[([-1.0, 0.5, -6.2], [0.0, 1.5, -6.0], 0xff20_c0c0)]);
    c.add(ObjectKind::Building, 0, &[([0.5, 0.5, -6.2], [1.5, 1.5, -5.9999], 0xffc0_20c0)]);
    // One object of four materials (the vertex's alpha names the palette's entry), two of its
    // boxes in one place and one within a hand's breadth of it.
    c.add(ObjectKind::Kit, KIT, &[
        ([2.2, 0.0, -5.2], [3.4, 1.2, -4.4], 0x0080_a0c0),
        ([2.2, 1.2, -5.2], [3.4, 2.0, -4.4], 0x0180_a0c0),
        ([2.2, 0.0, -5.2], [3.4, 1.2, -4.4], 0x0380_a0c0),
        ([2.2, 2.0, -5.2], [3.4, 3.1, -4.4], 0x0290_90a0),
        ([2.5, 0.4, -4.4], [3.0, 2.6, -4.38], 0x0390_90a0),
    ]);
    // the same materials again, farther off and smaller than a pixel's row
    for k in 0..20 {
        let x = -9.0 + k as f32 * 0.9;
        c.add(ObjectKind::Kit, KIT, &[
            ([x, 6.0, -60.0], [x + 0.4, 9.0, -59.5], 0x0080_a0c0 | (k % 4) << 24),
            ([x, 9.0, -60.0], [x + 0.4, 9.03, -59.4], 0x0370_7070),
        ]);
    }
    c.add(ObjectKind::Terrain, 0, &[([-300.0, -1.0, -300.0], [300.0, 0.0, 300.0], 0xff80_8080)]);
    c.add(ObjectKind::Terrain, 0, &[([-3.0, -1.0, -5.0], [3.0, 0.02, -4.0], 0xff30_9030)]);
    // a tile past its detail range draws the second of its boxes, at another place of the index buffer
    let far = c.add(ObjectKind::Terrain, 0, &[
        ([-900.0, 0.0, -9000.0], [900.0, 200.0, -8900.0], 0xff20_3060),
        ([-900.0, 0.0, -9000.0], [900.0, 260.0, -8900.0], 0xff60_3020),
    ]);
    (far.lod_role, far.index_count, far.far_index_count) = (LOD_TERRAIN, 36, 36);
    far.far_first_index = far.first_index + 36;
    c.add(ObjectKind::Street, STREET, &[([-6.0, -0.5, -5.5], [-3.5, 0.1, 3.0], 0xff80_8080)]);
    c.add(ObjectKind::StreetPaint, 0, &[([-5.0, 0.0, -5.0], [-4.8, 0.1001, 2.0], 0xffff_ffff)]);
    c.add(ObjectKind::Skirt, 0, &[([-3.2, -0.4, -6.4], [-2.9, 0.3, -5.8], 0xff50_5a60)]);
    c.add(ObjectKind::Road, 0, &[([3.6, -0.5, -8.0], [5.0, 0.05, 3.0], 0xff38_3838)]);
    c.add(ObjectKind::Landmark, 0, &[([4.2, 0.0, -9.0], [5.6, 4.0, -7.0], 0xff30_70c0)]);
    c.add(ObjectKind::LandmarkNoShadow, LANDMARK, &[([-5.4, 0.0, -9.0], [-4.0, 5.0, -7.5], 0xffb0_b0c0)]);
    c.add(ObjectKind::Model, PLAIN, &[([1.0, 0.0, -4.0], [1.5, 0.7, -3.5], 0xffff_ffff)]);
    let uv = pack_uv0_f16([0.5, 0.5]);
    c.add(ObjectKind::Model, MAPPED, &[([0.2, 0.0, -4.2], [0.8, 0.5, -3.8], uv)]);
    // the cut-out stands before the walls: what lies behind its holes must show
    c.add(ObjectKind::Model, CUTOUT, &[([-1.6, 0.6, -4.6], [-0.4, 2.4, -4.5], uv)]);
    // a terrain and a building in the street slab's and the ground's planes
    c.add(ObjectKind::Terrain, 0, &[([-5.5, -0.5, -3.0], [-4.0, 0.1, 0.0], 0xff10_40e0)]);
    c.add(ObjectKind::Building, 0, &[([1.0, -0.5, -3.0], [2.0, 0.0, -2.0], 0xffe0_4010)]);
    c
}

fn read(ctx: &GpuContext, texture: &wgpu::Texture, aspect: wgpu::TextureAspect) -> (Vec<u8>, usize) {
    let bytes = texture.format().block_copy_size(Some(aspect)).unwrap();
    let row = (SIZE.0 * bytes).next_multiple_of(256);
    let b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: u64::from(row * SIZE.1), usage: Usage::MAP_READ | Usage::COPY_DST, mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: Default::default(), aspect },
        wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
        wgpu::Extent3d { width: SIZE.0, height: SIZE.1, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &b).unwrap();
    (raw.chunks(row as usize).flat_map(|r| r[..(SIZE.0 * bytes) as usize].to_vec()).collect(), bytes as usize)
}

/// The depth, the HDR colour, then every attachment, `after` frames past a cut to `cam`:
/// with one, what the last camera did not see is drawn late.
fn frame(ctx: &GpuContext, r: &Renderer, cam: &Camera, after: u32) -> Vec<(Vec<u8>, usize)> {
    let texture = |format, usage| ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None, size: wgpu::Extent3d { width: SIZE.0, height: SIZE.1, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[],
    });
    let out = texture(wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let depth = texture(crate::DEPTH_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC);
    let (ov, dv) = (out.create_view(&Default::default()), depth.create_view(&Default::default()));
    let draw = |cam: &Camera| {
        r.update(&ctx.queue, cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &ov, None, &dv, None);
        ctx.queue.submit([enc.finish()]);
    };
    r.look.sky.set_clock(0.0, 0.0);
    r.look.sky.snap_adaptation();
    draw(&Camera { eye: cam.eye + Vec3::new(0.0, 100.0, 0.0), ..*cam });
    r.look.align_frame_phase(1 << 14);
    r.lab_restart_frames();
    (0..after).for_each(|_| draw(cam));
    let hdr = r.look.hdr_target(SIZE.0, SIZE.1);
    let mut all = vec![read(ctx, &depth, wgpu::TextureAspect::DepthOnly), read(ctx, hdr.texture(), wgpu::TextureAspect::All)];
    for view in r.rt_composite.as_ref().expect("a traced city").gbuffer_views(SIZE) {
        all.push(read(ctx, view.texture(), wgpu::TextureAspect::All));
    }
    all
}

fn set(on: bool) {
    crate::lab::set_toggles(Some([("city_solid", 1), ("city_bins", u32::from(on))].map(|(k, v)| (k.to_string(), v.to_string())).into()));
}

fn number(r: &Renderer, key: &str) -> u64 {
    r.city_bins_status()[key].as_u64().unwrap_or_else(|| panic!("{key}: {}", r.city_bins_status()))
}

/// Draws with the bins until no shader is being built, over four looks at the screen.
fn settle(ctx: &GpuContext, r: &Renderer, cam: &Camera) {
    let start = Instant::now();
    let mut still = 0;
    while still < 8 {
        frame(ctx, r, cam, 8);
        still = if number(r, "building") == 0 && number(r, "materials_on_screen") > 0 { still + 1 } else { 0 };
        assert!(start.elapsed() < Duration::from_secs(300), "the shaders are not ready: {}", r.city_bins_status());
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// How far two pixels are apart, and in how many steps of a half float: by their channels,
/// or for any other format 1 and no number of steps.
fn apart(a: &[u8], b: &[u8]) -> (f32, i32) {
    if a.len() != 8 {
        return (1.0, i32::MAX);
    }
    let half = |v: &[u8]| u16::from_le_bytes([v[0], v[1]]);
    let place = |h: u16| if h & 0x8000 == 0 { i32::from(h) } else { -i32::from(h & 0x7fff) };
    a.chunks(2).zip(b.chunks(2)).map(|(x, y)| (half(x), half(y))).fold((0.0, 0), |(far, steps), (x, y)| {
        ((crate::ambient_bake::f16_value(x) - crate::ambient_bake::f16_value(y)).abs().max(far), (place(x) - place(y)).abs().max(steps))
    })
}

/// Pixels no earlier picture has: how many, how far the farthest is from its nearest, also in
/// steps of a half float, and their mean distance over all pixels.
#[derive(Clone, Copy, Default, Debug)]
struct Unseen {
    pixels: usize,
    farthest: f32,
    steps: i32,
    mean: f64,
}

/// For each picture of `new`, what no picture of `pool` has.
fn unseen(pool: &[Vec<(Vec<u8>, usize)>], new: &[(Vec<u8>, usize)]) -> Vec<Unseen> {
    new.iter().enumerate().map(|(t, (data, b))| {
        let mut u = data.chunks(*b).enumerate().fold(Unseen::default(), |mut u, (p, v)| {
            let old = || pool.iter().map(|old| &old[t].0[b * p..b * (p + 1)]);
            if !old().any(|o| o == v) {
                let near = old().map(|o| apart(o, v));
                let (far, steps) = near.fold((f32::INFINITY, i32::MAX), |(f, s), (far, steps)| (f.min(far), s.min(steps)));
                u = Unseen { pixels: u.pixels + 1, farthest: u.farthest.max(far), steps: u.steps.max(steps), mean: u.mean + f64::from(far) };
            }
            u
        });
        u.mean /= f64::from(SIZE.0 * SIZE.1);
        u
    }).collect()
}

/// The colour: the cars' own rays make the city pass a traced one, and with no cars nothing traces, so
/// a run by class repeats to the bit. (The G-buffer has no attachments then.)
#[test]
#[ignore = "builds a dozen city shaders on a ray-query GPU; run it alone"]
fn city_bins_draw_the_same_colour_gpu() {
    compare(ShaderFeatures { car_rt: true, park_aaa: true, uv0_maps: true, ..ShaderFeatures::NONE }, 0);
}

/// Every attachment, with traced light, reflections and shadows. What reads their histories never
/// repeats to the bit: there the bins' mean distance may be no greater than another run's by class.
#[test]
#[ignore = "builds a dozen city shaders on a ray-query GPU; run it alone"]
fn city_bins_draw_the_same_gbuffer_gpu() {
    compare(ShaderFeatures { rt_gi: true, rt_reflect: true, rt_shadows: true, park_aaa: true, uv0_maps: true, ..ShaderFeatures::NONE }, 6);
}

fn compare(features: ShaderFeatures, attachments: usize) {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let c = city();
    let materials = materials();
    crate::lab::keep_builders(true);
    crate::city_solid::set_on(true);
    set_on(true);
    set(true);
    let mut wrong = vec![];
    crate::rt_scene::with_test_ray_queries(|| look::with_shader_features(features, || CityClasses::with(true, || {
        let r = Renderer::from_init(&ctx, &RendererInit {
            vertices: &c.vertices, indices: &c.indices, objects: &c.objects, extra_vertices: 0, extra_indices: 0,
            materials: &materials, groups: &[], hlod_enter_m: 0.0, hlod_exit_m: 0.0, kit_layers: 1, kit_res: 1,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, multiplier: 1, debug_ids: false,
            blend_first_object: 0,
        }).unwrap();
        assert!(r.city_bins.is_some(), "the renderer has no bins");
        r.set_occlusion(true);
        r.look.set_time_of_day(13.0);
        let lists = LISTS.iter().filter(|l| listed(&r.city_bins.as_ref().unwrap().recipe, l)).count() as u64;
        let walls = Vec3::new(0.3, 1.6, 0.0);
        for (name, eye, yaw, pitch, alpha, after) in [
            ("walls behind holes", walls, 0.0, 0.0, 0, 8),
            ("walls behind the cut-out", walls, 0.0, 0.0, 255, 8),
            ("the same, just after a cut", walls, 0.0, 0.0, 255, 1),
            ("along the ground", Vec3::new(-2.0, 0.4, 2.0), 0.1, -0.05, 0, 8),
            ("above", Vec3::new(4.0, 14.0, 4.0), 0.0, -0.6, 0, 8),
            ("inside a wall", Vec3::new(-1.0, 1.0, -6.1), 0.7, 0.1, 255, 8),
        ] {
            let maps = KitUpload { res: 1, layers: vec![[vec![vec![160, 140, 110, alpha]], vec![vec![128, 128, 255, 255]], vec![vec![255, 170, 0, 255]]]] };
            r.upload_kit(&ctx.queue, &maps).unwrap();
            let cam = Camera::new(eye, yaw, pitch, SIZE.0 as f32 / SIZE.1 as f32);
            set(true);
            settle(&ctx, &r, &cam);
            set(false);
            (0..2).for_each(|_| { frame(&ctx, &r, &cam, after); });
            let pool: Vec<_> = (0..5).map(|_| frame(&ctx, &r, &cam, after)).collect();
            assert!(pool[0][0].0.chunks(4).any(|d| d != [0; 4]), "{name}: nothing was drawn");
            assert_eq!(pool[0].len(), 2 + attachments, "{name}: another G-buffer");
            let mut worst = [vec![Unseen::default(); pool[0].len()], vec![Unseen::default(); pool[0].len()]];
            for on in [false, true, true, false, true, false] {
                set(on);
                let before = number(&r, "frames");
                let new = frame(&ctx, &r, &cam, after);
                assert_eq!(number(&r, "frames") > before, on, "{name}: the bins drew the city, or did not, against the toggle");
                for (w, n) in worst[usize::from(on)].iter_mut().zip(unseen(&pool, &new)) {
                    *w = Unseen { pixels: n.pixels.max(w.pixels), farthest: n.farthest.max(w.farthest), steps: n.steps.max(w.steps), mean: n.mean.max(w.mean) };
                }
            }
            let s = r.city_bins_status();
            println!("{name}: never seen before\n  {s}");
            for (t, (a, b)) in worst[0].iter().zip(&worst[1]).enumerate() {
                println!("  {}: by class {a:?}, by bins {b:?}", ["depth", "colour", "A", "B", "N", "C", "D", "K"][t]);
            }
            assert!(number(&r, "shaders") > lists, "{name}: no material has a shader of its own: {s}");
            assert_eq!(number(&r, "failed"), 0, "{name}: {s}");
            assert!(s["pixels_with_their_materials_shader"].as_f64().unwrap() > 0.5, "{name}: {s}");
            for (t, (a, b)) in worst[0].iter().zip(&worst[1]).enumerate() {
                // Where a run by class repeats to the bit, one step in one pixel of a thousand is
                // rounding and anything more is another picture. The depth has no such play.
                let rounding = t > 0 && b.steps <= 1 && b.pixels <= (SIZE.0 * SIZE.1) as usize / 1000;
                let near = a.pixels > 0 && b.pixels <= a.pixels + a.pixels / 4 + 100 && b.mean <= 1.25 * a.mean;
                if b.pixels > 0 && !rounding && !near {
                    wrong.push(format!("{name}: picture {t}: {b:?} by bins, {a:?} by class"));
                }
            }
        }
    })));
    set_on(false);
    crate::city_solid::set_on(false);
    crate::lab::set_toggles(None);
    crate::lab::keep_builders(false);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
