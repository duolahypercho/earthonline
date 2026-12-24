//! `--city-bins` against the city drawn by class: the depth, the HDR colour and every
//! attachment of the G-buffer, from one renderer whose bins the lab's toggle turns on and off.
//! Every pass that counts its own frames starts again before a run, and the captures that take
//! several frames are held, so runs repeat to the bit.
//! The depth is the same to the bit. A bin's shader is another program with the same formulas,
//! and Metal's fast maths may round the last bit of a sum another way there.
use super::*;
use crate::authored::{F_ALPHA_MASK, F_TEXTURED, F_UV0_MAPS, pack_uv0_f16};
use crate::camera::Camera;
use crate::look::ShaderFeatures;
use crate::scene::{LOD_TERRAIN, ObjectKind, Vertex};
use crate::{CityClasses, GpuContext, KitUpload, Renderer, RendererInit, landmarks, read_mapped};
use glam::Vec3;
use std::time::{Duration, Instant};

pub(crate) const SIZE: (u32, u32) = (640, 360);

const STREET: u32 = 1;
const CUTOUT: u32 = 2;
/// The kit's palette: a tint, a tint of another roughness, a textured wall, a metal.
const KIT: u32 = 3;
const PLAIN: u32 = 7;
const MAPPED: u32 = 8;
const LANDMARK: u32 = 9;

pub(crate) fn materials() -> Vec<GpuMaterial> {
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
pub(crate) struct City {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub objects: Vec<GpuObject>,
}

impl City {
    /// Boxes as one object, each with its own colour word, their faces with normals.
    pub(crate) fn add(&mut self, kind: ObjectKind, material: u32, boxes: &[([f32; 3], [f32; 3], u32)]) -> &mut GpuObject {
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

pub(crate) fn city() -> City {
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

pub(crate) fn read(ctx: &GpuContext, texture: &wgpu::Texture, aspect: wgpu::TextureAspect) -> (Vec<u8>, usize) {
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
pub(crate) fn frame(ctx: &GpuContext, r: &Renderer, cam: &Camera, after: u32) -> Vec<(Vec<u8>, usize)> {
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
    // The traced passes count their own frames, which pick their rays: from the first one in every run.
    r.rt_gi.iter().for_each(|p| p.invalidate_lumen_history());
    r.rt_reflect.iter().for_each(|p| p.invalidate_lumen_history());
    r.rt_shadow.iter().for_each(|p| p.restart());
    (0..after).for_each(|_| draw(cam));
    let hdr = r.look.hdr_target(SIZE.0, SIZE.1);
    let mut all = vec![read(ctx, &depth, wgpu::TextureAspect::DepthOnly), read(ctx, hdr.texture(), wgpu::TextureAspect::All)];
    for view in r.rt_composite.as_ref().expect("a traced city").gbuffer_views(SIZE) {
        all.push(read(ctx, view.texture(), wgpu::TextureAspect::All));
    }
    all
}

/// The scene's cube and its like follow the camera a face a frame, also to where a run cuts from.
pub(crate) fn hold(r: &Renderer, on: bool) {
    r.probe.set_frozen(on);
    r.probe_grid.set_frozen(on);
    r.ambient.set_frozen(on);
    r.far_shadow.set_frozen(on);
}

/// Classes for so few kinds that a street's worth of them has to take turns.
const FEW: [(&str, u32); 2] = [("city_kind_classes", 4), ("city_class_rest", 2)];

/// The way back from a street with other kinds: one kind's class goes to another and back, and the
/// picture stays the city's drawn by class.
#[test]
#[ignore = "builds two dozen city shaders on a ray-query GPU; run it alone"]
fn a_kind_that_gave_up_its_class_draws_the_same_and_has_its_shaders_when_it_returns_gpu() {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let mut c = city();
    // behind the first camera: kinds with few triangles in front of it, and none of its walls
    c.add(ObjectKind::Road, 0, &[([-9.0, 0.0, 8.0], [-3.0, 5.0, 9.0], 0xff38_5838)]);
    c.add(ObjectKind::Skirt, 0, &[([-3.0, 0.0, 8.0], [3.0, 5.0, 9.0], 0xff50_5a90)]);
    c.add(ObjectKind::Landmark, 0, &[([3.0, 0.0, 8.0], [9.0, 5.0, 9.0], 0xff30_70c0)]);
    let materials = materials();
    let few = |on: bool| {
        let toggles = [("city_solid", 1), ("city_bins", u32::from(on)), FEW[0], FEW[1]];
        crate::lab::set_toggles(Some(toggles.map(|(k, v)| (k.to_string(), v.to_string())).into()));
    };
    // (put back however the test ends: kept builders are keyed by the device, and the next
    // test's device compares equal)
    let _restore = Restore;
    crate::lab::keep_builders(true);
    crate::city_solid::set_on(true);
    set_on(true);
    few(true);
    let mut wrong = vec![];
    let features = ShaderFeatures { rt_gi: true, rt_reflect: true, rt_shadows: true, park_aaa: true, uv0_maps: true, ..ShaderFeatures::NONE };
    crate::rt_scene::with_test_ray_queries(|| look::with_shader_features(features, || CityClasses::with(true, || {
        let r = Renderer::from_init(&ctx, &RendererInit {
            vertices: &c.vertices, indices: &c.indices, objects: &c.objects, extra_vertices: 0, extra_indices: 0,
            materials: &materials, groups: &[], hlod_enter_m: 0.0, hlod_exit_m: 0.0, kit_layers: 1, kit_res: 1,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, multiplier: 1, debug_ids: false,
            blend_first_object: 0,
        }).unwrap();
        r.set_occlusion(true);
        r.look.set_time_of_day(13.0);
        let maps = KitUpload { res: 1, layers: vec![[vec![vec![160, 140, 110, 255]], vec![vec![128, 128, 255, 255]], vec![vec![255, 170, 0, 255]]]] };
        r.upload_kit(&ctx.queue, &maps).unwrap();
        for (turn, yaw) in [0.0, std::f32::consts::PI, 0.0, std::f32::consts::PI].into_iter().enumerate() {
            let cam = Camera::new(Vec3::new(0.3, 1.6, 0.0), yaw, 0.0, SIZE.0 as f32 / SIZE.1 as f32);
            few(true);
            let (before, start) = (number(&r, "kinds_replaced"), Instant::now());
            while turn > 0 && number(&r, "kinds_replaced") == before {
                frame(&ctx, &r, &cam, 8);
                assert!(start.elapsed() < Duration::from_secs(120), "turn {turn}: no class changed its kind: {}", r.city_bins_status());
            }
            settle(&ctx, &r, &cam);
            settle(&ctx, &r, &cam);
            assert!(number(&r, "kinds") <= u64::from(FEW[0].1), "{}", r.city_bins_status());
            hold(&r, true);
            frame(&ctx, &r, &cam, 8);
            let runs = [false, true].map(|on| {
                few(on);
                frame(&ctx, &r, &cam, 8)
            });
            hold(&r, false);
            println!("turn {turn}\n  {}", r.city_bins_status());
            // What covers most of the screen has a class and its own shader, also on the way
            // back, when every class belongs to a kind still in view.
            let own = r.city_bins_status()["pixels_with_their_materials_shader"].as_f64().unwrap();
            assert!(own > 0.5, "turn {turn}: the large kinds are on the lists' shaders: {}", r.city_bins_status());
            for (t, picture) in ["depth", "colour", "A", "B", "N", "C", "D", "K"].into_iter().enumerate() {
                let (pixels, farthest) = off(&runs[0], &runs[1], t);
                println!("  {picture}: {pixels} pixels differ, by {farthest:.2} of what rounding can do");
                if farthest > 1.0 || pixels > if t == 0 { 0 } else { (SIZE.0 * SIZE.1) as usize / 1000 } {
                    wrong.push(format!("turn {turn}: {picture}: {pixels} pixels, {farthest}"));
                }
            }
        }
        assert!(number(&r, "kinds_replaced") >= 3 && number(&r, "failed") == 0, "{}", r.city_bins_status());
    })));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

struct Restore;

impl Drop for Restore {
    fn drop(&mut self) {
        set_on(false);
        crate::city_solid::set_on(false);
        crate::lab::set_toggles(None);
        crate::lab::keep_builders(false);
    }
}

fn set(on: bool, surfaces: bool) {
    let toggles = [("city_solid", 1), ("city_bins", u32::from(on)), ("city_surfaces", u32::from(surfaces))];
    crate::lab::set_toggles(Some(toggles.map(|(k, v)| (k.to_string(), v.to_string())).into()));
}

pub(crate) fn number(r: &Renderer, key: &str) -> u64 {
    r.city_bins_status()[key].as_u64().unwrap_or_else(|| panic!("{key}: {}", r.city_bins_status()))
}

/// Draws with the bins until no shader is being built, over four looks at the screen.
pub(crate) fn settle(ctx: &GpuContext, r: &Renderer, cam: &Camera) {
    let start = Instant::now();
    let mut still = 0;
    while still < 8 {
        frame(ctx, r, cam, 8);
        still = if number(r, "building") == 0 && number(r, "materials_on_screen") > 0 { still + 1 } else { 0 };
        assert!(start.elapsed() < Duration::from_secs(300), "the shaders are not ready: {}", r.city_bins_status());
        std::thread::sleep(Duration::from_millis(20));
    }
}

type Picture = Vec<(Vec<u8>, usize)>;

/// One step of a half float as large as `v`.
pub(crate) fn step(v: f32) -> f32 {
    v.abs().max(6.103_515_6e-5).log2().floor().exp2() / 1024.0
}

/// How many pixels of picture `t` differ, and the farthest of them in parts of what rounding can
/// do: one step of a half float in an attachment. The colour is a sum. The composite takes the old
/// light (A, C) and the sun (K) off what the city drew and puts the traced ones there: each may be
/// a step off, and so may what the city drew, which is no more than all of them together.
fn off(a: &Picture, b: &Picture, t: usize) -> (usize, f32) {
    let bytes = a[t].1;
    let at = |run: &Picture, t: usize, p: usize, c: usize| {
        let k = 8 * p + 2 * c;
        crate::ambient_bake::f16_value(u16::from_le_bytes([run[t].0[k], run[t].0[k + 1]]))
    };
    let (mut pixels, mut farthest) = (0, 0.0f32);
    for (p, _) in a[t].0.chunks(bytes).zip(b[t].0.chunks(bytes)).enumerate().filter(|(_, (x, y))| x != y) {
        pixels += 1;
        for c in 0..4 {
            if bytes != 8 {
                farthest = f32::INFINITY;
                break;
            }
            let (x, y) = (at(a, t, p, c), at(b, t, p, c));
            let summed = t == 1 && a.len() > 2 && c < 3;
            let parts = [2, 5, 7].map(|k| if summed { at(a, k, p, c).abs() } else { 0.0 });
            let own = if summed { parts.map(step).iter().sum() } else { 0.0 };
            let room = own + step(parts.iter().sum::<f32>() + x.abs().max(y.abs()));
            let part = (x - y).abs() / room;
            farthest = if part.is_nan() { f32::INFINITY } else { farthest.max(part) };
        }
    }
    (pixels, farthest)
}

/// The colour: the cars' own rays make the city pass a traced one, and with no cars nothing traces.
/// (The G-buffer has no attachments then.)
#[test]
#[ignore = "builds a dozen city shaders on a ray-query GPU; run it alone"]
fn city_bins_draw_the_same_colour_gpu() {
    compare(ShaderFeatures { car_rt: true, park_aaa: true, uv0_maps: true, ..ShaderFeatures::NONE }, 0, false);
}

/// Every attachment, with traced light, reflections and shadows.
#[test]
#[ignore = "builds a dozen city shaders on a ray-query GPU; run it alone"]
fn city_bins_draw_the_same_gbuffer_gpu() {
    compare(ShaderFeatures { rt_gi: true, rt_reflect: true, rt_shadows: true, park_aaa: true, uv0_maps: true, ..ShaderFeatures::NONE }, 6, false);
}

/// (`--city-surface-shaders`) The same with a street's and the ground's triangles by surface.
#[test]
#[ignore = "builds two dozen city shaders on a ray-query GPU; run it alone"]
fn city_surface_shaders_draw_the_same_gbuffer_gpu() {
    compare(ShaderFeatures { rt_gi: true, rt_reflect: true, rt_shadows: true, park_aaa: true, uv0_maps: true, ..ShaderFeatures::NONE }, 6, true);
}

/// `--city-bin-folds`: the bins with folds against the bins without, to the bit; then each thing
/// that can change while the game runs, where the frame drawn right after the change (the bins
/// still those of before) must be the picture without folds: a tag, a record's whole number, the
/// sealed volume, the code of baked faces. Every difference is listed, with the folds it came from.
/// (The tag is told to the bins alone: the test has no CC0 tables, the shader reads 0 throughout.)
#[test]
#[ignore = "builds some dozens of city shaders on a ray-query GPU; run it alone"]
fn city_bin_folds_draw_the_same_gbuffer_gpu() {
    use crate::interior_volumes::{IV_SEAL_SKY, IV_SEAL_SUN, InteriorVolume};
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let mut c = city();
    // a block of the station's baked faces (kind `Model`, code 24 in the normal's spare byte)
    c.add(ObjectKind::Model, 3, &[([1.2, 0.0, -5.0], [2.6, 1.4, -4.0], 0x00b0_b0b0)]);
    let baked = c.vertices.len() - 24..c.vertices.len();
    for v in &mut c.vertices[baked.clone()] {
        v.normal |= 24 << 24;
    }
    let materials = materials();
    let toggles = |folds: u32| {
        let t = [("city_solid", 1), ("city_bins", 1), ("city_bin_folds", folds)];
        crate::lab::set_toggles(Some(t.map(|(k, v)| (k.to_string(), v.to_string())).into()));
    };
    crate::lab::keep_builders(true);
    crate::city_solid::set_on(true);
    set_on(true);
    toggles(15);
    let mut wrong = vec![];
    let features = ShaderFeatures { interior_volumes: true, station: true, rt_gi: true, park_aaa: true, uv0_maps: true, ..ShaderFeatures::NONE };
    crate::rt_scene::with_test_ray_queries(|| look::with_shader_features(features, || CityClasses::with(true, || {
        let mut r = Renderer::from_init(&ctx, &RendererInit {
            vertices: &c.vertices, indices: &c.indices, objects: &c.objects, extra_vertices: 0, extra_indices: 0,
            materials: &materials, groups: &[], hlod_enter_m: 0.0, hlod_exit_m: 0.0, kit_layers: 1, kit_res: 1,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, multiplier: 1, debug_ids: false,
            blend_first_object: 0,
        }).unwrap();
        assert!(r.city_bins.is_some(), "the renderer has no bins");
        r.set_occlusion(true);
        r.look.set_time_of_day(13.0);
        // (the volumes' runtime switch: off, and no box is sealed)
        let mut options = r.look.options.clone();
        options.interior_volumes = true;
        r.look.set_options(&ctx.device, options);
        let room = |depth: f32| InteriorVolume {
            origin_extent: [-8.0, -40.0, 16.0, depth],
            inv_basis: [1.0, 0.0, 0.0, 1.0],
            y_bounds_flags: [-1.0, 20.0, (IV_SEAL_SUN | IV_SEAL_SKY) as f32, 0.6],
            ..bytemuck::Zeroable::zeroed()
        };
        r.set_interior_volumes(&ctx.queue, &[room(37.0)]);
        let maps = KitUpload { res: 1, layers: vec![[vec![vec![160, 140, 110, 255]], vec![vec![128, 128, 255, 255]], vec![vec![255, 170, 0, 255]]]] };
        r.upload_kit(&ctx.queue, &maps).unwrap();
        let cam = Camera::new(Vec3::new(0.3, 1.6, 0.0), 0.0, 0.0, SIZE.0 as f32 / SIZE.1 as f32);
        // Bytes alone say nothing of how far apart two halves are (a carry reads as 255): the
        // pixels, the farthest in steps of rounding (`off`), and where the first ones are.
        let differs = |name: &str, a: &Picture, b: &Picture| -> Vec<String> {
            (0..a.len()).filter_map(|t| {
                let (x, y, size) = (&a[t].0, &b[t].0, a[t].1);
                let at: Vec<usize> = x.chunks(size).zip(y.chunks(size)).enumerate().filter(|(_, (x, y))| x != y).map(|(p, _)| p).collect();
                if at.is_empty() {
                    return None;
                }
                let (pixels, farthest) = off(a, b, t);
                let first: Vec<String> = at.iter().take(4).map(|&p| {
                    format!("({}, {}) {:02x?} {:02x?}", p % SIZE.0 as usize, p / SIZE.0 as usize, &x[p * size..(p + 1) * size], &y[p * size..(p + 1) * size])
                }).collect();
                Some(format!("{name}: attachment {t}: {pixels} pixels differ, {farthest:.2} of what rounding can do; {}", first.join("; ")))
            }).collect()
        };
        // the picture without folds, twice, so a picture that does not repeat is told apart
        let reference = |name: &str, wrong: &mut Vec<String>| {
            toggles(0);
            settle(&ctx, &r, &cam);
            let first = frame(&ctx, &r, &cam, 8);
            wrong.extend(differs(&format!("{name}, the same frame twice without folds"), &first, &frame(&ctx, &r, &cam, 8)));
            first
        };
        hold(&r, true);
        // as made, one fold at a time and all of them
        let plain = reference("as made", &mut wrong);
        for folds in [2, 4, 8, 15] {
            toggles(folds);
            settle(&ctx, &r, &cam);
            let s = r.city_bins_status();
            println!("as made, folds {folds}\n  {s}");
            assert_eq!(number(&r, "failed"), 0, "{s}");
            wrong.extend(differs(&format!("as made, folds {folds}"), &plain, &frame(&ctx, &r, &cam, 8)));
        }
        // each change: with every fold built for the state before, change, draw at once
        let mut mats = vec![[0.0f32; 4]; materials.len() * crate::cc0::MAT_VEC4];
        mats[3 * crate::cc0::MAT_VEC4 + 1][3] = 256.0;
        let edited = GpuMaterial { params: [materials[3].params[0], 1.0, 0.0, 0.0], ..materials[3] };
        type Change<'a> = (&'a str, Box<dyn Fn(bool) + 'a>);
        let (r, ctx, c) = (&r, &ctx, &c);
        let changes: [Change; 4] = [
            ("a tag set", Box::new(|on| {
                let zero = vec![[0.0f32; 4]; mats.len()];
                r.city_bins.as_ref().unwrap().tags_written(&ctx.queue, if on { &mats } else { &zero });
            })),
            ("a whole number of a record written", Box::new(|on| r.write_materials(&ctx.queue, &[(3, if on { edited } else { materials[3] })]))),
            ("the sealed volume changed", Box::new(|on| r.set_interior_volumes(&ctx.queue, &[room(if on { 24.0 } else { 37.0 })]))),
            ("the baked faces' code rewritten", Box::new(|on| {
                let mut v = c.vertices[baked.clone()].to_vec();
                if on {
                    v.iter_mut().for_each(|v| v.normal = v.normal & 0x00ff_ffff | 25 << 24);
                }
                let at = baked.start as u64 * std::mem::size_of::<Vertex>() as u64;
                ctx.queue.write_buffer(&r.vertex_buf, at, bytemuck::cast_slice(&v));
            })),
        ];
        for (name, change) in &changes {
            change(false);
            toggles(15);
            settle(ctx, r, &cam);
            change(true);
            let at_once = frame(ctx, r, &cam, 1);
            let status = r.city_bins_status();
            println!("{name}\n  {status}");
            // and once its shaders are built: what differs only at once is the frame before
            // them (a face whose class has no bin yet takes its list's whole shader)
            settle(ctx, r, &cam);
            let built = frame(ctx, r, &cam, 1);
            toggles(0);
            settle(ctx, r, &cam);
            let without = frame(ctx, r, &cam, 1);
            wrong.extend(differs(&format!("{name}, at once against no folds"), &without, &at_once));
            wrong.extend(differs(&format!("{name}, built against no folds"), &without, &built));
            change(false);
        }
        hold(r, false);
    })));
    set_on(false);
    crate::city_solid::set_on(false);
    crate::lab::set_toggles(None);
    crate::lab::keep_builders(false);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

fn compare(features: ShaderFeatures, attachments: usize, surfaces: bool) {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let mut c = city();
    if surfaces {
        // a street's classes (draw.wgsl `SC_*`) in one object: asphalt, gutter, kerb, footway, verge
        c.add(ObjectKind::Street, STREET, &[
            ([-1.8, -0.5, -3.9], [-0.9, 0.12, 1.0], 0x0060_6060),
            ([-0.9, -0.5, -3.9], [-0.6, 0.10, 1.0], 0x0170_7070),
            ([-0.6, -0.5, -3.9], [-0.4, 0.22, 1.0], 0x0490_9090),
            ([-0.4, -0.5, -3.9], [0.6, 0.20, 1.0], 0x05a0_a0a0),
            ([0.6, -0.5, -3.9], [0.9, 0.18, 1.0], 0x0840_7040),
        ]);
    }
    let materials = materials();
    crate::lab::keep_builders(true);
    crate::city_solid::set_on(true);
    set_on(true);
    set(true, surfaces);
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
            set(true, surfaces);
            settle(&ctx, &r, &cam);
            hold(&r, true);
            frame(&ctx, &r, &cam, after);
            let mut runs = [vec![], vec![]];
            for on in [false, true, true, false] {
                set(on, surfaces);
                let before = number(&r, "frames");
                runs[usize::from(on)].push(frame(&ctx, &r, &cam, after));
                assert_eq!(number(&r, "frames") > before, on, "{name}: the bins drew the city, or did not, against the toggle");
            }
            hold(&r, false);
            let [by_class, by_bins] = &runs;
            assert!(by_class[0][0].0.chunks(4).any(|d| d != [0; 4]), "{name}: nothing was drawn");
            assert_eq!(by_class[0].len(), 2 + attachments, "{name}: another G-buffer");
            let s = r.city_bins_status();
            println!("{name}\n  {s}");
            assert!(number(&r, "shaders") > lists, "{name}: no material has a shader of its own: {s}");
            assert_eq!(number(&r, "failed"), 0, "{name}: {s}");
            assert_eq!(number(&r, "surface_classes") > 0, surfaces, "{name}: {s}");
            assert!(s["pixels_with_their_materials_shader"].as_f64().unwrap() > 0.5, "{name}: {s}");
            for (t, picture) in ["depth", "colour", "A", "B", "N", "C", "D", "K"].into_iter().enumerate().take(2 + attachments) {
                let repeats = [by_class, by_bins].map(|runs| off(&runs[0], &runs[1], t).0);
                let (pixels, farthest) = off(&by_class[0], &by_bins[0], t);
                println!("  {picture}: {pixels} pixels differ, by {farthest:.2} of what rounding can do; between equal runs {repeats:?}");
                // One pixel of a thousand may round another way, but none of the depth.
                if repeats != [0; 2] || farthest > 1.0 || pixels > if t == 0 { 0 } else { (SIZE.0 * SIZE.1) as usize / 1000 } {
                    wrong.push(format!("{name}: {picture}: {pixels} pixels, {farthest}, between equal runs {repeats:?}"));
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
