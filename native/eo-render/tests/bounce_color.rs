//! (`--bounce-color`) The sun bounce in each sunlit wall's own colour, on the
//! GPU. Needs a GPU.
//!
//! Two walls square to the sun over open ground, far enough apart that each
//! bounces onto its own street only: one of the old constant's albedo
//! (eo-look `sun_bounce::WALL_ALBEDO`, as vertex bytes), one a coral. The
//! occlusion pass's bounce channel (E / pi) is read on the ground in front of
//! each, less the same frame without the sun bounce:
//!
//!  - the old constant's wall bounces with `--bounce-color` what the old code
//!    bounced (the energy kept);
//!  - the coral bounces each channel in its albedo's ratio to the constant's:
//!    the chroma follows the wall (the old code: the grey's, whatever the wall).
//!
//! "The old code" is the gather with `--bounce-color`'s run bit clear: the
//! old line's arithmetic (without the feature compiled in, the shader's text
//! is the one before: far_shadow.rs's unit test). One renderer, its switches
//! turned between reads (a renderer's pipelines take most of a GPU test's time).

use eo_look::sun_bounce as sb;
use eo_render::camera::Camera;
use eo_render::look::{self, LightingOptions, ShaderFeatures};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, read_mapped, wgpu};
use glam::Vec3;

const W: u32 = 512;
const H: u32 = 288;
const HOUR: f64 = 16.0;
/// The walls' sunlit faces past the probes (metres).
const FACE_M: f32 = 8.0;
/// The probes (and the walls' middles) either side of the origin across the sun (metres): a wall
/// spans 60 m, so the other wall is 110 m off, past the gather's reach (eo-look `sun_bounce::REACH_M`).
const SIDE_M: f32 = 70.0;
/// The probe's texels: (2 HALF + 1)^2 of the half-resolution bounce channel.
const HALF: i32 = 2;

fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

/// An sRGB-byte vertex colour (draw.wgsl decodes `pow(c, 2.2)` for a building) and the albedo it decodes to.
fn bytes_of(rho: [f64; 3]) -> (u32, [f64; 3]) {
    let b = rho.map(|c| (255.0 * c.powf(1.0 / 2.2)).round());
    let q = b.map(|c| (c / 255.0).powf(2.2));
    (b[0] as u32 | (b[1] as u32) << 8 | (b[2] as u32) << 16 | 0xff00_0000, q)
}

/// A box on the axes (along, up, across) from `o`: `a`, `y`, `s` its (min, max) along each.
#[allow(clippy::too_many_arguments)]
fn oriented_box(o: Vec3, along: Vec3, across: Vec3, a: (f32, f32), y: (f32, f32), s: (f32, f32), color: u32, kind: ObjectKind, verts: &mut Vec<Vertex>, idx: &mut Vec<u32>, objects: &mut Vec<GpuObject>) {
    let base = verts.len() as i32;
    let first = idx.len() as u32;
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for i in 0..8 {
        let p = o + along * if i & 1 != 0 { a.1 } else { a.0 } + Vec3::Y * if i & 2 != 0 { y.1 } else { y.0 } + across * if i & 4 != 0 { s.1 } else { s.0 };
        lo = lo.min(p);
        hi = hi.max(p);
        verts.push(Vertex { pos: p.to_array(), normal: 0, color });
    }
    // (along, up, across) is right-handed as (x, y, z): the faces wind as an axis box's
    for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        idx.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
    }
    objects.push(GpuObject::new(kind, lo.to_array(), hi.to_array(), first, 36, base));
}

/// The sun's level direction away from it at `HOUR` (eo-look's sun, the look's key), and across it.
fn axes() -> (Vec3, Vec3) {
    let k = eo_look::sun::sun_direction(HOUR).dir();
    let away = -Vec3::new(k[0] as f32, 0.0, k[2] as f32).normalize();
    (away, Vec3::new(-away.z, 0.0, away.x))
}

/// Open ground and two walls 30 m high, 60 m long, their sunlit faces square to
/// the sun `FACE_M` past the probes, in vertex colours `walls`; the sun bounce
/// on or off, `--bounce-color` on or off.
fn renderer(ctx: &GpuContext, (away, across): (Vec3, Vec3), walls: [u32; 2], bounce: bool, colour: bool) -> Renderer {
    let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
    oriented_box(Vec3::ZERO, Vec3::X, Vec3::Z, (-2000.0, 2000.0), (-1.0, 0.0), (-2000.0, 2000.0), 0xff80_8080, ObjectKind::Terrain, &mut v, &mut i, &mut o);
    for (k, c) in walls.into_iter().enumerate() {
        let mid = across * if k == 0 { -SIDE_M } else { SIDE_M };
        oriented_box(mid, away, across, (FACE_M, FACE_M + 20.0), (0.0, 30.0), (-30.0, 30.0), c, ObjectKind::Building, &mut v, &mut i, &mut o);
    }
    let mut r = Renderer::from_parts(ctx, &v, &i, &o, wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    // (`--occluder-light`) the stand-in off: the gather is linear in the wall's albedo.
    let opts = look::LookOptions { ao: true, sun_bounce: bounce, bounce_color: colour, occluder_light: true, screen_gi: false, lighting: LightingOptions { far_shadows: 1, ..LightingOptions::OFF }, ..r.look.options };
    r.look.set_options(&ctx.device, opts);
    r.look.set_time_of_day(HOUR);
    assert!(r.attach_far_shadows(ctx, 1) > 0);
    r
}

/// The camera behind the probes (sunward), up, looking at the walls; the two probes.
fn view((away, across): (Vec3, Vec3)) -> (Camera, [Vec3; 2]) {
    let eye = -away * 100.0 + Vec3::Y * 80.0;
    let f = (Vec3::ZERO - eye).normalize();
    (Camera::new(eye, f.x.atan2(-f.z), f.y.asin(), W as f32 / H as f32), [-across * SIDE_M, across * SIDE_M])
}

/// Draws `frames` frames.
fn draw(ctx: &GpuContext, r: &Renderer, cam: &Camera, frames: u32) {
    let out = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let out = out.create_view(&Default::default());
    let targets = Targets::new(&ctx.device, W, H, wgpu::TextureFormat::Rgba8UnormSrgb, 1);
    for _ in 0..frames {
        r.update(&ctx.queue, cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &out, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
    }
}

/// The occlusion pass's bounce channel (rgb, E / pi) round each world point in
/// the last frame: the mean of its probe's texels, read by a small compute
/// pass (the target is not a copy source).
fn bounce_at(ctx: &GpuContext, r: &Renderer, cam: &Camera, points: [Vec3; 2]) -> [[f64; 3]; 2] {
    let d = &ctx.device;
    let (ao, _) = r.look.ao_target_views().expect("the occlusion pass ran");
    let t = ao.texture();
    let (aw, ah) = (t.width(), t.height());
    let n = 2 * HALF + 1;
    let at = points.map(|p| {
        let c = cam.view_proj() * p.extend(1.0);
        let (px, py) = ((((c.x / c.w) * 0.5 + 0.5) * aw as f32) as i32, ((0.5 - (c.y / c.w) * 0.5) * ah as f32) as i32);
        assert!(c.w > 0.0 && px >= HALF && py >= HALF && px < aw as i32 - HALF && py < ah as i32 - HALF, "{p} is off the frame ({px}, {py})");
        (px - HALF, py - HALF)
    });
    let src = format!(
        "@group(0) @binding(0) var src: texture_2d<f32>;\n@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;\n\
         @compute @workgroup_size({n}, {n}, 2) fn main(@builtin(local_invocation_id) l: vec3<u32>) {{\n\
         let o = select(vec2<i32>({}, {}), vec2<i32>({}, {}), l.z == 1u);\n\
         out[(l.z * {n}u + l.y) * {n}u + l.x] = textureLoad(src, o + vec2<i32>(l.xy), 0);\n}}\n",
        at[0].0, at[0].1, at[1].0, at[1].1
    );
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("bounce-probe"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
        ],
    });
    let size = (2 * n * n * 16) as u64;
    let out = d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let read = d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ao) }, wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() }],
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("bounce-probe"), layout: Some(&layout), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &read).unwrap();
    let mut s = [[0.0f64; 3]; 2];
    for (i, texel) in raw.chunks_exact(16).enumerate() {
        let probe = i / (n * n) as usize;
        for (k, v) in s[probe].iter_mut().enumerate() {
            *v += f32::from_le_bytes(texel[4 * k..4 * k + 4].try_into().unwrap()) as f64 / (n * n) as f64;
        }
    }
    s
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[test]
fn a_coloured_wall_tints_the_bounce_and_the_old_grey_keeps_its_energy() {
    let ctx = ctx();
    let ax = axes();
    let (cam, probes) = view(ax);
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let (grey, grey_q) = bytes_of(sb::WALL_ALBEDO);
    // a light coral stucco (a test colour: warm, its red twice the constant's)
    let (coral, coral_q) = bytes_of([0.62, 0.36, 0.28]);
    let walls = [grey, coral];
    // the occlusion pass with the sun bounce and the feature compiled in; one renderer, its
    // switches turned between reads: no sun bounce, the old constant (`--bounce-color` off: its
    // run bit clear, the old line's arithmetic), the walls' own albedo
    let f = ShaderFeatures { sun_bounce: true, bounce_color: true, occluder_light: true, ..ShaderFeatures::NONE };
    // ring 1 drawn, then 64 frames a read (the spiral's turn repeats every 64 frames: the same noise in every read)
    let settle = 2 + 2 * eo_render::far_shadow::SLICES;
    let (none, old, new) = look::with_shader_features(f, || {
        let mut r = renderer(&ctx, ax, walls, false, false);
        assert!(r.look.far_albedo_attached(), "the albedo layer is attached with the feature");
        draw(&ctx, &r, &cam, settle);
        let none = bounce_at(&ctx, &r, &cam, probes);
        let mut read = |sun_bounce: bool, bounce_color: bool| {
            let opts = look::LookOptions { sun_bounce, bounce_color, ..r.look.options };
            r.look.set_options(&ctx.device, opts);
            draw(&ctx, &r, &cam, 64);
            assert!(r.far_shadow.settled(1), "ring 1 drawn");
            bounce_at(&ctx, &r, &cam, probes)
        };
        let old = read(true, false);
        let new = read(true, true);
        assert_eq!(read(true, false), old, "the switch off again: the old bounce, bit for bit");
        (none, old, new)
    });
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("validation error: {e}");
    }
    eprintln!("bounce channel: none {none:?}, old {old:?}, new {new:?}");
    let (grey_old, grey_new) = (sub(old[0], none[0]), sub(new[0], none[0]));
    let (coral_old, coral_new) = (sub(old[1], none[1]), sub(new[1], none[1]));
    eprintln!("sun bounce alone: grey old {grey_old:?} new {grey_new:?}; coral old {coral_old:?} new {coral_new:?}");
    for c in 0..3 {
        assert!(grey_old[c] > 1e-3, "channel {c}: the sun bounce reaches the point ({grey_old:?})");
        // the old albedo's wall: the new code bounces the old code's light (vertex bytes and the layer's 8 bits: 2 %)
        let want = grey_q[c] / sb::WALL_ALBEDO[c];
        assert!((grey_new[c] / grey_old[c] / want - 1.0).abs() < 0.03, "channel {c}: the grey keeps its energy ({grey_new:?} vs {grey_old:?})");
        // the old code: one constant, whatever the wall's colour
        assert!((coral_old[c] / grey_old[c] - 1.0).abs() < 0.03, "channel {c}: the old code ignores the colour ({coral_old:?} vs {grey_old:?})");
        // the new: each channel in the wall's albedo over the constant's
        let want = coral_q[c] / sb::WALL_ALBEDO[c];
        assert!((coral_new[c] / coral_old[c] / want - 1.0).abs() < 0.05, "channel {c}: the coral's bounce in its albedo's ratio ({coral_new:?} vs {coral_old:?}, want x{want})");
    }
    // the chroma follows the wall: red over blue as the coral's albedo, against the grey's
    let rb = |e: [f64; 3]| e[0] / e[2];
    let want = (coral_q[0] / coral_q[2]) / (sb::WALL_ALBEDO[0] / sb::WALL_ALBEDO[2]);
    assert!((rb(coral_new) / rb(coral_old) / want - 1.0).abs() < 0.05, "the coral's red over blue ({} vs the old {}, want x{want})", rb(coral_new), rb(coral_old));
    assert!(rb(coral_new) > 1.5 * rb(grey_new), "visibly warmer than the grey's");
}
