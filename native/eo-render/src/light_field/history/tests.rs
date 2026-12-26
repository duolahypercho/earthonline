use std::collections::HashMap;

use glam::{IVec3, Mat4, Vec2, Vec3, Vec4};
use wgpu::naga;
use wgpu::util::DeviceExt;

use super::*;
use crate::camera::Camera;
use crate::light_field::{compose, posed};
use crate::look::{ShaderFeatures, with_shader_features};
use crate::radiance_cache::with_lumen_radiance_cache;

fn features(dynamic_lighting: bool) -> ShaderFeatures {
    ShaderFeatures {
        rt_shadows: true, rt_gi: true, radiance_cache: true, light_field: true, dynamic_lighting, rt_refine: true,
        ..ShaderFeatures::NONE
    }
}

/// What play's market look compiles on top.
fn market() -> ShaderFeatures {
    ShaderFeatures {
        source_lighting: true, interior_pbr: true, physical_materials: true, rt_reflect: true,
        rt_interior_emitters: true, surface_lighting: true, ..features(true)
    }
}

fn validate(src: &str, label: &str) -> (naga::Module, naga::valid::ModuleInfo) {
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&m)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    (m, info)
}

#[test]
fn light_field_link_history_validates_with_every_receiver_route() {
    with_lumen_radiance_cache(true, || {
        for (name, f) in [("plain", features(false)), ("dynamic", features(true)), ("market", market())] {
            with_shader_features(f, || {
                for (guard, pose, coverage) in
                    [(false, false, false), (true, false, false), (true, true, false), (true, true, true)]
                {
                    let label = format!("{name} guard={guard} posed={pose} coverage={coverage}");
                    let mut src = compose(guard);
                    if pose { src = posed::specialize(src); }
                    if coverage { src = posed::with_coverage(src); }
                    // without the switch nothing of it is in the text
                    assert!(!src.contains("lf_hist"), "{label}");
                    let out = specialize(src);
                    assert_eq!(out.matches("lf_hist_connected(c,i,world").count(), 1, "{label}");
                    assert_eq!(out.contains("lf_hist_posed = true"), pose, "{label}");
                    let (m, info) = validate(&out, &label);
                    let entry = m.entry_points.iter().position(|e| e.name == "lf_feed").unwrap();
                    let used = info.get_entry_point(entry);
                    let storage = m.global_variables.iter().filter(|(h, v)| {
                        matches!(v.space, naga::AddressSpace::Storage { .. }) && !used[*h].is_empty()
                    }).count();
                    assert!(storage <= STORAGE_BUFFERS as usize, "{label}: {storage} storage buffers");
                    for slot in [7, 8, 9] {
                        assert!(m.global_variables.iter().any(|(h, v)| !used[h].is_empty()
                            && v.binding.as_ref().is_some_and(|b| b.group == 1 && b.binding == slot)), "{label}: {slot}");
                    }
                    #[cfg(target_os = "macos")]
                    {
                        let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                        let (_, t) = naga::back::msl::write_string(&m, &info, &opts, &Default::default()).unwrap();
                        assert!(t.entry_point_names[entry].is_ok(), "{label}");
                    }
                }
            });
        }
    });
}

#[test]
fn light_field_link_history_needs_the_switch_and_the_native_cache() {
    let [on, off] = SWITCHES;
    assert!(!requested(&[]));
    assert!(requested(&[on.into()]));
    assert!(!requested(&[on.into(), off.into()]));
    assert!(requested(&[off.into(), on.into()]));
    assert!(with_requested(true, || requested(&[])));
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffers_per_shader_stage = STORAGE_BUFFERS;
    assert!(unavailable(true, false, &limits).is_none());
    assert!(unavailable(false, false, &limits).is_some());
    assert!(unavailable(true, true, &limits).is_some());
    limits.max_storage_buffers_per_shader_stage -= 1;
    assert!(unavailable(true, false, &limits).is_some());
}

/// history.wgsl `lf_hist_due`.
fn due(hp: [u32; 2], frame: u32, shift: u32) -> bool {
    ((hp[0] >> shift) + 3 * (hp[1] >> shift)).wrapping_add(frame) & 7 == 0
}

#[test]
fn light_field_link_history_rotation_reaches_every_pixel_once_in_eight_frames() {
    for shift in [0, 3] {
        for start in [0, 5, u32::MAX - 3] {
            for y in 0..40 {
                for x in 0..70 {
                    let turns = (0..8).filter(|&k| due([x, y], start.wrapping_add(k), shift)).count();
                    assert_eq!(turns, 1, "{x},{y} shift {shift}");
                }
            }
            // an eighth of the picture each frame
            let n = (0..64).flat_map(|y| (0..64).map(move |x| [x, y])).filter(|&p| due(p, start, shift)).count();
            assert_eq!(n, 64 * 64 / 8);
        }
    }
}

/// history.wgsl `lf_hist_cascade`.
fn key(cell: IVec3) -> u32 {
    (cell.x as u32 & 1) | (cell.y as u32 & 1) << 1 | (cell.z as u32 & 1) << 2
}

#[test]
fn light_field_link_history_key_tells_every_neighbouring_base_apart() {
    for cell in [IVec3::ZERO, IVec3::new(-1, -8, 7), IVec3::new(-2471, 3, 1902)] {
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let other = cell + IVec3::new(dx, dy, dz);
                    assert_eq!(key(other) == key(cell), other == cell, "{cell} {other}");
                }
            }
        }
    }
}

/// history.wgsl `lf_hist_screen`.
fn screen(q: Vec4, dims: Vec2) -> Vec2 {
    Vec2::new(q.x / q.w * 0.5 + 0.5, 0.5 - q.y / q.w * 0.5) * dims
}

/// history.wgsl `lf_hist_plane` and `lf_hist_on_plane`: the offset from `p` and 1/w.
fn on_plane(prev: Mat4, p: Vec3, n: Vec3, at: Vec2, dims: Vec2) -> (Vec3, f32) {
    let q = prev * p.extend(1.);
    let u = n.cross(if n.x.abs() > 0.5 { Vec3::Y } else { Vec3::X }).normalize();
    let (t1, t2) = (u * (0.05 * q.w), n.cross(u) * (0.05 * q.w));
    let q1 = prev * (p + t1).extend(1.);
    let q2 = prev * (p + t2).extend(1.);
    let s = screen(q, dims);
    let (a, b, d) = (screen(q1, dims) - s, screen(q2, dims) - s, at - s);
    let r = Vec3::new(1. / q.w, 1. / q1.w, 1. / q2.w);
    let det = a.perp_dot(b);
    let (u, v) = (d.perp_dot(b) / det, a.perp_dot(d) / det);
    let inv = r.x + u * (r.y - r.x) + v * (r.z - r.x);
    ((t1 * (u * r.y) + t2 * (v * r.z)) / inv, inv)
}

/// The receiver a full-resolution pixel position of `cam` sees on the ground, eye-relative.
fn ground(cam: &Camera, px: Vec2, dims: Vec2) -> Option<Vec3> {
    let ndc = Vec2::new(px.x / dims.x * 2. - 1., 1. - px.y / dims.y * 2.);
    let q = cam.view_proj_rel().inverse() * Vec4::new(ndc.x, ndc.y, 0.5, 1.);
    let d = (q.truncate() / q.w).normalize();
    (d.y < -1e-4).then(|| d * (-cam.eye.y / d.y))
}

#[test]
fn light_field_link_history_reprojects_receivers_at_city_scale() {
    let dims = Vec2::new(1920., 1080.);
    let before = Camera::new(Vec3::new(4850.37, 1.7, -3920.81), 0.73, -0.18, 16. / 9.);
    for (shift, turn) in [(Vec3::ZERO, 0.), (Vec3::new(0.11, 0., -0.06), 0.01)] {
        let mut now = before;
        now.eye += shift;
        now.yaw += turn;
        let made = Made { vp: before.view_proj(), eye: before.eye, size: [960, 540, 1920, 1080] };
        assert!(made.continues(now.view_proj(), now.eye, made.size));
        let prev = made.reproject(now.eye);
        let mut seen = 0;
        for y in (0..540).step_by(17) {
            for x in (0..960).step_by(23) {
                let hp = Vec2::new(x as f32, y as f32);
                let Some(p) = ground(&now, hp * 2. + 0.5, dims) else { continue };
                if p.length() > 150. { continue; }
                let q = prev * p.extend(1.);
                let h = ((screen(q, dims) + 0.5) * 0.5).floor();
                if q.w <= 0. || h.cmplt(Vec2::ZERO).any() || h.cmpge(Vec2::new(960., 540.)).any() { continue; }
                if shift == Vec3::ZERO {
                    assert_eq!(h, hp, "a still view keeps its own pixel");
                }
                // what last frame stored there, and what the plane says it must be
                let Some(kept) = ground(&before, h * 2. + 0.5, dims) else { continue };
                let stored = kept.dot(before.forward());
                let want = 1. / on_plane(prev, p, Vec3::Y, h * 2. + 0.5, dims).1;
                assert!((stored - want).abs() <= 0.005 * want + 0.002, "{x},{y}: {stored} vs {want}");
                seen += 1;
            }
        }
        assert!(seen > 100, "{seen}");
    }
    // a cut and a new size start over
    let made = Made { vp: before.view_proj(), eye: before.eye, size: [960, 540, 1920, 1080] };
    let mut cut = before;
    cut.yaw += std::f32::consts::PI;
    assert!(!made.continues(cut.view_proj(), cut.eye, made.size));
    cut = before;
    cut.eye.x += 30.;
    assert!(!made.continues(cut.view_proj(), cut.eye, made.size));
    assert!(!made.continues(before.view_proj(), before.eye, [720, 405, 1440, 810]));
    let mut kept = Kept::default();
    assert_eq!(kept.advance(before.view_proj(), before.eye, made.size, 3).0.info[1], 0);
    assert_eq!(kept.advance(before.view_proj(), before.eye, made.size, 3).0.info[1], 1);
    kept.forget();
    assert_eq!(kept.advance(before.view_proj(), before.eye, made.size, 3).0.info[1], 0);
}

/// One kept record of the mirror: the traced point (world, in f64, only the test knows it), the
/// offset and age the shader keeps, and the view depth.
#[derive(Clone, Copy)]
struct Record {
    traced: glam::DVec3,
    off: Vec2,
    age: u32,
    depth: f32,
}

/// Shares of reused answers, and the farthest a reused answer was traced from its receiver
/// (full pixels, against the true traced point), for a camera moved by `step` each frame.
fn chain(step: impl Fn(&mut Camera, u32)) -> (f32, f32) {
    let (w, h) = (128u32, 72u32);
    let dims = Vec2::new((2 * w) as f32, (2 * h) as f32);
    let mut cam = Camera::new(Vec3::new(4850.37, 1.7, -3920.81), 0.73, -0.3, 16. / 9.);
    // the same pixels a radian as 1080p
    cam.fov_y_deg = 2. * ((cam.fov_y_deg.to_radians() / 2.).tan() * dims.y / 1080.).atan().to_degrees();
    let mut kept: Vec<Option<Record>> = Vec::new();
    let mut made: Option<Made> = None;
    let (mut reused, mut all, mut worst) = (0u32, 0u32, 0f32);
    for frame in 0..24u32 {
        let now = Made { vp: cam.view_proj(), eye: cam.eye, size: [w, h, 2 * w, 2 * h] };
        let cur = relative(now.vp);
        let mut next = vec![None; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let centre = Vec2::new(x as f32, y as f32) * 2. + 0.5;
                let Some(p) = ground(&cam, centre, dims) else { continue };
                if p.length() > 80. { continue; }
                let mut record = Record { traced: p.as_dvec3() + cam.eye.as_dvec3(), off: Vec2::ZERO, age: 0, depth: p.dot(cam.forward()) };
                if let Some(before) = made.filter(|_| !due([x, y], frame, 3)) {
                    let prev = before.reproject(cam.eye);
                    let here = screen(cur * p.extend(1.), dims);
                    let first = ((screen(prev * p.extend(1.), dims) - 0.5) * 0.5).floor();
                    let mut best = 1f32;
                    for k in 0..4u32 {
                        let at = first + Vec2::new((k & 1) as f32, (k >> 1) as f32);
                        if at.cmplt(Vec2::ZERO).any() || at.cmpge(Vec2::new(w as f32, h as f32)).any() { continue; }
                        let Some(old) = kept[at.y as usize * w as usize + at.x as usize] else { continue };
                        let c = at * 2. + 0.5;
                        let inv = on_plane(prev, p, Vec3::Y, c, dims).1;
                        if old.age >= 7 || !(inv > 0. && (old.depth - 1. / inv).abs() <= 0.005 / inv + 0.002) { continue; }
                        let traced = on_plane(prev, p, Vec3::Y, c + old.off, dims).0;
                        let off = screen(cur * (p + traced).extend(1.), dims) - here;
                        if !(off.length() <= best) { continue; }
                        best = off.length();
                        let off = if best < 0.01 { Vec2::ZERO } else { off };
                        record = Record { traced: old.traced, off, age: old.age + 1, ..record };
                    }
                }
                if record.age > 0 {
                    let truth = screen(cur * (record.traced - cam.eye.as_dvec3()).as_vec3().extend(1.), dims);
                    worst = worst.max(truth.distance(screen(cur * p.extend(1.), dims)));
                }
                // the shares once the rotation has been round
                if frame >= 8 {
                    all += 1;
                    reused += u32::from(record.age > 0);
                }
                next[(y * w + x) as usize] = Some(record);
            }
        }
        kept = next;
        made = Some(now);
        step(&mut cam, frame + 1);
    }
    (reused as f32 / all as f32, worst)
}

#[test]
fn light_field_link_history_never_reuses_an_answer_from_more_than_a_pixel_away() {
    let turn = |radians: f32| move |c: &mut Camera, _: u32| c.yaw += radians;
    let halton = |mut i: u32, base: u32| {
        let (mut f, mut r) = (1.0f32, 0.0f32);
        while i > 0 {
            f /= base as f32;
            r += f * (i % base) as f32;
            i /= base;
        }
        r
    };
    // sky.rs's sequence over the mirror's 256 x 144 pixels
    let jitter = move |c: &mut Camera, frame: u32| {
        let i = frame % 8 + 1;
        c.jitter = [(halton(i, 2) - 0.5) * 2. / 256., (halton(i, 3) - 0.5) * 2. / 144.];
    };
    let walk = |c: &mut Camera, _: u32| {
        let ahead = Vec3::new(c.forward().x, 0., c.forward().z).normalize();
        c.eye += ahead * 0.036;
    };
    let cases: [(&str, Box<dyn Fn(&mut Camera, u32)>); 6] = [
        ("still", Box::new(|_: &mut Camera, _: u32| {})),
        ("still, jittered", Box::new(jitter)),
        ("turn 0.3 px", Box::new(turn(0.3 / 935.))),
        ("turn 4 px", Box::new(turn(4. / 935.))),
        ("turn 37 px", Box::new(turn(37. / 935.))),
        ("walk 36 mm", Box::new(walk)),
    ];
    for (name, step) in cases {
        let (share, worst) = chain(step);
        eprintln!("link history, {name}: {share:.3} of records reused, traced at most {worst:.3} px away");
        assert!(worst <= 1.02, "{name}: {worst}");
        assert!(share > if name == "still" { 0.85 } else { 0.25 }, "{name}: {share}");
        // A still view's answers come from its own point only without jitter: with it they
        // come from other sub-pixel positions, which the plain feed does not use this frame.
        match name {
            "still" => assert!(worst < 0.01, "{worst}"),
            "still, jittered" => assert!(worst > 0.3, "{worst}"),
            _ => {}
        }
    }
}

const SIZE: (u32, u32) = (96, 64);

/// The feed's own cascade loop and history (cut out of the composed shader) over a ground
/// plane, with real link rays and a made-up probe grid.
fn harness(history: bool) -> String {
    let full = with_lumen_radiance_cache(true, || with_shader_features(features(true), || {
        let src = compose(true);
        if history { specialize(src) } else { src }
    }));
    let mut src = String::from(HARNESS);
    for name in ["lrc_edge", "lrc_corner", "lrc_weight", "lrc_weighted_visibility", "lf_receiver_start",
        "rc_eval_cascade", "rc_sample_irradiance"] {
        let body = &full[full.find(&format!("fn {name}(")).unwrap()..];
        src.push_str(&body[..body.find("\n}").unwrap() + 2]);
        src.push('\n');
    }
    if history {
        src.push_str(crate::wgsl!("../history.wgsl"));
    }
    let (begin, store, empty) = if history {
        ("lf_hist_begin(hp, p, n);", "lf_hist_store(hp, dot(p, look.cam_fwd.xyz));", "lf_hist_empty(hp);")
    } else {
        ("", "", "")
    };
    src + &MAIN.replace("BEGIN", begin).replace("STORE", store).replace("EMPTY", empty)
}

const HARNESS: &str = r#"enable wgpu_ray_query;
const RC_CASCADES: u32 = 3u;
struct Grid {
    origin_spacing: array<vec4f, 3>, dims_pad: array<vec4u, 3>,
    scroll_offset: array<vec4i, 3>, frame_rot: vec4f,
}
struct Probe { published: vec4f }
struct Params { inv: mat4x4f, eye: vec4f, fwd: vec4f, size: vec4u, changed: array<vec4f, 2>, count: vec4f }
struct Lf { size: vec4u }
struct Look { cam_fwd: vec4f }
struct Water { lights: vec4f, changes: array<array<vec4f, 2>, 4> }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var acc: acceleration_structure;
@group(0) @binding(2) var<storage, read_write> out_values: array<vec4f>;
var<private> lf: Lf;
var<private> look: Look;
var<private> rt_water: Water;
var<private> rc: Grid;
var<private> rc_probe_state: array<Probe, 1>;
fn rc_toroidal_coord(q: vec3i, dims: vec3u) -> vec3u { let d = vec3i(dims); return vec3u(((q % d) + d) % d); }
fn rc_probe_flat_idx(c: u32, slot: vec3u) -> u32 { return 0u; }
fn lrc_moments(c: u32, slot: vec3u, d: vec3f) -> vec4f { return vec4f(10., 100., 0., 1.); }
fn lrc_light(c: u32, slot: vec3u, d: vec3f, directional: bool) -> vec4f {
    return vec4f(vec3f(slot % vec3u(3u, 5u, 7u)) * 0.2 + 0.1, 1.);
}
fn lrc_connected(origin: vec3f, probe: vec3f) -> bool {
    let delta = probe - origin;
    let span = length(delta);
    if (span <= 1e-5) { return true; }
    var rq: ray_query;
    rayQueryInitialize(&rq, acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xffu, 1e-5, span, origin, delta / span));
    while (rayQueryProceed(&rq)) {}
    return rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE;
}
"#;

const MAIN: &str = r#"
@compute @workgroup_size(8, 8, 1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= params.size.x || id.y >= params.size.y) { return; }
    let hp = vec2i(id.xy);
    lf.size = vec4u(params.size.xy, params.size.xy * 2u);
    look.cam_fwd = params.fwd;
    rt_water.lights.w = params.count.x;
    rt_water.changes[0] = params.changed;
    for (var c = 0u; c < 3u; c++) {
        let spacing = f32(2u << c);
        rc.origin_spacing[c] = vec4f(vec3f(-4.) * spacing, spacing);
        rc.dims_pad[c] = vec4u(8u);
        rc.scroll_offset[c] = vec4i(-4);
    }
    rc.frame_rot = vec4f(params.eye.xyz, 0.);
    rc_probe_state[0].published = vec4f(0., 0., 0., 1.);
    let px = vec2f(id.xy * 2u) + 0.5;
    let ndc = vec2f(px.x / f32(lf.size.z) * 2. - 1., 1. - px.y / f32(lf.size.w) * 2.);
    let far = params.inv * vec4f(ndc, 0.5, 1.);
    let dir = normalize(far.xyz / far.w);
    let i = id.y * params.size.x + id.x;
    if (dir.y >= -1e-4) {
        EMPTY
        out_values[i] = vec4f(0.);
        return;
    }
    let p = dir * (-params.eye.y / dir.y);
    let n = vec3f(0., 1., 0.);
    BEGIN
    let e = rc_sample_irradiance(p + params.eye.xyz, n, normalize(-p));
    STORE
    out_values[i] = e;
}
"#;

#[test]
fn light_field_link_history_harness_validates() {
    validate(&harness(false), "plain harness");
    validate(&harness(true), "history harness");
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    inv: [[f32; 4]; 4],
    eye: [f32; 4],
    fwd: [f32; 4],
    size: [u32; 4],
    changed: [[f32; 4]; 2],
    count: [f32; 4],
}

/// One run of the harness: its pipeline, outputs and, with the history, its records.
struct Run<'a> {
    ctx: &'a crate::GpuContext,
    pipeline: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    out: wgpu::Buffer,
    history: Option<(wgpu::Buffer, [wgpu::Buffer; 2], Kept)>,
}

impl<'a> Run<'a> {
    fn new(ctx: &'a crate::GpuContext, history: bool) -> Self {
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("link history harness"), source: wgpu::ShaderSource::Wgsl(harness(history).into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("furnace"),
            compilation_options: Default::default(), cache: None,
        });
        let buffer = |size, usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
        let pixels = u64::from(SIZE.0 * SIZE.1);
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        Self {
            ctx,
            pipeline,
            params: buffer(std::mem::size_of::<Params>() as u64, uniform),
            out: buffer(pixels * 16, storage),
            history: history.then(|| {
                let records = [buffer(pixels * RECORD * 4, storage), buffer(pixels * RECORD * 4, storage)];
                (buffer(std::mem::size_of::<Uniform>() as u64, uniform), records, Kept::default())
            }),
        }
    }

    fn read(&self, buffer: &wgpu::Buffer) -> Vec<u32> {
        let d = &self.ctx.device;
        let staging = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.ctx.queue.submit([enc.finish()]);
        bytemuck::pod_collect_to_vec(&crate::read_mapped(self.ctx, &staging).unwrap())
    }

    /// One frame: the sampled light's bits per pixel, and the records' words.
    fn frame(&mut self, tlas: &wgpu::Tlas, cam: &Camera, changed: Option<(Vec3, Vec3)>, shift: u32) -> (Vec<u32>, Vec<u32>) {
        let d = &self.ctx.device;
        let size = [SIZE.0, SIZE.1, SIZE.0 * 2, SIZE.1 * 2];
        let (lo, hi) = changed.unwrap_or_default();
        self.ctx.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&Params {
            inv: cam.view_proj_rel().inverse().to_cols_array_2d(),
            eye: cam.eye.extend(0.).to_array(),
            fwd: cam.forward().extend(0.).to_array(),
            size,
            changed: [lo.extend(0.).to_array(), hi.extend(0.).to_array()],
            count: [f32::from(u8::from(changed.is_some())), 0., 0., 0.],
        }));
        let scene = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tlas.as_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.out.as_entire_binding() },
            ],
        });
        let mut written = None;
        let kept = self.history.as_mut().map(|(uniform, records, kept)| {
            let (u, at) = kept.advance(cam.view_proj(), cam.eye, size, shift);
            self.ctx.queue.write_buffer(uniform, 0, bytemuck::bytes_of(&u));
            written = Some(records[at].clone());
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &self.pipeline.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 7, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: records[1 - at].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: records[at].as_entire_binding() },
                ],
            })
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &scene, &[]);
            if let Some(bg) = &kept {
                pass.set_bind_group(1, bg, &[]);
            }
            pass.dispatch_workgroups(SIZE.0.div_ceil(8), SIZE.1.div_ceil(8), 1);
        }
        self.ctx.queue.submit([enc.finish()]);
        (self.read(&self.out), written.map_or_else(Vec::new, |b| self.read(&b)))
    }
}

/// A plate of two triangles, 3 m x 4 m, hung over the ground.
struct Plate {
    tlas: wgpu::Tlas,
    blas: wgpu::Blas,
}

impl Plate {
    fn new(ctx: &crate::GpuContext) -> Self {
        let d = &ctx.device;
        let c = |x: f32, z: f32| [x, 0.0f32, z];
        let verts = [c(-1.5, -2.), c(1.5, -2.), c(1.5, 2.), c(-1.5, -2.), c(1.5, 2.), c(-1.5, 2.)];
        let vb = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&verts), usage: wgpu::BufferUsages::BLAS_INPUT,
        });
        let size = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: 6, index_format: None, index_count: None,
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let flags = wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
        let update_mode = wgpu::AccelerationStructureUpdateMode::Build;
        let blas = d.create_blas(
            &wgpu::CreateBlasDescriptor { label: None, flags, update_mode },
            wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
        );
        let tlas = d.create_tlas(&wgpu::CreateTlasDescriptor { label: None, max_instances: 1, flags, update_mode });
        let mut enc = d.create_command_encoder(&Default::default());
        let entry = wgpu::BlasBuildEntry {
            blas: &blas,
            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                size: &size, vertex_buffer: &vb, first_vertex: 0, vertex_stride: 12,
                index_buffer: None, first_index: None, transform_buffer: None, transform_buffer_offset: None,
            }]),
        };
        enc.build_acceleration_structures(std::iter::once(&entry), std::iter::empty());
        ctx.queue.submit([enc.finish()]);
        Self { tlas, blas }
    }

    /// Put the plate's centre at `at`.
    fn set(&mut self, ctx: &crate::GpuContext, at: Vec3) {
        self.tlas[0] = Some(wgpu::TlasInstance::new(&self.blas,
            [1., 0., 0., at.x, 0., 1., 0., at.y, 0., 0., 1., at.z], 0, 0xff));
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.build_acceleration_structures(std::iter::empty(), std::iter::once(&self.tlas));
        ctx.queue.submit([enc.finish()]);
    }

    fn bounds(at: Vec3) -> (Vec3, Vec3) {
        (at - Vec3::new(1.5, 0.01, 2.), at + Vec3::new(1.5, 0.01, 2.))
    }
}

/// Pixels whose sampled light differs beyond rounding (the two are two compiled programs).
fn differing(a: &[u32], b: &[u32]) -> usize {
    let apart = |(&a, &b): (&u32, &u32)| !((f32::from_bits(a) - f32::from_bits(b)).abs() <= 1e-5);
    a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a.iter().zip(*b).any(apart)).count()
}

/// (pixels with a receiver, of them with a kept history, with a blocked link)
fn census(records: &[u32]) -> (usize, usize, usize) {
    let live = records.chunks(4).filter(|r| f32::from_bits(r[2]) > 0.);
    live.fold((0, 0, 0), |(n, old, blocked), r| {
        let (vis, known) = (r[0] & 0xff_ffff, r[1] & 0xff_ffff);
        (n + 1, old + usize::from(r[1] >> 25 > 0), blocked + usize::from(vis != known))
    })
}

#[test]
#[ignore = "requires a GPU with ray queries"]
fn light_field_link_history_gpu_matches_a_still_scene_and_sees_a_moved_blocker() {
    let ctx = crate::rt_scene::test_context().expect("a GPU with ray queries");
    let cam = Camera::new(Vec3::new(0., 1.7, 2.), 0., -0.35, 1.5);
    let start = Vec3::new(-1.5, 1.2, -4.);
    let moved = Vec3::new(1.5, 1.2, -4.5);
    for shift in [0, 3] {
        // whether the frame of the move says which box changed, as static edits do
        for told in [false, true] {
            let mut plate = Plate::new(&ctx);
            plate.set(&ctx, start);
            let mut plain = Run::new(&ctx, false);
            let mut kept = Run::new(&ctx, true);
            let mut records = Vec::new();
            let mut settled = Vec::new();
            for frame in 0..16 {
                let (want, _) = plain.frame(&plate.tlas, &cam, None, shift);
                let (got, r) = kept.frame(&plate.tlas, &cam, None, shift);
                assert_eq!(differing(&want, &got), 0, "still frame {frame}, shift {shift}");
                (records, settled) = (r, want);
            }
            let (pixels, old, blocked) = census(&records);
            assert!(pixels > 2000 && old * 10 >= pixels * 8 && blocked > 100, "{pixels} {old} {blocked}");

            plate.set(&ctx, moved);
            let changed = told.then(|| {
                let (a, b) = (Plate::bounds(start), Plate::bounds(moved));
                (a.0.min(b.0), a.1.max(b.1))
            });
            let mut late = Vec::new();
            for frame in 0..10 {
                let change = changed.filter(|_| frame == 0);
                let (want, _) = plain.frame(&plate.tlas, &cam, change, shift);
                let (got, _) = kept.frame(&plate.tlas, &cam, change, shift);
                if frame == 0 {
                    assert!(differing(&want, &settled) > 100, "the blocker did not change the picture");
                }
                late.push(differing(&want, &got));
            }
            eprintln!("shift {shift} told {told}: differing pixels after the move {late:?}; {pixels} receivers, {old} reused, {blocked} with a blocked link");
            assert!(late[7..].iter().all(|&n| n == 0), "{late:?}");
            if told {
                assert_eq!(late[0], 0, "{late:?}");
            } else {
                assert!(late[0] > 0, "nothing was reused: {late:?}");
            }
        }
    }
    // A step of the camera keeps most of the history.
    let mut plate = Plate::new(&ctx);
    plate.set(&ctx, start);
    let mut kept = Run::new(&ctx, true);
    kept.frame(&plate.tlas, &cam, None, 3);
    let mut step = cam;
    step.eye += Vec3::new(0.03, 0., -0.02);
    let (_, records) = kept.frame(&plate.tlas, &step, None, 3);
    let (pixels, old, _) = census(&records);
    eprintln!("after a 36 mm step: {old} of {pixels} receivers reused");
    assert!(old * 10 >= pixels * 3, "{old} of {pixels}");
    // A steady turn: no kept record may name a point more than a pixel from its receiver.
    let mut pan = cam;
    let mut kept = Run::new(&ctx, true);
    for frame in 0..12 {
        let (_, records) = kept.frame(&plate.tlas, &pan, None, 3);
        let (pixels, old, _) = census(&records);
        let far = records.chunks(4).filter(|r| {
            let [x, y] = [r[3] & 0xffff, r[3] >> 16].map(|h| half(h as u16));
            x.hypot(y) > 1.002
        }).count();
        let moved = records.chunks(4).filter(|r| r[1] >> 25 > 0 && r[3] != 0).count();
        eprintln!("pan frame {frame}: {old} of {pixels} reused, {moved} of them from beside, {far} too far");
        assert_eq!(far, 0, "frame {frame}");
        if frame > 0 {
            assert!(old * 10 >= pixels * 3 && moved > 0, "frame {frame}: {old} {moved} of {pixels}");
        }
        pan.yaw += 0.006;
    }
}

/// A half float's value.
fn half(h: u16) -> f32 {
    let (sign, e, m) = (h >> 15, (h >> 10) & 31, u32::from(h & 1023));
    let v = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1024 + m) as f32 * 2f32.powi(i32::from(e) - 25),
    };
    if sign == 1 { -v } else { v }
}

/// One read of the feed's target: its half floats, the frame's jitter and, with the history,
/// the records the frame wrote.
struct Frame {
    halves: Vec<u16>,
    /// half floats a row of the copy (padded)
    row: usize,
    jitter: [f32; 2],
    records: Vec<u32>,
}

/// A half float's place in the order of all of them, so a difference counts the steps between.
fn steps(h: u16) -> i32 {
    let m = i32::from(h & 0x7fff);
    if h & 0x8000 != 0 { -m } else { m }
}

/// Print how frame `n` of `b` differs from `a`; the values more than one step apart.
fn report(what: &str, n: usize, a: &Frame, b: &Frame, width: usize) -> usize {
    let at: Vec<usize> = (0..a.halves.len()).filter(|&i| a.halves[i] != b.halves[i]).collect();
    let far = at.iter().filter(|&&i| steps(a.halves[i]).abs_diff(steps(b.halves[i])) > 1).count();
    let most = at.iter().map(|&i| steps(a.halves[i]).abs_diff(steps(b.halves[i]))).max().unwrap_or(0);
    let value = at.iter().map(|&i| (half(a.halves[i]) - half(b.halves[i])).abs()).fold(0f32, f32::max);
    eprintln!("{what}, frame {n}: {} values differ, {far} by more than a step, at most {most} steps and {value}; jitter {:?}",
        at.len(), b.jitter);
    for &i in at.iter().take(8) {
        let (x, y) = (i % a.row / 4, i / a.row);
        let record = b.records.get(4 * (y * width + x)..4 * (y * width + x) + 4).map_or_else(String::new, |r| format!(
            "; reused {} frames, traced {:?} px away, known {:06x}, visible {:06x}",
            r[1] >> 25, [half(r[3] as u16), half((r[3] >> 16) as u16)], r[1] & 0xff_ffff, r[0] & 0xff_ffff));
        eprintln!("    pixel {x},{y} channel {}: {} against {}{record}", i % 4, half(a.halves[i]), half(b.halves[i]));
    }
    far
}

/// The real feed in a small city: the occlusion target is the same bytes with the history as
/// without it once a still view has settled. Run with the camera still in both senses (no
/// temporal anti-aliasing) and with its sub-pixel jitter, to tell the two apart.
#[test]
#[ignore = "requires a GPU with ray queries"]
fn light_field_link_history_gpu_leaves_the_feed_of_a_still_view() {
    use crate::look::LookOptions;
    use crate::scene::{GpuObject, ObjectKind, Vertex};
    use crate::{Renderer, Targets};

    fn boxed(v: &mut Vec<Vertex>, i: &mut Vec<u32>, o: &mut Vec<GpuObject>, min: Vec3, max: Vec3, kind: ObjectKind) {
        let base = v.len() as i32;
        let first = i.len() as u32;
        for k in 0..8 {
            let p = Vec3::new(if k & 1 != 0 { max.x } else { min.x }, if k & 2 != 0 { max.y } else { min.y },
                if k & 4 != 0 { max.z } else { min.z });
            v.push(Vertex { pos: p.to_array(), normal: 0, color: 0xff80_60a0 });
        }
        for f in [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
            i.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
        }
        o.push(GpuObject::new(kind, min.to_array(), max.to_array(), first, 36, base));
    }

    let ctx = crate::rt_scene::test_context().expect("a GPU with ray queries");
    let d = &ctx.device;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let opts = LookOptions { ao: true, screen_gi: true, ..LookOptions::default() };
    let f = ShaderFeatures {
        screen_gi: true, rt_gi: true, radiance_cache: true, light_field: true,
        ..ShaderFeatures::of(&opts, false, false, false)
    };
    let run = |on: bool, jitter: bool| with_lumen_radiance_cache(true, || with_requested(true, || with_shader_features(f, || {
        crate::lab::set_toggles(Some(HashMap::from([
            ("ao_chain".to_string(), "0".to_string()),
            ("lf_link_history".to_string(), u32::from(on).to_string()),
        ])));
        let (mut v, mut i, mut o) = (vec![], vec![], vec![]);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-60., -1., -60.), Vec3::new(60., 0., 60.), ObjectKind::Terrain);
        boxed(&mut v, &mut i, &mut o, Vec3::new(-6., 0., -3.), Vec3::new(-2., 9., 3.), ObjectKind::Building);
        boxed(&mut v, &mut i, &mut o, Vec3::new(2., 0., -5.), Vec3::new(7., 6., -1.), ObjectKind::Building);
        let mut r = Renderer::from_parts(&ctx, &v, &i, &o, format, 1).unwrap();
        let mut opts = opts;
        opts.sky.taa = jitter;
        r.look.set_options(d, opts);
        r.look.set_time_of_day(15.0);
        assert!(r.light_field_link_history());
        let (w, h) = (160, 90);
        let out = d.create_texture(&wgpu::TextureDescriptor {
            label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
        });
        let targets = Targets::new(d, w, h, format, 1);
        let mut frames = Vec::new();
        for n in 0..56 {
            r.update(&ctx.queue, &Camera::new(Vec3::new(0., 2., 14.), 0., -0.1, w as f32 / h as f32));
            let mut enc = d.create_command_encoder(&Default::default());
            r.encode(&mut enc, &out.create_view(&Default::default()), None, &targets.depth, None);
            ctx.queue.submit([enc.finish()]);
            if n < 40 { continue; }
            let (textures, _) = r.look.ao_chain_textures().expect("the gather's targets");
            let t = &textures[0];
            let row = (t.width() * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let buffer = d.create_buffer(&wgpu::BufferDescriptor {
                label: None, size: u64::from(row * t.height()),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
            });
            let mut enc = d.create_command_encoder(&Default::default());
            enc.copy_texture_to_buffer(t.as_image_copy(), wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            }, t.size());
            ctx.queue.submit([enc.finish()]);
            let halves = bytemuck::pod_collect_to_vec::<u8, u16>(&crate::read_mapped(&ctx, &buffer).unwrap());
            let records = if on {
                let state = r.light_field.as_ref().expect("a light field").state.lock().unwrap();
                let written = state.links.buffers.as_ref().expect("records").records[state.links.at].clone();
                let staging = d.create_buffer(&wgpu::BufferDescriptor {
                    label: None, size: written.size(),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
                });
                let mut enc = d.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(&written, 0, &staging, 0, written.size());
                ctx.queue.submit([enc.finish()]);
                bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &staging).unwrap())
            } else {
                Vec::new()
            };
            frames.push(Frame { halves, row: row as usize / 2, jitter: r.look.sky.jitter(), records });
        }
        assert!(r.light_field.as_ref().expect("a light field").frames() > 0, "the feed never ran");
        crate::lab::set_toggles(None);
        frames
    })));
    // every figure of every frame first, so that one run shows the cause
    let results = [false, true].map(|jitter| {
        let name = if jitter { "jittered" } else { "no jitter" };
        let (off, again, on) = (run(false, jitter), run(false, jitter), run(true, jitter));
        assert_eq!(off.iter().any(|f| f.jitter != [0.0; 2]), jitter, "{name}: the camera's jitter");
        let mut unsteady = 0;
        let mut apart = 0;
        for (n, ((a, b), c)) in off.iter().zip(&again).zip(&on).enumerate() {
            unsteady += report(&format!("{name}, plain against plain"), n, a, b, 80);
            unsteady += a.halves.iter().zip(&b.halves).filter(|(a, b)| a != b).count();
            apart += report(&format!("{name}, history against plain"), n, a, c, 80);
        }
        (name, unsteady, apart)
    });
    for (name, unsteady, apart) in results {
        assert_eq!(unsteady, 0, "{name}: two runs without the history differ");
        assert_eq!(apart, 0, "{name}: the occlusion target differs beyond rounding");
    }
}
