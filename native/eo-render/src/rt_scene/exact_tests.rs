//! Cheaper ray and light work must give the same bits. Each probe runs the
//! former WGSL beside the current one over the same inputs on the GPU.

use super::{RtInteriorLight, RtInteriorParams, RtWaterParams, lamp_table, module_source};
use crate::look::{ShaderFeatures, with_shader_features};
use crate::rt_dynamic_lights::{RtDynamicLight, RtDynamicLightsGpu};
use crate::{GpuContext, GpuOptions, read_mapped};
use wgpu::util::DeviceExt;

mod near;
pub(crate) mod visibility;
mod waves;

pub(crate) fn context() -> Option<GpuContext> {
    static INIT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = INIT.lock().unwrap();
    let options = GpuOptions::default();
    let wanted = super::wanted();
    super::set_wanted(true);
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options);
    super::set_wanted(wanted);
    match ctx {
        Ok(ctx) if ctx.ray_query => Some(ctx),
        Ok(ctx) => {
            eprintln!("SKIP: {} has no inline ray queries", ctx.info.name);
            None
        }
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP: {e}");
            None
        }
        Err(e) => panic!("{e:#}"),
    }
}

/// One triangle geometry, instanced once.
pub(crate) struct Mesh {
    pub verts: Vec<[f32; 3]>,
    pub opaque: bool,
    pub custom: u32,
    pub mask: u8,
}

/// A vertical rectangle facing z, from `x0..x1`, `y0..y1`.
pub(crate) fn wall(x0: f32, x1: f32, y0: f32, y1: f32, z: f32) -> Vec<[f32; 3]> {
    vec![[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y0, z], [x1, y1, z], [x0, y1, z]]
}

pub(crate) const UNMOVED: [f32; 12] = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];

pub(crate) fn tlas(ctx: &GpuContext, meshes: &[Mesh]) -> wgpu::Tlas {
    tlas_at(ctx, meshes, &[])
}

/// `tlas` with an instance transform for each mesh `moved` names.
pub(crate) fn tlas_at(ctx: &GpuContext, meshes: &[Mesh], moved: &[(usize, [f32; 12])]) -> wgpu::Tlas {
    let d = &ctx.device;
    let flags = wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
    let update_mode = wgpu::AccelerationStructureUpdateMode::Build;
    let built: Vec<_> = meshes
        .iter()
        .map(|m| {
            let vb = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&m.verts),
                usage: wgpu::BufferUsages::BLAS_INPUT,
            });
            let size = wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: m.verts.len() as u32,
                index_format: None,
                index_count: None,
                flags: if m.opaque { wgpu::AccelerationStructureGeometryFlags::OPAQUE } else { wgpu::AccelerationStructureGeometryFlags::empty() },
            };
            let blas = d.create_blas(
                &wgpu::CreateBlasDescriptor { label: None, flags, update_mode },
                wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
            );
            (vb, size, blas)
        })
        .collect();
    let mut tlas = d.create_tlas(&wgpu::CreateTlasDescriptor { label: Some("test-tlas"), max_instances: meshes.len() as u32, flags, update_mode });
    for (i, (m, (_, _, blas))) in meshes.iter().zip(&built).enumerate() {
        let at = moved.iter().find(|(j, _)| *j == i).map_or(UNMOVED, |(_, t)| *t);
        tlas[i] = Some(wgpu::TlasInstance::new(blas, at, m.custom, m.mask));
    }
    let entries: Vec<_> = built
        .iter()
        .map(|(vb, size, blas)| wgpu::BlasBuildEntry {
            blas,
            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                size,
                vertex_buffer: vb,
                first_vertex: 0,
                vertex_stride: 12,
                index_buffer: None,
                first_index: None,
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        })
        .collect();
    let mut enc = d.create_command_encoder(&Default::default());
    enc.build_acceleration_structures(entries.iter(), std::iter::once(&tlas));
    ctx.queue.submit([enc.finish()]);
    // A device with no card behind it asks for no memory to build in, so wgpu records no
    // build and refuses the pass that traces the structure: say it is built.
    if ctx.info.backend == wgpu::Backend::Noop {
        let enc = d.create_command_encoder(&Default::default());
        // SAFETY: nothing traces on this device; the encoder records nothing else.
        unsafe { enc.mark_acceleration_structures_built([], [&tlas]) };
        ctx.queue.submit([enc.finish()]);
    }
    tlas
}

/// Seeded values in `0..1`, so a failure repeats.
pub(crate) struct Rand(pub u32);
impl Rand {
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / 16_777_216.
    }
    pub fn span(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
}

/// The named function of `src`, renamed, with each `(new, old)` text put back.
pub(crate) fn former(src: &str, name: &str, as_name: &str, edits: &[(&str, &str)]) -> String {
    let at = src.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("no {name}"));
    let end = at + src[at..].find("\n}\n").expect("function end") + 3;
    let mut body = src[at..end].replacen(&format!("fn {name}("), &format!("fn {as_name}("), 1);
    for (new, old) in edits {
        assert_eq!(body.matches(new).count(), 1, "fixture drift: {new}");
        body = body.replace(new, old);
    }
    body
}

const LANES: usize = 1024;
const WORDS: usize = 20;
const LIGHT_PROBE: &str = r#"
@group(1) @binding(0) var<storage, read> probe_in: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> probe_out: array<u32>;

fn put(at: u32, v: vec4f) {
    for (var i = 0u; i < 4u; i++) { probe_out[at + i] = bitcast<u32>(v[i]); }
}

@compute @workgroup_size(64)
fn light_probe(@builtin(global_invocation_id) id: vec3u) {
    let p = probe_in[2u * id.x].xyz;
    let n = probe_in[2u * id.x + 1u].xyz;
    let v = normalize(vec3f(0.3, 0.8, 0.5) + n);
    var hit: RtHit;
    hit.n = n;
    hit.albedo = vec3f(0.6, 0.4, 0.2);
    hit.metal = select(0., 0.7, (id.x & 1u) != 0u);
    hit.rough = 0.35;
    var spec_old = vec3f(0.);
    var spec_new = vec3f(0.);
    var spec_none = vec3f(0.);
    let a = former_lights(p, n, hit, v, &spec_old);
    let b = rt_eval_local_lights(p, n, hit, v, &spec_new);
    let c = unmatched_lights(p, n, hit, v, &spec_none);
    let at = 20u * id.x;
    put(at, a);
    put(at + 4u, b);
    put(at + 8u, vec4f(spec_old, c.w));
    put(at + 12u, vec4f(spec_new, 0.));
    // How many frame lights the grid offers this point.
    let count = min(rt_local_count[0], 1024u);
    var cursor = rt_candidates(p, count);
    var visited = 0u;
    for (var i = rt_next_light(&cursor, 0u); i < count; i = rt_next_light(&cursor, i + 1u)) { visited++; }
    probe_out[at + 16u] = visited;
    probe_out[at + 17u] = count;
    probe_out[at + 18u] = select(0u, 1u, dot(c.xyz - a.xyz, c.xyz - a.xyz) != 0.);
    probe_out[at + 19u] = 0u;
}
"#;

const OLD_LOOP: [(&str, &str); 2] = [
    ("var cursor = rt_candidates(p, frame_count);", "var cursor = rt_candidates(p, select(0u, frame_count, n_lights == frame_count));"),
    (
        "for (var i = rt_next_local(&cursor, 0u, frame_count); i < n_lights; i = rt_next_local(&cursor, i + 1u, frame_count)) {",
        "for (var i = rt_next_light(&cursor, 0u); i < n_lights; i = rt_next_light(&cursor, i + 1u)) {",
    ),
];

fn light_source(f: ShaderFeatures, gi: bool, table: bool) -> String {
    let source = |table| with_shader_features(f, || lamp_table::with(table, || module_source(&format!("const RT_PASS_GI: bool = {gi};\n{LIGHT_PROBE}"))));
    let mut src = source(table);
    let mut old = former(&src, "rt_eval_local_lights", "former_lights", &OLD_LOOP);
    if table && f.source_lighting {
        // The former lights keep the former match, which reads the list from its start.
        old = old.replace("rt_mark_practical(li, extra, &seen);", "former_mark(li, extra, &seen);");
        old.push_str(&former(&source(false), "rt_mark_practical", "former_mark", &[]));
        assert!(src.contains("fn rt_mark_practical_at("));
    }
    // Without the one-to-one match, to show the inputs reach it.
    let mut unmatched = former(&src, "rt_eval_local_lights", "unmatched_lights", &[]);
    unmatched = unmatched.replace("rt_mark_practical(li, extra, &seen);", "");
    src.push_str(&old);
    src.push_str(&unmatched);
    src
}

/// Frame lights around the origin, and interior fixtures that repeat some of
/// them exactly, so both sides of the frame/interior match run.
fn lights(r: &mut Rand) -> (Vec<RtDynamicLight>, Vec<RtInteriorLight>) {
    let interior: Vec<RtInteriorLight> = (0..64u32)
        .map(|i| {
            // Eight fixtures come twice, for the one-to-one rule.
            let i = if i >= 56 { i - 56 } else { i };
            let kind = if i % 3 == 0 { 11. } else { 4. };
            RtInteriorLight {
                pos_range: [(i % 8) as f32 * 2. - 7., 3., (i / 8) as f32 * 2. - 7., 3. + (i % 5) as f32],
                color_intensity: [1., 0.9, 0.7 + 0.005 * i as f32, 8. + i as f32],
                size_cone_kind: [0.3, -0.6, 0.2, kind],
                dir_pad: [0., -1., 0., 0.],
            }
        })
        .collect();
    let mut frame = Vec::new();
    for i in 0..900u32 {
        let kind = [0, 1, 2, 3, 4, 4, 5, 6, 9, 10, 11][i as usize % 11];
        let tube = i % 2 == 0;
        frame.push(RtDynamicLight {
            pos: [r.span(-90., 90.).round(), r.span(0.5, 7.), r.span(-90., 90.).round()],
            intensity: r.span(0., 80.),
            color: [r.span(0.1, 1.), r.span(0.1, 1.), r.span(0.1, 1.)],
            range: if i % 97 == 0 { 0. } else { r.span(1., 24.).round() },
            dir: [0., -1., 0.],
            cos_outer: if kind == 4 && tube || kind == 11 { -0.6 } else { 0.1 },
            cos_inner: 0.6,
            kind,
            size: r.span(0., 1.5),
            pad: 0.,
        });
    }
    // Frame records of interior fixtures: every third one, a few of them twice.
    for (i, a) in interior.iter().enumerate() {
        if i % 3 != 0 {
            continue;
        }
        let copy = RtDynamicLight {
            pos: [a.pos_range[0], a.pos_range[1], a.pos_range[2]],
            intensity: 5. + i as f32,
            color: [a.color_intensity[0], a.color_intensity[1], a.color_intensity[2]],
            range: a.pos_range[3],
            dir: [a.dir_pad[0], a.dir_pad[1], a.dir_pad[2]],
            cos_outer: a.size_cone_kind[1],
            cos_inner: a.size_cone_kind[2],
            kind: a.size_cone_kind[3] as u32,
            size: a.size_cone_kind[0],
            pad: 0.,
        };
        let copies = if i % 9 == 0 { 2 } else { 1 };
        for _ in 0..copies {
            frame.insert((r.next() * frame.len() as f32) as usize, copy);
        }
    }
    (frame, interior)
}

#[test]
fn interior_grid_cull_keeps_local_light_bits() {
    local_light_bits(false);
}

/// `--indoor-lamp-table`: the same bits as the match that reads the whole list.
#[test]
fn indoor_lamp_table_keeps_local_light_bits_gpu() {
    local_light_bits(true);
}

fn local_light_bits(table: bool) {
    let Some(ctx) = context() else { return };
    let d = &ctx.device;
    let base = ShaderFeatures {
        source_lighting: true,
        surface_lighting: true,
        interior_pbr: true,
        supermarket: true,
        rt_reflect: true,
        ..ShaderFeatures::NONE
    };
    let variants = [
        ("interior emitters", ShaderFeatures { rt_interior_emitters: true, ..base }, false),
        ("interior emitters, gi", ShaderFeatures { rt_interior_emitters: true, ..base }, true),
        ("fixture points", base, false),
        ("night range extension", ShaderFeatures { photoreal: true, path_trace: true, ..base }, false),
        ("no source lighting", ShaderFeatures { source_lighting: false, ..base }, false),
    ];
    let mut r = Rand(0x51f1_5e5e);
    let (frame, mut interior) = lights(&mut r);
    if table {
        let count = interior.len();
        lamp_table::fill(interior.as_mut_slice().try_into().unwrap(), count);
    }
    let cars: Vec<_> = frame[..3].iter().map(|l| RtDynamicLight { kind: 1, pos: [200., 1., 200.], ..*l }).collect();

    // Walls between lamps and receivers, so visibility differs by lamp.
    let meshes: Vec<_> = (0..12)
        .map(|i| {
            let z = -22. + 4. * i as f32;
            let x = if i % 2 == 0 { -40. } else { -2. };
            Mesh { verts: wall(x, x + 30., 0., 2.5, z + 0.37), opaque: true, custom: 0, mask: 0x7f }
        })
        .collect();
    let acc = tlas(&ctx, &meshes);

    let mut points = Vec::with_capacity(LANES * 2);
    for i in 0..LANES {
        let (mut x, mut y, mut z) = match i % 4 {
            0 | 1 => (r.span(-8.4, 8.4), r.span(0., 3.9), r.span(-8.4, 8.4)),
            2 => (r.span(-100., 100.), r.span(0., 8.), r.span(-100., 100.)),
            _ => {
                // Exactly at a light's range, and a hair inside it.
                let (pos, range) = if i % 8 == 3 {
                    let a = &interior[(i / 8) % 56];
                    ([a.pos_range[0], a.pos_range[1], a.pos_range[2]], a.pos_range[3])
                } else {
                    let l = &frame[(i * 7) % frame.len()];
                    (l.pos, l.range)
                };
                let reach = if i % 16 >= 8 { range * (1. - 1e-6) } else { range };
                let side = if i % 32 >= 16 { -reach } else { reach };
                (pos[0] + side, pos[1], pos[2])
            }
        };
        // A bin edge.
        if i % 64 == 2 {
            x = (x / 16.).round() * 16.;
            z = (z / 16.).round() * 16.;
            y = 1.;
        }
        let n = if i % 4 == 3 {
            [if i % 32 >= 16 { 1. } else { -1. }, 0., 0.]
        } else {
            let v = glam::Vec3::new(r.span(-1., 1.), r.span(-0.2, 1.), r.span(-1., 1.)).normalize();
            v.to_array()
        };
        points.push([x, y, z, 0.]);
        points.push([n[0], n[1], n[2], 0.]);
    }

    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let init = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
    let input = init(bytemuck::cast_slice(&points), storage);
    let output = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (LANES * WORDS * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: output.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // A night rig: the sun below the horizon, lamps on.
    let look = init(&vec![0u8; crate::look::LOOK_UNIFORM_BYTES], wgpu::BufferUsages::UNIFORM);
    let params = RtInteriorParams {
        origin_extent: [-8., -8., 16., 16.],
        inv_basis: [1., 0., 0., 1.],
        y_active: [0., 4., 1., f32::from(u8::from(table))],
        light_scale: [0.5, 1., 0., interior.len() as f32],
    };
    let params = init(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM);
    let fixtures = init(bytemuck::cast_slice(&interior), storage);
    let water = RtWaterParams { field: [0.; 4], sea: [0.; 4], lights: [1., 1., 1024., 0.], changes: [[[0.; 4]; 2]; 4], lamps: [1., 0., 0., 0.], openings_n: [0.; 4], openings: Default::default() };
    let water = init(bytemuck::bytes_of(&water), wgpu::BufferUsages::UNIFORM);
    let sky = init(bytemuck::cast_slice(&frame), storage);
    let sky_count = init(bytemuck::bytes_of(&(frame.len() as u32)), storage);
    let merge = RtDynamicLightsGpu::new(d, &sky, &sky_count);
    let mut enc = d.create_command_encoder(&Default::default());
    merge.encode(&ctx.queue, &mut enc, &cars, None);
    ctx.queue.submit([enc.finish()]);

    for (name, f, gi) in variants {
        let source = light_source(f, gi, table);
        assert_eq!(
            source.contains("direction_length_squared >= 0.98"),
            f.rt_interior_emitters,
            "{name}: emitter lines not selected"
        );
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name), layout: None, module: &module, entry_point: Some("light_probe"),
            compilation_options: Default::default(), cache: None,
        });
        let mut entries = vec![
            // (every variant's lamps read `lights_out`)
            wgpu::BindGroupEntry { binding: 0, resource: look.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: acc.as_binding() },
            wgpu::BindGroupEntry { binding: 15, resource: water.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 16, resource: merge.merged_lights.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 17, resource: merge.merged_count.as_entire_binding() },
        ];
        // The layout holds only what the variant reads.
        if f.source_lighting {
            entries.push(wgpu::BindGroupEntry { binding: 7, resource: params.as_entire_binding() });
            entries.push(wgpu::BindGroupEntry { binding: 8, resource: fixtures.as_entire_binding() });
        }
        let scene = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
        let io = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipe.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &scene, &[]);
            pass.set_bind_group(1, &io, &[]);
            pass.dispatch_workgroups(LANES as u32 / 64, 1, 1);
        }
        enc.copy_buffer_to_buffer(&output, 0, &staging, 0, output.size());
        ctx.queue.submit([enc.finish()]);
        let data = read_mapped(&ctx, &staging).unwrap();
        let words: &[u32] = bytemuck::cast_slice(&data);
        let (mut lit, mut culled, mut metal, mut matched) = (0, 0, 0, 0);
        for (i, w) in words.chunks_exact(WORDS).enumerate() {
            assert_eq!(w[0..4], w[4..8], "{name}: lane {i} at {:?} diffuse", points[2 * i]);
            assert_eq!(w[8..11], w[12..15], "{name}: lane {i} at {:?} specular", points[2 * i]);
            lit += u32::from(f32::from_bits(w[3]) > 0.);
            culled += u32::from(w[16] < w[17]);
            metal += u32::from(w[8..11].iter().any(|&b| f32::from_bits(b) != 0.));
            matched += w[18];
        }
        eprintln!("{name}: {lit} lit, {culled} culled by the grid, {metal} specular, {matched} changed by the fixture match");
        assert!(lit > 200 && culled > 900, "{name}: inputs too weak");
        if f.source_lighting {
            assert!(metal > 50 && matched > 20, "{name}: inputs too weak");
        }
    }
}
