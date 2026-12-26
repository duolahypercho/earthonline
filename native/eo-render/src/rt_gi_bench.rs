//! GPU timing and exactness check for rt_gi's temporal and filter stages on
//! a synthetic street (a ground plane, two facades, a box), at 1080p's half
//! resolution with the play look's shader features. Ignored by default:
//! `RT_GI_BASE=<base rt_gi.wgsl> cargo test --release -p eo-render rt_gi_bench -- --ignored --nocapture`
//! compares the file at RT_GI_BASE with this checkout's rt_gi.wgsl (read
//! from disk, so a variant needs no rebuild; RT_GI_NEW overrides it).
use super::*;
use wgpu::naga;

const W: u32 = 1920;
const H: u32 = 1080;
const HW: u32 = W / 2;
const HH: u32 = H / 2;

fn features() -> crate::look::ShaderFeatures {
    crate::look::ShaderFeatures {
        rt_gi: true,
        radiance_cache: true,
        rt_refine: true,
        underwater_gi_atten: true,
        hybrid_reflect: true,
        interior_volumes: true,
        station_patina: true,
        surface_lighting: std::env::var("RT_GI_SL").map_or(true, |v| v != "0"),
        physical_materials: std::env::var("RT_GI_SL").map_or(true, |v| v != "0"),
        drs: true,
        house_cycles_pbr: true,
        dynamic_lighting: false,
        interior_pbr: false,
        ..crate::look::ShaderFeatures::ALL
    }
}

fn compose(text: &str) -> String {
    crate::look::with_shader_features(features(), || {
        let pass = strip_screen_trace(text, true);
        let pass = format!("{}\n{}", crate::radiance_cache::sample_wgsl_at(3), pass);
        crate::rt_scene::module_source(&pass)
    })
}

struct Bind {
    group: u32,
    binding: u32,
    name: String,
    ty: wgpu::BindingType,
}

fn storage_format(f: naga::StorageFormat) -> wgpu::TextureFormat {
    match f {
        naga::StorageFormat::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
        naga::StorageFormat::Rgba32Float => wgpu::TextureFormat::Rgba32Float,
        naga::StorageFormat::Rg32Float => wgpu::TextureFormat::Rg32Float,
        naga::StorageFormat::R32Float => wgpu::TextureFormat::R32Float,
        naga::StorageFormat::Rg16Float => wgpu::TextureFormat::Rg16Float,
        naga::StorageFormat::R16Float => wgpu::TextureFormat::R16Float,
        naga::StorageFormat::R32Uint => wgpu::TextureFormat::R32Uint,
        naga::StorageFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        other => panic!("storage format {other:?}"),
    }
}

struct Reflected {
    module: naga::Module,
    info: naga::valid::ModuleInfo,
}

fn reflect_module(src: &str) -> Reflected {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    Reflected { module, info }
}

fn binds(r: &Reflected, entry: &str) -> Vec<Bind> {
    let m = &r.module;
    let ep = m.entry_points.iter().position(|e| e.name == entry).unwrap_or_else(|| panic!("no entry {entry}"));
    let fi = r.info.get_entry_point(ep);
    let mut out = vec![];
    for (h, g) in m.global_variables.iter() {
        let Some(rb) = &g.binding else { continue };
        if fi[h].is_empty() {
            continue;
        }
        let ty = match (&g.space, &m.types[g.ty].inner) {
            (naga::AddressSpace::Uniform, _) => wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            (_, naga::TypeInner::Image { class, .. }) => match class {
                naga::ImageClass::Sampled { .. } => wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                naga::ImageClass::Depth { .. } => wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                naga::ImageClass::Storage { format, .. } => wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: storage_format(*format), view_dimension: wgpu::TextureViewDimension::D2 },
                other => panic!("{:?}: {other:?}", g.name),
            },
            other => panic!("{:?}: {other:?}", g.name),
        };
        out.push(Bind { group: rb.group, binding: rb.binding, name: g.name.clone().unwrap(), ty });
    }
    out
}

fn struct_layout(r: &Reflected, name: &str) -> (usize, Vec<(String, usize)>) {
    let (_, ty) = r.module.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).expect(name);
    let naga::TypeInner::Struct { members, span } = &ty.inner else { panic!() };
    (*span as usize, members.iter().map(|m| (m.name.clone().unwrap_or_default(), m.offset as usize)).collect())
}

struct Stage {
    pipe: wgpu::ComputePipeline,
    groups: Vec<(wgpu::BindGroupLayout, Vec<(u32, String)>)>,
}

fn stage(d: &wgpu::Device, module: &wgpu::ShaderModule, r: &Reflected, entry: &str) -> Stage {
    let b = binds(r, entry);
    let top = b.iter().map(|b| b.group).max().unwrap_or(0);
    let groups: Vec<_> = (0..=top)
        .map(|g| {
            let entries: Vec<_> = b.iter().filter(|x| x.group == g).map(|x| wgpu::BindGroupLayoutEntry { binding: x.binding, visibility: wgpu::ShaderStages::COMPUTE, ty: x.ty, count: None }).collect();
            let l = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
            (l, b.iter().filter(|x| x.group == g).map(|x| (x.binding, x.name.clone())).collect())
        })
        .collect();
    let refs: Vec<Option<&wgpu::BindGroupLayout>> = groups.iter().map(|(l, _)| Some(l)).collect();
    let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &refs, immediate_size: 0 });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(entry), layout: Some(&pl), module, entry_point: Some(entry), compilation_options: Default::default(), cache: None });
    Stage { pipe, groups }
}

#[derive(Clone, Copy)]
enum Res<'a> {
    T(&'a wgpu::TextureView),
    B(&'a wgpu::Buffer),
}

fn bind_all<'a>(d: &wgpu::Device, s: &Stage, res: &dyn Fn(&str) -> Res<'a>) -> Vec<wgpu::BindGroup> {
    s.groups
        .iter()
        .map(|(l, names)| {
            let entries: Vec<_> = names
                .iter()
                .map(|(b, n)| wgpu::BindGroupEntry {
                    binding: *b,
                    resource: match res(n) {
                        Res::T(v) => wgpu::BindingResource::TextureView(v),
                        Res::B(buf) => buf.as_entire_binding(),
                    },
                })
                .collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: l, entries: &entries })
        })
        .collect()
}

const INIT: &str = r#"
struct P { inv_vp: mat4x4f, vp_rel: mat4x4f, fwd: vec4f, frame: vec4u };
@group(0) @binding(0) var<uniform> prm: P;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
fn hash(p: vec2u, f: u32) -> f32 { return f32(pcg(p.x ^ pcg(p.y ^ pcg(f)))) / 4294967296.0; }

fn ray(px: vec2f) -> vec3f {
    let uv = px / vec2f(1920., 1080.);
    let w = prm.inv_vp * vec4f(uv.x * 2. - 1., 1. - uv.y * 2., 1., 1.);
    return w.xyz / w.w;
}

// camera-relative street: ground 1.7 m below, facades at x = 6 and -8, a box.
fn hit(px: vec2f) -> vec4f {
    let d = normalize(ray(px));
    var best = vec4f(0., 1., 0., 1e9);
    if (d.y < 0.) { best = vec4f(0., 1., 0., -1.7 / d.y); }
    if (d.x > 0.) {
        let t = 6. / d.x;
        let y = d.y * t;
        if (t < best.w && y < 18.3) { best = vec4f(-1., 0., 0., t); }
    }
    if (d.x < 0.) {
        let t = -8. / d.x;
        let y = d.y * t;
        if (t < best.w && y < 10.3) { best = vec4f(1., 0., 0., t); }
    }
    let lo = vec3f(1., -1.7, -12.);
    let hi = vec3f(3., -0.3, -8.);
    let inv = 1. / d;
    let t0 = (lo) * inv;
    let t1 = (hi) * inv;
    let tn = min(t0, t1);
    let tf = max(t0, t1);
    let tin = max(max(tn.x, tn.y), tn.z);
    let tout = min(min(tf.x, tf.y), tf.z);
    if (tin > 0. && tin < tout && tin < best.w) {
        var n = vec3f(0., 0., 0.);
        if (tin == tn.x) { n.x = -sign(d.x); } else if (tin == tn.y) { n.y = -sign(d.y); } else { n.z = -sign(d.z); }
        best = vec4f(n, tin);
    }
    if (best.w > 1e8) { return vec4f(0., 0., 0., -1.); }
    return best;
}

fn ndc_z(px: vec2f, t: f32) -> f32 {
    let p = normalize(ray(px)) * t;
    let c = prm.vp_rel * vec4f(p, 1.);
    return c.z / c.w;
}

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(uv * 2. - 1., 0., 1.);
}
@fragment fn fs_depth(@builtin(position) pos: vec4f) -> @builtin(frag_depth) f32 {
    let h = hit(pos.xy);
    if (h.w < 0.) { return 0.; }
    return ndc_z(pos.xy, h.w);
}

@group(0) @binding(1) var finish_out: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn init_static(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 1920u || id.y >= 1080u) { return; }
    let h = hit(vec2f(id.xy) + 0.5);
    var r = 0.9;
    if (abs(h.x) > 0.5) { r = select(0.55, 0.95, (id.y / 37u) % 3u == 0u); }
    if (abs(h.z) > 0.5) { r = 0.5; }
    textureStore(finish_out, id.xy, vec4f(0.5, 0.5, 0.5, r));
}

@group(0) @binding(2) var cur_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var g_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var z_out: texture_storage_2d<rg32float, write>;
@compute @workgroup_size(8, 8) fn init_trace(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= 960u || id.y >= 540u) { return; }
    let px = vec2f(id.xy * 2u) + 0.5;
    let h = hit(px);
    let p = normalize(ray(px)) * h.w;
    let vd = dot(p, prm.fwd.xyz);
    if (h.w < 0. || vd >= 380.) {
        textureStore(cur_out, id.xy, vec4f(0.));
        textureStore(g_out, id.xy, vec4f(0., 1., 0., -1.));
        return;
    }
    let u = hash(id.xy, prm.frame.x);
    let v = hash(id.xy, prm.frame.x + 7919u);
    let tint = vec3f(0.9, 0.8, 0.7) + 0.2 * h.xyz;
    // a heavy-tailed one-ray estimate, a third of rays reach the sky
    var irr = tint * (-log(max(u, 1e-4))) * select(0.4, 1.3, h.y > 0.5);
    if (abs(h.x) > 0.5 && p.y > 4. && fract(p.z * 0.25) < 0.4) { irr = irr * 0.15; }
    let open = select(0., 1., v < 0.33);
    let y = dot(irr, vec3f(0.2126, 0.7152, 0.0722));
    textureStore(cur_out, id.xy, vec4f(irr, open));
    textureStore(g_out, id.xy, vec4f(h.xyz, vd));
    textureStore(z_out, id.xy, vec4f(y * (0.8 + 0.4 * v), y, 0., 0.));
}
"#;

fn tex(d: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    let usage = if format == crate::DEPTH_FORMAT {
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
    } else {
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC
    };
    d.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[] })
}

struct Cam {
    inv_vp_rel: glam::Mat4,
    vp_rel: glam::Mat4,
    vp: glam::Mat4,
    eye: glam::Vec3,
    fwd: glam::Vec3,
}

fn camera() -> Cam {
    let eye = glam::Vec3::new(0., 1.7, 0.);
    let fwd = glam::Vec3::new(0.18, -0.06, -1.).normalize();
    use glam::Vec4;
    let f = 1.0 / (30f32.to_radians()).tan();
    let proj = glam::Mat4::from_cols(Vec4::new(f * H as f32 / W as f32, 0., 0., 0.), Vec4::new(0., f, 0., 0.), Vec4::new(0., 0., 0., -1.), Vec4::new(0., 0., 0.1, 0.));
    let look_to = |e: glam::Vec3| {
        let s = fwd.cross(glam::Vec3::Y).normalize();
        let u = s.cross(fwd);
        glam::Mat4::from_cols(Vec4::new(s.x, u.x, -fwd.x, 0.), Vec4::new(s.y, u.y, -fwd.y, 0.), Vec4::new(s.z, u.z, -fwd.z, 0.), Vec4::new(-s.dot(e), -u.dot(e), fwd.dot(e), 1.))
    };
    let vp_rel = proj * look_to(glam::Vec3::ZERO);
    let vp = proj * look_to(eye);
    Cam { inv_vp_rel: vp_rel.inverse(), vp_rel, vp, eye, fwd }
}

struct Run {
    /// per stage (temporal, a-trous 0, 1, 2): GPU ms per frame
    ms: [Vec<f64>; 4],
    out: Vec<u8>,
    z: Vec<u8>,
    hist: Vec<u8>,
    moments: Vec<u8>,
}

fn read_tex(ctx: &crate::GpuContext, t: &wgpu::Texture, bpp: u32) -> Vec<u8> {
    let d = &ctx.device;
    let row = HW * bpp;
    let buf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * HH) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut enc = d.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(t.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } }, t.size());
    ctx.queue.submit([enc.finish()]);
    crate::read_mapped(ctx, &buf).unwrap()
}

fn run(ctx: &crate::GpuContext, text: &str, frames: u32) -> Run {
    let d = &ctx.device;
    let src = compose(text);
    let r = reflect_module(&src);
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("rt_gi bench"), source: wgpu::ShaderSource::Wgsl(src.clone().into()) });
    let temporal = stage(d, &module, &r, "rt_temporal");
    let atrous = stage(d, &module, &r, "rt_atrous");
    let cam = camera();

    // uniforms
    let (look_size, look_members) = struct_layout(&r, "Look");
    let mut look = vec![0u8; look_size];
    let put = |buf: &mut Vec<u8>, members: &[(String, usize)], name: &str, data: &[f32]| {
        let off = members.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("{name}")).1;
        buf[off..off + data.len() * 4].copy_from_slice(bytemuck::cast_slice(data));
    };
    put(&mut look, &look_members, "inv_view_proj", &cam.inv_vp_rel.to_cols_array());
    put(&mut look, &look_members, "ambient", &[0.05, 0.05, 0.06, 0.6]);
    put(&mut look, &look_members, "env_class", &[0.8, 0.0, 0.0, 0.0]);
    put(&mut look, &look_members, "key", &[3.0, 2.9, 2.7, 1.0]);
    let sh: [f32; 36] = [
        1.2, 1.3, 1.6, 0., 0.5, 0.55, 0.7, 0., 0.05, 0.05, 0.04, 0., 0.08, 0.07, 0.05, 0., 0.02, 0.02, 0.02, 0., 0.03, 0.03, 0.03, 0., -0.1, -0.1, -0.12, 0., 0.01, 0.01, 0.01, 0., 0.04, 0.04, 0.05, 0.,
    ];
    put(&mut look, &look_members, "sh", &sh);
    let (water_size, _) = struct_layout(&r, "RtWaterParams");
    let ubuf = |bytes: &[u8]| {
        use wgpu::util::DeviceExt;
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytes, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST })
    };
    let look_buf = ubuf(&look);
    let water_buf = ubuf(&vec![0u8; water_size]);
    let trace = |frame: u32| RtTrace {
        cam: [cam.eye.x, cam.eye.y, cam.eye.z, frame as f32],
        fwd: [cam.fwd.x, cam.fwd.y, cam.fwd.z, 220.0],
        cur_vp: cam.vp.to_cols_array_2d(),
        prev_vp: cam.vp.to_cols_array_2d(),
        prev_cam: [cam.eye.x, cam.eye.y, cam.eye.z, if frame > 0 { 1.0 } else { 0.0 }],
        prev_fwd: [cam.fwd.x, cam.fwd.y, cam.fwd.z, 0.0],
        params: [0.05, 0.002, 0.74, 24.0],
        fade: [280.0, 380.0, 32.0, 0.25],
        size: [HW, HH, W, H],
        jitter: [0.5, 0.5, 0.0, 0.0],
    };
    let trace_bufs: Vec<_> = (0..frames).map(|f| ubuf(bytemuck::bytes_of(&trace(f)))).collect();
    let step_bufs: Vec<_> = (0..3u32).map(|k| ubuf(bytemuck::cast_slice(&[1u32 << k, (k == 2) as u32, k, 0u32]))).collect();

    // targets
    use wgpu::TextureFormat as F;
    let depth = tex(d, W, H, crate::DEPTH_FORMAT);
    let finish = tex(d, W, H, F::Rgba16Float);
    let gbn = tex(d, W, H, F::Rgba16Float);
    let cur = tex(d, HW, HH, F::Rgba16Float);
    let g = [tex(d, HW, HH, F::Rgba32Float), tex(d, HW, HH, F::Rgba32Float)];
    let hist = [tex(d, HW, HH, F::Rgba16Float), tex(d, HW, HH, F::Rgba16Float)];
    let cnt = [tex(d, HW, HH, F::Rgba32Float), tex(d, HW, HH, F::Rgba32Float)];
    let ping1 = tex(d, HW, HH, F::Rgba16Float);
    let out = tex(d, HW, HH, F::Rgba16Float);
    let z_fmt = fmt_of_early(&r, "rt_atrous", "rt_out_c");
    let z = tex(d, HW, HH, z_fmt);
    let z_scratch = tex(d, HW, HH, F::Rg32Float);
    let pair = [tex(d, HW, HH, F::Rg32Float), tex(d, HW, HH, F::Rg32Float)];
    let fmt_of = |entry: &str, name: &str, fallback: F| {
        binds(&r, entry).into_iter().find(|b| b.name == name).map_or(fallback, |b| match b.ty {
            wgpu::BindingType::StorageTexture { format, .. } => format,
            _ => fallback,
        })
    };
    let sky = tex(d, HW, HH, fmt_of("rt_temporal", "rt_out_sky", F::R32Float));
    let var_fmt = fmt_of("rt_atrous", "rt_out_var", F::R32Float);
    let var = tex(d, HW, HH, var_fmt);
    let var_dummy_w = tex(d, HW, HH, var_fmt);
    let var_dummy_r = tex(d, 1, 1, F::R32Float);
    let v = |t: &wgpu::Texture| t.create_view(&Default::default());
    let (depth_v, finish_v, gbn_v, cur_v, ping1_v, out_v, z_v, sky_v, var_v, var_dw, var_dr) = (v(&depth), v(&finish), v(&gbn), v(&cur), v(&ping1), v(&out), v(&z), v(&sky), v(&var), v(&var_dummy_w), v(&var_dummy_r));
    let zs_v = v(&z_scratch);
    let z_init = if z_fmt == F::Rg32Float { &z_v } else { &zs_v };
    let g_v = [v(&g[0]), v(&g[1])];
    let hist_v = [v(&hist[0]), v(&hist[1])];
    let cnt_v = [v(&cnt[0]), v(&cnt[1])];
    let pair_v = [v(&pair[0]), v(&pair[1])];

    // synthetic scene
    let init_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("rt_gi bench init"), source: wgpu::ShaderSource::Wgsl(INIT.into()) });
    let init_r = reflect_module(INIT);
    let init_static = stage(d, &init_mod, &init_r, "init_static");
    let init_trace = stage(d, &init_mod, &init_r, "init_trace");
    let init_params = |frame: u32| {
        let mut b = vec![];
        b.extend_from_slice(bytemuck::cast_slice(&cam.inv_vp_rel.to_cols_array()));
        b.extend_from_slice(bytemuck::cast_slice(&cam.vp_rel.to_cols_array()));
        b.extend_from_slice(bytemuck::cast_slice(&[cam.fwd.x, cam.fwd.y, cam.fwd.z, 0.0]));
        b.extend_from_slice(bytemuck::cast_slice(&[frame, 0, 0, 0]));
        ubuf(&b)
    };
    let init_bufs: Vec<_> = (0..frames).map(init_params).collect();
    let dl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }] });
    let dpl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&dl)], immediate_size: 0 });
    let dpipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&dpl),
        vertex: wgpu::VertexState { module: &init_mod, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState { module: &init_mod, entry_point: Some("fs_depth"), targets: &[], compilation_options: Default::default() }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState { format: crate::DEPTH_FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let dbg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &dl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: init_bufs[0].as_entire_binding() }] });
    {
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &depth_v, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&dpipe);
            rp.set_bind_group(0, &dbg, &[]);
            rp.draw(0..3, 0..1);
        }
        let sbg = bind_all(d, &init_static, &|n| match n {
            "prm" => Res::B(&init_bufs[0]),
            "finish_out" => Res::T(&finish_v),
            o => panic!("{o}"),
        });
        let mut cp = enc.begin_compute_pass(&Default::default());
        cp.set_pipeline(&init_static.pipe);
        for (i, b) in sbg.iter().enumerate() {
            cp.set_bind_group(i as u32, b, &[]);
        }
        cp.dispatch_workgroups(W.div_ceil(8), H.div_ceil(8), 1);
        drop(cp);
        ctx.queue.submit([enc.finish()]);
    }

    let ts = ctx.device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let qs = ts.then(|| d.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 8 * frames }));
    let qbuf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 8 * 8 * frames as u64, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let qread = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 8 * 8 * frames as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let groups = (HW.div_ceil(8), HH.div_ceil(8));
    let mut last_p = 0;
    for f in 0..frames {
        let p = (f % 2) as usize;
        last_p = p;
        let tb = &trace_bufs[f as usize];
        let common = |n: &str| -> Option<Res> {
            Some(match n {
                "rt" => Res::B(tb),
                "look" => Res::B(&look_buf),
                "rt_water" => Res::B(&water_buf),
                "rt_depth" => Res::T(&depth_v),
                "rt_gb_n" => Res::T(&gbn_v),
                "rt_gb_finish" => Res::T(&finish_v),
                _ => return None,
            })
        };
        let ibg = bind_all(d, &init_trace, &|n| match n {
            "prm" => Res::B(&init_bufs[f as usize]),
            "cur_out" => Res::T(&cur_v),
            "g_out" => Res::T(&g_v[p]),
            "z_out" => Res::T(z_init),
            o => panic!("{o}"),
        });
        let tbg = bind_all(d, &temporal, &|n| {
            common(n).unwrap_or_else(|| match n {
                "rt_in_a" => Res::T(&cur_v),
                "rt_in_b" => Res::T(&g_v[p]),
                "rt_in_c" => Res::T(&g_v[1 - p]),
                "rt_in_d" => Res::T(&hist_v[1 - p]),
                "rt_in_e" => Res::T(&cnt_v[1 - p]),
                "rt_out_a" => Res::T(&hist_v[p]),
                "rt_out_b" => Res::T(&cnt_v[p]),
                "rt_out_c" => Res::T(&pair_v[p]),
                "rt_direction" => Res::T(&z_v),
                "rt_previous_direction" => Res::T(&pair_v[1 - p]),
                "rt_out_sky" => Res::T(&sky_v),
                o => panic!("temporal binding {o}"),
            })
        });
        let abg: Vec<_> = (0..3usize)
            .map(|k| {
                let src = match k {
                    0 => &hist_v[p],
                    1 => &cur_v,
                    _ => &ping1_v,
                };
                let dst = match k {
                    0 => &cur_v,
                    1 => &ping1_v,
                    _ => &out_v,
                };
                bind_all(d, &atrous, &|n| {
                    common(n).unwrap_or_else(|| match n {
                        "rt_in_a" => Res::T(src),
                        "rt_in_b" => Res::T(&g_v[p]),
                        "rt_in_c" => Res::T(&cnt_v[p]),
                        "rt_out_a" => Res::T(dst),
                        "rt_out_c" => Res::T(&z_v),
                        "rt_step" => Res::B(&step_bufs[k]),
                        "rt_direction" => Res::T(&pair_v[p]),
                        "rt_in_sky" => Res::T(&sky_v),
                        "rt_out_var" => Res::T(if k == 0 { &var_v } else { &var_dw }),
                        "rt_in_var" => Res::T(if k == 0 { &var_dr } else { &var_v }),
                        o => panic!("a-trous binding {o}"),
                    })
                })
            })
            .collect();
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&init_trace.pipe);
            for (i, b) in ibg.iter().enumerate() {
                cp.set_bind_group(i as u32, b, &[]);
            }
            cp.dispatch_workgroups(groups.0, groups.1, 1);
        }
        let mut timed = |enc: &mut wgpu::CommandEncoder, slot: u32, s: &Stage, bgs: &[wgpu::BindGroup]| {
            let tw = qs.as_ref().map(|q| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(8 * f + 2 * slot), end_of_pass_write_index: Some(8 * f + 2 * slot + 1) });
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: tw });
            cp.set_pipeline(&s.pipe);
            for (i, b) in bgs.iter().enumerate() {
                cp.set_bind_group(i as u32, b, &[]);
            }
            cp.dispatch_workgroups(groups.0, groups.1, 1);
        };
        timed(&mut enc, 0, &temporal, &tbg);
        for (k, bgs) in abg.iter().enumerate() {
            timed(&mut enc, 1 + k as u32, &atrous, bgs);
        }
        ctx.queue.submit([enc.finish()]);
        // keep the queue shallow so frames do not overlap
        let _ = d.poll(wgpu::PollType::wait_indefinitely());
    }
    let mut ms: [Vec<f64>; 4] = Default::default();
    if let Some(q) = &qs {
        let mut enc = d.create_command_encoder(&Default::default());
        enc.resolve_query_set(q, 0..8 * frames, &qbuf, 0);
        enc.copy_buffer_to_buffer(&qbuf, 0, &qread, 0, 8 * 8 * frames as u64);
        ctx.queue.submit([enc.finish()]);
        let t: Vec<u64> = bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &qread).unwrap());
        let period = ctx.queue.get_timestamp_period() as f64 * 1e-6;
        for f in 0..frames as usize {
            for s in 0..4 {
                ms[s].push(t[8 * f + 2 * s + 1].wrapping_sub(t[8 * f + 2 * s]) as f64 * period);
            }
        }
    }
    Run { ms, out: read_tex(ctx, &out, 8), z: read_tex(ctx, &z, 8), hist: read_tex(ctx, &hist[last_p], 8), moments: read_tex(ctx, &cnt[last_p], 16) }
}

fn fmt_of_early(r: &Reflected, entry: &str, name: &str) -> wgpu::TextureFormat {
    binds(r, entry).into_iter().find(|b| b.name == name).map_or(wgpu::TextureFormat::Rg32Float, |b| match b.ty {
        wgpu::BindingType::StorageTexture { format, .. } => format,
        _ => wgpu::TextureFormat::Rg32Float,
    })
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

fn f16(h: u16) -> f64 {
    let s = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f64;
    s * match e {
        0 => m * 2f64.powi(-24),
        31 => f64::INFINITY,
        _ => (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

fn diff(name: &str, a: &[u8], b: &[u8], bpc: usize) {
    let n = a.len() / bpc;
    let mut differ = 0usize;
    let mut worst = 0f64;
    for i in 0..n {
        let (x, y) = (&a[i * bpc..(i + 1) * bpc], &b[i * bpc..(i + 1) * bpc]);
        if x != y {
            differ += 1;
            let f = |s: &[u8]| if bpc == 2 { f16(u16::from_le_bytes([s[0], s[1]])) } else { f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64 };
            let (fx, fy) = (f(x), f(y));
            worst = worst.max((fx - fy).abs() / fx.abs().max(fy.abs()).max(1e-6));
        }
    }
    println!("  {name}: {differ} of {n} channels differ, worst relative {worst:.3e}");
}

#[test]
#[ignore]
fn rt_gi_bench() {
    let Ok(base_path) = std::env::var("RT_GI_BASE") else {
        eprintln!("SKIP: set RT_GI_BASE");
        return;
    };
    let base = std::fs::read_to_string(base_path).unwrap();
    let new_path = std::env::var("RT_GI_NEW").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/src/rt_gi.wgsl").into());
    let new = std::fs::read_to_string(new_path).unwrap();
    crate::rt_scene::set_wanted(true);
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIP: {e}");
            return;
        }
    };
    let frames: u32 = std::env::var("RT_GI_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(80);
    let rounds: usize = std::env::var("RT_GI_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(2);
    let mut runs: Vec<(&str, Run)> = vec![];
    for _ in 0..rounds {
        runs.push(("base", run(&ctx, &base, frames)));
        runs.push(("new", run(&ctx, &new, frames)));
        runs.push(("new", run(&ctx, &new, frames)));
        runs.push(("base", run(&ctx, &base, frames)));
    }
    let skip = (frames / 4) as usize;
    for (name, r) in &runs {
        let m: Vec<f64> = r.ms.iter().map(|v| median(&v[skip..])).collect();
        println!("{name:5} temporal {:.3}  atrous {:.3} {:.3} {:.3}  total {:.3} ms", m[0], m[1], m[2], m[3], m.iter().sum::<f64>());
    }
    let (b, n) = (&runs[0].1, &runs[1].1);
    let lit = b.out.chunks(8).filter(|c| c[..6].iter().any(|&x| x != 0)).count();
    println!("texels with a result: {lit} of {}", HW * HH);
    println!("base vs base:");
    diff("out", &b.out, &runs[3].1.out, 2);
    println!("base vs new:");
    diff("out", &b.out, &n.out, 2);
    diff("z", &b.z, &n.z, 4);
    diff("hist", &b.hist, &n.hist, 2);
    diff("moments", &b.moments, &n.moments, 4);
}
