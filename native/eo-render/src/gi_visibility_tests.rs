// A dark foreground edge against a bright background, sampled at subtexel
// offsets. Exercise both users of the previous frame: the lit fragment and
// the temporal gather. Their different invalid-history defaults are important.
mod gi_visibility {
    use super::{ShaderFeatures, with_shader_features};
    use crate::ambient_bake::{f16_bits, f16_value};
    use crate::look::{AO_FORMAT, AO_Z_FORMAT};
    use wgpu::util::{DeviceExt, TextureDataOrder};

    const POINTS: [[f32; 3]; 8] = [
        [0.375, 0.375, 2.],
        [0.625, 0.625, 20.],
        [0.4375, 0.4375, 2.],
        [0.5625, 0.5625, 20.],
        [0.625, 0.625, 2.],
        [0.375, 0.375, 20.],
        [0.3125, 0.4375, 2.],
        [0.4375, 0.3125, 2.],
    ];
    const DEPTHS: [[f32; 4]; 6] = [
        [2., 20., 20., 20.],
        [20., 2., 2., 2.],
        [2., 2.04, 20., 20.],
        [2., 2., 2., 2.],
        [2., -1., -1., -1.],
        [-1.; 4],
    ];
    const LIGHT: [[f32; 4]; 4] = [
        [0., 0., 0., 0.2],
        [1., 0.5, 0., 1.],
        [1., 0., 0.5, 1.],
        [1., 0.5, 0.5, 1.],
    ];
    const FRESH: [f32; 4] = [0., 0.125, 0.25, 0.2];

    fn function<'a>(module: &'a str, name: &str) -> &'a str {
        let start = module.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("missing {name}"));
        let body = &module[start..];
        &body[..body.find("\n}").unwrap() + 2]
    }

    // (GI visibility, stable history, optimized transport)
    const MODES: [(bool, bool, bool); 6] = [
        (false, false, false), (true, false, false),
        (false, true, false), (true, true, false),
        (false, true, true), (true, true, true),
    ];

    fn probe(enabled: bool, stable: bool, fast: bool) -> String {
        let features = ShaderFeatures {
            screen_gi: true,
            gi_visibility: enabled,
            ..ShaderFeatures::NONE
        };
        let (city, gi) = with_shader_features(features, || {
            (crate::look::city_shader_source(), crate::look::ao_shader_source())
        });
        let mut src = String::from(r#"
struct Camera {
    ao_params: vec4f, ao_vp: mat4x4f, ao_cam: vec4f, ao_fwd: vec4f, cam_pos: vec4f,
    lx: array<vec4f, 24>,
}
var<private> look: Camera;
const SF_REF_LOOKDEV = false;
@group(0) @binding(0) var lk_ao: texture_2d<f32>;
@group(0) @binding(1) var lk_ao_z: texture_2d<f32>;
@group(0) @binding(2) var lk_ao_samp: sampler;
@group(0) @binding(3) var ao_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var gi_hist: texture_2d<f32>;
@group(0) @binding(5) var gi_hist_z: texture_2d<f32>;
@group(0) @binding(6) var gi_samp: sampler;
// Nothing moves here: the movers' reprojection and short history are not under test.
var<private> ao_travel: vec3f;
var<private> gi_uv_now: vec2f;
fn gi_vel_at(uv: vec2f) -> vec2f { return vec2f(0.0); }
fn gi_is_drawn(v: vec2f) -> bool { return false; }
fn gi_ground_by_mover(world: vec3f) -> bool { return false; }
"#);
        src += &format!("fn transport_enabled(bit: u32) -> bool {{ return {stable} && bit == 1024u; }}\n");
        src += &format!("fn transport_fast() -> bool {{ return {fast}; }}\n");
        src += "fn gi_history_size() -> vec2f { return vec2f(4.0); }\n";
        for pre in ["const GI_HISTORY_WEIGHT:", "const GI_MOVER_WEIGHT:", "const GI_FILTER_PLANE_M:", "const GI_FILTER_PLANE_REL:"] {
            src += gi.lines().find(|s| s.starts_with(pre)).unwrap();
            src += "\n";
        }
        for name in ["gi_history_position", "gi_history_weights", "gi_stable_history"] {
            src += function(&gi, name);
            src += "\n";
        }
        if enabled {
            let helper = function(&city, "gi_visible_bilinear");
            assert_eq!(helper, function(&gi, "gi_visible_bilinear"));
            src += helper;
            src += "\n";
        }
        for body in [function(&city, "ao_fetch"), function(&gi, "gi_history"), function(&gi, "gi_store")] {
            src += body;
            src += "\n";
        }
        src += r#"
@compute @workgroup_size(1)
fn sample_edges(@builtin(global_invocation_id) id: vec3u) {
    look.ao_params.x = 1.;
    look.ao_fwd.z = 1.;
    look.ao_vp = mat4x4f(vec4f(1.,0.,0.,0.), vec4f(0.,1.,0.,0.),
                         vec4f(0.,0.,1.,0.), vec4f(0.,0.,0.,1.));
    let p = array("#;
        for [x, y, z] in POINTS {
            src += &format!("vec3f({x:?},{y:?},{z:?}),");
        }
        src += r#")[id.x];
    let world = vec3f(2. * p.x - 1., 1. - 2. * p.y, p.z);
    textureStore(ao_out, vec2i(i32(id.x), 0), ao_fetch(world));
    gi_store(vec2i(i32(id.x), 1), vec4f(0., 0.125, 0.25, 0.2), world);
}
"#;
        src
    }

    #[test]
    fn gi_visibility_production_fetch_and_history_validate() {
        for (enabled, stable, fast) in MODES {
            let src = probe(enabled, stable, fast);
            let module = wgpu::naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            ).validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        }
    }

    // Two planes 18 m apart. The slightly sloped sample at 2.04 m belongs
    // to the near plane. No dependency on the shader's depth threshold.
    fn reference(enabled: bool, depth: [f32; 4], [u, v, z]: [f32; 3]) -> [[f32; 4]; 2] {
        let same_plane = |i: usize| (depth[i] - z).abs() < 0.1;
        let nearest = usize::from(u >= 0.5) + 2 * usize::from(v >= 0.5);
        if !same_plane(nearest) {
            return [[0., 0., 0., 1.], FRESH];
        }
        let (x, y) = (2. * u - 0.5, 2. * v - 0.5);
        let weights = [(1. - x) * (1. - y), x * (1. - y), (1. - x) * y, x * y];
        let mut sum = [0.; 4];
        let mut total = 0.;
        for (i, w) in weights.into_iter().enumerate() {
            if !enabled || same_plane(i) {
                total += w;
                for (s, c) in sum.iter_mut().zip(LIGHT[i]) {
                    *s += w * c;
                }
            }
        }
        let color = sum.map(|x| x / total);
        let fresh = eo_look::screen_gi::HISTORY_WEIGHT as f32;
        let temporal = std::array::from_fn(|i| color[i] * (1. - fresh) + FRESH[i] * fresh);
        [color, temporal]
    }

    // A 4x4 input records full pixel centres at 0.5 and 2.5 pixels.
    // Only the 2m and 20m planes exist in the fixture.
    fn stable_reference(depth: [f32; 4], [u, v, z]: [f32; 3]) -> [f32; 4] {
        let (x, y) = (2. * u - 0.25, 2. * v - 0.25);
        let w = [(1. - x) * (1. - y), x * (1. - y), (1. - x) * y, x * y];
        let mut sum = [0.; 4];
        let mut support = 0.;
        for (i, weight) in w.into_iter().enumerate() {
            if (depth[i] - z).abs() < 0.1 {
                support += weight;
                for (s, c) in sum.iter_mut().zip(LIGHT[i]) {
                    *s += weight * c;
                }
            }
        }
        if support < 0.25 {
            return FRESH;
        }
        let fresh = eo_look::screen_gi::HISTORY_WEIGHT as f32;
        std::array::from_fn(|i| sum[i] / support * (1. - fresh) + FRESH[i] * fresh)
    }

    #[test]
    fn gi_visibility_gpu_blocked_paths_and_coloured_cavity_exchange() {
        let mut src = String::from(r#"
struct Rig { cam_fwd: vec4f }
var<private> look: Rig;
var<private> fast: bool;
var<private> depth: vec2f;
fn transport_enabled(bit: u32) -> bool { return bit == 32u; }
fn transport_fast() -> bool { return fast; }
fn gi_radiance(sp: vec2i, dims: vec2i, iv: bool, enclosure: f32) -> vec3f {
    return vec3f(0.4, 0.05, 0.);
}
fn gi_segment(px: vec2i, sp: vec2i, dims: vec2i, a: f32, b: f32) -> f32 {
    return gi_path_visibility(a, b, vec2f(1./3., 2./3.), depth, 0.001);
}
"#);
        for name in ["gi_path_visibility", "gi_donor"] {
            src += function(crate::wgsl!("surfaces_ao_gi.wgsl"), name);
            src += "\n";
        }
        src += function(crate::wgsl!("surfaces_ao_use.wgsl"), "gi_cavity_return");
        src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    look.cam_fwd.z = 1.;
    fast = id.y >= 5u;
    depth = array(vec2f(2.67, 4.), vec2f(2., 5.), vec2f(5., 3.), vec2f(0., 0.))[id.x];
    let path = gi_path_visibility(2., 8., vec2f(1./3., 2./3.), depth, 0.001);
    let incident = gi_donor(vec2i(0), vec2i(3), vec2i(4), 2., vec3f(0., 0., 8.), false, 0.);
    let albedo = vec3f(0.7, 0.5, 0.3);
    let fill = vec3f(0.03);
    let visibility = f32(id.y % 5u) / 4.;
    let exchange = gi_cavity_return(vec4f(incident, visibility), albedo, fill);
    let paid = dot(fill * exchange.a, albedo);
    let returned = dot(exchange.rgb, albedo);
    let i = 2u * (id.y * 4u + id.x);
    results[i] = exchange;
    results[i + 1u] = vec4f(path, paid, returned, visibility);
}
"#;
        let Some(samples) = super::read_grid(src, 4, 10) else { return; };
        assert_eq!(&samples[..20], &samples[20..], "blocked and open cavity energy must be unchanged");
        for (i, &[r, g, b, w, path, paid, returned, visibility]) in samples.iter().enumerate() {
            let open = matches!(i % 4, 0 | 3);
            assert_eq!(path, if open { 1. } else { 0. });
            assert!((paid - returned).abs() < 1e-6 && (0.0..=1.0).contains(&w));
            assert_eq!(b, 0.);
            if !open || visibility == 1. {
                assert_eq!([r, g, w], [0.; 3]);
                continue;
            }
            // Independent finite sum of 64 diffuse bounces. At rho <= 0.7
            // the remaining terms are smaller than the f32 tolerance.
            let series = |rho: f32| -> f32 {
                (1..=64).map(|order| ((1. - visibility) * rho).powi(order)).sum()
            };
            let expected_ratio = 0.4 * series(0.7) / (0.05 * series(0.5));
            assert!((r / g - expected_ratio).abs() < 1e-4);
        }
    }

    #[test]
    fn gi_visibility_gpu_foreground_background_and_disocclusion() {
        let opts = crate::GpuOptions::default();
        let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP GI visibility GPU readback: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let d = &ctx.device;
        let size = |width, height| wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let descriptor = |size, format, usage| wgpu::TextureDescriptor {
            label: None, size, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[],
        };
        let upload = |format, bytes: &[u8]| {
            d.create_texture_with_data(
                &ctx.queue,
                &descriptor(size(2, 2), format, wgpu::TextureUsages::TEXTURE_BINDING),
                TextureDataOrder::LayerMajor, bytes,
            ).create_view(&Default::default())
        };
        let colors = upload(AO_FORMAT, bytemuck::cast_slice(&LIGHT.map(|v| v.map(f16_bits))));
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let output_size = size(POINTS.len() as u32, 2);
        let output = d.create_texture(&descriptor(
            output_size, AO_FORMAT, wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        ));
        let target = output.create_view(&Default::default());
        let tap = |filterable| wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2, multisampled: false,
        };
        let linear = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let storage = wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly, format: AO_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let types = [tap(true), tap(false), linear, storage, tap(true), tap(false), linear];
        let entries: Vec<_> = types.into_iter().enumerate().map(|(binding, ty)| {
            wgpu::BindGroupLayoutEntry {
                binding: binding as u32, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None,
            }
        }).collect();
        let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None, entries: &entries,
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[Some(&group)], immediate_size: 0,
        });
        const PITCH: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: u64::from(PITCH) * 2 * DEPTHS.len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for (enabled, stable, fast) in MODES {
            let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("GI visibility probe"), source: wgpu::ShaderSource::Wgsl(probe(enabled, stable, fast).into()),
            });
            let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: Some(&layout), module: &shader, entry_point: Some("sample_edges"),
                compilation_options: Default::default(), cache: None,
            });
            let mut enc = d.create_command_encoder(&Default::default());
            for (j, z) in DEPTHS.iter().enumerate() {
                let depth = upload(AO_Z_FORMAT, bytemuck::cast_slice(z));
                use wgpu::BindingResource::{Sampler, TextureView};
                let taps = [
                    TextureView(&colors), TextureView(&depth), Sampler(&sampler), TextureView(&target),
                    TextureView(&colors), TextureView(&depth), Sampler(&sampler),
                ];
                let entries: Vec<_> = taps.into_iter().enumerate().map(|(i, resource)| {
                    wgpu::BindGroupEntry { binding: i as u32, resource }
                }).collect();
                let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None, layout: &group, entries: &entries,
                });
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(output_size.width, 1, 1);
                }
                enc.copy_texture_to_buffer(
                    output.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &read,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: (2 * j) as u64 * u64::from(PITCH),
                            bytes_per_row: Some(PITCH), rows_per_image: None,
                        },
                    },
                    output_size,
                );
            }
            ctx.queue.submit([enc.finish()]);
            let pixels: Vec<[u16; 4]> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            for (j, &z) in DEPTHS.iter().enumerate() {
                for (i, &point) in POINTS.iter().enumerate() {
                    let mut expected_rows = reference(enabled, z, point);
                    if stable {
                        expected_rows[1] = stable_reference(z, point);
                    }
                    for (row, expected) in expected_rows.into_iter().enumerate() {
                        let got = pixels[(2 * j + row) * (PITCH as usize / 8) + i].map(f16_value);
                        if j == 0 && i == 0 {
                            eprintln!("GI visibility={enabled} stability={stable} fast={fast} row={row}: {got:?}");
                        }
                        for c in 0..4 {
                            assert!((got[c] - expected[c]).abs() < 0.0015,
                                "GI visibility={enabled} stability={stable} fast={fast}, z={z:?}, uv/depth={point:?}, row={row}, got {got:?}, expected {expected:?}");
                        }
                    }
                }
            }
        }
    }
}
