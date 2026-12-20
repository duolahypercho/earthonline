//! Test the regional receiver and both production ray samplers together.
use super::section;

#[test]
fn regional_water_rgb10_horizon_and_polar_wind() {
    let reflect = crate::wgsl!("../../rt_reflect.wgsl");
    let src = [
        section(reflect, "fn rr_vndf(", "fn rr_hemi_oct("),
        section(
            crate::wgsl!("../../rt_scene.wgsl"),
            "fn rt_basis(",
            "fn rt_cosine(",
        ),
        crate::wgsl!("../../lumen/reflection_math.wgsl"),
        section(
            crate::wgsl!("../ground.wgsl"),
            "fn ground_gain(",
            "struct GroundLight",
        ),
        r#"
const FS_PI = 3.141592653589793;
const GROUND_PERIOD_M = 15.;
struct Sky { wet: vec4f, wind: vec4f }
var<private> skyu: Sky;
struct Row { normal: vec4f, light: vec4f }
@group(0) @binding(0) var<storage, read_write> data: array<Row>;

fn decoded(n: vec3f, sea: bool) -> vec3f {
    return round(rr_ground_normal(n, sea) * 1023.) * (2. / 1023.) - 1.;
}

// Count both valid rays and those that cleared the facet but entered the
// water. The geometry here is exactly horizontal, independent of the waves.
fn classify(n: vec3f, l: vec3f) -> f32 {
    if (dot(l, n) < 0.001) { return 0.; }
    let above = rr_above_sea(rr_sea_up(vec2f(0.)), l);
    if (above != (l.y > 0.)) { return 2.; }
    return select(-1., 1., above);
}

@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let bits = vec3u(id.y) & vec3u(1u, 2u, 4u);
    let octant = select(vec3f(-1.), vec3f(1.), bits != vec3u(0u));
    let q = vec2f(vec2u(id.x % 16u, id.x / 16u));
    let normal = normalize(vec3f(q, 15.)) * octant;
    let sea = decoded(normal, true);
    let land = decoded(normal, false);
    // Adversarial rounding in every channel towards the other radius.
    let edge = octant / 1023.;
    let ok = rr_is_sea(sea) && !rr_is_sea(land)
        && rr_is_sea(rr_ground_normal(normal, true) * 2. - 1. + edge)
        && !rr_is_sea(normal - edge);
    let error = max(distance(normal, normalize(land)), distance(normal, normalize(sea)));

    let n = normalize(decoded(normalize(vec3f(-0.13, 1., 0.14)), true));
    let v = normalize(vec3f(1., 0.3, 0.));
    let basis = rt_basis(n);
    let uv = (q + 0.5) / 16.;
    let lumen = lr_direction(v, n, basis[0], basis[1], 0.4, uv);
    let legacy = reflect(-v, rr_vndf(v, n, 0.16, uv));
    let law = vec4f(select(0., 1., ok), error, classify(n, lumen.xyz), classify(n, legacy));

    // Across the cut even a ray falling slightly in local Y can be
    // above the tangent. The opposite ray must still be rejected.
    let up = rr_sea_up(vec2f(380., 0.));
    let grazing = normalize(vec3f(1., -0.00003, 0.));
    let visible = rr_above_sea(up, grazing) && !rr_above_sea(up, -grazing);
    skyu.wet.w = f32(id.x);
    skyu.wind = vec4f(3., 4., 0., 0.);
    let pole = vec3f(0., 0., octant.z);
    let wind = vec3f(skyu.wind.xy, 0.);
    let a = ground_waves(normal, vec3f(0.), vec3f(0.), pole, pole, wind, pole, 1.);
    let b = ground_waves(normal, vec3f(0.), vec3f(0.), pole, pole, -wind, pole, 1.);
    let weather = abs(ground_spreading(vec3f(1., 0., 0.), 5.) - 1.) + distance(a, b);
    let wet = f32(id.y) / 7.;
    let env = ground_gain(0.3, 1.2, wet, 1., 1.);
    let coarse = ground_gain(0.3, 1.2, wet, 1., 0.);
    data[id.y * 256u + id.x] = Row(law, vec4f(select(0., 1., visible), weather, env, coarse));
}
"#,
    ]
    .join("\n");
    crate::cache_visibility_test::validate(&src);
    let Some(rows) = crate::metal_energy_tests::read_grid(src, 256, 8) else {
        return;
    };
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row[0], 1., "RGB10 water identity at {i}: {row:?}");
        assert!(row[1] < 0.0018, "normal error at {i}: {row:?}");
        assert_eq!(row[4], 1., "grazing geometry at {i}: {row:?}");
        assert!(row[5] < 1e-5, "polar reversal at {i}: {row:?}");
        assert!((row[6] - 1.).abs() < 1e-5 && (row[7] - 0.3).abs() < 1e-5);
    }
    for sampler in [2, 3] {
        assert!(rows.iter().all(|r| r[sampler].abs() <= 1.));
        assert!(
            rows.iter().any(|r| r[sampler] == -1.),
            "no self hits exercised"
        );
        assert!(rows.iter().any(|r| r[sampler] == 1.), "no valid reflections");
    }
}

/// Probe immediately before the regional draw, including a cold start
/// with no depth or volume and a live cloud switch with valid TAA history.
#[test]
fn regional_water_sky_gpu_first_frame_cut_and_fallback() {
    // Keep construction, lazy target allocation and all dispatches in
    // the same shader variant, including the temporal history warmup.
    crate::look::with_shader_features(crate::look::ShaderFeatures::NONE, sample_regional_water);
}

fn sample_regional_water() {
    use crate::look::{LookGpu, LookInit};
    use crate::sky::SkyOptions;
    use wgpu::{BindingResource as Resource, BufferUsages as Usage};

    let options = crate::GpuOptions::default();
    let ctx =
        match crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().starts_with("no GPU adapter:") => {
                eprintln!("SKIP: {e}");
                return;
            }
            Err(e) => panic!("regional sky device: {e:#}"),
        };
    let d = &ctx.device;
    let q = &ctx.queue;
    let buffer = |size, usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let empty = buffer(1024, Usage::STORAGE);
    let output = buffer(32, Usage::COPY_SRC | Usage::STORAGE);
    let read = buffer(32, Usage::COPY_DST | Usage::MAP_READ);
    let (look, src) = {
        let look = LookGpu::new(
            d,
            LookInit {
                object_buf: &empty,
                group_buf: &empty,
                object_count: 1,
                compact: false,
                counts: None,
                bounded: false,
                output_format: wgpu::TextureFormat::Rgba8UnormSrgb,
                sample_count: 1,
                debug_ids: false,
                vertex_stride: 20,
            },
        );
        let mut src = crate::look::look_common_source();
        src.push_str(&crate::look::sf_select(section(
            crate::wgsl!("../../rt_reflect.wgsl"),
            "fn rr_hemi_oct(",
            "fn rr_miss_sky(",
        )));
        src.push_str(section(
            crate::wgsl!("../ground.wgsl"),
            "fn ground_sea_sky(",
            "fn ground_gain(",
        ));
        src.push_str(r#"
@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var<uniform> skyu: Sky;
@group(0) @binding(2) var ground_atmo: texture_2d<f32>;
@group(0) @binding(3) var ground_cloud: texture_2d<f32>;
@group(0) @binding(4) var ground_samp: sampler;
@group(0) @binding(5) var<storage, read_write> response: array<vec4f, 2>;
@compute @workgroup_size(1) fn sample_water() {
    let light = ground_sea_sky(vec3f(0., 1., 0.), 0.2, 1., look.hemi_sky.w);
    let analytic = lk_sky_sample(normalize(vec3f(1e-5, 1., 0.)));
    let texel = textureSampleLevel(ground_atmo, ground_samp, vec2f(0.25, 0.75), 0.);
    response[0] = vec4f(lk_luma(texel.rgb), lk_luma(light), distance(light, analytic), look.hemi_sky.w);
    // Inspect a 16x16 zenith patch. A staggered update alone can fill
    // only 16 of these texels when clouds are first enabled.
    var covered = 0.;
    let center = vec2i(textureDimensions(ground_cloud, 0)) / 2;
    for (var y = -8; y < 8; y++) {
        for (var x = -8; x < 8; x++) {
            let cloud = textureLoad(ground_cloud, center + vec2i(x, y), 0);
            covered += select(0., 1., cloud.a > 0.);
        }
    }
    response[1] = vec4f(covered, skyu.taa.y, f32(skyu.flags.x), length(skyu.wind));
}
"#);
        (look, src)
    };
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("regional water sky probe"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("sample_water"),
        compilation_options: Default::default(),
        cache: None,
    });
    let sky = &look.sky;
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: look.look_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: sky.uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: Resource::TextureView(sky.atmo_tables().0),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: Resource::TextureView(sky.cloud_refl_view()),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: Resource::Sampler(sky.linear_sampler()),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let cam = crate::camera::Camera::new(glam::Vec3::Y * 3., 0., 0., 1.);
    let frame = |hour, options: SkyOptions, regional: bool| -> [f32; 8] {
        look.set_sky_options(options);
        look.set_time_of_day(hour);
        look.update_in_region(q, &cam, 0., regional);
        let mut enc = d.create_command_encoder(&Default::default());
        look.encode_sky_lights(&mut enc, None, None, None);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&output, 0, &read, 0, 32);
        q.submit([enc.finish()]);
        bytemuck::pod_read_unaligned(&crate::read_mapped(&ctx, &read).unwrap())
    };
    let day = SkyOptions {
        atmosphere: true,
        phys_sky: true,
        ..SkyOptions::off()
    };
    let noon = frame(12., day, true);
    let morning = frame(9., day, true);
    for sample in [noon, morning] {
        assert!(
            sample.iter().all(|x| x.is_finite())
                && sample[0] > 0.
                && sample[1] > 0.
                && sample[3] > 0.,
            "{sample:?}"
        );
    }
    assert_ne!(
        noon[0], morning[0],
        "the fixed table coordinate kept the old sun"
    );
    assert!(
        noon[2] > 1e-5,
        "water never left the analytic dome: {noon:?}"
    );
    let fallback = frame(
        12.,
        SkyOptions {
            atmosphere: false,
            ..day
        },
        true,
    );
    assert!(
        fallback[1] > 0. && fallback[2] < 1e-5 && fallback[3] > 0.,
        "analytic sky: {fallback:?}"
    );
    let city = frame(12., SkyOptions { fog: true, ..day }, false);
    assert_eq!(
        city[0], morning[0],
        "SF must leave its table writes to the volume pass"
    );

    // Settle the two history resets from the clock cut without clouds.
    let fixed = SkyOptions {
        taa: true,
        weather: crate::sky::WeatherMode::Preset(eo_sky::Kind::Overcast),
        spectral_sky: true,
        ..day
    };
    look.set_sky_options(fixed);
    let hdr = look.hdr_target(32, 32);
    let depth = crate::Targets::new(d, 32, 32, crate::look::HDR_FORMAT, 1).depth;
    for _ in 0..3 {
        look.update_in_region(q, &cam, 0., true);
        let mut enc = d.create_command_encoder(&Default::default());
        look.encode_sky_lights(&mut enc, None, None, None);
        look.encode_sky_after(&mut enc, &depth, &hdr, None, None);
        q.submit([enc.finish()]);
    }
    let cloudy = frame(
        12.,
        SkyOptions {
            clouds: true,
            volumetric_clouds: true,
            cloud_sculpt: true,
            ..fixed
        },
        true,
    );
    assert!(cloudy[5] > 0., "cloud switch lost TAA history: {cloudy:?}");
    assert!(cloudy[4] > 16., "partial cloud dome: {cloudy:?}");
    let off = frame(12., SkyOptions::off(), true);
    assert_eq!(&off[6..], &[0., 0.], "stale sky flags or wind");
    assert!(off[2] < 1e-5, "legacy sky: {off:?}");
}
