//! Cross-check the WGSL used for inland and marine water against eo-water.

use eo_render::{GpuContext, GpuOptions, read_mapped, wgpu};
use eo_water::profiles::{self, COAST, ESTUARY, LAKE, OCEAN, POND, Profile, RIVER, SILT};

fn run_kernel(code: String, steps: u32, size: u64) -> Vec<[f32; 4]> {
    let options = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options)
        .expect("a GPU adapter is required");
    let device = &ctx.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("inland water"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("check"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(steps, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    ctx.queue.submit([encoder.finish()]);
    bytemuck::pod_collect_to_vec(&read_mapped(&ctx, &read).unwrap())
}

#[test]
fn optical_mixtures_match_cpu() {
    // Fractions -1/8 to 9/8 cover pure water at both ends, clamping and
    // mixtures. The invocation ID keeps this arithmetic on the device.
    let code = profiles::wgsl_constants()
        + r#"
struct ProfileCheck { p: WP_Profile, bottom: vec3f }
@group(0) @binding(0) var<storage, read_write> results: array<ProfileCheck>;
fn measure(p: WP_Profile) -> ProfileCheck {
    return ProfileCheck(p, wp_bottom_transmission(p, 0.75, 1.0));
}
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let t = (f32(id.x) - 1.0) * 0.125;
    let i = id.x * 4u;
    results[i] = measure(wp_mix(WP_LAKE, WP_POND, t));
    results[i + 1u] = measure(wp_mix(WP_COAST, WP_ESTUARY, t));
    results[i + 2u] = measure(wp_mix(WP_OCEAN, WP_SILT, t));
    results[i + 3u] = measure(wp_mix(WP_ESTUARY, WP_RIVER, t));
}
"#;
    // Each of the six vec3f fields starts on a 16-byte boundary.
    const PAIRS: [(eo_water::dive::Water, eo_water::dive::Water); 4] = [
        (LAKE, POND),
        (COAST, ESTUARY),
        (OCEAN, SILT),
        (ESTUARY, RIVER),
    ];
    const STEPS: u32 = 11;
    let size = u64::from(STEPS) * PAIRS.len() as u64 * 6 * 16;
    let rows = run_kernel(code, STEPS, size);
    for step in 0..STEPS as usize {
        let t = (step as f64 - 1.0) / 8.0;
        for (pair, (from, to)) in PAIRS.iter().enumerate() {
            let p = Profile::from_water(from)
                .unwrap()
                .mix(Profile::from_water(to).unwrap(), t)
                .unwrap();
            let fields = [
                p.rrs,
                p.kd,
                p.a,
                p.b,
                p.bb,
                p.bottom_transmission(0.75, 1.0),
            ];
            for (field, rates) in fields.into_iter().enumerate() {
                let row = rows[(step * PAIRS.len() + pair) * fields.len() + field];
                for (channel, expected) in rates.into_iter().enumerate() {
                    let got = f64::from(row[channel]);
                    assert!(
                        (got - expected).abs() <= 1e-7 + 2e-5 * expected,
                        "pair {pair}, fraction {t}, field {field}, channel {channel}: GPU {got}, CPU {expected}"
                    );
                }
            }
        }
    }
}

/// Compare the same square of water at a few thousand metre coordinates.
/// Vary one input per sample, without a city load or a camera-dependent seed.
#[test]
fn water_waves_respond_to_fetch_wind_time_and_footprint() {
    use eo_render::look::{ShaderFeatures, sf_select, with_shader_features};

    for (wave_optics, lake_gusts) in [(false, false), (true, false), (true, true)] {
        let features = ShaderFeatures { water_waves: true, wave_optics, lake_gusts, ..ShaderFeatures::NONE };
        let shader = with_shader_features(features, || sf_select(include_str!("../src/lake_waves.wgsl")));
        if lake_gusts {
            check_lake_propagation(&shader);
        }
        check_lake_spectrum(shader);
    }
}

fn check_lake_propagation(shader: &str) {
    // A single one-metre component travels a quarter wavelength after a
    // quarter period. Turning the wind around must reverse its phase speed.
    let code = shader.to_owned() + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
fn carrier(x: f32, t: f32, wind: vec2f) -> f32 {
    let zero = vec2f(0.);
    return lake_modes(vec2f(x, 0.), zero, zero, zero, t, wind,
                      vec4f(0.), vec4f(1.), vec4f(0.)).x * 0.25;
}
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let east = vec2f(1., 0.);
    let t = 0.25 * sqrt(6.283185307 / (9.80665 + 0.0000728 * 6.283185307 * 6.283185307));
    let p = vec2f(-6850., 6065.) + vec2f(f32(id.x) * 0.31, 0.);
    let stress = lake_stress(p, 0., east);
    results[2u * id.x] = vec4f(carrier(0.25, t, east), carrier(0.25, t, -east),
                               carrier(0., 0., east.yx), carrier(0., 0., east));
    results[2u * id.x + 1u] = vec4f(stress, lake_stress(p, 3600., east));
}
"#;
    let rows = run_kernel(code, 256, 256 * 2 * 16);
    let (mut sheltered, mut gust) = (false, false);
    for pair in rows.chunks_exact(2) {
        let [east, west, across, initial] = pair[0];
        assert!(east > 0.999 && west < -0.999 && across == 0.0 && initial > 0.999);
        let [long, short, repeated_long, repeated_short] = pair[1];
        assert!(long.abs() <= 1.0 && short.abs() <= 1.0);
        assert!((long - repeated_long).abs() < 1e-4 && (short - repeated_short).abs() < 1e-4);
        sheltered |= long + 0.58 * short < -0.5;
        gust |= long + 0.58 * short > 0.65;
    }
    assert!(sheltered && gust, "the same transect should include still and wind-roughened patches");
}

fn check_lake_spectrum(shader: String) {
    let code = shader + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
fn sample_slope(p: vec2f, dt: f32, speed: f32, fetch: f32, bank: f32, px: f32) -> vec2f {
    return lake_waves(p, vec2f(px, 0), vec2f(0, px), dt, vec2f(speed, 0), fetch, bank);
}
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let p = vec2f(-6800.0, 6000.0) + vec2f(f32(id.x % 32u), f32(id.x / 32u)) * 0.171;
    let full = sample_slope(p, 0, 4, 0.88, 10, 0.003);
    let pond = sample_slope(p, 0, 4, 0.18, 10, 0.003);
    let bank = sample_slope(p, 0, 4, 0.88, 0, 0.003);
    let calm = sample_slope(p, 0, 0, 0.88, 10, 0.003);
    let far = sample_slope(p, 0, 4, 0.88, 10, 0.3);
    let next = sample_slope(p, 0.01666667, 4, 0.88, 10, 0.003);
    let wrap = sample_slope(p, 3600, 4, 0.88, 10, 0.003);
    // Exactly four full-res pixels per period. A half-resolution
    // reflection cannot resolve these crests without phase ambiguity.
    let limit = lake_modes(p, vec2f(0), vec2f(0.25, 0), vec2f(0, 0.25), 0, vec2f(1, 0),
                          vec4f(0), vec4f(1), vec4f(0.25));
    results[3u * id.x] = vec4f(length(full), length(pond), length(bank), length(calm));
    results[3u * id.x + 1u] = vec4f(length(far), length(next - full), length(wrap - full), length(next));
    results[3u * id.x + 2u] = vec4f(limit, 0, 0);
}
"#;
    let steps = 1024;
    let rows = run_kernel(code, steps, u64::from(steps) * 3 * 16);
    let mut energy = [0.0; 8];
    for row in rows.chunks_exact(3) {
        assert_eq!(row[2], [0.0; 4], "wave at the reflection sampling limit");
        for (i, x) in row[..2].iter().flatten().enumerate() {
            assert!(x.is_finite());
            energy[i] += x * x;
        }
    }
    let [lake, pond, bank, calm, far, change, wrap, next] = energy;
    assert!(lake > pond && pond > 0.0 && lake > bank && bank > 0.0);
    assert_eq!(calm, 0.0);
    assert!(lake > far && far > 0.0);
    assert!(change > 0.0 && change < lake && change < next);
    assert!(wrap < change, "hour boundary must be smoother than a frame");
}

#[test]
fn wave_optics_meters_transmitted_light_and_bounds_fish_reflections() {
    let code = include_str!("../src/underwater_meter.wgsl").to_owned()
        + include_str!("../src/ocean_life/fish_light.wgsl")
        + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) count: vec3u) {
    let one = vec3f(1.0);
    let zero = vec3f(0.0);
    if id.x == 0u {
        let surface = uw_surface_fraction(vec3f(0.1), one, vec3f(0.5));
        let share = uw_diffuse_fraction(surface, vec3f(0.1), 6.0);
        let full = uw_irradiance_meter(vec3f(0.01), one);
        let local = uw_irradiance_meter(vec3f(0.01) * share, one);
        results[0] = vec4f(surface.x, share.x, local.x / full.x, uw_irradiance_meter(zero, one).x);
        results[1] = vec4f(uw_irradiance_meter(one, vec3f(0.125, 0.5, 0.8)), uw_irradiance_meter(one, one).x);
    }
    let mu = (f32(id.x) + 0.5) / f32(count.x);
    results[2u + id.x] = vec4f(
        fish_surface_light(one, zero, one, 1.0, mu, 0.0, true, false, false).x,
        fish_surface_light(one, zero, one, 1.0, mu, 0.4, true, false, false).x,
        fish_surface_light(one, zero, one, -1.0, mu, 0.0, true, false, false).x,
        fish_surface_light(one, zero, one, -1.0, mu, 0.0, true, true, false).x);
}
"#;
    let steps = 128;
    let rows = run_kernel(code, steps, u64::from(steps + 2) * 16);
    let [surface, share, ratio, deep] = rows[0];
    let expected = 1.0 - 0.8 * (-0.6_f32).exp();
    assert!((surface - 0.2).abs() < 0.001);
    assert!((share - expected).abs() < 0.001);
    assert!((ratio - expected.powf(-0.85)).abs() < 0.001);
    let [red, green, blue, bright] = rows[1];
    assert!(red > green && green > blue && red <= 2.0 && blue >= 0.6);
    assert_eq!((bright, deep), (1.0, 32.0));

    // Integrate unit white reflectance over the outgoing hemisphere. Changing
    // the pixel footprint must redistribute the highlight without adding light.
    let mut energy = [0.0; 2];
    for (i, sample) in rows[2..].iter().enumerate() {
        let mu = (i as f32 + 0.5) / steps as f32;
        for k in 0..2 {
            energy[k] += sample[k] * std::f32::consts::TAU * mu / steps as f32;
        }
        assert_eq!(sample[2], 0.0, "sun behind opaque scales");
        assert!(sample[3] > 0.0, "sun behind a thin fin");
    }
    assert!(energy.iter().all(|e| (e - 1.0).abs() < 0.001), "{energy:?}");
    let peak = rows.last().unwrap();
    assert!(peak[0] > peak[1]);

    let port = include_str!("../src/underwater_meter.wgsl").to_owned()
        + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let t = (f32(id.x) - 1.0) / 128.0;
    results[id.x] = vec4f(uw_port_coverage(t * 0.045, 0.045, 0.0),
                          uw_port_coverage(t * 0.5, 0.5, 0.0),
                          uw_port_coverage(t, 0.5, 1.0),
                          uw_port_coverage(t * 0.5, 0.5, 0.5));
}
"#;
    let port = run_kernel(port, 131, 131 * 16);
    assert_eq!(port[0], [0.0, 0.0, 1.0, 0.5]);
    assert_eq!(port[130], [1.0; 4]);
    for pair in port.windows(2) {
        let [close, far, wet, half] = pair[1];
        assert!((close - far).abs() < 1e-6 && wet == 1.0);
        assert!((half - 0.5 * (1.0 + close)).abs() < 1e-6);
        assert!((0.0..=0.012).contains(&(close - pair[0][0])));
    }
}

#[test]
fn wave_optics_kelp_blades_keep_their_roots_and_bound_scatter() {
    let code = include_str!("../src/ocean_life/kelp_blade.wgsl").to_owned()
        + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
fn blade(a: f32, seed: f32, time: f32) -> KfBlade {
    let fan = vec2f(cos(seed), sin(seed));
    let flow = vec2f(sin(0.8*seed), 0.4*cos(0.7*seed));
    return kf_strap(a, 0.2 + 3.8 * fract(seed), fan, vec3f(0., 1., 0.), flow,
                    seed, time, fract(seed*1.7), 0.15, 1.5);
}
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let seed = f32(id.x / 16u) * 2.39996;
    let a = f32(id.x % 16u) / 15.;
    let c = blade(a, seed, 13.);
    let next = blade(a, seed, 13.5);
    let plus = blade(a + 1./1024., seed, 13.);
    let minus = blade(a - 1./1024., seed, 13.);
    let m = kf_pigment(vec3f(0.51, 0.40, 0.06), a, fract(seed));
    results[4u*id.x] = vec4f(c.offset, length(next.offset - c.offset));
    results[4u*id.x+1u] = vec4f(length(c.axis), length(c.span), dot(c.axis, c.span),
                                dot(c.axis, normalize(plus.offset - minus.offset)));
    results[4u*id.x+2u] = vec4f(m.reflection + m.transmission, m.transmission.x);
    let adjacent = blade(min(a + 1./15., 1.), seed, 13.);
    let mu = (f32(id.x)+0.5)/1024.;
    results[4u*id.x+3u] = vec4f(dot(c.span, adjacent.span), kf_forward_scatter(1.),
                                kf_forward_scatter(0.), 2.*mu*kf_forward_scatter(mu));
}
"#;
    let steps = 1024;
    let rows = run_kernel(code, steps, u64::from(steps) * 4 * 16);
    let mut moving_tips = 0;
    let mut transmitted = 0.;
    for (index, sample) in rows.chunks_exact(4).enumerate() {
        let [x, y, z, movement] = sample[0];
        let [axis, span, ortho, tangent] = sample[1];
        let [red, green, blue, through] = sample[2];
        let [aligned, forward, side, flux] = sample[3];
        assert!(aligned > 0.7, "strap rolls too far between rings at {index}");
        assert!(forward > 1. && side > 0. && side < 1., "directional transmission");
        transmitted += flux;
        assert!(sample.iter().flatten().all(|x| x.is_finite()));
        if index % 16 == 0 {
            assert_eq!([x, y, z, movement, through], [0.; 5], "float attachment");
        } else if index % 16 == 15 && movement > 0.001 {
            moving_tips += 1;
        }
        assert!((-1.5..=0.15).contains(&y), "surface and reef clearance");
        assert!((axis - 1.).abs() < 0.001 && (span - 1.).abs() < 0.001 && ortho.abs() < 0.001);
        assert!(tangent > 0.992, "blade tangent {index}: {tangent}");
        assert!(1. >= red && red > green && green > blue && blue > 0., "pigment energy");
    }
    assert!(moving_tips > 48);
    assert!((transmitted / steps as f32 - 1.).abs() < 1e-4, "transmission lobe energy");
}

#[test]
fn wave_optics_reflected_sky_and_solar_disk_are_bounded() {
    let code = include_str!("../src/sky_atmo.wgsl").to_owned() + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let t = f32(id.x) / 128.0;
    let rgb = vec3f(2.0, 3.0, 5.0);
    let limited = at_horizon_limit(rgb, t * 0.0698, 0.8);
    let grey = vec3f(1.0);
    let clear = at_day_color(grey, 0.5, 0.8, 0.0, t, true);
    let veiled = at_day_color(grey, 0.5, 0.8, 1.0, t, true);
    let dusk = at_day_color(grey, 0.5, 0.0, 0.0, t, true);
    let dark = at_horizon_limit(vec3f(0.0), t, 0.0);
    results[3u * id.x] = vec4f(limited / rgb, at_solar_roughness(0.02, 2.0 * t - 1.0));
    results[3u * id.x + 1u] = vec4f(clear, at_solar_roughness(1.0, 2.0 * t - 1.0));
    results[3u * id.x + 2u] = vec4f(abs(veiled - grey) + abs(dusk - grey), length(dark));
}
"#;
    let steps = 129;
    let rows = run_kernel(code, steps, u64::from(steps) * 3 * 16);
    let mut previous = [0.0, 1.0, 0.0];
    for (i, row) in rows.chunks_exact(3).enumerate() {
        let [r, g, b, roughness] = row[0];
        let [red, green, blue, matte] = row[1];
        assert!(row.iter().flatten().all(|x| x.is_finite()));
        assert!((r - g).abs() < 1e-5 && (r - b).abs() < 1e-5);
        assert!((0.0..=1.0).contains(&r) && r + 1e-5 >= previous[0]);
        let luma = red * 0.2126 + green * 0.7152 + blue * 0.0722;
        assert!(luma + 1e-5 >= previous[2] && luma <= 1.0 && blue > red);
        assert!(roughness > 0.02 && roughness <= previous[1] + 1e-5);
        assert_eq!(matte, 1.0);
        assert_eq!(row[2], [0.0; 4]);
        if i == 0 {
            assert!((r * (2.0 * 0.2126 + 3.0 * 0.7152 + 5.0 * 0.0722) - 1.0).abs() < 1e-5);
        }
        previous = [r, roughness, luma];
    }
    assert!((previous[0] - 1.0).abs() < 1e-5);
}

#[test]
fn wave_optics_foam_conserves_drift_and_bounds_aerated_water() {
    let code = include_str!("../src/water_foam.wgsl").to_owned()
        + "\n" + include_str!("../src/water_roller.wgsl")
        + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
fn crest(i: u32) -> vec2f {
    return vec2f(select(0.0, 1.0, i == 0u), select(0.0, 0.6, i == 127u));
}
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let t = f32(i) / 127.0;
    let zero = vec4f(0.0);
    let shore = vec2f(1.0, 0.0);
    let incoming = vec4f(0.0, 0.7, 0.0, 0.0);
    let ph = vec4f(0.0, 0.0, 0.25, 0.5);
    let drift = wf_drift(crest(i), crest((i + 127u) % 128u), crest((i + 126u) % 128u));
    let edge = sf_roller_coverage(t, 0.75, 0.0, 0.0, 0.01);
    let core = sf_roller_coverage(t, 0.75, 1.0, 1.0, 0.01);
    let far_a = sf_roller_coverage(t, 0.75, 0.0, 0.0, 2.0);
    let far_b = sf_roller_coverage(t, 0.75, 1.0, 1.0, 20.0);
    let lip = sf_swash_bubbles(zero, incoming, 0.08, shore, 1.0, t);
    let dry = sf_swash_bubbles(ph, incoming, 0.0, shore, 1.0, t);
    let calm = sf_swash_bubbles(zero, zero, 0.08, shore, 1.0, t);
    let back = sf_swash_bubbles(zero, -incoming, 0.08, shore, 1.0, t);
    let across = sf_swash_bubbles(zero, incoming, 0.08, shore.yx, 1.0, t);
    let deep = sf_swash_bubbles(ph, incoming, 0.5, shore, 1.0, t);
    let bay = sf_swash_bubbles(ph, incoming, 0.08, shore, 0.0, t);
    results[4u*i] = vec4f(drift, wf_coverage(0.2, 0.8, t, 1.0), wf_albedo(t));
    results[4u*i+1u] = vec4f(edge, core, far_a, far_b);
    results[4u*i+2u] = vec4f(lip, dry, calm, back);
    results[4u*i+3u] = vec4f(across, deep, bay, wf_coverage(t, t, 0.5, t));
}
"#;
    let rows = run_kernel(code, 128, 128 * 4 * 16);
    let mut sum = [0.0; 2];
    let mut previous = [0.0; 3];
    for (i, r) in rows.chunks_exact(4).enumerate() {
        assert!(r.iter().flatten().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        let [ocean, bay, mixed, albedo] = r[0];
        sum[0] += ocean;
        sum[1] += bay;
        assert!(ocean < 0.6 && bay < 0.36);
        assert!((0.19999..=0.80001).contains(&mixed));
        assert!((0.39999..=0.58001).contains(&albedo));
        let [edge, core, far_a, far_b] = r[1];
        assert!(edge <= far_a && far_a <= core && core <= 0.75);
        assert!((far_a - far_b).abs() < 1e-6);
        assert!(core >= previous[0] && edge >= previous[1] && albedo >= previous[2]);
        previous = [core, edge, albedo];
        let [incoming, dry, still, receding] = r[2];
        assert!(incoming > 0.3 && dry == 0.0 && still == 0.0 && receding == 0.0);
        let [alongshore, deep, sheltered, constant] = r[3];
        assert_eq!(alongshore, 0.0);
        assert!((deep - 0.475).abs() < 1e-6 && (sheltered - deep).abs() < 1e-6);
        assert!((constant - i as f32 / 127.0).abs() < 1e-6);
    }
    assert!((sum[0] - 1.0).abs() < 1e-6 && (sum[1] - 0.6).abs() < 1e-6);
    assert!(previous[0] > 0.7 && previous[1] < 0.2);
}


#[test]
fn grazing_water_keeps_its_narrow_footprint_off_axis() {
    let code = include_str!("../src/water_capillary.wgsl").to_owned() + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let angle = radians(f32(id.x) - 45.0);
    let ray = vec2f(sin(angle), cos(angle));
    let side = vec2f(cos(angle), -sin(angle));
    // Rotate a 5 cm by 2 m patch across the image. Only the final
    // sample is straight down, where the horizontal ray has no direction.
    let offset = select(ray * 120.0, vec2f(0.0), id.x == 91u);
    results[id.x] = wc_footprint(offset, side * 0.05, ray * 2.0);
}
"#;
    let rows = run_kernel(code, 92, 92 * 16);
    for [x, z, width, depth] in rows[..91].iter().copied() {
        assert!((x * x + z * z - 1.0).abs() < 1e-5);
        assert!((width - 0.05).abs() < 1e-5 && (depth - 2.0).abs() < 1e-5, "footprint {width} by {depth}");
    }
    assert!(rows[91].iter().all(|v| v.is_finite()));
}

#[test]
fn wave_optics_capillary_bands_preserve_slope_power() {
    let cut = eo_water::waves::CUT_M[eo_water::waves::CASCADES];
    let code = include_str!("../src/water_capillary.wgsl").to_owned()
        + &format!("\nconst SHORTEST: f32 = {cut:.8};\n")
        + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let pixel = f32(id.x) * 0.0001;
    let b = wc_bands(pixel, SHORTEST);
    let g = WC_GAIN * b.xy;
    results[id.x] = vec4f(b, dot(g, g) + b.z);
}
"#;
    let rows = run_kernel(code, 256, 256 * 16);
    let mut prev = [1.0, 1.0, 0.0];
    for [fast, slow, omitted, total] in rows.iter().copied() {
        assert!((total - (0.55 * 0.55 + 0.35 * 0.35)).abs() < 1e-6);
        assert!(0.0 <= fast && fast <= slow && slow <= 1.0);
        assert!(fast <= prev[0] && slow <= prev[1] && omitted >= prev[2] - 1e-6);
        prev = [fast, slow, omitted];
    }
    assert_eq!(&rows[0][..3], &[1.0, 1.0, 0.0]);
    for (index, rate) in [7.3, 3.1].into_iter().enumerate() {
        let length = cut / rate;
        assert_eq!(rows[(length * 2500.0).floor() as usize][index], 1.0);
        assert_eq!(rows[(length * 5000.0).ceil() as usize][index], 0.0);
    }
    assert_eq!(&rows[72][..2], &[0.0, 1.0]);
}

#[test]
fn wind_chop_and_reflection_filter_conserve_slope_power() {
    let code = include_str!("../src/water_capillary.wgsl").to_owned() + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) id: vec3u) {
    let t = f32(id.x) / 100.0;
    let chop = wc_cross_sea(vec2f(1, 0), vec2f(0, 1), 0.66 * t);
    let sigma = wc_reflection_spread(0.025, 0.020, 0.020 * t);
    results[id.x] = vec4f(dot(chop, chop), sigma * sigma, dot(sigma, sigma));
}
"#;
    let rows = run_kernel(code, 101, 101 * 16);
    for (i, &[power, along, across, total]) in rows.iter().enumerate() {
        assert!((power - 1.0).abs() < 1e-5, "chop loses power at {i}%");
        assert!((total - 0.025).abs() < 1e-6);
        assert!((across - (0.0025 + 0.0002 * i as f32)).abs() < 1e-6);
        assert!((along - (0.0225 - 0.0002 * i as f32)).abs() < 1e-6);
    }
}
