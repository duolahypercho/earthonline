use super::*;
use crate::look::{ShaderFeatures, with_shader_features};
use wgpu::naga;
use crate::people_hero::f32_to_f16_bits as half;

#[test]
fn lumen_haze_observation_requires_current_grid_light_and_transmission() {
    let mut activity = Activity::default();
    for (requested, filled, integrated) in [
        (true, false, true),
        (true, true, false),
        (false, true, true),
    ] {
        activity.record(requested, filled, integrated);
        let report = observe_volume(activity, [2, 1, 2], || panic!("stale grid read")).unwrap();
        assert_eq!(report["state"], "unavailable");
        assert_eq!(report["reason"], activity.last.unwrap());
    }
    activity.record(true, true, true);
    let cells = [
        [0., 0., 0., 1.],
        [1., 0., 0., 1.],
        [0., 0., 0., 0.75],
        [0.5, 0.25, 0., 0.5],
    ];
    let read = |cells: [[f32; 4]; 4]| {
        let bytes = cells.map(|c| c.map(half));
        observe_volume(activity, [2, 1, 2], || {
            Some(bytemuck::cast_slice(&bytes).to_vec())
        })
    };
    let report = read(cells).unwrap();
    assert_eq!(report["cells"], 4);
    assert_eq!(report["lit"], 2);
    assert_eq!(report["attenuated"], 2);
    assert_eq!(report["lit_and_attenuated"], 1);
    assert_eq!(report["sample"]["cell"], serde_json::json!([1, 0, 1]));
    assert_eq!(report["sample"]["transmission"], 0.5);
    assert_eq!(
        report["sample"]["linear_rgb"],
        serde_json::json!([0.5, 0.25, 0.])
    );
    assert!(observe_volume(activity, [2, 1, 2], || None).is_err());
    assert!(observe_volume(activity, [2, 1, 2], || Some(vec![0; 31])).is_err());
    for invalid in [1.5, -0.1, f32::INFINITY] {
        let mut bad = cells;
        bad[1][3] = invalid;
        assert!(read(bad).is_err());
    }
}

#[test]
fn lumen_haze_names_missing_hit_cells_then_clears_the_reason_on_recovery() {
    let mut activity = Activity::default();
    let reason = missing_grid_reason(true, true, false, true);
    assert_eq!(reason, "requires --lumen-hit-cache");
    activity.record_feed(true, Err(reason), true);
    let report = observe_volume(activity, [1; 3], || panic!("no previous fog read")).unwrap();
    assert_eq!(report["reason"], reason);
    with_launched(true, || {
        assert_eq!(status_from(|| activity)["fallback_reason"], reason);
        activity.record_feed(true, Ok(()), true);
        assert_eq!(status_from(|| activity)["active"], true);
        assert!(status_from(|| activity)["fallback_reason"].is_null());
    });
    activity.record_feed(false, Err(reason), true);
    assert_eq!(activity.last, Some("disabled"));
    assert_eq!((activity.frames, activity.without), (1, 1));
    assert_eq!(missing_grid_reason(true, true, true, true), "no_current_light_field_grids");
}

#[test]
fn lumen_haze_current_volume_is_per_renderer_and_requires_integration() {
    let mut street = Activity::default();
    let mut water = Activity::default();
    street.record(true, true, true);
    water.record(true, false, true);
    assert_eq!(street.last, Some("active"));
    assert_eq!(water.last, Some("no_current_light_field_grids"));
    assert_eq!(water.frames, 0);
    with_launched(true, || {
        assert_eq!(status_from(|| street)["active"], true);
        assert_eq!(status_from(|| water)["fallback_reason"], "no_current_light_field_grids");
    });
    street.record(true, true, false);
    assert_eq!(street.last, Some("fog_pass_skipped"));
    street.record(true, false, true);
    assert_eq!(street.last, Some("no_current_light_field_grids"));
    street.record(false, true, true);
    assert_eq!(street.last, Some("disabled"));
    assert_eq!((street.frames, street.without, street.skipped), (1, 1, 1));
    assert_eq!(water.without, 1);
}

fn validate(label: &str, text: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(text)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(text)));
    module
}

/// The features the play look's traced light is made with.
fn play() -> ShaderFeatures {
    ShaderFeatures { rt_shadows: true, rt_gi: true, light_field: true, radiance_cache: true, ..ShaderFeatures::ALL }
}

#[test]
fn off_until_named_and_the_last_switch_wins() {
    let [on, off] = SWITCHES;
    assert!(!requested(&["eo-app", "--lumen"]) && requested(&[off, on]) && !requested(&[on, off]));
    assert!(accepts(on) && accepts(off) && !accepts("--lumen"));
    assert!(!launched() && !wanted() && status_from(|| panic!("disabled haze read fog stats")).is_null());
    assert!(with_launched(true, wanted));
}

/// Without the switch both texts are the files' own.
#[test]
fn off_leaves_the_shaders_as_they_were() {
    for text in [crate::wgsl!("../lit_fog.wgsl"), crate::wgsl!("../sky_resolve.wgsl")] {
        assert_eq!(fog(text.to_string()), text);
        assert_eq!(resolve(text.to_string()), text);
    }
    assert!(!crate::lit_fog::shader_source().contains("lhz"));
}

#[test]
fn every_form_validates() {
    with_launched(true, || {
        for f in [ShaderFeatures::NONE, ShaderFeatures::ALL, play(), ShaderFeatures { glass_reproject: true, tsr: true, ..play() }] {
            with_shader_features(f, || {
                let m = validate("lit fog", &crate::lit_fog::shader_source());
                assert_eq!(m.entry_points.len(), 5);
                validate("resolve", &crate::sky::resolve_source(&crate::look::look_common_source()));
            });
        }
        with_shader_features(play(), || {
            let m = validate("light", &light_source());
            assert_eq!(m.entry_points[0].name, "lhz_light");
        });
    });
}

/// With the haze off for a frame (the toggle, or no grids) each line the switch touched comes to
/// what it was: no street haze, no traced light, nothing taken from the scene.
#[test]
fn a_frame_without_it_is_the_old_sum() {
    with_launched(true, || {
        let s = crate::lit_fog::shader_source();
        assert!(s.contains("if (!lhz_on() || skyu.atmo2.x <= .5) { return 0.; }"));
        assert!(s.contains("lf_sun_scatter(p, z, -to_eye, di.x, di.y, di.z);\n        if (lhz_on())"));
        assert!(s.contains("select(1.0, exp(-street), lhz_on())"));
        assert!(s.contains("if (lhz_grains <= 0.) { return drops; }") && s.contains("const LHZ_G: f32 = 0.75;"));
        let r = crate::sky::resolve_source("");
        assert!(r.contains("c = c * lhz_keep + lit;") && r.contains("return vec4f(0., 0., 0., 1.);"));
        assert!(r.contains("select(lhz_air.a, 1.0, lhz_air.a > 0.9998)") && !r.contains("lhz_air.a >= 1.0"));
        assert_eq!(r.matches("textureSampleLevel(rs_lit_fog_vol").count(), 4);
    });
}

/// Whatever else the resolve compares or adds up with the pixel stands behind the same haze: no use
/// of the fog's light, nor of the neighbours, is left without it.
#[test]
fn the_neighbours_stand_behind_the_haze_too() {
    let raw = crate::wgsl!("../sky_resolve.wgsl");
    let uses = |s: &str| s.matches("rs_tm(sn_rgb").count();
    assert_eq!((uses(raw), raw.matches("rs_tm(sn_rgb + lit + ").count()), (3, 3));
    with_launched(true, || {
        let s = resolve(raw.to_string());
        assert_eq!((uses(&s), s.matches("rs_tm(sn_rgb * lhz_keep + lit + ").count()), (3, 3));
        assert!(s.contains("lhz_bare * lhz_keep + lit - c_before_fullres * lhz_keep, lit, "));
        assert!(s.contains("vec3<f32>(0.0)) * lhz_keep + chroma_delta + fullres_add;"));
        assert!(!s.contains("c - c_before_fullres"));
    });
}

/// The haze takes no light from the sky (`rs_lhz_sky`): the pixel is at least as bright as before,
/// brighter where the haze's own light is more than it hides, by night by all of the lamps' light,
/// and a broken pixel stays the resolve's.
#[test]
fn the_sky_is_never_darker_behind_the_haze() {
    let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let sky = |c: [f32; 3], lit: [f32; 3], keep: f32, day: f32| {
        let l = luma(c);
        let owed = (l * (1.0 - keep) - luma(lit) * day).max(0.0) / l;
        std::array::from_fn::<f32, 3, _>(|i| c[i] * keep + lit[i] + c[i] * owed)
    };
    let blue = [0.3, 0.5, 0.9];
    for keep in [0.98, 0.8, 0.5] {
        for k in [0.0, 0.05, 0.4, 3.0] {
            let lit = [0.5 * k, 0.45 * k, 0.4 * k];
            let (got, plain) = (luma(sky(blue, lit, keep, 1.0)), luma(blue) * keep + luma(lit));
            assert!((got - plain.max(luma(blue))).abs() < 1e-5, "{keep} {k}: {got}");
            assert!((luma(sky(blue, lit, keep, 0.0)) - luma(blue) - luma(lit)).abs() < 1e-5);
        }
    }
    let grey = sky(blue, [0.05; 3], 0.8, 1.0);
    assert!(grey[0] / grey[2] > blue[0] / blue[2], "haze takes some of the blue");
    with_launched(true, || {
        let s = crate::sky::resolve_source("");
        assert!(s.contains("return lit + c * (max(sky * (1. - keep) - lk_luma(lit) * day, 0.) / sky);"));
        assert!(s.contains("if (d <= 0.0 && lhz_keep < 1.0) { lit = rs_lhz_sky(c, lit, lhz_keep); }"));
        assert!(s.contains("if (!(sky > 0. && sky < 1e9)) { return lit; }"));
    });
}

/// The four taps' weights at every place over a column add up to 1 only up to rounding: a volume of
/// ones must not read as haze (`lhz_keep`), and the first half float under 1 must.
#[test]
fn a_volume_of_ones_reads_as_no_haze() {
    let sums = (0..4096).map(|i| {
        let f = i as f32 / 4096.0;
        let (f2, f3) = (f * f, f * f * f);
        let g0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0 + (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
        let g1 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0 + f3 / 6.0;
        g0 * g0 + g1 * g0 + g0 * g1 + g1 * g1
    });
    let least = sums.fold(f32::MAX, f32::min);
    assert!(least < 1.0 && least > 0.9998, "{least}");
    assert!(f32::from_bits(0x3f7f_e000) < 0.9998); // half float 0x3bff
}

#[test]
fn the_volume_is_small() {
    assert_eq!(dims([160, 90, 64]), [80, 45, 32]);
    assert_eq!(dims([240, 135, 96]), [120, 68, 48]);
    assert_eq!(bytes([160, 90, 64]), 80 * 45 * 32 * 8 + 32); // 0.9 MB
}

/// The shader's haze in a weather is eo-sky's: the same two ends, the same way between them.
#[test]
fn the_haze_follows_the_weather() {
    let [clear, mist, thick] = extinction();
    assert!((clear - 0.080e-3).abs() < 1e-9 && (mist * 1e3 - 0.5297).abs() < 1e-3, "{clear} {mist}");
    // (the pictures of r45 at a `lumen_haze_density` of 293 per cent are within 1 % of this one)
    assert!((thick / mist - 2.912).abs() < 0.001, "{thick}");
    use eo_sky::lit_fog::{MIST_LAMP_HAZE, NO_THICK_MIST_RAIN_MM_H, THIN_MIST_LAMP_HAZE, street_haze_ext_per_km};
    use eo_sky::weather::{CLEAR, DAMP, DRIZZLE, FOG, MARINE, OVERCAST};
    for (w, rain) in [(CLEAR, 0.0), (OVERCAST, 0.0), (DAMP, 0.0), (MARINE, 0.0), (MARINE, 0.2), (DRIZZLE, 0.5), (FOG, 0.0)] {
        let (l, one, thin) = (w.lamp_haze as f32, MIST_LAMP_HAZE as f32, THIN_MIST_LAMP_HAZE as f32);
        let dry = (1.0 - rain as f32 / NO_THICK_MIST_RAIN_MM_H as f32).clamp(0.0, 1.0);
        let (m, t) = (((l - 1.0) / (one - 1.0)).clamp(0.0, 1.0), ((l - thin) / (one - thin)).clamp(0.0, 1.0) * dry);
        let near = clear + (mist - clear) * m;
        assert!((near + (thick - near) * t - street_haze_ext_per_km(w.lamp_haze, rain) as f32 * 1e-3).abs() < 1e-8);
    }
    with_launched(true, || {
        let s = crate::lit_fog::shader_source();
        assert!(s.contains("return mix(mix(lhz.v.y, lhz.v.z, mist), lhz.v.w, thick);"));
        assert!(s.contains("const LHZ_MIST_LAMP_HAZE: f32 = 1.55;") && s.contains("const LHZ_THIN_LAMP_HAZE: f32 = 1.45;"));
        assert!(s.contains("skyu.wet.z / LHZ_NO_THICK_RAIN") && s.contains("const LHZ_NO_THICK_RAIN: f32 = 0.5;"));
    });
}

/// `lhz_cell` on the card against eo-sky's `haze_radiance`, for six lights and forty directions.
#[test]
fn the_shader_takes_a_cells_light_as_the_model_does_gpu() {
    let options = crate::GpuOptions::default();
    let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options).expect("a GPU adapter is required");
    let part = part("// lhz:light\n", Some("// lhz:sky\n"));
    let from = part.find("fn lhz_cell(").unwrap();
    let cell = &part[from..from + part[from..].find("\n}\n").unwrap() + 3];
    let source = format!(
        "const LK_PI = 3.14159265;\nconst LHZ_FACES_OVER_SPHERE: f32 = {:?};\nstruct SvCell {{ e: array<u32, 9>, tag: u32 }}
@group(0) @binding(0) var<storage, read> sv_cells: array<SvCell>;
@group(0) @binding(1) var<storage, read> dirs: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> got: array<vec4f>;
{cell}
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) g: vec3u) {{ got[g.y * 40u + g.x] = vec4f(lhz_cell(g.y, dirs[g.x].xyz), 0.); }}",
        eo_sky::lit_fog::FACES_OVER_SPHERE as f32
    );
    let faces: [[f64; 6]; 6] = [[1.0; 6], [2.0, 0.0, 0.5, 0.5, 0.0, 1.0], [0.0, 0.0, 9.0, 0.25, 0.0, 0.0], [0.0; 6], [0.001, 0.002, 0.004, 0.0, 0.03, 0.5], [40.0, 1.0, 2.0, 3.0, 4.0, 5.0]];
    let tint = [1.0f32, 0.5, 0.25];
    let words: Vec<u32> = faces
        .iter()
        .flat_map(|f| {
            let v: Vec<f32> = f.iter().flat_map(|&e| tint.map(|t| e as f32 * t)).collect();
            v.chunks(2).map(|c| u32::from(half(c[0])) | u32::from(half(c[1])) << 16).chain([0]).collect::<Vec<_>>()
        })
        .collect();
    let dirs: Vec<[f32; 4]> = (0..40)
        .map(|i| {
            let y = 1.0 - (2.0 * i as f32 + 1.0) / 40.0;
            let (r, a) = ((1.0 - y * y).sqrt(), i as f32 * 2.399_963_2);
            [r * a.cos(), y, r * a.sin(), 0.0]
        })
        .collect();
    use wgpu::util::DeviceExt;
    let d = &ctx.device;
    let held = |data: &[u8]| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: data, usage: wgpu::BufferUsages::STORAGE });
    let (cells, ways) = (held(bytemuck::cast_slice(&words)), held(bytemuck::cast_slice(&dirs)));
    let size = 6 * 40 * 16;
    let got = d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let back = d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &[&cells, &ways, &got].iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect::<Vec<_>>(),
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(40, 6, 1);
    }
    enc.copy_buffer_to_buffer(&got, 0, &back, 0, size);
    ctx.queue.submit([enc.finish()]);
    let raw = crate::read_mapped(&ctx, &back).unwrap();
    let values: &[[f32; 4]] = bytemuck::cast_slice(&raw);
    for (c, f) in faces.iter().enumerate() {
        for (i, dir) in dirs.iter().enumerate() {
            let want = eo_sky::lit_fog::haze_radiance(*f, [dir[0] as f64, dir[1] as f64, dir[2] as f64]) as f32;
            for (k, t) in tint.iter().enumerate() {
                let g = values[c * 40 + i][k];
                assert!((g - want * t).abs() <= 2e-3 * (want * t).abs() + 1e-5, "cell {c}, way {i}: {g} for {}", want * t);
            }
        }
    }
}

#[path = "receiver_tests.rs"]
mod receivers;
