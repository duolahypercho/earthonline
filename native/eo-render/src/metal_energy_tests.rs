use crate::look::{ShaderFeatures, sf_select, with_shader_features};

#[test]
fn metal_energy_gpu_white_furnace() {
    let features = ShaderFeatures {
        surface_lighting: true,
        ..ShaderFeatures::NONE
    };
    let light = with_shader_features(features, || sf_select(crate::wgsl!("look_light.wgsl")));
    // Use the production functions so a material change cannot leave the test
    // running a second implementation of the BRDF.
    let mut src = String::new();
    for name in ["lk_dfg", "lk_metal_scatter"] {
        let start = light
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("missing {name}"));
        let body = &light[start..];
        let end = body
            .find("\n}")
            .unwrap_or_else(|| panic!("unterminated {name}"));
        src.push_str(&body[..end + 2]);
        src.push('\n');
    }
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {
    let rough = f32(id.x) / f32(grid.x - 1u);
    let angle = f32(id.y + 1u) / f32(grid.y);
    let dfg = lk_dfg(angle * angle, rough);
    // Unit incident radiance from every direction, with full visibility.
    let f0 = vec3f(0.96, 0.28, 0.03);
    let white = lk_metal_scatter(vec3f(1.0), dfg);
    let colour = lk_metal_scatter(f0, dfg);
    let i = 2u * (id.y * grid.x + id.x);
    results[i] = vec4f(white, dfg.x + dfg.y);
    results[i + 1u] = vec4f(f0 * dfg.x + vec3f(dfg.y) + colour, dot(colour, colour));
}
"#;
    const STEPS: u32 = 17;
    const VIEWS: u32 = 5;
    let Some(got) = read_grid(src, STEPS, VIEWS) else {
        return;
    };
    check_furnace(&got, STEPS);
}

#[test]
fn dynamic_lighting_gpu_diffuse_energy_and_history() {
    let features = ShaderFeatures {
        dynamic_lighting: true,
        radiance_cache: true,
        ..ShaderFeatures::NONE
    };
    let light = with_shader_features(features, || sf_select(crate::wgsl!("radiance_cache.wgsl")));
    let mut src = String::from("const LK_PI: f32 = 3.141592653589793;\n");
    for name in ["rc_diffuse_return", "rc_history_weight"] {
        let body = &light[light.find(&format!("fn {name}(")).unwrap()..];
        src.push_str(&body[..body.find("\n}").unwrap() + 2]);
        src.push('\n');
    }
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = 2u * (id.y * 9u + id.x);
    let confidence = f32(id.x) / 8.0;
    let gain = f32(id.y) * 0.25 - 0.25;
    var incident = vec3f(1.0);
    for (var k = 0u; k < 4u; k++) {
        incident = LK_PI * rc_diffuse_return(vec4f(incident, confidence), vec3f(1.1, 0.5, -0.1), gain);
    }
    let red = vec3f(1., 0., 0.);
    let green = vec3f(0., 0.2126/0.7152, 0.);
    let dark = vec3f(0.);
    results[i] = vec4f(incident, rc_history_weight(red, green, 0.95));
    results[i+1u] = vec4f(rc_history_weight(red, dark, 0.95), rc_history_weight(dark, red, 0.95),
        rc_history_weight(red, red * 0.96, 0.95), rc_history_weight(red, red, 0.0));
}
"#;
    let Some(rows) = read_grid(src, 9, 7) else {
        return;
    };
    for (i, row) in rows.iter().enumerate() {
        let gain = ((i / 9) as f32 * 0.25 - 0.25).clamp(0., 1.);
        let expected = (gain * (i % 9) as f32 / 8.).powi(4);
        let reference = [expected, expected / 16., 0., 0., 0., 0., 0.95, 0.];
        for (read, want) in row.iter().zip(reference) {
            assert!(
                (read - want).abs() < 1e-5,
                "row {i}: {row:?} vs {reference:?}"
            );
        }
    }
    eprintln!(
        "Diffuse return after four bounces, full confidence and gain: {:?}",
        rows[53]
    );
}

#[test]
fn secondary_conductors_are_directional_and_the_ray_cutoff_retains_environment() {
    let features = ShaderFeatures {
        surface_lighting: true,
        ..ShaderFeatures::NONE
    };
    let (scene, composite) = with_shader_features(features, || {
        (
            sf_select(crate::wgsl!("rt_scene.wgsl")),
            sf_select(crate::wgsl!("rt_composite.wgsl")),
        )
    });
    let mut src = String::from("const LK_PI: f32 = 3.141592653589793;\n");
    for (body, first, last) in [
        (&scene, "fn rt_basis(", "fn rt_cosine("),
        (&scene, "struct RtHit {", "fn rt_sgn_ink("),
        (&composite, "fn rc_ray_weight(", "struct RcOut {"),
    ] {
        src.push_str(&body[body.find(first).unwrap()..body.find(last).unwrap()]);
    }
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    var plain: RtHit;
    plain.n = vec3f(0., 1., 0.);
    plain.albedo = vec3f(0.94, 0.54, 0.35);
    let rough = array<f32, 4>(0.1, 0.38, 0.599609375, 0.60009765625)[id.y];
    let h = rt_finish(plain, rough, 1.);
    let paint = rt_finish(plain, rough, 0.);
    let panel_response = rt_metal_brdf(h, plain.n, plain.n);
    let u = vec2f((f32(id.x)+0.5)/128.,fract(f32(id.x)*0.61803398875));
    let s = rt_metal_scatter(h, plain.n, u);
    let t = rc_ray_weight(rough, 0.60);
    let ix = (id.y*128u+id.x)*2u;
    results[ix] = vec4f(h.albedo.r,paint.albedo.r,panel_response.r,rt_metal_brdf(paint, plain.n, plain.n).r);
    results[ix+1u] = vec4f(s.weight.r,s.weight.b,dot(s.dir,h.n),mix(0.2, 0.9, t));
}
"#;
    let Some(got) = read_grid(src, 128, 4) else {
        return;
    };
    let mut widths = Vec::new();
    for (rows, r) in got
        .chunks_exact(128)
        .zip([0.1f32, 0.38, 0.5996094, 0.60009766])
    {
        // GGX evaluated independently at normal incidence, D = 1/(pi*alpha²).
        let analytic = 0.94 / (4.0 * std::f32::consts::PI * r.powi(4));
        let mut spread = 0.;
        for &[
            metal_d,
            paint_d,
            metal_s,
            paint_s,
            red,
            blue,
            cosine,
            resolved,
        ] in rows
        {
            assert_eq!(metal_d, 0.);
            assert_eq!(paint_d, 0.94);
            assert_eq!(paint_s, 0.);
            assert!(
                (metal_s / analytic - 1.).abs() < 0.0001,
                "{r} {metal_s} vs {analytic}"
            );
            assert!((0.0..=1.00001).contains(&red) && blue >= 0. && blue <= red);
            if cosine < 0. {
                assert_eq!(red, 0.);
            }
            if r > 0.59 {
                assert!((resolved - 0.2).abs() < 0.0001);
            } else {
                assert!((resolved - 0.9).abs() < 1e-6);
            }
            spread += red * (1. - cosine);
        }
        widths.push(spread / 128.);
    }
    assert!(widths[0] < widths[1] && widths[1] < widths[2], "{widths:?}");
    eprintln!("GPU conductor weighted angular spreads {widths:?}");
}

#[test]
fn physical_daylight_reaches_secondary_gilt_and_preserves_backing() {
    let scene = with_shader_features(
        ShaderFeatures {
            surface_lighting: true,
            ..ShaderFeatures::NONE
        },
        crate::rt_scene::selected_scene,
    );
    let mut src = String::from(
        r#"
const LK_PI: f32 = 3.14159265;
struct Sky {
    hemi_sky: vec4f, hemi_ground: vec4f, ambient: vec4f,
    env_class: vec4f, sh: array<vec4f, 9>
};
var<private> look: Sky;
"#,
    );
    src.push_str(&scene[scene.find("fn rt_sh(").unwrap()..scene.find("fn rt_srgb(").unwrap()]);
    src.push_str(&scene[scene.find("const RT_GILT:").unwrap()..]);
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    // Isotropic unit sky represented by its constant SH coefficient only.
    // Irradiance of a white Lambertian hemisphere is pi.
    look.hemi_sky.w = 1.;
    if (id.x > 0u) { look.sh[0] = vec4f(LK_PI / 0.282095); }
    let up = vec3f(0., 1., 0.);
    let backing = vec2f(0.55, 0.30);
    let rib = rt_gilt_finish(vec3f(0.896269, 0.686685, 0.300544), backing);
    let lead = rt_gilt_finish(vec3f(0.208637, 0.234551, 0.262251), backing);
    results[2u*id.x] = vec4f(rt_open_radiance(up), rt_hemi_radiance(up).r);
    results[2u*id.x+1u] = vec4f(rib, lead);
}
"#;
    let Some(rows) = read_grid(src, 2, 1) else {
        return;
    };
    for (idx, row) in rows.iter().enumerate() {
        for y in &row[..3] {
            assert!((*y - idx as f32).abs() < 1e-5, "{row:?}");
        }
        assert_eq!(row[3], 0., "primary miss would double count SH");
        let expected = if eo_landmarks::towers_level() >= 4 {
            [eo_landmarks::towers3::GILT4_ROUGHNESS as f32, 1.]
        } else {
            [0.50, 0.80]
        };
        assert_eq!(&row[4..6], &expected);
        assert_eq!(&row[6..], &[0.55, 0.30]);
    }
    eprintln!("GPU black and isotropic sky, rib and backing finishes {rows:?}");
}

#[test]
fn dynamic_lighting_gpu_partial_cascades_keep_the_far_field() {
    let header = r#"
struct Params { origin_spacing: array<vec4f, 3> };
var<private> rc: Params;
var<private> levels: array<vec4f, 3>;
fn rc_eval_cascade(c: u32, p: vec3f, n: vec3f, v: vec3f) -> vec4f { return levels[c]; }
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    rc.origin_spacing[0].w = 1.;
    let a = array<f32, 5>(0., 0.00099, 0.00101, 0.5, 1.)[id.x];
    let n = vec3f(0., 1., 0.);
    levels[0] = vec4f(0., 0., 0., a);
    levels[1] = vec4f(20., 20., 20., 0.);
    levels[2] = vec4f(1., 0.25, 0., 1.);
    results[id.x*2u] = rc_sample_irradiance(n,n,n);
    levels[2].w = 0.;
    results[id.x*2u+1u] = rc_sample_irradiance(n,n,n);
}
"#;
    for dynamic_lighting in [false, true] {
        let selected = with_shader_features(
            ShaderFeatures {
                radiance_cache: true,
                dynamic_lighting,
                ..ShaderFeatures::NONE
            },
            || sf_select(crate::radiance_cache::SAMPLE_WGSL),
        );
        let start = selected.find("// Overlapping cascades").unwrap();
        let Some(rows) = read_grid(format!("{header}\n{}", &selected[start..]), 5, 1) else {
            return;
        };
        eprintln!(
            "cascade edge dynamic={dynamic_lighting} {:?} {:?}",
            rows[1], rows[2]
        );
        if !dynamic_lighting {
            assert!(rows[1][3] > 0.99 && rows[2][3] < 0.01);
            continue;
        }
        for (row, a) in rows.iter().zip([0., 0.00099, 0.00101, 0.5, 1.]) {
            let expected = [1. - a, (1. - a) * 0.25, 0., 1., 0., 0., 0., a];
            for (&x, y) in row.iter().zip(expected) {
                assert!((x - y).abs() < 1e-6, "{row:?} versus {expected:?}");
            }
        }
    }
}

#[test]
fn dynamic_lighting_gpu_world_cache_is_independent_of_camera_gain() {
    for dynamic_lighting in [false, true] {
        let light = with_shader_features(
            ShaderFeatures {
                radiance_cache: true,
                dynamic_lighting,
                ..ShaderFeatures::NONE
            },
            || sf_select(crate::wgsl!("radiance_cache.wgsl")),
        );
        let body = &light[light.find("fn rc_limit_hit(").unwrap()..];
        let mut src = String::from(
            "fn lk_luma(v: vec3f) -> f32 { return dot(v, vec3f(0.2126,0.7152,0.0722)); }\n",
        );
        src.push_str(&body[..body.find("\n}").unwrap() + 2]);
        src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let key = vec4f(4., 4., 4., array<f32, 3>(0.364664, 5.5818, 35.50037)[id.x]);
    results[id.x*2u] = vec4f(rc_limit_hit(vec3f(0.4), key), 0.);
    results[id.x*2u+1u] = vec4f(rc_limit_hit(vec3f(100.), key), 0.);
}
"#;
        let Some(rows) = read_grid(src, 3, 1) else {
            return;
        };
        eprintln!(
            "probe cap dynamic={dynamic_lighting} fixed hit through portal {:?}",
            rows.iter().map(|r| r[0]).collect::<Vec<_>>()
        );
        if dynamic_lighting {
            for row in &rows {
                assert_eq!(row[0], 0.4);
                assert_eq!(row[4], rows[0][4]);
                assert!((6.0..9.0).contains(&row[4]));
            }
        } else {
            assert!(rows[0][0] > 1.8 * rows[2][0]);
        }
    }
}

#[test]
fn glossy_conductor_energy_matches_half_vector_quadrature() {
    let mut src = String::new();
    for (shader, name) in [
        (crate::wgsl!("look_common.wgsl"), "lk_glossy_albedo"),
        (crate::wgsl!("look_light.wgsl"), "lk_metal_scatter"),
    ] {
        let start = shader.find(&format!("fn {name}(")).unwrap();
        let end = start + shader[start..].find("\n}").unwrap() + 2;
        src.push_str(&shader[start..end]);
        src.push('\n');
    }
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let rough = array<f32,5>(0.,0.12,0.24,0.38,0.5)[id.x];
    let nv = array<f32,3>(0.15,0.4,0.8692744)[id.y];
    let a = lk_glossy_albedo(nv, rough);
    let lut = vec2f(a.x - a.y, a.y);
    let white = a.x + lk_metal_scatter(vec3f(1.), lut).r;
    let f0 = vec3f(0.96,0.28,0.03);
    let extra = lk_metal_scatter(f0, lut);
    let i = 2u * (id.y * 5u + id.x);
    results[i] = vec4f(a, white, extra.x);
    results[i+1u] = vec4f(f0*lut.x+lut.y+extra, extra.z);
}
"#;
    let Some(rows) = read_grid(src, 5, 3) else {
        return;
    };
    // tools/critic/conductor_integral.py glossy_integral(nv, rough, 384).
    // Include the mirror limit and grazing and near-normal views.
    let reference = [
        (1., 0.443705),
        (0.994549, 0.433480),
        (0.930719, 0.341538),
        (0.873777, 0.197086),
        (0.864434, 0.117807),
        (1., 0.077760),
        (0.999210, 0.077863),
        (0.985472, 0.075906),
        (0.920579, 0.060255),
        (0.844274, 0.040194),
        (1., 0.000038),
        (0.999755, 0.000046),
        (0.995719, 0.000123),
        (0.969516, 0.000365),
        (0.904464, 0.000577),
    ];
    eprintln!("glossy conductor fit {rows:?}");
    for (i, (row, (e, b))) in rows.iter().zip(reference).enumerate() {
        assert!(
            (row[0] - e).abs() < 0.005 && (row[1] - b).abs() < 0.005,
            "{row:?}"
        );
        assert!((row[2] - 1.).abs() < 1e-5, "{row:?}");
        assert!(row[3] >= row[7] && row[7] >= 0.);
        assert!(row[4..7].iter().all(|v| (0.0..=1.00001).contains(v)));
        if i % 5 == 0 {
            assert!(row[3] < 1e-6 && row[7] < 1e-6);
        }
    }
}

#[test]
fn rough_conductor_gpu_lobe_integrates_to_its_directional_albedo() {
    let mut src = String::new();
    for (shader, name) in [
        (crate::wgsl!("look_common.wgsl"), "lk_rough_albedo"),
        (crate::wgsl!("look_light.wgsl"), "lk_metal_scatter"),
        (crate::wgsl!("look_light.wgsl"), "lk_rough_scatter"),
        (crate::wgsl!("rt_gi.wgsl"), "rt_broad_weight"),
    ] {
        let start = shader.find(&format!("fn {name}(")).unwrap();
        let end = start + shader[start..].find("\n}").unwrap() + 2;
        src.push_str(&shader[start..end]);
        src.push('\n');
    }
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let rough = array<f32,6>(0.5,0.6,0.62,0.75,0.9,0.99)[id.x];
    let nv = 0.8692744;
    let n = vec3f(0.,0.,1.);
    let v = vec3f(sqrt(1.-nv*nv),0.,nv);
    let a = lk_rough_albedo(nv, rough);
    let lut = vec2f(a.x-a.y,a.y);
    var sum = 0.;
    for (var j = 0u; j < 64u; j++) {
        let z = (f32(j)+0.5)/64.;
        for (var i = 0u; i < 64u; i++) {
            let phi = (f32(i)+0.5)*3.14159265/64.;
            let d = vec3f(vec2f(cos(phi),sin(phi))*sqrt(1.-z*z),z);
            sum += rt_broad_weight(n,v,d,rough)*z;
        }
    }
    let white = a.x + lk_metal_scatter(vec3f(1.),lut).r;
    results[id.x*2u] = vec4f(a, sum/2048., white);
    let white_rough = a.x + lk_rough_scatter(vec3f(1.),lut,rough).r;
    let neutral = dot(vec2f(.8,1.),lut) + lk_rough_scatter(vec3f(.8),lut,rough).r;
    results[id.x*2u+1u] = vec4f(rt_broad_weight(n,v,n,rough),
        rt_broad_weight(n,v,reflect(-v,n),rough),white_rough,neutral);
}
"#;
    let Some(rows) = read_grid(src, 6, 1) else {
        return;
    };
    // Separate double-precision hemisphere quadrature with 256 x 512
    // midpoints in tools/critic/conductor_integral.py at the panel view.
    let reference = [0.904470, 0.811436, 0.789186, 0.627936, 0.440959, 0.344218];
    eprintln!("rough conductor fit {rows:?}");
    for (row, expected) in rows.iter().zip(reference) {
        assert!((row[0] - expected).abs() < 0.005, "{row:?}");
        assert!((0.0..0.002).contains(&row[1]), "{row:?}");
        assert!((row[2] - 1.0).abs() < 0.015, "{row:?}");
        assert!((row[3] - 1.0).abs() < 1e-5, "{row:?}");
        assert!((row[6] - 1.0).abs() < 1e-5, "{row:?}");
        assert!((0.0..=1.0).contains(&row[7]), "{row:?}");
    }
    // tools/critic/panel_multiscatter.py, neutral furnace at roughness
    // .90 (196608 independent paths). Allow for the broad-lobe approximation.
    assert!((rows[4][7] - 0.68230).abs() < 0.03, "{:?}", rows[4]);
    assert!(
        (rows[4][4] - rows[4][5]).abs() > 0.01,
        "lost direction at 0.90"
    );
}

#[test]
fn portal_meter_physical_sky_is_aperture_limited() {
    let surface = crate::structures::wgsl();
    let light = crate::wgsl!("look_light.wgsl");
    let mut source = String::from(
        r#"
const SF_PHYS_SKY: bool = true;
struct Sky {
    hemi_sky: vec4f, hemi_ground: vec4f, ambient: vec4f,
    sh: array<vec4f, 9>,
}
var<private> look: Sky;
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
"#,
    );
    for name in ["SX_PORTAL_R2", "SX_PORTAL_DAY_M", "SX_PORTAL_SKY"] {
        let start = surface.find(&format!("const {name}:")).unwrap();
        let end = start + surface[start..].find(";").unwrap() + 1;
        source.push_str(&surface[start..end]);
        source.push_str("\n");
    }
    for (shader, name) in [
        (light, "lk_phys"),
        (light, "lk_sh"),
        (surface.as_str(), "sx_portal_fill"),
        (surface.as_str(), "sx_portal_sky_at"),
    ] {
        let start = shader.find(&format!("fn {name}(")).unwrap();
        let end = start + shader[start..].find("\n}").unwrap() + 2;
        source.push_str(&shader[start..end]);
        source.push_str("\n");
    }
    source += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let w = f32(id.x) * 0.5;
    let n = vec3f(0., 1., 0.);
    look.hemi_sky = vec4f(vec3f(1. - w), w);
    look.sh[0] = vec4f(1. / 0.282095);
    let fill = sx_portal_fill(n, true).x;
    let i = 2u * id.x;
    results[i] = vec4f(fill, sx_portal_fill(n, false).x,
        fill * sx_portal_sky_at(0.), fill * sx_portal_sky_at(sqrt(SX_PORTAL_R2)));
    results[i + 1u] = vec4f(fill * sx_portal_sky_at(-1.), fill * sx_portal_sky_at(SX_PORTAL_DAY_M),
        fill * sx_portal_sky_at(SX_PORTAL_DAY_M * 0.5), fill * sx_portal_sky_at(2. * SX_PORTAL_DAY_M));
}
"#;
    let Some(rows) = read_grid(source, 3, 1) else {
        return;
    };
    eprintln!("portal unit sky, rig through physical sky {rows:?}");
    let mouth = crate::structures::PORTAL_MOUTH_SKY as f32;
    for (index, row) in rows.iter().enumerate() {
        assert!((row[0] - 1.).abs() < 1e-5);
        assert_eq!(row[1], 1. - index as f32 * 0.5);
        assert!((row[2] - mouth).abs() < 1e-5);
        assert!((row[3] - mouth * 0.5).abs() < 1e-5);
        assert_eq!([row[4], row[5], row[7]], [0.; 3]);
        assert!(row[6] > 0. && row[6] < row[3]);
    }
}

include!("visible_bounce_tests.rs");
include!("gi_visibility_tests.rs");
include!("bore_probe_tests.rs");
include!("source_response_tests.rs");
include!("wet_streak_tests.rs");

#[test]
fn daylight_highlights_camera_pipelines_validate() {
    use wgpu::naga;
    for daylight_highlights in [false, true] {
        for air_lens in [false, true] {
            let f = ShaderFeatures {
                camera: true,
                cinematic: true,
                photo_tonemap: true,
                air_lens,
                daylight_highlights,
                ..ShaderFeatures::NONE
            };
            with_shader_features(f, || {
                for source in [crate::cine_post::shader_source(), crate::cine_post::camera_compute_source()] {
                    let module = naga::front::wgsl::parse_str(&source)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
                    assert_eq!(source.contains("mix(0.65, -0.94, shade_dom)"), !daylight_highlights);
                }
            });
        }
    }
}

// Run the same meter branch and cam_push the two production pipelines
// use. Vary the top percentile independently from the test card. Inputs
// to cam_push already include the local adaptation and camera gain.
#[test]
fn daylight_highlights_gpu_shadow_card_and_percentile_sweep() {
    let mut src = String::from(r#"
struct Meter { init: f32, gain: f32, mean: f32, k_high: f32 }
struct Cine { cam3: vec4f, cam4: vec4f, cam9: vec4f, grade: vec4f }
struct Sky { wx: vec4f }
var<private> look: Sky;
var<private> cam_state: Meter;
var<private> cine: Cine;
const SF_PHOTO_TONEMAP: bool = true;
const SF_PHOTOREAL: bool = false;
const SF_AIR_LENS: bool = false;
const CAM_LW: vec3f = vec3f(0.2126, 0.7152, 0.0722);
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
"#);
    for (name, daylight_highlights) in [("legacy", false), ("candidate", true)] {
        let f = ShaderFeatures { daylight_highlights, photo_tonemap: true, ..ShaderFeatures::NONE };
        let (compute, frag) = with_shader_features(f, || (
            sf_select(crate::wgsl!("cine_camera.wgsl")),
            sf_select(crate::wgsl!("look_cine_camera.wgsl")),
        ));
        let photo = &compute[compute.find("// (`--photo-tonemap`) daytime photographic").unwrap()..];
        let branch = &photo[photo.find("let pw =").unwrap()..photo.find("\n            }\n        }\n        if (cut").unwrap()];
        let push = &frag[frag.find("fn cam_push(").unwrap()..];
        let push = &push[..push.find("\n}").unwrap() + 2];
        src += &push.replace("fn cam_push(", &format!("fn push_{name}("));
        src += &format!(r#"
fn eval_{name}(top: f32) -> vec4f {{
    let st = cam_state;
    let rel = 0.;
    let mid = log2(0.18);
    let knee = cine.cam3.w;
    var kh = 1.;
    {branch}
    cam_state.k_high = kh;
    return vec4f(kh, push_{name}(vec3f(0.)).x, push_{name}(vec3f(.18)).x, push_{name}(vec3f(.5)).x);
}}
"#);
    }
    src += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    cine.grade.w = 1.;
    cine.cam3.w = 1.0;
    cine.cam4 = vec4f(1.38, 3.55, 0., 0.);
    cam_state.init = 1.;
    cam_state.gain = 1.;
    cam_state.mean = log2(.18) + select(-3.318, 0., id.y == 1u);
    look.wx.x = select(0., 1., id.y == 2u);
    let top = array<f32, 9>(-.46, -.4401, -.4399, -.42, 1.1499, 1.1501, 1.4, 2.0, 3.56)[id.x];
    let i = (id.y * 9u + id.x) * 2u;
    results[i] = eval_legacy(top);
    results[i+1u] = eval_candidate(top);
}
"#;
    let Some(rows) = read_grid(src, 9, 3) else { return };
    assert_eq!(rows.len(), 27);
    // Negative control from the original camera. At this cutoff the old
    // meter expands an ordinary neutral surface by more than a stop.
    assert!(rows[1][2] < 0.181 && rows[2][2] > 0.49, "{:?}", &rows[..3]);
    for (i, r) in rows.iter().enumerate() {
        assert!(r.iter().all(|v| v.is_finite()), "{i}: {r:?}");
        assert_eq!(r[5], 0.);
        assert!((r[6] - 0.18).abs() < 1e-5, "{i}: {r:?}");
        if i % 9 == 7 {
            // With the normal daylight settings a bright patch still expands.
            let expected = 0.5 * ((0.5_f32 / 0.18).log2() - 0.65).mul_add(0.38, 0.).exp2();
            assert!((r[7] - expected).abs() < 0.0002, "{i}: {r:?}");
            if i >= 9 { assert_eq!(&r[..4], &r[4..]); }
        }
    }
    assert!((rows[4][7] - rows[5][7]).abs() < 1e-5);
    eprintln!("camera GPU cutoff off/on {:?} {:?}, daylight {:?}", rows[1], rows[2], rows[7]);
}

#[test]
fn portal_meter_gpu_preserves_moving_shade_at_the_threshold() {
    let mut src = String::from("const CAM_SUNLIT_SHADE_EV = vec2f(-2.5, -0.5);\n");
    src += &with_shader_features(ShaderFeatures::NONE, || sf_select(crate::wgsl!("cine_shadow.wgsl")));
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let phase = 1. - abs(1. - f32(i) / 64.);
    let tag = select(-1. - phase, 0.25, i == 0u || i == 128u);
    let held = 0.43658;
    let ev = -2.22746;
    let outdoor = cam_recovery(tag, held, held, ev, 1.);
    let extra = cam_recovery(tag, held + phase * 4., held, ev, 1.);
    results[2u * i] = vec4f(outdoor, extra, cam_recovery(tag, 5., 0., -5., 1.), tag);
    results[2u * i + 1u] = vec4f(cam_recovery(tag, 5., 0., -8., 1.),
        cam_recovery(tag, 5., 0., 1., 1.), cam_recovery(tag, 0., 0., ev, 1.), 0.);
}
"#;
    let Some(rows) = read_grid(src, 129, 1) else { return };
    assert!((rows[0][0] - 0.1818025).abs() < 0.001);
    assert!((rows[64][2] - 20. / 27.).abs() < 1e-5);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(&row[4..], &[0.; 4]);
        for ch in 0..3 {
            assert_eq!(row[ch], rows[128 - i][ch]);
            if i > 0 {
                assert!((row[ch] - rows[i - 1][ch]).abs() < 0.04, "step {i} {row:?}");
            }
        }
    }
}

#[test]
fn portal_meter_keeps_shadow_detail_without_filling_darkness() {
    let camera = crate::wgsl!("cine_shadow.wgsl");
    let start = camera.find("fn cam_portal_shadows(").unwrap();
    let end = start + camera[start..].find("\n}").unwrap() + 2;
    let mut src = camera[start..end].to_string();
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let ev = -8. + f32(id.x) / 16.;
    let tag = -1. - f32(id.y) / 16.;
    let lift = cam_portal_shadows(tag, 2.836, ev);
    let i = (id.y * 161u + id.x) * 2u;
    results[i] = vec4f(ev, tag, lift, ev + lift);
    results[i + 1u] = vec4f(cam_portal_shadows(tag, 0., ev),
        cam_portal_shadows(0.25, 2.836, ev),
        cam_portal_shadows(tag, 12., ev), cam_portal_shadows(-1., 2.836, ev));
}
"#;
    let Some(rows) = read_grid(src, 161, 17) else {
        return;
    };
    for (i, row) in rows.iter().enumerate() {
        let [ev, tag, lift, out, dark, outdoor, extreme, retired] = *row;
        assert_eq!([dark, outdoor, retired], [0.; 3]);
        assert!((0.0..=1.0).contains(&extreme) && (0.0..=extreme).contains(&lift));
        if ev <= -7.0 || ev >= 0.0 {
            assert_eq!(out, ev);
        }
        if i % 161 != 0 {
            assert!(out > rows[i - 1][3], "shadow ordering {row:?}");
        }
        if i >= 161 {
            assert!((out - rows[i - 161][3]).abs() < 0.1, "handoff {row:?}");
        }
        if tag == -2.0 && ev == -4.0 {
            assert!((lift - 2.836 / 3.0).abs() < 0.001);
            eprintln!("portal shadow response {row:?}");
        }
    }
}

#[test]
fn room_history_responds_to_nearby_edits_and_actual_door_crossings() {
    let scene = crate::wgsl!("rt_scene.wgsl");
    let camera = crate::wgsl!("cine_camera.wgsl");
    let start = scene.find("struct RtWaterParams {").unwrap();
    let end = start + scene[start..].find("\n};").unwrap() + 3;
    let mut src = scene[start..end].to_string();
    src += "\nconst LK_PI: f32 = 3.14159265;\nvar<private> rt_water: RtWaterParams;\n";
    src += crate::room_light_frames::EDIT_REACH;
    for (shader, name) in [(&scene[..], "fn rt_changed_near("), (&camera[..], "fn cam_crossed_door(")] {
        let start = shader.find(name).unwrap();
        let end = start + shader[start..].find("\n}").unwrap() + 2;
        src += &shader[start..end];
        src += "\n";
    }
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {
    // A large streamed block subtends many probe directions, even at 60 m.
    let p = vec3f(0.);
    let n = vec3f(0., 0., 1.);
    rt_water.lights.w = 1.;
    rt_water.changes[0][0] = vec4f(-40., -10., 60., 0.);
    rt_water.changes[0][1] = vec4f(40., 20., 90., 0.);
    let room = rlf_edit_reach(220., 1., 10.);
    let street = rlf_edit_reach(220., 0., 10.);
    let far_inside = rt_changed_near(p, n, room);
    let far_outside = rt_changed_near(p, n, street);
    rt_water.changes[0][0] = vec4f(-1., -1., 2., 0.);
    rt_water.changes[0][1] = vec4f(1., 1., 2.1, 0.);
    results[0] = vec4f(select(0., 1., far_inside), select(0., 1., far_outside),
        select(0., 1., rt_changed_near(p, n, room)), rlf_edit_reach(3., 1., 10.));
    results[1] = vec4f(select(0., 1., cam_crossed_door(1., 1.)),
        select(0., 1., cam_crossed_door(.94, .74)), select(0., 1., cam_crossed_door(.49, .51)),
        select(0., 1., cam_crossed_door(1., 0.)));
}
"#;
    let Some(rows) = read_grid(src, 1, 1) else {
        return;
    };
    assert_eq!(rows[0], [0., 1., 1., 3., 0., 0., 1., 1.]);
}

#[test]
fn sparse_history_invalidates_only_nearby_visible_edits() {
    let scene = crate::wgsl!("rt_scene.wgsl");
    let start = scene.find("struct RtWaterParams {").unwrap();
    let end = start + scene[start..].find("\n};").unwrap() + 3;
    let mut src = scene[start..end].to_string();
    src += "\nconst LK_PI: f32 = 3.14159265;\nvar<private> rt_water: RtWaterParams;\n";
    let start = scene.find("fn rt_changed_near(").unwrap();
    let end = start + scene[start..].find("\n}").unwrap() + 2;
    src += &scene[start..end];
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {
    let p = vec3f(0.,10.,-5.);
    let n = vec3f(0.,0.,1.);
    rt_water.changes[0][0] = vec4f(2.35,-3.,3.,0.);
    rt_water.changes[0][1] = vec4f(3.65,23.,3.,0.);
    let before = rt_changed_near(p,n,220.);
    rt_water.lights.w = 1.;
    results[0] = vec4f(select(0.,1.,before), select(0.,1.,rt_changed_near(p,n,220.)),
        select(0.,1.,rt_changed_near(p,-n,220.)), select(0.,1.,rt_changed_near(p,n,4.)));
    rt_water.changes[0][1] = rt_water.changes[0][0] + vec4f(0.001);
    results[1] = vec4f(select(0.,1.,rt_changed_near(p,n,220.)));
}
"#;
    let Some(rows) = read_grid(src, 1, 1) else {
        return;
    };
    assert_eq!(rows[0], [0., 1., 0., 0., 0., 0., 0., 0.]);
}

#[test]
fn city_hall_secondary_hits_keep_authored_stone_gilt_and_panes() {
    use crate::landmarks::{RT_LM_PANE_LAYER, RT_LM_SOLID_LAYER, mark_modeled_facade, material};
    use eo_landmarks::Role;
    use std::fmt::Write;

    let js = eo_landmarks::LandmarksJs::get();
    let id = "city-hall";
    let ground = js.registry[id].ground.sampled(&|_, _| Some(0.0));
    let hall = eo_landmarks::towers3::city_hall4(&js.buildings[id], &ground);
    let draw = |key: &str, enabled: bool| {
        let (_, spec) = hall.materials.iter().find(|(k, _)| k == key).unwrap();
        let base = material(spec, [0.0; 2], true);
        let mut m = base;
        mark_modeled_facade(&mut m, id, Role::Near, key, enabled);
        let mut control = m;
        control.layer = -1;
        assert_eq!(control, base, "only the negative layer may change");
        if !enabled {
            assert_eq!(m, base);
        }
        m
    };
    let (gilt, stone, pane) = (
        draw("dome", true),
        draw("stone", true),
        draw("windows", true),
    );
    assert_eq!(
        [gilt.layer, stone.layer, pane.layer],
        [RT_LM_SOLID_LAYER, RT_LM_SOLID_LAYER, RT_LM_PANE_LAYER]
    );
    let legacy = draw("stone", false);
    for (name, role, key) in [
        (id, Role::Far, "stone"),
        (id, Role::Near, "far"),
        ("coit-tower", Role::Near, "stone"),
    ] {
        let mut other = legacy;
        mark_modeled_facade(&mut other, name, role, key, true);
        assert_eq!(other, legacy);
    }
    let mut textured = legacy;
    textured.layer = 3;
    mark_modeled_facade(&mut textured, id, Role::Near, "stone", true);
    assert_eq!(textured.layer, 3);

    // Feed the actual post-intersection WGSL the two failing 20 m hits
    // in the flat-ground fixture, a glazed leaf, and two positive controls.
    for surface_lighting in [false, true] {
        let scene = with_shader_features(
            ShaderFeatures {
                surface_lighting,
                ..ShaderFeatures::NONE
            },
            crate::rt_scene::selected_scene,
        );
        let mut src = String::new();
        let part = |first: &str, after: &str| {
            let start = scene.find(first).unwrap();
            &scene[start..start + scene[start..].find(after).unwrap()]
        };
        src += part("struct RtMat {", "\n};");
        src += "\n};\n";
        src += part("const RT_F_VERTEX_COLOUR:", "// Packed `rt_dyn`");
        src += part("const RT_HF_NEON_SIGN:", "const RT_HF_HEADLIGHT:");
        src += part("fn rt_tower_facade(", "// The Lambert albedo");
        src += part("struct RtHit {", "// S1 lettered-sign");
        if surface_lighting {
            src += part("fn rt_finish(", "fn rt_metal_fresnel(");
            src += part("fn rt_gilt_finish(", "fn rt_srgb(");
            src += &scene[scene.find("const RT_GILT:").unwrap()..];
        }
        src += r#"
fn probe(m_hit: RtMat, kind: u32, hit_p: vec3f, color: vec3f) -> RtHit {
    let n = vec3f(0.987342867, 0., -0.158600325);
    var h: RtHit;
    h.t = 20.;
    var r: RtHit;
    r.albedo = color;
    r.flags = m_hit.flags & 0x00ffffffu;
"#;
        src += part("    let is_lm_hit =", "// `rt_hit_ex(o, d, tmin, tmax, ..).hit`");
        src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    var m: RtMat;
    switch i {
"#;
        for (i, m) in [gilt, stone, pane, legacy, legacy].into_iter().enumerate() {
            writeln!(src, "case {i}u: {{ m.flags = {}u; m.layer = {}; m.rough_flatten = {:.6}; m.params = vec4f({:.6}, {:.6}, 0., 0.); }}", m.flags, m.layer, m.rough_flatten, m.params[0], m.params[1]).unwrap();
        }
        src += r#"
        default: { return; }
    }
    let jamb = vec3f(64.614023, 3., -146.543583);
    let door = vec3f(63.189636, 3., -148.948109);
    let leaf = vec3f(63.179, 3., -148.5413);
    let pos = select(select(jamb, door, i == 0u), leaf, i == 2u);
    let tint = select(select(vec3f(.45), vec3f(.9, .6894, .3024), i == 0u), vec3f(.04), i == 2u);
    let hit = probe(m, select(9u, 0u, i == 4u), pos, tint);
    results[2u*i] = vec4f(hit.albedo, select(0.,1.,(hit.flags & RT_F_GLASS) != 0u));
    var finish = vec3f(0.);
"#;
        if surface_lighting {
            src += "    finish = vec3f(hit.rough, hit.metal, hit.conductor_f0.x);\n";
        }
        src += "    results[2u*i+1u] = vec4f(finish, select(0.,1.,(hit.flags & RT_HF_FACADE) != 0u));\n}\n";
        let Some(rows) = read_grid(src, 5, 1) else {
            continue;
        };
        assert_eq!(&rows[1][..4], &[0.45, 0.45, 0.45, 0.]);
        assert_eq!(&rows[2][..4], &[0.04, 0.04, 0.04, 1.]);
        assert_eq!(rows[0][3], 0.);
        assert!(
            rows[..3].iter().all(|v| v[7] == 0.),
            "synthetic night grid: {rows:?}"
        );
        for row in &rows[3..] {
            assert!(
                row[3] == 1. && row[7] == 1.,
                "legacy or far-box glass lost: {rows:?}"
            );
        }
        if surface_lighting && eo_landmarks::towers_level() >= 4 {
            assert_eq!(&rows[0][..3], &[0., 0., 0.]);
            assert!((rows[0][4] - 0.38).abs() < 1e-6);
            assert_eq!(&rows[0][5..7], &[1., 0.9]);
        } else if !surface_lighting {
            assert_eq!(&rows[0][..3], &[0.9, 0.6894, 0.3024]);
        }
        eprintln!("City Hall authored / proxy hits, surface lighting {surface_lighting}: {rows:?}");
    }
}

// Test the city, agent and reduced plane paths after sampling. Each row
// returns irradiance and the occluder term of an upward reflection.
// The input values match populate_occluder_lx for unit sky and a neutral
// ground. Full coverage removes the rig's sun before measured bounce.
#[test]
fn enclosed_light_gpu_occluder_support_and_ground_return() {
    // Tunnels with car finishes select the plane path on guarded pipelines.
    for (agents, plane) in [(false, false), (true, false), (false, true)] {
        let run = |enclosed_light| {
            let features = ShaderFeatures {
                enclosed_light,
                occluder_light: !plane,
                ..ShaderFeatures::NONE
            };
            let ambient = with_shader_features(features, || sf_select(crate::wgsl!("ambient.wgsl")));
            let common = crate::wgsl!("look_common.wgsl");
            let mut src = format!(
                "const AMB_OL_PRE = {agents};\nconst AMB_LOBE_SKY_ALBEDO = {:.8};\n",
                eo_look::bounce::LOBE_SKY_ALBEDO,
            );
            for line in features.wgsl().lines() {
                if line.starts_with("const OL_") || line.starts_with("const SF_OCCLUDER_LIGHT:") {
                    src.push_str(line);
                    src.push('\n');
                }
            }
            for name in [
                "lk_lx_on", "lk_smooth", "amb_on", "amb_vis", "amb_ol_on",
                "amb_ground_lobe", "amb_lobe_sky", "amb_wall_sky", "amb_occluder_exitance",
                "amb_lid_share", "amb_soffit_exitance", "amb_occluder_mix", "amb_ol_pre",
                "amb_rim_hidden", "amb_occluder_light", "amb_irradiance", "amb_bounce", "amb_reflection",
            ] {
                let shader: &str = if name.starts_with("lk_") { &common } else { &ambient };
                let start = shader.find(&format!("fn {name}(")).unwrap();
                let end = start + shader[start..].find("\n}").unwrap() + 2;
                src.push_str(&shader[start..end]);
                src.push('\n');
            }
            src += r#"
struct MeterLook {
    hemi_ground: vec4f, hemi_sky: vec4f, ambient: vec4f,
    rim: vec4f, rim_dir: vec4f, ao_params: vec4f, lx: array<vec4f, 24>,
}
var<private> look: MeterLook;
var<private> amb_vg: f32 = 1.;
var<private> amb_occ_m: vec3f;
struct AmbGround { g: vec4f, w: f32 }
const LX_BIT_AMBIENT_VOLUME = 4u;
const SF_LX_BITS = LX_BIT_AMBIENT_VOLUME;
const AMB_SHADER_ON = true;
const AMB_OCCLUDER = 1.;
@group(0) @binding(0) var<storage,read_write> meter: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let sun = i >= 6u && i <= 9u || i == 12u;
    let ground = select(.18, .38, sun);
    look.lx[0] = vec4f(bitcast<f32>(LX_BIT_AMBIENT_VOLUME), vec3f(select(0., .4, sun)));
    look.lx[11].z = 1.;
    look.ao_params.w = 4.;
    look.hemi_sky = vec4f(1.);
    look.hemi_ground = vec4f(ground);
    look.lx[16] = vec4f(.5 * (ground - .18));
    look.lx[17] = vec4f(1.);
    look.lx[18] = vec4f(.09);
    look.lx[19] = vec4f(select(.054,.174,sun));
    look.lx[20] = vec4f(.054);
    look.lx[21] = vec4f(.18);
    look.lx[22] = vec4f(ground);
    look.lx[23] = vec4f(ground);
    if (AMB_OL_PRE) { amb_ol_pre(); }
    var c = vec4f(0.);
    amb_vg = 0.;
    var n = vec3f(0.,1.,0.);
    var g = vec4f(0.);
    switch i {
        case 1u: { amb_vg = 1.; c = vec4f(.5,0.,.5,0.); }
        case 2u: { amb_vg = .5; c = vec4f(.25,0.,.25,0.); }
        case 3u: { amb_vg = .1; c = vec4f(.1,0.,0.,0.); }
        case 4u: { amb_vg = .5; }
        case 5u: { amb_vg = 2. / 127.; c.z = amb_vg; }
        case 7u: { n.y = -1.; }
        case 8u: { n.y = -1.; g = vec4f(.5,0.,-.5,0.); }
        case 9u: { n.y = -1.; g = vec4f(.5,0.,-.5,0.); amb_vg = 1.; }
        case 10u: { amb_vg = .019999; c.z = amb_vg; }
        case 11u: { amb_vg = .02; c.z = amb_vg; }
        case 12u: { n.y = -1.; g = vec4f(.5,0.,-.5,0.); amb_vg = 1.; }
        default: {}
    }
    if (!SF_OCCLUDER_LIGHT) { amb_vg = 1.; }
    var irr = amb_irradiance(c,n,vec3f(0.));
    if (SF_OCCLUDER_LIGHT && sun && n.y < 0.) { irr += amb_bounce(AmbGround(g,1.),n,select(.5,0.,i==12u)); }
    meter[i*2u] = vec4f(irr, amb_vg);
    let reflected = amb_reflection(c,vec3f(0.,1.,0.)).y * amb_occluder_light();
    meter[i*2u+1u] = vec4f(reflected,select(0.,1.,amb_on() && (amb_ol_on() == SF_OCCLUDER_LIGHT)));
}
"#;
            read_grid(src, 13, 1)
        };
        let Some(base) = run(false) else { return };
        let Some(fixed) = run(true) else { return };
        for row in base.iter().chain(&fixed) {
            assert!(row.iter().all(|x| x.is_finite()));
            assert_eq!(row[7], 1., "unexpected volume or occluder path");
        }
        // A blocked receiver has no sky, including with a sunny rig.
        for i in [0, 6] {
            assert!(base[i][0] > 0.005, "negative control missed the old fill");
            for c in [0, 1, 2, 4, 5, 6] {
                assert!(fixed[i][c].abs() < 1e-6, "{agents} row {i}: {:?}", fixed[i]);
            }
        }
        for c in 0..3 {
            // A high wall with exposed ground (row 4) needs a separate
            // street sample. The plane only sees the local blocked sky.
            if plane {
                assert!(fixed[4][c].abs() < 1e-6);
            } else {
                assert!((base[4][c] - fixed[4][c]).abs() < 1e-6);
            }
            for i in [1, 2, 3, 11] {
                assert!((base[i][c] - fixed[i][c]).abs() < 1e-6);
                assert!((base[i][4 + c] - fixed[i][4 + c]).abs() < 1e-6);
            }
            assert!((fixed[1][c] - 1.).abs() < 1e-6);
            // A nonzero 8-bit sample still sees real sky just below the cutoff.
            assert!(fixed[5][c] > 2. / 127. && fixed[5][c] < base[5][c]);
            assert!((fixed[10][c] - fixed[11][c]).abs() < 1e-5);
            // The plane has no ground visibility. Its unchanged lower
            // lobe is a fallback, not proof of measured bounce.
            if plane {
                for i in [7, 8, 9, 12] {
                    assert!((fixed[i][c] - 0.38).abs() < 1e-6);
                }
                continue;
            }
            // Covered ground cancels the rig. Open ground returns sky (.18)
            // and unoccluded sunlight (.4 times cloud transmittance).
            for (i, expected) in [(7, 0.), (8, 0.38), (9, 0.38), (12, 0.18)] {
                assert!((fixed[i][c] - expected).abs() < 1e-6, "row {i}: {:?}", fixed[i]);
            }
        }
        eprintln!("agents={agents} plane={plane} sealed {:?} -> {:?}, shade {:?}, bounce {:?}",
            base[0], fixed[0], fixed[2], fixed[8]);
    }
}

#[test]
fn portal_replacement_gpu_excludes_lining_lens_and_metal_housing() {
    use crate::structures::Part;
    let draw = crate::wgsl!("draw.wgsl");
    let part = &draw[draw.find("fn sx_road_at_portal(").unwrap()..];
    let mut src = format!(
        "const SX_LUMINAIRE_BIT = {}u; const F_STREET = {}u; const F_VERTEX_COLOUR = {}u;\n{}",
        crate::structures::LUMINAIRE_BIT, crate::authored::F_STREET, crate::authored::F_VERTEX_COLOUR,
        &part[..part.find("\n}").unwrap() + 2],
    );
    let paint = crate::authored::GpuMaterial::vertex_colour().flags;
    let cases = [
        (Part::BoreDeck(0), crate::street::street_material().flags, true),
        (Part::BorePlain(0), paint, true),
        (Part::BoreSteel(0), crate::structures::bridge_steel_material().flags, false),
        (Part::Luminaire, paint, false),
        (Part::BoreConcrete(0, 0), 0, false),
    ];
    src += "@group(0) @binding(0) var<storage, read_write> results: array<f32>;\n";
    src += "@compute @workgroup_size(1) fn furnace() {\n";
    for (i, (part, flags, _)) in cases.iter().enumerate() {
        src += &format!("results[{i}] = select(-1., 1., sx_road_at_portal({}u, {flags}u));\n", part.object_kind());
    }
    src += "}";
    let Some(data) = read_grid(src, 1, 1) else { return };
    for (i, (part, _, expected)) in cases.iter().enumerate() {
        assert_eq!(data[0][i], if *expected { 1. } else { -1. }, "{part:?}");
    }
}

#[test]
fn portal_replacement_gpu_keeps_the_lamp_term_and_surface_metadata() {
    let light = crate::wgsl!("look_light.wgsl");
    let part = &light[light.find("fn lk_portal_response(").unwrap()..];
    let mut src = String::from(&part[..part.find("\n}").unwrap() + 2]);
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let w = f32(id.x) / 10.;
    let lamp = vec3f(0.02, 0.01, 0.005);
    let old = vec4f(0.54, 0.19, 0.08, 0.61);
    let scale = vec4f(0.1, 0.2, 0.3, 0.37);
    let lit = mix(lamp, old.rgb, w);
    let c = lk_portal_response(old, w);
    let d = lk_portal_response(scale, w);
    let removed = lit - c.rgb;
    results[2u*id.x] = vec4f(removed, c.a);
    results[2u*id.x+1u] = vec4f(removed + d.rgb * vec3f(2.,1.,0.5), d.a);
}
"#;
    let Some(data) = read_grid(src, 11, 1) else { return };
    for (i, p) in data.iter().enumerate() {
        let w = i as f32 / 10.;
        for j in 0..3 {
            let lamp = [0.02, 0.01, 0.005][j] * (1. - w);
            assert!((p[j] - lamp).abs() < 1e-6, "{p:?}");
            assert!((p[j+4] - lamp - [0.2, 0.2, 0.15][j] * w).abs() < 1e-6, "{p:?}");
        }
        assert_eq!([p[3], p[7]], [0.61, 0.37]);
    }
}

#[test]
fn continuous_surface_shader_variants_validate() {
    use wgpu::naga;
    for base in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
        for (continuous_surfaces, cladding_finish, skip_cladding_flood) in [
            (false, false, false),
            (true, false, false),
            (false, false, true),
            (false, true, false),
            (true, true, false),
            (true, true, true),
        ] {
            let f = ShaderFeatures { continuous_surfaces, cladding_finish, skip_cladding_flood, ..base };
            let shader = with_shader_features(f, crate::look::city_shader_source);
            let module = naga::front::wgsl::parse_str(&shader)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&shader)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&shader)));
            assert_eq!(shader.contains("fn fa_wall_chart("), continuous_surfaces);
            assert_eq!(shader.contains("fn cladding_response("), cladding_finish);
            assert_eq!(shader.contains("let coating = cladding_response("), cladding_finish);
            if cladding_finish {
                let tracing = with_shader_features(f, || crate::rt_scene::module_source(""));
                let module = naga::front::wgsl::parse_str(&tracing)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&tracing)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&tracing)));
                assert_eq!(tracing.contains("finish = cladding_response("), f.surface_lighting);
            }
        }
    }
}

#[test]
fn continuous_surface_specialized_landmark_pipeline() {
    use crate::look::{city_shader_source_class, CITY_LANDMARK};
    use wgpu::naga;
    for continuous_surfaces in [false, true] {
        let f = ShaderFeatures {
            continuous_surfaces,
            uv0_maps: true,
            cladding_finish: true,
            surface_lighting: true,
            enclosed_light: true,
            ..ShaderFeatures::ALL
        };
        let src = with_shader_features(f, || city_shader_source_class(CITY_LANDMARK));
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        assert_eq!(src.contains("fn cc0_cladding_tap("), continuous_surfaces);
        assert_eq!(src.contains("const LM_CONTINUOUS_TRIM: bool = true;"), continuous_surfaces);
    }
}

#[test]
fn continuous_surface_gpu_pavilion_gradients_and_mirrors() {
    let features = ShaderFeatures { continuous_surfaces: true, ..ShaderFeatures::NONE };
    let age = with_shader_features(features, || sf_select(crate::wgsl!("facade_age.wgsl")));
    let mut src = age[age.find("struct FaChart {").unwrap()..age.find("struct FaAtlasTap {").unwrap()].to_owned();
    src += crate::wgsl!("surface_frame.wgsl");
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let shift = select(vec3f(0.), vec3f(4951., 0., 3284.), id.y == 1u);
    let p = vec3f(-4952.978523, 54., -3284.455824) + shift;
    let q = vec3f(-4951.520179, 54., -3284.343903) + shift;
    let a = normalize(vec3f(-20., 0., 125.));
    let b = vec3f(0., 0., 1.);
    let n = normalize(mix(a, b, f32(id.x) / 16.));
    let chart = fa_wall_chart(n);
    let u = fa_project(q, chart.t) - fa_project(p, chart.t);
    let v = fa_project(q, chart.side) - fa_project(p, chart.side);
    let i = (id.y * 17u + id.x) * 2u;
    let old = abs(dot(q, fa_frame(b).t) - dot(p, fa_frame(a).t));
    results[i] = vec4f(old, u.x, v.x, length(u - fa_project(q-p, chart.t)) + length(v - fa_project(q-p, chart.side)));
    let du = vec3f(1., 0.4, 0.33);
    let dv = vec3f(0.31, -1., -0.35);
    let t = uv_tangent(n, du);
    let bit = cross(n, t);
    let sign_b = select(-1., 1., dot(dv, bit) > 0.);
    let neutral = fa_slopes(vec2f(0.), vec2f(0.), chart);
    results[i+1u] = vec4f(dot(n,t), length(t), sign_b, length(neutral));
}
"#;
    let Some(samples) = read_grid(src, 17, 2) else { return };
    for (i, v) in samples.iter().enumerate() {
        if i < 17 {
            assert!((v[0] - 458.165).abs() < 0.01, "legacy projection: {v:?}");
        }
        assert!((v[1] - 1.458344).abs() < 0.001 && v[2].abs() < 0.113, "{v:?}");
        assert!(v[3] < 1e-5 && v[4].abs() < 1e-5 && (v[5]-1.).abs() < 1e-5, "{v:?}");
        assert_eq!(&v[6..], &[-1., 0.]);
    }
    eprintln!("Pavilion world {:?}, translated {:?}", samples[0], samples[17]);
}

#[test]
fn continuous_surface_gpu_relief_tracks_mirrors_without_shear_or_scale_bias() {
    let mut src = crate::wgsl!("surface_frame.wgsl").to_owned();
    src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let n = vec3f(0., 0., 1.);
    let px = vec3f(2., 0., .4);
    let py = vec3f(.8, 1., -.3);
    let scale = select(1., 1e-7, id.x > 1u);
    let handedness = select(1., -1., (id.x & 1u) != 0u);
    let dx = vec2f(3., 0.) * scale;
    let dy = vec2f(.7, handedness) * scale;
    let bump = vec3f(.3, .4, sqrt(.75));
    let hit = uv_relief(n, px, py, dx, dy, bump, 1.);
    let reversed = uv_relief(n, py, px, dy, dx, bump, 1.);
    let i = 2u * id.x;
    results[i] = vec4f(hit, length(hit - reversed));
    results[i+1u] = vec4f(
        distance(n, uv_relief(n, px, py, dx, dx * 2., bump, 1.)),
        distance(n, uv_relief(n, n, py, dx, dy, bump, 1.)),
        distance(n, uv_relief(n, px, px, dx, dy, bump, 1.)),
        distance(n, uv_relief(n, px, py, dx, dy, vec3f(0.,0.,1.), 1.)));
}
"#;
    let Some(samples) = read_grid(src, 4, 1) else { return };
    for (i, v) in samples.iter().enumerate() {
        let y = if i % 2 == 0 { -0.4 } else { 0.4 };
        assert!((v[0] - 0.3).abs() < 1e-5 && (v[1] - y).abs() < 1e-5, "{v:?}");
        assert!((v[2] - 0.75f32.sqrt()).abs() < 1e-5, "{v:?}");
        assert!(v[3..].iter().all(|e| e.abs() < 1e-5), "{v:?}");
    }
}

pub(crate) fn read_grid(src: String, steps: u32, views: u32) -> Option<Vec<[f32; 8]>> {
    read_grid_with_input(src, steps, views, None)
}

pub(crate) fn read_grid_with_input(src: String, steps: u32, views: u32, input: Option<(u32, &[u8])>) -> Option<Vec<[f32; 8]>> {
    use wgpu::util::DeviceExt;
    let shader = wgpu::naga::front::wgsl::parse_str(&src)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&shader)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));

    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP energy GPU readback: {e}");
            return None;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("energy integration"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("furnace"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = u64::from(steps * views) * 32;
    let buffer = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }];
    let data = input.map(|(binding, contents)| (binding, d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("test input"), contents, usage: wgpu::BufferUsages::STORAGE,
    })));
    if let Some((binding, buffer)) = &data {
        entries.push(wgpu::BindGroupEntry { binding: *binding, resource: buffer.as_entire_binding() });
    }
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(steps, views, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    ctx.queue.submit([enc.finish()]);
    let got: Vec<[f32; 8]> =
        bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
    assert_eq!(got.len(), (steps * views) as usize);
    Some(got)
}

fn check_furnace(got: &[[f32; 8]], steps: u32) {
    const EPS: f32 = 1e-5;
    for (i, row) in got.iter().enumerate() {
        let step = i as u32 % steps;
        let view = i as u32 / steps;
        let [wr, wg, wb, single, r, g, b, extra_sq] = *row;
        assert!(
            row.iter().all(|x| x.is_finite()),
            "non-finite at {step}, {view}: {row:?}"
        );
        for extra in [wr, wg, wb] {
            assert!(
                extra >= -EPS && (single + extra - 1.0).abs() < EPS,
                "white at {step}, {view}: {row:?}"
            );
        }
        assert!(
            r <= 1.0 + EPS && r > g && g > b && b >= 0.0,
            "colour at {step}, {view}: {row:?}"
        );
        if step == 0 {
            assert!(
                wr.abs().max(wg.abs()).max(wb.abs()) < EPS && extra_sq < EPS * EPS,
                "smooth at {view}: {row:?}"
            );
        } else {
            assert!(
                wr > 0.0 && extra_sq > 0.0,
                "missing scatter at {step}, {view}: {row:?}"
            );
        }
    }
}

#[test]
fn stable_shadows_gpu_track_the_same_receiver_through_both_splits() {
    use eo_look::shadow::{CascadeCamera, MAP_SIZE, fit_cascades};
    use crate::camera::{GAME_FAR_M, GAME_FOV_Y_DEG, GAME_NEAR_M};
    let cam = CascadeCamera {
        eye: [0.; 3], forward: [0., 0., -1.], right: [1., 0., 0.], up: [0., 1., 0.],
        fov_y_deg: GAME_FOV_Y_DEG as f64, aspect: 16. / 9.,
        near: GAME_NEAR_M as f64, far: GAME_FAR_M as f64,
    };
    let [a, b, c] = fit_cascades(&cam, [0., 0., 1.], MAP_SIZE);
    let source = |stable_shadows, fast: bool, contact: bool| {
        let features = ShaderFeatures { stable_shadows, soft_shadows: true, ..ShaderFeatures::NONE };
        let light = with_shader_features(features, || sf_select(crate::wgsl!("look_light.wgsl")));
        let mut src = crate::look::shadow_wgsl(crate::look::ShadowLevels::Full);
        src += &format!("fn transport_fast() -> bool {{ return {fast}; }}\nconst CONTACT_HARDENING = {contact};\n");
        for line in features.wgsl().lines().filter(|l| l.starts_with("const PS_") || l.starts_with("const SF_Z_STABILIZE:")) {
            src.push_str(line);
            src.push('\n');
        }
        let common = crate::wgsl!("look_common.wgsl");
        for name in ["lk_smooth", "lk_lx_on", "lk_regional_view", "transport_enabled"] {
            let start = common.find(&format!("fn {name}(")).unwrap();
            let end = start + common[start..].find("\n}").unwrap() + 2;
            src.push_str(&common[start..end]);
            src.push('\n');
        }
        // Include the full production PCSS, 3x3 tent, blend and split dispatch.
        src.push_str(&light[light.find("fn lk_cascade(").unwrap()..light.find("fn lk_ggx(").unwrap()]);
        src += &format!(
            "const SPLIT = vec4f({:.8}, {:.8}, {:.8}, 140.);\nconst TEXEL = vec3f({:.9}, {:.9}, {:.9});\n",
            a.split_far, b.split_far, c.split_far, a.texel_world, b.texel_world, c.texel_world,
        );
        src += r#"
const LX_BIT_CASCADE_BLEND = 1u;
const SF_LX_BITS = LX_BIT_CASCADE_BLEND;
const SF_SOFT_SHADOWS = true;
const SF_RT_SHADOWS = false;
const SF_PHOTOREAL = false;
struct MeterLook {
    key_dir: vec4f, cam_pos: vec4f, cam_fwd: vec4f, ao_params: vec4f, lx: array<vec4f, 28>,
    cascade_bias: array<vec4f, 3>, cascade_vp: array<mat4x4f, 3>, cascade_split: vec4f, shadow_tint: vec4f,
}
struct MeterFrame { view_proj: mat4x4f, copy_step: vec4f }
var<private> look: MeterLook;
var<private> frame: MeterFrame;
@group(0) @binding(0) var<storage,read_write> samples: array<f32>;
@group(0) @binding(1) var lk_shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var lk_shadow_cmp: sampler_comparison;
@group(0) @binding(3) var lk_ao: texture_2d<f32>;
fn lk_far_on() -> bool { return false; }
fn lk_far_shadow(p: vec3f, n: vec3f) -> f32 { return 1.; }

// The same straight blocker at the edge of the centre texel in all
// three maps. Move the receiver relative to it in metres, then the
// camera relative to the receiver. All reads are linear visibility.
fn sample_shadow(dx: f32, depth: f32, soft: bool, atlas: vec2f) -> f32 {
    look.cam_pos = vec4f(0., 0., depth, 1.);
    let shift = atlas * vec2f(2., -2.) / vec2f(textureDimensions(lk_shadow_map));
    for (var c = 0; c < 3; c++) {
        let sx = 2. / (f32(textureDimensions(lk_shadow_map).x) * TEXEL[c]);
        look.cascade_bias[c] = vec4f(0., 0., TEXEL[c], 500.);
        look.cascade_vp[c] = mat4x4f(vec4f(sx,0.,0.,0.), vec4f(0.,sx,0.,0.),
            vec4f(0.,0.,-.002,0.), vec4f(dx*sx + shift.x, shift.y, .5, 1.));
    }
    return lk_shadow_ex(vec3f(0.), vec3f(0., 0., 1.), soft);
}

@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let sp = vec2f(880.5 + f32(i), 550.5) / vec2f(textureDimensions(lk_ao)) - 1.;
    frame.view_proj[3] = vec4f(sp.x, -sp.y, 0., 1.);
    look.key_dir = vec4f(0., 0., 1., 1.);
    look.cam_fwd = vec4f(0., 0., -1., 0.);
    look.ao_params.y = .001;
    look.cascade_split = SPLIT;
    look.lx[0].x = bitcast<f32>(LX_BIT_CASCADE_BLEND);
    look.lx[27].y = select(0., 64., CONTACT_HARDENING);
    var dx = 0.;
    var depth = 15.;
    if (id.y < 4u) {
        let seam = id.y / 2u;
        depth = SPLIT[seam] + select(-.001, .001, (id.y & 1u) != 0u);
        dx = .75 * TEXEL[seam + 1u];
    } else if (id.y == 5u || id.y == 6u) {
        dx = select(-.4, .4, id.y == 6u);
    } else if (id.y == 7u) {
        dx = .75 * TEXEL.y;
        depth = SPLIT.x + .001;
    }
    let index = 8u * i + id.y;
    if (id.z == 0u) {
        samples[index] = sample_shadow(dx, depth, id.y != 7u, vec2f(0.));
        return;
    }
    // Pairs of a blocker and its complementary opening, centred on
    // texels 96 and 32. Pan a quarter texel across the contact pair
    // in each of the two cascades with a six-texel search radius.
    let pair = id.y / 2u;
    let slot = (id.y & 1u) != 0u;
    let x = select(32.5, -31.5, slot);
    let y = select(select(-39.5, -15.5, pair == 2u), 40.5, pair == 3u);
    let jitter = select(0., (f32(i % 32u) / 31. - .5) * .25, pair < 2u);
    let vd = select(15., 45., i >= 32u && pair != 3u);
    samples[arrayLength(&samples) / 2u + index] = sample_shadow(0., vd, pair != 1u, vec2f(x + jitter, y));
}
"#;
        src
    };
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP shadow GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let (off, contact_off) = shadow_strip(&ctx, source(false, false, false));
    let (on, contact_on) = shadow_strip(&ctx, source(true, false, false));
    let reference = shadow_strip(&ctx, source(true, false, true));
    let fast = shadow_strip(&ctx, source(true, true, true));
    for (a, b) in reference.0.iter().chain(&reference.1).zip(fast.0.iter().chain(&fast.1)) {
        assert!(a.iter().zip(b).all(|(x,y)| (x-y).abs() <= 1e-6), "nearest blocker {a:?} {b:?}");
    }
    let jumps = |samples: &[[f32; 8]]| {
        let mut worst = [0.0f32; 3];
        for (i, v) in samples.iter().enumerate() {
            assert!(v.iter().all(|x| (0.0..=1.00001).contains(x)));
            worst[0] = worst[0].max((v[0] - v[1]).abs());
            worst[1] = worst[1].max((v[2] - v[3]).abs());
            if i > 0 { worst[2] = worst[2].max((v[4] - samples[i - 1][4]).abs()); }
        }
        worst
    };
    let before = jumps(&off);
    let after = jumps(&on);
    let disc = [b, c].map(|level| eo_look::penumbra::disc_share_past_edge(0.75 * level.texel_world, 35.) as f32);
    eprintln!("PCSS split 1/2 and one-pixel pan jumps {before:?} -> {after:?}, visibility {:?}, solar disc {disc:?}", on[0]);
    assert!(before[0] > 0.15 && before[1] > 0.05 && before[2] > 0.05);
    assert!(after.iter().all(|&v| v < 0.001));
    for (a, z) in off.iter().zip(&on) {
        assert!((z[1] - disc[0]).abs() < 0.05 && (z[3] - disc[1]).abs() < 0.05);
        assert!((z[4] - 0.5).abs() < 0.025);
        assert_eq!(&z[5..], &a[5..]);
        assert!(z[5] < 0.001 && z[6] > 0.999 && (z[7] - 0.875).abs() < 0.005);
    }
    // At one metre a disc radius of 4.66 mm fits inside either
    // 3x3 patch, including the receiver's subpixel translations.
    assert!(0.5 * eo_look::penumbra::tan_diameter() < a.texel_world);
    eprintln!("PCSS blocker/slot 3x3 soft, hard, 1x1, distant {:?} -> {:?}", contact_off[0], contact_on[0]);
    for (old, new) in contact_off.iter().zip(&contact_on) {
        assert!(old[0] > 0.999 && old[1] < 0.001, "ring miss control {old:?}");
        assert_eq!(&new[2..4], &old[2..4]); // unmodified fast path
        assert!(new[2] < 0.001 && new[3] > 0.999);
        assert_eq!(&new[..2], &new[2..4], "contact mismatch {new:?}");
        assert!(old[4] > 0.999 && old[5] < 0.001);
        // A single centred texel carries one quarter of the tent.
        assert!((new[4] - 0.75).abs() < 0.005 && (new[5] - 0.25).abs() < 0.005);
        // At 35 m the same small object covers only part of the disc.
        // This rules out forcing the contact tent at all distances.
        assert!(new[6] > 0.5 && new[6] < 0.999 && new[7] > 0.001 && new[7] < 0.5);
        assert!((new[6] + new[7] - 1.).abs() < 0.005);
    }
}

// Real Depth16Unorm comparison hardware and the game's sampler. A compact
// window has the original texel pitches. The centre strip has no caster
// at x >= 64 and a 35 m blocker on the left. Three separate patches in
// the corners test opposite depth patterns at 1 m and 35 m.
fn shadow_strip(ctx: &crate::GpuContext, src: String) -> (Vec<[f32; 8]>, Vec<[f32; 8]>) {
    let parsed = wgpu::naga::front::wgsl::parse_str(&src)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let info = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    ).validate(&parsed).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cascade split and camera pan"), source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &module, entry_point: Some("furnace"),
        compilation_options: Default::default(), cache: None,
    });
    let texture = |width, height, depth_or_array_layers, format| d.create_texture(&wgpu::TextureDescriptor {
        label: None, size: wgpu::Extent3d { width, height, depth_or_array_layers },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let map = texture(128, 128, 3, crate::look::SHADOW_FORMAT);
    let texels: Vec<u16> = (0..128 * 128 * 3).map(|i: i32| {
        let x = i % 128;
        let y = (i / 128) % 128;
        let dx = (x % 64 - 32).abs();
        let patch = (dx <= 1 && ((y - 24).abs() <= 1 || (y - 104).abs() <= 1))
            || (dx == 0 && y == 48);
        if (x < 64) == patch {
            u16::MAX
        } else if y < 56 {
            32636 // (.5 - 1/500) * 65535
        } else {
            28180 // (.5 - 35/500) * 65535
        }
    }).collect();
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &map, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::DepthOnly },
        bytemuck::cast_slice(&texels),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(128) },
        map.size(),
    );
    let depth = map.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default()
    });
    let ao = texture(960, 540, 1, wgpu::TextureFormat::R8Unorm).create_view(&Default::default());
    let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual), ..Default::default()
    });
    const STEPS: u32 = 64;
    let size = u64::from(STEPS) * 2 * 32;
    let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    // Match the inferred layout. The local lamp probe supplies its own AO value,
    // so its entry point need not read every resource used by the cascade probe.
    let entry = parsed.entry_points.iter().position(|e| e.name == "furnace").unwrap();
    let used = info.get_entry_point(entry);
    let entries: Vec<_> = [
        wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth) },
        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&ao) },
    ].into_iter().filter(|e| parsed.global_variables.iter().any(|(handle, var)| {
        var.binding.as_ref().is_some_and(|b| b.group == 0 && b.binding == e.binding) && !used[handle].is_empty()
    })).collect();
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(STEPS, 8, 2);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    ctx.queue.submit([enc.finish()]);
    let mut rows = bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &read).unwrap());
    assert_eq!(rows.len(), 2 * STEPS as usize);
    let contact = rows.split_off(STEPS as usize);
    (rows, contact)
}
