use crate::metal_energy_tests::read_grid;

fn shader(functions: &[&str]) -> String {
    let light = crate::wgsl!("look_light.wgsl");
    let mut src =
        String::from("@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;\n");
    for name in functions {
        let body = &light[light.find(&format!("fn {name}(")).unwrap()..];
        src.push_str(&body[..body.find("\n}").unwrap() + 2]);
        src.push('\n');
    }
    src
}

#[test]
fn transport_fast_matches_the_reflection_and_sky_blend_boundaries() {
    let mut src = shader(&[
        "lk_dfg",
        "lk_environment_dfg",
        "lk_overcast_sky",
        "lk_dielectric_albedo",
        "lk_sky_spec",
        "lk_surface_sky",
    ]);
    let common = crate::wgsl!("look_common.wgsl");
    for name in ["lk_rough_albedo", "lk_glossy_albedo"] {
        let body = &common[common.find(&format!("fn {name}(")).unwrap()..];
        src.push_str(&body[..body.find("\n}").unwrap() + 2]);
        src.push('\n');
    }
    src += r#"
const LK_PI: f32 = 3.14159265359;
const ground = vec3f(.13, .26, .33);
var<private> fast: bool;
var<private> daylight: f32;
fn transport_fast() -> bool { return fast; }
fn lk_phys() -> f32 { return daylight; }
fn lk_phys_sky(d: vec3f) -> vec3f {
    return mix(ground, vec3f(.28, .36, 1.), smoothstep(-.03, .02, d.y));
}
fn lk_sky_sample(d: vec3f) -> vec3f { return vec3f(.42, .54, .68); }
fn sample_lighting(nv: f32, rough: f32, y: f32, weight: f32) -> vec4f {
    let fit = lk_environment_dfg(nv, rough, weight);
    let sky = lk_surface_sky(vec3f(0.,y,0.), ground, .67);
    let pigment = lk_dielectric_albedo(vec3f(rough));
    return vec4f(fit, lk_overcast_sky(y), dot(sky,pigment));
}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let nv = array<f32, 7>(.01, .1, .11, .1499, .15, .68, 1.)[id.x % 7u];
    let rough = array<f32, 9>(.02, .06, .4999, .50, .51, .52, .70, .71, 1.)[id.x / 7u];
    let y = array<f32, 6>(-1., -.03, -.0299, 0., .02, 1.)[id.y % 6u];
    daylight = array<f32, 3>(0., .75, 1.)[id.y / 6u % 3u];
    let weight = array<f32, 3>(0., .5, 1.)[id.y / 18u];
    let i = 2u * (id.x + 63u*id.y);
    fast = false;
    results[i] = sample_lighting(nv, rough, y, weight);
    fast = true;
    results[i + 1u] = sample_lighting(nv, rough, y, weight);
}
"#;
    let Some(rows) = read_grid(src, 63, 54) else {
        return;
    };
    for r in rows {
        for k in 0..4 {
            assert!((r[k] - r[k + 4]).abs() < 1e-6, "{r:?}");
        }
    }
}

#[test]
fn reflection_matches_both_sky_models_across_the_horizon() {
    let mut src = shader(&["lk_sky_spec", "lk_surface_sky"]);
    src += r#"
const ground = vec3f(.13, .26, .33);
var<private> daylight: f32;
fn lk_phys() -> f32 { return daylight; }
fn lk_phys_sky(d: vec3f) -> vec3f {
    return mix(ground, vec3f(.28, .36, 1.), smoothstep(-.03, .02, d.y));
}
fn lk_sky_sample(d: vec3f) -> vec3f { return vec3f(.42, .54, .68); }
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let y = array<f32, 6>(-1., -.03, -.0299, 0., .02, 1.)[id.x];
    let ray = vec3f(0., y, 0.);
    daylight = array<f32, 4>(0., .75, .9999, 1.)[id.y % 4u];
    let sharp = array<f32, 3>(0., .67, 1.)[id.y / 4u];
    let i = 2u * (id.x + 6u * id.y);
    let both = mix(lk_sky_sample(ray), lk_phys_sky(ray), daylight);
    results[i] = vec4f(mix(ground, both, sharp), 1.);
    results[i + 1u] = vec4f(lk_surface_sky(ray, ground, sharp), 1.);
}
"#;
    let Some(rows) = read_grid(src, 6, 12) else {
        return;
    };
    for r in rows {
        for k in 0..3 {
            assert!((r[k] - r[k + 4]).abs() < 1e-6, "{r:?}");
        }
    }
}

#[test]
fn dielectric_furnace_reserves_energy_for_ggx() {
    let mut src = shader(&["lk_diffuse_transmission", "lk_ggx_single", "lk_ggx"]);
    src += "const SF_MS_GGX = true; const SF_ONE_BRDF = false; const LK_PI: f32 = 3.14159265359;\n";
    src += &crate::brdf::wgsl();
    // Integrate the light received from an isotropic environment with a
    // white, nonabsorbing substrate. The legacy full Lambert term by itself
    // returns 1, so any specular energy on top exceeded the incident power.
    src += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let nv = array<f32, 4>(.20, .40, .70, 1.)[id.x];
    let rough = array<f32, 4>(.4, .6, .8, 1.)[id.y];
    let n = vec3f(0., 0., 1.);
    let v = vec3f(sqrt(1.-nv*nv), 0., nv);
    let f0 = vec3f(.02, .04, .08);
    var energy = vec3f(0.);
    var spec = vec3f(0.);
    var error = 0.;
    for (var i = 0u; i < 64u; i++) {
        let nl = (f32(i) + 0.5) / 64.;
        let t = lk_diffuse_transmission(f0, rough, nv, nl);
        error = max(error, length(t - lk_diffuse_transmission(f0, rough, nl, nv)));
        energy += t * (2. * nl / 64.);
        for (var j = 0u; j < 128u; j++) {
            let phi = 2. * LK_PI * (f32(j) + .5) / 128.;
            let l = vec3f(vec2f(cos(phi), sin(phi)) * sqrt(1. - nl*nl), nl);
            spec += lk_ggx(n, v, l, f0, rough) * (2. * LK_PI * nl / 8192.);
        }
    }
    let k = 2u * (id.y * 4u + id.x);
    results[k] = vec4f(energy + spec, error);
    results[k+1u] = vec4f(spec, lk_diffuse_transmission(f0, 0., 1., 1.).g);
}
"#;
    let Some(rows) = read_grid(src, 4, 4) else {
        return;
    };
    for r in rows {
        assert!(r[..3].iter().all(|v| (0.5..=1.).contains(v)), "{r:?}");
        assert!(r[3] < 1e-5, "reciprocity {r:?}");
        assert!(r[4] > 0. && r[4] < r[5] && r[5] < r[6], "{r:?}");
        assert!((r[7] - 0.96 * 0.96).abs() < 1e-5, "{r:?}");
    }
}

#[test]
fn pigment_knees_preserve_variation_and_in_range_greys() {
    let mut src = shader(&["lk_dielectric_albedo"]);
    src += "fn transport_fast() -> bool { return true; }\n";
    src += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let x = f32(id.x) / 100.;
    results[id.x * 2u] = vec4f(lk_dielectric_albedo(vec3f(x, .18, x)), x);
    results[id.x * 2u + 1u] = vec4f(lk_dielectric_albedo(vec3f(-1., 2., 4.)), 0.);
}
"#;
    let Some(rows) = read_grid(src, 121, 1) else {
        return;
    };
    let mut previous = 0.;
    for r in rows {
        assert!(r[0] > previous && r[0] == r[2], "{r:?}");
        assert!((r[1] - 0.18).abs() < 1e-6, "{r:?}");
        if (0.06..=0.70).contains(&r[3]) {
            assert!((r[0] - r[3]).abs() < 1e-6, "{r:?}");
        }
        assert!(
            (r[4] - 0.03).abs() < 1e-6 && r[5] < r[6] && r[6] < 0.85,
            "{r:?}"
        );
        previous = r[0];
    }
}

#[test]
fn reflection_moves_from_mirror_to_normal_and_stays_above_geometry() {
    let mut src = shader(&["lk_environment_ray"]);
    src += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let r = f32(id.x) / 16.;
    let n = vec3f(0., 0., 1.);
    let v = vec3f(.8, 0., .6);
    // A normal tilted enough to send a mirror reflection into the wall.
    let tilted = normalize(vec3f(-.5, 0., 1.));
    let ray = lk_environment_ray(n, n, v, r);
    let safe = lk_environment_ray(tilted, n, v, r);
    results[id.x * 2u] = vec4f(ray, length(ray));
    results[id.x * 2u + 1u] = vec4f(safe, length(safe));
}
"#;
    let Some(rows) = read_grid(src, 17, 1) else {
        return;
    };
    assert!((rows[0][0] + 0.8).abs() < 1e-5 && (rows[0][2] - 0.6).abs() < 1e-5);
    assert!((rows[16][2] - 1.).abs() < 1e-5);
    assert!(rows.windows(2).all(|pair| pair[1][2] > pair[0][2]));
    for r in rows {
        assert!(
            r[6] >= 0. && (r[7] - 1.).abs() < 1e-5 && (r[3] - 1.).abs() < 1e-5,
            "{r:?}"
        );
    }
}
