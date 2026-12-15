//! The material evaluator is linked into both the camera shaders and ray-hit shaders.
//! Exercise production specialization, including pipelines that strip UV0 or lighting.
use crate::cache_visibility_test::validate;
use crate::look::{self, ShaderFeatures, with_shader_features};

fn check(pass: &str, source: String) {
    eprintln!("Validating {pass}");
    validate(&source);
}

/// Resolved marks change slope and roughness. After minification only the
/// directional highlight remains. Exercise the production WGSL on the GPU.
#[test]
fn brushed_grain_filters_before_aliasing() {
    let features = ShaderFeatures {
        physical_materials: true,
        brushed_metal: true,
        ..ShaderFeatures::NONE
    };
    let light = with_shader_features(features, look::city_shader_source);
    let mut src = String::from("const LK_PI = 3.14159265359;\n");
    for start in ["struct Surface {", "fn sky_hash1(", "fn pbr_aniso("] {
        let body = &light[light.find(start).unwrap()..];
        src.push_str(&body[..body.find("\n}").unwrap() + 2]);
        src.push('\n');
    }
    src.push_str(crate::wgsl!("brushed.wgsl"));
    src.push_str(
        r#"
@group(0) @binding(0) var<storage, read_write> values: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    var s: Surface;
    let n = vec3f(0.,0.,1.);
    s.n = n;
    s.alpha = 1.;
    s.rough = 0.32;
    s.metal = select(1.,0.,id.y == 2u);
    s.albedo = vec3f(0.5);
    let p = vec3f(0.12 + f32(id.x % 8u)*0.09, f32(id.x)*0.013, 0.);
    let up = vec3f(0.,1.,0.);
    let right = vec3f(1.,0.,0.);
    let width = select(select(0.001,0.02,id.y == 1u),0.0075,id.y == 3u);
    brushed_local(&s, p, width, n, up, right);
    let offset = 2u * (id.y*128u+id.x);
    values[offset] = vec4f(s.rough, s.n.xy, brushed_lobe.w);
    let lamp = normalize(n + up*0.4);
    let gloss = pbr_aniso(n,n,lamp,0.32,vec3f(0.5),brushed_lobe.xyz,brushed_lobe.w);
    let across = pbr_aniso(n,n,lamp,0.32,vec3f(0.5),right,brushed_lobe.w);
    values[offset+1u] = vec4f(gloss.r,across.r,s.albedo.r,length(s.n));
}
"#,
    );
    let Some(rows) = crate::metal_energy_tests::read_grid(src, 128, 4) else {
        return;
    };
    for row in &rows {
        assert!(row.iter().all(|x| x.is_finite()) && (row[7] - 1.).abs() < 1e-5);
    }
    let (near, rest) = rows.split_at(128);
    let (rest, handling) = rest.split_at(256);
    let (far, seal) = rest.split_at(128);
    // With the mill lines unresolved, only the broader changes in gloss
    // should remain. They must not stain the albedo or perturb the ray.
    assert!(handling.iter().any(|r| (r[0] - handling[0][0]).abs() > 0.003));
    assert!(handling.iter().all(|r| r[1] == 0. && r[2] == 0. && r[6] == 0.5));
    assert!(near.iter().any(|r| (r[0] - 0.32).abs() > 0.005 && r[2].abs() > 0.001));
    assert!(near.iter().all(|r| r[1].abs() < 1e-6));
    assert!(near.iter().any(|r| r[0] < 0.29), "exposed metal should reflect more clearly");
    assert!(near.iter().any(|r| r[0] > 0.34 && r[6] < 0.485), "localized dull deposits");
    assert!(far.iter().all(|r| r[3] > 0. && r[4] > r[5]));
    assert!(seal.iter().all(|r| r[3] == 0.));
    for row in rest {
        assert_eq!(row[..3], [0.32, 0., 0.]);
        assert_eq!(row[6], 0.5);
    }
}

#[test]
fn physical_materials_raster_pipelines() {
    let features = ShaderFeatures {
        physical_materials: true,
        surface_lighting: true,
        uv0_maps: true,
        rt_gi: true,
        rt_reflect: true,
        rt_shadows: true,
        glass_rt: true,
        interior_volumes: true,
        interior_pbr: true,
        supermarket: true,
        photoreal: true,
        ..ShaderFeatures::ALL
    };
    with_shader_features(features, || {
        check("city", look::city_shader_source());
        for (pass, class) in [
            ("general", look::CITY_GENERAL),
            ("street", look::CITY_STREET),
            ("landmark", look::CITY_LANDMARK),
            ("special", look::CITY_SPECIAL),
            ("glass", look::CITY_GLASS),
        ] {
            check(pass, look::city_shader_source_class_split(class, true));
        }
        check("probe", look::city_shader_source_probe());
        check("blend", look::city_shader_source_blend());
        check(
            "blend with rays",
            look::city_shader_source_blend_rt(&crate::rt_scene::city_blend_trace_wgsl(2)),
        );
        check("props", crate::props::prop_draw_source());
        check("agents", crate::agents::physical_materials_test_source());
        check(
            "far",
            format!(
                "{}\n{}{}",
                look::city_shader_source_far(),
                crate::hlod::far_constants_wgsl(&crate::hlod::HlodOptions::default()),
                crate::hlod::draw_wgsl()
            ),
        );
    });
}

#[test]
fn physical_materials_without_ray_tracing() {
    for (physical_materials, surface_lighting, uv0_maps) in [
        (false, true, true),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        let features = ShaderFeatures {
            physical_materials,
            surface_lighting,
            uv0_maps,
            ..ShaderFeatures::NONE
        };
        with_shader_features(features, || {
            check("city", look::city_shader_source());
            check("props", crate::props::prop_draw_source());
            check("agents", crate::agents::physical_materials_test_source());
        });
    }
}

#[test]
fn physical_materials_ray_pipelines() {
    for (physical_materials, surface_lighting, uv0_maps, interior_volumes) in [
        (false, true, true, false),
        (true, false, true, false),
        (true, true, false, false),
        (true, true, true, true),
    ] {
        let f = ShaderFeatures {
            stable_reflections: true,
            drs: interior_volumes,
            physical_materials,
            surface_lighting,
            uv0_maps,
            interior_volumes,
            rt_shadows: true,
            rt_reflect: true,
            rt_gi: true,
            rt_refine: interior_volumes,
            hybrid_reflect: interior_volumes,
            radiance_cache: interior_volumes,
            interior_pbr: interior_volumes,
            supermarket: interior_volumes,
            ..ShaderFeatures::NONE
        };
        with_shader_features(ShaderFeatures { stable_reflections: false, ..f }, || {
            check("legacy reflection history", crate::rt_reflect::shader_source());
            check("legacy reflection upsample", crate::rt_composite::shader_source());
        });
        with_shader_features(f, || {
            check("shadows", crate::rt_shadow::shader_source());
            check("reflections", crate::rt_reflect::shader_source());
            check("indirect lighting", crate::rt_gi::shader_source());
            check("composite", crate::rt_composite::shader_source());
            if f.radiance_cache {
                check("probe update", crate::radiance_cache::shader_source());
            }
        });
        with_shader_features(
            ShaderFeatures {
                path_trace: true,
                rt_gi: false,
                ..f
            },
            || {
                check("path tracing", crate::rt_path_trace::shader_source());
            },
        );
    }
}
