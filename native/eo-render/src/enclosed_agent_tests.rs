use crate::look::{ShaderFeatures, sf_select, with_shader_features};
use wgpu::naga;

#[test]
fn enclosed_light_validates_combined_people_and_stripped_car_shaders() {
    let indoor = ShaderFeatures {
        enclosed_light: true,
        interior_volumes: true,
        ..ShaderFeatures::NONE
    };
    // The split car pipeline deliberately omits interior volumes on Metal.
    let cars = ShaderFeatures {
        interior_volumes: false,
        garage_lights: true,
        car_materials: true,
        car_finish: true,
        ..indoor
    };
    let off = ShaderFeatures {
        enclosed_light: false,
        ..indoor
    };
    for (label, pipe, features) in [
        ("disabled", 0, off),
        ("combined", 0, indoor),
        ("cars", 1, cars),
        ("generated people", 2, indoor),
    ] {
        let src = with_shader_features(features, || {
            let draw = super::draw_source(pipe == 2).replacen(
                "const AG_PIPE: u32 = 0u;",
                &format!("const AG_PIPE: u32 = {pipe}u;"),
                1,
            );
            assert_eq!(
                draw.contains("lk_outdoor_visibility"),
                features.enclosed_light,
                "{label}"
            );
            format!(
                "{}\n{}\n{}\n{}\n{}\n{draw}\n{}",
                super::agents_city_source_for(features.interior_volumes, pipe == 2),
                super::people_shading_wgsl(),
                super::car_wgsl(),
                crate::wgsl!("agents_types.wgsl"),
                crate::wgsl!("agents_common.wgsl"),
                sf_select(crate::wgsl!("sky_velocity.wgsl")),
            )
        });
        assert_eq!(
            src.contains("fn iv_eval("),
            features.interior_volumes,
            "{label}"
        );
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
    }
}
