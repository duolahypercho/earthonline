//! (`--night-light`, the night-light track) The switch's shader code: compiled into every
//! pipeline that lights the street with it on (the city's classes, the far layer, the props,
//! the agents, the sky's luminaires) and validating there, and out of every one without it
//! (none of its names left: the shaders as before).

use eo_render::ambient::ShaderLevels;
use eo_render::look::{self, ShaderFeatures, ShadowLevels};
use wgpu::naga;

fn validate(label: &str, src: &str) {
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&m)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
}

fn sources() -> Vec<(&'static str, String)> {
    vec![
        ("city", look::city_shader_source()),
        ("city general", look::city_shader_source_class(look::CITY_GENERAL)),
        ("city street", look::city_shader_source_class(look::CITY_STREET)),
        ("city landmark", look::city_shader_source_class(look::CITY_LANDMARK)),
        ("city blend", look::city_shader_source_blend()),
        ("far", look::city_shader_source_far()),
        ("props base", look::props_city_base_source()),
        ("agents", look::city_shader_source_variant_probes(ShaderLevels::Plane, ShadowLevels::Near, false)),
        ("sky fx", format!("{}\n{}", look::look_common_source(), include_str!("../src/sky_fx.wgsl"))),
    ]
}

#[test]
fn the_night_light_compiles_in_with_its_switch_and_out_without() {
    assert!(!ShaderFeatures::ALL.night_light && !ShaderFeatures::NONE.night_light, "opt-in: in neither set");
    for night_light in [false, true] {
        let f = ShaderFeatures { night_light, ..ShaderFeatures::ALL };
        look::with_shader_features(f, || {
            for (label, src) in sources() {
                let what = format!("{label} (night_light {night_light})");
                validate(&what, &src);
                assert!(src.contains(&format!("const SF_NIGHT_LIGHT: bool = {night_light};")), "{what}: the constant");
                assert!(!src.contains("// sf:NIGHT_LIGHT"), "{what}: a marker left");
                if !night_light {
                    for name in ["sky_nl_", "lk_nl_", "SKY_NL_", "LK_NL_"] {
                        assert!(!src.contains(name), "{what}: {name} compiled in without the switch");
                    }
                }
            }
            // the street's pipelines carry the low beam's and the far pools' code with the switch
            let street = look::city_shader_source_class(look::CITY_STREET);
            assert_eq!(street.contains("fn sky_nl_low_beam("), night_light);
            assert_eq!(street.contains("fn lk_nl_far_pools("), night_light);
        });
    }
}

/// (`--night-light`) The light gather (sky_lights.wgsl, its block selected by text: the
/// gather takes none of the look's constants) validates with the switch's palette hunk in
/// and out, and without the switch carries none of it.
#[test]
fn the_gather_validates_with_the_switch_and_without() {
    for night_light in [false, true] {
        let f = ShaderFeatures { night_light, ..ShaderFeatures::ALL };
        let src = look::with_shader_features(f, || {
            format!(
                "{}\n{}\nconst LT_TILE_M: f32 = 1.0;\n{}{}",
                include_str!("../src/sky_common.wgsl"),
                eo_render::sky::sea_wgsl(),
                eo_render::shop_lights::wgsl() + &eo_render::sky::cine_lamps_wgsl(true) + &eo_render::sky::night_photometry_wgsl() + &eo_render::sky::lamp_bounce_wgsl() + &eo_render::sky::lamp_units_wgsl(),
                look::sf_select(include_str!("../src/sky_lights.wgsl"))
            )
        });
        validate(&format!("gather (night_light {night_light})"), &src);
        assert_eq!(src.contains("(`--night-light`, an append-only hunk"), night_light, "the palette hunk");
    }
}
