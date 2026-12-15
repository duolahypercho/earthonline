//! Verification tests for `--game-cinematic` / `--no-game-cinematic` (`SF_GAME_CINEMATIC`):
//! 1. Naga WGSL validation across city, street, props, GTAO/SSGI, and cine-camera post shaders
//!    with `game_cinematic: true` alongside full `--play-look` + `--streetscape-look` + `--real-paving`
//!    features (including `taa_polish = false` and `taa_polish = true` permutations).
//! 2. Kill-switch OFF parity: `LookOptions::default()`, `ShaderFeatures::NONE`, and `ShaderFeatures::ALL`
//!    keep `game_cinematic == false` and emit `const SF_GAME_CINEMATIC: bool = false;`.

use eo_render::ambient::ShaderLevels;
use eo_render::look::{
    self, AAA_ALL, CITY_GENERAL, CITY_STREET, LookOptions, NATURE_ALL, STREET_AGGREGATE,
    STREET_GLARE, STREET_WEAR, STREETSCAPE_LOOK, ShaderFeatures, ShadowLevels,
};
use wgpu::naga;

fn validate(label: &str, src: &str) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
}

#[test]
fn game_cinematic_defaults_off_and_kill_switch_emits_false() {
    assert!(!LookOptions::default().game_cinematic);
    assert!(!ShaderFeatures::NONE.game_cinematic);
    assert!(!ShaderFeatures::ALL.game_cinematic);
    look::with_shader_features(ShaderFeatures::NONE, || {
        assert!(look::look_common_source().contains("const SF_GAME_CINEMATIC: bool = false;"));
    });
    let mut o = LookOptions::default();
    o.game_cinematic = true;
    let f = ShaderFeatures::of(&o, false, false, false);
    assert!(f.game_cinematic);
    let limited = ShaderFeatures::NONE.limit(&o);
    assert!(!limited.game_cinematic);
}

#[test]
fn game_cinematic_all_shaders_validate_with_naga() {
    for &taa_polish in &[false, true] {
        let f = ShaderFeatures {
            cinematic: true,
            cinematic_shaders: true,
            game_cinematic: true,
            street_pbr: true,
            street: STREETSCAPE_LOOK | STREET_WEAR | STREET_GLARE | STREET_AGGREGATE,
            aaa_buildings: AAA_ALL,
            nature: NATURE_ALL,
            screen_gi: true,
            sun_bounce: true,
            ao_albedo: true,
            soft_shadows: true,
            occluder_light: true,
            wet_surfaces: true,
            wet_relief: true,
            screen_reflect: true,
            unified_reflect: true,
            taa_polish,
            camera: true,
            camera_bits: eo_render::cine_post::CAM_BITS_ALL,
            ..ShaderFeatures::ALL
        };
        look::with_shader_features(f, || {
            let common = look::look_common_source();
            assert!(common.contains("const SF_GAME_CINEMATIC: bool = true;"));
            validate(&format!("city (taa_polish={taa_polish})"), &look::city_shader_source());
            validate(
                &format!("city-street (taa_polish={taa_polish})"),
                &look::city_shader_source_class(CITY_STREET),
            );
            validate(
                &format!("city-general (taa_polish={taa_polish})"),
                &look::city_shader_source_class(CITY_GENERAL),
            );
            validate(
                &format!("city-blend (taa_polish={taa_polish})"),
                &look::city_shader_source_blend(),
            );
            let props_city = look::props_city_source(look::city_shader_source_variant_probes(
                ShaderLevels::Plane,
                ShadowLevels::Near,
                false,
            ));
            validate(&format!("props-city (taa_polish={taa_polish})"), &props_city);
            validate(
                &format!("ao+ssgi (taa_polish={taa_polish})"),
                &look::ao_shader_source(),
            );
            validate(
                &format!("cine-post+camera (taa_polish={taa_polish})"),
                &eo_render::cine_post::wgsl(),
            );
        });
    }
    // Also validate GTAO-only path (screen_gi = false) with game_cinematic = true.
    let f_gtao = ShaderFeatures {
        game_cinematic: true,
        screen_gi: false,
        ..ShaderFeatures::NONE
    };
    look::with_shader_features(f_gtao, || {
        validate("ao-gtao-only (game_cinematic=true)", &look::ao_shader_source());
    });
}

#[test]
fn anamorphic_lens_validates_with_game_cinematic_and_play_look() {
    let anam = eo_render::cine_post::CAM_BIT_ANAMORPHIC;
    let flare = eo_render::cine_post::CAM_BIT_FLARE;
    let base_bits = eo_render::cine_post::CAM_BITS_ALL & !(anam | flare);
    for ana in [false, true] {
        for has_flare in [false, true] {
            let mut bits = base_bits;
            if ana { bits |= anam; }
            if has_flare { bits |= flare; }
            let f = ShaderFeatures {
                cinematic: true,
                cinematic_shaders: true,
                game_cinematic: true,
                photo_tonemap: true,
                bloom_karis: true,
                rcas: true,
                dof: true,
                camera: true,
                camera_bits: bits,
                ..ShaderFeatures::ALL
            };
            look::with_shader_features(f, || {
                let post = eo_render::cine_post::shader_source();
                assert!(post.contains(&format!("const SF_CAM_ANAMORPHIC: bool = {ana};")));
                assert!(post.contains(&format!("const SF_ANAMORPHIC_POST: bool = {ana};")));
                assert_eq!(post.contains("fn cam_anam_coat_tint("), ana);
                validate(&format!("cine_post (game_cinematic, ana={ana}, flare={has_flare})"), &post);
                validate(&format!("cine_post::wgsl (ana={ana})"), &eo_render::cine_post::wgsl());
                let bloom_wgsl = eo_render::cine_post::bloom_wgsl(true);
                assert!(bloom_wgsl.contains(&format!("const SF_CAM_ANAMORPHIC: bool = {ana};")));
            });
        }
    }
}
