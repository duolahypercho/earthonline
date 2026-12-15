//! Global geometry realism shader module (`geom_polish.wgsl`):
//! - Technique 2 (`--edge-round`): Rounded-edge normal shader + edge-wear & concave corner AO
//! - Technique 3 (`--organic-warp`): Architectural glass oil-canning, sidewalk slab settling & wall undulation
//! - `--smooth-uv`: Scanned CC0 triplanar micro-detail & cook-time baked curvature/crevice AO for untextured props & flat world meshes

/// WGSL source appended into `look_wgsl` so world, props, and agents share the exact helpers.
pub fn wgsl() -> &'static str {
    crate::wgsl!("geom_polish.wgsl")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_wgsl_and_msl(label: &str, src: &str) {
        let module = wgpu::naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        let info = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        #[cfg(target_os = "macos")]
        {
            let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            wgpu::naga::back::msl::write_string(
                &module,
                &info,
                &opts,
                &wgpu::naga::back::msl::PipelineOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{label} (msl): {e:?}"));
        }
        #[cfg(not(target_os = "macos"))]
        let _ = info;
    }

    #[test]
    fn wgsl_has_clean_feature_guards() {
        let s = wgsl();
        assert!(s.contains("// sf:EDGE_ROUND_ALL+"));
        assert!(s.contains("fn geom_edge_round("));
        assert!(s.contains("// sf:ORGANIC_WARP_ALL+"));
        assert!(s.contains("fn geom_organic_warp("));
        assert!(s.contains("// sf:SMOOTH_UV_ALL+"));
        assert!(s.contains("struct GeomScanTap"));
        assert!(s.contains("struct GeomScanDetail"));
        assert!(s.contains("fn geom_untextured_pbr("));
        assert!(s.contains("scan: GeomScanDetail,"));
        assert!(s.contains("baked_curv: f32,"));
        assert!(!s.contains("cc0_dnormal") && !s.contains("cc0_normal"), "geom_polish.wgsl stays pure math so agents/far/farshore never miss texture bindings");
    }

    #[test]
    fn scanned_prop_pbr_and_baked_curv_validate_across_all_shader_variants() {
        use crate::look::{
            CITY_GENERAL, CITY_GLASS, CITY_LANDMARK, CITY_SPECIAL, CITY_STREET, ShaderFeatures,
            ShadowLevels, city_shader_source, city_shader_source_blend, city_shader_source_class,
            city_shader_source_far, city_shader_source_probe, city_shader_source_variant_probes,
            city_shader_source_wire, with_shader_features,
        };
        use crate::pbr_pipeline::{
            BIT_DETAIL_LAYER, BIT_EDGE_ROUND, BIT_ORGANIC_WARP, BIT_SMOOTH_UV, BIT_TAG_MATERIALS, BIT_TEXTURE_STREAM,
            with_mask,
        };

        // 1. Default OFF (`mask = 0`): smooth-uv helpers, triplanar scanner and `baked_curv` varying are stripped.
        with_mask(0, || {
            with_shader_features(ShaderFeatures::NONE, || {
                let props = crate::props::prop_draw_source();
                assert!(!props.contains("baked_curv"), "baked_curv varying stripped when --smooth-uv is off");
                assert!(!props.contains("fn geom_scanned_triplanar_detail("));
                assert!(!props.contains("fn geom_untextured_pbr("));
                assert!(!props.contains("fn cc0_sample_normal("));
                validate_wgsl_and_msl("props-off", &props);
                validate_wgsl_and_msl("leaf-pbr-off", &crate::props::leaf_pbr_source());
                validate_wgsl_and_msl("leaf-fall-off", &crate::props::leaf_fall_source());
                let city = city_shader_source();
                assert!(!city.contains("fn geom_scanned_triplanar_detail("));
                validate_wgsl_and_msl("city-off", &city);
            });
        });

        // 2. Standalone `--smooth-uv` (`CC0_DETAIL_BASE == -1` -> 4K/2K material array fallback)
        //    AND `--smooth-uv --detail-layer` (`CC0_DETAIL_BASE >= 0` -> 1K detail arrays)
        //    AND `--smooth-uv --texture-stream` (tail-atlas streaming fallback).
        let play_sf = ShaderFeatures {
            cinematic: true,
            cinematic_shaders: true,
            game_cinematic: true,
            taa_polish: true,
            street_pbr: true,
            photoreal: true,
            photo_tonemap: true,
            aaa_buildings: crate::look::AAA_ALL,
            nature: crate::look::NATURE_ALL,
            ..ShaderFeatures::ALL
        };
        for (tag, mask, expect_detail_base_ge0) in [
            ("smooth-uv-only", BIT_SMOOTH_UV, false),
            ("smooth-uv-detail", BIT_SMOOTH_UV | BIT_DETAIL_LAYER, true),
            ("smooth-uv-stream", BIT_SMOOTH_UV | BIT_TEXTURE_STREAM, false),
            ("tag-materials-only", BIT_TAG_MATERIALS, false),
            ("tag-materials-detail", BIT_TAG_MATERIALS | BIT_DETAIL_LAYER, true),
            ("tag-materials-stream", BIT_TAG_MATERIALS | BIT_TEXTURE_STREAM, false),
            (
                "smooth-uv-full-stack",
                BIT_SMOOTH_UV | BIT_TAG_MATERIALS | BIT_DETAIL_LAYER | BIT_TEXTURE_STREAM | BIT_EDGE_ROUND | BIT_ORGANIC_WARP,
                true,
            ),
        ] {
            with_mask(mask, || {
                with_shader_features(play_sf, || {
                    let props = crate::props::prop_draw_source();
                    assert!(props.contains("@group(0) @binding(23) var cc0_dalbedo: texture_2d_array<f32>;"), "{tag}: props cc0_dalbedo binding");
                    assert!(props.contains("@group(0) @binding(24) var cc0_dnormal: texture_2d_array<f32>;"), "{tag}: props cc0_dnormal binding");
                    assert!(props.contains("@group(0) @binding(25) var cc0_drhm: texture_2d_array<f32>;"), "{tag}: props cc0_drhm binding");
                    assert!(props.contains("@location(12) baked_curv: f32,"), "{tag}: PrOut.baked_curv");
                    assert!(props.contains("out.baked_curv = normal.w;"), "{tag}: prop_vs baked_curv");
                    assert!(props.contains("fn geom_scanned_triplanar_detail("), "{tag}: props triplanar helper");
                    assert!(props.contains("in.baked_curv,"), "{tag}: props passes in.baked_curv");
                    if expect_detail_base_ge0 {
                        assert!(!props.contains("const CC0_DETAIL_BASE: i32 = -1;"), "{tag}: CC0_DETAIL_BASE >= 0");
                    } else {
                        assert!(props.contains("const CC0_DETAIL_BASE: i32 = -1;"), "{tag}: CC0_DETAIL_BASE == -1");
                    }
                    if mask & BIT_TEXTURE_STREAM != 0 {
                        assert!(props.contains("let tail_slice = layer >> 6;"), "{tag}: props cc0_sample_* handles texture_stream");
                    }
                    validate_wgsl_and_msl(&format!("props-{tag}"), &props);
                    validate_wgsl_and_msl(&format!("leaf-pbr-{tag}"), &crate::props::leaf_pbr_source());
                    validate_wgsl_and_msl(&format!("leaf-fall-{tag}"), &crate::props::leaf_fall_source());

                    for (lbl, src) in [
                        ("city-all", city_shader_source()),
                        ("city-general", city_shader_source_class(CITY_GENERAL)),
                        ("city-street", city_shader_source_class(CITY_STREET)),
                        ("city-landmark", city_shader_source_class(CITY_LANDMARK)),
                        ("city-special", city_shader_source_class(CITY_SPECIAL)),
                        ("city-glass", city_shader_source_class(CITY_GLASS)),
                        ("city-far", city_shader_source_far()),
                        ("city-wire", city_shader_source_wire()),
                        ("city-blend", city_shader_source_blend()),
                        ("city-probe", city_shader_source_probe()),
                        (
                            "agents-base",
                            city_shader_source_variant_probes(
                                crate::ambient::ShaderLevels::Full,
                                ShadowLevels::Full,
                                false,
                            ),
                        ),
                        ("farshore", crate::farshore::shader_source_for_tests()),
                        ("hybrid-rooms", crate::hybrid_rooms::draw_source()),
                    ] {
                        if lbl == "city-general" || lbl == "city-all" {
                            assert!(src.contains("fn geom_scanned_triplanar_detail("), "{tag}/{lbl}");
                        }
                        if lbl == "agents-base" || lbl == "city-far" {
                            assert!(!src.contains("fn geom_scanned_triplanar_detail("), "{tag}/{lbl} strips draw.wgsl SMOOTH_UV");
                        }
                        validate_wgsl_and_msl(&format!("{lbl}-{tag}"), &src);
                    }
                });
            });
        }
    }
}
