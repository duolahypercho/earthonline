//! (`--optics-pbr` / `--no-optics-pbr`, `SF_OPTICS_PBR`, `OPTICS_PBR` / `OPTICS_PBR_ALL`)
//! Roughness-first PBR, reflection purity, contact grounding, NDF specular AA, and
//! 4K architectural micro-detail/cracks polish for Earth Online.
//!
//! Off on default `medium` (`0.000 ms`, every `// sf:OPTICS_PBR` and `// sf:OPTICS_PBR_ALL`
//! block stripped from every shader before compilation); enabled in `--play` and `--play-look`
//! with `--no-optics-pbr` restoring the exact baseline output on the same build.
//!
//! Apple Metal IR safety: `OPTICS_PBR` requires `weather_fx_floor` (`true` on near city,
//! street, blend, and post/AO passes; `false` on `prop-opaque`, `prop-cutout`, `agent-opaque`,
//! and `hlod-draw` so those pipelines stay well under Apple AGX Metal compiler IR limits).
//! `OPTICS_PBR_ALL` is used strictly in dedicated AO and post passes (`surfaces_ao.wgsl`,
//! `look_cine_camera.wgsl`, `look_cine.wgsl`).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

/// Command-line switch and its kill switch (last given wins).
pub const SWITCH: &str = "--optics-pbr";
pub const SWITCH_OFF: &str = "--no-optics-pbr";
pub const SWITCHES: [&str; 2] = [SWITCH, SWITCH_OFF];

static ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Set the process-wide flag before renderer pipelines are constructed.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Set the process-wide flag from a raw command line (`last_given`, else `false`).
pub fn set_from_args<S: AsRef<str>>(args: &[S]) {
    set_enabled(last_given(args).unwrap_or(false));
}

/// Return the last of `--optics-pbr` / `--no-optics-pbr` in `args`, if either was given.
pub fn last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter().rev().map(|a| a.as_ref()).find(|a| *a == SWITCH || *a == SWITCH_OFF).map(|a| a == SWITCH)
}

/// Whether `--optics-pbr` is active on this thread (scoped override, else process global).
pub fn enabled() -> bool {
    SCOPED.with(|s| s.get()).unwrap_or_else(|| ENABLED.load(Ordering::Relaxed))
}

/// Run `body` with `--optics-pbr` forced to `on` on this thread only (safe for parallel tests).
pub fn with_enabled<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_given_respects_order() {
        assert_eq!(last_given::<&str>(&[]), None);
        assert_eq!(last_given(&["--optics-pbr"]), Some(true));
        assert_eq!(last_given(&["--optics-pbr", "--no-optics-pbr"]), Some(false));
        assert_eq!(last_given(&["--no-optics-pbr", "--optics-pbr"]), Some(true));
    }

    #[test]
    fn with_enabled_is_thread_scoped_and_restores() {
        let before = enabled();
        with_enabled(true, || {
            assert!(enabled());
            with_enabled(false, || assert!(!enabled()));
            assert!(enabled());
        });
        assert_eq!(enabled(), before);
    }

    #[test]
    fn optics_pbr_validates_in_naga_and_strips_from_medium_and_props_agents_hlod() {
        let validate_msl = |name: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            let info = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            #[cfg(target_os = "macos")]
            {
                let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                wgpu::naga::back::msl::write_string(
                    &module,
                    &info,
                    &opts,
                    &wgpu::naga::back::msl::PipelineOptions::default(),
                )
                .unwrap_or_else(|e| panic!("{name} (msl): {e:?}"));
            }
            #[cfg(not(target_os = "macos"))]
            let _ = info;
        };
        // 1. Default `medium` (`ShaderFeatures::NONE`, optics_pbr off): stripped cleanly (`SF_OPTICS_PBR = false`).
        with_enabled(false, || {
            crate::look::with_shader_features(crate::look::ShaderFeatures::NONE, || {
                let city = crate::look::city_shader_source();
                assert!(city.contains("const SF_OPTICS_PBR: bool = false;"));
                assert!(!city.contains("let op_ndev ="), "OPTICS_PBR block stripped on medium");
                assert!(!city.contains("let op_day_g ="), "OPTICS_PBR glass depth block stripped on medium");
                assert!(!city.contains("let coastal_fill ="), "OPTICS_PBR coastal bounce block stripped on medium");
                validate_msl("city-medium-off", &city);
                let rt_refl_off = crate::rt_reflect::shader_source();
                assert!(!rt_refl_off.contains("let canopy_amb ="), "OPTICS_PBR_ALL foliage glass block stripped on medium");
            });
        });
        // 2. Enabled on play-look-like feature set: active in city near, AO, and post; stripped from props/agents/far for Metal IR safety.
        let play_sf = crate::look::ShaderFeatures {
            cinematic: true,
            camera: true,
            camera_bits: crate::cine_post::CAM_BITS_ALL,
            cinematic_shaders: true,
            street_pbr: true,
            street: crate::look::AGED_SIGNS | crate::look::WALK_RELIEF,
            aaa_buildings: crate::look::AAA_BRDF | crate::look::AAA_DETAIL | crate::look::AAA_SHADE_FILL | crate::look::AAA_NIGHT_INDIGO,
            unified_reflect: true,
            glass_rt: true,
            wet_surfaces: true,
            screen_reflect: true,
            ..crate::look::ShaderFeatures::NONE
        };
        with_enabled(true, || {
            crate::look::with_shader_features(play_sf, || {
                let city = crate::look::city_shader_source();
                assert!(city.contains("const SF_OPTICS_PBR: bool = true;"));
                assert!(city.contains("let op_ndev ="), "OPTICS_PBR active in near city shader");
                assert!(city.contains("let op_day_g ="), "OPTICS_PBR glass depth active in near city shader");
                assert!(city.contains("let coastal_fill ="), "OPTICS_PBR coastal bounce active in near city shader");
                validate_msl("city-optics-pbr-on", &city);
                validate_msl("city-street-optics-pbr-on", &crate::look::city_shader_source_class(crate::look::CITY_STREET));
                validate_msl("city-general-optics-pbr-on", &crate::look::city_shader_source_class(crate::look::CITY_GENERAL));

                // Also validate with `--window-glass` (`WINDOW_GLASS`) enabled alongside `OPTICS_PBR`
                // so the anti-blotch `wg_dirt` glass path and inline `BLEND_GLASS_RT_HOOK` foliage
                // reflection fix compile cleanly in WGSL + MSL 2.4.
                let play_wg = crate::look::ShaderFeatures { window_glass: true, ..play_sf };
                crate::look::with_shader_features(play_wg, || {
                    let city_wg = crate::look::city_shader_source();
                    assert!(city_wg.contains("wg_dirt * op_day_g"), "OPTICS_PBR&WINDOW_GLASS block active");
                    validate_msl("city-optics-pbr-window-glass-on", &city_wg);

                    let blend_rt = crate::look::city_shader_source_blend_rt(&crate::rt_scene::city_blend_trace_wgsl(2));
                    assert!(blend_rt.contains("let b_canopy_amb ="), "OPTICS_PBR inline foliage glass block active in blend-rt");
                    assert!(blend_rt.contains("let b_wg_sg ="), "OPTICS_PBR&WINDOW_GLASS inline residential cap active in blend-rt");
                    validate_msl("city-blend-rt-optics-pbr-on", &blend_rt);
                });
                // Confirm inline `BLEND_GLASS_RT_HOOK` strips OPTICS_PBR blocks cleanly when `--no-optics-pbr` is set.
                with_enabled(false, || {
                    let blend_rt_off = crate::look::city_shader_source_blend_rt(&crate::rt_scene::city_blend_trace_wgsl(2));
                    assert!(!blend_rt_off.contains("let b_canopy_amb ="), "OPTICS_PBR inline foliage block stripped when off");
                    assert!(!blend_rt_off.contains("let b_wg_sg ="), "OPTICS_PBR&WINDOW_GLASS inline cap stripped when off");
                });

                let post = crate::cine_post::shader_source();
                assert!(post.contains("const SF_CAM_ANAMORPHIC: bool = true;"));
                assert!(post.contains("fn cam_anamorphic_stars"));
                validate_msl("cine-post-anamorphic-optics-on", &post);
                validate_msl("cine-camera-compute-anamorphic-on", &crate::cine_post::camera_compute_source());

                // Verify `--no-anamorphic-lens` kill-switch parity compiles cleanly to MSL as well.
                let no_anam_sf = crate::look::ShaderFeatures {
                    camera_bits: crate::cine_post::CAM_BITS_ALL & !crate::cine_post::CAM_BIT_ANAMORPHIC,
                    ..play_sf
                };
                crate::look::with_shader_features(no_anam_sf, || {
                    let post_off = crate::cine_post::shader_source();
                    assert!(post_off.contains("const SF_CAM_ANAMORPHIC: bool = false;"));
                    assert!(!post_off.contains("fn cam_anamorphic_stars"));
                    validate_msl("cine-post-anamorphic-off", &post_off);
                    validate_msl("cine-camera-compute-anamorphic-off", &crate::cine_post::camera_compute_source());
                });

                // Verify DoF anamorphic bokeh & overcast-accurate RT reflect compile to MSL.
                let dof_on = crate::dof::shader_source();
                assert!(dof_on.contains("0.606 * cos(ang)"), "OPTICS_PBR_ALL activates 1.65:1 anamorphic bokeh in dof.wgsl");
                validate_msl("dof-optics-pbr-on", &dof_on);

                let rt_sf = crate::look::ShaderFeatures { rt_reflect: true, ..play_sf };
                crate::look::with_shader_features(rt_sf, || {
                    let rtr = crate::rt_reflect::shader_source();
                    assert!(rtr.contains("let canopy_amb ="), "OPTICS_PBR_ALL foliage glass block active in rt_reflect");
                    assert!(rtr.contains("let ov_rr ="), "OPTICS_PBR_ALL activates overcast RT sky-miss parity");
                    validate_msl("rt-reflect-optics-pbr-on", &rtr);
                });

                assert!(crate::structures::wgsl().contains("const SX_PHYSICAL_PORTAL_SKY: bool = true;"));

                let props = crate::props::prop_draw_source();
                assert!(props.contains("const SF_AGED_SIGNS: bool = true;"));
                assert!(props.contains("const SF_OPTICS_PBR: bool = false;"), "SF_OPTICS_PBR must fold false in props");
                assert!(!props.contains("let op_ndev ="), "OPTICS_PBR must strip from props for Metal IR safety");
                validate_msl("props-aged-signs-on", &props);

                let props_base = crate::look::props_city_base_source();
                assert!(props_base.contains("const SF_OPTICS_PBR: bool = false;"), "SF_OPTICS_PBR must fold false in props base");
                assert!(!props_base.contains("let op_ndev ="), "OPTICS_PBR must strip from props/agents base for Metal IR safety");

                let agents_city = crate::look::city_shader_source_variant_probes(
                    crate::ambient::ShaderLevels::Full,
                    crate::look::ShadowLevels::Full,
                    false,
                );
                assert!(agents_city.contains("const SF_OPTICS_PBR: bool = false;"), "SF_OPTICS_PBR must fold false in agents city base");
                assert!(!agents_city.contains("let op_ndev ="), "OPTICS_PBR must strip from agents for Metal IR safety & rim-light parity");
                assert!(!agents_city.contains("let coastal_fill ="), "OPTICS_PBR coastal bounce must strip from agents");
                assert!(!agents_city.contains("let op_day_g ="), "OPTICS_PBR glass depth must strip from agents");
                validate_msl("agents-city-optics-pbr-stripped", &agents_city);

                let far = crate::look::city_shader_source_far();
                assert!(far.contains("const SF_OPTICS_PBR: bool = false;"), "SF_OPTICS_PBR must fold false in far hlod");
                assert!(!far.contains("let op_ndev ="), "OPTICS_PBR must strip from far hlod for Metal IR safety");
                validate_msl("far-optics-pbr-stripped", &far);
            });
        });
    }
}
