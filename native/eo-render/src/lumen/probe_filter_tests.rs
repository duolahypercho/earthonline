use super::*;
use crate::look::{ShaderFeatures, with_shader_features};
use crate::radiance_cache::with_lumen_radiance_cache;
use crate::rt_gi;
use crate::rt_gi::lumen::{hit_cache, jitter, speed, waves};
use wgpu::naga;

/// A lab process builds every experiment, so what excludes the filter must ask
/// what was launched or is on: it was never built in the resident game.
#[test]
fn probe_spatial_filter_is_built_in_a_lab_process_and_its_passes_read_the_toggle() {
    use std::collections::HashMap;
    let _held = crate::lab::test_toggles();
    struct Lab;
    impl Drop for Lab {
        fn drop(&mut self) {
            crate::lab::keep_builders(false);
            crate::lab::set_toggles(None);
        }
    }
    crate::lab::keep_builders(true);
    let _lab = Lab;
    assert!(build(), "the lab keeps the filter's pass");
    let set = |pairs: &[(&str, &str)]| {
        crate::lab::set_toggles(Some(pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<HashMap<_, _>>()));
    };
    set(&[(TOGGLE, "1")]);
    crate::lab::take_asked();
    assert_eq!(code(), 1.0);
    assert!(crate::lab::take_asked().contains(TOGGLE));
    set(&[(TOGGLE, "0")]);
    assert_eq!(code(), 0.0);
    // with the adaptive probes on, the filter yields
    set(&[(TOGGLE, "1"), (super::super::adaptive::TOGGLE, "1")]);
    assert_eq!(code(), 0.0);
}

#[test]
fn probe_spatial_filter_switch_is_off_until_named_and_off_changes_no_text() {
    let on = |args: &[&str]| crate::facade::last_switch(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>(), SWITCHES[0], SWITCHES[1]);
    assert!(!on(&[]) && on(&[SWITCHES[0]]) && !on(&[SWITCHES[0], SWITCHES[1]]));
    with(false, || {
        assert_eq!(specialize(STORE.to_string()), STORE);
        assert_eq!(appended("lp_keep_other(x)".to_string()), "lp_keep_other(x)");
    });
}

/// Every kernel that writes the atlas notes the hit's distance, and the filter
/// itself validates, with and without the moving directions.
#[test]
fn probe_spatial_filter_kernels_validate_in_every_form() {
    let validate = |source: &str, entry: &str| {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{entry}: {}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{entry}: {e:?}"));
        assert!(module.entry_points.iter().any(|e| e.name == entry), "no {entry}");
    };
    let base = ShaderFeatures { rt_gi: true, ..ShaderFeatures::NONE };
    let play = ShaderFeatures {
        radiance_cache: true, light_field: true, rt_refine: true, surface_lighting: true,
        dynamic_lighting: true, enclosed_light: true, interior_pbr: true, interior_volumes: true,
        underwater_gi_atten: true, hybrid_reflect: true, supermarket: true, source_lighting: true,
        rt_interior_emitters: true, ..base
    };
    for features in [base, play] {
        for (on, moving) in [(false, false), (true, false), (true, true)] {
            with(true, || jitter::with(moving, || with_shader_features(features, || rt_gi::with_lumen_screen_probes(true, || {
                rt_gi::with_lumen_probe_visibility(true, || rt_gi::with_rt_screen_trace(on, || {
                    rt_gi::with_lumen_screen_trace(on, || rt_gi::with_lumen_surface_cache(on, || {
                        rt_gi::with_lumen_radiosity(on, || with_lumen_radiance_cache(on, || {
                            let trace = rt_gi::lumen_source(true, false);
                            assert!(trace.contains(STORE_NOTED) && trace.contains("lp_hit_t = select(0., h.t, h.hit);"));
                            assert_eq!(trace.contains("lp_hit_t = candidate.distance;"), on);
                            validate(&trace, "rt_trace");
                            validate(&source(&trace), "rt_probe_filter");
                            validate(&speed::culled_trace(trace.clone()), "rt_trace");
                            for cull in [false, true] {
                                validate(&waves::probe_rays(&trace, cull), "rt_trace");
                            }
                            validate(&waves::probe_shade(&trace), "rt_wave_shade");
                            if features.light_field && features.radiance_cache && on {
                                for (_, _, entry, kernel) in hit_cache::PROBES.kernels(&trace, false) {
                                    if kernel.contains(STORE_NOTED) && entry == "rt_wave_shade" {
                                        assert!(kernel.contains("lp_hit_t = select(select(0., bitcast<f32>(lp_r.rec.hit.y)"));
                                    }
                                    validate(&kernel, entry);
                                }
                            }
                        }))
                    }))
                }))
            }))));
        }
    }
}
