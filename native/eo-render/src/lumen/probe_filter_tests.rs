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
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            crate::lab::set_toggles(None);
        }
    }
    let _clear = Clear;
    // (this thread's lab alone: `keep_builders` would change the texts other tests compose meanwhile)
    crate::lab::with_lab(|| {
        assert!(build(), "the lab keeps the filter's pass");
        let set = |pairs: &[(&str, &str)]| {
            crate::lab::set_toggles(Some(pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect::<HashMap<_, _>>()));
        };
        set(&[(TOGGLE, "2")]);
        crate::lab::take_asked();
        assert_eq!(code(), 2.0);
        assert!(crate::lab::take_asked().contains(TOGGLE));
        set(&[(TOGGLE, "1")]);
        assert_eq!(code(), 1.0);
        set(&[(TOGGLE, "0")]);
        assert_eq!(code(), 0.0);
        // with the adaptive probes on, the filter yields
        set(&[(TOGGLE, "1"), (super::super::adaptive::TOGGLE, "1")]);
        assert_eq!(code(), 0.0);
    });
}

#[test]
fn probe_spatial_filter_yields_only_to_an_available_adaptive_gather() {
    use super::super::{adaptive, isolated};
    let _held = crate::lab::test_toggles();
    let f = ShaderFeatures { rt_gi: true, light_field: true, ..ShaderFeatures::NONE };
    with_shader_features(f, || rt_gi::with_lumen_screen_probes(true, || {
        rt_gi::with_lumen_probe_visibility(true, || isolated::with_test_samples(true, || {
            adaptive::with_adaptive(true, || {
                let args = ["--probe-spatial-filter", "--gi-contact", "--lumen-fallback-list"];
                rt_gi::with_process_args(&args[..2], || {
                    assert!(build());
                    assert_eq!(startup_code(), 2.);
                    assert!(crate::gi_contact::active());
                });
                rt_gi::with_process_args(&args, || {
                    assert_eq!(startup_code(), 0.);
                    assert!(!crate::gi_contact::active());
                });
                let mut restir = args.to_vec();
                restir.push("--lumen-restir-gather");
                rt_gi::with_process_args(&restir, || {
                    assert!(build());
                    assert_eq!(startup_code(), 2.);
                    assert_eq!(for_list(false), 2.);
                    assert!(crate::gi_contact::active());
                    // A device without the reservoir binding can still use
                    // the split gather. Its children require the raw atlas.
                    assert_eq!(for_list(true), 0.);
                    let unavailable = lumen_probe_sampling_status(None, false);
                    assert_eq!(unavailable["filter"]["requested"], true);
                    assert_eq!(unavailable["filter"]["active"], false);
                    assert!(unavailable["guided_plan"].is_null());
                });
            });
        }));
    }));
}

/// The corners count: with 1-2-1 weights every class of probe (its tile's
/// parity) has the same share round any probe, the cross leaves one out.
#[test]
fn probe_spatial_filter_3x3_gives_every_class_the_same_share() {
    let shares = |taps: usize, weight: &dyn Fn(usize) -> f32| {
        let mut shares = [0.0f32; 4];
        for k in 0..taps {
            let [x, y] = STEPS[k];
            shares[(x & 1) as usize + 2 * (y & 1) as usize] += weight(k);
        }
        let total: f32 = shares.iter().sum();
        shares.map(|s| s / total)
    };
    assert_eq!(shares(9, &|k| BINOMIAL[k]), [0.25; 4]);
    assert_eq!(shares(5, &|_| 1.0), [0.2, 0.4, 0.4, 0.0]);
    let mut steps = STEPS.to_vec();
    steps.sort_unstable();
    steps.dedup();
    assert_eq!(steps.len(), 9);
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
