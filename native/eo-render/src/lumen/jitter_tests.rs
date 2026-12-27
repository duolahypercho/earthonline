use super::*;
use wgpu::naga;
use crate::look::{ShaderFeatures, with_shader_features};
use crate::radiance_cache::with_lumen_radiance_cache;
use crate::rt_gi;
use crate::rt_gi::lumen::{adaptive, history, hit_cache, speed, waves, wide};

#[test]
fn probe_direction_jitter_stays_in_its_cell_and_covers_it_over_the_cycle() {
    assert_eq!(at(5, false), [0.5, 0.5, 0.0, 0.0]);
    let points: Vec<_> = (0..u64::from(CYCLE)).map(|f| at(f, true)).collect();
    for axis in 0..2 {
        // one point in each sixteenth of the cell, on both axes
        let mut slots: Vec<u32> = points.iter().map(|p| (p[axis] * CYCLE as f32) as u32).collect();
        slots.sort_unstable();
        assert_eq!(slots, (0..CYCLE).collect::<Vec<_>>(), "axis {axis}");
        let mean = points.iter().map(|p| p[axis]).sum::<f32>() / CYCLE as f32;
        assert!((mean - 0.5).abs() < 1e-6, "axis {axis}: {mean}");
    }
    assert!(points.iter().all(|p| p[3] == 1.0));
    assert_eq!(at(3, true), at(3 + u64::from(CYCLE), true));
}

#[test]
fn probe_direction_jitter_has_two_sets_of_points() {
    // the shader's R2 branch, on the processor: no few columns or rows
    let point = |frame: u32, class: u32| {
        let n = (frame % 1024) * 4 + class;
        [3242174889u32, 2447445414].map(|step| (0x8000_0000u32.wrapping_add(n.wrapping_mul(step)) >> 8) as f32 / 16777216.0)
    };
    for axis in 0..2 {
        let mut seen: Vec<u32> = (0..1024).flat_map(|f| (0..4).map(move |c| (point(f, c)[axis] * 65536.0) as u32)).collect();
        seen.sort_unstable();
        seen.dedup();
        assert!(seen.len() > 4000, "axis {axis}: {}", seen.len());
    }
    assert!(DIRECTIONS.contains("3242174889u, 2447445414u") && DIRECTIONS.contains("rt.jitter.w > 1.5"));
    assert_eq!(R2_SWITCHES[0], "--probe-direction-r2");
}

#[test]
fn probe_direction_jitter_switch_is_off_until_named_and_off_changes_no_text() {
    let on = |args: &[&str]| crate::facade::last_switch(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>(), SWITCHES[0], SWITCHES[1]);
    assert!(!on(&[]) && on(&[SWITCHES[0]]) && !on(&[SWITCHES[0], SWITCHES[1]]));
    with(false, || assert_eq!(specialize("anything".into()), "anything"));
    assert_eq!(appended("lp_directions[lane] = lp_direction(coord);".into()), "lp_directions[lane] = lp_direction(coord);");
}

/// As a running game has them: the lab builds in every edit a toggle may ask for.
#[test]
fn room_light_frames_kernels_validate_in_a_lab() {
    crate::lab::with_lab(probe_direction_jitter_kernels_validate_in_every_form);
}

/// Every kernel that reads the directions, with the switch, in the main shader
/// forms: it validates, and its group memory fits in the default 16 KiB.
#[test]
fn probe_direction_jitter_kernels_validate_in_every_form() {
    let validate = |source: &str, entry: &str| {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{entry}: {}", e.emit_to_string(source)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{entry}: {e:?}"));
        let at = module.entry_points.iter().position(|e| e.name == entry).unwrap_or_else(|| panic!("no {entry}"));
        let mut layout = naga::proc::Layouter::default();
        layout.update(module.to_ctx()).unwrap();
        let used = info.get_entry_point(at);
        let group: u32 = module.global_variables.iter()
            .filter(|(h, v)| v.space == naga::AddressSpace::WorkGroup && !used[*h].is_empty())
            .map(|(_, v)| layout[v.ty].to_stride())
            .sum();
        assert!(group <= 16384, "{entry}: {group} bytes of group memory");
    };
    let base = ShaderFeatures { rt_gi: true, ..ShaderFeatures::NONE };
    let play = ShaderFeatures {
        radiance_cache: true, light_field: true, rt_refine: true, surface_lighting: true,
        dynamic_lighting: true, enclosed_light: true, interior_pbr: true, interior_volumes: true,
        underwater_gi_atten: true, hybrid_reflect: true, supermarket: true, source_lighting: true,
        rt_interior_emitters: true, ..base
    };
    for features in [base, play] {
        for on in [false, true] {
            with(true, || with_shader_features(features, || rt_gi::with_lumen_screen_probes(true, || {
                rt_gi::with_lumen_probe_visibility(true, || rt_gi::with_rt_screen_trace(on, || {
                    rt_gi::with_lumen_screen_trace(on, || rt_gi::with_lumen_surface_cache(on, || {
                        rt_gi::with_lumen_radiosity(on, || with_lumen_radiance_cache(on, || {
                            crate::rt_gi::lumen::isolated::with_test_samples(true, || {
                                let trace = rt_gi::lumen_source(true, false);
                                let integrate = rt_gi::lumen_source(false, false);
                                assert!(trace.contains("lp_cls = lp_class(tile);"));
                                assert!(integrate.contains("array<vec3f, 256>") && integrate.contains("sigma_t"));
                                assert_eq!(integrate.contains("15., rt.jitter.w"), features.surface_lighting);
                                validate(&trace, "rt_trace");
                                validate(&speed::culled_trace(trace.clone()), "rt_trace");
                                validate(&waves::probe_rays(&trace, false), "rt_trace");
                                validate(&waves::probe_rays(&trace, true), "rt_trace");
                                validate(&waves::probe_shade(&trace), "rt_wave_shade");
                                validate(&integrate, "rt_trace");
                                validate(&integrate, "rt_temporal");
                                validate(&history::source(integrate.clone()), "rt_temporal");
                                crate::room_light_frames::with(true, || {
                                    let longer = crate::room_light_frames::temporal(integrate.clone());
                                    assert_eq!(longer.contains("rlf = rlf_frames(world);"), features.surface_lighting);
                                    assert_eq!(longer.contains("if (!(rlf > 0.)) { hist = clamp(") && longer.contains("rlf_held(mix("), features.surface_lighting);
                                    // the guard keeps a room's frames along its walls
                                    assert_eq!(longer.matches("rlf_same(").count(), 2 * usize::from(features.surface_lighting));
                                    validate(&longer, "rt_temporal");
                                    validate(&history::source(longer), "rt_temporal");
                                });
                                assert!(crate::room_light_frames::with(false, || crate::room_light_frames::temporal(integrate.clone())) == integrate);
                                crate::room_smooth::with(true, || {
                                    let smooth = crate::room_smooth::atrous(integrate.clone());
                                    assert_eq!(smooth.contains("r = rs_room(hp, g0, p0, r);"), features.interior_volumes_active());
                                    validate(&smooth, "rt_atrous");
                                });
                                assert!(crate::room_smooth::with(false, || crate::room_smooth::atrous(integrate.clone())) == integrate);
                                let listing = speed::deferring_integrate(integrate.clone());
                                validate(&listing, "rt_trace");
                                validate(&speed::fallback_integrate(integrate.clone()), "rt_fallback");
                                let shared = crate::rt_gi::lumen::probe_share::source(&listing);
                                assert!(shared.contains("lp_fill(coord, lane);"));
                                validate(&shared, "rt_trace");
                                validate(&wide::source(&shared, 64), "rt_trace");
                                for group in adaptive::GROUP {
                                    validate(&adaptive::place_source(&integrate, group), "la_place");
                                }
                                for waves_form in [false, true] {
                                    validate(&adaptive::resolve_source(&integrate, waves_form), "la_resolve");
                                }
                                let probes = adaptive::probe_source(&trace);
                                validate(&probes, "rt_trace");
                                validate(&adaptive::probe_window(speed::culled_trace(probes)), "rt_trace");
                                if features.light_field && features.radiance_cache && on {
                                    for (_, _, entry, source) in [false, true].into_iter().flat_map(|regions| hit_cache::PROBES.kernels(&trace, regions)) {
                                        validate(&source, entry);
                                    }
                                }
                            })
                        }))
                    }))
                }))
            })));
        }
    }
}
