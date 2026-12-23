//! `--lumen-probe-share`: the same bits in every output of the pass.
use super::*;
use lumen::adaptive::with_adaptive;
use lumen::hit_cache::{TestMode, with_test_mode};
use lumen::speed::{Experiment, with_probe_share};

/// The waves' listing pass, with and without the adaptive probes behind it, at
/// an even size and one whose last tile and row are partial.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_probe_share_gives_the_same_bits_gpu() {
    play(true, 0., |p| {
        for adaptive in [false, true] {
            let gather = || with_adaptive(adaptive, || p.gather(Some(TestMode::Cells)));
            let (was, new) = (gather(), with_probe_share(gather));
            let mut accepted = 0;
            for size in [SIZE, (101, 67)] {
                for surface in SURFACES {
                    for frame in [1, 4, 7] {
                        let inputs = inputs(surface, size, frame, p.vp);
                        let run = |gi: &RtGi| {
                            let mut view = View::bound(&p.ctx, &p.scene, &p.bg, gi, size, &inputs);
                            view.eye = EYE;
                            view.set_frame(p.vp, frame);
                            let sets = Sets::new(&view, gi);
                            sets.run(&view, p.cache.sample_bind_group(), frame)
                        };
                        let (old, now) = (run(&was), run(&new));
                        let case = format!("adaptive {adaptive} {size:?} {surface:?} frame {frame}");
                        let half = (size.0 / 2, size.1 / 2);
                        assert!(old.atlas == now.atlas, "{case}: atlas");
                        old.out.assert_same(&now.out, half, &case);
                        assert_eq!(old.lit, now.lit, "{case}: the same rays lit in full");
                        let (refused, shaded) = old.out.refused();
                        accepted += shaded - refused;
                    }
                }
            }
            assert!(accepted > 0, "the probes must serve someone");
        }
    });
}

/// Without the waves: the split listing pass against the one kernel.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_probe_share_one_kernel_list_gives_the_same_bits_gpu() {
    with_probe_share(|| {
        production(|ctx, scene, gi, vp, narrow| {
            for size in SIZES {
                for surface in SURFACES {
                    for frame in [1, 4] {
                        let inputs = inputs(surface, size, frame, vp);
                        let view = View::new(ctx, scene, gi, size, &inputs);
                        view.set_frame(vp, frame);
                        view.trace(&gi.probes.as_ref().unwrap().trace);
                        let case = format!("{surface:?} {size:?} frame {frame} narrow {}", vp == narrow);
                        view.original().assert_same(&view.split().0, view.half, &case);
                    }
                }
            }
        })
    });
}

/// The shared listing passes are valid modules, narrow and wide, and the switch
/// is off until named.
#[test]
fn lumen_probe_share_sources_validate() {
    use lumen::{probe_share, speed, waves as w, wide};
    use wgpu::naga;
    let validate = |source: &str| {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
    };
    assert!(!Experiment::probe_share().build() || crate::lab::enabled());
    with_probe_share(|| assert!(Experiment::probe_share().build()));
    for f in [play_features(), ShaderFeatures { rt_gi: true, surface_lighting: true, ..ShaderFeatures::NONE }] {
        look::with_shader_features(f, || rt_gi::with_lumen_screen_probes(true, || {
            rt_gi::with_lumen_probe_visibility(true, || rt_gi::with_rt_screen_trace(true, || {
                rt_gi::with_lumen_screen_trace(true, || lumen::isolated::with_test_samples(true, || {
                    let integrate = rt_gi::lumen_source(false, false);
                    let waves = probe_share::source(&w::fallback_defer(&integrate));
                    validate(&waves);
                    validate(&wide::source(&waves, 65_535));
                    validate(&probe_share::source(&speed::deferring_integrate(integrate.clone())));
                }))
            }))
        }));
    }
}
