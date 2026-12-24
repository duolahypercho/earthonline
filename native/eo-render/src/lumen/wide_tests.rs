//! The waves' dispatches of two dimensions (wide.rs): above 524,280 receivers
//! they give the one kernel's bits, a small picture cut into short rows gives
//! the bits of one row, and at 1080p nothing is another text.
use super::*;
use lumen::adaptive::with_adaptive;
use lumen::hit_cache::{TestMode, with_test_mode};
use lumen::wide::{self, with_test_width};

/// The wall with no uniform probe: every receiver is listed.
fn refused_wall(size: (u32, u32), frame: u32, vp: Mat4) -> Inputs {
    let mut out = inputs(Surface::Flat, size, frame, vp);
    let jitter = lp_jitter(frame);
    let grid = (size.0.div_ceil(16), size.1.div_ceil(16));
    for t in 0..grid.0 * grid.1 {
        let p = ((t % grid.0 * 16 + jitter.0).min(size.0 - 1), (t / grid.0 * 16 + jitter.1).min(size.1 - 1));
        out.normals[(p.1 * size.0 + p.0) as usize] &= 0x3fff_ffff;
    }
    out
}

/// At 2048x1056 the list holds 540,672 receivers: 67,584 groups, two rows.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_wide_waves_match_the_one_kernel_above_the_cap_gpu() {
    const SIZE: (u32, u32) = (2048, 1056);
    let Some(ctx) = crate::rt_scene::test_context() else {
        eprintln!("SKIP: no ray-query adapter");
        return;
    };
    let vp = crate::camera::Camera::new(EYE, 0., 0., 1.6).view_proj_rel();
    look::with_shader_features(features(), || launch(|| {
        let Scene { ctx, scene, bg } = scene_lit(ctx, &[[0.; 16]], &look_uniform(vp), true);
        let gi = RtGi::new(&ctx.device, &ctx.queue, &scene);
        let list = gi.fallback_list.as_ref().expect("fallback list");
        let frame = 3;
        let inputs = refused_wall(SIZE, frame, vp);
        let mut view = View::bound(&ctx, &scene, &bg, &gi, SIZE, &inputs);
        view.eye = EYE;
        view.set_frame(vp, frame);
        view.trace(&gi.probes.as_ref().unwrap().trace);
        let old = view.original();
        let entries = view.views();
        let bound = std::array::from_fn(|p| entries[p].iter().map(|(binding, v)| wgpu::BindGroupEntry {
            binding: *binding, resource: T(v),
        }).collect::<Vec<_>>());
        let listed = list.targets(&ctx.device, view.half, &bound, view.views(), view.size).unwrap();
        let new = view.integrate(|enc| {
            list.reset(enc, &listed);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &bg, &[]);
            pass.set_bind_group(1, &view.frame, &[]);
            list.dispatch(&mut pass, &listed, 0, (view.half.0.div_ceil(8), view.half.1.div_ceil(8)));
        });
        let (refused, shaded) = old.refused();
        eprintln!("wide waves: {refused} of {shaded} receivers listed");
        assert!(wide::needed(refused as u64, 8), "the list must be longer than one row of groups");
        old.assert_same(&new, view.half, "above the cap");
    }));
}

/// Play's launch with every hit lit in full, and then with the adaptive probes:
/// rows of 7 groups give the bits of one row.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_wide_rows_of_seven_groups_give_the_same_bits_gpu() {
    play(true, 0., |p| {
        for adaptive in [false, true] {
            let gather = || with_adaptive(adaptive, || p.gather(Some(TestMode::AllInFull)));
            let (one, two) = (gather(), gather());
            for surface in [Surface::Refused, Surface::Noise] {
                for frame in [1, 4] {
                    let case = format!("adaptive {adaptive} {surface:?} frame {frame}");
                    let inputs = inputs(surface, SIZE, frame, p.vp);
                    let run = |gi: &RtGi| {
                        let view = p.view(gi, &inputs, frame);
                        let sets = Sets::new(&view, gi);
                        sets.run(&view, p.cache.sample_bind_group(), frame)
                    };
                    // Each arrangement twice: its own noise apart from the rows'.
                    let [was, again] = [run(&one), run(&one)];
                    let [now, now_again] = with_test_width(7, || [run(&two), run(&two)]);
                    let runs = [("one row", &was), ("one row again", &again), ("rows of 7", &now), ("rows of 7 again", &now_again)];
                    for (name, frame) in runs {
                        eprintln!("{case}, {name}: hits and misses lit in full, probes then receivers {:?}", frame.lit);
                    }
                    let half = (SIZE.0 / 2, SIZE.1 / 2);
                    assert!(was.out.refused().0 > 56, "{case}: more than one row of 7 groups");
                    was.out.assert_same(&again.out, half, &format!("{case}, one row twice"));
                    now.out.assert_same(&now_again.out, half, &format!("{case}, rows of 7 twice"));
                    was.out.assert_same(&now.out, half, &format!("{case}, one row against rows of 7"));
                    for (name, frame) in runs {
                        assert_eq!(frame.lit, was.lit, "{case}, {name}: the same rays lit in full");
                    }
                }
            }
        }
    });
}

/// Every wave kernel of the listed receivers, rewritten, is a valid module, and
/// none still counts its groups in one dimension.
#[test]
fn lumen_wide_sources_validate_and_1080p_keeps_its_texts() {
    use lumen::{adaptive, hit_cache as h, waves as w};
    use wgpu::naga;
    let validate = |source: &str, entry: &str| {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{entry}: {}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module).unwrap_or_else(|e| panic!("{entry}: {e:?}"));
    };
    // 1080p: 960x540 receivers fit one row, so no wide pipeline is made and the
    // dispatched texts are the ones the launch always built.
    assert!(!wide::needed(960 * 540, 8));
    let play = play_features();
    let plain = ShaderFeatures { rt_gi: true, surface_lighting: true, ..ShaderFeatures::NONE };
    for f in [plain, play] {
        look::with_shader_features(f, || rt_gi::with_lumen_screen_probes(true, || {
            rt_gi::with_lumen_probe_visibility(true, || rt_gi::with_rt_screen_trace(true, || {
                rt_gi::with_lumen_screen_trace(true, || {
                    lumen::isolated::with_test_samples(true, || {
                        let integrate = rt_gi::lumen_source(false, false);
                        let mut texts = vec![
                            (w::fallback_defer(&integrate), "rt_trace"),
                            (w::fallback_rays(&integrate), "rt_wave_rays"),
                            (w::fallback_shade(&integrate), "rt_wave_shade_rays"),
                            (adaptive::place_source(&integrate, 8), "la_place"),
                            (adaptive::resolve_source(&integrate, true), "la_resolve"),
                        ];
                        if f.light_field {
                            for (_, _, entry, text) in h::RECEIVERS.kernels(&integrate, false) {
                                texts.push((text, entry));
                            }
                        }
                        for (text, entry) in texts {
                            let two = wide::source(&text, 65_535);
                            validate(&two, entry);
                            assert!(!two.contains("atomicAdd(&lp_groups") && !two.contains("atomicAdd(&lh_groups"), "{entry}");
                            // The listing pass counts but has no item of its own.
                            if entry != "rt_trace" { assert!(two.contains("la_wg.y * "), "{entry}"); }
                        }
                    })
                })
            }))
        }));
    }
}
