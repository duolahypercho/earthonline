//! `--lumen-list-once`: the same bits in every output of the pass, with the
//! hits' cells and without, and with more listed receivers than the record holds.
use super::*;
use lumen::hit_cache::{TestMode, with_test_mode};
use lumen::waves as w;

/// `body` with the switch on the command line's side. Pipelines and the toggle's
/// default are taken when `RtGi` is made.
fn with_once<R>(body: impl FnOnce() -> R) -> R {
    lumen::speed::with_list_once(body)
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_list_once_gives_the_same_bits_gpu() {
    play(true, 0., |p| {
        for cells in [None, Some(TestMode::Cells)] {
            let (was, new) = (p.gather(cells), with_once(|| p.gather(cells)));
            let mut listed = 0;
            for surface in [Surface::Refused, Surface::Noise, Surface::Steps] {
                for frame in [1, 4] {
                    let inputs = inputs(surface, SIZE, frame, p.vp);
                    let run = |gi: &RtGi, room: Option<u64>| {
                        let one = || {
                            let view = p.view(gi, &inputs, frame);
                            let sets = Sets::new(&view, gi);
                            sets.run(&view, p.cache.sample_bind_group(), frame)
                        };
                        match room {
                            Some(room) => w::with_test_room(room, one),
                            None => one(),
                        }
                    };
                    let old = run(&was, None);
                    listed = listed.max(old.out.refused().0);
                    // Room for everyone, for a few (the rest ask for themselves), and for one.
                    for room in [Some(u64::from(SIZE.0 * SIZE.1)), None, Some(40), Some(1)] {
                        let now = run(&new, room);
                        let case = format!("cells {} {surface:?} frame {frame} room {room:?}", cells.is_some());
                        assert!(old.atlas == now.atlas, "{case}: atlas");
                        old.out.assert_same(&now.out, (SIZE.0 / 2, SIZE.1 / 2), &case);
                        assert_eq!(old.lit, now.lit, "{case}: the same rays lit in full");
                    }
                }
            }
            assert!(listed > 40, "more listed receivers than the small record holds: {listed}");
        }
    });
}

/// Both kernels are valid modules, narrow and wide, and the switch is off until
/// named.
#[test]
fn lumen_list_once_sources_validate() {
    use wgpu::naga;
    let validate = |source: &str, entry: &str| {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{entry}: {}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module).unwrap_or_else(|e| panic!("{entry}: {e:?}"));
        assert!(module.entry_points.iter().any(|e| e.name == entry), "{entry}");
    };
    assert!(!lumen::speed::Experiment::list_once().build() || crate::lab::enabled());
    with_once(|| assert!(lumen::speed::Experiment::list_once().build()));
    look::with_shader_features(play_features(), || rt_gi::with_lumen_screen_probes(true, || {
        rt_gi::with_lumen_probe_visibility(true, || rt_gi::with_rt_screen_trace(true, || {
            rt_gi::with_lumen_screen_trace(true, || crate::radiance_cache::with_lumen_radiance_cache(true, || {
                lumen::isolated::with_test_samples(true, || {
                    let integrate = rt_gi::lumen_source(false, false);
                    let prepare = w::list_prepare(&integrate).expect("a guided sample");
                    let rays = w::list_rays(&integrate);
                    assert!(prepare.contains("lo_record[item.x] = g_alpha;") && !prepare.contains("var multi_index"));
                    for (text, entry) in [(prepare, "lo_prepare"), (rays, "rt_wave_rays")] {
                        validate(&text, entry);
                        validate(&lumen::wide::source(&text, 65_535), entry);
                    }
                })
            }))
        }))
    }));
}
