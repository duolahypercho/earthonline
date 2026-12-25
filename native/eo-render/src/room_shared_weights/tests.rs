use super::*;
use crate::look::{ShaderFeatures, with_shader_features};
use crate::rt_gi::{self, lumen};
use wgpu::naga;

const PLAY: ShaderFeatures = ShaderFeatures {
    rt_gi: true, radiance_cache: true, light_field: true, rt_refine: true, surface_lighting: true,
    dynamic_lighting: true, enclosed_light: true, interior_pbr: true, interior_volumes: true,
    underwater_gi_atten: true, hybrid_reflect: true, supermarket: true, source_lighting: true,
    rt_interior_emitters: true, ..ShaderFeatures::NONE
};

/// `body` with the play settings this stands on.
fn in_play<R>(features: ShaderFeatures, body: impl FnOnce() -> R) -> R {
    lumen::probe_filter::with(true, || lumen::jitter::with(true, || crate::even_classes::with(true, || crate::class_turns::with(true, || {
        with_shader_features(features, || rt_gi::with_lumen_screen_probes(true, || rt_gi::with_lumen_probe_visibility(true, || rt_gi::with_lumen_surface_cache(true, || lumen::isolated::with_test_samples(true, || body())))))
    }))))
}

fn validate(source: &str, entry: &str) {
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{entry}: {}", e.emit_to_string(source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{entry}: {e:?}"));
    assert!(module.entry_points.iter().any(|e| e.name == entry), "no {entry}");
}

#[test]
fn room_shared_weights_are_off_until_named_and_off_changes_no_text() {
    assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room-shared"));
    let sources = || [true, false].map(|trace| rt_gi::lumen_source(trace, false));
    in_play(PLAY, || {
        let off = with(false, sources);
        assert!(off.iter().all(|s| !s.contains("rsw")));
        with(false, || assert_eq!(code(), 0.));
        assert!(with(true, || sources()[1].contains("rsw = rsw_room(c)")));
        // the filter follows the source it stands on
        assert!(!lumen::probe_filter::source(&off[0]).contains("let fill = untraced"));
        // without the other two switches there is no path
        let alone = crate::even_classes::with(false, || (sources(), with(true, sources), with(true, code)));
        assert!(alone.0 == alone.1 && alone.2 == 0.);
    });
    // nor without rooms (the shop's and the station's switches bring them too)
    let none = ShaderFeatures { rt_gi: true, ..ShaderFeatures::NONE };
    assert!(!none.interior_volumes_active());
    in_play(none, || assert!(with(true, sources) == with(false, sources)));
}

#[test]
fn room_shared_weights_kernels_validate_in_every_form() {
    for surface_lighting in [false, true] {
        in_play(ShaderFeatures { surface_lighting, ..PLAY }, || with(true, || {
            assert_eq!(code(), BIT as f32);
            let (trace, gather) = (rt_gi::lumen_source(true, false), rt_gi::lumen_source(false, false));
            for s in [&trace, &gather] {
                // the turns read their own two bits
                assert!(s.contains("(u32(rt.jitter.y) >> 2u) & 3u;") && !s.contains(TURN));
            }
            assert!(gather.contains("if (rsw && incident.a < 0.) { continue; }"));
            validate(&trace, "rt_trace");
            validate(&gather, "rt_trace");
            validate(&gather, "rt_temporal");
            let filter = lumen::probe_filter::source(&trace);
            assert!(filter.contains("else if (fill) { out = vec4f(0., 0., 0., -1.); }"));
            validate(&filter, "rt_probe_filter");
            let listing = lumen::speed::deferring_integrate(gather.clone());
            validate(&listing, "rt_trace");
            let shared = lumen::probe_share::source(&listing);
            validate(&shared, "rt_trace");
            validate(&lumen::wide::source(&shared, 64), "rt_trace");
            validate(&lumen::speed::fallback_integrate(gather.clone()), "rt_fallback");
        }));
    }
}

/// As a running game has them, with every edit a toggle may ask for in the text.
#[test]
fn room_shared_weights_kernels_validate_in_a_lab() {
    crate::lab::with_lab(room_shared_weights_kernels_validate_in_every_form);
}
