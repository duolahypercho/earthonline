//! Receiver-side refinement for screen-probe GI. The spatial filter keeps
//! the fraction of each direction that already hit nearby geometry. Only
//! uncovered solid angle can replace distant light in the gather.
use crate::rt_gi::{self, lumen::probe_filter};
use crate::rt_waves::swap;

pub(crate) mod evidence;

pub const SWITCHES: [&str; 2] = ["--gi-contact", "--no-gi-contact"];

pub fn requested() -> bool {
    crate::facade::last_switch(rt_gi::process_args(), SWITCHES[0], SWITCHES[1])
}

/// Specialize the filter, gather and composite together. The alternative
/// child-probe atlas has no spatial filter and keeps its original path.
pub(crate) fn active() -> bool {
    let f = crate::look::shader_features();
    requested()
        && f.rt_gi
        && !f.path_trace
        && f.light_field
        && rt_gi::lumen_screen_probes_enabled()
        && probe_filter::startup_code() > 0.
}

impl crate::Renderer {
    pub fn gi_contact_active(&self) -> bool {
        requested()
            && self.light_field.is_some()
            && self.rt_gi().is_some_and(|g| g.gi_contact_active())
    }
}

/// Pass submissions, never a claim about the number of shaded pixels.
pub fn status(gi: Option<&rt_gi::RtGi>, field: bool, current_view: bool) -> serde_json::Value {
    let stats = gi.map(|g| g.stats());
    let compiled = gi.is_some_and(|g| g.contact_compiled);
    let reason = if !requested() {
        Some("not requested")
    } else if gi.is_none() {
        Some("opaque RT GI unavailable")
    } else if !field {
        Some("requires --light-field")
    } else if gi.is_some_and(|g| g.lumen_lite_active()) {
        Some("Lumen Lite owns diffuse GI")
    } else if !gi.is_some_and(|g| g.lumen_screen_probes_active()) {
        Some("requires screen probes")
    } else if !compiled {
        Some("requires an active spatial filter at pipeline creation")
    } else if !current_view {
        Some("no screen probes submitted for this view")
    } else if !stats.is_some_and(|s| s.gi_contact_last) {
        Some("latest GI encode skipped the filtered gather")
    } else {
        None
    };
    serde_json::json!({
        "requested": requested(), "compiled":compiled, "active":reason.is_none(),
        "submitted_frames":stats.map(|s| s.gi_contact_frames),
        "scope":"RT GI pass lifetime. Per-pixel correction requires uncovered near geometry.",
        "reason":reason,
    })
}

/// The filter's raw atlas contains first-hit distances until the last
/// store. Keep the near fraction in the same texel as the light. No
/// additional target, dispatch, visibility trace or history.
fn math() -> String {
    format!(
        "\nconst GC_BOUNCE: f32 = {:?};\n{}",
        crate::room_contact_shade::BOUNCE,
        crate::wgsl!("gi_contact_math.wgsl")
    )
}

pub(crate) fn filter(mut s: String) -> String {
    if !active() {
        return s;
    }
    let mine = "    var total = mine;";
    swap(
        &mut s,
        mine,
        &format!("{mine}\n    var contact = gc_near(own.a) * mine;"),
    );
    let add = "        total += weight;";
    swap(
        &mut s,
        add,
        &format!("{add}\n        contact += gc_near(s.a) * weight;"),
    );
    let store = "    textureStore(rt_out_a, vec2i(gid.xy), out);";
    swap(
        &mut s,
        store,
        &format!("    out.a = gc_filtered_alpha(out.a, own.a, contact, total);\n{store}"),
    );
    s.push_str(&math());
    s
}

pub(crate) fn gather(mut s: String) -> String {
    if !active() || !s.contains("fn lp_receiver(") {
        return s;
    }
    // Track the matching cosine quadrature, including jittered probe
    // classes. Restore sky visibility before any of the original sums.
    let texel = "incident += textureLoad(rt_in_a, vec2i(p), 0) * stencil.weights[j];";
    swap(
        &mut s,
        texel,
        "incident += gc_read(textureLoad(rt_in_a, vec2i(p), 0), saturate(nl) * stencil.weights[j], d) * stencil.weights[j];",
    );
    let start = "    let result = lp_integral(";
    let mut_result = "    var result = lp_integral(";
    let begin = s
        .find(start)
        .or_else(|| s.find(mut_result))
        .expect("the GI receiver integral");
    let end = begin + s[begin..].find(';').unwrap() + 1;
    let integral = s[begin..end].replace("let result", "var result");
    let opaque = if s.contains("fn tl_ratio(") {
        " && tl_ratio(pixel) <= 0."
    } else {
        ""
    };
    let observe = crate::rt_scene::lumen_evidence::enabled() && s.contains("fn lc_observe(");
    s.replace_range(begin..end, &correction(&integral, opaque, observe));
    s.push_str(&math());
    s.push_str(crate::wgsl!("gi_contact.wgsl"));
    if observe {
        evidence::instrument(&mut s);
    }
    s
}

fn correction(integral: &str, opaque: &str, observe: bool) -> String {
    let (corrected, unchanged, fallback) = if observe {
        (
            "\n            gc_corrected(pixel, n, local.xyz, residual, before, result.irradiance);",
            " else { lc_observe(select(119u, 120u, local.w > 0.)); }",
            " else { lc_observe(118u); }",
        )
    } else {
        ("", "", "")
    };
    format!(
        "    gc_bins = vec4f(0.);
    gc_weight = 0.;
    gc_light = vec4f(0.);
    gc_basis = vec3f(0.);
{integral}
    if (gc_weight > 0. && rt.jitter.x >= 1.{opaque}) {{
        let covered = gc_bins.w / gc_weight;
        let local = gc_contact(pixel, c, n, covered);
        let residual = gc_residual(local.w, covered);
        if (residual > 0.) {{
            let replace = gc_replace(residual, local.xyz, n);
            let before = result.irradiance;
            let near = gc_return(before, gc_bins, gc_weight);
            result.irradiance = mix(before, near, replace);
            result.open *= 1. - residual;
            result.angular *= lk_luma(result.irradiance) / max(lk_luma(before), 1e-8);{corrected}
        }}{unchanged}
    }}{fallback}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use crate::rt_gi::lumen;
    use wgpu::naga;

    #[test]
    fn gi_contact_integrates_once_or_falls_back() {
        let f = ShaderFeatures {
            rt_gi: true,
            rt_contact: true,
            light_field: true,
            interior_volumes: true,
            interior_pbr: true,
            ..ShaderFeatures::NONE
        };
        with_shader_features(f, || {
            rt_gi::with_lumen_screen_probes(true, || {
                crate::room_contact_shade::with(true, || {
                    for (args, on) in [
                        (&["--probe-spatial-filter", "--gi-contact"][..], true),
                        (&["--gi-contact", "--no-probe-spatial-filter"][..], false),
                        (
                            &["--probe-spatial-filter", "--gi-contact", "--no-gi-contact"][..],
                            false,
                        ),
                    ] {
                        rt_gi::with_process_args(args, || {
                            assert_eq!(active(), on);
                            assert_eq!(crate::room_contact_shade::built(), !on);
                        });
                    }
                });
            })
        });
    }

    #[test]
    fn gi_contact_retains_single_hit_coverage_and_rejects_empty_bins_gpu() {
        let src = math()
            + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    if (id.x != 0u) { return; }
    let hit = gc_unpack(gc_filtered_alpha(0., -.05, 0., 0.));
    let missing = gc_unpack(gc_filtered_alpha(-1., -60000., 0., 0.));
    let sky = gc_unpack(gc_filtered_alpha(1., 1., 0., 0.));
    let mixed = gc_unpack(gc_filtered_alpha(0., -.05, .25, 1.));
    results[0] = vec4f(hit, gc_residual(.9, hit.y), missing.x);
    results[1] = vec4f(sky, mixed);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else {
            return;
        };
        assert_eq!(&rows[0][..], &[0., 1., 0., -1., 1., 0., 0., 0.25]);
    }

    #[test]
    fn gi_contact_gpu_conserves_coverage_and_sky() {
        let body = crate::wgsl!("gi_contact.wgsl");
        let tag = body.find("fn gc_tap(").unwrap();
        let src = math()
            + &body[..tag]
            + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    if (id.x != 0u) { return; }
    let n = vec3f(0.,1.,0.);
    let flat = gc_height(vec3f(.02,0.,.03), n);
    let foot = gc_height(vec3f(.02,.05,0.), n);
    let far = gc_height(vec3f(.01,.5,0.), n);
    let near = gc_decode(vec4f(vec3f(.1),gc_pack(0.,.5)), .5);
    let sky = gc_decode(vec4f(vec3f(.25),gc_pack(1.,0.)), .5);
    let untraced = gc_decode(vec4f(0.,0.,0.,-1.), 1.);
    let covered = gc_bins.w / gc_weight;
    results[0] = vec4f(flat, foot, far, covered);
    results[1] = vec4f(near.w, sky.w, untraced.w, gc_residual(.25,covered));
    results[2] = vec4f(gc_residual(.5,covered), gc_residual(1.,1.),
                       gc_near(-60000.), gc_near(-.05));
    let steady = gc_return(vec3f(3.14159265),vec4f(.5),1.);
    results[3] = vec4f(steady, gc_residual(.9,.95));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 2, 1) else {
            return;
        };
        assert!(rows[0][1] > 0.8);
        assert_eq!(&rows[0][2..], &[0., 0.25, 0., 1., -1., 0.]);
        assert_eq!(rows[0][0], 0.);
        assert!((rows[1][0] - 1. / 3.).abs() < 1e-5);
        assert_eq!(&rows[1][1..4], &[0., 0., 1.]);
        assert!((rows[1][4] - std::f32::consts::PI).abs() < 1e-5);
        assert_eq!(rows[1][7], 0.);
    }

    #[test]
    fn gi_contact_gpu_bends_away_from_a_corner_and_only_shades_the_residual() {
        let body = crate::wgsl!("gi_contact.wgsl");
        let src = math()
            + &body[..body.find("fn gc_tap(").unwrap()]
            + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    if (id.x != 0u) { return; }
    let n = vec3f(0.,1.,0.);
    let right = vec4f(1.,0.,0.,1.);
    let forward = vec4f(0.,0.,1.,1.);
    let bent = gc_bent(n, .125 * (gc_visible(right,1.) + gc_visible(forward,1.)), .75);
    let flat = gc_bent(n,gc_visible(right,0.),1.);
    let lit = vec4f(1.,1.,1.,0.);
    let black = vec4f(0.);
    let a = normalize(vec3f(1.,1.,0.));
    let b = normalize(vec3f(-1.,1.,0.));
    _ = gc_read(lit,.5,a);
    _ = gc_read(lit,.5,b);
    results[0] = vec4f(bent,gc_replace(.25,bent,n));
    results[1] = vec4f(flat,gc_replace(.25,flat,n));
    gc_light = vec4f(0.);
    gc_basis = vec3f(0.);
    gc_weight = 0.;
    _ = gc_read(lit,.5,a);
    _ = gc_read(black,.5,b);
    results[2] = vec4f(gc_replace(.25,bent,n),gc_replace(.25,flat,n),
                      gc_replace(gc_residual(.25,.25),bent,n),gc_replace(1.,bent,n));
    gc_light = vec4f(0.);
    gc_basis = vec3f(0.);
    gc_weight = 0.;
    _ = gc_read(black,.5,a);
    _ = gc_read(lit,.5,b);
    results[3] = vec4f(gc_replace(.25,bent,n),gc_residual(.25,0.),0.,0.);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 2, 1) else {
            return;
        };
        let [x, y, z] = [rows[0][0], rows[0][1], rows[0][2]];
        assert!(x < 0. && z < 0. && y > 0.);
        assert!((x * x + y * y + z * z - 1.).abs() < 1e-5);
        assert_eq!(&rows[0][3..], &[0.25, 0., 1., 0., 0.25]);
        let [wall, flat, covered, closed, open, scalar, _, _] = rows[1];
        eprintln!(
            "contact removed light: wall {wall}, scalar {scalar}, open {open}, covered {covered}"
        );
        assert!(wall > scalar && scalar > open && open > 0.);
        assert_eq!([flat, covered, closed, scalar], [0.25, 0., 1., 0.25]);
    }

    #[test]
    fn gi_contact_filters_and_gathers_indoor_and_outdoor() {
        fn validate(src: &str) {
            let m = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&m)
            .unwrap_or_else(|e| panic!("{e:?}"));
        }
        for room in [false, true] {
            let f = ShaderFeatures {
                rt_gi: true,
                rt_contact: true,
                light_field: true,
                radiance_cache: true,
                rt_refine: true,
                surface_lighting: room,
                dynamic_lighting: true,
                enclosed_light: room,
                interior_pbr: room,
                interior_volumes: room,
                source_lighting: true,
                supermarket: true,
                ..ShaderFeatures::NONE
            };
            rt_gi::with_process_args(&["--gi-contact", "--probe-spatial-filter"], || {
                with_shader_features(f, || {
                    rt_gi::with_lumen_screen_probes(true, || {
                        rt_gi::with_lumen_probe_visibility(true, || {
                            lumen::isolated::with_test_samples(true, || {
                                lumen::jitter::with(room, || {
                                    crate::even_classes::with(room, || {
                                        crate::room_shared_weights::with(room, || {
                                            crate::room_edge_light::with(room, || {
                                                assert!(active());
                                                let trace = rt_gi::lumen_source(true, false);
                                                validate(&probe_filter::source(&trace));
                                                let integral = rt_gi::lumen_source(false, false);
                                                validate(&integral);
                                                let list =
                                                    lumen::speed::deferring_integrate(integral);
                                                validate(&lumen::probe_share::source(&list));
                                            })
                                        });
                                    })
                                });
                            })
                        });
                    })
                });
            });
        }
    }
}
