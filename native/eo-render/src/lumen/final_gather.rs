//! Final diffuse estimator for the ordinary opaque GI pass. The light
//! field and its visibility rays are shared with the other native receivers.
use super::{RtGi, process_args};
use serde_json::{Value, json};

pub const LUMEN_LITE_SWITCHES: [&str; 2] = ["--lumen-lite", "--no-lumen-lite"];

pub(super) fn requested() -> bool {
    let [on, off] = LUMEN_LITE_SWITCHES;
    crate::facade::last_switch(process_args(), on, off)
}

pub(super) fn lite() -> bool {
    requested()
        && !super::restir_gather::selected()
        && crate::look::shader_features().light_field
        && crate::radiance_cache::native::active()
}

/// Only the selected clip path can read this witness. Probe gathers own
/// their own support binding and report their donor key instead.
pub(super) fn sample_choice() -> bool {
    let f = crate::look::shader_features();
    let args = process_args();
    crate::rt_scene::lumen_evidence::enabled()
        && args.iter().any(|s| s == "--clip")
        && crate::facade::last_switch(args, "--light-samples", "--no-light-samples")
        && f.rt_gi && !f.path_trace && !super::lumen_screen_probes_enabled()
}

/// Binding 13 is the dormant R32F variance scratch on this route. The
/// filter computes variance inline. Nothing reads this image for shading.
pub(super) fn record_choice(mut pass: String, lite: bool) -> String {
    use crate::rt_waves::swap;
    pass.push_str("\n@group(2) @binding(13) var lite_choice: texture_storage_2d<r32float, write>;\n");
    swap(&mut pass, "// lp:clear", "textureStore(lite_choice, hp, vec4f(0.));");
    if lite {
        swap(&mut pass, "if(!use_field){return false;}",
            "textureStore(lite_choice, hp, vec4f(select(1., 2., use_field)));
    if(!use_field){return false;}");
    } else {
        swap(&mut pass, "// lp:store",
            "if (vd > 0.) { textureStore(lite_choice, hp, vec4f(1.)); }");
    }
    pass
}

pub(super) fn specialize(raw: &str) -> String {
    let mut pass = raw.to_string();
    crate::rt_waves::swap(
        &mut pass,
        "// lp:receiver\n",
        "    if (vd > 0. && lite_receiver(hp,c.xyz,n,vd)) { return; }\n",
    );
    let helper = crate::wgsl!("light_gather.wgsl");
    pass.push('\n');
    if super::lumen::scene::requested(crate::look::shader_features()) {
        pass.push_str(&helper.replace(
            "// lite:observe",
            "lc_observe(select(113u,112u,use_field));",
        ));
    } else {
        pass.push_str(helper);
    }
    pass
}

/// Count actual traced GI submissions independently of the selected
/// pipeline. Only the card evidence path can count individual receivers.
pub fn lumen_final_gather_status(
    gi: Option<&RtGi>,
    native_cache: bool,
    field: bool,
    frames: Option<u64>,
) -> Value {
    let supported = gi.is_some() && field && native_cache;
    let compiled = gi.is_some_and(|g| g.lite);
    let active = compiled && frames.is_some_and(|count| count > 0);
    let reason = if !requested() {
        Some("not requested")
    } else if super::restir_gather::selected() {
        Some("ReSTIR gather requested later")
    } else if gi.is_none() {
        Some("opaque RT GI unavailable")
    } else if !field {
        Some("light field unavailable")
    } else if !native_cache {
        Some("native radiance cache unavailable")
    } else if !compiled {
        Some("pipeline unavailable")
    } else if !active {
        Some("awaiting a submitted GI frame")
    } else {
        None
    };
    let restir = gi.is_some_and(RtGi::lumen_restir_gather_active);
    let eligible = gi.is_some_and(|g| {
        g.lumen_probe_visibility_active() && super::restir_gather::supported(&g.device.limits())
    });
    let submitted = restir && frames.is_some_and(|n| n > 0);
    let history = gi.filter(|_| restir).and_then(|g| {
        let state = g.state.lock().unwrap();
        let size = state.targets.as_ref()?.size;
        let bytes = super::restir_gather::bytes(&g.device.limits(), size);
        Some(json!({"bytes":bytes,"full":bytes==u64::from(size.0)*u64::from(size.1)*16}))
    });
    let why = if !super::restir_gather::requested() {
        Some("not requested")
    } else if !super::restir_gather::selected() {
        Some("Lite gather requested later")
    } else if gi.is_none() {
        Some("opaque RT GI unavailable")
    } else if !gi.is_some_and(RtGi::lumen_probe_visibility_active) {
        Some("requires screen probes and probe visibility")
    } else if !eligible {
        Some("receiver history binding unavailable")
    } else if !restir {
        Some("pipeline unavailable")
    } else if !submitted {
        Some("awaiting a submitted GI frame")
    } else {
        None
    };
    json!({
        "restir":{"requested":super::restir_gather::requested(),"supported":eligible,"specialized":restir,
            "active":submitted,"submitted_frames":frames.map(|n|if restir {n}else{0}),"reason":why,
            "history":history,
            "scope":"Previous proposal and current light. Oversized views use spatial proposals only. Refused receivers trace inline, without a separate list or adaptive probe dispatch."},
        "lite":{"requested":requested(),"supported":supported,"specialized":compiled,"active":active,
            "submitted_frames":frames.map(|n|if compiled {n}else{0}),"reason":reason},
        "owner":if gi.is_none() {"scene lighting"} else if compiled {"lumen-lite"} else if restir {"lumen-restir-gather"}
            else if gi.is_some_and(RtGi::lumen_screen_probes_active) {"screen probes"} else {"receiver rays"},
        "scope":"Opaque half-rate GI. Renderer lifetime submissions include receiver fallbacks. Observe the surface cache for per-receiver decisions."
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures as F, with_shader_features};
    use crate::rt_gi::{self, with_process_args};

    pub(super) fn validate(source: &str) {
        let shader = wgpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&shader)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    }

    #[test]
    fn lumen_probe_capture_does_not_bind_live_or_guarded_variance() {
        let f = F { rt_gi:true, ..F::NONE };
        crate::rt_scene::lumen_evidence::with_test_observer(|| {
            for (args, probes, expected) in [
                (&["--play","--light-samples"][..], false, false),
                (&["--clip"], false, false),
                (&["--clip","--light-samples","--no-light-samples"], false, false),
                (&["--clip","--light-samples"], true, false),
                (&["--clip","--light-samples"], false, true),
            ] {
                with_process_args(args, || rt_gi::with_lumen_screen_probes(probes, || {
                    with_shader_features(f, || assert_eq!(sample_choice(),expected));
                    with_shader_features(F {path_trace:true,..f}, || assert!(!sample_choice()));
                    with_shader_features(F::NONE, || assert!(!sample_choice()));
                }));
            }
        });
    }

    #[test]
    fn lumen_lite_owns_only_a_supported_native_field() {
        rt_gi::with_lumen_screen_probes(true, || {
            crate::radiance_cache::with_lumen_radiance_cache(true, || {
                let f = F {
                    rt_gi: true,
                    light_field: true,
                    radiance_cache: true,
                    ..F::NONE
                };
                for features in [
                    f,
                    F {
                        path_trace: true,
                        ..f
                    },
                    F {
                        light_field: false,
                        ..f
                    },
                    F {
                        radiance_cache: false,
                        ..f
                    },
                ] {
                    with_shader_features(features, || {
                        with_process_args(&["--lumen-lite"], || {
                            let expected = !features.path_trace
                                && features.light_field
                                && features.radiance_cache;
                            assert_eq!(lite(), expected);
                            assert_eq!(rt_gi::lumen_screen_probes_enabled(), !expected);
                        });
                    });
                }
                for surface_lighting in [false, true] {
                    with_shader_features(
                        F {
                            surface_lighting,
                            ..f
                        },
                        || {
                            let normal = with_process_args(&[], rt_gi::shader_source);
                            assert_eq!(
                                normal,
                                with_process_args(
                                    &["--lumen-lite", "--no-lumen-lite"],
                                    rt_gi::shader_source
                                )
                            );
                            for observed in [false, true] {
                                rt_gi::with_lumen_surface_cache(observed, || {
                                    with_process_args(&["--lumen-lite"], || {
                                        validate(&rt_gi::shader_source());
                                        validate(&crate::rt_composite::shader_source());
                                    })
                                });
                            }
                        },
                    );
                }
            });
        });
    }

    #[test]
    fn lumen_lite_gpu_holes_use_the_original_ray_and_dark_is_valid() {
        let src = crate::wgsl!("light_gather.wgsl");
        let choose = src.split_once("fn lite_receiver(").unwrap().0;
        let shader = format!(
            r#"{choose}
@group(0) @binding(0) var<storage,read_write> rows:array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id:vec3u){{
    let f=vec4f(0.,0.,0.,f32(id.x)*.25);
    var owners=vec2f(0.);
    var total=vec3f(0.);
    for(var i=0u;i<256u;i++){{
        if(lite_accept(f,(f32(i)+.5)/256.)){{owners.x+=1.;total+=f.rgb;}}
        else{{owners.y+=1.;total+=vec3f(.25,.5,1.);}}
    }}
    rows[id.x*2u]=vec4f(owners,0.,0.);
    rows[id.x*2u+1u]=vec4f(total/256.,0.);
}}
"#
        );
        let Some(rows) = crate::metal_energy_tests::read_grid(shader, 5, 1) else {
            return;
        };
        for (i, row) in rows.iter().enumerate() {
            let coverage = i as f32 * 0.25;
            assert_eq!(row[0] + row[1], 256.);
            assert_eq!(row[0], coverage * 256.);
            assert_eq!(row[4..7], [0.25, 0.5, 1.].map(|x| x * (1. - coverage)));
        }
    }
}
