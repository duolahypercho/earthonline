use super::*;
use crate::look::{self, ShaderFeatures};
use wgpu::naga;

fn validate(src: String, trace: Option<(bool, bool)>) {
    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|err| panic!("{}", err.emit_to_string(&src)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|err| panic!("{}", err.emit_to_string(&src)));
    if let Some((enabled, screen)) = trace {
        let entry = |name| module.entry_points.iter().position(|e| e.name == name);
        let bound = |name, group, binding| {
            let usage = info.get_entry_point(entry(name).unwrap());
            module.global_variables.iter().any(|(h, g)| {
                !usage[h].is_empty()
                    && g.binding
                        .as_ref()
                        .is_some_and(|b| b.group == group && b.binding == binding)
            })
        };
        assert_eq!(entry("lr_resolve").is_some(), enabled);
        assert_eq!(bound("rr_trace", 2, 9), enabled);
        assert!(!bound("rr_trace_glass", 2, 9));
        for i in 12..=14 {
            assert_eq!(bound("rr_trace", 1, i), enabled && screen);
            assert!(!bound("rr_trace_glass", 1, i));
        }
        if enabled {
            assert!(bound("lr_resolve", 2, 10));
            assert!(!bound("lr_resolve", 2, 9));
            assert!(!bound("rr_trace", 2, 10));
        }
    }
    #[cfg(target_os = "macos")]
    {
        let opts = naga::back::msl::Options {
            lang_version: (2, 4),
            ..Default::default()
        };
        naga::back::msl::write_string(&module, &info, &opts, &Default::default()).unwrap();
    }
}

#[test]
fn lumen_reflections_dispatch_and_screen_bindings_are_independent() {
    let lite = ShaderFeatures {
        rt_reflect: true,
        ..ShaderFeatures::NONE
    };
    let full = ShaderFeatures {
        rt_reflect: true,
        path_trace: false,
        pt_specular: false,
        ..ShaderFeatures::ALL
    };
        for f in [lite, full] {
            look::with_shader_features(f, || {
                for active in [true, false] {
                    for screen in [true, false] {
                        crate::rt_gi::with_lumen_screen_trace(screen, || {
                            with_lumen_reflections(active, || {
                                let expected = Some((active, screen));
                                validate(crate::rt_reflect::shader_source(), expected);
                                validate(crate::rt_composite::shader_source(), None);
                            })
                        })
                    }
                }
            })
        }
    with_lumen_reflections(true, || {
        for f in [
            ShaderFeatures::NONE,
            ShaderFeatures {
                rt_reflect: true,
                path_trace: true,
                pt_specular: true,
                ..full
            },
        ] {
            look::with_shader_features(f, || assert!(!opaque_enabled()));
        }
    });
}

fn probe_shader() -> String {
    let shared = crate::wgsl!("reflection_math.wgsl");
    let share = crate::wgsl!("reflection_weight.wgsl");
    let kernel = r#"
struct Row { law:vec4f, result:vec4f }
@group(0) @binding(0) var<storage,read_write> observations: array<Row>;

@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) p:vec3u) {
    // The angular check is prior to production's 0.1 sampling bias. Use
    // independent quadrature over [0,1)^2 for bounded and ordinary VNDF.
    if (p.y >= 6u) {
        // Actual production directions, including GGXSamplingBias.
        let a = array<f32,3>(0.25,0.64,1.)[p.y - 6u];
        let v = vec3f(sqrt(0.75),0.,0.5);
        var law = vec4f(0.);
        for (var i=0u; i<512u; i++) {
            let xi = (vec2f(f32(p.x),f32(i))+0.5)/512.;
            let l = lr_direction(v, vec3f(0.,0.,1.), vec3f(1.,0.,0.), vec3f(0.,1.,0.), sqrt(a), xi);
            law += vec4f(select(0.,1.,l.z>0.), max(l.z,0.),0.,0.)/512.;
        }
        observations[p.y*512u + p.x] = Row(law,vec4f(0.));
        return;
    }
    let a = array<f32,6>(0.25, 0.25, 0.64, 1., 0.25, 0.64)[p.y];
    let z = select(0.5, 1., p.y >= 4u);
    let bounded = p.y != 0u;
    let v = vec3f(sqrt(1.-z*z), 0., z);
    let n = vec3f(0.,0.,1.);
    let t = vec3f(1.,0.,0.);
    let b = vec3f(0.,1.,0.);
    let xi = (f32(p.x)+0.5)/512.;
    let k = select(1.,lr_cap_k(v,a*a),bounded);
    let g = sqrt(a*a + (1.-a*a)*z*z);
    var law = vec4f(0.);
    for(var i=0u;i<512u;i++) {
        let uv = vec2f(xi,(f32(i)+0.5)/512.);
        let h = lr_visible_ggx(v,a,uv,bounded);
        let l = reflect(-v,h.xyz);
        let density_l = h.w/(4.*dot(v,h.xyz));
        let d = a*a/(LR_PI*pow(1.-(1.-a*a)*h.z*h.z,2.));
        // Smith G1(v) = 2 NoV / (NoV + g). The bounded cap changes
        // the normalizer by (NoV + g) / (k NoV + g).
        let expected = d/(2.*(k*z + g));
        law += vec4f(select(0.,1.,l.z>0.), max(l.z,0.),0.,0.)/512.;
        law.z = max(law.z,abs(density_l/expected-1.));
        law.w = max(law.w,abs(length(l)-1.));
        if (!(density_l>0. && density_l<1e10)) { law.z=10.; }
    }
    let color = vec3f(2.,10.,0.125);
    let pre = 1.25;
    var total = vec4f(0.);
    for(var i=0u;i<6u;i++) {
        let u = vec2f(xi,f32(i)/6.);
        let r = lr_direction(v,n,t,b,sqrt(a),u);
        let l = lr_to_neighbor(vec3f(0.1,0.,0.),r.xyz,0.4+f32(i),1.);
        let weight = lr_weight(v,n,a*a,l,r.w);
        total += vec4f(lr_encode(color,pre),1.) * weight;
    }
    let recovered = lr_resolved(total,vec3f(0.),pre);
    let grazing = normalize(vec3f(1.,0.,1e-5));
    let spec = lr_direction(grazing,n,t,b,0.,vec2f(0.,xi));
    let tiny = lr_direction(grazing,n,t,b,0.001,vec2f(xi,0.999999));
    var finite = select(0.,1.,tiny.w>=LR_MIN_CONE && tiny.w<=10000. && abs(length(tiny.xyz)-1.)<1e-4);
    if (any(lr_resolved(vec4f(0.),color,pre) != color) || lr_weight(v,n,a*a,-v,0.) != 0.) { finite = 0.; }
    if (any(spec.xyz!=reflect(-grazing,n)) || spec.w!=LR_MIN_CONE) { finite = 0.; }
    if (lr_valid_tap(vec2f(-1.,0.),vec2u(5,7),1.,1.) ||
        lr_valid_tap(vec2f(5.,2.),vec2u(5,7),1.,1.) ||
        lr_valid_tap(vec2f(2.,7.),vec2u(5,7),1.,1.) ||
        lr_valid_tap(vec2f(0.),vec2u(5,7),0.,1.) ||
        lr_valid_tap(vec2f(0.),vec2u(5,7),1.,-1.) ||
        !lr_valid_tap(vec2f(4.,6.),vec2u(5,7),1.,1.)) { finite = 0.; }
    let rough = array<f32,6>(0.,0.4,0.5,0.55,0.6,0.95)[p.y];
    observations[p.y*512u + p.x] = Row(law, vec4f(length(recovered-color), finite, lr_trace_share(rough,0.6), total.w));
}
"#;
    [shared, share, kernel].join("\n")
}

#[test]
fn lumen_reflections_furnace_shader_validates() {
    validate(probe_shader(), None);
}

#[test]
fn lumen_reflections_gpu_bounded_vndf_density_horizon_and_reconstruction() {
    let Some(rows) = crate::metal_energy_tests::read_grid(probe_shader(), 512, 9) else {
        return;
    };
    for (i, slice) in rows.chunks_exact(512).enumerate() {
        let avg = |index: usize| slice.iter().map(|r| r[index] as f64).sum::<f64>() / 512.;
        if i >= 6 {
            let (fraction, cosine) = [(0.98436, 0.56937), (0.98235, 0.58423), (1.0, 0.55)][i - 6];
            assert!((avg(0) - fraction).abs() < 0.0005, "biased {i} {}", avg(0));
            assert!((avg(1) - cosine).abs() < 0.0004, "biased {i} {}", avg(1));
            continue;
        }
        let expected = [
            (0.93001, None),
            (0.96067, Some(0.53816)),
            (0.95349, Some(0.53209)),
            (1.0, Some(0.5)),
            (1.0, None),
            (1.0, None),
        ][i];
        let weight = [1., 1., 1., 0.5, 0., 0.][i];
        // Independent integration in reflected spherical-cap coordinates.
        eprintln!(
            "reflection cap {i} hemisphere fraction {:.7}, E[max(dot(N,L),0)] {:.7}",
            avg(0),
            avg(1)
        );
        assert!((avg(0) - expected.0).abs() < 0.0005, "orientation {i}");
        if let Some(cosine) = expected.1 {
            assert!((avg(1) - cosine).abs() < 0.0004, "orientation {i}");
        }
        for row in slice {
            assert!(row.iter().all(|x| x.is_finite()), "{i} {row:?}");
            assert!(row[2] < 0.0002 && row[3] < 1e-5, "density {i} {row:?}");
            assert!(row[4] < 1e-4 && row[5] == 1. && row[7] > 0., "resolve {i} {row:?}");
            assert!((row[6] - weight).abs() < 1e-5, "weight {i} {row:?}");
        }
    }
}
