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

#[test]
fn lumen_reflections_hemisphere_permutations() {
    let [on, off] = HEMISPHERE_SWITCHES;
    assert!(!hemisphere_requested(&[]));
    assert!(hemisphere_requested(&[off.into(), on.into()]));
    assert!(!hemisphere_requested(&[on.into(), off.into()]));
    for base in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
        let f = ShaderFeatures { rt_reflect: true, path_trace: false, pt_specular: false, ..base };
        look::with_shader_features(f, || {
            with_lumen_reflections(true, || {
                for screen in [false, true] {
                    crate::rt_gi::with_lumen_screen_trace(screen, || {
                        let fallback = crate::rt_reflect::source_with_hemisphere(false);
                        let guarded = crate::rt_reflect::source_with_hemisphere(true);
                        assert_ne!(guarded, fallback, "missing resolve discriminator");
                        validate(fallback, Some((true, screen)));
                        validate(guarded, Some((true, screen)));
                    });
                }
            });
        });
    }
    validate(hemisphere_grid(), None);
}

// Keep the production resolve body, five disk taps, contact, weight, colour
// encoding and nearest-hit update. Substitute only its inputs and output.
// Each lane evaluates both arms with exactly the same ray and depth records.
fn hemisphere_grid() -> String {
    let reflect = crate::wgsl!("../rt_reflect.wgsl");
    let sea = &reflect[reflect.find("const RR_SEA_RADIUS").unwrap()..reflect.find("fn rr_hemi_oct(").unwrap()];
    let resolve = |hemisphere| {
        let raw = resolve_shader(hemisphere);
        let start = raw.find("fn lr_resolve(").unwrap();
        raw[start..].split_once('{').unwrap().1
            .replace("textureLoad(", "fixture_load(")
            .replace("textureStore(", "fixture_store(")
    };
    let inputs = r#"
struct Frame { size: vec4u, cam: vec4f }
struct Look { key: vec4f }
struct Row { before: vec4f, after: vec4f }
@group(0) @binding(0) var<storage,read_write> result: array<Row>;
var<private> rr: Frame;
var<private> look: Look;
var<private> lane: u32;
var<private> origin: vec3f;
var<private> normal: vec3f;
var<private> encoded_n: vec3f;
var<private> probe_value: vec4f;
const rr_in_a = 1u;
const rr_in_b = 2u;
const lr_rays = 3u;
const rr_gb_c = 4u;
const rr_gb_n = 5u;
const rr_out_a = 6u;
fn lk_regional_view() -> bool { return (lane >= 4u && lane <= 9u && lane != 7u) || lane == 18u || lane == 19u; }
fn shoreline() -> bool { return lk_regional_view() && lane != 6u; }
fn bank_normal() -> vec3f { return normalize(vec3f(-.04,1.,0.)); }
fn rt_rand2(p: vec2u, f: u32, salt: u32) -> vec2f { return vec2f(.5); }
fn rr_pos(px: vec2i) -> vec4f {
    var delta = vec3f(0.);
    if (any(px != vec2i(64))) {
        if (lane == 1u) { delta.y = -.16; }
        if (lane == 2u) { delta.y = .16; }
        // A neighboring tilted dry bank stands 20 mm above the water.
        if (shoreline()) { delta = vec3f(0.,.02,.025); }
        if (lane == 14u) { delta.y = -2.; }
        if (lane == 15u) { delta.y = -.4; }
    }
    return vec4f(origin + delta, 1.);
}
fn fixture_load(slot: u32, p: vec2i, level: i32) -> vec4f {
    let center = all(p == vec2i(32));
    if (slot == rr_in_a) {
        return select(vec4f(0.,1.,0.,select(2.,12.,lane == 15u)), vec4f(1.,0.,0.,8.), center);
    }
    if (slot == rr_in_b) {
        return vec4f(select(normal, bank_normal(), !center && shoreline()), select(10.,-1.,center && lane == 12u));
    }
    if (slot == rr_gb_c) {
        let rough = select(select(.3,.05,lane == 10u), -.3, lane == 13u);
        return vec4f(0.,0.,0.,rough);
    }
    if (slot == rr_gb_n) {
        // Same depth, tangent, roughness and horizon. Only the even-pixel
        // receiver class differs, in each direction across a silhouette.
        let primary = all(p == vec2i(64));
        let person = (lane == 20u && primary) || (lane == 21u && !primary) || lane == 22u;
        return vec4f(encoded_n, select(2./3., 1./3., person));
    }
    if (center) { return vec4f(reflect(normalize(origin), normal), select(1.,0.,lane == 11u)); }
    if (lane == 3u) { return vec4f(0.,0.,1.,1.); }
    // The fallback itself points up, but the contact coincides with the center.
    if (lane == 14u) { return vec4f(0.,1.,0.,1.); }
    var y = select(.04, -.04, lane == 2u || lane == 16u);
    if (lane == 4u) { y = -.025; }
    if (lane == 8u || lane == 9u || lane == 18u) { y = -.00998; }
    if (lane == 19u) { y = -.01002; }
    return vec4f(-sqrt(1.-y*y),y,0.,1.);
}
fn fixture_store(slot: u32, p: vec2i, c: vec4f) { probe_value = c; }
fn unguarded(gid: vec3u) {
"#;
    let kernel = r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    lane = id.x;
    origin = -10. * vec3f(sqrt(1.-.08*.08), .08, 0.);
    normal = vec3f(0.,1.,0.);
    // Keep the mirror above the sea in the producer. The bank contact in
    // lane 4 lies above the tilted facet but below the geometry. Lane 5
    // deliberately reverses those senses. Only the sea horizon applies.
    if (lane == 4u) { normal = normalize(vec3f(-.025,1.,0.)); }
    if (lane >= 5u && lane <= 7u) { normal = normalize(vec3f(.12,1.,0.)); }
    if (lane == 14u) { origin.y = -1.; }
    // Downward-facing solid. Negative world Y is incident in lane 16.
    if (lane == 16u || lane == 17u) { origin.y = .8; normal.y = -1.; }
    // Lane 7 is a non-regional control with deliberately compressed radius.
    encoded_n = round(rr_ground_normal(normal, shoreline() || lane == 7u) * 1023.) / 1023.;
    if (lk_regional_view() || lane == 7u) { normal = normalize(encoded_n * 2. - 1.); }
    var x = 0.;
    // A +40 um contact after 2 m crosses the local horizon at X about 127.42 m.
    // Both eyes lie beyond it. Using only the eye or only the eye-relative
    // origin instead of their sum must fail at least one of these two lanes.
    if (lane == 8u || lane == 9u) { x = select(133.,123.,lane == 9u); }
    if (lane == 18u || lane == 19u) { x = select(320.,-320.,lane == 19u); }
    rr.size = vec4u(64,64,128,128);
    rr.cam = vec4f(vec3f(x,-x*x/(2.*6371000.),0.) - origin, 0.);
    if (shoreline()) {
        let up = rr_sea_up((origin + rr.cam.xyz).xz);
        let mirror = fixture_load(lr_rays, vec2i(32), 0).xyz;
        let donor = fixture_load(lr_rays, vec2i(33), 0).xyz;
        let bank_v = normalize(-rr_pos(vec2i(66)).xyz);
        let contact = (rr_pos(vec2i(66)).xyz - origin) + 2. * donor;
        let tilted = dot(normal, contact);
        if ((lane == 4u && (tilted <= 0. || rr_above_sea(up, contact))) ||
            (lane == 5u && (tilted >= 0. || !rr_above_sea(up, contact))) ||
            !rr_is_sea(encoded_n * 2. - 1.) || !rr_above_sea(up, mirror) ||
            dot(bank_normal(), bank_v) <= 0. || dot(bank_normal(), donor) <= 0.) {
            result[lane] = Row(vec4f(-1.),vec4f(-1.));
            return;
        }
    }
    look.key.w = 1.;
    unguarded(vec3u(32,32,0));
    let baseline = probe_value;
    probe_value = vec4f(-1.);
    guarded(vec3u(32,32,0));
    result[lane] = Row(baseline,probe_value);
}
"#;
    [crate::wgsl!("reflection_math.wgsl"), sea, inputs, &resolve(false),
        "fn guarded(gid: vec3u) {", &resolve(true), kernel].join("\n")
}

#[test]
fn lumen_reflections_gpu_hemisphere_rejects_color_and_nearest_together() {
    let Some(rows) = crate::metal_energy_tests::read_grid(hemisphere_grid(), 23, 1) else { return };
    for (i, row) in rows.iter().enumerate() {
        assert!(row.iter().all(|x| x.is_finite()), "{i}: {row:?}");
        let (before, after) = row.split_at(4);
        match i {
            // No resolve on a mirror, missing ray, absent depth or signed lake.
            10..=13 => {
                assert_eq!(before, &[1.,0.,0.,8.]);
                assert_eq!(after, before);
            }
            20 | 21 => {
                assert!((before[0] - 1.).abs() < 1e-5, "{i}: lost center {row:?}");
                assert_eq!(&before[1..], &[0.,0.,8.], "{i}: mixed receiver classes {row:?}");
                assert_eq!(after, before, "{i}: class rejection depends on the horizon switch");
            }
            // Above oriented solid or true local water horizon, including
            // the inverted solid, tilted wave, negative-X curvature and
            // matching opaque people on both ends of the gather.
            0 | 2 | 5 | 9 | 16 | 19 | 22 => {
                assert!(before[1] > 0. && before[3] == 2., "{i}: {row:?}");
                assert_eq!(after, before, "{i}: valid neighbor changed");
            }
            // Below, tangent, submerged, land, non-regional packed
            // normal, curvature, coincident contact and center-distance cap.
            _ => {
                assert!(before[1] > 0., "{i}: missing rejected contribution {row:?}");
                assert_eq!(before[3], if i == 15 { 8. } else { 2. });
                assert!((after[0] - 1.).abs() < 1e-5, "{i}: lost center {row:?}");
                assert_eq!(&after[1..], &[0.,0.,8.], "{i}: radiance or distance leaked");
            }
        }
    }
}

/// (`--reflect-read-only`) The trace with the switch's lines builds; without it
/// the text is as before (the older indoor wall rule stays off under Lumen).
#[test]
fn the_read_only_rays_build_and_are_absent_when_off() {
    // (the wall rule is of sealed volumes under `--house-cycles-pbr`, as the composite has it)
    let f = ShaderFeatures { rt_reflect: true, path_trace: false, pt_specular: false, house_cycles_pbr: true, interior_volumes: true, ..ShaderFeatures::ALL };
    look::with_shader_features(f, || {
        with_lumen_reflections(true, || {
            let off = crate::reflect_read_only::with_asked(false, crate::rt_reflect::shader_source);
            // (the switch's lines stay comments)
            assert!(!off.contains("|| rr_read_only(") && !off.contains("\nfn rr_read_only(") && !off.contains("/* ro:wall */"));
            let on = crate::reflect_read_only::with_asked(true, crate::rt_reflect::shader_source);
            assert!(on.contains("\nfn rr_read_only(") && on.contains("|| rr_read_only(px, hc_r_lim"));
            validate(on, Some((true, crate::rt_gi::lumen_screen_trace_enabled())));
        })
    });
}

#[path = "layer_tests.rs"]
mod layers;
