//! A refused stencil has no spatial donors. Integrate several proposals
//! from that receiver before the usual temporal and visibility checks.
//! Accepted probes and the unguarded gather keep their original code.
use super::super::process_args;

pub const ISOLATED_SWITCHES: [&str; 2] =
    ["--lumen-isolated-gather", "--no-lumen-isolated-gather"];

fn selected(args: &[String]) -> bool {
    args.iter().rev().find_map(|arg| {
        ISOLATED_SWITCHES.contains(&arg.as_str()).then_some(arg == ISOLATED_SWITCHES[0])
    }).unwrap_or(false)
}

#[cfg(test)]
thread_local! {
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(value) = SCOPED.with(std::cell::Cell::get) { return value; }
    selected(process_args())
}

#[cfg(test)]
pub(crate) fn with_test_samples<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) { SCOPED.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(SCOPED.with(|s| s.replace(Some(on))));
    body()
}

// Keep one copy of hardware hit lighting, card and radiance-cache lookup,
// screen acceptance, directional weight and the per-proposal firefly limit.
// The atlas also uses parts of the main trace. Only wrap the receiver body
// after the atlas and receiver programs have been separated.
pub(super) fn specialize(mut result: String, inspect: bool) -> String {
    fn swap(src: &mut String, old: &str, new: &str) {
        assert_eq!(src.matches(old).count(), 1, "isolated gather contract: {old}");
        *src = src.replacen(old, new, 1);
    }
    swap(&mut result, "    let g_alpha = rt_guide_lobe(world, n);",
        "");
    swap(&mut result, "// lp:sample",
        r#"// lp:sample
    let multi_base = rt_isolated_base(gid.xy, u32(rt.cam.w));
    var multi_total = vec4f(0.);
// st:SCREEN_TRACE+
    let g_alpha = rt_guide_lobe(world, n);
// st:end
// sf:SURFACE_LIGHTING+
    var multi_angular = vec2f(0.);
    let multi_view = normalize(-c.xyz);
    let multi_roughness = textureLoad(rt_gb_finish, px, 0).a;
// sf:end
    for (var multi_index = 0u; multi_index < RT_ISOLATED_RAYS; multi_index++) {
        let multi_u = rt_isolated_stratum(multi_base, multi_index);
        l = vec3f(0.);
        open = 0.;
// sf:LIGHT_FIELD+
        lf_hit = false;
// sf:end"#);
    swap(&mut result, "    let u_main = rt_rand2(gid.xy, u32(rt.cam.w), 0u);",
        "    let u_main = multi_u.xy;");
    swap(&mut result, "    let u_aux = rt_rand2(gid.xy, u32(rt.cam.w), 1u);",
        "    let u_aux = multi_u.wz;");
    swap(&mut result, "    let d = rt_cosine(n, rt_rand2(gid.xy, u32(rt.cam.w), 0u));",
        "    let d = rt_cosine(n, multi_u.xy);");
    swap(&mut result, r#"    let weight = rt_broad_weight(n, normalize(-c.xyz), d, textureLoad(rt_gb_finish, px, 0).a);
    textureStore(rt_out_c, hp, vec4f(y * weight, y, 0., 0.));"#,
        r#"    let weight = rt_broad_weight(n, multi_view, d, multi_roughness);
    multi_angular += vec2f(y * weight, y);"#);
    swap(&mut result, "    textureStore(rt_out_a, hp, vec4<f32>(irr, open));",
        r#"        multi_total += vec4f(irr, open);
    }
// sf:SURFACE_LIGHTING+
    textureStore(rt_out_c, hp, vec4f(multi_angular / f32(RT_ISOLATED_RAYS), 0., 0.));
// sf:end
    textureStore(rt_out_a, hp, rt_isolated_mean(multi_total));"#);
    if inspect && cfg!(test) {
        // Aggregate the actual cosine-measure shares of all positive routes.
        let old = "if (lp_refused != 0u) { textureStore(lp_support, hp, vec4u(lp_observe_primary(need_hw, inv_pdf > 0.))); }";
        assert_eq!(result.matches(old).count(), 1, "isolated GI route contract");
        result = result.replacen(old, r#"if (lp_refused != 0u) {
        let source_lane = select(1u, lp_tag, need_hw);
        if (inv_pdf > 0. && source_lane >= 1u && source_lane <= 3u) {
            lp_shares[source_lane - 1u] += inv_pdf;
        }
        if (multi_index + 1u == RT_ISOLATED_RAYS) {
            textureStore(lp_support, hp, vec4u(lp_route_word(lp_refused, 0u, lp_shares)));
        }
    }"#, 1);
    }
    result.push('\n');
    result.push_str(crate::wgsl!("isolated.wgsl"));
    result
}

#[cfg(test)]
#[path = "gnprobe.rs"]
mod gnprobe;

#[cfg(test)]
mod tests {
    use super::*;
    const HELPERS: &str = include_str!("isolated.wgsl");
    include!("reservoir_tests.rs");
    use crate::rt_gi;
    use wgpu::naga;

    // The external query inspector supplies these names, outside the shader
    // generator. Give Naga the same types in the observed permutation only.
    const ROUTES: &str = r#"
var<private> inspection_queries: u32;
var<private> inspection_counts: array<u32, 64>;
fn inspection_route(index: u32, pixel: vec2u, count: u32) {
    if (index < 64u) { inspection_counts[index] += count; }
}
"#;

    fn validate(src: &str) {
        let m = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m).unwrap_or_else(|e| panic!("{e:?}"));
    }

    #[test]
    fn isolated_gather_variants_and_scope() {
        let [on, off] = ISOLATED_SWITCHES.map(str::to_owned);
        assert!(!selected(&["--lumen".into()]));
        assert!(selected(&[off.clone(), on.clone()]));
        assert!(!selected(&[on, off]));
        for light in [false, true] {
            let f = crate::look::ShaderFeatures {
                rt_gi: true, rt_refine: light, surface_lighting: light, light_field: light,
                dynamic_lighting: light, radiance_cache: light,
                ..crate::look::ShaderFeatures::NONE
            };
            crate::look::with_shader_features(f, || {
                for guided in [false, true] {
                    for screen in [false, true] {
                        rt_gi::with_rt_screen_trace(guided, || {
                            rt_gi::with_lumen_screen_trace(screen, || {
                                for guarded in [false, true] {
                                    rt_gi::with_lumen_probe_visibility(guarded, || {
                                        for inspect in [false, true] {
                                            let off = with_test_samples(false, || rt_gi::lumen_source(false, inspect));
                                            let on = with_test_samples(true, || rt_gi::lumen_source(false, inspect));
                                            if guarded {
                                                assert!(on.contains("fn rt_isolated_stratum("));
                                                assert!(!off.contains("fn rt_isolated_stratum("));
                                                assert!(on.find("if (vd > 0. && lp_receiver(").unwrap()
                                                    < on.find("for (var multi_index").unwrap());
                                                if inspect {
                                                    validate(&format!("{on}\n{ROUTES}"));
                                                } else {
                                                    validate(&on);
                                                }
                                            } else {
                                                assert_eq!(off, on);
                                            }
                                            let atlas_off = with_test_samples(false, || rt_gi::lumen_source(true, inspect));
                                            let atlas_on = with_test_samples(true, || rt_gi::lumen_source(true, inspect));
                                            assert_eq!(atlas_on, atlas_off);
                                        }
                                    });
                                }
                            });
                        });
                    }
                }
            });
        }
        assert!(!selected(&[]));
    }

    // Actual active sampler and angular weight. The rough response reference
    // is independent regular quadrature in the cosine domain.
    fn function<'a>(source: &'a str, name: &str) -> &'a str {
        let start = source.find(&format!("fn {name}(")).unwrap();
        let end = start + source[start..].find("\n}").unwrap() + 2;
        &source[start..end]
    }

    #[test]
    fn isolated_gather_gpu_furnace_cosine_mis_and_rough_moments() {
        let earth = include_str!("../rt_gi.wgsl");
        let scene = include_str!("../rt_scene.wgsl");
        let common = include_str!("../look_common.wgsl");
        let mut src = String::from("const LK_PI: f32 = 3.141592653589793;\n");
        for (shader, name) in [
            (scene, "rt_pcg"), (scene, "rt_basis"), (scene, "rt_cosine"),
            (earth, "rt_sample_guided"), (common, "lk_rough_albedo"),
            (earth, "rt_broad_weight"), (earth, "rt_direction_ratio"),
        ] {
            src.push_str(function(shader, name));
            src.push('\n');
        }
        src.push_str(HELPERS);
        // Measure the real per-ray opening clamp too. Black samples and
        // misses are not inferred from their final diffuse colour.
        let opening = earth.lines().find(|s| s.trim_start().starts_with("open = clamp(open *"))
            .expect("GI sky estimator");
        src.push_str("fn opening(inv_pdf: f32, visible: f32) -> f32 { var open = visible;");
        src.push_str(opening);
        src.push_str(" return open; }\n");
        src.push_str(r#"
@group(0) @binding(0) var<storage,read_write> rows: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let theta = array<f32,6>(1.,1.,.35,.65,.35,1.)[id.x];
    let alpha = array<f32,6>(0.,.35,.35,.22,.00005,0.)[id.x];
    let n = normalize(select(vec3f(0.,0.,1.),vec3f(.31,-.47,.826),id.x>=3u));
    let t = rt_basis(n)[0];
    let g = normalize(n*theta+t*sqrt(max(0.,1.-theta*theta)));
    let guide = vec4f(g,alpha);
    let v = normalize(n*.8692744+t*sqrt(1.-.8692744*.8692744));
    let rough = array<f32,5>(.5,.6,.75,.9,1.)[id.y];
    var total = vec4f(0.);
    var moments = vec2f(0.);
    var split_moments = vec2f(0.);
    var max_weight = 0.;
    var good = true;
    const FRAMES = 2048u;
    for (var frame=0u;frame<FRAMES;frame++) {
        var sum = vec4f(0.);
        var angular = vec2f(0.);
        var split_angular = vec2f(0.);
        var min_broad = 1e20;
        var max_broad = 0.;
        let base = rt_isolated_base(id.xy,frame);
        for (var i=0u;i<RT_ISOLATED_RAYS;i++) {
            let u = rt_isolated_stratum(base,i);
            let sample = rt_sample_guided(n,guide,u.xy,u.z);
            let d = sample.xyz;
            let w = sample.w / LK_PI;
            let half_visible = select(0.,1.,dot(t,d)>0.);
            sum += vec4f(w,w*half_visible,opening(sample.w,1.),opening(sample.w,0.));
            let broad = rt_broad_weight(n,v,d,rough);
            if (w > 0.) {
                min_broad = min(min_broad,broad);
                max_broad = max(max_broad,broad);
            }
            angular += vec2f(w*broad,w);
            split_angular += vec2f(w*broad,w)*half_visible;
            max_weight = max(max_weight,w);
            good = good && w>=0. && w<=1./(1.-alpha)+.0001;
            good = good && all(u>=vec4f(0.)) && all(u<vec4f(1.));
            if (dot(n,d)<=0.) { good = good && w==0.; }
        }
        let ratio = rt_direction_ratio(angular);
        if (angular.y > 1e-6) {
            good = good && ratio >= min_broad-1e-4 && ratio <= max_broad+1e-4;
        } else {
            good = good && ratio == 1.;
        }
        let mean = rt_isolated_mean(sum);
        if (alpha==0.) {
            good = good && abs(mean.x-1.)<.00001;
        }
        total += mean;
        moments += angular / f32(RT_ISOLATED_RAYS);
        split_moments += split_angular / f32(RT_ISOLATED_RAYS);
    }
    var ref_full = vec2f(0.);
    var ref_half = vec2f(0.);
    for (var j=0u;j<64u;j++) {
        for (var i=0u;i<64u;i++) {
            let u = (vec2f(f32(i),f32(j))+.5)/64.;
            let d = rt_cosine(n,u);
            let pair = vec2f(rt_broad_weight(n,v,d,rough),1.);
            ref_full += pair;
            ref_half += pair*select(0.,1.,dot(t,d)>0.);
        }
    }
    total /= f32(FRAMES);
    good = good && total.w==0. && rt_direction_ratio(vec2f(0.))==1.;
    good = good && all(rt_isolated_mean(vec4f(0.)) == vec4f(0.));
    let at = 2u*(id.y*6u+id.x);
    rows[at] = vec4f(total.xyz,select(-1.,max_weight,good));
    rows[at+1u] = vec4f(rt_direction_ratio(moments),rt_direction_ratio(ref_full),
                         rt_direction_ratio(split_moments),rt_direction_ratio(ref_half));
}
"#);
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 6, 5) else { return; };
        for (i, row) in rows.iter().enumerate() {
            assert!(row.iter().all(|v| v.is_finite()), "{i}: {row:?}");
            assert!(row[3] >= 0., "proposal/black/bounds invariant: {i}: {row:?}");
            assert!((row[0] - 1.).abs() < 0.035, "white MIS mean: {i}: {row:?}");
            assert!((row[1] - 0.5).abs() < 0.035, "half-light mean: {i}: {row:?}");
            assert!((row[2] - 1.).abs() < 0.035, "opening mean: {i}: {row:?}");
            assert!((row[4] - row[5]).abs() < 0.055, "rough angular mean: {i}: {row:?}");
            assert!((row[6] - row[7]).abs() < 0.065, "rough split mean: {i}: {row:?}");
        }
    }
}
