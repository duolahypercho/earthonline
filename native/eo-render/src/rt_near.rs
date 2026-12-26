//! `--traced-near-hits`: the GI history proof and the radiance cache's probe
//! relocation and motion check ask `rt_hit_ex` for a distance only (their
//! cut-off lies past the ray's end), so every hit returns before shading. The
//! compiler cannot tell and builds the hit's whole material shading into those
//! pipelines. With the switch on they call a copy of the query that ends there.

pub const SWITCHES: [&str; 2] = ["--traced-near-hits", "--no-traced-near-hits"];
const TOGGLE: &str = "traced_near_hits";

fn launched(args: &[String]) -> bool {
    crate::facade::last_switch(args, "--traced-near-hits", "--no-traced-near-hits")
}

fn cache_launched(args: &[String]) -> bool {
    crate::facade::last_switch(args, "--traced-cache-any-hit", "--no-traced-cache-any-hit")
}

/// The near pipelines are built when the switch is on, or in the lab, where the
/// toggle can turn them on later.
pub(crate) fn build() -> bool {
    launched(crate::rt_gi::process_args()) || crate::lab::enabled()
}

/// Whether this frame's passes run them.
pub(crate) fn active() -> bool {
    crate::lab::toggle_bool(TOGGLE, launched(crate::rt_gi::process_args()))
}

/// The text of the function `name` of `source`, to its closing brace.
fn function<'a>(source: &'a str, name: &str) -> &'a str {
    let at = source.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("no {name}"));
    let end = source[at..].find("\n}\n").expect("function end");
    &source[at..at + end + 3]
}

fn once(text: &str, needle: &str) -> usize {
    assert_eq!(text.matches(needle).count(), 1, "traced near hit boundary: {needle}");
    text.find(needle).unwrap_or_default()
}

/// `rt_hit_ex` as it runs when the cut-off is past the ray's end: the same
/// traversal and sea test, returning where each cut-off test stood.
fn near_query(source: &str) -> String {
    let mut f = function(source, "rt_hit_ex").replacen("fn rt_hit_ex(", "fn rt_hit_near(", 1);
    // The sea: distance only, so nothing past the cut-off test.
    let from = once(&f, "if (t_w < distance_only_before) { return r; }");
    let to = once(&f, "if (!bvh_hit)");
    f.replace_range(from..to, "return r;\n            }\n        }\n    }\n    ");
    // The traced scene. What a pass added inside the test (the hit's owner) stays.
    const CUT: &str = "if (h.t < distance_only_before) {";
    let from = once(&f, CUT);
    let inner = &f[from + CUT.len()..];
    let inner = inner[..inner.find('}').expect("cut-off block")].trim().to_owned();
    assert!(inner.ends_with("return r;") && !inner.contains('{'), "traced near hit cut-off: {inner}");
    f.truncate(from);
    f.push_str(&inner);
    f.push_str("\n}\n");
    f
}

/// `source` with each of `calls` (the arguments of a query whose cut-off is
/// `tmax + 1`, naming `rt_hit_ex` or its regional form) made on the near query.
pub(crate) fn specialize(mut source: String, calls: &[&str]) -> String {
    let near = near_query(&source);
    let mut regional = false;
    for args in calls {
        assert!(args.ends_with("+1."), "a near query's cut-off is past its end: {args}");
        let secondary = format!("rt_secondary_hit_ex({args})");
        let (old, new) = if source.contains(&secondary) {
            regional = true;
            (secondary, format!("rt_secondary_near({args})"))
        } else {
            (format!("rt_hit_ex({args})"), format!("rt_hit_near({args})"))
        };
        once(&source, &old);
        source = source.replacen(&old, &new, 1);
    }
    source.push_str(&near);
    if regional {
        let f = function(&source, "rt_secondary_hit_ex")
            .replacen("fn rt_secondary_hit_ex(", "fn rt_secondary_near(", 1);
        once(&f, "rt_hit_ex(");
        let f = f.replacen("rt_hit_ex(", "rt_hit_near(", 1);
        source.push_str(&f);
    }
    source
}

/// The GI temporal pass's history proof (lumen/history_support.wgsl).
pub(crate) fn temporal(source: String) -> String {
    specialize(source, &["eye, ray/reach, near_t, limit, false, limit+1."])
}

/// The radiance cache's relocation and motion check (lumen/radiance_update.wgsl,
/// lumen/radiance_visibility.wgsl).
pub(crate) fn radiance(source: String) -> String {
    specialize(source, &["o,d,0.,limit,false,limit+1.", "origin,lrc_ray(i),0.,reach,false,reach+1."])
}

/// `--traced-cache-any-hit`: the radiance cache's probe visibility
/// (lumen/radiance_interpolation.wgsl, placed by rt_scene.rs `module_source`)
/// asks only whether anything blocks the segment, up to eight times a sample.
/// `rt_blocked` answers that and ends at the first blocker.
pub const CACHE_SWITCHES: [&str; 2] = ["--traced-cache-any-hit", "--no-traced-cache-any-hit"];
const CACHE_TOGGLE: &str = "traced_cache_any_hit";
const NEAREST: &str = "return !rt_hit_ex(origin,delta/span,1e-5,span,false,span+1.).hit;";
const BLOCKED: &str = "return !rt_blocked(origin,delta/span,1e-5,span);";

pub(crate) fn build_cache() -> bool {
    cache_launched(crate::rt_gi::process_args()) || crate::lab::enabled()
}

pub(crate) fn cache_active() -> bool {
    crate::lab::toggle_bool(CACHE_TOGGLE, cache_launched(crate::rt_gi::process_args()))
}

/// The source with the yes-or-no query, where it samples the cache at all.
pub(crate) fn cache_any_hit(source: &str) -> Option<String> {
    source.contains(NEAREST).then(|| {
        once(source, NEAREST);
        source.replacen(NEAREST, BLOCKED, 1)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};

    #[test]
    fn traced_near_hits_are_off_until_named() {
        let [on, off] = SWITCHES.map(str::to_owned);
        assert!(!launched(&["--lumen".into()]));
        assert!(!cache_launched(std::slice::from_ref(&on)));
        assert!(launched(std::slice::from_ref(&on)));
        assert!(launched(&[off.clone(), on.clone()]));
        assert!(!launched(&[on, off]));
    }

    fn validate(source: &str, name: &str) {
        let module = wgpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    }

    /// The cache's visibility is one text in every pass that samples it.
    /// `rt_blocked` against `.hit` bit for bit is the GPU test
    /// rt_scene/exact_tests/visibility.rs `blocked_query_agrees_with_the_nearest_hit_query`.
    #[test]
    fn traced_cache_any_hit_specializes_the_pipeline_sources() {
        let f = ShaderFeatures {
            rt_gi: true, rt_reflect: true, glass_rt: true, surface_lighting: true, source_lighting: true,
            radiance_cache: true, dynamic_lighting: true, rt_refine: true, trace_authored: true,
            ..ShaderFeatures::NONE
        };
        with_shader_features(f, || {
            crate::radiance_cache::with_lumen_radiance_cache(true, || {
                for (name, source) in [("reflect", crate::rt_reflect::shader_source()), ("cache", crate::radiance_cache::shader_source())] {
                    let after = cache_any_hit(&source).unwrap_or_else(|| panic!("{name}: no cache visibility"));
                    assert!(!after.contains(NEAREST) && after.contains(BLOCKED));
                    validate(&after, name);
                }
            })
        });
    }

    /// The pipelines' own sources take the near query, with the game's features
    /// and both forms of the traversal, and the shading calls stay as they were.
    #[test]
    fn traced_near_hits_specialize_the_pipeline_sources() {
        for photoreal in [false, true] {
            let f = ShaderFeatures {
                rt_gi: true, surface_lighting: true, source_lighting: true, radiance_cache: true,
                dynamic_lighting: true, rt_refine: true, trace_authored: true, photoreal,
                ..ShaderFeatures::NONE
            };
            with_shader_features(f, || {
                crate::radiance_cache::with_lumen_radiance_cache(true, || crate::rt_gi::with_lumen_screen_probes(true, || {
                    crate::rt_gi::with_lumen_probe_visibility(true, || {
                        let before = crate::rt_gi::lumen::history::source(crate::rt_gi::lumen_source(false, false));
                        let after = temporal(before);
                        assert!(after.contains("proof_stamp = proof_owner(h); return r;\n}\n"));
                        assert!(after.contains("rt_hit_near(eye, ray/reach"));
                        validate(&after, "temporal");
                        let before = crate::radiance_cache::shader_source();
                        if before.contains("fn lrc_relocate(") {
                            let after = radiance(before.clone());
                            assert_eq!(after.matches("_near(o,d,0.,limit").count(), 1);
                            assert!(after.contains("fn rt_hit_near(") && after.contains("lrc_dynamic = "));
                            validate(&after, "radiance");
                        } else {
                            panic!("the native radiance cache is not in this source");
                        }
                    })
                }))
            });
        }
    }
}
