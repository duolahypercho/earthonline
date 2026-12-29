//! Launch specializations shared by the playable and offline render paths.
use std::sync::OnceLock;

pub const EDGES: [&str; 2] = ["--stable-edges", "--no-stable-edges"];
pub const COVERAGE: [&str; 2] = ["--edge-coverage", "--no-edge-coverage"];
pub const MOTION_COVERAGE: [&str; 2] = ["--motion-coverage", "--no-motion-coverage"];
pub const INDIRECT: [&str; 2] = ["--stable-indirect", "--no-stable-indirect"];

pub fn accepts(arg: &str) -> bool {
    MOTION_COVERAGE.contains(&arg) || EDGES.contains(&arg) || COVERAGE.contains(&arg) || INDIRECT.contains(&arg)
}

fn requested(pair: [&str; 2], args: impl DoubleEndedIterator<Item = String>) -> bool {
    args.rev()
        .find(|arg| pair.contains(&arg.as_str()))
        .as_deref()
        == Some(pair[0])
}

pub fn edges() -> bool {
    #[cfg(test)]
    if FORCE.get() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(EDGES, std::env::args()))
}

pub fn coverage() -> bool {
    #[cfg(test)]
    if FORCE.get() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    edges() && *ON.get_or_init(|| requested(COVERAGE, std::env::args()))
}

pub fn motion_coverage() -> bool {
    #[cfg(test)]
    if FORCE.get() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    coverage() && *ON.get_or_init(|| requested(MOTION_COVERAGE, std::env::args()))
}

pub fn indirect() -> bool {
    #[cfg(test)]
    if FORCE.get() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(INDIRECT, std::env::args()))
}

pub(crate) fn sharpen_shader() -> String {
    let weight = if edges() {
        crate::wgsl!("edge_sharpen.wgsl")
    } else {
        "fn edge_sharpen_weight(gradient: vec2f, span: f32) -> f32 { return 1.; }"
    };
    let luma = if coverage() {
        crate::wgsl!("edge_coverage.wgsl")
    } else {
        "fn edge_luma(src: texture_2d<f32>, p: vec2i, dims: vec2i, e: f32, gradient: vec2f, mn: f32, mx: f32, ec: f32, ls: f32) -> f32 { return ls; }"
    };
    format!("{weight}\n{luma}")
}

#[cfg(test)]
thread_local! { static FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_launch_switches_use_last_request() {
        for pair in [EDGES, COVERAGE, INDIRECT, MOTION_COVERAGE] {
            assert!(pair.iter().all(|s| accepts(s)));
            assert!(!requested(pair, std::iter::empty()));
            assert!(requested(
                pair,
                [pair[1], pair[0]].into_iter().map(String::from)
            ));
            assert!(!requested(
                pair,
                [pair[0], pair[1]].into_iter().map(String::from)
            ));
        }
    }

    #[test]
    fn resolve_and_cinematic_variants_validate() {
        use crate::look::{self, ShaderFeatures};
        use wgpu::naga;
        FORCE.set(true);
        for hyper in [false, true] {
            let f = ShaderFeatures {
                camera: true,
                cinematic: true,
                hyper_tonemap: hyper,
                motion_vectors: hyper,
                tsr: true,
                rt_gi: true,
                surface_lighting: hyper,
                interior_volumes: true,
                interior_pbr: true,
                ..ShaderFeatures::ALL
            };
            look::with_shader_features(f, || {
                crate::sun_rule::DAYLIGHT_TEST.set(hyper);
                let gi = crate::room_light_frames::with(hyper, || {
                    crate::room_light_frames::temporal(crate::rt_gi::shader_source())
                });
                crate::sun_rule::DAYLIGHT_TEST.set(false);
                for shader in [
                    gi,
                    crate::sky::resolve_source(&look::look_common_source()),
                    crate::cine_post::shader_source(),
                ] {
                    let module = naga::front::wgsl::parse_str(&shader)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&shader)));
                    naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap();
                }
            });
        }
        FORCE.set(false);
    }

    #[test]
    fn coverage_and_sharpening_on_gpu() {
        let sky = crate::wgsl!("sky_resolve.wgsl");
        let start = sky.find("fn rs_coverage_weight(").unwrap();
        let end = start + sky[start..].find("// sf:end").unwrap();
        let src = format!(
            "{}\n{}\n",
            &sky[start..end],
            crate::wgsl!("edge_sharpen.wgsl")
        ) + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let phase = vec2f(id.xy) / 8. - .5;
    var totals = vec3f(0.);
    for (var i = 0; i < 9; i++) {
        let ij = vec2f(f32(i%3 - 1),f32(i/3 - 1));
        totals += vec3f(1., ij - phase) * rs_coverage_weight(ij, phase);
    }
    let index = 2u * (id.y * 9u + id.x);
    results[index] = vec4f(totals, rs_edge_support(vec2f(0., 3.), 0., 1., 0., false));
    results[index+1u] = vec4f(rs_edge_support(vec2f(0., 3.), 0., 1., 1., true),
                              rs_edge_support(vec2f(0.), 0., 1., 0., true),
                              edge_sharpen_weight(vec2f(0.), 1.),
                              edge_sharpen_weight(vec2f(1., 0.), 1.));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 9, 9) else {
            eprintln!("No GPU adapter for coverage checks");
            return;
        };
        assert_eq!(rows.len(), 81);
        for row in rows {
            for (got, expected) in row.into_iter().zip([1., 0., 0., 1., 0., 0., 1., 0.]) {
                assert!((got - expected).abs() < 1e-5, "{row:?}");
            }
        }
    }

    #[test]
    fn edge_coverage_recovers_faint_shadows_and_rejects_unstable_history() {
        let sky = crate::wgsl!("sky_resolve.wgsl");
        let start = sky.find("fn rs_edge_support(").unwrap();
        let end = start + sky[start..].find("// sf:end").unwrap();
        let src = sky[start..end].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {
    let g = vec2f(0., .24);
    results[0] = vec4f(rs_edge_support(g, .92, 1., 0., true),
                       rs_edge_support(g, .92, 1., 1., true),
                       rs_edge_support(vec2f(0.), .92, 1., 0., true),
                       rs_edge_support(g, .92, 1., 0., false));
    results[1] = vec4f(0.);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else {
            eprintln!("No GPU adapter for edge coverage");
            return;
        };
        let [edge, rejected, flat, previous, ..] = rows[0];
        assert!(edge > 0.99 && previous < edge && rejected == 0. && flat == 0.);
    }

    #[test]
    fn indirect_history_limits_spikes_but_allows_darkening_and_resets() {
        let gi = crate::wgsl!("rt_gi.wgsl");
        let start = gi.find("fn rt_indirect_weight(").unwrap();
        let end = start + gi[start..].find("// sf:end").unwrap();
        let src = gi[start..end].to_owned()
            + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let base = vec3f(.1, .05, .01);
    let big = base + vec3f(0.,0.,1.);
    let no_history = rt_indirect_weight(base, big, 1.);
    let dark = rt_indirect_weight(base, vec3f(0.), 64.);
    let normal = rt_indirect_weight(base, 1.05 * base, 64.);
    let k = rt_indirect_weight(base, big, 64.);
    var settled = base;
    for (var i = 0; i < 24; i++) {
        settled = mix(settled, base * 2., rt_indirect_weight(settled, base * 2., 16.));
    }
    results[0] = vec4f(no_history, dark, normal, mix(base, big, k).b);
    results[1] = vec4f(settled, rt_indirect_weight(vec3f(0.), big, 32.));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else {
            eprintln!("No GPU adapter for indirect light checks");
            return;
        };
        assert_eq!(rows.len(), 1);
        for (got, expected) in rows[0]
            .into_iter()
            .zip([1., 1., 1., 0.011, 0.2, 0.1, 0.02, 1.])
        {
            assert!((got - expected).abs() < 1e-5, "{:?}", rows[0]);
        }
    }
}
