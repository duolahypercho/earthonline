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
                foliage_velocity: hyper,
                tsr: true,
                restir_di: hyper,
                rt_gi: true,
                light_field: true,
                radiance_cache: true,
                path_trace: false,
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
                    crate::rt_composite::shader_source(),
                    look::city_shader_source(),
                    crate::room_air::with(hyper, || crate::sky::resolve_source(&look::look_common_source())),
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
    fn crossing_the_previous_view_keeps_room_visibility_continuous_on_gpu() {
        let source = crate::wgsl!("look_light.wgsl");
        let start = source.find("fn lk_room_visibility(").unwrap();
        let end = start + source[start..].find("\n}").unwrap() + 2;
        let mut src = source[start..end].to_string();
        src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {
    // A new pixel's screen visibility is one. Its neighbour has history.
    let seen = .25;
    results[0] = vec4f(lk_room_visibility(seen, 1., false),
        lk_room_visibility(1., 1., false), lk_room_visibility(seen, 0., false),
        lk_room_visibility(seen, 1., true));
    results[1] = vec4f(lk_room_visibility(seen, .5, false),
        lk_room_visibility(seen, .75, false), lk_room_visibility(seen, .9999, false),
        lk_room_visibility(1., .75, false));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else {
            return;
        };
        let [seen, new, outside, glass, open, doorway, closed, clear] = rows[0];
        assert_eq!([seen, new, outside, glass, open, clear], [1., 1., 0.25, 0.25, 0.25, 1.]);
        assert!(open < doorway && doorway < closed && (closed - seen).abs() < 1e-5);
    }

    #[test]
    fn indirect_edge_filter_preserves_planes_and_rejects_unrelated_light_on_gpu() {
        let shader = crate::wgsl!("rt_composite.wgsl");
        let start = shader.find("fn rc_edge_support(").unwrap();
        let stop = shader.find("fn rc_edge_irradiance(").unwrap();
        let src = shader[start..stop].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let n = vec3f(0., 0., 1.);
    let a = vec3f(1., 0., 0.);
    let b = vec3f(0., 1., 0.);
    let flat = rc_edge_support(n, n, n, n, n);
    let corner = rc_edge_support(n, n, a, n, n);
    let ridge = select(rc_edge_support(n, n, n, b, b), rc_edge_support(n, b, b, n, n), id.x == 1u);
    let i = 2u * id.x;
    results[i] = vec4f(flat, corner);
    results[i+1u] = vec4f(ridge,
        rc_edge_weight(n, a, vec3f(0.), ridge.y) +
        rc_edge_weight(n, n, vec3f(0., 0., .03), corner.y) +
        rc_edge_weight(n, n, vec3f(.3, 0., 0.), ridge.y),
        rc_edge_weight(n, n, vec3f(0.), corner.y));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 2, 1) else {
            eprintln!("No GPU adapter for indirect edge checks");
            return;
        };
        assert_eq!(rows.len(), 2);
        for row in rows {
            assert_eq!(row, [0., 0., 1., 0., 1., 1., 0., 1.]);
        }
    }

    #[test]
    fn isolated_indirect_recovers_on_parallel_faces_without_crossing_planes_on_gpu() {
        let shader = crate::wgsl!("rt_composite.wgsl");
        let start = shader.find("fn rc_edge_support(").unwrap();
        let stop = shader.find("fn rc_edge_irradiance(").unwrap();
        let src = shader[start..stop].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    // Same normal across the whole footprint. Only the first receiver
    // owns a refused probe in a room. The other three must pass through.
    let k = id.x;
    let isolated = rc_isolated_receiver(k != 1u, select(0., 7., k == 2u), k != 3u);
    let n = vec3f(0., 0., 1.);
    let edge = rc_edge_support(n, n, n, n, n).x;
    let a = rc_indirect_confidence(isolated, false);
    let b = rc_indirect_confidence(isolated, true);
    let original = vec3f(1., 0., 0.);
    let nearby = vec3f(0., 1., 0.);
    let behind = rc_edge_weight(n, n, vec3f(0., 0., .03), 0.);
    let sum = a * original + b * nearby + behind * vec3f(0., 0., 80.);
    let mixed = rc_indirect_resolve(original, sum, a + b + behind, 2., edge, isolated);
    let constant = rc_indirect_resolve(nearby, (a + b) * nearby, a + b, 2., edge, isolated);
    let empty = rc_indirect_resolve(original, vec3f(0.), 0., 0., edge, isolated);
    results[k * 2u] = vec4f(mixed, constant.g);
    results[k * 2u + 1u] = vec4f(empty, behind);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 4, 1) else {
            eprintln!("No GPU adapter for isolated indirect light checks");
            return;
        };
        assert_eq!(rows.len(), 4);
        assert!(rows[0][0] > 0. && rows[0][1] > rows[0][0]);
        assert!((rows[0][0] + rows[0][1] - 1.).abs() < 1e-5);
        assert!(rows[1..].iter().all(|row| row[..3] == [1., 0., 0.]));
        for row in rows {
            assert_eq!(row[2..], [0., 1., 1., 0., 0., 0.]);
        }
    }

    #[test]
    fn indirect_strips_follow_the_face_and_keep_other_planes_out_on_gpu() {
        let shader = crate::wgsl!("rt_composite.wgsl");
        let start = shader.find("fn rc_strip_support(").unwrap();
        let stop = shader.find("fn rc_edge_irradiance(").unwrap();
        let src = shader[start..stop].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let n = vec3f(0., 0., 1.);
    let a = vec3f(1., 0., 0.);
    let vertical = id.x == 0u;
    let s = select(rc_strip_support(n, n, n, a, a), rc_strip_support(n, a, a, n, n), vertical);
    let corner = rc_strip_support(n, n, a, a, n);
    let grad = select(vec2f(1., 4.), vec2f(4., 1.), vertical);
    let offset = rc_strip_offset(0, 12, grad, s.x > s.y);
    let reject = rc_strip_weight(n, a, vec3f(0.)) +
        rc_strip_weight(n, n, vec3f(0., .05, .013)) +
        rc_strip_weight(n, n, vec3f(.25, 0., 0.));
    results[2u * id.x] = vec4f(s, corner);
    results[2u * id.x + 1u] = vec4f(vec2f(offset), reject, rc_strip_weight(n, n, vec3f(.1, 0., 0.)));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 2, 1) else {
            eprintln!("No GPU adapter for narrow indirect light checks");
            return;
        };
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0][..7], [1., 0., 0., 0., -3., 12., 0.]);
        assert_eq!(rows[1][..7], [0., 1., 0., 0., 12., -3., 0.]);
        assert!(rows.iter().all(|row| row[7] > 0. && row[7] < 1.));
    }

    #[test]
    fn a_bevel_follows_the_projected_crease_from_either_side_on_gpu() {
        let shader = crate::wgsl!("rt_composite.wgsl");
        let start = shader.find("fn rc_strip_support(").unwrap();
        let stop = shader.find("fn rc_edge_irradiance(").unwrap();
        let src = shader[start..stop].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let front = vec3f(0., 0., 1.);
    let side = normalize(vec3f(4., 1., 0.));
    let n = select(front, side, id.x == 1u);
    let m = select(side, front, id.x == 1u);
    let at = vec3f(.7, -.5, 2.);
    let a = rc_crease(at, n, m, n, n, n);
    let b = rc_crease(at, n, n, m, n, n);
    let plain = rc_crease(at, n, n, n, n, n);
    let offset = rc_strip_offset(0, 12, a.xy, true);
    let delta = vec3f(.02, 0., .02);
    results[2u * id.x] = vec4f(a.w, b.w, plain.w, length(a.xyz - b.xyz));
    results[2u * id.x + 1u] = vec4f(vec2f(offset), abs(dot(a.xyz, at)),
        rc_strip_weight(n, m, vec3f(0.)) + rc_strip_weight(n, n, delta));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 2, 1) else {
            eprintln!("No GPU adapter for the projected crease test");
            return;
        };
        for row in rows {
            assert_eq!(row[..6], [1., 1., 0., 0., -3., 12.]);
            assert!(row[6] < 1e-5 && row[7] == 0., "{row:?}");
        }
    }

    #[test]
    fn narrow_light_samples_cover_consecutive_rows_without_drift_on_gpu() {
        let shader = crate::wgsl!("rt_composite.wgsl");
        let start = shader.find("fn rc_strip_offset(").unwrap();
        let stop = shader.find("fn rc_strip_weight(").unwrap();
        let src = shader[start..stop].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = i32(id.x) - 2;
    let j = i32(id.y) - 6;
    let p = rc_strip_tap(i, j, vec2f(4., 1.), true);
    let q = rc_strip_tap(i, j, vec2f(1., 4.), false);
    let mirror = rc_strip_tap(-i, -j, vec2f(4., 1.), true);
    let index = 2u * (id.y * 5u + id.x);
    results[index] = vec4f(vec2f(p), vec2f(q));
    results[index+1u] = vec4f(vec2f(p + mirror), 0., 0.);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 5, 13) else {
            eprintln!("No GPU adapter for indirect footprint checks");
            return;
        };
        let mut taps = std::collections::BTreeSet::new();
        let mut along = std::collections::BTreeSet::new();
        for [x, y, r, s, dx, dy, _, _] in rows {
            assert_eq!([r, s, dx, dy], [y, x, 0., 0.]);
            assert!((x + 0.25 * y).abs() <= 2.5);
            taps.insert((x as i32, y as i32));
            along.insert(y as i32);
        }
        assert_eq!(taps.len(), 65);
        assert!((-12..=12).all(|j| along.contains(&j)));
    }

    #[test]
    fn wind_coverage_releases_fast_leaves_and_unrelated_layers_on_gpu() {
        let sky = crate::wgsl!("sky_resolve.wgsl");
        let start = sky.find("fn rs_leaf_support(").unwrap();
        let end = start + sky[start..].find("\n}").unwrap() + 2;
        let src = sky[start..end].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {
    results[0] = vec4f(
        rs_leaf_support(.1, .1, 0., 0.),
        rs_leaf_support(1., 0., 0., 0.),
        rs_leaf_support(0., 1., 0., 0.),
        rs_leaf_support(0., 0., 1., 0.));
    results[1] = vec4f(
        rs_leaf_support(0., 0., 0., 1.),
        rs_leaf_support(.625, 0., 0., 0.),
        rs_leaf_support(0., .625, 0., 0.),
        rs_leaf_support(.2, .2, .75, .5));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else {
            return;
        };
        assert_eq!(rows[0], [1., 0., 0., 0., 0., 0.5, 0.5, 0.25]);
    }

    #[test]
    fn moving_edges_release_stale_chroma_and_separating_layers_on_gpu() {
        let sky = crate::wgsl!("sky_resolve.wgsl");
        let start = sky.find("fn rs_room_sample(").unwrap();
        let end = sky.find("fn rs_room_history(").unwrap();
        let src = sky[start..end].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {
    let low = vec3f(.5, -.02, -.03);
    let high = vec3f(.6, .02, .03);
    // A near-matching old colour can leave a trail even at equal luma.
    let old = vec3f(.55, .07, -.09);
    let pan = rs_room_sample(old, low, high, 3.);
    results[0] = vec4f(pan, rs_room_sample(old, low, high, 0.).y);
    let dims = vec2f(1280., 536.);
    let point = vec4f(.25, .5, 0., 2.);
    let travel = vec4f(.0125, 0., 0., 0.);
    // Two pixels apart at a 2:1 depth ratio. On one plane, under
    // pure rotation, and along the view ray the layers stay aligned.
    results[1] = vec4f(
        rs_parallax_px(point, travel, .5, dims),
        rs_parallax_px(point, travel, 0., dims),
        rs_parallax_px(point, vec4f(0.), .5, dims),
        rs_parallax_px(point, point * .25, .5, dims));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else {
            eprintln!("No GPU adapter for moving edge checks");
            return;
        };
        for (value, expected) in rows[0].iter().zip([0.55, 0.02, -0.03, 0.07, 2., 0., 0., 0.]) {
            assert!((value - expected).abs() < 1e-4, "{:?}", rows[0]);
        }
    }

    #[test]
    fn indoor_history_keeps_subpixel_coverage_and_releases_changed_surfaces_on_gpu() {
        let sky = crate::wgsl!("sky_resolve.wgsl");
        let start = sky.find("fn rs_room_history(").unwrap();
        let end = start + sky[start..].find("\n}").unwrap() + 2;
        let src = sky[start..end].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {
    // A narrow dark gap between two light folds can disappear from
    // one jitter phase. In motion, the same change can uncover a wall.
    results[0] = vec4f(
        rs_room_history(.25, .5, .85, 0., 1., 1.),
        rs_room_history(.25, .5, .85, 4., 1., 1.),
        rs_room_history(.25, .5, .85, 0., 0., 1.),
        rs_room_history(.25, .5, .85, 0., 1., 0.));
    // A light switching off on a uniform surface must release the old
    // value even when the view is still. Partial trust cannot increase.
    results[1] = vec4f(
        rs_room_history(.8, .04, .041, 0., 1., 1.),
        rs_room_history(.04, .8, .81, 0., 1., 1.),
        rs_room_history(.6, .5, .8, 3., 1., .5),
        rs_room_history(0., 0., 0., 0., 1., 1.));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else {
            return;
        };
        assert_eq!(rows[0], [1., 0., 0., 0., 0., 0., 0.5, 1.]);
    }

    #[test]
    fn moving_crease_keeps_coverage_on_one_depth_layer_on_gpu() {
        let sky = crate::wgsl!("sky_resolve.wgsl");
        let start = sky.find("fn rs_crease_strength(").unwrap();
        let end = sky.find("fn rs_crease_colour(").unwrap();
        let src = sky[start..end].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let phase = vec2f(id.xy) / 8. - .5;
    var sum = vec3f(0.);
    var smallest = 1.;
    for (var j = -5; j <= 5; j++) {
        let along = f32(j) - phase.y;
        let row = phase.x + along * .23;
        let x = round(row);
        for (var i = -1; i <= 1; i++) {
            let w = rs_crease_weight(i, row - x, along);
            sum += w * vec3f(1., x + f32(i) - phase.x, along);
            smallest = min(smallest, w);
        }
    }
    let index = 2u * (id.y * 9u + id.x);
    results[index] = vec4f(sum, smallest);
    // A ramp has a depth gradient but no unexplained depth energy.
    let dz = vec2f(.001, -.002);
    let slope = 6. * dot(dz, dz);
    results[index+1u] = vec4f(
        rs_crease_strength(slope, 6. * dz, .2, .03),
        rs_crease_strength(slope + 1e-6, 6. * dz, .2, .03),
        rs_crease_strength(slope + 1e-6, 6. * dz, .2, .4),
        rs_crease_depth(.2, .16) + rs_crease_depth(.2, 0.));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 9, 9) else {
            return;
        };
        assert_eq!(rows.len(), 81);
        for [gain, x, y, smallest, flat, crease, occluded, leaked] in rows {
            assert!(smallest >= 0. && (gain - 5.).abs() < 1e-5);
            assert!(x.abs() < 1e-5 && y.abs() < 1e-5);
            assert_eq!([flat, crease, occluded, leaked], [0., 1., 0., 0.]);
        }
    }

    #[test]
    fn moving_footprint_keeps_energy_and_tracks_jitter_on_gpu() {
        let sky = crate::wgsl!("sky_resolve.wgsl");
        let start = sky.find("fn rs_motion_weight(").unwrap();
        let end = start + sky[start..].find("\n}").unwrap() + 2;
        let src = sky[start..end].to_owned() + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let phase = vec2f(id.xy) / 8. - .5;
    var sums = vec3f(0.);
    var spread = vec2f(0.);
    var smallest = 1.;
    for (var i = 0; i < 9; i++) {
        let ij = vec2f(f32(i%3 - 1), f32(i/3 - 1));
        let w = rs_motion_weight(ij, phase);
        let delta = ij - phase;
        sums += vec3f(1., delta) * w;
        spread += delta * delta * w;
        smallest = min(smallest, w);
    }
    let index = 2u * (id.y * 9u + id.x);
    results[index] = vec4f(sums, smallest);
    results[index+1u] = vec4f(spread, 0., 0.);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 9, 9) else {
            eprintln!("No GPU adapter for moving footprint checks");
            return;
        };
        assert_eq!(rows.len(), 81);
        let variance = rows[0][4];
        // Wider than the stationary spline, still less than half a pixel squared.
        assert!((0.25..0.5).contains(&variance));
        for [gain, x, y, smallest, xx, yy, _, _] in rows {
            assert!(smallest >= 0. && (gain - 1.).abs() < 1e-5);
            assert!(x.abs() < 1e-5 && y.abs() < 1e-5);
            assert!((xx - variance).abs() < 1e-5 && (yy - variance).abs() < 1e-5);
        }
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
