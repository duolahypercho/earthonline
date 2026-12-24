use super::*;
use crate::look::{BLEND_GLASS_RT_MARKER, ShaderFeatures, city_shader_source_blend_rt, with_shader_features};
use glam::Vec3;

#[test]
fn both_are_off_until_named_and_the_last_switch_wins() {
    assert_eq!(asked(&["eo-app"]), [false; 2]);
    assert_eq!(asked(&["--pane-ray-on-line"]), [true, false]);
    assert_eq!(asked(&["--pane-leaves", "--no-pane-ray-on-line"]), [false, true]);
    assert_eq!(asked(&["--pane-leaves", "--no-pane-leaves", "--no-pane-ray-on-line", "--pane-ray-on-line"]), [true, false]);
    assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--pane"));
}

/// `pm_past_recess` in numbers.
fn past_recess(o: Vec3, d: Vec3, ng: Vec3) -> Vec3 {
    let out = d.dot(ng).max(0.0);
    let along = (OUT_M / out.max(0.02)).min(ALONG_M);
    o + d * along + ng * (OUT_M - along * out).max(0.0)
}

/// A street tree 6 m before the glass, seen in a bay from the walk: where the ray would meet it
/// moved by a third of a metre with the old start, and does not with the new one.
#[test]
fn the_ray_goes_on_along_its_own_line_and_leaves_the_recess() {
    let ng = Vec3::X;
    let (pane, eye) = (Vec3::new(0.0, 44.245, 0.0), Vec3::new(5.93, 41.367, 0.6));
    let v = (pane - eye).normalize();
    let d = v - 2.0 * v.dot(ng) * ng;
    let o = pane + ng * 0.044;
    let at_tree = |from: Vec3| from + d * ((6.0 - from.x) / d.x);
    let straight = at_tree(o);
    assert!((at_tree(pane + ng * 0.68) - straight).length() > 0.30, "the fault this repairs");
    assert!((at_tree(past_recess(o, d, ng)) - straight).length() < 1e-4);
    // at every angle it is out of the recess, and never further along the wall than ALONG_M
    for deg in 1..90 {
        let (s, c) = (deg as f32).to_radians().sin_cos();
        let d = Vec3::new(s, 0.0, c);
        let p = past_recess(o, d, ng) - o;
        assert!(p.x >= OUT_M - 1e-4 && p.length() <= ALONG_M + OUT_M, "{deg}: {p}");
        if s >= OUT_M / ALONG_M {
            assert!(p.cross(d).length() < 1e-4, "{deg}: on its line");
        }
    }
}

/// Off, the shader is as it was; each switch, and both, make a valid one with and without the
/// features the trace is written for.
#[test]
fn off_changes_nothing_and_every_form_validates() {
    let base = ShaderFeatures { glass_rt: true, rt_shadows: true, rt_leaf_shadows: true, ..ShaderFeatures::ALL };
    for f in [base, ShaderFeatures { glass_detail: true, ..base }, ShaderFeatures { glass_detail: true, glass_reproject: true, ..base }] {
        with_shader_features(f, || {
            let src = city_shader_source_blend_rt(&crate::rt_scene::city_blend_trace_wgsl(2));
            assert!(!src.contains(BLEND_GLASS_RT_MARKER) && !src.contains("fn pm_"));
            assert_eq!(written(src.clone(), false, false), (src.clone(), String::new()));
            for (line, leaves) in [(true, false), (false, true), (true, true)] {
                if leaves && !f.glass_detail {
                    continue;
                }
                let (body, more) = written(src.clone(), line, leaves);
                let text = body + &more;
                assert_eq!([text.contains("fn pm_past_recess("), text.contains("fn rr_leaf_hit(")], [line, leaves]);
                assert_eq!(text.contains("world + ng * 0.68"), !line);
                crate::cache_visibility_test::validate(&text);
            }
        });
    }
}
