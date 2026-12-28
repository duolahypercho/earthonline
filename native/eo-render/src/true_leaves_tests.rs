//! (`--true-sources`) a leaf never returns more than it is given: the cap the leaf shaders apply,
//! and that each of them applies it. LIGHT's `true_sources` owns the switch.

/// The shaders' cap: a colour's luminance held to a tenth, hue kept.
fn capped(c: [f32; 3]) -> [f32; 3] {
    let lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    c.map(|v| v * (0.1 / lum.max(1e-5)).min(1.0))
}

/// What a leaf sends on of `light`: reflected and passed, each capped.
fn leaf_out(albedo: [f32; 3], passed: [f32; 3], light: [f32; 3]) -> [f32; 3] {
    let (r, t) = (capped(albedo), capped(passed));
    std::array::from_fn(|i| (r[i] + t[i].min(1.0 - r[i])) * light[i])
}

#[test]
fn true_leaves_return_a_fifth_at_most_and_nothing_in_the_dark() {
    let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    for albedo in [[0.02, 0.04, 0.01], [0.3, 0.5, 0.2], [1.0, 1.0, 1.0], [0.0; 3]] {
        let out = leaf_out(albedo, [0.075, 0.17, 0.05], [1.0; 3]);
        assert!(lum(out) <= 0.2 + 1e-5, "{albedo:?}: {out:?}");
        assert!(out.iter().all(|v| *v <= 1.0));
        assert_eq!(leaf_out(albedo, [0.075, 0.17, 0.05], [0.0; 3]), [0.0; 3]);
    }
    assert_eq!(capped([0.04, 0.06, 0.02]), [0.04, 0.06, 0.02], "a real leaf is untouched");
}

#[test]
fn true_leaves_guard_is_in_every_foliage_shader() {
    for (name, text) in [
        ("props_leaf_lit", crate::wgsl!("props_leaf_lit.wgsl")),
        ("tree_impostors", crate::wgsl!("tree_impostors.wgsl")),
        ("props_draw", crate::wgsl!("props_draw.wgsl")),
        ("props_leaf_pbr", crate::wgsl!("props_leaf_pbr.wgsl")),
        ("hlod_trees", crate::wgsl!("hlod_trees.wgsl")),
        ("lawn_blades_draw", crate::wgsl!("lawn_blades_draw.wgsl")),
        ("lawn_blades_sward_draw", crate::wgsl!("lawn_blades_sward_draw.wgsl")),
        ("lawn_blades_clump_draw", crate::wgsl!("lawn_blades_clump_draw.wgsl")),
    ] {
        assert!(text.contains("TRUE_SOURCES"), "{name}");
    }
}
