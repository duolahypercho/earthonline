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
        ("rt_scene", crate::wgsl!("rt_scene.wgsl")),
        ("rt_reflect", crate::wgsl!("rt_reflect.wgsl")),
    ] {
        assert!(text.contains("TRUE_SOURCES"), "{name}");
    }
}

/// Open shade and shade under a crown against sunlit grass, clear sky at 13:00 (sun 52 degrees up:
/// 709 W/m2 of beam on the ground, 100 of sky; typical clear-sky values), with `--canopy-shade`'s
/// measured crown (canopy.rs: Konarska et al. 2014, checked there against Takacs et al. 2016).
#[test]
fn true_leaves_shade_sums_match_the_published_ranges() {
    use crate::canopy as c;
    let (beam, sky) = (709.0f64, 100.0f64);
    let sunlit = beam + sky;
    let open_shade = sky / sunlit;
    assert!((0.08..=0.125).contains(&open_shade), "open shade {open_shade:.3}");
    // a dense street tree: 6 m crown from 3 m, the point 2 m off the trunk, in its shade
    let seen = c::view_factor(3.0, 2.0, 6.0);
    let tau = 1.0 - c::opacity_of(true);
    let under = beam * tau + sky * (1.0 - seen * c::opacity_of(true));
    let passed = 0.7152 * beam * seen * c::scattered_down(52.0)[1];
    let shade = (under + passed) / sunlit;
    let [lo, hi] = c::GLOBAL_TRANSMISSIVITY_UNDER_CROWN;
    eprintln!("SHADE open {:.3} under {:.3} (no crown map {:.3}) seen {seen:.2}", open_shade, shade, (beam * tau + sky) / sunlit);
    assert!(shade > lo && shade < hi && shade < open_shade, "under a crown {shade:.3}");
}
