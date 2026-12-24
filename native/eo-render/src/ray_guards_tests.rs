//! Without a device: the switches, the masks, the text with the late shell test, and what the
//! late test rests on.
use super::*;
use crate::cache_visibility_test::validate;
const CARDS: u8 = crate::rt_scene::RT_MASK_LEAF_CARDS as u8;
const SCENE: u8 = crate::rt_scene::RT_MASK_SCENE as u8;

fn args(line: &[&str]) -> Vec<String> {
    line.iter().map(|a| (*a).to_owned()).collect()
}

#[test]
fn ray_guards_are_off_until_named() {
    for pair in SWITCHES.chunks(2) {
        let [on, off] = [pair[0], pair[1]];
        assert!(accepts(on) && accepts(off));
        assert!(!launched(&args(&["--play", "--car-full", "--glass-detail"]), on, off));
        assert!(launched(&args(&[off, on]), on, off));
        assert!(!launched(&args(&[on, off]), on, off));
    }
}

#[test]
fn leaf_query_cards_only_takes_the_cards_bit_from_solids_alone() {
    for mask in [0xff, 0xdf, 0xbf, 0x9f] {
        assert_eq!(solid_in(mask, false), mask, "off, the mask is what it was");
        let on = solid_in(mask, true);
        assert_eq!(on & CARDS, 0, "the leaf query passes it by");
        for ray in [SCENE, crate::reflected_city::MASK, crate::rt_gi::lumen::motion_guard::MOVING] {
            assert_eq!(on & ray != 0, mask & ray != 0, "every other ray meets what it met");
        }
    }
    assert_eq!(solid_in(CARDS, false), CARDS);
}

/// The late test is exact only while a ray meets every car triangle the shell's forced-opaque
/// query meets: nothing but foliage is left non-opaque in the moving bodies' structures.
#[test]
fn mirror_shell_late_rests_on_opaque_vehicles() {
    let scene = include_str!("rt_scene.rs");
    assert!(scene.contains("flags: if part_flags == RT_DYN_PART_FOLIAGE {\n                        wgpu::AccelerationStructureGeometryFlags::empty()"));
    let shell = crate::wgsl!("rt_mirror.wgsl");
    assert!(shell.contains("RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, past, RM_SHELL_REACH, o, l)"));
    assert!(shell.contains("if (rt_dyn[ib + 5u] != RT_DYN_KIND_VEHICLE) { break; }"));
}

/// Every ray that asked the shell first still reaches it, after a hit within the reach; the mirror
/// rays too. The modules pass the shader check, with and without the hemisphere.
#[test]
fn mirror_shell_late_keeps_the_guard_for_the_rays_that_need_it() {
    use crate::look::{ShaderFeatures, with_shader_features};
    use crate::rt_reflect::{composed, mirror, with_lumen_reflections};
    let play = ShaderFeatures {
        rt_reflect: true, glass_rt: true, rt_gi: true, rt_shadows: true, rt_refine: true, physical_materials: true, surface_lighting: true, source_lighting: true,
        dynamic_lighting: true, radiance_cache: true, wave_optics: true, stable_reflections: true, unified_reflect: true, ..ShaderFeatures::ALL
    };
    for features in [play, ShaderFeatures { photoreal: true, ..play }] {
        for (lumen, hemisphere) in [(false, false), (true, false), (true, true)] {
            with_shader_features(features, || with_lumen_reflections(lumen, || mirror::with_enabled(true, || {
                let early = composed(hemisphere, "");
                assert!(!early.contains("rm_after"), "off, the text the pass had");
                with_shell_late(true, || {
                    let half = composed(hemisphere, "");
                    for line in [
                        "let rm_after = fract(rr.sky_flags.w) > 0.3 && rough < 0.3 && vd < 60.0 && gn.a > 0.5;",
                        "if (!rm_after && fract(rr.sky_flags.w) > 0.0 && rough < 0.3 && vd < 60.0 && gn.a > 0.5)",
                        "if (rm_after && hit.hit && hit.t <= RM_SHELL_REACH) {",
                    ] {
                        assert!(half.contains(line), "{line}");
                    }
                    validate(&half);
                    let pass = composed(hemisphere, &mirror::pass());
                    assert!(pass.contains("if (rm.limits.w == 2u && hit.hit && hit.t <= RM_SHELL_REACH) {"));
                    assert!(pass.contains("if (rm.limits.w == 1u) { past = rm_own_shell(world, n, o, l); }"));
                    validate(&pass);
                });
            })));
        }
    }
}
