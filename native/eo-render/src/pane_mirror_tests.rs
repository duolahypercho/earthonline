use super::*;
use crate::look::{BLEND_GLASS_RT_MARKER, ShaderFeatures, city_shader_source_blend_rt, with_shader_features};
use glam::Vec3;

#[test]
fn all_are_off_until_named_and_the_last_switch_wins() {
    assert_eq!(asked(&["eo-app"]), [false; 4]);
    assert_eq!(asked(&["--pane-ray-on-line"]), [true, false, false, false]);
    assert_eq!(asked(&["--pane-leaves", "--no-pane-ray-on-line"]), [false, true, false, false]);
    assert_eq!(asked(&["--pane-leaves", "--no-pane-leaves", "--no-pane-ray-on-line", "--pane-ray-on-line"]), [true, false, false, false]);
    assert_eq!(asked(&["--no-pane-hit-light", "--pane-hit-light", "--pane-hit-scan"]), [false, false, true, true]);
    assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--pane"));
    assert_eq!([&["eo-app"][..], &["--no-pane-past-stand-ins"], &["--no-pane-past-stand-ins", "--pane-past-stand-ins"]].map(|a| named(a, 8)), [None, Some(false), Some(true)]);
}

/// The line that passes over the stand-ins is in the trace of every pane, see-through and opaque, in the
/// form the game runs (without `--photoreal`), and gone with its switch off or without `--glass-detail`.
#[test]
fn every_pane_passes_over_the_stand_ins() {
    const LINE: &str = "if (rt_fine && ch.kind == RAY_QUERY_INTERSECTION_TRIANGLE && rt_stands_in(ch)) { continue; }";
    let f = ShaderFeatures { glass_rt: true, glass_detail: true, rt_reflect: true, rt_shadows: true, rt_leaf_shadows: true, ..ShaderFeatures::NONE };
    for (f, past, there) in [(f, true, 1), (f, false, 0), (ShaderFeatures { glass_detail: false, ..f }, true, 0)] {
        with_past(past, || {
            with_shader_features(f, || {
                assert_eq!(crate::rt_reflect::shader_source().matches(LINE).count(), there, "an opaque pane");
                assert_eq!(crate::rt_scene::city_blend_trace_wgsl(2).matches(LINE).count(), there, "a see-through pane");
            })
        });
    }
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

/// Off, the shader is as it was; every set of the switches makes a valid one with and without the
/// features the trace is written for.
#[test]
fn off_changes_nothing_and_every_form_validates() {
    let base = ShaderFeatures { glass_rt: true, rt_shadows: true, rt_leaf_shadows: true, ..ShaderFeatures::ALL };
    let detail = ShaderFeatures { glass_detail: true, ..base };
    let day = ShaderFeatures { source_lighting: true, sky_transport: true, ..detail };
    // the city as play draws it (window_suite_tests.rs `play`), with and without a feature whose block holds the leaf's numbers
    let city = ShaderFeatures {
        hybrid_rooms: true,
        window_sunlight: true,
        window_glass: true,
        rt_reflect: true,
        unified_reflect: true,
        rt_refine: true,
        interior_volumes: true,
        interior_pbr: true,
        dynamic_lighting: true,
        radiance_cache: true,
        uv0_maps: true,
        aaa_buildings: crate::look::AAA_ALL,
        palm_leaf_light: false,
        ..day
    };
    for f in [
        base,
        detail,
        ShaderFeatures { glass_reproject: true, ..detail },
        day,
        ShaderFeatures { glass_reproject: true, ..day },
        city,
        ShaderFeatures { palm_leaf_light: true, ..city },
    ] {
        with_shader_features(f, || {
            let scene = crate::rt_scene::city_blend_trace_wgsl(2);
            let src = city_shader_source_blend_rt(&scene);
            assert!(!src.contains(BLEND_GLASS_RT_MARKER) && !src.contains("fn pm_") && src.contains(&scene));
            let (hook, _) = hook(crate::look::sf_select(crate::look::BLEND_GLASS_RT_HOOK), "");
            assert_eq!(written(hook.clone(), &scene, Parts::default()), (hook.clone(), scene.clone()));
            for set in 1..16u32 {
                let parts = Parts { on_line: set & 1 != 0, leaves: set & 2 != 0, light: set & 4 != 0, scan: set & 8 != 0 };
                if (parts.leaves && !f.glass_detail) || (parts.light && !f.source_lighting) {
                    continue;
                }
                let (body, more) = written(hook.clone(), &scene, parts);
                let text = src.replacen(&hook, &body, 1).replacen(&scene, &more, 1);
                let has = ["fn pm_past_recess(", "fn rr_leaf_hit(", "fn pm_light(", "fn pm_albedo("].map(|n| text.contains(n));
                assert_eq!(has, [parts.on_line, parts.leaves, parts.light, parts.scan]);
                assert_eq!(text.contains("fn pm_leaf_light("), parts.leaves && parts.light);
                assert_eq!(text.contains("world + ng * 0.68"), !parts.on_line);
                crate::cache_visibility_test::validate(&text);
            }
        });
    }
}

/// The front door's glass at the home on Rhode Island Street: its ray met the porch's wall 2 m off,
/// which took the whole open sky, and the pane stood white in a dark hall.
#[test]
fn a_wall_in_a_porch_takes_no_open_sky() {
    let light = crate::look::sf_select(HIT_LIGHT);
    assert!(light.contains("pm_irradiance(p, h.n) * pm_outdoors(p) * pm_near_sky(p, h.n, h.t);"));
    let at = light.find("const PM_NEAR_M").unwrap();
    let near = &light[at..at + light[at..].find("\n}\n").unwrap() + 3];
    // a porch 2 m wide and 2.5 m high round the wall at x = 0, open at z = 4; and a facade on a street
    let scene = "
fn rt_sun_visible(o: vec3f, l: vec3f, reach: f32) -> f32 {
    if (o.y > 100.0) { return 1.0; }
    let to = (select(vec3f(0.0, 0.0, -4.0), vec3f(2.0, 2.5, 4.0), l > vec3f(0.0)) - o) / l;
    let wall = min(min(to.x, to.y), select(100.0, to.z, l.z < 0.0));
    return select(0.0, 1.0, min(wall, reach) > to.z && l.z > 0.0);
}
";
    let s = crate::wgsl_cpu::Shader::new(wgpu::naga::front::wgsl::parse_str(&format!("{scene}{near}")).unwrap());
    use crate::wgsl_cpu::V;
    let share = |p: [f32; 3], n: [f32; 3], t: f32| match s.call("pm_near_sky", vec![V::vec(&p), V::vec(&n), V::F(t)]) {
        Some(V::F(x)) => x,
        _ => panic!("pm_near_sky"),
    };
    let wall = [1.0, 0.0, 0.0];
    assert!(share([0.0, 1.5, 0.0], wall, 2.0) < 0.01, "deep in the porch");
    let by_the_opening = share([0.0, 1.5, 3.8], wall, 2.0);
    assert!((0.3..0.7).contains(&by_the_opening), "at its opening: {by_the_opening}");
    assert_eq!(share([0.0, 101.5, 0.0], wall, 2.0), 1.0, "a pier on the open street");
    assert_eq!(share([0.0, 1.5, 0.0], wall, 12.0), 1.0, "across the street the ambient volume answers");
    // a soffit and a floor have a side too
    for n in [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]] {
        assert!((share([1.0, 101.0, 0.0], n, 1.0) - 1.0).abs() < 1e-5);
    }
}

/// The buffers and textures the fragment stage of `src` reads, and that `src` is a valid shader.
fn read_by_the_glass(name: &str, src: &str) -> std::collections::BTreeSet<(u32, u32)> {
    use wgpu::naga;
    crate::cache_visibility_test::validate(src);
    let m = naga::front::wgsl::parse_str(src).unwrap();
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap();
    let fs = m.entry_points.iter().position(|e| e.stage == naga::ShaderStage::Fragment && e.name == "fs").unwrap_or_else(|| panic!("{name}: fs"));
    let used = info.get_entry_point(fs);
    m.global_variables.iter().filter(|(h, _)| !used[*h].is_empty()).filter_map(|(_, v)| v.binding.as_ref().map(|b| (b.group, b.binding))).collect()
}

/// The pass as the game builds it (live_game.rs `CityRecipe::blend_rt_source`, with the virtual
/// textures and the rain on the glass), in every set of the switches and in each shader made from it
/// for a kind of pane. The switches take nothing into the fragment stage that the pass's groups do not
/// bind: the scans are those the walls behind the glass read already.
#[test]
fn every_form_validates_in_the_game_s_own_pass() {
    use crate::pbr_pipeline as p;
    let play = ShaderFeatures {
        hybrid_rooms: true,
        window_sunlight: true,
        window_glass: true,
        glass_rt: true,
        glass_detail: true,
        glass_reproject: true,
        rt_reflect: true,
        unified_reflect: true,
        rt_refine: true,
        rt_shadows: true,
        rt_leaf_shadows: true,
        source_lighting: true,
        sky_transport: true,
        dynamic_lighting: true,
        radiance_cache: true,
        interior_volumes: true,
        interior_pbr: true,
        virtual_shadow_maps: true,
        uv0_maps: true,
        aaa_buildings: crate::look::AAA_ALL,
        ..ShaderFeatures::ALL
    };
    let pass = |on: [bool; 4]| with(on, || crate::pane_weather::with(true, || crate::live_game::CityRecipe::blend_rt_source(play, true)));
    let mask = p::PLAY_DEFAULT_MASK | p::BIT_MATERIAL_PARALLAX | p::BIT_VIRTUAL_TEXTURES;
    for (city, resolved) in [(0, false), (p::BIT_VT_CITY, true)] {
        p::with_mask(mask | city, || crate::virtual_texture::resolved::with(resolved, || crate::virtual_texture::with_shared_city_test(|| {
            let off = pass([false; 4]);
            assert!(off.contains("vt_materials.entries") && !off.contains("cc0_mats") && !off.contains("fn pm_"));
            let bound = read_by_the_glass("off", &off);
            assert!(bound.contains(&(0, 17)) && bound.contains(&(0, 21)), "the scans and their table: {bound:?}");
            for set in 1..16u32 {
                let on = [0, 1, 2, 3].map(|k| set >> k & 1 != 0);
                let src = pass(on);
                assert_eq!(["fn pm_past_recess(", "fn rr_leaf_hit(", "fn pm_light(", "fn pm_albedo("].map(|n| src.contains(n)), on);
                let new: Vec<_> = read_by_the_glass(&format!("{on:?}"), &src).difference(&bound).copied().collect();
                assert!(new.is_empty(), "{on:?} reads what the pass did not: {new:?}");
            }
            let plain = crate::glass_runs::source(&pass([true; 4]));
            let sealed = crate::sealed_rooms::source(&plain).expect("--sealed-rooms finds its lines");
            for (name, src) in [("sealed, tubes", crate::lamp_kinds::source(&sealed)), ("tubes", crate::lamp_kinds::source(&plain)), ("plain", Some(plain)), ("sealed", Some(sealed))] {
                read_by_the_glass(name, &src.unwrap_or_else(|| panic!("{name}: --lamp-kinds finds its loop")));
            }
        })));
    }
}

/// The leaf's share of the sky is the mean of props_draw.wgsl's own profile over the crown, its light
/// through is draw.wgsl's, and a leaf gives back less than it gets in every band.
#[test]
fn a_mirrored_leaf_is_a_measured_leaf() {
    let n = |text: &str, name: &str| -> Vec<f32> {
        let at = text.find(&format!("const {name}")).unwrap_or_else(|| panic!("{name}"));
        let line = text[at..].lines().next().unwrap();
        let value = line.split_once('=').unwrap().1.split(';').next().unwrap();
        let value = value.rsplit('(').next().unwrap().trim_end_matches(')');
        value.split(',').map(|v| v.trim().parse().unwrap()).collect()
    };
    let k = n(crate::wgsl!("props_draw.wgsl"), "PR_CROWN_KL")[0];
    let steps = 10_000;
    let mean = (0..steps).map(|i| (-k * (i as f32 + 0.5) / steps as f32).exp()).sum::<f32>() / steps as f32;
    assert!((mean - n(LEAF_LIGHT, "PM_CROWN_SKY")[0]).abs() < 1e-3, "{mean}");
    let r = n(leaf_search(), "RR_LEAF_ALBEDO");
    let t = n(crate::wgsl!("draw.wgsl"), "PL_LEAF_T_OVER_R");
    for (r, t) in r.iter().zip(&t) {
        assert!(r * (1.0 + t) < 0.25, "R {r} T {}", r * t);
    }
}

/// The opaque panes' pass takes the same leaf, with the light cache, and is as it was without it.
#[test]
fn the_opaque_panes_leaf_validates() {
    let f = ShaderFeatures {
        glass_rt: true,
        glass_detail: true,
        rt_reflect: true,
        rt_shadows: true,
        rt_leaf_shadows: true,
        source_lighting: true,
        dynamic_lighting: true,
        radiance_cache: true,
        ..ShaderFeatures::ALL
    };
    with_shader_features(f, || {
        let plain = crate::rt_reflect::shader_source();
        assert!(!plain.contains("fn pm_"));
        let pass = opaque_leaf(String::from(crate::wgsl!("rt_reflect.wgsl")));
        let text = crate::rt_scene::module_source(&format!("{}\n{pass}{}", crate::radiance_cache::sample_wgsl_at(3), crate::lamp_glow::mirrors_wgsl()));
        assert!(text.contains("if (on_leaf) { rad = pm_leaf_light(hit, o, l); }") && text.contains("fn pm_leaf_sky("));
        crate::cache_visibility_test::validate(&text);
    });
}

/// (`--pane-leaf-depth`) It comes with the leaves and their light, both glass passes build with it, and
/// without it they are as they were.
#[test]
fn a_mirrored_leaf_stands_in_its_crown() {
    assert!(!depth_asked::<&str>(&[]) && !depth_asked(&["--pane-leaves"]) && depth_asked(&["--pane-leaves", "--pane-hit-light"]));
    assert!(!depth_asked(&["--pane-leaves", "--pane-hit-light", "--no-pane-leaf-depth"]));
    let f = ShaderFeatures {
        glass_rt: true,
        glass_detail: true,
        rt_reflect: true,
        rt_shadows: true,
        rt_leaf_shadows: true,
        source_lighting: true,
        dynamic_lighting: true,
        radiance_cache: true,
        ..ShaderFeatures::ALL
    };
    let build = |deep: bool| {
        DEPTH.with(|d| d.set(Some(deep)));
        let out = with_shader_features(f, || {
            let pass = opaque_leaf(String::from(crate::wgsl!("rt_reflect.wgsl")));
            let opaque = crate::rt_scene::module_source(&format!("{}\n{pass}{}", crate::radiance_cache::sample_wgsl_at(3), crate::lamp_glow::mirrors_wgsl()));
            let clear = with([true; 4], || crate::look::city_shader_source_blend_rt(&crate::rt_scene::city_blend_trace_wgsl(2)));
            [opaque, clear]
        });
        DEPTH.with(|d| d.set(None));
        out
    };
    for (deep, plain) in build(true).iter().zip(&build(false)) {
        crate::cache_visibility_test::validate(deep);
        crate::cache_visibility_test::validate(plain);
        assert!(!plain.contains("pm_crown."));
        assert_eq!([deep.matches("    pm_crown = vec2f(").count(), deep.matches("h.albedo * pm_crown.y").count()], [1, 1]);
        assert!(deep.contains("exp(pm_crown.x - 1.0)") && !deep.contains("* PM_CROWN_SKY"), "no leaf keeps the even share");
    }
}
