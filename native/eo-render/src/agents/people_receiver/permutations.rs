//! Compile the actual split people's forward and receiver source.
//! The GPU test exercises the two real per-emitter ownership predicates.
use crate::agents;
use crate::look::{ShaderFeatures, with_shader_features};

fn profile(full: bool, restir_di: bool) -> ShaderFeatures {
    ShaderFeatures {
        rt_gi: true,
        rt_reflect: true,
        physical_materials: true,
        restir_di,
        // The full profile covers the relevant High play combinations with
        // skin, layered light, mapped sun/local lights and interiors.
        rt_shadows: full,
        surface_lighting: full,
        radiance_cache: full,
        light_field: full,
        source_lighting: full,
        rt_interior_emitters: full,
        supermarket: full,
        interior_volumes: full,
        interior_pbr: full,
        landmark_access: full,
        garage_lights: full,
        structures: full,
        tunnels: full,
        car_finish: full,
        car_materials: full,
        car_reflections: full,
        car_signals: full,
        npc_hero: full,
        phys_sky: full,
        screen_gi: full,
        screen_reflect: full,
        stable_reflections: full,
        virtual_shadow_maps: full,
        vsm_compact_receivers: full,
        soft_shadows: full,
        occluder_light: full,
        gi_visibility: full,
        weather_fx: full,
        continuous_surfaces: full,
        night_photometry: full,
        lamp_units: full,
        lamp_bounce: full,
        lamp_streaks: full,
        ..ShaderFeatures::NONE
    }
}

// AgentsGpu::new's own people's module, its three optional shading constants given here instead
// of by the process-wide switches (tests run in parallel).
fn forward(f: ShaderFeatures, full: bool) -> String {
    let shading = format!("const SF_PEOPLE_SHADING: bool = {full};\nconst SF_PEOPLE_BOUNCE: bool = {full};\nconst SF_PEOPLE_LAMPS: bool = {full};");
    with_shader_features(f, || agents::people_source(f, shading, f.interior_volumes, true, full))
}

/// No switch of the cars' changes the people's module or its receiver.
#[test]
fn people_receiver_text_does_not_hang_on_the_cars_switches() {
    // Hold the NPC switch steady while isolating the car switches.
    agents::with_npc_realism_test_lock(|| {
        let f = profile(true, true);
        let both = || {
            let forward = forward(f, true);
            let receiver = with_shader_features(f, || super::source(&forward)).unwrap();
            (forward, receiver)
        };
        let before = agents::car_split::with_car_switches(0, false, both);
        for i in 0..7 {
            assert!(agents::car_split::with_car_switches(1 << i, false, both) == before, "switch {i}");
        }
        assert!(agents::car_split::with_car_switches(127, true, both) == before, "all of them");
    });
}

#[test]
fn people_receiver_resident_wardrobe_permutations_validate() {
    for full in [false, true] {
        for restir_di in [false, true] {
            let f = profile(full, restir_di);
            for wardrobe in [false, true] {
                let features = crate::people_hero::HeroPeopleFeatures { people_wardrobe: wardrobe, ..Default::default() };
                let original = crate::people_hero::with_hero_features(features, || forward(f, full));
                assert!(original.contains("const AG_PIPE: u32 = 2u;"));
                assert_eq!(original.contains("s.albedo = resident_fabric("), wardrobe);
                assert!(!original.contains("fn fs_rtg("));
                assert!(!original.contains("var<private> ag_trace_diffuse: bool"));
                crate::cache_visibility_test::validate(&original);
                let receiver = with_shader_features(f, || super::source(&original))
                    .unwrap_or_else(|e| panic!("people receiver full={full}, DI={restir_di}, wardrobe={wardrobe}: {e:#}"));
                assert!(receiver.contains("fn skin_diffusion("));
                assert!(receiver.contains("fn fs_rtg(") && receiver.contains("fn ag_receiver_keep("));
                assert_eq!(receiver.contains("var<private> ag_trace_diffuse: bool"), restir_di);
                crate::cache_visibility_test::validate(&receiver);
                agents::depth_first::check(&receiver);
            }
        }
    }
}

/// `--seated-light` puts the seat's light in the people's module and its receiver, by no car
/// switch; off, none of it is there.
#[test]
fn people_module_has_the_seat_light_with_its_switch_only() {
    let marks = ["fn ag_dg_person(", "fn ag_dg_bounce(", "in_cabin"];
    for full in [false, true] {
        for restir_di in [false, true] {
            let f = profile(full, restir_di);
            for wardrobe in [false, true] {
                let features = crate::people_hero::HeroPeopleFeatures { people_wardrobe: wardrobe, ..Default::default() };
                let draw = || crate::people_hero::with_hero_features(features, || forward(f, full));
                let off = agents::with_seated_light(false, draw);
                assert!(!off.contains("ag_dg_") && !off.contains("in_cabin") && !off.contains("AG_CG_SEAT"));
                let (on, receiver) = agents::with_seated_light(true, || {
                    let on = draw();
                    let receiver = with_shader_features(f, || super::source(&on))
                        .unwrap_or_else(|e| panic!("receiver full={full}, DI={restir_di}, wardrobe={wardrobe}: {e:#}"));
                    (on, receiver)
                });
                assert!(marks.iter().all(|m| on.contains(m)) && receiver.contains("ag_receiver_scale(vec3<f32>(seat.x)"));
                crate::cache_visibility_test::validate(&on);
                crate::cache_visibility_test::validate(&receiver);
                agents::depth_first::check(&receiver);
            }
        }
    }
}

/// A seated person's cloth near the eye: the normal breaks up from place to place (weave and
/// creases), and the weave is gone where a pixel is too big for it.
#[test]
fn seated_cloth_has_weave_and_creases_near_and_no_shimmer_far() {
    use crate::wgsl_cpu::{Shader, V};
    let src = agents::with_seated_light(true, || forward(profile(false, false), false));
    let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
    let put = |of: V, k: usize, v: V| {
        let V::L(mut l) = of else { unreachable!() };
        l[k] = v;
        V::L(l)
    };
    let fields = [("albedo", V::vec(&[0.3, 0.2, 0.1])), ("n", V::vec(&[0.0, 0.6, 0.8])), ("ao", V::F(1.0))];
    let surface = fields.into_iter().fold(s.zeros("Surface"), |f, (k, v)| put(f, s.member("Surface", k), v));
    let g = put(s.zeros("AgSurf"), s.member("AgSurf", "s"), surface);
    let at = |u: f32, px: f32| {
        let V::L(out) = s.call("ag_dg_cloth", vec![g.clone(), V::vec(&[u, 0.3, 0.1]), V::F(px)]).unwrap() else { unreachable!() };
        let V::L(of) = out[s.member("AgSurf", "s")].clone() else { unreachable!() };
        (of[s.member("Surface", "n")].clone().floats(), of[s.member("Surface", "albedo")].clone().floats())
    };
    let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>();
    let (a, b) = (at(0.3, 0.0003), at(0.3005, 0.0003));
    assert!(differ(&a.0, &b.0) > 0.02, "no weave: {:?} {:?}", a.0, b.0);
    let (c, d) = (at(0.3, 0.01), at(0.3005, 0.01));
    assert!(differ(&c.0, &d.0) < differ(&a.0, &b.0) / 3.0 && differ(&c.1, &d.1) < 1e-4, "shimmers far: {:?} {:?}", c, d);
    // skin near is not one colour; far its pores are gone
    let skin = |u: f32, px: f32| {
        let V::L(out) = s.call("ag_dg_skin", vec![g.clone(), V::vec(&[u, 0.3, 0.1]), V::F(px)]).unwrap() else { unreachable!() };
        let V::L(of) = out[s.member("AgSurf", "s")].clone() else { unreachable!() };
        of[s.member("Surface", "albedo")].clone().floats()
    };
    let (near, far) = (differ(&skin(0.3, 0.0003), &skin(0.301, 0.0003)), differ(&skin(0.3, 0.01), &skin(0.301, 0.01)));
    assert!(near > 0.002 && far < near / 2.0, "skin: {near} near, {far} far");
}

/// Validate both seated shaders on every platform. Apple builds also translate
/// them to Metal. Set `EO_MSL_DIR` to keep the sources for `xcrun metal -c`.
#[test]
fn people_seat_light_metal_source() {
    let f = profile(true, true);
    agents::with_seated_light(true, || {
        let forward = forward(f, true);
        let receiver = with_shader_features(f, || super::source(&forward)).unwrap();
        for (name, src) in [("people", &forward), ("people-receiver", &receiver)] {
            let m = wgpu::naga::front::wgsl::parse_str(src).unwrap();
            let _info = wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&m).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            #[cfg(target_vendor = "apple")]
            {
                use wgpu::naga::back::msl;
                let opts = msl::Options { lang_version: (2, 4), ..Default::default() };
                let text = msl::write_string(&m, &_info, &opts, &Default::default()).unwrap().0;
                if let Some(dir) = std::env::var_os("EO_MSL_DIR") {
                    std::fs::write(std::path::PathBuf::from(dir).join(format!("{name}.metal")), text).unwrap();
                }
            }
        }
    });
}

/// The light on a hand at the wheel by day, in the sun's shadow of the roof, for light, medium and
/// dark skin: it has a side (toward the windscreen over three times the underside, the window's side
/// over the far one), neither black nor glaring, and the sky and street's colour whatever the city's
/// shade round it gave (the shell of a red car).
#[test]
fn a_hand_at_the_wheel_is_lit_through_the_windows() {
    use crate::wgsl_cpu::{Shader, V};
    let src = agents::with_seated_light(true, || forward(profile(false, false), false));
    let mut s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
    s.stub("lk_sh", V::vec(&[0.0; 3]));
    s.stub("lk_phys", V::F(0.0));
    s.stub("lk_shadow_tent", V::F(0.0));
    let put = |of: V, k: usize, v: V| {
        let V::L(mut l) = of else { unreachable!() };
        l[k] = v;
        V::L(l)
    };
    // (measured in play, sunny 10:30: the sky lobe up 0.85, 1.02, 1.40; the street's taken warm)
    let mut look = s.zeros("Look");
    for (name, v) in [("hemi_sky", [0.85, 1.02, 1.40, 1.0]), ("hemi_ground", [0.34, 0.30, 0.26, 1.0]), ("sun", [0.3, 0.6, 0.7, 0.0])] {
        look = put(look, s.member("Look", name), V::vec(&v));
    }
    s.store(&s.global("look"), look);
    // (a hand's patch facing `n` in car space, the car's nose to +z, its driver's window to +x)
    let hand = |albedo: [f32; 3], n: [f32; 3], city: [f32; 3]| {
        let len = n.iter().map(|c| c * c).sum::<f32>().sqrt();
        let n = V::vec(&n.map(|c| c / len));
        let fields = [("albedo", V::vec(&albedo)), ("n", n.clone()), ("ao", V::F(1.0))];
        let surface = fields.into_iter().fold(s.zeros("Surface"), |f, (k, v)| put(f, s.member("Surface", k), v));
        let mut g = s.zeros("AgSurf");
        for (name, v) in [("s", surface), ("n", n.clone()), ("ng", n)] {
            g = put(g, s.member("AgSurf", name), v);
        }
        let share = s.call("ag_dg_seat", vec![]).unwrap();
        s.call("ag_dg_person", vec![g, V::vec(&city), V::vec(&[0.0, 1.8, 0.0]), share, V::vec(&[0.0, 0.0, 0.0, 1.0])]).unwrap().floats()
    };
    let luma = |c: &[f32]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    for (skin, albedo) in [("light", [0.55, 0.38, 0.29]), ("medium", [0.33, 0.21, 0.14]), ("dark", [0.16, 0.095, 0.062])] {
        let lit = |n: [f32; 3]| {
            let got = hand(albedo, n, [0.01, 0.01, 0.01]);
            assert_eq!(got, hand(albedo, n, [0.2, 0.01, 0.01]), "{skin} {n:?}: the paint's colour");
            eprintln!("hand {skin} {n:?}: {} {got:?}", luma(&got));
            luma(&got)
        };
        let (front, window, far, under) = (lit([0.0, 0.6, 0.8]), lit([1.0, 0.3, 0.0]), lit([-1.0, 0.3, 0.0]), lit([0.0, -1.0, -0.2]));
        assert!((0.008..0.1).contains(&front), "{skin}: {front}");
        assert!(front > 3.0 * under && window > 1.4 * far, "{skin}: no lit and shaded side: {front} {window} {far} {under}");
        assert!(under > 0.0015, "{skin}: a black underside: {under}");
    }
}

#[test]
fn people_receiver_asks_for_pages_through_its_attachment() {
    use crate::{pbr_pipeline as p, virtual_texture as vt};
    p::with_mask(p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY | p::BIT_TAG_MATERIALS, || {
        vt::with_shared_city_test(|| vt::visible::with(true, || {
            for (full, restir_di) in [(false, false), (true, true)] {
                let f = profile(full, restir_di);
                let original = forward(f, full);
                with_shader_features(f, || {
                    let receiver = super::source(&original).unwrap();
                    vt::visible::check(&receiver, &["fs_rtg"], receiver.contains("vt_commit();"));
                });
            }
        }));
    });
}

#[test]
fn people_receiver_sampled_materials_respect_light_sample_rollback() {
    let on = "--light-samples";
    let off = "--no-light-samples";
    assert!(!super::samples_enabled(&[]));
    assert!(super::samples_enabled(&[off.into(), on.into()]));
    assert!(!super::samples_enabled(&[on.into(), off.into()]));
}

#[test]
fn people_receiver_sampled_materials_validate_with_and_without_resident_wardrobe() {
    agents::with_npc_realism_test_lock(|| {
        for realism in [false, true] {
            agents::with_npc_realism(realism, || {
                for wardrobe in [false, true] {
                    let features = crate::people_hero::HeroPeopleFeatures { people_wardrobe: wardrobe, ..Default::default() };
                    for restir_di in [false, true] {
                        let f = profile(true, restir_di);
                        let original = crate::people_hero::with_hero_features(features, || forward(f, true));
                        let mut receiver = with_shader_features(f, || super::source(&original)).unwrap();
                        super::material_samples(&mut receiver).unwrap();
                        crate::cache_visibility_test::validate(&receiver);
                    }
                }
            });
        }
    });
}

fn ownership_probe(f: ShaderFeatures) -> String {
    let original = forward(f, true);
    let source = with_shader_features(f, || super::source(&original)).unwrap();
    let (_, after_diffuse) = source.split_once("var diffuse = pigment;").unwrap();
    let (suppress, _) = after_diffuse.split_once("if (transport_enabled(1u))").unwrap();
    let trace = with_shader_features(f, || crate::look::sf_select(crate::wgsl!("../../restir_di.wgsl")));
    let common = with_shader_features(f, || crate::look::sf_select(crate::wgsl!("../../look_common.wgsl")));
    // Probe the lean actor's actual support separately. Its common module
    // strips short tube emission even if the full view traces those tubes.
    let (_, support) = source.split_once("fn lk_di_support(").unwrap();
    let (support, _) = support.split_once("\n}").unwrap();
    let (_, full) = common.split_once("fn lk_di_support(").unwrap();
    let (full, _) = full.split_once("\n}").unwrap();
    let car_gate = agents::receiver_lamp_gate(f);
    let (_, eligibility) = trace.split_once("fn rdi_light_eligible(").unwrap();
    let (eligibility, _) = eligibility.split_once("\n}").unwrap();
    let eligibility = eligibility.replace("lk_di_support(", "full_di_support(");
    format!(r#"
struct RtLocalLight {{ kind: u32, range: f32, cos_outer: f32, intensity: f32, pad: f32 }}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
fn lk_di_support({support}
}}
fn full_di_support({full}
}}
fn rdi_light_eligible({eligibility}
}}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    // Only nonzero-intensity emitters reach the original forward lamp loop.
    let lamps = array(
        RtLocalLight(0u, 4., 0., 1., 0.), // street
        RtLocalLight(1u, 4., 0., 1., 0.), // headlamp
        RtLocalLight(3u, 4., 0., 1., 0.), // lifted spot
        RtLocalLight(5u, 4., 0., 1., 0.), // synthetic
        RtLocalLight(6u, 4., 0., 1., 0.),
        RtLocalLight(10u, 4., 0., 1., 0.),
        RtLocalLight(0u, 0.1, 0., 1., 0.), // minimum-range boundary
        RtLocalLight(4u, 0.05, 0.2, 1., 0.), // short non-tube
        RtLocalLight(4u, 0.05, -0.2, 1., 0.), // short diffuser
        RtLocalLight(11u, 0.1, -0.2, 1., 0.), // exact threshold diffuser
        RtLocalLight(4u, 4., -0.2, 1., 0.),
        RtLocalLight(11u, 0., -0.2, 1., 0.),
        RtLocalLight(2u, 0.11, 0., 1., 0.),
        RtLocalLight(0u, 4., 0., 1., .375), // handoff, sleeping atlas
        RtLocalLight(0u, 4., 0., 1., -.625), // handoff, no assignment
        RtLocalLight(0u, 4., 0., 1., 1.375), // handoff, allocated shadow
        RtLocalLight(3u, 4., 0., 1., .375),
        RtLocalLight(3u, 4., 0., 1., -.625),
        RtLocalLight(3u, 4., 0., 1., 3.375),
        RtLocalLight(0u, 4., 0., 1., .25), // near, sleeping atlas
        RtLocalLight(0u, 4., 0., 1., -.75), // near, no assignment
        RtLocalLight(0u, 4., 0., 1., 1.25), // near, allocated shadow
        RtLocalLight(3u, 4., 0., 1., .25),
        RtLocalLight(3u, 4., 0., 1., -.75),
        RtLocalLight(3u, 4., 0., 1., 3.25),
        RtLocalLight(0u, 4., 0., 1., -1.), // ordinary shadow sentinel
        RtLocalLight(3u, 4., 0., 1., 3.), // ordinary shadow slot
        RtLocalLight(4u, 4., 0., 1., .25), // different emitter family
        RtLocalLight(3u, 4., 0., 1., -999.75), // separate floor cutoff
        RtLocalLight(4u, 4., 0., 1., .375),
        RtLocalLight(3u, 4., 0., 1., -999.625),
    );
    let li = lamps[i];
    let ag_trace_diffuse = true;
    let pigment = vec3f(1.);
    var diffuse = pigment;
    {suppress}
    let traced = rdi_light_eligible(li);
    let raster = diffuse.r > 0.;
    diffuse = pigment;
    {car_gate}
    results[2u*i] = vec4f(select(0., 1., raster), select(0., 1., traced), diffuse.r, 1.);
    results[2u*i+1u] = vec4f(0.);
}}
"#)
}

#[test]
fn people_receiver_probe_variants_validate() {
    for tube in [false, true] {
        let f = ShaderFeatures { rt_interior_emitters: tube, ..profile(true, true) };
        crate::cache_visibility_test::validate(&ownership_probe(f));
    }
    crate::cache_visibility_test::validate(&interior_probe());
}

#[test]
#[ignore = "native GPU readback of clustered and traced light ownership"]
fn people_receiver_direct_emitter_ownership_matches_trace() {
    for tube in [false, true] {
        let f = ShaderFeatures { rt_interior_emitters: tube, ..profile(true, true) };
        let rows = crate::metal_energy_tests::read_grid(ownership_probe(f), 31, 1)
            .expect("native GPU adapter is required for the emitter ownership readback");
        let expected_trace = [true, true, true, false, false, false, false, false,
            tube, tube, true, false, true, false, false, false, false, false, false,
            true, true, true, true, true, true, true, true, true, true, true, true];
        assert_eq!(rows.len(), expected_trace.len());
        for (i, row) in rows.iter().enumerate() {
            let expected = if expected_trace[i] { [0., 1.] } else { [1., 0.] };
            assert_eq!(row[..2], expected, "tube={tube}, emitter {i}: raster, trace");
            assert_eq!(row[2], expected[0], "vehicle diffuse for tube={tube}, emitter {i}");
        }
    }
}

// Sample the actual composite's classification, zero-response and material
// logic under a normal-incidence white emitter. This avoids asking an image
// comparison to distinguish a film coating from architectural floor polish.
fn interior_probe() -> String {
    let f = ShaderFeatures {
        house_cycles_pbr: true, station_patina: true, ..profile(true, true)
    };
    let shader = with_shader_features(f, || {
        crate::look::sf_select(crate::wgsl!("../../rt_composite.wgsl"))
    });
    let body = shader.split_once("fn rc_fs(").unwrap().1;
    let part = |start: &str, end: &str| {
        let i = body.find(start).unwrap();
        let j = i + body[i..].find(end).unwrap();
        body[i..j].to_owned()
    };
    let class = part("if (gn.a <", "let dims =")
        .replace("discard;", "return vec4f(0.);");
    let skip = part("var rc_skip_refl", "var s = rc_value")
        .replace("textureLoad(rc_gb_c, p, 0)", "gc")
        .replace("textureLoad(rc_gb_d, p, 0)", "gd")
        .replace("look.cam_pos.y", "0.");
    let fresnel = part("let n_c = normalize(gn.", "let traced = gd_eff");
    format!(r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
const SF_HYBRID_REFLECT = false;
const SF_STATION_PATINA = true;
fn sample_response(i: u32) -> vec4f {{
    let code = array(0.,1.,1.,1.,1.,2.,2.,2.,3.)[i];
    let up = i == 1u || i == 5u;
    let n_up = select(vec3f(0., 0., 1.), vec3f(0., 1., 0.), up);
    let gn = vec4f(n_up * 0.5 + 0.5, code / 3.);
    {class}
    let in_box = 1.;
    let in_iv = 1.;
    let is_glass = gn.a >= 0.85;
    let rel = -n_up;
    let gc = vec4f(0., 0., 0., select(0.07, 0.29, i == 4u || i == 7u));
    let gd = vec4f(vec3f(select(0.01, 0., i == 3u)), 1.);
    {skip}
    {fresnel}
    return vec4f(gd_eff.r, select(0., 1., rc_skip_refl), floor_coat, 1.);
}}
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    results[2u*id.x] = sample_response(id.x);
    results[2u*id.x+1u] = vec4f(0.);
}}
"#)
}

#[test]
#[ignore = "native GPU readback of indoor material responses"]
fn people_receiver_indoor_response_stays_with_material() {
    let rows = crate::metal_energy_tests::read_grid(interior_probe(), 9, 1)
        .expect("an adapter is required for the indoor receiver readback");
    assert_eq!(rows.len(), 9);
    assert_eq!(rows[0][..4], [0.; 4]); // no normal
    for i in [1, 2, 4] {
        let r = rows[i];
        assert!((r[0] - 0.01).abs() < 1e-5, "person {i} changed response {r:?}");
        assert_eq!(r[1..4], [0., 0., 1.]);
    }
    assert_eq!(rows[3][..4], [0., 1., 0., 1.]); // zero response stays suppressed
    assert!((rows[5][0] - 0.09).abs() < 1e-5 && rows[5][2] == 1.); // floor
    assert!(rows[6][0] > 0.02 && rows[6][2] == 0.); // glazed wall
    assert_eq!(rows[7][1], 1.); // rough vertical wall keeps its probe
    assert_eq!(rows[8][1..4], [0., 0., 1.]); // glass
}

#[test]
fn people_receiver_by_kind_leaves_out_rail_stock_and_cars_and_the_whole_shader_stays() {
    use crate::agents::by_kind::{self, tests::reached};
    use crate::agents::car_split::Kinds;
    let drawn = Kinds::of(&eo_agents::AgentMaterial { flags: eo_agents::M_ATLAS, ..Default::default() });
    let facts = by_kind::Facts { kinds: drawn, contact: false, pbr: false, brushed: false };
    for (full, restir_di) in [(false, false), (true, false), (true, true)] {
        let f = profile(full, restir_di);
        let original = forward(f, full);
        let (off, on) = with_shader_features(f, || {
            (by_kind::with_setting(false, || super::source(&original).unwrap()),
             by_kind::with_setting(true, || super::source(&original).unwrap()))
        });
        // the switch changes no byte of the receivers drawn without it
        assert_eq!(off, on, "full={full} di={restir_di}");
        let by = by_kind::people(&off, facts)
            .unwrap_or_else(|| panic!("no receiver by kind, full={full} di={restir_di}"));
        crate::cache_visibility_test::validate(&by);
        agents::depth_first::check(&by);
        let (before, after) = (reached(&off, "fs_rtg"), reached(&by, "fs_rtg"));
        for gone in ["ag_car_prepare", "ag_car_finish", "ag_vehicle_instance", "ag_coupe_optic", "ag_lamp",
            "ag_weather", "ag_contact", "ag_rail_finish", "ag_rail_indoor"] {
            assert!(!after.contains(gone), "{gone} full={full}");
        }
        assert!(before.contains("ag_car_prepare") && before.contains("ag_vehicle_instance"));
        // riders are the same bodies as walkers
        assert_eq!(after.contains("ag_rail_rider"), before.contains("ag_rail_rider"));
        for kept in ["ag_surface", "look_light"] {
            assert!(after.contains(kept), "{kept}");
        }
        eprintln!("people receiver full={full} di={restir_di}: {} functions, {} by kind; left out: {:?}",
            before.len(), after.len(), before.difference(&after).collect::<Vec<_>>());
        // anything the draws' guarantee excludes keeps the whole shader
        for flags in [eo_agents::M_PAINT, eo_agents::M_HEAD, eo_agents::F_GLASS, eo_agents::F_BLEND] {
            let kinds = Kinds::of(&eo_agents::AgentMaterial { flags, ..Default::default() });
            assert!(by_kind::people(&off, by_kind::Facts { kinds, ..facts }).is_none(), "{flags:#x}");
        }
        assert!(by_kind::people(&off, by_kind::Facts { contact: true, ..facts }).is_none());
        assert!(by_kind::people(&off, by_kind::Facts { pbr: true, ..facts }).is_none());
    }
}
