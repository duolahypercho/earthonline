//! Without a device: the switch, the text it leaves alone, and the text it makes.
use super::*;
use crate::cache_visibility_test::validate;
use crate::look::{ShaderFeatures, with_shader_features};
use crate::rt_reflect::{composed, reflection, with_lumen_reflections};
use wgpu::naga;

/// The features that choose between lines of the pass, and what play adds to them.
fn variants() -> Vec<ShaderFeatures> {
    let least = ShaderFeatures { rt_reflect: true, glass_rt: true, ..ShaderFeatures::NONE };
    let play = ShaderFeatures {
        rt_reflect: true, glass_rt: true, rt_gi: true, rt_shadows: true, rt_refine: true, physical_materials: true, surface_lighting: true, source_lighting: true,
        dynamic_lighting: true, radiance_cache: true, wave_optics: true, stable_reflections: true, unified_reflect: true, ..ShaderFeatures::ALL
    };
    vec![least, ShaderFeatures { rt_refine: true, ..least }, ShaderFeatures { surface_lighting: true, dynamic_lighting: true, radiance_cache: true, ..least }, play, ShaderFeatures { photoreal: true, ..play }]
}

fn each(body: impl Fn(bool)) {
    for f in variants() {
        for lumen in [false, true] {
            with_shader_features(f, || with_lumen_reflections(lumen, || body(false)));
        }
        with_shader_features(f, || with_lumen_reflections(true, || body(true)));
    }
}

#[test]
fn car_sharp_reflections_are_off_until_named() {
    let [on, off] = SWITCHES.map(str::to_owned);
    assert!(!launched_in(&["--play".into(), "--play-look".into(), "--car-rt".into()]));
    assert!(launched_in(std::slice::from_ref(&on)));
    assert!(launched_in(&[off.clone(), on.clone()]));
    assert!(!launched_in(&[on.clone(), off.clone()]));
    let (full, none) = ("--car-full".to_string(), "--no-car-full".to_string());
    assert!(launched_in(std::slice::from_ref(&full)) && launched_in(&[on, none.clone()]), "with the cars' look");
    assert!(!launched_in(&[off.clone(), full.clone()]) && !launched_in(&[full.clone(), off]) && !launched_in(&[full, none]), "its own switch wins");
}

/// Off, the reflection's module is the text composed without this file, byte for byte, and the
/// composite passes through; no mirror code is in either.
#[test]
fn car_sharp_reflections_off_leave_the_shaders_byte_identical() {
    each(|hemisphere| {
        let f = crate::look::shader_features();
        let mut body = reflection::shader(String::from(crate::wgsl!("rt_reflect.wgsl")), hemisphere);
        body.push_str(&crate::lamp_glow::mirrors_wgsl()); // on without being asked: part of the text beside this file
        if f.dynamic_lighting && f.radiance_cache {
            body = format!("{}\n{}", crate::radiance_cache::sample_wgsl_at(3), body);
        }
        let before = crate::rt_scene::module_source(&body);
        with_enabled(false, || {
            assert!(composed(hemisphere, "") == before, "the reflection's text changed");
            let composite_now = crate::rt_composite::shader_source();
            assert!(!composite_now.contains(COMPOSITE) && !before.contains("rm_own_shell"));
            assert!(composite(composite_now.clone()) == composite_now);
        });
        with_enabled(true, || {
            assert!(composed(hemisphere, "") != before);
            let on = crate::rt_composite::shader_source();
            // taking the one insertion out gives the text without the switch
            assert!(on.replacen(COMPOSITE, "", 1) == with_enabled(false, crate::rt_composite::shader_source));
        });
    });
}

#[test]
fn car_sharp_reflections_on_validate_with_every_variant() {
    let most = std::cell::Cell::new(0);
    each(|hemisphere| with_enabled(true, || {
        let half = composed(hemisphere, "");
        assert!(half.contains("o += l * rm_own_shell(world, n, o, l);") && !half.contains("rm_state"));
        validate(&half);
        let source = composed(hemisphere, &pass());
        assert!(!source.contains("// sf:"));
        validate(&source);
        // a car's own body no longer stands between its lamp and what the mirror ray met
        let short = lamps_outside_their_cars(source.clone());
        assert_eq!(short != source, source.contains("fn rt_lamp_segment"), "rt_lamp_segment's end moved: see SEGMENT_END");
        validate(&short);
        let m = naga::front::wgsl::parse_str(&source).unwrap();
        for entry in ["rm_measure", "rm_reach", "rm_list", "rm_dispatch", "rm_trace"] {
            assert!(m.entry_points.iter().any(|e| e.name == entry), "{entry}");
        }
        // One Metal stage holds 31 buffers: 29 bound, one for their sizes, one for immediates. The
        // traced scene, the frame, the pass and the radiance cache are all bound to every kernel.
        let buffers = m.global_variables.iter().filter(|(_, g)| {
            matches!(g.space, naga::AddressSpace::Uniform | naga::AddressSpace::Storage { .. }) || matches!(m.types[g.ty].inner, naga::TypeInner::AccelerationStructure { .. })
        });
        let buffers = buffers.count();
        assert!((8..=29).contains(&buffers), "{buffers} buffers a stage");
        most.set(most.get().max(buffers));
        let members = |name: &str| {
            let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).expect(name);
            let naga::TypeInner::Struct { members, span } = &ty.inner else { panic!() };
            (members.iter().map(|m| (m.name.clone().unwrap(), m.offset as usize / 4)).collect::<Vec<_>>(), *span as usize)
        };
        assert_eq!(members("RmParams").1, std::mem::size_of::<Params>());
        let state = members("RmState").0;
        let at = |name: &str| state.iter().find(|(n, _)| n == name).expect("a member").1;
        assert_eq!([at("counts"), at("probe"), at("bins"), at("items")], [COUNTS_AT, PROBE_AT, HEAD, HEAD + BINS]);
        validate(&crate::rt_composite::shader_source());
    }));
    eprintln!("the mirror kernels bind at most {} buffers a stage", most.get());
}

#[test]
fn the_log_line_reads_the_counts_and_the_probe() {
    let mut w = [0u32; HEAD];
    w[0] = 200;
    w[1] = 12.5f32.to_bits();
    w[2] = 400;
    w[COUNTS_AT] = 50;
    w[COUNTS_AT + 2] = 150;
    w[COUNTS_AT + 9] = 20;
    let line = report(&w);
    assert!(line.contains("200 rays of 400 eligible") && line.contains("to 12.5 m") && line.contains("own copy skipped 10.00%"), "{line}");
    assert!(line.contains("sky 25.0%") && line.contains("facade 75.0%") && !line.contains("probe"), "{line}");
    w[PROBE_AT] = 1;
    w[PROBE_AT + 1] = 2;
    w[PROBE_AT + 2] = 7.25f32.to_bits();
    assert!(report(&w).contains("probe: facade at 7.25 m"));
}
