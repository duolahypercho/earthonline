use super::*;
use crate::look::{ShaderFeatures, with_shader_features};

fn room() -> ShaderFeatures {
    ShaderFeatures {
        rt_gi: true, rt_reflect: true, surface_lighting: true, dynamic_lighting: true, source_lighting: true,
        interior_volumes: true, interior_pbr: true, supermarket: true, light_field: true, radiance_cache: true,
        phys_sky: true, house_cycles_pbr: true, physical_materials: true, rt_refine: true,
        ..ShaderFeatures::NONE
    }
}

fn features() -> Vec<(String, ShaderFeatures)> {
    let mut out = vec![];
    for volumes in [false, true] {
        for enclosed_light in [false, true] {
            out.push((format!("volumes {volumes}, enclosed {enclosed_light}"), ShaderFeatures {
                interior_volumes: volumes, house_cycles_pbr: volumes, interior_pbr: volumes, supermarket: volumes,
                enclosed_light, ..room()
            }));
        }
    }
    out
}

/// The gather, the reflections (with the gather's cells) and the world's probes.
fn texts() -> [String; 3] {
    let mirror = crate::one_light_cache::with_launched(|| crate::rt_reflect::reads_cells(&crate::rt_reflect::composed(false, "")));
    [crate::rt_gi::shader_source(), mirror, crate::radiance_cache::shader_source()]
}

#[test]
fn rooms_traced_light_off_leaves_every_text_as_it_was() {
    for (name, f) in features() {
        with_shader_features(f, || {
            let off = with(false, texts);
            for text in &off {
                assert!(!text.contains("rtl_"), "{name}: the switch's code with the switch off");
            }
            let on = with(true, texts);
            for (i, text) in on.iter().enumerate() {
                assert_eq!(text != &off[i], f.interior_volumes_active(), "{name}: text {i}");
            }
            assert_eq!((with(false, bits), with(true, bits)), (0, ALL));
        });
    }
}

#[test]
fn rooms_traced_light_reaches_each_kind_of_ray() {
    with_shader_features(room(), || {
        let [gather, mirror, probes] = with(true, texts);
        for text in [&gather, &mirror] {
            assert_eq!(text.matches(" * sky_cut * rtl_fixed();").count(), 1);
            assert!(text.contains("rtl_on(select(4u, 1u, RT_PASS_GI))"));
        }
        // the world's probes gather, though they light their hits as a mirror does
        assert!(probes.contains(" * sky_cut * rtl_fixed();") && probes.contains("rtl_on(1u)"));
        assert!(gather.contains("select(1.45, 1.0, rtl_on(2u))"));
        assert_eq!(mirror.matches("!rtl_on(8u)").count(), 3);
        assert_eq!(mirror.matches("rtl_on(4u) && rt_iv_eval(").count(), 1);
    });
}

/// As a running game has them: the lab builds in every edit a toggle may ask for.
#[test]
fn rooms_traced_light_shaders_validate_in_a_lab() {
    crate::lab::with_lab(rooms_traced_light_shaders_validate);
}

#[test]
fn rooms_traced_light_shaders_validate() {
    use wgpu::naga;
    for (name, f) in features() {
        with_shader_features(f, || {
            for (i, text) in with(true, texts).iter().enumerate() {
                let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{name}, text {i}: {}", e.emit_to_string(text)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module).unwrap_or_else(|e| panic!("{name}, text {i}: {e:?}"));
            }
        });
    }
}

#[test]
fn rooms_traced_light_follows_the_last_switch() {
    let ask = |args: &[&str]| requested(args.iter().copied());
    assert!(!ask(&[]) && ask(&["--rooms-by-traced-light"]));
    assert!(!ask(&["--rooms-by-traced-light", "--no-rooms-by-traced-light"]));
    assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--rooms"));
}
