use super::*;
use std::borrow::Cow;
use crate::look::{ShaderFeatures, with_shader_features};
use crate::wgsl_cpu::{Shader, V};

fn room() -> ShaderFeatures {
    ShaderFeatures {
        rt_gi: true, rt_reflect: true, surface_lighting: true, interior_volumes: true, interior_pbr: true,
        supermarket: true, light_field: true, radiance_cache: true, phys_sky: true,
        ..ShaderFeatures::NONE
    }
}

fn features() -> Vec<(String, ShaderFeatures)> {
    let mut out = vec![];
    for volumes in [false, true] {
        for physical_materials in [false, true] {
            for house_cycles_pbr in [false, true] {
                out.push((format!("volumes {volumes}, physical {physical_materials}, house {house_cycles_pbr}"),
                    ShaderFeatures { interior_volumes: volumes, physical_materials, house_cycles_pbr, ..room() }));
            }
        }
    }
    out
}

/// The three texts the switch touches: the composite, the city's G-buffer shader and the
/// reflection pass.
fn texts() -> [String; 3] {
    let city = crate::rt_composite::ensure_rt_gbuf_wgsl(crate::look::city_shader_source(), true, true, true);
    [crate::rt_composite::shader_source(), city, crate::rt_reflect::composed(false, "")]
}

#[test]
fn rooms_reflect_rooms_off_leaves_every_text_as_it_was() {
    for (name, f) in features() {
        with_shader_features(f, || {
            let off = with(false, texts);
            with(false, || {
                for text in &off {
                    assert!(!text.contains("rrr_"), "{name}: the switch's code with the switch off");
                    // the edits hand back what they were given
                    assert!(composite(text.clone()) == *text && reflection(text.clone()) == *text, "{name}");
                    assert!(matches!(hook(text), Cow::Borrowed(_)), "{name}");
                }
            });
            let on = with(true, texts);
            for (i, text) in on.iter().enumerate() {
                let changed = text != &off[i];
                let expected = f.interior_volumes_active() && (i == 0 || f.physical_materials);
                assert_eq!(changed, expected, "{name}: text {i}");
            }
        });
    }
}

#[test]
fn rooms_reflect_rooms_shaders_validate() {
    for (name, f) in features() {
        with_shader_features(f, || {
            let on = with(true, texts);
            for (i, text) in on.iter().enumerate() {
                let module = wgpu::naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{name}, text {i}: {}", e.emit_to_string(text)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module).unwrap_or_else(|e| panic!("{name}, text {i}: {e:?}"));
            }
            // the old-light rewrite still knows every line of the composite it takes
            assert!(crate::city_bins::old_light::composite_source(&on[0]).is_some(), "{name}: --drop-replaced-light refuses the composite");
        });
    }
}

/// The environment a rough face of a room gets, as the composite sums it: `raster` is what the
/// colour holds, `gathered` the room's light, `traced` the ray's (none past 0.5).
#[test]
fn rooms_reflect_rooms_the_mix_is_continuous_and_gives_no_sky_to_a_sealed_room() {
    let shader = Shader::new(wgpu::naga::front::wgsl::parse_str(MIX).unwrap());
    let weight = |seal: f32| shader.call("rrr_weight", vec![V::F(seal)]).unwrap().f();
    let share = |today: f32, gathered: f32, w: f32| shader.call("rrr_share", vec![V::F(today), V::F(gathered), V::F(w)]).unwrap().f();
    let env = |seal: f32, sky: f32, fallback: f32, traced: f32, gathered: f32| {
        let w = weight(seal);
        let raster = sky + (fallback - sky) * seal;
        let trace = if seal <= 0.5 { 1.0 - w } else { 0.0 };
        let s = share(0.0, 1.0, w);
        raster + s * (gathered - raster) + trace * (traced - raster)
    };
    assert_eq!(weight(0.0), 0.0);
    assert_eq!(share(0.3, 0.9, 0.0), 0.3, "an open volume keeps today's share");
    assert_eq!((weight(0.5), weight(1.0)), (1.0, 1.0));
    for seal in [0.5, 0.55, 1.0] {
        for sky in [0.0, 1.0, 100.0] {
            assert!((env(seal, sky, 0.4, 0.7, 0.2) - 0.2).abs() < 1e-4, "seal {seal}: sky {sky} reaches the face");
        }
    }
    let around = [0.45, 0.4999, 0.5, 0.5001, 0.55].map(|seal| env(seal, 3.0, 0.4, 0.7, 0.2));
    assert!((around[1] - around[2]).abs() < 1e-2 && (around[2] - around[3]).abs() < 1e-2, "{around:?}");
    assert!((around[0] - around[2]).abs() < 0.1 && (around[4] - around[2]).abs() < 1e-4, "{around:?}");
}

#[test]
fn rooms_reflect_rooms_follows_the_last_switch() {
    let on = |a: &[&str]| requested(a.iter().copied());
    assert!(!on(&[]));
    assert!(on(&["--rooms-reflect-rooms"]));
    assert!(!on(&["--rooms-reflect-rooms", "--no-rooms-reflect-rooms"]));
}

/// Cars and people are composed without the interior volumes whatever the pass's features say, so
/// no `iv` stands in their `look_light`. r40 drew no person and no car for a hook that read it.
#[test]
fn rooms_reflect_rooms_cars_and_people_compile_and_keep_their_text() {
    use crate::cache_visibility_test::validate;
    let f = ShaderFeatures { car_materials: true, car_finish: true, physical_materials: true, restir_di: true, rt_shadows: true, ..room() };
    let own = ShaderFeatures { supermarket: false, interior_pbr: false, interior_volumes: false, ..f };
    for pipe in ["1u", "2u"] {
        let module = with_shader_features(own, || {
            crate::agents::physical_materials_test_source().replacen("const AG_PIPE: u32 = 0u;", &format!("const AG_PIPE: u32 = {pipe};"), 1)
        });
        with_shader_features(f, || {
            let text = |on| with(on, || crate::agents::opaque_receiver_source(&module, "AgOut", "ag_shade(in)"));
            validate(&text(true));
            assert!(text(true) == text(false), "pipe {pipe}: the switch reached a module without the volumes");
        });
    }
}
