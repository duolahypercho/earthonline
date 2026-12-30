use super::*;
use crate::GpuMaterial;
use crate::agents::by_kind::tests::reached;
use crate::city_bins::signature::{self, Known};
use crate::look::{self, ShaderFeatures, with_shader_features};

/// Object kinds (scene.rs `ObjectKind`'s order).
const MODEL: u32 = 4;
const KIT: u32 = 5;
const STREET: u32 = 6;

/// The traced features play has on.
pub(crate) fn play() -> ShaderFeatures {
    ShaderFeatures {
        rt_gi: true, rt_reflect: true, rt_shadows: true, restir_di: true, physical_materials: true,
        surface_lighting: true, radiance_cache: true, light_field: true, source_lighting: true,
        rt_interior_emitters: true, supermarket: true, interior_volumes: true, interior_pbr: true,
        landmark_access: true, garage_lights: true, structures: true, tunnels: true, phys_sky: true,
        screen_gi: true, screen_reflect: true, stable_reflections: true, virtual_shadow_maps: true,
        soft_shadows: true, occluder_light: true, gi_visibility: true, weather_fx: true,
        continuous_surfaces: true, night_photometry: true, lamp_units: true, lamp_bounce: true,
        ..ShaderFeatures::NONE
    }
}

fn materials() -> [GpuMaterial; 2] {
    let plain = GpuMaterial { params: [0.9, 0.0, 0.0, 0.0], ..GpuMaterial::vertex_colour() };
    [plain, GpuMaterial { layer: 0, params: [0.4, 0.0, 1.0, 0.0], ..plain }]
}

#[cfg(target_os = "macos")]
fn metal(src: &str) -> String {
    use wgpu::naga;
    let m = naga::front::wgsl::parse_str(src).unwrap();
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&m).unwrap();
    let options = naga::back::msl::Options { lang_version: (3, 1), ..Default::default() };
    let entry = naga::back::msl::PipelineOptions { entry_point: Some((naga::ShaderStage::Fragment, "fs_rtg".into())), ..Default::default() };
    naga::back::msl::write_string(&m, &info, &options, &entry).unwrap().0
}

/// A list's whole G-buffer shader as the bins hold it (city_bins.rs `sources`).
pub(crate) fn list_source(class: u32, free: bool) -> String {
    let src = look::city_shader_source_class(class);
    let src = if free { look::volume_free(src) } else { src };
    crate::city_bins::source(crate::rt_composite::ensure_rt_gbuf_wgsl(src, true, true, true))
}

/// With the play look's glass (`--real-windows` brings `--window-glass`), and again with more
/// features and the launch line's car and glass optics: each list's shader still gives its
/// near and its old form. A line of `look_light` that the rewrite does not know keeps every
/// shader whole, and the switch then does nothing in the game.
#[test]
fn drop_replaced_light_acts_with_the_launch_lines_features() {
    let each_list = |features: ShaderFeatures| {
        with_shader_features(features, || {
            for (name, class, free) in [
                ("general-free", look::CITY_GENERAL, true),
                ("general", look::CITY_GENERAL, false),
                ("street-free", look::CITY_STREET, true),
                ("street", look::CITY_STREET, false),
                ("landmark", look::CITY_LANDMARK, false),
            ] {
                let list = list_source(class, free);
                let dropped = if free { Dropped::Both } else { Dropped::Diffuse };
                for (form, result) in [("near", try_source(&list, dropped)), ("old", try_old(&list, dropped))] {
                    let src = result.unwrap_or_else(|e| panic!("{name}, {form}: kept whole by {e}"));
                    crate::cache_visibility_test::validate(&src);
                }
            }
        });
    };
    each_list(ShaderFeatures { window_glass: true, ..play() });
    crate::optics_pbr::with_enabled(true, || {
        each_list(ShaderFeatures { window_glass: true, hybrid_rooms: true, glass_rt: true, window_sunlight: true, ..play() });
    });
}

#[test]
fn drop_replaced_light_takes_the_old_light_out_of_the_near_shaders() {
    with_shader_features(play(), || {
        for (name, class, free, kind) in [
            ("general-free Model", look::CITY_GENERAL, true, MODEL),
            ("general-free Kit", look::CITY_GENERAL, true, KIT),
            ("general Model", look::CITY_GENERAL, false, MODEL),
            ("street-free Street", look::CITY_STREET, true, STREET),
            ("street Street", look::CITY_STREET, false, STREET),
            ("landmark", look::CITY_LANDMARK, false, KIT),
        ] {
            let list = list_source(class, free);
            let dropped = if free { Dropped::Both } else { Dropped::Diffuse };
            for record in 0..2 {
                let whole = signature::source(&list, Known { kind, record }, &materials());
                let near = try_source(&whole, dropped).unwrap_or_else(|e| panic!("{name}: kept whole by {e}"));
                crate::cache_visibility_test::validate(&near);
                // (the Metal texts, to compile on the processor and count what is left)
                #[cfg(target_os = "macos")]
                if let Ok(dir) = std::env::var("EO_DROP_LIGHT_MSL") {
                    let file = |kind: &str| format!("{dir}/{}-{record}-{kind}.metal", name.replace(' ', "-"));
                    std::fs::write(file("whole"), metal(&whole)).unwrap();
                    std::fs::write(file("near"), metal(&near)).unwrap();
                }
                assert_eq!(near.contains("    indirect_s = vec3<f32>(0.0);\n"), free, "{name}");
                assert!(near.contains("    indirect_d = vec3<f32>(0.0);\n"), "{name}");
                let (before, mut after) = (reached(&whole, "fs_rtg"), reached(&near, "fs_rtg"));
                // The rewrite's own two, which light nothing: `lk_old_k` multiplies the factor a
                // stage takes, `lk_old_write` puts it into A and C.
                for own in ["lk_old_k", "lk_old_write"] {
                    assert!(!before.contains(own) && after.remove(own), "{name}: {own}");
                }
                assert!(after.is_subset(&before), "{name}: also reached {:?}", after.difference(&before).collect::<Vec<_>>());
                let gone: Vec<_> = before.difference(&after).collect();
                // What a function is counted by is its call. Those left inside functions still
                // called are not counted, nor is code inlined in `look_light` itself.
                eprintln!("{name} record {record}: {} functions called, {} near; gone: {gone:?}", before.len(), after.len());
            }
        }
    });
}

#[test]
fn drop_replaced_light_keeps_a_shader_it_does_not_know_whole() {
    with_shader_features(play(), || {
        let whole = list_source(look::CITY_GENERAL, true);
        assert!(try_source(&whole, Dropped::Both).is_ok());
        let fog = "    lit = mix(lit, look.fog_color.xyz, fog);";
        assert_eq!(whole.matches(fog).count(), 1);
        // a new stage, a new reader of an old value, a gone anchor, another stage after shade
        for (from, to) in [
            (fog, format!("    lit = lit * lit;\n{fog}")),
            (fog, format!("    let extra = indirect_s * 2.0;\n{fog}")),
            ("var lit = direct_d + direct_s + indirect_d", "var lit = direct_s + direct_d + indirect_d".to_string()),
            ("    return lit;\n}", "    return lit * 0.5;\n}".to_string()),
        ] {
            let other = whole.replacen(from, &to, 1);
            assert_ne!(other, whole, "{from}");
            assert!(try_source(&other, Dropped::Both).is_err(), "{to}");
        }
    });
}

#[test]
fn changed_pane_light_or_film_keeps_the_whole_shader() {
    with_shader_features(play(), || {
        let whole = list_source(look::CITY_GENERAL, true);
        for (before, after) in [
            ("op_face_light = (direct_s + indirect_s)", "op_face_light = (direct_s + indirect_s * 0.5)"),
            ("return op_film(lit, in.clip.xy,", "return op_film(lit * 2.0, in.clip.xy,"),
        ] {
            let changed = whole.replacen(before, after, 1);
            assert_ne!(whole, changed, "{before}");
            assert!(try_source(&changed, Dropped::Both).is_err(), "{after}");
        }
    });
}

#[test]
fn drop_replaced_light_follows_every_stage_that_touches_old_light() {
    with_shader_features(play(), || {
        let list = list_source(look::CITY_GENERAL, true);
        let near = try_source(&list, Dropped::Both).unwrap();
        for (line, how) in KNOWN {
            let want = match how {
                Line::Scale(t) => format!("lk_old_k({t});"),
                Line::Adds(a) => format!("lk_old_d += {a};"),
                _ => continue,
            };
            for (at, _) in near.match_indices(line) {
                let before = &near[..at];
                let before = before[..before.rfind('\n').unwrap()].trim_end();
                assert!(before.ends_with(&want), "{line}");
            }
        }
        assert!(near.contains("lk_old_write();"));
        assert!(near.contains("lk_old_part = rg_gl_skip || lk_portal_weight < 1.0 || finish_trace_coat"));
        let street = list_source(look::CITY_GENERAL, false);
        let diffuse = try_source(&street, Dropped::Diffuse).unwrap();
        assert!(diffuse.contains("lk_old_part = rg_gl_skip || lk_portal_weight < 1.0;"));
        assert!(!diffuse.contains("vec4<f32>(-max(lk_old_s"));
    });
}

#[test]
fn drop_replaced_light_old_shaders_validate() {
    with_shader_features(play(), || {
        for (class, free) in [
            (look::CITY_GENERAL, true), (look::CITY_GENERAL, false), (look::CITY_STREET, true),
            (look::CITY_STREET, false), (look::CITY_LANDMARK, false),
        ] {
            let dropped = if free { Dropped::Both } else { Dropped::Diffuse };
            let list = list_source(class, free);
            let old = try_old(&list, dropped).unwrap_or_else(|e| panic!("{class} {free}: {e}"));
            crate::cache_visibility_test::validate(&old);
            assert_eq!(old.matches("fn fs_old(").count(), 1);
            assert_eq!(old.contains("add += lk_ol_ps"), free);
            assert!(!old.contains("lk_old_k(") && !old.contains("indirect_d = vec3<f32>(0.0);\n    bounce"));
        }
    });
}
