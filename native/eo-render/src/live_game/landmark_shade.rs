//! Inspect the reachable resources of the same entry points used for city draws.
use super::{Variant, look, owns_camera_faces, rt_composite};
use crate::{city_solid, pbr_pipeline as p, virtual_texture::visible};
use wgpu::naga::{self, valid::GlobalUse};

fn city(class: u32) -> String {
    let features = look::ShaderFeatures {
        park_aaa: class == look::CITY_SPECIAL,
        rt_gi: true,
        rt_reflect: true,
        rt_shadows: false,
        ..look::ShaderFeatures::ALL
    };
    assert!(owns_camera_faces(class, features.park_aaa));
    look::with_shader_features(features, || {
        let src = look::city_material_source(&[], class, true);
        rt_composite::ensure_rt_gbuf_wgsl(src, true, true, false)
    })
}

fn check(src: &str, entries: &[(&str, bool)]) {
    let module =
        naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    for &(name, account) in entries {
        let entry = module
            .entry_points
            .iter()
            .position(|e| e.name == name)
            .unwrap();
        let uses = info.get_entry_point(entry);
        let binding_use = |index| {
            module
                .global_variables
                .iter()
                .find_map(|(h, var)| {
                    var.binding
                        .filter(|b| b.group == 2 && b.binding == index)
                        .map(|_| uses[h])
                })
                .unwrap_or_else(GlobalUse::empty)
        };
        for index in [0, 1] {
            assert!(
                binding_use(index).contains(GlobalUse::READ),
                "{name} lost winner input {index}"
            );
        }
        let feedback = binding_use(2);
        if account {
            assert!(
                feedback.intersects(GlobalUse::WRITE | GlobalUse::ATOMIC),
                "{name} lost shade accounting"
            );
        } else {
            assert!(feedback.is_empty(), "{name} touched the shade counters");
        }
    }
}

#[test]
fn nanite_landmark_shade_counts_original_opaque_color_only() {
    visible::with(false, || {
        for class in [look::CITY_LANDMARK, look::CITY_GENERAL, look::CITY_SPECIAL] {
            let src = Variant::Original.fragment_source(city(class), class, true, false);
            let src = city_solid::source(src, true);
            let opaque = class != look::CITY_SPECIAL;
            check(
                &src,
                &[
                    ("fs", opaque),
                    ("fs_rtg", opaque),
                    (city_solid::FRAGMENT, false),
                ],
            );
        }
    });
}

#[test]
fn nanite_landmark_shade_keeps_vt_readers_and_writers_without_credit() {
    let mask = p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY;
    p::with_mask(mask, || {
        let class = look::CITY_LANDMARK;
        let src = city(class);
        for variant in [Variant::NoWrite, Variant::Feedback] {
            let shader = variant.fragment_source(src.clone(), class, true, false);
            check(&shader, &[("fs_rtg", false)]);
        }
        let shader = Variant::Original.fragment_source(src, class, true, true);
        check(&visible::source(shader), &[("fs_rtg", false)]);
    });
}
