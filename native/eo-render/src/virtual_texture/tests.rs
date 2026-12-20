mod active_split;
mod fixture_draw;
mod fixture_packs;

use super::*;
use crate::{cc0, look, pbr_pipeline as p};

#[test]
fn registration_preserves_material_and_ordinary_sampling() {
    for count in [36, 37, 48, 66, 180] {
        p::with_mask(p::BIT_VIRTUAL_TEXTURES, || {
            let mut order = (0..count).map(|i| register(i, count)).collect::<Vec<_>>();
            order.sort_unstable();
            assert_eq!(order, (0..count).collect::<Vec<_>>());
        });
    }
    p::with_mask(p::BIT_VIRTUAL_TEXTURES, || {
        let n = cc0::material_layers();
        assert_eq!(cc0::gpu_material_slices(), n - SETS + 1);
        for (kind, id, def) in cc0::all_sets() {
            if kind != eo_assets::cc0::SetKind::Material {
                continue;
            }
            if let Some(i) = index(id) {
                assert_eq!(def.id, PILOT[i]);
            } else {
                assert!((id as usize) < n - SETS);
            }
            if let Some(found) = cc0::layer_of(def.id) {
                assert_eq!(found, id);
            }
        }
        for name in [
            "painted-clapboard",
            "cedar-shingle",
            "brick-buff",
            "brick-common-bond",
        ] {
            let class = cc0::kit_class(name).unwrap();
            assert!(index(cc0::layer_of(class.a).unwrap()).is_some());
        }
        assert!(index(cc0::layer_of("white_stucco").unwrap()).is_none());
        assert!(cc0::kit_class("glass-clear").is_none());
    });
    for mask in [
        0,
        p::PLAY_DEFAULT_MASK,
        p::BIT_TEXTURE_STREAM | p::BIT_VIRTUAL_TEXTURES,
    ] {
        p::with_mask(mask, || {
            assert!(!enabled());
            assert_eq!(cc0::layer_of("WoodSiding009"), Some(1));
            assert!(shader().is_empty());
        });
    }
}

#[test]
fn motion_pressure_rebase_and_reentry_never_relabel_old_pages() {
    let mut c = Residency::new(2);
    let request = |c: &mut Residency, ids: &[usize]| {
        let mut words = vec![0; COUNT + 2];
        for id in ids {
            words[*id] += 1;
        }
        c.observe(&words);
    };
    let a = vt::page_id(0, 0, 0).unwrap();
    let b = vt::page_id(0, 1, 0).unwrap();
    let d = vt::PAGES + vt::page_id(2, 3, 3).unwrap();
    c.table[vt::FINE] = 1;
    request(&mut c, &[a, a, b]);
    assert_eq!(c.wanted.pop(), Some(a));
    let slot = c.admit(a).unwrap();
    c.admit(b).unwrap();
    request(&mut c, &[a, b, d]);
    assert_eq!(c.admit(d), None);
    assert_eq!(c.table[a], slot as u32 + 1);
    c.pending[d] = true;
    c.retire();
    assert!(!c.pending[d] && c.wanted.is_empty());
    assert_eq!(c.admit(d), None);
    request(&mut c, &[b, d]);
    assert_eq!(c.admit(d), Some(slot));
    assert_eq!(c.table[a], 0);
    assert_ne!(c.table[b], 0);
    c.retire();
    request(&mut c, &[a, b]);
    assert_eq!(c.admit(a), Some(slot));
    assert_eq!(c.table[d], 0);
    assert_eq!(c.table[vt::FINE], 1);
    assert_eq!(c.metrics.evictions, 2);
    assert_eq!(c.metrics.stale, 1);
}

fn validate(src: String) {
    use wgpu::naga;
    let module =
        naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    let (handle, global) = module
        .global_variables
        .iter()
        .find(|(_, v)| {
            v.binding
                .as_ref()
                .is_some_and(|b| b.group == 0 && b.binding == 21)
        })
        .unwrap();
    let naga::TypeInner::Struct { members, .. } = &module.types[global.ty].inner else {
        panic!("missing material table")
    };
    assert_eq!(members[1].offset as u64, FEEDBACK_BYTES);
    assert_eq!(members[2].offset as u64, BYTES);
    for (i, entry) in module.entry_points.iter().enumerate() {
        if entry.stage != naga::ShaderStage::Fragment {
            assert!(info.get_entry_point(i)[handle].is_empty());
        }
    }
    #[cfg(target_os = "macos")]
    {
        use naga::back::msl;
        let opts = msl::Options {
            lang_version: (2, 4),
            ..Default::default()
        };
        msl::write_string(&module, &info, &opts, &msl::PipelineOptions::default()).unwrap();
    }
}

#[test]
fn shared_city_bindings_and_metal_translation() {
    p::with_mask(p::BIT_VIRTUAL_TEXTURES, || {
        look::with_shader_features(look::ShaderFeatures::NONE, || {
            validate(look::city_shader_source());
        })
    });
    p::with_mask(
        p::BIT_VIRTUAL_TEXTURES | p::PLAY_DEFAULT_MASK | p::BIT_MATERIAL_PARALLAX,
        || {
            look::with_shader_features(look::ShaderFeatures::ALL, || {
                for class in [
                    look::CITY_GENERAL,
                    look::CITY_STREET,
                    look::CITY_LANDMARK,
                    look::CITY_SPECIAL,
                    look::CITY_GLASS,
                ] {
                    validate(look::city_shader_source_class(class));
                }
                validate(look::city_shader_source_blend());
                validate(look::city_shader_source_probe());
                validate(look::city_shader_source_far());
                validate(look::city_shader_source_wire());
                // ALL leaves ray queries off. Compose the glass path with
                // its actual reflection environment and slim binding layout.
                let glass = look::ShaderFeatures {
                    glass_rt: true,
                    rt_reflect: true,
                    unified_reflect: true,
                    ..look::ShaderFeatures::ALL
                };
                look::with_shader_features(glass, || {
                    let src = look::city_shader_source_blend_rt(
                        &crate::rt_scene::city_blend_trace_wgsl(2),
                    );
                    validate(crate::strip_park_bindings_for_blend_rt(src));
                });
            })
        },
    );
}

#[test]
fn non_city_receivers_keep_their_existing_resource_layout() {
    p::with_mask(p::BIT_VIRTUAL_TEXTURES, || {
        let features = look::ShaderFeatures {
            virtual_shadow_maps: true,
            ..look::ShaderFeatures::ALL
        };
        look::with_shader_features(features, || {
            let city = look::city_shader_source();
            assert!(city.contains("vt_materials"));
            assert!(city.contains("fn lk_virtual_page"));
            for shadow in [look::ShadowLevels::Near, look::ShadowLevels::Full] {
                let src = look::city_shader_source_variant_probes(
                    crate::ambient::ShaderLevels::Full, shadow, false,
                );
                assert!(!src.contains("vt_materials"));
                assert!(src.contains("cc0_mats"));
                if cfg!(target_os = "macos") {
                    assert!(!src.contains("fn lk_virtual_page"));
                }
            }
            let props = look::props_city_base_source();
            assert!(!props.contains("vt_materials"));
        });
    });
}
