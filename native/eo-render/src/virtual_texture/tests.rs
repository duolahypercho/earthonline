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
    assert_eq!(members[1].offset as u64, layout().feedback());
    assert_eq!(members[2].offset as u64, layout().bytes());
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


#[test]
fn city_virtual_registration_and_physical_capacity() {
    let mask = p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY;
    p::with_mask(mask, || {
        assert!(enabled());
        let l = layout();
        assert_eq!(l.sources.len(), 27);
        assert_eq!(l.slices, 3);
        assert_eq!(l.locked(), 162);
        assert_eq!(l.slots() - l.locked(), 1713);
        for count in [36, 37, 48, 180] {
            let mut order = (0..count).map(|i| register(i, count)).collect::<Vec<_>>();
            order.sort_unstable();
            assert_eq!(order, (0..count).collect::<Vec<_>>());
        }
        let n = cc0::material_layers();
        assert_eq!(cc0::gpu_material_slices(), n - l.sets() + l.slices);
        for (kind, layer, def) in cc0::all_sets() {
            if kind != eo_assets::cc0::SetKind::Material { continue; }
            if let Some(index) = index(layer) {
                assert_eq!(l.sources[index], def.id);
            } else {
                assert!((layer as usize) < n - l.sets());
            }
            if let Some(found) = cc0::layer_of(def.id) {
                assert_eq!(found, layer);
            }
        }
        for name in ["worn_asphalt", "dirty_concrete", "forest_floor",
                     "leafy_grass", "concrete_block_wall", "brick_wall_006"] {
            assert!(index(cc0::layer_of(name).unwrap()).is_some(), "{name}");
        }
        for name in ["white_stucco", "Planks010", "red_bricks_04", "concrete_wall_008",
                     "granite_wall", "blue_metal_plate", "herringbone_pavement",
                     "park_dirt", "gravel_floor_03"] {
            assert!(index(cc0::layer_of(name).unwrap()).is_none(), "{name}");
        }
        look::with_shader_features(look::ShaderFeatures::NONE, || {
            validate(look::city_shader_source());
        });
    });
}

#[test]
fn city_virtual_weighted_eviction_and_shared_ancestor() {
    let l = CITY_LAYOUT;
    let mut c = Residency::for_layout(l, 2);
    let a = vt::page_id(0, 16, 16).unwrap();
    let b = vt::PAGES + vt::page_id(0, 4, 4).unwrap();
    let d = 20 * vt::PAGES + vt::page_id(1, 5, 5).unwrap();
    let mut words = vec![0; l.count() + 2];
    words[a] = 100;
    words[b] = 80;
    c.observe(&words);
    let slot = c.admit(a).unwrap();
    c.admit(b).unwrap();

    words[d] = 80;
    c.observe(&words);
    assert_eq!(c.admit(d), None);
    words[d] = 1000;
    c.observe(&words);
    assert!(c.wanted.contains(&d));
    assert!(c.admit(d).is_some());
    assert_eq!(c.table[b], 0);
    assert_eq!(c.table[a], slot as u32 + 1);
    assert_eq!(c.metrics.replacements, 1);

    let mut c = Residency::for_layout(l, 2);
    let child = vt::page_id(0, 0, 0).unwrap();
    let sibling = vt::page_id(0, 1, 0).unwrap();
    let ancestor = parent_page(child).unwrap();
    assert_eq!(parent_page(sibling), Some(ancestor));
    words.fill(0);
    words[child] = 40;
    words[sibling] = 40;
    c.observe(&words);
    assert_eq!(c.weights[ancestor], 80);
    assert_eq!(c.wanted.last(), Some(&ancestor));
    c.admit(ancestor).unwrap();
    c.observe(&words);
    assert_eq!(c.last[ancestor], c.epoch);
    assert_eq!(c.weights[ancestor], 80);
    assert!(c.admit(child).is_some());
    assert!(c.admit(sibling).is_none());
    assert_ne!(c.table[ancestor], 0);
}


#[test]
fn city_virtual_capacity_one_direct_and_fallback_reclaim() {
    let layout = CITY_LAYOUT;
    let child = vt::page_id(0, 0, 0).unwrap();
    let sibling = vt::page_id(0, 1, 0).unwrap();
    let parent = parent_page(child).unwrap();
    let elsewhere = vt::PAGES + child;
    let elsewhere_sibling = vt::PAGES + sibling;
    let elsewhere_parent = parent_page(elsewhere).unwrap();
    let mut words = vec![0; layout.count() + 2];
    let mut c = Residency::for_layout(layout, 1);

    // Equal inherited and direct weight must schedule the actual requested
    // page, even though its coarser ancestor has a larger page ID.
    words[child] = 100;
    c.observe(&words);
    assert_eq!(c.wanted, [child]);
    let request = c.wanted.pop().unwrap();
    let slot = c.admit(request).unwrap();
    c.observe(&words);
    assert!(c.wanted.is_empty());
    assert_eq!(c.table[child], slot as u32 + 1);

    // A very recent owner remains protected until it is demonstrably cold.
    words.fill(0);
    words[elsewhere] = 1000;
    c.observe(&words);
    assert!(c.wanted.is_empty());
    assert_eq!(c.admit(elsewhere), None);
    c.observe(&words);
    assert!(c.wanted.is_empty());
    c.observe(&words);
    assert_eq!(c.wanted.pop(), Some(elsewhere));
    assert_eq!(c.admit(elsewhere), Some(slot));
    assert_eq!(c.table[child], 0);
    c.retire();
    words.fill(0);
    words[child] = 100;
    c.observe(&words);
    assert_eq!(c.wanted.pop(), Some(child));
    assert_eq!(c.admit(child), Some(slot));
    assert_eq!(c.table[elsewhere], 0);

    // A parent gaining independent demand from two leaves may win under
    // pressure. When only one leaf remains, it must reclaim its own parent.
    let mut c = Residency::for_layout(layout, 1);
    words[sibling] = 100;
    c.observe(&words);
    assert_eq!(c.wanted.pop(), Some(parent));
    assert_eq!(c.admit(parent), Some(slot));
    c.observe(&words);
    assert!(c.wanted.is_empty());
    assert_eq!(c.admit(child), None);
    words[sibling] = 0;
    words[parent] = 1;
    c.observe(&words);
    assert!(c.wanted.is_empty());
    words[parent] = 0;
    c.observe(&words);
    assert_eq!(c.wanted.pop(), Some(child));
    assert_eq!(c.admit(child), Some(slot));
    assert_eq!(c.table[parent], 0);
    assert_eq!(c.metrics.replacements, 1);

    // A shared fallback for another scan stays resident despite an equally
    // weighted child, and an unreadable child cannot be admitted.
    let mut c = Residency::for_layout(layout, 1);
    words.fill(0);
    words[elsewhere] = 200;
    words[elsewhere_sibling] = 200;
    c.observe(&words);
    assert_eq!(c.wanted.pop(), Some(elsewhere_parent));
    assert_eq!(c.admit(elsewhere_parent), Some(slot));
    words[child] = 100;
    c.observe(&words);
    assert!(c.wanted.is_empty());
    assert_eq!(c.admit(child), None);
    c.retire();
    c.blocked_until[child] = u64::MAX;
    words.fill(0);
    words[child] = 100;
    c.observe(&words);
    assert!(!c.wanted.contains(&child));
    assert_eq!(c.admit(child), None);
    assert_eq!(c.wanted.pop(), Some(parent));
    assert_eq!(c.admit(parent), Some(slot));
    assert_eq!(c.table[elsewhere_parent], 0);
}


#[test]
fn city_virtual_paver_parallax_shader_variants() {
    let base = p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES | p::BIT_MATERIAL_PARALLAX;
    for mask in [base, base | p::BIT_VT_CITY] {
        p::with_mask(mask, || {
            look::with_shader_features(look::ShaderFeatures::ALL, || {
                for class in [look::CITY_GENERAL, look::CITY_STREET] {
                    validate(look::city_shader_source_class(class));
                }
            });
        });
    }
}
