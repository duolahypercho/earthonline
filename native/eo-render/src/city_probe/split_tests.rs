use super::{lane, mask};
use crate::{city_probe::variant, look, pbr_pipeline as p};
use std::collections::HashSet;
use wgpu::naga;

#[test]
fn partial_keeps_street_near_on_original_over_complete_abba_cycles() {
    let counters = [0, 28, 20, 30, 22, 24, 26];
    for frame in 0..384 {
        let expected = [0, 119, 119, 0][(frame / 24 % 4) as usize];
        assert_eq!(super::abba(frame), expected);
        for word in counters {
            let split = super::abba(frame) & (1 << lane(word)) != 0;
            assert_eq!(split, expected != 0 && word != 30);
        }
    }
}

#[test]
fn active_copy_cycle_is_a_null_then_each_early_list_then_all() {
    for cycle in 0..3 {
        let ids = (0..9).map(|i| cycle * 72 + 8 * i).collect::<Vec<_>>();
        assert_eq!(mask(ids[0]), 0);
        let mut covered = 0;
        for (group, word) in [0, 28, 20, 30, 22, 24, 26].into_iter().enumerate() {
            let bit = 1 << lane(word);
            let id = ids[group + 1];
            assert_eq!(mask(id), bit);
            assert_eq!(mask(id + 6), bit);
            assert_eq!(covered & bit, 0);
            covered |= bit;
        }
        assert_eq!(covered, 127);
        assert_eq!(mask(ids[8]), covered);
    }
}

fn visit(
    module: &naga::Module,
    block: &naga::Block,
    seen: &mut HashSet<naga::Handle<naga::Function>>,
) {
    use naga::Statement::*;
    for stmt in block.iter() {
        match stmt {
            Block(body) => visit(module, body, seen),
            If { accept, reject, .. } => {
                visit(module, accept, seen);
                visit(module, reject, seen);
            }
            Loop {
                body, continuing, ..
            } => {
                visit(module, body, seen);
                visit(module, continuing, seen);
            }
            Switch { cases, .. } => {
                for case in cases {
                    visit(module, &case.body, seen);
                }
            }
            Call { function, .. } if seen.insert(*function) => {
                visit(module, &module.functions[*function].body, seen)
            }
            _ => {}
        }
    }
}

#[test]
fn paired_writer_keeps_opaque_sample_graph_and_ownership_without_lighting_or_color() {
    let mask = p::PLAY_DEFAULT_MASK | p::BIT_VIRTUAL_TEXTURES | p::BIT_MATERIAL_PARALLAX;
    p::with_mask(mask, || {
        let features = look::ShaderFeatures {
            rt_gi: true,
            rt_reflect: true,
            virtual_shadow_maps: true,
            rt_shadows: false,
            ..look::ShaderFeatures::ALL
        };
        look::with_shader_features(features, || {
            for (class, free) in [
                (look::CITY_GENERAL, true),
                (look::CITY_GENERAL, false),
                (look::CITY_STREET, true),
                (look::CITY_STREET, false),
                (look::CITY_LANDMARK, false),
                (look::CITY_SPECIAL, false),
                (look::CITY_GLASS, false),
            ] {
                let mut src = look::city_material_source(&[], class, true);
                if free {
                    src = look::volume_free(src);
                }
                src = crate::rt_composite::ensure_rt_gbuf_wgsl(src, true, true, false);
                let owns = crate::live_game::owns_camera_faces(class, look::shader_features().park_aaa);
                if owns {
                    src = crate::cluster_draw::raster::ownership::class_source(src, class);
                }
                let writer = variant::feedback_only(src);
                variant::check_control(&writer, true, true);
                let module = naga::front::wgsl::parse_str(&writer).unwrap();
                let entry = module
                    .entry_points
                    .iter()
                    .find(|e| e.name == "fs_rtg")
                    .unwrap();
                assert!(entry.function.result.is_none());
                let mut graph = HashSet::new();
                visit(&module, &entry.function.body, &mut graph);
                let names = graph
                    .iter()
                    .filter_map(|h| module.functions[*h].name.as_deref())
                    .collect::<HashSet<_>>();
                for required in ["shade", "vt_lookup", "vt_filter", "rtg_init"] {
                    assert!(names.contains(required), "class {class} missing {required}");
                }
                assert_eq!(names.contains("nanite_owns_fragment"), owns);
                if class == look::CITY_SPECIAL {
                    assert!(!names.contains("nanite_kit_paint"));
                    assert!(!names.contains("nanite_record_paint"));
                } else if class == look::CITY_GENERAL {
                    assert!(names.contains("nanite_kit_paint"));
                }
                assert!(!names.contains("look_light") && !names.contains("rtg_pack"));
                assert!(graph.iter().any(|h| {
                    module.functions[*h]
                        .expressions
                        .iter()
                        .any(|(_, e)| matches!(e, naga::Expression::Derivative { .. }))
                }));
                #[cfg(target_os = "macos")]
                {
                    let info = naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap();
                    let options = naga::back::msl::Options {
                        lang_version: (2, 4),
                        ..Default::default()
                    };
                    let (msl, _) = naga::back::msl::write_string(
                        &module,
                        &info,
                        &options,
                        &Default::default(),
                    )
                    .expect("feedback MSL");
                    assert!(msl.contains("atomic_fetch_add"));
                }
            }
        })
    })
}
