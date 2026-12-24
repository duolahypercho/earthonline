//! `--city-bins`: the shaders of the face pass and of the bins, whole and for one material.
use super::{p, production_city_features, production_city_source, runtime};
use crate::authored::{F_ALPHA_MASK, F_GLASS, F_STREET, F_UV0_MAPS, GpuMaterial};
use crate::cache_visibility_test::validate;
use crate::city_bins::{drops, faces_source, signature, source};
use crate::look;
use runtime::visible::{self, check};

const CITY: u32 = p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY;

#[test]
fn city_bins_shade_every_class_and_write_no_buffer() {
    let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    let plain = GpuMaterial::vertex_colour();
    let materials = [
        plain,
        GpuMaterial { flags: F_STREET, ..plain },
        GpuMaterial { flags: 0, layer: 3, base: [0.2, 0.3, 0.4, 1.0], params: [0.45, 0.0, 0.8, 0.25], ..plain },
        GpuMaterial { flags: F_GLASS, params: [0.05, 0.0, 0.0, 0.0], thin_absorption: 0.12, ..plain },
        GpuMaterial { flags: F_UV0_MAPS | F_ALPHA_MASK, layer: 0, base: [1.0, 1.0, 1.0, 0.5], ..plain },
        // the least and the longest numbers a record can hold
        GpuMaterial { flags: 0, emissive: [1e-30, 0.1, 12_345.678, -7.0], params: [f32::MIN_POSITIVE, 1.0 / 3.0, -0.0, 1e20], ..plain },
    ];
    p::with_mask(p::PLAY_DEFAULT_MASK | CITY | p::BIT_MATERIAL_PARALLAX, || {
        // (a scene with alpha masks compiles its cut-outs in)
        [false, true].map(|park_aaa| look::with_shader_features(look::ShaderFeatures { park_aaa, ..production_city_features() }, || visible::with(true, || {
            let traced = |class, free| visible::source(production_city_source(class, free, false));
            for (class, free, kinds) in [
                (look::CITY_GENERAL, true, &[(0, 2), (1, 0), (5, 2)][..]),
                (look::CITY_GENERAL, false, &[(5, 5)]),
                (look::CITY_STREET, true, &[(6, 1)]),
                (look::CITY_STREET, false, &[(6, 1)]),
                (look::CITY_LANDMARK, false, &[(9, 0)]),
                (look::CITY_SPECIAL, false, &[(4, 2)]),
                (look::CITY_GLASS, false, &[(5, 3)]),
            ] {
                // (only these are drawn again for what the face pass leaves out)
                assert_eq!(drops(&traced(class, free)), park_aaa && class == look::CITY_SPECIAL, "class {class}, cut-outs {park_aaa}");
                let whole = source(traced(class, free));
                check(&whole, &["fs_rtg"], true);
                for &(kind, record) in kinds {
                    let own = signature::source(&whole, signature::Known { kind, record, folds: 0 }, &materials);
                    check(&own, &["fs_rtg"], true);
                    // The kind and the record come from the constants alone.
                    assert_eq!(own.matches("objects[").count(), 1, "class {class}, kind {kind}");
                    let entry = &own[own.find("fn shade(").unwrap()..];
                    assert!(!entry[..entry.find("\n}").unwrap()].contains("materials[in.material]"), "class {class}, kind {kind}");
                }
            }
            // (`--city-bin-folds`) every set of folds is a shader of its own, and the sealed and
            // baked ones change the source they are for
            let special = source(traced(look::CITY_SPECIAL, false));
            let known = signature::Known { kind: 4, record: 2, folds: 0 };
            let plain_special = signature::source(&special, known, &materials);
            for folds in 1..16 {
                let own = signature::source(&special, signature::Known { folds, ..known }, &materials);
                check(&own, &["fs_rtg"], true);
                assert_eq!(own.contains("in.material = 2u;"), folds & 1 != 0);
                assert_eq!(own.contains("iv.seal_sun = 1.0;"), folds & 4 != 0 && plain_special.contains("let iv = iv_eval(world);"));
            }
            for owned in [false, true] {
                let faces = faces_source(traced(look::CITY_GENERAL, true), owned);
                validate(&faces);
                validate(&crate::city_clusters::faces_source(&faces));
                validate(&crate::city_clusters::indexed::faces_source(&faces));
                assert_eq!(faces.matches("fn nanite_owns_fragment(").count(), usize::from(owned));
            }
        })));
    });
}
