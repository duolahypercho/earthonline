//! The arbor cook's own tests: its round trip and its determinism. The
//! crowns', the trunks', placement variety's and the cards' tests are in
//! `tests_crown.rs`, `tests_trunk.rs`, `tests_variety.rs` and `tests_cards.rs`;
//! they share this file's cooked forms (`forms`).

use super::*;

/// Every form, cooked once (with the cook's flags as set: the base's, in a test) for every
/// test file.
pub(super) fn forms() -> &'static ArborLibrary {
    static L: std::sync::OnceLock<std::sync::Arc<ArborLibrary>> = std::sync::OnceLock::new();
    L.get_or_init(|| cook_all_with(None, 8).expect("arbor cook"))
}

/// `cargo test -p eo-props --lib arbor::tests::report -- --ignored --nocapture`: every form's
/// triangles, cards, cover and size.
#[test]
#[ignore]
fn report() {
    eprintln!("{}", forms().report());
}

#[test]
fn a_form_is_the_same_every_time() {
    let a = build_forms(Taxon::NzChristmasTree, 1).unwrap();
    let b = build_forms(Taxon::NzChristmasTree, 1).unwrap();
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.mesh.positions, y.mesh.positions);
        assert_eq!(x.mesh.indices, y.mesh.indices);
        assert_eq!(x.mesh.colors, y.mesh.colors);
    }
}

#[test]
fn cook_round_trips() {
    let lib = forms();
    let back = cook::roundtrip(lib).unwrap();
    for (a, b) in lib.forms.iter().flatten().zip(back.iter().flatten()) {
        assert_eq!(a.mesh.positions, b.mesh.positions);
        assert_eq!(a.mesh.indices, b.mesh.indices);
        assert_eq!(a.mesh.uvs, b.mesh.uvs);
        assert_eq!(a.mesh.part, b.mesh.part);
        assert_eq!((a.taxon, a.variant, a.level, a.cards), (b.taxon, b.variant, b.level, b.cards));
    }
}

/// The cook's format 2 carries every mesh field and the side channels back exactly.
#[test]
fn cook_round_trips_every_field_and_the_side_channels() {
    let lib = forms();
    let back = cook::roundtrip(lib).unwrap();
    for (a, b) in lib.forms.iter().flatten().zip(back.iter().flatten()) {
        assert_eq!(a.mesh.normals, b.mesh.normals);
        assert_eq!(a.mesh.colors, b.mesh.colors);
        assert_eq!(a.side, b.side);
        assert_eq!(a.side.len(), a.mesh.positions.len());
        assert_eq!((a.mesh.user.seed, a.mesh.user.wood_vertex_count, a.mesh.user.wood_triangles, a.mesh.user.leaf_triangles), (b.mesh.user.seed, b.mesh.user.wood_vertex_count, b.mesh.user.wood_triangles, b.mesh.user.leaf_triangles));
        assert_eq!((a.crown_width_m, a.height_m, a.cover, a.leaf_scale), (b.crown_width_m, b.height_m, b.cover, b.leaf_scale));
    }
}

/// A cook switch whose package has not landed is carried but inert: asked for, it changes
/// neither the forms nor the cook's key (so off and on read one cache).
#[test]
fn a_switch_not_yet_built_changes_neither_the_cook_nor_its_key() {
    // (the wave-1 packages' switches; `--arbor2` is built and live: tests_arbor2.rs)
    // (`--arbor-fit` is built and live, with `--arbor2`: tests_fit.rs)
    let every = CookFlags { crown_v2: true, crown_bake: true, trunk_base: true, cards_v2: true, arbor2: false, arbor_fit: false };
    let live = CookFlags::LIVE;
    let inert = CookFlags { crown_v2: !live.crown_v2, crown_bake: !live.crown_bake, trunk_base: !live.trunk_base, cards_v2: !live.cards_v2, arbor2: false, arbor_fit: false };
    let live = CookFlags { arbor2: false, arbor_fit: false, ..live };
    assert_eq!(inert.effective(), CookFlags::OFF, "only the built switches reach the cook");
    assert_eq!(cook::cache_key(inert.effective()), cook::cache_key(CookFlags::OFF));
    assert_eq!(every.effective(), live);
    if live == CookFlags::OFF {
        let (a, b) = (build_forms_with(Taxon::BrisbaneBox, 3, &every.effective()).unwrap(), build_forms_with(Taxon::BrisbaneBox, 3, &CookFlags::OFF).unwrap());
        for (x, y) in a.iter().zip(&b) {
            assert_eq!((&x.mesh.positions, &x.mesh.normals, &x.mesh.colors, &x.mesh.uvs, &x.mesh.part, &x.mesh.indices), (&y.mesh.positions, &y.mesh.normals, &y.mesh.colors, &y.mesh.uvs, &y.mesh.part, &y.mesh.indices));
            assert_eq!(x.side, y.side);
        }
    }
}

/// `EO_ARBOR_OBJ=<dir> cargo test -p eo-props --lib arbor::tests::dump_obj -- --ignored`: every
/// form as an OBJ (positions, UVs, normals; `g wood` / `g leaves`) to look at outside the game.
#[test]
#[ignore]
fn dump_obj() {
    let dir = std::path::PathBuf::from(std::env::var("EO_ARBOR_OBJ").expect("EO_ARBOR_OBJ"));
    std::fs::create_dir_all(&dir).unwrap();
    for f in forms().forms.iter().flatten() {
        let m = &f.mesh;
        let mut s = String::new();
        for ((p, c), (n, uv)) in m.positions.iter().zip(&m.colors).zip(m.normals.iter().zip(&m.uvs)) {
            s += &format!("v {} {} {} {} {} {}\nvn {} {} {}\nvt {} {}\n", p[0], p[1], p[2], c[0], c[1], c[2], n[0], n[1], n[2], uv[0], uv[1]);
        }
        for part in [0u8, 1] {
            s += if part == 0 { "g wood\n" } else { "g leaves\n" };
            for t in m.indices.chunks_exact(3) {
                if m.part[t[0] as usize] == part {
                    s += &format!("f {0}/{0}/{0} {1}/{1}/{1} {2}/{2}/{2}\n", t[0] + 1, t[1] + 1, t[2] + 1);
                }
            }
        }
        std::fs::write(dir.join(format!("{}-v{}-{}.obj", species(f.taxon).key, f.variant, f.level.name())), s).unwrap();
    }
}
