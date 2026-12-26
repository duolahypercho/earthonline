use super::*;
use crate::impostor_bake::{Leaves, Source};

#[test]
fn every_coastal_model_has_a_leafy_form_of_its_own_size() {
    let (m, d) = (meshes().unwrap(), dims().unwrap());
    assert_eq!((m.len(), d.len()), (COASTAL_TREES.len(), COASTAL_TREES.len()));
    for (k, id) in COASTAL_TREES.iter().enumerate() {
        let (h, r) = FAR_TREE_SIZE[k];
        assert!(m[k].part.iter().any(|p| *p != 0), "{id}: no leaves");
        // the mesh is the near tier's: as tall as the species' table says, its sprigs past the visible crown
        assert!((d[k][0] / h - 1.0).abs() < 0.15, "{id}: top {} of {h}", d[k][0]);
        assert!(d[k][1] >= 0.8 * r && d[k][1] < 2.5 * r, "{id}: reach {} of crown {r}", d[k][1]);
    }
}

#[test]
fn the_species_leaf_tint_is_in_the_form_and_the_bark_is_left_alone() {
    let plain = crate::park_tree_mesh::single(COASTAL_TREES[2], "distant").unwrap();
    let tinted = &meshes().unwrap()[2];
    for (k, part) in plain.part.iter().enumerate() {
        let c = plain.colors.get(k).copied().unwrap_or([1.0; 3]);
        let want = if *part != 0 { std::array::from_fn(|i| c[i] * TREE_LEAF_TINT[2][i]) } else { c };
        assert_eq!(tinted.colors[k], want);
    }
}

#[test]
fn the_switch_adds_layers_between_the_street_and_the_arbor_forms() {
    let off = Layout { street: 12, coastal: 0, arbor: 96, photoreal: true, geometry: 5 };
    let on = Layout { coastal: 17, ..off };
    assert_eq!(on.count(), off.count() + 17);
    assert_eq!((on.street(11), on.street(12)), (Some(11), None));
    assert_eq!((off.arbor(0), on.arbor(0), on.arbor(96)), (Some(12), Some(29), None));
    assert_eq!(first_layer(), eo_props::eztree::street_tree_species().ok().map(|s| s.len() as u32));
}

#[test]
fn the_picture_begins_where_the_mesh_ends() {
    use crate::props_lib2::vegetation_models::{THIN, V_TREES};
    let [a, b] = band();
    assert!((a - 0.88 * b).abs() < 1e-3);
    assert!(THIN[..V_TREES as usize].iter().all(|t| t.1 == b), "one draw distance for every coastal tree");
}

#[test]
fn a_form_keeps_its_crowns_share_of_the_view() {
    // the bake against the mesh itself is impostor_bake.rs's test; here a leaf that is all there
    let leaf = crate::impostor_bake::Image::new(1, 1, &[255; 4]);
    for (k, m) in meshes().unwrap().iter().enumerate().take(3) {
        let src = Source { mesh: m, leaves: Leaves::Own { leaf: &leaf, bark: &leaf }, transmission: 1.0, flags: FLAG_PARK };
        let (info, albedo, _) = crate::impostor_bake::bake_form_rgba(&src, &leaf, 0.42);
        assert_eq!(info.flags, FLAG_PARK);
        assert_eq!([info.top, info.reach], dims().unwrap()[k]);
        let covered = albedo[0].chunks_exact(4).filter(|p| p[3] >= 128).count() as f32 / (albedo[0].len() / 4) as f32;
        assert!((0.05..0.8).contains(&covered), "{}: {covered}", COASTAL_TREES[k]);
    }
}

#[test]
fn a_park_tree_casts_into_the_far_sun_map() {
    // tree_impostors_shadow.wgsl draws the tagged trees with a height, the cards never
    let t = picture(2, [10.0, 20.0, 30.0], 0.4, [1.1, 0.9, 1.1], 1.0, 0).unwrap();
    assert!(t.species & SPECIES_IMPOSTOR != 0 && t.height > 0.0);
    assert_eq!((t.species >> IMPOSTOR_SHIFT) & 0xfff, first_layer().unwrap() + 2);
    assert!(picture(COASTAL_TREES.len() as u8, [0.0; 3], 0.0, [1.0; 3], 0.5, 0).is_none());
}
