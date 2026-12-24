use super::*;
use crate::rt_leaf::{MASK_OPAQUE, RtLeafLibrary, build_for};
use crate::rt_scene::{LEAF_GEO_CAP, LEAF_IDX_CAP, LEAF_MASK_CAP, LEAF_VERT_CAP};
use std::collections::HashSet;

fn pick(id: u32, near: u32, far: u32, close: u32, level1_m: f32) -> RtLeafPick {
    RtLeafPick { model_id: id, near, far, close, close_m: 12.0, level1_m, center: [0.0; 3], radius: 4.0 }
}

#[test]
fn it_is_off_until_named_and_the_last_switch_wins() {
    let a = |s: &[&str]| requested(s.iter());
    assert!(!a(&["eo-app"]) && a(&["--leaves-for-every-tree"]));
    assert!(!a(&["--leaves-for-every-tree", "--no-leaves-for-every-tree"]) && a(&["--no-leaves-for-every-tree", "--leaves-for-every-tree"]));
}

/// Off is the order the store always had: tree by tree. On, no tree's far or close mesh comes
/// before another's near one, and a far mesh no traced prop is far enough for comes last.
#[test]
fn every_near_mesh_goes_in_before_any_close_one() {
    let asked = [(pick(1, 10, 11, 12, 200.0), Twin::Cards), (pick(2, 20, 21, 22, 10.0), Twin::Whole), (pick(3, 30, 31, NONE, 200.0), Twin::Cards)];
    let ids = |every| order(&asked, every).into_iter().map(|(m, _)| m).collect::<Vec<_>>();
    assert_eq!(ids(false), [10, 11, 12, 20, 21, 22, 30, 31, NONE]);
    assert_eq!(ids(true), [10, 20, 30, 21, 12, 22, NONE, 11, 31]);
    for (mesh, kind) in order(&asked, true) {
        assert_eq!(kind == Twin::Whole, (20..23).contains(&mesh), "mesh {mesh} is cut as its own tree's");
    }
}

#[test]
fn a_mesh_without_room_is_answered_by_the_trees_next_best() {
    let settled = |has: &[u32]| {
        let mut p = pick(1, 10, 11, 12, 200.0);
        settle(&mut p, |m| has.contains(&m));
        [p.near, p.far, p.close]
    };
    assert_eq!(settled(&[10, 11, 12]), [10, 11, 12]);
    assert_eq!(settled(&[10, 12]), [10, 10, 12]);
    assert_eq!(settled(&[10]), [10, 10, 10]);
    assert_eq!(settled(&[11]), [11, 11, 11]);
    assert_eq!(settled(&[]), [10, 11, 12], "nothing in the store: left as it was");
    let mut p = pick(1, 10, 11, NONE, 200.0);
    settle(&mut p, |m| m == 10);
    assert_eq!([p.near, p.far, p.close], [10, 10, NONE], "a tree without a close mesh gets none");
}

#[test]
fn a_close_mesh_only_the_camera_draws_is_traced_as_the_one_past_it() {
    let mut m = GpuPropModel { meshes: [5, 6, 7, 8], lod: [70.0, 200.0, 12.0, 360.0], ..Default::default() };
    assert_eq!([close_mesh(&m, false), close_mesh(&m, true)], [8, 8], "the shadow map casts it: kept");
    m.cast[3] = 1;
    assert_eq!([close_mesh(&m, false), close_mesh(&m, true)], [8, 5]);
    m.lod[2] = 0.0;
    assert_eq!([close_mesh(&m, false), close_mesh(&m, true)], [NONE; 2]);
}

/// What `RtScene::set_leaf_library` finds room for: the meshes, and the parts, vertices, indices
/// and mask words taken. A mesh whose mask found no room is left out too.
fn stored(lib: &RtLeafLibrary) -> (HashSet<u32>, [usize; 4]) {
    let (mut used, mut held) = ([0; 4], HashSet::new());
    let has_room: Vec<bool> = lib
        .masks
        .iter()
        .map(|m| {
            let words = m.alpha.len().div_ceil(4);
            let fits = used[3] + words <= LEAF_MASK_CAP;
            used[3] += if fits { words } else { 0 };
            fits
        })
        .collect();
    for m in &lib.models {
        if m.parts.iter().any(|p| p.mask != MASK_OPAQUE && !has_room[p.mask as usize]) {
            continue;
        }
        let need = [m.parts.len(), m.vertices.len(), m.parts.iter().map(|p| p.indices.len()).sum(), 0];
        let next: [usize; 4] = std::array::from_fn(|i| used[i] + need[i]);
        if next.iter().zip([LEAF_GEO_CAP, LEAF_VERT_CAP, LEAF_IDX_CAP, LEAF_MASK_CAP]).all(|(n, cap)| *n <= cap) {
            used = next;
            held.insert(m.mesh);
        }
    }
    (held, used)
}

/// The game's own tree library (`EO_PROP_LIBRARY`, an .eopl of its cache) with and without the switch.
#[test]
#[ignore = "reads a cooked prop library of 1 GB: EO_PROP_LIBRARY=<file> ... --ignored --nocapture"]
fn no_tree_of_the_games_library_is_left_without_leaves() {
    let path = std::env::var("EO_PROP_LIBRARY").expect("EO_PROP_LIBRARY: a cooked .eopl");
    let lib = crate::props_lib::PropLibrary::read_cache(std::path::Path::new(&path)).unwrap();
    let mut bare = [0; 2];
    for (k, every) in [false, true].into_iter().enumerate() {
        let t = std::time::Instant::now();
        let mut leaves = crate::shade_fix::with_enabled(true, || build_for(&lib, None, every));
        let ms = t.elapsed().as_millis();
        let (held, used) = stored(&leaves);
        if every {
            leaves.picks.iter_mut().for_each(|p| settle(p, |m| held.contains(&m)));
        }
        bare[k] = leaves.picks.iter().filter(|p| !held.contains(&p.near)).count();
        let gone = leaves.picks.iter().filter(|p| ![p.near, p.far, p.close].iter().any(|m| held.contains(m))).count();
        println!(
            "every {every}: {} meshes, {} in; {} trees, {} without a near mesh, {gone} without any leaf; {} masks of {:?}; parts, vertices, indices, mask words {used:?}; library {} MiB, built in {ms} ms",
            leaves.models.len(), held.len(), leaves.picks.len(), bare[k], leaves.masks.len(),
            leaves.masks.iter().map(|m| m.res).collect::<Vec<_>>(), (leaves.vertices() * 16 + leaves.indices() * 4) >> 20,
        );
    }
    assert!(bare[0] > 0 && bare[1] == 0, "{bare:?}");
}
