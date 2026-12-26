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

#[test]
fn what_found_no_room_is_named() {
    let picks = [pick(3, 10, 11, 12, 200.0), pick(1, 20, 21, NONE, 200.0), pick(2, 30, 30, 32, 200.0)];
    let all = left_out(picks.iter(), |_| true);
    assert_eq!(all, LeftOut::default());
    assert!(all.to_string().ends_with("no tree is left with its stand-in"));
    let some = left_out(picks.iter(), |m| [10, 11, 32].contains(&m));
    assert_eq!(some, LeftOut { trees: [2, 2, 1], bare: vec![1] });
    assert!(some.to_string().contains("1 TREES HAVE NO LEAVES") && some.to_string().contains("[1]"));
}

/// The tree library of the last game started here (`EO_PROP_LIBRARY` names another), None on a
/// machine that has cooked none.
fn games_library() -> Option<crate::props_lib::PropLibrary> {
    let named = std::env::var_os("EO_PROP_LIBRARY").map(std::path::PathBuf::from);
    let last = || {
        let dir = std::path::Path::new(&std::env::var_os("HOME")?).join("Library/Caches/earth-online-cache/props");
        let cooked = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "eopl"));
        cooked.max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok())
    };
    let path = named.or_else(last)?;
    println!("{}", path.display());
    crate::props_lib::PropLibrary::read_cache(&path).inspect_err(|e| println!("skipped, not of this version: {e:#}")).ok()
}

/// The first hit of the ray in `m` past `from`, among the texels that stop the sun.
fn leaf_hit(m: &crate::rt_leaf::RtLeafModel, masks: &[crate::rt_leaf::RtLeafMask], test: f32, o: glam::Vec3, d: glam::Vec3, from: f32) -> f32 {
    let mut first = f32::MAX;
    for part in &m.parts {
        for t in part.indices.chunks_exact(3) {
            let v = [t[0], t[1], t[2]].map(|i| &m.vertices[i as usize]);
            let [a, b, c] = v.map(|v| glam::Vec3::from(v.pos));
            let (e1, e2) = (b - a, c - a);
            let p = d.cross(e2);
            let det = e1.dot(p);
            if det.abs() < 1e-12 {
                continue;
            }
            let s = o - a;
            let u = s.dot(p) / det;
            let q = s.cross(e1);
            let w = d.dot(q) / det;
            let at = e2.dot(q) / det;
            if u < 0.0 || w < 0.0 || u + w > 1.0 || at <= from || at >= first {
                continue;
            }
            let uv = uv_at(v.map(|v| v.uv), u, w);
            if part.mask == MASK_OPAQUE || crate::rt_leaf::mask_alpha(&masks[part.mask as usize], uv) >= test {
                first = at;
            }
        }
    }
    first
}

fn uv_at(uv: [u32; 3], u: f32, w: f32) -> [f32; 2] {
    let [a, b, c] = uv.map(|x| [(x & 0xffff) as f32 / 65535.0, (x >> 16) as f32 / 65535.0]);
    std::array::from_fn(|k| a[k] * (1.0 - u - w) + b[k] * u + c[k] * w)
}

/// Points on the leaves of a mesh, spread by area, only where a texel is leaf.
fn leaf_points(m: &crate::rt_leaf::RtLeafModel, masks: &[crate::rt_leaf::RtLeafMask], test: f32, n: usize) -> Vec<glam::Vec3> {
    let tris: Vec<(u32, [u32; 3])> = m.parts.iter().filter(|p| p.mask != MASK_OPAQUE).flat_map(|p| p.indices.chunks_exact(3).map(|t| (p.mask, [t[0], t[1], t[2]]))).collect();
    let at = |t: [u32; 3]| t.map(|i| glam::Vec3::from(m.vertices[i as usize].pos));
    let sums: Vec<f32> = tris.iter().scan(0.0, |s, t| { let [a, b, c] = at(t.1); *s += (b - a).cross(c - a).length(); Some(*s) }).collect();
    let mut out = Vec::new();
    for i in 0..n * 20 {
        if out.len() == n || tris.is_empty() {
            break;
        }
        let [r, mut u, mut w] = [0.819_172_5f32, 0.671_043_6, 0.549_700_5].map(|k| (0.5 + k * i as f32).fract());
        if u + w > 1.0 {
            (u, w) = (1.0 - u, 1.0 - w);
        }
        let (mask, t) = tris[sums.partition_point(|s| *s < r * sums[sums.len() - 1]).min(tris.len() - 1)];
        if crate::rt_leaf::mask_alpha(&masks[mask as usize], uv_at(t.map(|i| m.vertices[i as usize].uv), u, w)) >= test {
            let [a, b, c] = at(t);
            out.push(a + (b - a) * u + (c - a) * w);
        }
    }
    out
}

/// Within a close mesh's reach the camera draws one mesh and the shadow ray meets another. Of the
/// drawn leaves' points, how many have a leaf of their own tree's traced mesh within 5 cm toward
/// the sun, and how many are left in its shade by the shadow ray's rule: none nearer than
/// `RT_LEAF_SELF_M`. Traced as its own close mesh (without the switch) and as the one past it.
#[test]
fn a_drawn_close_leaf_is_not_under_its_own_traced_leaf() {
    let self_m = 0.15f32;
    assert!(crate::rt_scene::SCENE_WGSL.contains("const RT_LEAF_SELF_M: f32 = 0.15;") && crate::rt_scene::SCENE_WGSL.contains("c.t >= RT_LEAF_SELF_M && rt_leaf_card_blocks("));
    let Some(lib) = games_library() else { return };
    let [was, now] = [false, true].map(|every| crate::shade_fix::with_enabled(true, || build_for(&lib, None, every)));
    let closer: Vec<(&RtLeafPick, &RtLeafPick)> = was.picks.iter().zip(&now.picks).filter(|(a, b)| a.close != b.close).collect();
    println!("{} of {} trees have a close mesh only the camera draws", closer.len(), was.picks.len());
    let model = |l: &'_ RtLeafLibrary, mesh: u32| l.models.iter().find(|m| m.mesh == mesh).cloned();
    let mut shade = [0.0f32; 2];
    let trees: Vec<_> = closer.iter().step_by((closer.len() / 5).max(1)).take(5).collect();
    for (a, b) in &trees {
        assert_eq!(a.model_id, b.model_id);
        let (Some(drawn), Some(past)) = (model(&was, a.close), model(&now, b.close)) else { continue };
        let points = leaf_points(&drawn, &was.masks, was.alpha_test, 300);
        for (deg, turn) in [(55.0f32, 0.6f32), (25.0, 2.5)] {
            let (s, c) = deg.to_radians().sin_cos();
            let sun = glam::Vec3::new(c * turn.cos(), s, c * turn.sin());
            let share = |m, masks: &[_], from: f32, to: f32| points.iter().filter(|o| leaf_hit(m, masks, was.alpha_test, **o, sun, from) < to).count() as f32 / points.len().max(1) as f32;
            let near = [share(&drawn, &was.masks, 1e-4, 0.05), share(&past, &now.masks, 1e-4, 0.05)];
            let dark = [share(&drawn, &was.masks, self_m, f32::MAX), share(&past, &now.masks, self_m, f32::MAX)];
            shade = [shade[0] + dark[0], shade[1] + dark[1]];
            println!(
                "model {}: close {} triangles, past it {}; {} points, sun at {deg} degrees: a leaf within 5 cm {:.1} % before, {:.1} % after, counted by the ray 0 and 0; in the crown's own shade {:.1} % before, {:.1} % after",
                a.model_id, drawn.parts.iter().map(|p| p.indices.len() / 3).sum::<usize>(), past.parts.iter().map(|p| p.indices.len() / 3).sum::<usize>(),
                points.len(), 100.0 * near[0], 100.0 * near[1], 100.0 * dark[0], 100.0 * dark[1]
            );
        }
    }
    let n = (2 * trees.len()).max(1) as f32;
    println!("in the crown's own shade, all: {:.1} % before, {:.1} % after", 100.0 * shade[0] / n, 100.0 * shade[1] / n);
}

/// The game's own tree library with and without the switch. A species whose leaves find no room
/// fails here: its trees would be mirrored as their green stand-in.
#[test]
fn no_tree_of_the_games_library_is_left_without_leaves() {
    let Some(lib) = games_library() else { return };
    let (mut bare, mut balls) = ([0; 2], 0);
    for (k, every) in [false, true].into_iter().enumerate() {
        let t = std::time::Instant::now();
        let mut leaves = crate::shade_fix::with_enabled(true, || build_for(&lib, None, every));
        let ms = t.elapsed().as_millis();
        let (held, used) = stored(&leaves);
        if every {
            println!("{}", left_out(leaves.picks.iter(), |m| held.contains(&m)));
            leaves.picks.iter_mut().for_each(|p| settle(p, |m| held.contains(&m)));
        }
        bare[k] = leaves.picks.iter().filter(|p| !held.contains(&p.near)).count();
        let gone = leaves.picks.iter().filter(|p| ![p.near, p.far, p.close].iter().any(|m| held.contains(m))).count();
        balls = gone;
        println!(
            "every {every}: {} meshes, {} in; {} trees, {} without a near mesh, {gone} without any leaf; {} masks of {:?}; parts, vertices, indices, mask words {used:?}; library {} MiB, built in {ms} ms",
            leaves.models.len(), held.len(), leaves.picks.len(), bare[k], leaves.masks.len(),
            leaves.masks.iter().map(|m| m.res).collect::<Vec<_>>(), (leaves.vertices() * 16 + leaves.indices() * 4) >> 20,
        );
    }
    assert_eq!((bare[1], balls), (0, 0), "trees without a near mesh, trees left with the stand-in alone");
}
