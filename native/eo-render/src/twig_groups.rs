//! `--twig-groups` / `--no-twig-groups` (off): at 5-20 m a crown read as separate flat cards. A
//! leaf card stood alone in the air, one plane with one outline. With the switch each card of a
//! tree's near mesh becomes a twig that carries leaf groups: a thin bark twig running out from
//! the crown's middle through the card's place, and four cards of half the size along it, to either
//! side and each turned about the twig its own way, so no two lie in one plane. Near meshes of the
//! park, hill and street trees only; the farther levels are as before. A card costs 8 leaf and 4
//! wood triangles on 20 vertices for 2 triangles on 4. In place of `--leaf-size` where both are on.

use eo_props::eztree::EzMesh;
use std::sync::OnceLock;

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--twig-groups" || s == "--no-twig-groups"
}

/// Whether this process asks for it.
pub fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--twig-groups"))
}

/// A card with a side shorter than this (m) stays as it is.
const SMALL_M: f32 = 0.2;
/// Where along the twig (of the card's half diagonal) each group sits, to which side, and how far
/// it is turned about the twig (radians).
const GROUPS: [(f32, f32, f32); 4] = [(-0.7, 0.22, -0.9), (-0.2, -0.3, 0.55), (0.35, 0.28, -0.35), (0.85, -0.12, 1.0)];
/// The twig's half width at its foot and tip (m).
const TWIG_M: [f32; 2] = [0.012, 0.004];

type V = [f32; 3];
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V, s: f32) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn sub(a: V, b: V) -> V {
    add(a, scale(b, -1.0))
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn unit(a: V) -> V {
    let l = dot(a, a).sqrt();
    if l > 1e-6 { scale(a, 1.0 / l) } else { [0.0, 1.0, 0.0] }
}
/// `v` turned `a` radians about the unit axis `k` (Rodrigues).
fn turn(v: V, k: V, a: f32) -> V {
    let (s, c) = a.sin_cos();
    add(add(scale(v, c), scale(cross(k, v), s)), scale(k, dot(k, v) * (1.0 - c)))
}

/// `mesh` with its leaf cards (two triangles on four vertices) carried by twigs.
pub(crate) fn group(mesh: &EzMesh) -> EzMesh {
    let Some(wood) = mesh.part.iter().position(|&p| p == 0) else { return mesh.clone() };
    let mut out = mesh.clone();
    out.indices.clear();
    let height = mesh.positions.iter().map(|p| p[1]).fold(0.0f32, f32::max);
    let t = &mesh.indices;
    let mut i = 0;
    while i + 3 <= t.len() {
        let mut ids: Vec<u32> = t[i..(i + 6).min(t.len())].to_vec();
        ids.sort_unstable();
        ids.dedup();
        let card = i + 6 <= t.len() && ids.len() == 4 && ids.iter().all(|&v| mesh.part[v as usize] == 1);
        let at = |v: u32| mesh.positions[v as usize];
        let small = card && (0..3).any(|k| {
            let d = sub(at(t[i + k]), at(t[i + (k + 1) % 3]));
            dot(d, d) < SMALL_M * SMALL_M
        });
        if !card || small {
            out.indices.extend_from_slice(&t[i..i + 3]);
            i += 3;
            continue;
        }
        let mid = scale(ids.iter().fold([0.0; 3], |s, &v| add(s, at(v))), 0.25);
        let half = ids.iter().map(|&v| dot(sub(at(v), mid), sub(at(v), mid))).fold(0.0f32, f32::max).sqrt();
        // out from the crown's middle, rising
        let along = unit(add(unit(sub(mid, [0.0, height * 0.55, 0.0])), [0.0, 0.35, 0.0]));
        let side = unit(cross(along, [0.0, 1.0, 0.0]));
        let side = if dot(side, side) < 0.5 { [1.0, 0.0, 0.0] } else { side };
        for &(t_at, t_side, angle) in &GROUPS {
            let centre = add(mid, add(scale(along, t_at * half), scale(side, t_side * half)));
            let first = out.positions.len() as u32;
            for &v in &ids {
                let v = v as usize;
                out.positions.push(add(centre, scale(turn(sub(mesh.positions[v], mid), along, angle), 0.5)));
                out.normals.push(turn(mesh.normals[v], along, angle));
                out.uvs.push(mesh.uvs[v]);
                out.colors.push(mesh.colors[v]);
                out.part.push(1);
            }
            out.indices.extend(t[i..i + 6].iter().map(|v| first + ids.iter().position(|x| x == v).unwrap_or(0) as u32));
        }
        // the twig: one thin strip from behind the card to its tip, seen from both sides
        let (foot, tip) = (add(mid, scale(along, -1.1 * half)), add(mid, scale(along, 0.8 * half)));
        let first = out.positions.len() as u32;
        for (p, w) in [(foot, TWIG_M[0]), (tip, TWIG_M[1])] {
            for s in [-w, w] {
                out.positions.push(add(p, scale(side, s)));
                out.normals.push(unit(cross(side, along)));
                out.uvs.push(mesh.uvs[wood]);
                out.colors.push(mesh.colors[wood]);
                out.part.push(0);
            }
        }
        out.indices.extend([0, 1, 3, 0, 3, 2, 0, 3, 1, 0, 2, 3].map(|v| first + v));
        i += 6;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_becomes_a_twig_with_four_groups_out_of_one_plane() {
        let m = EzMesh {
            positions: vec![[1.0, 4.0, 0.0], [1.6, 4.0, 0.0], [1.6, 4.6, 0.0], [1.0, 4.6, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 6.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 7],
            uvs: vec![[0.0, 0.0]; 7],
            colors: vec![[1.0; 3]; 7],
            part: vec![1, 1, 1, 1, 0, 0, 0],
            indices: vec![0, 1, 2, 0, 2, 3, 4, 5, 6],
            user: Default::default(),
        };
        let g = group(&m);
        assert_eq!(g.indices.len() / 3, 8 + 4 + 1, "four groups, a twig, the trunk");
        assert_eq!(g.positions.len(), 7 + 20);
        let normals: Vec<[f32; 3]> = (0..4).map(|k| g.normals[7 + 4 * k]).collect();
        assert!((0..4).all(|a| (a + 1..4).all(|b| dot(normals[a], normals[b]) < 0.99)), "{normals:?}");
        assert!(g.positions.iter().skip(7).all(|p| sub(*p, [1.3, 4.3, 0.0]).iter().all(|d| d.abs() < 0.7)), "about the card's place");
    }

    #[test]
    fn a_card_becomes_cost_of_the_park_trees() {
        for id in ["coastal-oak", "coastal-pine", "coastal-cypress", "coastal-gum"] {
            let m = eo_props::eztree::build_ez_tree(id, "near", 0).unwrap();
            let g = group(&m);
            eprintln!("COST {id}: {} -> {} triangles, {} -> {} vertices", m.indices.len() / 3, g.indices.len() / 3, m.positions.len(), g.positions.len());
        }
    }
}
