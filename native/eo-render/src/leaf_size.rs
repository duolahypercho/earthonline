//! `--leaf-size` / `--no-leaf-size` (off): leaves at a leaf's size close up. The park and hill
//! trees' near meshes carry their foliage on cards over half a metre across, each with a spray of
//! leaves printed on it, so the printed leaves came out several times life size. With the switch
//! every such card is drawn as four of half the size over its own corners: the same outline and
//! cover, leaves half as large and twice as many along each side. Four times the leaf triangles of
//! the near mesh only; the farther levels are as before.

use eo_props::eztree::EzMesh;
use std::sync::OnceLock;

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--leaf-size" || s == "--no-leaf-size"
}

/// Whether this process asks for it.
pub fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--leaf-size"))
}

/// A card whose side is longer than this (m, at the tree's own size) is split.
const CARD_SIDE_M: f32 = 0.5;

/// `mesh` with its large leaf cards (two triangles on four vertices) split in four; the wood and
/// every smaller or differently built leaf are untouched.
pub(crate) fn split(mesh: &EzMesh) -> EzMesh {
    let mut out = mesh.clone();
    out.indices.clear();
    let mut i = 0;
    let t = &mesh.indices;
    while i + 3 <= t.len() {
        let mut ids: Vec<u32> = t[i..(i + 6).min(t.len())].to_vec();
        ids.sort_unstable();
        ids.dedup();
        let card = i + 6 <= t.len() && ids.len() == 4 && ids.iter().all(|&v| mesh.part[v as usize] == 1);
        let side = |a: u32, b: u32| {
            let (p, q) = (mesh.positions[a as usize], mesh.positions[b as usize]);
            (0..3).map(|k| (p[k] - q[k]) * (p[k] - q[k])).sum::<f32>().sqrt()
        };
        let small = card && (0..3).map(|k| side(t[i + k], t[i + (k + 1) % 3])).fold(f32::MAX, f32::min) <= CARD_SIDE_M;
        if !card || small {
            out.indices.extend_from_slice(&t[i..i + 3]);
            i += 3;
            continue;
        }
        let mid: [f32; 3] = std::array::from_fn(|k| ids.iter().map(|&v| mesh.positions[v as usize][k]).sum::<f32>() / 4.0);
        for &corner in &ids {
            let toward = mesh.positions[corner as usize];
            let first = out.positions.len() as u32;
            for &v in &ids {
                let v = v as usize;
                let p = mesh.positions[v];
                // half size, centred half way from the card's middle to this corner
                out.positions.push(std::array::from_fn(|k| (mid[k] + toward[k]) * 0.5 + (p[k] - mid[k]) * 0.5));
                out.normals.push(mesh.normals[v]);
                out.uvs.push(mesh.uvs[v]);
                out.colors.push(mesh.colors[v]);
                out.part.push(mesh.part[v]);
            }
            out.indices.extend(t[i..i + 6].iter().map(|v| first + ids.iter().position(|x| x == v).unwrap_or(0) as u32));
        }
        i += 6;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(side: f32) -> EzMesh {
        EzMesh {
            positions: vec![[0.0, 0.0, 0.0], [side, 0.0, 0.0], [side, side, 0.0], [0.0, side, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            colors: vec![[1.0; 3]; 4],
            part: vec![1; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
            user: Default::default(),
        }
    }

    #[test]
    fn a_large_card_becomes_four_of_half_size_and_a_small_one_stays() {
        let small = card(0.3);
        assert_eq!(split(&small).indices, small.indices);
        let big = split(&card(1.2));
        assert_eq!(big.indices.len(), 24);
        let used: Vec<[f32; 3]> = big.indices.iter().map(|&v| big.positions[v as usize]).collect();
        let span = |k: usize| used.iter().map(|p| p[k]).fold(f32::MIN, f32::max) - used.iter().map(|p| p[k]).fold(f32::MAX, f32::min);
        assert!((span(0) - 1.2).abs() < 1e-5 && (span(1) - 1.2).abs() < 1e-5, "the same outline");
        let a = big.positions[big.indices[0] as usize];
        let b = big.positions[big.indices[1] as usize];
        assert!(((b[0] - a[0]).abs() - 0.6).abs() < 1e-5, "half the size");
    }
}
