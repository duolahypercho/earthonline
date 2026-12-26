//! `--crown-rim` / `--no-crown-rim` (off): the park and hill trees' crowns open at their edges. Every
//! crown drew as a solid shape with a cut outline: cards as dense at the rim as inside. With the
//! switch leaf cards are left out toward the rim of the crown and in a few gaps between its
//! masses, so sky shows through, single sprigs stand out past the edge and the inside stays full
//! (no bare trunk). By kind: a Monterey cypress stays dense, its gaps flat so the foliage lies in
//! layers; a gum is open with its leaves in tufts; a pine is open below; other broadleaves in
//! between. What is left out is decided by where the card is in the tree, so the near, middle and
//! far meshes (and the pictures baked from them) open in the same places.
//!
//! The mesh library's cache key takes the switch; without it every mesh is as before.

use eo_props::eztree::EzMesh;
use std::sync::OnceLock;

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--crown-rim" || s == "--no-crown-rim"
}

/// Whether this process asks for it.
pub fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--crown-rim"))
}

/// How one kind's crown opens.
#[derive(Clone, Copy)]
struct Habit {
    /// The share of cards kept at the very rim.
    rim: f32,
    /// The share of the inside kept.
    core: f32,
    /// The share of the gap noise that is a gap.
    gaps: f32,
    /// The gap noise's cell, m, across and up.
    cell: [f32; 2],
    /// The share kept below two fifths of the crown's height.
    low: f32,
}

/// JUDGED from the species' habits as photographed in San Francisco's parks.
fn habit(species: &str) -> Habit {
    if species.contains("cypress") {
        Habit { rim: 0.6, core: 1.0, gaps: 0.22, cell: [3.0, 0.9], low: 1.0 }
    } else if species.contains("gum") || species.contains("eucalypt") {
        Habit { rim: 0.35, core: 0.75, gaps: 0.34, cell: [1.3, 1.7], low: 0.85 }
    } else if species.contains("pine") {
        Habit { rim: 0.45, core: 0.95, gaps: 0.24, cell: [1.8, 1.0], low: 0.55 }
    } else {
        Habit { rim: 0.45, core: 1.0, gaps: 0.2, cell: [1.5, 1.3], low: 0.95 }
    }
}

/// Uniform in [0, 1) from a lattice point.
fn unit(x: i32, y: i32, z: i32, salt: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ (z as u32).wrapping_mul(0xcb1a_b31f) ^ salt.wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Smooth noise in [0, 1) over lattice coordinates.
fn noise(p: [f32; 3]) -> f32 {
    let i = p.map(|v| v.floor() as i32);
    let f = p.map(|v| v - v.floor());
    let u = f.map(|v| v * v * (3.0 - 2.0 * v));
    let at = |dx: i32, dy: i32, dz: i32| unit(i[0] + dx, i[1] + dy, i[2] + dz, 7);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    mix(
        mix(mix(at(0, 0, 0), at(1, 0, 0), u[0]), mix(at(0, 1, 0), at(1, 1, 0), u[0]), u[1]),
        mix(mix(at(0, 0, 1), at(1, 0, 1), u[0]), mix(at(0, 1, 1), at(1, 1, 1), u[0]), u[1]),
        u[2],
    )
}

/// `mesh` with its crown opened as `species` grows; the wood is untouched.
pub(crate) fn open(mesh: &EzMesh, species: &str) -> EzMesh {
    let h = habit(species);
    // the leaf cards: leaf triangles joined by shared vertices
    let mut root: Vec<u32> = (0..mesh.positions.len() as u32).collect();
    fn find(root: &mut [u32], mut v: u32) -> u32 {
        while root[v as usize] != v {
            root[v as usize] = root[root[v as usize] as usize];
            v = root[v as usize];
        }
        v
    }
    let leafy = |t: &[u32]| mesh.part[t[0] as usize] == 1;
    for t in mesh.indices.chunks_exact(3).filter(|t| leafy(t)) {
        let a = find(&mut root, t[0]);
        for &v in &t[1..] {
            let b = find(&mut root, v);
            root[b as usize] = a;
        }
    }
    let mut cards = std::collections::HashMap::<u32, ([f32; 3], u32)>::new();
    for t in mesh.indices.chunks_exact(3).filter(|t| leafy(t)) {
        let card = cards.entry(find(&mut root, t[0])).or_insert(([0.0; 3], 0));
        for &v in t {
            let p = mesh.positions[v as usize];
            card.0 = [card.0[0] + p[0], card.0[1] + p[1], card.0[2] + p[2]];
            card.1 += 1;
        }
    }
    for c in cards.values_mut() {
        c.0 = c.0.map(|v| v / c.1 as f32);
    }
    if cards.len() < 12 {
        return mesh.clone();
    }
    // the crown's reach at each of ten heights (the trunk stands at x = z = 0)
    let (lo, hi) = cards.values().fold((f32::MAX, f32::MIN), |(l, u), c| (l.min(c.0[1]), u.max(c.0[1])));
    let tall = (hi - lo).max(0.1);
    let band = |y: f32| (((y - lo) / tall * 10.0) as usize).min(9);
    let mut reach = [0.1f32; 10];
    for c in cards.values() {
        let b = band(c.0[1]);
        reach[b] = reach[b].max(c.0[0].hypot(c.0[2]));
    }
    let widest = reach.iter().copied().fold(0.1, f32::max);
    let keep = |c: [f32; 3]| -> bool {
        let up = (c[1] - lo) / tall;
        // how near the edge: out to this height's reach, or near the crown's top
        let out = (c[0].hypot(c[2]) / reach[band(c[1])].max(0.45 * widest)).min(1.0);
        let edge = out.max((up - 0.75) * 4.0).clamp(0.0, 1.0);
        let fall = ((edge - 0.45) / 0.55).clamp(0.0, 1.0);
        let mut p = h.core + (h.rim - h.core) * fall;
        if up < 0.4 {
            p *= h.low;
        }
        // a gap between the masses, never through the heart of the crown
        let gap = noise([c[0] / h.cell[0], c[1] / h.cell[1], c[2] / h.cell[0]]);
        if out > 0.3 && gap < h.gaps + 0.12 {
            return false;
        }
        // (a card's own number, from where it is: 0.25 m cells)
        unit((c[0] * 4.0).floor() as i32, (c[1] * 4.0).floor() as i32, (c[2] * 4.0).floor() as i32, 11) < p
    };
    let kept: std::collections::HashSet<u32> = cards.iter().filter(|(_, c)| keep(c.0)).map(|(&k, _)| k).collect();
    let mut out = mesh.clone();
    out.indices = mesh
        .indices
        .chunks_exact(3)
        .filter(|t| !leafy(t) || kept.contains(&find(&mut root, t[0])))
        .flatten()
        .copied()
        .collect();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ball of 4,000 one-triangle leaf cards 8 m across, its trunk one wood triangle.
    fn ball() -> EzMesh {
        let mut m = EzMesh { positions: vec![], normals: vec![], uvs: vec![], colors: vec![], part: vec![], indices: vec![], user: Default::default() };
        let mut add = |p: [f32; 3], part: u8, m: &mut EzMesh| {
            for d in [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0]] {
                m.indices.push(m.positions.len() as u32);
                m.positions.push([p[0] + d[0], p[1] + d[1], p[2] + d[2]]);
                m.part.push(part);
            }
        };
        add([0.0, 1.0, 0.0], 0, &mut m);
        let mut k = 0;
        while (m.indices.len() / 3) < 4001 {
            let q = [unit(k, 0, 0, 1), unit(k, 1, 0, 2), unit(k, 2, 0, 3)].map(|v| v * 8.0 - 4.0);
            k += 1;
            if q[0] * q[0] + q[1] * q[1] + q[2] * q[2] <= 16.0 {
                add([q[0], q[1] + 8.0, q[2]], 1, &mut m);
            }
        }
        m
    }

    #[test]
    fn the_rim_opens_more_than_the_heart_and_each_kind_in_its_own_way() {
        let m = ball();
        let count = |m: &EzMesh, inner: bool| m.indices.chunks_exact(3).filter(|t| m.part[t[0] as usize] == 1 && (m.positions[t[0] as usize][0].hypot(m.positions[t[0] as usize][2]) < 1.2) == inner).count() as f32;
        let oak = open(&m, "coastal-oak");
        let (heart, rim) = (count(&oak, true) / count(&m, true), count(&oak, false) / count(&m, false));
        assert!(heart > 0.8 && rim < heart - 0.2 && rim > 0.3, "{heart} {rim}");
        let all = |s: &str| count(&open(&m, s), false) + count(&open(&m, s), true);
        assert!(all("coastal-gum") < all("coastal-oak") && all("coastal-cypress") > all("coastal-gum"));
        assert_eq!(oak.indices[..3], m.indices[..3], "the wood stays");
        assert_eq!(open(&m, "coastal-oak").indices, oak.indices, "the same every time");
    }
}
