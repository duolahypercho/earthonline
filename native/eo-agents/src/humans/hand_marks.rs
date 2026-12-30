//! The player's own hands seen near (the wheel): where on them the nails, their edges, the
//! folds at the joints and the knuckles are, from the mesh and its weights. Each vertex carries
//! two amounts 0..1 as its place inside its own colour swatch (the swatch is one colour, so the
//! place changes nothing elsewhere), and the seated-skin shader reads them back
//! (agents_draw.wgsl `ag_dg_hand`). No other person has it. To drop: this file and its three
//! lines in humans.rs.

use super::{Mesh, Paint, Shape};
use glam::Vec3;
use std::collections::HashMap;

/// The swatches' row in the atlas, used by nothing else: the shader knows these hands by it.
pub(super) const ROW: u32 = 128;
/// The nail plate's roughness, of 255.
pub(super) const NAIL_ROUGH: u8 = 91;

pub(super) struct Mark {
    pub nail: bool,
    /// Nail: unused and how near its edge. Skin: how deep in a fold, how much on a knuckle.
    pub at: [f32; 2],
}

/// `groups` names each vertex's swatch: the hands' runs on up the wrist, and all of it moves.
pub(super) fn of(m: &Mesh, normals: &[Vec3], s: &Shape, groups: &[usize]) -> HashMap<usize, Mark> {
    let mut out = HashMap::new();
    if s.index != 0 || s.body.is_none() || s.closeup || s.detail >= 2 {
        return out;
    }
    let nail = |i: usize| m.points[i].part == "hands" && matches!(m.points[i].paint, Paint::Skin(g) if g > 1.05);
    // a nail's plate is its own open sheet: its edge is where one triangle only holds a side
    let mut sides: HashMap<(usize, usize), u32> = HashMap::new();
    for t in m.indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
            if nail(a) && nail(b) {
                *sides.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
    }
    let edge: std::collections::HashSet<usize> = sides.iter().filter(|(_, n)| **n == 1).flat_map(|(&(a, b), _)| [a, b]).collect();
    let hands: std::collections::HashSet<usize> = m.points.iter().enumerate().filter(|(_, v)| v.part == "hands").map(|(i, _)| groups[i]).collect();
    for (i, v) in m.points.iter().enumerate() {
        if !hands.contains(&groups[i]) || !matches!(v.paint, Paint::Skin(_)) {
            continue;
        }
        if nail(i) {
            out.insert(i, Mark { nail: true, at: [0.0, f32::from(u8::from(edge.contains(&i)))] });
            continue;
        }
        let side = if v.p.x > 0.0 { 1.0 } else { -1.0 };
        let palm = Vec3::new(-side * 0.733_212, -0.68, 0.0);
        let facing = normals[i].normalize_or_zero().dot(palm);
        let (from, to, t) = v.w;
        let hand = s.arm_joints[usize::from(side < 0.0)][2];
        let (mut fold, mut knuckle) = (0.0, 0.0);
        if from != to && to > hand && to <= hand + 15 {
            let bend = (4.0 * t * (1.0 - t)).clamp(0.0, 1.0);
            let root = (to - hand - 1) % 3 == 0;
            if root && to == hand + 1 {
                // the web and the root of the thumb
                fold = 0.55 * bend;
            } else {
                fold = bend.powi(3) * (0.6 + 0.4 * facing.max(0.0));
                knuckle = bend.powi(2) * (-facing).max(0.0);
            }
        }
        out.insert(i, Mark { nail: false, at: [fold, knuckle] });
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::humans::{BodyStyle, build};

    /// The player's hands carry nails and joint marks in their own row of swatches; nobody
    /// else has a vertex there.
    #[test]
    fn only_the_players_hands_carry_nails_and_folds() {
        for index in [0, 1] {
            let (atlas, tiers) = build(index, BodyStyle::Fitted);
            let row = |v: &&crate::AgentVertex| v.uv[0] < 64 << 8 && (super::ROW << 8..(super::ROW + 64) << 8).contains(&u32::from(v.uv[1]));
            let marked: Vec<_> = tiers[0].vertices.iter().filter(row).collect();
            if index == 1 {
                assert!(marked.is_empty(), "{} vertices", marked.len());
                continue;
            }
            let rough = |v: &crate::AgentVertex| atlas.maps[2][4 * (256 * usize::from(v.uv[1] >> 8) + usize::from(v.uv[0] >> 8)) + 1];
            let nails = marked.iter().filter(|v| rough(v) == super::NAIL_ROUGH).count();
            // ten plates of 63
            assert_eq!(nails, 630);
            let folds = marked.iter().filter(|v| rough(v) != super::NAIL_ROUGH && (u32::from(v.uv[0]) + 256) % 1024 > 640).count();
            assert!(folds > 200, "{folds} vertices in a fold, {} marked", marked.len());
        }
    }
}
