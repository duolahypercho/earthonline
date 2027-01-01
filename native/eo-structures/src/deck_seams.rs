//! End sections shared by two pieces of the same roadway (or a direct
//! bridge-to-tunnel portal handoff). Cutting both ribbons square to their own
//! heading at a bend leaves a triangular hole on the outside and overlapping
//! triangles on the inside.

use crate::{Chain, ChainKind, EndKind};
use std::collections::BTreeMap;

pub fn enabled() -> bool {
    crate::road_review().decks
}

/// True when two chains meeting at a shared node form a direct bridge-deck to
/// tunnel-bore portal handoff (adjacent sections along one continuous corridor).
pub(crate) fn is_bridge_tunnel_pair(a: &Chain, b: &Chain) -> bool {
    matches!(
        (a.kind, b.kind),
        (ChainKind::Deck, ChainKind::Tunnel) | (ChainKind::Tunnel, ChainKind::Deck)
    )
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Section {
    pub nx: f64,
    pub nz: f64,
    pub miter: f64,
}

pub(crate) fn sections(chains: &[Chain]) -> Vec<[Option<Section>; 2]> {
    let mut sections = vec![[None; 2]; chains.len()];
    let joined_decks = enabled();
    let mut nodes = BTreeMap::<_, Vec<_>>::new();
    for (id, c) in chains.iter().enumerate().filter(|(_, c)| c.is_built()) {
        for (i, end) in c.ends.iter().enumerate() {
            if end.kind == EndKind::Shared {
                nodes.entry(end.node).or_default().push((id, i));
            }
        }
    }
    let way = |(id, end): (usize, usize)| {
        let c = &chains[id];
        &c.pieces[if end == 0 { 0 } else { c.pieces.len() - 1 }].way
    };
    for ends in nodes.values() {
        for (i, &a) in ends.iter().enumerate() {
            for &b in &ends[i + 1..] {
                if a.0 == b.0 {
                    continue;
                }
                let (ca, cb) = (&chains[a.0], &chains[b.0]);
                if ca.landmark.is_some() || cb.landmark.is_some() {
                    continue;
                }
                let handoff = is_bridge_tunnel_pair(ca, cb);
                // Direct bridge <-> tunnel portal handoffs always share a continuous
                // mitered threshold; same-kind deck bends honor --joined-road-decks.
                if !handoff && (!joined_decks || ca.kind != cb.kind) {
                    continue;
                }
                // At a fork only join the two ends of the same mapped way (or a 2-way handoff).
                if ends.len() != 2
                    && (way(a) != way(b) || ends.iter().filter(|&&e| way(e) == way(a)).count() != 2)
                {
                    continue;
                }
                let sa = if a.1 == 0 { 0. } else { ca.length() };
                let sb = if b.1 == 0 { 0. } else { cb.length() };
                if (ca.half_at(sa) - cb.half_at(sb)).abs() > 1e-4
                    || (ca.y_at(sa) - cb.y_at(sb)).abs() > 1e-4
                {
                    continue;
                }
                let fa = ca.frame(sa);
                let fb = cb.frame(sb);
                if (fa.x - fb.x).hypot(fa.z - fb.z) > 1e-4 {
                    continue;
                }
                if let Some([left, right]) =
                    common_section([fa.nx, fa.nz], [fb.nx, fb.nz], a.1 == b.1)
                {
                    sections[a.0][a.1] = Some(left);
                    sections[b.0][b.1] = Some(right);
                }
            }
        }
    }
    sections
}

/// A signed, length-corrected normal places the vertices at the intersection
/// of the two offset edge lines, even if the two chains run opposite ways.
pub(crate) fn common_section(a: [f64; 2], b: [f64; 2], reversed: bool) -> Option<[Section; 2]> {
    let sign = if reversed { -1. } else { 1. };
    let (x, z) = (a[0] + sign * b[0], a[1] + sign * b[1]);
    let norm = x.hypot(z);
    if norm <= f64::EPSILON {
        return None;
    }
    let (nx, nz) = (x / norm, z / norm);
    let cosine = nx * a[0] + nz * a[1];
    // The same miter limit as the street ribbon.
    if cosine <= 0.25 {
        return None;
    }
    let miter = 1. / cosine;
    Some([
        Section { nx, nz, miter },
        Section {
            nx: sign * nx,
            nz: sign * nz,
            miter,
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bent_ribbons_share_both_edges_with_either_chain_direction() {
        let a = [0., 1.];
        for angle in [-0.9_f64, 0., 0.9] {
            for reversed in [false, true] {
                let sign = if reversed { -1. } else { 1. };
                let b = [sign * angle.sin(), sign * angle.cos()];
                let [u, v] = common_section(a, b, reversed).unwrap();
                for side in [-1., 1.] {
                    let p = [side * u.nx * u.miter, side * u.nz * u.miter];
                    let q = [sign * side * v.nx * v.miter, sign * side * v.nz * v.miter];
                    assert_eq!(p, q);
                    assert!((p[0] * a[0] + p[1] * a[1] - side).abs() < 1e-10);
                    assert!((q[0] * b[0] + q[1] * b[1] - side * sign).abs() < 1e-10);
                }
            }
        }
        assert!(common_section(a, [0., -1.], false).is_none());
    }
}
