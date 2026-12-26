//! Two independently trimmed carriageways may terminate at the same centre
//! but with slightly different endpoint normals. A single supporting cross
//! section prevents a triangular crack on one side and overlap on the other.
use super::{CleanedNetwork, CorridorSection, TrimmedCorridor};
use crate::geom2d::{P2, add, dist, dot, scale, sub};
use crate::network::ClusterLeg;

fn compatible(a: &CorridorSection, b: &CorridorSection, reversed: bool) -> bool {
    if a.strips.len() != b.strips.len()
        || !a.tapers.is_empty()
        || !b.tapers.is_empty()
        || !a.strip_warps.is_empty()
        || !b.strip_warps.is_empty()
    {
        return false;
    }
    a.strips.iter().enumerate().all(|(i, band)| {
        let other = &b.strips[if reversed { b.strips.len() - 1 - i } else { i }];
        let (lo, hi) = if reversed {
            (-other.u_hi, -other.u_lo)
        } else {
            (other.u_lo, other.u_hi)
        };
        band.kind == other.kind
            && (lo - band.u_lo).abs() < 1.0e-7
            && (hi - band.u_hi).abs() < 1.0e-7
    })
}

// Normals are expressed in the same travel frame. A short miter preserves
// both widths and never imitates a full intersection at a curved approach.
fn miter(a: P2, b: P2, width: f64) -> Option<P2> {
    let drift = dist(a, b) * width;
    if !(0.0001..=0.02).contains(&drift) || dot(a, b) < 0.999 {
        return None;
    }
    Some(scale(add(a, b), 1. / (1. + dot(a, b))))
}

fn endpoint(tc: &TrimmedCorridor, leg: &ClusterLeg, sec: &CorridorSection) -> Option<(P2, P2)> {
    let (station, side, trim) = if leg.at_start {
        (0, tc.start_mouth, tc.trim_start_m)
    } else {
        (tc.centerline.len() - 1, tc.end_mouth, tc.trim_end_m)
    };
    let width = sec.carriage_left_m + sec.carriage_right_m;
    if trim.abs() > 1.0e-7 || width < 0.5 || tc.seam_clipped {
        return None;
    }
    Some((
        tc.centerline[station],
        scale(sub(side[1], side[0]), 1. / width),
    ))
}

fn pin(tc: &mut TrimmedCorridor, leg: &ClusterLeg, sec: &CorridorSection, normal: P2) {
    let index = if leg.at_start {
        0
    } else {
        tc.centerline.len() - 1
    };
    let center = tc.centerline[index];
    let mouth = [
        add(center, scale(normal, -sec.carriage_left_m)),
        add(center, scale(normal, sec.carriage_right_m)),
    ];
    let prior = if leg.at_start {
        tc.start_mouth
    } else {
        tc.end_mouth
    };
    for point in &mut tc.carriageway_polygon {
        for i in 0..2 {
            if dist(*point, prior[i]) < 1.0e-7 {
                *point = mouth[i];
            }
        }
    }
    tc.left_kerb_edge[index] = mouth[0];
    tc.right_kerb_edge[index] = mouth[1];
    if leg.at_start {
        tc.start_mouth = mouth;
    } else {
        tc.end_mouth = mouth;
    }
}

pub(super) fn align(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    trimmed: &mut [TrimmedCorridor],
) {
    for junction in &net.clusters {
        let [a, b] = junction.legs.as_slice() else {
            continue;
        };
        if junction.level_id != 0 || junction.signalized || a.corridor_idx == b.corridor_idx {
            continue;
        }
        let (i, j) = (a.corridor_idx, b.corridor_idx);
        let (s0, s1) = (&sections[i], &sections[j]);
        let reversed = a.at_start == b.at_start;
        if net.corridors[i].is_switchback
            || net.corridors[j].is_switchback
            || net.corridors[i].roundabout
            || net.corridors[j].roundabout
            || !compatible(s0, s1, reversed)
        {
            continue;
        }
        let (Some((p, n)), Some((q, m))) =
            (endpoint(&trimmed[i], a, s0), endpoint(&trimmed[j], b, s1))
        else {
            continue;
        };
        if dist(p, q) > 1.0e-7 {
            continue;
        }
        let sign = if reversed { -1. } else { 1. };
        let Some(normal) = miter(
            n,
            scale(m, sign),
            s0.carriage_left_m.max(s0.carriage_right_m),
        ) else {
            continue;
        };
        pin(&mut trimmed[i], a, s0, normal);
        pin(&mut trimmed[j], b, s1, scale(normal, sign));
    }
}

// The renderer subdivides each strip from the cross-section vectors. Reuse
// the already aligned mouth, rather than independently re-deriving the angle.
pub(crate) fn use_mouth(tc: &TrimmedCorridor, sec: &CorridorSection, vectors: &mut [P2]) {
    if tc.seam_clipped || vectors.len() < 2 || !sec.tapers.is_empty() || !sec.strip_warps.is_empty()
    {
        return;
    }
    let width = sec.carriage_left_m + sec.carriage_right_m;
    if width < 0.5 {
        return;
    }
    for (idx, edge, trim) in [
        (0, tc.start_mouth, tc.trim_start_m),
        (vectors.len() - 1, tc.end_mouth, tc.trim_end_m),
    ] {
        if trim.abs() > 1.0e-7 {
            continue;
        }
        let direction = scale(sub(edge[1], edge[0]), 1. / width);
        let drift = dist(direction, vectors[idx]) * width;
        if drift > 1.0e-8 && drift < 0.021 && dot(direction, vectors[idx]) > 0.999 {
            vectors[idx] = direction;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn subtle_miter_closes_both_wheels_and_preserves_half_widths() {
        let angle = 0.00248_f64;
        let a = [1., 0.];
        let b = [angle.cos(), angle.sin()];
        let width = 2.134;
        let n = miter(a, b, width).unwrap();
        assert!((dot(n, a) - 1.).abs() < 1.0e-12);
        assert!((dot(n, b) - 1.).abs() < 1.0e-12);
        let old_gap = dist(scale(a, 1.524), scale(b, 1.524));
        assert!(old_gap > 0.0037);
        for u in [-width, -1.524, 0., 1.524, width] {
            let left = scale(n, u);
            let right = scale(scale(n, -1.), -u);
            assert_eq!(left, right);
        }
        assert!(miter(a, a, width).is_none());
        assert!(miter(a, [0., 1.], width).is_none());
    }
}
