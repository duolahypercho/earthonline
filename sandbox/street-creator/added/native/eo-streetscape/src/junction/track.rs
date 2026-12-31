//! Continue matching two-way tracks across a side access. The two outside
//! kerb ends define the through edge even when a cluster weld has tilted
//! an incoming arm. Keep the side street's own tangent and both mouths.
use super::{CleanedNetwork, CorridorSection, LegMouth, TrimmedCorridor, build_corner_kerb_arc};
use crate::geom2d::{P2, add, dist, dot, intersect_lines, normalize, polygon_area, scale, sub};
use crate::section::StripKind;

pub(crate) struct Crossing {
    pub corners: [(usize, Vec<P2>); 2],
    pub span: Vec<P2>,
}

fn edge(
    mouth: &LegMouth,
    right: bool,
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    trimmed: &[TrimmedCorridor],
) -> Option<[P2; 2]> {
    let i = mouth.corridor_idx;
    let c = &net.corridors[i];
    let section = &sections[i];
    let tc = &trimmed[i];
    if !c.bike_separated || tc.seam_clipped {
        return None;
    }
    let positive = mouth.at_start == right;
    let track = section.strips.iter().find(|s| {
        s.kind == StripKind::BikeOnly && s.direction == 0 && (s.center_u() > 0.) == positive
    })?;
    let s = if mouth.at_start {
        tc.trim_start_m
    } else {
        c.length() - tc.trim_end_m
    };
    let left = section.carriageway_half_left_at(s) * tc.left_scale;
    let right_width = section.carriageway_half_right_at(s) * tc.right_scale;
    let width = left + right_width;
    let (outer, inner) = if right {
        (mouth.right_pt, mouth.left_pt)
    } else {
        (mouth.left_pt, mouth.right_pt)
    };
    let offset = |u| {
        let mapped = section.map_strip_u_at(u, s, tc.left_scale, tc.right_scale);
        if positive {
            right_width - mapped
        } else {
            left + mapped
        }
    };
    let first = offset(track.u_lo);
    let last = offset(track.u_hi);
    if first.min(last) < 0. || first.min(last) > track.width() || first.max(last) > width {
        return None;
    }
    Some(
        [first.min(last), first.max(last)].map(|d| add(outer, scale(sub(inner, outer), d / width))),
    )
}

pub(crate) fn crossing(
    mouths: &[LegMouth],
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    trimmed: &[TrimmedCorridor],
    radius: f64,
) -> Option<Crossing> {
    let n = mouths.len();
    if n < 3 || n > 4 {
        return None;
    }
    for (i, access) in mouths.iter().enumerate() {
        if net.corridors[access.corridor_idx].highway != "service" {
            continue;
        }
        let prev = (i + n - 1) % n;
        let a = &mouths[prev];
        let b = &mouths[(i + 1) % n];
        let ca = &net.corridors[a.corridor_idx];
        let cb = &net.corridors[b.corridor_idx];
        if ca.name.is_empty() || ca.name != cb.name || dot(a.out_dir, b.out_dir) > -0.9 {
            continue;
        }
        let Some([a_outer, a_inner]) = edge(a, true, net, sections, trimmed) else {
            continue;
        };
        let Some([b_outer, b_inner]) = edge(b, false, net, sections, trimmed) else {
            continue;
        };
        let chord = normalize(sub(a.right_pt, b.left_pt));
        let length = dist(a.right_pt, b.left_pt);
        if dot(chord, a.out_dir) < 0.9
            || dot(chord, b.out_dir) > -0.9
            || dot(chord, access.out_dir).abs() > 0.5
        {
            continue;
        }
        let side = scale(access.out_dir, -1.);
        let Some((_, t0, d0)) =
            intersect_lines(a.right_pt, scale(chord, -1.), access.left_pt, side)
        else {
            continue;
        };
        let Some((_, t1, d1)) =
            intersect_lines(a.right_pt, scale(chord, -1.), access.right_pt, side)
        else {
            continue;
        };
        if t0 < radius || t1 > length - radius || d0 < radius || d1 < radius || t1 <= t0 {
            continue;
        }
        let mut span = vec![a_outer, a_inner, b_inner, b_outer];
        crate::geom2d::ensure_positive_winding(&mut span);
        if polygon_area(&span) < length * dist(a_inner, a_outer).min(dist(b_inner, b_outer)) * 0.9 {
            continue;
        }
        return Some(Crossing {
            corners: [
                (
                    prev,
                    build_corner_kerb_arc(
                        a.right_pt,
                        chord,
                        access.left_pt,
                        access.out_dir,
                        radius,
                    ),
                ),
                (
                    i,
                    build_corner_kerb_arc(
                        access.right_pt,
                        access.out_dir,
                        b.left_pt,
                        scale(chord, -1.),
                        radius,
                    ),
                ),
            ],
            span,
        });
    }
    None
}

/// Both the render mesh and the traffic graph use the same supported strip.
/// The chord is only valid when the completed kerb pair encloses it.
pub(crate) fn supported(
    j: &super::JunctionArea,
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    trimmed: &[TrimmedCorridor],
) -> Option<Vec<P2>> {
    if j.level_id != 0 || j.kind != crate::network::JunctionKind::Standard {
        return None;
    }
    let span = crossing(&j.leg_mouths, net, sections, trimmed, 0.)?.span;
    if crate::geom2d::poly_overlap_area(&span, &j.polygon) + 0.001 < polygon_area(&span) {
        return None;
    }
    Some(span)
}

/// The directional lane centre must arrive at the actual strip ends.
/// Other bicycle movements may use the junction but cannot borrow this link.
pub(crate) fn joins(span: &[P2], start: P2, end: P2) -> bool {
    let on = |p, a, b| {
        let (_, t, distance) = crate::geom2d::project_point_to_segment(p, a, b);
        distance < 0.01 && t > 0.1 && t < 0.9
    };
    (on(start, span[0], span[1]) && on(end, span[2], span[3]))
        || (on(end, span[0], span[1]) && on(start, span[2], span[3]))
}
