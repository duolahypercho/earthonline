//! Check the space *between* the two kerbs flanking a mouth. An acute
//! fork at a lane transition can have two perfectly valid individual
//! fillets whose combined throat is narrower than its approach lanes.
use super::*;
use crate::geom2d::{project_point_to_segment, segments_strictly_cross};

fn span(a: &[P2], b: &[P2]) -> f64 {
    let mut best = f64::INFINITY;
    for v in a.windows(2) {
        for w in b.windows(2) {
            if segments_strictly_cross(v[0], v[1], w[0], w[1], 1e-8) {
                return 0.0;
            }
            for i in 0..2 {
                best = best.min(project_point_to_segment(v[i], w[0], w[1]).2);
                best = best.min(project_point_to_segment(w[i], v[0], v[1]).2);
            }
        }
    }
    best
}

// A tapered stub's actual kerb tangent can turn substantially away
// from the road axis. Use the last segment of that very edge.
fn inward(m: &LegMouth, right: bool, tc: &[TrimmedCorridor]) -> P2 {
    let road = &tc[m.corridor_idx];
    let edge = if right == m.at_start {
        &road.right_kerb_edge
    } else {
        &road.left_kerb_edge
    };
    let p = if right { m.right_pt } else { m.left_pt };
    let backup = scale(m.out_dir, -1.);
    if edge.len() < 2 {
        return backup;
    }
    let (end, q) = if m.at_start {
        (edge[0], edge[1])
    } else {
        (edge[edge.len() - 1], edge[edge.len() - 2])
    };
    if dist(end, p) > 0.01 || dist(p, q) < 0.05 {
        return backup;
    }
    normalize(sub(p, q))
}

fn eased(a: &LegMouth, b: &LegMouth, tc: &[TrimmedCorridor], u: f64, v: f64) -> Vec<P2> {
    let p = a.right_pt;
    let q = b.left_pt;
    let d = dist(p, q);
    let h = add(p, scale(inward(a, true, tc), d * u));
    let k = add(q, scale(inward(b, false, tc), d * v));
    let steps = (d / 0.8).ceil().clamp(12., 36.) as usize;
    (0..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            let s = 1. - t;
            add(
                add(scale(p, s * s * s), scale(h, 3. * s * s * t)),
                add(scale(k, 3. * s * t * t), scale(q, t * t * t)),
            )
        })
        .collect()
}

pub(super) fn corners(
    mouths: &[LegMouth],
    tc: &[TrimmedCorridor],
    sections: &[CorridorSection],
    radius: f64,
) -> Vec<Vec<P2>> {
    let n = mouths.len();
    let mut arcs: Vec<_> = (0..n)
        .map(|i| {
            let a = &mouths[i];
            let b = &mouths[(i + 1) % n];
            build_corner_kerb_arc(a.right_pt, a.out_dir, b.left_pt, b.out_dir, radius)
        })
        .collect();
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let next = (i + 1) % n;
        let m = &mouths[i];
        let (a, b) = (&mouths[prev], &mouths[next]);
        let inverted = |p: &LegMouth, q: &LegMouth| {
            // A parallel carriageway and a slip-lane refuge have different
            // kerb constraints. Use the same angular interval as the setback solve.
            (0.5..0.30_f64.cos()).contains(&dot(p.out_dir, q.out_dir))
                && intersect_lines(
                    p.right_pt,
                    scale(p.out_dir, -1.),
                    q.left_pt,
                    scale(q.out_dir, -1.),
                )
                .is_some_and(|(_, u, v)| u < 0. || v < 0.)
        };
        let left = inverted(a, m);
        let right = inverted(m, b);
        if left == right {
            continue;
        }
        let section = &sections[m.corridor_idx];
        if section
            .strips
            .iter()
            .filter(|s| s.kind.is_drivable_motor_lane())
            .count()
            < 2
        {
            continue;
        }
        let motor: f64 = section
            .strips
            .iter()
            .filter(|s| s.kind.is_drivable_motor_lane())
            .map(|s| s.u_hi - s.u_lo)
            .sum();
        let width = dist(m.left_pt, m.right_pt);
        let target = motor.min(width);
        let original = span(&arcs[prev], &arcs[i]);
        if target < 0.1 || original >= target - 0.001 {
            continue;
        }
        // Hold the fork nose round and tighten the outer return only
        // enough to preserve the lane widths plus part of both gutters.
        let reserve = target + (width - target) * 0.5;
        let mut best = original;
        for k in (3..=10).rev() {
            let outer = k as f64 / 20.;
            let (l, r) = if left {
                (
                    eased(a, m, tc, 0.22, 0.60),
                    eased(m, b, tc, outer, outer * 0.70),
                )
            } else {
                (
                    eased(a, m, tc, outer * 0.70, outer),
                    eased(m, b, tc, 0.60, 0.22),
                )
            };
            let room = span(&l, &r);
            if room <= best {
                continue;
            }
            if l.iter()
                .chain(r.iter())
                .any(|p| dot(sub(*p, m.left_pt), m.out_dir) > 0.001)
            {
                continue;
            }
            best = room;
            arcs[prev] = l;
            arcs[i] = r;
            if room >= reserve - 0.001 {
                break;
            }
        }
    }
    arcs
}

/// Keep raised channelization outside the mouth and its inbound tangent.
/// Use the cross-section width at the real mouth, including tapers.
/// This applies only to generated islands at a slip lane, never to a
/// surveyed refuge, a transit platform or a median on a through road.
pub(super) fn clear_transit(
    islands: &mut Vec<Vec<P2>>,
    mouths: &[LegMouth],
    tc: &[CorridorSection],
    reach: f64,
    kerb: f64,
) {
    use crate::{geom2d as g, section::StripKind};
    let mut windows = Vec::new();
    for m in mouths {
        let s = &tc[m.corridor_idx];
        let total = s.carriage_left_m + s.carriage_right_m;
        if total <= 0. {
            continue;
        }
        let dir = normalize(sub(m.right_pt, m.left_pt));
        for strip in s.strips.iter().filter(|k| k.kind == StripKind::BusOnly) {
            let at = |u: f64| {
                let t = if m.at_start {
                    (u + s.carriage_left_m) / total
                } else {
                    (s.carriage_right_m - u) / total
                };
                add(
                    m.left_pt,
                    scale(sub(m.right_pt, m.left_pt), t.clamp(0., 1.)),
                )
            };
            let side = if m.at_start { dir } else { scale(dir, -1.) };
            let p = sub(at(strip.u_lo), scale(side, kerb));
            let q = add(at(strip.u_hi), scale(side, kerb));
            let front = scale(m.out_dir, kerb);
            let back = scale(m.out_dir, reach);
            let mut window = vec![add(p, front), add(q, front), sub(q, back), sub(p, back)];
            ensure_positive_winding(&mut window);
            windows.push(window);
        }
    }
    if windows.is_empty() {
        return;
    }
    // Same lower bound on area and compactness as compact slip islands.
    *islands = islands
        .iter()
        .flat_map(|p| g::poly_difference(p, &windows))
        .map(|p| p.outer)
        .filter(|p| {
            let area = g::polygon_area(p);
            if p.len() < 3 || area < 1.20 {
                return false;
            }
            let perimeter = g::polyline_length(p) + dist(p[0], p[p.len() - 1]);
            2. * area >= 0.30 * perimeter && perimeter <= 6.5 * area.sqrt()
        })
        .collect();
}
