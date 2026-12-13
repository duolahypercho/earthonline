//! Robust 2D planar geometry kernel for `eo-streetscape`.
//!
//! Built strictly on workspace-existing crates (`earcut`, `rstar`, `glam`) with
//! zero new external dependencies. Operates in double-precision (`f64`) tile or
//! world coordinates `[x, z]` (x east, z south).

use std::collections::BTreeMap;
use std::f64::consts::PI;

pub type P2 = [f64; 2];

pub const EPS: f64 = 1e-7;

#[inline]
pub fn add(a: P2, b: P2) -> P2 {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
pub fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
pub fn scale(a: P2, s: f64) -> P2 {
    [a[0] * s, a[1] * s]
}

#[inline]
pub fn dot(a: P2, b: P2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
pub fn cross(a: P2, b: P2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
pub fn len_sq(a: P2) -> f64 {
    a[0] * a[0] + a[1] * a[1]
}

#[inline]
pub fn len(a: P2) -> f64 {
    a[0].hypot(a[1])
}

#[inline]
pub fn dist(a: P2, b: P2) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

#[inline]
pub fn normalize(a: P2) -> P2 {
    let l = len(a);
    if l > 1e-12 { [a[0] / l, a[1] / l] } else { [1.0, 0.0] }
}

/// Right-hand perpendicular in `(x east, z south)` plane: rotating tangent `(dx, dz)`
/// 90 deg clockwise visually on screen (to the RIGHT side of forward travel in `(x, z)` where +z is south):
/// wait: in `(x east, z south)`, if heading east `(1, 0)`, right is south `(0, +1)` = `(-dz, dx)`.
/// Let's keep this convention explicit and consistent with `eo-street::plan::Frame` (`nx = -dz, nz = dx`)!
#[inline]
pub fn right_normal(dir: P2) -> P2 {
    [-dir[1], dir[0]]
}

/// Left side of forward travel in `(x east, z south)`: `(dz, -dx)`.
#[inline]
pub fn left_normal(dir: P2) -> P2 {
    [dir[1], -dir[0]]
}

/// 2D orientation predicate (`cross(b - a, c - a)`).
#[inline]
pub fn orient2d(a: P2, b: P2, c: P2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Signed area of a closed polygon ring (positive for CCW in standard Cartesian,
/// CW in screen `(x east, z south)`).
pub fn signed_area(ring: &[P2]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

pub fn polygon_area(ring: &[P2]) -> f64 {
    signed_area(ring).abs()
}

pub fn ensure_positive_winding(ring: &mut Vec<P2>) {
    if signed_area(ring) < 0.0 {
        ring.reverse();
    }
}

pub fn polygon_centroid(ring: &[P2]) -> P2 {
    if ring.is_empty() {
        return [0.0, 0.0];
    }
    let mut a = 0.0;
    let mut cx = 0.0;
    let mut cz = 0.0;
    for i in 0..ring.len() {
        let p = ring[i];
        let q = ring[(i + 1) % ring.len()];
        let cr = p[0] * q[1] - q[0] * p[1];
        a += cr;
        cx += (p[0] + q[0]) * cr;
        cz += (p[1] + q[1]) * cr;
    }
    if a.abs() < 1e-10 {
        let n = ring.len() as f64;
        let sx: f64 = ring.iter().map(|p| p[0]).sum();
        let sz: f64 = ring.iter().map(|p| p[1]).sum();
        return [sx / n, sz / n];
    }
    let inv = 1.0 / (3.0 * a);
    [cx * inv, cz * inv]
}

pub fn bbox(pts: &[P2]) -> (P2, P2) {
    let mut mn = [f64::INFINITY, f64::INFINITY];
    let mut mx = [f64::NEG_INFINITY, f64::NEG_INFINITY];
    for &p in pts {
        mn[0] = mn[0].min(p[0]);
        mn[1] = mn[1].min(p[1]);
        mx[0] = mx[0].max(p[0]);
        mx[1] = mx[1].max(p[1]);
    }
    (mn, mx)
}

pub fn bboxes_overlap(a: (P2, P2), b: (P2, P2), tol: f64) -> bool {
    a.0[0] <= b.1[0] + tol
        && a.1[0] >= b.0[0] - tol
        && a.0[1] <= b.1[1] + tol
        && a.1[1] >= b.0[1] - tol
}

/// Remove consecutive duplicate and collinear near-zero vertices from a polyline.
pub fn dedupe_polyline(pts: &[P2], tol: f64) -> Vec<P2> {
    let mut out: Vec<P2> = Vec::with_capacity(pts.len());
    for &p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if let Some(&last) = out.last() {
            if dist(last, p) < tol {
                continue;
            }
        }
        out.push(p);
    }
    out
}

/// Clean a closed ring (dedupe adjacent and wrap-around duplicates).
pub fn clean_ring(ring: &[P2], tol: f64) -> Vec<P2> {
    let mut out = dedupe_polyline(ring, tol);
    while out.len() > 2 && dist(out[0], *out.last().unwrap()) < tol {
        out.pop();
    }
    out
}

pub fn polyline_length(pts: &[P2]) -> f64 {
    pts.windows(2).map(|w| dist(w[0], w[1])).sum()
}

pub fn arc_lengths(pts: &[P2]) -> Vec<f64> {
    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0);
    for w in pts.windows(2) {
        cum.push(cum.last().unwrap() + dist(w[0], w[1]));
    }
    cum
}

/// Sample point and unit tangent along a polyline at arc-length `s`.
pub fn sample_polyline(pts: &[P2], cum: &[f64], s: f64) -> (P2, P2) {
    if pts.len() < 2 {
        return (pts.first().copied().unwrap_or([0.0, 0.0]), [1.0, 0.0]);
    }
    let total = *cum.last().unwrap_or(&0.0);
    let s = s.clamp(0.0, total);
    let mut idx = cum.partition_point(|&c| c <= s).saturating_sub(1);
    if idx + 1 >= pts.len() {
        idx = pts.len() - 2;
    }
    let seg_len = (cum[idx + 1] - cum[idx]).max(1e-12);
    let t = ((s - cum[idx]) / seg_len).clamp(0.0, 1.0);
    let a = pts[idx];
    let b = pts[idx + 1];
    let pos = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    let dir = normalize(sub(b, a));
    (pos, dir)
}

/// Slice a polyline between arc-lengths `[s0, s1]`.
pub fn slice_polyline(pts: &[P2], s0: f64, s1: f64) -> Vec<P2> {
    if pts.len() < 2 || s1 <= s0 + 1e-6 {
        return Vec::new();
    }
    let cum = arc_lengths(pts);
    let total = *cum.last().unwrap();
    let s0 = s0.clamp(0.0, total);
    let s1 = s1.clamp(s0, total);
    if s1 - s0 < 1e-6 {
        return Vec::new();
    }
    let (p0, _) = sample_polyline(pts, &cum, s0);
    let (p1, _) = sample_polyline(pts, &cum, s1);
    let mut out = vec![p0];
    for (i, &c) in cum.iter().enumerate() {
        if c > s0 + 1e-6 && c < s1 - 1e-6 {
            out.push(pts[i]);
        }
    }
    out.push(p1);
    dedupe_polyline(&out, 1e-5)
}

/// Closest point on segment `ab` to `p`: returns `(closest_pt, t in [0,1], dist)`.
pub fn project_point_to_segment(p: P2, a: P2, b: P2) -> (P2, f64, f64) {
    let ab = sub(b, a);
    let l2 = len_sq(ab);
    if l2 < 1e-12 {
        return (a, 0.0, dist(p, a));
    }
    let t = (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0);
    let q = [a[0] + ab[0] * t, a[1] + ab[1] * t];
    (q, t, dist(p, q))
}

/// Project point `p` onto a polyline. Returns `(station_s, signed_right_offset, distance, closest_pt)`.
pub fn project_point_to_polyline(p: P2, pts: &[P2]) -> Option<(f64, f64, f64, P2)> {
    if pts.len() < 2 {
        return None;
    }
    let cum = arc_lengths(pts);
    let mut best: Option<(f64, f64, f64, P2)> = None;
    for i in 0..pts.len() - 1 {
        let a = pts[i];
        let b = pts[i + 1];
        let (q, t, d) = project_point_to_segment(p, a, b);
        if best.is_none_or(|b_val| d < b_val.2) {
            let dir = normalize(sub(b, a));
            let rn = right_normal(dir);
            let signed = dot(sub(p, q), rn);
            let s = cum[i] + t * (cum[i + 1] - cum[i]);
            best = Some((s, signed, d, q));
        }
    }
    best
}

/// Infinite line intersection: `p + t * dp = q + u * dq`. Returns `Some((point, t, u))`.
pub fn intersect_lines(p: P2, dp: P2, q: P2, dq: P2) -> Option<(P2, f64, f64)> {
    let denom = cross(dp, dq);
    if denom.abs() < 1e-9 {
        return None;
    }
    let qp = sub(q, p);
    let t = cross(qp, dq) / denom;
    let u = cross(qp, dp) / denom;
    Some(([p[0] + dp[0] * t, p[1] + dp[1] * t], t, u))
}

/// Segment intersection for segments `a1-a2` and `b1-b2`.
/// Returns `Some((point, t_a, t_b))` when `t_a, t_b` lie within `[eps, 1-eps]`.
pub fn intersect_segments(a1: P2, a2: P2, b1: P2, b2: P2, eps: f64) -> Option<(P2, f64, f64)> {
    let da = sub(a2, a1);
    let db = sub(b2, b1);
    let (pt, ta, tb) = intersect_lines(a1, da, b1, db)?;
    if ta >= -eps && ta <= 1.0 + eps && tb >= -eps && tb <= 1.0 + eps {
        Some((pt, ta.clamp(0.0, 1.0), tb.clamp(0.0, 1.0)))
    } else {
        None
    }
}

/// Strict interior segment crossing (excludes shared endpoints within `eps`).
pub fn segments_strictly_cross(a1: P2, a2: P2, b1: P2, b2: P2, eps: f64) -> bool {
    if let Some((_, ta, tb)) = intersect_lines(a1, sub(a2, a1), b1, sub(b2, b1)) {
        ta > eps && ta < 1.0 - eps && tb > eps && tb < 1.0 - eps
    } else {
        false
    }
}

/// Ray-casting point-in-polygon test.
pub fn point_in_polygon(p: P2, ring: &[P2]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = ring[i];
        let b = ring[j];
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Minimum distance from point `p` to boundary of `ring`.
pub fn distance_to_ring_boundary(p: P2, ring: &[P2]) -> f64 {
    if ring.len() < 2 {
        return f64::INFINITY;
    }
    let mut best = f64::INFINITY;
    for i in 0..ring.len() {
        let (_, _, d) = project_point_to_segment(p, ring[i], ring[(i + 1) % ring.len()]);
        best = best.min(d);
    }
    best
}

/// True if two simple polygons have strictly positive overlap area (ignoring shared edges
/// or boundary touches within `tol_m`).
pub fn polygons_strictly_overlap(a: &[P2], b: &[P2], tol_m: f64) -> bool {
    if a.len() < 3 || b.len() < 3 {
        return false;
    }
    let ba = bbox(a);
    let bb = bbox(b);
    if !bboxes_overlap(ba, bb, -tol_m) {
        return false;
    }
    // Pre-filter edges of `b` to those overlapping `ba` so large 200-vertex city blocks
    // avoid O(|a|*|b|) segment checks against distant edges.
    let b_edges: Vec<(P2, P2, f64, f64, f64, f64, f64)> = (0..b.len())
        .filter_map(|j| {
            let b1 = b[j];
            let b2 = b[(j + 1) % b.len()];
            let bx0 = b1[0].min(b2[0]);
            let bx1 = b1[0].max(b2[0]);
            let bz0 = b1[1].min(b2[1]);
            let bz1 = b1[1].max(b2[1]);
            if bx1 < ba.0[0] || bx0 > ba.1[0] || bz1 < ba.0[1] || bz0 > ba.1[1] {
                return None;
            }
            let lb = dist(b1, b2);
            if lb < 1e-6 {
                return None;
            }
            Some((b1, sub(b2, b1), bx0, bx1, bz0, bz1, (tol_m / lb).min(0.45)))
        })
        .collect();
    // Check strict edge crossings with margin; evaluate `poly_overlap_area` at most ONCE.
    'edges: for i in 0..a.len() {
        let a1 = a[i];
        let a2 = a[(i + 1) % a.len()];
        let ax0 = a1[0].min(a2[0]);
        let ax1 = a1[0].max(a2[0]);
        let az0 = a1[1].min(a2[1]);
        let az1 = a1[1].max(a2[1]);
        if ax1 < bb.0[0] || ax0 > bb.1[0] || az1 < bb.0[1] || az0 > bb.1[1] {
            continue;
        }
        let la = dist(a1, a2);
        if la < 1e-6 {
            continue;
        }
        let da = sub(a2, a1);
        let eps_a = (tol_m / la).min(0.45);
        for &(b1, db, bx0, bx1, bz0, bz1, eps_b) in &b_edges {
            if ax1 < bx0 || ax0 > bx1 || az1 < bz0 || az0 > bz1 {
                continue;
            }
            if let Some((_, ta, tb)) = intersect_lines(a1, da, b1, db) {
                if ta > eps_a && ta < 1.0 - eps_a && tb > eps_b && tb < 1.0 - eps_b {
                    if poly_overlap_area(a, b) > tol_m * tol_m {
                        return true;
                    }
                    // Total overlap area between `a` and `b` is already known <= tol_m^2;
                    // no need to repeat `poly_overlap_area` on further crossings.
                    break 'edges;
                }
            }
        }
    }
    // Check strictly interior vertices or centroids (more than `tol_m` inside).
    let in_inner_box = |p: P2, b: (P2, P2)| -> bool {
        p[0] > b.0[0] + tol_m
            && p[0] < b.1[0] - tol_m
            && p[1] > b.0[1] + tol_m
            && p[1] < b.1[1] - tol_m
    };
    let ca = polygon_centroid(a);
    if in_inner_box(ca, bb)
        && point_in_polygon(ca, a)
        && point_in_polygon(ca, b)
        && distance_to_ring_boundary(ca, b) > tol_m
    {
        return true;
    }
    let cb = polygon_centroid(b);
    if in_inner_box(cb, ba)
        && point_in_polygon(cb, b)
        && point_in_polygon(cb, a)
        && distance_to_ring_boundary(cb, a) > tol_m
    {
        return true;
    }
    for &v in a {
        if in_inner_box(v, bb) && point_in_polygon(v, b) && distance_to_ring_boundary(v, b) > tol_m {
            return true;
        }
    }
    for &v in b {
        if in_inner_box(v, ba) && point_in_polygon(v, a) && distance_to_ring_boundary(v, a) > tol_m {
            return true;
        }
    }
    false
}

/// Compute one shared clamped miter vector per polyline station simultaneously constrained
/// for both left (`-half_left[i]`) and right (`+half_right[i]`) carriageway extents so every
/// span quad `(l0, l1, r1, r0)` advances strictly forward AND stays strictly convex
/// (`orient2d(l0, l1, r1) > 0` and `orient2d(l0, r1, r0) > 0`) with exact preserved width.
pub fn offset_station_vecs(
    pts: &[P2],
    half_left_at_s: impl Fn(f64) -> f64,
    half_right_at_s: impl Fn(f64) -> f64,
) -> Vec<P2> {
    let n = pts.len();
    if n < 2 {
        return vec![[0.0, 1.0]; n];
    }
    let cum = arc_lengths(pts);
    let hl: Vec<f64> = (0..n).map(|i| half_left_at_s(cum[i]).max(0.0)).collect();
    let hr: Vec<f64> = (0..n).map(|i| half_right_at_s(cum[i]).max(0.0)).collect();
    let spans: Vec<(f64, P2, P2)> = (0..n - 1)
        .map(|i| {
            let d = sub(pts[i + 1], pts[i]);
            let l = len(d);
            if l < 1e-6 {
                (0.0, [1.0, 0.0], [0.0, 1.0])
            } else {
                let t = [d[0] / l, d[1] / l];
                (l, t, right_normal(t))
            }
        })
        .collect();
    let mut vecs: Vec<P2> = Vec::with_capacity(n);
    let mut ref_n: Vec<P2> = Vec::with_capacity(n);
    for i in 0..n {
        let (unit_n, miter_v) = if i == 0 {
            (spans[0].2, spans[0].2)
        } else if i == n - 1 {
            (spans[n - 2].2, spans[n - 2].2)
        } else {
            let n0 = spans[i - 1].2;
            let n1 = spans[i].2;
            let bis = add(n0, n1);
            let bl = len(bis);
            if bl < 1e-6 {
                (n0, n0)
            } else {
                let unit = scale(bis, 1.0 / bl);
                let cos_half = dot(unit, n0).clamp(0.45, 1.0);
                (unit, scale(unit, 1.0 / cos_half))
            }
        };
        ref_n.push(unit_n);
        vecs.push(miter_v);
    }

    let clamp_width_safe = |v: &mut P2, rn: P2| {
        let vn = dot(*v, rn);
        let vt = [v[0] - vn * rn[0], v[1] - vn * rn[1]];
        let vn_safe = vn.max(1.0);
        let vt_len = len(vt);
        let vt_max = vn_safe * 1.35;
        let vt_s = if vt_len > vt_max && vt_len > 1e-9 {
            scale(vt, vt_max / vt_len)
        } else {
            vt
        };
        *v = [rn[0] * vn_safe + vt_s[0], rn[1] * vn_safe + vt_s[1]];
    };

    for iter in 0..160 {
        let mut max_viol = 0.0f64;
        for (i, &(l, t, n_span)) in spans.iter().enumerate() {
            if l < 1e-6 {
                continue;
            }
            // 1. Both outer edges must advance forward along `t`.
            let mut span_bad = false;
            for (ua, ub) in [(-hl[i], -hl[i + 1]), (hr[i], hr[i + 1])] {
                let denom = ua * ua + ub * ub;
                if denom < 1e-8 {
                    continue;
                }
                let a_t = dot(vecs[i], t);
                let b_t = dot(vecs[i + 1], t);
                let proj = l + ub * b_t - ua * a_t;
                let min_proj = 0.02 * l;
                if proj < min_proj {
                    span_bad = true;
                    let deficit = min_proj - proj;
                    let da = -deficit * ua / denom;
                    let db = deficit * ub / denom;
                    vecs[i][0] += da * t[0];
                    vecs[i][1] += da * t[1];
                    vecs[i + 1][0] += db * t[0];
                    vecs[i + 1][1] += db * t[1];
                    clamp_width_safe(&mut vecs[i], ref_n[i]);
                    clamp_width_safe(&mut vecs[i + 1], ref_n[i + 1]);
                    max_viol = max_viol.max(deficit);
                }
            }
            // 2. Both quad triangles `(l0, l1, r1)` and `(l0, r1, r0)` must stay strictly positive.
            let l0 = add(pts[i], scale(vecs[i], -hl[i]));
            let r0 = add(pts[i], scale(vecs[i], hr[i]));
            let l1 = add(pts[i + 1], scale(vecs[i + 1], -hl[i + 1]));
            let r1 = add(pts[i + 1], scale(vecs[i + 1], hr[i + 1]));
            let o0 = orient2d(l0, l1, r1);
            let o1 = orient2d(l0, r1, r0);
            if o0 < 1e-3 || o1 < 1e-3 || (span_bad && iter >= 24) {
                // Smoothly align `vecs[i]` and `vecs[i + 1]` toward their shared average direction
                // while preserving `dot(v, ref_n) >= 1.0`: on micro-spans beside a bend this spreads
                // the rotation smoothly across neighboring spans with ZERO width collapse!
                let avg = add(vecs[i], vecs[i + 1]);
                let avg_u = if len(avg) > 1e-6 {
                    scale(avg, 1.0 / len(avg))
                } else {
                    n_span
                };
                let w = if iter >= 64 { 0.65 } else { 0.45 };
                for idx in [i, i + 1] {
                    let target_len = (1.0 / dot(avg_u, ref_n[idx]).clamp(0.65, 1.0)).min(1.55);
                    let target = scale(avg_u, target_len);
                    vecs[idx][0] += w * (target[0] - vecs[idx][0]);
                    vecs[idx][1] += w * (target[1] - vecs[idx][1]);
                    if dot(vecs[idx], n_span) <= 0.15 {
                        vecs[idx][0] += 0.35 * (n_span[0] - vecs[idx][0]);
                        vecs[idx][1] += 0.35 * (n_span[1] - vecs[idx][1]);
                    }
                    clamp_width_safe(&mut vecs[idx], ref_n[idx]);
                }
                max_viol = max_viol.max((-o0).max(-o1).max(0.01));
            }
        }
        if max_viol <= 1e-5 {
            break;
        }
    }
    vecs
}

/// Offset a polyline laterally by `offset_fn(station_s)` along `right_normal`,
/// with alternating half-space inner-bend relaxation so tight bends never fold
/// backwards or produce inverted quads.
pub fn offset_polyline_varying(pts: &[P2], offset_at_s: impl Fn(f64) -> f64) -> Vec<P2> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let cum = arc_lengths(pts);
    let n = pts.len();
    let us: Vec<f64> = (0..n).map(|i| offset_at_s(cum[i])).collect();
    let mut vecs: Vec<P2> = Vec::with_capacity(n);
    for i in 0..n {
        let normal = if i == 0 {
            right_normal(normalize(sub(pts[1], pts[0])))
        } else if i == n - 1 {
            right_normal(normalize(sub(pts[n - 1], pts[n - 2])))
        } else {
            let n0 = right_normal(normalize(sub(pts[i], pts[i - 1])));
            let n1 = right_normal(normalize(sub(pts[i + 1], pts[i])));
            let bis = add(n0, n1);
            let bl = len(bis);
            if bl < 1e-6 {
                n0
            } else {
                let unit = scale(bis, 1.0 / bl);
                let cos_half = dot(unit, n0).clamp(0.45, 1.0);
                scale(unit, 1.0 / cos_half)
            }
        };
        vecs.push(normal);
    }
    // Enforce monotonically forward progress `(p_b - p_a) . t >= 0.01 * L` on every span!
    let spans: Vec<(f64, P2)> = (0..n - 1)
        .map(|i| {
            let d = sub(pts[i + 1], pts[i]);
            let l = len(d);
            if l < 1e-6 { (0.0, [1.0, 0.0]) } else { (l, [d[0] / l, d[1] / l]) }
        })
        .collect();
    for _ in 0..64 {
        let mut max_viol = 0.0f64;
        for (i, &(l, t)) in spans.iter().enumerate() {
            if l < 1e-6 {
                continue;
            }
            let (ua, ub) = (us[i], us[i + 1]);
            let denom = ua * ua + ub * ub;
            if denom < 1e-8 {
                continue;
            }
            let a_t = dot(vecs[i], t);
            let b_t = dot(vecs[i + 1], t);
            let proj = l + ub * b_t - ua * a_t;
            let min_proj = 0.01 * l;
            if proj < min_proj {
                let deficit = min_proj - proj;
                let da = -deficit * ua / denom;
                let db = deficit * ub / denom;
                vecs[i][0] += da * t[0];
                vecs[i][1] += da * t[1];
                vecs[i + 1][0] += db * t[0];
                vecs[i + 1][1] += db * t[1];
                max_viol = max_viol.max(deficit);
            }
        }
        if max_viol <= 1e-6 {
            break;
        }
    }
    (0..n).map(|i| add(pts[i], scale(vecs[i], us[i]))).collect()
}

/// Offset a polyline by constant signed right-normal offset `u`.
pub fn offset_polyline(pts: &[P2], u: f64) -> Vec<P2> {
    offset_polyline_varying(pts, |_| u)
}

/// Build a strip quad-chain polygon between left-side offset `u_lo(s)` and right-side offset `u_hi(s)`.
pub fn strip_polygon(pts: &[P2], u_lo: impl Fn(f64) -> f64, u_hi: impl Fn(f64) -> f64) -> Vec<P2> {
    if pts.len() < 2 {
        return Vec::new();
    }
    let left_edge = offset_polyline_varying(pts, &u_lo);
    let mut right_edge = offset_polyline_varying(pts, &u_hi);
    right_edge.reverse();
    let mut ring = left_edge;
    ring.extend(right_edge);
    let mut cleaned = clean_ring(&ring, 1e-4);
    ensure_positive_winding(&mut cleaned);
    cleaned
}

/// Circular fillet arc points from `p_start` (tangent `t_in`, pointing toward corner)
/// to `p_end` (tangent `t_out`, pointing away from corner) around `center`.
pub fn fillet_arc(center: P2, p_start: P2, p_end: P2, segments: usize) -> Vec<P2> {
    let a0 = (p_start[1] - center[1]).atan2(p_start[0] - center[0]);
    let a1 = (p_end[1] - center[1]).atan2(p_end[0] - center[0]);
    let r = dist(center, p_start);
    let mut da = a1 - a0;
    while da > PI {
        da -= 2.0 * PI;
    }
    while da < -PI {
        da += 2.0 * PI;
    }
    let n = segments.max(2);
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let a = a0 + da * t;
        out.push([center[0] + r * a.cos(), center[1] + r * a.sin()]);
    }
    out
}

/// Triangulate a simple polygon (with optional holes) using workspace-existing `earcut`.
/// Returns flat vertex list `[P2]` and triangle index triples `[[usize; 3]]`.
pub fn triangulate_polygon(outer: &[P2], holes: &[Vec<P2>]) -> (Vec<P2>, Vec<[usize; 3]>) {
    let mut verts = Vec::with_capacity(outer.len() + holes.iter().map(Vec::len).sum::<usize>());
    let mut ring_ranges: Vec<(usize, usize)> = Vec::with_capacity(1 + holes.len());
    let mut coords: Vec<f64> = Vec::with_capacity(outer.len() * 2);
    let mut hole_indices: Vec<usize> = Vec::with_capacity(holes.len());

    let mut clean_outer = clean_ring(outer, 1e-5);
    if clean_outer.len() < 3 {
        return (Vec::new(), Vec::new());
    }
    if signed_area(&clean_outer) < 0.0 {
        clean_outer.reverse();
    }
    let outer_start = verts.len();
    for &p in &clean_outer {
        verts.push(p);
        coords.push(p[0]);
        coords.push(p[1]);
    }
    ring_ranges.push((outer_start, verts.len()));
    for hole in holes {
        let mut h = clean_ring(hole, 1e-5);
        if h.len() < 3 {
            continue;
        }
        if signed_area(&h) > 0.0 {
            h.reverse();
        }
        let h_start = verts.len();
        hole_indices.push(h_start);
        for &p in &h {
            verts.push(p);
            coords.push(p[0]);
            coords.push(p[1]);
        }
        ring_ranges.push((h_start, verts.len()));
    }

    let mut earcut = earcut::Earcut::new();
    let mut indices: Vec<usize> = Vec::new();
    earcut.earcut(coords.chunks_exact(2).map(|c| [c[0], c[1]]), &hole_indices, &mut indices);
    let mut tris: Vec<[usize; 3]> = indices
        .chunks_exact(3)
        .filter_map(|t| {
            let (a, b, c) = (verts[t[0]], verts[t[1]], verts[t[2]]);
            let area = orient2d(a, b, c);
            if area > 1e-10 {
                Some([t[0], t[1], t[2]])
            } else if area < -1e-10 {
                Some([t[0], t[2], t[1]])
            } else {
                None
            }
        })
        .collect();

    // Earcut's `filter_points` removes collinear boundary vertices along straight edges
    // (such as subdivided junction mouths, 128 m tile borders, and curb/sidewalk seams),
    // which otherwise opens T-junctions and chord sag across crowned mouths! Re-insert every
    // dropped collinear ring chain cleanly in O(N) using the exact ring order (at most 3 passes).
    let mut used = vec![false; verts.len()];
    for &[a, b, c] in &tris {
        used[a] = true;
        used[b] = true;
        used[c] = true;
    }
    let has_unused = used.iter().any(|&u| !u);
    if has_unused && !tris.is_empty() {
        let mut edge_splits: std::collections::HashMap<(usize, usize), Vec<usize>> =
            std::collections::HashMap::new();
        for &(r_start, r_end) in &ring_ranges {
            let rlen = r_end - r_start;
            if rlen < 3 {
                continue;
            }
            let used_positions: Vec<usize> = (0..rlen).filter(|&k| used[r_start + k]).collect();
            if used_positions.len() < 2 {
                continue;
            }
            let un = used_positions.len();
            for ui in 0..un {
                let p0 = used_positions[ui];
                let p1 = used_positions[(ui + 1) % un];
                let gap = (p1 + rlen - p0) % rlen;
                if gap <= 1 {
                    continue;
                }
                let va = r_start + p0;
                let vb = r_start + p1;
                if va == vb {
                    continue;
                }
                let pa = verts[va];
                let pb = verts[vb];
                let seg_len = dist(pa, pb);
                if seg_len < 1e-4 {
                    continue;
                }
                let seg_dir = [(pb[0] - pa[0]) / seg_len, (pb[1] - pa[1]) / seg_len];
                let mut chain: Vec<(f64, usize)> = Vec::with_capacity(gap - 1);
                let mut all_on_line = true;
                for step in 1..gap {
                    let vi = r_start + ((p0 + step) % rlen);
                    let pv = verts[vi];
                    let perp = ((pv[0] - pa[0]) * seg_dir[1] - (pv[1] - pa[1]) * seg_dir[0]).abs();
                    if perp > 1e-3 {
                        all_on_line = false;
                        break;
                    }
                    let (_, t, d) = project_point_to_segment(pv, pa, pb);
                    if d <= 1e-4 && t > 1e-5 && t < 1.0 - 1e-5 {
                        chain.push((t, vi));
                    }
                }
                if all_on_line && !chain.is_empty() {
                    chain.sort_by(|x, y| x.0.total_cmp(&y.0));
                    let mut fwd: Vec<usize> = Vec::with_capacity(chain.len());
                    let mut last_t = 0.0f64;
                    for (t, vi) in chain {
                        if t - last_t > 1e-5 {
                            fwd.push(vi);
                            last_t = t;
                        }
                    }
                    if !fwd.is_empty() {
                        let rev: Vec<usize> = fwd.iter().rev().copied().collect();
                        edge_splits.insert((va, vb), fwd);
                        edge_splits.insert((vb, va), rev);
                    }
                }
            }
        }
        if !edge_splits.is_empty() {
            for _pass in 0..3 {
                let mut next_tris = Vec::with_capacity(tris.len());
                let mut any_split = false;
                for tri in tris {
                    let [i0, i1, i2] = tri;
                    if let Some(chain) = edge_splits.get(&(i0, i1)) {
                        let mut prev = i0;
                        for &vi in chain {
                            next_tris.push([prev, vi, i2]);
                            prev = vi;
                        }
                        next_tris.push([prev, i1, i2]);
                        any_split = true;
                    } else if let Some(chain) = edge_splits.get(&(i1, i2)) {
                        let mut prev = i1;
                        for &vi in chain {
                            next_tris.push([prev, vi, i0]);
                            prev = vi;
                        }
                        next_tris.push([prev, i2, i0]);
                        any_split = true;
                    } else if let Some(chain) = edge_splits.get(&(i2, i0)) {
                        let mut prev = i2;
                        for &vi in chain {
                            next_tris.push([prev, vi, i1]);
                            prev = vi;
                        }
                        next_tris.push([prev, i0, i1]);
                        any_split = true;
                    } else {
                        next_tris.push(tri);
                    }
                }
                tris = next_tris;
                if !any_split {
                    break;
                }
            }
        }
    }

    // General T-junction repair: when `earcut` drops a near-zero-area triangle across multiple
    // collinear notches (e.g. consecutive driveway cuts along a straight street block), a reflex
    // vertex from another part of the ring can sit directly on an interior triangle edge `(va, vb)`.
    // Split any such edge at the collinear vertex so adjacent meshes weld with 0.000 m step!
    if !tris.is_empty() && verts.len() >= 4 {
        const TJ_TOL: f64 = 2.5e-3;
        for _pass in 0..3 {
            let mut directed_edges: std::collections::HashSet<(usize, usize)> =
                std::collections::HashSet::with_capacity(tris.len() * 3);
            for &[a, b, c] in &tris {
                directed_edges.insert((a, b));
                directed_edges.insert((b, c));
                directed_edges.insert((c, a));
            }
            let mut next_tris = Vec::with_capacity(tris.len());
            let mut any_split = false;
            for tri in tris {
                let mut split_edge: Option<(usize, Vec<(f64, usize)>)> = None;
                for e in 0..3 {
                    let va = tri[e];
                    let vb = tri[(e + 1) % 3];
                    let vc = tri[(e + 2) % 3];
                    // T-junctions only exist on unshared boundary edges; splitting an interior
                    // shared diagonal `(va, vb)` against a curved arc vertex within `TJ_TOL`
                    // folds triangles directly over the adjacent chord triangle.
                    if directed_edges.contains(&(vb, va)) {
                        continue;
                    }
                    let pa = verts[va];
                    let pb = verts[vb];
                    // Never pull an exact 8 m sub-cell / 128 m tile-border clip edge off its grid
                    // line toward an interior vertex 1-2 mm inside one side (preserves 0.000 m
                    // cross-tile & cross-subcell seam welding!).
                    let on_grid_border = ((pa[0] - pb[0]).abs() < 1e-5
                        && ((pa[0] / 8.0) - (pa[0] / 8.0).round()).abs() < 1e-5)
                        || ((pa[1] - pb[1]).abs() < 1e-5
                            && ((pa[1] / 8.0) - (pa[1] / 8.0).round()).abs() < 1e-5);
                    if on_grid_border {
                        continue;
                    }
                    let min_x = pa[0].min(pb[0]) - TJ_TOL;
                    let max_x = pa[0].max(pb[0]) + TJ_TOL;
                    let min_z = pa[1].min(pb[1]) - TJ_TOL;
                    let max_z = pa[1].max(pb[1]) + TJ_TOL;
                    let mut hits: Vec<(f64, usize)> = Vec::new();
                    for (vi, &pv) in verts.iter().enumerate() {
                        if vi == va || vi == vb || vi == vc {
                            continue;
                        }
                        if pv[0] < min_x || pv[0] > max_x || pv[1] < min_z || pv[1] > max_z {
                            continue;
                        }
                        let (_, t, d) = project_point_to_segment(pv, pa, pb);
                        if d <= TJ_TOL && t > 1e-4 && t < 1.0 - 1e-4 {
                            hits.push((t, vi));
                        }
                    }
                    if !hits.is_empty() {
                        hits.sort_by(|x, y| x.0.total_cmp(&y.0));
                        let mut dedup: Vec<(f64, usize)> = Vec::with_capacity(hits.len());
                        for (t, vi) in hits {
                            if dedup.last().is_none_or(|&(lt, _)| t - lt > 1e-4) {
                                dedup.push((t, vi));
                            }
                        }
                        if !dedup.is_empty() {
                            split_edge = Some((e, dedup));
                            break;
                        }
                    }
                }
                if let Some((e, hits)) = split_edge {
                    let va = tri[e];
                    let vb = tri[(e + 1) % 3];
                    let vc = tri[(e + 2) % 3];
                    let mut prev = va;
                    for (_, vi) in hits {
                        if cross(sub(verts[vi], verts[prev]), sub(verts[vc], verts[prev])) > 1e-10 {
                            next_tris.push([prev, vi, vc]);
                        }
                        prev = vi;
                    }
                    if cross(sub(verts[vb], verts[prev]), sub(verts[vc], verts[prev])) > 1e-10 {
                        next_tris.push([prev, vb, vc]);
                    }
                    any_split = true;
                } else {
                    next_tris.push(tri);
                }
            }
            tris = next_tris;
            if !any_split {
                break;
            }
        }
    }

    (verts, tris)
}

/// Constrained Lawson Delaunay edge-flipping on a 2D CCW triangulation `(verts, tris)`.
///
/// Only interior diagonals shared by two triangles are ever flipped, so polygon outer/hole
/// boundary edges remain 100% invariant (preserving exact tile-border welding). Eliminates
/// long skinny earcut fans across curved city-block sidewalks and diagonal boulevards so
/// linear attributes (`gutter_dist_m`) and terrain elevations interpolate cleanly!
pub fn delaunay_flip_tris(verts: &[P2], tris: &mut [[usize; 3]]) {
    if tris.len() < 2 {
        return;
    }
    let mut edge_map: std::collections::HashMap<(usize, usize), (usize, usize)> =
        std::collections::HashMap::with_capacity(tris.len() * 3);
    for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
        edge_map.insert((i0, i1), (ti, i2));
        edge_map.insert((i1, i2), (ti, i0));
        edge_map.insert((i2, i0), (ti, i1));
    }
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(tris.len() * 2);
    for &(a, b) in edge_map.keys() {
        if a < b && edge_map.contains_key(&(b, a)) {
            stack.push((a, b));
        }
    }
    stack.sort_unstable();
    let max_flips = tris
        .len()
        .saturating_mul(tris.len().min(256))
        .clamp(64, 250_000);
    let mut flips = 0usize;
    while let Some((a, b)) = stack.pop() {
        if flips >= max_flips {
            break;
        }
        let Some(&(ti, c)) = edge_map.get(&(a, b)) else {
            continue;
        };
        let Some(&(tj, d)) = edge_map.get(&(b, a)) else {
            continue;
        };
        if ti == tj || c == d {
            continue;
        }
        let (pa, pb, pc, pd) = (verts[a], verts[b], verts[c], verts[d]);
        let area_c = orient2d(pa, pb, pc);
        let area_d = orient2d(pb, pa, pd);
        if area_c <= 1e-9 || area_d <= 1e-9 {
            continue;
        }
        // Strict convexity of flipped quad `(a, d, b, c)`
        let new_a1 = orient2d(pc, pd, pb);
        let new_a2 = orient2d(pd, pc, pa);
        if new_a1 <= 1e-8 || new_a2 <= 1e-8 {
            continue;
        }
        // Scale-invariant cotangent Delaunay test: `cot(C) + cot(D) < -1e-4`
        let ca = sub(pa, pc);
        let cb = sub(pb, pc);
        let db = sub(pb, pd);
        let da = sub(pa, pd);
        let cot_sum = dot(ca, cb) / area_c + dot(db, da) / area_d;
        if cot_sum < -1e-4 {
            // Remove old half-edges of ti=(a,b,c) and tj=(b,a,d)
            edge_map.remove(&(a, b));
            edge_map.remove(&(b, a));
            // Flip ti -> (c, d, b), tj -> (d, c, a)
            tris[ti] = [c, d, b];
            tris[tj] = [d, c, a];
            edge_map.insert((c, d), (ti, b));
            edge_map.insert((d, b), (ti, c));
            edge_map.insert((b, c), (ti, d));
            edge_map.insert((d, c), (tj, a));
            edge_map.insert((c, a), (tj, d));
            edge_map.insert((a, d), (tj, c));
            flips += 1;
            // Re-check the 4 bounding edges of the flipped quad
            for &(u, v) in &[(d, b), (b, c), (c, a), (a, d)] {
                if edge_map.contains_key(&(v, u)) {
                    stack.push((u, v));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact Snap-Rounded 64-bit Integer 2D Boolean & Offset Core (`i_overlay`)
// ---------------------------------------------------------------------------

/// A 2D polygon shape with positive-winding outer contour and optional negative-winding holes.
#[derive(Clone, Debug)]
pub struct PolyShape {
    pub outer: Vec<P2>,
    pub holes: Vec<Vec<P2>>,
}

fn prep_poly_for_overlay(poly: &[P2]) -> Option<Vec<P2>> {
    let mut c = clean_ring(poly, 1e-4);
    if c.len() < 3 || signed_area(&c).abs() < 1e-5 {
        return None;
    }
    ensure_positive_winding(&mut c);
    Some(c)
}

fn shapes_from_overlay(shapes: Vec<Vec<Vec<P2>>>) -> Vec<PolyShape> {
    let mut out = Vec::with_capacity(shapes.len());
    for shape in shapes {
        if shape.is_empty() {
            continue;
        }
        let mut outer = clean_ring(&shape[0], 1e-4);
        if outer.len() < 3 {
            continue;
        }
        ensure_positive_winding(&mut outer);
        if signed_area(&outer) < 1e-4 {
            continue;
        }
        let mut holes = Vec::new();
        for raw_hole in shape.into_iter().skip(1) {
            let mut h = clean_ring(&raw_hole, 1e-4);
            if h.len() < 3 {
                continue;
            }
            // Holes carry negative winding (opposite of outer).
            if signed_area(&h) > 0.0 {
                h.reverse();
            }
            if signed_area(&h).abs() >= 1e-4 {
                holes.push(h);
            }
        }
        out.push(PolyShape { outer, holes });
    }
    out
}

/// Exact snap-rounded 2D boolean union of polygons (`i_overlay` `i64` engine).
/// Returns disjoint `PolyShape`s (each with positive-winding outer ring and negative-winding holes).
pub fn poly_union(polys: &[Vec<P2>]) -> Vec<PolyShape> {
    use i_overlay::core::fill_rule::FillRule;
    use i_overlay::core::overlay_rule::OverlayRule;
    use i_overlay::float::overlay::FloatOverlay;

    let prepped: Vec<Vec<P2>> = polys.iter().filter_map(|p| prep_poly_for_overlay(p)).collect();
    if prepped.is_empty() {
        return Vec::new();
    }
    let shapes = FloatOverlay::<P2, i64>::from_subj(&prepped)
        .overlay(OverlayRule::Subject, FillRule::NonZero);
    shapes_from_overlay(shapes)
}

/// Exact snap-rounded 2D boolean difference `subject \ union(clips)`.
pub fn poly_difference(subject: &[P2], clips: &[Vec<P2>]) -> Vec<PolyShape> {
    use i_overlay::core::fill_rule::FillRule;
    use i_overlay::core::overlay_rule::OverlayRule;
    use i_overlay::float::overlay::FloatOverlay;

    let Some(subj) = prep_poly_for_overlay(subject) else {
        return Vec::new();
    };
    let prepped_clips: Vec<Vec<P2>> = clips.iter().filter_map(|p| prep_poly_for_overlay(p)).collect();
    if prepped_clips.is_empty() {
        return vec![PolyShape { outer: subj, holes: Vec::new() }];
    }
    let shapes = FloatOverlay::<P2, i64>::from_subj_and_clip(&subj, &prepped_clips)
        .overlay(OverlayRule::Difference, FillRule::NonZero);
    shapes_from_overlay(shapes)
}

/// Exact snap-rounded 2D boolean difference `union(subjects) \ union(clips)`.
pub fn polys_difference(subjects: &[Vec<P2>], clips: &[Vec<P2>]) -> Vec<PolyShape> {
    use i_overlay::core::fill_rule::FillRule;
    use i_overlay::core::overlay_rule::OverlayRule;
    use i_overlay::float::overlay::FloatOverlay;

    let prepped_subj: Vec<Vec<P2>> = subjects.iter().filter_map(|p| prep_poly_for_overlay(p)).collect();
    if prepped_subj.is_empty() {
        return Vec::new();
    }
    let prepped_clips: Vec<Vec<P2>> = clips.iter().filter_map(|p| prep_poly_for_overlay(p)).collect();
    if prepped_clips.is_empty() {
        return poly_union(&prepped_subj);
    }
    let shapes = FloatOverlay::<P2, i64>::from_subj_and_clip(&prepped_subj, &prepped_clips)
        .overlay(OverlayRule::Difference, FillRule::NonZero);
    shapes_from_overlay(shapes)
}

/// Exact snap-rounded 2D boolean intersection `a ∩ b`.
pub fn poly_intersection(a: &[P2], b: &[P2]) -> Vec<PolyShape> {
    use i_overlay::core::fill_rule::FillRule;
    use i_overlay::core::overlay_rule::OverlayRule;
    use i_overlay::float::overlay::FloatOverlay;

    let (Some(pa), Some(pb)) = (prep_poly_for_overlay(a), prep_poly_for_overlay(b)) else {
        return Vec::new();
    };
    let shapes = FloatOverlay::<P2, i64>::from_subj_and_clip(&pa, &pb)
        .overlay(OverlayRule::Intersect, FillRule::NonZero);
    shapes_from_overlay(shapes)
}

/// Exact area of overlap between two polygons (`0.0` when disjoint or edge-touching).
pub fn poly_overlap_area(a: &[P2], b: &[P2]) -> f64 {
    if a.len() < 3 || b.len() < 3 {
        return 0.0;
    }
    if !bboxes_overlap(bbox(a), bbox(b), 1e-4) {
        return 0.0;
    }
    poly_intersection(a, b)
        .iter()
        .map(|s| {
            let outer_a = polygon_area(&s.outer);
            let holes_a: f64 = s.holes.iter().map(|h| polygon_area(h)).sum();
            (outer_a - holes_a).max(0.0)
        })
        .sum()
}

/// Clip a polygon to an axis-aligned rectangle `[x0..x1] x [z0..z1]`.
pub fn poly_clip_to_rect(poly: &[P2], x0: f64, z0: f64, x1: f64, z1: f64) -> Vec<PolyShape> {
    let rect = vec![[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
    poly_intersection(poly, &rect)
}

/// Exact snap-rounded offset of a simple positive-winding polygon:
/// positive `delta_m` expands outward, negative `delta_m` shrinks inward, with automatic
/// self-intersection removal and miter beveling (`i_overlay` `i64` outline engine).
pub fn poly_offset(ring: &[P2], delta_m: f64) -> Vec<PolyShape> {
    use i_overlay::mesh::float::outline::offset::OutlineOffset;
    use i_overlay::mesh::float::style::{LineJoin, OutlineStyle};

    let Some(poly) = prep_poly_for_overlay(ring) else {
        return Vec::new();
    };
    if delta_m.abs() <= 1e-6 {
        return vec![PolyShape { outer: poly, holes: Vec::new() }];
    }
    // `i_overlay` OutlineOffset expects CCW outer contour (positive `signed_area`):
    // positive `delta_m` expands outward, negative `delta_m` shrinks inward!
    let style = OutlineStyle::new(delta_m).line_join(LineJoin::Miter(0.35));
    let raw = poly.outline_as::<i64>(&style);
    shapes_from_overlay(raw)
}

/// Exact snap-rounded polygon offset using circular round joins (`LineJoin::Round`),
/// preventing miter spikes on acute convex corners.
pub fn poly_offset_round(ring: &[P2], delta_m: f64, arc_step_rad: f64) -> Vec<PolyShape> {
    use i_overlay::mesh::float::outline::offset::OutlineOffset;
    use i_overlay::mesh::float::style::{LineJoin, OutlineStyle};

    let Some(poly) = prep_poly_for_overlay(ring) else {
        return Vec::new();
    };
    if delta_m.abs() <= 1e-6 {
        return vec![PolyShape { outer: poly, holes: Vec::new() }];
    }
    let style = OutlineStyle::new(delta_m).line_join(LineJoin::Round(arc_step_rad.clamp(0.05, 0.5)));
    let raw = poly.outline_as::<i64>(&style);
    shapes_from_overlay(raw)
}

/// Exact snap-rounded open-polyline stroke with circular round joins (`LineJoin::Round`)
/// and square/butt ends (`LineCap::Butt`) via `i_overlay` `i64` stroke engine:
/// automatic inner cusp & bow-tie removal, zero miter spikes, zero pie-wedge overshoots!
pub fn poly_stroke_round(pts: &[P2], width_m: f64, arc_step_rad: f64) -> Vec<PolyShape> {
    use i_overlay::mesh::float::stroke::offset::StrokeOffset;
    use i_overlay::mesh::float::style::{LineCap, LineJoin, StrokeStyle};

    let clean = dedupe_polyline(pts, 1e-4);
    if clean.len() < 2 || !width_m.is_finite() || width_m <= 1e-4 {
        return Vec::new();
    }
    let style = StrokeStyle::new(width_m)
        .start_cap(LineCap::Butt)
        .end_cap(LineCap::Butt)
        .line_join(LineJoin::Round(arc_step_rad.clamp(0.05, 0.5)));
    let raw = clean.stroke_as::<i64>(style, false);
    shapes_from_overlay(raw)
}

/// 2D positive-winding convex hull (Andrew's monotone chain).
pub fn convex_hull_2d(pts: &[P2]) -> Vec<P2> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut sorted: Vec<P2> = pts
        .iter()
        .copied()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .collect();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    sorted.dedup_by(|a, b| dist(*a, *b) < 1e-5);
    if sorted.len() < 3 {
        return sorted;
    }
    let mut lower: Vec<P2> = Vec::with_capacity(sorted.len());
    for &p in &sorted {
        while lower.len() >= 2 && orient2d(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 1e-9 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<P2> = Vec::with_capacity(sorted.len());
    for &p in sorted.iter().rev() {
        while upper.len() >= 2 && orient2d(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 1e-9 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    ensure_positive_winding(&mut lower);
    lower
}

/// Extract exact enclosed city blocks as the interior holes of `Union(all_road_polygons)`.
/// Uses a tiny 2 cm morphological close to seal diagonal floating-point quantization slits
/// across corridor-junction mouths, then restores exact un-dilated kerb boundaries via
/// boolean difference against the original road polygons.
/// Guaranteed by construction: ZERO overlap with any carriageway or junction polygon,
/// ZERO dead-end leaks, O((N+K) log N) via snap-rounded `i_overlay`.
pub fn extract_complement_blocks(road_polys: &[Vec<P2>], min_area_m2: f64, max_area_m2: f64) -> Vec<Vec<P2>> {
    const CLOSE_EPS_M: f64 = 0.02;
    let mut dilated: Vec<Vec<P2>> = Vec::with_capacity(road_polys.len());
    for p in road_polys {
        let exp = poly_offset(p, CLOSE_EPS_M);
        if exp.is_empty() {
            if let Some(prepped) = prep_poly_for_overlay(p) {
                dilated.push(prepped);
            }
        } else {
            for s in exp {
                dilated.push(s.outer);
            }
        }
    }
    let union_shapes = poly_union(&dilated);
    let mut blocks = Vec::new();
    for shape in union_shapes {
        for mut hole in shape.holes {
            ensure_positive_winding(&mut hole);
            let area = signed_area(&hole);
            if area < (min_area_m2 * 0.5).max(0.5) || area > max_area_m2 {
                continue;
            }
            // Restore exact un-dilated kerb edges by expanding back by CLOSE_EPS_M and
            // subtracting nearby exact road polygons.
            let expanded: Vec<Vec<P2>> = poly_offset(&hole, CLOSE_EPS_M)
                .into_iter()
                .map(|s| s.outer)
                .collect();
            let cand_rings = if expanded.is_empty() { vec![hole] } else { expanded };
            for cand in cand_rings {
                let cbb = bbox(&cand);
                let local_roads: Vec<Vec<P2>> = road_polys
                    .iter()
                    .filter(|rp| rp.len() >= 3 && bboxes_overlap(cbb, bbox(rp), 0.1))
                    .cloned()
                    .collect();
                let exact_pieces = poly_difference(&cand, &local_roads);
                for piece in exact_pieces {
                    let mut ring = clean_ring(&piece.outer, 1e-3);
                    ensure_positive_winding(&mut ring);
                    let exact_area = signed_area(&ring);
                    if ring.len() >= 3 && exact_area >= min_area_m2 && exact_area <= max_area_m2 {
                        blocks.push(ring);
                    }
                }
            }
        }
    }
    blocks
}

/// Inward offset of a simple positive-winding polygon by `distance_m` using exact snap-rounded
/// `i_overlay` offsetting (handles concave, acute, and narrow blocks with zero self-intersections).
/// Returns the largest surviving interior contour, or `None` if the polygon collapses completely.
pub fn inset_polygon(ring: &[P2], distance_m: f64) -> Option<Vec<P2>> {
    if distance_m <= 1e-6 {
        let mut p = clean_ring(ring, 1e-4);
        ensure_positive_winding(&mut p);
        return (p.len() >= 3).then_some(p);
    }
    let shapes = poly_offset(ring, -distance_m);
    shapes
        .into_iter()
        .map(|s| s.outer)
        .filter(|r| r.len() >= 3 && signed_area(r) > 0.1)
        .max_by(|a, b| signed_area(a).total_cmp(&signed_area(b)))
}

/// Clip a polyline against a slice of polygons (keeping only sub-segments whose points lie
/// strictly inside at least one polygon by at least `inward_margin_m`, splitting at boundary crossings).
pub fn clip_polyline_to_polygons(pts: &[P2], polys: &[&[P2]], inward_margin_m: f64) -> Vec<Vec<P2>> {
    if pts.len() < 2 || polys.is_empty() {
        return Vec::new();
    }
    let inside_ok = |p: P2| -> bool {
        polys.iter().any(|poly| {
            point_in_polygon(p, poly)
                && (inward_margin_m <= 0.0 || distance_to_ring_boundary(p, poly) >= inward_margin_m)
        })
    };
    let mut out: Vec<Vec<P2>> = Vec::new();
    let mut current: Vec<P2> = Vec::new();
    for seg in pts.windows(2) {
        let (a, b) = (seg[0], seg[1]);
        let seg_len = dist(a, b);
        if seg_len < 1e-5 {
            continue;
        }
        // Sample finely enough (every <= 0.5 m) to cleanly trim ends at curved/tapered kerb edges.
        let steps = ((seg_len / 0.5).ceil() as usize).clamp(2, 64);
        for k in 0..steps {
            let t0 = k as f64 / steps as f64;
            let t1 = (k + 1) as f64 / steps as f64;
            let p0 = [a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0];
            let p1 = [a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1];
            let pm = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
            let ok0 = inside_ok(p0);
            let ok1 = inside_ok(p1);
            let okm = inside_ok(pm);
            if ok0 && ok1 && okm {
                if current.is_empty() {
                    current.push(p0);
                } else if dist(*current.last().unwrap(), p0) > 1e-4 {
                    if current.len() >= 2 {
                        out.push(std::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                    current.push(p0);
                }
                current.push(p1);
            } else if ok0 || ok1 {
                // Bisect the exact entry/exit point along [p0, p1].
                let (mut lo, mut hi) = (0.0, 1.0);
                for _ in 0..8 {
                    let mid = 0.5 * (lo + hi);
                    let q = [p0[0] + (p1[0] - p0[0]) * mid, p0[1] + (p1[1] - p0[1]) * mid];
                    if inside_ok(q) == ok0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let cut = if ok0 { lo } else { hi };
                let pc = [p0[0] + (p1[0] - p0[0]) * cut, p0[1] + (p1[1] - p0[1]) * cut];
                if ok0 {
                    if current.is_empty() {
                        current.push(p0);
                    }
                    if dist(*current.last().unwrap(), pc) > 1e-3 {
                        current.push(pc);
                    }
                    if current.len() >= 2 {
                        out.push(std::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                } else {
                    if current.len() >= 2 {
                        out.push(std::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                    if dist(pc, p1) > 1e-3 {
                        current.push(pc);
                        current.push(p1);
                    }
                }
            } else if !current.is_empty() {
                if current.len() >= 2 {
                    out.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
            }
        }
    }
    if current.len() >= 2 {
        out.push(current);
    }
    out
}

// ---------------------------------------------------------------------------
// 2D Planar Subdivision / Half-Edge DCEL for S4 City Block Extraction
// ---------------------------------------------------------------------------

/// Planar straight-line graph that splits crossing edges, snaps coincident
/// vertices within `snap_m`, and extracts all minimal bounded faces (city blocks)
/// using half-edge face walking.
#[derive(Clone, Debug)]
pub struct PlanarDcel {
    pub vertices: Vec<P2>,
    pub edges: Vec<(usize, usize)>,
    snap_m: f64,
}

impl PlanarDcel {
    pub fn new(snap_m: f64) -> Self {
        Self { vertices: Vec::new(), edges: Vec::new(), snap_m: snap_m.max(1e-4) }
    }

    /// Build from undirected segments: automatically splits crossing segments and
    /// welds vertices within `snap_m`.
    pub fn from_segments(segments: &[(P2, P2)], snap_m: f64) -> Self {
        let snap = snap_m.max(1e-4);
        // 1. Collect all split parameters per segment from pairwise intersections.
        let mut splits: Vec<Vec<f64>> = vec![vec![0.0, 1.0]; segments.len()];
        for i in 0..segments.len() {
            let (a1, a2) = segments[i];
            if dist(a1, a2) < snap {
                continue;
            }
            let ba = bbox(&[a1, a2]);
            for j in (i + 1)..segments.len() {
                let (b1, b2) = segments[j];
                if dist(b1, b2) < snap {
                    continue;
                }
                let bb = bbox(&[b1, b2]);
                if !bboxes_overlap(ba, bb, snap) {
                    continue;
                }
                if let Some((_, ta, tb)) = intersect_segments(a1, a2, b1, b2, 1e-6) {
                    splits[i].push(ta);
                    splits[j].push(tb);
                }
            }
        }

        // 2. Quantized spatial hash for deterministic vertex welding.
        let mut grid: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
        let mut vertices: Vec<P2> = Vec::new();
        let cell = snap * 2.0;
        let mut intern = |p: P2| -> usize {
            let gx = (p[0] / cell).floor() as i64;
            let gz = (p[1] / cell).floor() as i64;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grid.get(&(gx + dx, gz + dz)) {
                        for &vi in bucket {
                            if dist(vertices[vi], p) <= snap {
                                return vi;
                            }
                        }
                    }
                }
            }
            let id = vertices.len();
            vertices.push(p);
            grid.entry((gx, gz)).or_default().push(id);
            id
        };

        let mut edge_set: BTreeMap<(usize, usize), ()> = BTreeMap::new();
        for (i, &(a, b)) in segments.iter().enumerate() {
            if dist(a, b) < snap {
                continue;
            }
            let mut ts = std::mem::take(&mut splits[i]);
            ts.sort_by(|x, y| x.total_cmp(y));
            ts.dedup_by(|x, y| (*x - *y).abs() < 1e-6);
            for w in ts.windows(2) {
                let p0 = [a[0] + (b[0] - a[0]) * w[0], a[1] + (b[1] - a[1]) * w[0]];
                let p1 = [a[0] + (b[0] - a[0]) * w[1], a[1] + (b[1] - a[1]) * w[1]];
                let v0 = intern(p0);
                let v1 = intern(p1);
                if v0 != v1 {
                    let key = if v0 < v1 { (v0, v1) } else { (v1, v0) };
                    edge_set.insert(key, ());
                }
            }
        }

        Self {
            vertices,
            edges: edge_set.into_keys().collect(),
            snap_m: snap,
        }
    }

    /// Extract all minimal bounded faces (positive signed area, excluding the outer unbounded face)
    /// via half-edge traversal.
    pub fn extract_bounded_faces(&self, min_area_m2: f64, max_area_m2: f64) -> Vec<Vec<P2>> {
        if self.edges.is_empty() {
            return Vec::new();
        }
        // Build directed half-edges: 2*e = (u -> v), 2*e+1 = (v -> u).
        let num_he = self.edges.len() * 2;
        let mut from = vec![0usize; num_he];
        let mut to = vec![0usize; num_he];
        let mut outgoing: Vec<Vec<(f64, usize)>> = vec![Vec::new(); self.vertices.len()];

        for (ei, &(u, v)) in self.edges.iter().enumerate() {
            let h0 = 2 * ei;
            let h1 = 2 * ei + 1;
            from[h0] = u;
            to[h0] = v;
            from[h1] = v;
            to[h1] = u;
            let duv = sub(self.vertices[v], self.vertices[u]);
            let dvu = sub(self.vertices[u], self.vertices[v]);
            outgoing[u].push((duv[1].atan2(duv[0]), h0));
            outgoing[v].push((dvu[1].atan2(dvu[0]), h1));
        }

        // Sort outgoing half-edges by angle ascending at each vertex.
        let mut pos_in_out = vec![0usize; num_he];
        for list in &mut outgoing {
            list.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (idx, &(_, he)) in list.iter().enumerate() {
                pos_in_out[he] = idx;
            }
        }

        // Next half-edge around a face: arriving along `he` (u -> v), its twin `he ^ 1` leaves `v`
        // toward `u`. Taking the immediately previous (CW) outgoing half-edge from `v` traces
        // minimal positive-area faces!
        let mut visited = vec![false; num_he];
        let mut faces = Vec::new();
        for start in 0..num_he {
            if visited[start] {
                continue;
            }
            let mut cur = start;
            let mut ring_idx = Vec::new();
            let mut steps = 0usize;
            let limit = num_he + 1;
            let mut closed = false;
            while !visited[cur] && steps < limit {
                visited[cur] = true;
                ring_idx.push(from[cur]);
                let v = to[cur];
                let twin = cur ^ 1;
                let adj = &outgoing[v];
                let idx = pos_in_out[twin];
                let prev_idx = if idx == 0 { adj.len() - 1 } else { idx - 1 };
                cur = adj[prev_idx].1;
                steps += 1;
                if cur == start {
                    closed = true;
                    break;
                }
            }
            if !closed || ring_idx.len() < 3 {
                continue;
            }
            let ring: Vec<P2> = ring_idx.iter().map(|&vi| self.vertices[vi]).collect();
            let area = signed_area(&ring);
            if area >= min_area_m2 && area <= max_area_m2 {
                let cleaned = clean_ring(&ring, self.snap_m * 0.5);
                if cleaned.len() >= 3 && signed_area(&cleaned) >= min_area_m2 {
                    faces.push(cleaned);
                }
            }
        }
        faces
    }
}

/// Indexed 2D bounding-box entry backed by workspace `rstar::RTree` for O(log N)
/// spatial queries (overlap validation, neighbor lookup, citywide corridor sweeps).
#[derive(Clone, Copy, Debug)]
pub struct BBoxItem {
    pub id: usize,
    pub min: P2,
    pub max: P2,
}

impl rstar::RTreeObject for BBoxItem {
    type Envelope = rstar::AABB<P2>;

    fn envelope(&self) -> Self::Envelope {
        rstar::AABB::from_corners(self.min, self.max)
    }
}

pub struct SpatialIndex2D {
    tree: rstar::RTree<BBoxItem>,
}

impl SpatialIndex2D {
    pub fn bulk_load(items: Vec<BBoxItem>) -> Self {
        Self { tree: rstar::RTree::bulk_load(items) }
    }

    pub fn query_aabb(&self, min: P2, max: P2) -> Vec<usize> {
        let env = rstar::AABB::from_corners(min, max);
        self.tree.locate_in_envelope_intersecting(env).map(|item| item.id).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dcel_extracts_grid_blocks_and_inset_sidewalks() {
        // 2x2 city grid: 3 horizontal + 3 vertical streets at 0, 50, 100 m.
        let segs = vec![
            ([0.0, 0.0], [100.0, 0.0]),
            ([0.0, 50.0], [100.0, 50.0]),
            ([0.0, 100.0], [100.0, 100.0]),
            ([0.0, 0.0], [0.0, 100.0]),
            ([50.0, 0.0], [50.0, 100.0]),
            ([100.0, 0.0], [100.0, 100.0]),
        ];
        let dcel = PlanarDcel::from_segments(&segs, 0.05);
        let faces = dcel.extract_bounded_faces(10.0, 100_000.0);
        assert_eq!(faces.len(), 4, "2x2 grid must produce exactly 4 enclosed blocks");
        for f in &faces {
            assert!((polygon_area(f) - 2500.0).abs() < 1e-3);
            let inner = inset_polygon(f, 3.5).expect("inset sidewalk inner boundary");
            assert!((polygon_area(&inner) - 43.0 * 43.0).abs() < 1e-2);
        }
    }

    #[test]
    fn earcut_triangulation_and_overlap_checks_work() {
        let sq = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let adj = vec![[10.0, 0.0], [20.0, 0.0], [20.0, 10.0], [10.0, 10.0]];
        let ov = vec![[5.0, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0]];
        assert!(!polygons_strictly_overlap(&sq, &adj, 0.01));
        assert!(polygons_strictly_overlap(&sq, &ov, 0.01));
        let (verts, tris) = triangulate_polygon(&sq, &[]);
        assert_eq!(verts.len(), 4);
        assert_eq!(tris.len(), 2);
    }

    #[test]
    fn i_overlay_booleans_complement_blocks_and_concave_insets_are_exact() {
        // 2x2 grid of 10 m wide roads bounding four 40x40 m city blocks (centers at 25/75).
        let roads = vec![
            vec![[-5.0, -5.0], [105.0, -5.0], [105.0, 5.0], [-5.0, 5.0]],
            vec![[-5.0, 45.0], [105.0, 45.0], [105.0, 55.0], [-5.0, 55.0]],
            vec![[-5.0, 95.0], [105.0, 95.0], [105.0, 105.0], [-5.0, 105.0]],
            vec![[-5.0, -5.0], [5.0, -5.0], [5.0, 105.0], [-5.0, 105.0]],
            vec![[45.0, -5.0], [55.0, -5.0], [55.0, 105.0], [45.0, 105.0]],
            vec![[95.0, -5.0], [105.0, -5.0], [105.0, 105.0], [95.0, 105.0]],
        ];
        let blocks = extract_complement_blocks(&roads, 10.0, 100_000.0);
        assert_eq!(blocks.len(), 4, "union complement must find exactly 4 enclosed 40x40m blocks");
        for b in &blocks {
            assert!((polygon_area(b) - 1600.0).abs() < 1e-2, "block area={}", polygon_area(b));
            let inner = inset_polygon(b, 3.0).expect("3m inward sidewalk offset");
            assert!((polygon_area(&inner) - 34.0 * 34.0).abs() < 1.0, "inset area={}", polygon_area(&inner));
        }

        // L-shaped concave block inset must succeed without self-intersection!
        let l_block = vec![[0.0, 0.0], [40.0, 0.0], [40.0, 15.0], [15.0, 15.0], [15.0, 40.0], [0.0, 40.0]];
        let l_in = inset_polygon(&l_block, 3.0).expect("concave L-block inset must succeed");
        assert!(polygon_area(&l_in) > 100.0 && polygon_area(&l_in) < polygon_area(&l_block));

        // Exact boolean difference leaves zero overlap with clip polygon.
        let subj = vec![[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]];
        let clip = vec![vec![[10.0, -2.0], [25.0, -2.0], [25.0, 12.0], [10.0, 12.0]]];
        let diff = poly_difference(&subj, &clip);
        assert_eq!(diff.len(), 1);
        assert!((polygon_area(&diff[0].outer) - 100.0).abs() < 1e-2);
        assert!(poly_overlap_area(&diff[0].outer, &clip[0]) < 1e-4);
    }
}
