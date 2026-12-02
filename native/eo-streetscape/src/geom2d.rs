//! Robust 2D planar geometry kernel for `eo-streetscape`.
//!
//! Built strictly on workspace-existing crates (`earcut`, `rstar`, `glam`) with
//! zero new external dependencies. Operates in double-precision (`f64`) tile or
//! world coordinates `[x, z]` (x east, z south).

use i_overlay::core::fill_rule::FillRule;
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::float::single::SingleFloatOverlay;
use i_overlay::mesh::float::outline::offset::OutlineOffset;
use i_overlay::mesh::float::style::{LineJoin, OutlineStyle};
use serde::{Deserialize, Serialize};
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

/// Insert evenly spaced vertices along any polyline segment longer than `max_step_m`
/// so curved or hilly corridors drape accurately over undulating terrain without chord sag.
pub fn resample_polyline(pts: &[P2], max_step_m: f64) -> Vec<P2> {
    if pts.len() < 2 || !max_step_m.is_finite() || max_step_m <= 0.1 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len() * 2);
    out.push(pts[0]);
    for w in pts.windows(2) {
        let d = dist(w[0], w[1]);
        if d > max_step_m {
            let n = (d / max_step_m).ceil() as usize;
            for k in 1..n {
                let t = k as f64 / n as f64;
                out.push([
                    w[0][0] + (w[1][0] - w[0][0]) * t,
                    w[0][1] + (w[1][1] - w[0][1]) * t,
                ]);
            }
        }
        out.push(w[1]);
    }
    out
}

/// Deterministic longest-edge midpoint subdivision of a 2D triangle until all edges
/// are `<= max_edge_m` (or `max_depth` is reached). Adjacent triangles sharing a longest
/// edge split at the exact same midpoint, keeping terrain-draped surfaces watertight.
pub fn subdivide_tri_2d(tri: [P2; 3], max_edge_m: f64, max_depth: u8) -> Vec<[P2; 3]> {
    let mut out = Vec::new();
    fn rec(t: [P2; 3], max_e2: f64, depth: u8, out: &mut Vec<[P2; 3]>) {
        let d01 = len_sq(sub(t[1], t[0]));
        let d12 = len_sq(sub(t[2], t[1]));
        let d20 = len_sq(sub(t[0], t[2]));
        let max_d = d01.max(d12).max(d20);
        if depth == 0 || max_d <= max_e2 {
            out.push(t);
            return;
        }
        let (a, b, c) = if d01 >= d12 && d01 >= d20 {
            (t[0], t[1], t[2])
        } else if d12 >= d20 {
            (t[1], t[2], t[0])
        } else {
            (t[2], t[0], t[1])
        };
        let m = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        rec([c, a, m], max_e2, depth - 1, out);
        rec([c, m, b], max_e2, depth - 1, out);
    }
    let max_e = max_edge_m.max(0.5);
    rec(tri, max_e * max_e, max_depth, &mut out);
    out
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
    // Check strict edge crossings with margin.
    for i in 0..a.len() {
        let a1 = a[i];
        let a2 = a[(i + 1) % a.len()];
        let la = dist(a1, a2);
        if la < 1e-6 {
            continue;
        }
        let eps_a = (tol_m / la).min(0.45);
        for j in 0..b.len() {
            let b1 = b[j];
            let b2 = b[(j + 1) % b.len()];
            let lb = dist(b1, b2);
            if lb < 1e-6 {
                continue;
            }
            let eps_b = (tol_m / lb).min(0.45);
            if let Some((_, ta, tb)) = intersect_lines(a1, sub(a2, a1), b1, sub(b2, b1)) {
                if ta > eps_a && ta < 1.0 - eps_a && tb > eps_b && tb < 1.0 - eps_b {
                    return true;
                }
            }
        }
    }
    // Check strictly interior vertices or centroids (more than `tol_m` inside).
    let ca = polygon_centroid(a);
    if point_in_polygon(ca, a) && point_in_polygon(ca, b) && distance_to_ring_boundary(ca, b) > tol_m {
        return true;
    }
    let cb = polygon_centroid(b);
    if point_in_polygon(cb, b) && point_in_polygon(cb, a) && distance_to_ring_boundary(cb, a) > tol_m {
        return true;
    }
    for &v in a {
        if point_in_polygon(v, b) && distance_to_ring_boundary(v, b) > tol_m {
            return true;
        }
    }
    for &v in b {
        if point_in_polygon(v, a) && distance_to_ring_boundary(v, a) > tol_m {
            return true;
        }
    }
    false
}

/// Offset a polyline laterally by `offset_fn(station_s)` along `right_normal`,
/// with miter clamping to prevent sharp-corner spikes.
pub fn offset_polyline_varying(pts: &[P2], offset_at_s: impl Fn(f64) -> f64) -> Vec<P2> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let cum = arc_lengths(pts);
    let n = pts.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let u = offset_at_s(cum[i]);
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
                let cos_half = dot(unit, n0).clamp(0.4, 1.0);
                scale(unit, 1.0 / cos_half)
            }
        };
        out.push(add(pts[i], scale(normal, u)));
    }
    out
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
    let mut coords: Vec<f64> = Vec::with_capacity(outer.len() * 2);
    let mut hole_indices: Vec<usize> = Vec::with_capacity(holes.len());

    let mut clean_outer = clean_ring(outer, 1e-5);
    if clean_outer.len() < 3 {
        return (Vec::new(), Vec::new());
    }
    if signed_area(&clean_outer) < 0.0 {
        clean_outer.reverse();
    }
    for &p in &clean_outer {
        verts.push(p);
        coords.push(p[0]);
        coords.push(p[1]);
    }
    for hole in holes {
        let mut h = clean_ring(hole, 1e-5);
        if h.len() < 3 {
            continue;
        }
        if signed_area(&h) > 0.0 {
            h.reverse();
        }
        hole_indices.push(verts.len());
        for &p in &h {
            verts.push(p);
            coords.push(p[0]);
            coords.push(p[1]);
        }
    }

    let mut earcut = earcut::Earcut::new();
    let mut indices: Vec<usize> = Vec::new();
    earcut.earcut(coords.chunks_exact(2).map(|c| [c[0], c[1]]), &hole_indices, &mut indices);
    let tris: Vec<[usize; 3]> = indices
        .chunks_exact(3)
        .filter_map(|t| {
            let (a, b, c) = (verts[t[0]], verts[t[1]], verts[t[2]]);
            if orient2d(a, b, c).abs() > 1e-10 {
                Some([t[0], t[1], t[2]])
            } else {
                None
            }
        })
        .collect();
    (verts, tris)
}

/// Inward offset of a simple positive-winding polygon by `distance_m` (miters clamped,
/// self-intersections trimmed). Returns `None` if the polygon collapses completely.
pub fn inset_polygon(ring: &[P2], distance_m: f64) -> Option<Vec<P2>> {
    if distance_m <= 1e-6 {
        return Some(ring.to_vec());
    }
    let mut poly = clean_ring(ring, 1e-4);
    if poly.len() < 3 {
        return None;
    }
    ensure_positive_winding(&mut poly);
    let n = poly.len();
    let mut inset = Vec::with_capacity(n);
    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let d0 = normalize(sub(curr, prev));
        let d1 = normalize(sub(next, curr));
        // For positive signed area (x*z2 - x2*z > 0), inward normal of edge (a->b) is (-dz, dx) = right_normal!
        let n0 = right_normal(d0);
        let n1 = right_normal(d1);
        let p0 = add(curr, scale(n0, distance_m));
        let p1 = add(curr, scale(n1, distance_m));
        let pt = if let Some((inter, _, _)) = intersect_lines(p0, d0, p1, d1) {
            // Clamp extreme miter spikes on razor-acute corners.
            let delta = sub(inter, curr);
            let max_miter = distance_m * 2.5;
            if len(delta) > max_miter {
                add(curr, scale(normalize(delta), max_miter))
            } else {
                inter
            }
        } else {
            add(curr, scale(n0, distance_m))
        };
        inset.push(pt);
    }
    // Check that inset polygon keeps positive area and lies inside the original ring.
    let cleaned = clean_ring(&inset, 1e-4);
    if cleaned.len() < 3 || signed_area(&cleaned) <= 0.1 {
        return None;
    }
    let c = polygon_centroid(&cleaned);
    if !point_in_polygon(c, &poly) {
        return None;
    }
    // Verify no inset edges invert/cross each other.
    for i in 0..cleaned.len() {
        let a1 = cleaned[i];
        let a2 = cleaned[(i + 1) % cleaned.len()];
        for j in (i + 2)..cleaned.len() {
            if i == 0 && j + 1 == cleaned.len() {
                continue;
            }
            let b1 = cleaned[j];
            let b2 = cleaned[(j + 1) % cleaned.len()];
            if segments_strictly_cross(a1, a2, b1, b2, 1e-4) {
                return None;
            }
        }
    }
    Some(cleaned)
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

/// Exact 2D polygon shape with positive-winding outer contour (`signed_area > 0`)
/// and negative-winding interior holes (`signed_area < 0`), backed by `i_overlay`'s
/// integer-grid snap-rounded boolean engine (`i64`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Shape2D {
    pub outer: Vec<P2>,
    pub holes: Vec<Vec<P2>>,
}

impl Shape2D {
    pub fn from_outer(mut outer: Vec<P2>) -> Option<Self> {
        outer = clean_ring(&outer, 1e-4);
        if outer.len() < 3 || polygon_area(&outer) < 1e-4 {
            return None;
        }
        ensure_positive_winding(&mut outer);
        Some(Self { outer, holes: Vec::new() })
    }

    pub fn area(&self) -> f64 {
        let a = polygon_area(&self.outer);
        let h: f64 = self.holes.iter().map(|r| polygon_area(r)).sum();
        (a - h).max(0.0)
    }

    pub fn to_contours(&self) -> Vec<Vec<P2>> {
        let mut out = Vec::with_capacity(1 + self.holes.len());
        let mut o = self.outer.clone();
        ensure_positive_winding(&mut o);
        out.push(o);
        for hole in &self.holes {
            let mut h = hole.clone();
            if signed_area(&h) > 0.0 {
                h.reverse();
            }
            if h.len() >= 3 {
                out.push(h);
            }
        }
        out
    }
}

fn shapes_from_overlay(raw: Vec<Vec<Vec<P2>>>) -> Vec<Shape2D> {
    let mut out = Vec::with_capacity(raw.len());
    for mut shape in raw {
        if shape.is_empty() {
            continue;
        }
        let mut outer = clean_ring(&shape.remove(0), 1e-4);
        if outer.len() < 3 || polygon_area(&outer) < 1e-4 {
            continue;
        }
        ensure_positive_winding(&mut outer);
        let mut holes = Vec::new();
        for hole in shape {
            let mut h = clean_ring(&hole, 1e-4);
            if h.len() >= 3 && polygon_area(&h) >= 1e-4 {
                if signed_area(&h) > 0.0 {
                    h.reverse();
                }
                holes.push(h);
            }
        }
        out.push(Shape2D { outer, holes });
    }
    out
}

fn clean_positive_contours(polys: &[Vec<P2>]) -> Vec<Vec<P2>> {
    let mut out = Vec::with_capacity(polys.len());
    for p in polys {
        let mut r = clean_ring(p, 1e-4);
        if r.len() >= 3 && polygon_area(&r) >= 1e-4 {
            ensure_positive_winding(&mut r);
            out.push(r);
        }
    }
    out
}

/// Exact snap-rounded 2D union of simple polygons (`i64` integer grid).
pub fn boolean_union(polys: &[Vec<P2>]) -> Vec<Shape2D> {
    let subj = clean_positive_contours(polys);
    if subj.is_empty() {
        return Vec::new();
    }
    let empty: Vec<Vec<P2>> = Vec::new();
    let res = subj.overlay_as::<i64>(&empty, OverlayRule::Union, FillRule::NonZero);
    shapes_from_overlay(res)
}

/// Exact snap-rounded 2D boolean difference `subjects \ clips` (`i64` integer grid).
pub fn boolean_difference(subjects: &[Shape2D], clips: &[Vec<P2>]) -> Vec<Shape2D> {
    if subjects.is_empty() {
        return Vec::new();
    }
    let subj_shapes: Vec<Vec<Vec<P2>>> = subjects.iter().map(Shape2D::to_contours).collect();
    let clip_contours = clean_positive_contours(clips);
    if clip_contours.is_empty() {
        return subjects.to_vec();
    }
    let res = subj_shapes.overlay_as::<i64>(&clip_contours, OverlayRule::Difference, FillRule::NonZero);
    shapes_from_overlay(res)
}

/// Exact snap-rounded 2D boolean intersection `subjects ∩ clips` (`i64` integer grid).
pub fn boolean_intersection(subjects: &[Shape2D], clips: &[Vec<P2>]) -> Vec<Shape2D> {
    if subjects.is_empty() || clips.is_empty() {
        return Vec::new();
    }
    let subj_shapes: Vec<Vec<Vec<P2>>> = subjects.iter().map(Shape2D::to_contours).collect();
    let clip_contours = clean_positive_contours(clips);
    if clip_contours.is_empty() {
        return Vec::new();
    }
    let res = subj_shapes.overlay_as::<i64>(&clip_contours, OverlayRule::Intersect, FillRule::NonZero);
    shapes_from_overlay(res)
}

/// Exact snap-rounded 2D polygon offset (`delta_m > 0` expands outward, `delta_m < 0` insets inward),
/// resolving self-intersections and splits automatically via `i_overlay`'s `i64` engine.
pub fn boolean_offset(shapes: &[Shape2D], delta_m: f64) -> Vec<Shape2D> {
    if shapes.is_empty() || delta_m.abs() < 1e-6 {
        return shapes.to_vec();
    }
    let input: Vec<Vec<Vec<P2>>> = shapes.iter().map(Shape2D::to_contours).collect();
    let style = OutlineStyle::new(delta_m).line_join(LineJoin::Miter(2.2));
    let res = input.outline_as::<i64>(&style);
    shapes_from_overlay(res)
}

/// True if point `p` lies inside `shape.outer` and outside every hole of `shape`.
pub fn point_in_shape(p: P2, shape: &Shape2D) -> bool {
    point_in_polygon(p, &shape.outer) && !shape.holes.iter().any(|h| point_in_polygon(p, h))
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
    fn exact_booleans_handle_alley_indented_block_difference_and_offset() {
        // Closed square road frame [0..100] x [0..100] with road width 10, PLUS a dead-end alley
        // poking 35 m into the middle of the block from the south edge!
        let south = vec![[0.0, 0.0], [100.0, 0.0], [100.0, 10.0], [0.0, 10.0]];
        let north = vec![[0.0, 90.0], [100.0, 90.0], [100.0, 100.0], [0.0, 100.0]];
        let west = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 100.0], [0.0, 100.0]];
        let east = vec![[90.0, 0.0], [100.0, 0.0], [100.0, 100.0], [90.0, 100.0]];
        let alley = vec![[47.0, 5.0], [53.0, 5.0], [53.0, 45.0], [47.0, 45.0]];

        let unified = boolean_union(&[south, north, west, east, alley]);
        assert_eq!(unified.len(), 1, "connected road frame must union into 1 shape");
        assert_eq!(unified[0].holes.len(), 1, "alley-indented block must survive as 1 exact hole");
        let mut block_ring = unified[0].holes[0].clone();
        ensure_positive_winding(&mut block_ring);
        // Full 80x80 = 6400 minus 6x35 = 210 alley indentation = 6190 m^2!
        assert!(
            (polygon_area(&block_ring) - 6190.0).abs() < 0.5,
            "expected alley-indented block area 6190, got {}",
            polygon_area(&block_ring)
        );

        let block_shape = Shape2D::from_outer(block_ring).unwrap();
        let inset = boolean_offset(&[block_shape.clone()], -3.0);
        assert_eq!(inset.len(), 1);
        assert!(
            inset[0].area() < block_shape.area() - 500.0 && inset[0].area() > 4000.0,
            "expected exact inward inset area, got {}",
            inset[0].area()
        );

        // Subtract a building inside the block.
        let bldg = vec![[15.0, 55.0], [40.0, 55.0], [40.0, 85.0], [15.0, 85.0]];
        let open = boolean_difference(&inset, &[bldg]);
        assert!(!open.is_empty());
        assert!(
            (open.iter().map(Shape2D::area).sum::<f64>() - (inset[0].area() - 750.0)).abs() < 1.0,
            "building subtraction area mismatch"
        );
    }
}
