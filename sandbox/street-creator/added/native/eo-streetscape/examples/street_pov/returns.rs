//! On a hillside a protected curb return separates the ramp from an
//! uphill sidewalk. Continue across the level landing behind it instead
//! of taking a diagonal step over the cheek of the ramp.
use super::{PlannedWalk, SpatialTriGrid, SurfaceTag};
use eo_streetscape::geom2d::{P2, add, dist, dot, normalize, project_point_to_segment, scale, sub};

#[derive(Debug, Clone, Copy)]
pub(super) struct Edge {
    lip: P2,
    heel: P2,
}

pub(super) fn raised_sides(grid: &SpatialTriGrid) -> Vec<Edge> {
    let mut edges = Vec::new();
    for t in grid.tris.iter().filter(|t| t.tag == SurfaceTag::CurbRamp) {
        for i in 0..3 {
            let (a, b, c) = (t.v[i], t.v[(i + 1) % 3], t.v[(i + 2) % 3]);
            let (p, q) = ([a[0], a[1]], [b[0], b[1]]);
            if dist(p, q) < 0.55 {
                continue;
            }
            let [dx, dy] = normalize(sub(q, p));
            let mut n = [-dy, dx];
            if dot(n, sub([c[0], c[1]], p)) > 0. {
                n = scale(n, -1.);
            }
            let gap = |f: f64| {
                let k = add(add(p, scale(sub(q, p), f)), scale(n, 0.012));
                let z = a[2] + f * (b[2] - a[2]);
                let (h, tag) = grid.raycast_down(k[0], k[1], z + 0.35)?;
                matches!(
                    tag,
                    SurfaceTag::Sidewalk | SurfaceTag::CurbTop | SurfaceTag::CurbTopRed
                )
                .then_some(h - z)
            };
            let Some(mid) = gap(0.5) else {
                continue;
            };
            if mid < 0.012 {
                continue;
            }
            let (Some(start), Some(end)) = (gap(0.12), gap(0.88)) else {
                continue;
            };
            if start.max(end) < 0.025 || start.min(end) > 0.035 {
                continue;
            }
            edges.push(if start > end {
                Edge { lip: p, heel: q }
            } else {
                Edge { lip: q, heel: p }
            });
        }
    }
    edges
}

/// The offset is along the ramp, perpendicular to the protected step's
/// open end. The road crossing, selected by the band solver, stays pinned.
pub(super) fn behind(
    sides: &[Edge],
    walk: &PlannedWalk,
    stations: &[f64],
    half_width: f64,
) -> Vec<(f64, f64, P2)> {
    let mut out = Vec::new();
    for &Edge { lip, heel } in sides {
        let dir = normalize(sub(heel, lip));
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut shift: f64 = 0.;
        for (i, w) in walk.waypoints_xy.windows(2).enumerate() {
            if stations[i + 1] >= walk.crosswalk_start_s - 3.
                && stations[i] <= walk.crosswalk_end_s + 3.
            {
                continue;
            }
            let (a, b) = (w[0], w[1]);
            let ds = stations[i + 1] - stations[i];
            if ds < 1e-5 || dot(normalize(sub(b, a)), dir).abs() > 0.9 {
                continue;
            }
            let steps = (ds / 0.075).ceil() as usize;
            for k in 0..=steps {
                let f = k as f64 / steps as f64;
                let q = add(a, scale(sub(b, a), f));
                if project_point_to_segment(q, lip, heel).2 > half_width {
                    continue;
                }
                let s = stations[i] + f * ds;
                lo = lo.min(s);
                hi = hi.max(s);
                shift = shift.max(dot(sub(heel, q), dir) + half_width);
            }
        }
        if lo <= hi && shift > 0. && shift < dist(lip, heel) + 2. * half_width {
            out.push((lo, hi, scale(dir, shift)));
        }
    }
    // Two raised cheeks may describe a single cut; use one displacement.
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut spans: Vec<(f64, f64, P2)> = vec![];
    for (lo, hi, offset) in out {
        if let Some((_, last, delta)) = spans.last_mut()
            && lo <= *last + 2. * half_width
            && dot(normalize(offset), normalize(*delta)) > 0.9
        {
            *last = hi.max(*last);
            if dot(offset, offset) > dot(*delta, *delta) {
                *delta = offset;
            }
        } else {
            spans.push((lo, hi, offset));
        }
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transverse_walk_uses_the_open_end_of_paired_cheeks() {
        let walk = PlannedWalk {
            waypoints_xy: vec![[0., 0.], [10., 0.], [30., 0.]],
            doorway_xy: [0.; 2],
            doorway_out_xy: [0.; 2],
            doorway_building_id: None,
            corner_s: 14.,
            crosswalk_start_s: 18.,
            crosswalk_end_s: 24.,
            crosswalk_width_m: 2.,
            crosswalk_length_m: 6.,
        };
        let edges = [4.4, 5.6, 19.].map(|x| Edge {
            lip: [x, 1.7],
            heel: [x, -0.3],
        });
        let spans = behind(&edges, &walk, &[0., 10., 30.], 0.61);
        assert_eq!(spans.len(), 1);
        let (begin, end, delta) = spans[0];
        assert!(begin < 4.4 && end > 5.6);
        assert!((delta[1] + 0.91).abs() < 1e-7 && delta[0] == 0.);
    }
}
