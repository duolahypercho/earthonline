//! Clip in two passes without filling the voids from the first pass.
use crate::geom2d::{P2, PolyShape, bbox, poly_clip_to_rect, poly_difference};

/// A short path may lie wholly inside a corner apron. The second pass
/// subtracts the neighbouring walks. Their union must never restore that
/// path's footprint. Split at the voids so consumers of exterior contours
/// (curb stitching, navigation and collision) also see the cutouts.
pub(super) fn remaining(
    outer: Vec<P2>,
    holes: Vec<Vec<P2>>,
    neighbours: &[Vec<P2>],
) -> Vec<PolyShape> {
    if holes.is_empty() {
        return if neighbours.is_empty() {
            vec![PolyShape { outer, holes }]
        } else {
            poly_difference(&outer, neighbours)
        };
    }
    let (lo, hi) = bbox(&outer);
    let axis = usize::from(hi[1] - lo[1] > hi[0] - lo[0]);
    let mut cuts = vec![lo[axis] - 1., hi[axis] + 1.];
    for hole in &holes {
        let (a, b) = bbox(hole);
        cuts.push((a[axis] + b[axis]) * 0.5);
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let mut avoid = holes;
    avoid.extend_from_slice(neighbours);
    let mut parts = Vec::new();
    for pair in cuts.windows(2) {
        let mut a = lo.map(|v| v - 1.);
        let mut b = hi.map(|v| v + 1.);
        a[axis] = pair[0];
        b[axis] = pair[1];
        for slice in poly_clip_to_rect(&outer, a[0], a[1], b[0], b[1]) {
            parts.extend(poly_difference(&slice.outer, &avoid));
        }
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom2d::{poly_overlap_area, polygon_area};
    #[test]
    fn enclosed_path_stays_open_after_neighbouring_sidewalk_is_subtracted() {
        let rect =
            |x: f64, y: f64, w: f64, h: f64| vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h]];
        let along = [[1., 0.], [0., 1.]];
        for direction in along {
            let warp = |mut p: Vec<P2>| {
                for [x, y] in &mut p {
                    (*x, *y) = (
                        direction[0] * *x - direction[1] * *y - 7500.,
                        direction[1] * *x + direction[0] * *y + 4700.,
                    );
                }
                p
            };
            let outer = warp(rect(0., 0., 20., 3.));
            let holes = [
                warp(rect(2., 0.35, 1.829, 0.61)),
                warp(rect(12.6, 1.25, 2., 1.)),
            ];
            let joined = warp(rect(18., -1., 4., 2.5));
            for neighbours in [vec![], vec![joined.clone()]] {
                let remainder = remaining(outer.clone(), holes.to_vec(), &neighbours);
                let expected = 60. - 1.829 * 0.61 - 2. - 3. * neighbours.len() as f64;
                let area: f64 = remainder.iter().map(|r| polygon_area(&r.outer)).sum();
                assert!((area - expected).abs() < 1.0e-4, "{area} vs {expected}");
                for (i, part) in remainder.iter().enumerate() {
                    assert!(part.holes.is_empty());
                    for other in holes
                        .iter()
                        .chain(neighbours.iter())
                        .chain(remainder[..i].iter().map(|s| &s.outer))
                    {
                        assert!(poly_overlap_area(&part.outer, other) < 1.0e-6);
                    }
                }
            }
        }
    }
}
