//! One normalized set of road-letter shapes for both native street builders.
use super::*;
/// Strictly non-overlapping, single-struck convex-quad strokes in `[0, 1] × [0, 1]` glyph space
/// (`gx`: left->right, `gy`: bottom->top) so every `"BUS ONLY"` character renders razor-sharp
/// with true diagonal `'N'` and angled-V `'Y'` strokes and zero overlapping corner artifacts.
pub fn glyph_quads(ch: char) -> &'static [[(f64, f64); 4]] {
    const T: f64 = 0.20;
    const H: f64 = 0.13;
    const HALF_H: f64 = 0.5 * H;
    const DIAG_H: f64 = 0.19;
    match ch {
        'B' => &[
            [(0.0, 0.0), (T, 0.0), (T, 1.0), (0.0, 1.0)],
            [(T, 1.0 - H), (1.0 - T, 1.0 - H), (1.0 - T, 1.0), (T, 1.0)],
            [
                (T, 0.5 - HALF_H),
                (1.0 - T, 0.5 - HALF_H),
                (1.0 - T, 0.5 + HALF_H),
                (T, 0.5 + HALF_H),
            ],
            [(T, 0.0), (1.0 - T, 0.0), (1.0 - T, H), (T, H)],
            [
                (1.0 - T, 0.5),
                (1.0, 0.5 + HALF_H),
                (1.0, 1.0 - HALF_H),
                (1.0 - T, 1.0),
            ],
            [
                (1.0 - T, 0.0),
                (1.0, HALF_H),
                (1.0, 0.5 - HALF_H),
                (1.0 - T, 0.5),
            ],
        ],
        'U' => &[
            [(0.0, H), (T, H), (T, 1.0), (0.0, 1.0)],
            [(1.0 - T, H), (1.0, H), (1.0, 1.0), (1.0 - T, 1.0)],
            [(0.0, 0.0), (1.0, 0.0), (1.0, H), (0.0, H)],
        ],
        'S' => &[
            [(0.0, 1.0 - H), (1.0, 1.0 - H), (1.0, 1.0), (0.0, 1.0)],
            [
                (0.0, 0.5 + HALF_H),
                (T, 0.5 + HALF_H),
                (T, 1.0 - H),
                (0.0, 1.0 - H),
            ],
            [
                (0.0, 0.5 - HALF_H),
                (1.0, 0.5 - HALF_H),
                (1.0, 0.5 + HALF_H),
                (0.0, 0.5 + HALF_H),
            ],
            [
                (1.0 - T, H),
                (1.0, H),
                (1.0, 0.5 - HALF_H),
                (1.0 - T, 0.5 - HALF_H),
            ],
            [(0.0, 0.0), (1.0, 0.0), (1.0, H), (0.0, H)],
        ],
        'O' => &[
            [(0.0, H), (T, H), (T, 1.0 - H), (0.0, 1.0 - H)],
            [(1.0 - T, H), (1.0, H), (1.0, 1.0 - H), (1.0 - T, 1.0 - H)],
            [(0.0, 1.0 - H), (1.0, 1.0 - H), (1.0, 1.0), (0.0, 1.0)],
            [(0.0, 0.0), (1.0, 0.0), (1.0, H), (0.0, H)],
        ],
        'N' => &[
            [(0.0, 0.0), (T, 0.0), (T, 1.0), (0.0, 1.0)],
            [(1.0 - T, 0.0), (1.0, 0.0), (1.0, 1.0), (1.0 - T, 1.0)],
            [
                (T, 1.0 - DIAG_H),
                (1.0 - T, 0.0),
                (1.0 - T, DIAG_H),
                (T, 1.0),
            ],
        ],
        'L' => &[
            [(0.0, H), (T, H), (T, 1.0), (0.0, 1.0)],
            [(0.0, 0.0), (1.0, 0.0), (1.0, H), (0.0, H)],
        ],
        'Y' => &[
            [(0.0, 1.0), (0.5 - 0.5 * T, 0.48), (0.5, 0.48), (T, 1.0)],
            [
                (1.0 - T, 1.0),
                (0.5, 0.48),
                (0.5 + 0.5 * T, 0.48),
                (1.0, 1.0),
            ],
            [
                (0.5 - 0.5 * T, 0.0),
                (0.5 + 0.5 * T, 0.0),
                (0.5 + 0.5 * T, 0.48),
                (0.5 - 0.5 * T, 0.48),
            ],
        ],
        _ => &[],
    }
}

/// Split each painted face wherever another stroke ends on its edge.
/// A long edge and a short one meeting mid-span round independently in
/// world coordinates. Reusing their actual common endpoint keeps every
/// joint closed, including bevels on a sloping road.
fn aligned_faces(letter: char) -> Vec<[P2; 4]> {
    let mut faces: Vec<_> = glyph_quads(letter)
        .iter()
        .map(|q| q.map(|(u, v)| [u, v]))
        .collect();
    // Blunt the two very narrow unpainted inside corners of the N and
    // the fork of the Y. These are the ends of the cutouts in a stencil,
    // not overlapping strokes. Keep the full diagonals and outside edges.
    match letter {
        'N' => {
            let [a, b, c, d] = faces.pop().unwrap();
            let step = 1. / 6.;
            let at = |p, q, s| add(p, scale(sub(q, p), s));
            let l = at(a, b, step);
            let r = at(a, b, 1. - step);
            let u = at(d, c, step);
            let v = at(d, c, 1. - step);
            faces.extend([
                [[a[0], l[1]], l, u, d],
                [l, r, v, u],
                [r, b, [c[0], v[1]], v],
            ]);
        }
        'Y' => {
            let [a, b, c, d] = faces[0];
            let [e, f, g, h] = faces[1];
            let p = add(c, scale(sub(d, c), 0.25));
            let q = add(f, scale(sub(e, f), 0.25));
            faces[0] = [a, b, p, d];
            faces[1] = [e, q, g, h];
            faces.push([b, g, q, p]);
        }
        _ => {}
    }
    let mut i = 0;
    while i < faces.len() {
        let mut face = faces[i];
        let mut split = false;
        for _ in 0..4 {
            let [a, b, c, d] = face;
            let ab = sub(b, a);
            let ab2 = ab[0] * ab[0] + ab[1] * ab[1];
            let cut = faces.iter().flatten().find_map(|&point| {
                let ap = sub(point, a);
                let t = (ab[0] * ap[0] + ab[1] * ap[1]) / ab2;
                (cross(ab, ap).abs() < 1e-12 && t > 1e-8 && t < 1. - 1e-8).then_some((point, t))
            });
            if let Some((p, t)) = cut {
                let q = add(d, scale(sub(c, d), t));
                faces[i] = [a, p, q, d];
                faces.push([p, b, c, q]);
                // A new opposite corner can also meet an earlier stroke.
                split = true;
                break;
            }
            face.rotate_left(1);
        }
        i = if split { 0 } else { i + 1 };
    }
    faces
}

/// A closed, positively wound four-sided TurnArrow cell is a solid
/// painted face, including its true corners. Open paths remain strokes.
pub(super) fn cells(letter: char, origin: P2, across: P2, forward: P2) -> Vec<([P2; 5], f64)> {
    aligned_faces(letter)
        .into_iter()
        .map(|quad| {
            let mut q = quad.map(|[u, v]| add(origin, add(scale(across, u), scale(forward, v))));
            if cross(sub(q[1], q[0]), sub(q[2], q[0])) < 0. {
                q.reverse();
            }
            // Follow the longer sides. Thin horizontal and vertical strokes
            // need different widths when viewed from a driver's eye.
            if dist(q[0], q[1]) + dist(q[3], q[2]) < dist(q[0], q[3]) + dist(q[1], q[2]) {
                q.rotate_left(1);
            }
            let width = (dist(q[0], q[3]) + dist(q[1], q[2])) * 0.5;
            ([q[0], q[1], q[2], q[3], q[0]], width)
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) struct PaintCell([P2; 4]);

impl PaintCell {
    pub(crate) fn from_spec(m: &MarkingSpec) -> Option<Self> {
        if m.kind != MarkingKind::TurnArrow
            || m.dashed
            || m.points.len() != 5
            || m.points[0] != m.points[4]
        {
            return None;
        }
        Some(Self([m.points[0], m.points[1], m.points[2], m.points[3]]))
    }

    /// A paint face is already the full footprint. The ordinary polyline
    /// clipper densifies the perimeter and would stroke it a second time.
    /// Allow a cell to straddle touching road tiles, never an actual gap.
    pub(crate) fn supported(self, pavement: &[&[P2]]) -> bool {
        let polygons: Vec<_> = pavement.iter().map(|p| p.to_vec()).collect();
        crate::geom2d::poly_difference(&self.0, &polygons).is_empty()
    }

    pub(crate) fn axis(self) -> Vec<P2> {
        vec![self.point(0., 0.5), self.point(1., 0.5)]
    }

    pub(crate) fn point(self, along: f64, across: f64) -> P2 {
        let [a, b, c, d] = self.0;
        let lerp = |p, q, t| add(scale(p, 1. - t), scale(q, t));
        lerp(lerp(a, b, along), lerp(d, c, along), across)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom2d::{poly_overlap_area, poly_union, signed_area};

    #[test]
    fn transit_cells_require_continuous_support_across_road_tiles() {
        let cell = PaintCell([[0., 0.], [1., 0.], [1., 0.2], [0., 0.2]]);
        let tile = |a, b| [[a, -1.], [b, -1.], [b, 1.], [a, 1.]];
        assert!(cell.supported(&[&tile(-1., 0.5), &tile(0.5, 2.)]));
        assert!(!cell.supported(&[&tile(-1., 0.49), &tile(0.51, 2.)]));
        assert!(!cell.supported(&[&tile(-1., 0.92)]));
    }

    #[test]
    fn transit_paint_is_joined_before_and_after_crown_subdivision() {
        let forward = scale([0.8, -0.6], 2.438);
        let across = scale([0.6, 0.8], 0.52);
        for letter in "BUSONLY".chars() {
            let mut shapes = Vec::new();
            for (points, width_m) in cells(letter, [-5701.35, 5011.96], across, forward) {
                let mark = MarkingSpec {
                    id: 1,
                    kind: MarkingKind::TurnArrow,
                    color_rgb: [255; 3],
                    width_m,
                    dashed: false,
                    points: points.to_vec(),
                    level_id: 0,
                };
                let q = PaintCell::from_spec(&mark).unwrap();
                let whole = signed_area(&points[..4]);
                assert!(whole > 1e-4 && width_m > 0.05);
                let mut sum = 0.;
                for i in 0..5 {
                    let a = i as f64 / 5.;
                    let b = (i + 1) as f64 / 5.;
                    let cut = vec![
                        q.point(a, 0.),
                        q.point(b, 0.),
                        q.point(b, 1.),
                        q.point(a, 1.),
                    ];
                    assert!(signed_area(&cut) > 0.);
                    sum += signed_area(&cut);
                }
                assert!((whole - sum).abs() < 1e-6);
                shapes.push(points[..4].to_vec());
            }
            let outlines = poly_union(&shapes);
            assert_eq!(outlines.len(), 1, "detached strokes in {letter}");
            for (i, q) in shapes.iter().enumerate() {
                for r in &shapes[..i] {
                    assert!(poly_overlap_area(q, r) < 1e-5, "repeated paint in {letter}");
                }
            }
        }
    }
}
