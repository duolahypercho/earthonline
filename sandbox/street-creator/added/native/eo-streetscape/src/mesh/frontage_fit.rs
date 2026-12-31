//! Reconcile cooked approaches with the final street-facing footprint.
//! Run before adding precast foundations. Never adjust the wall to clear
//! an apron that was itself fitted to an earlier version of the wall.
use super::{walk_cut::weights, WalkExtension};
use crate::geom2d::{
    bbox, bboxes_overlap, poly_difference, poly_offset, poly_overlap_area, signed_area,
    triangulate_polygon, P2,
};
use anyhow::{ensure, Result};

impl WalkExtension {
    /// All plan coordinates use the same local east/north frame as triangles.
    /// Only cut faces which actually cross a wall. Match the 1.5 mm joint
    /// used in the apron cook, giving the final f32 vertices room to round.
    pub fn fit_wall_edges(&mut self, walls: &[Vec<P2>]) -> Result<()> {
        let masks: Vec<_> = walls
            .iter()
            .filter(|w| w.len() >= 3)
            .map(|w| (bbox(w), w))
            .collect();
        let first = self.precast_from.unwrap_or(self.triangles.len());
        ensure!(
            first <= self.triangles.len(),
            "invalid precast foundation range"
        );
        let mut out = Vec::with_capacity(self.triangles.len());
        for &face in &self.triangles[..first] {
            let base = face.map(|[e, n, _]| [e, n]);
            let bounds = bbox(&base);
            let mut clips = Vec::new();
            for (limit, wall) in &masks {
                if bboxes_overlap(bounds, *limit, 0.) && poly_overlap_area(&base, wall) > 0. {
                    let shapes = poly_offset(wall, 0.0015);
                    ensure!(!shapes.is_empty(), "wall clearance offset failed");
                    clips.extend(shapes.into_iter().map(|s| s.outer));
                }
            }
            if clips.is_empty() {
                out.push(face);
                continue;
            }
            let area = signed_area(&base);
            ensure!(area.abs() > 1e-10, "collapsed apron at building boundary");
            for piece in poly_difference(&base, &clips) {
                let (points, tris) = triangulate_polygon(&piece.outer, &piece.holes);
                for t in tris {
                    let mut xy = t.map(|i| points[i]);
                    let a = signed_area(&xy);
                    if a.abs() < 1e-9 {
                        continue;
                    }
                    if a.signum() != area.signum() {
                        xy.swap(1, 2);
                    }
                    out.push(xy.map(|p| {
                        let [a, b, c] = weights(base, p);
                        [p[0], p[1], a * face[0][2] + b * face[1][2] + c * face[2][2]]
                    }));
                }
            }
        }
        if self.precast_from.is_some() {
            self.precast_from = Some(out.len());
        }
        out.extend_from_slice(&self.triangles[first..]);
        self.triangles = out;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontage_fit_preserves_sloping_threshold_and_precast_range() {
        let wall = vec![[0., 0.], [2., 0.], [2., 2.], [0., 2.]];
        let pour = [[3., 0., 1.], [4., 0., 1.], [3., 1., 1.]];
        let touch = [[-1., 0., 1.], [0., 0., 2.], [-1., 1., 3.]];
        let mut plan = WalkExtension {
            triangles: vec![[[-1., 0., 1.], [1., 0., 3.], [-1., 2., 5.]], touch, pour],
            precast_from: Some(2),
            ..Default::default()
        };
        plan.fit_wall_edges(std::slice::from_ref(&wall)).unwrap();
        let before = plan.triangles.clone();
        assert_eq!(plan.precast_from, Some(before.len() - 1));
        assert_eq!(before.last(), Some(&pour));
        assert_eq!(before[before.len() - 2], touch);
        let mut area = 0.;
        for t in &before[..before.len() - 2] {
            let plane = t.map(|p| [p[0], p[1]]);
            assert_eq!(poly_overlap_area(&plane, &wall), 0.);
            assert!(signed_area(&plane) > 0.);
            area += signed_area(&plane);
            for &[x, y, z] in t {
                assert!((z - (2. + x + 2. * y)).abs() < 1e-7);
            }
        }
        assert!((area - 1.5).abs() < 0.003);
        plan.fit_wall_edges(&[wall]).unwrap();
        assert_eq!(plan.triangles, before);
    }
}
