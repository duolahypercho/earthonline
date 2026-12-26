//! Grade curb cuts from the actual road lip, including the part of the
//! grade already used up by the street's slope. A short curb cut may
//! require a depressed landing. Continue it into the surrounding sidewalk
//! so the top edge of the cut cannot become a step.
use crate::geom2d::{P2, dist, dot, normalize, project_point_to_segment, sub};
use std::collections::BTreeMap;

/// The ramp's heel is the physical cut boundary. A clipped sidewalk can
/// introduce extra vertices on that boundary, so use the same piecewise
/// grade as the ramp instead of resampling the terrain on each side.
#[derive(Default)]
pub(super) struct Heels {
    cells: BTreeMap<(i32, i32), Vec<[[f64; 3]; 2]>>,
}

impl Heels {
    fn cell(p: P2) -> (i32, i32) {
        ((p[0] / 2.).floor() as i32, (p[1] / 2.).floor() as i32)
    }

    pub fn add(&mut self, edge: [[f64; 3]; 2]) {
        let [a, b] = edge;
        let (x0, z0) = Self::cell([a[0].min(b[0]) - 0.001, a[2].min(b[2]) - 0.001]);
        let (x1, z1) = Self::cell([a[0].max(b[0]) + 0.001, a[2].max(b[2]) + 0.001]);
        for x in x0..=x1 {
            for z in z0..=z1 {
                self.cells.entry((x, z)).or_default().push(edge);
            }
        }
    }

    pub fn join(&self, p: P2, original: f64) -> f64 {
        let Some(edges) = self.cells.get(&Self::cell(p)) else {
            return original;
        };
        let mut best = (0.0005, original);
        for &[a, b] in edges {
            let (_, t, d) = project_point_to_segment(p, [a[0], a[2]], [b[0], b[2]]);
            if d < best.0 {
                best = (d, a[1] + (b[1] - a[1]) * t);
            }
        }
        best.1
    }
}

/// Split a sidewalk face along its measured boundary instead of filling the
/// tiny space between a long chord and a sampled kerb with sliver triangles.
/// All original points, heights, attributes and outer edges survive.
pub(super) fn split_walk_edges(
    points: &[[f32; 3]],
    indices: &mut [u32],
    kinds: &[super::SurfaceKind],
) {
    for surface in [super::SurfaceKind::Sidewalk, super::SurfaceKind::Gutter] {
        split_chord_edges(points, indices, kinds, surface);
    }
}

fn split_chord_edges(
    points: &[[f32; 3]],
    indices: &mut [u32],
    kinds: &[super::SurfaceKind],
    surface: super::SurfaceKind,
) {
    type Edge = (u32, u32);
    let edge = |a: u32, b: u32| (a.min(b), a.max(b));
    let xy = |i: u32| {
        let v = points[i as usize];
        [v[0] as f64, v[2] as f64]
    };
    let mut slivers = BTreeMap::<Edge, (usize, u32)>::new();
    let mut shared = std::collections::BTreeSet::new();
    for (face, (tri, kind)) in indices.chunks_exact(3).zip(kinds).enumerate() {
        if *kind != surface {
            continue;
        }
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        let sides = [(a, b, c), (b, c, a), (c, a, b)];
        let &(u, v, w) = sides
            .iter()
            .max_by(|&(l, r, _), &(p, q, _)| dist(xy(*l), xy(*r)).total_cmp(&dist(xy(*p), xy(*q))))
            .unwrap();
        let (_, t, d) = project_point_to_segment(xy(w), xy(u), xy(v));
        if d <= 0.0005 && t > 0. && t < 1. {
            if slivers.insert(edge(u, v), (face, w)).is_some() {
                shared.insert(edge(u, v));
            }
        }
    }
    if slivers.is_empty() {
        return;
    }
    let mut supports = BTreeMap::<Edge, (usize, u32, u32, u32)>::new();
    for (face, (tri, kind)) in indices.chunks_exact(3).zip(kinds).enumerate() {
        if *kind != surface {
            continue;
        }
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
            let key = edge(i, j);
            let Some(&(sliver, _)) = slivers.get(&key) else {
                continue;
            };
            if sliver != face && supports.insert(key, (face, i, j, k)).is_some() {
                shared.insert(key);
            }
        }
    }
    let thin: std::collections::BTreeSet<_> = slivers.values().map(|p| p.0).collect();
    let mut used = std::collections::BTreeSet::new();
    for &key in slivers.keys() {
        let Some(&(host, a, b, tip)) = supports.get(&key) else {
            continue;
        };
        if shared.contains(&key)
            || thin.contains(&host)
            || used.contains(&host)
            || dist(xy(a), xy(b)) < 1.
        {
            continue;
        }
        let mut stack = vec![(a, b)];
        let mut chain = vec![a];
        let mut faces = vec![host];
        let mut valid = true;
        while let Some((u, v)) = stack.pop() {
            if let Some(&(face, middle)) = slivers.get(&edge(u, v)) {
                if shared.contains(&edge(u, v)) || used.contains(&face) || faces.contains(&face) {
                    valid = false;
                    break;
                }
                faces.push(face);
                stack.push((middle, v));
                stack.push((u, middle));
            } else {
                chain.push(v);
            }
        }
        if !valid || chain.len() != faces.len() + 1 {
            continue;
        }
        let mut previous = 0.;
        let mut off_grade = false;
        for &mid in &chain[1..chain.len() - 1] {
            let (_, t, d) = project_point_to_segment(xy(mid), xy(a), xy(b));
            if d > 0.0005 || t <= previous || t >= 1. {
                valid = false;
                break;
            }
            let start = points[a as usize][1];
            let end = points[b as usize][1];
            let chord_height = start + (end - start) * t as f32;
            off_grade |= (points[mid as usize][1] - chord_height).abs() > 0.001;
            previous = t;
        }
        if !valid || !off_grade {
            continue;
        }
        let turn = |u: u32, v: u32| {
            let left = sub(xy(v), xy(u));
            let right = sub(xy(tip), xy(u));
            left[0] * right[1] - left[1] * right[0]
        };
        let sign = turn(a, b).signum();
        if !chain
            .windows(2)
            .all(|pair| turn(pair[0], pair[1]) * sign > 0.)
        {
            continue;
        }
        for (face, pair) in faces.into_iter().zip(chain.windows(2)) {
            indices[3 * face..3 * face + 3].copy_from_slice(&[pair[0], pair[1], tip]);
            used.insert(face);
        }
    }
}

/// A bike strip can be clipped into two pieces at a road-to-path mouth.
/// In this case the two lanes each own a vertex at the split. Project the
/// mid-edge sample onto its actual chord, keeping the original endpoints.
pub(super) fn align_bike_splits(
    points: &mut [[f32; 3]],
    indices: &[u32],
    kinds: &[super::SurfaceKind],
) {
    let xy = |p: [f32; 3]| [p[0] as f64, p[2] as f64];
    let mut corrections = BTreeMap::new();
    for (row, kind) in indices.chunks_exact(3).zip(kinds) {
        if *kind != super::SurfaceKind::BikeLane {
            continue;
        }
        let [a, b, c] = [row[0], row[1], row[2]].map(|i| points[i as usize]);
        for (p, q, r, index) in [(a, b, c, row[0]), (b, c, a, row[1]), (c, a, b, row[2])] {
            let (_, t, d) = project_point_to_segment(xy(p), xy(q), xy(r));
            if d > 0.0005 || !(0.1..=0.9).contains(&t) || dist(xy(q), xy(r)) < 1. {
                continue;
            }
            let level = q[1] + t as f32 * (r[1] - q[1]);
            let delta = (level - p[1]).abs();
            if delta > 0.001 && delta < 0.005 {
                corrections.insert(index as usize, level);
            }
        }
    }
    for (i, elevation) in corrections {
        points[i][1] = elevation;
    }
}

pub(super) struct Landing {
    left: P2,
    axis: P2,
    width: f64,
    outward: P2,
    run: f64,
    drop: f64,
    fade: f64,
}

impl Landing {
    pub fn grade(
        front: &[P2; 9],
        back: &[P2; 9],
        mut lip: impl FnMut(P2) -> f64,
        heel: [f64; 2],
        slope: f64,
    ) -> Option<Self> {
        let width = dist(back[0], back[8]);
        let run = dist(front[0], back[0]).min(dist(front[8], back[8]));
        if width < 0.2 || run < 0.25 || slope <= 0. {
            return None;
        }
        let mut drop = 0.0_f64;
        for (i, (&from, &to)) in front.iter().zip(back).enumerate() {
            let z = heel[0] + (heel[1] - heel[0]) * i as f64 / 8.;
            drop = drop.max(z - lip(from) - slope * dist(from, to));
        }
        if drop < 0.001 {
            return None;
        }
        let axis = normalize(sub(back[8], back[0]));
        let outward = normalize(sub(back[0], front[0]));
        Some(Self {
            left: back[0],
            axis,
            width,
            outward,
            run,
            drop,
            // The steepest point of smoothstep has derivative 1.5.
            fade: (1.5 * drop / slope).max(width),
        })
    }

    fn lowering(&self, p: P2, edge: f64) -> f64 {
        let v = sub(p, self.left);
        let a = dot(v, self.axis);
        let depth = dot(v, self.outward);
        if depth <= -self.run || depth > self.fade || a < -self.fade || a > self.width + self.fade {
            return 0.;
        }
        let along = (1. + depth / self.run).clamp(0., 1.);
        let past = (a - a.clamp(0., self.width)).hypot(depth.max(0.));
        let t = (1. - past / self.fade).clamp(0., 1.);
        let bank = (edge / self.run).clamp(0., 1.);
        // Ease in at the kerb and out at the landing. A hard change of
        // derivative at the heel would twist narrow adjoining triangles.
        let x = along.min(bank);
        self.drop * x * x * (3. - 2. * x) * t * t * (3. - 2. * t)
    }
}

pub(super) fn sidewalk(landings: &[Landing], p: P2, edge: f64, original: f64) -> f64 {
    original
        - landings
            .iter()
            .map(|l| l.lowering(p, edge))
            .fold(0., f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bike_split_inherits_its_own_chord_without_moving_the_ends() {
        let mut points = [[-2., 0.58, 0.], [2., 0.28, 0.], [0., 0.434, 0.00008]];
        let original = points;
        align_bike_splits(
            &mut points,
            &[0, 1, 2],
            &[super::super::SurfaceKind::BikeLane],
        );
        assert_eq!(points[..2], original[..2]);
        assert!((points[2][1] - 0.43).abs() < 1e-6);
        assert_eq!(points[2][2], original[2][2]);
    }

    #[test]
    fn gutter_midpoint_keeps_the_channel_profile_on_its_own_material() {
        use super::super::SurfaceKind::{Gutter, Sidewalk};
        let p = [
            [0., 0., 0.],
            [2.5, -0.11, 0.],
            [1., 0., 0.3],
            [1.25, -0.049, -0.00012],
        ];
        let mut faces = [0, 1, 2, 0, 3, 1];
        let before = faces;
        split_walk_edges(&p, &mut faces, &[Sidewalk, Gutter]);
        assert_eq!(faces, before);
        split_walk_edges(&p, &mut faces, &[Gutter, Gutter]);
        assert_eq!(faces, [0, 3, 2, 3, 1, 2]);
    }

    #[test]
    fn chained_walk_splits_preserve_boundary_heights_and_avoid_slivers() {
        let points = [
            [0., 0.0, 0.],
            [7.3, 0.53, 0.],
            [3.8, 0.21, 1.4],
            [0.22, 0.014, 0.00002],
            [2.58, 0.17, 0.00001],
            [4.94, 0.32, 0.00003],
        ];
        let kinds = [super::super::SurfaceKind::Sidewalk; 4];
        let mut faces = [0, 1, 2, 0, 3, 1, 3, 5, 1, 3, 4, 5];
        split_walk_edges(&points, &mut faces, &kinds);
        assert_eq!(faces, [0, 3, 2, 3, 4, 2, 4, 5, 2, 5, 1, 2]);
        let mut unjoined = [0, 3, 1, 3, 5, 1, 3, 4, 5];
        let old = unjoined;
        split_walk_edges(&points, &mut unjoined, &kinds[1..]);
        assert_eq!(unjoined, old);
    }

    #[test]
    fn heel_grades_do_not_step_at_subdivided_sidewalk_vertices() {
        let mut heels = Heels::default();
        heels.add([[-0.2, 4.662, 2.], [0.2, 4.824, 2.]]);
        assert!((heels.join([0., 2.], 4.84) - 4.743).abs() < 1e-9);
        assert_eq!(heels.join([0., 2.01], 4.84), 4.84);
        assert_eq!(heels.join([-0.2, 1.9], 4.8), 4.8);
        assert_eq!(heels.join([0.21, 2.], 4.8), 4.8);
    }

    #[test]
    fn meets_short_hillside_cut_without_a_step_or_lifting_the_gutter() {
        let front = std::array::from_fn(|i| [i as f64 * 0.15, 0.]);
        let back = front.map(|[x, _]| [x, 1.4]);
        let h = Landing::grade(&front, &back, |p| 0.01 * p[0], [0.28, 0.292], 1. / 12.).unwrap();
        for p in back {
            let dz = h.lowering(p, 1.4);
            assert!((0.28 - dz - 1.4 / 12.).abs() < 1e-7);
            assert!((h.lowering([p[0], 1.40001], 1.40001) - dz).abs() < 1e-7);
        }
        assert_eq!(h.lowering([0., 0.], 0.), 0.);
        assert_eq!(h.lowering([1.1, 0.7], 0.), 0.);
        assert_eq!(h.lowering([0., 20.], 20.), 0.);
        assert!(Landing::grade(&front, &back, |_| 0., [0.1, 0.1], 1. / 12.).is_none());
    }
}
