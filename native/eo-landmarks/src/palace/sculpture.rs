//! Cast ornament. The subjects and their placement follow National Register
//! 04000659 §7 pp. 2–3 and Cheney, An Art-Lover's Guide to the Exposition
//! (1915), p. 70. The mourner leans over the lip as drawn in SF Recreation &
//! Park's Palace of Fine Arts Engineering + Use Study (2013), p. 2. The poses
//! and folds are interpretations at viewing distance, informed by The
//! Sculpture and Mural Decorations of the Exposition (1915), pp. 120–125.

use crate::geometry::{MeshArrays, Rgb, V3, cross, normalise, shade, sub};
use std::f64::consts::TAU;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Figure {
    Mourner,
    Priestess,
    Attic,
}

struct Carving<'a> {
    mesh: &'a mut MeshArrays,
    at: V3,
    scale: V3,
    yaw: (f64, f64),
    color: Rgb,
}

impl Carving<'_> {
    fn world(&self, [x, y, z]: V3) -> V3 {
        let (s, c) = self.yaw;
        let x = x * self.scale[0];
        let z = z * self.scale[2];
        [self.at[0] + c * x - s * z, self.at[1] + self.scale[1] * y, self.at[2] + s * x + c * z]
    }

    // Each station is [x, y, z, half width, half depth]. Rings advance
    // from the foot to the head. Differentiate *after* fitting the carving
    // to its panel so the compressed relief still catches grazing light.
    fn loft(&mut self, path: &[[f64; 5]], sides: usize, cut: Cut) {
        let mut rings = Vec::with_capacity(path.len() * sides);
        for (i, &[x, y, z, w, d]) in path.iter().enumerate() {
            let a = path[i.saturating_sub(1)];
            let b = path[(i + 1).min(path.len() - 1)];
            let tangent = normalise([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
            let (across, forward) = match cut {
                Cut::Limb => {
                    let forward = normalise(cross([1., 0., 0.], tangent));
                    (cross(tangent, forward), forward)
                }
                Cut::Panel => (normalise(cross(tangent, [0., 0., 1.])), [0., 0., 1.]),
                _ => ([1., 0., 0.], [0., 0., 1.]),
            };
            for j in 0..sides {
                let angle = j as f64 * TAU / sides as f64;
                let (sx, sz) = if matches!(cut, Cut::Panel) { (angle.sin(), -angle.cos()) } else { (angle.cos(), angle.sin()) };
                let fold = match cut {
                    // Narrow folds at the hem fan diagonally over the hip.
                    Cut::Robe => {
                        let twist = if y < 0.6 { y * 2.5 } else { 1.5 + (y - 0.6) * 7. };
                        (5. * angle - twist + 0.6 * sx).cos() * (1. - 0.45 * y)
                    }
                    _ => 0.,
                };
                let mut point =
                    std::array::from_fn(|k| [x, y, z][k] + (across[k] * sx * w + forward[k] * sz * d) * (1. + 0.23 * fold));
                if matches!(cut, Cut::Face) {
                    // The brow and nose break the outline of the bowed head.
                    if i == 2 {
                        point[2] += 0.021 * sz.max(0.).powi(24);
                        point[1] -= 0.018 * sz.max(0.);
                    }
                    if i == 3 {
                        point[2] -= 0.039 * (-sz).max(0.).powi(5);
                    }
                }
                rings.push((self.world(point), shade(self.color, 1. + 0.32 * fold.min(0.))));
            }
        }
        let first = self.mesh.vertex_count();
        for row in 0..path.len() {
            let prev = row.saturating_sub(1) * sides;
            let next = (row + 1).min(path.len() - 1) * sides;
            for j in 0..sides {
                let a = row * sides + j;
                let b = row * sides + (j + 1) % sides;
                let c = row * sides + (j + sides - 1) % sides;
                let normal = cross(sub(rings[next + j].0, rings[prev + j].0), sub(rings[b].0, rings[c].0));
                self.mesh.vertex(rings[a].0, normal, rings[a].1);
                if row > 0 {
                    let (i, k) = (first + a as u32, first + b as u32);
                    let step = sides as u32;
                    self.mesh.tri_idx(i - step, i, k);
                    self.mesh.tri_idx(i - step, k, k - step);
                }
            }
        }
        // Flat cap normals use independent vertices after all indexed rings.
        for row in [0, path.len() - 1] {
            let [x, y, z, ..] = path[row];
            let centre = self.world([x, y, z]);
            let ring = &rings[row * sides..(row + 1) * sides];
            let a = sub(ring[0].0, centre);
            let b = sub(ring[1].0, centre);
            let normal = if row == 0 { cross(a, b) } else { cross(b, a) };
            let hub = self.mesh.vertex(centre, normal, self.color);
            for &(point, color) in ring {
                self.mesh.vertex(point, normal, color);
            }
            for j in 0..sides {
                let a = hub + 1 + j as u32;
                let b = hub + 1 + ((j + 1) % sides) as u32;
                if row == 0 {
                    self.mesh.tri_idx(hub, a, b);
                } else {
                    self.mesh.tri_idx(hub, b, a);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Cut {
    Robe,
    Face,
    Axial,
    Limb,
    Panel,
}

pub(super) fn figure(mesh: &mut MeshArrays, at: V3, yaw: f64, height: f64, kind: Figure, color: Rgb) {
    let mut s = Carving { mesh, at, scale: [height; 3], yaw: yaw.sin_cos(), color };
    // The mourners turn their backs on the lagoon and bow into the box.
    // Keep the weight behind the ankles and bend at the waist and neck.
    let bowed = kind == Figure::Mourner;
    let lean = if bowed { 0.103 } else { 0. };
    let hip = if kind == Figure::Attic { 0.03 } else { 0. };
    s.loft(
        &[
            [0., 0., -0.018, 0.119, 0.105],
            [-0.011, 0.065, -0.022, 0.112, 0.102],
            [0., 0.305, 0.012, 0.101, 0.092],
            [hip, 0.510, -0.25 * lean, 0.115, 0.096],
            [hip, 0.640, 0.065 * lean, 0.084, 0.069],
            [0., 0.766, 0.53 * lean, 0.122, 0.091],
            [-hip, 0.824, 0.85 * lean, 0.128, 0.068],
            [-hip, 0.877, lean, 0.048, 0.047],
        ],
        if bowed { 16 } else { 20 },
        Cut::Robe,
    );
    s.loft(
        &[
            [-hip, 0.857, lean, 0.038, 0.042],
            [-hip, 0.881, lean + 0.043, 0.042, 0.046],
            [-hip, 0.927, lean + 0.022, 0.059, 0.075],
            [-hip, 0.968, lean + 0.006, 0.058, 0.064],
            [-hip, 1., lean - 0.007, 0.028, 0.026],
        ],
        if bowed { 8 } else { 12 },
        Cut::Face,
    );
    if !bowed {
        // The hanging folds gather under the belt, over the advancing knee.
        for fold in [-1., 0., 1.] {
            s.loft(
                &[
                    [0.070 * fold, 0.022, 0.067, 0.023, 0.029],
                    [0.055 * fold + 0.014, 0.33, 0.087, 0.018, 0.033],
                    [0.032 * fold + hip, 0.602, 0.058, 0.011, 0.020],
                ],
                4,
                Cut::Axial,
            );
        }
    }
    for side in [-1., 1.] {
        match kind {
            Figure::Mourner => s.loft(
                &[
                    [0.081 * side, 0.834, 0.100, 0.044, 0.046],
                    [0.136 * side, 0.843, 0.167, 0.040, 0.039],
                    [0.149 * side, 0.834, 0.221, 0.031, 0.033],
                    [0.033 * side, 0.832, 0.256, 0.024, 0.022],
                ],
                4,
                Cut::Limb,
            ),
            Figure::Priestess => priestess_side(&mut s, side),
            Figure::Attic => {
                // One forearm cuts across the mantle. The other hand
                // gathers the cloth just below the neck.
                let (hand, lift) = if side < 0. { (0.034, 0.758) } else { (0.014, 0.851) };
                s.loft(
                    &[
                        [0.094 * side - hip, 0.817, 0., 0.047, 0.040],
                        [0.124 * side - hip, 0.744, 0.022, 0.042, 0.038],
                        [0.150 * side - hip, 0.641, 0.055, 0.030, 0.031],
                        [0.136 * side - hip, 0.622, 0.103, 0.031, 0.027],
                        [0.071 * side, 0.678, 0.128, 0.030, 0.028],
                        [hand * 0.75 + 0.035 * side, lift * 0.96, 0.110, 0.023, 0.018],
                        [hand, lift, 0.086, 0.022, 0.015],
                    ],
                    8,
                    Cut::Limb,
                );
                s.loft(
                    &[
                        [side * 0.116, 0.160, 0.051, 0.040, 0.024],
                        [side * 0.112, 0.420, 0.056, 0.038, 0.026],
                        [side * 0.102, 0.648, 0.050, 0.031, 0.025],
                    ],
                    12,
                    Cut::Robe,
                );
            }
        }
    }
}

fn priestess_side(s: &mut Carving, sign: f64) {
    // Five overlapping, swept flight feathers form the trailing edge.
    for i in 0..5 {
        let t = i as f64 / 4.;
        s.loft(
            &[
                [sign * 0.063, 0.487 + t * 0.188, -0.033, 0.041, 0.023],
                [sign * (0.144 + 0.064 * t), 0.639 + 0.178 * t, -0.056, 0.049, 0.038],
                [sign * (0.172 + 0.138 * t), 0.785 + 0.121 * t, -0.062, 0.037, 0.026],
                [sign * (0.187 + 0.19 * t), 0.914 + 0.073 * t, -0.091, 0.006, 0.011],
            ],
            5,
            Cut::Axial,
        );
    }
    s.loft(
        &[
            [sign * 0.103, 0.806, 0., 0.048, 0.049],
            [sign * 0.139, 0.713, 0.020, 0.040, 0.038],
            [sign * 0.154, 0.619, 0.056, 0.038, 0.037],
            [sign * 0.119, 0.610, 0.116, 0.032, 0.029],
            [sign * 0.077, 0.634, 0.118, 0.027, 0.021],
        ],
        6,
        Cut::Limb,
    );
    // Horns of plenty widen out over the crook of the arm.
    s.loft(
        &[
            [sign * 0.021, 0.549, 0.066, 0.010, 0.009],
            [sign * 0.083, 0.610, 0.087, 0.023, 0.022],
            [sign * 0.142, 0.695, 0.101, 0.050, 0.045],
            [sign * 0.166, 0.760, 0.111, 0.072, 0.063],
            [sign * 0.166, 0.787, 0.111, 0.072, 0.064],
            [sign * 0.166, 0.830, 0.111, 0.026, 0.034],
        ],
        7,
        Cut::Axial,
    );
}

impl Carving<'_> {
    // High relief laid out on a 2.5 by 1 field. Each stroke is a variable
    // width ridge, sunk slightly into the ground plane along both edges.
    fn ridge(&mut self, x: f64, sign: f64, path: &[[f64; 3]]) {
        self.layer(x, sign, path, false);
    }

    fn layer(&mut self, x: f64, sign: f64, path: &[[f64; 3]], raised: bool) {
        let stations: Vec<_> = path
            .iter()
            .map(|&[u, y, radius]| {
                let depth = if raised { 0.17 + radius } else { (radius * 2.6 + 0.015).min(0.16) };
                [x + sign * u, y, depth - 0.012, radius, depth]
            })
            .collect();
        self.loft(&stations, 6, Cut::Panel);
    }

    fn profile(&mut self, x: f64, y: f64, sign: f64) {
        self.ridge(
            x,
            sign,
            &[[0.010, y - 0.055, 0.026], [0.006, y - 0.004, 0.053], [-0.011, y + 0.039, 0.047], [-0.012, y + 0.055, 0.018]],
        );
    }

    fn attendant(&mut self, x: f64, sign: f64, lifted: bool) {
        // The reaching gesture is repeated at the far edges of the panel.
        let reach = if lifted { 0.86 } else { 0.53 };
        self.profile(x + 0.04 * sign, 0.858, sign);
        self.ridge(
            x,
            sign,
            &[
                [-0.070, 0.049, 0.141],
                [-0.041, 0.225, 0.111],
                [0.014, 0.441, 0.091],
                [-0.004, 0.582, 0.070],
                [0.018, 0.724, 0.094],
                [0.032, 0.816, 0.027],
            ],
        );
        for side in [-1., 0., 1.] {
            self.layer(
                x,
                sign,
                &[[-0.069 + 0.088 * side, 0.045, 0.016], [-0.018 + 0.065 * side, 0.241, 0.019], [0.019 + 0.030 * side, 0.493, 0.008]],
                true,
            );
        }
        self.ridge(x, sign, &[[0.055, 0.720, 0.044], [0.157, 0.644, 0.031], [0.245, reach, 0.021], [0.273, reach + 0.003, 0.013]]);
        self.layer(x, sign, &[[-0.045, 0.716, 0.040], [-0.120, 0.558, 0.028], [0.046, 0.616, 0.018]], true);
    }

    fn champion(&mut self, x: f64, sign: f64) {
        self.profile(x + sign * 0.111, 0.804, sign);
        self.ridge(x, sign, &[[-0.030, 0.378, 0.086], [0., 0.512, 0.072], [0.056, 0.677, 0.105], [0.098, 0.765, 0.036]]);
        self.ridge(x, sign, &[[-0.024, 0.42, 0.076], [-0.099, 0.223, 0.05], [-0.182, 0.062, 0.023], [-0.106, 0.040, 0.017]]);
        self.ridge(x, sign, &[[0., 0.416, 0.071], [0.176, 0.306, 0.050], [0.191, 0.066, 0.026], [0.270, 0.040, 0.018]]);
        self.ridge(x, sign, &[[0.044, 0.662, 0.049], [0.176, 0.628, 0.038], [0.288, 0.748, 0.026]]);
        self.ridge(x, sign, &[[0.005, 0.712, 0.043], [-0.115, 0.805, 0.036], [-0.018, 0.914, 0.022], [0.063, 0.919, 0.014]]);
    }

    fn horse(&mut self, x: f64, sign: f64, centaur: bool) {
        let mut cut = |p: &[[f64; 3]]| self.ridge(x, sign, p);
        cut(&[[-0.295, 0.405, 0.034], [-0.223, 0.390, 0.122], [-0.044, 0.409, 0.116], [0.148, 0.471, 0.136], [0.235, 0.480, 0.055]]);
        cut(&[[-0.245, 0.443, 0.050], [-0.337, 0.374, 0.039], [-0.364, 0.193, 0.014]]);
        cut(&[[-0.214, 0.418, 0.073], [-0.303, 0.236, 0.043], [-0.345, 0.074, 0.019], [-0.313, 0.041, 0.019]]);
        cut(&[[-0.170, 0.393, 0.070], [-0.113, 0.211, 0.040], [-0.074, 0.069, 0.017], [-0.030, 0.045, 0.017]]);
        cut(&[[0.087, 0.454, 0.069], [0.110, 0.196, 0.030], [0.033, 0.045, 0.018]]);
        cut(&[[0.170, 0.460, 0.060], [0.311, 0.348, 0.037], [0.233, 0.190, 0.019], [0.273, 0.175, 0.018]]);
        if centaur {
            cut(&[[0.168, 0.467, 0.100], [0.123, 0.631, 0.078], [0.115, 0.754, 0.098], [0.127, 0.836, 0.038]]);
            cut(&[[0.169, 0.741, 0.043], [0.260, 0.617, 0.032], [0.348, 0.692, 0.021]]);
            cut(&[[0.043, 0.755, 0.046], [-0.114, 0.595, 0.033], [-0.183, 0.759, 0.020]]);
            self.profile(x + sign * 0.128, 0.859, sign);
        } else {
            cut(&[[0.146, 0.466, 0.130], [0.188, 0.645, 0.104], [0.261, 0.721, 0.081], [0.353, 0.648, 0.055], [0.365, 0.575, 0.034]]);
            cut(&[[0.249, 0.750, 0.030], [0.229, 0.838, 0.009]]);
            cut(&[[0.171, 0.723, 0.043], [0.049, 0.626, 0.046], [-0.068, 0.600, 0.012]]);
        }
    }
}

pub(super) fn relief(mesh: &mut MeshArrays, at: V3, yaw: f64, width: f64, height: f64, panel: usize, color: Rgb) {
    let mut s = Carving { mesh, at, scale: [width / 2.5, height, 1.], yaw: yaw.sin_cos(), color };
    match panel {
        // East. The champions flank Art and hold back the centaurs.
        0 | 3 | 5 => {
            s.attendant(0., 1., false);
            for side in [-1., 1.] {
                s.champion(side * 0.324, side);
                s.horse(side * 0.846, -side, true);
            }
        }
        // Southeast. Pegasus spreads his pinions above the bridle.
        1 | 4 | 6 => {
            s.horse(0., 1., false);
            for k in 0..6 {
                let t = k as f64 / 5.;
                s.ridge(
                    0.,
                    1.,
                    &[
                        [0.100, 0.480, 0.053],
                        [-0.040 - 0.11 * t, 0.705 - 0.078 * t, 0.063],
                        [-0.171 - 0.265 * t, 0.949 - 0.167 * t, 0.010],
                    ],
                );
            }
            for side in [-1., 1.] {
                s.attendant(side * 1.001, -side, side < 0.);
                s.champion(side * 0.636, -side);
            }
        }
        // Northeast. Apollo drives the solar chariot in procession.
        _ => {
            s.horse(0.424, 1., false);
            s.attendant(-0.211, 1., false);
            for side in [-1., 1.] {
                for i in 0..4 {
                    let t = i as f64 / 3.;
                    s.ridge(-0.183, side, &[[0.037, 0.706, 0.034], [0.139 + 0.124 * t, 0.947 - 0.165 * t, 0.007]]);
                }
            }
            s.layer(0., 1., &[[0.057, 0.534, 0.009], [0.311, 0.493, 0.011], [0.554, 0.513, 0.012], [0.789, 0.585, 0.014]], true);
            s.attendant(-0.961, 1., true);
            s.champion(-0.597, 1.);
            s.attendant(1.054, -1., false);
            s.ridge(-0.185, 1., &[[-0.157, 0.260, 0.065], [0.070, 0.262, 0.105], [0.179, 0.451, 0.040]]);
            let wheel = |i: usize| {
                let a = i as f64 * TAU / 16.;
                [0.165 * a.cos(), 0.210 + 0.165 * a.sin(), 0.024]
            };
            let wheel_rim: Vec<_> = (0..=16).map(wheel).collect();
            s.layer(-0.207, 1., &wheel_rim, true);
            for i in 0..4 {
                s.layer(-0.207, 1., &[wheel(2 * i), wheel(2 * i + 8)], true);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn figures_stand_on_the_plinth_and_panels_intersect_the_wall() {
        for kind in [Figure::Mourner, Figure::Attic, Figure::Priestess] {
            let mut m = MeshArrays::new("figure");
            figure(&mut m, [0., 17., 0.], 0.6, 4.5, kind, [1.; 3]);
            assert_eq!((m.min_y, m.max_y), (17., 21.5));
            assert!(m.triangles() <= if kind == Figure::Mourner { 400 } else { 1200 });
            check_faces(&m);
        }
        for panel in 0..8 {
            let mut m = MeshArrays::new("relief");
            relief(&mut m, [0.; 3], 0., 10.8, 4.3, panel, [1.; 3]);
            assert!(m.triangles() <= 2500 && m.min_y >= 0. && m.max_y <= 4.3);
            let points = m.positions.chunks_exact(3);
            assert!(points.clone().all(|p| p[0].abs() <= 5.4 && p[2] < 0.45));
            assert!(points.clone().any(|p| p[2] < 0.) && points.clone().any(|p| p[2] > 0.3));
            check_faces(&m);
        }
    }

    fn check_faces(m: &MeshArrays) {
        let read = |data: &[f64], i: u32| -> V3 {
            let j = 3 * i as usize;
            [data[j], data[j + 1], data[j + 2]]
        };
        for tri in m.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| read(&m.positions, i));
            let n = cross(sub(b, a), sub(c, a));
            assert!(
                tri.iter().any(|&i| {
                    let v = read(&m.normals, i);
                    n[0] * v[0] + n[1] * v[1] + n[2] * v[2] > 0.
                }),
                "collapsed or reversed casting at {a:?}"
            );
        }
    }
}
