// SPDX-License-Identifier: Apache-2.0
//! Preserve the shirt and shorts' measured stand-off. Rebind to the full
//! source body, including the regions hidden underneath the garment.
use super::mesh::{Packed, normals};
use anyhow::{Result, ensure};
use glam::Vec3;
use std::collections::{BTreeMap, BTreeSet};

/// Ordered median splits keep contact selection reproducible even when
/// surfaces on two limbs are very close together.
struct Node {
    lo: Vec3,
    hi: Vec3,
    faces: Vec<[usize; 3]>,
    children: Option<Box<[Node; 2]>>,
}

impl Node {
    fn new(points: &[Vec3], mut faces: Vec<[usize; 3]>) -> Self {
        let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for f in &faces {
            for &v in f {
                lo = lo.min(points[v]);
                hi = hi.max(points[v]);
            }
        }
        let children = if faces.len() > 8 {
            let extent = hi - lo;
            let axis = if extent.x >= extent.y && extent.x >= extent.z {
                0
            } else if extent.y >= extent.z {
                1
            } else {
                2
            };
            let midpoint = |f: &[usize; 3]| (points[f[0]] + points[f[1]] + points[f[2]])[axis];
            faces.sort_unstable_by(|a, b| midpoint(a).total_cmp(&midpoint(b)).then(a.cmp(b)));
            let right = faces.split_off(faces.len() / 2);
            Some(Box::new([
                Self::new(points, std::mem::take(&mut faces)),
                Self::new(points, right),
            ]))
        } else {
            None
        };
        Self {
            lo,
            hi,
            faces,
            children,
        }
    }

    fn distance_squared(&self, p: Vec3) -> f32 {
        p.distance_squared(p.clamp(self.lo, self.hi))
    }

    fn query(&self, points: &[Vec3], p: Vec3, nearest: &mut Contact) {
        if self.distance_squared(p) > nearest.distance {
            return;
        }
        if let Some(pair) = &self.children {
            let first = usize::from(pair[1].distance_squared(p) < pair[0].distance_squared(p));
            pair[first].query(points, p, nearest);
            pair[1 - first].query(points, p, nearest);
        }
        for &face in &self.faces {
            let [a, b, c] = face.map(|i| points[i]);
            let weights = barycentric(p, a, b, c);
            let q = a * weights.x + b * weights.y + c * weights.z;
            let distance = q.distance_squared(p);
            if distance < nearest.distance {
                *nearest = Contact {
                    face,
                    weights,
                    distance,
                };
            }
        }
    }
}

struct Contact {
    face: [usize; 3],
    weights: Vec3,
    distance: f32,
}

impl Contact {
    fn sample(&self, p: &[Vec3]) -> Vec3 {
        let [a, b, c] = self.face.map(|i| p[i]);
        a * self.weights.x + b * self.weights.y + c * self.weights.z
    }
}

/// Closest point on a triangle, including the three edge regions.
fn barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let e = b - a;
    let f = c - a;
    let n = e.cross(f);
    let area = n.length_squared();
    let v = (p - a).cross(f).dot(n) / area;
    let w = e.cross(p - a).dot(n) / area;
    let u = 1. - v - w;
    if u >= 0. && v >= 0. && w >= 0. {
        return Vec3::new(u, v, w);
    }
    let mut best = f32::INFINITY;
    let mut out = Vec3::X;
    for (s, t, x, y) in [
        (a, b, Vec3::X, Vec3::Y),
        (b, c, Vec3::Y, Vec3::Z),
        (c, a, Vec3::Z, Vec3::X),
    ] {
        let d = t - s;
        let k = ((p - s).dot(d) / d.length_squared()).clamp(0., 1.);
        let distance = (s + d * k).distance_squared(p);
        if distance < best {
            best = distance;
            out = x.lerp(y, k);
        }
    }
    out
}

struct Surface<'a> {
    points: &'a [Vec3],
    normals: Vec<Vec3>,
    root: Node,
}

impl<'a> Surface<'a> {
    fn new(points: &'a [Vec3], triangles: &[[usize; 3]]) -> Self {
        Self {
            points,
            normals: normals(points, triangles),
            root: Node::new(points, triangles.to_vec()),
        }
    }

    fn closest(&self, p: Vec3) -> Contact {
        let mut c = Contact {
            face: [0; 3],
            weights: Vec3::ZERO,
            distance: f32::INFINITY,
        };
        self.root.query(self.points, p, &mut c);
        c
    }

    fn clearance(&self, p: Vec3) -> (f32, Vec3) {
        let c = self.closest(p);
        let n = c.sample(&self.normals).normalize_or_zero();
        ((p - c.sample(self.points)).dot(n), n)
    }
}

struct Garment {
    neighbors: Vec<Vec<usize>>,
    caps: Vec<bool>,
    welds: Vec<Vec<usize>>,
}

impl Garment {
    fn new(mesh: &Packed) -> Self {
        let mut neighbors = vec![BTreeSet::new(); mesh.points.len()];
        for &[a, b, c] in &mesh.triangles {
            for (i, j) in [(a, b), (b, c), (c, a)] {
                neighbors[i].insert(j);
                neighbors[j].insert(i);
            }
        }
        let neighbors: Vec<Vec<_>> = neighbors
            .into_iter()
            .map(|v| v.into_iter().collect())
            .collect();
        // The cloth has six internal occlusion caps. Keep the centres
        // attached to their rims and exclude these fans from skin contacts.
        let caps = neighbors.iter().map(|ns| ns.len() >= 24).collect();
        let mut groups = BTreeMap::<[u32; 3], Vec<usize>>::new();
        for (i, p) in mesh.points.iter().enumerate() {
            groups
                .entry(p.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() }))
                .or_default()
                .push(i);
        }
        let welds = groups.into_values().filter(|ids| ids.len() > 1).collect();
        Self {
            neighbors,
            caps,
            welds,
        }
    }

    fn weld(&self, values: &mut [Vec3]) {
        for ids in &self.welds {
            let avg = ids.iter().map(|&i| values[i]).sum::<Vec3>() / ids.len() as f32;
            for &i in ids {
                values[i] = avg;
            }
        }
    }

    fn relax(&self, field: &mut [Vec3], factor: f32) {
        let old = field.to_vec();
        for (i, ns) in self.neighbors.iter().enumerate() {
            if !ns.is_empty() {
                let avg = ns.iter().map(|&j| old[j]).sum::<Vec3>() / ns.len() as f32;
                field[i] = old[i].lerp(avg, if self.caps[i] { 1. } else { factor });
            }
        }
        self.weld(field);
    }

    fn contacts(
        &self,
        skin: &Surface<'_>,
        triangles: &[[usize; 3]],
        points: &mut [Vec3],
    ) -> Result<()> {
        // Keep the original cap geometry. For exterior samples, project
        // both vertices and triangle centres to avoid crossing a curved limb.
        let mut correction = vec![Vec3::ZERO; points.len()];
        for pass in 0..10 {
            correction.fill(Vec3::ZERO);
            let mut minimum = f32::INFINITY;
            for (i, &p) in points.iter().enumerate() {
                if self.caps[i] {
                    continue;
                }
                let (gap, n) = skin.clearance(p);
                minimum = minimum.min(gap);
                correction[i] = n * (0.0005 - gap).max(0.);
            }
            for &face in triangles {
                if face.iter().any(|&i| self.caps[i]) {
                    continue;
                }
                let [a, b, c] = face.map(|i| points[i]);
                let (gap, n) = skin.clearance((a + b + c) / 3.);
                minimum = minimum.min(gap);
                if gap < 0.0003 {
                    for i in face {
                        let extra = 0.0003 - gap - correction[i].dot(n);
                        if extra > 0. {
                            correction[i] += n * extra;
                        }
                    }
                }
            }
            if minimum >= 0. {
                return Ok(());
            }
            ensure!(
                pass < 9,
                "outfit skin penetration {:.3} mm",
                -1000. * minimum
            );
            self.relax(&mut correction, 0.17);
            for (p, d) in points.iter_mut().zip(&correction) {
                *p += *d;
            }
        }
        unreachable!()
    }
}

pub(super) fn transfer(
    mesh: &Packed,
    source: &[Vec3],
    target: &[Vec3],
    triangles: &[[usize; 3]],
) -> Result<Vec<Vec3>> {
    let old = Surface::new(source, triangles);
    let new = Surface::new(target, triangles);
    let garment = Garment::new(mesh);
    ensure!(
        garment.caps.iter().filter(|&&x| x).count() == 6,
        "unexpected outfit closures"
    );
    let mut field = Vec::with_capacity(mesh.points.len());
    for &p in &mesh.points {
        let c = old.closest(p);
        let before = c.sample(old.points);
        let after = c.sample(new.points);
        let n0 = c.sample(&old.normals).normalize_or_zero();
        let n1 = c.sample(&new.normals).normalize_or_zero();
        // Preserve the cloth's free interval along the surface normal.
        field.push(after - before + (n1 - n0) * (p - before).dot(n0));
    }
    // Nearby cloth vertices can project to opposite sides of a folded
    // underarm. Diffuse only their displacement, preserving all original
    // tailoring and wrinkles while suppressing discontinuous support changes.
    for _ in 0..12 {
        garment.relax(&mut field, 0.42);
    }
    let mut points: Vec<_> = mesh.points.iter().zip(field).map(|(&p, d)| p + d).collect();
    garment.contacts(&new, &mesh.triangles, &mut points)?;
    Ok(points)
}
