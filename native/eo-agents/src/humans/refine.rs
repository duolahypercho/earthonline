//! Conforming edge splits in the close-up mesh. The error budget is in
//! metres, independent of the size of the skin texture or the viewport.
use super::{Mesh, Paint, Point, Vec3};
use std::collections::HashMap;

fn target(p: Vec3) -> f32 {
    let x = p.x.abs() * 1000.;
    let y = p.y * 1000.;
    if p.z < 0.069 || !(1552.0..1682.0).contains(&y) {
        return f32::INFINITY;
    }
    let smile = 20. + (1614. - y) * 0.43;
    if (x < 23. && (1606.0..1624.0).contains(&y))
        || ((x - smile).abs() < 6. && (1580.0..1619.0).contains(&y))
        || (x < 11. && (1593.0..1609.0).contains(&y))
    {
        0.00135
    } else if ((x - 34.).abs() < 27. && (1631.0..1679.0).contains(&y))
        || (x < 29. && (1562.0..1595.0).contains(&y))
    {
        0.00215
    } else {
        f32::INFINITY
    }
}

fn edge(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

fn bisect(a: &Point, b: &Point, na: Vec3, nb: Vec3) -> Point {
    let d = b.p - a.p;
    // Evaluate the cubic Hermite edge at half length using the two endpoint
    // tangent planes. Bound the offset at tight folds and sharp silhouettes.
    let shift = (nb * nb.dot(d) - na * na.dot(d)) * 0.125;
    let gain = |v: &Point| match v.paint {
        Paint::Skin(t) => t,
        _ => unreachable!(),
    };
    Point {
        p: (a.p + b.p) * 0.5 + shift.clamp_length_max(0.055 * d.length()),
        w: (a.w.0, a.w.1, (a.w.2 + b.w.2) * 0.5),
        part: a.part.clone(),
        paint: Paint::Skin((gain(a) + gain(b)) * 0.5),
    }
}

// Rotate the corner order without reversing it. Every incident triangle uses
// the same edge index, including the last row before an unrefined region.
pub(super) fn split(t: [u32; 3], m: [Option<u32>; 3], out: &mut Vec<u32>) {
    match m.iter().flatten().count() {
        0 => out.extend(t),
        3 => {
            let [a, b, c] = t;
            let [u, v, w] = m.map(Option::unwrap);
            out.extend([a, u, w, u, b, v, w, v, c, u, v, w]);
        }
        1 => {
            let i = m.iter().position(Option::is_some).unwrap();
            let [a, b, c] = [t[i], t[(i + 1) % 3], t[(i + 2) % 3]];
            let u = m[i].unwrap();
            out.extend([a, u, c, u, b, c]);
        }
        _ => {
            let i = m.iter().position(Option::is_none).unwrap();
            let [a, b, c] = [t[i], t[(i + 1) % 3], t[(i + 2) % 3]];
            let v = m[(i + 1) % 3].unwrap();
            let w = m[(i + 2) % 3].unwrap();
            out.extend([a, b, v, a, v, w, w, v, c]);
        }
    }
}

// Polar rings meet a rectangular grid at the cheek. A long diagonal across
// a narrow strip can create a ridge even with all corners on the surface.
// Flip interior edges in the front projection, leaving every feature rim,
// material boundary, vertex position and joint influence in place.
fn align(mesh: &mut Mesh) {
    let point = |i: u32| mesh.points[i as usize].p.truncate() * 1000.;
    let mut directed = HashMap::new();
    let mut region = Vec::new();
    for (i, t) in mesh.indices.chunks_exact(3).enumerate() {
        if !t.iter().all(|&id| {
            let v = &mesh.points[id as usize];
            matches!(v.part.as_str(), "head" | "nose")
                && matches!(v.paint, Paint::Skin(_))
                && v.p.z > 0.077
                && v.p.x.abs() < 0.066
                && (1.56..1.689).contains(&v.p.y)
        }) {
            continue;
        }
        region.push(i);
        for j in 0..3 {
            directed.insert((t[j], t[(j + 1) % 3]), i);
        }
    }
    for _ in 0..12 {
        let mut changed = false;
        for &i in &region {
            for k in 0..3 {
                let row = |i| &mesh.indices[i * 3..i * 3 + 3];
                let t = row(i);
                let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                let Some(&j) = directed.get(&(b, a)) else {
                    continue;
                };
                if j <= i {
                    continue;
                }
                let u = row(j);
                let d = u[(u.iter().position(|&x| x == a).unwrap() + 1) % 3];
                let [pa, pb, pc, pd] = [a, b, c, d].map(point);
                let turn = |x: glam::Vec2, y: glam::Vec2, z: glam::Vec2| (x - z).perp_dot(y - z);
                let acb = turn(pa, pb, pc);
                let bda = turn(pb, pa, pd);
                if acb.min(bda) < 0.0001 || turn(pc, pd, pb).min(turn(pd, pc, pa)) < 0.0001 {
                    continue;
                }
                // Sum of the cotangents of the two opposite angles.
                if (pa - pc).dot(pb - pc) / acb + (pb - pd).dot(pa - pd) / bda >= -0.002
                    || directed.contains_key(&(c, d))
                    || directed.contains_key(&(d, c))
                {
                    continue;
                }
                directed.remove(&(a, b));
                directed.remove(&(b, a));
                for (slot, tri) in [(i, [c, d, b]), (j, [d, c, a])] {
                    mesh.indices[3 * slot..3 * slot + 3].copy_from_slice(&tri);
                    for r in 0..3 {
                        directed.insert((tri[r], tri[(r + 1) % 3]), slot);
                    }
                }
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
}

pub(super) fn features(mesh: &mut Mesh) {
    align(mesh);
    let skin =
        |v: &Point| matches!(v.part.as_str(), "head" | "nose") && matches!(v.paint, Paint::Skin(_));
    let mut normals = vec![Vec3::ZERO; mesh.points.len()];
    let mut shared = HashMap::new();
    for t in mesh.indices.chunks_exact(3) {
        let corners = [t[0], t[1], t[2]];
        let [a, b, c] = corners.map(|i| &mesh.points[i as usize]);
        if !(skin(a) && skin(b) && skin(c)) {
            continue;
        }
        let normal = (b.p - a.p).cross(c.p - a.p).normalize_or_zero();
        for i in 0..3 {
            let (u, v) = edge(corners[i], corners[(i + 1) % 3]);
            normals[corners[i] as usize] += normal;
            let (l, r) = (&mesh.points[u as usize], &mesh.points[v as usize]);
            if l.part == r.part
                && (l.w.0, l.w.1) == (r.w.0, r.w.1)
                && l.p.distance(r.p) > target((l.p + r.p) * 0.5)
            {
                *shared.entry((u, v)).or_insert(0u8) += 1;
            }
        }
    }
    let mut mids = HashMap::new();
    let mut triangles = Vec::with_capacity(mesh.indices.len() + shared.len() * 6);
    for t in mesh.indices.chunks_exact(3) {
        let corners = [t[0], t[1], t[2]];
        if !skin(&mesh.points[t[0] as usize]) {
            triangles.extend_from_slice(t);
            continue;
        }
        let indices = [0, 1, 2].map(|i| {
            let e = edge(corners[i], corners[(i + 1) % 3]);
            if shared.get(&e) != Some(&2) {
                return None;
            }
            Some(*mids.entry(e).or_insert_with(|| {
                let (a, b) = (e.0 as usize, e.1 as usize);
                let mid = bisect(
                    &mesh.points[a],
                    &mesh.points[b],
                    normals[a].normalize_or_zero(),
                    normals[b].normalize_or_zero(),
                );
                let index = mesh.points.len() as u32;
                mesh.points.push(mid);
                index
            }))
        });
        split(corners, indices, &mut triangles);
    }
    mesh.indices = triangles;
    align(mesh);
}

#[test]
fn every_split_preserves_winding_area_and_boundary() {
    let xy = [[0., 0.], [2., 0.], [0., 2.], [1., 0.], [1., 1.], [0., 1.]];
    for mask in 0..8 {
        let mut out = Vec::new();
        split(
            [0, 1, 2],
            [0, 1, 2].map(|i| (mask & (1 << i) != 0).then_some(i + 3)),
            &mut out,
        );
        let mut total = 0.;
        let mut edges = HashMap::new();
        for t in out.chunks_exact(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| xy[i as usize]);
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!(area > 0.);
            total += area;
            for j in 0..3 {
                *edges.entry(edge(t[j], t[(j + 1) % 3])).or_insert(0) += 1;
            }
        }
        assert_eq!(total, 4.);
        for i in 0..3 {
            let j = (i + 1) % 3;
            if mask & (1 << i) == 0 {
                assert_eq!(edges[&edge(i, j)], 1);
            } else {
                assert_eq!(edges[&edge(i, i + 3)], 1);
                assert_eq!(edges[&edge(i + 3, j)], 1);
                assert!(!edges.contains_key(&edge(i, j)));
            }
        }
    }
}
