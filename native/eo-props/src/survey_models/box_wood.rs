//! Brisbane box stem and scaffold. Use the same growth stations for every
//! view, including the shadow caster. The PlantNET species account linked in
//! foliage/canopy/box_tree.rs describes a rough brown stocking below the
//! paler, smooth upper limbs. The proportions here are model-space choices.

use super::{AtlasRect, EzMesh, Result, V, add, cross, ensure, mul, unit, vertex};
use std::f32::consts::TAU;

type Node = [i16; 5];

fn fork(nodes: &[Node]) -> Result<usize> {
    let mut children = vec![0usize; nodes.len()];
    for (i, n) in nodes.iter().enumerate().skip(1) {
        let parent = n[0] as usize;
        ensure!(parent < i, "unrooted box scaffold");
        children[parent] += 1;
    }
    children
        .iter()
        .position(|&n| n > 1)
        .filter(|&i| i > 0)
        .ok_or_else(|| anyhow::anyhow!("missing box scaffold fork"))
}

// Bow out from the roots, then shift the axis under the load of the
// heavier limb. Offsets use the nominal trunk radius at breast height.
fn bend(t: f32) -> (f32, f32) {
    let q = 1. - t;
    (
        t * (3.1 * q * q + 1.9 * t * q - 0.65 * t * t),
        t * (-1.45 * q * q + 2.9 * t * q + 0.53 * t * t),
    )
}

pub(super) fn shape(nodes: &[Node], full: &[Node]) -> Result<Vec<Node>> {
    let split = fork(full)?;
    let r = full[0][4] as f32;
    let h = full[split][2] as f32;
    let mut sides = vec![0.; full.len()];
    let mut result = Vec::with_capacity(nodes.len());
    for (i, n) in full.iter().enumerate().skip(split + 1) {
        let parent = n[0] as usize;
        sides[i] = if parent == split {
            if n[1] > full[split][1] { 1. } else { -1. }
        } else {
            sides[parent]
        };
    }
    // Decimation reassigns parent indices. Look up each retained station
    // on the dense skeleton so it inherits the same side of the fork.
    for mut n in nodes.iter().copied() {
        let i = full
            .iter()
            .position(|p| p[1..] == n[1..])
            .ok_or_else(|| anyhow::anyhow!("box station absent from dense scaffold"))?;
        let y = n[2] as f32;
        let (x, z) = bend((y / h).clamp(0., 1.));
        let up = (y - h).max(0.) * 0.001;
        let spread = sides[i] * up.min(1.15) * (1. - up * 0.19).max(0.);
        let weight = (1. - up * 0.24).max(0.);
        n[1] += (r * (x * weight + 1.85 * spread)).round() as i16;
        n[3] += (r * (z * weight - 1.27 * spread)).round() as i16;
        result.push(n);
    }
    Ok(result)
}

// A non-circular section, with the ridges running up from the root
// buttresses and fading into the mature bark. The upper flare is the
// shoulder of the two leaders. The lowest section extends below grade.
fn surface(y: f32, angle: f32, radius: f32, top: V) -> (V, V) {
    let t = (y / top[1]).clamp(0., 1.);
    let (x, z) = bend(t);
    let (end_x, end_z) = bend(1.);
    let pivot = [
        radius * x + t * (top[0] - radius * end_x),
        y,
        radius * z + t * (top[2] - radius * end_z),
    ];
    let (s, c) = (angle + 0.29 * t).sin_cos();
    let lobe = |v: f32| v.max(0.).powi(6);
    let ridge = lobe(c) + 0.84 * lobe(-0.62 * c - 0.78 * s) + 0.60 * lobe(-0.34 * c + 0.94 * s);
    let foot = (1. - y.max(0.) / 0.68).max(0.).powi(3);
    let collar = ((t - 0.84) / 0.16).max(0.).powi(2);
    let r =
        radius * (1.065 - 0.185 * t + 0.17 * collar + (0.26 + 0.53 * ridge) * foot + 0.085 * ridge);
    let p = add(pivot, [c * r, 0., -s * r * 0.964]);
    let light = 0.87 + 0.13 * ridge - 0.13 * foot;
    let colour = mul([0.75 + 0.08 * t, 0.60 + 0.13 * t, 0.48 + 0.17 * t], light);
    (p, colour)
}

pub(super) fn stem(
    mesh: &mut EzMesh,
    nodes: &[Node],
    level: usize,
    bark: AtlasRect,
) -> Result<usize> {
    let split = fork(nodes)?;
    let [_, x, y, z, _] = nodes[split];
    let top = mul([x as f32, y as f32, z as f32], 0.001);
    let radius = nodes[0][4] as f32 * 0.001;
    let bottom = nodes[0][2] as f32 * 0.001;
    ensure!(
        bottom < 0. && top[1] > 3. && radius > 0.,
        "invalid box stem"
    );
    let sides = [10u32, 6, 4][level];
    let stations: &[f32] = match level {
        0 => &[
            bottom, 0.11, 0.30, 0.68, 1.15, 1.72, 2.28, 2.86, 3.23, top[1],
        ],
        1 => &[bottom, 0.25, 0.68, 1.15, 2.28, 3.23, top[1]],
        _ => &[bottom, 0.36, 1.15, top[1]],
    };
    // Repeat the bark scan over three continuous sections. Duplicate
    // only UV seams, keeping the ring normals continuous across them.
    let mut tile_base = bottom;
    let mut tile_end = 1.15;
    let mut previous = 0;
    for (i, &height) in stations.iter().enumerate() {
        let mut ring = |v: f32| {
            let start = mesh.positions.len() as u32;
            for j in 0..=sides {
                let u = j as f32 / sides as f32;
                let angle = TAU * ((j % sides) as f32 / sides as f32);
                let (p, colour) = surface(height, angle, radius, top);
                let pos = |a, b| surface(a, b, radius, top).0;
                let delta = |a: f32, b: f32| {
                    add(
                        pos(height + a, angle + b),
                        mul(pos(height - a, angle - b), -1.),
                    )
                };
                let n = unit(cross(delta(0., 0.07), delta(0.016, 0.)));
                vertex(mesh, p, n, colour, 0, bark, u, v);
            }
            start
        };
        let current = ring((height - tile_base) / (tile_end - tile_base));
        let base = previous;
        previous = current;
        if height == tile_end && i + 1 < stations.len() {
            tile_base = height;
            tile_end = if height == 1.15 && level < 2 {
                2.28
            } else {
                top[1]
            };
            previous = ring(0.);
        }
        if i > 0 {
            for j in 0..sides {
                let a = base + j;
                let b = current + j;
                mesh.indices.extend([a, a + 1, b + 1, a, b + 1, b]);
            }
        }
    }
    // Close the crotch under the overlapping leaders. Otherwise the gap
    // between cylinders opens onto empty space at a steep viewing angle.
    let apex = mesh.positions.len() as u32;
    vertex(
        mesh,
        add(top, [0., radius * 0.45, 0.]),
        [0., 1., 0.],
        [0.72, 0.59, 0.51],
        0,
        bark,
        0.5,
        1.,
    );
    for j in 0..sides {
        mesh.indices.extend([previous + j, previous + j + 1, apex]);
    }
    Ok(split)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::survey_models::{DATA, EzData, Growth};

    fn tree() -> Growth {
        let rows: Vec<Growth> =
            serde_json::from_reader(flate2::read::GzDecoder::new(DATA)).unwrap();
        rows.into_iter()
            .find(|row| row.key == "Lophostemon confertus")
            .unwrap()
    }

    #[test]
    fn box_growth_scaffolds_open_at_the_same_fork() {
        let tree = tree();
        let full = &tree.wood[0];
        let dense = shape(full, full).unwrap();
        let fork_height = dense[fork(&dense).unwrap()][2];
        for nodes in &tree.wood {
            let changed = shape(nodes, full).unwrap();
            assert_eq!(changed[0], nodes[0]);
            let split = fork(&changed).unwrap();
            assert_eq!(changed[split][2], fork_height);
            for (old, new) in nodes.iter().zip(&changed) {
                assert_eq!((old[0], old[2], old[4]), (new[0], new[2], new[4]));
                let index = full.iter().position(|p| p[1..] == old[1..]).unwrap();
                assert_eq!(new[1..], dense[index][1..]);
            }
            let spread = |data: &[Node]| {
                let mut children = data.iter().filter(|p| p[0] == split as i16);
                let a = children.next().unwrap();
                let b = children.next().unwrap();
                ((a[1] - b[1]) as f32).hypot((a[3] - b[3]) as f32)
            };
            assert!(spread(&changed) > spread(nodes) + 100.);
        }
    }

    #[test]
    fn box_growth_stems_stay_grounded_and_taper_above_the_roots() {
        let tree = tree();
        let bark = EzData::get().unwrap().bark;
        let mut close = Vec::new();
        // Close and near use the same skeleton, then two coarser tiers.
        for level in [0, 0, 1, 2] {
            let nodes = shape(&tree.wood[level], &tree.wood[0]).unwrap();
            let mut mesh = EzMesh::default();
            let split = stem(&mut mesh, &nodes, level, bark).unwrap();
            assert_eq!(nodes[split][2], tree.wood[level][split][2]);
            assert!(mesh.triangles() <= [200, 80, 32][level]);
            assert!(mesh.part.iter().all(|&w| w == 0));
            assert!(
                mesh.normals
                    .iter()
                    .all(|n| (n.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 0.001)
            );
            let bottom = mesh.positions[0][1];
            assert!(bottom < 0.);
            let width = |height: f32| {
                let mut min = f32::INFINITY;
                let mut max = f32::NEG_INFINITY;
                for &[x, y, _] in &mesh.positions {
                    if y == height {
                        min = min.min(x);
                        max = max.max(x);
                    }
                }
                (min, max)
            };
            let (a, b) = width(bottom);
            let (c, d) = width(1.15);
            assert!(a < 0. && b > 0. && (a + b).abs() < 0.08);
            assert!(b - a > (d - c) * 1.3 && (d + c).abs() > 0.07);
            assert!(mesh.positions.iter().all(|p| p[0].hypot(p[2]) < 0.24));
            for triangle in mesh.indices.chunks_exact(3) {
                let [i, j, k] = [triangle[0], triangle[1], triangle[2]].map(|v| v as usize);
                let a = mesh.positions[i];
                let ab = add(mesh.positions[j], mul(a, -1.));
                let ac = add(mesh.positions[k], mul(a, -1.));
                let face = cross(ab, ac);
                let sum = add(add(mesh.normals[i], mesh.normals[j]), mesh.normals[k]);
                assert!(face.iter().zip(sum).map(|(a, b)| a * b).sum::<f32>() > 0.);
            }
            if close.is_empty() {
                close = mesh.positions;
            } else if level == 0 {
                assert_eq!(mesh.positions, close);
            }
        }
    }
}
