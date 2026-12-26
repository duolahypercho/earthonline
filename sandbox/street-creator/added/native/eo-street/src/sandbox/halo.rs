//! Keep the native street material and tile seams through the outer skirt.
//! Clip only crossing faces, preserving the same vertices on shared edges.
use crate::TileMesh;
use std::collections::HashMap;

pub(super) fn radius(ground: &super::Ground) -> f64 {
    // Legacy packets omit the nominal radius. The terrain cook covers a
    // regular grid, extending the bounds to the next full sample.
    let mut ends = [0.0f32; 4];
    for &[x, _, z] in &ground.positions {
        for (end, value) in ends.iter_mut().zip([x, -x, z, -z]) {
            *end = end.max(value);
        }
    }
    f64::from(ends.into_iter().fold(f32::INFINITY, f32::min).floor())
}

fn split(mesh: &mut TileMesh, a: u32, b: u32, center: [f64; 2], r: f64) -> u32 {
    let (a, b) = (a as usize, b as usize);
    let p = mesh.positions[a].map(f64::from);
    let q = mesh.positions[b].map(f64::from);
    let (x, z) = (p[0] - center[0], p[2] - center[1]);
    let (dx, dz) = (q[0] - p[0], q[2] - p[2]);
    let len = dx * dx + dz * dz;
    let dot = x * dx + z * dz;
    let t =
        ((-dot + (dot * dot - len * (x * x + z * z - r * r)).max(0.).sqrt()) / len).clamp(0., 1.);
    let f = t as f32;
    let lerp = |x: f32, y: f32| x + (y - x) * f;
    let i = mesh.positions.len() as u32;
    mesh.positions
        .push(std::array::from_fn(|k| (p[k] + (q[k] - p[k]) * t) as f32));
    mesh.normals.push(std::array::from_fn(|k| {
        lerp(mesh.normals[a][k], mesh.normals[b][k])
    }));
    mesh.kerb.push(lerp(mesh.kerb[a], mesh.kerb[b]));
    let c = mesh.colors[a].to_le_bytes();
    let d = mesh.colors[b].to_le_bytes();
    mesh.colors
        .push(u32::from_le_bytes(std::array::from_fn(|k| {
            lerp(c[k].into(), d[k].into()).round() as u8
        })));
    let mut sem = mesh.semantics[a];
    let end = mesh.semantics[b];
    sem.uv = std::array::from_fn(|k| lerp(sem.uv[k], end.uv[k]));
    sem.gutter_dist_m = lerp(sem.gutter_dist_m, end.gutter_dist_m);
    sem.stop_line_dist_m = lerp(sem.stop_line_dist_m, end.stop_line_dist_m);
    sem.wheel_path_coord = lerp(sem.wheel_path_coord, end.wheel_path_coord);
    mesh.semantics.push(sem);
    i
}

pub(super) fn clip(mesh: &mut TileMesh, center: [f64; 2], r: f64, inner: Option<f64>) {
    let distances: Vec<_> = mesh
        .positions
        .iter()
        .map(|p| (f64::from(p[0]) - center[0]).hypot(f64::from(p[2]) - center[1]))
        .collect();
    if inner.is_none() && distances.iter().all(|v| *v <= r) {
        return;
    }
    let mut cuts = HashMap::new();
    let indices = std::mem::take(&mut mesh.indices);
    let layers = std::mem::take(&mut mesh.layers);
    let edges = std::mem::take(&mut mesh.edge_paving);
    mesh.indices.reserve(indices.len());
    mesh.layers.reserve(layers.len());
    for (face, tri) in indices.chunks_exact(3).enumerate() {
        if inner.is_some_and(|limit| tri.iter().any(|&i| distances[i as usize] < limit)) {
            continue;
        }
        let mut poly = [0; 4];
        let mut count = 0;
        for i in 0..3 {
            let a = tri[i];
            let b = tri[(i + 1) % 3];
            let start = distances[a as usize] <= r;
            if start {
                poly[count] = a;
                count += 1;
            }
            if start != (distances[b as usize] <= r) {
                let (lo, hi) = if start { (a, b) } else { (b, a) };
                poly[count] = *cuts
                    .entry((lo, hi))
                    .or_insert_with(|| split(mesh, lo, hi, center, r));
                count += 1;
            }
        }
        for j in 2..count {
            let piece = [poly[0], poly[j - 1], poly[j]];
            let [a, b, c] = piece.map(|k| mesh.positions[k as usize]);
            if a == b || a == c || b == c {
                continue;
            }
            mesh.indices.extend(piece);
            mesh.layers.push(layers[face]);
            if let Some(edge) = edges.get(face) {
                mesh.edge_paving.push(*edge);
            }
        }
    }
}
