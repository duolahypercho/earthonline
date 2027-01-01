//! Bounded offline dicing for one isolated UV0 chart. Use the same linear
//! ORM alpha and top-plane convention as pom_surface. The indexed result
//! enters the ordinary Nanite cook, including its view-dependent cuts.
use eo_assets::{kit::BakedMaps, park_models::ParkAssetMesh};
use glam::{Vec2, Vec3};
use std::collections::HashMap;

pub(crate) struct Diced {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    min: Vec3,
    max: Vec3,
}

impl Diced {
    pub fn install(self, mesh: &mut ParkAssetMesh) {
        mesh.positions = self.positions;
        mesh.normals = self.normals;
        mesh.uvs = self.uvs;
        mesh.indices = self.indices;
        mesh.min = self.min.to_array();
        mesh.max = self.max.to_array();
        mesh.parts[0].min = mesh.min;
        mesh.parts[0].max = mesh.max;
        mesh.parts[0].index_count = mesh.indices.len() as u32;
    }
}

// Linear, clamped, mip zero. Texel centers lie half a texel inside the chart.
fn height(maps: &BakedMaps, uv: [f32; 2]) -> f32 {
    let side = maps.res;
    let [x, y] = uv.map(|v| (v * side as f32 - 0.5).clamp(0., (side - 1) as f32));
    let row = |i: usize| {
        let tap = |j: usize| f32::from(maps.orm[(i * side + j) * 4 + 3]) / 255.;
        let a = tap(x as usize);
        a + (tap(x.ceil() as usize) - a) * x.fract()
    };
    let a = row(y as usize);
    a + (row(y.ceil() as usize) - a) * y.fract()
}

pub(crate) fn dice(
    mesh: &ParkAssetMesh,
    maps: &BakedMaps,
    depth: f32,
    budget: u32,
) -> Option<Diced> {
    let [part] = mesh.parts.as_slice() else {
        return None;
    };
    let [material] = mesh.materials.as_slice() else {
        return None;
    };
    if !(depth > 0. && depth.is_finite())
        || maps.res == 0
        || maps.res.checked_mul(maps.res)?.checked_mul(4)? != maps.orm.len()
        || material.orm.is_none()
        || mesh.missing_uv_primitives != 0
        || part.material != 0
        || part.first_index != 0
        || part.index_count as usize != mesh.indices.len()
        || part.index_count == 0
        || !part.index_count.is_multiple_of(3)
    {
        return None;
    }
    // All neighbors use the same dyadic level. Cap the level by linear
    // texel resolution as well as the producer's index and triangle budgets.
    let mut target = part.index_count / 3;
    let limit = budget.min(u32::MAX / 3);
    let mut steps = 1;
    while target <= limit / 4 && steps < maps.res {
        target *= 4;
        steps *= 2;
    }
    if steps == 1 {
        return None;
    }
    let mut points = Vec::<Vec3>::new();
    let mut normals = Vec::<Vec3>::new();
    let mut uvs = Vec::<Vec2>::new();
    let mut indices = Vec::new();
    indices.try_reserve_exact(part.index_count as usize).ok()?;
    let mut corners = HashMap::new();
    for &id in &mesh.indices {
        let i = id as usize;
        let p = Vec3::from(*mesh.positions.get(i)?);
        let n = Vec3::from(*mesh.normals.get(i)?).try_normalize()?;
        let uv = Vec2::from(*mesh.uvs.get(i)?);
        if !p.is_finite() || !uv.to_array().iter().all(|x| (0.0..=1.0).contains(x)) {
            return None;
        }
        // Split chart edges or hard normals could move one half of a seam.
        let key = p.to_array().map(|x| if x == 0. { 0 } else { x.to_bits() });
        let id = *corners.entry(key).or_insert_with(|| {
            points.push(p);
            normals.push(n);
            uvs.push(uv);
            points.len() - 1
        });
        if normals[id] != n || uvs[id] != uv {
            return None;
        }
        indices.push(u32::try_from(id).ok()?);
    }
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|k| uvs[tri[k] as usize]);
        if (b - a).perp_dot(c - a) == 0. {
            return None;
        }
    }
    while steps > 1 {
        let mut edges = HashMap::new();
        let mut midpoint = |a: u32, b: u32| -> Option<u32> {
            let key = (a.min(b), a.max(b));
            if let Some(&index) = edges.get(&key) {
                return Some(index);
            }
            let (l, r) = (a as usize, b as usize);
            let index = u32::try_from(points.len()).ok()?;
            points.push((points[l] + points[r]) * 0.5);
            normals.push((normals[l] + normals[r]).try_normalize()?);
            uvs.push((uvs[l] + uvs[r]) * 0.5);
            edges.insert(key, index);
            Some(index)
        };
        let mut next = Vec::new();
        next.try_reserve_exact(indices.len().checked_mul(4)?).ok()?;
        for tri in indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]];
            let (x, y, z) = (midpoint(a, b)?, midpoint(b, c)?, midpoint(c, a)?);
            next.extend([a, x, z, x, b, y, z, y, c, x, y, z]);
        }
        indices = next;
        steps /= 2;
    }
    let mut min = Vec3::INFINITY;
    let mut max = Vec3::NEG_INFINITY;
    let mut positions = Vec::with_capacity(points.len());
    let mut moved = false;
    for ((&p, &n), uv) in points.iter().zip(&normals).zip(&uvs) {
        let q = p - n * (depth * (1. - height(maps, uv.to_array())));
        if !q.is_finite() {
            return None;
        }
        moved |= p != q;
        min = min.min(q);
        max = max.max(q);
        positions.push(q.to_array());
    }
    if !moved {
        return None;
    }
    // Reject inverted or degenerate faces before touching the original.
    // A supplied tangent normal map already contains the scan gradients.
    let derive = material.normal.is_none();
    if derive {
        normals.fill(Vec3::ZERO);
    }
    for tri in indices.chunks_exact(3) {
        let ids = [0, 1, 2].map(|k| tri[k] as usize);
        let [a, b, c] = ids.map(|id| points[id]);
        let [d, e, f] = ids.map(|id| Vec3::from(positions[id]));
        let face = (e - d).cross(f - d);
        let dot = face.dot((b - a).cross(c - a));
        if !(dot.is_finite() && dot > 0.) {
            return None;
        }
        if derive {
            for i in ids {
                normals[i] += face;
            }
        }
    }
    let normals = normals
        .into_iter()
        .map(|v| Some(v.try_normalize()?.to_array()))
        .collect::<Option<Vec<_>>>()?;
    Some(Diced {
        positions,
        normals,
        uvs: uvs.iter().map(|v| v.to_array()).collect(),
        indices,
        min,
        max,
    })
}

#[cfg(test)]
mod tests;
