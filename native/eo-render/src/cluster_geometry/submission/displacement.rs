//! Bounded height sampling for one isolated UV0 chart. Use the same linear
//! ORM alpha and top-plane convention as pom_surface. The indexed result
//! supplies the camera with edge-compatible, view-dependent patch cuts.
use crate::{
    authored::{F_UV0_MAPS, GpuMaterial},
    cluster_geometry::{CLUSTER_TRIANGLES, Cluster, Cooked, MISSING, nanite_pages::materials},
    scene::{GpuObject, Vertex},
};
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

pub(crate) mod evidence;
pub(crate) mod projected;

fn subdivide(indices: &[u32], mut insert: impl FnMut(u32, u32) -> Option<u32>) -> Option<Vec<u32>> {
    let mut edges = HashMap::new();
    let mut midpoint = |a: u32, b: u32| -> Option<u32> {
        let key = (a.min(b), a.max(b));
        if let Some(&index) = edges.get(&key) {
            return Some(index);
        }
        let index = insert(a, b)?;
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
    Some(next)
}

// A shared edge needs precisely two opposite incidents. The remaining
// edges are the only ones that can be exposed to a neighbouring chart.
fn boundary_edges(indices: &[u32]) -> Option<impl Iterator<Item = [u32; 2]>> {
    let mut edges = HashMap::new();
    for face in indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (face[k], face[(k + 1) % 3]);
            let mask = edges.entry((a.min(b), a.max(b))).or_insert(0u8);
            let winding = if a < b { 1 } else { 2 };
            if a == b || *mask & winding != 0 {
                return None;
            }
            *mask |= winding;
        }
    }
    Some(edges.into_iter().filter_map(|((a, b), mask)| (mask != 3).then_some([a, b])))
}

// A T-junction has two different sample grids along one apparent seam.
// Matching UVs and normals do not guarantee that a piecewise linear
// height trace agrees there. Keep the original mesh and parallax.
// Search the open interval along each edge's longest axis before testing
// collinearity in 3D. Only source corners participate, before subdivision.
fn conforming_chart(points: &[Vec3], indices: &[u32]) -> Option<()> {
    let mut by_axis: [Vec<usize>; 3] = Default::default();
    for [a, b] in boundary_edges(indices)? {
        let (a, b) = (points[a as usize].as_dvec3(), points[b as usize].as_dvec3());
        let edge = b - a;
        let axis = (0usize..3).max_by(|&i, &j| edge[i].abs().total_cmp(&edge[j].abs()))?;
        let sorted = &mut by_axis[axis];
        if sorted.is_empty() {
            sorted.extend(0..points.len());
            sorted.sort_unstable_by(|&i, &j| points[i][axis].total_cmp(&points[j][axis]));
        }
        let lo = a[axis].min(b[axis]) as f32;
        let hi = a[axis].max(b[axis]) as f32;
        let start = sorted.partition_point(|&i| points[i][axis] <= lo);
        let end = sorted.partition_point(|&i| points[i][axis] < hi);
        // Cross product magnitude is edge length times distance from the line.
        let tolerance = edge.length_squared() * f64::from(4. * f32::EPSILON);
        for &i in &sorted[start..end] {
            let delta = points[i].as_dvec3() - a;
            if delta.cross(edge).length_squared() <= tolerance * tolerance {
                return None;
            }
        }
    }
    Some(())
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
    conforming_chart(&points, &indices)?;
    while steps > 1 {
        indices = subdivide(&indices, |a, b| {
            let (l, r) = (a as usize, b as usize);
            let index = u32::try_from(points.len()).ok()?;
            points.push((points[l] + points[r]) * 0.5);
            normals.push((normals[l] + normals[r]).try_normalize()?);
            uvs.push((uvs[l] + uvs[r]) * 0.5);
            Some(index)
        })?;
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

// A packet keeps the four words of an exact source quartet. The first
// is its source offset. The other three hold the shared edge thresholds.
// Never persist this camera-only representation or pass it to shadow/ray
// selection, which retain the complete displaced source.
fn chart_packets(source: &[u32], vertices: &[Vertex], base: i32) -> Option<Vec<[u32; 4]>> {
    let mut records = Vec::with_capacity(source.len() / 12);
    // None after the second incident face. A third face is non-manifold.
    let mut edges = HashMap::new();
    for (i, face) in source.chunks_exact(12).enumerate() {
        let [a, x, z, _, b, y, _, _, c, _, _, _]: [u32; 12] = face.try_into().ok()?;
        if face != [a, x, z, x, b, y, z, y, c, x, y, z] {
            return None;
        }
        let mut p = [Vec3::ZERO; 6];
        for (point, id) in p.iter_mut().zip([a, b, c, x, y, z]) {
            *point = Vec3::from(vertices.get(id.checked_add_signed(base)? as usize)?.pos);
            if !point.is_finite() {
                return None;
            }
        }
        let normal = (p[1] - p[0]).cross(p[2] - p[0]);
        // Every transition face in the GPU templates must have the same
        // winding. A fold would invalidate both coverage and normal culling.
        for [l, r, t] in [
            [0usize, 1, 2],
            [0, 3, 2],
            [3, 1, 2],
            [1, 4, 0],
            [4, 2, 0],
            [2, 5, 1],
            [5, 0, 1],
            [3, 4, 2],
            [4, 5, 0],
            [5, 3, 1],
            [0, 3, 5],
            [3, 1, 4],
            [5, 4, 2],
            [3, 4, 5],
        ] {
            let area = (p[r] - p[l]).cross(p[t] - p[l]).dot(normal);
            if !area.is_finite() || area <= 0. {
                return None;
            }
        }

        // Both cuts interpolate deviations from the same affine triangle.
        // Twice the largest deviation bounds their separation. Also retain
        // the full vertex attributes while the midpoint span is resolved.
        let mut bound = 0.0f32;
        for k in 0..3 {
            let u = p[k];
            let v = p[(k + 1) % 3];
            bound = bound
                .max((p[3 + k] * 2. - u - v).length())
                .max((u - v).length() * 0.5);
        }
        if !bound.is_finite() {
            return None;
        }
        // Negative thresholds force exterior edges to remain fully split.
        let mut record = [(-1.0f32).to_bits(); 4];
        record[0] = u32::try_from(i * 12).ok()?;
        records.push(record);
        for (edge, (l, r, mid)) in [(a, b, x), (b, c, y), (c, a, z)].into_iter().enumerate() {
            use std::collections::hash_map::Entry;
            match edges.entry((l.min(r), l.max(r))) {
                Entry::Vacant(slot) => {
                    slot.insert(Some((l, mid, i, edge, bound)));
                }
                Entry::Occupied(mut slot) => {
                    let (start, other_mid, other, side, error) = slot.get_mut().take()?;
                    if start != r || mid != other_mid {
                        return None;
                    }
                    let shared = bound.max(error).to_bits();
                    records[i][1 + edge] = shared;
                    records[other][1 + side] = shared;
                }
            }
        }
    }
    Some(records)
}

fn install_chart(
    mesh: &mut Cooked,
    id: u32,
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    materials: &[GpuMaterial],
) -> Option<()> {
    let o = objects.get(id as usize)?;
    let m = materials.get(o.material as usize)?;
    if !((m.flags & F_UV0_MAPS != 0 && m.params[3] == 0.) || projected::owns(m))
        || o.index_count == 0
        || !o.index_count.is_multiple_of(12)
    {
        return None;
    }
    let end = o.first_index.checked_add(o.index_count)?;
    let source = indices.get(o.first_index as usize..end as usize)?;
    let mut leaves = Vec::new();
    let mut at = 0usize;
    for (i, c) in mesh
        .clusters
        .iter()
        .enumerate()
        .filter(|(_, c)| c.object_id == id)
    {
        let n = c.coarse_count as usize;
        if c.page != MISSING
            || c.parent != 0
            || c.children != 0
            || c.fine_count != 0
            || n == 0
            || n > CLUSTER_TRIANGLES * 3
            || !n.is_multiple_of(12)
        {
            return None;
        }
        let first = c.coarse_first as usize;
        let offsets = mesh.coarse_indices.get(first..first + n / 3)?;
        if !offsets
            .iter()
            .copied()
            .eq((at..at + n).step_by(3).map(|x| x as u32))
        {
            return None;
        }
        leaves.push((i, first, at / 3, n / 3));
        at += n;
    }
    if at != source.len() {
        return None;
    }
    let records = chart_packets(source, vertices, o.base_vertex)?;
    let words: &[u32] = bytemuck::cast_slice(&records);
    // No writes before the whole object, including cross-leaf edges, passes.
    for (i, first, offset, len) in leaves {
        mesh.coarse_indices[first..first + len].copy_from_slice(&words[offset..offset + len]);
        mesh.clusters[i].fine_first = MISSING;
        mesh.clusters[i].source_or_cone = 0;
    }
    mesh.displacement.adaptive_charts += 1;
    mesh.displacement.adaptive_patches += records.len() as u32;
    Some(())
}

/// An adaptive leaf has no second cut stored in the palette. Its single
/// material covers the complete quartet and every edge-compatible cut of
/// it. Mark only these headers, after validating the original material and
/// the complete immutable source length. Never tag a normal short draw.
pub(crate) fn tag_patch_materials(
    slots: &[[u32; 4]],
    clusters: &[Cluster],
    words: &mut [u32],
) -> Option<()> {
    for (i, &[object, material, id, skip]) in slots.iter().enumerate() {
        let c = clusters.get(id as usize)?;
        if c.page != MISSING || c.fine_first != MISSING || c.children != 0 {
            continue;
        }
        if c.object_id != object
            || c.parent != 0
            || c.fine_count != 0
            || skip != 0
            || !c.coarse_count.is_multiple_of(12)
        {
            return None;
        }
        let at = i * 4;
        let [palette, coarse, fine, count]: [u32; 4] = words.get(at..at + 4)?.try_into().ok()?;
        let max = c.coarse_count / 3;
        let local = coarse & 63;
        if fine != MISSING
            || count != 0
            || materials::single(local, max)? != coarse
            || (palette as usize) < 4 * slots.len()
            || words.get(palette.checked_add(local)? as usize) != Some(&material)
        {
            return None;
        }
        words[at + 3] = 0x8000_0000 | max;
    }
    Some(())
}

pub(crate) fn install_camera(
    mesh: &mut Cooked,
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    materials: &[GpuMaterial],
) {
    if mesh.height_objects.is_empty() || !mesh.shared || !mesh.page_report.nanite_lod {
        return;
    }
    // The marker is internal to this upload. Disk metadata cannot set it.
    for c in &mut mesh.clusters {
        if c.page == MISSING {
            c.fine_first = 0;
        }
    }
    for id in std::mem::take(&mut mesh.height_objects) {
        let _ = install_chart(mesh, id, vertices, indices, objects, materials);
    }
}

#[cfg(test)]
mod tests;
