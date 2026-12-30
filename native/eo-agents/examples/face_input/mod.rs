// SPDX-License-Identifier: Apache-2.0
//! Read a local Creator surface only if the ordered topology matches the source rig.
use anyhow::{Context, Result, ensure};
use eo_agents::dna::Model;
use glam::Vec3;

// The private MES1 study exports have X lateral, Y forward, Z up.
// Convert positions to DNA axes and retain the original mesh slot order.
pub fn rest(model: &Model, bytes: &[u8]) -> Result<Vec<Vec<Vec3>>> {
    let count: usize = model.meshes().iter().map(|m| m.positions.len()).sum();
    let indices: usize = model.meshes().iter().map(|m| m.triangles.len() * 3).sum();
    ensure!(
        bytes.len() == 12 + count * 12 + indices * 4 && &bytes[..4] == b"MES1",
        "invalid Creator mesh extent"
    );
    let number = |p: &[u8]| u32::from_le_bytes(p.try_into().unwrap()) as usize;
    ensure!(
        number(&bytes[4..8]) == count && number(&bytes[8..12]) == indices,
        "mismatched Creator mesh dimensions"
    );
    let mut positions = bytes[12..12 + count * 12].chunks_exact(12);
    let mut result: Vec<Vec<Vec3>> = Vec::new();
    for mesh in model.meshes() {
        let part = positions
            .by_ref()
            .take(mesh.positions.len())
            .map(|row| {
                let scalar =
                    |offset| f32::from_le_bytes(row[offset..offset + 4].try_into().unwrap());
                Vec3::new(scalar(0), scalar(8), scalar(4))
            })
            .collect();
        result.push(part);
    }
    // Creator may choose the opposite quad diagonal. Check triangle
    // membership in the original polygon rather than forcing one split.
    let mut triangles = bytes[12 + count * 12..].chunks_exact(12);
    let mut offset = 0;
    for mesh in model.meshes() {
        let mut possible = std::collections::HashMap::new();
        let mut remaining = Vec::new();
        for (i, polygon) in mesh.polygons.iter().enumerate() {
            let corners = polygon.map(|v| offset + mesh.corners[v as usize].position as usize);
            let quad = polygon[2] != polygon[3];
            remaining.push(if quad { 2 } else { 1 });
            for omit in 0..if quad { 4 } else { 1 } {
                let skip = if quad { omit } else { 3 };
                let mut triangle =
                    std::array::from_fn::<_, 3, _>(|j| corners[j + usize::from(j >= skip)]);
                triangle.sort_unstable();
                ensure!(
                    possible.insert(triangle, i).is_none(),
                    "ambiguous source triangle"
                );
            }
        }
        for row in triangles.by_ref().take(mesh.triangles.len()) {
            let mut triangle = [number(&row[..4]), number(&row[4..8]), number(&row[8..])];
            triangle.sort_unstable();
            let i = possible
                .remove(&triangle)
                .context("unexpected Creator triangle")?;
            ensure!(remaining[i] > 0, "duplicate polygon occupancy");
            remaining[i] -= 1;
        }
        ensure!(
            remaining.iter().all(|&n| n == 0),
            "missing Creator triangle"
        );
        offset += mesh.positions.len();
    }
    ensure!(
        result.iter().flatten().all(|v| v.is_finite()),
        "non-finite face position"
    );
    Ok(result)
}
