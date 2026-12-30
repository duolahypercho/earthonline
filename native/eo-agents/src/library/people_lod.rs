//! Shared distance targets, surface metrics and UV repair for fitted characters.
use super::{AgentVertex, CookedTier};
use anyhow::{Result, ensure};
use glam::{DVec2, Vec3};

pub(super) const TARGETS: [(usize, f32); 3] = [(14000, 0.004), (3600, 0.012), (900, 0.03)];

// Do the determinant in packed texel units. f64 represents all u16
// coordinate differences and their products exactly, including tiny charts.
pub(super) fn valid_chart(triangle: [[u16; 2]; 3]) -> bool {
    let [a, b, c] = triangle.map(|uv| DVec2::from(uv.map(f64::from)));
    (b - a).perp_dot(c - a) != 0.0
}

// A collapse at a folded skin edge can leave two coincident faces with
// opposite winding. They contribute no boundary and can shade in either
// direction at equal depth. Take both out before remapping the UV corners.
fn opposed_skin_faces(vertices: &[AgentVertex], indices: &[u32]) -> Vec<bool> {
    let mut pending = std::collections::HashMap::new();
    let mut remove = vec![false; indices.len() / 3];
    for (slot, tri) in indices.chunks_exact(3).enumerate() {
        if !tri.iter().all(|&i| {
            crate::vertex_role(vertices[i as usize].tag) == crate::M_ROLE_BODY_SKIN
        }) {
            continue;
        }
        let [a, b, c] = [tri[0], tri[1], tri[2]];
        // Start at the smallest index, keeping the winding.
        let face = [a, b, c].min([b, c, a]).min([c, a, b]);
        let [a, b, c] = face;
        if let Some(other) = pending.remove(&[a, c, b]) {
            remove[other] = true;
            remove[slot] = true;
        } else {
            pending.insert(face, slot);
        }
    }
    remove
}

pub(super) fn simplify(
    src: &CookedTier,
    indices: &[u32],
    locked: &[bool],
    (budget, tolerance): (usize, f32),
    mut sources: Option<&mut Vec<u32>>,
    portrait_chart: Option<&[crate::HeroVertexExtra]>,
) -> Result<CookedTier> {
    let vertices = meshopt::VertexDataAdapter::new(
        bytemuck::cast_slice(&src.vertices),
        std::mem::size_of::<AgentVertex>(),
        0,
    )
    .map_err(|e| anyhow::anyhow!("character LOD: {e}"))?;
    // Include surface direction and the packed chart so that collapses
    // on the jacket preserve the shoulder line and its dye boundaries.
    let mut attrs = Vec::with_capacity(src.vertices.len() * 5);
    for (i, v) in src.vertices.iter().enumerate() {
        // The live face uses the detailed chart. Give sharp folds more
        // weight in the metric without changing stored normals or UVs.
        let (uv, weight, normal_weight) = portrait_chart
            .map(|chart| chart[i])
            .filter(|e| e.attrs[3] == 0x11)
            .map_or((v.uv, 1.0, 1.0), |e| (e.hd_uv, 2.0, 4.0));
        attrs.extend(v.normal[..3].iter().map(|&a| f32::from(a) / 127.0 * normal_weight));
        attrs.extend(uv.map(|a| f32::from(a) * weight / 65535.0));
    }
    let reduced = meshopt::simplify_with_attributes_and_locks(
        indices,
        &vertices,
        &attrs,
        &[0.002, 0.002, 0.002, 0.02, 0.02],
        5 * std::mem::size_of::<f32>(),
        locked,
        (budget * 3).min(indices.len()),
        tolerance,
        meshopt::SimplifyOptions::empty(),
        None,
    );
    let mut remap = vec![u32::MAX; src.vertices.len()];
    let mut out = CookedTier {
        min: src.min,
        max: src.max,
        ..Default::default()
    };
    // A collapse can make a sliver exactly collinear at f32 precision.
    let opposed = portrait_chart.map(|_| opposed_skin_faces(&src.vertices, &reduced));
    for (slot, tri) in reduced.chunks_exact(3).enumerate() {
        if opposed.as_ref().is_some_and(|faces| faces[slot]) {
            continue;
        }
        let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(src.vertices[tri[i] as usize].pos));
        if (b - a).cross(c - a).length_squared() <= 1e-22 {
            continue;
        }
        for &index in tri {
            let new = &mut remap[index as usize];
            if *new == u32::MAX {
                *new = out.vertices.len() as u32;
                out.vertices.push(src.vertices[index as usize]);
                if let Some(sources) = sources.as_deref_mut() {
                    sources.push(index);
                }
            }
            out.indices.push(*new);
        }
    }
    // A collapse can leave three samples on one atlas line. Split only
    // those corners and adjust one packed unit (1/256 of a texel). XOR
    // preserves the chart quadrant, including at texture edges.
    ensure!(!out.indices.is_empty(), "empty LOD");
    for tri in out.indices.chunks_exact_mut(3) {
        let mut uv = [tri[0], tri[1], tri[2]].map(|i| out.vertices[i as usize].uv);
        if valid_chart(uv) {
            continue;
        }
        if uv[0] == uv[1] {
            uv[1][0] ^= 1;
            let mut v = out.vertices[tri[1] as usize];
            v.uv = uv[1];
            if let Some(sources) = sources.as_deref_mut() {
                sources.push(sources[tri[1] as usize]);
            }
            tri[1] = out.vertices.len() as u32;
            out.vertices.push(v);
        }
        if !valid_chart(uv) {
            let axis = usize::from(uv[0][0] != uv[1][0]);
            uv[2][axis] ^= 1;
            let mut v = out.vertices[tri[2] as usize];
            v.uv = uv[2];
            if let Some(sources) = sources.as_deref_mut() {
                sources.push(sources[tri[2] as usize]);
            }
            tri[2] = out.vertices.len() as u32;
            out.vertices.push(v);
        }
        ensure!(valid_chart(uv), "degenerate simplified UV");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_skin_removes_only_opposite_winding_pairs() {
        let mut vertices = [AgentVertex::default(); 7];
        for v in &mut vertices[..4] {
            v.tag = crate::tag_with_role(0, 0, crate::M_ROLE_BODY_SKIN);
        }
        let indices = [
            0, 1, 2, 2, 1, 3, 1, 0, 2,  // opposing skin faces and their neighbour
            0, 2, 3, 3, 0, 2,           // same winding
            4, 5, 6, 6, 5, 4,           // another material
        ];
        assert_eq!(
            opposed_skin_faces(&vertices, &indices),
            [true, false, true, false, false, false, false]
        );
    }
    #[test]
    fn metahuman_distance_tiers_keep_contact_charts_and_joint_weights() {
        let Some(root) = eo_data::external::METAHUMAN_ACTOR.root().filter(|p| p.join("cast.json").is_file()) else {
            eprintln!("no MetaHuman actor pack, skipping distance tiers");
            return;
        };
        let fit = std::env::var_os("EO_METAHUMAN_FIT").map(std::path::PathBuf::from);
        let mut lib = crate::library::Library::default()
            .with_portrait_build(&root, fit.as_deref(), true, crate::PortraitHair::Source.into(), None).unwrap();
        if let Some(crowd) = std::env::var_os("EO_METAHUMAN_CROWD") {
            lib = lib.with_resident_profiles(std::path::Path::new(&crowd), crate::PortraitHair::Source, 452).unwrap();
        }
        assert!(!lib.meta.people_models.is_empty());
        for &model in &lib.meta.people_models {
            let gpu = lib.models[model as usize];
            let mut previous = None;
            for mesh in gpu.meshes {
                let m = lib.meshes[mesh as usize];
                let indices = &lib.indices[m.first_index as usize..][..m.index_count as usize];
                let base = m.base_vertex as usize;
                let used: std::collections::HashSet<_> = indices.iter().copied().collect();
                assert!(!indices.is_empty() && !used.is_empty());
                if let Some((v, i)) = previous {
                    assert!(used.len() < v && indices.len() < i, "model {model} at mesh {mesh}");
                }
                previous = Some((used.len(), indices.len()));
                let mut low = f32::MAX;
                let mut high = f32::MIN;
                for j in used {
                    let p = lib.vertices[base + j as usize];
                    low = low.min(p.pos[1]);
                    high = high.max(p.pos[1]);
                    assert_eq!(p.weights.map(u16::from).iter().sum::<u16>(), 255);
                    assert!(p.joints.iter().all(|&j| j < 55));
                    let material = &lib.materials[(p.tag & 0xffff) as usize];
                    let atlas = &lib.atlases[material.layer as usize];
                    let [u, w] = p.uv.map(|x| usize::from(x >> 8));
                    assert_eq!(atlas.maps[0][(w * 256 + u) * 4 + 3], 255);
                }
                assert!(low.abs() < 0.12 && (1.2..2.5).contains(&(high - low)));
                for tri in indices.chunks_exact(3) {
                    let corners = [0, 1, 2].map(|k| lib.vertices[base + tri[k] as usize]);
                    let [a, b, c] = corners.map(|v| Vec3::from(v.pos));
                    assert!((b - a).cross(c - a).length_squared() > 1e-22);
                    assert!(valid_chart(corners.map(|v| v.uv)));
                }
            }
        }
    }
}
