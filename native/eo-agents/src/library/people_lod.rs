//! Distance cooks for the native cast. Use the same triangle targets, surface
//! metrics and chart repair for fitted residents and generated walkers.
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

pub(super) enum Surface<'a> {
    Atlas(Option<&'a mut Vec<u32>>),
    Swatches,
}

/// The old generator builds simpler rings at each step but still emits fine
/// fingers and cloth seams. Simplify each of these tiers in its own bind pose.
/// Keep the bottom six millimetres of tread and the silhouette height stable.
pub(super) fn reduce_cast(tiers: &mut [CookedTier; 4]) -> Result<()> {
    for (tier, target) in tiers[1..].iter_mut().zip(TARGETS) {
        let locked: Vec<_> = tier
            .vertices
            .iter()
            .map(|v| v.pos[1] - tier.min[1] < 0.006 || tier.max[1] - v.pos[1] < 0.002)
            .collect();
        *tier = simplify(tier, &tier.indices, &locked, target, Surface::Swatches)?;
    }
    Ok(())
}

/// A flat colour occupies a 4x4 texel square in the generated 256px atlas.
/// Give it an oblique projection of the bind pose inside its central 2x2,
/// so neighbouring triangles share corners and every derivative stays local.
/// Hair islands and other existing charts keep their own coordinates.
fn swatch_uv(v: &mut AgentVertex, index: u32) {
    let [u, w] = v.uv;
    if v.uv.iter().any(|&p| p % 1024 != 512) || (u >= 49152 && (16384..32768).contains(&w)) {
        return;
    }
    let [x, y, z] = v.pos;
    let pack = |base: u16, t: f32| base.saturating_add_signed((t * 192.).round().clamp(-224., 224.) as i16);
    // Sub-millimetre edges quantise to the same packed coordinate.
    // Offset by less than 1/22 of a texel on a small prime field parabola.
    // Three distinct residues cannot be collinear. Rare ties share the
    // general chart repair used for fitted geometry.
    let n = (index % 23) as i16;
    v.uv = [
        pack(u, x + 0.56 * z).saturating_add_signed(n - 11),
        pack(w, y - 1. - 0.41 * z).saturating_add_signed((n * n % 23) - 11),
    ];
}

pub(super) fn simplify(
    src: &CookedTier,
    indices: &[u32],
    locked: &[bool],
    (budget, tolerance): (usize, f32),
    surface: Surface<'_>,
) -> Result<CookedTier> {
    let generated = matches!(surface, Surface::Swatches);
    let mut sources = match surface {
        Surface::Atlas(mapping) => mapping,
        Surface::Swatches => None,
    };
    let vertices = meshopt::VertexDataAdapter::new(
        bytemuck::cast_slice(&src.vertices),
        std::mem::size_of::<AgentVertex>(),
        0,
    )
    .map_err(|e| anyhow::anyhow!("character LOD: {e}"))?;
    // Include surface direction and the packed chart so that collapses
    // on the jacket preserve the shoulder line and its dye boundaries.
    let mut attrs = Vec::with_capacity(src.vertices.len() * 5);
    for v in &src.vertices {
        attrs.extend(v.normal[..3].iter().map(|&a| f32::from(a) / 127.0));
        attrs.extend(v.uv.map(|a| f32::from(a) / 65535.0));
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
    for tri in reduced.chunks_exact(3) {
        if generated {
            let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(src.vertices[tri[i] as usize].pos));
            if (b - a).cross(c - a).length_squared() <= 1e-22 {
                continue;
            }
        }
        for &index in tri {
            let new = &mut remap[index as usize];
            if *new == u32::MAX {
                *new = out.vertices.len() as u32;
                let mut vertex = src.vertices[index as usize];
                if generated {
                    swatch_uv(&mut vertex, index);
                }
                out.vertices.push(vertex);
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
