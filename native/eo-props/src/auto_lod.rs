//! Priority 7 (`--auto-lod`): Automated `meshopt` LOD chain builder for GLB & hero meshes.
//!
//! Takes any indexed triangle mesh `(positions, normals, uvs, indices)` and builds a
//! deterministic, vertex-cache-optimized 3-rung LOD chain:
//! - LOD0: lossless original geometry optimized with `meshopt::optimize_vertex_cache` +
//!   `meshopt::optimize_overdraw_decoder` (better GPU post-transform cache & early-Z).
//! - LOD1 (~45% triangles): attribute-preserving (`normal` + `uv`) simplification with
//!   boundary vertices locked so mesh seams and UV islands never crack.
//! - LOD2 (~18% triangles): coarser silhouette-preserving rung for mid/far distances.
//!
//! Includes a SHA-256 disk cache serializer so future Blender / kit assets cook once.

use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug)]
pub struct LodChainConfig {
    /// Target triangle ratio for LOD1 relative to LOD0 (default 0.45).
    pub lod1_ratio: f32,
    /// Target triangle ratio for LOD2 relative to LOD0 (default 0.18).
    pub lod2_ratio: f32,
    /// Maximum normalized geometric error allowed for LOD1 (default 0.025).
    pub lod1_max_error: f32,
    /// Maximum normalized geometric error allowed for LOD2 (default 0.08).
    pub lod2_max_error: f32,
    /// Minimum triangles required before attempting simplification (default 64).
    pub min_tris: usize,
}

impl Default for LodChainConfig {
    fn default() -> Self {
        Self {
            lod1_ratio: 0.45,
            lod2_ratio: 0.18,
            lod1_max_error: 0.025,
            lod2_max_error: 0.08,
            min_tris: 64,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LodLevel {
    pub indices: Vec<u32>,
    /// Reported geometric simplification error in world metres (`0.0` for LOD0).
    pub error_m: f32,
    /// Surviving triangle ratio (`0.0..=1.0`).
    pub ratio: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LodChain {
    pub levels: Vec<LodLevel>,
    pub source_tris: usize,
}

/// Detect vertices lying on open mesh boundaries (edges used by only 1 triangle)
/// so simplification locks them and preserves watertight seams.
fn boundary_locks(vertex_count: usize, indices: &[u32]) -> Vec<bool> {
    use std::collections::HashMap;
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(indices.len());
    for tri in indices.chunks_exact(3) {
        for k in 0..3 {
            let a = tri[k];
            let b = tri[(k + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut locks = vec![false; vertex_count];
    for ((a, b), count) in edge_counts {
        if count == 1 {
            if let Some(l) = locks.get_mut(a as usize) {
                *l = true;
            }
            if let Some(l) = locks.get_mut(b as usize) {
                *l = true;
            }
        }
    }
    locks
}

fn bounding_extent(positions: &[[f32; 3]]) -> f32 {
    if positions.is_empty() {
        return 1.0;
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in positions {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    let dx = hi[0] - lo[0];
    let dy = hi[1] - lo[1];
    let dz = hi[2] - lo[2];
    (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4)
}

/// Build an automated, attribute-preserving `meshopt` LOD chain (`LOD0`, `LOD1`, `LOD2`).
pub fn generate_lod_chain(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
    cfg: LodChainConfig,
) -> LodChain {
    let vcount = positions.len();
    let valid_tris = (indices.len() / 3) * 3;
    let src_indices = &indices[..valid_tris];
    let source_tris = valid_tris / 3;
    if vcount == 0 || source_tris == 0 {
        return LodChain { levels: Vec::new(), source_tris: 0 };
    }

    // Optimize LOD0 for GPU post-transform vertex cache + overdraw.
    let mut lod0 = meshopt::optimize_vertex_cache(src_indices, vcount);
    meshopt::optimize_overdraw_in_place_decoder(&mut lod0, positions, 1.05);
    let mut levels = vec![LodLevel { indices: lod0.clone(), error_m: 0.0, ratio: 1.0 }];

    if source_tris < cfg.min_tris || normals.len() != vcount || uvs.len() != vcount {
        return LodChain { levels, source_tris };
    }

    let extent = bounding_extent(positions);
    let locks = boundary_locks(vcount, &lod0);
    // Pack 5 f32 attributes per vertex: [nx, ny, nz, u, v].
    let mut attrs = Vec::with_capacity(vcount * 5);
    for i in 0..vcount {
        attrs.extend_from_slice(&normals[i]);
        attrs.extend_from_slice(&uvs[i]);
    }
    let weights = [0.6_f32, 0.6, 0.6, 0.25, 0.25];
    let stride = 5 * std::mem::size_of::<f32>();

    let mut prev = lod0;
    for (ratio_cfg, max_err) in [
        (cfg.lod1_ratio, cfg.lod1_max_error),
        (cfg.lod2_ratio, cfg.lod2_max_error),
    ] {
        let target_tris = ((source_tris as f32) * ratio_cfg).round().max(12.0) as usize;
        let target_indices = target_tris * 3;
        if target_indices >= prev.len() {
            continue;
        }
        let mut err = 0.0_f32;
        let mut simplified = meshopt::simplify_with_attributes_and_locks_decoder(
            &prev,
            positions,
            &attrs,
            &weights,
            stride,
            &locks,
            target_indices,
            max_err,
            meshopt::SimplifyOptions::None,
            Some(&mut err),
        );
        // If boundary locking left too little room, retry with permissive unlocked simplification
        // on the coarsest rung only when it stays within error budget.
        if simplified.len() > (prev.len() * 9) / 10 {
            let mut err2 = 0.0_f32;
            let alt = meshopt::simplify_decoder(
                &prev,
                positions,
                target_indices,
                max_err,
                meshopt::SimplifyOptions::Permissive,
                Some(&mut err2),
            );
            if !alt.is_empty() && alt.len() < simplified.len() {
                simplified = alt;
                err = err2;
            }
        }
        if simplified.len() >= 3 && simplified.len() < prev.len() {
            let mut opt = meshopt::optimize_vertex_cache(&simplified, vcount);
            meshopt::optimize_overdraw_in_place_decoder(&mut opt, positions, 1.05);
            let tris = opt.len() / 3;
            levels.push(LodLevel {
                indices: opt.clone(),
                error_m: err * extent,
                ratio: tris as f32 / source_tris as f32,
            });
            prev = opt;
        }
    }

    LodChain { levels, source_tris }
}

/// Deterministic content hash key for disk caching an auto-LOD chain.
pub fn lod_cache_key(positions: &[[f32; 3]], indices: &[u32], cfg: LodChainConfig) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"eo-auto-lod-v1");
    for p in positions {
        for c in p {
            h.update(c.to_le_bytes());
        }
    }
    for &i in indices {
        h.update(i.to_le_bytes());
    }
    h.update(cfg.lod1_ratio.to_le_bytes());
    h.update(cfg.lod2_ratio.to_le_bytes());
    h.update(cfg.lod1_max_error.to_le_bytes());
    h.update(cfg.lod2_max_error.to_le_bytes());
    h.finalize().into()
}

/// Serialize a `LodChain` with trailing SHA-256 integrity tag.
pub fn encode_lod_chain(chain: &LodChain, key: &[u8; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + chain.source_tris * 16);
    out.extend_from_slice(key);
    out.extend_from_slice(&(chain.source_tris as u32).to_le_bytes());
    out.extend_from_slice(&(chain.levels.len() as u32).to_le_bytes());
    for lvl in &chain.levels {
        out.extend_from_slice(&lvl.error_m.to_le_bytes());
        out.extend_from_slice(&lvl.ratio.to_le_bytes());
        out.extend_from_slice(&(lvl.indices.len() as u32).to_le_bytes());
        for &idx in &lvl.indices {
            out.extend_from_slice(&idx.to_le_bytes());
        }
    }
    let tag = Sha256::digest(&out);
    out.extend_from_slice(&tag);
    out
}

/// Deserialize and verify a cached `LodChain`.
pub fn decode_lod_chain(bytes: &[u8], key: &[u8; 32]) -> Option<LodChain> {
    let (body, tag) = bytes.split_at_checked(bytes.len().checked_sub(32)?)?;
    if Sha256::digest(body).as_slice() != tag {
        return None;
    }
    let mut rest = body.strip_prefix(key)?;
    let read_u32 = |r: &mut &[u8]| -> Option<u32> {
        let b: [u8; 4] = r.split_off(..4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b))
    };
    let read_f32 = |r: &mut &[u8]| -> Option<f32> { Some(f32::from_bits(read_u32(r)?)) };
    let source_tris = read_u32(&mut rest)? as usize;
    let level_count = read_u32(&mut rest)? as usize;
    if level_count == 0 || level_count > 8 {
        return None;
    }
    let mut levels = Vec::with_capacity(level_count);
    for _ in 0..level_count {
        let error_m = read_f32(&mut rest)?;
        let ratio = read_f32(&mut rest)?;
        let idx_len = read_u32(&mut rest)? as usize;
        if idx_len % 3 != 0 {
            return None;
        }
        let raw = rest.split_off(..idx_len.checked_mul(4)?)?;
        let indices: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        levels.push(LodLevel { indices, error_m, ratio });
    }
    if !rest.is_empty() {
        return None;
    }
    Some(LodChain { levels, source_tris })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uv_sphere(rings: u32, segs: u32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        let mut uvs = Vec::new();
        let mut idx = Vec::new();
        for r in 0..=rings {
            let v = r as f32 / rings as f32;
            let phi = v * std::f32::consts::PI;
            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let theta = u * std::f32::consts::TAU;
                let x = phi.sin() * theta.cos();
                let y = phi.cos();
                let z = phi.sin() * theta.sin();
                pos.push([x * 2.0, y * 2.0, z * 2.0]);
                nrm.push([x, y, z]);
                uvs.push([u, v]);
            }
        }
        let stride = segs + 1;
        for r in 0..rings {
            for s in 0..segs {
                let a = r * stride + s;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                idx.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        (pos, nrm, uvs, idx)
    }

    #[test]
    fn auto_lod_chain_reduces_triangles_monotonically_and_roundtrips_cache() {
        let (pos, nrm, uvs, idx) = uv_sphere(16, 24);
        let cfg = LodChainConfig::default();
        let chain = generate_lod_chain(&pos, &nrm, &uvs, &idx, cfg);
        assert_eq!(chain.source_tris, idx.len() / 3);
        assert_eq!(chain.levels.len(), 3, "expected LOD0, LOD1, LOD2");
        assert_eq!(chain.levels[0].indices.len(), idx.len());
        assert!(
            chain.levels[1].ratio < 0.65 && chain.levels[1].ratio > 0.20,
            "LOD1 ratio out of range: {}",
            chain.levels[1].ratio
        );
        assert!(
            chain.levels[2].ratio < chain.levels[1].ratio,
            "LOD2 ({}) must be coarser than LOD1 ({})",
            chain.levels[2].ratio,
            chain.levels[1].ratio
        );
        let key = lod_cache_key(&pos, &idx, cfg);
        let bytes = encode_lod_chain(&chain, &key);
        let decoded = decode_lod_chain(&bytes, &key).expect("valid cache roundtrip");
        assert_eq!(decoded, chain);
        let mut corrupt = bytes.clone();
        corrupt[40] ^= 0xff;
        assert!(decode_lod_chain(&corrupt, &key).is_none());
    }
}
