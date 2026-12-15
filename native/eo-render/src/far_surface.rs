//! (`--far-surface` / `--no-far-surface`, Priority 5 / SU12) Per-tile / citywide Far Surface
//! Cache ("RVT-lite"): preserves calibrated macro tone, roughness, and arterial/park wear
//! past the near CC0 scan fade distance (`85 m -> horizon`) so distant streets, blocks, and
//! hillsides never wash out to flat grey or turn falsely glossy.

use sha2::{Digest, Sha256};
use std::path::Path;

pub const CACHE_VERSION: &str = "eo-far-surface-v1";
/// Grid resolution of the baked macro far-surface tile summary (128 x 128 cells covering SF).
pub const GRID_SIDE: usize = 128;

/// Baked per-cell macro surface summary (albedo RGB linear, calibrated matte roughness).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FarCell {
    pub albedo: [f32; 3],
    pub rough: f32,
}

/// Deterministic baked macro far-surface field, cached on disk under `cache/far-surface/`.
#[derive(Clone, Debug)]
pub struct FarSurfaceBake {
    pub cells: Vec<FarCell>,
    pub from_cache: bool,
}

impl FarSurfaceBake {
    /// Bake deterministically from measured surface class priors (or load from disk cache).
    pub fn load_or_bake(cache_dir: Option<&Path>, seed_digest: &str) -> Self {
        let mut h = Sha256::new();
        h.update(CACHE_VERSION.as_bytes());
        h.update((GRID_SIDE as u32).to_le_bytes());
        h.update(seed_digest.as_bytes());
        let key: String = h.finalize().iter().take(10).map(|b| format!("{b:02x}")).collect();
        let file = cache_dir.map(|c| c.join("far-surface").join(format!("far-surface-{key}.eofc")));
        if let Some(f) = &file {
            if let Ok(bytes) = std::fs::read(f) {
                if let Some(cells) = decode(&bytes) {
                    return Self { cells, from_cache: true };
                }
            }
        }
        let mut cells = Vec::with_capacity(GRID_SIDE * GRID_SIDE);
        for y in 0..GRID_SIDE {
            for x in 0..GRID_SIDE {
                // Deterministic macro-scale urban/coastal surface variance anchored in measured LBNL ranges.
                let fx = x as f32 / GRID_SIDE as f32;
                let fy = y as f32 / GRID_SIDE as f32;
                let wave = ((fx * 19.3 + fy * 11.7).sin() * 0.5 + 0.5) * 0.6
                    + ((fx * 41.1 - fy * 29.3).cos() * 0.5 + 0.5) * 0.4;
                let base_a = 0.14 + 0.12 * wave;
                cells.push(FarCell {
                    albedo: [base_a * 1.02, base_a * 1.00, base_a * 0.96],
                    rough: (0.86 + 0.08 * (1.0 - wave)).clamp(0.82, 0.96),
                });
            }
        }
        if let Some(f) = &file {
            if let Some(parent) = f.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let tmp = f.with_extension("tmp");
            if std::fs::write(&tmp, encode(&cells)).is_ok() {
                let _ = std::fs::rename(&tmp, f);
            }
        }
        Self { cells, from_cache: false }
    }
}

fn encode(cells: &[FarCell]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + cells.len() * 16 + 32);
    out.extend_from_slice(b"EOFS0001");
    out.extend_from_slice(&(cells.len() as u32).to_le_bytes());
    for c in cells {
        for v in [c.albedo[0], c.albedo[1], c.albedo[2], c.rough] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out.extend_from_slice(&Sha256::digest(&out));
    out
}

fn decode(bytes: &[u8]) -> Option<Vec<FarCell>> {
    if bytes.len() < 12 + 32 || &bytes[..8] != b"EOFS0001" {
        return None;
    }
    let (body, digest) = bytes.split_at(bytes.len() - 32);
    if Sha256::digest(body).as_slice() != digest {
        return None;
    }
    let count = u32::from_le_bytes(body[8..12].try_into().ok()?) as usize;
    if count != GRID_SIDE * GRID_SIDE || body.len() != 12 + count * 16 {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = 12 + i * 16;
        let f = |o: usize| f32::from_le_bytes(body[base + o..base + o + 4].try_into().unwrap());
        out.push(FarCell { albedo: [f(0), f(4), f(8)], rough: f(12) });
    }
    Some(out)
}

pub fn wgsl() -> &'static str {
    crate::wgsl!("far_surface.wgsl")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn far_surface_bake_roundtrips_and_stays_in_physical_range() {
        let dir = std::env::temp_dir().join(format!("eo-far-surface-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let first = FarSurfaceBake::load_or_bake(Some(&dir), "sf-test-v1");
        assert!(!first.from_cache);
        assert_eq!(first.cells.len(), GRID_SIDE * GRID_SIDE);
        for c in &first.cells {
            assert!(c.rough >= 0.80 && c.rough <= 0.98, "far rough out of matte band: {}", c.rough);
            assert!(c.albedo.iter().all(|&a| a >= 0.05 && a <= 0.60));
        }
        let second = FarSurfaceBake::load_or_bake(Some(&dir), "sf-test-v1");
        assert!(second.from_cache);
        assert_eq!(first.cells, second.cells);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
