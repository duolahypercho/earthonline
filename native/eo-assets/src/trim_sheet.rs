//! Priority 8 (`--trim-sheets`): Shared 4K (4096×4096) PBR Architectural Trim Sheet Library.
//!
//! Provides 8 deterministic horizontal 512 px × 4096 px architectural trim strips
//! (beveled stone cornices, anodized mullions, brushed stainless rails, painted steel
//! flanges, chamfered granite kerbs/plinths, weathered bronze doorway frames, precast
//! roof coping with drip reveal, and Victorian beveled wood casings).
//!
//! Every future Blender or procedural kit asset can map architectural edges directly onto
//! `strip_uv_rect(strip)` to inherit consistent 4K beveled normals, baked edge curvature,
//! drip-groove cavity AO, and physically calibrated roughness/metalness ranges.

use sha2::{Digest, Sha256};

/// Canonical resolution of the shared architectural trim sheet (4K square).
pub const TRIM_SHEET_SIZE: u32 = 4096;
/// Number of horizontal trim strips packed into the 4K atlas (512 px tall each).
pub const TRIM_STRIP_COUNT: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TrimStrip {
    LimestoneCornice = 0,
    AnodizedMullion = 1,
    BrushedStainless = 2,
    PaintedSteelFlange = 3,
    GraniteKerbPlinth = 4,
    WeatheredBronze = 5,
    PrecastCoping = 6,
    PaintedWoodCasing = 7,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrimStripSpec {
    pub strip: TrimStrip,
    pub name: &'static str,
    /// Calibrated linear base albedo (within physical dielectric / metal bounds).
    pub base_albedo: [f32; 3],
    /// Nominal microfacet roughness (`0.04..=0.98`).
    pub roughness: f32,
    /// Metallic factor (`0.0` dielectric or `0.85..=0.98` architectural metal).
    pub metallic: f32,
    /// Horizontal world tile span per full U repeat (metres).
    pub world_u_span_m: f32,
    /// Vertical trim height in world metres.
    pub world_v_height_m: f32,
    /// Bevel chamfer fraction of strip height (top & bottom).
    pub bevel_frac: f32,
    /// Whether the strip includes a recessed rain-drip / shadow reveal groove.
    pub has_drip_groove: bool,
}

pub const TRIM_STRIPS: [TrimStripSpec; TRIM_STRIP_COUNT] = [
    TrimStripSpec {
        strip: TrimStrip::LimestoneCornice,
        name: "limestone_cornice",
        base_albedo: [0.54, 0.51, 0.45],
        roughness: 0.68,
        metallic: 0.0,
        world_u_span_m: 4.0,
        world_v_height_m: 0.45,
        bevel_frac: 0.16,
        has_drip_groove: true,
    },
    TrimStripSpec {
        strip: TrimStrip::AnodizedMullion,
        name: "anodized_mullion",
        base_albedo: [0.16, 0.15, 0.14],
        roughness: 0.34,
        metallic: 0.85,
        world_u_span_m: 2.0,
        world_v_height_m: 0.14,
        bevel_frac: 0.14,
        has_drip_groove: false,
    },
    TrimStripSpec {
        strip: TrimStrip::BrushedStainless,
        name: "brushed_stainless",
        base_albedo: [0.72, 0.73, 0.74],
        roughness: 0.24,
        metallic: 0.96,
        world_u_span_m: 2.0,
        world_v_height_m: 0.18,
        bevel_frac: 0.12,
        has_drip_groove: false,
    },
    TrimStripSpec {
        strip: TrimStrip::PaintedSteelFlange,
        name: "painted_steel_flange",
        base_albedo: [0.22, 0.24, 0.26],
        roughness: 0.44,
        metallic: 0.15,
        world_u_span_m: 3.0,
        world_v_height_m: 0.30,
        bevel_frac: 0.15,
        has_drip_groove: true,
    },
    TrimStripSpec {
        strip: TrimStrip::GraniteKerbPlinth,
        name: "granite_kerb_plinth",
        base_albedo: [0.43, 0.42, 0.40],
        roughness: 0.62,
        metallic: 0.0,
        world_u_span_m: 3.0,
        world_v_height_m: 0.35,
        bevel_frac: 0.18,
        has_drip_groove: false,
    },
    TrimStripSpec {
        strip: TrimStrip::WeatheredBronze,
        name: "weathered_bronze",
        base_albedo: [0.34, 0.27, 0.19],
        roughness: 0.38,
        metallic: 0.88,
        world_u_span_m: 2.0,
        world_v_height_m: 0.22,
        bevel_frac: 0.14,
        has_drip_groove: true,
    },
    TrimStripSpec {
        strip: TrimStrip::PrecastCoping,
        name: "precast_coping",
        base_albedo: [0.56, 0.55, 0.52],
        roughness: 0.72,
        metallic: 0.0,
        world_u_span_m: 4.0,
        world_v_height_m: 0.32,
        bevel_frac: 0.16,
        has_drip_groove: true,
    },
    TrimStripSpec {
        strip: TrimStrip::PaintedWoodCasing,
        name: "painted_wood_casing",
        base_albedo: [0.64, 0.62, 0.58],
        roughness: 0.54,
        metallic: 0.0,
        world_u_span_m: 2.5,
        world_v_height_m: 0.20,
        bevel_frac: 0.18,
        has_drip_groove: true,
    },
];

/// Return the mip-safe UV rectangle `[u0, v0, u1, v1]` inside the 4K trim sheet for `strip`,
/// inset vertically by 4 texels (`4 / 4096`) to prevent bilinear/mip bleed across strips.
pub fn strip_uv_rect(strip: TrimStrip) -> [f32; 4] {
    let idx = strip as usize;
    let inv_n = 1.0 / TRIM_STRIP_COUNT as f32;
    let pad_v = 4.0 / TRIM_SHEET_SIZE as f32;
    let v0 = idx as f32 * inv_n + pad_v;
    let v1 = (idx + 1) as f32 * inv_n - pad_v;
    [0.0, v0, 1.0, v1]
}

/// Baked PBR maps for one trim strip (OpenGL `+Y` tangent normals, curvature, AO, height).
#[derive(Clone, Debug)]
pub struct TrimStripMaps {
    pub width: u32,
    pub height: u32,
    /// Tangent-space OpenGL `+Y` normals in `[-1, 1]`, length `width * height`.
    pub normals: Vec<[f32; 3]>,
    /// Baked convexity/edge-wear curvature (`0.0 = concave groove`, `0.5 = flat`, `1.0 = sharp convex bevel`).
    pub curvature: Vec<f32>,
    /// Baked ambient occlusion (`0.25..=1.0`).
    pub ao: Vec<f32>,
    /// Normalized profile height (`0.0..=1.0`).
    pub height_map: Vec<f32>,
}

/// Deterministically bake beveled chamfer normals, edge curvature, drip-groove AO, and
/// profile height for a trim strip (suitable for compositing over 4K CC0 scans or baking
/// directly into the 4096×4096 trim atlas).
pub fn bake_trim_strip_profile(spec: &TrimStripSpec, width: u32, height: u32) -> TrimStripMaps {
    let w = width.max(8) as usize;
    let h = height.max(8) as usize;
    let count = w * h;
    let mut normals = Vec::with_capacity(count);
    let mut curvature = Vec::with_capacity(count);
    let mut ao = Vec::with_capacity(count);
    let mut height_map = Vec::with_capacity(count);

    let bv = spec.bevel_frac.clamp(0.05, 0.30);
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32; // 0 = top edge, 1 = bottom edge
        // Profile height, vertical slope dh/dv, curvature, and cavity AO along strip cross-section.
        let (mut prof_h, mut slope_y, mut curv, mut occ) = if v < bv {
            // Top 45-deg chamfered bevel facing upward (+Y in OpenGL tangent space).
            let t = v / bv;
            let smooth = t * t * (3.0 - 2.0 * t);
            let edge_peak = 1.0 - (t - 0.85).abs() / 0.25;
            (0.45 + 0.55 * smooth, 0.72 * (1.0 - smooth * 0.55), 0.55 + 0.42 * edge_peak.clamp(0.0, 1.0), 0.88 + 0.12 * smooth)
        } else if v > 1.0 - bv {
            // Bottom chamfer / drip overhang facing downward (-Y).
            let t = (1.0 - v) / bv;
            let smooth = t * t * (3.0 - 2.0 * t);
            let edge_peak = 1.0 - (t - 0.85).abs() / 0.25;
            (0.45 + 0.55 * smooth, -0.72 * (1.0 - smooth * 0.55), 0.55 + 0.42 * edge_peak.clamp(0.0, 1.0), 0.68 + 0.32 * smooth)
        } else {
            (1.0, 0.0, 0.5, 1.0)
        };

        // Optional recessed shadow-reveal / rain-drip groove near the lower bevel.
        if spec.has_drip_groove {
            let g_center = 1.0 - bv - 0.09;
            let g_half = 0.055;
            let dv = (v - g_center) / g_half;
            if dv.abs() < 1.0 {
                let d2 = 1.0 - dv * dv;
                prof_h = (prof_h - 0.52 * d2).max(0.10);
                slope_y += dv * 0.85;
                curv = (0.5 - 0.46 * d2).clamp(0.02, 1.0);
                occ = (occ * (1.0 - 0.62 * d2)).clamp(0.28, 1.0);
            }
        }

        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            // Periodic stone/metal block vertical joint every 1/4 U (every 0.5–1.0 m).
            let jt = (u * 4.0).fract();
            let jd = jt.min(1.0 - jt);
            let mut sx = 0.0_f32;
            let mut cur_c = curv;
            let mut cur_ao = occ;
            let mut cur_h = prof_h;
            if jd < 0.018 {
                let jw = 1.0 - jd / 0.018;
                sx = if jt < 0.5 { -0.55 * jw } else { 0.55 * jw };
                cur_h = (cur_h - 0.25 * jw).max(0.05);
                cur_ao = (cur_ao * (1.0 - 0.38 * jw)).clamp(0.25, 1.0);
                cur_c = (cur_c - 0.30 * jw).clamp(0.02, 1.0);
            }
            let nx = sx;
            let ny = slope_y;
            let nz = (1.0 - (nx * nx + ny * ny).min(0.92)).sqrt();
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
            normals.push([nx * inv, ny * inv, nz * inv]);
            curvature.push(cur_c.clamp(0.0, 1.0));
            ao.push(cur_ao.clamp(0.25, 1.0));
            height_map.push(cur_h.clamp(0.0, 1.0));
        }
    }

    TrimStripMaps { width: w as u32, height: h as u32, normals, curvature, ao, height_map }
}

/// Deterministic SHA-256 fingerprint of the trim sheet catalogue for disk cache keying.
pub fn trim_sheet_catalog_hash() -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"eo-trim-sheet-4k-v1");
    h.update(TRIM_SHEET_SIZE.to_le_bytes());
    for s in &TRIM_STRIPS {
        h.update(s.name.as_bytes());
        for c in s.base_albedo {
            h.update(c.to_le_bytes());
        }
        h.update(s.roughness.to_le_bytes());
        h.update(s.metallic.to_le_bytes());
        h.update(s.bevel_frac.to_le_bytes());
        h.update([u8::from(s.has_drip_groove)]);
    }
    h.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_sheet_uv_rects_are_disjoint_and_inside_unit_square() {
        let mut prev_v1 = 0.0_f32;
        for s in &TRIM_STRIPS {
            let [u0, v0, u1, v1] = strip_uv_rect(s.strip);
            assert_eq!(u0, 0.0);
            assert_eq!(u1, 1.0);
            assert!(v0 >= prev_v1, "strip {} overlaps previous", s.name);
            assert!(v1 > v0 && v1 <= 1.0);
            prev_v1 = v1;
        }
    }

    #[test]
    fn trim_strip_bake_has_unit_normals_convex_bevels_and_dark_drip_grooves() {
        let spec = &TRIM_STRIPS[TrimStrip::LimestoneCornice as usize];
        let maps = bake_trim_strip_profile(spec, 64, 64);
        assert_eq!(maps.normals.len(), 64 * 64);
        for n in &maps.normals {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "non-unit normal len={len}");
            assert!(n[2] > 0.0, "tangent normal Z must point outward");
        }
        let max_curv = maps.curvature.iter().copied().fold(0.0_f32, f32::max);
        let min_ao = maps.ao.iter().copied().fold(1.0_f32, f32::min);
        assert!(max_curv > 0.80, "expected convex bevel curvature peak > 0.80, got {max_curv}");
        assert!(min_ao < 0.55, "expected recessed drip groove AO < 0.55, got {min_ao}");
    }
}
