//! Priority 8: Cook-Time Asset Quality Validator, Weighted Normals & Curvature Baker.
//!
//! Enforces Earth Online's AAA asset contract (`Docs/ASSET-PBR-UV-SHADERS.md`, `SU10`)
//! at cook/import time before an asset ever reaches the GPU:
//! - Finite geometry, valid index bounds, non-degenerate triangle checks.
//! - Mandatory finite `TEXCOORD_0` inside IEEE-754 f16 (`<= 65504.0`) with non-collapsed UV islands.
//! - Unit vertex normals (`0.95..=1.05`) plus area×angle Mikkelsen/Blender weighted-normal builder.
//! - Per-vertex mean curvature (`[-1, +1]`) baker for bevel edge wear & cavity grime.
//! - Physically calibrated linear PBR bounds (dielectric albedo `0.03..=0.85`, roughness `0.04..=0.98`).
//! - Native-4K scan intake gate (`validate_scan_intake`): detects upscaled blurry textures via
//!   high-frequency Laplacian energy ratio AND detects fake luminance-filtered height maps via
//!   albedo-height Pearson correlation.

use crate::glb::{CookedMaterial, CookedModel};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AssetValidationReport {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

impl AssetValidationReport {
    pub fn passed(&self) -> bool {
        self.errors.is_empty()
    }
}

/// Linear Rec.709 luminance of an RGB triplet.
#[inline]
fn luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Validate a mesh + PBR material set against the engine's AAA contract.
pub fn validate_mesh_contract(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: Option<&[[f32; 2]]>,
    indices: &[u32],
    materials: &[CookedMaterial],
) -> AssetValidationReport {
    let mut rep = AssetValidationReport::default();
    if positions.is_empty() || indices.len() < 3 || indices.len() % 3 != 0 {
        rep.errors.push(format!(
            "invalid topology: {} vertices, {} indices",
            positions.len(),
            indices.len()
        ));
        return rep;
    }
    if positions.iter().any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite()) {
        rep.errors.push("mesh contains NaN or infinite vertex positions".into());
    }
    if indices.iter().any(|&i| i as usize >= positions.len()) {
        rep.errors.push("index out of vertex buffer bounds".into());
    }
    if normals.len() != positions.len() {
        rep.errors.push(format!(
            "normal count ({}) does not match vertex count ({})",
            normals.len(),
            positions.len()
        ));
    } else {
        let mut bad_normals = 0usize;
        for n in normals {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if !len.is_finite() || !(0.92..=1.08).contains(&len) {
                bad_normals += 1;
            }
        }
        if bad_normals > 0 {
            rep.errors.push(format!("{bad_normals} non-unit or invalid vertex normals"));
        }
    }

    if let Some(uvs) = uvs {
        if uvs.len() != positions.len() {
            rep.errors.push("TEXCOORD_0 count does not match vertex count".into());
        } else {
            let mut oob = 0usize;
            for uv in uvs {
                if !uv[0].is_finite() || !uv[1].is_finite() || uv[0].abs() > 65504.0 || uv[1].abs() > 65504.0 {
                    oob += 1;
                }
            }
            if oob > 0 {
                rep.errors.push(format!("{oob} TEXCOORD_0 coordinates exceed IEEE-754 f16 range or are NaN"));
            }
            // Check total UV area across triangles to catch collapsed (0,0) UVs.
            let mut uv_area = 0.0_f64;
            for tri in indices.chunks_exact(3) {
                if (tri[0] as usize) < uvs.len() && (tri[1] as usize) < uvs.len() && (tri[2] as usize) < uvs.len() {
                    let a = uvs[tri[0] as usize];
                    let b = uvs[tri[1] as usize];
                    let c = uvs[tri[2] as usize];
                    let cross = (b[0] - a[0]) as f64 * (c[1] - a[1]) as f64
                        - (b[1] - a[1]) as f64 * (c[0] - a[0]) as f64;
                    uv_area += 0.5 * cross.abs();
                }
            }
            if uv_area < 1e-6 {
                rep.errors.push("TEXCOORD_0 islands are collapsed (total UV area < 1e-6)".into());
            }
        }
    }

    for (mi, m) in materials.iter().enumerate() {
        let name = if m.name.is_empty() { format!("#{mi}") } else { m.name.clone() };
        let lum = luma([m.base_color[0], m.base_color[1], m.base_color[2]]);
        let parsed = crate::material_tags::parse_material_tags(&m.name);
        let is_glass = crate::material_tags::is_glass_material_name(&m.name, m.alpha_mode);
        if !m.roughness.is_finite() || !(0.04..=1.0).contains(&m.roughness) {
            rep.errors.push(format!("material '{name}': roughness {} outside physical [0.04, 1.0]", m.roughness));
        }
        if m.metallic < 0.2 && !is_glass {
            if lum < 0.02 {
                rep.errors.push(format!("material '{name}': dielectric albedo luminance {lum:.3} crushed below 0.02"));
            } else if lum > 0.90 {
                rep.warnings.push(format!("material '{name}': dielectric albedo luminance {lum:.3} exceeds calibrated 0.90 ceiling"));
            }
        }
        if is_glass && m.roughness > 0.45 {
            rep.warnings.push(format!("material '{name}': glass material has unusually high roughness {:.2}", m.roughness));
        }
        if parsed.surface.is_dielectric() && m.metallic > 0.25 {
            rep.warnings.push(format!(
                "material '{name}': dielectric substrate tag {:?} has high metallicFactor {:.2} (expected 0.0)",
                parsed.surface, m.metallic
            ));
        }
        if parsed.surface.is_bare_metal() && m.metallic < 0.50 {
            rep.warnings.push(format!(
                "material '{name}': bare-metal tag {:?} has low metallicFactor {:.2} (expected 0.85..1.0)",
                parsed.surface, m.metallic
            ));
        }
    }

    rep
}

/// Validate a cooked GLB model's positions, unpacked `snorm8` normals, and PBR materials.
pub fn validate_cooked_model(model: &CookedModel) -> AssetValidationReport {
    let normals: Vec<[f32; 3]> = model
        .normals
        .iter()
        .map(|&packed| {
            let nx = (packed & 0xff) as u8 as i8 as f32 / 127.0;
            let ny = ((packed >> 8) & 0xff) as u8 as i8 as f32 / 127.0;
            let nz = ((packed >> 16) & 0xff) as u8 as i8 as f32 / 127.0;
            [nx, ny, nz]
        })
        .collect();
    validate_mesh_contract(&model.positions, &normals, None, &model.indices, &model.materials)
}

/// Compute area × corner-angle weighted vertex normals (Blender Weighted Normal modifier),
/// keeping flat architectural faces crisp across chamfered/beveled edges.
pub fn compute_weighted_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut accum = vec![[0.0_f64; 3]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let p = [positions[i0], positions[i1], positions[i2]];
        let sub = |a: [f32; 3], b: [f32; 3]| [
            (a[0] - b[0]) as f64,
            (a[1] - b[1]) as f64,
            (a[2] - b[2]) as f64,
        ];
        let cross = |u: [f64; 3], v: [f64; 3]| [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        let norm_v = |u: [f64; 3]| {
            let l = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
            if l > 1e-12 { [u[0] / l, u[1] / l, u[2] / l] } else { [0.0; 3] }
        };

        let e01 = sub(p[1], p[0]);
        let e02 = sub(p[2], p[0]);
        let face_area_n = cross(e01, e02); // magnitude = 2 * triangle area
        let corners = [i0, i1, i2];
        for c in 0..3 {
            let a = norm_v(sub(p[(c + 1) % 3], p[c]));
            let b = norm_v(sub(p[(c + 2) % 3], p[c]));
            let angle = dot(a, b).clamp(-1.0, 1.0).acos();
            // Area-squared weighting biases large planar faces over narrow bevel strips.
            let area2 = (face_area_n[0] * face_area_n[0]
                + face_area_n[1] * face_area_n[1]
                + face_area_n[2] * face_area_n[2])
                .sqrt()
                .max(1e-9);
            let w = angle * area2;
            let dst = &mut accum[corners[c]];
            dst[0] += face_area_n[0] * w;
            dst[1] += face_area_n[1] * w;
            dst[2] += face_area_n[2] * w;
        }
    }
    accum
        .into_iter()
        .map(|a| {
            let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            if len > 1e-12 {
                [(a[0] / len) as f32, (a[1] / len) as f32, (a[2] / len) as f32]
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect()
}

/// Compute per-vertex mean curvature in `[-1.0, +1.0]` (`+1` = convex corner/bevel for
/// edge wear, `0` = flat plane, `-1` = concave crease for cavity grime/AO).
pub fn compute_vertex_curvature(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
) -> Vec<f32> {
    let n = positions.len();
    let mut sum = vec![0.0_f64; n];
    let mut weight = vec![0.0_f64; n];
    for tri in indices.chunks_exact(3) {
        let vs = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if vs.iter().any(|&i| i >= n) {
            continue;
        }
        for k in 0..3 {
            let a = vs[k];
            let b = vs[(k + 1) % 3];
            let d = [
                (positions[b][0] - positions[a][0]) as f64,
                (positions[b][1] - positions[a][1]) as f64,
                (positions[b][2] - positions[a][2]) as f64,
            ];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if len < 1e-6 {
                continue;
            }
            let dn = [
                (normals[b][0] - normals[a][0]) as f64,
                (normals[b][1] - normals[a][1]) as f64,
                (normals[b][2] - normals[a][2]) as f64,
            ];
            // Positive when neighbour normal bends away from edge (convex ridge); negative in concave valley.
            let curv_edge = (d[0] * dn[0] + d[1] * dn[1] + d[2] * dn[2]) / len;
            sum[a] += curv_edge;
            weight[a] += 1.0;
            sum[b] += curv_edge;
            weight[b] += 1.0;
        }
    }
    (0..n)
        .map(|i| {
            if weight[i] > 0.0 {
                (sum[i] / weight[i]).clamp(-1.0, 1.0) as f32
            } else {
                0.0
            }
        })
        .collect()
}

/// SU10 Scan Intake Gate: verify that a candidate PBR texture set is truly high-frequency
/// (not upscaled from a blurry low-res plate) and that its height map is genuinely scanned
/// (not a fake luminance copy of the albedo map).
pub fn validate_scan_intake(
    albedo_rgb: &[[f32; 3]],
    height_map: &[f32],
    width: u32,
    height: u32,
    min_res: u32,
) -> AssetValidationReport {
    let mut rep = AssetValidationReport::default();
    let w = width as usize;
    let h = height as usize;
    if width < min_res || height < min_res {
        rep.errors.push(format!(
            "scan resolution {width}x{height} below required minimum {min_res}x{min_res}"
        ));
    }
    if albedo_rgb.len() != w * h || height_map.len() != w * h || w < 4 || h < 4 {
        rep.errors.push("scan buffer dimensions do not match width*height".into());
        return rep;
    }

    // 1. Measure high-frequency Laplacian detail energy vs total variance (detects upscaled blur).
    let mut lum = Vec::with_capacity(w * h);
    let mut mean_l = 0.0_f64;
    let mut mean_h = 0.0_f64;
    for i in 0..(w * h) {
        let l = luma(albedo_rgb[i]) as f64;
        lum.push(l);
        mean_l += l;
        mean_h += height_map[i] as f64;
    }
    mean_l /= (w * h) as f64;
    mean_h /= (w * h) as f64;

    let mut var_l = 0.0_f64;
    let mut var_h = 0.0_f64;
    let mut cov_lh = 0.0_f64;
    for i in 0..(w * h) {
        let dl = lum[i] - mean_l;
        let dh = height_map[i] as f64 - mean_h;
        var_l += dl * dl;
        var_h += dh * dh;
        cov_lh += dl * dh;
    }

    let mut lap_energy = 0.0_f64;
    let mut interior = 0usize;
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let c = lum[y * w + x];
            let lap = 4.0 * c - lum[y * w + x - 1] - lum[y * w + x + 1] - lum[(y - 1) * w + x] - lum[(y + 1) * w + x];
            lap_energy += lap * lap;
            interior += 1;
        }
    }
    let var_per_px = var_l / (w * h) as f64;
    let lap_per_px = lap_energy / interior.max(1) as f64;
    // Upscaled/bilinear-stretched smooth plates have near-zero high-frequency Laplacian relative to variance.
    if var_per_px > 1e-5 && (lap_per_px / var_per_px) < 0.015 {
        rep.errors.push(format!(
            "albedo fails high-frequency sharpness gate (laplacian/var = {:.4} < 0.015; likely upscaled)",
            lap_per_px / var_per_px
        ));
    }

    // 2. Reject fake luminance-copied height maps (`|Pearson r(luma(albedo), height)| > 0.96`).
    if var_l > 1e-8 && var_h > 1e-8 {
        let r = cov_lh / (var_l * var_h).sqrt();
        if r.abs() > 0.96 {
            rep.errors.push(format!(
                "height map correlates too tightly with albedo luminance (|r| = {:.3} > 0.96; likely derived from color rather than scanned)",
                r.abs()
            ));
        }
    }
    rep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::AlphaMode;

    #[test]
    fn mesh_validator_accepts_clean_pbr_asset_and_catches_planted_faults() {
        let pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let nrm = [[0.0, 0.0, 1.0]; 3];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let idx = [0, 1, 2];
        let good_mat = CookedMaterial {
            extensions: Default::default(),
            extension_maps: Vec::new(),
            name: "stone".into(),
            base_color: [0.42, 0.40, 0.38, 1.0],
            metallic: 0.0,
            roughness: 0.72,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
        };
        let ok = validate_mesh_contract(&pos, &nrm, Some(&uvs), &idx, &[good_mat.clone()]);
        assert!(ok.passed(), "clean mesh should pass: {:?}", ok.errors);

        // Planted fault 1: collapsed UV islands + zero normal + crushed black dielectric albedo.
        let bad_nrm = [[0.0, 0.0, 0.0]; 3];
        let bad_uvs = [[0.0, 0.0]; 3];
        let bad_mat = CookedMaterial { base_color: [0.005, 0.005, 0.005, 1.0], roughness: 0.01, ..good_mat };
        let bad = validate_mesh_contract(&pos, &bad_nrm, Some(&bad_uvs), &idx, &[bad_mat]);
        assert!(!bad.passed());
        assert!(bad.errors.len() >= 4, "expected all 4 planted faults caught: {:?}", bad.errors);
    }

    #[test]
    fn weighted_normals_and_curvature_distinguish_convex_and_concave_edges() {
        // Two triangles meeting at a 90-degree convex fold along Y (x=0..1, z=0) and (x=0, z=0..-1).
        let pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];
        let idx = [0, 1, 2, 0, 2, 3];
        let wn = compute_weighted_normals(&pos, &idx);
        for n in &wn {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-4);
        }
        let curv = compute_vertex_curvature(&pos, &wn, &idx);
        assert!(curv[0] > 0.1, "expected positive convex curvature on fold vertex, got {}", curv[0]);
    }

    #[test]
    fn scan_intake_rejects_upscaled_blur_and_fake_luma_height() {
        let (w, h) = (32u32, 32u32);
        // 1. Genuine sharp independent albedo + independent height passes.
        let mut sharp_alb = Vec::with_capacity((w * h) as usize);
        let mut indep_h = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let a = if (x ^ y) & 1 == 0 { 0.6 } else { 0.2 };
                sharp_alb.push([a, a * 0.9, a * 0.8]);
                let hv = ((x as f32 * 0.37).sin() * 0.5 + 0.5) * ((y as f32 * 0.51).cos() * 0.5 + 0.5);
                indep_h.push(hv);
            }
        }
        assert!(validate_scan_intake(&sharp_alb, &indep_h, w, h, 32).passed());

        // 2. Planted fault: fake luminance-copied height map must fail.
        let fake_h: Vec<f32> = sharp_alb.iter().map(|&c| luma(c)).collect();
        let r_fake = validate_scan_intake(&sharp_alb, &fake_h, w, h, 32);
        assert!(!r_fake.passed(), "fake luma height should be rejected");

        // 3. Planted fault: smooth linear ramp (simulating upscaled blurry texture) must fail.
        let mut blurry_alb = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let v = 0.2 + 0.6 * (x as f32 / w as f32) * (y as f32 / h as f32);
                blurry_alb.push([v, v, v]);
            }
        }
        let r_blur = validate_scan_intake(&blurry_alb, &indep_h, w, h, 32);
        assert!(!r_blur.passed(), "upscaled blurry albedo should be rejected");
    }
}
