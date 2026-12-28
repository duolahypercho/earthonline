//! Surface encoding shared by imported character meshes and the renderer.

use glam::Vec3;

/// Standard atlas size and mip count through the last 4×4 block.
pub const ATLAS_RES: u32 = 1024;
/// Mip levels kept (1024 .. 4 px: the BC blocks stop there).
pub const ATLAS_LEVELS: u32 = 9;

/// Reference roughness values for the material bands in the people shader.
pub const ROUGH_HEAD: f32 = 0.5;
pub const ROUGH_SKIN: f32 = 0.55;
pub const ROUGH_HAIR: f32 = 0.45;
pub const ROUGH_CLOTH: f32 = 0.85;
pub const ROUGH_GEAR: f32 = 0.6;
pub const ROUGH_GLASS: f32 = 0.15;

/// Smooth area-weighted MikkTSpace-style vertex tangents packed as snorm8 `[tx, ty, tz, sign]`.
pub(crate) fn compute_mikkt_tangents(
    positions: &[Vec3],
    normals: &[Vec3],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[i8; 4]> {
    let nv = positions.len();
    let mut tan_acc = vec![Vec3::ZERO; nv];
    let mut bit_acc = vec![Vec3::ZERO; nv];
    for t in indices.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if a >= nv || b >= nv || c >= nv {
            continue;
        }
        let e1 = positions[b] - positions[a];
        let e2 = positions[c] - positions[a];
        let du1 = uvs[b][0] - uvs[a][0];
        let dv1 = uvs[b][1] - uvs[a][1];
        let du2 = uvs[c][0] - uvs[a][0];
        let dv2 = uvs[c][1] - uvs[a][1];
        let det = du1 * dv2 - du2 * dv1;
        if det.abs() < 1e-10 {
            continue;
        }
        let area = e1.cross(e2).length().max(1e-8);
        let r = 1.0 / det;
        let tv = ((e1 * dv2 - e2 * dv1) * r).normalize_or_zero() * area;
        let bv = ((e2 * du1 - e1 * du2) * r).normalize_or_zero() * area;
        tan_acc[a] += tv;
        tan_acc[b] += tv;
        tan_acc[c] += tv;
        bit_acc[a] += bv;
        bit_acc[b] += bv;
        bit_acc[c] += bv;
    }
    (0..nv)
        .map(|i| {
            let n = normals[i].normalize_or(Vec3::Z);
            let t0 = tan_acc[i];
            let mut t = (t0 - n * n.dot(t0)).normalize_or_zero();
            if t.length_squared() < 0.5 {
                let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                t = ref_v.cross(n).normalize_or(Vec3::X);
            }
            let sign = if n.cross(t).dot(bit_acc[i]) < 0.0 {
                -127i8
            } else {
                127i8
            };
            [
                (t.x * 127.0).round().clamp(-127.0, 127.0) as i8,
                (t.y * 127.0).round().clamp(-127.0, 127.0) as i8,
                (t.z * 127.0).round().clamp(-127.0, 127.0) as i8,
                sign,
            ]
        })
        .collect()
}

/// The block format of atlas map `k` (0 basecolor + cutout, 1 normal xy, 2 ORM).
pub fn bc_format(k: usize) -> texpresso::Format {
    [
        texpresso::Format::Bc3,
        texpresso::Format::Bc5,
        texpresso::Format::Bc1,
    ][k.min(2)]
}

/// Bytes of one level of map `k` at `res` px.
pub fn bc_level_bytes(k: usize, res: u32) -> usize {
    bc_format(k).compressed_size(res as usize, res as usize)
}

/// One level of map `k` decoded to RGBA8 (for a device without BC textures).
pub fn bc_level_rgba(k: usize, data: &[u8], res: u32) -> Vec<u8> {
    let mut out = vec![0u8; (res * res * 4) as usize];
    bc_format(k).decompress(data, res as usize, res as usize, &mut out);
    if k == 1 {
        // BC5 leaves blue and alpha unset: rebuild z for the RGBA8 normal map.
        for px in out.chunks_exact_mut(4) {
            let (x, y) = (px[0] as f32 / 127.5 - 1.0, px[1] as f32 / 127.5 - 1.0);
            px[2] = (((1.0 - x * x - y * y).max(0.0).sqrt() * 0.5 + 0.5) * 255.0 + 0.5) as u8;
            px[3] = 255;
        }
    }
    out
}

fn to_srgb8(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let s = if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

/// Compress a linear RGBA float buffer into a BC3 (sRGB or linear) or BC5 mip chain
/// from `res` down to 4 px (concatenated).
pub(crate) fn compress_hd_chain(
    mut pixels: Vec<[f32; 4]>,
    res: u32,
    fmt: texpresso::Format,
    srgb: bool,
    preserve_alpha_coverage: bool,
    renormalize_xyz: bool,
) -> Vec<u8> {
    let levels = res.trailing_zeros().saturating_sub(1).max(1);
    let mut side = res as usize;
    let target_cov = if preserve_alpha_coverage {
        let k = pixels.iter().filter(|p| p[3] >= 0.5).count();
        if k > 0 {
            k as f32 / pixels.len().max(1) as f32
        } else {
            -1.0
        }
    } else {
        -1.0
    };
    let mut out = Vec::new();
    let mut rgba8 = Vec::new();
    for level in 0..levels {
        if level > 0 {
            let n = (side / 2).max(4);
            let mut next = vec![[0f32; 4]; n * n];
            for y in 0..n {
                for x in 0..n {
                    let ids = [
                        (2 * y) * side + 2 * x,
                        (2 * y) * side + 2 * x + 1,
                        (2 * y + 1) * side + 2 * x,
                        (2 * y + 1) * side + 2 * x + 1,
                    ];
                    let d = y * n + x;
                    if preserve_alpha_coverage {
                        // Alpha-weighted RGB downsampling keeps thin silver/blonde hair strands
                        // at their true brightness across every mip level instead of darkening
                        // against transparent background pixels before alpha coverage rescaling.
                        let mut w_sum = 0.0f32;
                        let mut rgb_a = [0.0f32; 3];
                        let mut rgb_u = [0.0f32; 3];
                        let mut a_sum = 0.0f32;
                        for i in ids {
                            let a = pixels[i][3].max(0.0);
                            a_sum += a * 0.25;
                            w_sum += a;
                            for c in 0..3 {
                                rgb_a[c] += pixels[i][c] * a;
                                rgb_u[c] += pixels[i][c] * 0.25;
                            }
                        }
                        if w_sum > 1e-4 {
                            next[d] = [rgb_a[0] / w_sum, rgb_a[1] / w_sum, rgb_a[2] / w_sum, a_sum];
                        } else {
                            next[d] = [rgb_u[0], rgb_u[1], rgb_u[2], a_sum];
                        }
                    } else {
                        for i in ids {
                            for c in 0..4 {
                                next[d][c] += pixels[i][c] * 0.25;
                            }
                        }
                    }
                    if renormalize_xyz {
                        let v = Vec3::new(
                            next[d][0] * 2.0 - 1.0,
                            next[d][1] * 2.0 - 1.0,
                            next[d][2] * 2.0 - 1.0,
                        )
                        .normalize_or(Vec3::Z);
                        next[d][0] = v.x * 0.5 + 0.5;
                        next[d][1] = v.y * 0.5 + 0.5;
                        next[d][2] = v.z * 0.5 + 0.5;
                    }
                }
            }
            pixels = next;
            side = n;
            if target_cov > 0.0 {
                let (mut lo, mut hi) = (0.25f32, 6.0f32);
                for _ in 0..14 {
                    let mid = 0.5 * (lo + hi);
                    let k = pixels.iter().filter(|p| p[3] * mid >= 0.5).count();
                    if (k as f32 / pixels.len().max(1) as f32) < target_cov {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let f = 0.5 * (lo + hi);
                for p in &mut pixels {
                    p[3] = (p[3] * f).min(1.0);
                }
                bleed_transparent_rgb(&mut pixels, side, 0.25, 2);
            }
        }
        let px = side * side;
        rgba8.resize(px * 4, 0);
        for i in 0..px {
            let p = pixels[i];
            if srgb {
                rgba8[i * 4] = to_srgb8(p[0]);
                rgba8[i * 4 + 1] = to_srgb8(p[1]);
                rgba8[i * 4 + 2] = to_srgb8(p[2]);
            } else {
                rgba8[i * 4] = (p[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                rgba8[i * 4 + 1] = (p[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                rgba8[i * 4 + 2] = (p[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
            rgba8[i * 4 + 3] = (p[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        let mut buf = vec![0u8; fmt.compressed_size(side, side)];
        fmt.compress(
            &rgba8,
            side,
            side,
            texpresso::Params {
                algorithm: texpresso::Algorithm::RangeFit,
                ..Default::default()
            },
            &mut buf,
        );
        out.extend_from_slice(&buf);
    }
    out
}

/// Dilate opaque local strand RGB outward into transparent pixels (`alpha < alpha_thresh`)
/// while preserving `alpha` verbatim. Eliminates dark/black background bleed across BC3 4x4
/// blocks, bilinear fringe filtering, and coarse mip levels on blonde/silver hair cards while
/// keeping eyelashes in their own UV island dark.
fn bleed_transparent_rgb(pixels: &mut [[f32; 4]], side: usize, alpha_thresh: f32, passes: usize) {
    let n = side * side;
    if n == 0 || pixels.len() != n {
        return;
    }
    let mut valid: Vec<bool> = pixels.iter().map(|p| p[3] >= alpha_thresh).collect();
    let (mut mr, mut mg, mut mb, mut mw) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (p, &v) in pixels.iter().zip(&valid) {
        if v {
            let w = p[3] as f64;
            mr += p[0] as f64 * w;
            mg += p[1] as f64 * w;
            mb += p[2] as f64 * w;
            mw += w;
        }
    }
    if mw <= 1e-6 {
        return;
    }
    let fallback = [(mr / mw) as f32, (mg / mw) as f32, (mb / mw) as f32];
    let mut next_rgb = vec![[0.0f32; 3]; n];
    let mut next_valid = valid.clone();
    for _ in 0..passes {
        let mut changed = false;
        for y in 0..side {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(side - 1);
            for x in 0..side {
                let i = y * side + x;
                if valid[i] {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(side - 1);
                let (mut sr, mut sg, mut sb, mut sw) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for ny in y0..=y1 {
                    let row = ny * side;
                    for nx in x0..=x1 {
                        let j = row + nx;
                        if valid[j] {
                            let w = pixels[j][3].max(0.25);
                            sr += pixels[j][0] * w;
                            sg += pixels[j][1] * w;
                            sb += pixels[j][2] * w;
                            sw += w;
                        }
                    }
                }
                if sw > 0.0 {
                    next_rgb[i] = [sr / sw, sg / sw, sb / sw];
                    next_valid[i] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
        for i in 0..n {
            if next_valid[i] && !valid[i] {
                pixels[i][0] = next_rgb[i][0];
                pixels[i][1] = next_rgb[i][1];
                pixels[i][2] = next_rgb[i][2];
                valid[i] = true;
            }
        }
    }
    // Fill far-away completely transparent background with the groom's opaque hair mean RGB
    // so coarse mip levels never drag black into thin strands.
    for i in 0..n {
        if !valid[i] {
            pixels[i][0] = fallback[0];
            pixels[i][1] = fallback[1];
            pixels[i][2] = fallback[2];
        }
    }
}
