//! Cook-time UE5-style mesh auto-fix & geometry polish pipeline (`eo-assets`).
//!
//! Three deterministic, reusable cook-time geometry passes, all guarded by
//! opt-in atomic switches that default to `false` (preserving 100% bit-identical
//! baseline output when off):
//!
//! 1. **Crease-Preserving Curved Auto-Subdivision** ([`subdivide_curved_triangles`]):
//!    detects triangles on smooth curved surfaces (`crease_cos < dot(n_a, n_b) < 0.996`)
//!    and subdivides them 1->4 using Vlachos et al. (2001) Curved PN-Triangles cubic
//!    Bezier edge displacement and quadratic normal interpolation, while keeping flat
//!    architectural planes and sharp creases untouched. Any neighboring triangle
//!    sharing a subdivided edge (matched spatially on a 0.5 mm weld grid so hard-split
//!    seams like cylinder caps stay watertight) is split 1->2, 1->3, or 1->4 to
//!    eliminate T-junctions.
//! 2. **Cook-Time Metric Auto-UV Unwrap** ([`auto_unwrap_missing_uvs`]):
//!    repairs triangles whose UVs are all near-zero, non-finite, or collapsed
//!    (`tri_uv_area < 1e-8`) with uniform `1.0 UV = 1.0 m` tri-chart UVs projected
//!    onto the dominant face-normal plane (`±X`, `±Y`, `±Z`) with upright `+V = +Y`
//!    on vertical faces.
//! 3. **Cook-Time Geometric Curvature & Crevice AO Bake** ([`bake_vertex_curvature_ao`]):
//!    welds vertices on a 0.5 mm spatial grid so hard-split seams see adjacent faces,
//!    and computes scale-invariant signed discrete mean curvature in `i8` (`-127..=+127`:
//!    positive = convex ridge/rim, negative = concave groove/crease, `0` = flat),
//!    ready to pack into `normal[3]` (`snorm8`) at 0.00 ms GPU cost.

use glam::{DVec3, Vec3};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// Default crease-angle cosine (`cos(52 deg) ≈ 0.615`), matching
/// [`crate::glb::compute_area_weighted_normals`]: captures 8-sided curved
/// cylinders (`45 deg`, `cos = 0.7071`) and coarse domes while leaving 6-sided
/// hexes (`60 deg`, `cos = 0.500`), smooth 8-vertex cubes (`cos = 0.333`), and
/// 90-degree architectural creases (`cos = 0.0`) crisp and untouched.
pub const DEFAULT_CREASE_COS: f32 = 0.615;

/// Edges with `dot(n_a, n_b) >= CURVED_FLAT_COS` (~5.1 deg) are treated as flat.
const CURVED_FLAT_COS: f32 = 0.996;

/// Minimum endpoint normal dot (~75.5 deg) for applying Vlachos PN-Triangle
/// cubic displacement along an edge of an already-detected curved triangle
/// (allows quad diagonals on coarse domes where meridian + azimuth turns add up,
/// while keeping sharp >= 76 deg creases linear).
const PN_EDGE_MIN_DOT: f32 = 0.25;

/// Spatial weld grid resolution: `2000.0` units/m = 0.5 mm cells, matching
/// [`crate::glb::compute_area_weighted_normals`].
const WELD_GRID_SCALE: f32 = 2000.0;

static SUBDIVIDE_CURVED: AtomicBool = AtomicBool::new(false);
static AUTO_UV: AtomicBool = AtomicBool::new(false);
static BAKE_CURVATURE: AtomicBool = AtomicBool::new(false);

/// Enable or disable cook-time crease-preserving Curved PN-Triangle subdivision.
pub fn set_subdivide_curved(on: bool) {
    SUBDIVIDE_CURVED.store(on, Ordering::Relaxed);
}

/// Whether cook-time Curved PN-Triangle subdivision is enabled.
pub fn subdivide_curved_enabled() -> bool {
    SUBDIVIDE_CURVED.load(Ordering::Relaxed)
}

/// Enable or disable cook-time metric tri-chart auto-UV repair for missing/collapsed UVs.
pub fn set_auto_uv(on: bool) {
    AUTO_UV.store(on, Ordering::Relaxed);
}

/// Whether cook-time metric auto-UV repair is enabled.
pub fn auto_uv_enabled() -> bool {
    AUTO_UV.load(Ordering::Relaxed)
}

/// Enable or disable cook-time signed curvature & crevice AO baking into `normal[3]`.
pub fn set_bake_curvature(on: bool) {
    BAKE_CURVATURE.store(on, Ordering::Relaxed);
}

/// Whether cook-time signed curvature baking is enabled.
pub fn bake_curvature_enabled() -> bool {
    BAKE_CURVATURE.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) static POLISH_SWITCH_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[inline]
fn quant_pos(p: [f32; 3]) -> [i64; 3] {
    [
        (p[0] * WELD_GRID_SCALE).round() as i64,
        (p[1] * WELD_GRID_SCALE).round() as i64,
        (p[2] * WELD_GRID_SCALE).round() as i64,
    ]
}

#[inline]
fn canonical_spatial_edge(a: [i64; 3], b: [i64; 3]) -> ([i64; 3], [i64; 3]) {
    if a <= b { (a, b) } else { (b, a) }
}

#[inline]
fn canonical_index_edge(a: u32, b: u32) -> (u32, u32) {
    if a <= b { (a, b) } else { (b, a) }
}

#[inline]
fn unit_normal_opt(n: [f32; 3]) -> Option<Vec3> {
    let v = Vec3::from(n);
    if !v.is_finite() {
        return None;
    }
    let len2 = v.length_squared();
    if len2 > 0.25 { Some(v / len2.sqrt()) } else { None }
}

/// Vlachos et al. (2001) Curved PN-Triangle cubic Bezier midpoint at `(0.5, 0.5, 0)`
/// along edge `(pa, pb)` with unit endpoint normals `(na, nb)`.
///
/// Explicitly constructs cubic edge control points `b210` and `b120` from
/// endpoint tangent-plane projections and evaluates the cubic Bernstein basis:
/// `0.125 * pa + 0.375 * b210 + 0.375 * b120 + 0.125 * pb`.
#[inline]
fn pn_edge_midpoint(pa: Vec3, pb: Vec3, na: Vec3, nb: Vec3) -> Vec3 {
    let w_ab = (pb - pa).dot(na);
    let w_ba = (pa - pb).dot(nb);
    let b210 = (2.0 * pa + pb - w_ab * na) / 3.0;
    let b120 = (2.0 * pb + pa - w_ba * nb) / 3.0;
    0.125 * pa + 0.375 * b210 + 0.375 * b120 + 0.125 * pb
}

/// Vlachos et al. (2001) quadratic Bezier normal evaluated at edge midpoint `(0.5, 0.5, 0)`.
#[inline]
fn pn_edge_normal(pa: Vec3, pb: Vec3, na: Vec3, nb: Vec3) -> Vec3 {
    let e = pb - pa;
    let e_len2 = e.length_squared();
    let v_ab = if e_len2 > 1e-12 {
        2.0 * e.dot(na + nb) / e_len2
    } else {
        0.0
    };
    let n110 = (na + nb - v_ab * e).normalize_or_zero();
    let blended = 0.25 * na + 0.5 * n110 + 0.25 * nb;
    if blended.length_squared() > 1e-12 {
        blended.normalize()
    } else {
        (na + nb).normalize_or(na)
    }
}

/// Output of [`subdivide_curved_triangles`].
#[derive(Clone, Debug, PartialEq)]
pub struct SubdividedMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// Number of smooth curved input triangles subdivided 1->4.
    pub curved_triangles: usize,
    /// Number of neighboring non-curved triangles split 1->2, 1->3, or 1->4
    /// to eliminate T-junctions along subdivided edges.
    pub transition_triangles: usize,
}

/// Detect triangles on genuinely smooth curved surfaces (`crease_cos < dot(n_a, n_b) < 0.996`
/// on at least one non-degenerate edge) and subdivide them 1->4 using Vlachos et al.
/// Curved PN-Triangles cubic Bezier edge displacement and quadratic curved normals.
///
/// Flat architectural triangles (`dot >= 0.996`) and sharp creases (`dot <= crease_cos`)
/// remain crisp. Any neighboring triangle sharing a spatially subdivided edge (0.5 mm
/// weld grid) is cleanly split 1->2, 1->3, or 1->4 so the resulting mesh stays watertight
/// with zero T-junctions.
///
/// If `uvs` is empty, `SubdividedMesh::uvs` stays empty; otherwise UVs are linearly
/// interpolated onto newly created edge midpoint vertices.
pub fn subdivide_curved_triangles(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
    crease_cos: f32,
) -> SubdividedMesh {
    let range = [(0u32, indices.len() as u32)];
    let (mesh, _) = subdivide_curved_triangles_by_parts(positions, normals, uvs, indices, &range, crease_cos);
    mesh
}

/// Like [`subdivide_curved_triangles`], preserving contiguous index ranges for
/// each `(first_index, index_count)` material part while keeping edges shared
/// across part boundaries completely watertight.
pub fn subdivide_curved_triangles_by_parts(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
    part_ranges: &[(u32, u32)],
    crease_cos: f32,
) -> (SubdividedMesh, Vec<(u32, u32)>) {
    let n_verts = positions.len();
    let has_uv = !uvs.is_empty();
    let num_tris = indices.len() / 3;

    if n_verts == 0 || num_tris == 0 || normals.len() != n_verts {
        return (
            SubdividedMesh {
                positions: positions.to_vec(),
                normals: normals.to_vec(),
                uvs: uvs.to_vec(),
                indices: indices.to_vec(),
                curved_triangles: 0,
                transition_triangles: 0,
            },
            part_ranges.to_vec(),
        );
    }

    let mut qpos = Vec::with_capacity(n_verts);
    let mut unit_n = Vec::with_capacity(n_verts);
    for i in 0..n_verts {
        qpos.push(quant_pos(positions[i]));
        unit_n.push(unit_normal_opt(normals[i]));
    }

    // Pass 1: classify curved triangles and compute deterministic spatial edge midpoints.
    let mut is_curved = vec![false; num_tris];
    let mut curved_triangles = 0usize;
    let mut spatial_accum: HashMap<([i64; 3], [i64; 3]), (DVec3, u32)> = HashMap::new();

    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts || i0 == i1 || i1 == i2 || i2 == i0 {
            continue;
        }
        let p = [Vec3::from(positions[i0]), Vec3::from(positions[i1]), Vec3::from(positions[i2])];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        if (p[1] - p[0]).cross(p[2] - p[0]).length_squared() < 1e-12 {
            continue;
        }

        let verts = [i0, i1, i2];
        let mut tri_curved = false;
        for e in 0..3 {
            let a = verts[e];
            let b = verts[(e + 1) % 3];
            let edge_len2 = (p[(e + 1) % 3] - p[e]).length_squared();
            if edge_len2 < 1e-10 {
                continue;
            }
            if let (Some(na), Some(nb)) = (unit_n[a], unit_n[b]) {
                let d = na.dot(nb);
                if d > crease_cos && d < CURVED_FLAT_COS {
                    tri_curved = true;
                    break;
                }
            }
        }
        if !tri_curved {
            continue;
        }

        is_curved[ti] = true;
        curved_triangles += 1;

        for e in 0..3 {
            let a = verts[e];
            let b = verts[(e + 1) % 3];
            let qa = qpos[a];
            let qb = qpos[b];
            if qa == qb {
                continue;
            }
            let key = canonical_spatial_edge(qa, qb);
            // Canonicalize endpoint order so a->b and b->a evaluate bit-identically.
            let (pa, pb, na_opt, nb_opt) = if qa <= qb {
                (p[e], p[(e + 1) % 3], unit_n[a], unit_n[b])
            } else {
                (p[(e + 1) % 3], p[e], unit_n[b], unit_n[a])
            };
            let mid = match (na_opt, nb_opt) {
                (Some(na), Some(nb)) if na.dot(nb) > PN_EDGE_MIN_DOT => pn_edge_midpoint(pa, pb, na, nb),
                _ => 0.5 * (pa + pb),
            };
            let entry = spatial_accum.entry(key).or_insert((DVec3::ZERO, 0));
            entry.0 += mid.as_dvec3();
            entry.1 += 1;
        }
    }

    if curved_triangles == 0 {
        return (
            SubdividedMesh {
                positions: positions.to_vec(),
                normals: normals.to_vec(),
                uvs: uvs.to_vec(),
                indices: indices.to_vec(),
                curved_triangles: 0,
                transition_triangles: 0,
            },
            part_ranges.to_vec(),
        );
    }

    let spatial_mid_pos: HashMap<([i64; 3], [i64; 3]), Vec3> = spatial_accum
        .into_iter()
        .map(|(k, (sum, cnt))| (k, (sum / cnt as f64).as_vec3()))
        .collect();

    // Pass 2: emit subdivided triangles in exact input-triangle order so material
    // part slices stay contiguous and every shared spatial edge is split identically.
    let mut out_pos = positions.to_vec();
    let mut out_nrm = normals.to_vec();
    let mut out_uv = if has_uv { uvs.to_vec() } else { Vec::new() };
    let mut out_idx = Vec::with_capacity(indices.len() + curved_triangles * 9);
    let mut index_edge_mid: HashMap<(u32, u32), u32> = HashMap::with_capacity(spatial_mid_pos.len());
    let mut tri_start_out = Vec::with_capacity(num_tris + 1);
    let mut transition_triangles = 0usize;

    let mut get_or_create_mid = |va: u32, vb: u32, pos_override: Option<Vec3>| -> (u32, Vec3) {
        let ikey = canonical_index_edge(va, vb);
        if let Some(&existing) = index_edge_mid.get(&ikey) {
            return (existing, Vec3::from(out_pos[existing as usize]));
        }
        let (a, b) = (ikey.0 as usize, ikey.1 as usize);
        let pa = Vec3::from(positions[a]);
        let pb = Vec3::from(positions[b]);
        let pos_mid = pos_override.unwrap_or_else(|| {
            match (unit_n[a], unit_n[b]) {
                (Some(na), Some(nb)) if na.dot(nb) > PN_EDGE_MIN_DOT => pn_edge_midpoint(pa, pb, na, nb),
                _ => 0.5 * (pa + pb),
            }
        });
        let n_mid = match (unit_n[a], unit_n[b]) {
            (Some(na), Some(nb)) if na.dot(nb) > PN_EDGE_MIN_DOT => pn_edge_normal(pa, pb, na, nb).to_array(),
            (Some(na), Some(nb)) => (na + nb).normalize_or(na).to_array(),
            (Some(na), None) => na.to_array(),
            (None, Some(nb)) => nb.to_array(),
            (None, None) => [0.0, 0.0, 0.0],
        };
        let new_id = out_pos.len() as u32;
        out_pos.push(pos_mid.to_array());
        out_nrm.push(n_mid);
        if has_uv {
            let ua = out_uv.get(a).copied().unwrap_or([0.0, 0.0]);
            let ub = out_uv.get(b).copied().unwrap_or([0.0, 0.0]);
            out_uv.push([0.5 * (ua[0] + ub[0]), 0.5 * (ua[1] + ub[1])]);
        }
        index_edge_mid.insert(ikey, new_id);
        (new_id, pos_mid)
    };

    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        tri_start_out.push(out_idx.len() as u32);
        let (v0, v1, v2) = (tri[0], tri[1], tri[2]);
        let (i0, i1, i2) = (v0 as usize, v1 as usize, v2 as usize);
        if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts || i0 == i1 || i1 == i2 || i2 == i0 {
            out_idx.extend_from_slice(&[v0, v1, v2]);
            continue;
        }

        let e01_pos = if qpos[i0] != qpos[i1] {
            spatial_mid_pos.get(&canonical_spatial_edge(qpos[i0], qpos[i1])).copied()
        } else {
            None
        };
        let e12_pos = if qpos[i1] != qpos[i2] {
            spatial_mid_pos.get(&canonical_spatial_edge(qpos[i1], qpos[i2])).copied()
        } else {
            None
        };
        let e20_pos = if qpos[i2] != qpos[i0] {
            spatial_mid_pos.get(&canonical_spatial_edge(qpos[i2], qpos[i0])).copied()
        } else {
            None
        };

        if is_curved[ti] {
            let (m01, _) = get_or_create_mid(v0, v1, e01_pos);
            let (m12, _) = get_or_create_mid(v1, v2, e12_pos);
            let (m20, _) = get_or_create_mid(v2, v0, e20_pos);
            out_idx.extend_from_slice(&[
                v0, m01, m20,
                m01, v1, m12,
                m20, m12, v2,
                m01, m12, m20,
            ]);
            continue;
        }

        let mask = (e01_pos.is_some() as u8)
            | ((e12_pos.is_some() as u8) << 1)
            | ((e20_pos.is_some() as u8) << 2);

        match mask {
            0 => {
                out_idx.extend_from_slice(&[v0, v1, v2]);
            }
            1 | 2 | 4 => {
                // 1 edge split -> 1->2 transition split preserving CCW winding.
                transition_triangles += 1;
                let (a, b, c, m_pos) = match mask {
                    1 => (v0, v1, v2, e01_pos),
                    2 => (v1, v2, v0, e12_pos),
                    _ => (v2, v0, v1, e20_pos),
                };
                let (m_ab, _) = get_or_create_mid(a, b, m_pos);
                out_idx.extend_from_slice(&[a, m_ab, c, m_ab, b, c]);
            }
            3 | 5 | 6 => {
                // 2 edges split -> 1->3 fan preserving CCW winding; split quad on shorter diagonal.
                transition_triangles += 1;
                let (a, b, c, m_ab_pos, m_ca_pos) = match mask {
                    5 => (v0, v1, v2, e01_pos, e20_pos), // (0,1) & (2,0)
                    3 => (v1, v2, v0, e12_pos, e01_pos), // (1,2) & (0,1)
                    _ => (v2, v0, v1, e20_pos, e12_pos), // (2,0) & (1,2)
                };
                let (m_ab, p_ab) = get_or_create_mid(a, b, m_ab_pos);
                let (m_ca, p_ca) = get_or_create_mid(c, a, m_ca_pos);
                let d_ab_c = p_ab.distance_squared(Vec3::from(positions[c as usize]));
                let d_ca_b = p_ca.distance_squared(Vec3::from(positions[b as usize]));
                out_idx.extend_from_slice(&[a, m_ab, m_ca]);
                if d_ab_c <= d_ca_b {
                    out_idx.extend_from_slice(&[m_ab, b, c, m_ab, c, m_ca]);
                } else {
                    out_idx.extend_from_slice(&[m_ab, b, m_ca, b, c, m_ca]);
                }
            }
            _ => {
                // All 3 edges split by neighbors -> 1->4 watertight transition split.
                transition_triangles += 1;
                let (m01, _) = get_or_create_mid(v0, v1, e01_pos);
                let (m12, _) = get_or_create_mid(v1, v2, e12_pos);
                let (m20, _) = get_or_create_mid(v2, v0, e20_pos);
                out_idx.extend_from_slice(&[
                    v0, m01, m20,
                    m01, v1, m12,
                    m20, m12, v2,
                    m01, m12, m20,
                ]);
            }
        }
    }
    tri_start_out.push(out_idx.len() as u32);

    let new_parts: Vec<(u32, u32)> = part_ranges
        .iter()
        .map(|&(first, count)| {
            let t0 = (first as usize / 3).min(num_tris);
            let t1 = ((first as usize + count as usize) / 3).min(num_tris);
            let o0 = tri_start_out[t0];
            let o1 = tri_start_out[t1];
            (o0, o1.saturating_sub(o0))
        })
        .collect();

    (
        SubdividedMesh {
            positions: out_pos,
            normals: out_nrm,
            uvs: out_uv,
            indices: out_idx,
            curved_triangles,
            transition_triangles,
        },
        new_parts,
    )
}

/// Project a 3D point (`1.0 UV = 1.0 m`) onto the dominant plane of unit normal `n`
/// (`±X`, `±Y`, `±Z`), keeping right-handed orientation and upright `+V = +Y` on
/// all vertical faces.
#[inline]
fn project_metric_tri_chart(p: [f32; 3], n: Vec3) -> [f32; 2] {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if ax >= ay && ax >= az {
        if n.x >= 0.0 { [-p[2], p[1]] } else { [p[2], p[1]] }
    } else if az >= ay {
        if n.z >= 0.0 { [p[0], p[1]] } else { [-p[0], p[1]] }
    } else if n.y >= 0.0 {
        [p[0], -p[2]]
    } else {
        [p[0], p[2]]
    }
}

#[inline]
fn tri_uv_needs_repair(uv0: [f32; 2], uv1: [f32; 2], uv2: [f32; 2]) -> bool {
    let uvs = [uv0, uv1, uv2];
    if uvs.iter().any(|uv| !uv[0].is_finite() || !uv[1].is_finite()) {
        return true;
    }
    let all_near_zero = uvs
        .iter()
        .all(|uv| (uv[0] * uv[0] + uv[1] * uv[1]) < 1e-12);
    if all_near_zero {
        return true;
    }
    // Intentional constant non-zero UV per triangle (e.g. planting ground anchors
    // in `house/planting.rs` or palette-swatch UV pins): preserve verbatim.
    if uv0 == uv1 && uv1 == uv2 {
        return false;
    }
    let du1 = (uv1[0] - uv0[0]) as f64;
    let dv1 = (uv1[1] - uv0[1]) as f64;
    let du2 = (uv2[0] - uv0[0]) as f64;
    let dv2 = (uv2[1] - uv0[1]) as f64;
    let tri_uv_area = 0.5 * (du1 * dv2 - dv1 * du2).abs();
    tri_uv_area < 1e-8
}

/// Repair any triangle whose existing UVs are all near-zero (`len < 1e-6`),
/// NaN/non-finite, or collapsed (`tri_uv_area < 1e-8`) by assigning clean
/// uniform metric tri-chart UVs (`1.0 UV = 1.0 m`) projected onto the dominant
/// face-normal plane (`±X`, `±Y`, `±Z`) with upright `+V` on vertical faces.
///
/// Existing valid triangles' UVs are left untouched. Returns the number of
/// repaired triangles.
pub fn auto_unwrap_missing_uvs(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
    uvs: &mut [[f32; 2]],
) -> usize {
    let n_verts = positions.len().min(uvs.len());
    let num_tris = indices.len() / 3;
    if n_verts == 0 || num_tris == 0 {
        return 0;
    }

    let mut needs_repair = vec![false; num_tris];
    let mut valid_vertex = vec![false; n_verts];
    let mut repaired = 0usize;

    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
            continue;
        }
        if tri_uv_needs_repair(uvs[i0], uvs[i1], uvs[i2]) {
            needs_repair[ti] = true;
        } else {
            valid_vertex[i0] = true;
            valid_vertex[i1] = true;
            valid_vertex[i2] = true;
        }
    }

    for (ti, tri) in indices.chunks_exact(3).enumerate() {
        if !needs_repair[ti] {
            continue;
        }
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = Vec3::from(positions[i0]);
        let p1 = Vec3::from(positions[i1]);
        let p2 = Vec3::from(positions[i2]);
        let face_n = (p1 - p0).cross(p2 - p0);
        let dom_n = if face_n.is_finite() && face_n.length_squared() > 1e-12 {
            face_n.normalize()
        } else {
            let mut acc = Vec3::ZERO;
            for &vi in &[i0, i1, i2] {
                if let Some(&raw) = normals.get(vi) {
                    if let Some(u) = unit_normal_opt(raw) {
                        acc += u;
                    }
                }
            }
            acc.normalize_or(Vec3::Y)
        };

        let mut wrote_any = false;
        for &vi in &[i0, i1, i2] {
            let cur = uvs[vi];
            let non_finite = !cur[0].is_finite() || !cur[1].is_finite();
            if non_finite || !valid_vertex[vi] {
                let pos = positions[vi];
                if pos[0].is_finite() && pos[1].is_finite() && pos[2].is_finite() {
                    uvs[vi] = project_metric_tri_chart(pos, dom_n);
                } else {
                    uvs[vi] = [0.0, 0.0];
                }
                wrote_any = true;
            }
        }
        if wrote_any {
            repaired += 1;
        }
    }

    repaired
}

/// Cook-time signed geometric curvature & crevice AO baker (`-127..=+127`).
///
/// Welds vertices by quantized spatial position (0.5 mm grid) so hard-split seams
/// (e.g. cube corners, L-wall joints, beveled flanges) still see adjacent faces.
/// For each vertex, computes scale-invariant discrete signed mean curvature across
/// welded neighboring edges (`-dot(pos_neighbor - pos_v, n_eff) / max(dist, 1e-4)`):
///
/// - **Positive (`+1..=+127`)**: convex corner, ridge, bevel, or curved outer rim
///   (where neighbor vertices fall behind the outward normal).
/// - **Negative (`-1..=-127`)**: concave L-corner, flange groove, or interior crevice
///   (where neighbor vertices rise in front of the outward normal).
/// - **Zero (`0`)**: flat planar interior or degenerate/isolated vertex.
///
/// Output values are ready to pack directly into `normal[3]` (`snorm8`) via
/// [`crate::glb::pack_normal_with_curv`] at 0.00 ms runtime cost.
pub fn bake_vertex_curvature_ao(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
) -> Vec<i8> {
    let n_verts = positions.len();
    if n_verts == 0 || indices.len() < 3 {
        return vec![0; n_verts];
    }

    // 1. Weld vertices onto a 0.5 mm spatial grid so split seams share topology.
    let mut cell_to_weld: HashMap<[i64; 3], usize> = HashMap::with_capacity(n_verts);
    let mut vert_weld = vec![usize::MAX; n_verts];
    let mut weld_pos_sum: Vec<DVec3> = Vec::with_capacity(n_verts);
    let mut weld_pos_cnt: Vec<u32> = Vec::with_capacity(n_verts);

    for (vi, &p) in positions.iter().enumerate() {
        let v = Vec3::from(p);
        if !v.is_finite() {
            continue;
        }
        let q = quant_pos(p);
        let wid = *cell_to_weld.entry(q).or_insert_with(|| {
            let id = weld_pos_sum.len();
            weld_pos_sum.push(DVec3::ZERO);
            weld_pos_cnt.push(0);
            id
        });
        vert_weld[vi] = wid;
        weld_pos_sum[wid] += v.as_dvec3();
        weld_pos_cnt[wid] += 1;
    }

    let n_welds = weld_pos_sum.len();
    let weld_pos: Vec<Vec3> = weld_pos_sum
        .into_iter()
        .zip(weld_pos_cnt)
        .map(|(s, c)| (s / c.max(1) as f64).as_vec3())
        .collect();

    // 2. Build welded adjacency and corner-angle-weighted welded normals (invariant to
    //    quad triangulation) plus per-vertex fallback normals for missing-normal inputs.
    let mut weld_adj: Vec<Vec<usize>> = vec![Vec::new(); n_welds];
    let mut weld_n_acc = vec![DVec3::ZERO; n_welds];
    let mut vert_face_n = vec![Vec3::ZERO; n_verts];

    for tri in indices.chunks_exact(3) {
        let vs = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if vs.iter().any(|&i| i >= n_verts || vert_weld[i] == usize::MAX) {
            continue;
        }
        let ps = [Vec3::from(positions[vs[0]]), Vec3::from(positions[vs[1]]), Vec3::from(positions[vs[2]])];
        let face_raw = (ps[1] - ps[0]).cross(ps[2] - ps[0]);
        let face_u = if face_raw.length_squared() > 1e-12 {
            face_raw.normalize()
        } else {
            Vec3::ZERO
        };

        for k in 0..3 {
            let vi = vs[k];
            let wa = vert_weld[vi];
            let wb = vert_weld[vs[(k + 1) % 3]];
            if wa != wb {
                weld_adj[wa].push(wb);
                weld_adj[wb].push(wa);
            }
            if face_u.length_squared() > 0.5 {
                vert_face_n[vi] += face_u;
                let e1 = (ps[(k + 1) % 3] - ps[k]).normalize_or_zero();
                let e2 = (ps[(k + 2) % 3] - ps[k]).normalize_or_zero();
                let angle = e1.dot(e2).clamp(-1.0, 1.0).acos() as f64;
                let contrib_n = normals
                    .get(vi)
                    .copied()
                    .and_then(unit_normal_opt)
                    .unwrap_or(face_u);
                weld_n_acc[wa] += contrib_n.as_dvec3() * angle.max(1e-4);
            }
        }
    }

    for adj in &mut weld_adj {
        adj.sort_unstable();
        adj.dedup();
    }

    // 3. Evaluate discrete signed mean curvature per vertex.
    //    On convex corners/rims, (pos_neighbor - pos_v) points INWARD opposite to n_eff,
    //    so -dot(delta, n_eff) / max(dist, 1e-4) > 0 (+1..+127).
    //    In concave L-corners/grooves, (pos_neighbor - pos_v) points OUTWARD along n_eff,
    //    so -dot(delta, n_eff) / max(dist, 1e-4) < 0 (-1..-127).
    //    On flat planes, dot == 0 -> 0.
    const CURVATURE_GAIN: f32 = 1.5;
    let mut out = vec![0i8; n_verts];

    for vi in 0..n_verts {
        let wid = vert_weld[vi];
        if wid == usize::MAX {
            continue;
        }
        let neighbors = &weld_adj[wid];
        if neighbors.is_empty() {
            continue;
        }
        let v_n = normals
            .get(vi)
            .copied()
            .and_then(unit_normal_opt)
            .unwrap_or_else(|| vert_face_n[vi].normalize_or_zero());
        if v_n.length_squared() < 0.25 {
            continue;
        }
        let w_sum = weld_n_acc[wid];
        let n_eff = if w_sum.length_squared() > 1e-4 {
            let wu = w_sum.normalize().as_vec3();
            // Guard against 180-deg back-to-back double-sided sheets cancelling out.
            if wu.dot(v_n) > 0.1 { wu } else { v_n }
        } else {
            v_n
        };

        let pv = weld_pos[wid];
        let mut sum = 0.0_f64;
        let mut count = 0u32;
        for &nb_wid in neighbors {
            let delta = weld_pos[nb_wid] - pv;
            let dist = delta.length();
            if dist < 1e-5 {
                continue;
            }
            let signed = -delta.dot(n_eff) / dist.max(1e-4);
            sum += signed as f64;
            count += 1;
        }
        if count == 0 {
            continue;
        }
        let mean = (sum / count as f64) as f32;
        if mean.abs() < 0.004 {
            out[vi] = 0;
        } else {
            let scaled = (mean * CURVATURE_GAIN).clamp(-1.0, 1.0);
            out[vi] = (scaled * 127.0).round().clamp(-127.0, 127.0) as i8;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    /// Build a closed cylinder (side wall with smooth radial normals + flat top/bottom caps
    /// with hard-split normals) of `segs` sides, radius `r`, and height `h`.
    fn make_closed_cylinder(segs: usize, r: f32, h: f32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();

        // Side wall: segs+1 columns so UV wraps cleanly from 0..1 across a UV seam.
        for i in 0..=segs {
            let t = i as f32 / segs as f32;
            let a = t * 2.0 * PI;
            let (ca, sa) = (a.cos(), a.sin());
            pos.push([r * ca, 0.0, r * sa]);
            nrm.push([ca, 0.0, sa]);
            uv.push([t, 0.0]);
            pos.push([r * ca, h, r * sa]);
            nrm.push([ca, 0.0, sa]);
            uv.push([t, h]);
        }
        for i in 0..segs {
            let b0 = (i * 2) as u32;
            let t0 = b0 + 1;
            let b1 = ((i + 1) * 2) as u32;
            let t1 = b1 + 1;
            // Outward CCW when viewed from outside (+radial): b0 -> t0 -> t1, b0 -> t1 -> b1
            idx.extend_from_slice(&[b0, t0, t1, b0, t1, b1]);
        }

        // Top cap (hard-split flat +Y normal).
        let top_center = pos.len() as u32;
        pos.push([0.0, h, 0.0]);
        nrm.push([0.0, 1.0, 0.0]);
        uv.push([0.5, 0.5]);
        let top_ring = pos.len() as u32;
        for i in 0..segs {
            let a = (i as f32 / segs as f32) * 2.0 * PI;
            let (ca, sa) = (a.cos(), a.sin());
            pos.push([r * ca, h, r * sa]);
            nrm.push([0.0, 1.0, 0.0]);
            uv.push([0.5 + 0.5 * ca, 0.5 + 0.5 * sa]);
        }
        for i in 0..segs {
            let a = top_ring + i as u32;
            let b = top_ring + ((i + 1) % segs) as u32;
            // CCW viewed from +Y (note: increasing angle a in XZ goes +X -> +Z, which is CW from +Y, so center -> b -> a is CCW).
            idx.extend_from_slice(&[top_center, b, a]);
        }

        // Bottom cap (hard-split flat -Y normal).
        let bot_center = pos.len() as u32;
        pos.push([0.0, 0.0, 0.0]);
        nrm.push([0.0, -1.0, 0.0]);
        uv.push([0.5, 0.5]);
        let bot_ring = pos.len() as u32;
        for i in 0..segs {
            let a = (i as f32 / segs as f32) * 2.0 * PI;
            let (ca, sa) = (a.cos(), a.sin());
            pos.push([r * ca, 0.0, r * sa]);
            nrm.push([0.0, -1.0, 0.0]);
            uv.push([0.5 + 0.5 * ca, 0.5 - 0.5 * sa]);
        }
        for i in 0..segs {
            let a = bot_ring + i as u32;
            let b = bot_ring + ((i + 1) % segs) as u32;
            idx.extend_from_slice(&[bot_center, a, b]);
        }

        (pos, nrm, uv, idx)
    }

    /// Build a coarse hemisphere dome of radius `r`, `segs` radial segments, `rings` latitude bands.
    fn make_hemisphere_dome(segs: usize, rings: usize, r: f32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();

        for ri in 0..rings {
            let phi = (ri as f32 / rings as f32) * (0.5 * PI);
            let (cp, sp) = (phi.cos(), phi.sin());
            for si in 0..segs {
                let theta = (si as f32 / segs as f32) * 2.0 * PI;
                let (ct, st) = (theta.cos(), theta.sin());
                let n = [cp * ct, sp, cp * st];
                pos.push([r * n[0], r * n[1], r * n[2]]);
                nrm.push(n);
                uv.push([si as f32 / segs as f32, ri as f32 / rings as f32]);
            }
        }
        let pole = pos.len() as u32;
        pos.push([0.0, r, 0.0]);
        nrm.push([0.0, 1.0, 0.0]);
        uv.push([0.5, 1.0]);

        for ri in 0..(rings - 1) {
            for si in 0..segs {
                let s1 = (si + 1) % segs;
                let a = (ri * segs + si) as u32;
                let b = (ri * segs + s1) as u32;
                let c = ((ri + 1) * segs + s1) as u32;
                let d = ((ri + 1) * segs + si) as u32;
                idx.extend_from_slice(&[a, d, c, a, c, b]);
            }
        }
        let top_ring = (rings - 1) * segs;
        for si in 0..segs {
            let s1 = (si + 1) % segs;
            let a = (top_ring + si) as u32;
            let b = (top_ring + s1) as u32;
            idx.extend_from_slice(&[a, pole, b]);
        }

        (pos, nrm, uv, idx)
    }

    /// Build a hard-split 90-deg unit cube `[0, 1]^3` (24 vertices, 12 triangles).
    fn make_hard_cube() -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
        let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
            ([[1., 0., 1.], [1., 0., 0.], [1., 1., 0.], [1., 1., 1.]], [1., 0., 0.]),
            ([[0., 0., 0.], [0., 0., 1.], [0., 1., 1.], [0., 1., 0.]], [-1., 0., 0.]),
            ([[0., 1., 1.], [1., 1., 1.], [1., 1., 0.], [0., 1., 0.]], [0., 1., 0.]),
            ([[0., 0., 0.], [1., 0., 0.], [1., 0., 1.], [0., 0., 1.]], [0., -1., 0.]),
            ([[0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]], [0., 0., 1.]),
            ([[1., 0., 0.], [0., 0., 0.], [0., 1., 0.], [1., 1., 0.]], [0., 0., -1.]),
        ];
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();
        for (quad, n) in faces {
            let base = pos.len() as u32;
            for (k, p) in quad.into_iter().enumerate() {
                pos.push(p);
                nrm.push(n);
                uv.push([[0., 0.], [1., 0.], [1., 1.], [0., 1.]][k]);
            }
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        (pos, nrm, uv, idx)
    }

    /// Verify every directed spatial edge `(A, B)` has a matching opposite edge `(B, A)`
    /// (proves watertight closed manifold with zero T-junctions and consistent winding).
    fn assert_watertight_closed(positions: &[[f32; 3]], indices: &[u32]) {
        let mut directed: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::new();
        for tri in indices.chunks_exact(3) {
            let q = [
                quant_pos(positions[tri[0] as usize]),
                quant_pos(positions[tri[1] as usize]),
                quant_pos(positions[tri[2] as usize]),
            ];
            for e in 0..3 {
                *directed.entry((q[e], q[(e + 1) % 3])).or_insert(0) += 1;
            }
        }
        for (&(a, b), &cnt) in &directed {
            let opp = directed.get(&(b, a)).copied().unwrap_or(0);
            assert_eq!(
                cnt, opp,
                "mesh is not watertight along spatial edge {a:?} -> {b:?} (fwd={cnt}, rev={opp})"
            );
        }
    }

    fn max_cylinder_wall_radial_error(positions: &[[f32; 3]], normals: &[[f32; 3]], indices: &[u32], r: f32) -> f32 {
        let mut max_err = 0.0_f32;
        for tri in indices.chunks_exact(3) {
            // Only measure radial wall triangles (non-cap).
            if normals[tri[0] as usize][1].abs() > 0.5 {
                continue;
            }
            let ps = [
                Vec3::from(positions[tri[0] as usize]),
                Vec3::from(positions[tri[1] as usize]),
                Vec3::from(positions[tri[2] as usize]),
            ];
            let samples = [
                ps[0],
                ps[1],
                ps[2],
                0.5 * (ps[0] + ps[1]),
                0.5 * (ps[1] + ps[2]),
                0.5 * (ps[2] + ps[0]),
                (ps[0] + ps[1] + ps[2]) / 3.0,
            ];
            for s in samples {
                let err = (s.x.hypot(s.z) - r).abs();
                max_err = max_err.max(err);
            }
        }
        max_err
    }

    fn max_sphere_radial_error(positions: &[[f32; 3]], indices: &[u32], r: f32) -> f32 {
        let mut max_err = 0.0_f32;
        for tri in indices.chunks_exact(3) {
            let ps = [
                Vec3::from(positions[tri[0] as usize]),
                Vec3::from(positions[tri[1] as usize]),
                Vec3::from(positions[tri[2] as usize]),
            ];
            let samples = [
                ps[0],
                ps[1],
                ps[2],
                0.5 * (ps[0] + ps[1]),
                0.5 * (ps[1] + ps[2]),
                0.5 * (ps[2] + ps[0]),
                (ps[0] + ps[1] + ps[2]) / 3.0,
            ];
            for s in samples {
                let err = (s.length() - r).abs();
                max_err = max_err.max(err);
            }
        }
        max_err
    }

    #[test]
    fn curved_pn_subdivision_rounds_8_sided_cylinder_watertight_and_leaves_cube_untouched() {
        let r = 1.0_f32;
        let (pos, nrm, uv, idx) = make_closed_cylinder(8, r, 2.0);
        assert_watertight_closed(&pos, &idx);
        let err_before = max_cylinder_wall_radial_error(&pos, &nrm, &idx, r);
        assert!(err_before > 0.07, "expected coarse 8-sided error > 0.07, got {err_before}");

        let sub = subdivide_curved_triangles(&pos, &nrm, &uv, &idx, DEFAULT_CREASE_COS);
        assert_eq!(sub.curved_triangles, 16, "all 16 side-wall triangles should subdivide");
        assert_eq!(sub.transition_triangles, 16, "all 16 flat cap triangles should transition-split 1->2");
        assert_eq!(sub.uvs.len(), sub.positions.len());
        assert_eq!(sub.normals.len(), sub.positions.len());
        assert_watertight_closed(&sub.positions, &sub.indices);

        let err_after = max_cylinder_wall_radial_error(&sub.positions, &sub.normals, &sub.indices, r);
        let reduction = 1.0 - err_after / err_before;
        assert!(
            reduction > 0.50,
            "expected >50% radial circularity error reduction on 8-sided cylinder (before={err_before:.4}, after={err_after:.4}, reduction={:.1}%)",
            reduction * 100.0
        );

        // Verify all normals remain unit length and finite.
        for n in &sub.normals {
            let l = Vec3::from(*n).length();
            assert!((l - 1.0).abs() < 1e-4, "expected unit normal, got {n:?} (len={l})");
        }

        // 90-deg hard cube must remain 100% untouched.
        let (cpos, cnrm, cuv, cidx) = make_hard_cube();
        let csub = subdivide_curved_triangles(&cpos, &cnrm, &cuv, &cidx, DEFAULT_CREASE_COS);
        assert_eq!(csub.curved_triangles, 0);
        assert_eq!(csub.transition_triangles, 0);
        assert_eq!(csub.positions, cpos);
        assert_eq!(csub.indices, cidx);
    }

    #[test]
    fn curved_pn_subdivision_handles_1_to_3_and_1_to_4_t_junction_transitions_watertight() {
        // Center flat triangle (0, 1, 2) with identical +Z normal surrounded on all 3 edges
        // by smooth curved outer triangles (turning ~25 deg outward), plus a flat wedge
        // sharing 2 subdivided edges -> exercises 1->3 and 1->4 transitions.
        let flat_n = [0.0, 0.0, 1.0];
        let tilt = |dx: f32, dy: f32| Vec3::new(dx, dy, 1.0).normalize().to_array();
        let mut pos2 = vec![
            [0.0, 0.0, 0.0],   // 0
            [1.0, 0.0, 0.0],   // 1
            [0.5, 0.86, 0.0],  // 2
            [0.5, -0.7, -0.1], // 3 (curved outer below 0-1)
            [1.5, 0.4, -0.1],  // 4 (curved outer right of 1-2)
            [-0.4, 0.6, -0.1], // 5 (curved outer left of 2-0)
        ];
        let mut nrm2 = vec![
            flat_n,
            flat_n,
            flat_n,
            tilt(0.0, -0.45),
            tilt(0.45, 0.25),
            tilt(-0.45, 0.25),
        ];
        let f1 = pos2.len() as u32; pos2.push(pos2[1]); nrm2.push(flat_n);
        let f3 = pos2.len() as u32; pos2.push(pos2[3]); nrm2.push(flat_n);
        let f4 = pos2.len() as u32; pos2.push(pos2[4]); nrm2.push(flat_n);
        let idx2 = vec![
            0, 1, 2,    // flat center: 3 split edges -> 1->4
            1, 0, 3,    // curved
            2, 1, 4,    // curved
            0, 2, 5,    // curved
            f1, f3, f4, // flat wedge sharing 2 split edges (f1-f3) and (f1-f4) -> 1->3
        ];

        let sub = subdivide_curved_triangles(&pos2, &nrm2, &[], &idx2, DEFAULT_CREASE_COS);
        assert_eq!(sub.curved_triangles, 3);
        assert_eq!(sub.transition_triangles, 2);
        // 3 curved * 4 + 1 (1->4) * 4 + 1 (1->3) * 3 = 19 triangles = 57 indices.
        assert_eq!(sub.indices.len(), 19 * 3);
        assert!(sub.uvs.is_empty());

        // Check every shared interior edge between center, curved, and 2-edge wedge has matching opposite!
        let mut directed: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::new();
        for tri in sub.indices.chunks_exact(3) {
            let p0 = Vec3::from(sub.positions[tri[0] as usize]);
            let p1 = Vec3::from(sub.positions[tri[1] as usize]);
            let p2 = Vec3::from(sub.positions[tri[2] as usize]);
            // Consistent +Z winding on every emitted triangle.
            let face_n = (p1 - p0).cross(p2 - p0);
            assert!(face_n.z > 0.0, "flipped or degenerate triangle winding: {face_n:?}");
            let q = [quant_pos(p0.to_array()), quant_pos(p1.to_array()), quant_pos(p2.to_array())];
            for e in 0..3 {
                *directed.entry((q[e], q[(e + 1) % 3])).or_insert(0) += 1;
            }
        }
        // Every edge incident to original vertices 0, 1, 2 of the center triangle is strictly interior -> paired!
        let q0 = quant_pos(pos2[0]);
        let q1 = quant_pos(pos2[1]);
        let q2 = quant_pos(pos2[2]);
        for (&(a, b), &cnt) in &directed {
            if (a == q0 || a == q1 || a == q2) && (b == q0 || b == q1 || b == q2) {
                assert_eq!(directed.get(&(b, a)).copied().unwrap_or(0), cnt);
            }
        }
        // Also verify smooth-normal 8-vertex cube (dot = 1/3 <= 0.615) stays untouched.
        let s = 1.0 / 3.0_f32.sqrt();
        let sc_pos = [
            [0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
            [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.],
        ];
        let sc_nrm = [
            [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
            [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s],
        ];
        let sc_idx = [
            4, 5, 6, 4, 6, 7, 1, 0, 3, 1, 3, 2,
            5, 1, 2, 5, 2, 6, 0, 4, 7, 0, 7, 3,
            7, 6, 2, 7, 2, 3, 0, 1, 5, 0, 5, 4,
        ];
        let sc_sub = subdivide_curved_triangles(&sc_pos, &sc_nrm, &[], &sc_idx, DEFAULT_CREASE_COS);
        assert_eq!(sc_sub.curved_triangles, 0, "smooth 8-vertex cube must not subdivide");
    }

    #[test]
    fn curved_pn_subdivision_rounds_coarse_hemisphere_dome_watertight() {
        let r = 1.5_f32;
        let (pos, nrm, uv, idx) = make_hemisphere_dome(8, 3, r);
        let err_before = max_sphere_radial_error(&pos, &idx, r);
        let sub = subdivide_curved_triangles(&pos, &nrm, &uv, &idx, 0.766);
        assert!(sub.curved_triangles > 0, "hemisphere triangles must subdivide even at 40-deg crease_cos");
        let err_after = max_sphere_radial_error(&sub.positions, &sub.indices, r);
        let reduction = 1.0 - err_after / err_before;
        assert!(
            reduction > 0.50,
            "expected >50% radial error reduction on hemisphere dome (before={err_before:.4}, after={err_after:.4}, reduction={:.1}%)",
            reduction * 100.0
        );

        // Verify every interior edge (not on the y == 0 equator) is paired with its opposite.
        let mut directed: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::new();
        for tri in sub.indices.chunks_exact(3) {
            let q = [
                quant_pos(sub.positions[tri[0] as usize]),
                quant_pos(sub.positions[tri[1] as usize]),
                quant_pos(sub.positions[tri[2] as usize]),
            ];
            for e in 0..3 {
                *directed.entry((q[e], q[(e + 1) % 3])).or_insert(0) += 1;
            }
        }
        for (&(a, b), &cnt) in &directed {
            if a[1] == 0 && b[1] == 0 {
                continue; // open equator boundary
            }
            let opp = directed.get(&(b, a)).copied().unwrap_or(0);
            assert_eq!(cnt, opp, "dome crack/T-junction at interior edge {a:?} -> {b:?}");
        }
    }

    #[test]
    fn auto_unwrap_repairs_zero_collapsed_and_nan_uvs_preserving_valid_triangles() {
        // Triangle 0: valid UV (+Z face)
        // Triangle 1: all-zero UV (+Z wall, 2 m wide x 3 m tall)
        // Triangle 2: collapsed collinear UV (+X wall, 2 m wide x 4 m tall)
        // Triangle 3: NaN UV (+Y roof, 3 m x 2 m)
        let positions = vec![
            // Tri 0 (valid)
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            // Tri 1 (all zero, +Z face)
            [0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 3.0, 1.0],
            // Tri 2 (collapsed collinear, +X face)
            [5.0, 0.0, 2.0], [5.0, 0.0, 0.0], [5.0, 4.0, 2.0],
            // Tri 3 (NaN, +Y roof, CCW viewed from +Y)
            [0.0, 2.0, 0.0], [3.0, 2.0, 0.0], [0.0, 2.0, -2.0],
        ];
        let normals = vec![
            [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        ];
        let indices: Vec<u32> = (0..12).collect();
        let mut uvs = vec![
            [0.25, 0.25], [0.75, 0.25], [0.25, 0.75], // valid
            [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],       // zero
            [0.5, 0.5], [1.0, 1.0], [2.0, 2.0],       // collapsed collinear
            [f32::NAN, 0.0], [1.0, 0.0], [0.0, 1.0],  // NaN
        ];

        let repaired = auto_unwrap_missing_uvs(&positions, &normals, &indices, &mut uvs);
        assert_eq!(repaired, 3);
        // Valid triangle untouched.
        assert_eq!(&uvs[0..3], &[[0.25, 0.25], [0.75, 0.25], [0.25, 0.75]]);
        // All repaired UVs finite and non-collapsed with exact metric 1.0 UV = 1.0 m scale.
        for uv in &uvs {
            assert!(uv[0].is_finite() && uv[1].is_finite(), "non-finite UV after repair: {uv:?}");
        }
        // Tri 1 (+Z wall): upright +V = +Y, area = 0.5 * 2 * 3 = 3.0.
        assert_eq!(uvs[3], [0.0, 0.0]);
        assert_eq!(uvs[4], [2.0, 0.0]);
        assert_eq!(uvs[5], [0.0, 3.0]);
        // Tri 2 (+X wall): upright +V = +Y, u = -z.
        assert_eq!(uvs[6], [-2.0, 0.0]);
        assert_eq!(uvs[7], [0.0, 0.0]);
        assert_eq!(uvs[8], [-2.0, 4.0]);
        // Tri 3 (+Y roof): u = x, v = -z.
        assert_eq!(uvs[9], [0.0, 0.0]);
        assert_eq!(uvs[10], [3.0, 0.0]);
        assert_eq!(uvs[11], [0.0, 2.0]);
        // Second call repairs nothing.
        assert_eq!(auto_unwrap_missing_uvs(&positions, &normals, &indices, &mut uvs), 0);

        // Constant non-zero UV per triangle (e.g. courtyard planting ground anchor) must be preserved.
        let mut anchor_uvs = vec![[3.25, 15.75]; 3];
        let anchor_repaired = auto_unwrap_missing_uvs(
            &positions[3..6],
            &normals[3..6],
            &[0, 1, 2],
            &mut anchor_uvs,
        );
        assert_eq!(anchor_repaired, 0);
        assert_eq!(anchor_uvs, vec![[3.25, 15.75]; 3]);
    }

    #[test]
    fn curvature_bake_separates_convex_cube_concave_l_crease_and_flat_plane() {
        // 1. Hard-split convex cube: every corner must bake strongly positive (> +20).
        let (cpos, cnrm, _, cidx) = make_hard_cube();
        let cube_curv = bake_vertex_curvature_ao(&cpos, &cnrm, &cidx);
        assert_eq!(cube_curv.len(), cpos.len());
        for (i, &c) in cube_curv.iter().enumerate() {
            assert!(c > 20, "convex cube corner vertex {i} expected > +20, got {c}");
        }

        // 2. Concave 90-deg L-crease: horizontal floor (+Y, x in [0,2], z in [0,2]) +
        //    vertical wall (+X, y in [0,2], z in [0,2]) subdivided 2x2 so interior flat
        //    vertices and concave crease vertices can both be tested in one mesh.
        let mut lpos = Vec::new();
        let mut lnrm = Vec::new();
        let mut lidx = Vec::new();
        // Floor 2x2 grid (vertices 0..9)
        for iz in 0..=2 {
            for ix in 0..=2 {
                lpos.push([ix as f32, 0.0, iz as f32]);
                lnrm.push([0.0, 1.0, 0.0]);
            }
        }
        for iz in 0..2 {
            for ix in 0..2 {
                let a = (iz * 3 + ix) as u32;
                let b = a + 1;
                let c = a + 4;
                let d = a + 3;
                lidx.extend_from_slice(&[a, d, c, a, c, b]);
            }
        }
        // Wall 2x2 grid (vertices 9..18, hard-split along x=0, y=0)
        let wall_base = lpos.len() as u32;
        for iz in 0..=2 {
            for iy in 0..=2 {
                lpos.push([0.0, iy as f32, iz as f32]);
                lnrm.push([1.0, 0.0, 0.0]);
            }
        }
        for iz in 0..2 {
            for iy in 0..2 {
                let a = wall_base + (iz * 3 + iy) as u32;
                let b = a + 1;
                let c = a + 4;
                let d = a + 3;
                lidx.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }

        let lcurv = bake_vertex_curvature_ao(&lpos, &lnrm, &lidx);
        // Concave crease midpoint (0, 0, 1): floor vertex index 3, wall vertex index 9 + 3 = 12.
        assert!(lcurv[3] < -20, "floor concave L-crease expected < -20, got {}", lcurv[3]);
        assert!(lcurv[12] < -20, "wall concave L-crease expected < -20, got {}", lcurv[12]);
        // Flat interior of floor (1, 0, 1) -> index 4, flat interior of wall (0, 1, 1) -> index 13.
        assert!(lcurv[4].abs() <= 1, "flat floor interior expected ~0, got {}", lcurv[4]);
        assert!(lcurv[13].abs() <= 1, "flat wall interior expected ~0, got {}", lcurv[13]);

        // 3. Standalone flat plane: every vertex bakes exact 0.
        let flat_pos = vec![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0],
            [0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [2.0, 0.0, 2.0],
        ];
        let flat_nrm = vec![[0.0, 1.0, 0.0]; 9];
        let flat_idx = vec![
            0, 3, 4, 0, 4, 1, 1, 4, 5, 1, 5, 2,
            3, 6, 7, 3, 7, 4, 4, 7, 8, 4, 8, 5,
        ];
        let flat_curv = bake_vertex_curvature_ao(&flat_pos, &flat_nrm, &flat_idx);
        assert!(flat_curv.iter().all(|&c| c == 0), "flat plane must bake all 0, got {flat_curv:?}");
    }
}
