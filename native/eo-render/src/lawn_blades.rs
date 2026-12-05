//! GPU-driven near-field 3D manicured lawn grass blades.
//!
//! Renders dense, short curved 3D grass blades over irrigated mown park lawns
//! within 0–44 m of the camera, fading seamlessly into the terrain's
//! multi-octave scanned grass cascade (`cc0_grass_cascade`) and `nt_turf`.
//!
//! Architecture:
//! - One-time CPU scene build (`LawnBladesData::from_scene`) dynamically
//!   detects the drawn terrain grid step (`8 m / 2 m` at 1.0x or `10 m / 2.5 m`
//!   at 1.25x ground plan scale), filters to mapped park lawn chunks via
//!   `eo_landmarks::ground_cover::installed()` when present (keeping memory
//!   under ~15 MB and startup under ~100 ms citywide), stores each chunk at
//!   exact quarter-cell resolution (`33 x 33` vertices matching both base tiles
//!   and relief patches without elevation error), and rasterizes overlapping
//!   static hardscape objects (buildings, walkways, playgrounds, courts,
//!   retaining walls, benches, draped picnic blankets) into per-chunk
//!   `256 x 256` bitmasks, and extracts curated park palm/tree trunk rings.
//! - Live street streaming sync (`apply_street_pack`): whenever an `eo-street`
//!   near pack arrives overlapping an active park lawn chunk, its raised 2 m
//!   `ground_overlay` terrain triangles lift overlapping chunk vertices to the
//!   exact drawn ground height, and its `Street` paving triangles (sidewalks,
//!   curbs, carriageways) update the chunk's `256 x 256` hardscape bitmask.
//! - Per frame: if no lawn chunk intersects `cam.xz +/- 44 m`, the pass skips
//!   both compute and draw completely (0.00 ms GPU cost on non-lawn frames).
//! - When near a lawn: a dual-ring world-snapped compute pass (`lawn_blades_cull.wgsl`)
//!   places tufts locked to world cells (zero TAA/camera swim), enforces
//!   hardscape clearance (exact terrain lawn weight + static/streamed hardscape
//!   bitmask + tree trunk exclusion + HZB occlusion past 18 m), and fills
//!   `DrawIndirectArgs` (`[60, count, 0, 0]`) capped at `MAX_VISIBLE`.
//! - The city pass draws all surviving tufts in one `draw_indirect` call via
//!   `lawn_blades_draw.wgsl` (procedural 60-vertex / 4 curved 3-segment blade
//!   vertex pulling, zero vertex buffer, lit by `look_light` with dual-lobe
//!   sunlit chlorophyll translucency & grazing satin sheen).
//!
//! Kill switch: `--no-lawn-blades` (or `--no-turf`) disables the pass cleanly
//! and restores the previous output; default `medium` tier has `NATURE_TURF == 0`
//! so it stays untouched.

#[path = "lawn_blades_sward.rs"]
pub mod sward; // (`--turf-sward`) the mown sward over the mapped lawns, and the lawn material's reuse API

use crate::camera::{Camera, frustum_planes};
use crate::look::LookGpu;
use crate::scene::{BLEND_BIT, GpuObject, LOD_LANDMARK_FAR, ObjectKind, Vertex};
use crate::{DEPTH_FORMAT, IDS_FORMAT};
use bytemuck::{Pod, Zeroable};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use wgpu::util::DeviceExt;

const CHUNK_SIDE: usize = 33; // 32 fine cells per chunk (8 coarse terrain cells)
const CHUNK_VERTS: usize = CHUNK_SIDE * CHUNK_SIDE; // 1089
const MASK_SIDE: usize = 256; // 256 x 256 bits per chunk (0.25 m at 64 m; 0.3125 m at 80 m)
const MASK_WORDS: usize = (MASK_SIDE * MASK_SIDE) / 32; // 2048

const VERTS_PER_TUFT: u32 = 60; // 4 curved 3-segment blades x 5 triangles x 3 vertices
const MAX_VISIBLE: u32 = 114_688;

// Dual-ring world-snapped candidate grids around the camera.
const RING0_PITCH_M: f32 = 0.105;
const RING0_HALF_CELLS: i32 = 176; // 352 x 352 = 123,904 candidates (covers +/- 18.48 m)
const RING0_SIDE: u32 = (RING0_HALF_CELLS * 2) as u32;

const RING1_PITCH_M: f32 = 0.26;
const RING1_HALF_CELLS: i32 = 170; // 340 x 340 = 115,600 candidates (covers +/- 44.20 m)
const RING1_SIDE: u32 = (RING1_HALF_CELLS * 2) as u32;

const TOTAL_CANDIDATES: u32 = RING0_SIDE * RING0_SIDE + RING1_SIDE * RING1_SIDE;

const R0_FADE_START_M: f32 = 14.5;
const R0_MAX_M: f32 = 18.2;
const R1_FADE_START_M: f32 = 30.0;
const R1_MAX_M: f32 = 44.0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LbVert {
    pub y: f32,
    /// bits 0..7: snorm8 nx, 8..15: unorm8 canopy_moist, 16..23: snorm8 nz, 24..31: unorm8 lawn_w
    pub packed: u32,
}
const _: () = assert!(std::mem::size_of::<LbVert>() == 8);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LbParams {
    planes: [[f32; 4]; 6],
    cam: [f32; 4],
    view_proj: [[f32; 4]; 4],
    grid_origin: [f32; 4],
    grid_dims: [u32; 4],
    ring0: [f32; 4],
    ring1: [f32; 4],
    radii: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<LbParams>() == 256);

/// Minimal `draw.wgsl` `Frame` uniform for `look_light`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LbFrame {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    ambient_sky: [f32; 4],
    probe_info: [f32; 4],
    copy_step: [f32; 4],
}

/// Whether the 3D manicured lawn blades pass is enabled for this run.
pub fn enabled() -> bool {
    if std::env::args().any(|a| a == "--no-lawn-blades" || a == "--no-turf") {
        return false;
    }
    (crate::look::shader_features().nature & crate::look::NATURE_TURF) != 0
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact CPU mirror of `landmarks_surface.wgsl::nt_turf_weight(c).x` plus
/// inland-terrain checks (`alpha == 255`, above sea level).
pub fn vertex_lawn_weight(color: u32, y: f32) -> f32 {
    let alpha = (color >> 24) & 0xff;
    if alpha < 255 || y <= eo_data::SEA_LEVEL_Y as f32 + 0.5 {
        return 0.0;
    }
    let r = ((color & 0xff) as f32 / 255.0).powf(2.2);
    let g = (((color >> 8) & 0xff) as f32 / 255.0).powf(2.2);
    let b = (((color >> 16) & 0xff) as f32 / 255.0).powf(2.2);
    let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let green = smoothstep(1.03, 1.12, g / r.max(1e-4)) * smoothstep(1.12, 1.30, g / b.max(1e-4));
    green * smoothstep(0.035, 0.06, l)
}

fn unpack_normal(packed: u32) -> Option<[f32; 3]> {
    if (packed & 0x00ff_ffff) == 0 {
        return None;
    }
    let nx = ((packed & 0xff) as i8) as f32 / 127.0;
    let ny = (((packed >> 8) & 0xff) as i8) as f32 / 127.0;
    let nz = (((packed >> 16) & 0xff) as i8) as f32 / 127.0;
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len < 1e-4 {
        return None;
    }
    Some([nx / len, ny / len, nz / len])
}

fn pack_vert(y: f32, n: [f32; 3], lawn_w: f32, moist: f32) -> LbVert {
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-5);
    let ny = n[1] / len;
    let eff_lw = if ny < 0.65 { 0.0 } else { lawn_w };
    let sn = |v: f32| -> u32 { ((v / len).clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32 };
    let mo = (moist.clamp(0.0, 1.0) * 255.0).round() as u32;
    let lw = (eff_lw.clamp(0.0, 1.0) * 255.0).round() as u32;
    LbVert { y, packed: sn(n[0]) | (mo << 8) | (sn(n[2]) << 16) | (lw << 24) }
}

#[inline]
fn stamp_vert_moist(v: &mut LbVert, moist: f32) {
    let old = (v.packed >> 8) & 0xff;
    let add = (moist.clamp(0.0, 1.0) * 255.0).round() as u32;
    if add > old {
        v.packed = (v.packed & !(0xffu32 << 8)) | (add << 8);
    }
}

/// Exact `(1, 0) - (0, 1)` cell triangle interpolation matching `scene.rs` and `terrain_detail::cell_tri`.
#[inline]
fn cell_tri(v00: f32, v10: f32, v01: f32, v11: f32, u: f32, v: f32) -> f32 {
    if u + v <= 1.0 {
        v00 + u * (v10 - v00) + v * (v01 - v00)
    } else {
        v11 + (1.0 - u) * (v01 - v11) + (1.0 - v) * (v10 - v11)
    }
}

/// CPU-extracted sparse lawn terrain chunks + static hardscape exclusion masks + park tree rings.
pub struct LawnBladesData {
    pub origin_x: f32,
    pub origin_z: f32,
    pub chunk_m: f32,
    pub step_m: f32,
    pub grid_w: u32,
    pub grid_h: u32,
    /// `grid_w * grid_h` entries: chunk index or `u32::MAX`.
    pub grid: Vec<u32>,
    /// `chunk_count * CHUNK_VERTS` packed quarter-cell terrain vertices.
    pub verts: Vec<LbVert>,
    /// `chunk_count * MASK_WORDS` bitmask (1 bit per `chunk_m / 256` cell = blocked).
    pub mask: Vec<u32>,
    /// Curated park trees/palms `[wx, wz, trunk_r, canopy_r]` for lush base/drip moisture rings.
    pub trees: Vec<[f32; 4]>,
    pub chunk_count: u32,
}

#[derive(Clone, Copy)]
struct RawVert {
    y: f32,
    n: [f32; 3],
    has_n: bool,
    lw: f32,
}

fn fill_missing_normals(raw: &mut [RawVert; CHUNK_VERTS], step_m: f32) {
    let any_missing = raw.iter().any(|v| !v.has_n);
    if !any_missing {
        return;
    }
    let ys: [f32; CHUNK_VERTS] = std::array::from_fn(|i| raw[i].y);
    for z in 0..CHUNK_SIDE {
        for x in 0..CHUNK_SIDE {
            let idx = z * CHUNK_SIDE + x;
            if raw[idx].has_n {
                continue;
            }
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(CHUNK_SIDE - 1);
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(CHUNK_SIDE - 1);
            let dx = (ys[z * CHUNK_SIDE + xp] - ys[z * CHUNK_SIDE + xm]) / (((xp - xm).max(1)) as f32 * step_m);
            let dz = (ys[zp * CHUNK_SIDE + x] - ys[zm * CHUNK_SIDE + x]) / (((zp - zm).max(1)) as f32 * step_m);
            let inv = (dx * dx + 1.0 + dz * dz).sqrt().recip();
            raw[idx].n = [-dx * inv, inv, -dz * inv];
            raw[idx].has_n = true;
        }
    }
}

#[inline]
fn dist_point_seg_sq_2d(px: f32, pz: f32, ax: f32, az: f32, bx: f32, bz: f32) -> f32 {
    let abx = bx - ax;
    let abz = bz - az;
    let len2 = abx * abx + abz * abz;
    if len2 <= 1e-10 {
        let dx = px - ax;
        let dz = pz - az;
        return dx * dx + dz * dz;
    }
    let t = (((px - ax) * abx + (pz - az) * abz) / len2).clamp(0.0, 1.0);
    let dx = px - (ax + t * abx);
    let dz = pz - (az + t * abz);
    dx * dx + dz * dz
}

/// True when `(px, pz)` lies inside the 2D XZ triangle `(a, b, c)` OR within `sqrt(margin_sq)`
/// of any of its edges (covers both flat walkways/roofs and zero-area vertical walls/curbs).
#[inline]
fn point_in_or_near_tri_2d(px: f32, pz: f32, a: [f32; 3], b: [f32; 3], c: [f32; 3], margin_sq: f32) -> bool {
    let c1 = (b[0] - a[0]) * (pz - a[2]) - (b[2] - a[2]) * (px - a[0]);
    let c2 = (c[0] - b[0]) * (pz - b[2]) - (c[2] - b[2]) * (px - b[0]);
    let c3 = (a[0] - c[0]) * (pz - c[2]) - (a[2] - c[2]) * (px - c[0]);
    let area2 = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]);
    if area2.abs() > 1e-6 {
        let has_neg = (c1 < 0.0) || (c2 < 0.0) || (c3 < 0.0);
        let has_pos = (c1 > 0.0) || (c2 > 0.0) || (c3 > 0.0);
        if !(has_neg && has_pos) {
            return true;
        }
    }
    dist_point_seg_sq_2d(px, pz, a[0], a[2], b[0], b[2]) <= margin_sq
        || dist_point_seg_sq_2d(px, pz, b[0], b[2], c[0], c[2]) <= margin_sq
        || dist_point_seg_sq_2d(px, pz, c[0], c[2], a[0], a[2]) <= margin_sq
}

#[inline]
fn tri_face_normal_up(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let mut n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    if n[1] < 0.0 {
        n = [-n[0], -n[1], -n[2]];
    }
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len > 1e-5 { [n[0] / len, n[1] / len, n[2] / len] } else { [0.0, 1.0, 0.0] }
}

/// Update `verts` heights/normals from streamed `ground_overlay` triangles and set `mask`
/// bits from streamed `Street` paving triangles. Returns `(dirty_vert_chunks, dirty_mask_chunks)`.
#[allow(clippy::too_many_arguments)]
fn apply_street_pack_into(
    origin_x: f32,
    origin_z: f32,
    chunk_m: f32,
    step_m: f32,
    grid_w: u32,
    grid_h: u32,
    grid: &[u32],
    chunk_verts: &mut [LbVert],
    chunk_mask: &mut [u32],
    pack_min: [f32; 3],
    pack_max: [f32; 3],
    verts: &[Vertex],
    ground_indices: &[u32],
    street_indices: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let mut dirty_verts: HashSet<u32> = HashSet::new();
    let mut dirty_mask: HashSet<u32> = HashSet::new();

    if !pack_min[0].is_finite() || !pack_max[0].is_finite() || !pack_min[2].is_finite() || !pack_max[2].is_finite() {
        return (vec![], vec![]);
    }
    let grid_max_x = origin_x + grid_w as f32 * chunk_m;
    let grid_max_z = origin_z + grid_h as f32 * chunk_m;
    let pad = 0.5f32;
    if pack_max[0] + pad < origin_x || pack_min[0] - pad > grid_max_x || pack_max[2] + pad < origin_z || pack_min[2] - pad > grid_max_z {
        return (vec![], vec![]);
    }

    // 1. Lift chunk vertices to streamed `ground_overlay` 2 m terrain triangles where they sit above the carpet.
    let v_pad = 0.15f32;
    for tri in ground_indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if ia >= verts.len() || ib >= verts.len() || ic >= verts.len() {
            continue;
        }
        let va = verts[ia];
        let vb = verts[ib];
        let vc = verts[ic];
        let (a, b, c) = (va.pos, vb.pos, vc.pos);
        let area2 = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]);
        if area2.abs() < 1e-5 {
            continue;
        }
        let tmin_x = a[0].min(b[0]).min(c[0]) - v_pad;
        let tmax_x = a[0].max(b[0]).max(c[0]) + v_pad;
        let tmin_z = a[2].min(b[2]).min(c[2]) - v_pad;
        let tmax_z = a[2].max(b[2]).max(c[2]) + v_pad;
        if tmax_x < origin_x || tmin_x > grid_max_x || tmax_z < origin_z || tmin_z > grid_max_z {
            continue;
        }

        let tcx0 = (((tmin_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
        let tcx1 = (((tmax_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
        let tcz0 = (((tmin_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;
        let tcz1 = (((tmax_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;

        let face_n = tri_face_normal_up(a, b, c);
        let na = unpack_normal(va.normal).unwrap_or(face_n);
        let nb = unpack_normal(vb.normal).unwrap_or(face_n);
        let nc = unpack_normal(vc.normal).unwrap_or(face_n);
        let inv_area2 = 1.0 / area2;

        for gz in tcz0..=tcz1 {
            let cz_world = origin_z + gz as f32 * chunk_m;
            for gx in tcx0..=tcx1 {
                let ci = grid[(gz * grid_w + gx) as usize];
                if ci == u32::MAX {
                    continue;
                }
                let cx_world = origin_x + gx as f32 * chunk_m;
                let lx0 = (((tmin_x - cx_world) / step_m).ceil() as i32).clamp(0, CHUNK_SIDE as i32 - 1) as usize;
                let lx1 = (((tmax_x - cx_world) / step_m).floor() as i32).clamp(0, CHUNK_SIDE as i32 - 1) as usize;
                let lz0 = (((tmin_z - cz_world) / step_m).ceil() as i32).clamp(0, CHUNK_SIDE as i32 - 1) as usize;
                let lz1 = (((tmax_z - cz_world) / step_m).floor() as i32).clamp(0, CHUNK_SIDE as i32 - 1) as usize;
                if lx0 > lx1 || lz0 > lz1 {
                    continue;
                }
                let v_base = ci as usize * CHUNK_VERTS;
                for lz in lz0..=lz1 {
                    let vz = cz_world + lz as f32 * step_m;
                    for lx in lx0..=lx1 {
                        let vx = cx_world + lx as f32 * step_m;
                        let w0 = ((b[0] - vx) * (c[2] - vz) - (b[2] - vz) * (c[0] - vx)) * inv_area2;
                        let w1 = ((c[0] - vx) * (a[2] - vz) - (c[2] - vz) * (a[0] - vx)) * inv_area2;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < -0.06 || w1 < -0.06 || w2 < -0.06 {
                            continue;
                        }
                        let (cw0, cw1, cw2) = (w0.max(0.0), w1.max(0.0), w2.max(0.0));
                        let sum = (cw0 + cw1 + cw2).max(1e-5);
                        let (bw0, bw1, bw2) = (cw0 / sum, cw1 / sum, cw2 / sum);
                        let tri_y = bw0 * a[1] + bw1 * b[1] + bw2 * c[1];

                        let idx = v_base + lz * CHUNK_SIDE + lx;
                        let cur = chunk_verts[idx];
                        if tri_y > cur.y + 0.002 {
                            let old_lw = ((cur.packed >> 24) & 0xff) as f32 / 255.0;
                            let old_moist = ((cur.packed >> 8) & 0xff) as f32 / 255.0;
                            let tn = [
                                bw0 * na[0] + bw1 * nb[0] + bw2 * nc[0],
                                (bw0 * na[1] + bw1 * nb[1] + bw2 * nc[1]).max(0.05),
                                bw0 * na[2] + bw1 * nb[2] + bw2 * nc[2],
                            ];
                            chunk_verts[idx] = pack_vert(tri_y, tn, old_lw, old_moist);
                            dirty_verts.insert(ci);
                        }
                    }
                }
            }
        }
    }

    // 2. Rasterize streamed street paving (sidewalks, curbs, carriageways) into the chunk masks.
    let mask_step = chunk_m / MASK_SIDE as f32;
    let margin = 0.08f32;
    let margin_sq = margin * margin;
    for tri in street_indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if ia >= verts.len() || ib >= verts.len() || ic >= verts.len() {
            continue;
        }
        let a = verts[ia].pos;
        let b = verts[ib].pos;
        let c = verts[ic].pos;
        let tmin_x = a[0].min(b[0]).min(c[0]) - margin;
        let tmax_x = a[0].max(b[0]).max(c[0]) + margin;
        let tmin_z = a[2].min(b[2]).min(c[2]) - margin;
        let tmax_z = a[2].max(b[2]).max(c[2]) + margin;
        if tmax_x < origin_x || tmin_x > grid_max_x || tmax_z < origin_z || tmin_z > grid_max_z {
            continue;
        }
        let tmin_y = a[1].min(b[1]).min(c[1]);
        let tmax_y = a[1].max(b[1]).max(c[1]);

        let tcx0 = (((tmin_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
        let tcx1 = (((tmax_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
        let tcz0 = (((tmin_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;
        let tcz1 = (((tmax_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;

        for gz in tcz0..=tcz1 {
            let cz_world = origin_z + gz as f32 * chunk_m;
            for gx in tcx0..=tcx1 {
                let ci = grid[(gz * grid_w + gx) as usize];
                if ci == u32::MAX {
                    continue;
                }
                let cx_world = origin_x + gx as f32 * chunk_m;
                let mx0 = (((tmin_x - cx_world) / mask_step).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;
                let mx1 = (((tmax_x - cx_world) / mask_step).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;
                let mz0 = (((tmin_z - cz_world) / mask_step).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;
                let mz1 = (((tmax_z - cz_world) / mask_step).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;
                let v_base = ci as usize * CHUNK_VERTS;
                let m_base = ci as usize * MASK_WORDS;

                for mz in mz0..=mz1 {
                    let pz = cz_world + (mz as f32 + 0.5) * mask_step;
                    let vz = (mz / 8).min(CHUNK_SIDE - 1);
                    for mx in mx0..=mx1 {
                        let bit = mz * MASK_SIDE + mx;
                        let word_idx = m_base + (bit >> 5);
                        let bit_mask = 1u32 << (bit & 31);
                        if (chunk_mask[word_idx] & bit_mask) != 0 {
                            continue;
                        }
                        let vx = (mx / 8).min(CHUNK_SIDE - 1);
                        let ty = chunk_verts[v_base + vz * CHUNK_SIDE + vx].y;
                        if tmin_y > ty + 1.8 || tmax_y < ty - 1.2 {
                            continue;
                        }
                        let px = cx_world + (mx as f32 + 0.5) * mask_step;
                        if point_in_or_near_tri_2d(px, pz, a, b, c, margin_sq) {
                            chunk_mask[word_idx] |= bit_mask;
                            dirty_mask.insert(ci);
                        }
                    }
                }
            }
        }
    }

    let mut dv: Vec<u32> = dirty_verts.into_iter().collect();
    let mut dm: Vec<u32> = dirty_mask.into_iter().collect();
    dv.sort_unstable();
    dm.sort_unstable();
    (dv, dm)
}

impl LawnBladesData {
    /// Extract all mapped park lawn terrain chunks (dynamically detecting the scene's
    /// terrain cell spacing, e.g. 8 m/2 m at 1.0x or 10 m/2.5 m at 1.25x) and
    /// rasterize all overlapping static hardscape objects into per-chunk masks.
    pub fn from_scene(objects: &[GpuObject], vertices: &[Vertex], indices: &[u32]) -> Option<Self> {
        Self::build(objects, vertices, indices, false)
    }

    /// `from_scene`, or with `tended` (`--turf-sward`, lawn_blades_sward.rs) the lawn as
    /// eo-landmarks `tended_lawn_at` maps it (mapped `landuse=grass`, gardens, tended
    /// urban parks such as Dolores), looked up per 2.5 m vertex (each coarse cell's four
    /// corners first: a cell whose corners agree takes their answer), the grid spanning
    /// the whole terrain (lawn patches may arrive anywhere) and a `lawn sward:` log line.
    pub(crate) fn build(objects: &[GpuObject], vertices: &[Vertex], indices: &[u32], tended: bool) -> Option<Self> {
        Self::build_with(objects, vertices, indices, tended, eo_landmarks::ground_cover::installed().map(|c| &**c))
    }

    /// `build` against the ground cover `cover` (None: every green vertex is lawn).
    pub(crate) fn build_with(
        objects: &[GpuObject],
        vertices: &[Vertex],
        indices: &[u32],
        tended: bool,
        cover: Option<&eo_landmarks::ground_cover::GroundCover>,
    ) -> Option<Self> {
        let t0 = Instant::now();
        let terrain_kind = ObjectKind::Terrain as u32;
        let park_cover = cover;

        // First scan: measure the actual terrain cell spacing in this scene.
        let mut terrain_grids: Vec<(usize, f32)> = Vec::new();
        let mut max_step = 0.0f32;
        let mut anchor_x = f32::INFINITY;
        let mut anchor_z = f32::INFINITY;

        for (oi, o) in objects.iter().enumerate() {
            if o.object_kind() != terrain_kind || o.base_vertex < 0 {
                continue;
            }
            let bv = o.base_vertex as usize;
            if bv.saturating_add(CHUNK_VERTS) > vertices.len() {
                continue;
            }
            let v0 = vertices[bv];
            let v1 = vertices[bv + 1];
            let v33 = vertices[bv + CHUNK_SIDE];
            let dx = v1.pos[0] - v0.pos[0];
            let dz = v33.pos[2] - v0.pos[2];
            if dx > 0.5 && dz > 0.5 && (dx - dz).abs() < 0.25 {
                terrain_grids.push((oi, dx));
                max_step = max_step.max(dx);
                anchor_x = anchor_x.min(v0.pos[0]);
                anchor_z = anchor_z.min(v0.pos[2]);
            }
        }

        if terrain_grids.is_empty() || max_step <= 0.5 {
            return None;
        }

        let mut tiles_coarse: Vec<usize> = Vec::new();
        let mut patches_fine: Vec<usize> = Vec::new();
        let (tile_step, patch_step, chunk_m) = if max_step >= 4.0 {
            let ts = max_step;
            let ps = ts * 0.25;
            let cm = ts * 8.0;
            for (oi, dx) in terrain_grids {
                if (dx - ts).abs() < ts * 0.05 {
                    tiles_coarse.push(oi);
                } else if (dx - ps).abs() < ps * 0.08 {
                    patches_fine.push(oi);
                }
            }
            (ts, ps, cm)
        } else {
            let ps = max_step;
            let cm = ps * 32.0;
            for (oi, dx) in terrain_grids {
                if (dx - ps).abs() < ps * 0.08 {
                    patches_fine.push(oi);
                }
            }
            (ps * 4.0, ps, cm)
        };

        let is_mapped_park_lawn = |wx: f32, wz: f32| -> bool {
            match &park_cover {
                Some(c) if tended => c.tended_lawn_at(wx as f64, wz as f64),
                Some(c) => c.tone_name_at(wx as f64, wz as f64) == Some("grass"),
                None => true,
            }
        };
        // (`tended`) the mask at a chunk's 33 x 33 vertices from (x0, z0) by `step`: corners first
        let mask_table = |x0: f32, z0: f32, step: f32| -> Vec<bool> {
            let mut corner = [[false; 9]; 9];
            for (j, row) in corner.iter_mut().enumerate() {
                for (i, c) in row.iter_mut().enumerate() {
                    *c = is_mapped_park_lawn(x0 + (i * 4) as f32 * step, z0 + (j * 4) as f32 * step);
                }
            }
            let mut out = vec![false; CHUNK_VERTS];
            for cz in 0..8 {
                for cx in 0..8 {
                    let k = corner[cz][cx];
                    let same = corner[cz][cx + 1] == k && corner[cz + 1][cx] == k && corner[cz + 1][cx + 1] == k;
                    for lz in cz * 4..=cz * 4 + 4 {
                        for lx in cx * 4..=cx * 4 + 4 {
                            let idx = lz * CHUNK_SIDE + lx;
                            out[idx] = if lx % 4 == 0 && lz % 4 == 0 {
                                corner[lz / 4][lx / 4]
                            } else if same {
                                k
                            } else {
                                is_mapped_park_lawn(x0 + lx as f32 * step, z0 + lz as f32 * step)
                            };
                        }
                    }
                }
            }
            out
        };
        let mut terrain_min = (i32::MAX, i32::MAX);
        let mut terrain_max = (i32::MIN, i32::MIN);

        let mut chunks_map: HashMap<(i32, i32), Vec<LbVert>> = HashMap::new();

        // Pass A: base terrain tiles -> 4 x 4 sub-chunks of `chunk_m` (exact (1,0)-(0,1) subdivision).
        for &oi in &tiles_coarse {
            let bv = objects[oi].base_vertex as usize;
            let tv = &vertices[bv..bv + CHUNK_VERTS];
            let tx0 = ((tv[0].pos[0] - anchor_x) / chunk_m).round() as i32;
            let tz0 = ((tv[0].pos[2] - anchor_z) / chunk_m).round() as i32;
            if tended {
                terrain_min = (terrain_min.0.min(tx0), terrain_min.1.min(tz0));
                terrain_max = (terrain_max.0.max(tx0 + 3), terrain_max.1.max(tz0 + 3));
            }

            for sz in 0..4usize {
                for sx in 0..4usize {
                    let gx0 = sx * 8;
                    let gz0 = sz * 8;
                    let mut has_green = false;
                    let mut has_park_lawn = park_cover.is_none();
                    'scan: for j in 0..=8 {
                        for i in 0..=8 {
                            let v = tv[(gz0 + j) * CHUNK_SIDE + (gx0 + i)];
                            if vertex_lawn_weight(v.color, v.pos[1]) > 0.12 {
                                has_green = true;
                                if has_park_lawn || is_mapped_park_lawn(v.pos[0], v.pos[2]) {
                                    has_park_lawn = true;
                                    break 'scan;
                                }
                            }
                        }
                    }
                    // Also check cell midpoints if coarse vertices missed a narrow median strip.
                    if has_green && !has_park_lawn {
                        'mid_scan: for j in 0..8 {
                            for i in 0..8 {
                                let v00 = tv[(gz0 + j) * CHUNK_SIDE + (gx0 + i)];
                                let mx = v00.pos[0] + tile_step * 0.5;
                                let mz = v00.pos[2] + tile_step * 0.5;
                                if is_mapped_park_lawn(mx, mz) {
                                    has_park_lawn = true;
                                    break 'mid_scan;
                                }
                            }
                        }
                    }
                    if !has_green || !has_park_lawn {
                        continue;
                    }

                    let mut c_y = [[0.0f32; 9]; 9];
                    let mut c_n = [[[0.0f32, 1.0, 0.0]; 9]; 9];
                    let mut c_lw = [[0.0f32; 9]; 9];
                    for j in 0..=8 {
                        for i in 0..=8 {
                            let v = tv[(gz0 + j) * CHUNK_SIDE + (gx0 + i)];
                            c_y[j][i] = v.pos[1];
                            c_lw[j][i] = vertex_lawn_weight(v.color, v.pos[1]);
                            c_n[j][i] = unpack_normal(v.normal).unwrap_or_else(|| {
                                let xm = (gx0 + i).saturating_sub(1);
                                let xp = (gx0 + i + 1).min(CHUNK_SIDE - 1);
                                let zm = (gz0 + j).saturating_sub(1);
                                let zp = (gz0 + j + 1).min(CHUNK_SIDE - 1);
                                let dyx = (tv[(gz0 + j) * CHUNK_SIDE + xp].pos[1] - tv[(gz0 + j) * CHUNK_SIDE + xm].pos[1])
                                    / (((xp - xm).max(1)) as f32 * tile_step);
                                let dyz = (tv[zp * CHUNK_SIDE + (gx0 + i)].pos[1] - tv[zm * CHUNK_SIDE + (gx0 + i)].pos[1])
                                    / (((zp - zm).max(1)) as f32 * tile_step);
                                let inv = (dyx * dyx + 1.0 + dyz * dyz).sqrt().recip();
                                [-dyx * inv, inv, -dyz * inv]
                            });
                        }
                    }

                    let sub_x0 = tv[gz0 * CHUNK_SIDE + gx0].pos[0];
                    let sub_z0 = tv[gz0 * CHUNK_SIDE + gx0].pos[2];
                    let table = if tended { mask_table(sub_x0, sub_z0, patch_step) } else { Vec::new() };
                    let mut out = Vec::with_capacity(CHUNK_VERTS);
                    for lz in 0..CHUNK_SIDE {
                        let cz = (lz / 4).min(7);
                        let fv = (lz - cz * 4) as f32 * 0.25;
                        let wz = sub_z0 + lz as f32 * patch_step;
                        for lx in 0..CHUNK_SIDE {
                            let cx = (lx / 4).min(7);
                            let fu = (lx - cx * 4) as f32 * 0.25;
                            let wx = sub_x0 + lx as f32 * patch_step;
                            let y = cell_tri(c_y[cz][cx], c_y[cz][cx + 1], c_y[cz + 1][cx], c_y[cz + 1][cx + 1], fu, fv);
                            let mut lw = cell_tri(c_lw[cz][cx], c_lw[cz][cx + 1], c_lw[cz + 1][cx], c_lw[cz + 1][cx + 1], fu, fv);
                            let mapped = if tended { table[lz * CHUNK_SIDE + lx] } else { is_mapped_park_lawn(wx, wz) };
                            if !mapped {
                                lw = 0.0;
                            } else if park_cover.is_some() && y > eo_data::SEA_LEVEL_Y as f32 + 0.5 {
                                // Keep mapped park lawn vertices active even right beside a darkened perimeter edge.
                                lw = lw.max(0.85);
                            }
                            let nx = cell_tri(c_n[cz][cx][0], c_n[cz][cx + 1][0], c_n[cz + 1][cx][0], c_n[cz + 1][cx + 1][0], fu, fv);
                            let ny = cell_tri(c_n[cz][cx][1], c_n[cz][cx + 1][1], c_n[cz + 1][cx][1], c_n[cz + 1][cx + 1][1], fu, fv);
                            let nz = cell_tri(c_n[cz][cx][2], c_n[cz][cx + 1][2], c_n[cz + 1][cx][2], c_n[cz + 1][cx + 1][2], fu, fv);
                            out.push(pack_vert(y, [nx, ny, nz], lw, 0.0));
                        }
                    }
                    chunks_map.insert((tx0 + sx as i32, tz0 + sz as i32), out);
                }
            }
        }

        let t_a = t0.elapsed().as_secs_f64() * 1e3;
        // Pass B: relief patches -> overwrite matching chunks with exact quarter-cell relief vertices.
        for &oi in &patches_fine {
            let bv = objects[oi].base_vertex as usize;
            let pv = &vertices[bv..bv + CHUNK_VERTS];
            let cx = ((pv[0].pos[0] - anchor_x) / chunk_m).round() as i32;
            let cz = ((pv[0].pos[2] - anchor_z) / chunk_m).round() as i32;
            let table = if tended && (chunks_map.contains_key(&(cx, cz)) || pv.iter().any(|v| vertex_lawn_weight(v.color, v.pos[1]) > 0.12)) {
                mask_table(pv[0].pos[0], pv[0].pos[2], patch_step)
            } else {
                Vec::new()
            };
            let has_lawn = if tended {
                chunks_map.contains_key(&(cx, cz)) || pv.iter().zip(&table).any(|(v, &m)| m && vertex_lawn_weight(v.color, v.pos[1]) > 0.12)
            } else {
                chunks_map.contains_key(&(cx, cz))
                    || pv.iter().any(|v| vertex_lawn_weight(v.color, v.pos[1]) > 0.12 && is_mapped_park_lawn(v.pos[0], v.pos[2]))
            };
            if !has_lawn {
                continue;
            }
            let mut raw = [RawVert { y: 0.0, n: [0.0, 1.0, 0.0], has_n: false, lw: 0.0 }; CHUNK_VERTS];
            for (k, v) in pv.iter().enumerate() {
                let mut lw = vertex_lawn_weight(v.color, v.pos[1]);
                let mapped = if tended { table[k] } else { is_mapped_park_lawn(v.pos[0], v.pos[2]) };
                if !mapped {
                    lw = 0.0;
                } else if park_cover.is_some() && v.pos[1] > eo_data::SEA_LEVEL_Y as f32 + 0.5 {
                    lw = lw.max(0.85);
                }
                let n_opt = unpack_normal(v.normal);
                raw[k] = RawVert { y: v.pos[1], n: n_opt.unwrap_or([0.0, 1.0, 0.0]), has_n: n_opt.is_some(), lw };
            }
            fill_missing_normals(&mut raw, patch_step);
            let out: Vec<LbVert> = raw.iter().map(|r| pack_vert(r.y, r.n, r.lw, 0.0)).collect();
            chunks_map.insert((cx, cz), out);
        }

        if chunks_map.is_empty() {
            return None;
        }

        let t_b = t0.elapsed().as_secs_f64() * 1e3;
        // Build tight 2D chunk index grid.
        let mut min_cx = i32::MAX;
        let mut max_cx = i32::MIN;
        let mut min_cz = i32::MAX;
        let mut max_cz = i32::MIN;
        for &(cx, cz) in chunks_map.keys() {
            min_cx = min_cx.min(cx);
            max_cx = max_cx.max(cx);
            min_cz = min_cz.min(cz);
            max_cz = max_cz.max(cz);
        }
        if tended && terrain_min.0 <= terrain_max.0 {
            // (the sward) the whole terrain: flat lawn patches may arrive over any of it
            min_cx = min_cx.min(terrain_min.0);
            min_cz = min_cz.min(terrain_min.1);
            max_cx = max_cx.max(terrain_max.0);
            max_cz = max_cz.max(terrain_max.1);
        }
        let origin_x = anchor_x + min_cx as f32 * chunk_m;
        let origin_z = anchor_z + min_cz as f32 * chunk_m;
        let grid_w = (max_cx - min_cx + 1) as u32;
        let grid_h = (max_cz - min_cz + 1) as u32;
        let chunk_count = chunks_map.len() as u32;

        let mut grid = vec![u32::MAX; (grid_w * grid_h) as usize];
        let mut verts = Vec::with_capacity(chunks_map.len() * CHUNK_VERTS);
        let mut keys: Vec<(i32, i32)> = chunks_map.keys().copied().collect();
        keys.sort_unstable();
        for (ci, (cx, cz)) in keys.into_iter().enumerate() {
            let gx = (cx - min_cx) as u32;
            let gz = (cz - min_cz) as u32;
            grid[(gz * grid_w + gx) as usize] = ci as u32;
            let v = chunks_map.remove(&(cx, cz)).unwrap();
            verts.extend_from_slice(&v);
        }

        let mut mask = vec![0u32; chunk_count as usize * MASK_WORDS];
        let mask_step = chunk_m / MASK_SIDE as f32;

        // Pass C: rasterize overlapping static hardscape objects (walkways, courts,
        // playground pads, retaining walls, benches, buildings) into the 128 x 128 chunk masks.
        let sea_kind = ObjectKind::Sea as u32;
        let seabed_kind = ObjectKind::Seabed as u32;
        let bldg_kind = ObjectKind::Building as u32;
        let model_kind = ObjectKind::Model as u32;
        let kit_kind = ObjectKind::Kit as u32;
        let skirt_kind = ObjectKind::Skirt as u32;
        let grid_max_x = origin_x + grid_w as f32 * chunk_m;
        let grid_max_z = origin_z + grid_h as f32 * chunk_m;

        for o in objects {
            let k = o.object_kind();
            if k == terrain_kind || k == sea_kind || k == seabed_kind {
                continue;
            }
            if (o.kind & BLEND_BIT) != 0 || o.lod_role == LOD_LANDMARK_FAR || o.index_count < 3 {
                continue;
            }
            let first = o.first_index as usize;
            if first >= indices.len() {
                continue;
            }
            let end = first.saturating_add(o.index_count as usize).min(indices.len());
            if end < first + 3 {
                continue;
            }
            if !o.min[0].is_finite()
                || !o.max[0].is_finite()
                || !o.min[2].is_finite()
                || !o.max[2].is_finite()
                || o.min[0] > o.max[0]
                || o.min[2] > o.max[2]
            {
                continue;
            }
            let is_building = k == bldg_kind || k == model_kind || k == kit_kind || k == skirt_kind;
            let margin = if is_building { 0.28f32 } else { 0.06f32 };
            let margin_sq = margin * margin;

            let omin_x = o.min[0] - margin;
            let omax_x = o.max[0] + margin;
            let omin_z = o.min[2] - margin;
            let omax_z = o.max[2] + margin;
            if omax_x < origin_x || omin_x > grid_max_x || omax_z < origin_z || omin_z > grid_max_z {
                continue;
            }
            let ocx0 = (((omin_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
            let ocx1 = (((omax_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
            let ocz0 = (((omin_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;
            let ocz1 = (((omax_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;
            let mut touches_lawn = false;
            'check_grid: for gz in ocz0..=ocz1 {
                for gx in ocx0..=ocx1 {
                    if grid[(gz * grid_w + gx) as usize] != u32::MAX {
                        touches_lawn = true;
                        break 'check_grid;
                    }
                }
            }
            if !touches_lawn {
                continue;
            }

            for tri in indices[first..end].chunks_exact(3) {
                let ia = o.base_vertex as i64 + tri[0] as i64;
                let ib = o.base_vertex as i64 + tri[1] as i64;
                let ic = o.base_vertex as i64 + tri[2] as i64;
                if ia < 0 || ib < 0 || ic < 0 {
                    continue;
                }
                let (ia, ib, ic) = (ia as usize, ib as usize, ic as usize);
                if ia >= vertices.len() || ib >= vertices.len() || ic >= vertices.len() {
                    continue;
                }
                let a = vertices[ia].pos;
                let b = vertices[ib].pos;
                let c = vertices[ic].pos;

                let tmin_x = a[0].min(b[0]).min(c[0]) - margin;
                let tmax_x = a[0].max(b[0]).max(c[0]) + margin;
                let tmin_z = a[2].min(b[2]).min(c[2]) - margin;
                let tmax_z = a[2].max(b[2]).max(c[2]) + margin;
                if tmax_x < origin_x || tmin_x > grid_max_x || tmax_z < origin_z || tmin_z > grid_max_z {
                    continue;
                }
                let tmin_y = a[1].min(b[1]).min(c[1]);
                let tmax_y = a[1].max(b[1]).max(c[1]);

                let tcx0 = (((tmin_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
                let tcx1 = (((tmax_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
                let tcz0 = (((tmin_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;
                let tcz1 = (((tmax_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;

                for gz in tcz0..=tcz1 {
                    let cz_world = origin_z + gz as f32 * chunk_m;
                    for gx in tcx0..=tcx1 {
                        let ci = grid[(gz * grid_w + gx) as usize];
                        if ci == u32::MAX {
                            continue;
                        }
                        let cx_world = origin_x + gx as f32 * chunk_m;
                        let mx0 = (((tmin_x - cx_world) / mask_step).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;
                        let mx1 = (((tmax_x - cx_world) / mask_step).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;
                        let mz0 = (((tmin_z - cz_world) / mask_step).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;
                        let mz1 = (((tmax_z - cz_world) / mask_step).floor() as i32).clamp(0, MASK_SIDE as i32 - 1) as usize;

                        let v_base = ci as usize * CHUNK_VERTS;
                        let m_base = ci as usize * MASK_WORDS;
                        for mz in mz0..=mz1 {
                            let pz = cz_world + (mz as f32 + 0.5) * mask_step;
                            let vz = (mz / 8).min(CHUNK_SIDE - 1);
                            for mx in mx0..=mx1 {
                                let bit = mz * MASK_SIDE + mx;
                                let word_idx = m_base + (bit >> 5);
                                let bit_mask = 1u32 << (bit & 31);
                                if (mask[word_idx] & bit_mask) != 0 {
                                    continue;
                                }
                                let vx = (mx / 8).min(CHUNK_SIDE - 1);
                                let ty = verts[v_base + vz * CHUNK_SIDE + vx].y;
                                if is_building {
                                    if tmax_y < ty - 2.0 || tmin_y > ty + 250.0 {
                                        continue;
                                    }
                                } else if tmin_y > ty + 1.8 || tmax_y < ty - 1.2 {
                                    continue;
                                }
                                let px = cx_world + (mx as f32 + 0.5) * mask_step;
                                if point_in_or_near_tri_2d(px, pz, a, b, c, margin_sq) {
                                    mask[word_idx] |= bit_mask;
                                }
                            }
                        }
                    }
                }
            }
        }

        let t_c = t0.elapsed().as_secs_f64() * 1e3;
        // Pass D: extract curated park palms/trees/shrubs for darker lush trunk-base & canopy moisture rings.
        let mut trees: Vec<[f32; 4]> = Vec::new();
        if eo_landmarks::vegetation::switches().coastal_trees && eo_landmarks::vegetation::dolores_foliage() {
            let sc = eo_data::groundscale::scale();
            let bx0 = (-790.0 * sc).max(origin_x as f64);
            let bx1 = (-555.0 * sc).min(grid_max_x as f64);
            let bz0 = (1835.0 * sc).max(origin_z as f64);
            let bz1 = (2205.0 * sc).min(grid_max_z as f64);
            if bx0 < bx1 && bz0 < bz1 {
                let mut plants = Vec::new();
                let site_fn = |x: f64, z: f64| -> Option<eo_landmarks::vegetation::Site> {
                    let gx_i = ((x as f32 - origin_x) / chunk_m).floor() as i32;
                    let gz_i = ((z as f32 - origin_z) / chunk_m).floor() as i32;
                    if gx_i < 0 || gz_i < 0 || gx_i as u32 >= grid_w || gz_i as u32 >= grid_h {
                        return None;
                    }
                    if grid[(gz_i as u32 * grid_w + gx_i as u32) as usize] == u32::MAX {
                        return None;
                    }
                    Some(eo_landmarks::vegetation::Site {
                        y: 30.0,
                        normal: [0.0, 1.0, 0.0],
                        ground: [0.036, 0.057, 0.011],
                        cover: Some(eo_landmarks::vegetation::Cover::Lawn),
                        lithology: eo_landmarks::vegetation::Lithology::Sandstone,
                        shore_m: 1500.0,
                        hollow_m: 0.0,
                    })
                };
                let sw = eo_landmarks::vegetation::Switches { coastal_trees: true, ground_cover: false, hill_rock: false };
                eo_landmarks::vegetation::plant_coarse(bx0, bz0, bx1, bz1, &site_fn, sw, &mut plants);
                for pl in &plants {
                    use eo_landmarks::vegetation::{Kind, PARK_BLOSSOM_TREE, PARK_DATE_PALM, PARK_FLAX_AGAVE, PARK_SHRUB_HEDGE};
                    let s = pl.scale[0].clamp(0.4, 2.5);
                    let (trunk_r, canopy_r) = match pl.kind {
                        Kind::Tree(_) => (0.42 * s, 5.4 * s),
                        Kind::ParkSpecimen(sp) => match sp {
                            PARK_SHRUB_HEDGE | PARK_FLAX_AGAVE => (0.28 * s, 1.75 * s),
                            PARK_DATE_PALM => (0.55 * s, 4.6 * s),
                            PARK_BLOSSOM_TREE | 8 => (0.38 * s, 4.8 * s),
                            _ => (0.36 * s, 3.3 * s),
                        },
                        _ => continue,
                    };
                    if trees.len() >= 1024 {
                        break;
                    }
                    let (tx, tz) = (pl.pos[0] as f32, pl.pos[2] as f32);
                    trees.push([tx, tz, trunk_r, canopy_r]);
                    let rad = canopy_r + 2.6;
                    let tcx0 = (((tx - rad - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
                    let tcx1 = (((tx + rad - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
                    let tcz0 = (((tz - rad - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;
                    let tcz1 = (((tz + rad - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;
                    for gz in tcz0..=tcz1 {
                        let cz_world = origin_z + gz as f32 * chunk_m;
                        for gx in tcx0..=tcx1 {
                            let ci = grid[(gz * grid_w + gx) as usize];
                            if ci == u32::MAX {
                                continue;
                            }
                            let cx_world = origin_x + gx as f32 * chunk_m;
                            let lx0 = (((tx - rad - cx_world) / patch_step).floor() as i32).clamp(0, CHUNK_SIDE as i32 - 1) as usize;
                            let lx1 = (((tx + rad - cx_world) / patch_step).ceil() as i32).clamp(0, CHUNK_SIDE as i32 - 1) as usize;
                            let lz0 = (((tz - rad - cz_world) / patch_step).floor() as i32).clamp(0, CHUNK_SIDE as i32 - 1) as usize;
                            let lz1 = (((tz + rad - cz_world) / patch_step).ceil() as i32).clamp(0, CHUNK_SIDE as i32 - 1) as usize;
                            let v_base = ci as usize * CHUNK_VERTS;
                            for lz in lz0..=lz1 {
                                let vz = cz_world + lz as f32 * patch_step;
                                let dz = vz - tz;
                                for lx in lx0..=lx1 {
                                    let vx = cx_world + lx as f32 * patch_step;
                                    let dx = vx - tx;
                                    let d = (dx * dx + dz * dz).sqrt();
                                    if d < rad {
                                        let m = 1.0 - smoothstep(trunk_r, rad, d);
                                        stamp_vert_moist(&mut verts[v_base + lz * CHUNK_SIDE + lx], m);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if tended {
            eprintln!("lawn sward: build phases (ms): tiles {t_a:.1}, relief {:.1}, hardscape {:.1}, trees {:.1}", t_b - t_a, t_c - t_b, ms - t_c);
        }
        eprintln!(
            "{}: {} park lawn chunks ({}x{} grid, {:.1} m chunks / {:.2} m step, {} tree rings, {:.1} MB), built in {:.1} ms",
            if tended { "lawn sward" } else { "lawn blades" },
            chunk_count,
            grid_w,
            grid_h,
            chunk_m,
            patch_step,
            trees.len(),
            (grid.len() * 4 + verts.len() * 8 + mask.len() * 4 + trees.len() * 16) as f64 / 1_048_576.0,
            ms,
        );
        Some(Self { origin_x, origin_z, chunk_m, step_m: patch_step, grid_w, grid_h, grid, verts, mask, trees, chunk_count })
    }

    /// Apply a streamed street pack (`ground_overlay` terrain + `Street` paving) to the CPU arrays.
    pub fn apply_street_pack_cpu(
        &mut self,
        pack_min: [f32; 3],
        pack_max: [f32; 3],
        verts: &[Vertex],
        ground_indices: &[u32],
        street_indices: &[u32],
    ) -> (Vec<u32>, Vec<u32>) {
        apply_street_pack_into(
            self.origin_x,
            self.origin_z,
            self.chunk_m,
            self.step_m,
            self.grid_w,
            self.grid_h,
            &self.grid,
            &mut self.verts,
            &mut self.mask,
            pack_min,
            pack_max,
            verts,
            ground_indices,
            street_indices,
        )
    }

    /// True if any active lawn chunk lies within `R1_MAX_M` of `(x, z)`.
    pub fn has_lawn_near(&self, x: f32, z: f32) -> bool {
        if !x.is_finite() || !z.is_finite() {
            return false;
        }
        let min_x = x - R1_MAX_M;
        let max_x = x + R1_MAX_M;
        let min_z = z - R1_MAX_M;
        let max_z = z + R1_MAX_M;
        let grid_max_x = self.origin_x + self.grid_w as f32 * self.chunk_m;
        let grid_max_z = self.origin_z + self.grid_h as f32 * self.chunk_m;
        if max_x < self.origin_x || min_x > grid_max_x || max_z < self.origin_z || min_z > grid_max_z {
            return false;
        }
        let gx0 = (((min_x - self.origin_x) / self.chunk_m).floor() as i32).clamp(0, self.grid_w as i32 - 1) as u32;
        let gx1 = (((max_x - self.origin_x) / self.chunk_m).floor() as i32).clamp(0, self.grid_w as i32 - 1) as u32;
        let gz0 = (((min_z - self.origin_z) / self.chunk_m).floor() as i32).clamp(0, self.grid_h as i32 - 1) as u32;
        let gz1 = (((max_z - self.origin_z) / self.chunk_m).floor() as i32).clamp(0, self.grid_h as i32 - 1) as u32;
        for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                if self.grid[(gz * self.grid_w + gx) as usize] != u32::MAX {
                    return true;
                }
            }
        }
        false
    }
}

pub fn cull_plain_wgsl() -> String {
    format!(
        "{}\nfn lb_hzb_blocked(root: vec3<f32>, dist: f32) -> bool {{ return false; }}\n",
        include_str!("lawn_blades_cull.wgsl")
    )
}

pub fn cull_hzb_wgsl() -> String {
    format!(
        "{}\n\
struct HzbInfo {{ screen: vec4<f32> }};\n\
@group(1) @binding(0) var hzb: texture_2d<f32>;\n\
@group(1) @binding(1) var<uniform> hzb_info: HzbInfo;\n\
fn lb_hzb_blocked(root: vec3<f32>, dist: f32) -> bool {{\n\
    let to_cam = normalize(lb.cam.xyz - root);\n\
    let p = root + to_cam * (0.06 + dist * 0.002);\n\
    let c = lb.view_proj * vec4<f32>(p, 1.0);\n\
    if (c.w <= 1e-4) {{ return false; }}\n\
    let ndc = c.xyz / c.w;\n\
    if (ndc.z >= 1.0 || ndc.z <= 0.0) {{ return false; }}\n\
    let screen = hzb_info.screen.xy;\n\
    let px = clamp(vec2<f32>((ndc.x * 0.5 + 0.5) * screen.x, (0.5 - ndc.y * 0.5) * screen.y), vec2<f32>(0.0), screen - vec2<f32>(1.0));\n\
    let dims = textureDimensions(hzb, 0) - vec2<u32>(1u, 1u);\n\
    let t = min(vec2<u32>(floor(px)) >> vec2<u32>(1u, 1u), dims);\n\
    let hzb_z = textureLoad(hzb, t, 0).r;\n\
    if (hzb_z <= 1e-6) {{ return false; }}\n\
    return ndc.z < hzb_z * (1.0 - 2e-4);\n\
}}\n",
        include_str!("lawn_blades_cull.wgsl")
    )
}

pub fn draw_wgsl() -> String {
    let lighting = crate::look::city_shader_source_variant_probes(
        crate::ambient::ShaderLevels::Plane,
        crate::look::ShadowLevels::Near,
        false,
    );
    format!("{lighting}\n{}", include_str!("lawn_blades_draw.wgsl"))
}

struct LawnMutableState {
    verts: Vec<LbVert>,
    mask: Vec<u32>,
}

pub struct LawnBladesGpu {
    pub bytes: u64,
    origin_x: f32,
    origin_z: f32,
    chunk_m: f32,
    step_m: f32,
    grid_w: u32,
    grid_h: u32,
    tree_count: u32,
    grid_cpu: Vec<u32>,
    state: Mutex<LawnMutableState>,
    verts_buf: wgpu::Buffer,
    mask_buf: wgpu::Buffer,
    params: wgpu::Buffer,
    frame: wgpu::Buffer,
    args: wgpu::Buffer,
    args_template: wgpu::Buffer,
    cull_bg: wgpu::BindGroup,
    cull_plain: wgpu::ComputePipeline,
    cull_hzb: wgpu::ComputePipeline,
    draw_bg: wgpu::BindGroup,
    data_bg: wgpu::BindGroup,
    draw_pipe: wgpu::RenderPipeline,
    camera_late: AtomicBool,
    active: AtomicBool,
}

impl LawnBladesGpu {
    pub fn new(
        device: &wgpu::Device,
        main_bgl: &wgpu::BindGroupLayout,
        sample_count: u32,
        debug_ids: bool,
        objects: &[GpuObject],
        vertices: &[Vertex],
        indices: &[u32],
    ) -> Option<Self> {
        if !enabled() {
            return None;
        }
        let data = LawnBladesData::from_scene(objects, vertices, indices)?;
        Some(Self::from_data(device, main_bgl, sample_count, debug_ids, data))
    }

    fn from_data(
        d: &wgpu::Device,
        main_bgl: &wgpu::BindGroupLayout,
        sample_count: u32,
        debug_ids: bool,
        data: LawnBladesData,
    ) -> Self {
        use wgpu::BufferUsages as U;
        let init = |label: &str, bytes: &[u8], usage: U| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage })
        };
        let empty = |label: &str, size: u64, usage: U| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16).next_multiple_of(16), usage, mapped_at_creation: false })
        };

        let grid_buf = init("lb-grid", bytemuck::cast_slice(&data.grid), U::STORAGE);
        let verts_buf = init("lb-verts", bytemuck::cast_slice(&data.verts), U::STORAGE | U::COPY_DST);
        let mask_buf = init("lb-mask", bytemuck::cast_slice(&data.mask), U::STORAGE | U::COPY_DST);
        let tree_count = data.trees.len() as u32;
        let tree_slice: &[[f32; 4]] = if data.trees.is_empty() { &[[0.0; 4]] } else { &data.trees };
        let trees_buf = init("lb-trees", bytemuck::cast_slice(tree_slice), U::STORAGE);
        let tufts_buf = empty("lb-tufts", MAX_VISIBLE as u64 * 32, U::STORAGE);
        let template_words: [u32; 4] = [VERTS_PER_TUFT, 0, 0, 0];
        let args_template = init("lb-args-template", bytemuck::cast_slice(&template_words), U::COPY_SRC);
        let args = empty("lb-args", 16, U::STORAGE | U::INDIRECT | U::COPY_DST);
        let params = empty("lb-params", std::mem::size_of::<LbParams>() as u64, U::UNIFORM | U::COPY_DST);
        let frame = empty("lb-frame", std::mem::size_of::<LbFrame>() as u64, U::UNIFORM | U::COPY_DST);

        // Stand-in objects[0] has kind = ObjectKind::Terrain so look_light never treats blades as a building roof.
        let stand_in_obj = GpuObject::new(ObjectKind::Terrain, [0.0; 3], [0.0; 3], 0, 0, 0);
        let objects_buf = init("lb-object", bytemuck::bytes_of(&stand_in_obj), U::STORAGE);
        let materials_buf = init("lb-material", &[0u8; 64], U::STORAGE);
        let probe_stand_in = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("lb-probe-stand-in"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 6 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let probe_view = probe_stand_in.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let probe_sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lb-probe-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let probe_sh = empty("lb-probe-sh", 160, U::STORAGE);

        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        fn bge(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let cs = wgpu::ShaderStages::COMPUTE;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fs = wgpu::ShaderStages::FRAGMENT;

        let cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lb-cull-bgl"),
            entries: &[
                entry(0, cs, ubuf),
                entry(1, cs, sbuf(true)),
                entry(2, cs, sbuf(true)),
                entry(3, cs, sbuf(true)),
                entry(4, cs, sbuf(false)),
                entry(5, cs, sbuf(false)),
                entry(6, cs, sbuf(true)),
            ],
        });
        let hzb_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lb-hzb-bgl"),
            entries: &[
                entry(0, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(1, cs, ubuf),
            ],
        });
        let cull_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lb-cull-bg"),
            layout: &cull_bgl,
            entries: &[
                bge(0, &params),
                bge(1, &grid_buf),
                bge(2, &verts_buf),
                bge(3, &mask_buf),
                bge(4, &args),
                bge(5, &tufts_buf),
                bge(6, &trees_buf),
            ],
        });
        let plain_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lawn_blades_cull.wgsl"),
            source: wgpu::ShaderSource::Wgsl(cull_plain_wgsl().into()),
        });
        let hzb_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lawn_blades_cull.wgsl (hzb)"),
            source: wgpu::ShaderSource::Wgsl(cull_hzb_wgsl().into()),
        });
        let plain_lay = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lb-cull-plain"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let hzb_lay = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lb-cull-hzb"),
            bind_group_layouts: &[Some(&cull_bgl), Some(&hzb_bgl)],
            immediate_size: 0,
        });
        let cull_plain = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lb-cull-plain"),
            layout: Some(&plain_lay),
            module: &plain_mod,
            entry_point: Some("cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cull_hzb = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lb-cull-hzb"),
            layout: Some(&hzb_lay),
            module: &hzb_mod,
            entry_point: Some("cull"),
            compilation_options: Default::default(),
            cache: None,
        });

        let tex_arr = |binding, vis| {
            entry(binding, vis, wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            })
        };
        let draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lb-draw-bgl"),
            entries: &[
                entry(0, vf, ubuf),
                entry(1, vf, sbuf(true)),
                entry(2, fs, sbuf(true)),
                tex_arr(14, fs),
                entry(15, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(16, fs, sbuf(true)),
            ],
        });
        let draw_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lb-draw-bg"),
            layout: &draw_bgl,
            entries: &[
                bge(0, &frame),
                bge(1, &objects_buf),
                bge(2, &materials_buf),
                wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&probe_view) },
                wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(&probe_sampler) },
                bge(16, &probe_sh),
            ],
        });
        let data_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lb-data-bgl"),
            entries: &[entry(0, wgpu::ShaderStages::VERTEX, sbuf(true))],
        });
        let data_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lb-data-bg"),
            layout: &data_bgl,
            entries: &[bge(0, &tufts_buf)],
        });

        let draw_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lawn_blades_draw.wgsl"),
            source: wgpu::ShaderSource::Wgsl(draw_wgsl().into()),
        });
        let draw_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lb-draw"),
            bind_group_layouts: &[Some(&draw_bgl), Some(main_bgl), Some(&data_bgl)],
            immediate_size: 0,
        });
        let color = wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let ids = wgpu::ColorTargetState { format: IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let targets_ids = [Some(color.clone()), Some(ids)];
        let targets = [Some(color)];
        let fs_entry = if debug_ids { "lawn_fs_ids" } else { "lawn_fs" };
        let draw_pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lb-draw"),
            layout: Some(&draw_layout),
            vertex: wgpu::VertexState {
                module: &draw_mod,
                entry_point: Some("lawn_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &draw_mod,
                entry_point: Some(fs_entry),
                compilation_options: Default::default(),
                targets: if debug_ids { &targets_ids } else { &targets },
            }),
            multiview_mask: None,
            cache: None,
        });

        let bytes = [&grid_buf, &verts_buf, &mask_buf, &trees_buf, &tufts_buf, &args_template, &args, &params, &frame, &objects_buf, &materials_buf, &probe_sh]
            .iter()
            .map(|b| b.size())
            .sum::<u64>();

        Self {
            bytes,
            origin_x: data.origin_x,
            origin_z: data.origin_z,
            chunk_m: data.chunk_m,
            step_m: data.step_m,
            grid_w: data.grid_w,
            grid_h: data.grid_h,
            tree_count,
            grid_cpu: data.grid,
            state: Mutex::new(LawnMutableState { verts: data.verts, mask: data.mask }),
            verts_buf,
            mask_buf,
            params,
            frame,
            args,
            args_template,
            cull_bg,
            cull_plain,
            cull_hzb,
            draw_bg,
            data_bg,
            draw_pipe,
            camera_late: AtomicBool::new(false),
            active: AtomicBool::new(false),
        }
    }

    /// Sync streamed street `ground_overlay` heights and `Street` paving masks into any
    /// overlapping park lawn chunks, uploading only the modified chunks to GPU.
    pub fn apply_street_pack(
        &self,
        queue: &wgpu::Queue,
        pack_min: [f32; 3],
        pack_max: [f32; 3],
        verts: &[Vertex],
        ground_indices: &[u32],
        street_indices: &[u32],
    ) {
        if !pack_min[0].is_finite() || !pack_max[0].is_finite() || !pack_min[2].is_finite() || !pack_max[2].is_finite() {
            return;
        }
        let grid_max_x = self.origin_x + self.grid_w as f32 * self.chunk_m;
        let grid_max_z = self.origin_z + self.grid_h as f32 * self.chunk_m;
        let pad = 0.5f32;
        if pack_max[0] + pad < self.origin_x || pack_min[0] - pad > grid_max_x || pack_max[2] + pad < self.origin_z || pack_min[2] - pad > grid_max_z {
            return;
        }
        let gx0 = (((pack_min[0] - pad - self.origin_x) / self.chunk_m).floor() as i32).clamp(0, self.grid_w as i32 - 1) as u32;
        let gx1 = (((pack_max[0] + pad - self.origin_x) / self.chunk_m).floor() as i32).clamp(0, self.grid_w as i32 - 1) as u32;
        let gz0 = (((pack_min[2] - pad - self.origin_z) / self.chunk_m).floor() as i32).clamp(0, self.grid_h as i32 - 1) as u32;
        let gz1 = (((pack_max[2] + pad - self.origin_z) / self.chunk_m).floor() as i32).clamp(0, self.grid_h as i32 - 1) as u32;
        let mut overlaps = false;
        'scan: for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                if self.grid_cpu[(gz * self.grid_w + gx) as usize] != u32::MAX {
                    overlaps = true;
                    break 'scan;
                }
            }
        }
        if !overlaps {
            return;
        }

        let mut st = self.state.lock().unwrap();
        let LawnMutableState { verts: chunk_verts, mask: chunk_mask } = &mut *st;
        let (dirty_verts, dirty_mask) = apply_street_pack_into(
            self.origin_x,
            self.origin_z,
            self.chunk_m,
            self.step_m,
            self.grid_w,
            self.grid_h,
            &self.grid_cpu,
            chunk_verts,
            chunk_mask,
            pack_min,
            pack_max,
            verts,
            ground_indices,
            street_indices,
        );
        for ci in dirty_verts {
            let base = ci as usize * CHUNK_VERTS;
            queue.write_buffer(
                &self.verts_buf,
                (base * std::mem::size_of::<LbVert>()) as u64,
                bytemuck::cast_slice(&chunk_verts[base..base + CHUNK_VERTS]),
            );
        }
        for ci in dirty_mask {
            let base = ci as usize * MASK_WORDS;
            queue.write_buffer(
                &self.mask_buf,
                (base * std::mem::size_of::<u32>()) as u64,
                bytemuck::cast_slice(&chunk_mask[base..base + MASK_WORDS]),
            );
        }
    }

    fn has_lawn_near(&self, x: f32, z: f32) -> bool {
        if !x.is_finite() || !z.is_finite() {
            return false;
        }
        let min_x = x - R1_MAX_M;
        let max_x = x + R1_MAX_M;
        let min_z = z - R1_MAX_M;
        let max_z = z + R1_MAX_M;
        let grid_max_x = self.origin_x + self.grid_w as f32 * self.chunk_m;
        let grid_max_z = self.origin_z + self.grid_h as f32 * self.chunk_m;
        if max_x < self.origin_x || min_x > grid_max_x || max_z < self.origin_z || min_z > grid_max_z {
            return false;
        }
        let gx0 = (((min_x - self.origin_x) / self.chunk_m).floor() as i32).clamp(0, self.grid_w as i32 - 1) as u32;
        let gx1 = (((max_x - self.origin_x) / self.chunk_m).floor() as i32).clamp(0, self.grid_w as i32 - 1) as u32;
        let gz0 = (((min_z - self.origin_z) / self.chunk_m).floor() as i32).clamp(0, self.grid_h as i32 - 1) as u32;
        let gz1 = (((max_z - self.origin_z) / self.chunk_m).floor() as i32).clamp(0, self.grid_h as i32 - 1) as u32;
        for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                if self.grid_cpu[(gz * self.grid_w + gx) as usize] != u32::MAX {
                    return true;
                }
            }
        }
        false
    }

    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, occlusion: bool) {
        if !self.has_lawn_near(cam.eye.x, cam.eye.z) {
            self.active.store(false, Ordering::Relaxed);
            return;
        }
        self.active.store(true, Ordering::Relaxed);
        self.camera_late.store(occlusion, Ordering::Relaxed);

        let vp = cam.view_proj();
        let r0_cx = (cam.eye.x / RING0_PITCH_M).floor() as i32 - RING0_HALF_CELLS;
        let r0_cz = (cam.eye.z / RING0_PITCH_M).floor() as i32 - RING0_HALF_CELLS;
        let r1_cx = (cam.eye.x / RING1_PITCH_M).floor() as i32 - RING1_HALF_CELLS;
        let r1_cz = (cam.eye.z / RING1_PITCH_M).floor() as i32 - RING1_HALF_CELLS;

        let p = LbParams {
            planes: frustum_planes(vp).map(|v| v.to_array()),
            cam: [cam.eye.x, cam.eye.y, cam.eye.z, self.tree_count as f32],
            view_proj: vp.to_cols_array_2d(),
            grid_origin: [self.origin_x, self.origin_z, self.chunk_m, self.step_m],
            grid_dims: [self.grid_w, self.grid_h, MAX_VISIBLE, TOTAL_CANDIDATES],
            ring0: [r0_cx as f32, r0_cz as f32, RING0_PITCH_M, RING0_SIDE as f32],
            ring1: [r1_cx as f32, r1_cz as f32, RING1_PITCH_M, RING1_SIDE as f32],
            radii: [R0_FADE_START_M, R0_MAX_M, R1_FADE_START_M, R1_MAX_M],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));

        let f = LbFrame {
            view_proj: vp.to_cols_array_2d(),
            cam_pos: cam.eye.extend(1.0).to_array(),
            sun_dir: [0.0, 1.0, 0.0, 0.0],
            sun_color: [1.0, 1.0, 1.0, 0.0],
            ambient_sky: [0.0; 4],
            probe_info: [0.0; 4],
            copy_step: [0.0; 4],
        };
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&f));
    }

    pub fn encode_pre(&self, enc: &mut wgpu::CommandEncoder) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        enc.copy_buffer_to_buffer(&self.args_template, 0, &self.args, 0, 16);
        if !self.camera_late.load(Ordering::Relaxed) {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lb-cull-plain"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.cull_plain);
            pass.set_bind_group(0, &self.cull_bg, &[]);
            pass.dispatch_workgroups(TOTAL_CANDIDATES.div_ceil(64), 1, 1);
        }
    }

    pub fn cull_camera(&self, pass: &mut wgpu::ComputePass<'_>, hzb_bg: &wgpu::BindGroup) {
        if !self.active.load(Ordering::Relaxed) || !self.camera_late.load(Ordering::Relaxed) {
            return;
        }
        pass.set_pipeline(&self.cull_hzb);
        pass.set_bind_group(0, &self.cull_bg, &[]);
        pass.set_bind_group(1, hzb_bg, &[]);
        pass.dispatch_workgroups(TOTAL_CANDIDATES.div_ceil(64), 1, 1);
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) -> bool {
        if !self.active.load(Ordering::Relaxed) {
            return false;
        }
        pass.set_pipeline(&self.draw_pipe);
        pass.set_bind_group(0, &self.draw_bg, &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &self.data_bg, &[]);
        pass.draw_indirect(&self.args, 0);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
        (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
    }

    fn make_grid(x0: f32, z0: f32, step: f32, y_fn: impl Fn(f32, f32) -> f32, col: u32) -> Vec<Vertex> {
        let mut out = Vec::with_capacity(CHUNK_VERTS);
        for z in 0..CHUNK_SIDE {
            for x in 0..CHUNK_SIDE {
                let wx = x0 + x as f32 * step;
                let wz = z0 + z as f32 * step;
                out.push(Vertex {
                    pos: [wx, y_fn(wx, wz), wz],
                    normal: eo_assets::glb::pack_normal(glam::Vec3::Y),
                    color: col,
                });
            }
        }
        out
    }

    #[test]
    fn lawn_weight_matches_turf_classifier() {
        let lawn = vertex_lawn_weight(pack_rgba(82, 118, 60, 255), 30.0);
        assert!(lawn > 0.9, "expected strong lawn weight, got {lawn}");
        assert_eq!(vertex_lawn_weight(pack_rgba(128, 128, 124, 255), 30.0), 0.0);
        assert_eq!(vertex_lawn_weight(pack_rgba(82, 118, 60, 200), 30.0), 0.0);
        assert_eq!(vertex_lawn_weight(pack_rgba(82, 118, 60, 255), -0.5), 0.0);
    }

    #[test]
    fn extracts_8m_and_2m_relief_and_excludes_hardscape() {
        let grass_col = pack_rgba(84, 120, 62, 255);
        let mut verts = make_grid(0.0, 0.0, 8.0, |_, _| 20.0, grass_col);
        let tile_obj = GpuObject::new(ObjectKind::Terrain, [0.0, 20.0, 0.0], [256.0, 20.0, 256.0], 0, 0, 0);

        let patch_base = verts.len() as i32;
        verts.extend(make_grid(
            0.0,
            0.0,
            2.0,
            |x, z| 20.0 + 1.5 * (-((x - 32.0).powi(2) + (z - 32.0).powi(2)) / 200.0).exp(),
            grass_col,
        ));
        let patch_obj = GpuObject::new(ObjectKind::Terrain, [0.0, 20.0, 0.0], [64.0, 21.5, 64.0], 0, 0, patch_base);

        let walk_base = verts.len() as i32;
        let wcol = pack_rgba(180, 178, 170, 255);
        verts.push(Vertex { pos: [10.0, 20.08, 10.0], normal: 0, color: wcol });
        verts.push(Vertex { pos: [14.0, 20.08, 10.0], normal: 0, color: wcol });
        verts.push(Vertex { pos: [14.0, 20.08, 50.0], normal: 0, color: wcol });
        verts.push(Vertex { pos: [10.0, 20.08, 50.0], normal: 0, color: wcol });

        let bridge_base = verts.len() as i32;
        verts.push(Vertex { pos: [40.0, 45.0, 10.0], normal: 0, color: wcol });
        verts.push(Vertex { pos: [46.0, 45.0, 10.0], normal: 0, color: wcol });
        verts.push(Vertex { pos: [46.0, 45.0, 50.0], normal: 0, color: wcol });
        verts.push(Vertex { pos: [40.0, 45.0, 50.0], normal: 0, color: wcol });

        let indices = vec![0u32, 1, 2, 0, 2, 3];
        let walk_obj = GpuObject::new(ObjectKind::Street, [10.0, 20.0, 10.0], [14.0, 20.1, 50.0], 0, 6, walk_base);
        let bridge_obj = GpuObject::new(ObjectKind::Landmark, [40.0, 45.0, 10.0], [46.0, 45.5, 50.0], 0, 6, bridge_base);

        let objects = [tile_obj, patch_obj, walk_obj, bridge_obj];
        let data = LawnBladesData::from_scene(&objects, &verts, &indices).expect("lawn data");
        assert_eq!(data.chunk_count, 16);
        assert!((data.chunk_m - 64.0).abs() < 1e-3);
        assert!((data.step_m - 2.0).abs() < 1e-3);
        assert!(data.has_lawn_near(32.0, 32.0));
        assert!(!data.has_lawn_near(500.0, 500.0));

        let c0 = data.grid[0] as usize;
        let peak_y = data.verts[c0 * CHUNK_VERTS + 16 * CHUNK_SIDE + 16].y;
        assert!((peak_y - 21.5).abs() < 1e-3, "expected 2 m relief peak 21.5, got {peak_y}");

        let mask_scale = MASK_SIDE as f32 / data.chunk_m;
        let is_masked = |wx: f32, wz: f32| -> bool {
            let mx = (wx * mask_scale).floor() as usize;
            let mz = (wz * mask_scale).floor() as usize;
            let bit = mz * MASK_SIDE + mx;
            (data.mask[c0 * MASK_WORDS + (bit >> 5)] & (1u32 << (bit & 31))) != 0
        };
        assert!(is_masked(12.0, 30.0), "walkway center must be masked");
        assert!(!is_masked(25.0, 30.0), "open lawn must not be masked");
        assert!(!is_masked(43.0, 30.0), "elevated +25 m bridge must not mask lawn beneath it");
    }

    #[test]
    fn extracts_scaled_125x_10m_and_2_5m_terrain() {
        let grass_col = pack_rgba(84, 120, 62, 255);
        let mut verts = make_grid(-1000.0, 2400.0, 10.0, |_, _| 40.0, grass_col);
        let tile_obj = GpuObject::new(ObjectKind::Terrain, [-1000.0, 40.0, 2400.0], [-680.0, 40.0, 2720.0], 0, 0, 0);

        let patch_base = verts.len() as i32;
        verts.extend(make_grid(-1000.0, 2400.0, 2.5, |_, _| 42.25, grass_col));
        let patch_obj = GpuObject::new(ObjectKind::Terrain, [-1000.0, 42.25, 2400.0], [-920.0, 42.25, 2480.0], 0, 0, patch_base);

        let data = LawnBladesData::from_scene(&[tile_obj, patch_obj], &verts, &[]).expect("1.25x lawn data");
        assert_eq!(data.chunk_count, 16);
        assert!((data.chunk_m - 80.0).abs() < 1e-3, "expected 80 m chunks, got {}", data.chunk_m);
        assert!((data.step_m - 2.5).abs() < 1e-3, "expected 2.5 m step, got {}", data.step_m);
        assert!(data.has_lawn_near(-858.0, 2724.0), "Dolores Park hero camera must see lawn chunks");
        let c0 = data.grid[0] as usize;
        assert!((data.verts[c0 * CHUNK_VERTS + 16 * CHUNK_SIDE + 16].y - 42.25).abs() < 1e-3);
    }

    #[test]
    fn street_pack_raises_ground_overlay_and_masks_sidewalk() {
        let grass_col = pack_rgba(84, 120, 62, 255);
        let verts = make_grid(0.0, 0.0, 10.0, |_, _| 30.0, grass_col);
        let tile = GpuObject::new(ObjectKind::Terrain, [0.0, 30.0, 0.0], [320.0, 30.0, 320.0], 0, 0, 0);
        let mut data = LawnBladesData::from_scene(&[tile], &verts, &[]).expect("lawn data");

        // Streamed street pack with a raised ground_overlay (+0.45 m) across x=[10, 40], z=[10, 40]
        // and a sidewalk strip across x=[50, 56], z=[10, 40] at y=30.15 m.
        let n_up = eo_assets::glb::pack_normal(glam::Vec3::Y);
        let pverts = vec![
            // ground_overlay quad (0..4)
            Vertex { pos: [10.0, 30.45, 10.0], normal: n_up, color: grass_col },
            Vertex { pos: [40.0, 30.45, 10.0], normal: n_up, color: grass_col },
            Vertex { pos: [40.0, 30.45, 40.0], normal: n_up, color: grass_col },
            Vertex { pos: [10.0, 30.45, 40.0], normal: n_up, color: grass_col },
            // sidewalk quad (4..8)
            Vertex { pos: [50.0, 30.15, 10.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
            Vertex { pos: [56.0, 30.15, 10.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
            Vertex { pos: [56.0, 30.15, 40.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
            Vertex { pos: [50.0, 30.15, 40.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
        ];
        let ground_idx = [0u32, 1, 2, 0, 2, 3];
        let street_idx = [4u32, 5, 6, 4, 6, 7];
        let (dv, dm) = data.apply_street_pack_cpu([10.0, 30.0, 10.0], [56.0, 30.5, 40.0], &pverts, &ground_idx, &street_idx);
        assert_eq!(dv, vec![0], "chunk 0 height must update from ground_overlay");
        assert_eq!(dm, vec![0], "chunk 0 mask must update from sidewalk");

        let c0 = data.grid[0] as usize;
        // Vertex (10, 10) = (25.0 m, 25.0 m) lies inside the raised ground_overlay -> 30.45 m.
        let lifted = data.verts[c0 * CHUNK_VERTS + 10 * CHUNK_SIDE + 10].y;
        assert!((lifted - 30.45).abs() < 1e-3, "expected lifted height 30.45, got {lifted}");
        // Sidewalk center (53.0 m, 25.0 m) must be masked; open overlay (25.0 m, 25.0 m) must remain open.
        let mask_scale = MASK_SIDE as f32 / data.chunk_m;
        let is_masked = |wx: f32, wz: f32| -> bool {
            let mx = (wx * mask_scale).floor() as usize;
            let mz = (wz * mask_scale).floor() as usize;
            let bit = mz * MASK_SIDE + mx;
            (data.mask[c0 * MASK_WORDS + (bit >> 5)] & (1u32 << (bit & 31))) != 0
        };
        assert!(is_masked(53.0, 25.0), "streamed sidewalk must be masked");
        assert!(!is_masked(25.0, 25.0), "raised ground_overlay lawn must remain unmasked");
    }

    #[test]
    fn handles_out_of_slice_arena_and_empty_objects() {
        let grass_col = pack_rgba(84, 120, 62, 255);
        let verts = make_grid(0.0, 0.0, 10.0, |_, _| 25.0, grass_col);
        let tile = GpuObject::new(ObjectKind::Terrain, [0.0, 25.0, 0.0], [320.0, 25.0, 320.0], 0, 0, 0);
        let streamed_kit = GpuObject::new(ObjectKind::Kit, [10.0, 25.0, 10.0], [30.0, 40.0, 30.0], 78_027_832, 300, 99_999_999);
        let empty = GpuObject::new(ObjectKind::Street, [f32::MAX; 3], [f32::MIN; 3], 0, 6, 0);
        let data = LawnBladesData::from_scene(&[tile, streamed_kit, empty], &verts, &[0, 1, 2, 0, 2, 3]).expect("lawn data");
        assert_eq!(data.chunk_count, 16);
    }

    #[test]
    fn masks_picnic_blanket_tightly_and_stamps_tree_moisture_rings() {
        let grass_col = pack_rgba(84, 120, 62, 255);
        // Cover Dolores Park scaled bbox so Pass D picks up curated palms/trees.
        let sc = eo_data::groundscale::scale() as f32;
        let x0 = (-780.0 * sc / 80.0).floor() * 80.0;
        let z0 = (2000.0 * sc / 80.0).floor() * 80.0;
        let mut verts = make_grid(x0, z0, 10.0, |_, _| 40.0, grass_col);
        let tile = GpuObject::new(ObjectKind::Terrain, [x0, 40.0, z0], [x0 + 320.0, 40.0, z0 + 320.0], 0, 0, 0);

        // Draped 2.2 x 1.8 m picnic blanket at (bx, bz) slightly above terrain (+0.03 m).
        let bx = x0 + 20.0;
        let bz = z0 + 20.0;
        let bbase = verts.len() as i32;
        let bcol = pack_rgba(140, 60, 55, 255);
        verts.push(Vertex { pos: [bx - 1.1, 40.03, bz - 0.9], normal: 0, color: bcol });
        verts.push(Vertex { pos: [bx + 1.1, 40.03, bz - 0.9], normal: 0, color: bcol });
        verts.push(Vertex { pos: [bx + 1.1, 40.03, bz + 0.9], normal: 0, color: bcol });
        verts.push(Vertex { pos: [bx - 1.1, 40.03, bz + 0.9], normal: 0, color: bcol });
        let blanket = GpuObject::new(
            ObjectKind::Landmark,
            [bx - 1.1, 40.0, bz - 0.9],
            [bx + 1.1, 40.06, bz + 0.9],
            0,
            6,
            bbase,
        );
        let idx = [0u32, 1, 2, 0, 2, 3];
        let data = LawnBladesData::from_scene(&[tile, blanket], &verts, &idx).expect("lawn data");
        assert!(!data.trees.is_empty(), "expected curated Dolores Park tree/palm rings");
        assert!(
            data.verts.iter().any(|v| ((v.packed >> 8) & 0xff) > 0),
            "expected non-zero canopy_moist stamped into vertex bits 8..15"
        );

        let c0 = data.grid[0] as usize;
        let mask_scale = MASK_SIDE as f32 / data.chunk_m;
        let is_masked = |wx: f32, wz: f32| -> bool {
            let mx = ((wx - x0) * mask_scale).floor() as usize;
            let mz = ((wz - z0) * mask_scale).floor() as usize;
            let bit = mz * MASK_SIDE + mx;
            (data.mask[c0 * MASK_WORDS + (bit >> 5)] & (1u32 << (bit & 31))) != 0
        };
        assert!(is_masked(bx, bz), "picnic blanket center must be masked");
        assert!(!is_masked(bx + 1.55, bz), "lawn 0.45 m outside blanket edge must remain open for border grass");
    }

    #[test]
    fn wgsl_shaders_parse_and_validate() {
        use wgpu::naga;
        let validate = |label: &str, src: &str| {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        };
        validate("lawn_blades_cull (plain)", &cull_plain_wgsl());
        validate("lawn_blades_cull (hzb)", &cull_hzb_wgsl());

        for (label, features) in [
            ("NONE", crate::look::ShaderFeatures::NONE),
            ("NATURE_TURF", crate::look::ShaderFeatures { nature: crate::look::NATURE_TURF, ..crate::look::ShaderFeatures::NONE }),
            ("ALL + NATURE_ALL", crate::look::ShaderFeatures { nature: crate::look::NATURE_ALL, ..crate::look::ShaderFeatures::ALL }),
        ] {
            crate::look::with_shader_features(features, || validate(&format!("lawn_blades_draw ({label})"), &draw_wgsl()));
        }
    }
}
