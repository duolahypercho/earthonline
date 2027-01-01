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
//!   the instance count in `DrawIndexedIndirectArgs` capped at `MAX_VISIBLE`.
//! - The city pass draws all surviving tufts in one `draw_indexed_indirect` call via
//!   `lawn_blades_draw.wgsl` (procedural 60-index / 4 curved 3-segment blade
//!   vertex pulling, zero vertex buffer, lit by `look_light` with dual-lobe
//!   sunlit chlorophyll translucency & grazing satin sheen).
//!
//! Kill switch: `--no-lawn-blades` (or `--no-turf`) disables the pass cleanly
//! and restores the previous output; default `medium` tier has `NATURE_TURF == 0`
//! so it stays untouched.

#[path = "lawn_blades_pages.rs"]
mod pages;
#[path = "lawn_blades_sward.rs"]
pub mod sward; // (`--turf-sward`) the mown sward over the mapped lawns, and the lawn material's reuse API
#[path = "lawn_blades_cache.rs"]
pub mod cache; // the lawn's chunks on disk (`--no-lawn-blades-cache`)
pub mod depth_first; // (`--lawn-depth-first`) the blades' depth before their colour

use crate::camera::{Camera, frustum_planes};
use crate::look::LookGpu;
use crate::scene::{
    BLEND_BIT, GpuObject, LOD_LANDMARK_FAR, LOD_STREET_COARSE, LOD_STREET_FAR, LOD_STREET_SUPER_COARSE,
    LOD_STREET_SUPER_FAR, ObjectKind, Vertex,
};
use crate::{DEPTH_FORMAT, IDS_FORMAT};
use bytemuck::{Pod, Zeroable};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::time::Instant;
use wgpu::util::DeviceExt;

const CHUNK_SIDE: usize = 33; // 32 fine cells per chunk (8 coarse terrain cells)
const CHUNK_VERTS: usize = CHUNK_SIDE * CHUNK_SIDE; // 1089
const MASK_SIDE: usize = 256; // 256 x 256 bits per chunk (0.25 m at 64 m; 0.3125 m at 80 m)
const MASK_WORDS: usize = (MASK_SIDE * MASK_SIDE) / 32; // 2048
/// High-precision hardscape bitmask under `--lawn-photoreal` (0.125 m at 64 m; 0.156 m at 80 m),
/// eliminating the ~0.35–0.45 m bald turf strip along curbs, retaining walls, sidewalks & walkways.
const LB_PHOTOREAL_MASK_SIDE: usize = 512;
/// Fine `ground_overlay` elevation & grass-flag grid per streamed chunk under `--lawn-photoreal`
/// (256 x 256 = 0.25 m cell at 64 m; prevents sub-2 m sloped curb banks from burying 3D blades).
const LB_OV_SIDE: usize = 256;
const LB_OV_CELLS: usize = LB_OV_SIDE * LB_OV_SIDE;
const LB_OV_HEADER_WORDS: usize = 4; // word 0 = base_y.to_bits(), words 1..3 reserved
const LB_OV_SLOT_WORDS: usize = LB_OV_HEADER_WORDS + LB_OV_CELLS / 2; // 32,772 u32 (16-byte aligned)
const LB_OV_MAX_SLOTS: usize = 512;
/// Coarse vertical-wall / elevated-concrete bitmask per chunk under `--lawn-photoreal` (0.50 m cell)
/// so flush sidewalks/walkways/curbs get overhanging grass clumps while tall retaining walls keep
/// blades tucked cleanly outside the concrete face.
const LB_WALL_SIDE: usize = 128;
const LB_WALL_WORDS: usize = (LB_WALL_SIDE * LB_WALL_SIDE) / 32; // 512

// lawn_vs derives the blade and corner from the original vertex number. Reuse
// a corner only when it has the same meaning for every shape that blade can take.
fn tuft_indices(photoreal: bool) -> [u16; 60] {
    const BLADE: [u16; 15] = [0, 1, 2, 1, 4, 2, 2, 4, 8, 4, 10, 8, 8, 10, 14];
    // The stem ends before a separate head quad. The last triangle collapses
    // on a blossom but must still form the tip on an ordinary blade.
    const FLOWER: [u16; 15] = [0, 1, 2, 1, 4, 2, 6, 7, 8, 7, 10, 8, 12, 13, 14];
    // A fallen leaf uses only the first quad, collapsing the rest to its centre.
    const LEAF: [u16; 15] = [0, 1, 2, 1, 4, 2, 6, 7, 8, 7, 10, 8, 8, 10, 14];
    std::array::from_fn(|i| {
        let (blade, corner) = (i / 15, i % 15);
        let local = match (photoreal, blade) {
            (true, 0 | 1) => FLOWER[corner],
            (true, 2) => LEAF[corner],
            (false, 3) => corner as u16, // the five-petal fan can use every corner
            _ => BLADE[corner],
        };
        blade as u16 * 15 + local
    })
}

const MAX_VISIBLE: u32 = 114_688;
const TUFT_BYTES: u64 = 80; // LbTuft in lawn_blades_shared.wgsl
const MAX_BEND_IMPULSES: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LbBendU {
    meta: [f32; 4],
    impulses: [[f32; 4]; MAX_BEND_IMPULSES],
}

// Dual-ring world-snapped candidate grids around the camera.
pub(crate) const RING0_PITCH_M: f32 = 0.105;
const RING0_HALF_CELLS: i32 = 176; // 352 x 352 = 123,904 candidates (covers +/- 18.48 m)
const RING0_SIDE: u32 = (RING0_HALF_CELLS * 2) as u32;

pub(crate) const RING1_PITCH_M: f32 = 0.26;
const RING1_HALF_CELLS: i32 = 170; // 340 x 340 = 115,600 candidates (covers +/- 44.20 m)
const RING1_SIDE: u32 = (RING1_HALF_CELLS * 2) as u32;

const TOTAL_CANDIDATES: u32 = RING0_SIDE * RING0_SIDE + RING1_SIDE * RING1_SIDE;

pub(crate) const R0_FADE_START_M: f32 = 14.5;
pub(crate) const R0_MAX_M: f32 = 18.2;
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
    pbr_layers: [i32; 4],
}
const _: () = assert!(std::mem::size_of::<LbParams>() == 272);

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
    let min_ny = if eo_landmarks::ground_cover::corridor_grass() {
        0.28
    } else if sward::lawn_photoreal_enabled() {
        0.40
    } else {
        0.65
    };
    let eff_lw = if ny < min_ny { 0.0 } else { lawn_w };
    let sn = |v: f32| -> u32 { ((v / len).clamp(-1.0, 1.0) * 127.0).round() as i8 as u8 as u32 };
    let mo = (moist.clamp(0.0, 1.0) * 255.0).round() as u32;
    let lw = (eff_lw.clamp(0.0, 1.0) * 255.0).round() as u32;
    LbVert { y, packed: sn(n[0]) | (mo << 8) | (sn(n[2]) << 16) | (lw << 24) }
}

/// Pack a fine `ground_overlay` cell into `u16`:
/// bit 0 = valid, bit 1 = grassy terrain triangle, bits 2..15 = signed 14-bit delta from `base_y` in 4 mm steps (`±32.76 m`).
#[inline]
fn pack_ov_cell(valid: bool, grass: bool, y: f32, base_y: f32) -> u16 {
    if !valid {
        return 0;
    }
    let q = ((y - base_y) * 250.0).round().clamp(-8191.0, 8191.0) as i32;
    let q14 = ((q as u32) & 0x3fff) << 2;
    (q14 | 1 | if grass { 2 } else { 0 }) as u16
}

/// Unpack a fine `ground_overlay` cell into `Some((world_y, is_grass))`.
#[inline]
fn unpack_ov_cell(raw: u16, base_y: f32) -> Option<(f32, bool)> {
    if (raw & 1) == 0 {
        return None;
    }
    let q = ((raw as i16) >> 2) as f32;
    Some((base_y + q * 0.004, (raw & 2) != 0))
}

#[inline]
fn read_ov_u16(ov_data: &[u32], slot: u32, ox: usize, oz: usize) -> u16 {
    let cell = oz * LB_OV_SIDE + ox;
    let word = ov_data[slot as usize * LB_OV_SLOT_WORDS + LB_OV_HEADER_WORDS + (cell >> 1)];
    if (cell & 1) == 0 { (word & 0xffff) as u16 } else { (word >> 16) as u16 }
}

#[inline]
fn write_ov_u16(ov_data: &mut [u32], slot: u32, ox: usize, oz: usize, val: u16) {
    let cell = oz * LB_OV_SIDE + ox;
    let idx = slot as usize * LB_OV_SLOT_WORDS + LB_OV_HEADER_WORDS + (cell >> 1);
    if (cell & 1) == 0 {
        ov_data[idx] = (ov_data[idx] & 0xffff_0000) | (val as u32);
    } else {
        ov_data[idx] = (ov_data[idx] & 0x0000_ffff) | ((val as u32) << 16);
    }
}

/// `set_wall_bit` on a mask the hardscape pass's threads share (`build_with` pass C).
#[inline]
fn set_wall_bit_shared(wall_mask: &[AtomicU32], ci: usize, wx: usize, wz: usize) {
    if wall_mask.is_empty() {
        return;
    }
    let bit = wz * LB_WALL_SIDE + wx;
    wall_mask[ci * LB_WALL_WORDS + (bit >> 5)].fetch_or(1u32 << (bit & 31), Ordering::Relaxed);
}

#[allow(clippy::too_many_arguments)]
fn mask_opening_rings(
    rings: &[Vec<[f64; 2]>],
    pad_m: f64,
    origin_x: f32,
    origin_z: f32,
    chunk_m: f32,
    grid_w: u32,
    grid_h: u32,
    grid: &[u32],
    mask_side: usize,
    mask: &mut [u32],
    wall_mask: &mut [u32],
) {
    let mask_words = (mask_side * mask_side) / 32;
    let mask_step = chunk_m / mask_side as f32;
    let wall_scale = (mask_side / LB_WALL_SIDE).max(1);
    let grid_max_x = origin_x + grid_w as f32 * chunk_m;
    let grid_max_z = origin_z + grid_h as f32 * chunk_m;
    for ring in rings {
        if ring.len() < 3 {
            continue;
        }
        let (mut rmin_x, mut rmax_x) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut rmin_z, mut rmax_z) = (f64::INFINITY, f64::NEG_INFINITY);
        for p in ring {
            rmin_x = rmin_x.min(p[0]);
            rmax_x = rmax_x.max(p[0]);
            rmin_z = rmin_z.min(p[1]);
            rmax_z = rmax_z.max(p[1]);
        }
        let min_x = (rmin_x - pad_m) as f32;
        let max_x = (rmax_x + pad_m) as f32;
        let min_z = (rmin_z - pad_m) as f32;
        let max_z = (rmax_z + pad_m) as f32;
        if max_x < origin_x || min_x > grid_max_x || max_z < origin_z || min_z > grid_max_z {
            continue;
        }
        let cx0 = (((min_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
        let cx1 = (((max_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
        let cz0 = (((min_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;
        let cz1 = (((max_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;
        for gz in cz0..=cz1 {
            let cz_world = origin_z + gz as f32 * chunk_m;
            for gx in cx0..=cx1 {
                let ci = grid[(gz * grid_w + gx) as usize];
                if ci == u32::MAX {
                    continue;
                }
                let cx_world = origin_x + gx as f32 * chunk_m;
                let mx0 = (((min_x - cx_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;
                let mx1 = (((max_x - cx_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;
                let mz0 = (((min_z - cz_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;
                let mz1 = (((max_z - cz_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;
                let m_base = ci as usize * mask_words;
                for mz in mz0..=mz1 {
                    let pz = (cz_world + (mz as f32 + 0.5) * mask_step) as f64;
                    for mx in mx0..=mx1 {
                        let px = (cx_world + (mx as f32 + 0.5) * mask_step) as f64;
                        if eo_landmarks::waterfront::point_in_ring(ring, px, pz)
                            || eo_landmarks::waterfront::ring_distance(ring, px, pz) <= pad_m
                        {
                            let bit = mz * mask_side + mx;
                            mask[m_base + (bit >> 5)] |= 1u32 << (bit & 31);
                            if !wall_mask.is_empty() {
                                let wbit = (mz / wall_scale) * LB_WALL_SIDE + (mx / wall_scale);
                                wall_mask[ci as usize * LB_WALL_WORDS + (wbit >> 5)] |= 1u32 << (wbit & 31);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Objects a hardscape thread takes at a time (`build_with` pass C).
const HARDSCAPE_BATCH: usize = 64;
static LAWN_MASK_THREADS: AtomicBool = AtomicBool::new(true);

/// (`--no-lawn-mask-threads`: off, one thread, as before) Rasterize the
/// hardscape into the lawn masks (`build_with` pass C) on every core. The
/// masks are the same bits either way (each is an OR over the triangles);
/// only the renderer's start is shorter (2026-12-08: pass C was about two
/// thirds of a 15.5 s lawn build, on the render thread).
pub fn set_lawn_mask_threads(on: bool) {
    LAWN_MASK_THREADS.store(on, Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    static LAWN_MASK_THREADS_SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `set_lawn_mask_threads` as set (on by default).
pub fn lawn_mask_threads() -> bool {
    #[cfg(test)]
    if let Some(on) = LAWN_MASK_THREADS_SCOPED.with(|s| s.get()) {
        return on;
    }
    LAWN_MASK_THREADS.load(Ordering::Relaxed)
}

/// `body` with `set_lawn_mask_threads(on)` on this thread only.
#[cfg(test)]
fn with_lawn_mask_threads<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = LAWN_MASK_THREADS_SCOPED.with(|s| s.replace(Some(on)));
    let out = body();
    LAWN_MASK_THREADS_SCOPED.with(|s| s.set(old));
    out
}

#[inline]
fn set_wall_bit(wall_mask: &mut [u32], ci: usize, wx: usize, wz: usize) -> bool {
    if wall_mask.is_empty() {
        return false;
    }
    let bit = wz * LB_WALL_SIDE + wx;
    let word_idx = ci * LB_WALL_WORDS + (bit >> 5);
    let bit_mask = 1u32 << (bit & 31);
    if (wall_mask[word_idx] & bit_mask) != 0 {
        return false;
    }
    wall_mask[word_idx] |= bit_mask;
    true
}

/// Sample the exact `ground_overlay` cell `(ov_y, is_grass)` at mask cell `(mx, mz)`.
#[inline]
fn sample_ov_cell(
    ov_slots: &[u32],
    ov_data: &[u32],
    ci: usize,
    mx: usize,
    mz: usize,
    mask_side: usize,
) -> Option<(f32, bool)> {
    if ov_slots.is_empty() || ci >= ov_slots.len() {
        return None;
    }
    let slot = ov_slots[ci];
    if slot == u32::MAX || (slot as usize + 1) * LB_OV_SLOT_WORDS > ov_data.len() {
        return None;
    }
    let base_y = f32::from_bits(ov_data[slot as usize * LB_OV_SLOT_WORDS]);
    let ox = ((mx * LB_OV_SIDE) / mask_side).min(LB_OV_SIDE - 1);
    let oz = ((mz * LB_OV_SIDE) / mask_side).min(LB_OV_SIDE - 1);
    unpack_ov_cell(read_ov_u16(ov_data, slot, ox, oz), base_y)
}

/// Barycentric height of triangle `(a, b, c)` at 2D plan point `(px, pz)`.
/// For near-vertical wall/curb-face quads (`area2 ~ 0`), returns the top edge `max(a.y, b.y, c.y)`.
#[inline]
fn tri_y_at_2d(px: f32, pz: f32, a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let area2 = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]);
    if area2.abs() < 1e-5 {
        return a[1].max(b[1]).max(c[1]);
    }
    let inv = 1.0 / area2;
    let w0 = ((b[0] - px) * (c[2] - pz) - (b[2] - pz) * (c[0] - px)) * inv;
    let w1 = ((c[0] - px) * (a[2] - pz) - (c[2] - pz) * (a[0] - px)) * inv;
    let w2 = 1.0 - w0 - w1;
    let (cw0, cw1, cw2) = (w0.max(0.0), w1.max(0.0), w2.max(0.0));
    let sum = (cw0 + cw1 + cw2).max(1e-5);
    (cw0 * a[1] + cw1 * b[1] + cw2 * c[1]) / sum
}

/// Sample max valid `ground_overlay` height in a 3x3 fine-cell neighborhood (`±0.25 m`) around `(mx, mz)`.
#[inline]
fn sample_ov_near_max_y(
    ov_slots: &[u32],
    ov_data: &[u32],
    ci: usize,
    mx: usize,
    mz: usize,
    mask_side: usize,
) -> Option<f32> {
    if ov_slots.is_empty() || ci >= ov_slots.len() {
        return None;
    }
    let slot = ov_slots[ci];
    if slot == u32::MAX || (slot as usize + 1) * LB_OV_SLOT_WORDS > ov_data.len() {
        return None;
    }
    let base_y = f32::from_bits(ov_data[slot as usize * LB_OV_SLOT_WORDS]);
    let ox = ((mx * LB_OV_SIDE) / mask_side).min(LB_OV_SIDE - 1);
    let oz = ((mz * LB_OV_SIDE) / mask_side).min(LB_OV_SIDE - 1);
    // A slot shares one base height. Signed 16-bit order therefore already
    // orders its valid heights (flags break ties), and invalid cells map to
    // i16::MIN, below the minimum valid code. Decode only the winner.
    let x0 = ox.saturating_sub(1);
    let x1 = (ox + 1).min(LB_OV_SIDE - 1);
    let mut best = i16::MIN;
    for z in [oz.saturating_sub(1), oz, (oz + 1).min(LB_OV_SIDE - 1)] {
        for x in [x0, ox, x1] {
            let raw = read_ov_u16(ov_data, slot, x, z);
            best = best.max(if raw & 1 != 0 { raw as i16 } else { i16::MIN });
        }
    }
    unpack_ov_cell(best as u16, base_y).map(|(y, _)| y)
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
    /// `chunk_count * mask_words` bitmask (1 bit per `chunk_m / mask_side` cell = blocked).
    pub mask: Vec<u32>,
    /// Bitmask side resolution per chunk (`256` default / sward; `512` under `--lawn-photoreal`).
    pub mask_side: usize,
    /// Coarse vertical-wall / elevated-slab bitmask (`chunk_count * LB_WALL_WORDS` when photoreal; empty otherwise).
    pub wall_mask: Vec<u32>,
    /// Per-chunk slot index into `ov_data` (`u32::MAX` = none; empty when not photoreal).
    pub ov_slots: Vec<u32>,
    /// Packed `256 x 256` `ground_overlay` height/grass slots (lazily grown up to `LB_OV_MAX_SLOTS` when photoreal).
    pub ov_data: Vec<u32>,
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
fn closest_point_on_seg_2d(px: f32, pz: f32, ax: f32, az: f32, bx: f32, bz: f32) -> (f32, f32) {
    let abx = bx - ax;
    let abz = bz - az;
    let len2 = abx * abx + abz * abz;
    if len2 <= 1e-10 {
        let dx = px - ax;
        let dz = pz - az;
        return (dx * dx + dz * dz, 0.0);
    }
    let t = (((px - ax) * abx + (pz - az) * abz) / len2).clamp(0.0, 1.0);
    let dx = px - (ax + t * abx);
    let dz = pz - (az + t * abz);
    (dx * dx + dz * dz, t)
}

#[inline]
fn dist_point_seg_sq_2d(px: f32, pz: f32, ax: f32, az: f32, bx: f32, bz: f32) -> f32 {
    closest_point_on_seg_2d(px, pz, ax, az, bx, bz).0
}

#[inline]
fn triangle_edge_distance_sq(px: f32, pz: f32, a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    dist_point_seg_sq_2d(px, pz, a[0], a[2], b[0], b[2])
        .min(dist_point_seg_sq_2d(px, pz, b[0], b[2], c[0], c[2]))
        .min(dist_point_seg_sq_2d(px, pz, c[0], c[2], a[0], a[2]))
}

/// Squared distance for streamed paving. Outside the padded search
/// margin, an infinite result is sufficient to reject the sample.
#[inline]
fn paving_distance_sq(
    px: f32,
    pz: f32,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    margin: f32,
) -> f32 {
    let area2 = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]);
    // Each cross product is signed distance times the length of
    // the edge. On its outside this bounds distance to the entire
    // footprint, avoiding three segment projections beyond the lip.
    let mut outside = false;
    for (u, v, w) in [(a, b, c), (b, c, a), (c, a, b)] {
        let dx = v[0] - u[0];
        let dz = v[2] - u[2];
        let s = dx * (pz - u[2]) - dz * (px - u[0]);
        let beyond = if area2 > 0. { s < 0. } else { s > 0. };
        if beyond {
            outside = true;
            if s * s > (dx * dx + dz * dz) * margin * margin {
                // Nearly collinear vertices can round to different windings.
                // Reject only if the third vertex lies on the other side.
                let opposite = dx * (w[2] - u[2]) - dz * (w[0] - u[0]);
                if s * opposite <= 0. {
                    return f32::INFINITY;
                }
            }
        }
    }
    if !outside && area2.abs() > 1e-6 {
        return 0.;
    }
    triangle_edge_distance_sq(px, pz, a, b, c)
}

/// Squared distance to the footprint, including zero-area vertical walls and curbs.
#[inline]
fn point_tri_dist_sq_2d(px: f32, pz: f32, a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let c1 = (b[0] - a[0]) * (pz - a[2]) - (b[2] - a[2]) * (px - a[0]);
    let c2 = (c[0] - b[0]) * (pz - b[2]) - (c[2] - b[2]) * (px - b[0]);
    let c3 = (a[0] - c[0]) * (pz - c[2]) - (a[2] - c[2]) * (px - c[0]);
    let area2 = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]);
    if area2.abs() > 1e-6 {
        let has_neg = (c1 < 0.0) || (c2 < 0.0) || (c3 < 0.0);
        let has_pos = (c1 > 0.0) || (c2 > 0.0) || (c3 > 0.0);
        if !(has_neg && has_pos) {
            return 0.0;
        }
    }
    triangle_edge_distance_sq(px, pz, a, b, c)
}

#[inline]
fn point_in_or_near_tri_2d(px: f32, pz: f32, a: [f32; 3], b: [f32; 3], c: [f32; 3], margin_sq: f32) -> bool {
    point_tri_dist_sq_2d(px, pz, a, b, c) <= margin_sq
}

/// A conservative X interval for the intersection with a horizontal mask row.
/// Clip each edge to a band around the row, then include the paving margin
/// in X as well. One extra cell guards against rounding in world coordinates.
/// The exact footprint and height tests still decide each candidate bit.
#[inline]
fn paving_span(
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    pz: f32,
    origin_x: f32,
    step: f32,
    margin: f32,
    bounds: std::ops::RangeInclusive<usize>,
) -> std::ops::RangeInclusive<usize> {
    let (&start, &end) = (bounds.start(), bounds.end());
    // Short rows are cheaper to test directly.
    if end.saturating_sub(start) < 16 {
        return bounds;
    }
    let pad = margin + step;
    let mut left = f32::INFINITY;
    let mut right = f32::NEG_INFINITY;
    for (p, q) in [(a, b), (b, c), (c, a)] {
        let (p, q) = if p[2] <= q[2] { (p, q) } else { (q, p) };
        if q[2] < pz - pad || p[2] > pz + pad {
            continue;
        }
        let (mut x0, mut x1) = (p[0], q[0]);
        let dz = q[2] - p[2];
        if dz > step {
            let dx = q[0] - p[0];
            x0 = p[0] + dx * ((pz - pad - p[2]) / dz).clamp(0.0, 1.0);
            x1 = p[0] + dx * ((pz + pad - p[2]) / dz).clamp(0.0, 1.0);
        }
        left = left.min(x0.min(x1));
        right = right.max(x0.max(x1));
    }
    let lo = ((left - pad - origin_x) / step).floor() as usize;
    let hi = ((right + pad - origin_x) / step).floor() as usize;
    start.max(lo)..=end.min(hi)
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

#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct StreetPackDirty {
    verts: Vec<u32>,
    mask: Vec<u32>,
    wall: Vec<u32>,
    ov_slots: Vec<u32>,
    ov_data_slots: Vec<u32>,
}

/// A temporary tile for chunks with curb skirts. The mask pass samples
/// the maximum lip height within one overlay cell at every candidate
/// pixel. Scatter that maximum from the much sparser skirt samples.
struct SkirtHeights(Vec<f32>);

impl Default for SkirtHeights {
    fn default() -> Self {
        Self(vec![f32::NEG_INFINITY; LB_OV_CELLS])
    }
}

impl SkirtHeights {
    fn record(&mut self, x: usize, z: usize, y: f32) {
        for oz in z.saturating_sub(1)..=(z + 1).min(LB_OV_SIDE - 1) {
            for ox in x.saturating_sub(1)..=(x + 1).min(LB_OV_SIDE - 1) {
                let top = &mut self.0[oz * LB_OV_SIDE + ox];
                *top = top.max(y);
            }
        }
    }

    fn near(&self, x: usize, z: usize) -> f32 {
        self.0[z * LB_OV_SIDE + x]
    }
}

/// The streamed ground, regular paving and at-grade steps share a vertex
/// buffer. Steps also count when the paving itself uses a plain material.
#[derive(Clone, Copy)]
pub struct LawnPaving<'a> {
    pub ground: &'a [u32],
    pub street: &'a [u32],
    pub steps: &'a [u32],
}

/// Update `verts` heights/normals from streamed `ground_overlay` triangles (plus fine 0.25 m
/// overlay height/grass slots under `--lawn-photoreal`) and set `mask` / `wall_mask` bits from
/// streamed `Street` paving triangles.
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
    wall_mask: &mut [u32],
    ov_slots: &mut [u32],
    ov_data: &mut Vec<u32>,
    mask_side: usize,
    photoreal: bool,
    pack_min: [f32; 3],
    pack_max: [f32; 3],
    verts: &[Vertex],
    ground_indices: &[u32],
    street_indices: &[u32],
    stair_indices: &[u32],
) -> StreetPackDirty {
    let mut dirty_verts: HashSet<u32> = HashSet::new();
    let mut dirty_mask: HashSet<u32> = HashSet::new();
    let mut dirty_wall: HashSet<u32> = HashSet::new();
    let mut dirty_ov_slots: HashSet<u32> = HashSet::new();
    let mut dirty_ov_data_slots: HashSet<u32> = HashSet::new();

    if !pack_min[0].is_finite() || !pack_max[0].is_finite() || !pack_min[2].is_finite() || !pack_max[2].is_finite() {
        return StreetPackDirty { verts: vec![], mask: vec![], wall: vec![], ov_slots: vec![], ov_data_slots: vec![] };
    }
    let grid_max_x = origin_x + grid_w as f32 * chunk_m;
    let grid_max_z = origin_z + grid_h as f32 * chunk_m;
    let pad = 0.5f32;
    if pack_max[0] + pad < origin_x || pack_min[0] - pad > grid_max_x || pack_max[2] + pad < origin_z || pack_min[2] - pad > grid_max_z {
        return StreetPackDirty { verts: vec![], mask: vec![], wall: vec![], ov_slots: vec![], ov_data_slots: vec![] };
    }

    let ov_enabled = photoreal && !ov_slots.is_empty();
    let ov_step = chunk_m / LB_OV_SIDE as f32;
    let ov_pad = 0.08f32;
    let ov_pad_sq = ov_pad * ov_pad;
    let corridor_grass = eo_landmarks::ground_cover::corridor_grass();
    let park_cover = if corridor_grass { eo_landmarks::ground_cover::installed() } else { None };

    // 1. Lift chunk vertices (and under photoreal, fine 0.25 m `ground_overlay` height/grass slots)
    // from streamed `ground_overlay` terrain triangles so narrow sloped curb shoulders never bury blades.
    // Under photoreal, split flat/sloped lawn triangles (Pass 1a) from near-vertical `Ground` curb-skirt
    // triangles (`face_n[1] < 0.45`, Pass 1b) so curb skirts smoothly ramp grass right up to the paving
    // lip without smearing flat-lawn height or falsely triggering `wall_mask`.
    // Under `--corridor-grass`, tall/steep unpaved hillside `ground_overlay` banks inside Russian Hill
    // & Telegraph Hill (`dy > 0.75` or `face_n[1] >= 0.24`) also enter Pass 1a with `cell_grass = true`
    // so 2–4 m sloped hillside banks lift `ov_y` and never bury 3D grass blades beneath tan/green slopes.
    let v_pad = 0.15f32;
    let mut steep_skirts: Vec<([f32; 3], [f32; 3], [f32; 3], [f32; 3], f32)> = Vec::new();
    for tri in ground_indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if ia >= verts.len() || ib >= verts.len() || ic >= verts.len() {
            continue;
        }
        let va = verts[ia];
        let vb = verts[ib];
        let vc = verts[ic];
        let (a, b, c) = (va.pos, vb.pos, vc.pos);
        let tmin_x = a[0].min(b[0]).min(c[0]) - v_pad;
        let tmax_x = a[0].max(b[0]).max(c[0]) + v_pad;
        let tmin_z = a[2].min(b[2]).min(c[2]) - v_pad;
        let tmax_z = a[2].max(b[2]).max(c[2]) + v_pad;
        if tmax_x < origin_x || tmin_x > grid_max_x || tmax_z < origin_z || tmin_z > grid_max_z {
            continue;
        }
        let face_n = tri_face_normal_up(a, b, c);
        let (la, lb_w, lc) = if photoreal {
            (
                vertex_lawn_weight(va.color, a[1]),
                vertex_lawn_weight(vb.color, b[1]),
                vertex_lawn_weight(vc.color, c[1]),
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        let tri_max_lw = la.max(lb_w).max(lc);
        let tri_cx = (a[0] + b[0] + c[0]) * (1.0 / 3.0);
        let tri_cy = (a[1] + b[1] + c[1]) * (1.0 / 3.0);
        let tri_cz = (a[2] + b[2] + c[2]) * (1.0 / 3.0);
        let in_core_corridor = eo_landmarks::ground_cover::in_corridor_turf_zone(tri_cx as f64, tri_cz as f64);
        let in_city_verge = in_core_corridor
            || eo_landmarks::ground_cover::in_citywide_hillside_verge_zone(tri_cx as f64, tri_cz as f64);
        let corridor_hill_tri = corridor_grass
            && tri_cy > eo_data::SEA_LEVEL_Y as f32 + 0.5
            && in_city_verge
            && (tri_max_lw > 0.04 || face_n[1] < if in_core_corridor { 0.97 } else { 0.92 })
            && !park_cover
                .as_ref()
                .is_some_and(|cov| cov.tone_name_at(tri_cx as f64, tri_cz as f64).is_some_and(|t| t != "grass"));
        let dy = a[1].max(b[1]).max(c[1]) - a[1].min(b[1]).min(c[1]);
        let is_steep_corridor_bank =
            corridor_hill_tri && face_n[1] < 0.45 && ((dy > 0.75 && face_n[1] >= 0.18) || face_n[1] >= 0.24);
        if ov_enabled && face_n[1] < 0.45 {
            if (0.05..=0.75).contains(&dy) {
                steep_skirts.push((
                    a,
                    b,
                    c,
                    face_n,
                    if corridor_hill_tri { tri_max_lw.max(0.85) } else { tri_max_lw },
                ));
            }
            if !is_steep_corridor_bank {
                continue;
            }
        }
        let area2 = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]);
        if area2.abs() < 1e-5 {
            continue;
        }

        let tcx0 = (((tmin_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
        let tcx1 = (((tmax_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
        let tcz0 = (((tmin_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;
        let tcz1 = (((tmax_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;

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
                let v_base = ci as usize * CHUNK_VERTS;
                if lx0 <= lx1 && lz0 <= lz1 {
                    let mut changed = false;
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
                            let old_lw = ((cur.packed >> 24) & 0xff) as f32 / 255.0;
                            let target_lw = if photoreal && (tri_max_lw > 0.04 || corridor_hill_tri) {
                                let base_tri_lw = if corridor_hill_tri {
                                    (bw0 * la + bw1 * lb_w + bw2 * lc).max(0.88)
                                } else {
                                    (bw0 * la + bw1 * lb_w + bw2 * lc).max(tri_max_lw * 0.85).min(0.90)
                                };
                                old_lw.max(base_tri_lw)
                            } else {
                                old_lw
                            };
                            let lw_lift_tol = if corridor_hill_tri { 0.20 } else { 0.06 };
                            if tri_y > cur.y + 0.002 || (photoreal && tri_y >= cur.y - lw_lift_tol && target_lw > old_lw + 0.05) {
                                let old_moist = ((cur.packed >> 8) & 0xff) as f32 / 255.0;
                                let ny_y = cur.y.max(tri_y);
                                let min_tn_y = if corridor_hill_tri {
                                    0.34
                                } else if photoreal && tri_max_lw > 0.04 {
                                    0.45
                                } else {
                                    0.05
                                };
                                let tn = [
                                    bw0 * na[0] + bw1 * nb[0] + bw2 * nc[0],
                                    (bw0 * na[1] + bw1 * nb[1] + bw2 * nc[1]).max(min_tn_y),
                                    bw0 * na[2] + bw1 * nb[2] + bw2 * nc[2],
                                ];
                                chunk_verts[idx] = pack_vert(ny_y, tn, target_lw, old_moist);
                                changed = true;
                            }
                        }
                    }
                    if changed {
                        dirty_verts.insert(ci);
                    }
                }

                // Fine 0.25 m `ground_overlay` height & grass rasterization under `--lawn-photoreal`.
                if ov_enabled && (ci as usize) < ov_slots.len() {
                    let tri_ov_pad = if is_steep_corridor_bank { 0.01f32 } else { ov_pad };
                    let tri_ov_pad_sq = if is_steep_corridor_bank { tri_ov_pad * tri_ov_pad } else { ov_pad_sq };
                    let ox_min_w = a[0].min(b[0]).min(c[0]) - tri_ov_pad;
                    let ox_max_w = a[0].max(b[0]).max(c[0]) + tri_ov_pad;
                    let oz_min_w = a[2].min(b[2]).min(c[2]) - tri_ov_pad;
                    let oz_max_w = a[2].max(b[2]).max(c[2]) + tri_ov_pad;
                    let ox0 = (((ox_min_w - cx_world) / ov_step).floor() as i32).clamp(0, LB_OV_SIDE as i32 - 1) as usize;
                    let ox1 = (((ox_max_w - cx_world) / ov_step).floor() as i32).clamp(0, LB_OV_SIDE as i32 - 1) as usize;
                    let oz0 = (((oz_min_w - cz_world) / ov_step).floor() as i32).clamp(0, LB_OV_SIDE as i32 - 1) as usize;
                    let oz1 = (((oz_max_w - cz_world) / ov_step).floor() as i32).clamp(0, LB_OV_SIDE as i32 - 1) as usize;
                    if ox0 <= ox1 && oz0 <= oz1 {
                        let mut slot = ov_slots[ci as usize];
                        if slot == u32::MAX {
                            let used = ov_data.len() / LB_OV_SLOT_WORDS;
                            if used < LB_OV_MAX_SLOTS {
                                slot = used as u32;
                                let base_y = if corridor_grass {
                                    let mut min_y = f32::INFINITY;
                                    let mut max_y = f32::NEG_INFINITY;
                                    for v in &chunk_verts[v_base..v_base + CHUNK_VERTS] {
                                        min_y = min_y.min(v.y);
                                        max_y = max_y.max(v.y);
                                    }
                                    0.5 * (min_y + max_y)
                                } else {
                                    let mut sum_y = 0.0f64;
                                    for v in &chunk_verts[v_base..v_base + CHUNK_VERTS] {
                                        sum_y += v.y as f64;
                                    }
                                    (sum_y / CHUNK_VERTS as f64) as f32
                                };
                                let start = ov_data.len();
                                ov_data.resize(start + LB_OV_SLOT_WORDS, 0);
                                ov_data[start] = base_y.to_bits();
                                ov_slots[ci as usize] = slot;
                                dirty_ov_slots.insert(ci);
                                dirty_ov_data_slots.insert(slot);
                            }
                        }
                        if slot != u32::MAX {
                            let base_y = f32::from_bits(ov_data[slot as usize * LB_OV_SLOT_WORDS]);
                            let mut changed = false;
                            for oz in oz0..=oz1 {
                                let pz = cz_world + (oz as f32 + 0.5) * ov_step;
                                for ox in paving_span(a, b, c, pz, cx_world, ov_step, tri_ov_pad, ox0..=ox1) {
                                    let px = cx_world + (ox as f32 + 0.5) * ov_step;
                                    let w0 = ((b[0] - px) * (c[2] - pz) - (b[2] - pz) * (c[0] - px)) * inv_area2;
                                    let w1 = ((c[0] - px) * (a[2] - pz) - (c[2] - pz) * (a[0] - px)) * inv_area2;
                                    let w2 = 1.0 - w0 - w1;
                                    if (w0 < 0.0 || w1 < 0.0 || w2 < 0.0) && !point_in_or_near_tri_2d(px, pz, a, b, c, tri_ov_pad_sq) {
                                        continue;
                                    }
                                    let (cw0, cw1, cw2) = (w0.max(0.0), w1.max(0.0), w2.max(0.0));
                                    let sum = (cw0 + cw1 + cw2).max(1e-5);
                                    let (bw0, bw1, bw2) = (cw0 / sum, cw1 / sum, cw2 / sum);
                                    let tri_y = bw0 * a[1] + bw1 * b[1] + bw2 * c[1];
                                    let cell_grass = (bw0 * la + bw1 * lb_w + bw2 * lc) > 0.02 || tri_max_lw > 0.08 || corridor_hill_tri;
                                    let old_raw = read_ov_u16(ov_data, slot, ox, oz);
                                    let update = match unpack_ov_cell(old_raw, base_y) {
                                        None => Some((tri_y, cell_grass)),
                                        Some((oy, og)) => {
                                            if tri_y > oy + 0.002 {
                                                Some((tri_y, cell_grass || (og && tri_y - oy < 0.04)))
                                            } else if (tri_y - oy).abs() <= 0.006 && cell_grass && !og {
                                                Some((oy.max(tri_y), true))
                                            } else {
                                                None
                                            }
                                        }
                                    };
                                    if let Some((ny_val, ng_val)) = update {
                                        write_ov_u16(ov_data, slot, ox, oz, pack_ov_cell(true, ng_val, ny_val, base_y));
                                        changed = true;
                                    }
                                }
                            }
                            if changed {
                                dirty_ov_data_slots.insert(slot);
                            }
                        }
                    }
                }
            }
        }
    }

    // Pass 1b (photoreal only): steep `Ground` curb-skirt triangles (`face_n[1] < 0.45`).
    // Record their curb-lip top height (`skirt_top`) so adjacent flush curbs/sidewalks are never
    // falsely classified as vertical retaining walls in `wall_mask`, and smoothly ramp the outer
    // 0.44 m earth-bank strip into `ov_data` right up to the paving lip so 3D grass carpets the
    // full curb slope and arches cleanly over flush concrete edges without burying or floating.
    let mut skirt_top: HashMap<u32, SkirtHeights> = HashMap::new();
    if ov_enabled && !steep_skirts.is_empty() {
        let ramp_r = 0.46f32;
        let pave_reach = 1.05f32;
        let query_lawn_at = |wx: f32, wz: f32, ov_slots: &[u32], ov_data: &[u32]| -> (f32, bool) {
            let gxi = ((wx - origin_x) / chunk_m).floor() as i32;
            let gzi = ((wz - origin_z) / chunk_m).floor() as i32;
            if gxi < 0 || gzi < 0 || gxi as u32 >= grid_w || gzi as u32 >= grid_h {
                return (0.0, false);
            }
            let ci = grid[(gzi as u32 * grid_w + gxi as u32) as usize];
            if ci == u32::MAX {
                return (0.0, false);
            }
            let lx_w = wx - (origin_x + gxi as f32 * chunk_m);
            let lz_w = wz - (origin_z + gzi as f32 * chunk_m);
            let gx_v = ((lx_w / step_m).floor() as usize).min(CHUNK_SIDE - 2);
            let gz_v = ((lz_w / step_m).floor() as usize).min(CHUNK_SIDE - 2);
            let u = (lx_w / step_m - gx_v as f32).clamp(0.0, 1.0);
            let v = (lz_w / step_m - gz_v as f32).clamp(0.0, 1.0);
            let vb = ci as usize * CHUNK_VERTS + gz_v * CHUNK_SIDE + gx_v;
            let v00 = chunk_verts[vb];
            let v10 = chunk_verts[vb + 1];
            let v01 = chunk_verts[vb + CHUNK_SIDE];
            let v11 = chunk_verts[vb + CHUNK_SIDE + 1];
            let vy = cell_tri(v00.y, v10.y, v01.y, v11.y, u, v);
            let lw = cell_tri(
                ((v00.packed >> 24) & 0xff) as f32 / 255.0,
                ((v10.packed >> 24) & 0xff) as f32 / 255.0,
                ((v01.packed >> 24) & 0xff) as f32 / 255.0,
                ((v11.packed >> 24) & 0xff) as f32 / 255.0,
                u,
                v,
            );
            let ox = ((lx_w / ov_step).floor() as i32).clamp(0, LB_OV_SIDE as i32 - 1) as usize;
            let oz = ((lz_w / ov_step).floor() as i32).clamp(0, LB_OV_SIDE as i32 - 1) as usize;
            let slot = ov_slots[ci as usize];
            if slot != u32::MAX && (slot as usize + 1) * LB_OV_SLOT_WORDS <= ov_data.len() {
                let base_y = f32::from_bits(ov_data[slot as usize * LB_OV_SLOT_WORDS]);
                if let Some((oy, og)) = unpack_ov_cell(read_ov_u16(ov_data, slot, ox, oz), base_y) {
                    return (vy.max(oy), og || lw > 0.14);
                }
            }
            (vy, lw > 0.14)
        };

        for (a, b, c, face_n, tri_max_lw) in steep_skirts {
            // Slope-invariant top-lip edge selection: works on steep San Francisco streets where
            // the two high curb-lip vertices differ in elevation along the street grade.
            let edges = [(a, b, c), (b, c, a), (c, a, b)];
            let mut best_edge: Option<([f32; 3], [f32; 3], [f32; 3], f32)> = None;
            for (u, v, w) in edges {
                let edx = v[0] - u[0];
                let edz = v[2] - u[2];
                let elen2 = edx * edx + edz * edz;
                if elen2 < 0.04 * 0.04 {
                    continue;
                }
                let t_w = (((w[0] - u[0]) * edx + (w[2] - u[2]) * edz) / elen2).clamp(0.0, 1.0);
                let y_line = u[1] + t_w * (v[1] - u[1]);
                let drop = y_line - w[1];
                if drop >= 0.04 {
                    if best_edge.is_none_or(|b_e| drop > b_e.3) {
                        best_edge = Some((u, v, w, drop));
                    }
                }
            }
            let (top_a, top_b, v_lo) = match best_edge {
                Some((u, v, w, _)) => (u, v, w),
                None => {
                    let mut pts = [a, b, c];
                    pts.sort_by(|u, v| v[1].total_cmp(&u[1]));
                    (pts[0], pts[0], pts[2])
                }
            };
            let top_mid = [0.5 * (top_a[0] + top_b[0]), 0.5 * (top_a[1] + top_b[1]), 0.5 * (top_a[2] + top_b[2])];
            let to_low = [v_lo[0] - top_mid[0], v_lo[2] - top_mid[2]];
            let to_low_len = (to_low[0] * to_low[0] + to_low[1] * to_low[1]).sqrt();
            let h_len = (face_n[0] * face_n[0] + face_n[2] * face_n[2]).sqrt();
            let mut lawn_dir = if h_len > 1e-4 {
                [face_n[0] / h_len, face_n[2] / h_len]
            } else if to_low_len > 1e-4 {
                [to_low[0] / to_low_len, to_low[1] / to_low_len]
            } else {
                continue;
            };
            if to_low_len > 1e-4 && (to_low[0] * lawn_dir[0] + to_low[1] * lawn_dir[1]) < 0.0 {
                lawn_dir = [-lawn_dir[0], -lawn_dir[1]];
            }
            let seg_dx = top_b[0] - top_a[0];
            let seg_dz = top_b[2] - top_a[2];
            let seg_len = (seg_dx * seg_dx + seg_dz * seg_dz).sqrt();
            let seg_dir = if seg_len > 1e-4 { [seg_dx / seg_len, seg_dz / seg_len] } else { [-lawn_dir[1], lawn_dir[0]] };

            let (_, g_near) = query_lawn_at(top_mid[0] + lawn_dir[0] * 0.38, top_mid[2] + lawn_dir[1] * 0.38, ov_slots, ov_data);
            let (_, g_mid) = query_lawn_at(top_mid[0] + lawn_dir[0] * 0.85, top_mid[2] + lawn_dir[1] * 0.85, ov_slots, ov_data);
            let (_, g_far) = query_lawn_at(top_mid[0] + lawn_dir[0] * 1.45, top_mid[2] + lawn_dir[1] * 1.45, ov_slots, ov_data);
            let skirt_is_grass = tri_max_lw > 0.02 || g_near || g_mid || g_far;

            // A curb-top sample projects at most end_reach along the edge.
            // Its perpendicular component is bounded by solving the signed
            // lawn offset for that component. When the axes nearly coincide,
            // keep the entire box. The ramp itself is inside the same band.
            let end_reach = 0.28;
            let cross = (seg_dir[0] * lawn_dir[1] - seg_dir[1] * lawn_dir[0]).abs();
            let reach = (cross > 0.5).then(|| end_reach + (pave_reach + end_reach) / cross);
            let pad_w = pave_reach + 0.15;
            let bmin_x = top_a[0].min(top_b[0]) - pad_w;
            let bmax_x = top_a[0].max(top_b[0]) + pad_w;
            let bmin_z = top_a[2].min(top_b[2]) - pad_w;
            let bmax_z = top_a[2].max(top_b[2]) + pad_w;
            if bmax_x < origin_x || bmin_x > grid_max_x || bmax_z < origin_z || bmin_z > grid_max_z {
                continue;
            }
            let scx0 = (((bmin_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
            let scx1 = (((bmax_x - origin_x) / chunk_m).floor() as i32).clamp(0, grid_w as i32 - 1) as u32;
            let scz0 = (((bmin_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;
            let scz1 = (((bmax_z - origin_z) / chunk_m).floor() as i32).clamp(0, grid_h as i32 - 1) as u32;

            for gz in scz0..=scz1 {
                let cz_world = origin_z + gz as f32 * chunk_m;
                for gx in scx0..=scx1 {
                    let ci = grid[(gz * grid_w + gx) as usize];
                    if ci == u32::MAX || (ci as usize) >= ov_slots.len() {
                        continue;
                    }
                    let cx_world = origin_x + gx as f32 * chunk_m;
                    let v_base = ci as usize * CHUNK_VERTS;
                    let ox0 = (((bmin_x - cx_world) / ov_step).floor() as i32).clamp(0, LB_OV_SIDE as i32 - 1) as usize;
                    let ox1 = (((bmax_x - cx_world) / ov_step).floor() as i32).clamp(0, LB_OV_SIDE as i32 - 1) as usize;
                    let oz0 = (((bmin_z - cz_world) / ov_step).floor() as i32).clamp(0, LB_OV_SIDE as i32 - 1) as usize;
                    let oz1 = (((bmax_z - cz_world) / ov_step).floor() as i32).clamp(0, LB_OV_SIDE as i32 - 1) as usize;
                    if ox0 > ox1 || oz0 > oz1 {
                        continue;
                    }
                    let mut slot = ov_slots[ci as usize];
                    if skirt_is_grass && slot == u32::MAX {
                        let used = ov_data.len() / LB_OV_SLOT_WORDS;
                        if used < LB_OV_MAX_SLOTS {
                            slot = used as u32;
                            let base_y = if corridor_grass {
                                let mut min_y = f32::INFINITY;
                                let mut max_y = f32::NEG_INFINITY;
                                for v in &chunk_verts[v_base..v_base + CHUNK_VERTS] {
                                    min_y = min_y.min(v.y);
                                    max_y = max_y.max(v.y);
                                }
                                0.5 * (min_y + max_y)
                            } else {
                                let mut sum_y = 0.0f64;
                                for v in &chunk_verts[v_base..v_base + CHUNK_VERTS] {
                                    sum_y += v.y as f64;
                                }
                                (sum_y / CHUNK_VERTS as f64) as f32
                            };
                            let start = ov_data.len();
                            ov_data.resize(start + LB_OV_SLOT_WORDS, 0);
                            ov_data[start] = base_y.to_bits();
                            ov_slots[ci as usize] = slot;
                            dirty_ov_slots.insert(ci);
                            dirty_ov_data_slots.insert(slot);
                        }
                    }
                    let base_y = if slot != u32::MAX {
                        f32::from_bits(ov_data[slot as usize * LB_OV_SLOT_WORDS])
                    } else {
                        0.0
                    };
                    let tops = skirt_top.entry(ci).or_default();
                    let mut changed = false;
                    for oz in oz0..=oz1 {
                        let pz = cz_world + (oz as f32 + 0.5) * ov_step;
                        let span = reach.map_or(ox0..=ox1, |pad| {
                            paving_span(top_a, top_b, top_a, pz, cx_world, ov_step, pad, ox0..=ox1)
                        });
                        for ox in span {
                            let px = cx_world + (ox as f32 + 0.5) * ov_step;
                            let (d2, seg_t) = closest_point_on_seg_2d(px, pz, top_a[0], top_a[2], top_b[0], top_b[2]);
                            let cx_seg = top_a[0] + seg_t * seg_dx;
                            let cz_seg = top_a[2] + seg_t * seg_dz;
                            let rx = px - cx_seg;
                            let rz = pz - cz_seg;
                            let signed_in = rx * lawn_dir[0] + rz * lawn_dir[1];
                            let along_off = (rx * seg_dir[0] + rz * seg_dir[1]).abs();
                            let y_top = top_a[1] + seg_t * (top_b[1] - top_a[1]);

                            // Record `skirt_top` up to `1.05 m` into the adjacent paving (and `0.35 m` into lawn)
                            // so flush/banked street edges bordering a `Ground` skirt never pollute `wall_mask`.
                            if signed_in >= -pave_reach && signed_in <= 0.35 && along_off <= end_reach {
                                tops.record(ox, oz, y_top);
                            }

                            if !skirt_is_grass || slot == u32::MAX {
                                continue;
                            }
                            let d = d2.sqrt();
                            if d > ramp_r || signed_in < -0.18 || signed_in > ramp_r {
                                continue;
                            }
                            let old_raw = read_ov_u16(ov_data, slot, ox, oz);
                            let old_cell = unpack_ov_cell(old_raw, base_y);
                            let y_base = match old_cell {
                                Some((oy, _)) => oy.min(y_top),
                                None => {
                                    let gx_v = (((px - cx_world) / step_m).floor() as usize).min(CHUNK_SIDE - 2);
                                    let gz_v = (((pz - cz_world) / step_m).floor() as usize).min(CHUNK_SIDE - 2);
                                    let u = ((px - cx_world) / step_m - gx_v as f32).clamp(0.0, 1.0);
                                    let v = ((pz - cz_world) / step_m - gz_v as f32).clamp(0.0, 1.0);
                                    let vb = v_base + gz_v * CHUNK_SIDE + gx_v;
                                    cell_tri(
                                        chunk_verts[vb].y,
                                        chunk_verts[vb + 1].y,
                                        chunk_verts[vb + CHUNK_SIDE].y,
                                        chunk_verts[vb + CHUNK_SIDE + 1].y,
                                        u,
                                        v,
                                    )
                                }
                            };
                            let target_top = y_top + 0.008;
                            if target_top <= y_base + 0.025 || target_top - y_base > 0.74 {
                                continue;
                            }
                            let ramp_k = 1.0 - smoothstep(0.16, ramp_r, d);
                            let ramp_y = (y_base + (target_top - y_base) * ramp_k).min(target_top);
                            let need_write = match old_cell {
                                None => true,
                                Some((oy, og)) => ramp_y > oy + 0.002 || !og,
                            };
                            if need_write {
                                let final_y = old_cell.map_or(ramp_y, |(oy, _)| oy.max(ramp_y));
                                write_ov_u16(ov_data, slot, ox, oz, pack_ov_cell(true, true, final_y, base_y));
                                changed = true;
                            }
                        }
                    }
                    if changed {
                        dirty_ov_data_slots.insert(slot);
                    }
                }
            }
        }
    }

    // 2. Rasterize streamed street paving (sidewalks, curbs, carriageways) into chunk masks
    // (and under photoreal, classify elevated retaining walls into `wall_mask` vs flush curbs/sidewalks).
    let mask_words = (mask_side * mask_side) / 32;
    let m_to_v = (mask_side / 32).max(1);
    let mask_step = chunk_m / mask_side as f32;
    let bbox_margin = if photoreal { 0.025f32 } else { 0.08f32 };
    let default_margin_sq = 0.08f32 * 0.08f32;
    let flush_margin_sq = 0.004f32 * 0.004f32;
    let wall_margin_sq = 0.025f32 * 0.025f32;
    let wall_scale = mask_side / LB_WALL_SIDE;
    for (tri, is_step) in street_indices.chunks_exact(3).map(|tri| (tri, false))
        .chain(stair_indices.chunks_exact(3).map(|tri| (tri, true)))
    {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if ia >= verts.len() || ib >= verts.len() || ic >= verts.len() {
            continue;
        }
        let a = verts[ia].pos;
        let b = verts[ib].pos;
        let c = verts[ic].pos;
        let tmin_x = a[0].min(b[0]).min(c[0]) - bbox_margin;
        let tmax_x = a[0].max(b[0]).max(c[0]) + bbox_margin;
        let tmin_z = a[2].min(b[2]).min(c[2]) - bbox_margin;
        let tmax_z = a[2].max(b[2]).max(c[2]) + bbox_margin;
        // Include rounding in the edge test and in the projected foot.
        // The exact cell margin remains the final acceptance test.
        let scale = tmin_x.abs().max(tmax_x.abs()).max(tmin_z.abs()).max(tmax_z.abs()).max(1.);
        let reach = bbox_margin + 16. * f32::EPSILON * scale;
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
                let mx0 = (((tmin_x - cx_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;
                let mx1 = (((tmax_x - cx_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;
                let mz0 = (((tmin_z - cz_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;
                let mz1 = (((tmax_z - cz_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;
                let v_base = ci as usize * CHUNK_VERTS;
                let m_base = ci as usize * mask_words;
                let tops = skirt_top.get(&ci);
                let overlay = ov_enabled && ov_slots.get(ci as usize).is_some_and(|&slot| slot != u32::MAX);
                let max_margin_sq = if photoreal { wall_margin_sq } else { default_margin_sq };
                let mut mask_changed = false;
                let mut wall_changed = false;

                for mz in mz0..=mz1 {
                    let pz = cz_world + (mz as f32 + 0.5) * mask_step;
                    let vz = (mz / m_to_v).min(CHUNK_SIDE - 1);
                    // Adjacent photoreal paving cells share a coarser overlay
                    // sample. The triangle and ground heights remain per cell.
                    let mut last_ov = usize::MAX;
                    let mut near_y = None;
                    let mut grass_y = None;
                    for mx in paving_span(a, b, c, pz, cx_world, mask_step, bbox_margin, mx0..=mx1) {
                        let bit = mz * mask_side + mx;
                        let word_idx = m_base + (bit >> 5);
                        let bit_mask = 1u32 << (bit & 31);
                        let already_masked = (chunk_mask[word_idx] & bit_mask) != 0;
                        if already_masked && !photoreal {
                            continue;
                        }
                        // The bounding box of a long, thin diagonal can cover an
                        // entire chunk. Reject cells outside both possible margins
                        // before sampling the overlay or interpolating the height.
                        let px = cx_world + (mx as f32 + 0.5) * mask_step;
                        let dist_sq = paving_distance_sq(px, pz, a, b, c, reach);
                        if dist_sq > max_margin_sq {
                            continue;
                        }
                        // The terrain lattice can be above or below an actual step.
                        // Keep just its at-grade walking face free of blades. Leave
                        // the bank and the classification of walls beside it alone.
                        if is_step {
                            if !already_masked && dist_sq == 0. {
                                chunk_mask[word_idx] |= bit_mask;
                                mask_changed = true;
                            }
                            continue;
                        }
                        let vx = (mx / m_to_v).min(CHUNK_SIDE - 1);
                        let ty = chunk_verts[v_base + vz * CHUNK_SIDE + vx].y;
                        let ox = mx * LB_OV_SIDE / mask_side;
                        if overlay && ox != last_ov {
                            last_ov = ox;
                            near_y = sample_ov_near_max_y(ov_slots, ov_data, ci as usize, mx, mz, mask_side);
                            grass_y = sample_ov_cell(ov_slots, ov_data, ci as usize, mx, mz, mask_side)
                                .and_then(|(y, grass)| grass.then_some(y));
                        }
                        let eff_y = near_y.map_or(ty, |oy| ty.max(oy));
                        if tmin_y > eff_y + 1.8 || tmax_y < eff_y - 1.2 {
                            continue;
                        }
                        let tri_y = if photoreal { tri_y_at_2d(px, pz, a, b, c) } else { tmax_y };
                        // Never let buried paving/curb skirts sitting below a raised grassy
                        // `ground_overlay` bank mask out 3D grass standing on top of the bank.
                        if grass_y.is_some_and(|ov_y| tri_y < ov_y - 0.025) {
                            continue;
                        }
                        // Classify elevated vertical retaining walls using exact barycentric `tri_y`
                        // at `(px, pz)` (NOT `tmax_y`, so sloping flush sidewalks stay flush!).
                        // When a steep `Ground` curb-skirt (`skirt_top`) climbs right up to this paving
                        // lip (e.g. Dolores St median curbs or park-to-sidewalk banks), reference `skirt_top`
                        // so flush/banked edges stay out of `wall_mask` while true retaining walls stay in it.
                        let wall_ref_y = tops.map_or(eff_y, |tops| {
                            let ox = mx * LB_OV_SIDE / mask_side;
                            let oz = mz * LB_OV_SIDE / mask_side;
                            eff_y.max(tops.near(ox, oz))
                        });
                        let is_wall = photoreal && tri_y > wall_ref_y + 0.22;
                        if already_masked && !is_wall {
                            continue;
                        }
                        let cell_margin_sq = if !photoreal {
                            default_margin_sq
                        } else if is_wall {
                            wall_margin_sq
                        } else {
                            flush_margin_sq
                        };
                        if dist_sq <= cell_margin_sq {
                            if !already_masked {
                                chunk_mask[word_idx] |= bit_mask;
                                mask_changed = true;
                            }
                            if is_wall {
                                wall_changed |= set_wall_bit(wall_mask, ci as usize, mx / wall_scale, mz / wall_scale);
                            }
                        }
                    }
                }
                if mask_changed {
                    dirty_mask.insert(ci);
                }
                if wall_changed {
                    dirty_wall.insert(ci);
                }
            }
        }
    }

    let mut dv: Vec<u32> = dirty_verts.into_iter().collect();
    let mut dm: Vec<u32> = dirty_mask.into_iter().collect();
    let mut dw: Vec<u32> = dirty_wall.into_iter().collect();
    let mut dos: Vec<u32> = dirty_ov_slots.into_iter().collect();
    let mut dod: Vec<u32> = dirty_ov_data_slots.into_iter().collect();
    dv.sort_unstable();
    dm.sort_unstable();
    dw.sort_unstable();
    dos.sort_unstable();
    dod.sort_unstable();
    StreetPackDirty { verts: dv, mask: dm, wall: dw, ov_slots: dos, ov_data_slots: dod }
}

/// Whether the build reads `o` as a terrain chunk (the tiles and relief passes:
/// its `CHUNK_VERTS` vertices from `base_vertex`).
pub(crate) fn reads_as_terrain(o: &GpuObject, vertex_count: usize) -> bool {
    o.object_kind() == ObjectKind::Terrain as u32 && o.base_vertex >= 0 && (o.base_vertex as usize).saturating_add(CHUNK_VERTS) <= vertex_count
}

/// Whether the build rasterizes `o`'s triangles into the masks (pass C, before the
/// test against the lawn's chunks); `photoreal`: `photoreal_masks`.
pub(crate) fn reads_as_hardscape(o: &GpuObject, photoreal: bool) -> bool {
    let k = o.object_kind();
    if k == ObjectKind::Terrain as u32 || k == ObjectKind::Sea as u32 || k == ObjectKind::Seabed as u32 {
        return false;
    }
    if (o.kind & BLEND_BIT) != 0 || o.lod_role == LOD_LANDMARK_FAR || o.index_count < 3 {
        return false;
    }
    // Under photoreal, skip static far/coarse street strips in Pass C so simplified far
    // road geometry never pre-pollutes `mask` / `wall_mask` ahead of streamed near packs
    // (`apply_street_pack`, which provides exact curbs, sidewalks, and `ground_overlay`).
    !(photoreal
        && (k == ObjectKind::Street as u32 || k == ObjectKind::StreetPaint as u32)
        && matches!(o.lod_role, LOD_STREET_FAR | LOD_STREET_COARSE | LOD_STREET_SUPER_FAR | LOD_STREET_SUPER_COARSE))
}

/// The photoreal lawn's masks (`--lawn-photoreal`, not with the tended sward).
pub(crate) fn photoreal_masks(tended: bool) -> bool {
    !tended && sward::lawn_photoreal_enabled()
}

/// (`--turf-sward`, unless `--no-sward-park-map`) Whether today's tufts still draw on the
/// grass the sward leaves (eo-landmarks `GroundCover::sward_lawn_at` false: the woods'
/// and banks' grass, the wild parks): the sward is the mapped lawns and the park's surveyed
/// open lawn, the tufts the rest. Off (the sward without the park's map), the sward
/// replaces the tufts everywhere, as before.
pub(crate) fn tufts_beside_sward() -> bool {
    sward::on() && eo_landmarks::park_verge_life::sward_park_map()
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
    /// Read from the cache when eo-app set one and it holds this scene's lawn (`cache.rs`).
    pub(crate) fn build(objects: &[GpuObject], vertices: &[Vertex], indices: &[u32], tended: bool) -> Option<Self> {
        let cover = eo_landmarks::ground_cover::installed().map(|c| &**c);
        cache::load_or_build(objects, vertices, indices, tended, cover, || Self::build_with(objects, vertices, indices, tended, cover))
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
        let park_cover = cover;

        // First scan: measure the actual terrain cell spacing in this scene.
        let mut terrain_grids: Vec<(usize, f32)> = Vec::new();
        let mut max_step = 0.0f32;
        let mut anchor_x = f32::INFINITY;
        let mut anchor_z = f32::INFINITY;

        for (oi, o) in objects.iter().enumerate() {
            if !reads_as_terrain(o, vertices.len()) {
                continue;
            }
            let bv = o.base_vertex as usize;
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

        // (the tufts beside the sward) the grass the sward leaves; with `--clump-sward`,
        // Golden Gate Park's surveyed open lawn joins the unified 3D clump sward directly.
        let beside_sward = !tended && tufts_beside_sward();
        let corridor_grass = eo_landmarks::ground_cover::corridor_grass();
        let clump_park_map = !tended && clump_sward_enabled() && eo_landmarks::park_verge_life::sward_park_map();
        let is_mapped_park_lawn = |wx: f32, wz: f32| -> bool {
            match &park_cover {
                // (the sward) the tended lawns and the park's surveyed open lawn (`--no-sward-park-map`: the tended only)
                Some(c) if tended => c.sward_lawn_at(wx as f64, wz as f64),
                Some(c) if clump_park_map => c.tone_name_at(wx as f64, wz as f64) == Some("grass") || c.sward_lawn_at(wx as f64, wz as f64),
                Some(c) => c.tone_name_at(wx as f64, wz as f64) == Some("grass") && !(beside_sward && c.sward_lawn_at(wx as f64, wz as f64)),
                None => true,
            }
        };
        // (`--corridor-grass`) Unmapped hillside turf across surveyed SF hillside corridors
        // (Russian Hill, Telegraph Hill / Filbert Steps) and citywide neighborhood hillside
        // verges (Alamo Square slopes, Nob Hill, Pacific Heights, Corona/Twin Peaks, Bernal/Potrero):
        // activates genuinely green vertices (`lw > 0.14`) AND steep unpaved hillside banks
        // (`ny < 0.94` in core corridors, `ny < 0.90` on wider residential hills; `mask` cuts all
        // buildings, sidewalks, curbs, stairs & walls to 0.125 m). Never overrides a mapped non-grass tone.
        let is_corridor_hill_turf = |wx: f32, wz: f32, lw: f32, ny: f32, y: f32| -> bool {
            if !corridor_grass || ny < 0.28 || y <= eo_data::SEA_LEVEL_Y as f32 + 0.5 {
                return false;
            }
            let in_core = eo_landmarks::ground_cover::in_corridor_turf_zone(wx as f64, wz as f64);
            let in_verge = in_core
                || eo_landmarks::ground_cover::in_citywide_hillside_verge_zone(wx as f64, wz as f64);
            in_verge
                && (lw > 0.14 || ny < if in_core { 0.94 } else { 0.90 })
                && !park_cover.is_some_and(|c| c.tone_name_at(wx as f64, wz as f64).is_some_and(|t| t != "grass"))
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

        let photoreal = photoreal_masks(tended);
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
                            let v_lw = vertex_lawn_weight(v.color, v.pos[1]);
                            let coarse_ny = unpack_normal(v.normal).map_or_else(
                                || {
                                    let xm = (gx0 + i).saturating_sub(1);
                                    let xp = (gx0 + i + 1).min(CHUNK_SIDE - 1);
                                    let zm = (gz0 + j).saturating_sub(1);
                                    let zp = (gz0 + j + 1).min(CHUNK_SIDE - 1);
                                    let dyx = (tv[(gz0 + j) * CHUNK_SIDE + xp].pos[1] - tv[(gz0 + j) * CHUNK_SIDE + xm].pos[1])
                                        / (((xp - xm).max(1)) as f32 * tile_step);
                                    let dyz = (tv[zp * CHUNK_SIDE + (gx0 + i)].pos[1] - tv[zm * CHUNK_SIDE + (gx0 + i)].pos[1])
                                        / (((zp - zm).max(1)) as f32 * tile_step);
                                    (dyx * dyx + 1.0 + dyz * dyz).sqrt().recip()
                                },
                                |n| n[1],
                            );
                            if v_lw > 0.12 {
                                has_green = true;
                                if has_park_lawn || is_mapped_park_lawn(v.pos[0], v.pos[2]) || is_corridor_hill_turf(v.pos[0], v.pos[2], v_lw, coarse_ny, v.pos[1]) {
                                    has_park_lawn = true;
                                    break 'scan;
                                }
                            } else if is_corridor_hill_turf(v.pos[0], v.pos[2], v_lw, coarse_ny, v.pos[1]) {
                                has_green = true;
                                has_park_lawn = true;
                                break 'scan;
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
                    let mapped_pr = if (photoreal || corridor_grass) && park_cover.is_some() {
                        let mut m = vec![0u8; CHUNK_VERTS]; // 0 none, 1 mapped park lawn, 2 corridor unmapped green hill
                        for lz in 0..CHUNK_SIDE {
                            let cz = (lz / 4).min(7);
                            let fv = (lz - cz * 4) as f32 * 0.25;
                            let wz = sub_z0 + lz as f32 * patch_step;
                            for lx in 0..CHUNK_SIDE {
                                let cx = (lx / 4).min(7);
                                let fu = (lx - cx * 4) as f32 * 0.25;
                                let wx = sub_x0 + lx as f32 * patch_step;
                                if is_mapped_park_lawn(wx, wz) {
                                    m[lz * CHUNK_SIDE + lx] = 1;
                                } else if corridor_grass {
                                    let y = cell_tri(c_y[cz][cx], c_y[cz][cx + 1], c_y[cz + 1][cx], c_y[cz + 1][cx + 1], fu, fv);
                                    let lw = cell_tri(c_lw[cz][cx], c_lw[cz][cx + 1], c_lw[cz + 1][cx], c_lw[cz + 1][cx + 1], fu, fv);
                                    let nx = cell_tri(c_n[cz][cx][0], c_n[cz][cx + 1][0], c_n[cz + 1][cx][0], c_n[cz + 1][cx + 1][0], fu, fv);
                                    let ny_raw = cell_tri(c_n[cz][cx][1], c_n[cz][cx + 1][1], c_n[cz + 1][cx][1], c_n[cz + 1][cx + 1][1], fu, fv);
                                    let nz = cell_tri(c_n[cz][cx][2], c_n[cz][cx + 1][2], c_n[cz + 1][cx][2], c_n[cz + 1][cx + 1][2], fu, fv);
                                    let ny = ny_raw / (nx * nx + ny_raw * ny_raw + nz * nz).sqrt().max(1e-5);
                                    if is_corridor_hill_turf(wx, wz, lw, ny, y) {
                                        m[lz * CHUNK_SIDE + lx] = 2;
                                    }
                                }
                            }
                        }
                        m
                    } else {
                        Vec::new()
                    };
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
                            let nx = cell_tri(c_n[cz][cx][0], c_n[cz][cx + 1][0], c_n[cz + 1][cx][0], c_n[cz + 1][cx + 1][0], fu, fv);
                            let ny = cell_tri(c_n[cz][cx][1], c_n[cz][cx + 1][1], c_n[cz + 1][cx][1], c_n[cz + 1][cx + 1][1], fu, fv);
                            let nz = cell_tri(c_n[cz][cx][2], c_n[cz][cx + 1][2], c_n[cz + 1][cx][2], c_n[cz + 1][cx + 1][2], fu, fv);
                            let ny_unit = ny / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
                            let kind = if tended {
                                if table[lz * CHUNK_SIDE + lx] {
                                    1u8
                                } else if !mapped_pr.is_empty() && mapped_pr[lz * CHUNK_SIDE + lx] == 2 {
                                    2u8
                                } else if is_corridor_hill_turf(wx, wz, lw, ny_unit, y) {
                                    2u8
                                } else {
                                    0u8
                                }
                            } else if !mapped_pr.is_empty() {
                                mapped_pr[lz * CHUNK_SIDE + lx]
                            } else {
                                u8::from(is_mapped_park_lawn(wx, wz))
                            };
                            if kind == 0 {
                                // Under photoreal or corridor-grass, keep green perimeter vertices within 1 fine step (2 m)
                                // of active lawn active (e.g. narrow median curbs or hillside borders; `mask` cuts the exact curb).
                                let keep_border = !mapped_pr.is_empty()
                                    && lw > 0.06
                                    && y > eo_data::SEA_LEVEL_Y as f32 + 0.5
                                    && ((lx > 0 && mapped_pr[lz * CHUNK_SIDE + (lx - 1)] != 0)
                                        || (lx + 1 < CHUNK_SIDE && mapped_pr[lz * CHUNK_SIDE + (lx + 1)] != 0)
                                        || (lz > 0 && mapped_pr[(lz - 1) * CHUNK_SIDE + lx] != 0)
                                        || (lz + 1 < CHUNK_SIDE && mapped_pr[(lz + 1) * CHUNK_SIDE + lx] != 0));
                                if keep_border {
                                    lw = lw.max(0.75);
                                } else {
                                    lw = 0.0;
                                }
                            } else if kind == 2 {
                                // Unmapped corridor hillside: lift genuine green vertices and steep unpaved hillside banks.
                                lw = if lw > 0.14 { (lw * 1.45).min(0.95) } else { 0.85 };
                            } else if park_cover.is_some() && y > eo_data::SEA_LEVEL_Y as f32 + 0.5 {
                                // Keep mapped park lawn vertices active even right beside a darkened perimeter edge.
                                lw = lw.max(0.85);
                            }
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
            let mut raw = [RawVert { y: 0.0, n: [0.0, 1.0, 0.0], has_n: false, lw: 0.0 }; CHUNK_VERTS];
            for (k, v) in pv.iter().enumerate() {
                let n_opt = unpack_normal(v.normal);
                raw[k] = RawVert { y: v.pos[1], n: n_opt.unwrap_or([0.0, 1.0, 0.0]), has_n: n_opt.is_some(), lw: vertex_lawn_weight(v.color, v.pos[1]) };
            }
            fill_missing_normals(&mut raw, patch_step);

            let patch_in_corridor = corridor_grass
                && (eo_landmarks::ground_cover::in_corridor_turf_zone(pv[0].pos[0] as f64, pv[0].pos[2] as f64)
                    || eo_landmarks::ground_cover::in_corridor_turf_zone(pv[CHUNK_VERTS - 1].pos[0] as f64, pv[CHUNK_VERTS - 1].pos[2] as f64));
            let table = if tended && (chunks_map.contains_key(&(cx, cz)) || patch_in_corridor || raw.iter().any(|r| r.lw > 0.12)) {
                mask_table(pv[0].pos[0], pv[0].pos[2], patch_step)
            } else {
                Vec::new()
            };
            let has_lawn = if tended {
                chunks_map.contains_key(&(cx, cz))
                    || pv.iter().zip(&raw).enumerate().any(|(k, (v, r))| {
                        (table.get(k).copied().unwrap_or(false) && r.lw > 0.12)
                            || is_corridor_hill_turf(v.pos[0], v.pos[2], r.lw, r.n[1], v.pos[1])
                    })
            } else {
                chunks_map.contains_key(&(cx, cz))
                    || pv.iter().zip(&raw).any(|(v, r)| {
                        (r.lw > 0.12 && is_mapped_park_lawn(v.pos[0], v.pos[2]))
                            || is_corridor_hill_turf(v.pos[0], v.pos[2], r.lw, r.n[1], v.pos[1])
                    })
            };
            if !has_lawn {
                continue;
            }
            let mapped_pr = if (photoreal || corridor_grass) && park_cover.is_some() {
                pv.iter()
                    .zip(&raw)
                    .enumerate()
                    .map(|(k, (v, r))| {
                        let mapped = if tended { table.get(k).copied().unwrap_or(false) } else { is_mapped_park_lawn(v.pos[0], v.pos[2]) };
                        if mapped {
                            1u8
                        } else if is_corridor_hill_turf(v.pos[0], v.pos[2], r.lw, r.n[1], v.pos[1]) {
                            2u8
                        } else {
                            0u8
                        }
                    })
                    .collect::<Vec<u8>>()
            } else {
                Vec::new()
            };
            for (k, v) in pv.iter().enumerate() {
                let mut lw = raw[k].lw;
                let kind = if tended {
                    if table.get(k).copied().unwrap_or(false) {
                        1u8
                    } else if !mapped_pr.is_empty() && mapped_pr[k] == 2 {
                        2u8
                    } else if is_corridor_hill_turf(v.pos[0], v.pos[2], lw, raw[k].n[1], v.pos[1]) {
                        2u8
                    } else {
                        0u8
                    }
                } else if !mapped_pr.is_empty() {
                    mapped_pr[k]
                } else {
                    u8::from(is_mapped_park_lawn(v.pos[0], v.pos[2]))
                };
                if kind == 0 {
                    let lx = k % CHUNK_SIDE;
                    let lz = k / CHUNK_SIDE;
                    let keep_border = !mapped_pr.is_empty()
                        && lw > 0.06
                        && v.pos[1] > eo_data::SEA_LEVEL_Y as f32 + 0.5
                        && ((lx > 0 && mapped_pr[lz * CHUNK_SIDE + (lx - 1)] != 0)
                            || (lx + 1 < CHUNK_SIDE && mapped_pr[lz * CHUNK_SIDE + (lx + 1)] != 0)
                            || (lz > 0 && mapped_pr[(lz - 1) * CHUNK_SIDE + lx] != 0)
                            || (lz + 1 < CHUNK_SIDE && mapped_pr[(lz + 1) * CHUNK_SIDE + lx] != 0));
                    if keep_border {
                        lw = lw.max(0.75);
                    } else {
                        lw = 0.0;
                    }
                } else if kind == 2 {
                    lw = if lw > 0.14 { (lw * 1.45).min(0.95) } else { 0.85 };
                } else if park_cover.is_some() && v.pos[1] > eo_data::SEA_LEVEL_Y as f32 + 0.5 {
                    lw = lw.max(0.85);
                }
                raw[k].lw = lw;
            }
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

        let mask_side = if photoreal { LB_PHOTOREAL_MASK_SIDE } else { MASK_SIDE };
        let mask_words = (mask_side * mask_side) / 32;
        let m_to_v = (mask_side / 32).max(1);
        let mut mask = vec![0u32; chunk_count as usize * mask_words];
        let mut wall_mask = if photoreal { vec![0u32; chunk_count as usize * LB_WALL_WORDS] } else { Vec::new() };
        let ov_slots = if photoreal { vec![u32::MAX; chunk_count as usize] } else { Vec::new() };
        let ov_data: Vec<u32> = Vec::new();
        let mask_step = chunk_m / mask_side as f32;
        let wall_scale = mask_side / LB_WALL_SIDE;

        // Pass C: rasterize overlapping static hardscape objects (walkways, courts,
        // playground pads, retaining walls, benches, buildings) into the per-chunk masks.
        let bldg_kind = ObjectKind::Building as u32;
        let model_kind = ObjectKind::Model as u32;
        let kit_kind = ObjectKind::Kit as u32;
        let skirt_kind = ObjectKind::Skirt as u32;
        let grid_max_x = origin_x + grid_w as f32 * chunk_m;
        let grid_max_z = origin_z + grid_h as f32 * chunk_m;

        // (eo-render `set_lawn_mask_threads`, `--no-lawn-mask-threads`: one thread, as before) the
        // objects on every core: a mask bit only ever turns on (an OR over the triangles), and a
        // triangle is skipped only where its bits are on already, so any order gives the same masks.
        let mask_at: Vec<AtomicU32> = std::mem::take(&mut mask).into_iter().map(AtomicU32::new).collect();
        let wall_at: Vec<AtomicU32> = std::mem::take(&mut wall_mask).into_iter().map(AtomicU32::new).collect();
        let hardscape = |o: &GpuObject| {
            let (mask, wall_mask) = (&mask_at[..], &wall_at[..]);
            let k = o.object_kind();
            if !reads_as_hardscape(o, photoreal) {
                return;
            }
            let first = o.first_index as usize;
            if first >= indices.len() {
                return;
            }
            let end = first.saturating_add(o.index_count as usize).min(indices.len());
            if end < first + 3 {
                return;
            }
            if !o.min[0].is_finite()
                || !o.max[0].is_finite()
                || !o.min[2].is_finite()
                || !o.max[2].is_finite()
                || o.min[0] > o.max[0]
                || o.min[2] > o.max[2]
            {
                return;
            }
            let is_building = k == bldg_kind || k == model_kind || k == kit_kind || k == skirt_kind;
            let margin = if is_building {
                if photoreal { 0.24f32 } else { 0.28f32 }
            } else if photoreal {
                0.025f32
            } else {
                0.06f32
            };
            let bldg_margin_sq = margin * margin;
            let flush_margin_sq = 0.004f32 * 0.004f32;
            let wall_margin_sq = 0.025f32 * 0.025f32;

            let omin_x = o.min[0] - margin;
            let omax_x = o.max[0] + margin;
            let omin_z = o.min[2] - margin;
            let omax_z = o.max[2] + margin;
            if omax_x < origin_x || omin_x > grid_max_x || omax_z < origin_z || omin_z > grid_max_z {
                return;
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
                return;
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
                        let mx0 = (((tmin_x - cx_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;
                        let mx1 = (((tmax_x - cx_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;
                        let mz0 = (((tmin_z - cz_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;
                        let mz1 = (((tmax_z - cz_world) / mask_step).floor() as i32).clamp(0, mask_side as i32 - 1) as usize;

                        let v_base = ci as usize * CHUNK_VERTS;
                        let m_base = ci as usize * mask_words;
                        for mz in mz0..=mz1 {
                            let pz = cz_world + (mz as f32 + 0.5) * mask_step;
                            let vz = (mz / m_to_v).min(CHUNK_SIDE - 1);
                            for mx in mx0..=mx1 {
                                let bit = mz * mask_side + mx;
                                let word_idx = m_base + (bit >> 5);
                                let bit_mask = 1u32 << (bit & 31);
                                let already_masked = (mask[word_idx].load(Ordering::Relaxed) & bit_mask) != 0;
                                if already_masked && !photoreal {
                                    continue;
                                }
                                let vx = (mx / m_to_v).min(CHUNK_SIDE - 1);
                                let ty = verts[v_base + vz * CHUNK_SIDE + vx].y;
                                if is_building {
                                    if tmax_y < ty - 2.0 || tmin_y > ty + 250.0 {
                                        continue;
                                    }
                                } else if tmin_y > ty + 1.8 || tmax_y < ty - 1.2 {
                                    continue;
                                }
                                let px = cx_world + (mx as f32 + 0.5) * mask_step;
                                let tri_y = if photoreal && !is_building { tri_y_at_2d(px, pz, a, b, c) } else { tmax_y };
                                let is_wall = photoreal && (is_building || tri_y > ty + 0.22);
                                if already_masked && !is_wall {
                                    continue;
                                }
                                let cell_margin_sq = if !photoreal || is_building {
                                    bldg_margin_sq
                                } else if is_wall {
                                    wall_margin_sq
                                } else {
                                    flush_margin_sq
                                };
                                if point_in_or_near_tri_2d(px, pz, a, b, c, cell_margin_sq) {
                                    mask[word_idx].fetch_or(bit_mask, Ordering::Relaxed);
                                    if is_wall {
                                        set_wall_bit_shared(wall_mask, ci as usize, mx / wall_scale, mz / wall_scale);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        let threads = if lawn_mask_threads() { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { 1 };
        if threads <= 1 {
            objects.iter().for_each(&hardscape);
        } else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    sc.spawn(|| loop {
                        let i = next.fetch_add(HARDSCAPE_BATCH, Ordering::Relaxed);
                        let Some(batch) = objects.get(i..(i + HARDSCAPE_BATCH).min(objects.len())) else { break };
                        batch.iter().for_each(&hardscape);
                    });
                }
            });
        }
        mask = mask_at.into_iter().map(AtomicU32::into_inner).collect();
        wall_mask = wall_at.into_iter().map(AtomicU32::into_inner).collect();

        // (`--corridor-grass`) Never allow grass blades inside BART/Muni subway stairwell or
        // elevator openings even when an opening lies adjacent to a mapped or corridor lawn chunk.
        if corridor_grass && eo_landmarks::features::subway() {
            if let Ok(rings) = eo_landmarks::subway_deck::all_opening_rings() {
                mask_opening_rings(
                    &rings,
                    0.55,
                    origin_x,
                    origin_z,
                    chunk_m,
                    grid_w,
                    grid_h,
                    &grid,
                    mask_side,
                    &mut mask,
                    &mut wall_mask,
                );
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
                    let rad = if photoreal { canopy_r + 3.5 } else { canopy_r + 2.6 };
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
                                        let m_eff = if photoreal { m.max(0.08) } else { m };
                                        stamp_vert_moist(&mut verts[v_base + lz * CHUNK_SIDE + lx], m_eff);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "{}: build phases (ms): tiles {t_a:.1}, relief {:.1}, hardscape {:.1}, trees {:.1}",
            if tended { "lawn sward" } else { "lawn blades" },
            t_b - t_a,
            t_c - t_b,
            ms - t_c
        );
        eprintln!(
            "{}: {} park lawn chunks ({}x{} grid, {:.1} m chunks / {:.2} m step, {} tree rings, {:.1} MB), built in {:.1} ms",
            if tended { "lawn sward" } else { "lawn blades" },
            chunk_count,
            grid_w,
            grid_h,
            chunk_m,
            patch_step,
            trees.len(),
            (grid.len() * 4 + verts.len() * 8 + mask.len() * 4 + wall_mask.len() * 4 + ov_slots.len() * 4 + trees.len() * 16) as f64 / 1_048_576.0,
            ms,
        );
        Some(Self { origin_x, origin_z, chunk_m, step_m: patch_step, grid_w, grid_h, grid, verts, mask, mask_side, wall_mask, ov_slots, ov_data, trees, chunk_count })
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
        let paving = LawnPaving { ground: ground_indices, street: street_indices, steps: &[] };
        self.apply_street_paving_cpu(pack_min, pack_max, verts, paving)
    }

    pub fn apply_street_paving_cpu(
        &mut self,
        pack_min: [f32; 3],
        pack_max: [f32; 3],
        verts: &[Vertex],
        paving: LawnPaving<'_>,
    ) -> (Vec<u32>, Vec<u32>) {
        let dirty = apply_street_pack_into(
            self.origin_x,
            self.origin_z,
            self.chunk_m,
            self.step_m,
            self.grid_w,
            self.grid_h,
            &self.grid,
            &mut self.verts,
            &mut self.mask,
            &mut self.wall_mask,
            &mut self.ov_slots,
            &mut self.ov_data,
            self.mask_side,
            self.mask_side == LB_PHOTOREAL_MASK_SIDE,
            pack_min,
            pack_max,
            verts,
            paving.ground,
            paving.street,
            paving.steps,
        );
        (dirty.verts, dirty.mask)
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

fn photoreal_blades() -> bool {
    sward::lawn_photoreal_enabled() && (crate::look::shader_features().nature & crate::look::NATURE_TURF) != 0
}

fn corridor_grass_blades() -> bool {
    eo_landmarks::ground_cover::corridor_grass() && (crate::look::shader_features().nature & crate::look::NATURE_TURF) != 0
}

pub fn clump_sward_enabled() -> bool {
    let f = crate::look::shader_features();
    f.clump_sward && (f.nature & crate::look::NATURE_TURF) != 0
}

// Culling computes root tint. Only the sward floor also samples this field while drawing.
fn grass_compute_source() -> String {
    let mut s = String::new();
    if crate::look::shader_features().natural_grass {
        s.push_str(crate::wgsl!("grass_field.wgsl"));
    }
    if clump_sward_enabled() {
        s.push_str(crate::wgsl!("clump_sward.wgsl"));
    }
    s
}

fn cull_feature_consts() -> String {
    let photoreal = photoreal_blades();
    let corridor_grass = corridor_grass_blades();
    let grass = grass_compute_source();
    let shared = crate::look::sf_select(crate::wgsl!("lawn_blades_shared.wgsl"));
    format!("const LB_LAWN_PHOTOREAL: bool = {photoreal};\nconst LB_CORRIDOR_GRASS: bool = {corridor_grass};\n{grass}{shared}")
}

/// (`--one-lawn`) The clump cull's source with the switch.
fn one_lawn_cull(src: String) -> String {
    if clump_sward_enabled() && crate::one_lawn::on() { crate::one_lawn::cull(&src) } else { src }
}

pub fn cull_plain_wgsl() -> String {
    one_lawn_cull(format!(
        "{}{}\nfn lb_hzb_blocked(root: vec3<f32>, dist: f32) -> bool {{ return false; }}\n",
        cull_feature_consts(),
        crate::look::sf_select(crate::wgsl!("lawn_blades_cull.wgsl"))
    ))
}

pub fn cull_hzb_wgsl() -> String {
    one_lawn_cull(format!(
        "{}{}\n\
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
        cull_feature_consts(),
        crate::look::sf_select(crate::wgsl!("lawn_blades_cull.wgsl"))
    ))
}

/// Both blade materials feed the same world position and terrain normal
/// to their transmission term and to look_light. Share one shadow lookup.
/// Near uses the tent filter, so precomputing does not change the PCSS
/// resolution policy of full city and agent shaders. These frame uniforms
/// have no probe, even while the city's cube map is being refreshed.
fn blade_lighting(mut sf: crate::look::ShaderFeatures, regional: bool) -> String {
    sf.garage_lights = false;
    sf.natural_grass = false;
    crate::look::with_shader_features(sf, || {
        if regional { return crate::look::regional_lawn_source(); }
        crate::look::city_shader_source_variant_probes(
            crate::ambient::ShaderLevels::Plane,
            crate::look::ShadowLevels::Near,
            false,
        )
    })
    .replacen("const SF_REF_LOOKDEV: bool = true;", "const SF_REF_LOOKDEV: bool = false;", 1)
    .replacen("const LK_SUN_PRE: bool = false;", "const LK_SUN_PRE: bool = true;", 1)
    .replace("frame.copy_step.z", "(0.0)")
    .replace("frame.probe_info.w", "(0.0)")
}

pub fn draw_wgsl() -> String {
    draw_for(false)
}

fn draw_for(regional: bool) -> String {
    let clump = clump_sward_enabled();
    let mut sf = crate::look::shader_features();
    sf.clump_sward = false;
    let lighting = blade_lighting(sf, regional);
    let corridor_grass = !regional && corridor_grass_blades();
    if clump {
        let src = format!(
            "{lighting}\nconst LB_CORRIDOR_GRASS: bool = {corridor_grass};\n{}\n{}{}",
            crate::wgsl!("clump_sward.wgsl"),
            crate::look::sf_select(crate::wgsl!("lawn_blades_shared.wgsl")),
            crate::look::sf_select(crate::wgsl!("lawn_blades_clump_draw.wgsl")),
        );
        // (the surveyed cut's lawn keeps its own ground, so its blades stay as they are)
        if !regional && crate::one_lawn::on() { crate::one_lawn::blades(&src) } else { src }
    } else {
        format!(
            "{lighting}\nconst LB_CORRIDOR_GRASS: bool = {corridor_grass};\n{}{}",
            crate::look::sf_select(crate::wgsl!("lawn_blades_shared.wgsl")),
            crate::look::sf_select(crate::wgsl!("lawn_blades_draw.wgsl")),
        )
    }
}

/// Extract the Palace of Fine Arts lawn helper functions and edge distance table from
/// `landmarks::city_wgsl()` without pulling in `look_light` or full city surface shading.
fn palace_lawn_vel_wgsl() -> String {
    let city = crate::landmarks::city_wgsl();
    let start = city.find("const PALACE_GARDEN_INV:").expect("city_wgsl has PALACE_GARDEN_INV");
    let end_turf = city[start..].find("fn palace_soil_share(").map(|i| start + i).expect("city_wgsl has palace_soil_share");
    let edge_start = city[end_turf..].find("fn palace_edge_distance(").map(|i| end_turf + i).expect("city_wgsl has palace_edge_distance");
    let edge_close = "    return sqrt(d2);\n}\n";
    let edge_end_rel = city[edge_start..].find(edge_close).expect("palace_edge_distance closes cleanly");
    let edge_end = edge_start + edge_end_rel + edge_close.len();
    format!("{}\n{}", &city[start..end_turf], &city[edge_start..edge_end])
}

/// Standalone dynamic motion-vector shader source for near-field 3D manicured lawn grass blades.
pub fn velocity_wgsl() -> String {
    let f = crate::look::shader_features();
    let turf = f.nature & crate::look::NATURE_TURF != 0;
    let lb_consts = format!(
        "const LB_LAWN_MIX: bool = {};\nconst LB_LAWN_KINDS: bool = {};\nconst LB_LAWN_PHOTOREAL: bool = {};\n",
        sward::lawn_mix_enabled() && turf,
        sward::lawn_kinds_enabled() && turf,
        sward::lawn_photoreal_enabled() && turf,
    );
    format!(
        "{}\n{lb_consts}\n{}\n{}\n{}",
        crate::look::look_common_source(),
        palace_lawn_vel_wgsl(),
        crate::look::sf_select(crate::wgsl!("lawn_blades_shared.wgsl")),
        crate::look::sf_select(crate::wgsl!("lawn_blades_velocity.wgsl")),
    )
}

struct LawnMutableState {
    verts: Vec<LbVert>,
    mask: Vec<u32>,
    wall_mask: Vec<u32>,
    ov_slots: Vec<u32>,
    ov_data: Vec<u32>,
}

/// Append one range per lawn chunk to the GPU grid. A tree can affect tufts
/// on both sides of a boundary. Keep source order within each chunk so the
/// shader accumulates overlapping collars in the same order as a full scan.
fn grid_with_tree_ranges(data: &LawnBladesData) -> (Vec<u32>, Vec<[f32; 4]>) {
    let mut bins = vec![Vec::new(); data.chunk_count as usize];
    for &tree @ [x, z, _, canopy] in &data.trees {
        // The shader checks canopy + 2 m. Pad by a terrain step to include
        // edge cases where grid coordinates round differently on the GPU.
        let reach = canopy + 2.0 + data.step_m;
        let cell = |p: f32| (p / data.chunk_m).floor() as u32;
        let x0 = cell(x - reach - data.origin_x);
        let x1 = cell(x + reach - data.origin_x).min(data.grid_w - 1);
        let z0 = cell(z - reach - data.origin_z);
        let z1 = cell(z + reach - data.origin_z).min(data.grid_h - 1);
        for gz in z0..=z1 {
            for gx in x0..=x1 {
                let chunk = data.grid[(gz * data.grid_w + gx) as usize];
                if chunk != u32::MAX {
                    bins[chunk as usize].push(tree);
                }
            }
        }
    }
    let mut grid = data.grid.clone();
    let mut trees = Vec::with_capacity(data.trees.len());
    grid.push(0);
    for bin in bins {
        trees.extend(bin);
        grid.push(trees.len() as u32);
    }
    (grid, trees)
}

/// Only CPU state crosses to the street worker. The render thread reads
/// changed chunks after receiving the result and before sending another pack.
pub(crate) struct LawnRaster {
    origin_x: f32,
    origin_z: f32,
    chunk_m: f32,
    step_m: f32,
    grid_w: u32,
    grid_h: u32,
    mask_side: usize,
    grid_cpu: Vec<u32>,
    state: Mutex<LawnMutableState>,
}

impl LawnRaster {
    pub(crate) fn new(data: LawnBladesData) -> Self {
        Self {
            origin_x: data.origin_x,
            origin_z: data.origin_z,
            chunk_m: data.chunk_m,
            step_m: data.step_m,
            grid_w: data.grid_w,
            grid_h: data.grid_h,
            mask_side: data.mask_side,
            grid_cpu: data.grid,
            state: Mutex::new(LawnMutableState {
                verts: data.verts,
                mask: data.mask,
                wall_mask: data.wall_mask,
                ov_slots: data.ov_slots,
                ov_data: data.ov_data,
            }),
        }
    }

    pub(crate) fn overlaps(&self, pack_min: [f32; 3], pack_max: [f32; 3]) -> bool {
        if !pack_min[0].is_finite() || !pack_max[0].is_finite() || !pack_min[2].is_finite() || !pack_max[2].is_finite() {
            return false;
        }
        let grid_max_x = self.origin_x + self.grid_w as f32 * self.chunk_m;
        let grid_max_z = self.origin_z + self.grid_h as f32 * self.chunk_m;
        let pad = 0.5f32;
        if pack_max[0] + pad < self.origin_x || pack_min[0] - pad > grid_max_x || pack_max[2] + pad < self.origin_z || pack_min[2] - pad > grid_max_z {
            return false;
        }
        let gx0 = (((pack_min[0] - pad - self.origin_x) / self.chunk_m).floor() as i32).clamp(0, self.grid_w as i32 - 1) as u32;
        let gx1 = (((pack_max[0] + pad - self.origin_x) / self.chunk_m).floor() as i32).clamp(0, self.grid_w as i32 - 1) as u32;
        let gz0 = (((pack_min[2] - pad - self.origin_z) / self.chunk_m).floor() as i32).clamp(0, self.grid_h as i32 - 1) as u32;
        let gz1 = (((pack_max[2] + pad - self.origin_z) / self.chunk_m).floor() as i32).clamp(0, self.grid_h as i32 - 1) as u32;
        for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                if self.grid_cpu[(gz * self.grid_w + gx) as usize] != u32::MAX {
                    return true;
                }
            }
        }
        false
    }

    pub(crate) fn prepare(
        &self,
        pack_min: [f32; 3],
        pack_max: [f32; 3],
        verts: &[Vertex],
        paving: LawnPaving<'_>,
    ) -> StreetPackDirty {
        let mut st = self.state.lock().unwrap();
        let LawnMutableState {
            verts: chunk_verts,
            mask: chunk_mask,
            wall_mask,
            ov_slots,
            ov_data,
        } = &mut *st;
        let photoreal = self.mask_side == LB_PHOTOREAL_MASK_SIDE;
        apply_street_pack_into(
            self.origin_x,
            self.origin_z,
            self.chunk_m,
            self.step_m,
            self.grid_w,
            self.grid_h,
            &self.grid_cpu,
            chunk_verts,
            chunk_mask,
            wall_mask,
            ov_slots,
            ov_data,
            self.mask_side,
            photoreal,
            pack_min,
            pack_max,
            verts,
            paving.ground,
            paving.street,
            paving.steps,
        )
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
}

pub struct LawnBladesGpu {
    pub bytes: u64,
    pub(crate) raster: Arc<LawnRaster>,
    grid_buf: wgpu::Buffer,
    verts_buf: wgpu::Buffer,
    mask_buf: wgpu::Buffer,
    ov_slots_buf: wgpu::Buffer,
    ov_data_buf: wgpu::Buffer,
    wall_mask_buf: wgpu::Buffer,
    trees_buf: wgpu::Buffer,
    tufts_buf: wgpu::Buffer,
    params: wgpu::Buffer,
    frame: wgpu::Buffer,
    bend_buf: wgpu::Buffer,
    clump_sward: bool,
    pbr_layers: [AtomicI32; 4],
    args: wgpu::Buffer,
    indices: wgpu::Buffer,
    cull_bgl: wgpu::BindGroupLayout,
    cull_bg: wgpu::BindGroup,
    cull_bg_cc0: OnceLock<wgpu::BindGroup>,
    cull_plain: wgpu::ComputePipeline,
    cull_hzb: wgpu::ComputePipeline,
    draw_bg: wgpu::BindGroup,
    data_bg: wgpu::BindGroup,
    draw_pipe: wgpu::RenderPipeline,
    /// (`--lawn-depth-first`) the colour pipeline the depth draw goes before, and the depth draw.
    depth: Option<(wgpu::RenderPipeline, wgpu::RenderPipeline)>,
    /// (the resident lab) the draw pipeline's builder, kept.
    lab_draw: Option<Box<dyn Fn() -> wgpu::RenderPipeline + Send + Sync>>,
    device: wgpu::Device,
    draw_layout: wgpu::PipelineLayout,
    sample_count: u32,
    debug_ids: bool,
    vel: std::sync::OnceLock<Option<wgpu::RenderPipeline>>,
    pages: Option<pages::GrassPages>,
    camera_late: AtomicBool,
    active: AtomicBool,
    casts: AtomicBool,
}

// Shared with the cut-local planetary view. Binding zero is always a
// terrain object. Never take object zero from a parked city draw.
pub(crate) mod regional;

struct DrawSetup {
    probe_view: wgpu::TextureView,
    probe_sampler: wgpu::Sampler,
    draw_bg: wgpu::BindGroup,
    data_bg: wgpu::BindGroup,
    draw_layout: wgpu::PipelineLayout,
    draw_bgl: wgpu::BindGroupLayout,
    data_bgl: wgpu::BindGroupLayout,
    storage: u64,
}

fn draw_setup(
    d: &wgpu::Device, main_bgl: &wgpu::BindGroupLayout, frame: &wgpu::Buffer,
    tufts_buf: &wgpu::Buffer, bend_buf: &wgpu::Buffer, clump_sward: bool,
    atlas: Option<&crate::one_lawn::detail::Atlas>,
) -> DrawSetup {
    use wgpu::BufferUsages as U;
    let init = |label: &str, bytes: &[u8], usage: U| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage })
    };
    let empty = |label: &str, size: u64, usage: U| {
        d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
    };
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
    let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
    let fs = wgpu::ShaderStages::FRAGMENT;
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
            bge(0, frame),
            bge(1, &objects_buf),
            bge(2, &materials_buf),
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&probe_view) },
            wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::Sampler(&probe_sampler) },
            bge(16, &probe_sh),
        ],
    });
    let mut data_entries_clump = vec![
        entry(0, wgpu::ShaderStages::VERTEX, sbuf(true)),
        entry(1, wgpu::ShaderStages::VERTEX, ubuf),
    ];
    let mut data_bg_entries_clump = vec![bge(0, tufts_buf), bge(1, bend_buf)];
    if let Some(atlas) = atlas {
        data_entries_clump.extend(atlas.layout());
        data_bg_entries_clump.extend(atlas.bindings());
    }
    let data_entries_legacy = [entry(0, wgpu::ShaderStages::VERTEX, sbuf(true))];
    let data_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lb-data-bgl"),
        entries: if clump_sward { &data_entries_clump } else { &data_entries_legacy },
    });
    let data_bg_entries_legacy = [bge(0, tufts_buf)];
    let data_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lb-data-bg"),
        layout: &data_bgl,
        entries: if clump_sward { &data_bg_entries_clump } else { &data_bg_entries_legacy },
    });

    let draw_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lb-draw"),
        bind_group_layouts: &[Some(&draw_bgl), Some(main_bgl), Some(&data_bgl)],
        immediate_size: 0,
    });
    DrawSetup { probe_view, probe_sampler, draw_bg, data_bg, draw_layout, draw_bgl, data_bgl,
        storage: objects_buf.size() + materials_buf.size() + probe_sh.size() }
}

#[derive(Clone, Copy, PartialEq)]
enum First {
    /// No depth draw: the module as it is.
    Never,
    /// The colour draw, from the module that also holds the depth draw.
    Colour,
    Depth,
}

fn blade_pipeline(
    d: &wgpu::Device, draw_layout: &wgpu::PipelineLayout, shape: pages::Shape,
    paged: bool, sample_count: u32, debug_ids: bool,
    receiver: Option<(String, Vec<Option<wgpu::ColorTargetState>>)>,
    // (`--lawn-depth-first`) the colour draw beside a depth draw, or that depth draw
    first: First,
) -> impl Fn() -> wgpu::RenderPipeline + Send + Sync + 'static + use<> {
    let (d, draw_layout) = (d.clone(), draw_layout.clone());
    move || {
        let d = &d;
        let draw_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lawn_blades_draw.wgsl"),
            source: wgpu::ShaderSource::Wgsl(match &receiver {
                Some((src, _)) => std::borrow::Cow::Borrowed(src.as_str()),
                None => {
                    let src = if paged { shape.source(draw_wgsl()) } else { draw_wgsl() };
                    if first == First::Never { src.into() } else { depth_first::source(&src).into() }
                }
            }),
        });
        let color = wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let ids = wgpu::ColorTargetState { format: IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let targets_ids = [Some(color.clone()), Some(ids)];
        let targets = [Some(color)];
        let solid = first == First::Depth;
        let fs_entry = if solid { depth_first::FRAGMENT } else if receiver.is_some() { "lawn_rtg" } else if debug_ids { "lawn_fs_ids" } else { "lawn_fs" };
        let silent = [Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::empty() })];
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lb-draw"),
            layout: Some(&draw_layout),
            vertex: wgpu::VertexState {
                module: &draw_mod,
                entry_point: Some(if paged { "grass_page_vs" } else { "lawn_vs" }),
                compilation_options: Default::default(),
                buffers: &pages::vertex_buffers(paged),
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: if solid { crate::city_solid::BIAS } else { Default::default() },
            }),
            multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &draw_mod,
                entry_point: Some(fs_entry),
                compilation_options: Default::default(),
                targets: if solid { &silent } else if let Some((_, rt)) = &receiver { rt } else if debug_ids { &targets_ids } else { &targets },
            }),
            multiview_mask: None,
            cache: None,
        })
    }
}

impl LawnBladesGpu {
    /// (the lab) The draw pipeline built again from the shader sources in force.
    pub fn lab_draw_build(&self) -> Option<wgpu::RenderPipeline> {
        self.lab_draw.as_ref().map(|b| b())
    }

    /// (the lab) Draw with `p` from now on; returns the pipeline drawn with until now.
    pub fn lab_draw_swap(&mut self, p: wgpu::RenderPipeline) -> wgpu::RenderPipeline {
        std::mem::replace(&mut self.draw_pipe, p)
    }

    /// (the lab) The velocity pass built again from the shader sources in force (None: not made yet).
    pub fn lab_vel_build(&self) -> Option<wgpu::RenderPipeline> {
        self.vel.get().and_then(|v| v.as_ref()).and_then(|_| self.init_velocity())
    }

    /// (the lab) Write velocity with `p` from now on; returns the pipeline used until now.
    pub fn lab_vel_swap(&mut self, p: wgpu::RenderPipeline) -> wgpu::RenderPipeline {
        match self.vel.get_mut() {
            Some(Some(v)) => std::mem::replace(v, p),
            _ => p,
        }
    }

    /// (the lab) The culls (plain, HZB) built again from the shader sources in force.
    pub fn lab_cull_build(&self) -> [wgpu::ComputePipeline; 2] {
        [
            crate::lab::compute_again(&self.device, &self.cull_plain, 1, "lawn_blades_cull.wgsl", cull_plain_wgsl(), "cull"),
            crate::lab::compute_again(&self.device, &self.cull_hzb, 2, "lawn_blades_cull.wgsl (hzb)", cull_hzb_wgsl(), "cull"),
        ]
    }

    /// (the lab) Cull with `p` from now on; returns the pipelines culled with until now.
    pub fn lab_cull_swap(&mut self, [a, b]: [wgpu::ComputePipeline; 2]) -> [wgpu::ComputePipeline; 2] {
        [std::mem::replace(&mut self.cull_plain, a), std::mem::replace(&mut self.cull_hzb, b)]
    }

    pub fn new(
        ctx: &crate::GpuContext,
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
        Some(Self::from_data(ctx, main_bgl, sample_count, debug_ids, data))
    }

    fn from_data(
        ctx: &crate::GpuContext,
        main_bgl: &wgpu::BindGroupLayout,
        sample_count: u32,
        debug_ids: bool,
        data: LawnBladesData,
    ) -> Self {
        let d = &ctx.device;
        use wgpu::BufferUsages as U;
        let init = |label: &str, bytes: &[u8], usage: U| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytes, usage })
        };
        let empty = |label: &str, size: u64, usage: U| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16).next_multiple_of(16), usage, mapped_at_creation: false })
        };

        let (grid, trees) = grid_with_tree_ranges(&data);
        let grid_buf = init("lb-grid", bytemuck::cast_slice(&grid), U::STORAGE);
        let verts_buf = init("lb-verts", bytemuck::cast_slice(&data.verts), U::STORAGE | U::COPY_DST);
        let mask_buf = init("lb-mask", bytemuck::cast_slice(&data.mask), U::STORAGE | U::COPY_DST);
        let photoreal_gpu = data.mask_side == LB_PHOTOREAL_MASK_SIDE && !data.ov_slots.is_empty();
        let ov_slots_buf = if photoreal_gpu {
            init("lb-ov-slots", bytemuck::cast_slice(&data.ov_slots), U::STORAGE | U::COPY_DST)
        } else {
            init("lb-ov-slots-dummy", bytemuck::cast_slice(&[u32::MAX; 4]), U::STORAGE)
        };
        let ov_data_buf = if photoreal_gpu {
            empty("lb-ov-data", (LB_OV_MAX_SLOTS * LB_OV_SLOT_WORDS * 4) as u64, U::STORAGE | U::COPY_DST)
        } else {
            init("lb-ov-data-dummy", bytemuck::cast_slice(&[0u32; 4]), U::STORAGE)
        };
        let wall_mask_buf = if photoreal_gpu && !data.wall_mask.is_empty() {
            init("lb-wall-mask", bytemuck::cast_slice(&data.wall_mask), U::STORAGE | U::COPY_DST)
        } else {
            init("lb-wall-mask-dummy", bytemuck::cast_slice(&[0u32; 4]), U::STORAGE)
        };
        let tree_slice: &[[f32; 4]] = if trees.is_empty() { &[[0.0; 4]] } else { &trees };
        let trees_buf = init("lb-trees", bytemuck::cast_slice(tree_slice), U::STORAGE);
        let tufts_buf = empty("lb-tufts", MAX_VISIBLE as u64 * TUFT_BYTES, U::STORAGE);
        let corners = tuft_indices(photoreal_blades());
        let indices = init("lb-indices", bytemuck::cast_slice(&corners), U::INDEX);
        let draw = wgpu::util::DrawIndexedIndirectArgs { index_count: corners.len() as u32, ..Default::default() };
        let args = init("lb-args", draw.as_bytes(), U::STORAGE | U::INDIRECT | U::COPY_DST);
        let params = empty("lb-params", std::mem::size_of::<LbParams>() as u64, U::UNIFORM | U::COPY_DST);
        let frame = empty("lb-frame", std::mem::size_of::<LbFrame>() as u64, U::UNIFORM | U::COPY_DST);
        let clump_sward = clump_sward_enabled();
        if clump_sward && crate::one_lawn::on() {
            crate::one_lawn::declare();
        }
        let bend_init = LbBendU { meta: [0.0, 0.068, 0.0, 0.0], impulses: [[0.0; 4]; MAX_BEND_IMPULSES] };
        let bend_buf = init("lb-bend", bytemuck::bytes_of(&bend_init), U::UNIFORM | U::COPY_DST);

        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        fn bge(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let cs = wgpu::ShaderStages::COMPUTE;

        let mut cull_entries = vec![
            entry(0, cs, ubuf),
            entry(1, cs, sbuf(true)),
            entry(2, cs, sbuf(true)),
            entry(3, cs, sbuf(true)),
            entry(4, cs, sbuf(false)),
            entry(5, cs, sbuf(false)),
            entry(6, cs, sbuf(true)),
            entry(7, cs, sbuf(true)),
            entry(8, cs, sbuf(true)),
            entry(9, cs, sbuf(true)),
        ];
        if clump_sward {
            let cs_tex = |binding| entry(binding, cs, wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            });
            cull_entries.push(cs_tex(10));
            cull_entries.push(cs_tex(11));
            cull_entries.push(entry(12, cs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)));
        }
        let cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lb-cull-bgl"),
            entries: &cull_entries,
        });
        let hzb_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lb-hzb-bgl"),
            entries: &[
                entry(0, cs, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(1, cs, ubuf),
            ],
        });
        // These placeholders belong to both city bind groups until the
        // shared sward plates are ready. Keep a single view and sampler.
        let atlas = (clump_sward && crate::one_lawn::on() && crate::one_lawn::detail::on())
            .then(|| crate::one_lawn::detail::Atlas::new(d, &ctx.queue));
        let DrawSetup { probe_view, probe_sampler, draw_bg, data_bg, draw_layout,
            draw_bgl, data_bgl, storage } =
            draw_setup(d, main_bgl, &frame, &tufts_buf, &bend_buf, clump_sward, atlas.as_ref());
        let mut cull_bg_entries = vec![
            bge(0, &params),
            bge(1, &grid_buf),
            bge(2, &verts_buf),
            bge(3, &mask_buf),
            bge(4, &args),
            bge(5, &tufts_buf),
            bge(6, &trees_buf),
            bge(7, &ov_slots_buf),
            bge(8, &ov_data_buf),
            bge(9, &wall_mask_buf),
        ];
        if clump_sward {
            cull_bg_entries.push(wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&probe_view) });
            cull_bg_entries.push(wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&probe_view) });
            cull_bg_entries.push(wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::Sampler(&probe_sampler) });
        }
        let cull_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lb-cull-bg"),
            layout: &cull_bgl,
            entries: &cull_bg_entries,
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

        let shape = if clump_sward { pages::Shape::Clump } else { pages::Shape::Tuft(photoreal_blades()) };
        let pages = pages::GrassPages::new(d, shape, &tufts_buf, &args, &draw_bgl, main_bgl, &data_bgl, &hzb_bgl, sample_count == 1 && !debug_ids);
        let paged = pages.is_some();
        // (the resident lab keeps this builder to build the draw again from other shaders)
        let first = !debug_ids && depth_first::wanted();
        let build_draw = blade_pipeline(d,&draw_layout,shape,paged,sample_count,debug_ids,None,if first { First::Colour } else { First::Never });
        let draw_pipe = build_draw();
        // Kept with the colour pipeline it goes before: another one (the lab's) draws alone.
        let depth = first.then(|| (draw_pipe.clone(), blade_pipeline(d,&draw_layout,shape,paged,sample_count,debug_ids,None,First::Depth)()));
        let lab_draw: Option<Box<dyn Fn() -> wgpu::RenderPipeline + Send + Sync>> = crate::lab::enabled().then(|| Box::new(build_draw) as _);

        let bytes = [&grid_buf, &verts_buf, &mask_buf, &ov_slots_buf, &ov_data_buf, &wall_mask_buf, &trees_buf, &tufts_buf, &indices, &args, &params, &frame, &bend_buf]
            .iter()
            .map(|b| b.size())
            .sum::<u64>() + storage + atlas.as_ref().map_or(0, |a| a.bytes);

        Self {
            bytes: bytes + pages.as_ref().map_or(0, |p| p.bytes),
            pages,
            raster: Arc::new(LawnRaster::new(data)),
            grid_buf,
            verts_buf,
            mask_buf,
            ov_slots_buf,
            ov_data_buf,
            wall_mask_buf,
            trees_buf,
            tufts_buf,
            params,
            frame,
            bend_buf,
            clump_sward,
            pbr_layers: [AtomicI32::new(-1), AtomicI32::new(-1), AtomicI32::new(-1), AtomicI32::new(0)],
            args,
            indices,
            cull_bgl,
            cull_bg,
            cull_bg_cc0: OnceLock::new(),
            cull_plain,
            cull_hzb,
            draw_bg,
            data_bg,
            draw_pipe,
            depth,
            lab_draw,
            device: d.clone(),
            draw_layout,
            sample_count,
            debug_ids,
            vel: std::sync::OnceLock::new(),
            camera_late: AtomicBool::new(false),
            active: AtomicBool::new(false),
            casts: AtomicBool::new(false),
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
        paving: LawnPaving<'_>,
    ) {
        if self.raster.overlaps(pack_min, pack_max) {
            let dirty = self.raster.prepare(pack_min, pack_max, verts, paving);
            self.publish_street_pack(queue, dirty);
        }
    }

    pub(crate) fn publish_street_pack(&self, queue: &wgpu::Queue, dirty: StreetPackDirty) {
        let st = self.raster.state.lock().unwrap();
        let LawnMutableState { verts: chunk_verts, mask: chunk_mask, wall_mask, ov_slots, ov_data } = &*st;
        let photoreal = self.raster.mask_side == LB_PHOTOREAL_MASK_SIDE;
        for ci in dirty.verts {
            let base = ci as usize * CHUNK_VERTS;
            queue.write_buffer(
                &self.verts_buf,
                (base * std::mem::size_of::<LbVert>()) as u64,
                bytemuck::cast_slice(&chunk_verts[base..base + CHUNK_VERTS]),
            );
        }
        let mask_words = (self.raster.mask_side * self.raster.mask_side) / 32;
        for ci in dirty.mask {
            let base = ci as usize * mask_words;
            queue.write_buffer(
                &self.mask_buf,
                (base * std::mem::size_of::<u32>()) as u64,
                bytemuck::cast_slice(&chunk_mask[base..base + mask_words]),
            );
        }
        if photoreal {
            for ci in dirty.wall {
                let base = ci as usize * LB_WALL_WORDS;
                queue.write_buffer(
                    &self.wall_mask_buf,
                    (base * std::mem::size_of::<u32>()) as u64,
                    bytemuck::cast_slice(&wall_mask[base..base + LB_WALL_WORDS]),
                );
            }
            for ci in dirty.ov_slots {
                queue.write_buffer(
                    &self.ov_slots_buf,
                    (ci as usize * std::mem::size_of::<u32>()) as u64,
                    bytemuck::bytes_of(&ov_slots[ci as usize]),
                );
            }
            for slot in dirty.ov_data_slots {
                let base = slot as usize * LB_OV_SLOT_WORDS;
                queue.write_buffer(
                    &self.ov_data_buf,
                    (base * std::mem::size_of::<u32>()) as u64,
                    bytemuck::cast_slice(&ov_data[base..base + LB_OV_SLOT_WORDS]),
                );
            }
        }
    }

    /// (`--clump-sward`) Bind the resident 4K CC0 albedo & RHM arrays into the lawn cull pass
    /// once CC0 upload completes so 3D blade culling and coloring volumetize the 4K PBR 1:1.
    pub fn bind_cc0(&self, d: &wgpu::Device, mat: &[wgpu::TextureView; 3], sampler: &wgpu::Sampler) {
        if !self.clump_sward || self.cull_bg_cc0.get().is_some() {
            return;
        }
        let lush = crate::cc0::uv4k_layer_of("clump-sward/lush").map_or(-1, |i| i as i32);
        let worn = crate::cc0::uv4k_layer_of("clump-sward/worn").map_or(-1, |i| i as i32);
        let mulch = crate::cc0::uv4k_layer_of("clump-sward/mulch").map_or(-1, |i| i as i32);
        if lush < 0 || worn < 0 {
            return;
        }
        fn bge(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }
        }
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lb-cull-bg-cc0"),
            layout: &self.cull_bgl,
            entries: &[
                bge(0, &self.params),
                bge(1, &self.grid_buf),
                bge(2, &self.verts_buf),
                bge(3, &self.mask_buf),
                bge(4, &self.args),
                bge(5, &self.tufts_buf),
                bge(6, &self.trees_buf),
                bge(7, &self.ov_slots_buf),
                bge(8, &self.ov_data_buf),
                bge(9, &self.wall_mask_buf),
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&mat[0]) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&mat[2]) },
                wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });
        if self.cull_bg_cc0.set(bg).is_ok() {
            self.pbr_layers[0].store(lush, Ordering::Relaxed);
            self.pbr_layers[1].store(worn, Ordering::Relaxed);
            self.pbr_layers[2].store(mulch, Ordering::Relaxed);
            self.pbr_layers[3].store(1, Ordering::Release);
        }
    }

    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, look: &LookGpu, occlusion: bool, impulses: &[crate::liquid::LiquidImpulse]) {
        if !self.raster.has_lawn_near(cam.eye.x, cam.eye.z) {
            if let Some(p) = &self.pages { p.leave(); }
            self.active.store(false, Ordering::Relaxed);
            return;
        }
        self.active.store(true, Ordering::Relaxed);
        self.camera_late.store(occlusion, Ordering::Relaxed);

        let mut bend = LbBendU::zeroed();
        if self.clump_sward {
            let mut near: Vec<(f32, [f32; 4])> = impulses
                .iter()
                .filter(|imp| imp.vel_s[3] > 0.01 && imp.pos_r[3] > 0.02)
                .filter_map(|imp| {
                    let dx = imp.pos_r[0] - cam.eye.x;
                    let dz = imp.pos_r[2] - cam.eye.z;
                    let d2 = dx * dx + dz * dz;
                    (d2 <= R1_MAX_M * R1_MAX_M).then_some((d2, [imp.pos_r[0], imp.pos_r[1], imp.pos_r[2], imp.pos_r[3].clamp(0.12, 2.5)]))
                })
                .collect();
            if near.len() > MAX_BEND_IMPULSES {
                near.sort_by(|a, b| a.0.total_cmp(&b.0));
                near.truncate(MAX_BEND_IMPULSES);
            }
            bend = LbBendU { meta: [near.len() as f32, 0.068, 0.0, 0.0], impulses: [[0.0; 4]; MAX_BEND_IMPULSES] };
            for (slot, (_, v)) in bend.impulses.iter_mut().zip(near.into_iter()) {
                *slot = v;
            }
            queue.write_buffer(&self.bend_buf, 0, bytemuck::bytes_of(&bend));
        }

        if let Some(p) = &self.pages {
            let (wind, gust) = crate::sky::clock_wind(&look.sky.options(), &look.sky.weather());
            p.update(queue, cam, look, pages::Motion {
                eye: cam.eye.extend(1.0).to_array(),
                wind: [wind[0] as f32, wind[1] as f32, gust as f32, 0.0],
                clock: [(look.sky.world_time() % 3600.0) as f32, 0.0, 0.0, 0.0],
                bend,
            });
        }
        let vp = cam.view_proj();
        let r0_cx = (cam.eye.x / RING0_PITCH_M).floor() as i32 - RING0_HALF_CELLS;
        let r0_cz = (cam.eye.z / RING0_PITCH_M).floor() as i32 - RING0_HALF_CELLS;
        let r1_cx = (cam.eye.x / RING1_PITCH_M).floor() as i32 - RING1_HALF_CELLS;
        let r1_cz = (cam.eye.z / RING1_PITCH_M).floor() as i32 - RING1_HALF_CELLS;

        let pbr_ready = self.pbr_layers[3].load(Ordering::Acquire);
        let pbr_layers = if pbr_ready != 0 {
            [
                self.pbr_layers[0].load(Ordering::Relaxed),
                self.pbr_layers[1].load(Ordering::Relaxed),
                self.pbr_layers[2].load(Ordering::Relaxed),
                1,
            ]
        } else {
            [-1, -1, -1, 0]
        };
        // (`--one-lawn`) the lawn's height and cover, as set
        let lane = if self.clump_sward && crate::one_lawn::on() { crate::one_lawn::live(cam.eye.x as f64, cam.eye.z as f64).cull_lane() } else { 0.0 };
        // Only widen culling for the scoped close-up lawn when the sun pass
        // can use the same bent blade geometry as the color pass.
        let detail = if crate::one_lawn::detail::relief() && self.clump_sward {
            (crate::one_lawn::look_lane_at(cam.eye.x as f64, cam.eye.z as f64) / 128.).floor() / 63.
        } else { 0. };
        let casts = !(self.clump_sward && crate::one_lawn::on()) || detail > 0.;
        // The grid consumes only u32(ring0.w). Its fraction carries the same
        // live strength as the blade and ground shaders, without changing the UBO.
        let fill = if detail > 0. && crate::one_lawn::detail::fine() { detail * 0.5 } else { 0. };
        self.casts.store(casts, Ordering::Relaxed);
        let casters = self.pages.is_some() && look.sun_shadow_active() && casts;
        let p = LbParams {
            planes: if casters {
                pages::caster_planes(cam, look.shadow_refresh().2, 0.36)
            } else {
                frustum_planes(vp).map(|v| v.to_array())
            },
            cam: [cam.eye.x, cam.eye.y, cam.eye.z, lane],
            view_proj: vp.to_cols_array_2d(),
            grid_origin: [self.raster.origin_x, self.raster.origin_z, self.raster.chunk_m, self.raster.step_m],
            grid_dims: [self.raster.grid_w, self.raster.grid_h, MAX_VISIBLE, TOTAL_CANDIDATES],
            ring0: [r0_cx as f32, r0_cz as f32, RING0_PITCH_M, RING0_SIDE as f32 + fill],
            ring1: [r1_cx as f32, r1_cz as f32, RING1_PITCH_M, RING1_SIDE as f32],
            radii: [R0_FADE_START_M, R0_MAX_M, R1_FADE_START_M, R1_MAX_M],
            pbr_layers,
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

    pub(crate) fn has_grass_feedback(&self) -> bool {
        self.pages.is_some()
    }

    pub(crate) fn observe_grass(&self, frame: crate::cluster_draw::PresentedFrame) -> Option<serde_json::Value> {
        self.pages.as_ref()?.observe_grass(frame, self.active.load(Ordering::Relaxed))
    }

    pub(crate) fn encode_grass_feedback(
        &self, enc: &mut wgpu::CommandEncoder, visibility: Option<&wgpu::Buffer>,
        origin: Option<crate::cluster_draw::PresentedFrame>,
    ) {
        if let Some(pages) = &self.pages && self.active.load(Ordering::Relaxed) {
            pages.feedback(enc, visibility, origin);
        }
    }

    pub(crate) fn foliage_diagnostics(&self) -> Option<serde_json::Value> {
        let pages = self.pages.as_ref()?;
        let mut stats = pages.diagnostics(self.active.load(Ordering::Relaxed));
        if self.clump_sward {
            stats["pbr_ready"] = serde_json::json!(self.pbr_layers[3].load(Ordering::Acquire) != 0);
            stats["pbr_layers"] = serde_json::json!(self.pbr_layers[..3].iter().map(|l| l.load(Ordering::Relaxed)).collect::<Vec<_>>());
        }
        Some(stats)
    }

    pub(crate) fn encode_grass_pre(&self, enc: &mut wgpu::CommandEncoder) {
        if let Some(pages) = &self.pages && self.active.load(Ordering::Relaxed) {
            self.encode_roots(enc);
            pages.select(enc);
        }
    }

    pub(crate) fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>, cascade: usize, view: usize, look: &LookGpu, page: Option<usize>) {
        if !self.casts.load(Ordering::Relaxed) {
            return;
        }
        if cascade == 0 && self.active.load(Ordering::Relaxed) && let Some(pages) = &self.pages {
            pages.shadow(pass, view, look, &self.draw_bg, &self.data_bg, page);
        }
    }

    /// (`--posed-page-cull`) Before the sun pages are drawn: each page's own
    /// tufts. False when the pages draw the whole selection.
    pub(crate) fn encode_page_cull(&self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, look: &LookGpu, pages: u32) -> bool {
        let casts = self.casts.load(Ordering::Relaxed);
        let Some(grass) = self.pages.as_ref().filter(|_| casts && crate::props_page_cull::on() && self.active.load(Ordering::Relaxed)) else { return false };
        let at = pages::ReachInputs { frame: &self.frame, sky: &look.sky.uniform, tufts: &self.tufts_buf, bend: &self.bend_buf, views: look.shadow_view_buffer() };
        grass.encode_page_cull(device, queue, enc, &at, pages)
    }

    pub(crate) fn page_cull_counts(&self) -> Option<Vec<serde_json::Value>> {
        self.pages.as_ref().and_then(pages::GrassPages::page_counts)
    }

    pub fn encode_pre(&self, enc: &mut wgpu::CommandEncoder) {
        if let Some(pages) = &self.pages {
            if self.active.load(Ordering::Relaxed) && self.camera_late.load(Ordering::Relaxed) {
                pages.reset_camera(enc);
            }
        } else {
            self.encode_roots(enc);
        }
    }

    fn encode_roots(&self, enc: &mut wgpu::CommandEncoder) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        enc.clear_buffer(&self.args, 4, Some(4)); // only instance_count changes
        if self.pages.is_some() || !self.camera_late.load(Ordering::Relaxed) {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lb-cull-plain"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.cull_plain);
            let bg = self.cull_bg_cc0.get().unwrap_or(&self.cull_bg);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(TOTAL_CANDIDATES.div_ceil(64), 1, 1);
        }
    }

    pub fn cull_camera(&self, pass: &mut wgpu::ComputePass<'_>, hzb_bg: &wgpu::BindGroup) {
        if !self.active.load(Ordering::Relaxed) || !self.camera_late.load(Ordering::Relaxed) {
            return;
        }
        if let Some(pages) = &self.pages {
            return pages.camera(pass, hzb_bg);
        }
        pass.set_pipeline(&self.cull_hzb);
        let bg = self.cull_bg_cc0.get().unwrap_or(&self.cull_bg);
        pass.set_bind_group(0, bg, &[]);
        pass.set_bind_group(1, hzb_bg, &[]);
        pass.dispatch_workgroups(TOTAL_CANDIDATES.div_ceil(64), 1, 1);
    }

    /// (`--lawn-depth-first`) The blades' depth, before `draw`: the same list and groups.
    pub(crate) fn draw_depth_first(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        let Some((_, depth)) = self.depth.as_ref().filter(|(colour, _)| *colour == self.draw_pipe && depth_first::drawing()) else { return };
        if self.active.load(Ordering::Relaxed) {
            self.issue(pass, look, depth);
            depth_first::DRAWS.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) -> bool {
        if !self.active.load(Ordering::Relaxed) {
            return false;
        }
        self.issue(pass, look, &self.draw_pipe);
        true
    }

    fn issue(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, pipeline: &wgpu::RenderPipeline) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.draw_bg, &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &self.data_bg, &[]);
        if let Some(pages) = &self.pages {
            pages.draw(pass);
        } else {
            pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed_indirect(&self.args, 0);
        }
    }

    fn init_velocity(&self) -> Option<wgpu::RenderPipeline> {
        if self.sample_count != 1 || self.debug_ids {
            return None;
        }
        let module = crate::pipeline_threads::module(&self.device, Some("lawn_blades_velocity.wgsl"), &velocity_wgsl());
        let targets = [Some(wgpu::ColorTargetState {
            format: crate::sky::vel_format(),
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let fs_entry = if photoreal_blades() { "lawn_vel_pr_fs" } else { "lawn_vel_fs" };
        Some(self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lb-velocity"),
            layout: Some(&self.draw_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("lawn_vel_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 4, slope_scale: 1.0, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(fs_entry),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        }))
    }

    /// Inside the `sky-velocity` pass (Rg16Float, read-only city depth): emit screen-space motion
    /// vectors for wind-animated 3D manicured lawn grass blades.
    pub fn draw_velocity(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        if (self.clump_sward && self.pages.is_none()) || !self.active.load(Ordering::Relaxed) || self.sample_count != 1 || self.debug_ids {
            return;
        }
        if let Some(pages) = &self.pages {
            return pages.velocity(pass, look, &self.draw_bg, &self.data_bg);
        }
        let Some(pipe) = self.vel.get_or_init(|| self.init_velocity()).as_ref() else {
            return;
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &self.draw_bg, &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &self.data_bg, &[]);
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed_indirect(&self.args, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_tuft_preserves_each_triangle_for_every_blade_shape() {
        // Corner identities in lawn_vs, including the collapsed triangles and
        // the legacy flower's repeated centre and closing petal.
        let ribbon = [0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 4, 5, 6];
        let blossom = [0, 1, 2, 1, 3, 2, 4, 5, 6, 5, 7, 6, 8, 8, 8];
        let leaf = [0, 1, 2, 1, 3, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4];
        let fan = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, 0, 5, 1];
        for photoreal in [false, true] {
            let indices = tuft_indices(photoreal);
            for (i, &vertex) in indices.iter().enumerate() {
                let j = vertex as usize;
                assert_eq!(i / 15, j / 15);
                let variant = match (photoreal, i / 15) {
                    (true, 0 | 1) => blossom,
                    (true, 2) => leaf,
                    (false, 3) => fan,
                    _ => ribbon,
                };
                assert_eq!(ribbon[i % 15], ribbon[j % 15]);
                assert_eq!(variant[i % 15], variant[j % 15]);
            }
            assert!(indices.into_iter().collect::<HashSet<_>>().len() <= 38);
        }
    }

    #[test]
    fn local_tree_ranges_match_a_full_scan_across_chunk_boundaries() {
        let verts = make_grid(-128.0, -128.0, 8.0, |_, _| 20.0, pack_rgba(84, 120, 62, 255));
        let tile = GpuObject::new(ObjectKind::Terrain, [-128.0, 20.0, -128.0], [128.0, 20.0, 128.0], 0, 0, 0);
        let mut data = LawnBladesData::build_with(&[tile], &verts, &[], false, None).unwrap();
        data.trees = vec![
            [0.0, 0.0, 0.3, 3.0],
            [-1.0, 2.0, 0.4, 4.0],
            [-126.0, -124.0, 0.3, 3.0],
            [67.0, 60.0, 0.5, 6.0],
        ];
        let (grid, trees) = grid_with_tree_ranges(&data);
        let (cells, offsets) = grid.split_at(data.grid.len());
        assert_eq!(cells, data.grid);
        assert_eq!(offsets.len(), data.chunk_count as usize + 1);
        assert_eq!(offsets.last().copied(), Some(trees.len() as u32));
        assert!(offsets.windows(2).any(|r| r[0] == r[1]), "distant chunks should skip all rings");
        for z in -128..128 {
            for x in -128..128 {
                let chunk = cells[((z + 128) / 64 * 4 + (x + 128) / 64) as usize] as usize;
                let local = &trees[offsets[chunk] as usize..offsets[chunk + 1] as usize];
                let affects = |t: &&[f32; 4]| (x as f32 - t[0]).abs().max((z as f32 - t[1]).abs()) <= t[3] + 2.0;
                assert!(local.iter().filter(affects).eq(data.trees.iter().filter(affects)), "at {x}, {z}");
            }
        }
    }

    fn pack_rgba(r: u8, g: u8, b: u8, a: u8) -> u32 {
        (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | ((a as u32) << 24)
    }

    /// Pass C on every core sets the same mask and wall bits as on one thread:
    /// hundreds of overlapping buildings, walls, walks and street strips over
    /// one lawn chunk, with and without the photoreal masks.
    #[test]
    fn hardscape_masks_on_every_core_match_one_thread_bit_for_bit() {
        let green = pack_rgba(90, 145, 58, 255);
        let grey = pack_rgba(140, 138, 132, 255);
        let mut verts = Vec::new();
        for gz in 0..CHUNK_SIDE {
            for gx in 0..CHUNK_SIDE {
                verts.push(Vertex { pos: [gx as f32 * 8.0, 20.0 + 0.05 * gx as f32, gz as f32 * 8.0], normal: 0, color: green });
            }
        }
        let mut objs = vec![GpuObject::new(ObjectKind::Terrain, [0.0, 20.0, 0.0], [256.0, 21.6, 256.0], 0, 0, 0)];
        let mut indices = Vec::new();
        let mut seed = 0x2545_f491_u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let kinds = [ObjectKind::Building, ObjectKind::Street, ObjectKind::Kit, ObjectKind::Model, ObjectKind::Skirt, ObjectKind::StreetPaint];
        for i in 0..600 {
            let kind = kinds[i % kinds.len()];
            let (x, z) = (next() * 250.0, next() * 250.0);
            let (w, d) = (0.5 + next() * 12.0, 0.5 + next() * 12.0);
            let (y0, y1) = (19.5 + next() * 1.5, 19.5 + next() * 4.0);
            let bv = verts.len() as i32;
            let first = indices.len() as u32;
            for p in [[x, y0, z], [x + w, y1, z], [x + w, y1, z + d], [x, y0, z + d]] {
                verts.push(Vertex { pos: p, normal: 0, color: grey });
            }
            indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
            objs.push(GpuObject::new(kind, [x, y0.min(y1), z], [x + w, y0.max(y1), z + d], first, 6, bv));
        }
        for photoreal in [false, true] {
            let build = |threads: bool| {
                sward::with_lawn_photoreal(photoreal, || {
                    with_lawn_mask_threads(threads, || LawnBladesData::build_with(&objs, &verts, &indices, false, None).expect("lawn"))
                })
            };
            let (one, all) = (build(false), build(true));
            assert!(one.mask.iter().any(|&w| w != 0), "the hardscape masks some lawn (photoreal {photoreal})");
            assert!(one.mask == all.mask, "the same mask bits (photoreal {photoreal})");
            assert!(one.wall_mask == all.wall_mask, "the same wall bits (photoreal {photoreal})");
            if photoreal {
                assert!(one.wall_mask.iter().any(|&w| w != 0), "some walls are marked");
            }
        }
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
    fn streamed_paving_matches_full_chunk_scan() {
        // Deliberately include both windings, triangles cut by the chunk edge,
        // almost horizontal and vertical spans, and a wall with no plan area.
        let (x, z) = (-5050.125_f32, 2000.25_f32);
        let faces = [
            [(-1., 2.), (63., 61.), (3., 3.)],
            [(43., -2.), (13., 66.), (41., -2.)],
            [(62., 12.063), (0., 12.06), (26., 12.064)],
            [(39.063, -1.), (39.064, 63.), (39.061, 23.)],
            [(64., 0.), (0., 64.), (0., 64.)],
            [(4., 4.), (48., 0.), (1., 27.)],
        ];
        for (side, height, margin) in [(MASK_SIDE, 0.15, 0.08), (LB_PHOTOREAL_MASK_SIDE, 0.12, 0.004), (LB_PHOTOREAL_MASK_SIDE, 0.69, 0.025)] {
            let photoreal = side == LB_PHOTOREAL_MASK_SIDE;
            let mut mask = vec![0; side * side / 32];
            let mut walls = vec![0; LB_WALL_WORDS];
            let mut expect = mask.clone();
            let mut expect_walls = walls.clone();
            let step = 64.0 / side as f32;
            for face in faces {
                let points = face.map(|(dx, dz)| [x + dx, height, z + dz]);
                let verts = points.map(|pos| Vertex { pos, normal: 0, color: 0 });
                apply_street_pack_into(
                    x, z, 64.0, 2.0, 1, 1, &[0], &mut [LbVert { y: 0.0, packed: 0 }; CHUNK_VERTS], &mut mask,
                    &mut walls, &mut [], &mut vec![], side, photoreal, [x, 0.0, z], [x + 64.0, 1.0, z + 64.0],
                    &verts, &[], &[0, 1, 2], &[],
                );
                for mz in 0..side {
                    for mx in 0..side {
                        let px = x + (mx as f32 + 0.5) * step;
                        let pz = z + (mz as f32 + 0.5) * step;
                        if point_in_or_near_tri_2d(px, pz, points[0], points[1], points[2], margin * margin) {
                            let bit = mz * side + mx;
                            expect[bit / 32] |= 1 << (bit % 32);
                            if photoreal && height > 0.22 {
                                let scale = side / LB_WALL_SIDE;
                                set_wall_bit(&mut expect_walls, 0, mx / scale, mz / scale);
                            }
                        }
                    }
                }
                assert!(mask == expect, "footprint differs at {side} for {face:?}");
                assert!(walls == expect_walls, "wall bits differ at {side} for {face:?}");
            }
        }
    }

    #[test]
    fn skirt_neighbourhood_uses_highest_lip_and_stops_at_chunk_edges() {
        let mut heights = SkirtHeights::default();
        let hi = LB_OV_SIDE - 1;
        let lips = [(0, 0, -1.5), (hi, hi, 0.5), (hi, 0, 7.0), (0, hi, 13.0),
                    (30, 22, 1.5), (32, 24, 4.0), (31, 23, 2.0), (32, 24, 3.5)];
        for (x, z, y) in lips {
            heights.record(x, z, y);
        }
        for z in 0..LB_OV_SIDE {
            for x in 0..LB_OV_SIDE {
                let expected = lips.iter()
                    .filter(|(ox, oz, _)| x.abs_diff(*ox) <= 1 && z.abs_diff(*oz) <= 1)
                    .map(|&(_, _, y)| y)
                    .fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(heights.near(x, z), expected, "overlay cell {x}, {z}");
            }
        }
    }

    #[test]
    fn streamed_paving_preserves_margin_on_a_nearly_collinear_curb() {
        // On this four-centimetre end edge, computing winding around
        // different vertices gives opposite signs at f32 precision.
        let a = [0.42550737, 0., -0.018333912];
        let b = [8.135016, 0., 3.348947];
        let c = [8.093844, 0., 3.3309646];
        let margin = 0.025;
        let d2 = paving_distance_sq(1.8003142, 0.55485964, a, b, c, margin + 16. * f32::EPSILON * 9.);
        assert!(d2 <= margin * margin);
    }

    #[test]
    fn streamed_paving_diagonal_overlay_keeps_the_whole_bank_and_its_edges() {
        let side = LB_PHOTOREAL_MASK_SIDE;
        let points = [[-5., 20.12, 2.], [65., 20.12, 61.], [-3., 20.12, 6.]];
        let verts = points.map(|pos| Vertex { pos, normal: 0, color: 0 });
        let mut slots = [u32::MAX];
        let mut data = vec![];
        let dirty = apply_street_pack_into(
            0., 0., 64., 2., 1, 1, &[0], &mut [LbVert { y: 20., packed: 0 }; CHUNK_VERTS],
            &mut vec![0; side * side / 32], &mut [0; LB_WALL_WORDS], &mut slots, &mut data,
            side, true, [-5., 20., 2.], [65., 21., 61.], &verts, &[0, 1, 2], &[], &[],
        );
        assert_eq!(dirty.ov_data_slots, [0]);
        for oz in 0..LB_OV_SIDE {
            for ox in 0..LB_OV_SIDE {
                let px = (ox as f32 + 0.5) * 64. / LB_OV_SIDE as f32;
                let pz = (oz as f32 + 0.5) * 64. / LB_OV_SIDE as f32;
                let expected = point_in_or_near_tri_2d(px, pz, points[0], points[1], points[2], 0.08 * 0.08);
                assert_eq!(read_ov_u16(&data, slots[0], ox, oz) & 1 != 0, expected, "overlay at {ox},{oz}");
            }
        }
    }

    #[test]
    fn streamed_steps_stay_clear_when_a_bank_overlaps_their_edge() {
        let side = LB_PHOTOREAL_MASK_SIDE;
        let mut data = LawnBladesData {
            origin_x: 0., origin_z: 0., chunk_m: 64., step_m: 2., grid_w: 1, grid_h: 1, grid: vec![0],
            verts: vec![LbVert { y: 20., packed: 0 }; CHUNK_VERTS], mask_side: side,
            mask: vec![0; side * side / 32], wall_mask: vec![0; LB_WALL_WORDS],
            ov_slots: vec![0], ov_data: vec![0; LB_OV_SLOT_WORDS], trees: vec![], chunk_count: 1,
        };
        data.ov_data[0] = 20_f32.to_bits();
        for oz in 0..4 {
            for ox in 0..6 {
                write_ov_u16(&mut data.ov_data, 0, ox, oz, pack_ov_cell(true, true, 20.25, 20.));
            }
        }
        // The same buried paving extends beyond the step on the right.
        let v = [[0.,20.,0.], [1.,20.,0.], [1.,20.,1.], [0.,20.,1.], [1.5,20.,0.], [1.5,20.,1.]]
            .map(|pos| Vertex { pos, normal: 0, color: 0 });
        let regular = [0,1,2, 2,3,0, 1,4,5, 5,2,1];
        let paving = LawnPaving { ground: &[], street: &regular, steps: &regular[..6] };
        let apply = |data: &mut LawnBladesData| {
            data.apply_street_paving_cpu([0.,20.,0.], [1.5,20.,1.], &v, paving)
        };
        let (_, dirty) = apply(&mut data);
        assert_eq!(dirty, [0]);
        for row in 0..8 {
            assert_eq!(data.mask[row * side / 32], 0xff, "bank at row {row}");
        }
        assert_eq!(data.mask[8 * side / 32], 0);
        assert!(data.wall_mask.iter().all(|&w| w == 0));
        assert!(apply(&mut data).1.is_empty());
        // The terrain lattice also spans drops greater than one step.
        for y in [17., 23.] {
            data.mask.fill(0);
            data.ov_slots.fill(u32::MAX);
            data.verts.fill(LbVert { y, packed: 0 });
            assert_eq!(apply(&mut data).1, [0]);
            for row in 0..8 {
                assert_eq!(data.mask[row * side / 32], 0xff);
            }
            assert!(data.wall_mask.iter().all(|&w| w == 0));
        }
    }

    #[test]
    fn streamed_paving_preserves_buried_grass_at_neighboring_overlay_cells() {
        let side = LB_PHOTOREAL_MASK_SIDE;
        let verts = [[0., 20., 0.], [4., 20., 0.], [0., 20., 4.]].map(|pos| Vertex { pos, normal: 0, color: 0 });
        let mut mask = vec![0; side * side / 32];
        let mut data = vec![0; LB_OV_SLOT_WORDS];
        data[0] = 20_f32.to_bits();
        for ox in [1, 3] {
            write_ov_u16(&mut data, 0, ox, 0, pack_ov_cell(true, true, 20.25, 20.));
        }
        apply_street_pack_into(
            0., 0., 64., 2., 1, 1, &[0], &mut [LbVert { y: 20., packed: 0 }; CHUNK_VERTS],
            &mut mask, &mut [0; LB_WALL_WORDS], &mut [0], &mut data,
            side, true, [0., 20., 0.], [4., 20., 4.], &verts, &[], &[0, 1, 2], &[],
        );
        assert_eq!(mask[0] & 0xff, 0b0011_0011);
        assert_eq!(mask[side / 32] & 0xff, 0b0011_0011);
        assert_eq!(mask[2 * side / 32] & 0xff, 0xff);
    }

    #[test]
    fn streamed_paving_samples_signed_overlay_heights_at_chunk_edges() {
        let base = 35.0_f32;
        let mut overlay = vec![0; LB_OV_SLOT_WORDS];
        overlay[0] = base.to_bits();
        let last = LB_OV_SIDE - 1;
        for (x, z, y) in [(0, 0, 3.), (1, 1, 27.), (2, 0, 40.), (last, last, 32.)] {
            write_ov_u16(&mut overlay, 0, x, z, pack_ov_cell(true, x == 1, y, base));
        }
        let sample = |x, z| sample_ov_near_max_y(&[0], &overlay, 0, x, z, LB_PHOTOREAL_MASK_SIDE);
        assert_eq!(sample(0, 0), Some(27.));
        assert_eq!(sample(3, 0), Some(40.));
        assert_eq!(sample(2 * last + 1, 2 * last), Some(32.));
        assert_eq!(sample(0, 2 * last), None);
        assert_eq!(sample(2 * last, 0), None);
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
    fn photoreal_mask_512_tight_curb_margin_and_sloped_shoulder() {
        let grass_col = pack_rgba(84, 120, 62, 255);
        sward::with_lawn_photoreal(true, || {
            let mut verts = make_grid(0.0, 0.0, 8.0, |_, _| 20.0, grass_col);
            // Tilt one interior vertex to a ~53 deg sloped median shoulder (ny = 0.60)
            let slope_n = eo_assets::glb::pack_normal(glam::Vec3::new(0.8, 0.6, 0.0).normalize());
            verts[4 * CHUNK_SIDE + 4].normal = slope_n;
            let tile = GpuObject::new(ObjectKind::Terrain, [0.0, 20.0, 0.0], [256.0, 20.0, 256.0], 0, 0, 0);
            let mut data = LawnBladesData::from_scene(&[tile], &verts, &[]).expect("photoreal lawn data");
            assert_eq!(data.mask_side, LB_PHOTOREAL_MASK_SIDE);
            assert_eq!(data.mask.len(), data.chunk_count as usize * ((LB_PHOTOREAL_MASK_SIDE * LB_PHOTOREAL_MASK_SIDE) / 32));

            // Sloped median shoulder vertex (ny=0.60) keeps lawn weight active under photoreal.
            let c0 = data.grid[0] as usize;
            let slope_v = data.verts[c0 * CHUNK_VERTS + 16 * CHUNK_SIDE + 16];
            let lw = ((slope_v.packed >> 24) & 0xff) as f32 / 255.0;
            assert!(lw > 0.8, "expected sloped shoulder lawn_w preserved under photoreal, got {lw}");

            // Stream a curb/sidewalk starting at x = 30.0 m; 15 cm outside (29.85 m) must remain unmasked!
            let n_up = eo_assets::glb::pack_normal(glam::Vec3::Y);
            let pverts = vec![
                Vertex { pos: [30.0, 20.12, 10.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
                Vertex { pos: [34.0, 20.12, 10.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
                Vertex { pos: [34.0, 20.12, 40.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
                Vertex { pos: [30.0, 20.12, 40.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
            ];
            let street_idx = [0u32, 1, 2, 0, 2, 3];
            let (_, dm) = data.apply_street_pack_cpu([30.0, 20.0, 10.0], [34.0, 20.2, 40.0], &pverts, &[], &street_idx);
            assert_eq!(dm, vec![0]);

            let mask_words = (data.mask_side * data.mask_side) / 32;
            let mask_scale = data.mask_side as f32 / data.chunk_m;
            let is_masked = |wx: f32, wz: f32| -> bool {
                let mx = (wx * mask_scale).floor() as usize;
                let mz = (wz * mask_scale).floor() as usize;
                let bit = mz * data.mask_side + mx;
                (data.mask[c0 * mask_words + (bit >> 5)] & (1u32 << (bit & 31))) != 0
            };
            assert!(is_masked(30.10, 25.0), "sidewalk interior must be masked");
            assert!(!is_masked(29.85, 25.0), "grass 15 cm outside curb must stay unmasked under 512x512 mask");
        });
    }

    #[test]
    fn photoreal_overlay_captures_sub2m_curb_slope_and_wall_classification() {
        // Verify signed 14-bit 4 mm height delta packing round-trips accurately across +/-20 m.
        for &(base, y, grass) in &[(22.0f32, 22.42f32, true), (22.0, 21.65, false), (45.0, 28.12, true), (45.0, 61.88, true)] {
            let raw = pack_ov_cell(true, grass, y, base);
            let (uy, ug) = unpack_ov_cell(raw, base).expect("valid overlay cell");
            assert_eq!(ug, grass);
            assert!((uy - y).abs() <= 0.0025, "expected {y}, got {uy}");
        }
        assert!(unpack_ov_cell(0, 22.0).is_none());

        let grass_col = pack_rgba(84, 120, 62, 255);
        sward::with_lawn_photoreal(true, || {
            let verts = make_grid(0.0, 0.0, 8.0, |_, _| 20.0, grass_col);
            let tile = GpuObject::new(ObjectKind::Terrain, [0.0, 20.0, 0.0], [256.0, 20.0, 256.0], 0, 0, 0);
            let mut data = LawnBladesData::from_scene(&[tile], &verts, &[]).expect("photoreal lawn data");
            let c0 = data.grid[0] as usize;

            // Narrow 0.6 m sloped median `ground_overlay` bank rising +0.42 m between 2.0 m vertices
            // (`x = 10.4` to `x = 11.0`), bordered by a flush curb at `x = 11.0..11.2, y = 20.44`
            // AND a tall vertical retaining wall at `x = 20.0..20.5, y = 20.0..20.90`.
            let n_up = eo_assets::glb::pack_normal(glam::Vec3::Y);
            let pverts = vec![
                // Sloped grassy ground_overlay bank (0..4): rises 20.00 -> 20.42 across x=[10.4, 11.0]
                Vertex { pos: [10.4, 20.00, 10.0], normal: n_up, color: grass_col },
                Vertex { pos: [11.0, 20.42, 10.0], normal: n_up, color: grass_col },
                Vertex { pos: [11.0, 20.42, 20.0], normal: n_up, color: grass_col },
                Vertex { pos: [10.4, 20.00, 20.0], normal: n_up, color: grass_col },
                // Flush curb top (4..8): y=20.44 (only +0.02 m above the sloped bank top -> NOT a wall!)
                Vertex { pos: [11.0, 20.44, 10.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
                Vertex { pos: [11.2, 20.44, 10.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
                Vertex { pos: [11.2, 20.44, 20.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
                Vertex { pos: [11.0, 20.44, 20.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
                // Tall retaining wall (8..12): y=20.90 (+0.90 m above lawn -> MUST set wall_mask!)
                Vertex { pos: [20.0, 20.90, 10.0], normal: n_up, color: pack_rgba(150, 150, 145, 255) },
                Vertex { pos: [20.5, 20.90, 10.0], normal: n_up, color: pack_rgba(150, 150, 145, 255) },
                Vertex { pos: [20.5, 20.90, 20.0], normal: n_up, color: pack_rgba(150, 150, 145, 255) },
                Vertex { pos: [20.0, 20.90, 20.0], normal: n_up, color: pack_rgba(150, 150, 145, 255) },
            ];
            let g_idx = [0u32, 1, 2, 0, 2, 3];
            let s_idx = [4u32, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11];
            data.apply_street_pack_cpu([10.0, 20.0, 10.0], [21.0, 21.0, 20.0], &pverts, &g_idx, &s_idx);

            let slot = data.ov_slots[c0];
            assert_ne!(slot, u32::MAX, "overlay slot must be allocated for chunk 0");
            let base_y = f32::from_bits(data.ov_data[slot as usize * LB_OV_SLOT_WORDS]);
            // Mid-slope sample at x=10.875 m (between 2.0 m vertices 10.0 and 12.0!) must capture raised bank height (~20.33 m) + grass flag.
            let ox = ((10.875 / data.chunk_m) * LB_OV_SIDE as f32).floor() as usize;
            let oz = ((15.0 / data.chunk_m) * LB_OV_SIDE as f32).floor() as usize;
            let (ov_y, ov_grass) = unpack_ov_cell(read_ov_u16(&data.ov_data, slot, ox, oz), base_y).expect("sloped bank cell valid");
            assert!(ov_grass, "sloped grassy bank must carry grass flag");
            assert!(ov_y > 20.25 && ov_y < 20.42, "expected sloped bank height ~20.33, got {ov_y}");

            let is_wall_at = |wx: f32, wz: f32| -> bool {
                let ix = ((wx / data.chunk_m) * LB_WALL_SIDE as f32).floor() as usize;
                let iz = ((wz / data.chunk_m) * LB_WALL_SIDE as f32).floor() as usize;
                let bit = iz * LB_WALL_SIDE + ix;
                (data.wall_mask[c0 * LB_WALL_WORDS + (bit >> 5)] & (1u32 << (bit & 31))) != 0
            };
            assert!(!is_wall_at(11.1, 15.0), "flush curb meeting raised sloped bank must NOT be classified as a vertical wall");
            assert!(is_wall_at(20.25, 15.0), "0.90 m tall retaining wall MUST be classified in wall_mask");
        });
    }

    #[test]
    fn photoreal_sloping_flush_sidewalk_not_wall_and_buried_paving_unmasked() {
        let grass_col = pack_rgba(84, 120, 62, 255);
        sward::with_lawn_photoreal(true, || {
            // Sloping hillside rising 0.08 m/m along Z (e.g. Dolores St 8% grade!)
            let verts = make_grid(0.0, 0.0, 8.0, |_, z| 20.0 + z * 0.08, grass_col);
            let tile = GpuObject::new(ObjectKind::Terrain, [0.0, 20.0, 0.0], [256.0, 45.0, 256.0], 0, 0, 0);
            let mut data = LawnBladesData::from_scene(&[tile], &verts, &[]).expect("photoreal lawn data");
            let c0 = data.grid[0] as usize;
            let n_up = eo_assets::glb::pack_normal(glam::Vec3::Y);
            // 10 m long flush sidewalk strip along z=[10, 20] rising 0.80 m from 20.82 to 21.62
            // (its uphill tmax_y is +0.82 m above its downhill end, yet it is flush everywhere!)
            // plus a raised grassy ground_overlay at x=[30, 32], z=[10, 20] sitting +0.25 m above a buried paving skirt.
            let pverts = vec![
                // Sloping flush sidewalk (0..4): x=[10, 13], z=[10, 20], flush +0.02 m above terrain
                Vertex { pos: [10.0, 20.82, 10.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
                Vertex { pos: [13.0, 20.82, 10.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
                Vertex { pos: [13.0, 21.62, 20.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
                Vertex { pos: [10.0, 21.62, 20.0], normal: n_up, color: pack_rgba(180, 180, 175, 255) },
                // Raised grassy ground_overlay (4..8): x=[30, 32], z=[10, 20], +0.25 m above terrain
                Vertex { pos: [30.0, 21.05, 10.0], normal: n_up, color: grass_col },
                Vertex { pos: [32.0, 21.05, 10.0], normal: n_up, color: grass_col },
                Vertex { pos: [32.0, 21.85, 20.0], normal: n_up, color: grass_col },
                Vertex { pos: [30.0, 21.85, 20.0], normal: n_up, color: grass_col },
                // Buried street skirt under the raised grass bank (8..12): -0.20 m below the grass bank!
                Vertex { pos: [30.0, 20.85, 10.0], normal: n_up, color: pack_rgba(160, 160, 160, 255) },
                Vertex { pos: [32.0, 20.85, 10.0], normal: n_up, color: pack_rgba(160, 160, 160, 255) },
                Vertex { pos: [32.0, 21.65, 20.0], normal: n_up, color: pack_rgba(160, 160, 160, 255) },
                Vertex { pos: [30.0, 21.65, 20.0], normal: n_up, color: pack_rgba(160, 160, 160, 255) },
            ];
            let g_idx = [4u32, 5, 6, 4, 6, 7];
            let s_idx = [0u32, 1, 2, 0, 2, 3, 8, 9, 10, 8, 10, 11];
            data.apply_street_pack_cpu([10.0, 20.0, 10.0], [32.0, 22.0, 20.0], &pverts, &g_idx, &s_idx);

            let is_wall_at = |wx: f32, wz: f32| -> bool {
                let ix = ((wx / data.chunk_m) * LB_WALL_SIDE as f32).floor() as usize;
                let iz = ((wz / data.chunk_m) * LB_WALL_SIDE as f32).floor() as usize;
                let bit = iz * LB_WALL_SIDE + ix;
                (data.wall_mask[c0 * LB_WALL_WORDS + (bit >> 5)] & (1u32 << (bit & 31))) != 0
            };
            let mask_words = (data.mask_side * data.mask_side) / 32;
            let mask_scale = data.mask_side as f32 / data.chunk_m;
            let is_masked = |wx: f32, wz: f32| -> bool {
                let mx = (wx * mask_scale).floor() as usize;
                let mz = (wz * mask_scale).floor() as usize;
                let bit = mz * data.mask_side + mx;
                (data.mask[c0 * mask_words + (bit >> 5)] & (1u32 << (bit & 31))) != 0
            };
            // Downhill end of 8%-grade flush sidewalk must be masked, yet NOT flagged in wall_mask!
            assert!(is_masked(11.5, 11.0), "sloping flush sidewalk must still be masked");
            assert!(!is_wall_at(11.5, 11.0), "sloping flush sidewalk must NOT set wall_mask via uphill tmax_y");
            // Buried paving sitting below raised grassy ground_overlay must NOT mask out grass on top!
            assert!(!is_masked(31.0, 15.0), "buried street skirt below raised grassy ground_overlay must not mask grass");
        });
    }

    #[test]
    fn natural_grass_gpu_returns_stable_park_samples() {
        use crate::{GpuContext, GpuOptions};
        use wgpu::BufferUsages as U;
        let opts = GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("grass field GPU test skipped: {e}");
                return;
            }
            Err(e) => panic!("{e:#}"),
        };
        let d = &ctx.device;
        let src = concat!(include_str!("grass_field.wgsl"), r#"
@group(0) @binding(0) var<storage, read_write> samples: array<vec4<f32>>;
@compute @workgroup_size(32)
fn sample_park(@builtin(global_invocation_id) id: vec3<u32>) {
    let centre = select(vec2<f32>(-1302.0,244.0), vec2<f32>(-3493.0,711.0), id.x >= 128u);
    let p = centre + vec2<f32>(f32(id.x % 128u) * 0.28, 0.0);
    let a = grass_field(p);
    let b = grass_field_filtered(p,0.0);
    let c = grass_field(p + vec2<f32>(0.001,0.0));
    samples[id.x] = vec4<f32>(grass_keep(a,0.0), grass_height(a,0.0),
        abs(a.wear-b.wear) + abs(a.moisture-b.moisture), abs(a.wear-c.wear));
}
"#);
        let module = crate::pipeline_threads::module(&d, None, &src);
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some("sample_park"),
            compilation_options: Default::default(), cache: None,
        });
        let run = || {
            let make = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4096, usage, mapped_at_creation: false });
            let out = make(U::STORAGE | U::COPY_SRC);
            let read = make(U::COPY_DST | U::MAP_READ);
            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipe.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }],
            });
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(8,1,1);
            }
            enc.copy_buffer_to_buffer(&out, 0, &read, 0, 4096);
            ctx.queue.submit([enc.finish()]);
            bytemuck::pod_collect_to_vec::<u8, [f32; 4]>(&crate::read_mapped(&ctx, &read).unwrap())
        };
        let a = run();
        assert_eq!(a, run());
        for park in a.chunks_exact(128) {
            assert!(park.iter().any(|s| (s[0] - park[0][0]).abs() > 0.02));
            for &[keep, height, delta, step] in park {
                assert!((0.0..=1.0).contains(&keep) && height > 0.0 && height <= 1.01);
                assert!(delta < 1e-6 && step < 0.015);
            }
        }
    }

    #[test]
    fn natural_grass_shares_the_field_and_preserves_both_instance_layouts() {
        use crate::look::{NATURE_ALL, ShaderFeatures, with_shader_features};
        use wgpu::naga;
        for turf_sward in [false, true] {
            let (name, stride) = if turf_sward { ("SwClump", 48) } else { ("LbTuft", TUFT_BYTES) };
            for natural_grass in [false, true] {
                let features = ShaderFeatures { nature: NATURE_ALL, turf_sward, natural_grass, ..ShaderFeatures::ALL };
                with_shader_features(features, || {
                    let sources = if turf_sward {
                        [sward::cull_plain_wgsl(), sward::cull_hzb_wgsl(), sward::draw_wgsl()]
                    } else {
                        [cull_plain_wgsl(), cull_hzb_wgsl(), draw_wgsl()]
                    };
                    for (label, src) in ["plain", "hzb", "draw"].into_iter().zip(sources) {
                        let tag = format!("{name} {label} natural_grass={natural_grass}");
                        // Regular blades consume precomputed pigment only. The sward's
                        // floor also samples the shared field in its fragment shader.
                        let needs_field = label != "draw" || turf_sward;
                        assert_eq!(src.matches("fn grass_field(").count(), usize::from(natural_grass && needs_field), "{tag}");
                        if label == "draw" && !turf_sward {
                            assert!(!src.contains("@location(6) @interpolate(flat) pigment"), "{tag}");
                            assert_eq!(src.contains("f32(tuft.pigment)"), natural_grass, "{tag}");
                        }
                        if label != "draw" {
                            assert_eq!(src.contains("grass_keep("), natural_grass, "{tag}");
                        }
                        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{tag}: {}", e.emit_to_string(&src)));
                        let instance = module.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).unwrap().1;
                        let naga::TypeInner::Struct { span, .. } = &instance.inner else { panic!("{tag}") };
                        assert_eq!(u64::from(*span), stride, "{tag}");
                        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                            .validate(&module)
                            .unwrap_or_else(|e| panic!("{tag}: {}", e.emit_to_string(&src)));
                    }
                });
            }
        }
    }

    #[test]
    fn wgsl_shaders_parse_and_validate() {
        use wgpu::naga;
        let validate = |label: &str, src: &str| {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            let tuft = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("LbTuft")).unwrap().1;
            let naga::TypeInner::Struct { span, .. } = &tuft.inner else { panic!("tuft layout") };
            assert_eq!(u64::from(*span), TUFT_BYTES, "{label}: storage stride");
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
            ("CLUMP_SWARD + NATURE_TURF", crate::look::ShaderFeatures { clump_sward: true, nature: crate::look::NATURE_TURF, ..crate::look::ShaderFeatures::NONE }),
            ("CLUMP_SWARD + ALL + NATURE_ALL", crate::look::ShaderFeatures { clump_sward: true, nature: crate::look::NATURE_ALL, ..crate::look::ShaderFeatures::ALL }),
            ("CLUMP_SWARD + NATURAL_GRASS", crate::look::ShaderFeatures { clump_sward: true, natural_grass: true, nature: crate::look::NATURE_ALL, ..crate::look::ShaderFeatures::ALL }),
        ] {
            crate::look::with_shader_features(features, || {
                let d = draw_wgsl();
                assert_eq!(d.contains("struct LbBendU"), features.clump_sward, "{label}: LbBendU presence");
                validate(&format!("lawn_blades_draw ({label})"), &d);
                for photoreal in [false, true] {
                    sward::with_lawn_photoreal(photoreal, || {
                        validate(&format!("lawn_blades_cull plain ({label}, photoreal={photoreal})"), &cull_plain_wgsl());
                        validate(&format!("lawn_blades_cull hzb ({label}, photoreal={photoreal})"), &cull_hzb_wgsl());
                        validate(&format!("lawn_blades_draw ({label}, photoreal={photoreal})"), &draw_wgsl());
                    });
                }
            });
        }
    }

    #[test]
    fn photoreal_skips_far_and_coarse_street_lods_in_static_pass() {
        let green = pack_rgba(90, 145, 58, 255);
        let grey = pack_rgba(140, 138, 132, 255);
        let mut verts = Vec::new();
        for gz in 0..CHUNK_SIDE {
            for gx in 0..CHUNK_SIDE {
                verts.push(Vertex { pos: [gx as f32 * 8.0, 20.0, gz as f32 * 8.0], normal: 0, color: green });
            }
        }
        let mut objs = vec![GpuObject::new(ObjectKind::Terrain, [0.0, 20.0, 0.0], [256.0, 20.0, 256.0], 0, 0, 0)];
        // Add a coarse static street strip (`LOD_STREET_COARSE`) elevated +0.35 m over the lawn.
        let bv = verts.len() as i32;
        verts.push(Vertex { pos: [10.0, 20.35, 10.0], normal: 0, color: grey });
        verts.push(Vertex { pos: [14.0, 20.35, 10.0], normal: 0, color: grey });
        verts.push(Vertex { pos: [14.0, 20.35, 14.0], normal: 0, color: grey });
        verts.push(Vertex { pos: [10.0, 20.35, 14.0], normal: 0, color: grey });
        let indices = vec![0u32, 1, 2, 0, 2, 3];
        let mut street_obj = GpuObject::new(ObjectKind::Street, [10.0, 20.35, 10.0], [14.0, 20.35, 14.0], 0, 6, bv);
        street_obj.lod_role = LOD_STREET_COARSE;
        objs.push(street_obj);

        let data_pr = sward::with_lawn_photoreal(true, || {
            LawnBladesData::build_with(&objs, &verts, &indices, false, None).expect("photoreal lawn")
        });
        assert!(data_pr.mask.iter().all(|&w| w == 0), "photoreal Pass C must skip LOD_STREET_COARSE");
        assert!(data_pr.wall_mask.iter().all(|&w| w == 0), "photoreal Pass C must not pre-pollute wall_mask");

        let data_def = sward::with_lawn_photoreal(false, || {
            LawnBladesData::build_with(&objs, &verts, &indices, false, None).expect("default lawn")
        });
        assert!(data_def.mask.iter().any(|&w| w != 0), "default non-photoreal Pass C must remain unchanged");
    }

    #[test]
    fn photoreal_steep_ground_skirt_ramps_curb_without_false_wall_and_preserves_retaining_wall() {
        let green = pack_rgba(90, 145, 58, 255);
        let grey = pack_rgba(140, 138, 132, 255);
        let mut verts = Vec::new();
        for gz in 0..CHUNK_SIDE {
            for gx in 0..CHUNK_SIDE {
                verts.push(Vertex { pos: [gx as f32 * 8.0, 20.0, gz as f32 * 8.0], normal: 0, color: green });
            }
        }
        let objs = vec![GpuObject::new(ObjectKind::Terrain, [0.0, 20.0, 0.0], [256.0, 20.0, 256.0], 0, 0, 0)];
        let mut lb = sward::with_lawn_photoreal(true, || {
            LawnBladesData::build_with(&objs, &verts, &[], false, None).expect("photoreal lawn")
        });

        // Case 1 (x = 12..16, z = 10..14): sloping curb/sidewalk with a steep `Ground` skirt climbing
        // +0.35 m from flat lawn (20.00 -> 20.20 along Z) up to the paving lip (20.35 -> 20.55 along Z).
        // Case 2 (x = 24..28, z = 10..14): true elevated retaining wall (+0.52 m) with NO `Ground` skirt.
        let pack_verts = vec![
            // Flat ground on lawn side of Case 1 (x = 8..12)
            Vertex { pos: [8.0, 20.00, 10.0], normal: 0, color: green },
            Vertex { pos: [12.0, 20.00, 10.0], normal: 0, color: green },
            Vertex { pos: [12.0, 20.20, 14.0], normal: 0, color: green },
            Vertex { pos: [8.0, 20.20, 14.0], normal: 0, color: green },
            // Steep `Ground` skirt climbing from (12.00, 20.00..20.20) up to (12.02, 20.35..20.55)
            Vertex { pos: [12.02, 20.35, 10.0], normal: 0, color: grey },
            Vertex { pos: [12.02, 20.55, 14.0], normal: 0, color: grey },
            // Case 1 sidewalk/carriageway slab (x = 12.02..16.0, flush with skirt top 20.35..20.55)
            Vertex { pos: [16.0, 20.35, 10.0], normal: 0, color: grey },
            Vertex { pos: [16.0, 20.55, 14.0], normal: 0, color: grey },
            // Case 2 flat ground (x = 20..24, y = 20.0) + elevated retaining wall sidewalk (x = 24..28, y = 20.52)
            Vertex { pos: [20.0, 20.0, 10.0], normal: 0, color: green },
            Vertex { pos: [24.0, 20.0, 10.0], normal: 0, color: green },
            Vertex { pos: [24.0, 20.0, 14.0], normal: 0, color: green },
            Vertex { pos: [20.0, 20.0, 14.0], normal: 0, color: green },
            Vertex { pos: [24.0, 20.52, 10.0], normal: 0, color: grey },
            Vertex { pos: [28.0, 20.52, 10.0], normal: 0, color: grey },
            Vertex { pos: [28.0, 20.52, 14.0], normal: 0, color: grey },
            Vertex { pos: [24.0, 20.52, 14.0], normal: 0, color: grey },
        ];
        let ground_indices = vec![
            0, 1, 2, 0, 2, 3, // Case 1 flat lawn
            1, 4, 5, 1, 5, 2, // Case 1 steep sloping `Ground` curb-skirt
            8, 9, 10, 8, 10, 11, // Case 2 flat lawn (no steep skirt!)
        ];
        let street_indices = vec![
            4, 6, 7, 4, 7, 5, // Case 1 skirted sidewalk/curb
            12, 13, 14, 12, 14, 15, // Case 2 retaining wall sidewalk
        ];
        sward::with_lawn_photoreal(true, || {
            lb.apply_street_pack_cpu([8.0, 19.5, 10.0], [28.0, 21.0, 14.0], &pack_verts, &ground_indices, &street_indices);
        });

        let ci = lb.grid[0] as usize;
        let mask_words = (lb.mask_side * lb.mask_side) / 32;
        let sample = |wx: f32, wz: f32| {
            let mx = ((wx / lb.chunk_m) * lb.mask_side as f32).floor() as usize;
            let mz = ((wz / lb.chunk_m) * lb.mask_side as f32).floor() as usize;
            let bit = mz * lb.mask_side + mx;
            let masked = (lb.mask[ci * mask_words + (bit >> 5)] & (1u32 << (bit & 31))) != 0;
            let wbit = (mz / 4) * LB_WALL_SIDE + (mx / 4);
            let wall = (lb.wall_mask[ci * LB_WALL_WORDS + (wbit >> 5)] & (1u32 << (wbit & 31))) != 0;
            let ov = sample_ov_cell(&lb.ov_slots, &lb.ov_data, ci, mx, mz, lb.mask_side);
            (masked, wall, ov)
        };

        // Case 1 midpoint (z = 12.0, lip y = 20.45): grass cell right beside lip ramps to ~20.44 with grass=true,
        // unmasked, and adjacent sidewalk is masked with wall_mask = false!
        let (m_curb_grass, w_curb_grass, ov_curb_grass) = sample(11.90, 12.0);
        let (m_curb_pave, w_curb_pave, _) = sample(12.20, 12.0);
        let (ov_y, ov_g) = ov_curb_grass.expect("curb ramp cell must be populated");
        assert!(!m_curb_grass, "grass right beside skirted curb must remain unmasked");
        assert!(ov_g, "grass right beside skirted curb must be marked grassy even if skirt top vertex is grey");
        assert!(ov_y >= 20.43 && ov_y <= 20.47, "sloping curb ramp should meet lip height (~20.458), got {ov_y}");
        assert!(m_curb_pave, "sidewalk slab must be masked");
        assert!(!w_curb_grass && !w_curb_pave, "skirted curb/sidewalk must NOT trigger wall_mask");

        // Case 2 (x = 24.20, z = 12.0): true retaining wall with no steep Ground skirt MUST trigger wall_mask!
        let (m_wall, w_wall, _) = sample(24.20, 12.0);
        assert!(m_wall && w_wall, "elevated retaining wall without Ground skirt must set mask and wall_mask");
    }

    #[test]
    fn lawn_velocity_shader_validates_across_feature_variants() {
        use crate::look::{NATURE_ALL, NATURE_TURF, ShaderFeatures, with_shader_features};
        let validate = |label: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            let info = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            // Verify LbTuft storage struct layout stride matches TUFT_BYTES (80 B).
            let mut found_tuft = false;
            for (_, ty) in module.types.iter() {
                if ty.name.as_deref() == Some("LbTuft") {
                    if let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner {
                        assert_eq!(u64::from(span), TUFT_BYTES, "{label}: LbTuft stride mismatch");
                        found_tuft = true;
                    }
                }
            }
            assert!(found_tuft, "{label}: LbTuft struct not found");
            #[cfg(target_os = "macos")]
            {
                let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                wgpu::naga::back::msl::write_string(
                    &module,
                    &info,
                    &opts,
                    &wgpu::naga::back::msl::PipelineOptions::default(),
                )
                .unwrap_or_else(|e| panic!("{label} (msl): {e:?}"));
            }
            #[cfg(not(target_os = "macos"))]
            let _ = info;
        };

        let cases = [
            ("none", ShaderFeatures::NONE, false, false, false),
            ("turf-classic", ShaderFeatures { nature: NATURE_TURF, natural_grass: false, ..ShaderFeatures::NONE }, false, false, false),
            ("turf-kinds-nat", ShaderFeatures { nature: NATURE_ALL, natural_grass: true, ..ShaderFeatures::ALL }, true, true, false),
            ("turf-photoreal-classic", ShaderFeatures { nature: NATURE_ALL, natural_grass: false, ..ShaderFeatures::ALL }, true, true, true),
            ("turf-photoreal-nat", ShaderFeatures { nature: NATURE_ALL, natural_grass: true, ..ShaderFeatures::ALL }, true, true, true),
        ];
        for (label, sf, mix, kinds, photoreal) in cases {
            with_shader_features(sf, || {
                sward::with_lawn_mix(mix, || {
                    sward::with_lawn_kinds(kinds, || {
                        sward::with_lawn_photoreal(photoreal, || {
                            let src = velocity_wgsl();
                            assert!(!src.contains("fn look_light("), "{label}: velocity shader must not pull in look_light");
                            assert!(!src.contains("// sf:"), "{label}: stray sf marker");
                            for ep in ["lawn_vel_vs", "lawn_vel_fs", "lawn_vel_pr_fs"] {
                                assert!(src.contains(&format!("fn {ep}(")), "{label}: missing {ep}");
                            }
                            validate(label, &src);
                        });
                    });
                });
            });
        }
    }

    #[test]
    fn lawn_wind_velocity_math_sanity() {
        let wave = |t: f32, px: f32, pz: f32, s0: f32| (t * 2.1 + px * 0.42 + pz * 0.29 + s0 * 2.0).sin() * 0.015;
        let t = 5.25f32;
        let dt = 1.0 / 60.0f32;
        assert_eq!(wave(t, 12.0, -8.0, 0.37) - wave(t, 12.0, -8.0, 0.37), 0.0, "zero dt => zero delta");
        let dw = (wave(t, 12.0, -8.0, 0.37) - wave(t - dt, 12.0, -8.0, 0.37)).abs();
        let max_dw = 0.015 * 2.1 * dt + 1e-6;
        assert!(dw.is_finite() && dw > 1e-6 && dw <= max_dw, "unexpected lawn sway delta {dw} (max {max_dw})");
    }

    #[test]
    fn corridor_grass_extracts_unmapped_russian_hill_turf_and_respects_kill_switch() {
        let s = eo_data::groundscale::scale() as f32;
        // Surveyed Russian Hill slope north of Lombard (unmapped in GroundCover):
        // left third green hillside turf, middle third steep tan-grey hillside mound (ny ~ 0.80 < 0.94),
        // right third flat grey concrete paving (ny == 1.0).
        let x0 = 60.0 * s;
        let z0 = -2720.0 * s;
        let green = pack_rgba(74, 92, 56, 255);
        let grey = pack_rgba(122, 122, 117, 255);
        let mut verts = Vec::with_capacity(CHUNK_VERTS);
        for z in 0..CHUNK_SIDE {
            for x in 0..CHUNK_SIDE {
                let wx = x0 + x as f32 * 8.0;
                let wz = z0 + z as f32 * 8.0;
                let (y, n, col) = if x < 10 {
                    (45.0 + (x as f32) * 0.4, glam::Vec3::new(-0.22, 0.975, 0.0).normalize(), green)
                } else if x < 20 {
                    (49.0 + ((x - 10) as f32) * 5.0, glam::Vec3::new(-0.58, 0.81, 0.0).normalize(), grey)
                } else {
                    (99.0, glam::Vec3::Y, grey)
                };
                verts.push(Vertex {
                    pos: [wx, y, wz],
                    normal: eo_assets::glb::pack_normal(n),
                    color: col,
                });
            }
        }
        let tile = GpuObject::new(ObjectKind::Terrain, [x0, 45.0, z0], [x0 + 256.0, 100.0, z0 + 256.0], 0, 0, 0);
        let cover = eo_landmarks::ground_cover::GroundCover::new(&[], &[], &[]);

        // Kill switch OFF: unmapped terrain yields zero chunks when a GroundCover is installed.
        let off = eo_landmarks::ground_cover::with_corridor_grass(false, || {
            sward::with_lawn_photoreal(true, || LawnBladesData::build_with(&[tile], &verts, &[], false, Some(&cover)))
        });
        assert!(off.is_none(), "corridor_grass OFF must leave unmapped Russian Hill terrain unchanged");

        // Kill switch ON (both tended=false and tended=true): green hillside AND steep tan-grey
        // hillside mound activate, while flat grey paving stays lw == 0.
        for tended in [false, true] {
            let on = eo_landmarks::ground_cover::with_corridor_grass(true, || {
                sward::with_lawn_photoreal(true, || LawnBladesData::build_with(&[tile], &verts, &[], tended, Some(&cover)))
            })
            .unwrap_or_else(|| panic!("corridor_grass ON (tended={tended}) must extract unmapped Russian Hill hillside"));
            let active_verts = on.verts.iter().filter(|v| ((v.packed >> 24) & 0xff) > 40).count();
            let zero_verts = on.verts.iter().filter(|v| ((v.packed >> 24) & 0xff) == 0).count();
            assert!(active_verts > 400, "tended={tended}: expected active green + steep mound vertices, got {active_verts}");
            assert!(zero_verts > 200, "tended={tended}: flat grey paving must stay lw == 0, got {zero_verts}");
        }

        // Subway opening ring helper strictly masks out stairwell pit cells.
        let ring = vec![[10.0, 10.0], [18.0, 10.0], [18.0, 16.0], [10.0, 16.0]];
        let mut mask = vec![0u32; (LB_PHOTOREAL_MASK_SIDE * LB_PHOTOREAL_MASK_SIDE) / 32];
        let mut wall_mask = vec![0u32; LB_WALL_WORDS];
        mask_opening_rings(&[ring], 0.55, 0.0, 0.0, 64.0, 1, 1, &[0], LB_PHOTOREAL_MASK_SIDE, &mut mask, &mut wall_mask);
        let bit_at = |x: f32, z: f32| {
            let mx = ((x / 64.0) * LB_PHOTOREAL_MASK_SIDE as f32).floor() as usize;
            let mz = ((z / 64.0) * LB_PHOTOREAL_MASK_SIDE as f32).floor() as usize;
            let bit = mz * LB_PHOTOREAL_MASK_SIDE + mx;
            (mask[bit >> 5] & (1u32 << (bit & 31))) != 0
        };
        assert!(bit_at(14.0, 13.0), "pit center must be masked");
        assert!(bit_at(9.7, 13.0), "pit lip within 0.55 m pad must be masked");
        assert!(!bit_at(4.0, 4.0), "grass well outside pit must remain unmasked");

        // Cache key changes when corridor_grass toggles.
        let k_off = eo_landmarks::ground_cover::with_corridor_grass(false, || cache::key(&[tile], &verts, &[], false, Some(&cover)));
        let k_on = eo_landmarks::ground_cover::with_corridor_grass(true, || cache::key(&[tile], &verts, &[], false, Some(&cover)));
        assert_ne!(k_off, k_on, "cache key must isolate corridor_grass ON vs OFF");

        // Citywide neighborhood hillside verges (e.g. Nob Hill / Alamo Square slopes) also extract
        // unmapped green and steep banks under --corridor-grass while keeping flat grey paving zero.
        let ax0 = -1340.0 * s;
        let az0 = 160.0 * s;
        let mut averts = Vec::with_capacity(CHUNK_VERTS);
        for z in 0..CHUNK_SIDE {
            for x in 0..CHUNK_SIDE {
                let wx = ax0 + x as f32 * 8.0;
                let wz = az0 + z as f32 * 8.0;
                let (y, n, col) = if x < 10 {
                    (55.0 + (x as f32) * 0.4, glam::Vec3::new(-0.20, 0.98, 0.0).normalize(), green)
                } else if x < 20 {
                    (59.0 + ((x - 10) as f32) * 4.5, glam::Vec3::new(-0.55, 0.83, 0.0).normalize(), grey)
                } else {
                    (104.0, glam::Vec3::Y, grey)
                };
                averts.push(Vertex { pos: [wx, y, wz], normal: eo_assets::glb::pack_normal(n), color: col });
            }
        }
        let atile = GpuObject::new(ObjectKind::Terrain, [ax0, 55.0, az0], [ax0 + 256.0, 105.0, az0 + 256.0], 0, 0, 0);
        let a_off = eo_landmarks::ground_cover::with_corridor_grass(false, || {
            sward::with_lawn_photoreal(true, || LawnBladesData::build_with(&[atile], &averts, &[], false, Some(&cover)))
        });
        assert!(a_off.is_none(), "Alamo Square verge stays untouched when corridor_grass is OFF");
        let a_on = eo_landmarks::ground_cover::with_corridor_grass(true, || {
            sward::with_lawn_photoreal(true, || LawnBladesData::build_with(&[atile], &averts, &[], false, Some(&cover)))
        })
        .expect("Alamo Square hillside verge extracts under corridor_grass ON");
        assert!(a_on.verts.iter().filter(|v| ((v.packed >> 24) & 0xff) > 40).count() > 400);
        assert!(a_on.verts.iter().filter(|v| ((v.packed >> 24) & 0xff) == 0).count() > 200);
    }

    #[test]
    fn corridor_grass_lifts_steep_tan_ground_overlay_banks_and_masks_adjacent_sidewalk() {
        let sc = eo_data::groundscale::scale() as f32;
        let x0 = (40.0 * sc / 80.0).floor() * 80.0;
        let z0 = (-2720.0 * sc / 80.0).floor() * 80.0;
        let grass_col = pack_rgba(88, 124, 62, 255);
        let tan_col = pack_rgba(162, 152, 134, 255);
        let verts = make_grid(x0, z0, 10.0, |_, _| 40.0, grass_col);
        let tile = GpuObject::new(ObjectKind::Terrain, [x0, 40.0, z0], [x0 + 320.0, 40.0, z0 + 320.0], 0, 0, 0);

        // Steep 2.5 m tall tan-grey `ground_overlay` bank inside Russian Hill (`dy = 2.5 m`,
        // `face_n.y ~ 0.37 < 0.45`, `tri_max_lw == 0.0`) rising from x0+20 (y=40.0) to x0+21 (y=42.5),
        // with an adjacent flat concrete sidewalk at x0+17..x0+20 (y=40.0).
        let n_bank = eo_assets::glb::pack_normal(glam::Vec3::new(-2.5, 1.0, 0.0).normalize());
        let n_up = eo_assets::glb::pack_normal(glam::Vec3::Y);
        let pverts = vec![
            // Steep tan ground_overlay bank (0..4)
            Vertex { pos: [x0 + 20.0, 40.0, z0 + 10.0], normal: n_bank, color: tan_col },
            Vertex { pos: [x0 + 21.0, 42.5, z0 + 10.0], normal: n_bank, color: tan_col },
            Vertex { pos: [x0 + 21.0, 42.5, z0 + 30.0], normal: n_bank, color: tan_col },
            Vertex { pos: [x0 + 20.0, 40.0, z0 + 30.0], normal: n_bank, color: tan_col },
            // Adjacent sidewalk strip (4..8)
            Vertex { pos: [x0 + 17.0, 40.0, z0 + 10.0], normal: n_up, color: pack_rgba(195, 193, 188, 255) },
            Vertex { pos: [x0 + 20.0, 40.0, z0 + 10.0], normal: n_up, color: pack_rgba(195, 193, 188, 255) },
            Vertex { pos: [x0 + 20.0, 40.0, z0 + 30.0], normal: n_up, color: pack_rgba(195, 193, 188, 255) },
            Vertex { pos: [x0 + 17.0, 40.0, z0 + 30.0], normal: n_up, color: pack_rgba(195, 193, 188, 255) },
        ];
        let ground_idx = [0u32, 1, 2, 0, 2, 3];
        let street_idx = [4u32, 5, 6, 4, 6, 7];

        let run_case = |corridor: bool| {
            eo_landmarks::ground_cover::with_corridor_grass(corridor, || {
                sward::with_lawn_photoreal(true, || {
                    let mut data = LawnBladesData::from_scene(&[tile], &verts, &[]).expect("lawn data");
                    data.apply_street_pack_cpu([x0 + 17.0, 40.0, z0 + 10.0], [x0 + 21.0, 42.5, z0 + 30.0], &pverts, &ground_idx, &street_idx);
                    let c0 = data.grid[0] as usize;
                    let ov_step = data.chunk_m / LB_OV_SIDE as f32;
                    let ox = (20.5 / ov_step).floor() as usize;
                    let oz = (20.0 / ov_step).floor() as usize;
                    let ov_cell = if data.ov_slots[c0] != u32::MAX {
                        let slot = data.ov_slots[c0];
                        let base_y = f32::from_bits(data.ov_data[slot as usize * LB_OV_SLOT_WORDS]);
                        unpack_ov_cell(read_ov_u16(&data.ov_data, slot, ox, oz), base_y)
                    } else {
                        None
                    };
                    let mask_scale = data.mask_side as f32 / data.chunk_m;
                    let is_masked = |lx: f32, lz: f32| {
                        let mx = (lx * mask_scale).floor() as usize;
                        let mz = (lz * mask_scale).floor() as usize;
                        let bit = mz * data.mask_side + mx;
                        let words = (data.mask_side * data.mask_side) / 32;
                        (data.mask[c0 * words + (bit >> 5)] & (1u32 << (bit & 31))) != 0
                    };
                    (ov_cell, is_masked(18.5, 20.0), is_masked(20.6, 20.0))
                })
            })
        };

        let (off_cell, off_sw_masked, _) = run_case(false);
        assert!(off_cell.is_none(), "corridor_grass OFF must keep steep dy>0.75 m ground_overlay behavior unchanged");
        assert!(off_sw_masked, "OFF sidewalk must be masked");

        let (on_cell, on_sw_masked, on_bank_masked) = run_case(true);
        let (ov_y, ov_grass) = on_cell.expect("corridor_grass ON must rasterize steep 2.5 m Russian Hill ground_overlay bank");
        assert!(ov_y > 40.8 && ov_y < 42.6, "bank midpoint ov_y must lift onto the 2.5 m bank, got {ov_y}");
        assert!(ov_grass, "steep tan hillside bank in corridor must set ov_grass=true");
        assert!(on_sw_masked, "adjacent sidewalk beside steep bank must remain strictly masked");
        assert!(!on_bank_masked, "steep raised grass bank must remain unmasked");
    }

    #[test]
    fn corridor_grass_shaders_validate_in_wgsl_and_msl() {
        let mut features = crate::look::ShaderFeatures::NONE;
        features.nature |= crate::look::NATURE_TURF;
        for corridor in [false, true] {
            for photoreal in [false, true] {
                eo_landmarks::ground_cover::with_corridor_grass(corridor, || {
                    sward::with_lawn_photoreal(photoreal, || {
                        crate::look::with_shader_features(features, || {
                            for (label, src) in [
                                ("cull_plain", cull_plain_wgsl()),
                                ("cull_hzb", cull_hzb_wgsl()),
                                ("draw", draw_wgsl()),
                            ] {
                                let module = wgpu::naga::front::wgsl::parse_str(&src)
                                    .unwrap_or_else(|e| panic!("{label} (corridor={corridor}, pr={photoreal}) WGSL parse: {}", e.emit_to_string(&src)));
                                let info = wgpu::naga::valid::Validator::new(
                                    wgpu::naga::valid::ValidationFlags::all(),
                                    wgpu::naga::valid::Capabilities::all(),
                                )
                                .validate(&module)
                                .unwrap_or_else(|e| panic!("{label} (corridor={corridor}, pr={photoreal}) WGSL validate: {e}"));
                                #[cfg(target_os = "macos")]
                                {
                                    let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                                    wgpu::naga::back::msl::write_string(
                                        &module,
                                        &info,
                                        &opts,
                                        &wgpu::naga::back::msl::PipelineOptions::default(),
                                    )
                                    .unwrap_or_else(|e| panic!("{label} (corridor={corridor}, pr={photoreal}) MSL 2.4 translate: {e}"));
                                }
                                #[cfg(not(target_os = "macos"))]
                                let _ = info;
                            }
                        })
                    })
                });
            }
        }
    }
}
