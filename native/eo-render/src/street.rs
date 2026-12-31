//! Streets in the GPU-driven renderer (slice 4).
//!
//! Every 128 m tile that has street is one LOD group with three levels:
//!
//!   level 0  near pack   the full street surface of the tile (eo-street's
//!                        port of street-surface-v2: cambered carriageway,
//!                        gutters, kerb faces, kerb tops, kerb ramps, footways,
//!                        frontage, verge banks, junction pads, corner returns,
//!                        lane paint, crosswalks, limit lines), cooked on a
//!                        worker and streamed through the budgeted upload queue
//!   level 1  far strips  carriageway and footways as flat strips, no kerb
//!                        face, no paint (static, built at load)
//!   level 2  coarse      one strip a run over every 4th station (static)
//!
//! The LOD pass picks the level from the camera's distance to the group's
//! bounds (`street` radii in `CullParams`) and what is resident; the cull pass
//! draws the objects of that level only, so a tile is never drawn twice or
//! missing. Near packs are two objects: the textured surface (kit palette
//! materials: asphalt, precast concrete, cast stone, per vertex) and the
//! vertex-colour paint and bank.

use crate::authored::GpuLodGroup;
use crate::kit::RangeAlloc;
use crate::scene::{GpuObject, LOD_STREET_COARSE, LOD_STREET_FAR, LOD_STREET_NEAR, LOD_STREET_SUPER_COARSE, LOD_STREET_SUPER_FAR, MATERIAL_VERTEX_COLOUR, ObjectKind, Vertex};
use crate::upload::{Data, Job, Target, UploadQueue, Write};
use eo_street::{Layer, StreetWorld, TileMesh};
use glam::Vec3;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const GROUP_KIND_STREET: u32 = 2;
/// 4x4 batched street super-tile LOD group (cull.wgsl `lod`: level 0 splits to
/// child 128 m tiles when any child is near; level 1 draws the combined far
/// strips; level 2 draws the combined coarse strips).
pub const GROUP_KIND_STREET_SUPER: u32 = 5;
/// Child street tiles per side in one super-tile (4 x 128 m = 512 m).
pub const STREET_SUPER_SIZE: i32 = 4;
pub const TAG_STREET: u64 = 1 << 59;

/// Camera-to-bounds radii: near enter / exit (level 0), mid enter / exit (level 1).
pub const DEFAULT_STREET_RADII: [f32; 4] = [220.0, 238.0, 1200.0, 1296.0];

/// (play) The collision ring: the camera-to-tile distance (m) within which
/// the street a body walks and drives on is collided (eo-player
/// `LOAD_RADIUS_M`, set by play; 0 outside play). A tile in it that the camera
/// sees with no near pack resident is drawn as far strips while it collides
/// as the near street (`StreetStats::ring_far_tiles`).
static COLLISION_RING_M: AtomicU32 = AtomicU32::new(0);
/// (play, `--no-street-near-ring` off) The tiles in the collision ring keep
/// their near packs out of view too, so turning the camera never shows far
/// strips where a body stands on the near street. Off: in view only, as before.
static KEEP_RING: AtomicBool = AtomicBool::new(false);

/// (play) Set the collision ring (m) and whether its tiles keep their near packs.
pub fn set_collision_ring(m: f32, keep: bool) {
    COLLISION_RING_M.store(m.max(0.0).to_bits(), Ordering::Relaxed);
    KEEP_RING.store(keep && m > 0.0, Ordering::Relaxed);
}

/// The collision ring (m; 0: none) and whether its tiles keep their near packs.
pub fn collision_ring() -> (f32, bool) {
    (f32::from_bits(COLLISION_RING_M.load(Ordering::Relaxed)), KEEP_RING.load(Ordering::Relaxed))
}

#[derive(Clone, Copy, Debug)]
pub struct StreetRadii {
    /// Camera to the tile's rectangle: request the near pack within, drop past.
    pub near_load: f32,
    pub near_drop: f32,
}

impl Default for StreetRadii {
    fn default() -> Self {
        Self { near_load: 250.0, near_drop: 310.0 }
    }
}

/// the street surface material (`F_STREET`, draw.wgsl
/// `street_surface`): the JS ground materials over the scanned sets, the class
/// of each vertex in its alpha byte.
#[derive(Clone, Copy, Debug)]
pub struct StreetPalette {
    /// Index of the street material in the material table.
    pub base: u32,
}

/// Street classes (the vertex alpha byte; mirrored as SC_* in draw.wgsl).
pub mod class {
    pub const ASPHALT: u8 = 0;
    pub const GUTTER: u8 = 1;
    pub const PAD: u8 = 2;
    pub const KERB_FACE: u8 = 3;
    pub const KERB_TOP: u8 = 4;
    pub const FOOTWAY: u8 = 5;
    pub const RAMP: u8 = 6;
    pub const PAINT: u8 = 7;
    pub const VERGE: u8 = 8;
    pub const EAST_SPAN_ROAD: u8 = 9;
    pub const CONCRETE_DECK: u8 = 10;
    // Base CC0 array only. Reserved street scan ids fit in one vertex byte.
    pub const SURVEY_SCAN: u8 = 32;
}

/// Per-vertex layout semantics emitted by `eo-streetscape` (`--streetscape-look`).
///
/// Exact 32-byte `#[repr(C)]` layout shared byte-for-byte with WGSL `StreetSem`
/// (`draw.wgsl` binding 32, allocated only when `--streetscape-look` is active) so
/// streaming uploads require zero CPU repacking and leave the 20-byte static city
/// `Vertex` untouched.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable, PartialEq)]
pub struct StreetVertexSemantics {
    pub surface_kind: u8,
    pub material_id: u8,
    pub lane_id: u16,
    /// `[longitudinal_m, lateral_m]` in strip / block-perimeter coordinates.
    pub uv: [f32; 2],
    /// `-1.0..=1.0` across lane (`±0.52` wheel paths; `-2.0` off-lane).
    pub wheel_path_coord: f32,
    /// Metres upstream of stop bar (`-1.0` if N/A).
    pub stop_line_dist_m: f32,
    /// Metres from gutter flow line (`-1.0` if N/A).
    pub gutter_dist_m: f32,
    pub wear_seed: u32,
    pub flags: u32,
}
const _: () = assert!(std::mem::size_of::<StreetVertexSemantics>() == 32);

/// `StreetVertexSemantics::surface_kind` codes (0..=8 mirror `class::*`).
pub mod sem_kind {
    pub const ASPHALT: u8 = 0;
    pub const GUTTER: u8 = 1;
    pub const JUNCTION_PAD: u8 = 2;
    pub const CURB_FACE: u8 = 3;
    pub const CURB_TOP: u8 = 4;
    pub const SIDEWALK: u8 = 5;
    pub const CURB_RAMP: u8 = 6;
    pub const MARKING: u8 = 7;
    pub const VERGE: u8 = 8;
    pub const GRASS: u8 = 9;
    pub const DRIVEWAY_APRON: u8 = 10;
    pub const PARKING_LOT: u8 = 11;
    pub const RETAINING_WALL: u8 = 12;
    pub const PLAZA: u8 = 13;
    pub const BIKE_LANE: u8 = 14;
    pub const MEDIAN: u8 = 15;
    pub const HANDRAIL: u8 = 16;
}

/// `StreetVertexSemantics::flags` bits (coordinated with `eo-streetscape`).
pub mod sem_flags {
    pub const RED_CURB: u32 = 1 << 0;
    pub const CROSSWALK: u32 = 1 << 1;
    pub const JUNCTION: u32 = 1 << 2;
    pub const TACTILE_DOME: u32 = 1 << 3;
    pub const LOW_SPOT: u32 = 1 << 4;
    pub const TAPER: u32 = 1 << 5;
    pub const BUS_STOP: u32 = 1 << 6;
    pub const NO_PARK_ZONE: u32 = 1 << 7;
    pub const STAIR_TREAD: u32 = 1 << 10;
    pub const STAIR_RISER: u32 = 1 << 11;
    pub const STAIR_LANDING: u32 = 1 << 12;
    /// Optional explicit SFMTA CVC 21458 curb-color code packed in bits `13..=15`:
    /// `0 = auto/unpainted`, `1 = Red`, `2 = Yellow`, `3 = Green`, `4 = Blue`, `5 = White`.
    pub const CURB_COLOR_SHIFT: u32 = 13;
    pub const CURB_COLOR_MASK: u32 = 0x7 << 13;
    pub const CURB_COLOR_RED: u32 = 1 << 13;
    pub const CURB_COLOR_YELLOW: u32 = 2 << 13;
    pub const CURB_COLOR_GREEN: u32 = 3 << 13;
    pub const CURB_COLOR_BLUE: u32 = 4 << 13;
    pub const CURB_COLOR_WHITE: u32 = 5 << 13;
    /// Dark-charcoal architectural running-bond brick pavers (`#5c5d5a`, e.g. Fillmore Bridge
    /// sidewalks) routed through PR #154 anisotropic per-axis brick AA while leaving Lombard
    /// rose-burgundy clay brick unchanged (bits 8..=9 are reserved for `ELEVATED` / `UNDERGROUND`).
    pub const DARK_PAVER: u32 = 1 << 16;
    /// Internal validity bit set automatically by `to_gpu_with_semantics` so
    /// zero-initialized GPU arena slots unambiguously fall back to legacy `eo-street`.
    pub const VALID: u32 = 1 << 31;
}

/// Sideband GPU storage buffer holding per-vertex `StreetVertexSemantics` for the
/// near-pack street arena (`--streetscape-look`). Slot 0 is a 32-byte header
/// (`ids = arena.vertex_base`, `wear_seed = arena.vertex_capacity`); vertex `v`
/// within the street arena sits at slot `1 + v`. Holds only a 32-byte zeroed
/// placeholder unless `--streetscape-look` attaches the arena.
pub struct StreetSemGpu {
    placeholder: wgpu::Buffer,
    live: std::sync::OnceLock<wgpu::Buffer>,
}

impl StreetSemGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        use wgpu::util::DeviceExt;
        let hdr = StreetVertexSemantics { wheel_path_coord: -2.0, stop_line_dist_m: -1.0, gutter_dist_m: -1.0, ..Default::default() };
        let placeholder = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("street-sem-placeholder"),
            contents: bytemuck::bytes_of(&hdr),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        Self { placeholder, live: std::sync::OnceLock::new() }
    }

    /// Allocate the arena-sized sideband buffer and write slot 0 header. Returns bytes allocated.
    pub fn attach(&self, device: &wgpu::Device, queue: &wgpu::Queue, arena: StreetArena) -> u64 {
        if arena.vertex_capacity == 0 || self.live.get().is_some() {
            return 0;
        }
        let stride = std::mem::size_of::<StreetVertexSemantics>() as u64;
        let bytes = (1 + arena.vertex_capacity as u64) * stride;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("street-sem-arena"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Header slot 0: ids = vertex_base (as u32 split across surface_kind/material_id/lane_id),
        // wear_seed = vertex_capacity.
        let mut hdr = [0u32; 8];
        hdr[0] = arena.vertex_base;
        hdr[6] = arena.vertex_capacity;
        queue.write_buffer(&buf, 0, bytemuck::cast_slice(&hdr));
        let _ = self.live.set(buf);
        bytes
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        self.live.get().unwrap_or(&self.placeholder)
    }

    pub fn live_buffer(&self) -> Option<&wgpu::Buffer> {
        self.live.get()
    }

    pub fn write(&self, queue: &wgpu::Queue, offset: u64, data: &[u8]) {
        if let Some(buf) = self.live.get() {
            queue.write_buffer(buf, offset, data);
        }
    }
}

/// (`--streetscape-look`) whether layout-driven streetscape rendering is active.
static STREETSCAPE_LOOK: AtomicBool = AtomicBool::new(false);

pub fn set_streetscape_look(on: bool) {
    STREETSCAPE_LOOK.store(on, Ordering::Relaxed);
}

pub fn streetscape_look() -> bool {
    STREETSCAPE_LOOK.load(Ordering::Relaxed)
}

/// (`--real-switchbacks`) whether localized 1:1 switchback street semantics are active.
static REAL_SWITCHBACKS: AtomicBool = AtomicBool::new(false);

pub fn set_real_switchbacks(on: bool) {
    REAL_SWITCHBACKS.store(on, Ordering::Relaxed);
}

pub fn real_switchbacks() -> bool {
    REAL_SWITCHBACKS.load(Ordering::Relaxed)
}

#[inline]
fn street_semantics_active() -> bool {
    streetscape_look() || real_switchbacks()
}

/// Optional provider of explicit per-vertex `StreetVertexSemantics` for a cooked tile
/// (wired by `eo-streetscape` integration; unset on legacy `eo-street`, which cleanly
/// falls back in shader).
type SemanticsProvider = Arc<dyn Fn((i32, i32), &TileMesh) -> Option<Vec<StreetVertexSemantics>> + Send + Sync>;
static SEMANTICS_PROVIDER: std::sync::OnceLock<SemanticsProvider> = std::sync::OnceLock::new();

pub fn set_semantics_provider(f: SemanticsProvider) {
    let _ = SEMANTICS_PROVIDER.set(f);
}

pub fn tile_semantics(key: (i32, i32), mesh: &TileMesh) -> Option<Vec<StreetVertexSemantics>> {
    if let Some(sem) = SEMANTICS_PROVIDER.get().and_then(|f| f(key, mesh)) {
        if sem.len() == mesh.positions.len() {
            return Some(sem);
        }
    }
    if mesh.semantics.len() == mesh.positions.len() && !mesh.semantics.is_empty() {
        return Some(
            mesh.semantics
                .iter()
                .map(|s| StreetVertexSemantics {
                    surface_kind: s.surface_kind,
                    material_id: s.material_id,
                    lane_id: s.lane_id,
                    uv: s.uv,
                    wheel_path_coord: s.wheel_path_coord,
                    stop_line_dist_m: s.stop_line_dist_m,
                    gutter_dist_m: s.gutter_dist_m,
                    wear_seed: s.wear_seed,
                    flags: s.flags,
                })
                .collect(),
        );
    }
    None
}

impl StreetPalette {
    pub fn new(material: u32) -> Self {
        Self { base: material }
    }
}

/// The street surface material for the material table.
pub fn street_material() -> crate::authored::GpuMaterial {
    let mut m = crate::authored::GpuMaterial::vertex_colour();
    m.flags = crate::authored::F_STREET;
    m
}

#[derive(Clone, Copy, Debug)]
pub struct StreetTile {
    pub key: (i32, i32),
    pub min: [f32; 2],
    pub max: [f32; 2],
}

pub struct StreetSet {
    pub world: Arc<StreetWorld>,
    pub tiles: Vec<StreetTile>,
    pub tile_of_key: HashMap<(i32, i32), u32>,
    pub group_base: u32,
    pub groups: Vec<GpuLodGroup>,
    pub palette: Option<StreetPalette>,
}

/// The street class of a vertex (the JS ground material it belongs to), and
/// whether it is drawn by the street material (else the paint/bank object).
fn survey_scan_class(mark: u32) -> Option<u8> {
    use eo_street::profiles::{FIRST_SCAN_MARK, STREET_SCANS};
    let index = mark.wrapping_sub(FIRST_SCAN_MARK) as usize;
    if index >= STREET_SCANS.len() {
        return None;
    }
    static CLASSES: std::sync::OnceLock<[Option<u8>; STREET_SCANS.len()]> = std::sync::OnceLock::new();
    CLASSES.get_or_init(|| STREET_SCANS.map(|id| {
        let layer = eo_assets::cc0::MATERIAL_SETS.iter().position(|set| set.id == id)?;
        class::SURVEY_SCAN.checked_add(layer.try_into().ok()?)
    }))[index]
}

fn vertex_class(layer: Layer, color: u32) -> (u8, bool) {
    let rgb = color & 0x00ff_ffff;
    match layer {
        Layer::Carriageway => {
            let material = if rgb == eo_street::mesh::gutter_rgb() {
                class::GUTTER
            } else if rgb == eo_street::mesh::pad_rgb() {
                class::PAD
            } else if color >> 24 == eo_street::profiles::CONCRETE_ROAD_MARK {
                class::CONCRETE_DECK
            } else if let Some(scan) = survey_scan_class(color >> 24) {
                scan
            } else {
                class::ASPHALT
            };
            (material, true)
        }
        Layer::CurbFace => (class::KERB_FACE, true),
        Layer::CurbTop => (class::KERB_TOP, true),
        Layer::Ramp => (class::RAMP, true),
        Layer::Sidewalk => (class::FOOTWAY, true),
        Layer::Verge => (class::VERGE, false),
        Layer::Marking => (class::PAINT, false),
        Layer::Ground => (class::VERGE, false),
    }
}

/// (`--walk-chroma`'s count, SU1) The triangles of a tile the walk tint reaches
/// (weathering.wgsl `wx_walk`: kerb faces, kerb tops and ramps, and walks along a
/// kerb line; a plaza's pavers, a walk with no kerb line, are left out). A sidewalk
/// triangle counts when all three of its corners lie on a kerb line's run (`kerb >= 0`).
pub fn walk_concrete_triangles(m: &TileMesh) -> u32 {
    let on_run = |t: usize| (0..3).all(|k| m.indices.get(3 * t + k).and_then(|&v| m.kerb.get(v as usize)).is_some_and(|&d| d >= 0.0));
    m.layers
        .iter()
        .enumerate()
        .filter(|&(t, layer)| match layer {
            Layer::CurbFace | Layer::CurbTop | Layer::Ramp => true,
            Layer::Sidewalk => on_run(t),
            _ => false,
        })
        .count() as u32
}

/// (`--brick-tone`'s count, SU1) The triangles of a tile laid as brick pavers, the ones
/// the measured brick tone reaches (cc0.wgsl `cc0_street_concrete`: a footway off a
/// kerb line's run, all three corners `kerb < 0`, whose tone is warmer than half the
/// plaza brick's; the shader's test on the first corner's linear tone).
pub fn brick_paver_triangles(m: &TileMesh) -> u32 {
    let y = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let warm = |c: [f64; 3]| (c[0] - c[2]) / y(c).max(1e-3);
    let line = 0.5 * warm(crate::street_pbr::plaza_brick_linear());
    let off_run = |t: usize| (0..3).all(|k| m.indices.get(3 * t + k).and_then(|&v| m.kerb.get(v as usize)).is_some_and(|&d| d < 0.0));
    let lin = |v: u32| eo_look::math::srgb_to_linear(v as f64 / 255.0);
    m.layers
        .iter()
        .enumerate()
        .filter(|&(t, layer)| {
            *layer == Layer::Sidewalk
                && off_run(t)
                && m.indices.get(3 * t).and_then(|&v| m.colors.get(v as usize)).is_some_and(|&c| warm([lin(c & 255), lin((c >> 8) & 255), lin((c >> 16) & 255)]) > line)
        })
        .count() as u32
}

/// The terrain's vertex colour at a plan point (scene.rs `colour_at`, the
/// ground tone and the land cover), for the street ground (eo-street
/// `ground::ground_overlay`), which is drawn as terrain. Set by eo-app once
/// the ground's tone is known; unset, the street ground takes the built
/// ground's grey.
static GROUND_COLOUR: std::sync::OnceLock<Arc<dyn Fn(f32, f32) -> u32 + Send + Sync>> = std::sync::OnceLock::new();

/// eo-app: the terrain's vertex colour function for the street ground (once).
pub fn set_ground_colour(f: Arc<dyn Fn(f32, f32) -> u32 + Send + Sync>) {
    let _ = GROUND_COLOUR.set(f);
}

fn ground_colour(x: f32, z: f32) -> u32 {
    GROUND_COLOUR.get().map(|f| f(x, z)).unwrap_or_else(crate::scene::built_ground_color)
}

/// The terrain tiles' own vertices on the elevation grid (their final colour,
/// the surface materials' alpha code included, and their normal's w byte, the
/// grass share or a flora code): vertex (i, j) at (ox + (i + 0.5) cell, oz +
/// (j + 0.5) cell), the cells split along (i + 1, j)-(i, j + 1) as the scene lays them.
struct SceneGround {
    ox: f32,
    oz: f32,
    cell: f32,
    w: usize,
    h: usize,
    colour: Vec<u32>,
    normal_w: Vec<i8>,
    set: Vec<bool>,
}

static SCENE_GROUND: std::sync::OnceLock<SceneGround> = std::sync::OnceLock::new();

/// eo-app, once the scene is built: the street ground (`ground_overlay`) takes
/// the terrain tiles' own vertex data where it is drawn over them, as the GPU
/// interpolates it across their triangles, so the ground shader reads the same
/// material codes and grass share on both (the tone alone before: the street
/// ground's ground took another shading path, angular patches against the
/// terrain's). Copies the terrain objects as `TerrainGrid::from_scene` does.
pub fn set_ground_from_scene(scene: &crate::scene::Scene, meta: &eo_data::ElevationMeta) {
    let (w, h) = (meta.width + 1, meta.height + 1);
    let mut g = SceneGround { ox: meta.origin_x as f32, oz: meta.origin_z as f32, cell: meta.cell_size as f32, w, h, colour: vec![0; w * h], normal_w: vec![0; w * h], set: vec![false; w * h] };
    let side = crate::scene::TILE_CELLS + 1;
    for o in &scene.objects {
        if o.kind & 255 != ObjectKind::Terrain as u32 {
            continue;
        }
        let base = o.base_vertex as usize;
        let Some(first) = scene.vertices.get(base) else { continue };
        let ci = ((first.pos[0] - g.ox) / g.cell - 0.5).round() as i64;
        let cj = ((first.pos[2] - g.oz) / g.cell - 0.5).round() as i64;
        for vz in 0..side {
            for vx in 0..side {
                let Some(v) = scene.vertices.get(base + vz * side + vx) else { continue };
                let (i, j) = (ci + vx as i64, cj + vz as i64);
                if i < 0 || j < 0 || i as usize >= w || j as usize >= h {
                    continue;
                }
                let k = j as usize * w + i as usize;
                g.colour[k] = v.color;
                g.normal_w[k] = (v.normal >> 24) as u8 as i8;
                g.set[k] = true;
            }
        }
    }
    let _ = SCENE_GROUND.set(g);
}

/// The terrain tiles' colour and normal w byte at (x, z), interpolated in their triangle.
fn scene_ground(x: f32, z: f32) -> Option<(u32, i8)> {
    let g = SCENE_GROUND.get()?;
    let (fx, fz) = ((x - g.ox) / g.cell - 0.5, (z - g.oz) / g.cell - 0.5);
    let (i, j) = (fx.floor() as i64, fz.floor() as i64);
    if i < 0 || j < 0 || i as usize + 1 >= g.w || j as usize + 1 >= g.h {
        return None;
    }
    let (u, v) = (fx - i as f32, fz - j as f32);
    let at = |a: i64, b: i64| b as usize * g.w + a as usize;
    let corners: [(usize, f32); 3] = if u + v <= 1.0 {
        [(at(i, j), 1.0 - u - v), (at(i + 1, j), u), (at(i, j + 1), v)]
    } else {
        [(at(i + 1, j + 1), u + v - 1.0), (at(i + 1, j), 1.0 - v), (at(i, j + 1), 1.0 - u)]
    };
    if corners.iter().any(|&(k, _)| !g.set[k]) {
        return None;
    }
    let mut out = 0u32;
    for ch in 0..4 {
        let sum: f32 = corners.iter().map(|&(k, wt)| ((g.colour[k] >> (8 * ch)) & 255) as f32 * wt).sum();
        out |= (sum.round().clamp(0.0, 255.0) as u32) << (8 * ch);
    }
    let nw: f32 = corners.iter().map(|&(k, wt)| g.normal_w[k] as f32 * wt).sum();
    Some((out, nw.round().clamp(-127.0, 127.0) as i8))
}

/// (`--street-pbr`) the carriageway drawn with smooth normals (`smooth_carriageway`).
static SMOOTH_CARRIAGEWAY: AtomicBool = AtomicBool::new(false);

/// eo-app, before any street tile is cooked: whether the carriageway's
/// normals are smoothed (`--street-pbr`; off: each primitive's flat normal, as before).
pub fn set_smooth_carriageway(on: bool) {
    SMOOTH_CARRIAGEWAY.store(on, Ordering::Relaxed);
}

/// The carriageway's normals averaged over its primitives at each shared
/// corner (angle-weighted, positions welded to a centimetre), so the camber's
/// strips and a junction pad's fan shade as the one smooth surface they are:
/// each primitive keeps a flat normal of its own, and under a low sun the
/// facets show as tone wedges converging on the fan's apex. The kerb, walk and
/// paint keep their own (their edges are real). None when there is nothing to do.
pub fn smooth_carriageway(m: &TileMesh) -> Option<Vec<[f32; 3]>> {
    let key = |p: [f32; 3]| ((p[0] as f64 * 100.0).round() as i64, (p[1] as f64 * 100.0).round() as i64, (p[2] as f64 * 100.0).round() as i64);
    let mut sum: HashMap<(i64, i64, i64), [f64; 3]> = HashMap::new();
    let mut any = false;
    for (t, layer) in m.layers.iter().enumerate() {
        if *layer != Layer::Carriageway {
            continue;
        }
        let tri = [m.indices[3 * t] as usize, m.indices[3 * t + 1] as usize, m.indices[3 * t + 2] as usize];
        let p = tri.map(|i| m.positions[i].map(|v| v as f64));
        let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
        let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
        let mut n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        if n[1] < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if nl < 1e-12 {
            continue;
        }
        for c in 0..3 {
            // each corner weighted by its angle (a quad's two triangles count as the quad)
            let (a, b) = (p[(c + 1) % 3], p[(c + 2) % 3]);
            let u = [a[0] - p[c][0], a[1] - p[c][1], a[2] - p[c][2]];
            let v = [b[0] - p[c][0], b[1] - p[c][1], b[2] - p[c][2]];
            let lu = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
            let lv = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if lu < 1e-9 || lv < 1e-9 {
                continue;
            }
            let w = ((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (lu * lv)).clamp(-1.0, 1.0).acos();
            let s = sum.entry(key(m.positions[tri[c]])).or_insert([0.0; 3]);
            for k in 0..3 {
                s[k] += n[k] / nl * w;
            }
        }
        any = true;
    }
    if !any {
        return None;
    }
    let mut out = m.normals.clone();
    for (t, layer) in m.layers.iter().enumerate() {
        if *layer != Layer::Carriageway {
            continue;
        }
        for k in 0..3 {
            let i = m.indices[3 * t + k] as usize;
            if let Some(s) = sum.get(&key(m.positions[i])) {
                let l = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
                if l > 1e-12 {
                    out[i] = [(s[0] / l) as f32, (s[1] / l) as f32, (s[2] / l) as f32];
                }
            }
        }
    }
    Some(out)
}

/// Split a tile mesh into the street-material part and the plain part (paint,
/// banks), as GPU vertices: rgb the JS palette tint, alpha the street class,
/// the normal's w the distance to the kerb line (/ 6.35 m, -1 none).
/// Returns (vertices, indices of the street object, of the plain object, of
/// the street ground: drawn as terrain, in the terrain's own colours).
pub fn to_gpu(m: &TileMesh, pal: Option<&StreetPalette>) -> (Vec<Vertex>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let (v, tex, plain, ground, _) = to_gpu_with_semantics(m, None, pal);
    (v, tex, plain, ground)
}

/// True when the underlying terrain at `(x, z)` is built-up urban ground (WorldCover 50 / concrete /
/// asphalt) rather than grass, parks, planting, dry hillside grass, bare soil, sand, or water.
/// Used to route `--sidewalk-blend` flush-stitched urban plaza triangles (e.g. Embarcadero BART Plaza)
/// to 4K CC0 concrete plaza paving while leaving parks, hillsides, and yards as natural terrain ground.
fn is_urban_plaza_ground_sample(color: u32, nw: i8) -> bool {
    if nw > 12 || nw < 0 {
        return false;
    }
    let r = (color & 0xff) as f32;
    let g = ((color >> 8) & 0xff) as f32;
    let b = ((color >> 16) & 0xff) as f32;
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    if luma < 40.0 {
        return false;
    }
    if g > r * 1.06 && g > b * 1.12 {
        return false;
    }
    if r > b * 1.24 || g > b * 1.24 {
        return false;
    }
    true
}

fn is_urban_plaza_ground(x: f32, z: f32) -> bool {
    let (color, nw) = match scene_ground(x, z) {
        Some((c, w)) => (c, w),
        None => (ground_colour(x, z), 0),
    };
    is_urban_plaza_ground_sample(color, nw)
}

/// Same as `to_gpu`, accepting optional explicit per-vertex `StreetVertexSemantics`
/// from `eo-streetscape` (`None` falls back cleanly to legacy `eo-street` encoding).
pub fn to_gpu_with_semantics(
    m: &TileMesh,
    semantics: Option<&[StreetVertexSemantics]>,
    pal: Option<&StreetPalette>,
) -> (Vec<Vertex>, Vec<u32>, Vec<u32>, Vec<u32>, Option<Vec<StreetVertexSemantics>>) {
    let smooth = if SMOOTH_CARRIAGEWAY.load(Ordering::Relaxed) || street_semantics_active() { smooth_carriageway(m) } else { None };
    let normals = smooth.as_deref().unwrap_or(&m.normals);
    let valid_sem = semantics.filter(|s| s.len() == m.positions.len());
    let mut vcls: Vec<(u8, bool)> = vec![(class::PAINT, false); m.positions.len()];
    for (t, layer) in m.layers.iter().enumerate() {
        for k in 0..3 {
            let v = m.indices[3 * t + k] as usize;
            vcls[v] = vertex_class(*layer, m.colors[v]);
        }
    }
    let textured = pal.is_some();
    let mut ground_v = vec![false; m.positions.len()];
    let mut plaza_v = vec![false; m.positions.len()];
    let mut plaza_tri = vec![false; m.layers.len()];
    let mut terrace_v = vec![false; m.positions.len()];
    let mut terrace_tri = vec![false; m.layers.len()];
    for (t, layer) in m.layers.iter().enumerate() {
        if *layer == Layer::Ground {
            let tri = &m.indices[3 * t..3 * t + 3];
            let is_marked_plaza = textured
                && tri.iter().all(|&vi| (m.colors[vi as usize] >> 24) == eo_street::ground::PLAZA_GROUND_MARK);
            let is_plaza = is_marked_plaza && {
                let p0 = m.positions[tri[0] as usize];
                let p1 = m.positions[tri[1] as usize];
                let p2 = m.positions[tri[2] as usize];
                let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
                let cz = (p0[2] + p1[2] + p2[2]) / 3.0;
                is_urban_plaza_ground(cx, cz)
            };
            plaza_tri[t] = is_plaza;
            for &vi in tri {
                if is_plaza {
                    plaza_v[vi as usize] = true;
                } else {
                    ground_v[vi as usize] = true;
                }
            }
        } else if *layer == Layer::Verge {
            let tri = &m.indices[3 * t..3 * t + 3];
            if tri.iter().all(|&vi| {
                (m.colors[vi as usize] >> 24) == eo_street::streetscape_adapter::TERRACE_GROUND_MARK
            }) {
                terrace_tri[t] = true;
                for &vi in tri {
                    terrace_v[vi as usize] = true;
                }
            }
        }
    }
    let make_ground_vertex = |i: usize| -> Vertex {
        let c = m.colors[i];
        let p = m.positions[i];
        let n = eo_assets::glb::pack_normal(Vec3::from(normals[i]));
        // (`--ground-level`) a front yard's planted ground: its own tone (eo-street `frontage_ground_level`)
        if c >> 24 == eo_street::grounding::YARD_GROUND_MARK && crate::ground_level::on() {
            return Vertex { pos: p, normal: n & 0x00ff_ffff, color: (c & 0x00ff_ffff) | (255 << 24) };
        }
        match scene_ground(p[0], p[2]) {
            Some((color, w)) => Vertex { pos: p, normal: n | ((w as u8 as u32) << 24), color },
            None => Vertex { pos: p, normal: n, color: ground_colour(p[0], p[2]) },
        }
    };
    let make_plaza_vertex = |i: usize| -> Vertex {
        let c = m.colors[i];
        let mut normal = eo_assets::glb::pack_normal(Vec3::from(normals[i]));
        // `kerb = -1.0` (`-127`) selects world-aligned 4K CC0 promenade / plaza concrete paving.
        let w: i8 = -127;
        normal = (normal & 0x00ff_ffff) | ((w as u8 as u32) << 24);
        let color = (c & 0x00ff_ffff) | ((class::FOOTWAY as u32) << 24);
        Vertex { pos: m.positions[i], normal, color }
    };
    let mut vertices: Vec<Vertex> = (0..m.positions.len())
        .map(|i| {
            let c = m.colors[i];
            let color = (c & 0x00ff_ffff) | ((vcls[i].0 as u32) << 24);
            if plaza_v[i] && !ground_v[i] {
                return make_plaza_vertex(i);
            }
            if terrace_v[i] && !ground_v[i] && !plaza_v[i] {
                let n = eo_assets::glb::pack_normal(Vec3::from(normals[i]));
                return Vertex {
                    pos: m.positions[i],
                    normal: n & 0x00ff_ffff,
                    color: (c & 0x00ff_ffff) | (255 << 24),
                };
            }
            if ground_v[i] {
                return make_ground_vertex(i);
            }
            let mut normal = eo_assets::glb::pack_normal(Vec3::from(normals[i]));
            let kerb = m.kerb.get(i).copied().unwrap_or(-1.0);
            let w: i8 = if kerb >= 0.0 { ((kerb / 6.35).min(1.0) * 127.0).round() as i8 } else { -127 };
            normal = (normal & 0x00ff_ffff) | ((w as u8 as u32) << 24);
            Vertex { pos: m.positions[i], normal, color }
        })
        .collect();
    let mut sem_out: Option<Vec<StreetVertexSemantics>> = valid_sem.map(|s| {
        s.iter()
            .map(|&v| {
                // Covers and grates use the shader's iron finish, without classifying them as rails in the mesh.
                let surface_kind = match (v.surface_kind, v.material_id) {
                    (sem_kind::MARKING, sem_kind::HANDRAIL) => sem_kind::HANDRAIL,
                    _ => v.surface_kind,
                };
                StreetVertexSemantics { surface_kind, flags: v.flags | sem_flags::VALID, ..v }
            })
            .collect()
    });
    let mut split_plaza_v: HashMap<u32, u32> = HashMap::new();
    let (mut tex, mut plain, mut ground) = (vec![], vec![], vec![]);
    for (t, layer) in m.layers.iter().enumerate() {
        let tri = &m.indices[3 * t..3 * t + 3];
        if plaza_tri[t] {
            for &vi in tri {
                let idx = if ground_v[vi as usize] {
                    *split_plaza_v.entry(vi).or_insert_with(|| {
                        let ni = vertices.len() as u32;
                        vertices.push(make_plaza_vertex(vi as usize));
                        if let Some(ref mut s_vec) = sem_out {
                            let base_s = s_vec[vi as usize];
                            s_vec.push(base_s);
                        }
                        ni
                    })
                } else {
                    vi
                };
                tex.push(idx);
            }
        } else if terrace_tri[t] || *layer == Layer::Ground {
            ground.extend_from_slice(tri);
        } else if textured && vcls[tri[0] as usize].1 {
            tex.extend_from_slice(tri)
        } else {
            plain.extend_from_slice(tri)
        }
    }
    (vertices, tex, plain, ground, sem_out)
}

fn bounds(v: &[Vertex]) -> ([f32; 3], [f32; 3]) {
    let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in v {
        for k in 0..3 {
            mn[k] = mn[k].min(p.pos[k]);
            mx[k] = mx[k].max(p.pos[k]);
        }
    }
    (mn, mx)
}

/// Static far and coarse geometry of every tile, for the scene.
pub struct StreetStatic {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub objects: Vec<GpuObject>,
    pub far_triangles: u64,
    pub coarse_triangles: u64,
}

impl StreetSet {
    /// Tiles, groups and the static far/coarse levels (built on `threads` threads).
    pub fn prepare(world: Arc<StreetWorld>, group_base: u32, palette: Option<StreetPalette>, threads: usize) -> (Self, StreetStatic) {
        let keys = world.tile_keys();
        let chunk = keys.len().div_ceil(threads.max(1)).max(1);
        let built: Vec<(TileMesh, TileMesh)> = std::thread::scope(|s| {
            let hs: Vec<_> = keys
                .chunks(chunk)
                .map(|ks| {
                    let w = &world;
                    s.spawn(move || ks.iter().map(|k| (w.far_tile_mesh(*k), w.coarse_tile_mesh(*k))).collect::<Vec<_>>())
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let mut st = StreetStatic { vertices: vec![], indices: vec![], objects: vec![], far_triangles: 0, coarse_triangles: 0 };
        let n_tiles = keys.len();
        let mut tiles = vec![StreetTile { key: (0, 0), min: [0.0; 2], max: [0.0; 2] }; n_tiles];
        let mut groups = vec![GpuLodGroup { center: [0.0; 3], radius: 0.0, ready: 0, detailed: 2, kind: GROUP_KIND_STREET, level: 1 }; n_tiles];
        let mut tile_of_key = HashMap::with_capacity(n_tiles);
        let tm = eo_street::STREET_TILE_M as f32;
        let street_mat = palette.map(|p| p.base).unwrap_or(MATERIAL_VERTEX_COLOUR);

        // Group child 128 m tiles into 4x4 (512 m) super-tiles in deterministic order.
        // Each super-tile's child far (and coarse) vertices and indices are emitted
        // contiguously so the super-tile object aliases the exact same vertex/index
        // slices with zero extra VRAM.
        let mut super_buckets: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
        for (t, key) in keys.iter().enumerate() {
            super_buckets
                .entry((key.0.div_euclid(STREET_SUPER_SIZE), key.1.div_euclid(STREET_SUPER_SIZE)))
                .or_default()
                .push(t);
        }

        let mut super_groups: Vec<GpuLodGroup> = Vec::with_capacity(super_buckets.len());
        for (super_idx, (_skey, member_ts)) in super_buckets.into_iter().enumerate() {
            let super_group = group_base + n_tiles as u32 + super_idx as u32;
            let mut ymins = vec![f32::MAX; member_ts.len()];
            let mut ymaxs = vec![f32::MIN; member_ts.len()];

            for (is_far, role, super_role) in [
                (true, LOD_STREET_FAR, LOD_STREET_SUPER_FAR),
                (false, LOD_STREET_COARSE, LOD_STREET_SUPER_COARSE),
            ] {
                let super_base_v = st.vertices.len() as i32;
                let mut pending_tex: Vec<(usize, [f32; 3], [f32; 3], Vec<u32>)> = Vec::new();
                let mut pending_plain: Vec<(usize, [f32; 3], [f32; 3], Vec<u32>)> = Vec::new();

                for (m, &t) in member_ts.iter().enumerate() {
                    let mesh = if is_far { &built[t].0 } else { &built[t].1 };
                    if mesh.indices.is_empty() {
                        continue;
                    }
                    let (verts, mut tex, mut plain, _) = to_gpu(mesh, palette.as_ref());
                    let (mn, mx) = bounds(&verts);
                    ymins[m] = ymins[m].min(mn[1]);
                    ymaxs[m] = ymaxs[m].max(mx[1]);
                    let v_off = (st.vertices.len() as i32 - super_base_v) as u32;
                    st.vertices.extend_from_slice(&verts);
                    if !tex.is_empty() {
                        if v_off != 0 {
                            for idx in &mut tex {
                                *idx += v_off;
                            }
                        }
                        pending_tex.push((t, mn, mx, tex));
                    }
                    if !plain.is_empty() {
                        if v_off != 0 {
                            for idx in &mut plain {
                                *idx += v_off;
                            }
                        }
                        pending_plain.push((t, mn, mx, plain));
                    }
                }

                for (pending, kind, mat) in [
                    (pending_tex, ObjectKind::Street, street_mat),
                    (pending_plain, ObjectKind::StreetPaint, MATERIAL_VERTEX_COLOUR),
                ] {
                    if pending.is_empty() {
                        continue;
                    }
                    let super_first = st.indices.len() as u32;
                    let (mut smn, mut smx) = ([f32::MAX; 3], [f32::MIN; 3]);
                    for (t, mn, mx, idx) in pending {
                        let first = st.indices.len() as u32;
                        st.indices.extend_from_slice(&idx);
                        let mut o = GpuObject::new(kind, mn, mx, first, idx.len() as u32, super_base_v);
                        o.material = mat;
                        o.lod_group = group_base + t as u32;
                        o.lod_role = role;
                        // 1-based super-group index checked by cull shaders to suppress
                        // individual child draws when the enclosing super-tile is active.
                        o.far_first_index = super_group + 1;
                        st.objects.push(o);
                        for k in 0..3 {
                            smn[k] = smn[k].min(mn[k]);
                            smx[k] = smx[k].max(mx[k]);
                        }
                        if is_far {
                            st.far_triangles += idx.len() as u64 / 3;
                        } else {
                            st.coarse_triangles += idx.len() as u64 / 3;
                        }
                    }
                    let super_count = st.indices.len() as u32 - super_first;
                    let mut so = GpuObject::new(kind, smn, smx, super_first, super_count, super_base_v);
                    so.material = mat;
                    so.lod_group = super_group;
                    so.lod_role = super_role;
                    st.objects.push(so);
                }
            }

            // Finalize child groups[0..n_tiles] (keeping 1-to-1 indexing with tiles[t])
            // and build a super-tile bounding sphere that encloses every child sphere so
            // `d_super <= d_child` holds for all camera positions.
            let (mut cmin, mut cmax) = ([f32::MAX; 3], [f32::MIN; 3]);
            for (m, &t) in member_ts.iter().enumerate() {
                let key = keys[t];
                let (x0, z0) = (key.0 as f32 * tm, key.1 as f32 * tm);
                let (ymin, ymax) = if ymins[m] > ymaxs[m] { (0.0, 0.0) } else { (ymins[m], ymaxs[m]) };
                let c = [x0 + tm / 2.0, (ymin + ymax) / 2.0, z0 + tm / 2.0];
                let r = 0.5 * ((tm + 24.0).powi(2) * 2.0 + (ymax - ymin + 4.0).powi(2)).sqrt();
                groups[t] = GpuLodGroup { center: c, radius: r, ready: 0, detailed: 2, kind: GROUP_KIND_STREET, level: 1 };
                tile_of_key.insert(key, t as u32);
                tiles[t] = StreetTile { key, min: [x0, z0], max: [x0 + tm, z0 + tm] };
                for k in 0..3 {
                    cmin[k] = cmin[k].min(c[k]);
                    cmax[k] = cmax[k].max(c[k]);
                }
            }
            let sc = [(cmin[0] + cmax[0]) * 0.5, (cmin[1] + cmax[1]) * 0.5, (cmin[2] + cmax[2]) * 0.5];
            let sc_v = Vec3::from_array(sc);
            let sr = member_ts
                .iter()
                .map(|&t| (Vec3::from_array(groups[t].center) - sc_v).length() + groups[t].radius)
                .fold(0.0f32, f32::max);
            super_groups.push(GpuLodGroup { center: sc, radius: sr, ready: 0, detailed: 2, kind: GROUP_KIND_STREET_SUPER, level: 1 });
        }
        groups.extend(super_groups);
        (Self { world, tiles, tile_of_key, group_base, groups, palette }, st)
    }

    pub fn tile_distance(&self, t: usize, cam: Vec3) -> f32 {
        let tile = &self.tiles[t];
        let dx = (tile.min[0] - cam.x).max(0.0).max(cam.x - tile.max[0]);
        let dz = (tile.min[1] - cam.z).max(0.0).max(cam.z - tile.max[1]);
        (dx * dx + dz * dz).sqrt()
    }

    /// the tile's box: its square x the height range its group
    /// sphere was made from (`prepare`: r = 0.5 sqrt(2 (tm + 24)^2 + (dy + 4)^2)).
    pub fn tile_box(&self, t: usize) -> (Vec3, Vec3) {
        let (tile, g) = (&self.tiles[t], &self.groups[t]);
        let tm = eo_street::STREET_TILE_M as f32;
        let h = (4.0 * g.radius * g.radius - 2.0 * (tm + 24.0).powi(2)).max(0.0).sqrt();
        (Vec3::new(tile.min[0], g.center[1] - 0.5 * h, tile.min[1]), Vec3::new(tile.max[0], g.center[1] + 0.5 * h, tile.max[1]))
    }
}

// ---------------------------------------------------------------------------
// Runtime: near packs.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub struct StreetArena {
    pub vertex_base: u32,
    pub vertex_capacity: u32,
    pub index_base: u32,
    pub index_capacity: u32,
    pub object_base: u32,
    pub object_capacity: u32,
}

pub struct StreetPack {
    pub tile: u32,
    pub vbytes: Vec<u8>,
    pub tex: Vec<u32>,
    pub plain: Vec<u32>,
    /// the street ground's triangles (eo-street `ground_overlay`), drawn as terrain.
    pub ground: Vec<u32>,
    steps: Vec<u32>,
    pub nv: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub ms: f64,
    pub triangles: u64,
    /// (`--walk-chroma`'s count) the triangles the walk tint reaches (`walk_concrete_triangles`).
    pub walk_triangles: u32,
    /// (`--brick-tone`'s count) the triangles laid as brick pavers (`brick_paver_triangles`).
    pub brick_triangles: u32,
    /// the tile's street decals (when the CC0 decal buffers are attached).
    pub decals: Option<crate::cc0_decals::TileDecals>,
    /// optional per-vertex layout semantics bytes (`--streetscape-look`, `eo-streetscape`).
    pub sem_bytes: Option<Vec<u8>>,
    /// (`--drawn-ground-plane`) the drawn ground at the plane's cells in the tile.
    pub(crate) drawn: Option<Box<[f32; crate::drawn_ground::CELLS * crate::drawn_ground::CELLS]>>,
    /// (`--city-clusters`) the street part's clusters.
    pub(crate) city: Option<crate::city_clusters::Range>,
}

impl StreetPack {
    fn lawn_paving(&self) -> crate::lawn_blades::LawnPaving<'_> {
        crate::lawn_blades::LawnPaving { ground: &self.ground, street: &self.tex, steps: &self.steps }
    }
}

#[derive(Clone, Copy, Debug)]
struct Alloc {
    vertex: u32,
    vertices: u32,
    index: u32,
    indices: u32,
    object: u32,
    objects: u32,
    /// the pack's `walk_triangles`, kept for `StreetStats::resident_walk_triangles`.
    walk: u32,
    /// the pack's `brick_triangles`, kept for `StreetStats::resident_brick_triangles`.
    brick: u32,
}

enum Slot {
    Requested,
    Ready,
    Preparing,
    Uploading(Alloc),
    Resident(Alloc),
    /// arrived while the arena was full; asked for again once it frees space.
    Deferred,
}

#[derive(Clone, Debug, Default)]
pub struct StreetStats {
    pub packs_cooked: usize,
    pub packs_uploaded: usize,
    pub packs_evicted: usize,
    pub packs_dropped_unneeded: usize,
    pub packs_skipped_arena_full: usize,
    pub worker_ms: f64,
    pub max_cook_ms: f64,
    pub ready_peak: usize,
    pub install_budget_stops: u64,
    pub max_pack_install_ms: f64,
    pub overlay_packs: usize,
    pub max_overlay_worker_ms: f64,
    pub resident: usize,
    pub resident_triangles: u64,
    /// (`--walk-chroma`'s count) of `resident_triangles`, those the walk tint reaches.
    pub resident_walk_triangles: u64,
    /// (`--brick-tone`'s count) of `resident_triangles`, those laid as brick pavers.
    pub resident_brick_triangles: u64,
    pub resident_vertex_bytes: u64,
    pub resident_index_bytes: u64,
    pub group_bytes_written: u64,
    /// decals placed and written, cell overflows, tiles whose slot was taken.
    pub decals_written: u64,
    pub decals_dropped: u64,
    pub decal_slot_busy: u64,
    /// (play) Tiles in the collision ring the camera saw with no near pack
    /// resident (drawn as far strips while collided as the near street),
    /// summed over updates, and the updates with any (`collision_ring`).
    pub ring_far_tiles: u64,
    pub ring_far_updates: u64,
}

pub struct StreetRuntime {
    pub set: Arc<StreetSet>,
    pub arena: StreetArena,
    pub radii: StreetRadii,
    vtx: RangeAlloc,
    idx: RangeAlloc,
    obj: RangeAlloc,
    slots: HashMap<u32, Slot>,
    pending: Arc<Mutex<Vec<u32>>>,
    /// requests and cancellations not yet applied to `pending`.
    outbox: crate::hitch::Outbox<u32>,
    camera: Arc<Mutex<Vec3>>,
    arrivals: Arrivals,
    overlay: Option<OverlayWorker>,
    stop: Arc<AtomicBool>,
    in_flight: Arc<AtomicUsize>,
    threads: Vec<std::thread::JoinHandle<()>>,
    pub stats: StreetStats,
    pub last_group_bytes: u64,
    pub updates: u64,
    /// which tile holds each decal-grid slot (cc0::slot_of).
    decal_slot: Vec<Option<u32>>,
    /// the widened view the workers order by, the near packs'
    /// hysteresis, and the near tiles the last `update` left out as out of view.
    view: Arc<Mutex<Option<crate::view_detail::ViewCone>>>,
    hold: crate::view_detail::ViewHold<u32>,
    pub near_out_of_view: usize,
    /// the arena freed space since a tile was deferred.
    freed: bool,
    /// True once any tile has uploaded explicit `StreetVertexSemantics`; when
    /// true, subsequent legacy tiles zero their vertex slice so recycled slots
    /// never leak stale semantics.
    sem_ever_written: bool,
    /// Reusable per-frame scratch sets (`update`) to avoid heap allocations.
    wanted_scratch: HashSet<u32>,
    gone_scratch: HashSet<u32>,
    /// (`--rt-near-streets`) an uploading pack's traced geometry, added to the traced
    /// scene when the pack turns resident (`after_pump`), as kit.rs does.
    rt_pending: HashMap<u32, (Vec<crate::rt_scene::RtGeom>, Vec3, Vec3)>,
    /// (`--city-clusters`) an uploading pack's records, given to the table when
    /// the pack turns resident.
    city_pending: HashMap<u32, crate::city_clusters::Placed>,
    /// (`--drawn-ground-plane`) a pack's drawn ground, until its tile is shown.
    drawn_pending: HashMap<u32, Box<[f32; crate::drawn_ground::CELLS * crate::drawn_ground::CELLS]>>,
    /// tiles drawn this run with their near pack requested inside the near zone
    /// whatever the view (`--no-street-near-zone` off), for the bench and the log.
    pub near_zone_requests: u64,
}

fn tag_of(tile: u32) -> u64 {
    TAG_STREET | tile as u64
}

/// (`--no-street-near-zone` off) What a near-zone tile's request rank is lowered by,
/// so it is cooked before any tile ranked by the view (`view_detail::rank` is at
/// most `1e6` plus a tile's distance), nearest first: an f32 step at 2e6 is 0.25 m,
/// so the zone's distances (under `NEAR_ZONE_M`) keep their order.
const NEAR_ZONE_RANK: f32 = 2.0e6;

// One burst can finish several large tiles together. Queue only a bounded
// number of complete packs and rank them again after camera motion. Keep a
// pack atomic so grass masking and street geometry always use the same data.
const STREET_INSTALL_SLICE: std::time::Duration = std::time::Duration::from_micros(400);

fn street_rank(set: &StreetSet, tile: u32, cam: Vec3, cone: Option<&crate::view_detail::ViewCone>) -> f32 {
    let d = set.tile_distance(tile as usize, cam);
    if crate::street_render::near_zone() && d <= crate::street_render::NEAR_ZONE_M {
        return d - NEAR_ZONE_RANK;
    }
    let (mn, mx) = set.tile_box(tile as usize);
    crate::view_detail::rank(cone, mn, mx, d)
}

struct Arrivals {
    rx: Receiver<StreetPack>,
    ready: Vec<StreetPack>,
    limit: usize,
}

// A single writer preserves the order of height lifts and paving masks.
// Keep the tile with it, outside the GPU arenas, until all its changes are
// ready. A result owns the only outstanding pack, including during shutdown.
struct OverlayWorker {
    tx: std::sync::mpsc::SyncSender<(StreetPack, Arc<crate::lawn_blades::LawnRaster>)>,
    rx: Receiver<(StreetPack, crate::lawn_blades::StreetPackDirty, f64)>,
    busy: bool,
}

impl OverlayWorker {
    fn start(threads: &mut Vec<std::thread::JoinHandle<()>>) -> Self {
        let (tx, work) = std::sync::mpsc::sync_channel::<(StreetPack, Arc<crate::lawn_blades::LawnRaster>)>(1);
        let (done, rx) = std::sync::mpsc::sync_channel(1);
        threads.push(std::thread::spawn(move || {
            while let Ok((pack, raster)) = work.recv() {
                let start = Instant::now();
                let dirty = raster.prepare(pack.min, pack.max, bytemuck::cast_slice(&pack.vbytes), pack.lawn_paving());
                let ms = start.elapsed().as_secs_f64() * 1e3;
                if done.send((pack, dirty, ms)).is_err() {
                    break;
                }
            }
        }));
        Self { tx, rx, busy: false }
    }

    fn submit(&mut self, pack: StreetPack, raster: Arc<crate::lawn_blades::LawnRaster>) {
        assert!(!self.busy);
        self.tx.try_send((pack, raster)).expect("idle street overlay worker");
        self.busy = true;
    }

    fn take_ready(&mut self) -> Option<(StreetPack, crate::lawn_blades::StreetPackDirty, f64)> {
        match self.rx.try_recv() {
            Ok(result) => {
                self.busy = false;
                Some(result)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => panic!("street overlay worker stopped"),
        }
    }
}

impl Arrivals {
    fn new(workers: usize) -> (Self, std::sync::mpsc::SyncSender<StreetPack>) {
        let limit = workers.max(1) * 2;
        let (tx, rx) = std::sync::mpsc::sync_channel(limit);
        (Self { rx, ready: Vec::with_capacity(limit), limit }, tx)
    }

    fn stage(&mut self, slots: &mut HashMap<u32, Slot>, stats: &mut StreetStats) {
        // A cancelled tile may have been cooked twice during a rapid turn.
        // An older result is valid only while the tile is still requested.
        self.ready.retain(|p| {
            let keep = matches!(slots.get(&p.tile), Some(Slot::Ready));
            stats.packs_dropped_unneeded += usize::from(!keep);
            keep
        });
        for _ in self.ready.len()..self.limit {
            let Ok(pack) = self.rx.try_recv() else { break };
            crate::hitch::count(crate::hitch::Event::Arrival, 1);
            stats.worker_ms += pack.ms;
            stats.max_cook_ms = stats.max_cook_ms.max(pack.ms);
            stats.packs_cooked += 1;
            if let Some(s @ Slot::Requested) = slots.get_mut(&pack.tile) {
                *s = Slot::Ready;
                self.ready.push(pack);
            } else {
                stats.packs_dropped_unneeded += 1;
            }
        }
        stats.ready_peak = stats.ready_peak.max(self.ready.len());
    }

    fn next(&mut self, rank: impl Fn(u32) -> f32) -> Option<StreetPack> {
        let i = self.ready.iter().enumerate()
            .map(|(i, p)| (i, rank(p.tile), p.tile))
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.2.cmp(&b.2)))?.0;
        Some(self.ready.swap_remove(i))
    }

    /// Check between installs only. Always admit the first tile, even if
    /// its upload alone fills this frame's byte allowance.
    fn should_yield(&self, elapsed: std::time::Duration, bytes: u64, budget: u64) -> bool {
        !self.ready.is_empty() && (elapsed >= STREET_INSTALL_SLICE || bytes >= budget)
    }

    fn disconnect(&mut self) {
        // A worker blocked on a full channel must wake before we join it.
        self.rx = std::sync::mpsc::channel().1;
    }
}

/// (`--rt-near-streets`) A near pack's objects as the traced scene's geometries: the
/// pack's whole vertex range (`vertex_base`, `nv`: each part's indices point into it)
/// and each non-empty part's index range, material and kind (street 6, paint and
/// banks 7, the street ground 1: rt_scene.wgsl `rt_albedo` shades all three). None
/// for a pack with nothing to trace.
pub(crate) fn rt_geoms(objects: &[GpuObject], vertex_base: u32, nv: u32, min: [f32; 3], max: [f32; 3]) -> Option<(Vec<crate::rt_scene::RtGeom>, Vec3, Vec3)> {
    let geoms: Vec<crate::rt_scene::RtGeom> = objects
        .iter()
        .filter(|o| o.index_count >= 3 && nv > 0)
        .map(|o| crate::rt_scene::RtGeom {
            base_vertex: vertex_base,
            vertex_count: nv,
            first_index: o.first_index,
            index_count: o.index_count / 3 * 3,
            material: o.material,
            kind: o.kind & 255,
        })
        .collect();
    (!geoms.is_empty()).then(|| (geoms, Vec3::from(min), Vec3::from(max)))
}

pub fn cook_pack(set: &StreetSet, tile: u32) -> StreetPack {
    let t0 = Instant::now();
    let key = set.tiles[tile as usize].key;
    let mesh = set.world.drawn_mesh(key);
    let explicit_sem = street_semantics_active().then(|| tile_semantics(key, &mesh)).flatten();
    let (verts, tex, plain, ground, sem) = to_gpu_with_semantics(&mesh, explicit_sem.as_deref(), set.palette.as_ref());
    let (min, max) = if verts.is_empty() { ([0.0; 3], [0.0; 3]) } else { bounds(&verts) };
    // the tile's wear decals, placed on the plan of it and its neighbours.
    let decals = crate::cc0::DECALS_WANTED
        .load(Ordering::Relaxed)
        .then(|| crate::cc0_decals::pack(key, eo_street::STREET_TILE_M as f32, crate::cc0_decals::place(&set.world, key)));
    let sem_bytes = sem.map(|s| bytemuck::cast_slice(&s).to_vec());
    let city = crate::city_clusters::on().then(|| crate::city_clusters::cook_draw(ObjectKind::Street as u32, &verts, &tex)).flatten();
    let drawn = crate::drawn_ground::on().then(|| crate::drawn_ground::heights(key, |x, z| set.world.ground(x, z).max(eo_data::SEA_LEVEL_Y), |x, z| set.world.paved_heights(x, z), |x, z| set.world.open_ground_at(x, z)));
    StreetPack {
        drawn,
        city,
        decals,
        sem_bytes,
        tile,
        steps: mesh.stair_paving(),
        nv: verts.len() as u32,
        vbytes: bytemuck::cast_slice(&verts).to_vec(),
        triangles: (tex.len() + plain.len() + ground.len()) as u64 / 3,
        // counted only with `--walk-chroma` on (its play counter); 0 off
        walk_triangles: if crate::weathering::walk_chroma() { walk_concrete_triangles(&mesh) } else { 0 },
        // counted only with `--brick-tone` on (its play counter); 0 off
        brick_triangles: if crate::street_pbr::brick_tone() { brick_paver_triangles(&mesh) } else { 0 },
        tex,
        plain,
        ground,
        min,
        max,
        ms: t0.elapsed().as_secs_f64() * 1e3,
    }
}

impl StreetRuntime {
    /// Hysteresis timestamps belong to the camera clock that observed them.
    pub fn exchange_view_hold(&mut self, other: &mut crate::view_detail::ViewHold<u32>) {
        std::mem::swap(&mut self.hold, other);
    }

    pub fn start(set: Arc<StreetSet>, arena: StreetArena, radii: StreetRadii, threads: usize, camera: Vec3) -> Self {
        let (arrivals, tx) = Arrivals::new(threads);
        let pending: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(vec![]));
        let cam = Arc::new(Mutex::new(camera));
        let stop = Arc::new(AtomicBool::new(false));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let view: Arc<Mutex<Option<crate::view_detail::ViewCone>>> = Arc::new(Mutex::new(None));
        let mut handles = vec![];
        for _ in 0..threads.max(1) {
            let (tx, pending, cam, stop, in_flight, set) = (tx.clone(), pending.clone(), cam.clone(), stop.clone(), in_flight.clone(), set.clone());
            let view = view.clone();
            handles.push(std::thread::spawn(move || {
                crate::hitch::worker_started(); // below the render thread
                while !stop.load(Ordering::Relaxed) {
                    let next = {
                        let c = *cam.lock().unwrap();
                        let v = *view.lock().unwrap();
                        let mut p = pending.lock().unwrap();
                        // in view first by screen importance, then nearest (no view: nearest, as before).
                        let best = p
                            .iter()
                            .enumerate()
                            .map(|(k, &t)| (k, street_rank(&set, t, c, v.as_ref())))
                            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                        best.map(|(k, _)| {
                            in_flight.fetch_add(1, Ordering::SeqCst);
                            p.swap_remove(k)
                        })
                    };
                    let Some(tile) = next else {
                        std::thread::sleep(std::time::Duration::from_millis(4));
                        continue;
                    };
                    let pack = cook_pack(&set, tile);
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    if tx.send(pack).is_err() {
                        break;
                    }
                }
            }));
        }
        Self {
            vtx: RangeAlloc::new(arena.vertex_capacity),
            idx: RangeAlloc::new(arena.index_capacity),
            obj: RangeAlloc::new(arena.object_capacity),
            set,
            arena,
            radii,
            slots: HashMap::new(),
            pending,
            outbox: Default::default(),
            camera: cam,
            arrivals,
            overlay: None,
            stop,
            in_flight,
            threads: handles,
            stats: StreetStats::default(),
            last_group_bytes: 0,
            updates: 0,
            decal_slot: vec![None; crate::cc0::SLOTS as usize], // cc0
            view,
            hold: Default::default(),
            near_out_of_view: 0,
            freed: false,
            sem_ever_written: false,
            wanted_scratch: HashSet::new(),
            gone_scratch: HashSet::new(),
            rt_pending: HashMap::new(),
            city_pending: HashMap::new(),
            drawn_pending: HashMap::new(),
            near_zone_requests: 0,
        }
    }

    /// whether the tile's near pack is resident (its group's ready bit).
    pub fn is_resident(&self, tile: u32) -> bool {
        matches!(self.slots.get(&tile), Some(Slot::Resident(_)))
    }

    pub fn begin_frame(&mut self) {
        self.last_group_bytes = 0;
    }

    pub fn update(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, uploads: &mut UploadQueue, cam: Vec3) {
        self.updates += 1;
        crate::hitch::try_set(&self.camera, cam); // never wait for a worker's lock
        // the far strips are static (radial); a near pack is wanted
        // only while its tile is in the widened view (or was, within the hold).
        let cone = renderer.view_cone();
        crate::hitch::try_set(&self.view, cone);
        self.near_out_of_view = 0;
        // a deferred tile (the arena was full) is asked for again
        // once space freed; while one waits, nothing out of view is held and
        // nothing past the load radius is kept.
        if self.freed {
            self.slots.retain(|_, s| !matches!(s, Slot::Deferred));
            self.freed = false;
        }
        let under = self.slots.values().any(|s| matches!(s, Slot::Deferred));
        let r = self.radii;
        let (ring, keep_ring) = collision_ring();
        let mut ring_far = 0u64;
        let tm = eo_street::STREET_TILE_M;
        let reach = (r.near_drop as f64 / tm).ceil() as i32 + 1;
        let (cx, cz) = eo_street::tile_key(cam.x as f64, cam.z as f64);
        let near_zone = crate::street_render::near_zone();
        self.wanted_scratch.clear();
        for tz in cz - reach..=cz + reach {
            for tx in cx - reach..=cx + reach {
                let Some(&t) = self.set.tile_of_key.get(&(tx, tz)) else { continue };
                let d = self.set.tile_distance(t as usize, cam);
                let ringed = ring > 0.0 && d <= ring;
                if ringed && !matches!(self.slots.get(&t), Some(Slot::Resident(_))) && cone.as_ref().is_none_or(|c| {
                    let (mn, mx) = self.set.tile_box(t as usize);
                    c.sees_box(mn, mx)
                }) {
                    ring_far += 1;
                }
                if near_zone && d <= crate::street_render::NEAR_ZONE_M {
                    // (`--no-street-near-zone` off) under and round the player whatever the view
                    if !self.slots.contains_key(&t) {
                        self.near_zone_requests += 1;
                    }
                    self.wanted_scratch.insert(t);
                    continue;
                }
                if d <= r.near_load || (!under && d <= r.near_drop && self.slots.contains_key(&t)) {
                    if let Some(c) = cone.as_ref() {
                        let (mn, mx) = self.set.tile_box(t as usize);
                        let held = self.hold.wanted(c, t, mn, mx);
                        // (play) a tile in the collision ring keeps its near pack out of view too
                        // (`set_collision_ring`), unless the arena is short of room
                        if !(ringed && keep_ring && !under) && (!held || (under && !c.sees_box(mn, mx))) {
                            self.near_out_of_view += 1;
                            continue;
                        }
                    }
                    self.wanted_scratch.insert(t);
                }
            }
        }
        if let Some(c) = cone.as_ref() {
            self.hold.prune(c);
        }
        self.stats.ring_far_tiles += ring_far;
        self.stats.ring_far_updates += u64::from(ring_far > 0);
        let mut evictable = 0;
        let gone: Vec<u32> = self
            .slots
            .iter()
            .filter(|(k, _)| !self.wanted_scratch.contains(k))
            .filter(|(_, s)| {
                if matches!(s, Slot::Resident(_)) {
                    evictable += 1;
                    evictable <= crate::kit::EVICTIONS_PER_FRAME
                } else {
                    true
                }
            })
            .map(|(k, _)| *k)
            .collect();
        if !gone.is_empty() {
            self.gone_scratch.clear();
            self.gone_scratch.extend(gone.iter().copied());
            for k in &self.gone_scratch {
                self.outbox.cancel(*k); // applied without waiting for the workers' lock
            }
            let gone_ref = &self.gone_scratch;
            uploads.cancel(|tag| tag & TAG_STREET == 0 || tag & crate::kit::TAG_KIT != 0 || !gone_ref.contains(&((tag & 0xffff_ffff) as u32)));
            for k in gone {
                match self.slots.remove(&k) {
                    Some(Slot::Resident(a)) => {
                        self.evict(renderer, queue, k, a);
                        self.stats.packs_evicted += 1;
                    }
                    Some(Slot::Uploading(a)) => {
                        self.free(a);
                        self.rt_pending.remove(&k); // (`--rt-near-streets`) never traced
                        self.city_pending.remove(&k);
                        self.stats.packs_dropped_unneeded += 1;
                    }
                    _ => {}
                }
                self.release_decals(renderer, queue, k); // cc0
            }
        }
        for &k in &self.wanted_scratch {
            if !self.slots.contains_key(&k) {
                self.slots.insert(k, Slot::Requested);
                self.outbox.request(k); // hitch
            }
        }
        self.outbox.flush(&self.pending); // try_lock only
        self.arrivals.stage(&mut self.slots, &mut self.stats);
        let start = Instant::now();
        let mut bytes = 0;
        loop {
            let install = Instant::now();
            let mut pack = if let Some(worker) = self.overlay.as_mut().filter(|w| w.busy) {
                let Some((pack, dirty, ms)) = worker.take_ready() else { break };
                self.stats.overlay_packs += 1;
                self.stats.max_overlay_worker_ms = self.stats.max_overlay_worker_ms.max(ms);
                // The lawn keeps admitted tiles' ground changes even on eviction,
                // as it does for a tile cancelled during a partial GPU upload.
                renderer.groundcover.street_lawn().expect("admitted lawn").publish_street_pack(queue, dirty);
                if !matches!(self.slots.get(&pack.tile), Some(Slot::Preparing)) {
                    self.stats.packs_dropped_unneeded += 1;
                    continue;
                }
                pack
            } else {
                let Some(pack) = self.arrivals.next(|t| street_rank(&self.set, t, cam, cone.as_ref())) else { break };
                if !pack.vbytes.is_empty() && (!pack.ground.is_empty() || !pack.tex.is_empty() || !pack.steps.is_empty()) {
                    if let Some(lawn) = renderer.groundcover.street_lawn() {
                        if lawn.raster.overlaps(pack.min, pack.max) {
                            let worker = self.overlay.get_or_insert_with(|| OverlayWorker::start(&mut self.threads));
                            self.slots.insert(pack.tile, Slot::Preparing);
                            worker.submit(pack, lawn.raster.clone());
                            break;
                        }
                    } else {
                        let verts = bytemuck::cast_slice(&pack.vbytes);
                        renderer.groundcover.apply_street_pack(queue, pack.min, pack.max, verts, pack.lawn_paving());
                    }
                }
                pack
            };
            let rt = renderer.rt_scene_live() && crate::street_render::rt_near_streets();
            match self.make_job(&mut pack, rt) {
                Some((job, a)) => {
                    bytes += job.bytes();
                    self.slots.insert(pack.tile, Slot::Uploading(a));
                    uploads.push(job);
                }
                None => {
                    self.slots.insert(pack.tile, Slot::Deferred); // until space frees (was: asked for again every frame)
                    self.stats.packs_skipped_arena_full += 1;
                }
            }
            self.stats.max_pack_install_ms = self.stats.max_pack_install_ms.max(install.elapsed().as_secs_f64() * 1e3);
            if self.arrivals.should_yield(start.elapsed(), bytes, uploads.budget) {
                self.stats.install_budget_stops += 1;
                break;
            }
        }
    }

    fn free(&mut self, a: Alloc) {
        self.vtx.free(a.vertex, a.vertices);
        self.idx.free(a.index, a.indices);
        self.obj.free(a.object, a.objects);
        self.freed = true;
    }

    fn make_job(&mut self, p: &mut StreetPack, rt: bool) -> Option<(Job, Alloc)> {
        let ni = (p.tex.len() + p.plain.len() + p.ground.len()) as u32;
        let objects_needed = if p.ground.is_empty() { 2 } else { 3 };
        let v = self.vtx.alloc(p.nv)?;
        let Some(i) = self.idx.alloc(ni) else {
            self.vtx.free(v, p.nv);
            return None;
        };
        let Some(o) = self.obj.alloc(objects_needed) else {
            self.vtx.free(v, p.nv);
            self.idx.free(i, ni);
            return None;
        };
        let a = Alloc { vertex: v, vertices: p.nv, index: i, indices: ni, object: o, objects: objects_needed, walk: p.walk_triangles, brick: p.brick_triangles };
        let ar = self.arena;
        let group = self.set.group_base + p.tile;
        let base_vertex = (ar.vertex_base + v) as i32;
        let n_tex = p.tex.len() as u32;
        let n_plain = p.plain.len() as u32;
        let mut objects = vec![];
        let mut parts = vec![(0u32, n_tex, ObjectKind::Street), (n_tex, n_plain, ObjectKind::StreetPaint)];
        if !p.ground.is_empty() {
            // the street ground, shaded as the terrain is (draw.wgsl: kind 1 with the vertex colour material)
            parts.push((n_tex + n_plain, p.ground.len() as u32, ObjectKind::Terrain));
        }
        for &(first, count, kind) in &parts {
            let mut ob = GpuObject::new(kind, p.min, p.max, ar.index_base + i + first, count, base_vertex);
            ob.material = if kind == ObjectKind::Street { self.set.palette.map(|q| q.base).unwrap_or(MATERIAL_VERTEX_COLOUR) } else { MATERIAL_VERTEX_COLOUR };
            ob.lod_group = group;
            ob.lod_role = LOD_STREET_NEAR;
            objects.push(ob);
        }
        if rt {
            // (`--rt-near-streets`) the pack's parts as the traced scene's geometries: its whole
            // vertex range (every part indexes into it) and each part's index range, material and kind.
            if let Some(entry) = rt_geoms(&objects, ar.vertex_base + v, p.nv, p.min, p.max) {
                self.rt_pending.insert(p.tile, entry);
            }
        }
        if let Some(cells) = p.drawn.take() {
            self.drawn_pending.insert(p.tile, cells);
        }
        // (`--city-clusters`) the street part is the pack's first object and index range.
        if let Some(range) = p.city.take() {
            let placed = crate::city_clusters::Placed { object: ar.object_base + o, first_index: ar.index_base + i, range, step: 2 };
            self.city_pending.insert(p.tile, placed);
        }
        let mut idx = std::mem::take(&mut p.tex);
        idx.extend_from_slice(&p.plain);
        idx.extend_from_slice(&p.ground);
        let vs = std::mem::size_of::<Vertex>() as u64;
        let os = std::mem::size_of::<GpuObject>() as u64;
        let mut bulk = vec![
            Write { target: Target::Vertex, offset: (ar.vertex_base + v) as u64 * vs, data: Data::Bytes(std::mem::take(&mut p.vbytes)) },
            Write { target: Target::Index, offset: (ar.index_base + i) as u64 * 4, data: Data::Words(idx) },
        ];
        let ss = std::mem::size_of::<StreetVertexSemantics>() as u64;
        if let Some(sem_bytes) = p.sem_bytes.take() {
            self.sem_ever_written = true;
            bulk.push(Write { target: Target::StreetSemantics, offset: (1 + v as u64) * ss, data: Data::Bytes(sem_bytes) });
        } else if self.sem_ever_written && street_semantics_active() && p.nv > 0 {
            bulk.push(Write {
                target: Target::StreetSemantics,
                offset: (1 + v as u64) * ss,
                data: Data::Bytes(vec![0u8; p.nv as usize * ss as usize]),
            });
        }
        let mut finish = vec![Write { target: Target::Object, offset: (ar.object_base + o) as u64 * os, data: Data::Objects(objects) }];
        // the decal records and cells with the pack, the slot header last (nothing reads a half-written slot).
        if let Some(d) = p.decals.take() {
            let key = self.set.tiles[p.tile as usize].key;
            let slot = crate::cc0::slot_of(key) as usize;
            match self.decal_slot[slot] {
                Some(t) if t != p.tile => self.stats.decal_slot_busy += 1,
                _ => {
                    self.decal_slot[slot] = Some(p.tile);
                    self.stats.decals_written += d.count as u64;
                    self.stats.decals_dropped += d.dropped as u64;
                    let s = slot as u32;
                    bulk.push(Write { target: Target::Cc0Decals, offset: crate::cc0::decals_offset(s), data: Data::Bytes(bytemuck::cast_slice(&d.records).to_vec()) });
                    bulk.push(Write { target: Target::Cc0Grid, offset: crate::cc0::cells_offset(s), data: Data::Bytes(bytemuck::cast_slice(&d.cells).to_vec()) });
                    if crate::cc0::LIFE_CELLS.load(Ordering::Relaxed) {
                        // street life (`--street-life`): its own cells (empty ones over a tile without it)
                        let life = if d.life_cells.is_empty() { vec![[0xffff_ffffu32; 4]; crate::cc0_decals::CELLS * crate::cc0_decals::CELLS] } else { d.life_cells.clone() };
                        bulk.push(Write { target: Target::Cc0Grid, offset: crate::cc0::life_cells_offset(s), data: Data::Bytes(bytemuck::cast_slice(&life).to_vec()) });
                    }
                    finish.push(Write { target: Target::Cc0Grid, offset: crate::cc0::header_offset(s), data: Data::Words(crate::cc0::header(key, d.count as u32).to_vec()) });
                }
            }
        }
        let job = Job::new(tag_of(p.tile), bulk, finish);
        Some((job, a))
    }

    /// free a tile's decal-grid slot (its header emptied) if it holds one.
    fn release_decals(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, tile: u32) {
        let key = self.set.tiles[tile as usize].key;
        let slot = crate::cc0::slot_of(key) as usize;
        if self.decal_slot[slot] == Some(tile) {
            self.decal_slot[slot] = None;
            renderer.write(queue, Target::Cc0Grid, crate::cc0::header_offset(slot as u32), bytemuck::cast_slice(&crate::cc0::empty_header()));
            self.last_group_bytes += 16;
        }
    }

    fn write_group(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, tile: u32, ready: bool) {
        // `ready` is the fifth word of the 32-byte group.
        let at = (self.set.group_base as u64 + tile as u64) * std::mem::size_of::<GpuLodGroup>() as u64 + 16;
        renderer.write(queue, Target::Group, at, bytemuck::bytes_of(&(ready as u32)));
        self.last_group_bytes += 4;
        self.stats.group_bytes_written += 4;
    }

    fn evict(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, tile: u32, a: Alloc) {
        crate::hitch::count(crate::hitch::Event::Eviction, 1); // hitch
        // (`--rt-near-streets`) out of the traced set this frame, before its ranges are reused
        renderer.rt_remove(crate::rt_scene::RtKey::Street(self.set.group_base + tile));
        self.rt_pending.remove(&tile);
        if let Some(c) = renderer.city_clusters() {
            c.release(queue, self.arena.object_base + a.object, a.objects);
        }
        self.write_group(renderer, queue, tile, false);
        let zero = vec![GpuObject::zeroed_street(); a.objects as usize];
        renderer.write(queue, Target::Object, (self.arena.object_base + a.object) as u64 * std::mem::size_of::<GpuObject>() as u64, bytemuck::cast_slice(&zero));
        self.last_group_bytes += (zero.len() * std::mem::size_of::<GpuObject>()) as u64;
        self.account(a, false);
        self.free(a);
    }

    fn account(&mut self, a: Alloc, add: bool) {
        let tris = a.indices as u64 / 3;
        let vb = a.vertices as u64 * std::mem::size_of::<Vertex>() as u64;
        let ib = a.indices as u64 * 4;
        if add {
            self.stats.resident += 1;
            self.stats.resident_triangles += tris;
            self.stats.resident_walk_triangles += a.walk as u64;
            self.stats.resident_brick_triangles += a.brick as u64;
            self.stats.resident_vertex_bytes += vb;
            self.stats.resident_index_bytes += ib;
        } else {
            self.stats.resident -= 1;
            self.stats.resident_triangles -= tris;
            self.stats.resident_walk_triangles -= a.walk as u64;
            self.stats.resident_brick_triangles -= a.brick as u64;
            self.stats.resident_vertex_bytes -= vb;
            self.stats.resident_index_bytes -= ib;
        }
    }

    pub fn after_pump(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, done: &[u64]) {
        for &tag in done {
            if tag & TAG_STREET == 0 || tag & crate::kit::TAG_KIT != 0 {
                continue;
            }
            let tile = (tag & 0xffff_ffff) as u32;
            let Some(Slot::Uploading(a)) = self.slots.remove(&tile) else { continue };
            self.slots.insert(tile, Slot::Resident(a));
            if let Some(c) = renderer.city_clusters() {
                let placed = self.city_pending.remove(&tile);
                let material = self.set.palette.map(|q| q.base).unwrap_or(MATERIAL_VERTEX_COLOUR);
                c.set(queue, self.arena.object_base + a.object, a.objects, material, placed.as_slice());
            }
            crate::hitch::mark(crate::hitch::Mark::StreetTileResident, 1);
            // (`--drawn-ground-plane`) as the tile is shown
            if let Some(cells) = self.drawn_pending.remove(&tile) {
                renderer.ambient.drawn_ground(self.set.tiles[tile as usize].key, cells);
            }
            if let Some((g, mn, mx)) = self.rt_pending.remove(&tile) {
                // (`--rt-near-streets`) traced from the next encode, in place of the tile's far strips
                renderer.rt_add(crate::rt_scene::RtKey::Street(self.set.group_base + tile), g, mn, mx);
            }
            self.write_group(renderer, queue, tile, true);
            self.account(a, true);
            self.stats.packs_uploaded += 1;
        }
    }

    /// Packs that could not get arena space at capture time.
    pub fn deferred_count(&self) -> usize {
        self.slots.values().filter(|slot| matches!(slot, Slot::Deferred)).count()
    }

    pub fn settled(&self) -> bool {
        self.updates > 0
            && self.arrivals.ready.is_empty()
            && !self.overlay.as_ref().is_some_and(|w| w.busy)
            && self.outbox.is_empty() // hitch
            && self.pending.lock().unwrap().is_empty()
            && self.in_flight.load(Ordering::SeqCst) == 0
            && self.slots.values().all(|s| matches!(s, Slot::Resident(_) | Slot::Deferred)) // + deferred
    }

    pub fn arena_use(&self) -> (u32, u32, u32, u32, u32, u32) {
        (self.vtx.used, self.vtx.peak, self.idx.used, self.idx.peak, self.obj.used, self.obj.peak)
    }

    /// Resident tiles, object counts and actual decal slot ownership.
    pub fn capture_packs(&self) -> Vec<(u32, u32, bool)> {
        let mut keys: Vec<_> = self.resident().into_iter().map(|(tile, (_, count))| {
            let slot = crate::cc0::slot_of(self.set.tiles[tile as usize].key) as usize;
            (tile, count, self.decal_slot.get(slot) == Some(&Some(tile)))
        }).collect();
        keys.sort_unstable();
        keys
    }

    /// Resident tiles, for tests: tile -> object range.
    pub fn resident(&self) -> Vec<(u32, (u32, u32))> {
        self.slots
            .iter()
            .filter_map(|(k, s)| if let Slot::Resident(a) = s { Some((*k, (self.arena.object_base + a.object, a.objects))) } else { None })
            .collect()
    }
}

impl Drop for StreetRuntime {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.arrivals.disconnect();
        drop(self.overlay.take());
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

impl GpuObject {
    /// An empty street-arena slot (never drawn).
    pub fn zeroed_street() -> Self {
        let mut o = GpuObject::new(ObjectKind::Street, [0.0; 3], [0.0; 3], 0, 0, 0);
        o.lod_role = LOD_STREET_NEAR;
        o.lod_group = 0;
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cooked_tile(tile: u32) -> StreetPack {
        StreetPack {
            drawn: None,
            tile, vbytes: vec![], tex: vec![], plain: vec![], ground: vec![], steps: vec![], nv: 0,
            min: [0.; 3], max: [0.; 3], ms: 1., triangles: 0, walk_triangles: 0,
            brick_triangles: 0, decals: None, sem_bytes: None, city: None,
        }
    }

    #[test]
    fn street_overlay_worker_preserves_the_tile_and_finishes_before_shutdown() {
        use crate::lawn_blades::{LawnBladesData, LawnRaster, LbVert};
        let map = || LawnRaster::new(LawnBladesData {
            origin_x: 0., origin_z: 0., chunk_m: 64., step_m: 2., grid_w: 1, grid_h: 1,
            grid: vec![0], verts: vec![LbVert { y: 20., packed: 0 }; 33 * 33],
            mask_side: 256, mask: vec![0; 256 * 256 / 32], wall_mask: vec![],
            ov_slots: vec![], ov_data: vec![], trees: vec![], chunk_count: 1,
        });
        let raster = Arc::new(map());
        let mut pack = cooked_tile(73);
        pack.min = [0., 20., 0.];
        pack.max = [32., 21., 32.];
        pack.tex = vec![0, 1, 2];
        let v = [[0., 20., 0.], [32., 20., 0.], [0., 20., 32.]].map(|pos| Vertex { pos, normal: 0, color: 0 });
        pack.vbytes = bytemuck::cast_slice(&v).to_vec();
        let allocation = pack.vbytes.as_ptr();
        assert!(raster.overlaps(pack.min, pack.max));
        assert!(!raster.overlaps([99.; 3], [103.; 3]));
        let reference = map();
        let first = reference.prepare(pack.min, pack.max, &v, pack.lawn_paving());
        let repeat = reference.prepare(pack.min, pack.max, &v, pack.lawn_paving());
        assert_ne!(first, repeat, "the first tile must actually mask a lawn");
        let mut threads = Vec::new();
        let mut worker = OverlayWorker::start(&mut threads);
        assert!(worker.take_ready().is_none());
        worker.submit(pack, raster.clone());
        assert!(worker.busy);
        drop(worker.tx);
        for handle in threads { handle.join().unwrap(); }
        let (pack, dirty, _) = worker.rx.try_recv().unwrap();
        assert_eq!(pack.tile, 73);
        assert_eq!(pack.vbytes.as_ptr(), allocation, "move the mesh without copying it");
        assert_eq!(dirty, first);
        assert_eq!(raster.prepare(pack.min, pack.max, &v, pack.lawn_paving()), repeat);
    }

    #[test]
    fn street_arrivals_follow_the_current_view_and_cancel_stale_work() {
        let (mut arrivals, tx) = Arrivals::new(2);
        let mut stats = StreetStats::default();
        let mut slots: HashMap<_, _> = (1..=3).map(|t| (t, Slot::Requested)).collect();
        for tile in [1, 2, 2, 3] {
            tx.send(cooked_tile(tile)).unwrap();
        }
        arrivals.stage(&mut slots, &mut stats);
        assert_eq!(stats.ready_peak, 3);
        assert_eq!(stats.packs_dropped_unneeded, 1);
        assert_eq!(arrivals.next(|t| -(t as f32)).unwrap().tile, 3);
        slots.remove(&1);
        tx.send(cooked_tile(1)).unwrap();
        arrivals.stage(&mut slots, &mut stats);
        assert_eq!(arrivals.next(|t| t as f32).unwrap().tile, 2);
        assert!(arrivals.ready.is_empty());
        assert_eq!(stats.packs_dropped_unneeded, 3);
        assert_eq!(stats.packs_cooked, 5);
    }

    #[test]
    fn street_arrivals_carry_over_at_either_budget_and_follow_the_new_camera() {
        let (mut arrivals, _) = Arrivals::new(2);
        arrivals.ready.extend([cooked_tile(1), cooked_tile(2), cooked_tile(3)]);
        let zero = std::time::Duration::ZERO;
        assert_eq!(arrivals.next(|t| t as f32).unwrap().tile, 1);
        assert!(!arrivals.should_yield(zero, 99, 100));
        assert!(arrivals.should_yield(zero, 100, 100));
        assert!(arrivals.should_yield(STREET_INSTALL_SLICE, 0, 100));
        assert_eq!(arrivals.next(|t| -(t as f32)).unwrap().tile, 3);
        assert!(arrivals.should_yield(zero, 150, 100));
        assert_eq!(arrivals.next(|t| t as f32).unwrap().tile, 2);
        assert!(!arrivals.should_yield(STREET_INSTALL_SLICE, 150, 100));
    }

    #[test]
    fn street_arrivals_bound_backlog_and_release_a_blocked_sender_on_shutdown() {
        let (mut arrivals, tx) = Arrivals::new(1);
        let mut stats = StreetStats::default();
        let mut slots: HashMap<_, _> = (0..16).map(|t| (t, Slot::Requested)).collect();
        for tile in 0..arrivals.limit as u32 {
            tx.send(cooked_tile(tile)).unwrap();
        }
        arrivals.stage(&mut slots, &mut stats);
        for tile in 8..8 + arrivals.limit as u32 {
            tx.send(cooked_tile(tile)).unwrap();
        }
        arrivals.stage(&mut slots, &mut stats);
        assert_eq!(stats.packs_cooked, arrivals.limit);
        assert!(matches!(tx.try_send(cooked_tile(7)), Err(std::sync::mpsc::TrySendError::Full(_))));
        let worker = std::thread::spawn(move || tx.send(cooked_tile(7)).is_err());
        arrivals.disconnect();
        assert!(worker.join().unwrap());
    }

    /// (`--rt-near-streets`) A near pack's traced geometry: each drawn part's index range over
    /// the pack's vertex range, with its material and kind; an empty part is left out, and a
    /// pack with nothing drawn has nothing to trace.
    #[test]
    fn a_near_pack_traces_each_drawn_part() {
        let street = GpuObject::new(ObjectKind::Street, [0.0; 3], [1.0; 3], 120, 9, 500);
        let mut paint = GpuObject::new(ObjectKind::StreetPaint, [0.0; 3], [1.0; 3], 129, 7, 500);
        paint.material = 3;
        let empty = GpuObject::new(ObjectKind::Terrain, [0.0; 3], [1.0; 3], 136, 0, 500);
        let (g, mn, mx) = rt_geoms(&[street, paint, empty], 500, 40, [0.0, -1.0, 0.0], [128.0, 4.0, 128.0]).unwrap();
        assert_eq!(g.len(), 2);
        assert_eq!((g[0].base_vertex, g[0].vertex_count, g[0].first_index, g[0].index_count, g[0].kind), (500, 40, 120, 9, 6));
        assert_eq!((g[1].first_index, g[1].index_count, g[1].material, g[1].kind), (129, 6, 3, 7), "whole triangles only");
        assert_eq!((mn, mx), (Vec3::new(0.0, -1.0, 0.0), Vec3::new(128.0, 4.0, 128.0)));
        assert!(rt_geoms(&[empty], 500, 40, [0.0; 3], [1.0; 3]).is_none());
    }

    /// `--walk-chroma`'s count: kerb faces, kerb tops and ramps always; a walk only
    /// along a kerb line's run (all corners `kerb >= 0`); the carriageway, markings,
    /// verges, the ground and a plaza's pavers (a walk with no kerb line) never.
    #[test]
    fn the_walk_count_takes_the_walk_concrete_the_tint_reaches() {
        let mut m = TileMesh::default();
        let tris = [
            (Layer::Carriageway, [0.5, 0.5, 0.5]),
            (Layer::CurbFace, [-1.0, -1.0, -1.0]),
            (Layer::CurbTop, [-1.0, -1.0, -1.0]),
            (Layer::Ramp, [-1.0, 0.2, 0.4]),
            (Layer::Sidewalk, [0.0, 0.8, 1.6]),
            (Layer::Sidewalk, [-1.0, -1.0, -1.0]),
            (Layer::Sidewalk, [0.3, -1.0, 0.6]),
            (Layer::Marking, [0.1, 0.1, 0.1]),
            (Layer::Verge, [1.0, 1.0, 1.0]),
            (Layer::Ground, [1.0, 1.0, 1.0]),
        ];
        for (layer, kerb) in tris {
            let b = m.positions.len() as u32;
            for (k, d) in kerb.into_iter().enumerate() {
                m.positions.push([k as f32, 0.0, 0.0]);
                m.normals.push([0.0, 1.0, 0.0]);
                m.colors.push(0);
                m.kerb.push(d);
            }
            m.indices.extend([b, b + 1, b + 2]);
            m.layers.push(layer);
        }
        // the kerb face, the kerb top, the ramp and the one walk wholly on a kerb run
        assert_eq!(walk_concrete_triangles(&m), 4);
        assert_eq!(walk_concrete_triangles(&TileMesh::default()), 0);
    }

    /// Two carriageway quads meeting at a ridge (a camber's two strips) and a
    /// kerb face beside them: the shared corners take the averaged normal, each
    /// far corner its own quad's, and the kerb face keeps its flat one.
    #[test]
    fn the_carriageway_shades_smooth_and_the_kerb_keeps_its_edge() {
        let mut m = TileMesh::default();
        // strip A rises 2 % toward x = 1, strip B falls from it.
        let pa = [[0.0, 0.0, 0.0], [1.0, 0.02, 0.0], [1.0, 0.02, 1.0], [0.0, 0.0, 1.0]];
        let pb = [[1.0, 0.02, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 1.0], [1.0, 0.02, 1.0]];
        let na = [-0.02f32, 1.0, 0.0];
        let nb = [0.02f32, 1.0, 0.0];
        for (p, n, layer) in [(pa, na, Layer::Carriageway), (pb, nb, Layer::Carriageway), ([[0.0, 0.0, 0.0], [0.0, 0.15, 0.0], [0.0, 0.15, 1.0], [0.0, 0.0, 1.0]], [-1.0, 0.0, 0.0], Layer::CurbFace)] {
            let b = m.positions.len() as u32;
            for q in p {
                m.positions.push(q);
                m.normals.push(n);
                m.colors.push(0);
                m.kerb.push(-1.0);
            }
            m.indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
            m.layers.extend_from_slice(&[layer, layer]);
        }
        let s = smooth_carriageway(&m).expect("a carriageway");
        assert!(s[1][0].abs() < 1e-5 && (s[1][1] - 1.0).abs() < 1e-5, "the ridge's corner is level: {:?}", s[1]);
        assert!(s[0][0] < -0.015, "strip A's outer corner keeps its fall: {:?}", s[0]);
        assert_eq!(s[8], [-1.0, 0.0, 0.0], "the kerb face keeps its normal");
        SMOOTH_CARRIAGEWAY.store(false, Ordering::Relaxed);
        let (v_off, _, _, _) = to_gpu(&m, None);
        assert_eq!(v_off[1].normal & 0x00ff_ffff, eo_assets::glb::pack_normal(Vec3::from(na)) & 0x00ff_ffff, "off: each primitive's own normal, as before");
    }

    #[test]
    fn sf_profiles_route_survey_tags_to_resident_material_sets() {
        use eo_street::profiles::surface_mark;
        for (tag, asset) in [
            ("paving_stones", "patterned_concrete_pavers"), ("brick", "red_bricks_04"),
            ("brick:herringbone", "herringbone_pavement"), ("sett", "cobblestone_floor_08"),
            ("gravel", "gravel_floor_03"), ("dirt", "park_dirt"), ("sand", "coast_sand_04"),
            ("wood", "Planks010"),
        ] {
            let color = surface_mark(tag).unwrap() << 24;
            let (class, textured) = vertex_class(Layer::Carriageway, color);
            assert!(textured);
            assert_eq!(eo_assets::cc0::MATERIAL_SETS[(class - class::SURVEY_SCAN) as usize].id, asset);
            assert_eq!(vertex_class(Layer::Sidewalk, color), (class::FOOTWAY, true));
        }
        for tag in ["", "paved", "unpaved", "unknown", "concrete;asphalt"] {
            assert_eq!(surface_mark(tag), None);
        }
    }

    #[test]
    fn sf_profiles_concrete_keeps_the_gutter_and_pad_distinct() {
        let tag = eo_street::profiles::CONCRETE_ROAD_MARK << 24;
        for (color, class) in [
            (tag | 0x8a9192, class::CONCRETE_DECK),
            (0xff8a9192, class::ASPHALT),
            (tag | eo_street::mesh::gutter_rgb(), class::GUTTER),
            (tag | eo_street::mesh::pad_rgb(), class::PAD),
        ] {
            assert_eq!(vertex_class(Layer::Carriageway, color), (class, true));
        }
    }

    #[test]
    fn street_vertex_semantics_keep_cast_iron_off_the_paint_path() {
        let rail = StreetVertexSemantics {
            surface_kind: sem_kind::HANDRAIL,
            material_id: sem_kind::HANDRAIL,
            uv: [1.5, -7.25],
            wheel_path_coord: -2.0,
            stop_line_dist_m: -1.0,
            gutter_dist_m: 0.5,
            wear_seed: 123,
            ..Default::default()
        };
        let iron = StreetVertexSemantics { surface_kind: sem_kind::MARKING, ..rail };
        let paint = StreetVertexSemantics { material_id: sem_kind::MARKING, ..iron };
        let paving = StreetVertexSemantics { material_id: 0x80 | sem_kind::HANDRAIL, ..iron };
        let mut m = TileMesh::default();
        for p in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]] {
            m.positions.push(p);
            m.normals.push([0.0, 1.0, 0.0]);
            m.colors.push(0);
            m.kerb.push(0.5);
        }
        m.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
        m.layers.extend_from_slice(&[Layer::Marking, Layer::Marking]);
        let (_, _, _, _, packed) = to_gpu_with_semantics(&m, Some(&[iron, rail, paint, paving]), None);
        let expected = [rail, rail, paint, paving].map(|s| StreetVertexSemantics {
            flags: s.flags | sem_flags::VALID,
            ..s
        });
        assert_eq!(bytemuck::cast_slice::<_, u8>(&packed.unwrap()), bytemuck::bytes_of(&expected));
    }

    #[test]
    fn street_vertex_semantics_layout_and_fallback() {
        assert_eq!(std::mem::size_of::<StreetVertexSemantics>(), 32);
        assert_eq!(std::mem::align_of::<StreetVertexSemantics>(), 4);
        let sem = StreetVertexSemantics {
            surface_kind: sem_kind::ASPHALT,
            material_id: 3,
            lane_id: 42,
            uv: [12.5, -1.2],
            wheel_path_coord: 0.52,
            stop_line_dist_m: 4.5,
            gutter_dist_m: 1.8,
            wear_seed: 0x1234_5678,
            flags: sem_flags::BUS_STOP | sem_flags::LOW_SPOT,
        };
        let words: &[u32] = bytemuck::cast_slice(bytemuck::bytes_of(&sem));
        assert_eq!(words[0] & 0xff, sem_kind::ASPHALT as u32);
        assert_eq!((words[0] >> 8) & 0xff, 3);
        assert_eq!(words[0] >> 16, 42);
        assert_eq!(words[6], 0x1234_5678);
        assert_eq!(words[7], sem_flags::BUS_STOP | sem_flags::LOW_SPOT);

        let wgsl = crate::wgsl!("street_pbr.wgsl");
        for (name, val) in [
            ("SSL_KIND_CARRIAGEWAY", sem_kind::ASPHALT),
            ("SSL_KIND_GUTTER", sem_kind::GUTTER),
            ("SSL_KIND_JUNCTION", sem_kind::JUNCTION_PAD),
            ("SSL_KIND_KERB_FACE", sem_kind::CURB_FACE),
            ("SSL_KIND_KERB_TOP", sem_kind::CURB_TOP),
            ("SSL_KIND_SIDEWALK", sem_kind::SIDEWALK),
            ("SSL_KIND_CURB_RAMP", sem_kind::CURB_RAMP),
            ("SSL_KIND_DRIVEWAY", sem_kind::DRIVEWAY_APRON),
            ("SSL_KIND_PARKING_LOT", sem_kind::PARKING_LOT),
            ("SSL_KIND_RETAINING_WALL", sem_kind::RETAINING_WALL),
            ("SSL_KIND_PLAZA", sem_kind::PLAZA),
            ("SSL_KIND_BIKE_LANE", sem_kind::BIKE_LANE),
            ("SSL_KIND_MEDIAN", sem_kind::MEDIAN),
            ("SSL_KIND_HANDRAIL", sem_kind::HANDRAIL),
        ] {
            assert!(wgsl.contains(&format!("const {name}: u32 = {val}u;")), "missing {name} = {val}");
        }

        let mut m = TileMesh::default();
        for p in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]] {
            m.positions.push(p);
            m.normals.push([0.0, 1.0, 0.0]);
            m.colors.push(0);
            m.kerb.push(1.2);
        }
        m.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
        m.layers.extend_from_slice(&[Layer::Carriageway, Layer::Carriageway]);
        let (verts_fb, _, _, _, sem_fb) = to_gpu_with_semantics(&m, None, None);
        assert_eq!(verts_fb.len(), 4);
        assert!(sem_fb.is_none(), "None input returns None semantics");

        let custom = vec![sem; 4];
        let (verts_ex, _, _, _, sem_ex) = to_gpu_with_semantics(&m, Some(&custom), None);
        let sem_ex = sem_ex.expect("explicit semantics preserved");
        assert_eq!(verts_ex.len(), sem_ex.len());
        let expected = StreetVertexSemantics { flags: sem.flags | sem_flags::VALID, ..sem };
        assert!(sem_ex.iter().all(|s| *s == expected));
        // Zeroed arena slots have VALID clear and all words zero (legacy fallback).
        let zeroed = StreetVertexSemantics::default();
        assert_eq!(zeroed.flags & sem_flags::VALID, 0);
        assert!(bytemuck::bytes_of(&zeroed).iter().all(|&b| b == 0));

        // Mismatched semantics slice length falls back safely to None without panicking.
        let (_, _, _, _, sem_bad) = to_gpu_with_semantics(&m, Some(&custom[..2]), None);
        assert!(sem_bad.is_none());
    }

    #[test]
    fn super_tile_cull_shaders_validate_and_alias_slices() {
        // Validate every cull shader that reads LOD_STREET_SUPER_* / GROUP_KIND_STREET_SUPER.
        let validate = |label: &str, src: &str| {
            let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        };
        validate("probe_cull", crate::wgsl!("probe_cull.wgsl"));
        validate("look_shadow_cull", crate::wgsl!("look_shadow_cull.wgsl"));

        // Verify super-tile sphere containment invariant and zero-copy index aliasing on real SF streets.
        let Ok(paths) = eo_data::DataPaths::discover() else {
            return;
        };
        let Ok(o) = eo_street::StreetOptions::load() else {
            return;
        };
        let Ok(sc) = eo_street::StreetCity::load() else {
            return;
        };
        let Ok(elev) = eo_data::ElevationGrid::load(&paths) else {
            return;
        };
        let plan = eo_street::plan::build_plan(&sc, &o);
        let lift = o.open_ground_lift;
        let sw = Arc::new(eo_street::StreetWorld::from_plan(
            o,
            sc,
            plan,
            eo_street::Terrain { grid: Arc::new(elev), carpet_lift: lift },
            eo_street::BuildingIndex::new(vec![]),
        ));
        let group_base = 100u32;
        let (set, st) = StreetSet::prepare(sw, group_base, None, 4);
        assert!(set.groups.len() > set.tiles.len(), "super-tile groups appended after child groups");
        let n = set.tiles.len();
        for g in &set.groups[..n] {
            assert_eq!(g.kind, GROUP_KIND_STREET);
        }
        for g in &set.groups[n..] {
            assert_eq!(g.kind, GROUP_KIND_STREET_SUPER);
        }
        // Every child far/coarse object must reference a valid super-group whose sphere encloses its child sphere.
        let mut child_far_tris = 0u64;
        let mut super_far_tris = 0u64;
        let mut child_coarse_tris = 0u64;
        let mut super_coarse_tris = 0u64;
        let mut super_count = 0usize;
        for o in &st.objects {
            match o.lod_role {
                LOD_STREET_FAR | LOD_STREET_COARSE => {
                    assert_ne!(o.far_first_index, 0, "child street object links to super-group");
                    let sg_idx = (o.far_first_index - 1 - group_base) as usize;
                    let cg_idx = (o.lod_group - group_base) as usize;
                    assert!(sg_idx >= n && sg_idx < set.groups.len());
                    let cg = set.groups[cg_idx];
                    let sg = set.groups[sg_idx];
                    let dist = (Vec3::from_array(cg.center) - Vec3::from_array(sg.center)).length() + cg.radius;
                    assert!(dist <= sg.radius + 1e-3, "super sphere must enclose child sphere: {dist} > {}", sg.radius);
                    if o.lod_role == LOD_STREET_FAR {
                        child_far_tris += o.index_count as u64 / 3;
                    } else {
                        child_coarse_tris += o.index_count as u64 / 3;
                    }
                }
                LOD_STREET_SUPER_FAR | LOD_STREET_SUPER_COARSE => {
                    super_count += 1;
                    let sg_idx = (o.lod_group - group_base) as usize;
                    assert!(sg_idx >= n && sg_idx < set.groups.len());
                    if o.lod_role == LOD_STREET_SUPER_FAR {
                        super_far_tris += o.index_count as u64 / 3;
                    } else {
                        super_coarse_tris += o.index_count as u64 / 3;
                    }
                }
                other => panic!("unexpected street static lod_role {other}"),
            }
        }
        assert_eq!(child_far_tris, super_far_tris, "super far triangles match child sum exactly");
        assert_eq!(child_coarse_tris, super_coarse_tris, "super coarse triangles match child sum exactly");
        assert_eq!(child_far_tris, st.far_triangles);
        assert_eq!(child_coarse_tris, st.coarse_triangles);
        assert!(super_count < st.objects.len() / 5, "4x4 super-tiles must substantially compact draw count (super={super_count}, total={})", st.objects.len());
    }

    #[test]
    fn streetscape_look_shaders_validate_on_and_off() {
        use wgpu::naga::{AddressSpace, ImageClass, ImageDimension, Module, ScalarKind, StorageAccess, TypeInner};
        // A binding number is local to its group. Glass uses the same number
        // as the optional street buffer, even on non-street city draws.
        fn check_inputs(label: &str, module: &Module, street_enabled: bool) {
            let (mut street, mut glass) = (0, 0);
            for (_, var) in module.global_variables.iter() {
                let Some(slot) = &var.binding else { continue };
                match (slot.group, slot.binding, var.name.as_deref()) {
                    (0, 32, Some("street_sem")) => {
                        assert_eq!(var.space, AddressSpace::Storage { access: StorageAccess::LOAD }, "{label}");
                        assert!(matches!(module.types[var.ty].inner, TypeInner::Array { .. }), "{label}");
                        street += 1;
                    }
                    (1, 32, Some("op_backdrop")) => {
                        assert_eq!(var.space, AddressSpace::Handle, "{label}");
                        assert!(matches!(module.types[var.ty].inner, TypeInner::Image {
                            dim: ImageDimension::D2, arrayed: false,
                            class: ImageClass::Sampled { kind: ScalarKind::Float, multi: false },
                        }), "{label}");
                        glass += 1;
                    }
                    (_, 32, _) | (_, _, Some("street_sem" | "op_backdrop")) => {
                        panic!("{label}: wrong shader input {:?} at {slot:?}", var.name);
                    }
                    _ => {}
                }
            }
            assert_eq!(street, usize::from(street_enabled), "{label}: street data");
            assert_eq!(glass, 1, "{label}: glass backdrop");
        }

        use crate::look::{
            AGED_AGGREGATE, CITY_GENERAL, CITY_LANDMARK, CITY_SPECIAL, CITY_STREET, MATTE_WHEEL_PATHS,
            PAVEMENT_AGE, PLAZA_SETTS, REAL_PAVING, ROAD_WEAR, STREETSCAPE_LOOK, STREET_AGGREGATE,
            STREET_GLARE, STREET_WEAR, WALK_RELIEF, ShaderFeatures, city_shader_source_class,
            with_shader_features,
        };
        let validate = |label: &str, src: &str, check_msl: bool| {
            let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            let info = wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            // wgpu builds naga's Metal writer on Apple targets only: elsewhere the WGSL is checked alone
            #[cfg(target_os = "macos")]
            {
                if check_msl {
                    let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                    wgpu::naga::back::msl::write_string(&module, &info, &opts, &wgpu::naga::back::msl::PipelineOptions::default())
                        .unwrap_or_else(|e| panic!("{label} (msl): {e:?}"));
                }
            }
            #[cfg(not(target_os = "macos"))]
            let _ = (info, check_msl);
            module
        };
        let sky_lights_src = || {
            format!(
                "{}\n{}\nconst LT_TILE_M: f32 = {:.1};\n{}{}{}",
                crate::wgsl!("sky_common.wgsl"),
                crate::sky::sea_wgsl(),
                eo_street::STREET_TILE_M,
                crate::shop_lights::wgsl(),
                crate::sky::cine_lamps_wgsl(false)
                    + &crate::sky::night_photometry_wgsl()
                    + &crate::sky::lamp_bounce_wgsl()
                    + &crate::sky::lamp_units_wgsl(),
                crate::look::sf_select(crate::wgsl!("sky_lights.wgsl"))
            )
        };
        let wire_draw_src = || {
            let wsrc = crate::look::sf_select(crate::wgsl!("props_wires.wgsl"));
            let head = wsrc.split("#ifdef_cull").next().unwrap_or("");
            let a = wsrc.find("#ifdef_draw").map(|i| i + "#ifdef_draw".len()).unwrap_or(0);
            let b = wsrc.find("#endif_draw").unwrap_or(wsrc.len());
            format!("{}\n{}\n{head}\n{}\n{}", crate::look::look_common_source(), crate::props::pr_types_src(), &wsrc[a..b], crate::look::LOOK_EXT_WGSL)
        };
        // The backdrop texture also uses binding 32, in group 1. The
        // per-vertex street table belongs exclusively to group 0.
        let street_binding = |source: &str| {
            let declared = source.lines().any(|line| line.contains("@group(0)") && line.contains("@binding(32)"));
            assert_eq!(declared, source.contains("var<storage, read> street_sem:"));
            declared
        };
        // Off (default medium): no streetscape functions, table, streaks or wire light.
        with_shader_features(ShaderFeatures::NONE, || {
            let s = city_shader_source_class(CITY_STREET);
            assert!(s.contains("const SF_STREETSCAPE_LOOK: bool = false;"));
            assert!(s.contains("const SF_REAL_PAVING: bool = false;"));
            assert!(s.contains("const SF_LAMP_STREAKS: bool = false;"));
            assert!(!s.contains("fn ssl_street"), "ssl_street compiled out when off");
            assert!(!street_binding(&s), "group 0 binding 32 compiled out when off");
            check_inputs("street-off", &validate("street-off", &s, true), false);
            for (label, class) in [
                ("general-off", CITY_GENERAL), ("landmark-off", CITY_LANDMARK), ("special-off", CITY_SPECIAL),
            ] {
                let src = city_shader_source_class(class);
                assert!(src.contains("const SF_STREETSCAPE_LOOK: bool = false;"), "{label}");
                check_inputs(label, &validate(label, &src, true), false);
            }
            let sl = sky_lights_src();
            assert!(!sl.contains("fn lights_streaks("), "lights_streaks omitted when off");
            assert!(!sl.contains("fn lights_lamp_streaks("), "lights_lamp_streaks omitted when off");
            validate("sky-lights-off", &sl, true);
            let wd = wire_draw_src();
            assert!(wd.contains("const SF_WIRE_LIGHT: bool = false;"));
            validate("wires-off", &wd, true);
        });
        // Standalone, mid-stack, and the full auto-enabled `--streetscape` AAA street PBR stack
        // (including real paving, walk relief, wire lighting, and wet rear-lamp streaks without cinematic).
        let full_streetscape = ShaderFeatures {
            street_pbr: true,
            grime: true,
            wire_light: true,
            lamp_streaks: true,
            street: STREETSCAPE_LOOK
                | REAL_PAVING
                | STREET_WEAR
                | STREET_GLARE
                | STREET_AGGREGATE
                | PLAZA_SETTS
                | WALK_RELIEF
                | MATTE_WHEEL_PATHS
                | AGED_AGGREGATE
                | ROAD_WEAR
                | PAVEMENT_AGE,
            ..ShaderFeatures::NONE
        };
        for (tag, f, expect_streaks, expect_wires) in [
            ("standalone", ShaderFeatures { street: STREETSCAPE_LOOK, ..ShaderFeatures::NONE }, false, false),
            ("stacked", ShaderFeatures { street_pbr: true, grime: true, street: STREETSCAPE_LOOK | ROAD_WEAR | PAVEMENT_AGE, ..ShaderFeatures::NONE }, false, false),
            ("full-auto", full_streetscape, true, true),
        ] {
            with_shader_features(f, || {
                for (name, class) in [
                    ("street", CITY_STREET),
                    ("general", CITY_GENERAL),
                    ("landmark", CITY_LANDMARK),
                    ("special", CITY_SPECIAL),
                ] {
                    let s = city_shader_source_class(class);
                    let label = format!("streetscape-{tag}-{name}");
                    check_inputs(&label, &validate(&label, &s, true), class == CITY_STREET);
                    if class == CITY_STREET {
                        assert!(s.contains("const SF_STREETSCAPE_LOOK: bool = true;"), "{tag}-{name}");
                        assert!(s.contains("fn ssl_street"), "{tag}-{name}");
                        assert!(street_binding(&s), "{tag}-{name}");
                    } else {
                        assert!(s.contains("const SF_STREETSCAPE_LOOK: bool = false;"), "{tag}-{name} folded false");
                        assert!(!street_binding(&s), "{tag}-{name} omits streetscape varyings");
                    }
                }
                let sl = sky_lights_src();
                assert_eq!(sl.contains("fn lights_streaks("), expect_streaks, "{tag} lights_streaks");
                assert_eq!(sl.contains("fn lights_lamp_streaks("), expect_streaks, "{tag} lights_lamp_streaks");
                validate(&format!("sky-lights-{tag}"), &sl, true);
                let wd = wire_draw_src();
                assert!(wd.contains(&format!("const SF_WIRE_LIGHT: bool = {expect_wires};")), "{tag} wire_light");
                validate(&format!("wires-{tag}"), &wd, true);
            });
        }
    }

    #[test]
    fn plaza_ground_mark_routes_urban_ground_to_footway_and_keeps_parks_as_terrain() {
        let pack_rgb = |r: u8, g: u8, b: u8| -> u32 {
            (r as u32) | ((g as u32) << 8) | ((b as u32) << 16) | (255u32 << 24)
        };
        let urban_ok = |rgb: [u8; 3], nw: i8| -> bool {
            is_urban_plaza_ground_sample(pack_rgb(rgb[0], rgb[1], rgb[2]), nw)
        };
        // WorldCover 50 built-up & ground2 concrete/asphalt classify as urban plaza ground.
        assert!(urban_ok([150, 146, 136], 0));
        assert!(urban_ok([122, 122, 117], 0));
        assert!(urban_ok([90, 90, 87], 0));
        // Park grass, yard lawn, canopy, dry hillside grass, bare earth, and grass-flagged cells stay natural ground.
        assert!(!urban_ok([120, 140, 82], 0));
        assert!(!urban_ok([74, 92, 56], 0));
        assert!(!urban_ok([46, 60, 38], 0));
        assert!(!urban_ok([160, 154, 120], 0));
        assert!(!urban_ok([150, 132, 104], 0));
        assert!(!urban_ok([122, 122, 117], 40));

        // Marked `PLAZA_GROUND_MARK` triangles route to `tex` (`class::FOOTWAY`, `kerb = -1.0`) when textured
        // over built-up default ground (`ground_colour` fallback is WorldCover 50 built-up grey).
        let walk_rgb = 0x00c0_bcb4u32;
        let plaza_c = walk_rgb | (eo_street::ground::PLAZA_GROUND_MARK << 24);
        let mut m = eo_street::TileMesh::default();
        m.positions = vec![[0.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 1.0, 2.0]];
        m.normals = vec![[0.0, 1.0, 0.0]; 3];
        m.colors = vec![plaza_c; 3];
        m.indices = vec![0, 1, 2];
        m.layers = vec![eo_street::Layer::Ground];
        m.kerb = vec![-1.0; 3];
        let pal = StreetPalette { base: 1 };
        let (verts, tex, plain, ground, _) = to_gpu_with_semantics(&m, None, Some(&pal));
        assert_eq!(tex.len(), 3, "urban PLAZA_GROUND_MARK triangle must route to textured footway");
        assert!(plain.is_empty() && ground.is_empty());
        assert_eq!((verts[0].color >> 24) as u8, class::FOOTWAY);
        assert_eq!((verts[0].normal >> 24) as u8 as i8, -127);

        // Unmarked `Layer::Ground` stays on terrain (`ground`), restoring exact legacy behavior.
        let mut m_plain = m;
        m_plain.colors = vec![0; 3];
        let (_, tex2, _, ground2, _) = to_gpu_with_semantics(&m_plain, None, Some(&pal));
        assert!(tex2.is_empty());
        assert_eq!(ground2.len(), 3);
    }

    #[test]
    fn terrace_ground_mark_routes_switchback_terraces_to_cc0_terrain() {
        let grass_rgb: u32 = 86u32 | (124u32 << 8) | (66u32 << 16);
        let marked = grass_rgb | (eo_street::streetscape_adapter::TERRACE_GROUND_MARK << 24);
        let mut m = eo_street::TileMesh::default();
        m.positions = vec![[0.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 1.0, 2.0]];
        m.normals = vec![[0.0, 1.0, 0.0]; 3];
        m.colors = vec![marked; 3];
        m.indices = vec![0, 1, 2];
        m.layers = vec![eo_street::Layer::Verge];
        m.kerb = vec![-1.0; 3];
        let pal = StreetPalette { base: 1 };
        let (verts, tex, plain, ground, _) = to_gpu_with_semantics(&m, None, Some(&pal));
        assert_eq!(ground.len(), 3, "TERRACE_GROUND_MARK verge must route to 4K CC0 PBR terrain");
        assert!(tex.is_empty() && plain.is_empty());
        assert_eq!(verts[0].color, grass_rgb | (255u32 << 24));
        assert_eq!(verts[0].normal >> 24, 0);

        // Unmarked `Layer::Verge` keeps legacy routing to `plain`.
        m.colors = vec![grass_rgb | (255u32 << 24); 3];
        let (_, tex2, plain2, ground2, _) = to_gpu_with_semantics(&m, None, Some(&pal));
        assert_eq!(plain2.len(), 3);
        assert!(tex2.is_empty() && ground2.is_empty());
    }
}
