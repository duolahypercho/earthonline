//! Stage 2 Tier A real instanced 3D interior rooms (`--hybrid-rooms`).
//!
//! Renders real 3D interiors behind ground-floor and lower-storey openings of
//! nearby kit buildings (`< 56 m`), synced with `kit.rs` 128 m `RUNG_NEAR` tiles:
//!
//! - **Part 1 — Parametric 3D Architectural Shell**: ~88-triangle inward-facing
//!   backface-culled box with fixed-meter baseboard, wainscot chair rail, crown
//!   molding, ceiling coffer beams, and practical ceiling luminaire canopy
//!   scaled to `(rw, rh, d_safe)` with zero texture stretching.
//! - **Part 2 — Unstretched Blender 3D Furniture Cluster GLBs**: 8 archetypes
//!   loaded and SHA-256 verified via `eo_assets::interiors::load_furniture_kits`,
//!   placed at uniform physical scale inside the safe room box (with hardware
//!   backface culling for both normal and `flip_x`-mirrored rooms).
//! - **GPU-driven culling**: single frustum + `< 56 m` distance + HZB occlusion
//!   compute pass (`hybrid_rooms_cull.wgsl`) inside `hzb+cull-late` (or plain
//!   pre-pass when occlusion is off), driving 17 fixed indirect draws (`1` shell
//!   + `8` CCW furniture + `8` CW flipped furniture) with zero per-instance CPU
//!   work.
//! - **Real engine lighting**: shaded in `hybrid_rooms_draw.wgsl` during
//!   `city-late` / `city-rest` (before sky and `blend_pipeline` glass) using
//!   `lk_shadow` (real sun shadows through 3D window mullions & frames),
//!   window-portal sky fill, sunlit floor bounce GI, `lk_ao`,
//!   `sky_local_lights_ao`, and 1 practical per-room interior lamp.

use crate::kit::RangeAlloc;
use bytemuck::{Pod, Zeroable};
use eo_kit::interiors::{ARCHETYPE_COUNT, PlannedRoom};
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use wgpu::util::DeviceExt;

/// Process-wide `--hybrid-rooms` toggle (off by default in every quality tier).
static HYBRID_ROOMS: AtomicBool = AtomicBool::new(false);

pub fn set_enabled(on: bool) {
    HYBRID_ROOMS.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = SCOPED.get() {
        return on;
    }
    HYBRID_ROOMS.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `f` with the rooms on or off on this thread only.
#[cfg(test)]
pub(crate) fn with<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let was = SCOPED.replace(Some(on));
    let out = f();
    SCOPED.set(was);
    out
}

/// `--window-glass` (`--no-window-glass`; on in the play look since the blind
/// review of 2026-12-05, off elsewhere and in every tier): the windows' glass, rooms and night light reworked together
/// (look.rs `ShaderFeatures::window_glass`, the `// sf:WINDOW_GLASS` blocks of
/// rooms.wgsl and rt_reflect.wgsl). Each pane sits within a fraction of a degree of
/// its neighbours, so a curtain wall reflects its street as one picture broken only
/// at the joints and along its roller waves; old glass is dirtier; an office
/// floor's blinds and depth run by tenant; night rooms spread over 2-3 stops and
/// 2700-4000 K with lamp hot spots and lit bands of office floors. Compiled in only
/// with the switch (no runtime gate): off, the shaders' text, the passes and the
/// frame are as before. Read once from the command line (the last of the two
/// wins), as `facade::window_depth_from_args` is, unless the play look set it
/// (`set_window_glass`).
pub fn window_glass_from_args() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match WINDOW_GLASS_SET.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => *ON.get_or_init(|| {
            let args: Vec<String> = std::env::args().collect();
            window_glass_in(&args)
        }),
    }
}

/// (`set_window_glass`) 0 while unset, 1 off, 2 on.
static WINDOW_GLASS_SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The play look's `--window-glass` (on unless `--no-window-glass` is last of
/// the two), set before the world loads; it wins over the command line's own
/// reading (eo-app `PlayGlobals::apply`).
pub fn set_window_glass(on: bool) {
    WINDOW_GLASS_SET.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `--window-glass` is the last of it and `--no-window-glass` in `args` (neither: off).
pub fn window_glass_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| *a == "--window-glass" || *a == "--no-window-glass").is_some_and(|a| a == "--window-glass")
}

/// Maximum resident Tier A room/furniture instance records across nearby 128 m tiles.
pub const MAX_INSTANCES: u32 = 16_384;
/// Maximum draw distance (metres): 56 m Tier A -> Tier B crossfade end + 2 m safety margin.
pub const DRAW_DIST_M: f32 = 58.0;
/// Maximum visible shells per frame in `hr_visible`.
pub const SHELL_BUCKET_CAP: u32 = 8_192;
/// Maximum visible furniture instances per archetype/winding bucket per frame.
pub const FURN_BUCKET_CAP: u32 = 2_048;
/// Indirect command count: 1 shell + 8 unflipped furniture + 8 flipped furniture.
pub const CMD_COUNT: u32 = 1 + (ARCHETYPE_COUNT as u32) * 2;
/// Standard resolution of the 8-layer furniture PBR texture arrays.
pub const KIT_TEX_RES: u32 = 512;

const HR_FLAG_SHELL: u32 = 1;
const HR_FLAG_FURN: u32 = 2;
const HR_FLAG_FLIP_X: u32 = 4;

const DRAW_ARGS_BYTES: u64 = 20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct HybridRoomVertex {
    /// Shell: normalized room anchor `(nx in [-0.5, 0.5], ny in [0, 1], nz in [-1, 0])`.
    /// Furniture: glTF local position in metres.
    pub pos: [f32; 3],
    /// Unit normal in room-local glTF space.
    pub normal: [f32; 3],
    /// Shell: fixed physical-metre `(offset_x, offset_y)`. Furniture: UV0.
    pub uv: [f32; 2],
    /// Shell: `(offset_z_m, part_id, ao_hint, 0.0)`. Furniture: `(0.0, 0.0, 1.0, 1.0)`.
    pub aux: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct HrCullParams {
    view_proj: [[f32; 4]; 4],
    planes: [[f32; 4]; 6],
    cam_pos: [f32; 4],
    counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct HrMesh {
    index_count: u32,
    first_index: u32,
    base_vertex: i32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct HrInstance {
    pub origin_rw: [f32; 4],
    pub right_rh: [f32; 4],
    pub into_dsafe: [f32; 4],
    pub wall_kelvin: [f32; 4],
    pub floor_scale: [f32; 4],
    pub furn_off_seed: [f32; 4],
    pub meta: [u32; 4],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HybridRoomsStats {
    pub resident_tiles: u32,
    pub resident_rooms: u32,
    pub resident_instances: u32,
    pub kits_loaded: u32,
    pub gpu_bytes: u64,
}

struct TileTable {
    alloc: RangeAlloc,
    tiles: HashMap<u32, (u32, u32, u32)>, // tile_id -> (slot_offset, instance_count, room_count)
    /// (window_identity.rs) the rooms' glass, in slots after the rooms' own: tile_id -> (offset, count)
    glass: RangeAlloc,
    glass_of: HashMap<u32, (u32, u32)>,
    resident_rooms: u32,
    active_hi: u32,
}

impl TileTable {
    fn new(glass: u32) -> Self {
        Self {
            alloc: RangeAlloc::new(MAX_INSTANCES),
            tiles: HashMap::new(),
            glass: RangeAlloc::new(glass),
            glass_of: HashMap::new(),
            resident_rooms: 0,
            active_hi: 0,
        }
    }

    fn recompute_hi(&mut self) {
        self.active_hi = self.tiles.values().map(|&(off, len, _)| off + len).max().unwrap_or(0);
    }
}

/// GPU runtime for Tier A instanced 3D interior rooms (`--hybrid-rooms`).
/// The rooms' pipelines (cull: clear, plain, occlusion, clamp; draw: shell, furniture both
/// windings), made from their WGSL at start and, in the resident lab, again.
pub(crate) struct HrPipes {
    clear_pipeline: wgpu::ComputePipeline,
    cull_plain_pipeline: wgpu::ComputePipeline,
    cull_hzb_pipeline: wgpu::ComputePipeline,
    clamp_pipeline: wgpu::ComputePipeline,
    shell_pipeline: wgpu::RenderPipeline,
    furn_pipeline: wgpu::RenderPipeline,
    furn_flip_pipeline: wgpu::RenderPipeline,
}

pub struct HybridRoomsGpu {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    _mesh_buf: wgpu::Buffer,
    cmds_buf: wgpu::Buffer,
    _visible_buf: wgpu::Buffer,
    _stats_buf: wgpu::Buffer,
    cull_params_buf: wgpu::Buffer,
    cull_bg: wgpu::BindGroup,
    /// The pipelines and, in the resident lab, their builder.
    pipes: HrPipes,
    lab_pipes: Option<Box<dyn Fn() -> HrPipes + Send + Sync>>,
    data_bg: wgpu::BindGroup,
    kit_bounds: [Option<([f32; 3], [f32; 3])>; ARCHETYPE_COUNT],
    kits_loaded: u32,
    table: Mutex<TileTable>,
    active_hi: AtomicU32,
    pub bytes: u64,
}

// ---------------------------------------------------------------------------
// Shader source builders
// ---------------------------------------------------------------------------

pub fn cull_source(hzb: bool) -> String {
    let base = crate::wgsl!("hybrid_rooms_cull.wgsl");
    if hzb {
        format!(
            "{}\n{}\n\
struct HrHzbInfo {{ screen: vec4<f32> }};\n\
@group(1) @binding(0) var hzb: texture_2d<f32>;\n\
@group(1) @binding(1) var<uniform> hr_hzb_info: HrHzbInfo;\n\
fn hr_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{\n\
    return hzb_occluded(mn, mx, hr_cull.view_proj, hr_hzb_info.screen.xy);\n\
}}\n",
            base,
            crate::occlusion::OCCLUSION_WGSL,
        )
    } else {
        format!(
            "{}\nfn hr_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n",
            base
        )
    }
}

pub fn draw_source() -> String {
    // (`--room-people`) the figures lie in the city's room atlas, whose bindings this pass has and leaves unread without it
    let people = crate::room_people::wgsl();
    let atlas = if people.is_empty() { "" } else { "// sf:HYBRID_ROOMS&ROOM_PEOPLE+\n@group(0) @binding(30) var rm_atlas: texture_2d_array<f32>;\n@group(0) @binding(37) var rm_atlas_nrd: texture_2d_array<f32>;\n// sf:end\n" };
    let habits = crate::window_habits::wgsl(); // (`--window-habits`)
    let base = crate::look::props_city_base_source();
    // the window seen through, for both
    let window = crate::window_identity::wgsl() + &crate::window_identity::near_wgsl(&base);
    let own = [atlas, crate::building_hours::wgsl(), &people, &habits, &window, crate::wgsl!("hybrid_rooms_draw.wgsl")].concat();
    format!("{}\n{}", base, crate::look::sf_select(&own))
}

// ---------------------------------------------------------------------------
// Part 1: Parametric 3D Architectural Shell (~90 inward-facing CCW triangles)
// ---------------------------------------------------------------------------

/// Build the normalized inward-facing architectural shell mesh:
/// 5 main room walls + fixed-meter baseboard, wainscot chair rail, crown molding,
/// transverse & side ceiling coffer beams, and central recessed luminaire canopy.
pub fn build_shell_mesh() -> (Vec<HybridRoomVertex>, Vec<u32>) {
    let mut verts: Vec<HybridRoomVertex> = Vec::with_capacity(200);
    let mut indices: Vec<u32> = Vec::with_capacity(300);

    // Emit one quad whose outward/inward facing matches `normal` (CCW verified via cross product
    // on a canonical 4m x 3m x 4m room so every triangle is guaranteed front-facing).
    let mut quad = |corners: [([f32; 3], [f32; 3]); 4], normal: [f32; 3], part_id: f32, ao: f32| {
        let eval = |(a, o): ([f32; 3], [f32; 3])| {
            Vec3::new(a[0] * 4.0 + o[0], a[1] * 3.0 + o[1], a[2] * 4.0 + o[2])
        };
        let p0 = eval(corners[0]);
        let p1 = eval(corners[1]);
        let p2 = eval(corners[2]);
        let n = Vec3::from(normal);
        let flip = (p1 - p0).cross(p2 - p0).dot(n) < 0.0;
        let base = verts.len() as u32;
        for (a, o) in corners {
            verts.push(HybridRoomVertex {
                pos: a,
                normal,
                uv: [o[0], o[1]],
                aux: [o[2], part_id, ao, 0.0],
            });
        }
        if flip {
            indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        } else {
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    };

    let z0 = [0.0f32; 3];
    // 1. Main 5-wall room shell (10 tris).
    // Floor (y = 0, normal +Y)
    quad(
        [
            ([-0.5, 0.0, 0.0], z0),
            ([0.5, 0.0, 0.0], z0),
            ([0.5, 0.0, -1.0], z0),
            ([-0.5, 0.0, -1.0], z0),
        ],
        [0.0, 1.0, 0.0],
        0.0,
        1.0,
    );
    // Back wall (z = -1, normal +Z toward window)
    quad(
        [
            ([-0.5, 0.0, -1.0], z0),
            ([0.5, 0.0, -1.0], z0),
            ([0.5, 1.0, -1.0], z0),
            ([-0.5, 1.0, -1.0], z0),
        ],
        [0.0, 0.0, 1.0],
        1.0,
        0.96,
    );
    // Left wall (x = -0.5, normal +X)
    quad(
        [
            ([-0.5, 0.0, 0.0], z0),
            ([-0.5, 0.0, -1.0], z0),
            ([-0.5, 1.0, -1.0], z0),
            ([-0.5, 1.0, 0.0], z0),
        ],
        [1.0, 0.0, 0.0],
        1.0,
        0.96,
    );
    // Right wall (x = +0.5, normal -X)
    quad(
        [
            ([0.5, 0.0, -1.0], z0),
            ([0.5, 0.0, 0.0], z0),
            ([0.5, 1.0, 0.0], z0),
            ([0.5, 1.0, -1.0], z0),
        ],
        [-1.0, 0.0, 0.0],
        1.0,
        0.96,
    );
    // Ceiling (y = 1, normal -Y)
    quad(
        [
            ([-0.5, 1.0, -1.0], z0),
            ([0.5, 1.0, -1.0], z0),
            ([0.5, 1.0, 0.0], z0),
            ([-0.5, 1.0, 0.0], z0),
        ],
        [0.0, -1.0, 0.0],
        3.0,
        0.95,
    );

    // Helper for horizontal 3-wall architectural trim strips (baseboard, chair rail, crown).
    let mut wall_strip = |ny: f32, y_lo: f32, y_hi: f32, proj: f32, top_cap: bool, bot_cap: bool, ao: f32| {
        // Back wall front face (+Z)
        quad(
            [
                ([-0.5, ny, -1.0], [proj, y_lo, proj]),
                ([0.5, ny, -1.0], [-proj, y_lo, proj]),
                ([0.5, ny, -1.0], [-proj, y_hi, proj]),
                ([-0.5, ny, -1.0], [proj, y_hi, proj]),
            ],
            [0.0, 0.0, 1.0],
            2.0,
            ao,
        );
        // Left wall front face (+X)
        quad(
            [
                ([-0.5, ny, 0.0], [proj, y_lo, 0.0]),
                ([-0.5, ny, -1.0], [proj, y_lo, proj]),
                ([-0.5, ny, -1.0], [proj, y_hi, proj]),
                ([-0.5, ny, 0.0], [proj, y_hi, 0.0]),
            ],
            [1.0, 0.0, 0.0],
            2.0,
            ao,
        );
        // Right wall front face (-X)
        quad(
            [
                ([0.5, ny, -1.0], [-proj, y_lo, proj]),
                ([0.5, ny, 0.0], [-proj, y_lo, 0.0]),
                ([0.5, ny, 0.0], [-proj, y_hi, 0.0]),
                ([0.5, ny, -1.0], [-proj, y_hi, proj]),
            ],
            [-1.0, 0.0, 0.0],
            2.0,
            ao,
        );
        if top_cap {
            // Back top cap (+Y)
            quad(
                [
                    ([-0.5, ny, -1.0], [proj, y_hi, proj]),
                    ([0.5, ny, -1.0], [-proj, y_hi, proj]),
                    ([0.5, ny, -1.0], [0.0, y_hi, 0.0]),
                    ([-0.5, ny, -1.0], [0.0, y_hi, 0.0]),
                ],
                [0.0, 1.0, 0.0],
                2.0,
                1.0,
            );
            // Left top cap (+Y)
            quad(
                [
                    ([-0.5, ny, 0.0], [0.0, y_hi, 0.0]),
                    ([-0.5, ny, 0.0], [proj, y_hi, 0.0]),
                    ([-0.5, ny, -1.0], [proj, y_hi, proj]),
                    ([-0.5, ny, -1.0], [0.0, y_hi, 0.0]),
                ],
                [0.0, 1.0, 0.0],
                2.0,
                1.0,
            );
            // Right top cap (+Y)
            quad(
                [
                    ([0.5, ny, -1.0], [-proj, y_hi, proj]),
                    ([0.5, ny, 0.0], [-proj, y_hi, 0.0]),
                    ([0.5, ny, 0.0], [0.0, y_hi, 0.0]),
                    ([0.5, ny, -1.0], [0.0, y_hi, 0.0]),
                ],
                [0.0, 1.0, 0.0],
                2.0,
                1.0,
            );
        }
        if bot_cap {
            // Back bottom soffit (-Y)
            quad(
                [
                    ([-0.5, ny, -1.0], [0.0, y_lo, 0.0]),
                    ([0.5, ny, -1.0], [0.0, y_lo, 0.0]),
                    ([0.5, ny, -1.0], [-proj, y_lo, proj]),
                    ([-0.5, ny, -1.0], [proj, y_lo, proj]),
                ],
                [0.0, -1.0, 0.0],
                2.0,
                0.78,
            );
            // Left bottom soffit (-Y)
            quad(
                [
                    ([-0.5, ny, -1.0], [0.0, y_lo, 0.0]),
                    ([-0.5, ny, -1.0], [proj, y_lo, proj]),
                    ([-0.5, ny, 0.0], [proj, y_lo, 0.0]),
                    ([-0.5, ny, 0.0], [0.0, y_lo, 0.0]),
                ],
                [0.0, -1.0, 0.0],
                2.0,
                0.78,
            );
            // Right bottom soffit (-Y)
            quad(
                [
                    ([0.5, ny, 0.0], [0.0, y_lo, 0.0]),
                    ([0.5, ny, 0.0], [-proj, y_lo, 0.0]),
                    ([0.5, ny, -1.0], [-proj, y_lo, proj]),
                    ([0.5, ny, -1.0], [0.0, y_lo, 0.0]),
                ],
                [0.0, -1.0, 0.0],
                2.0,
                0.78,
            );
        }
    };

    // 2. Baseboard molding (0..0.14 m, proj 2.6 cm, top bevel cap) — 12 tris.
    wall_strip(0.0, 0.0, 0.14, 0.026, true, false, 0.86);
    // 3. Wainscot chair rail (0.90..0.96 m, proj 3.2 cm, top + bottom caps) — 18 tris.
    wall_strip(0.0, 0.90, 0.96, 0.032, true, true, 0.92);
    // 4. Crown molding cornice (rh - 0.14..rh, proj 5.5 cm, bottom soffit) — 12 tris.
    wall_strip(1.0, -0.14, 0.0, 0.055, false, true, 0.88);

    // 5. Architectural transverse ceiling coffer beams at z = -0.34 D and -0.68 D (12 tris).
    let beam_half_w = 0.085f32;
    let beam_drop = -0.11f32;
    for nz in [-0.34f32, -0.68f32] {
        // Bottom soffit (-Y)
        quad(
            [
                ([-0.5, 1.0, nz], [0.0, beam_drop, -beam_half_w]),
                ([0.5, 1.0, nz], [0.0, beam_drop, -beam_half_w]),
                ([0.5, 1.0, nz], [0.0, beam_drop, beam_half_w]),
                ([-0.5, 1.0, nz], [0.0, beam_drop, beam_half_w]),
            ],
            [0.0, -1.0, 0.0],
            3.0,
            0.94,
        );
        // Window-facing front side (+Z)
        quad(
            [
                ([-0.5, 1.0, nz], [0.0, beam_drop, beam_half_w]),
                ([0.5, 1.0, nz], [0.0, beam_drop, beam_half_w]),
                ([0.5, 1.0, nz], [0.0, 0.0, beam_half_w]),
                ([-0.5, 1.0, nz], [0.0, 0.0, beam_half_w]),
            ],
            [0.0, 0.0, 1.0],
            3.0,
            0.98,
        );
        // Back-facing side (-Z)
        quad(
            [
                ([0.5, 1.0, nz], [0.0, beam_drop, -beam_half_w]),
                ([-0.5, 1.0, nz], [0.0, beam_drop, -beam_half_w]),
                ([-0.5, 1.0, nz], [0.0, 0.0, -beam_half_w]),
                ([0.5, 1.0, nz], [0.0, 0.0, -beam_half_w]),
            ],
            [0.0, 0.0, -1.0],
            3.0,
            0.80,
        );
    }

    // 6. Side ceiling coffer perimeter soffits along left & right walls (8 tris).
    let soff_w = 0.16f32;
    let soff_drop = -0.085f32;
    // Left soffit bottom (-Y) & inner side (+X)
    quad(
        [
            ([-0.5, 1.0, -1.0], [0.0, soff_drop, 0.0]),
            ([-0.5, 1.0, -1.0], [soff_w, soff_drop, 0.0]),
            ([-0.5, 1.0, 0.0], [soff_w, soff_drop, 0.0]),
            ([-0.5, 1.0, 0.0], [0.0, soff_drop, 0.0]),
        ],
        [0.0, -1.0, 0.0],
        3.0,
        0.90,
    );
    quad(
        [
            ([-0.5, 1.0, 0.0], [soff_w, soff_drop, 0.0]),
            ([-0.5, 1.0, -1.0], [soff_w, soff_drop, 0.0]),
            ([-0.5, 1.0, -1.0], [soff_w, 0.0, 0.0]),
            ([-0.5, 1.0, 0.0], [soff_w, 0.0, 0.0]),
        ],
        [1.0, 0.0, 0.0],
        3.0,
        0.84,
    );
    // Right soffit bottom (-Y) & inner side (-X)
    quad(
        [
            ([0.5, 1.0, -1.0], [-soff_w, soff_drop, 0.0]),
            ([0.5, 1.0, -1.0], [0.0, soff_drop, 0.0]),
            ([0.5, 1.0, 0.0], [0.0, soff_drop, 0.0]),
            ([0.5, 1.0, 0.0], [-soff_w, soff_drop, 0.0]),
        ],
        [0.0, -1.0, 0.0],
        3.0,
        0.90,
    );
    quad(
        [
            ([0.5, 1.0, -1.0], [-soff_w, soff_drop, 0.0]),
            ([0.5, 1.0, 0.0], [-soff_w, soff_drop, 0.0]),
            ([0.5, 1.0, 0.0], [-soff_w, 0.0, 0.0]),
            ([0.5, 1.0, -1.0], [-soff_w, 0.0, 0.0]),
        ],
        [-1.0, 0.0, 0.0],
        3.0,
        0.84,
    );

    // 7. Central ceiling practical luminaire canopy & glowing diffuser panel (10 tris).
    let lr = 0.21f32;
    let ld = -0.055f32;
    let lz = -0.48f32;
    // Glowing bottom diffuser (part_id = 4)
    quad(
        [
            ([0.0, 1.0, lz], [-lr, ld, -lr]),
            ([0.0, 1.0, lz], [lr, ld, -lr]),
            ([0.0, 1.0, lz], [lr, ld, lr]),
            ([0.0, 1.0, lz], [-lr, ld, lr]),
        ],
        [0.0, -1.0, 0.0],
        4.0,
        1.0,
    );
    // 4 trim bezel sides around luminaire canopy (part_id = 2)
    quad(
        [
            ([0.0, 1.0, lz], [-lr, ld, lr]),
            ([0.0, 1.0, lz], [lr, ld, lr]),
            ([0.0, 1.0, lz], [lr, 0.0, lr]),
            ([0.0, 1.0, lz], [-lr, 0.0, lr]),
        ],
        [0.0, 0.0, 1.0],
        2.0,
        0.95,
    );
    quad(
        [
            ([0.0, 1.0, lz], [lr, ld, -lr]),
            ([0.0, 1.0, lz], [-lr, ld, -lr]),
            ([0.0, 1.0, lz], [-lr, 0.0, -lr]),
            ([0.0, 1.0, lz], [lr, 0.0, -lr]),
        ],
        [0.0, 0.0, -1.0],
        2.0,
        0.85,
    );
    quad(
        [
            ([0.0, 1.0, lz], [-lr, ld, -lr]),
            ([0.0, 1.0, lz], [-lr, ld, lr]),
            ([0.0, 1.0, lz], [-lr, 0.0, lr]),
            ([0.0, 1.0, lz], [-lr, 0.0, -lr]),
        ],
        [-1.0, 0.0, 0.0],
        2.0,
        0.90,
    );
    quad(
        [
            ([0.0, 1.0, lz], [lr, ld, lr]),
            ([0.0, 1.0, lz], [lr, ld, -lr]),
            ([0.0, 1.0, lz], [lr, 0.0, -lr]),
            ([0.0, 1.0, lz], [lr, 0.0, lr]),
        ],
        [1.0, 0.0, 0.0],
        2.0,
        0.90,
    );

    (verts, indices)
}

// ---------------------------------------------------------------------------
// Texture array mipmap helpers
// ---------------------------------------------------------------------------

#[inline]
fn srgb_to_lin_u8(v: u8) -> f32 {
    let x = v as f32 / 255.0;
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

#[inline]
fn lin_to_srgb_u8(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TexKind {
    Srgb,
    Normal,
    Linear,
}

fn resample_rgba(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32, kind: TexKind) -> Vec<u8> {
    if sw == dw && sh == dh && src.len() == (dw * dh * 4) as usize {
        return src.to_vec();
    }
    let mut out = vec![0u8; (dw * dh * 4) as usize];
    for y in 0..dh {
        let sy = ((y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5).clamp(0.0, (sh.saturating_sub(1)) as f32);
        let y0 = sy.floor() as u32;
        let y1 = (y0 + 1).min(sh.saturating_sub(1));
        let fy = sy - y0 as f32;
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5).clamp(0.0, (sw.saturating_sub(1)) as f32);
            let x0 = sx.floor() as u32;
            let x1 = (x0 + 1).min(sw.saturating_sub(1));
            let fx = sx - x0 as f32;
            let tap = |px: u32, py: u32| -> [u8; 4] {
                let i = ((py * sw + px) * 4) as usize;
                [src[i], src[i + 1], src[i + 2], src[i + 3]]
            };
            let c00 = tap(x0, y0);
            let c10 = tap(x1, y0);
            let c01 = tap(x0, y1);
            let c11 = tap(x1, y1);
            let w = [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy];
            let cs = [c00, c10, c01, c11];
            let di = ((y * dw + x) * 4) as usize;
            match kind {
                TexKind::Srgb => {
                    for ch in 0..3 {
                        let v: f32 = (0..4).map(|k| srgb_to_lin_u8(cs[k][ch]) * w[k]).sum();
                        out[di + ch] = lin_to_srgb_u8(v);
                    }
                    let a: f32 = (0..4).map(|k| cs[k][3] as f32 * w[k]).sum();
                    out[di + 3] = a.round().clamp(0.0, 255.0) as u8;
                }
                TexKind::Normal => {
                    let mut n = Vec3::ZERO;
                    for k in 0..4 {
                        n += Vec3::new(
                            cs[k][0] as f32 / 127.5 - 1.0,
                            cs[k][1] as f32 / 127.5 - 1.0,
                            cs[k][2] as f32 / 127.5 - 1.0,
                        ) * w[k];
                    }
                    let n = if n.length_squared() > 1e-8 { n.normalize() } else { Vec3::Z };
                    out[di] = ((n.x * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    out[di + 1] = ((n.y * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    out[di + 2] = ((n.z * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    out[di + 3] = 255;
                }
                TexKind::Linear => {
                    for ch in 0..4 {
                        let v: f32 = (0..4).map(|k| cs[k][ch] as f32 * w[k]).sum();
                        out[di + ch] = v.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }
    out
}

fn downsample_mip(src: &[u8], w: u32, h: u32, kind: TexKind) -> (Vec<u8>, u32, u32) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut out = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            let tap = |px: u32, py: u32| -> [u8; 4] {
                let i = ((py * w + px) * 4) as usize;
                [src[i], src[i + 1], src[i + 2], src[i + 3]]
            };
            let cs = [tap(sx0, sy0), tap(sx1, sy0), tap(sx0, sy1), tap(sx1, sy1)];
            let di = ((y * nw + x) * 4) as usize;
            match kind {
                TexKind::Srgb => {
                    for ch in 0..3 {
                        let v = 0.25 * (0..4).map(|k| srgb_to_lin_u8(cs[k][ch])).sum::<f32>();
                        out[di + ch] = lin_to_srgb_u8(v);
                    }
                    let a = 0.25 * (0..4).map(|k| cs[k][3] as f32).sum::<f32>();
                    out[di + 3] = a.round().clamp(0.0, 255.0) as u8;
                }
                TexKind::Normal => {
                    let mut n = Vec3::ZERO;
                    for c in cs {
                        n += Vec3::new(
                            c[0] as f32 / 127.5 - 1.0,
                            c[1] as f32 / 127.5 - 1.0,
                            c[2] as f32 / 127.5 - 1.0,
                        );
                    }
                    let n = if n.length_squared() > 1e-8 { n.normalize() } else { Vec3::Z };
                    out[di] = ((n.x * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    out[di + 1] = ((n.y * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    out[di + 2] = ((n.z * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    out[di + 3] = 255;
                }
                TexKind::Linear => {
                    for ch in 0..4 {
                        let v = 0.25 * (0..4).map(|k| cs[k][ch] as f32).sum::<f32>();
                        out[di + ch] = v.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }
    (out, nw, nh)
}

fn upload_array_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    format: wgpu::TextureFormat,
    res: u32,
    layers: &[Vec<u8>],
    kind: TexKind,
) -> (wgpu::Texture, wgpu::TextureView, u64) {
    let mips = res.ilog2() + 1;
    let layer_count = layers.len().max(1) as u32;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: layer_count },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut bytes = 0u64;
    for (li, base) in layers.iter().enumerate() {
        let mut cur = base.clone();
        let (mut w, mut h) = (res, res);
        for mip in 0..mips {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: mip,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: li as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                &cur,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            bytes += (w as u64) * (h as u64) * 4;
            if mip + 1 < mips {
                let (next, nw, nh) = downsample_mip(&cur, w, h, kind);
                cur = next;
                w = nw;
                h = nh;
            }
        }
    }
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (tex, view, bytes)
}

// ---------------------------------------------------------------------------
// PlannedRoom -> HrInstance packing (uniform furniture scale, zero stretching)
// ---------------------------------------------------------------------------

#[inline]
fn hash_f32(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9e37_79b9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    (x & 0x00ff_ffff) as f32 / 16_777_216.0
}

/// Pick a complementary secondary archetype for the 2nd bay of wide unified storefronts
/// (`rw >= 5.8 m`) so adjacent bays look like one cohesive shop (e.g. deli cooler + cafe
/// seating, bar + dining) instead of twin cloned furniture clusters side by side.
fn companion_archetype(arch: usize, seed: u32) -> usize {
    match arch {
        7 => 0,                                  // market_deli -> cafe_dining seating/counter
        2 => 0,                                  // bar_lounge -> cafe_dining tables
        0 => if (seed & 1) != 0 { 1 } else { 0 }, // cafe_dining -> retail_boutique or flipped cafe
        1 => if (seed & 1) != 0 { 0 } else { 1 }, // retail_boutique -> cafe_dining or flipped retail
        other => other,                          // tower_lobby / office / residential stay symmetric
    }
}

/// Convert one `PlannedRoom` into 1 (or 2 for wide storefronts `>= 5.8 m`) GPU
/// room instances with unstretched uniform furniture scaling anchored cleanly
/// inside `(rw, rh, d_safe)`.
pub fn pack_room_instances(
    room: &PlannedRoom,
    kit_bounds: &[Option<([f32; 3], [f32; 3])>; ARCHETYPE_COUNT],
    out: &mut Vec<HrInstance>,
) {
    if room.rw <= 0.4 || room.rh <= 1.2 || room.d_safe <= 0.6 {
        return;
    }
    let arch = (room.archetype as usize).min(ARCHETYPE_COUNT - 1);
    let bounds = kit_bounds[arch];
    let seed_f = hash_f32(room.seed);
    let seed_jitter = hash_f32(room.seed ^ 0x2c1b_3c6d);

    let fit_furniture = |target_arch: usize, bay_w: f32, bay_cx: f32, jitter: f32| -> Option<(f32, [f32; 3])> {
        let (kmin, kmax) = kit_bounds[target_arch]?;
        let kw = (kmax[0] - kmin[0]).max(0.4);
        let kh = (kmax[1] - kmin[1]).max(0.4);
        let kd = (kmax[2] - kmin[2]).max(0.4);
        let fit_x = (bay_w - 0.14).max(0.2) / kw;
        let fit_y = (room.rh - 0.14).max(0.4) / kh;
        let fit_z = (room.d_safe - 0.34).max(0.4) / kd;
        let fit = fit_x.min(fit_y).min(fit_z);
        // Keep furniture at realistic physical scale (0.90..1.10 for standard rooms; never below
        // 0.78 on narrow punched windows, letting the shader's exact room-box clip trim overhang).
        let scale = if fit >= 0.90 {
            (0.92 + jitter * 0.16).min(fit).clamp(0.90, 1.10)
        } else {
            fit.clamp(0.78, 0.92)
        };
        let kcx = 0.5 * (kmin[0] + kmax[0]);
        let scaled_w = kw * scale;
        let spare_x = ((bay_w - scaled_w) * 0.35).max(0.0).min(0.45);
        let lx = bay_cx - kcx * scale + (jitter - 0.5) * 2.0 * spare_x;
        // Anchor kit cleanly inside depth: keep front clearance >= 0.22 m behind inner wall
        // and back clearance >= 0.12 m ahead of back wall.
        let front_clear = 0.22f32;
        let max_shift_z = -front_clear - kmax[2] * scale;
        let min_shift_z = -(room.d_safe - 0.12) - kmin[2] * scale;
        let lz = if min_shift_z <= max_shift_z {
            let depth_bias = 0.28 + 0.30 * jitter;
            max_shift_z + (min_shift_z - max_shift_z) * depth_bias
        } else {
            // Shallow room: keep front behind the glass and let back clip safely if needed.
            max_shift_z.min(0.0)
        };
        Some((scale, [lx, -kmin[1] * scale, lz]))
    };

    let base_flags = HR_FLAG_SHELL | if room.flip_x { HR_FLAG_FLIP_X } else { 0 };
    if room.rw >= 5.8 && bounds.is_some() {
        // Wide unified storefront or tower lobby: 1 full architectural shell + 2 complementary
        // unstretched furniture groupings side-by-side across the span.
        let half_bay = room.rw * 0.48;
        let (s0, off0) = fit_furniture(arch, half_bay, -0.24 * room.rw, seed_jitter).unwrap_or((1.0, [0.0; 3]));
        out.push(HrInstance {
            origin_rw: [room.origin[0], room.origin[1], room.origin[2], room.rw],
            right_rh: [room.right[0], room.right[1], room.right[2], room.rh],
            into_dsafe: [room.into[0], room.into[1], room.into[2], room.d_safe],
            wall_kelvin: [room.wall_rgb[0], room.wall_rgb[1], room.wall_rgb[2], room.kelvin],
            floor_scale: [room.floor_rgb[0], room.floor_rgb[1], room.floor_rgb[2], s0],
            furn_off_seed: [off0[0], off0[1], off0[2], seed_f],
            meta: [arch as u32, base_flags | HR_FLAG_FURN, room.kind as u32, room.seed],
        });
        let seed2 = room.seed.wrapping_mul(0x45d9_f3b) ^ 0x9e37_79b9;
        let cand_arch2 = companion_archetype(arch, seed2);
        let arch2 = if kit_bounds[cand_arch2].is_some() { cand_arch2 } else { arch };
        let (s1, off1) = fit_furniture(arch2, half_bay, 0.24 * room.rw, hash_f32(seed2)).unwrap_or((1.0, [0.0; 3]));
        let flip2 = if !room.flip_x { HR_FLAG_FLIP_X } else { 0 };
        out.push(HrInstance {
            origin_rw: [room.origin[0], room.origin[1], room.origin[2], room.rw],
            right_rh: [room.right[0], room.right[1], room.right[2], room.rh],
            into_dsafe: [room.into[0], room.into[1], room.into[2], room.d_safe],
            wall_kelvin: [room.wall_rgb[0], room.wall_rgb[1], room.wall_rgb[2], room.kelvin],
            floor_scale: [room.floor_rgb[0], room.floor_rgb[1], room.floor_rgb[2], s1],
            furn_off_seed: [off1[0], off1[1], off1[2], seed_f],
            meta: [arch2 as u32, HR_FLAG_FURN | flip2, room.kind as u32, seed2],
        });
    } else if let Some((s, off)) = fit_furniture(arch, room.rw, 0.0, seed_jitter) {
        out.push(HrInstance {
            origin_rw: [room.origin[0], room.origin[1], room.origin[2], room.rw],
            right_rh: [room.right[0], room.right[1], room.right[2], room.rh],
            into_dsafe: [room.into[0], room.into[1], room.into[2], room.d_safe],
            wall_kelvin: [room.wall_rgb[0], room.wall_rgb[1], room.wall_rgb[2], room.kelvin],
            floor_scale: [room.floor_rgb[0], room.floor_rgb[1], room.floor_rgb[2], s],
            furn_off_seed: [off[0], off[1], off[2], seed_f],
            meta: [arch as u32, base_flags | HR_FLAG_FURN, room.kind as u32, room.seed],
        });
    } else {
        out.push(HrInstance {
            origin_rw: [room.origin[0], room.origin[1], room.origin[2], room.rw],
            right_rh: [room.right[0], room.right[1], room.right[2], room.rh],
            into_dsafe: [room.into[0], room.into[1], room.into[2], room.d_safe],
            wall_kelvin: [room.wall_rgb[0], room.wall_rgb[1], room.wall_rgb[2], room.kelvin],
            floor_scale: [room.floor_rgb[0], room.floor_rgb[1], room.floor_rgb[2], 1.0],
            furn_off_seed: [0.0, 0.0, 0.0, seed_f],
            meta: [arch as u32, base_flags, room.kind as u32, room.seed],
        });
    }
}

// ---------------------------------------------------------------------------
// HybridRoomsGpu implementation
// ---------------------------------------------------------------------------

impl HybridRoomsGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        draw_bgl: &wgpu::BindGroupLayout,
        look_bgl: &wgpu::BindGroupLayout,
        hzb_bgl: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
        sample_count: u32,
        repo_root: Option<&Path>,
    ) -> Self {
        let mut bytes = 0u64;

        // 1. Build Part 1 parametric architectural shell + load Part 2 furniture cluster GLBs.
        let (mut vertices, mut indices) = build_shell_mesh();
        let mut meshes = [HrMesh::default(); 1 + ARCHETYPE_COUNT];
        meshes[0] = HrMesh {
            index_count: indices.len() as u32,
            first_index: 0,
            base_vertex: 0,
            pad: 0,
        };

        let mut kit_bounds: [Option<([f32; 3], [f32; 3])>; ARCHETYPE_COUNT] = [None; ARCHETYPE_COUNT];
        let mut kits_loaded = 0u32;

        let default_layer = |rgba: [u8; 4], res: u32| -> Vec<u8> {
            let mut v = Vec::with_capacity((res * res * 4) as usize);
            for _ in 0..(res * res) {
                v.extend_from_slice(&rgba);
            }
            v
        };
        let mut albedo_layers: Vec<Vec<u8>> = (0..ARCHETYPE_COUNT).map(|_| default_layer([185, 180, 172, 255], KIT_TEX_RES)).collect();
        let mut normal_layers: Vec<Vec<u8>> = (0..ARCHETYPE_COUNT).map(|_| default_layer([128, 128, 255, 255], KIT_TEX_RES)).collect();
        let mut orm_layers: Vec<Vec<u8>> = (0..ARCHETYPE_COUNT).map(|_| default_layer([255, 178, 0, 255], KIT_TEX_RES)).collect();
        let mut emissive_layers: Vec<Vec<u8>> = (0..ARCHETYPE_COUNT).map(|_| default_layer([0, 0, 0, 255], KIT_TEX_RES)).collect();

        let root_buf = repo_root.map(Path::to_path_buf).or_else(eo_kit::repo_root);
        if let Some(root) = root_buf.as_deref() {
            match eo_assets::interiors::load_furniture_kits(root) {
                Ok(Some(kits)) => {
                    for kit in &kits {
                        let arch = kit.archetype as usize;
                        if arch >= ARCHETYPE_COUNT || kit.indices.is_empty() || kit.positions.is_empty() {
                            continue;
                        }
                        let base_vertex = vertices.len() as i32;
                        let first_index = indices.len() as u32;
                        for i in 0..kit.positions.len() {
                            let pos = kit.positions[i];
                            let normal = kit.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                            let uv = kit.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
                            vertices.push(HybridRoomVertex {
                                pos,
                                normal,
                                uv,
                                aux: [0.0, 0.0, 1.0, 1.0],
                            });
                        }
                        indices.extend_from_slice(&kit.indices);
                        meshes[1 + arch] = HrMesh {
                            index_count: kit.indices.len() as u32,
                            first_index,
                            base_vertex,
                            pad: 0,
                        };
                        kit_bounds[arch] = Some((kit.min, kit.max));
                        kits_loaded += 1;

                        let [alb, nrm, orm] = kit.primary_pbr_maps();
                        if let Some(t) = alb {
                            albedo_layers[arch] = resample_rgba(&t.rgba, t.width, t.height, KIT_TEX_RES, KIT_TEX_RES, TexKind::Srgb);
                        }
                        if let Some(t) = nrm {
                            normal_layers[arch] = resample_rgba(&t.rgba, t.width, t.height, KIT_TEX_RES, KIT_TEX_RES, TexKind::Normal);
                        }
                        if let Some(t) = orm {
                            orm_layers[arch] = resample_rgba(&t.rgba, t.width, t.height, KIT_TEX_RES, KIT_TEX_RES, TexKind::Linear);
                        }
                        if let Some(t) = kit.emissive_map() {
                            emissive_layers[arch] = resample_rgba(&t.rgba, t.width, t.height, KIT_TEX_RES, KIT_TEX_RES, TexKind::Srgb);
                        }
                    }
                    eprintln!("[hybrid-rooms] loaded {kits_loaded}/{ARCHETYPE_COUNT} Tier A furniture GLBs ({} verts, {} tris)", vertices.len(), indices.len() / 3);
                }
                Ok(None) => {
                    eprintln!("[hybrid-rooms] provenance manifest absent; Tier A running with architectural shells only");
                }
                Err(e) => {
                    eprintln!("[hybrid-rooms] failed loading Tier A furniture kits ({e:#}); falling back to architectural shells");
                }
            }
        }

        // 2. Upload geometry & texture arrays.
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hybrid-rooms-vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        bytes += vertex_buf.size();
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hybrid-rooms-indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        bytes += index_buf.size();
        let mesh_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hybrid-rooms-meshes"),
            contents: bytemuck::cast_slice(&meshes),
            usage: wgpu::BufferUsages::STORAGE,
        });
        bytes += mesh_buf.size();

        // (window_identity.rs) with their glass behind them: a window or two to a room
        let glass_slots = if crate::window_identity::kept() { 2 * MAX_INSTANCES } else { 0 };
        let inst_bytes = (MAX_INSTANCES + glass_slots) as u64 * std::mem::size_of::<HrInstance>() as u64;
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hybrid-rooms-instances"),
            size: inst_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        bytes += inst_bytes;

        let cmds_bytes = (CMD_COUNT as u64 * DRAW_ARGS_BYTES).next_multiple_of(16);
        let cmds_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hybrid-rooms-cmds"),
            size: cmds_bytes,
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        bytes += cmds_bytes;

        let vis_slots = SHELL_BUCKET_CAP as u64 + (CMD_COUNT as u64 - 1) * FURN_BUCKET_CAP as u64;
        let visible_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hybrid-rooms-visible"),
            size: vis_slots * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        bytes += vis_slots * 4;

        let stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hybrid-rooms-stats"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        bytes += 16;

        let cull_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hybrid-rooms-cull-params"),
            size: std::mem::size_of::<HrCullParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        bytes += cull_params_buf.size();

        let tex_res = if kits_loaded > 0 { KIT_TEX_RES } else { 4 };
        let shrink = |layers: &[Vec<u8>], kind: TexKind| -> Vec<Vec<u8>> {
            if tex_res == KIT_TEX_RES {
                layers.to_vec()
            } else {
                layers.iter().map(|l| resample_rgba(l, KIT_TEX_RES, KIT_TEX_RES, tex_res, tex_res, kind)).collect()
            }
        };
        let (_t_alb, v_alb, b_alb) = upload_array_texture(device, queue, "hybrid-rooms-albedo", wgpu::TextureFormat::Rgba8UnormSrgb, tex_res, &shrink(&albedo_layers, TexKind::Srgb), TexKind::Srgb);
        let (_t_nrm, v_nrm, b_nrm) = upload_array_texture(device, queue, "hybrid-rooms-normal", wgpu::TextureFormat::Rgba8Unorm, tex_res, &shrink(&normal_layers, TexKind::Normal), TexKind::Normal);
        let (_t_orm, v_orm, b_orm) = upload_array_texture(device, queue, "hybrid-rooms-orm", wgpu::TextureFormat::Rgba8Unorm, tex_res, &shrink(&orm_layers, TexKind::Linear), TexKind::Linear);
        let (_t_emi, v_emi, b_emi) = upload_array_texture(device, queue, "hybrid-rooms-emissive", wgpu::TextureFormat::Rgba8UnormSrgb, tex_res, &shrink(&emissive_layers, TexKind::Srgb), TexKind::Srgb);
        bytes += b_alb + b_nrm + b_orm + b_emi;

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hybrid-rooms-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: crate::facade::aniso_clamp(4),
            ..Default::default()
        });

        // 3. Compute cull pipelines (plain + HZB).
        let cs = wgpu::ShaderStages::COMPUTE;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |ro| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: ro }, has_dynamic_offset: false, min_binding_size: None };

        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hybrid-rooms-cull-bgl"),
            entries: &[
                entry(0, cs, ubuf),
                entry(1, cs, sbuf(true)),
                entry(2, cs, sbuf(true)),
                entry(3, cs, sbuf(false)),
                entry(4, cs, sbuf(false)),
                entry(5, cs, sbuf(false)),
            ],
        });
        let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hybrid-rooms-cull-bg"),
            layout: &cull_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cull_params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: instance_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mesh_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cmds_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: visible_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: stats_buf.as_entire_binding() },
            ],
        });


        // 4. Draw bind group (Group 2) + 3 lean render pipelines sharing one shader module.
        let tex_arr = |binding| {
            entry(
                binding,
                fs,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
            )
        };
        let data_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hybrid-rooms-data-bgl"),
            entries: &[
                entry(0, vf, sbuf(true)),
                entry(1, vf, sbuf(true)),
                tex_arr(2),
                tex_arr(3),
                tex_arr(4),
                tex_arr(5),
                entry(6, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        let data_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hybrid-rooms-data-bg"),
            layout: &data_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: instance_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: visible_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&v_alb) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&v_nrm) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&v_orm) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&v_emi) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });

        // The pipelines, made from the WGSL in force: here and, in the resident lab, again
        // (`lab_pipes_build`) over the same layouts.
        let make_pipes = {
            let (device, cull_bgl, hzb_bgl, data_bgl) = (device.clone(), cull_bgl.clone(), hzb_bgl.clone(), data_bgl.clone());
            let (draw_bgl, look_bgl) = (draw_bgl.clone(), look_bgl.clone());
            move || {
            let device = &device;
            let plain_mod = crate::pipeline_threads::module(device, Some("hybrid_rooms_cull_plain.wgsl"), &cull_source(false));
            let hzb_mod = crate::pipeline_threads::module(device, Some("hybrid_rooms_cull_hzb.wgsl"), &cull_source(true));
            let plain_lay = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hybrid-rooms-cull-plain-lay"),
                bind_group_layouts: &[Some(&cull_bgl)],
                immediate_size: 0,
            });
            let hzb_lay = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hybrid-rooms-cull-hzb-lay"),
                bind_group_layouts: &[Some(&cull_bgl), Some(&hzb_bgl)],
                immediate_size: 0,
            });
            let mk_cs = |label, module, layout, entry_point| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let clear_pipeline = mk_cs("hybrid-rooms-clear", &plain_mod, &plain_lay, "hr_clear");
            let cull_plain_pipeline = mk_cs("hybrid-rooms-cull-plain", &plain_mod, &plain_lay, "hr_cull_rooms");
            let cull_hzb_pipeline = mk_cs("hybrid-rooms-cull-hzb", &hzb_mod, &hzb_lay, "hr_cull_rooms");
            let clamp_pipeline = mk_cs("hybrid-rooms-clamp", &plain_mod, &plain_lay, "hr_clamp");

            let draw_mod = crate::pipeline_threads::module(device, Some("hybrid_rooms_draw.wgsl"), &draw_source());
            let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("hybrid-rooms-draw-layout"),
                bind_group_layouts: &[Some(&draw_bgl), Some(&look_bgl), Some(&data_bgl)],
                immediate_size: 0,
            });
            let attrs = [
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 12, shader_location: 1 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 2 },
                wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 3 },
            ];
            let vlayout = wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<HybridRoomVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attrs,
            };
            let mk_rp = |label, cull_mode| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&draw_layout),
                    vertex: wgpu::VertexState {
                        module: &draw_mod,
                        entry_point: Some("hr_vs"),
                        buffers: &[Some(vlayout.clone())],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &draw_mod,
                        entry_point: Some("hr_fs"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: color_format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: crate::DEPTH_FORMAT,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Greater),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
                    multiview_mask: None,
                    cache: None,
                })
            };
            let shell_pipeline = mk_rp("hybrid-rooms-shell", Some(wgpu::Face::Back));
            let furn_pipeline = mk_rp("hybrid-rooms-furn-ccw", Some(wgpu::Face::Back));
            let furn_flip_pipeline = mk_rp("hybrid-rooms-furn-cw", Some(wgpu::Face::Front));
            HrPipes { clear_pipeline, cull_plain_pipeline, cull_hzb_pipeline, clamp_pipeline, shell_pipeline, furn_pipeline, furn_flip_pipeline }
            }
        };
        let pipes = make_pipes();
        let lab_pipes: Option<Box<dyn Fn() -> HrPipes + Send + Sync>> = crate::lab::enabled().then(|| Box::new(make_pipes) as _);

        Self {
            vertex_buf,
            index_buf,
            instance_buf,
            _mesh_buf: mesh_buf,
            cmds_buf,
            _visible_buf: visible_buf,
            _stats_buf: stats_buf,
            cull_params_buf,
            cull_bg,
            pipes,
            lab_pipes,
            data_bg,
            kit_bounds,
            kits_loaded,
            table: Mutex::new(TileTable::new(glass_slots)),
            active_hi: AtomicU32::new(0),
            bytes,
        }
    }

    /// (the resident lab) The pipelines built again from the WGSL in force (None outside the lab).
    pub(crate) fn lab_pipes_build(&self) -> Option<HrPipes> {
        self.lab_pipes.as_ref().map(|b| b())
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipelines drawn with until now.
    pub(crate) fn lab_pipes_swap(&mut self, p: HrPipes) -> HrPipes {
        std::mem::replace(&mut self.pipes, p)
    }

    /// Register all Tier A rooms belonging to one resident 128 m `RUNG_NEAR` kit tile.
    /// `glass`: each room's windows (window_identity.rs `room_glass`; empty without its switches).
    pub fn register_tile(&self, queue: &wgpu::Queue, tile_id: u32, rooms: &[PlannedRoom], glass: &[Vec<HrInstance>]) {
        self.evict_tile(queue, tile_id);
        // (`--furnished-rooms`) that set has no 3D rooms yet: its painted ones stay at every distance (draw.wgsl)
        if rooms.is_empty() || crate::furnished_rooms::on() {
            return;
        }
        let mut packed = Vec::with_capacity(rooms.len() + rooms.len() / 4);
        let mut panes: Vec<HrInstance> = vec![];
        for (i, r) in rooms.iter().enumerate() {
            let from = packed.len();
            pack_room_instances(r, &self.kit_bounds, &mut packed);
            if crate::window_identity::kept() {
                // where its windows are, and how many
                let own = glass.get(i).map_or(&[][..], |g| &g[..g.len().min(crate::window_identity::MOST_PANES)]);
                packed[from..].iter_mut().for_each(|p| p.meta[3] = (panes.len() as u32) << 8 | own.len() as u32);
                panes.extend_from_slice(own);
            }
        }
        if packed.is_empty() {
            return;
        }
        let count = packed.len() as u32;
        let mut tbl = self.table.lock().unwrap();
        let Some(offset) = tbl.alloc.alloc(count) else {
            return;
        };
        let stride = std::mem::size_of::<HrInstance>() as u64;
        if !panes.is_empty() {
            let len = panes.len() as u32;
            let at = tbl.glass.alloc(len);
            for p in &mut packed {
                // (no slots left: the rooms keep their own draws)
                p.meta[3] = at.map_or(0, |at| p.meta[3] + (at << 8));
            }
            if let Some(at) = at {
                queue.write_buffer(&self.instance_buf, (MAX_INSTANCES + at) as u64 * stride, bytemuck::cast_slice(&panes));
                tbl.glass_of.insert(tile_id, (at, len));
            }
        }
        queue.write_buffer(&self.instance_buf, offset as u64 * stride, bytemuck::cast_slice(&packed));
        tbl.tiles.insert(tile_id, (offset, count, rooms.len() as u32));
        tbl.resident_rooms = tbl.resident_rooms.saturating_add(rooms.len() as u32);
        tbl.active_hi = tbl.active_hi.max(offset + count);
        self.active_hi.store(tbl.active_hi, Ordering::Relaxed);
    }

    /// Evict a 128 m `RUNG_NEAR` tile's Tier A rooms and clear their GPU instance slots.
    pub fn evict_tile(&self, queue: &wgpu::Queue, tile_id: u32) {
        let mut tbl = self.table.lock().unwrap();
        let Some((offset, count, room_count)) = tbl.tiles.remove(&tile_id) else {
            return;
        };
        let zeros = vec![HrInstance::default(); count as usize];
        let stride = std::mem::size_of::<HrInstance>() as u64;
        queue.write_buffer(&self.instance_buf, offset as u64 * stride, bytemuck::cast_slice(&zeros));
        tbl.alloc.free(offset, count);
        if let Some((at, len)) = tbl.glass_of.remove(&tile_id) {
            tbl.glass.free(at, len);
        }
        tbl.resident_rooms = tbl.resident_rooms.saturating_sub(room_count);
        tbl.recompute_hi();
        self.active_hi.store(tbl.active_hi, Ordering::Relaxed);
    }

    pub fn stats(&self) -> HybridRoomsStats {
        let tbl = self.table.lock().unwrap();
        HybridRoomsStats {
            resident_tiles: tbl.tiles.len() as u32,
            resident_rooms: tbl.resident_rooms,
            resident_instances: tbl.alloc.used,
            kits_loaded: self.kits_loaded,
            gpu_bytes: self.bytes,
        }
    }

    /// Update the per-frame frustum and camera parameters for the GPU cull.
    pub fn update(&self, queue: &wgpu::Queue, view_proj: Mat4, cam_pos: Vec3) {
        let hi = self.active_hi.load(Ordering::Relaxed);
        let planes = crate::camera::frustum_planes(view_proj).map(|p| p.to_array());
        let params = HrCullParams {
            view_proj: view_proj.to_cols_array_2d(),
            planes,
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, DRAW_DIST_M],
            counts: [hi, MAX_INSTANCES, SHELL_BUCKET_CAP, FURN_BUCKET_CAP],
        };
        queue.write_buffer(&self.cull_params_buf, 0, bytemuck::bytes_of(&params));
    }

    /// Plain frustum + distance cull when occlusion culling is disabled this frame.
    pub fn encode_pre(&self, enc: &mut wgpu::CommandEncoder, occlusion_on: bool) {
        if occlusion_on {
            return;
        }
        let hi = self.active_hi.load(Ordering::Relaxed);
        if hi == 0 {
            return;
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hybrid-rooms-cull-plain"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.cull_bg, &[]);
        pass.set_pipeline(&self.pipes.clear_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.pipes.cull_plain_pipeline);
        pass.dispatch_workgroups(hi.div_ceil(64), 1, 1);
        pass.set_pipeline(&self.pipes.clamp_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Frustum + distance + HZB occlusion cull inside `hzb+cull-late`.
    pub fn cull_camera(&self, pass: &mut wgpu::ComputePass<'_>, hzb_bg: &wgpu::BindGroup) {
        let hi = self.active_hi.load(Ordering::Relaxed);
        if hi == 0 {
            return;
        }
        pass.set_bind_group(0, &self.cull_bg, &[]);
        pass.set_pipeline(&self.pipes.clear_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.pipes.cull_hzb_pipeline);
        pass.set_bind_group(1, hzb_bg, &[]);
        pass.dispatch_workgroups(hi.div_ceil(64), 1, 1);
        pass.set_pipeline(&self.pipes.clamp_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
    }

    /// Draw visible opaque Tier A 3D architectural shells and furniture clusters
    /// inside `city-late` / `city-rest`, ahead of `draw_sky` and `blend_pipeline`.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, draw_bg: &wgpu::BindGroup, look: &crate::look::LookGpu) {
        if self.active_hi.load(Ordering::Relaxed) == 0 {
            return;
        }
        pass.set_bind_group(0, draw_bg, &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &self.data_bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);

        // Part 1: Architectural shells (1 indirect draw, backface-culled inward box).
        pass.set_pipeline(&self.pipes.shell_pipeline);
        pass.draw_indexed_indirect(&self.cmds_buf, 0);

        // Part 2: Furniture clusters (8 unflipped CCW + 8 flipped CW indirect draws).
        if self.kits_loaded > 0 {
            let n = ARCHETYPE_COUNT as u32;
            pass.set_pipeline(&self.pipes.furn_pipeline);
            pass.multi_draw_indexed_indirect(&self.cmds_buf, DRAW_ARGS_BYTES, n);
            pass.set_pipeline(&self.pipes.furn_flip_pipeline);
            pass.multi_draw_indexed_indirect(&self.cmds_buf, (1 + n as u64) * DRAW_ARGS_BYTES, n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_wgsl(label: &str, src: &str) {
        let module = wgpu::naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{label} parse error:\n{}", e.emit_to_string(src)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label} validation error:\n{}", e.emit_to_string(src)));
    }

    #[test]
    fn window_glass_is_off_unless_its_switch_is_last() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!window_glass_in(&a(&[])), "off by default");
        assert!(!window_glass_in(&a(&["--play-look", "--glass-rt"])), "not in the play look");
        assert!(window_glass_in(&a(&["--scene-cards", "--play-look", "--window-glass"])));
        assert!(!window_glass_in(&a(&["--window-glass", "--no-window-glass"])));
        assert!(window_glass_in(&a(&["--no-window-glass", "--window-glass", "--bench"])));
        assert!(!window_glass_in(&a(&["--window-glassy"])), "exact names only");
    }

    #[test]
    fn cull_shaders_validate_plain_and_hzb() {
        validate_wgsl("hybrid_rooms_cull_plain", &cull_source(false));
        validate_wgsl("hybrid_rooms_cull_hzb", &cull_source(true));
    }

    #[test]
    fn draw_shader_validates() {
        let src = crate::look::with_shader_features(crate::look::ShaderFeatures::NONE, draw_source);
        validate_wgsl("hybrid_rooms_draw_none", &src);
        let src_all = crate::look::with_shader_features(crate::look::ShaderFeatures::ALL, draw_source);
        validate_wgsl("hybrid_rooms_draw_all", &src_all);
    }

    /// (`--window-glass`) the play look's glass and rooms with the switch's code in compile; without
    /// it none of its code or markers is left in any city pipeline, the props' or the traced passes'.
    #[test]
    fn window_glass_composes_valid_shaders_and_is_absent_when_off() {
        use crate::look::{self, ShaderFeatures};
        let play = ShaderFeatures {
            hybrid_rooms: true,
            glass_rt: true,
            rt_reflect: true,
            window_sunlight: true,
            unified_reflect: true,
            aaa_buildings: look::AAA_ALL,
            ..ShaderFeatures::ALL
        };
        for (name, f) in [
            ("play look + window glass", ShaderFeatures { window_glass: true, ..play }),
            ("window glass alone", ShaderFeatures { window_glass: true, ..ShaderFeatures::NONE }),
            ("window glass without the hybrid rooms", ShaderFeatures { window_glass: true, hybrid_rooms: false, ..play }),
            ("window glass without the window sunlight", ShaderFeatures { window_glass: true, window_sunlight: false, glass_rt: false, hybrid_rooms: false, ..play }),
        ] {
            look::with_shader_features(f, || {
                let city = look::city_shader_source();
                assert!(city.contains("fn wg_film("), "{name}: the film is compiled in");
                assert!(!city.contains("// sf:"), "{name}: no marker is left");
                validate_wgsl(&format!("{name}: city"), &city);
                let props = look::props_city_base_source();
                assert!(!props.contains("wg_dirt"), "{name}: never in the props' shader");
                validate_wgsl(&format!("{name}: hybrid rooms' draw"), &draw_source());
            });
        }
        for (name, f) in [("play look", play), ("none", ShaderFeatures::NONE), ("all", ShaderFeatures::ALL)] {
            look::with_shader_features(f, || {
                let city = look::city_shader_source();
                for s in [city.as_str(), &look::props_city_base_source(), &draw_source()] {
                    assert!(!s.contains("wg_dirt") && !s.contains("wg_zone_seed") && !s.contains("WINDOW_GLASS"), "{name}: off, none of the switch's code");
                }
            });
        }
    }

    #[test]
    fn shell_mesh_is_inward_ccw_and_compact() {
        let (verts, idx) = build_shell_mesh();
        let tris = idx.len() / 3;
        assert!((60..=140).contains(&tris), "expected ~80-120 shell tris, got {tris}");
        let mut seen_parts = [false; 5];
        for t in idx.chunks_exact(3) {
            let v = [verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]];
            let eval = |vert: HybridRoomVertex| {
                Vec3::new(
                    vert.pos[0] * 4.0 + vert.uv[0],
                    vert.pos[1] * 3.2 + vert.uv[1],
                    vert.pos[2] * 4.0 + vert.aux[0],
                )
            };
            let cross = (eval(v[1]) - eval(v[0])).cross(eval(v[2]) - eval(v[0]));
            let n = Vec3::from(v[0].normal);
            assert!(cross.dot(n) > 0.0, "shell triangle has inverted winding: cross={cross:?} normal={n:?}");
            let pid = v[0].aux[1].round() as usize;
            assert!(pid < 5);
            seen_parts[pid] = true;
            assert_eq!(v[0].aux[3], 0.0, "shell vertices must have aux.w == 0");
        }
        assert!(seen_parts.iter().all(|&s| s), "all 5 architectural shell parts (floor/wall/trim/ceil/lamp) must exist");
    }

    #[test]
    fn pack_room_instances_scales_uniformly_and_splits_wide_storefronts() {
        let mut bounds = [None; ARCHETYPE_COUNT];
        bounds[0] = Some(([-1.35, 0.0, -2.3], [1.35, 2.4, -0.2]));
        let std_room = PlannedRoom {
            origin: [10.0, 0.0, 20.0],
            right: [1.0, 0.0, 0.0],
            into: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            rw: 3.6,
            rh: 3.2,
            d_safe: 3.8,
            archetype: 0,
            tier_b_room: 18,
            seed: 42,
            flip_x: false,
            kelvin: 2900.0,
            wall_rgb: [0.72, 0.68, 0.62],
            floor_rgb: [0.28, 0.19, 0.12],
            storey: 0,
            kind: 1,
        };
        let mut out = Vec::new();
        pack_room_instances(&std_room, &bounds, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].meta[1] & (HR_FLAG_SHELL | HR_FLAG_FURN), HR_FLAG_SHELL | HR_FLAG_FURN);
        assert!((0.90..=1.10).contains(&out[0].floor_scale[3]), "scale={}", out[0].floor_scale[3]);

        let mut wide_room = std_room;
        wide_room.rw = 7.4;
        out.clear();
        pack_room_instances(&wide_room, &bounds, &mut out);
        assert_eq!(out.len(), 2, "wide storefront should place 1 shell + 2 complementary furniture clusters");
        assert_ne!(out[0].meta[1] & HR_FLAG_SHELL, 0);
        assert_eq!(out[1].meta[1] & HR_FLAG_SHELL, 0);
        assert_ne!(out[1].meta[1] & HR_FLAG_FURN, 0);
        assert_ne!(out[0].meta[1] & HR_FLAG_FLIP_X, out[1].meta[1] & HR_FLAG_FLIP_X);

        // Wide market_deli storefront pairs with cafe_dining rather than cloning twin coolers.
        bounds[7] = Some(([-1.35, 0.0, -2.3], [1.35, 2.4, -0.2]));
        let mut deli_wide = wide_room;
        deli_wide.archetype = 7;
        out.clear();
        pack_room_instances(&deli_wide, &bounds, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].meta[0], 7);
        assert_eq!(out[1].meta[0], 0, "wide market_deli pairs with cafe_dining");
    }

    #[test]
    fn hybrid_rooms_gpu_renders_real_assets_cleanly() {
        let opts = crate::GpuOptions::default();
        let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
            return;
        };
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let features = crate::look::ShaderFeatures {
            hybrid_rooms: true,
            window_sunlight: true,
            ..crate::look::ShaderFeatures::NONE
        };
        crate::look::with_shader_features(features, || {
            let renderer = crate::Renderer::from_parts(&ctx, &[], &[], &[], wgpu::TextureFormat::Rgba8UnormSrgb, 1)
                .expect("Renderer with hybrid_rooms enabled");
            assert!(renderer.hybrid_rooms_live(), "HybridRoomsGpu must be active");
            let stats0 = renderer.hybrid_rooms_stats().expect("stats");
            if eo_kit::repo_root().is_some_and(|r| eo_assets::interiors::available(&r)) {
                assert!(renderer.rooms.is_hybrid, "Tier B dual atlas must load when provenance manifest exists");
                assert_eq!(stats0.kits_loaded, ARCHETYPE_COUNT as u32, "all 8 Tier A furniture GLBs must load");
            }

            let rooms = [
                PlannedRoom {
                    origin: [0.0, 0.0, -6.0],
                    right: [1.0, 0.0, 0.0],
                    into: [0.0, 0.0, -1.0],
                    up: [0.0, 1.0, 0.0],
                    rw: 3.6,
                    rh: 3.2,
                    d_safe: 3.8,
                    archetype: 0,
                    tier_b_room: 18,
                    seed: 101,
                    flip_x: false,
                    kelvin: 2900.0,
                    wall_rgb: [0.76, 0.72, 0.66],
                    floor_rgb: [0.30, 0.21, 0.13],
                    storey: 0,
                    kind: 1,
                },
                PlannedRoom {
                    origin: [6.0, 0.0, -6.0],
                    right: [1.0, 0.0, 0.0],
                    into: [0.0, 0.0, -1.0],
                    up: [0.0, 1.0, 0.0],
                    rw: 6.8,
                    rh: 3.6,
                    d_safe: 4.5,
                    archetype: 3,
                    tier_b_room: 16,
                    seed: 202,
                    flip_x: true,
                    kelvin: 3200.0,
                    wall_rgb: [0.80, 0.77, 0.72],
                    floor_rgb: [0.52, 0.49, 0.45],
                    storey: 0,
                    kind: 3,
                },
            ];
            renderer.register_hybrid_rooms(&ctx.queue, 7, &rooms, &[]);
            let stats1 = renderer.hybrid_rooms_stats().expect("stats");
            assert_eq!(stats1.resident_tiles, 1);
            assert_eq!(stats1.resident_rooms, 2);
            assert_eq!(stats1.resident_instances, 3, "1 std room + 2 bays for wide lobby");

            let color_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("hr-test-color"),
                size: wgpu::Extent3d { width: 128, height: 128, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let depth_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("hr-test-depth"),
                size: wgpu::Extent3d { width: 128, height: 128, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let color_view = color_tex.create_view(&Default::default());
            let depth_view = depth_tex.create_view(&Default::default());
            let cam = crate::camera::Camera::new(Vec3::new(0.0, 1.7, 2.0), 0.0, -0.02, 1.0);
            renderer.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            renderer.encode(&mut enc, &color_view, None, &depth_view, None);
            ctx.queue.submit([enc.finish()]);
            let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

            renderer.evict_hybrid_rooms(&ctx.queue, 7);
            let stats2 = renderer.hybrid_rooms_stats().expect("stats");
            assert_eq!(stats2.resident_tiles, 0);
            assert_eq!(stats2.resident_rooms, 0);
            assert_eq!(stats2.resident_instances, 0);
        });

        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "GPU validation error during hybrid rooms render: {err:?}");
    }
}
