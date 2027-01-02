//! the far city at run time (stage 1: neighbourhood cells; stage 2:
//! districts). The bakes are `hlod_bake.rs` and `hlod_district.rs`.
//!
//! Levels, chosen per building on the GPU (cull.wgsl `lod`; nothing per
//! building on the CPU), nearest first:
//!
//!   near      the building's own levels (kit rung 0 / rung 2, a Blender model)
//!   cell      its 256 m neighbourhood cell's merged mesh and facade atlas
//!   district  its 2,048 m district's merged mesh (flat facade colours)
//!   box       the footprint box, only while none of the others is resident
//!
//! Every switch is a band in which both sides draw with complementary
//! screen-door dither, the farther side's share growing with the distance:
//! a kit mid rung to its cell between the mid band's enter and exit radii
//! (470 / 507.6 m to the building's bounding sphere), a Blender model to its
//! cell between the JS HLOD radii (320 / 380 m), a cell to its district
//! between `far_band` (1,350 / 1,450 m). The share is continuous in distance,
//! so nothing pops whichever way the camera crosses a band, and no extra
//! hysteresis is needed. A building past the mid band is drawn by its cell
//! or its district whenever either is resident; with neither, its mid rung
//! stays drawn as long as it is resident (to the mid pack's 600 m drop), and
//! only then the box: no band of plain boxes between the mid rung and the far
//! layer once the far layer is in.
//!
//! Streaming: cells are loaded all round the camera (ground distance to the
//! cell's footprint rectangle within `load_m`, dropped past `drop_m`), nearest
//! first, on worker threads (the cache, or a bake); districts are made from
//! their cells' summaries once and stay resident. Uploads have their own
//! budget (`upload_bytes` a frame), split by buffer ranges and texture rows.

pub mod observer;

use crate::authored::AuthoredSet;
use crate::hlod_bake::{self, BakeContext, BakeOptions, BakedCell, BuildingSummary, CellSource, HlodSet, HlodVertex, PAGE};
use crate::hlod_district::{self, District, DistrictMesh};
use crate::kit::{KitSet, RangeAlloc};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Entries of the GPU cell table (cells, then districts) and of the per-cell residency words.
pub const MAX_CELLS: u32 = 8192;
/// Mip levels of an atlas page (512 down to 16 texels).
pub const PAGE_MIPS: u32 = 6;
/// Residency word bits (`Renderer::hlod_flags_buf`, one word per cell).
pub const FLAG_CELL: u32 = 1;
pub const FLAG_DISTRICT: u32 = 2;
/// Per group state bits (cull.wgsl `lod` writes them every frame).
pub const STATE_CELL: u32 = 1;
pub const STATE_DISTRICT: u32 = 2;
pub const STATE_NEAR_FADE: u32 = 4;
/// GPU cell-table entry flags.
pub const ENTRY_RESIDENT: u32 = 1;
pub const ENTRY_DISTRICT: u32 = 2;
/// A kit group's level while the far layer draws it (no rung, no box).
pub const HLOD_LEVEL: u32 = 4;
/// Object ids (the debug id target) of far-layer pixels: this | the
/// building's LOD group, so two far buildings meeting at a pixel are told
/// apart (hlod_draw.wgsl `hlod_fs_ids`). Not an object-table index.
pub const FAR_ID_BASE: u32 = 0xC000_0000;

/// How the far layer is drawn (set when it is attached; every shot's
/// manifest names it through `HlodOptions::path`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FarPath {
    /// Not attached to the renderer (yet, or the adapter lacks multi-draw-indirect-count and `--no-far-fallback`).
    NotAttached,
    /// The compacted lists (`multi_draw_indexed_indirect_count`).
    Compact,
    /// Fixed-size lists without the count (`multi_draw_indexed_indirect`; one draw for the trees).
    Fallback,
}

/// Metres the fallback's CPU frustum count grows each box by (hlod_cull.wgsl
/// tests the same boxes with the same planes in f32; the margin covers rounding).
pub const FALLBACK_MARGIN_M: f32 = 1.0;

// ---- (`--far-city`) the far height field ----
// Each `FC_TEXEL_M` square of the city holds the highest roof the far layer
// draws over it (world y, less `FC_BASE_Y`, in an R16Float texel; 0 where no
// roof is: the texture's own zero). Each district's mesh is rastered on the
// worker that loads it (its roof faces, at their texel centres, and their
// corners), merged by max on the render thread and written to the texture
// (`HlodGpu::fc_field`, group 2 binding 5) once; the districts cover the city,
// so the field is whole once they are in. hlod_draw.wgsl `fcy_*` reads it for
// the sky a far wall's or roof's canyon leaves it and the shade of the roofs
// toward the sun. The box is the far layer's cell grid (keys -41..26 by
// -30..39 at 256 m, with a cell's margin round it).

/// The field's texel, metres (an SF street is 20-30 m wall to wall in the scaled plan: five or more texels).
pub const FC_TEXEL_M: f32 = 4.0;
/// The field's north-west corner (world x, z) and its size in texels.
pub const FC_ORIGIN_M: [f32; 2] = [-10752.0, -7936.0];
pub const FC_SIZE: [u32; 2] = [4480, 4608];
/// A texel's stored value is the roof's world y less this (so the texture's zero, no roof, lies under the sea).
pub const FC_BASE_Y: f32 = -32.0;

/// One district's raster: `w` x `h` texels from texel (`x0`, `z0`), f16 bits of (top - `FC_BASE_Y`), 0 none.
pub struct FcPatch {
    pub x0: u32,
    pub z0: u32,
    pub w: u32,
    pub h: u32,
    pub data: Vec<u16>,
}

/// A far mesh's roofs into the field's texels (`FcPatch`): every face rising
/// less than 60 degrees from level fills the texels whose centres it covers with
/// its own height there, and its corners their texel, the highest kept.
pub fn fc_raster(vertices: &[HlodVertex], indices: &[u32]) -> Option<FcPatch> {
    let t = |x: f32, k: usize| (x - FC_ORIGIN_M[k]) / FC_TEXEL_M;
    let (mut mn, mut mx) = ([f32::MAX; 2], [f32::MIN; 2]);
    for v in vertices {
        mn = [mn[0].min(v.pos[0]), mn[1].min(v.pos[2])];
        mx = [mx[0].max(v.pos[0]), mx[1].max(v.pos[2])];
    }
    if mn[0] > mx[0] {
        return None;
    }
    let x0 = t(mn[0], 0).floor().clamp(0.0, FC_SIZE[0] as f32 - 1.0) as u32;
    let z0 = t(mn[1], 1).floor().clamp(0.0, FC_SIZE[1] as f32 - 1.0) as u32;
    let x1 = t(mx[0], 0).floor().clamp(0.0, FC_SIZE[0] as f32 - 1.0) as u32;
    let z1 = t(mx[1], 1).floor().clamp(0.0, FC_SIZE[1] as f32 - 1.0) as u32;
    let (w, h) = (x1 - x0 + 1, z1 - z0 + 1);
    let mut top = vec![f32::MIN; (w * h) as usize];
    let mut put = |tx: i64, tz: i64, y: f32| {
        if tx >= x0 as i64 && tz >= z0 as i64 && tx <= x1 as i64 && tz <= z1 as i64 {
            let k = ((tz - z0 as i64) * w as i64 + (tx - x0 as i64)) as usize;
            top[k] = top[k].max(y);
        }
    };
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| vertices.get(i as usize).map_or([0.0; 3], |v| v.pos));
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len < 1e-6 || ny.abs() < 0.5 * len {
            continue; // a wall (or a sliver)
        }
        for p in [a, b, c] {
            put(t(p[0], 0).floor() as i64, t(p[2], 1).floor() as i64, p[1]);
        }
        // the texel centres inside the face's plan, at the face's height there
        let det = e1[0] * e2[2] - e1[2] * e2[0];
        if det.abs() < 1e-6 {
            continue;
        }
        let (fx0, fx1) = (a[0].min(b[0]).min(c[0]), a[0].max(b[0]).max(c[0]));
        let (fz0, fz1) = (a[2].min(b[2]).min(c[2]), a[2].max(b[2]).max(c[2]));
        let (ix0, ix1) = ((t(fx0, 0) - 0.5).ceil() as i64, (t(fx1, 0) - 0.5).floor() as i64);
        let (iz0, iz1) = ((t(fz0, 1) - 0.5).ceil() as i64, (t(fz1, 1) - 0.5).floor() as i64);
        for iz in iz0..=iz1 {
            for ix in ix0..=ix1 {
                let px = FC_ORIGIN_M[0] + (ix as f32 + 0.5) * FC_TEXEL_M - a[0];
                let pz = FC_ORIGIN_M[1] + (iz as f32 + 0.5) * FC_TEXEL_M - a[2];
                let u = (px * e2[2] - pz * e2[0]) / det;
                let v = (e1[0] * pz - e1[2] * px) / det;
                if u >= -1e-4 && v >= -1e-4 && u + v <= 1.0 + 1e-4 {
                    put(ix, iz, a[1] + u * e1[1] + v * e2[1]);
                }
            }
        }
    }
    let data = top.iter().map(|&y| if y > FC_BASE_Y { crate::ambient_bake::f16_bits(y - FC_BASE_Y) } else { 0 }).collect();
    Some(FcPatch { x0, z0, w, h, data })
}

/// `fc_raster`'s patch into the field's CPU copy (the highest kept: positive f16
/// bits order as their values), and the patch's rows as merged, for the texture.
pub fn fc_merge(field: &mut [u16], p: &FcPatch) -> Vec<u8> {
    let mut rows = Vec::with_capacity((p.w * p.h * 2) as usize);
    for z in 0..p.h {
        for x in 0..p.w {
            let k = ((p.z0 + z) * FC_SIZE[0] + p.x0 + x) as usize;
            let v = p.data[(z * p.w + x) as usize];
            if let Some(f) = field.get_mut(k) {
                *f = (*f).max(v);
                rows.extend_from_slice(&f.to_le_bytes());
            } else {
                rows.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    rows
}

/// The cull's frustum test (hlod_cull.wgsl), the box grown by `margin`.
pub fn in_frustum(planes: &[[f32; 4]; 6], mn: [f32; 3], mx: [f32; 3], margin: f32) -> bool {
    planes.iter().all(|pl| {
        let v = [0, 1, 2].map(|k| if pl[k] >= 0.0 { mx[k] + margin } else { mn[k] - margin });
        pl[0] * v[0] + pl[1] * v[1] + pl[2] * v[2] + pl[3] >= 0.0
    })
}

/// `FarPath` as attached (0 not attached, 1 compact, 2 fallback).
pub static DRAW_PATH: AtomicU8 = AtomicU8::new(0);

pub fn draw_path() -> FarPath {
    match DRAW_PATH.load(Ordering::Relaxed) {
        1 => FarPath::Compact,
        2 => FarPath::Fallback,
        _ => FarPath::NotAttached,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HlodOptions {
    pub on: bool,
    /// Cells are loaded within this ground distance of the camera to their rectangle, dropped past `drop_m`.
    pub load_m: f32,
    pub drop_m: f32,
    /// The cell -> district band (camera to the building's bounding sphere).
    pub far_band: [f32; 2],
    pub districts: bool,
    /// Stage 3 (the far street lamps) and stage 4 (the distant trees).
    pub lamps: bool,
    pub trees: bool,
    pub threads: usize,
    /// GPU capacities: atlas pages (layers), vertices, indices.
    pub pages: u32,
    pub vertices: u32,
    pub indices: u32,
    pub upload_bytes: u64,
    pub bake: BakeOptions,
    /// a district wall's window rhythm by day (`--no-far-windows`) and the
    /// towers' coated glass (`--no-tower-glass`); the glass seen through by day is
    /// `bake.glass_body` (`--no-far-glass`, which turns all three off).
    pub windows: bool,
    pub tower_glass: bool,
    /// lit windows by night with each building's own activity, offices by floor and tenant (`--no-far-night`),
    /// and a tower's panes tilted panel by panel with the city reflected below the horizon (`--no-tower-panels`).
    pub night: bool,
    pub panels: bool,
    /// a lit office floor seen as an office (`--no-tower-night`, hlod_draw.wgsl
    /// `hl_tower_night`): the ceiling's glow and its fixture rows over the
    /// desks' silhouettes, tenants at their own colour and level, floors
    /// half lit for the cleaners, blinds part down; not one flat tile per window.
    pub tower_night: bool,
    /// a tall tower's crown lit at night (`--no-tower-crowns`, hlod_draw.wgsl
    /// `hl_tower_crown`): floodlit top storeys, some with an LED line at the parapet.
    pub tower_crowns: bool,
    /// How the far layer is drawn (as attached when this was read; not an option).
    pub path: FarPath,
}

const BASE_VERTICES: u32 = 4_000_000;
const CELL_INDICES: u32 = BASE_VERTICES * 3;
// A district prism shares its two rings. For n pairs there are 6n wall
// indices and up to 3(n-2) roof indices. Allow the roof share in the
// same arena. The 72 MB index buffer still fits below the vertex buffer.
const MIXED_INDICES: u32 = CELL_INDICES + BASE_VERTICES / 2 * 3;

impl Default for HlodOptions {
    fn default() -> Self {
        Self {
            on: true,
            load_m: 1500.0,
            drop_m: 1800.0,
            far_band: [1050.0, 1150.0],
            districts: true,
            lamps: true,
            trees: true,
            threads: 6,
            pages: 480,
            vertices: BASE_VERTICES,
            indices: MIXED_INDICES,
            upload_bytes: 3 << 19,
            bake: BakeOptions::default(),
            windows: true,
            tower_glass: true,
            night: true,
            panels: true,
            tower_night: true,
            tower_crowns: true,
            path: FarPath::NotAttached,
        }
    }
}

impl HlodOptions {
    /// The flags eo-app's parser lets through: (flag, takes a value).
    pub const FLAGS: [(&'static str, bool); 17] = [
        ("--no-hlod", false),
        ("--no-hlod-districts", false),
        ("--no-hlod-lamps", false),
        ("--no-hlod-trees", false),
        ("--hlod-radius", true),
        ("--hlod-texel", true),
        ("--hlod-pages", true),
        ("--hlod-threads", true),
        ("--hlod-upload-mb", true),
        ("--hlod-max-pages", true),
        ("--no-far-glass", false),
        ("--no-far-windows", false),
        ("--no-tower-glass", false),
        ("--no-far-night", false),
        ("--no-tower-panels", false),
        ("--no-tower-night", false),
        ("--no-tower-crowns", false),
    ];

    /// From the command line (see `FLAGS`).
    pub fn from_env() -> Self {
        Self::from_args(&std::env::args().collect::<Vec<_>>())
    }

    /// The launcher reports the same layer and material choices as the renderer.
    pub fn from_args(args: &[String]) -> Self {
        let mut o = Self::default();
        o.path = draw_path();
        let val = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).and_then(|s| s.parse::<f64>().ok());
        if args.iter().any(|a| a == "--no-hlod") {
            o.on = false;
        }
        if args.iter().any(|a| a == "--no-hlod-districts") {
            o.districts = false;
            o.indices = CELL_INDICES;
        }
        if args.iter().any(|a| a == "--no-hlod-lamps") {
            o.lamps = false;
        }
        if args.iter().any(|a| a == "--no-hlod-trees") {
            o.trees = false;
        }
        if args.iter().any(|a| a == "--no-far-glass") {
            o.bake.glass_body = false;
        }
        if args.iter().any(|a| a == "--no-far-windows") {
            o.windows = false;
        }
        if args.iter().any(|a| a == "--no-tower-glass") {
            o.tower_glass = false;
        }
        if args.iter().any(|a| a == "--no-far-night") {
            o.night = false;
        }
        if args.iter().any(|a| a == "--no-tower-panels") {
            o.panels = false;
        }
        if args.iter().any(|a| a == "--no-tower-night") {
            o.tower_night = false;
        }
        if args.iter().any(|a| a == "--no-tower-crowns") {
            o.tower_crowns = false;
        }
        if let Some(r) = val("--hlod-radius") {
            o.load_m = r as f32;
            o.drop_m = r as f32 + 300.0;
            o.far_band = [(r as f32 - 450.0).max(700.0), (r as f32 - 350.0).max(800.0)];
        }
        if crate::lens_detail::on() {
            // room for the cells the longest reach loads (all round the camera): measured with
            // `far_layer` in the shot records; an array texture has 2,048 layers at most.
            o.pages = 2048;
            o.vertices = 14_000_000;
            o.indices = 42_000_000;
        }
        if let Some(t) = val("--hlod-texel") {
            o.bake.texel_m = t as f32;
        }
        if let Some(p) = val("--hlod-pages") {
            o.pages = p as u32;
        }
        if let Some(p) = val("--hlod-max-pages") {
            o.bake.max_pages = (p as usize).max(1);
        }
        if let Some(t) = val("--hlod-threads") {
            o.threads = (t as usize).max(1);
        }
        if let Some(m) = val("--hlod-upload-mb") {
            o.upload_bytes = (m * 1048576.0) as u64;
        }
        o
    }
}

/// WGSL constants appended to cull.wgsl (lib.rs): whether the far layer is
/// on (off: the LOD pass is exactly what it was) and the cell -> district band.
pub fn cull_constants_wgsl() -> String {
    let o = HlodOptions::from_env();
    format!(
        "\n// hlod\nconst HLOD_ON: bool = {};\nconst HLOD_FAR_A: f32 = {:?};\nconst HLOD_FAR_B: f32 = {:?};\n",
        o.on,
        o.far_band[0],
        o.far_band[1].max(o.far_band[0] + 1.0)
    )
}

/// WGSL constants put before the far shader: the glass seen through by
/// day (the bake's `glass_body`), the district windows, the towers' coated glass.
pub fn far_constants_wgsl(o: &HlodOptions) -> String {
    let glass = o.bake.glass_body;
    format!("
const FL_GLASS: bool = {glass};
const FL_WINDOWS: bool = {};
const FL_TOWER: bool = {};
const FL_NIGHT: bool = {};
const FL_PANELS: bool = {};
const FL_TOWER_NIGHT: bool = {};
const FL_TOWER_CROWNS: bool = {};
const FL_ROOF_TOPS: bool = {};
const FL_WALL_LIFE: bool = {};
", glass && o.windows, glass && o.tower_glass, o.night, glass && o.tower_glass && o.panels, o.night && o.tower_night, o.night && o.tower_crowns, crate::far_wear::roofs(), crate::far_wear::walls()) + &crate::far_wear::crowns_wgsl() + &fc_constants_wgsl()
}

/// (`--far-city`) the height field's frame for hlod_draw.wgsl `fcy_*` (nothing without the switch: the source as before).
fn fc_constants_wgsl() -> String {
    if !crate::look::shader_features().far_city {
        return String::new();
    }
    format!(
        "const FCY_TEXEL_M: f32 = {:?};\nconst FCY_ORIGIN: vec2<f32> = vec2<f32>({:?}, {:?});\nconst FCY_SIZE: vec2<i32> = vec2<i32>({}, {});\nconst FCY_BASE_Y: f32 = {:?};\n",
        FC_TEXEL_M, FC_ORIGIN_M[0], FC_ORIGIN_M[1], FC_SIZE[0], FC_SIZE[1], FC_BASE_Y
    )
}

/// One entry of the GPU cell table (48 bytes): a cell or a district.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct GpuCell {
    pub min: [f32; 3],
    pub layer_base: u32,
    pub max: [f32; 3],
    pub flags: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    /// A district chunk: its neighbourhood cell + 1 (0: none), for the cull's skip (hlod_cull.wgsl).
    pub cell: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CullParams {
    planes: [[f32; 4]; 6],
    view_proj: [[f32; 4]; 4],
    counts: [u32; 4],
    /// The camera, and in w the cell -> district band's start (a district chunk wholly nearer, its cell resident, draws nothing).
    cam: [f32; 4],
    /// the bounded list's guards (bounds.rs): the widened frustum, and x the ring's reach, y 1 to count them, z the near sphere.
    wide: [[f32; 4]; 6],
    guard: [f32; 4],
}

// ---------------------------------------------------------------------------
// GPU side (owned by the renderer: `Renderer::attach_hlod`).
// ---------------------------------------------------------------------------

pub struct HlodInit<'a> {
    pub device: &'a wgpu::Device,
    pub draw_bgl: &'a wgpu::BindGroupLayout,
    pub main_bgl: &'a wgpu::BindGroupLayout,
    pub late_bgl: &'a wgpu::BindGroupLayout,
    /// The per-group state the LOD pass writes (`Renderer::hlod_state_buf`).
    pub state_buf: &'a wgpu::Buffer,
    /// The per-cell residency words (`Renderer::hlod_flags_buf`).
    pub flags_buf: &'a wgpu::Buffer,
    pub sample_count: u32,
    pub debug_ids: bool,
    pub opts: HlodOptions,
    /// No multi-draw-indirect-count: a fixed-size list (`draw`).
    pub fallback: bool,
}

pub struct HlodGpu {
    /// Per LOD group its building's lowest and highest drawn point (world y),
    /// for the crowns (`--tower-crowns`); written as its far meshes arrive.
    pub top_buf: wgpu::Buffer,
    pub vertex_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    pub cell_buf: wgpu::Buffer,
    pub pages: wgpu::Texture,
    params_buf: wgpu::Buffer,
    cmd_buf: wgpu::Buffer,
    count_buf: wgpu::Buffer,
    /// The list in the count emulation (no MULTI_DRAW_INDIRECT_COUNT), registered at attach.
    counted: std::sync::OnceLock<crate::counted::CountedLists>,
    cull_plain: wgpu::ComputePipeline,
    cull_hzb: wgpu::ComputePipeline,
    cull_bg: wgpu::BindGroup,
    draw_pipeline: wgpu::RenderPipeline,
    /// (the resident lab) the draw pipeline's builder, kept.
    lab_draw: Option<Box<dyn Fn() -> wgpu::RenderPipeline + Send + Sync>>,
    draw_bg: wgpu::BindGroup,
    /// (`--far-city`) the far height field (`FC_*`; none without the switch).
    pub fc_field: Option<wgpu::Texture>,
    pub vertex_capacity: u32,
    pub index_capacity: u32,
    pub page_capacity: u32,
    /// VRAM allocated: vertex, index, page array, the rest (tables, lists).
    pub bytes: [u64; 4],
    /// The cell -> district band's start (`HlodOptions::far_band`).
    far_a: f32,
    /// The frame's reach (`lens_detail`), as bits.
    reach: AtomicU32,
    /// The cull drops the district chunks the resident cells draw instead (off: tests).
    chunk_skip: AtomicBool,
    /// Without multi-draw-indirect-count: the cull still appends its commands,
    /// and the pass draws the first `live` slots (zeroed each frame) without a count.
    fallback: bool,
    /// Table entries the cull can keep (resident, with indices).
    live: AtomicU32,
    /// Each entry's box while the cull can keep it (the CPU mirror `live` counts).
    live_set: Mutex<Vec<Option<([f32; 3], [f32; 3])>>>,
    /// Of those, the ones inside this frame's frustum (a box test as the
    /// cull's, its boxes grown by `FALLBACK_MARGIN_M`): no frame has more commands.
    frame_live: AtomicU32,
    device: wgpu::Device,
}

pub const CULL_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("hlod_cull.wgsl"));
pub const DRAW_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("hlod_draw.wgsl"));

/// The far layer's draw as the pipelines compose it: `DRAW_WGSL`, and with
/// the far facades compiled in (`--far-facades`, look.rs `ShaderFeatures`)
/// the flat varying that carries an untextured wall's first corner and the
/// cell's lowest point (hlod_draw.wgsl `fb_facade`); with the far relief
/// (`--far-relief`) the varying that carries a district roof's distances to
/// its footprint's box (hlod_district.rs `roof_frame_words`, hlod_draw.wgsl
/// `fr_roof`); off, the source as before.
pub fn draw_wgsl() -> String {
    let f = crate::look::shader_features();
    let mut s = DRAW_WGSL.to_string();
    if f.far_facades {
        s = s
            .replace("    // @ff-corner-field\n", "    @location(12) @interpolate(flat) ff_corner: vec4<f32>,\n")
            .replace("    // @ff-corner-out\n", "    out.ff_corner = vec4<f32>(pos, hl_cells_d[entry].min.y);\n")
            .replace("    return vec4<f32>(in.world, in.world.y - 10.0); // @ff-corner-read\n", "    return in.ff_corner;\n");
    }
    if f.far_relief {
        // (`--far-relief`) a district roof ring's distances to its footprint's box (hlod_district.rs
        // `roof_frame_words`), in metres at the ring's step; a cell's or a wall's are never read.
        s = s
            .replace("    // @fr-roof-field\n", "    @location(13) fr_d: vec4<f32>,\n")
            .replace(
                "    // @fr-roof-out\n",
                "    out.fr_d = select(vec4<f32>(-1.0), vec4<f32>(f32(nrm & 255u), f32((nrm >> 8u) & 255u), f32((nrm >> 16u) & 255u), f32(nrm >> 24u)) * (0.25 * f32(1u << ((uvw >> 27u) & 3u))), district);\n",
            )
            .replace("    return vec4<f32>(-1.0); // @fr-roof-read\n", "    return in.fr_d;\n");
    }
    crate::look::sf_select(&s)
}

/// The pages are BC3 (set by `HlodGpu::new` from the device's features; the
/// workers compress for it).
pub static PAGES_BC: AtomicBool = AtomicBool::new(false);

/// Bytes of one atlas page with its mips (BC3: a quarter of RGBA8).
pub fn page_bytes() -> u64 {
    let rgba: u64 = (0..PAGE_MIPS).map(|m| ((PAGE as u64) >> m).pow(2) * 4).sum();
    if PAGES_BC.load(Ordering::Relaxed) { rgba / 4 } else { rgba }
}

/// Bytes of one row of a page mip as written: a pixel row, or (BC3) a row of 4 x 4 blocks.
fn page_row_bytes(mip: u32) -> u64 {
    let r = ((PAGE as u64) >> mip).max(1);
    if PAGES_BC.load(Ordering::Relaxed) { (r / 4).max(1) * 16 } else { r * 4 }
}

impl HlodGpu {
    pub fn new(i: &HlodInit) -> Self {
        let d = i.device;
        let o = &i.opts;
        let buf = |label: &str, size: u64, usage: wgpu::BufferUsages| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16).next_multiple_of(4), usage, mapped_at_creation: false });
        use wgpu::BufferUsages as U;
        let vstride = std::mem::size_of::<HlodVertex>() as u64;
        let vertex_buf = buf("hlod-vertices", o.vertices as u64 * vstride, U::VERTEX | U::COPY_DST);
        let index_buf = buf("hlod-indices", o.indices as u64 * 4, U::INDEX | U::COPY_DST);
        let cell_buf = buf("hlod-cells", MAX_CELLS as u64 * std::mem::size_of::<GpuCell>() as u64, U::STORAGE | U::COPY_DST);
        let params_buf = buf("hlod-cull-params", std::mem::size_of::<CullParams>() as u64, U::UNIFORM | U::COPY_DST);
        // COPY_DST: the count emulation, the bounded draws and the fallback (`clear`) zero its slots
        let cmd_buf = buf("hlod-draws", MAX_CELLS as u64 * 20, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        // [0] commands, [1] triangles, [2] in the frustum, [3] occluded, [4] [5] the bounded list's guards
        let count_buf = buf("hlod-counts", 32, U::STORAGE | U::INDIRECT | U::COPY_SRC | U::COPY_DST);
        let layers = o.pages.max(1);
        let bc = d.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        PAGES_BC.store(bc, Ordering::Relaxed);
        let pages = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("hlod-pages"),
            size: wgpu::Extent3d { width: PAGE as u32, height: PAGE as u32, depth_or_array_layers: layers },
            mip_level_count: PAGE_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: if bc { wgpu::TextureFormat::Bc3RgbaUnormSrgb } else { wgpu::TextureFormat::Rgba8UnormSrgb },
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hlod-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: crate::facade::aniso_clamp(8),
            ..Default::default()
        });
        // Cull: group 0 its own, group 1 the pyramid (the hzb variant).
        let cs = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let st = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hlod-cull-bgl"),
            entries: &[entry(0, cs, wgpu::BufferBindingType::Uniform), entry(1, cs, st(true)), entry(2, cs, st(false)), entry(3, cs, st(false)), entry(4, cs, st(true))],
        });
        let cull_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hlod-cull-bg"),
            layout: &cull_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cell_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: cmd_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: count_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: i.flags_buf.as_entire_binding() },
            ],
        });
        let plain_src = format!("{CULL_WGSL}\nfn hl_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return false; }}\n");
        let hzb_src = format!(
            "{CULL_WGSL}\nstruct HzbInfo {{ screen: vec4<f32> }};\n@group(1) @binding(0) var hzb: texture_2d<f32>;\n@group(1) @binding(1) var<uniform> hzb_info: HzbInfo;\n{}\nfn hl_occluded(mn: vec3<f32>, mx: vec3<f32>) -> bool {{ return hzb_occluded(mn, mx, hc.view_proj, hzb_info.screen.xy); }}\n",
            crate::occlusion::OCCLUSION_WGSL
        );
        let module = |label: &str, src: String| crate::pipeline_threads::module(&d, Some(label), &src);
        let (pm, hm) = (module("hlod_cull.wgsl", plain_src), module("hlod_cull.wgsl (hzb)", hzb_src));
        let lay_p = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hlod-cull-layout"), bind_group_layouts: &[Some(&cull_bgl)], immediate_size: 0 });
        let lay_h = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hlod-cull-hzb-layout"), bind_group_layouts: &[Some(&cull_bgl), Some(i.late_bgl)], immediate_size: 0 });
        let compute = |m: &wgpu::ShaderModule, l: &wgpu::PipelineLayout, label: &str| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(l), module: m, entry_point: Some("hlod_cull"), compilation_options: Default::default(), cache: None })
        };
        let cull_plain = compute(&pm, &lay_p, "hlod_cull");
        DRAW_PATH.store(if i.fallback { 2 } else { 1 }, Ordering::Relaxed);
        let cull_hzb = compute(&hm, &lay_h, "hlod_cull (hzb)");
        // Draw: groups 0 and 1 the city's, group 2 the far layer's.
        let vs = wgpu::ShaderStages::VERTEX;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let top_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hlod-group-top"),
            size: (i.state_buf.size() * 2).max(8),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // (`--far-city`) the far height field, binding 5 (only with the switch: the layout as before without it)
        let fc_field = crate::look::shader_features().far_city.then(|| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some("hlod-far-city-field"),
                size: wgpu::Extent3d { width: FC_SIZE[0], height: FC_SIZE[1], depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        });
        let mut draw_entries = vec![
            entry(0, vs | fs, st(true)),
            entry(1, vs, st(true)),
            entry(4, fs, st(true)),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: fs,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
                count: None,
            },
            wgpu::BindGroupLayoutEntry { binding: 3, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
        ];
        if fc_field.is_some() {
            draw_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: fs,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                count: None,
            });
        }
        let draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hlod-draw-bgl"), entries: &draw_entries });
        let page_view = pages.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let fc_view = fc_field.as_ref().map(|t| t.create_view(&Default::default()));
        let mut bg_entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: cell_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: i.state_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&page_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler) },
            wgpu::BindGroupEntry { binding: 4, resource: top_buf.as_entire_binding() },
        ];
        if let Some(v) = fc_view.as_ref() {
            bg_entries.push(wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(v) });
        }
        let draw_bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hlod-draw-bg"), layout: &draw_bgl, entries: &bg_entries });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hlod-draw-layout"), bind_group_layouts: &[Some(i.draw_bgl), Some(i.main_bgl), Some(&draw_bgl)], immediate_size: 0 });
        // (the resident lab keeps this builder to build the far layer's draw again from other shaders)
        let build_draw = {
            let (d, layout, opts, sample_count, debug_ids) = (d.clone(), layout.clone(), i.opts, i.sample_count, i.debug_ids);
            move || {
        let dm = crate::pipeline_threads::module(&d, Some("hlod_draw.wgsl"), &format!("{}\n{}{}", crate::look::city_shader_source_far(), far_constants_wgsl(&opts), draw_wgsl())); // + the switches // the far layer's city shader (lighting: the ambient plane only)
        let attrs = [
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 12, shader_location: 1 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 16, shader_location: 2 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 20, shader_location: 3 },
            wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 24, shader_location: 4 },
        ];
        let color = wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let ids = wgpu::ColorTargetState { format: crate::IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let targets_ids = [Some(color.clone()), Some(ids)];
        let targets = [Some(color)];
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hlod-draw"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &dm,
                entry_point: Some("hlod_vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout { array_stride: vstride, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &dm,
                entry_point: Some(if debug_ids { "hlod_fs_ids" } else { "hlod_fs" }),
                compilation_options: Default::default(),
                targets: if debug_ids { &targets_ids } else { &targets },
            }),
            multiview_mask: None,
            cache: None,
        })
            }
        };
        let draw_pipeline = build_draw();
        let lab_draw: Option<Box<dyn Fn() -> wgpu::RenderPipeline + Send + Sync>> = crate::lab::enabled().then(|| Box::new(build_draw) as _);
        let fc_bytes = fc_field.as_ref().map_or(0, |_| FC_SIZE[0] as u64 * FC_SIZE[1] as u64 * 2);
        let bytes = [vertex_buf.size(), index_buf.size(), page_bytes() * layers as u64, cell_buf.size() + cmd_buf.size() + count_buf.size() + params_buf.size() + fc_bytes];
        Self {
            vertex_buf,
            index_buf,
            top_buf,
            cell_buf,
            pages,
            params_buf,
            cmd_buf,
            count_buf,
            counted: std::sync::OnceLock::new(),
            cull_plain,
            cull_hzb,
            cull_bg,
            draw_pipeline,
            lab_draw,
            draw_bg,
            fc_field,
            vertex_capacity: o.vertices,
            index_capacity: o.indices,
            page_capacity: layers,
            bytes,
            far_a: o.far_band[0],
            reach: AtomicU32::new(1f32.to_bits()),
            chunk_skip: AtomicBool::new(true),
            fallback: i.fallback,
            live: AtomicU32::new(0),
            live_set: Mutex::new(vec![None; MAX_CELLS as usize]),
            frame_live: AtomicU32::new(0),
            device: d.clone(),
        }
    }

    /// (the lab) The draw pipeline built again from the shader sources in force.
    pub fn lab_draw_build(&self) -> Option<wgpu::RenderPipeline> {
        self.lab_draw.as_ref().map(|b| b())
    }

    /// (the lab) Draw with `p` from now on; returns the pipeline drawn with until now.
    pub fn lab_draw_swap(&mut self, p: wgpu::RenderPipeline) -> wgpu::RenderPipeline {
        std::mem::replace(&mut self.draw_pipeline, p)
    }

    /// The most entries the cull can draw this frame: every entry written
    /// resident (with indices) so far, plus a margin for entries written
    /// after the encode and before its submit, in whole 64s.
    pub fn resident_bound(&self) -> u32 {
        (self.live_entries() + 64).next_multiple_of(64).min(MAX_CELLS)
    }

    pub fn total_bytes(&self) -> u64 {
        self.bytes.iter().sum()
    }

    /// (`--lens-detail`) what the far bands and the cells' load distance are multiplied by.
    pub fn set_reach(&self, reach: f32) {
        self.reach.store(reach.to_bits(), Ordering::Relaxed);
    }

    pub fn reach(&self) -> f32 {
        f32::from_bits(self.reach.load(Ordering::Relaxed))
    }

    /// The frame's camera (the city pass's jittered clip matrix and its planes).
    pub fn update(&self, queue: &wgpu::Queue, view_proj: glam::Mat4, planes: [[f32; 4]; 6], eye: Vec3) {
        let p = CullParams { planes, view_proj: view_proj.to_cols_array_2d(), counts: [MAX_CELLS, 0, 0, 0], cam: [eye.x, eye.y, eye.z, if self.chunk_skip.load(Ordering::Relaxed) { self.far_a * self.reach() } else { -1.0 }], wide: [[0.0; 4]; 6], guard: [0.0; 4] };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&p));
        if self.fallback {
            // the commands the cull can append this frame: the kept entries in
            // the frustum (boxes grown, so the count is never below the GPU's).
            let set = self.live_set.lock().unwrap();
            let n = set.iter().flatten().filter(|(mn, mx)| in_frustum(&planes, *mn, *mx, FALLBACK_MARGIN_M)).count();
            self.frame_live.store(n as u32, Ordering::Relaxed);
        }
    }

    /// The bounded list's guards for this frame (after `update`): the widened
    /// frustum's planes and the ring's reach (bounds.rs).
    pub fn set_guard(&self, queue: &wgpu::Queue, wide: [[f32; 4]; 6], reach: f32) {
        let at = std::mem::offset_of!(CullParams, wide) as u64;
        let mut words = [0f32; 28];
        for (k, p) in wide.iter().enumerate() {
            words[k * 4..k * 4 + 4].copy_from_slice(p);
        }
        words[24] = reach;
        words[25] = 1.0;
        words[26] = crate::bounds::NEAR_M;
        queue.write_buffer(&self.params_buf, at, bytemuck::cast_slice(&words));
    }

    /// The cull's counters: [0] commands, [1] triangles, [2] in the frustum, [3] occluded, [4] [5] the bounded list's guards.
    pub fn counter_buffer(&self) -> &wgpu::Buffer {
        &self.count_buf
    }

    /// `bound`: the bounded list's commands, emptied before the cull appends (bounds.rs).
    pub fn clear(&self, enc: &mut wgpu::CommandEncoder, bound: Option<u32>) {
        enc.clear_buffer(&self.count_buf, 0, None);
        let live = self.frame_bound() as u64;
        if self.fallback && live > 0 {
            // The slots the cull leaves empty draw nothing (index count 0).
            enc.clear_buffer(&self.cmd_buf, 0, Some(live * 20));
        }
        if let Some(b) = bound.filter(|_| !self.fallback) {
            crate::clear_list(enc, &self.cmd_buf, 0, b, crate::DRAW_ARGS_BYTES);
        }
    }

    /// The fallback's slots this frame: the count, at most the list's length.
    fn frame_bound(&self) -> u32 {
        self.frame_live.load(Ordering::Relaxed).min(MAX_CELLS)
    }

    /// Commands the fallback draws a frame (the entries the cull can keep).
    pub fn live_entries(&self) -> u32 {
        self.live.load(Ordering::Relaxed)
    }

    /// Put the cell list (count word 0) in the count emulation.
    pub fn register_counts(&self, counts: &std::sync::Arc<crate::counted::Counts>) {
        let list = crate::counted::List { word: 0, draws: self.cmd_buf.clone(), offset: 0, stride: crate::DRAW_ARGS_BYTES, max: MAX_CELLS, floor: None };
        let _ = self.counted.set(counts.register("far-cells", &self.count_buf, vec![list]));
    }

    /// Mark whether the far-cells count-emulation entry is active this frame.
    pub fn set_counted_active(&self, active: bool) {
        if let Some(c) = self.counted.get() {
            c.set_active(active);
        }
    }

    /// Whether the cull drops the district chunks the resident cells draw
    /// instead (on; off only to prove it changes no pixel: the occlusion check).
    pub fn set_chunk_skip(&self, on: bool) {
        self.chunk_skip.store(on, Ordering::Relaxed);
    }

    /// Frustum (and, after the pyramid, occlusion) test of every resident entry.
    pub fn encode_cull(&self, pass: &mut wgpu::ComputePass<'_>, hzb: Option<&wgpu::BindGroup>) {
        match hzb {
            Some(h) => {
                pass.set_pipeline(&self.cull_hzb);
                pass.set_bind_group(0, &self.cull_bg, &[]);
                pass.set_bind_group(1, h, &[]);
            }
            None => {
                pass.set_pipeline(&self.cull_plain);
                pass.set_bind_group(0, &self.cull_bg, &[]);
            }
        }
        pass.dispatch_workgroups(MAX_CELLS.div_ceil(64), 1, 1);
    }

    /// In the city pass (its groups 0 and 1 bound): every entry the cull kept
    /// (`bound`: the bounded draws' commands, bounds.rs; None: the count
    /// emulation's bound or the indirect count).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, bound: Option<u32>) {
        observer::record_draw(self, bound);
        pass.set_pipeline(&self.draw_pipeline);
        pass.set_bind_group(2, &self.draw_bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
        if self.fallback {
            // No count on the GPU: the cull's commands are compacted to the
            // front of the list, and every slot up to this frame's bound is drawn (the rest zeroed).
            let live = self.frame_bound();
            if live > 0 {
                pass.multi_draw_indexed_indirect(&self.cmd_buf, 0, live);
            }
            return;
        }
        // (the bounded draws' `bound`, else the count emulation's when `register_counts` put the list in it)
        crate::draw_compacted(pass, bound, self.counted.get(), 0, &self.cmd_buf, 0, &self.count_buf, 0, MAX_CELLS);
    }

    /// The last frame's counters (blocking; tests and bench reports): entries
    /// drawn, triangles submitted, entries in the frustum, entries occluded.
    pub fn readback(&self, queue: &wgpu::Queue) -> [u32; 4] {
        let rb = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("hlod-count-rb"), size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.count_buf, 0, &rb, 0, 16);
        queue.submit([enc.finish()]);
        let slice = rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let Ok(view) = slice.get_mapped_range() else { return [0; 4] };
        let v: Vec<u32> = bytemuck::pod_collect_to_vec(&view);
        [v[0], v[1], v[2], v[3]]
    }

    pub fn write_entry(&self, queue: &wgpu::Queue, entry: u32, c: &GpuCell) {
        queue.write_buffer(&self.cell_buf, entry as u64 * std::mem::size_of::<GpuCell>() as u64, bytemuck::bytes_of(c));
        // the cull keeps a resident entry with indices (hlod_cull.wgsl)
        let keep = (c.flags & ENTRY_RESIDENT != 0 && c.index_count > 0).then_some((c.min, c.max));
        let mut set = self.live_set.lock().unwrap();
        if let Some(was) = set.get_mut(entry as usize) {
            match (was.is_some(), keep.is_some()) {
                (false, true) => {
                    self.live.fetch_add(1, Ordering::Relaxed);
                    // written after this frame's count: counted until the next `update`
                    self.frame_live.fetch_add(1, Ordering::Relaxed);
                }
                (true, false) => {
                    self.live.fetch_sub(1, Ordering::Relaxed);
                }
                (true, true) if *was != keep => {
                    // a kept entry with a new box: this frame's count used the
                    // old one, so count it again (an extra slot is zeroed)
                    self.frame_live.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
            *was = keep;
        }
    }
}

// ---------------------------------------------------------------------------
// Run time: requests, bakes, uploads, residency.
// ---------------------------------------------------------------------------

enum Msg {
    /// The cell without its geometry and pages (moved into upload bytes on the worker).
    Cell { entry: u32, cell: Box<BakedCell>, source: CellSource, ms: f64, counts: (u32, u32), vbytes: Vec<u8>, ibytes: Vec<u8>, mips: Vec<Vec<Vec<u8>>>, tops: Vec<(u32, [f32; 2])> },
    /// A district without its geometry (moved into upload bytes on the worker).
    District { index: usize, mesh: Box<DistrictMesh>, ms: f64, counts: (u32, u32), vbytes: Vec<u8>, ibytes: Vec<u8>, chunks: Vec<hlod_district::DistrictChunk>, tops: Vec<(u32, [f32; 2])>, field: Option<FcPatch> },
}

#[derive(Clone, Copy, Debug)]
struct Alloc {
    vertex: u32,
    vertices: u32,
    index: u32,
    indices: u32,
    page: u32,
    pages: u32,
}

enum Target {
    Vertex,
    Index,
    Page { layer: u32, mip: u32 },
}

struct HWrite {
    target: Target,
    offset: u64,
    data: Vec<u8>,
    /// Bytes of `data` already written.
    pos: usize,
}

struct Upload {
    entry: u32,
    district: Option<usize>,
    alloc: Alloc,
    /// The table entries written once its data is: the cell's, or the district's chunks.
    records: Vec<(u32, GpuCell)>,
    writes: VecDeque<HWrite>,
}

// Keep the worker's original buffers when streamed cells temporarily
// occupy a district's ranges. Only a release can make another attempt useful.
struct DistrictUpload {
    index: usize,
    counts: (u32, u32),
    vbytes: Vec<u8>,
    ibytes: Vec<u8>,
    chunks: Vec<hlod_district::DistrictChunk>,
}

enum Slot {
    Requested,
    Uploading,
    Resident(Alloc),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DState {
    Idle,
    Requested,
    Waiting,
    Uploading,
    Resident,
    Failed(&'static str, (u32, u32)),
}

#[derive(Clone, Debug, Default)]
pub struct HlodStats {
    pub cells: usize,
    pub districts: usize,
    pub resident_cells: usize,
    pub resident_districts: usize,
    pub from_cache: usize,
    pub baked: usize,
    pub evicted: usize,
    pub skipped_no_space: usize,
    pub bake_ms_sum: f64,
    pub load_ms_sum: f64,
    pub district_ms_sum: f64,
    pub bytes_uploaded: u64,
    pub max_frame_bytes: u64,
    pub resident_vertices: u64,
    pub resident_indices: u64,
    pub resident_pages: u64,
    pub district_vertices: u64,
    pub district_indices: u64,
    pub peak_vertices: u64,
    pub peak_indices: u64,
    pub peak_pages: u64,
    pub texel_m_min: f32,
    pub texel_m_max: f32,
    pub buildings_loaded: u64,
    pub fallback_buildings: u64,
    pub district_buildings: u64,
    pub first_resident_ms: Option<f64>,
    pub inputs_ready_ms: Option<f64>,
    pub districts_ready_ms: Option<f64>,
    pub key: Option<String>,
    /// The render thread's time in `update` (requests, arrivals, uploads).
    pub update_ms_max: f64,
    pub update_ms_sum: f64,
    pub updates: u64,
}

/// The optional shore material is registered after all building materials.
/// Exclude its row from the cache identity, keeping the live palette indexed
/// exactly as the GPU sees it. Landmark colours after that row keep their order.
fn building_cache_key(
    kit_key: &str,
    colours: &hlod_bake::MaterialColours,
    authored: &AuthoredSet,
    bake: &hlod_bake::BakeOptions,
) -> String {
    let building_colours = authored.materials.by_name(crate::seabed::rock_maps::NAME).map(|rock| {
        let mut palette = colours.clone();
        palette.rgb.remove(rock as usize);
        palette.glass.remove(rock as usize);
        palette
    });
    hlod_bake::inputs_key(kit_key, building_colours.as_ref().unwrap_or(colours), authored, bake)
}

#[cfg(test)]
mod building_cache_tests {
    use super::*;
    use crate::authored::GpuMaterial;

    #[test]
    fn shoreline_scan_reuses_the_city_cache_and_retains_building_colour_changes() {
        let key = |rock: bool, red: f32| {
            let mut authored = AuthoredSet::empty();
            let building = GpuMaterial { base: [red, 0.4, 0.3, 1.0], ..GpuMaterial::vertex_colour() };
            authored.materials.named("building", building);
            if rock {
                authored.materials.named(crate::seabed::rock_maps::NAME, GpuMaterial::vertex_colour());
            }
            authored.materials.named("landmark", GpuMaterial::vertex_colour());
            let palette = hlod_bake::MaterialColours::new(&authored.materials.gpu, &[]);
            building_cache_key("city", &palette, &authored, &hlod_bake::BakeOptions::default())
        };
        assert_eq!(key(false, 0.2), key(true, 0.2));
        assert_ne!(key(true, 0.2), key(true, 0.3));
    }
}

/// What the bakes read, apart from the planner's city and the material colours (which arrive later).
pub struct HlodInputs {
    pub set: Arc<HlodSet>,
    pub kit: Arc<KitSet>,
    pub authored: Arc<AuthoredSet>,
    pub city: Arc<eo_data::City>,
    pub repo_root: PathBuf,
    pub cache_dir: Option<PathBuf>,
}

type CityRx = Receiver<Result<(Arc<eo_kit::city::KitCity>, String), String>>;

pub struct HlodRuntime {
    pub set: Arc<HlodSet>,
    pub opts: HlodOptions,
    ctx_slot: Arc<Mutex<Option<Arc<BakeContext>>>>,
    means_tx: Option<std::sync::mpsc::Sender<Vec<[f32; 3]>>>,
    pending: Arc<Mutex<Vec<u32>>>,
    outbox: crate::hitch::Outbox<u32>,
    pending_districts: Arc<Mutex<Vec<usize>>>,
    camera: Arc<Mutex<Vec3>>,
    rx: Receiver<Msg>,
    stop: Arc<AtomicBool>,
    in_flight: Arc<AtomicUsize>,
    threads: Vec<std::thread::JoinHandle<()>>,
    slots: HashMap<u32, Slot>,
    vtx: RangeAlloc,
    idx: RangeAlloc,
    pgs: RangeAlloc,
    uploads: VecDeque<Upload>,
    /// CPU mirror of the per-cell residency words.
    flags: Vec<u32>,
    flags_dirty: bool,
    pub districts: Arc<Vec<District>>,
    dstate: Vec<DState>,
    waiting_districts: VecDeque<DistrictUpload>,
    district_reserved: (u32, u32),
    districts_requested: bool,
    started: Instant,
    pub stats: HlodStats,
    no_space: HashSet<u32>,
    /// each LOD group's drawn span so far (`write_group_tops`).
    group_tops: HashMap<u32, [f32; 2]>,
    /// Reused per-frame wanted cell bitmap (avoids HashSet churn over all cells).
    wanted: Vec<u8>,
    /// (`--far-city`) the height field's CPU copy (f16 bits; made with the first district's raster).
    fc_field: Option<Vec<u16>>,
}

/// Compute each building's lowest and highest drawn point in a far mesh's vertices
/// on a worker thread, sorted by LOD group so contiguous updates coalesce.
fn group_tops_of(vertices: &[HlodVertex]) -> Vec<(u32, [f32; 2])> {
    let mut span: HashMap<u32, [f32; 2]> = HashMap::new();
    for v in vertices {
        let y = v.pos[1];
        let g = v.group;
        let e = span.entry(g).or_insert([f32::MAX, f32::MIN]);
        *e = [e[0].min(y), e[1].max(y)];
    }
    let mut out: Vec<(u32, [f32; 2])> = span.into_iter().collect();
    out.sort_unstable_by_key(|(g, _)| *g);
    out
}

/// Write updated per-group `[min_y, max_y]` spans into `HlodGpu::top_buf`, skipping
/// unchanged entries and coalescing contiguous group indices into batched writes.
fn write_group_tops(queue: &wgpu::Queue, top_buf: &wgpu::Buffer, seen: &mut HashMap<u32, [f32; 2]>, tops: &[(u32, [f32; 2])]) {
    let cap = top_buf.size() / 8;
    let mut run_start = 0u32;
    let mut run: Vec<[f32; 2]> = Vec::new();
    for &(g, t) in tops {
        if (g as u64) >= cap {
            continue;
        }
        let changed = match seen.entry(g) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(t);
                Some(t)
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let prev = *o.get();
                let u = [prev[0].min(t[0]), prev[1].max(t[1])];
                if u != prev {
                    *o.get_mut() = u;
                    Some(u)
                } else {
                    None
                }
            }
        };
        if let Some(u) = changed {
            if !run.is_empty() && g == run_start + run.len() as u32 {
                run.push(u);
            } else {
                if !run.is_empty() {
                    queue.write_buffer(top_buf, run_start as u64 * 8, bytemuck::cast_slice(&run));
                    run.clear();
                }
                run_start = g;
                run.push(u);
            }
        }
    }
    if !run.is_empty() {
        queue.write_buffer(top_buf, run_start as u64 * 8, bytemuck::cast_slice(&run));
    }
}

impl HlodRuntime {
    /// Start the workers. `kit_city_rx` delivers the planner's city and its
    /// inputs key (the kit tile cache's); the kit maps' layer means come
    /// through `set_layer_means`. Nothing is baked before both are in.
    pub fn start(inp: HlodInputs, kit_city_rx: CityRx, opts: HlodOptions, camera: Vec3, started: Instant) -> Self {
        let set = inp.set.clone();
        let districts = Arc::new(if opts.districts { hlod_district::districts_of(&set) } else { vec![] });
        let ctx_slot: Arc<Mutex<Option<Arc<BakeContext>>>> = Arc::new(Mutex::new(None));
        let (means_tx, means_rx) = std::sync::mpsc::channel::<Vec<[f32; 3]>>();
        {
            let (slot, mut bake) = (ctx_slot.clone(), opts.bake);
            // The pages are baked in the GPU's format (the renderer is made first).
            bake.bc3 = PAGES_BC.load(Ordering::Relaxed);
            std::thread::spawn(move || {
                let Ok(Ok((kit_city, kit_key))) = kit_city_rx.recv() else { return };
                let Ok(means) = means_rx.recv() else { return };
                let colours = hlod_bake::MaterialColours::new(&inp.authored.materials.gpu, &means);
                // the far layer bakes the scaled city; the scale and the ground
                // plan's version are in its key (the kit key carries them too; scale 1: unchanged).
                // + the far roof features (all off: the key as before)
                let key = building_cache_key(&format!("{kit_key}{}{}", eo_data::groundscale::cache_tag(), eo_data::roof_colours::far_cache_tag()), &colours, &inp.authored, &bake);
                *slot.lock().unwrap() = Some(Arc::new(BakeContext {
                    set: inp.set,
                    kit: inp.kit,
                    kit_city,
                    authored: inp.authored,
                    city: inp.city,
                    colours: Arc::new(colours),
                    repo_root: inp.repo_root,
                    cache_dir: inp.cache_dir,
                    key,
                    opts: bake,
                }));
            });
        }
        let (tx, rx) = std::sync::mpsc::channel::<Msg>();
        let pending: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(vec![]));
        let pending_districts: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(vec![]));
        let cam = Arc::new(Mutex::new(camera));
        let stop = Arc::new(AtomicBool::new(false));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let mut threads = vec![];
        let far_city = crate::look::shader_features().far_city; // (`--far-city`) the districts' roofs into the height field
        for _ in 0..opts.threads.max(1) {
            let (tx, pending, pd, cam, stop, in_flight, slot, set, districts) =
                (tx.clone(), pending.clone(), pending_districts.clone(), cam.clone(), stop.clone(), in_flight.clone(), ctx_slot.clone(), set.clone(), districts.clone());
            threads.push(std::thread::spawn(move || {
                crate::hitch::worker_started(); // below the render thread
                while !stop.load(Ordering::Relaxed) {
                    let ctx = slot.lock().unwrap().clone();
                    let Some(ctx) = ctx else {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        continue;
                    };
                    let c = *cam.lock().unwrap();
                    // Cells nearest the camera first, then districts.
                    let cell = {
                        let mut p = pending.lock().unwrap();
                        let best = p.iter().enumerate().map(|(k, &e)| (k, set.cell_distance(e as usize, c))).min_by(|a, b| a.1.total_cmp(&b.1));
                        best.map(|(k, _)| {
                            in_flight.fetch_add(1, Ordering::SeqCst);
                            p.swap_remove(k)
                        })
                    };
                    if let Some(entry) = cell {
                        let t = Instant::now();
                        let (mut cell, source) = hlod_bake::load_or_bake(&ctx, entry);
                        // The pages come with their mips, in the GPU's format (baked so).
                        let mips = cell.pages.iter().map(|p| hlod_bake::split_levels(p, cell.bc3).into_iter().map(|l| l.to_vec()).collect()).collect();
                        let counts = (cell.vertices.len() as u32, cell.indices.len() as u32);
                        let tops = group_tops_of(&cell.vertices);
                        let vbytes = bytemuck::cast_slice(&cell.vertices).to_vec();
                        let ibytes = bytemuck::cast_slice(&cell.indices).to_vec();
                        cell.vertices = vec![];
                        cell.indices = vec![];
                        cell.pages = vec![];
                        let m = Msg::Cell { entry, cell: Box::new(cell), source, ms: t.elapsed().as_secs_f64() * 1e3, counts, vbytes, ibytes, mips, tops };
                        in_flight.fetch_sub(1, Ordering::SeqCst);
                        if tx.send(m).is_err() {
                            break;
                        }
                        continue;
                    }
                    let district = {
                        let mut p = pd.lock().unwrap();
                        let dist = |k: usize| {
                            let d = &districts[k];
                            let dx = (d.min[0] - c.x).max(0.0).max(c.x - d.max[0]);
                            let dz = (d.min[1] - c.z).max(0.0).max(c.z - d.max[1]);
                            dx * dx + dz * dz
                        };
                        let best = p.iter().enumerate().map(|(k, &d)| (k, dist(d))).min_by(|a, b| a.1.total_cmp(&b.1));
                        best.map(|(k, _)| {
                            in_flight.fetch_add(1, Ordering::SeqCst);
                            p.swap_remove(k)
                        })
                    };
                    let Some(index) = district else {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                        continue;
                    };
                    let t = Instant::now();
                    let mut mesh = hlod_district::load_or_build(&ctx, &districts[index]);
                    // One chunk per cell, so the cull drops what the resident cells draw.
                    let chunks = hlod_district::chunk_by_cell(&mut mesh, &set.group_cell, &districts[index].cells);
                    let counts = (mesh.vertices.len() as u32, mesh.indices.len() as u32);
                    let tops = group_tops_of(&mesh.vertices);
                    let field = if far_city { fc_raster(&mesh.vertices, &mesh.indices) } else { None }; // (`--far-city`) its roofs into the height field
                    let vbytes = bytemuck::cast_slice(&mesh.vertices).to_vec();
                    let ibytes = bytemuck::cast_slice(&mesh.indices).to_vec();
                    mesh.vertices = vec![];
                    mesh.indices = vec![];
                    let m = Msg::District { index, mesh: Box::new(mesh), ms: t.elapsed().as_secs_f64() * 1e3, counts, vbytes, ibytes, chunks, tops, field };
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    if tx.send(m).is_err() {
                        break;
                    }
                }
            }));
        }
        let stats = HlodStats { cells: set.cells.len(), districts: districts.len(), texel_m_min: f32::MAX, ..Default::default() };
        let nd = districts.len();
        let n_cells = set.cells.len().min(MAX_CELLS as usize);
        Self {
            set,
            opts,
            ctx_slot,
            means_tx: Some(means_tx),
            pending,
            outbox: Default::default(),
            pending_districts,
            camera: cam,
            rx,
            stop,
            in_flight,
            threads,
            slots: HashMap::new(),
            vtx: RangeAlloc::new(opts.vertices),
            idx: RangeAlloc::new(opts.indices),
            pgs: RangeAlloc::new(opts.pages),
            uploads: VecDeque::new(),
            flags: vec![0; MAX_CELLS as usize],
            flags_dirty: false,
            districts,
            dstate: vec![DState::Idle; nd],
            waiting_districts: VecDeque::new(),
            district_reserved: (0, 0),
            districts_requested: false,
            started,
            stats,
            no_space: HashSet::new(),
            group_tops: HashMap::new(),
            wanted: vec![0; n_cells],
            fc_field: None,
        }
    }

    /// The kit maps' layer means (from the kit upload, before it goes to the GPU): the material colours.
    pub fn set_layer_means(&mut self, means: Vec<[f32; 3]>) {
        if let Some(tx) = self.means_tx.take() {
            let _ = tx.send(means);
        }
    }

    pub fn wants_layer_means(&self) -> bool {
        self.means_tx.is_some()
    }

    fn ctx(&self) -> Option<Arc<BakeContext>> {
        self.ctx_slot.lock().unwrap().clone()
    }

    /// One frame: requests and evictions around the camera, arrivals into
    /// uploads, at most `upload_bytes` written, residency switched on for what
    /// finished. Per-cell work only, never per building.
    pub fn update(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, cam: Vec3) {
        let t = Instant::now();
        self.update_inner(renderer, queue, cam);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        self.stats.update_ms_max = self.stats.update_ms_max.max(ms);
        self.stats.update_ms_sum += ms;
        self.stats.updates += 1;
    }

    fn update_inner(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, cam: Vec3) {
        let Some(gpu) = renderer.hlod.get() else { return };
        crate::hitch::try_set(&self.camera, cam);
        if self.stats.inputs_ready_ms.is_none() {
            if let Some(c) = self.ctx() {
                self.stats.inputs_ready_ms = Some(self.started.elapsed().as_secs_f64() * 1e3);
                self.stats.key = Some(c.key.clone());
            }
        }
        if !self.districts_requested && self.stats.inputs_ready_ms.is_some() && !self.districts.is_empty() {
            self.districts_requested = true;
            let mut all = Vec::with_capacity(self.districts.len());
            for (k, d) in self.districts.iter().enumerate() {
                if d.entry as usize + d.cells.len() < MAX_CELLS as usize {
                    self.dstate[k] = DState::Requested;
                    all.push(k);
                } else {
                    self.dstate[k] = DState::Failed("district exceeds the GPU cell table", (0, 0));
                }
            }
            self.pending_districts.lock().unwrap().extend(all);
        }
        // Wanted: every cell within the load radius (kept to the drop radius).
        // Short-circuit `d <= load_m` and `d > drop_m` before probing `self.slots`.
        let n = self.set.cells.len().min(MAX_CELLS as usize);
        self.wanted.resize(n, 0);
        let farther = crate::lens_detail::farther(self.opts.far_band[1], gpu.reach());
        let (load_m, drop_m) = (self.opts.load_m + farther, self.opts.drop_m + farther);
        for (c, w) in self.wanted.iter_mut().enumerate() {
            let d = self.set.cell_distance(c, cam);
            *w = if d <= load_m {
                1
            } else if d <= drop_m && self.slots.contains_key(&(c as u32)) {
                2
            } else {
                0
            };
        }
        // Evict (at most 16 a frame: two flag words and a table entry each) and cancel.
        let mut restored_buildings = 0u64;
        let mut released = false;
        let gone: Vec<u32> = self.slots.keys().filter(|&&k| (k as usize) >= n || self.wanted[k as usize] == 0).copied().take(16).collect();
        for e in gone {
            match self.slots.remove(&e) {
                Some(Slot::Resident(a)) => {
                    // Not resident first; the ranges are reused only by later writes.
                    let was_covered = self.flags[e as usize] != 0;
                    self.flags[e as usize] &= !FLAG_CELL;
                    if was_covered && self.flags[e as usize] == 0 {
                        restored_buildings += self.set.cells[e as usize].buildings.len() as u64;
                    }
                    self.flags_dirty = true;
                    gpu.write_entry(queue, e, &GpuCell::zeroed());
                    self.account(a, false, false);
                    self.free(a);
                    released = true;
                    self.stats.resident_cells -= 1;
                    self.stats.evicted += 1;
                    self.no_space.clear();
                }
                Some(Slot::Uploading) => {
                    if let Some(k) = self.uploads.iter().position(|u| u.entry == e && u.district.is_none()) {
                        let u = self.uploads.remove(k).unwrap();
                        self.free(u.alloc);
                        released = true;
                    }
                }
                Some(Slot::Requested) => {
                    self.outbox.cancel(e);
                }
                None => {}
            }
        }
        if released {
            self.resume_waiting_districts();
        }
        for (c, &w) in self.wanted.iter().enumerate() {
            if w == 1 {
                let e = c as u32;
                if !self.slots.contains_key(&e) && !self.no_space.contains(&e) {
                    self.slots.insert(e, Slot::Requested);
                    self.outbox.request(e);
                }
            }
        }
        self.outbox.flush(&self.pending); // try_lock only
        // Arrivals (capped per frame so bursts of cached cells do not hitch one frame).
        const MAX_ARRIVALS_PER_FRAME: usize = 16;
        for _ in 0..MAX_ARRIVALS_PER_FRAME {
            let Ok(m) = self.rx.try_recv() else { break };
            match m {
                Msg::Cell { entry, cell, source, ms, counts, vbytes, ibytes, mips, tops } => {
                    match source {
                        CellSource::Cache => {
                            self.stats.from_cache += 1;
                            self.stats.load_ms_sum += ms;
                        }
                        CellSource::Baked => {
                            self.stats.baked += 1;
                            self.stats.bake_ms_sum += ms;
                        }
                    }
                    self.stats.buildings_loaded += cell.summaries.len() as u64;
                    self.stats.fallback_buildings += cell.stats.fallback as u64;
                    self.stats.texel_m_min = self.stats.texel_m_min.min(cell.texel_m);
                    self.stats.texel_m_max = self.stats.texel_m_max.max(cell.texel_m);
                    if !matches!(self.slots.get(&entry), Some(Slot::Requested)) {
                        crate::upload::bury(Box::new((cell, vbytes, ibytes, mips, tops)));
                        continue;
                    }
                    write_group_tops(queue, &gpu.top_buf, &mut self.group_tops, &tops); // (`--tower-crowns`) each building's drawn top
                    if let Some(u) = self.make_cell_upload(entry, counts, vbytes, ibytes, mips, (cell.min, cell.max)) {
                        self.slots.insert(entry, Slot::Uploading);
                        self.uploads.push_back(u);
                    }
                    crate::upload::bury(Box::new((cell, tops)));
                }
                Msg::District { index, mesh, ms, counts, vbytes, ibytes, chunks, tops, field } => {
                    if let (Some(p), Some(tex)) = (field.as_ref(), gpu.fc_field.as_ref()) {
                        // (`--far-city`) the district's roofs into the height field, merged with its neighbours'
                        let cpu = self.fc_field.get_or_insert_with(|| vec![0u16; FC_SIZE[0] as usize * FC_SIZE[1] as usize]);
                        let rows = fc_merge(cpu, p);
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d { x: p.x0, y: p.z0, z: 0 }, aspect: wgpu::TextureAspect::All },
                            &rows,
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(p.w * 2), rows_per_image: Some(p.h) },
                            wgpu::Extent3d { width: p.w, height: p.h, depth_or_array_layers: 1 },
                        );
                        self.stats.bytes_uploaded += rows.len() as u64;
                    }
                    self.stats.district_ms_sum += ms;
                    self.stats.district_buildings += mesh.buildings as u64;
                    write_group_tops(queue, &gpu.top_buf, &mut self.group_tops, &tops); // (`--tower-crowns`) each building's drawn top
                    self.queue_district(DistrictUpload { index, counts, vbytes, ibytes, chunks });
                    crate::upload::bury(Box::new((mesh, tops)));
                }
            }
        }
        // Uploads within the budget.
        let mut budget = self.opts.upload_bytes;
        let mut bytes = 0u64;
        while budget > 0 {
            let Some(u) = self.uploads.front_mut() else { break };
            while budget > 0 {
                let Some(w) = u.writes.front_mut() else { break };
                let take = split_len(w, budget);
                let data = &w.data[w.pos..w.pos + take];
                let at = w.offset + w.pos as u64;
                match w.target {
                    Target::Vertex => queue.write_buffer(&gpu.vertex_buf, at, data),
                    Target::Index => queue.write_buffer(&gpu.index_buf, at, data),
                    Target::Page { layer, mip } => {
                        let r = (PAGE as u32 >> mip).max(1);
                        let row = page_row_bytes(mip);
                        // A written row is a pixel row, or (BC3) a row of blocks covering four.
                        let texels = if PAGES_BC.load(Ordering::Relaxed) { 4 } else { 1 };
                        let (y0, rows) = ((at / row) as u32 * texels, (data.len() as u64 / row) as u32);
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo { texture: &gpu.pages, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: y0, z: layer }, aspect: wgpu::TextureAspect::All },
                            data,
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row as u32), rows_per_image: Some(rows) },
                            wgpu::Extent3d { width: r, height: rows * texels, depth_or_array_layers: 1 },
                        );
                    }
                }
                w.pos += take;
                budget = budget.saturating_sub(take as u64);
                bytes += take as u64;
                if w.pos >= w.data.len() {
                    let done = u.writes.pop_front().unwrap();
                    crate::upload::bury(Box::new(done.data)); // a payload is freed off this thread
                }
            }
            if !u.writes.is_empty() {
                break;
            }
            let u = self.uploads.pop_front().unwrap();
            for (e, r) in &u.records {
                gpu.write_entry(queue, *e, r);
            }
            match u.district {
                Some(k) => self.publish_district(k, u.alloc),
                None => {
                    self.flags[u.entry as usize] |= FLAG_CELL;
                    self.slots.insert(u.entry, Slot::Resident(u.alloc));
                    self.stats.resident_cells += 1;
                    self.account(u.alloc, true, false);
                    if self.stats.first_resident_ms.is_none() {
                        self.stats.first_resident_ms = Some(self.started.elapsed().as_secs_f64() * 1e3);
                    }
                }
            }
            self.flags_dirty = true;
        }
        if self.flags_dirty {
            renderer.write_hlod_flags_delta(queue, &self.flags, restored_buildings); // (+ the CPU copy the fixed-slot lists' ranges read)
            bytes += self.flags.len() as u64 * 4;
            self.flags_dirty = false;
        }
        renderer.note_streamed_bytes(bytes);
        self.stats.bytes_uploaded += bytes;
        self.stats.max_frame_bytes = self.stats.max_frame_bytes.max(bytes);
    }

    fn free(&mut self, a: Alloc) {
        self.vtx.free(a.vertex, a.vertices);
        self.idx.free(a.index, a.indices);
        self.pgs.free(a.page, a.pages);
    }

    fn resume_waiting_districts(&mut self) {
        // One attempt per blocked payload per eviction batch, before new cells take this space.
        for _ in 0..self.waiting_districts.len() {
            let district = self.waiting_districts.pop_front().unwrap();
            self.queue_district(district);
        }
    }

    fn account(&mut self, a: Alloc, add: bool, district: bool) {
        let s = &mut self.stats;
        let (v, i, p) = (a.vertices as u64, a.indices as u64, a.pages as u64);
        if district {
            s.district_vertices += v;
            s.district_indices += i;
        } else if add {
            s.resident_vertices += v;
            s.resident_indices += i;
            s.resident_pages += p;
        } else {
            s.resident_vertices -= v;
            s.resident_indices -= i;
            s.resident_pages -= p;
        }
        s.peak_vertices = s.peak_vertices.max(s.resident_vertices);
        s.peak_indices = s.peak_indices.max(s.resident_indices);
        s.peak_pages = s.peak_pages.max(s.resident_pages);
    }

    fn alloc(&mut self, nv: u32, ni: u32, np: u32) -> Option<Alloc> {
        let v = self.vtx.alloc(nv)?;
        let Some(i) = self.idx.alloc(ni) else {
            self.vtx.free(v, nv);
            return None;
        };
        let Some(p) = self.pgs.alloc(np) else {
            self.vtx.free(v, nv);
            self.idx.free(i, ni);
            return None;
        };
        Some(Alloc { vertex: v, vertices: nv, index: i, indices: ni, page: p, pages: np })
    }

    fn make_cell_upload(&mut self, entry: u32, counts: (u32, u32), vbytes: Vec<u8>, ibytes: Vec<u8>, mips: Vec<Vec<Vec<u8>>>, bounds: ([f32; 3], [f32; 3])) -> Option<Upload> {
        let (nv, ni, np) = (counts.0, counts.1, mips.len() as u32);
        let Some(alloc) = self.alloc(nv, ni, np) else {
            // Out of space: its buildings stay at their mid rung, district or box until something is evicted.
            self.slots.remove(&entry);
            self.no_space.insert(entry);
            self.stats.skipped_no_space += 1;
            return None;
        };
        let vs = std::mem::size_of::<HlodVertex>() as u64;
        let mut writes = VecDeque::new();
        writes.push_back(HWrite { target: Target::Vertex, offset: alloc.vertex as u64 * vs, data: vbytes, pos: 0 });
        writes.push_back(HWrite { target: Target::Index, offset: alloc.index as u64 * 4, data: ibytes, pos: 0 });
        for (p, levels) in mips.into_iter().enumerate() {
            for (m, data) in levels.into_iter().enumerate() {
                writes.push_back(HWrite { target: Target::Page { layer: alloc.page + p as u32, mip: m as u32 }, offset: 0, data, pos: 0 });
            }
        }
        let record = GpuCell { min: bounds.0, layer_base: alloc.page, max: bounds.1, flags: ENTRY_RESIDENT, first_index: alloc.index, index_count: ni, base_vertex: alloc.vertex as i32, cell: 0 };
        Some(Upload { entry, district: None, alloc, records: vec![(entry, record)], writes })
    }

    fn queue_district(&mut self, district: DistrictUpload) {
        let index = district.index;
        let (nv, ni) = district.counts;
        // District ranges never retire. Distinguish permanent limits from
        // temporary contention with cells, which do retire during travel.
        let (v, i) = self.district_reserved;
        if nv == 0 || ni == 0 || district.chunks.is_empty() {
            self.dstate[index] = DState::Failed("empty district mesh", district.counts);
            return;
        }
        if nv > self.vtx.capacity - v || ni > self.idx.capacity - i {
            self.dstate[index] = DState::Failed("districts exceed the shared geometry capacity", district.counts);
            return;
        }
        let Some(alloc) = self.alloc(nv, ni, 0) else {
            if (self.vtx.used == v && self.vtx.first_fit(nv).is_none())
                || (self.idx.used == i && self.idx.first_fit(ni).is_none())
            {
                self.dstate[index] = DState::Failed("no contiguous range between permanent districts", district.counts);
                return;
            }
            self.dstate[index] = DState::Waiting;
            self.waiting_districts.push_back(district);
            return;
        };
        self.district_reserved = (v + nv, i + ni);
        let DistrictUpload { vbytes, ibytes, chunks, .. } = district;
        let vs = std::mem::size_of::<HlodVertex>() as u64;
        let mut writes = VecDeque::new();
        writes.push_back(HWrite { target: Target::Vertex, offset: alloc.vertex as u64 * vs, data: vbytes, pos: 0 });
        writes.push_back(HWrite { target: Target::Index, offset: alloc.index as u64 * 4, data: ibytes, pos: 0 });
        let base = self.districts[index].entry;
        let records = chunks
            .iter()
            .map(|c| {
                let r = GpuCell { min: c.min, layer_base: 0, max: c.max, flags: ENTRY_RESIDENT | ENTRY_DISTRICT, first_index: alloc.index + c.first_index, index_count: c.index_count, base_vertex: alloc.vertex as i32, cell: c.cell.map_or(0, |k| k + 1) };
                (base + c.slot, r)
            })
            .collect();
        self.dstate[index] = DState::Uploading;
        self.uploads.push_back(Upload { entry: base, district: Some(index), alloc, records, writes });
    }

    fn publish_district(&mut self, k: usize, alloc: Alloc) {
        for &c in &self.districts[k].cells {
            if (c as usize) < self.flags.len() {
                self.flags[c as usize] |= FLAG_DISTRICT;
            }
        }
        self.dstate[k] = DState::Resident;
        self.stats.resident_districts += 1;
        self.account(alloc, true, true);
        if self.districts_resident() && self.stats.districts_ready_ms.is_none() {
            self.stats.districts_ready_ms = Some(self.started.elapsed().as_secs_f64() * 1e3);
        }
    }

    fn districts_resident(&self) -> bool {
        self.dstate.iter().all(|s| *s == DState::Resident)
    }

    fn district_issue(&self) -> Option<String> {
        if let Some((k, reason, (nv, ni))) = self.dstate.iter().enumerate().find_map(|(k, s)| match s {
            DState::Failed(reason, counts) => Some((k, reason, *counts)),
            _ => None,
        }) {
            return Some(format!("district {:?}: {reason} ({nv} vertices, {ni} indices)", self.districts[k].key));
        }
        self.waiting_districts.front().map(|d| format!(
            "district {:?} needs {} vertices and {} indices, in use {}/{} vertices and {}/{} indices",
            self.districts[d.index].key, d.counts.0, d.counts.1,
            self.vtx.used, self.vtx.capacity, self.idx.used, self.idx.capacity,
        ))
    }

    /// Every cell wanted around the camera resident and every district built
    /// and resident (nothing requested, baking or uploading).
    pub fn settled(&self) -> bool {
        if self.ctx().is_none() {
            return false;
        }
        self.outbox.is_empty()
            && self.pending.lock().unwrap().is_empty()
            && self.pending_districts.lock().unwrap().is_empty()
            && self.in_flight.load(Ordering::SeqCst) == 0
            && self.uploads.is_empty()
            && self.slots.values().all(|s| matches!(s, Slot::Resident(_)))
            && (self.districts.is_empty() || self.districts_requested)
            && self.districts_resident()
    }

    /// Arrived cells or districts are still being written to the GPU (a slice an `update`).
    pub fn uploading(&self) -> bool {
        !self.uploads.is_empty()
    }

    /// Why `settled` is false (for a settle that timed out).
    pub fn unsettled(&self) -> String {
        let count = |s: DState| self.dstate.iter().filter(|&&d| d == s).count();
        format!(
            "far layer: inputs {}, cells pending {}, districts pending {}, in flight {}, uploads {}, cells wanted {} resident {}, districts resident {} of {} (requested {}; idle {}, queued {}, uploading {}, waiting for space {}, failed {}){}",
            self.ctx().is_some(),
            self.pending.lock().unwrap().len(),
            self.pending_districts.lock().unwrap().len(),
            self.in_flight.load(Ordering::SeqCst),
            self.uploads.len(),
            self.slots.len(),
            self.stats.resident_cells,
            self.stats.resident_districts,
            self.districts.len(),
            self.districts_requested,
            count(DState::Idle),
            count(DState::Requested),
            count(DState::Uploading),
            count(DState::Waiting),
            self.dstate.iter().filter(|s| matches!(s, DState::Failed(..))).count(),
            self.district_issue().map(|s| format!(", {s}")).unwrap_or_default(),
        )
    }

    /// the bake's inputs once they are in (the far-colour diagnosis reads them).
    pub fn bake_context(&self) -> Option<Arc<BakeContext>> {
        self.ctx_slot.lock().ok()?.clone()
    }

    pub fn stats_json(&self) -> serde_json::Value {
        let s = &self.stats;
        let o = &self.opts;
        let vs = std::mem::size_of::<HlodVertex>() as u64;
        // (in parts: one `json!` this size passes the macro's recursion limit)
        let memory = serde_json::json!({
            "resident_cells_memory": { "vertices": s.resident_vertices, "triangles": s.resident_indices / 3, "pages": s.resident_pages,
                "vertex_bytes": s.resident_vertices * vs, "index_bytes": s.resident_indices * 4, "page_bytes": s.resident_pages * page_bytes() },
            "peak_cells_memory": { "vertex_bytes": s.peak_vertices * vs, "index_bytes": s.peak_indices * 4, "page_bytes": s.peak_pages * page_bytes(), "pages": s.peak_pages },
            "districts_memory": { "vertices": s.district_vertices, "triangles": s.district_indices / 3, "vertex_bytes": s.district_vertices * vs, "index_bytes": s.district_indices * 4 },
            "capacity": { "vertices": o.vertices, "indices": o.indices, "pages": o.pages },
        });
        let set = serde_json::json!({ "covered": self.set.covered, "kit": self.set.by_source[0], "blender": self.set.by_source[1], "code_built": self.set.by_source[2],
            "skipped_claimed_by_landmarks": self.set.skipped_claimed, "skipped_degenerate": self.set.skipped_degenerate, "unmatched_plain": self.set.unmatched_plain });
        let far_look = serde_json::json!({ "glass_body": o.bake.glass_body, "windows": o.windows, "tower_glass": o.tower_glass, "night": o.night, "panels": o.panels }); // night, panels
        let bake = serde_json::json!({ "texel_m": o.bake.texel_m, "max_pages_per_cell": o.bake.max_pages, "party_wall_texel_scale": o.bake.party_scale, "page": PAGE, "pad": hlod_bake::PAD, "mips": PAGE_MIPS, "pages_bc3": PAGES_BC.load(Ordering::Relaxed) });
        let mut v = serde_json::json!({
            "on": o.on,
            "cell_m": hlod_bake::CELL_M,
            "district_m": hlod_bake::CELL_M * hlod_district::DISTRICT_CELLS as f64,
            "cells": s.cells, "districts": s.districts,
            "load_drop_m": [o.load_m, o.drop_m],
            "cell_to_district_band_m": o.far_band,
            "resident_cells": s.resident_cells, "resident_districts": s.resident_districts, "wanted_cells": self.slots.len(),
            "cells_from_cache": s.from_cache, "cells_baked": s.baked, "cells_evicted": s.evicted, "cells_skipped_no_space": s.skipped_no_space,
            "cell_bake_ms_sum": s.bake_ms_sum, "cell_cache_load_ms_sum": s.load_ms_sum, "district_ms_sum": s.district_ms_sum,
            "buildings_in_loaded_cells": s.buildings_loaded, "fallback_buildings": s.fallback_buildings, "district_buildings": s.district_buildings,
            "texel_m_min_max": [if s.texel_m_min == f32::MAX { 0.0 } else { s.texel_m_min }, s.texel_m_max],
            "bytes_uploaded": s.bytes_uploaded, "max_frame_bytes": s.max_frame_bytes, "upload_budget_bytes": o.upload_bytes,
            "first_cell_resident_ms": s.first_resident_ms, "inputs_ready_ms": s.inputs_ready_ms, "districts_ready_ms": s.districts_ready_ms,
            "render_thread_update_ms": { "max": s.update_ms_max, "mean": if s.updates > 0 { s.update_ms_sum / s.updates as f64 } else { 0.0 }, "frames": s.updates },
            "cache_key": s.key,
        });
        if let (Some(m), serde_json::Value::Object(mem)) = (v.as_object_mut(), memory) {
            m.extend(mem);
            m.insert("bake_options".into(), bake);
            m.insert("set".into(), set);
            m.insert("far_look".into(), far_look);
            m.insert("district_issue".into(), serde_json::json!(self.district_issue()));
        }
        v
    }
}

/// How much of a write fits in `budget` (whole rows of a texture mip, 4-byte multiples of a buffer).
fn split_len(w: &HWrite, budget: u64) -> usize {
    let len = w.data.len() - w.pos;
    match w.target {
        Target::Page { mip, .. } => {
            let row = page_row_bytes(mip);
            let rows = (budget / row).max(1);
            ((rows * row) as usize).min(len)
        }
        _ => ((budget.max(4) / 4 * 4) as usize).min(len),
    }
}

impl Drop for HlodRuntime {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

/// The far layer's summaries per building (tests).
pub fn summaries_of(cells: &[BakedCell]) -> Vec<BuildingSummary> {
    cells.iter().flat_map(|c| c.summaries.iter().copied()).collect()
}
// the far night windows' hash and lit decision (hlod_draw.wgsl
// `hl_u`, `hl_h3`, `hl_night_windows`), mirrored for the tests.
pub const NIGHT_SEG_LIT: f32 = 0.7;
pub const NIGHT_LIT_IN_SEG: f32 = 0.88;
pub const NIGHT_SCATTER: f32 = 0.03;

pub fn night_u(x: u32) -> u32 {
    let s = x.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}

pub fn night_hash3(a: u32, b: i32, c: u32) -> f32 {
    (night_u(a ^ night_u((b as u32) ^ night_u(c))) >> 8) as f32 / 16777216.0
}

/// A tower's chance that a floor is lit: the room drive's office share times the tower's own activity.
pub fn night_floor_chance(group: u32, office: f32) -> f32 {
    let hb = night_hash3(group, 0, 11);
    (office / 0.7 * 2.6 * hb * hb).clamp(0.0, 0.92)
}

/// One tower window by night (face: the heading in eighths; floor; along: metres along the wall; bay in metres).
pub fn night_tower_window(group: u32, face: u32, office: f32, floor: i32, along: f32, bay: f32) -> bool {
    let p_floor = night_floor_chance(group, office);
    let floor_lit = night_hash3(group, floor, 1) < p_floor;
    let seg_len = 6.0 + 12.0 * night_hash3(group, floor, 2);
    let seg = (along / seg_len + night_hash3(group, floor, 3)).floor() as i32;
    let gf = group ^ (face << 24);
    let seg_lit = night_hash3(gf, floor.wrapping_mul(131).wrapping_add(seg), 4) < NIGHT_SEG_LIT;
    let cell = (along / bay).floor() as i32;
    let wh = night_hash3(gf, floor.wrapping_mul(977).wrapping_add(cell), 5);
    if floor_lit { seg_lit && wh < NIGHT_LIT_IN_SEG } else { wh < NIGHT_SCATTER }
}

/// What the far shader fades a tower to once its storeys are under a pixel.
pub fn night_tower_mean(group: u32, office: f32) -> f32 {
    let p = night_floor_chance(group, office);
    p * NIGHT_SEG_LIT * NIGHT_LIT_IN_SEG + (1.0 - p) * NIGHT_SCATTER
}

#[cfg(test)]
mod district_residency_tests {
    use super::*;

    // No workers or GPU. Exercise the same range reservations and upload
    // records as an arrival on the streaming thread.
    fn stream(opts: HlodOptions) -> HlodRuntime {
        let set = HlodSet {
            cells: vec![], cell_of_key: HashMap::new(), group_cell: vec![],
            extra_groups: vec![], extra_group_base: 0, covered: 0, by_source: [0; 3],
            skipped_claimed: 0, skipped_degenerate: 0, unmatched_plain: 0,
        };
        let district = District { key: (1, 2), cells: vec![0], entry: 1, min: [0.; 2], max: [1.; 2] };
        HlodRuntime {
            set: Arc::new(set), opts,
            ctx_slot: Default::default(), means_tx: None, pending: Default::default(),
            outbox: Default::default(), pending_districts: Default::default(),
            camera: Default::default(), rx: std::sync::mpsc::channel().1,
            stop: Default::default(), in_flight: Default::default(), threads: vec![],
            slots: HashMap::new(), vtx: RangeAlloc::new(opts.vertices),
            idx: RangeAlloc::new(opts.indices), pgs: RangeAlloc::new(opts.pages),
            uploads: VecDeque::new(), flags: vec![0; 3], flags_dirty: false,
            districts: Arc::new(vec![district]), dstate: vec![DState::Requested],
            waiting_districts: VecDeque::new(), district_reserved: (0, 0),
            districts_requested: true, started: Instant::now(), stats: Default::default(),
            no_space: HashSet::new(), group_tops: HashMap::new(), wanted: vec![], fc_field: None,
        }
    }

    fn prism() -> DistrictUpload {
        DistrictUpload {
            index: 0, counts: (8, 30),
            vbytes: vec![0; 8 * std::mem::size_of::<HlodVertex>()],
            ibytes: vec![7; 30 * 4],
            chunks: vec![hlod_district::DistrictChunk {
                slot: 0, cell: Some(0), first_index: 0, index_count: 30,
                min: [0.; 3], max: [1.; 3],
            }],
        }
    }

    #[test]
    fn far_districts_share_the_arena_with_the_complete_cell_set() {
        let opts = HlodOptions::default();
        let cells_only = HlodOptions::from_args(&["--no-hlod-districts".into()]);
        assert!(!cells_only.districts);
        assert_eq!(cells_only.indices, cells_only.vertices * 3);
        // The 128-cell capture plus all 40 district meshes. Both orders
        // must fit even when every visible cell arrives first.
        let cells = (1_594_784, 4_151_496, 288);
        let districts = (2_196_079, 7_918_296, 0);
        for order in [[cells, districts], [districts, cells]] {
            let mut h = stream(opts);
            for (v, i, p) in order {
                assert!(h.alloc(v, i, p).is_some());
            }
            assert_eq!(h.idx.used, cells.1 + districts.1);
            assert_eq!(h.vtx.used, cells.0 + districts.0);
        }
        assert!(opts.indices as usize * 4 <= opts.vertices as usize * std::mem::size_of::<HlodVertex>());
    }

    #[test]
    fn far_district_waits_for_a_release_without_losing_the_upload_or_publishing_early() {
        let mut h = stream(HlodOptions { vertices: 24, indices: 48, ..Default::default() });
        let first = h.alloc(3, 3, 1).unwrap();
        let last = h.alloc(8, 30, 1).unwrap();
        h.queue_district(prism());
        assert_eq!(h.dstate, [DState::Waiting]);
        assert_eq!((h.vtx.used, h.idx.used), (11, 33));
        assert!(h.uploads.is_empty() && !h.districts_resident());
        h.free(first);
        h.resume_waiting_districts();
        assert_eq!(h.waiting_districts.len(), 1);
        assert!(!h.districts_resident());
        h.free(last);
        h.resume_waiting_districts();
        assert!(h.waiting_districts.is_empty());
        assert_eq!(h.dstate, [DState::Uploading]);
        assert_eq!(h.uploads.len(), 1);
        assert_eq!(h.flags[0], 0);
        assert!(h.stats.districts_ready_ms.is_none() && !h.districts_resident());
        let upload = h.uploads.pop_front().unwrap();
        assert_eq!(upload.writes[1].data, vec![7; 120]);
        assert_eq!(upload.records[0].0, 1);
        assert_eq!(upload.records[0].1.index_count, 30);
        h.publish_district(upload.district.unwrap(), upload.alloc);
        assert!(h.districts_resident() && h.stats.districts_ready_ms.is_some());
        assert_eq!(h.flags[0], FLAG_DISTRICT);
        assert_eq!((h.stats.resident_districts, h.stats.district_indices), (1, 30));
    }

    #[test]
    fn far_district_does_not_wait_for_an_impossible_contiguous_range() {
        let mut h = stream(HlodOptions { vertices: 16, indices: 60, ..Default::default() });
        let cell = h.alloc(4, 15, 1).unwrap();
        let district = h.alloc(8, 30, 0).unwrap();
        h.district_reserved = (district.vertices, district.indices);
        h.queue_district(prism());
        assert_eq!(h.dstate, [DState::Waiting]);
        h.free(cell);
        h.resume_waiting_districts();
        assert!(h.waiting_districts.is_empty() && h.uploads.is_empty());
        assert!(h.unsettled().contains("no contiguous range"));
        assert!(!h.districts_resident());
    }

    #[test]
    fn far_district_too_large_is_reported_and_never_counted_as_resident() {
        let mut h = stream(HlodOptions { indices: 27, ..Default::default() });
        h.queue_district(prism());
        assert!(h.waiting_districts.is_empty() && h.uploads.is_empty());
        assert!(h.unsettled().contains("exceed the shared geometry capacity"));
        assert!(h.stats_json()["district_issue"].as_str().unwrap().contains("8 vertices, 30 indices"));
        assert!(!h.districts_resident() && h.stats.districts_ready_ms.is_none());
        assert_eq!((h.vtx.used, h.idx.used, h.flags[0]), (0, 0, 0));
    }
}

#[cfg(test)]
mod towers2_tests {
    use super::*;

    fn office_at(hour: f64) -> f32 {
        crate::rooms::drive(-20.0, hour).1[0]
    }

    /// Lit windows of one tower face: 40 floors of 60 bays of 1.5 m.
    fn tower_share(g: u32, office: f32) -> (f32, Vec<f32>) {
        let mut floors = vec![];
        for fl in 0..40 {
            let lit = (0..60).filter(|&c| night_tower_window(g, 2, office, fl, c as f32 * 1.5 + 0.75, 1.5)).count();
            floors.push(lit as f32 / 60.0);
        }
        (floors.iter().sum::<f32>() / 40.0, floors)
    }

    #[test]
    fn a_minority_of_downtown_windows_are_lit_at_nine_and_towers_differ() {
        let office = office_at(21.0);
        assert!(office > 0.15 && office < 0.35, "office share {office}");
        let shares: Vec<f32> = (0..400u32).map(|g| tower_share(g * 7919 + 13, office).0).collect();
        let mean = shares.iter().sum::<f32>() / shares.len() as f32;
        let dark = shares.iter().filter(|&&s| s < 0.1).count() as f32 / shares.len() as f32;
        let busy = shares.iter().cloned().fold(0.0, f32::max);
        assert!(mean > 0.08 && mean < 0.3, "mean lit share {mean}");
        assert!(dark > 0.25, "towers mostly dark {dark}");
        assert!(busy > 0.4, "the busiest tower {busy}");
        // Late at night fewer, at dusk more.
        let late: f32 = (0..400u32).map(|g| tower_share(g * 7919 + 13, office_at(1.0)).0).sum::<f32>() / 400.0;
        let dusk: f32 = (0..400u32).map(|g| tower_share(g * 7919 + 13, office_at(18.5)).0).sum::<f32>() / 400.0;
        assert!(late < mean && mean < dusk, "{late} {mean} {dusk}");
    }

    #[test]
    fn lit_windows_cluster_by_floor() {
        let office = office_at(21.0);
        let (mut in_lit_floors, mut all) = (0.0, 0.0);
        for g in 0..300u32 {
            for f in tower_share(g * 104729 + 1, office).1 {
                all += f;
                if f >= 0.3 {
                    in_lit_floors += f;
                }
            }
        }
        assert!(in_lit_floors / all > 0.75, "share of lit windows on lit floors {}", in_lit_floors / all);
    }

    #[test]
    fn the_far_mean_is_the_mean_of_the_windows() {
        // The shader fades to night_tower_mean under a pixel: it must be what the windows average to.
        let office = office_at(21.0);
        let (mut got, mut want) = (0.0, 0.0);
        for g in 0..600u32 {
            got += tower_share(g * 31 + 5, office).0;
            want += night_tower_mean(g * 31 + 5, office);
        }
        let (got, want) = (got / 600.0, want / 600.0);
        assert!((got - want).abs() < 0.015, "windows {got} against the mean {want}");
    }

    #[test]
    fn the_hash_is_uniform() {
        let n = 100_000;
        let mut bins = [0u32; 10];
        for i in 0..n {
            bins[(night_hash3(i as u32 * 3 + 1, (i % 97) as i32 - 40, 5) * 10.0) as usize] += 1;
        }
        for b in bins {
            assert!((b as f32 / n as f32 - 0.1).abs() < 0.01, "{bins:?}");
        }
    }
}

#[cfg(test)]
mod far_city_tests {
    use super::*;
    use crate::look::{self, ShaderFeatures};
    use wgpu::naga;

    fn vtx(x: f32, y: f32, z: f32) -> HlodVertex {
        HlodVertex { pos: [x, y, z], normal: 0, uv: 0, color: 0, group: 0 }
    }

    /// A 20 x 12 m box from y 10 to 22 at (100, 200): its walls, and its roof as two triangles.
    fn block() -> (Vec<HlodVertex>, Vec<u32>) {
        let (x0, x1, z0, z1, y0, y1) = (100.0, 120.0, 200.0, 212.0, 10.0, 22.0);
        let v = vec![vtx(x0, y1, z0), vtx(x1, y1, z0), vtx(x1, y1, z1), vtx(x0, y1, z1), vtx(x0, y0, z0), vtx(x1, y0, z0)];
        // roof (two faces), and one wall (two faces) that must not raster
        (v, vec![0, 1, 2, 0, 2, 3, 0, 4, 5, 0, 5, 1])
    }

    fn at(p: &FcPatch, x: f32, z: f32) -> f32 {
        let tx = ((x - FC_ORIGIN_M[0]) / FC_TEXEL_M).floor() as u32 - p.x0;
        let tz = ((z - FC_ORIGIN_M[1]) / FC_TEXEL_M).floor() as u32 - p.z0;
        let b = p.data[(tz * p.w + tx) as usize];
        if b == 0 { f32::NEG_INFINITY } else { crate::ambient_bake::f16_value(b) + FC_BASE_Y }
    }

    #[test]
    fn a_roof_rasters_at_its_height_and_a_wall_does_not() {
        let (v, i) = block();
        let p = fc_raster(&v, &i).expect("a patch");
        assert!((at(&p, 110.0, 206.0) - 22.0).abs() < 0.1, "the roof's middle {}", at(&p, 110.0, 206.0));
        assert!((at(&p, 102.0, 210.0) - 22.0).abs() < 0.1, "near its corner {}", at(&p, 102.0, 210.0));
        // the patch spans the box's plan only; every texel in it whose centre is in the roof is the roof
        let inside = p.data.iter().filter(|&&b| b != 0).count();
        assert!(inside >= 15 && inside as u32 <= p.w * p.h, "{inside} of {}", p.w * p.h);
        // a wall alone rasters nothing but its own corners (none: a wall is never a roof)
        let wall = fc_raster(&v, &i[6..]).expect("a patch");
        assert!(wall.data.iter().all(|&b| b == 0), "a wall is not a roof");
    }

    #[test]
    fn the_merge_keeps_the_highest_roof() {
        let (v, i) = block();
        let p = fc_raster(&v, &i).unwrap();
        let mut field = vec![0u16; FC_SIZE[0] as usize * FC_SIZE[1] as usize];
        let k = (p.z0 * FC_SIZE[0] + p.x0) as usize;
        field[k] = crate::ambient_bake::f16_bits(60.0 - FC_BASE_Y);
        let rows = fc_merge(&mut field, &p);
        assert_eq!(rows.len() as u32, p.w * p.h * 2);
        assert!((crate::ambient_bake::f16_value(field[k]) + FC_BASE_Y - 60.0).abs() < 0.1, "a taller neighbour's texel kept");
        let mid = (((206.0 - FC_ORIGIN_M[1]) / FC_TEXEL_M) as u32 * FC_SIZE[0] + ((110.0 - FC_ORIGIN_M[0]) / FC_TEXEL_M) as u32) as usize;
        assert!((crate::ambient_bake::f16_value(field[mid]) + FC_BASE_Y - 22.0).abs() < 0.1);
    }

    #[test]
    fn the_field_covers_the_far_cell_grid() {
        // the cell keys the far layer has (-41..26 by -30..39 at 256 m) lie inside the field
        let (x0, z0) = (FC_ORIGIN_M[0], FC_ORIGIN_M[1]);
        let (x1, z1) = (x0 + FC_SIZE[0] as f32 * FC_TEXEL_M, z0 + FC_SIZE[1] as f32 * FC_TEXEL_M);
        assert!(x0 <= -41.0 * 256.0 && x1 >= 27.0 * 256.0 && z0 <= -30.0 * 256.0 && z1 >= 40.0 * 256.0);
        assert!(FC_SIZE[0] <= 8192 && FC_SIZE[1] <= 8192, "within the default texture limit");
    }

    fn validate(label: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    }

    fn far_draw() -> String {
        format!("{}\n{}{}", look::city_shader_source_far(), far_constants_wgsl(&HlodOptions::from_env()), draw_wgsl())
    }

    #[test]
    fn the_far_draw_composes_with_the_switch_and_is_as_before_without_it() {
        let play = ShaderFeatures { aaa_buildings: look::AAA_ALL, window_depth: true, ..ShaderFeatures::ALL };
        let off = look::with_shader_features(play, far_draw);
        assert!(!off.contains("fn fcy_") && !off.contains("fcy_field") && !off.contains("const FCY_"), "off: no far-city code");
        let on = look::with_shader_features(ShaderFeatures { far_city: true, ..play }, far_draw);
        assert!(on.contains("fn fcy_sun(") && on.contains("@binding(5) var fcy_field") && on.contains("const FCY_TEXEL_M"));
        validate("far draw, far city", &on);
        validate("far draw, far city, plain", &look::with_shader_features(ShaderFeatures { far_city: true, ..ShaderFeatures::NONE }, far_draw));
        // the near city's shader takes the hook only with the switch
        let near_off = look::with_shader_features(play, look::city_shader_source);
        assert!(!near_off.contains("SF_FAR_CITY)"), "off: the key's hook as before");
        let near_on = look::with_shader_features(ShaderFeatures { far_city: true, ..play }, look::city_shader_source);
        assert!(near_on.contains("|| SF_FAR_CITY)"));
        validate("city, far city", &near_on);
    }

    /// (`--pane-grid`) every glass path on one pane model: the far layer's draw, the city (kit,
    /// authored and landmark panes, the far box) and its blended glass compose and validate with
    /// it, alone and with `--window-glass` and `--far-filter`; off, every source is the text of a
    /// feature set that never heard of it; on, no pane tilts more than the shared model's.
    #[test]
    fn the_pane_grid_composes_and_is_as_before_without_it() {
        let play = ShaderFeatures { aaa_buildings: look::AAA_ALL, window_depth: true, far_filter: true, ..ShaderFeatures::ALL };
        let sources: [(&str, fn() -> String); 4] = [
            ("far draw", far_draw),
            ("city", look::city_shader_source),
            ("city, far layer", look::city_shader_source_far),
            ("city, blend", look::city_shader_source_blend),
        ];
        for (label, src) in sources {
            let base = look::with_shader_features(play, src);
            let off = look::with_shader_features(ShaderFeatures { pane_grid: false, ..play }, src);
            assert_eq!(base, off, "{label}: off, the source as before");
            let on = look::with_shader_features(ShaderFeatures { pane_grid: true, ..play }, src);
            assert_ne!(on, off, "{label}: the switch's code is in");
            validate(&format!("{label}, pane grid"), &on);
            validate(&format!("{label}, pane grid + window glass"), &look::with_shader_features(ShaderFeatures { pane_grid: true, window_glass: true, ..play }, src));
            validate(&format!("{label}, pane grid, plain"), &look::with_shader_features(ShaderFeatures { pane_grid: true, ..ShaderFeatures::NONE }, src));
        }
        let city = look::with_shader_features(ShaderFeatures { pane_grid: true, ..play }, look::city_shader_source);
        assert!(city.contains("fn rm_authored_pane(") && city.contains("rm_authored_pane_slope(world, tf, ob.lod_group, fw)"), "the authored panes on their own storeys and bays");
        assert!(city.contains("const FB_PANE_JIT: f32 = 2.0 * GLASS_PANE_TILT;") && !city.contains("const FB_PANE_JIT: f32 = 0.044;"));
        assert!(city.contains("const LM_PANE_TILT_HI: f32 = GLASS_PANE_TILT;") && !city.contains("const LM_PANE_TILT_HI: f32 = 0.022;"));
        let far = look::with_shader_features(ShaderFeatures { pane_grid: true, ..play }, far_draw);
        assert!(far.contains("const HL_PANEL_TILT: f32 = 2.0 * GLASS_PANE_TILT;") && !far.contains("const HL_PANEL_TILT: f32 = 0.025;"));
        // Aligned tilt, bow and wave can exceed the budget even along one axis.
        // Check the shader's bound on the complete two-axis normal perturbation.
        let constant = |key: &str| -> f64 {
            let prefix = format!("const {key}: f32 = ");
            city.lines().find_map(|s| s.strip_prefix(&prefix)).unwrap().trim_end_matches(';').parse().unwrap()
        };
        let (tilt, bow, wave) = (constant("GLASS_PANE_TILT"), constant("GLASS_PANE_BOW"), constant("GLASS_WAVE_SLOPE"));
        let corner = tilt + bow * (1.0 - 0.45) + wave;
        let edge = tilt + bow + wave;
        let worst = constant("GLASS_MAX_SLOPE");
        assert!(worst > tilt && worst < corner && worst < edge);
        assert!(city.contains("GLASS_MAX_SLOPE / max(GLASS_MAX_SLOPE, length(slope))"));
        assert!(worst.to_degrees() < 0.25 && 0.022_f64.to_degrees() > 1.2, "{}", worst.to_degrees());
    }

    /// (`--far-filter`) the far glass's lost pane tilt as roughness: in the far layer's draw and
    /// the far box (the city shader) with the switch, validating; off, every source is the text
    /// of a feature set that never heard of it.
    #[test]
    fn the_far_filter_composes_and_is_as_before_without_it() {
        let play = ShaderFeatures { aaa_buildings: look::AAA_ALL, window_depth: true, ..ShaderFeatures::ALL };
        let sources: [(&str, fn() -> String); 3] = [("far draw", far_draw), ("city", look::city_shader_source), ("city, far layer", look::city_shader_source_far)];
        for (label, src) in sources {
            let base = look::with_shader_features(play, src);
            let off = look::with_shader_features(ShaderFeatures { far_filter: false, far_haze: true, ..play }, src);
            assert_eq!(base, off, "{label}: off, the source as before");
            let on = look::with_shader_features(ShaderFeatures { far_filter: true, ..play }, src);
            assert_ne!(on, off, "{label}: the switch's code is in");
            validate(&format!("{label}, far filter"), &on);
        }
        validate("far draw, far filter, plain", &look::with_shader_features(ShaderFeatures { far_filter: true, ..ShaderFeatures::NONE }, far_draw));
        let on = look::with_shader_features(ShaderFeatures { far_filter: true, ..play }, far_draw);
        assert!(on.contains("let a2_hl =") && !on.contains("aaa_glass_rough = mix(0.018, 0.044, smoothstep"));
        let city = look::with_shader_features(ShaderFeatures { far_filter: true, ..play }, look::city_shader_source);
        assert!(city.contains("let a2_fb =") && !city.contains("aaa_glass_rough = mix(0.018, 0.044, a);"));
        // the tilt's variance is the uniform's width^2 / 12 a slope axis: at the far end (the
        // panes gone under a pixel) a face's roughness rises from 0.044 to the panes' spread
        let rough = |r0: f64, var: f64| (r0.powi(4) + var).powf(0.25);
        let far_box = rough(0.044, 2.0 * 0.044 * 0.044 / 12.0);
        let curtain = rough(0.044, 2.0 * 0.044 * 0.044 / 12.0 + (0.035 * 0.035 + 0.03 * 0.03) / 12.0);
        let cell = rough(0.044, (0.044 * 0.044 + 0.036 * 0.036) / 12.0);
        assert!((0.12..0.15).contains(&far_box) && (0.14..0.17).contains(&curtain) && curtain > far_box && (0.12..0.14).contains(&cell), "{far_box} {curtain} {cell}");
        // and a near pane keeps its own (no tilt lost)
        assert!((rough(0.018, 0.0) - 0.018).abs() < 1e-12);
    }
}
