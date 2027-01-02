//! The traced scene (stage R2, split out of the diffuse light's pass): the
//! acceleration structures every ray-traced pass shares (`--rt-gi`,
//! rt_gi.rs, and the reflections), built from the renderer's own vertex and
//! index arena (no copy of the geometry), its geometry table (what a hit
//! reads: material, kind) and the kit layers' mean albedo; one bind group
//! (`RtScene::bind_group`, group 0 of every tracing pipeline) and the WGSL
//! that reads it (rt_scene.wgsl: the hit's albedo, its Lambert light, the
//! sun's visibility).
//!
//! What is traced:
//!
//! * static cells (`RtKey::Cell`, 256 m): the terrain, the street's flat far
//!   strips and the plazas, the grade-separated roads' static level, the
//!   landmarks' near and always-drawn meshes, from the renderer's initial
//!   object table; built when the camera comes within `scene_radius_m`
//!   (with `--rt-near-streets`, the default, each street tile's far strips are
//!   their own source, `RtKey::StreetFar`, not traced where the tile's near
//!   pack is);
//! * kit packs (`RtKey::Kit`): each resident rung of a 128 m kit tile, as
//!   kit.rs reports it resident or evicted, one geometry a building; the near
//!   rung stands in for the mid one where both are built;
//! * streamed near street tiles (`RtKey::Street`: street.rs adds a tile's near
//!   pack, the carriageway, kerbs, walks, paint and the street ground overlay,
//!   when it is resident and removes it when evicted), far building stand-in boxes
//!   (`RtKey::FarBox`, `RtKey::FarAuthored`), and hand-built models (`RtKey::Model`,
//!   `RtKey::StaticModel`);
//! * dynamic instanced street trees, palms, shrubs, street furniture, signs,
//!   moored boats, rear-yard fences (`RT_DYN_KIND_PROP`), moving and parked
//!   vehicles (`RT_DYN_KIND_VEHICLE`), and quantized pre-skinned pedestrians
//!   (`RT_DYN_KIND_PERSON`) packed into `rt_dyn` (binding 12);
//! * shore-masked San Francisco Bay and Pacific Ocean water (`rt_water_field` +
//!   `rt_water`, bindings 13..=15), analytically intersected against `y = sea_level_y`
//!   ahead of submerged seabed terrain in `rt_scene.wgsl::rt_hit`.
//!
//! One top-level structure (TLAS) over the city's `scene_radius_m` or the
//! complete static regional cut. BLAS builds are spread over frames
//! (`build_triangles` a frame, nearest first). `update` runs once a frame,
//! before the first pass that traces.
//!
//! The device: `set_wanted` (eo-app, before any `GpuContext`) asks for the
//! experimental ray-query feature. Metal is the verified backend. Native
//! Vulkan and DX12 require explicit device validation and adapter support.
//! When denied, the renderer uses its non-query lighting paths.

pub mod lumen_evidence;
pub mod query_device;
pub(crate) mod fixed_reference;
pub use fixed_reference::FixedReferenceScene;
pub(crate) mod posed;
mod dented; // (`--dented-car-rays`)
pub(crate) mod wind;
pub(crate) mod grove;
pub(crate) mod nanite;
pub mod local;
pub mod refit;
pub mod room; // (`--whole-traced-props`)
pub mod moved; // (`--refit-moved-ray-vertices`)
pub mod lamp_table; // (`--indoor-lamp-table`)
#[cfg(test)]
pub(crate) mod exact_tests;
#[cfg(test)]
mod regional_tests;
pub use posed::PosedFigStats;

use crate::kit::RangeAlloc;
use crate::rt_gi::lumen::scene::{CardMask, SurfaceCache, source::{Plan as CardPlan, RegionalPlans}};
use crate::scene::{BLEND_BIT, GpuObject, LOD_ALWAYS, LOD_AUTHORED_DETAIL, LOD_FAR, LOD_KIT_BOX, LOD_LANDMARK_NEAR, LOD_STREET_FAR, Vertex};
use glam::{Mat3, Quat, Vec3};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use wgpu::util::DeviceExt;

static WANTED: AtomicBool = AtomicBool::new(false);

/// Ask for the ray-query device feature (eo-app, before any `GpuContext`):
/// The query_device policy also checks backend and adapter eligibility.
pub fn set_wanted(on: bool) {
    WANTED.store(on, Ordering::Relaxed);
}

pub fn wanted() -> bool {
    #[cfg(test)]
    if TEST_RAY_QUERY.get() { return true; }
    WANTED.load(Ordering::Relaxed)
}

/// Static cells' size (m).
pub const CELL_M: f32 = 256.0;
/// (`--supermarket`) The traced models' cell (m): the market's fixtures and goods in 8 m chunks.
const STATIC_MODEL_CELL_M: f32 = 8.0;
/// The near index range of LOD_AUTHORED_DETAIL in cull.wgsl, measured from the bounds.
const AUTHORED_DETAIL_M: f32 = 120.0;
/// (`--supermarket`) A traced model chunk's caps: geometries and triangles (quick builds).
pub(crate) const STATIC_MODEL_MAX_GEOMS: usize = 256;
const STATIC_MODEL_MAX_TRIS: u64 = 180_000;
/// (`--interior-pbr`) The market's practicals each traced hit reads at most (rt_scene.wgsl).
pub const MAX_INTERIOR_LIGHTS: usize = 64;

/// (`--rt-canopy` / `--no-rt-canopy`) Lightweight tree-crown canopy proxy coverage for park
/// specimen trees, forked grove trees, and tea-tree hedges in `RtScene` (default off; enabled
/// automatically with `--radiance-cache` unless `--no-rt-canopy` is passed).
pub const RT_CANOPY_SWITCH: &str = "--rt-canopy";
pub const NO_RT_CANOPY_SWITCH: &str = "--no-rt-canopy";
pub const RT_CANOPY_SWITCHES: [&str; 2] = [RT_CANOPY_SWITCH, NO_RT_CANOPY_SWITCH];

static RT_CANOPY_ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static RT_CANOPY_SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
}

pub fn set_rt_canopy(on: bool) {
    RT_CANOPY_ENABLED.store(on, Ordering::Relaxed);
}

pub fn rt_canopy() -> bool {
    RT_CANOPY_SCOPED.with(|s| s.get()).unwrap_or_else(|| RT_CANOPY_ENABLED.load(Ordering::Relaxed))
}

pub fn rt_canopy_last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter().rev().map(|a| a.as_ref()).find(|a| *a == RT_CANOPY_SWITCH || *a == NO_RT_CANOPY_SWITCH).map(|a| a == RT_CANOPY_SWITCH)
}

pub fn with_rt_canopy<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = RT_CANOPY_SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            RT_CANOPY_SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// (`--rt-underground` / `--no-rt-underground`) Trace underground station shells (`--subway-art`)
/// and playable interior static models (`--gas-station`, `--beaver-house`) in `RtScene` so DDGI
/// probes inside stations and interiors never leak exterior sky light (default off; enabled
/// automatically with `--radiance-cache` unless `--no-rt-underground` is passed).
pub const RT_UNDERGROUND_SWITCH: &str = "--rt-underground";
pub const NO_RT_UNDERGROUND_SWITCH: &str = "--no-rt-underground";
pub const RT_UNDERGROUND_SWITCHES: [&str; 2] = [RT_UNDERGROUND_SWITCH, NO_RT_UNDERGROUND_SWITCH];

static RT_UNDERGROUND_ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static RT_UNDERGROUND_SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
}

pub fn set_rt_underground(on: bool) {
    RT_UNDERGROUND_ENABLED.store(on, Ordering::Relaxed);
}

pub fn rt_underground() -> bool {
    RT_UNDERGROUND_SCOPED.with(|s| s.get()).unwrap_or_else(|| RT_UNDERGROUND_ENABLED.load(Ordering::Relaxed))
}

pub fn rt_underground_last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter().rev().map(|a| a.as_ref()).find(|a| *a == RT_UNDERGROUND_SWITCH || *a == NO_RT_UNDERGROUND_SWITCH).map(|a| a == RT_UNDERGROUND_SWITCH)
}

pub fn with_rt_underground<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = RT_UNDERGROUND_SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            RT_UNDERGROUND_SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

/// (`--rt-emissive-bounce` / `--no-rt-emissive-bounce`) Lumen-style arbitrary emissive mesh
/// bounce in `RtScene` and DDGI (`radiance_cache` / `rt_gi`): any glowing emissive material
/// (neon signs, lit storefront displays, BART digital LED signs, glowing ceiling strip fixtures,
/// landmark beacons, glowing dynamic props) contributes firefly-clamped HDR radiance to bounced
/// GI rays (default off; auto-on with `--radiance-cache` / `--realtime-gi` unless
/// `--no-rt-emissive-bounce` is passed).
pub const RT_EMISSIVE_BOUNCE_SWITCH: &str = "--rt-emissive-bounce";
pub const NO_RT_EMISSIVE_BOUNCE_SWITCH: &str = "--no-rt-emissive-bounce";
pub const RT_EMISSIVE_BOUNCE_SWITCHES: [&str; 2] = [RT_EMISSIVE_BOUNCE_SWITCH, NO_RT_EMISSIVE_BOUNCE_SWITCH];

static RT_EMISSIVE_BOUNCE_ENABLED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static RT_EMISSIVE_BOUNCE_SCOPED: Cell<Option<bool>> = const { Cell::new(None) };
}

pub fn set_rt_emissive_bounce(on: bool) {
    RT_EMISSIVE_BOUNCE_ENABLED.store(on, Ordering::Relaxed);
}

pub fn rt_emissive_bounce() -> bool {
    RT_EMISSIVE_BOUNCE_SCOPED.with(|s| s.get()).unwrap_or_else(|| RT_EMISSIVE_BOUNCE_ENABLED.load(Ordering::Relaxed))
}

pub fn rt_emissive_bounce_last_given<S: AsRef<str>>(args: &[S]) -> Option<bool> {
    args.iter()
        .rev()
        .map(|a| a.as_ref())
        .find(|a| *a == RT_EMISSIVE_BOUNCE_SWITCH || *a == NO_RT_EMISSIVE_BOUNCE_SWITCH)
        .map(|a| a == RT_EMISSIVE_BOUNCE_SWITCH)
}

/// Resolve `--rt-emissive-bounce` / `--no-rt-emissive-bounce` with last-flag-wins precedence,
/// falling back to `default_on` (e.g. `radiance_cache || realtime_gi`).
pub fn rt_emissive_bounce_resolved<S: AsRef<str>>(args: &[S], default_on: bool) -> bool {
    rt_emissive_bounce_last_given(args).unwrap_or(default_on)
}

pub fn with_rt_emissive_bounce<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let old = RT_EMISSIVE_BOUNCE_SCOPED.with(|s| s.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            RT_EMISSIVE_BOUNCE_SCOPED.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(old);
    body()
}

pub(crate) fn reflection_bounce(f: crate::look::ShaderFeatures) -> bool {
    f.dynamic_lighting && f.radiance_cache
}

/// (`--supermarket`, `--rt-underground`) The initial table's objects that are static hand-built
/// models to trace (the market's, and when `--rt-underground` is active, the underground subway
/// station's, gas station's, and playable house's: eo-app sets them before it makes the renderer);
/// empty, none (as before).
static TRACED_MODELS: Mutex<Vec<std::ops::Range<usize>>> = Mutex::new(Vec::new());

/// (`--supermarket`) Set a single range of initial-table objects whose opaque `ObjectKind::Model`
/// meshes join the traced scene (`static_cells`'s `RtKey::StaticModel` chunks). Set before the
/// renderer is made; `0..0` none.
pub fn set_traced_models(objects: std::ops::Range<usize>) {
    set_traced_model_ranges(if objects.is_empty() { Vec::new() } else { vec![objects] });
}

/// (`--supermarket`, `--rt-underground`) Set one or more non-overlapping ranges of initial-table
/// `ObjectKind::Model` objects whose opaque meshes join `RtScene` as `RtKey::StaticModel` chunks
/// (market, underground subway station, gas station, playable house). With `--trace-authored`,
/// registered moving landmarks use the same chunks. Empty ranges are dropped.
pub fn set_traced_model_ranges(ranges: Vec<std::ops::Range<usize>>) {
    *TRACED_MODELS.lock().unwrap() = ranges.into_iter().filter(|r| !r.is_empty()).collect();
}

/// (`--refit-moved-ray-vertices`) The vertex ranges the host will rewrite (lift cars and
/// their doors, gate leaves, sliding doors, clock hands): an object that reads in one gets a
/// structure apart from the parts that stand still, so a moving part refits and releases
/// only itself. Set before the renderer is made.
static MOVING_VERTICES: Mutex<Vec<std::ops::Range<u32>>> = Mutex::new(Vec::new());

pub fn set_moving_vertices(mut ranges: Vec<std::ops::Range<u32>>) {
    ranges.retain(|r| !r.is_empty());
    ranges.sort_unstable_by_key(|r| r.start);
    ranges.dedup_by(|next, kept| {
        let touches = next.start <= kept.end;
        if touches {
            kept.end = kept.end.max(next.end);
        }
        touches
    });
    *MOVING_VERTICES.lock().unwrap() = ranges;
}

/// Whether `lo..hi` meets one of `ranges` (sorted, apart).
fn meets(ranges: &[std::ops::Range<u32>], lo: u32, hi: u32) -> bool {
    let at = ranges.partition_point(|r| r.end <= lo);
    ranges.get(at).is_some_and(|r| r.start < hi)
}

pub fn traced_models() -> std::ops::Range<usize> {
    TRACED_MODELS.lock().unwrap().first().cloned().unwrap_or(0..0)
}

pub fn traced_model_ranges() -> Vec<std::ops::Range<usize>> {
    TRACED_MODELS.lock().unwrap().clone()
}

/// (`--interior-pbr`) One of the market's practicals as a traced hit reads it (rt_scene.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RtInteriorLight {
    /// `xyz`: world position (m), `w`: its range (m).
    pub pos_range: [f32; 4],
    /// `rgb`: linear colour at unit luminance (`GpuShopLight::colour`), `w`: candela
    /// (`GpuShopLight::candela`; scaled by the shader's `rt_interior_k`).
    pub color_intensity: [f32; 4],
    /// x: diffuser half-length (m), yz: outer/inner cone cosines, w: frame light kind.
    pub size_cone_kind: [f32; 4],
    /// xyz: exact shop-light emission direction, w: WGSL alignment padding.
    pub dir_pad: [f32; 4],
}

impl RtInteriorLight {
    /// Preserve the original point list, including its order, without
    /// conditioning registration on fields the point shader never reads.
    pub fn point(light: &crate::shop_lights::GpuShopLight) -> Self {
        Self {
            pos_range: [light.pos[0], light.pos[1], light.pos[2], light.range],
            color_intensity: [light.colour[0], light.colour[1], light.colour[2], light.candela],
            size_cone_kind: [0.0; 4],
            dir_pad: [0.0; 4],
        }
    }

    /// The dedicated fallback carries the same finite shape as the frame gather.
    /// The cone table mirrors sky_lights.wgsl::lt_interior_shop and is checked
    /// against real frame-light records in the GPU practical test.
    pub fn from_shop_light(light: &crate::shop_lights::GpuShopLight) -> Option<Self> {
        use crate::shop_lights::{
            INTERIOR_SHADOW_FLAG, INTERIOR_SHADOW_LIGHT_KIND, INTERIOR_TUBE_X_KIND,
            INTERIOR_TUBE_Y_KIND, INTERIOR_TUBE_Z_KIND, INTERIOR_SHADE_KIND,
        };
        let [outer, inner] = match light.kind & 65535 {
            INTERIOR_TUBE_X_KIND => [-0.33, 0.45],
            INTERIOR_TUBE_Y_KIND => [-1.10, -0.40],
            INTERIOR_TUBE_Z_KIND => [-0.30, 0.45],
            INTERIOR_SHADE_KIND => [-0.01, 0.60],
            _ => return None,
        };
        let direction_length_squared: f32 = light.dir.iter().map(|v| v * v).sum();
        let bulb = crate::bulb_light::is_bulb(light);
        if !(bulb || (0.98..=1.02).contains(&direction_length_squared))
            || !light.pos.iter().chain(&light.colour).all(|v| v.is_finite())
            || !light.range.is_finite() || light.range <= 0.0
            || !light.candela.is_finite() || light.candela < 0.0
            || !light.area.is_finite() || (light.area < 0.0 && !bulb)
        {
            return None;
        }
        let frame_kind = if light.kind & INTERIOR_SHADOW_FLAG != 0 {
            INTERIOR_SHADOW_LIGHT_KIND
        } else {
            4
        };
        Some(Self {
            size_cone_kind: [light.area, outer, inner, frame_kind as f32],
            dir_pad: [light.dir[0], light.dir[1], light.dir[2], 0.0],
            ..Self::point(light)
        })
    }
}

/// (`--interior-pbr`) The market's oriented ground floor: `world.xz = origin_xz + across_xz * x
/// + back_xz * z` with `x` in `[0, extent_xz[0]]`, `z` in `[0, extent_xz[1]]` (`z = 0` the
/// storefront glass) and `world.y` in `y_range`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtInteriorBox {
    pub origin_xz: [f32; 2],
    pub across_xz: [f32; 2],
    pub back_xz: [f32; 2],
    pub extent_xz: [f32; 2],
    pub y_range: [f32; 2],
}

/// (`--interior-pbr`) rt_scene.wgsl `RtInteriorParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct RtInteriorParams {
    /// xy = origin_xz, zw = extent_xz
    origin_extent: [f32; 4],
    /// xy = inv_x (dot(dp, inv_x) = local_x), zw = inv_z (dot(dp, inv_z) = local_z)
    inv_basis: [f32; 4],
    /// x = floor_y, y = ceiling_y, z = active (1.0 when set, else 0.0), w = the lamps' table is in use (lamp_table.rs)
    y_active: [f32; 4],
    /// x = night units per candela, y = lamps on (0..1), z = the weather's beam (0..1), w = light count
    light_scale: [f32; 4],
}

/// One storage binding shared by compute and inline glass rays. The enclosure
/// can change with the hour without re-uploading any of the 64 fixture slots.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RtInterior {
    params: RtInteriorParams,
    lights: [RtInteriorLight; MAX_INTERIOR_LIGHTS],
}

const INTERIOR_LIGHTS_OFFSET: u64 = std::mem::offset_of!(RtInterior, lights) as u64;

// Publishing an empty set retires the last blocker. This applies to
// standalone probes and reflections even without authored geometry.
fn publish_trace_set(rebuild: bool, total: usize, was_live: bool, tracked: bool) -> bool {
    rebuild && (total != 0 || (was_live && tracked))
}

// A distant miss and distant wall both have the same near depth tag.
// Revoke retained probe light if the submitted far geometry changed.
// Eye distance can reorder the same tiles without changing that geometry.
fn far_probe_changed(previous: &[RtKey], next: &[RtKey], built: &HashSet<RtKey>) -> bool {
    if previous.len() != next.len() || (!built.is_empty() && next.iter().any(|k| built.contains(k))) {
        return true;
    }
    if previous == next {
        return false;
    }
    let mut remaining: HashSet<_> = previous.iter().copied().collect();
    next.iter().any(|k| !remaining.remove(k))
}

// A native Lumen view follows the same power switch as raster and the
// history source key. Other views keep the launch policy for replay.
fn interior_scale(
    live: Option<bool>,
    launch: bool,
    source_lighting: bool,
    transport: Option<crate::sky::SourceTransport>,
    count: u32,
) -> [f32; 4] {
    // rt_interior_k mixes from day gain to x using y. Zeroing y would
    // restore the day gain on a miss. Never discard the registered count.
    if live == Some(false) {
        [0., 1., 1., 0.]
    } else if source_lighting {
        // The raster scale already includes weather, schedule and exposure.
        transport.filter(|_| live.unwrap_or(launch)).map_or([0.; 4], |frame| {
            [frame.indoor_units_per_cd, 1., frame.sun_transmission, count as f32]
        })
    } else {
        [0.0014, 0., 1., count as f32]
    }
}

/// (`--interior-pbr`) The box's rows for the shaders (rt_scene.wgsl, rt_composite.wgsl); None
/// for a degenerate one.
fn pack_interior_box(b: RtInteriorBox) -> Option<[[f32; 4]; 3]> {
    let det = b.across_xz[0] * b.back_xz[1] - b.across_xz[1] * b.back_xz[0];
    if det.abs() <= 1e-8 || b.extent_xz[0] <= 0.0 || b.extent_xz[1] <= 0.0 || b.y_range[1] <= b.y_range[0] {
        return None;
    }
    let ix = [b.back_xz[1] / det, -b.back_xz[0] / det];
    let iz = [-b.across_xz[1] / det, b.across_xz[0] / det];
    Some([
        [b.origin_xz[0], b.origin_xz[1], b.extent_xz[0], b.extent_xz[1]],
        [ix[0], ix[1], iz[0], iz[1]],
        [b.y_range[0], b.y_range[1], 1.0, 0.0],
    ])
}
/// The TLAS's capacity (instances: static cells, kit tiles, near streets, far boxes, props, vehicles).
pub const MAX_INSTANCES: u32 = 8192;
/// Geometry table entries (16 bytes each); a static TLAS instance's custom data is
/// its first entry, 24 bits (bit 23 clear).
pub const TABLE_ENTRIES: u32 = 1 << 20;
/// Bit 23 of `TlasInstance::custom_data` marks a dynamic instanced prop or vehicle
/// whose metadata, geometry descriptor, vertices and indices live in `rt_dyn` (binding 12).
pub const RT_DYN_BIT: u32 = 1 << 23;
/// Packed `rt_dyn` buffer layout (u32 word offsets, mirrored in `rt_scene.wgsl`):
/// - `[0 .. DYN_GEO_BASE_W)`: `DYN_INST_CAP` dynamic instances (`DYN_INST_WORDS` u32s = 48 B each)
/// - `[DYN_GEO_BASE_W .. DYN_VERT_BASE_W)`: `DYN_GEO_CAP` model-part descriptors (4 u32s = 16 B each)
/// - `[DYN_VERT_BASE_W .. DYN_IDX_BASE_W)`: `DYN_VERT_CAP` 20-byte `Vertex` entries (`first_vertex` base `DYN_VERT_FIRST`)
/// - `[DYN_IDX_BASE_W .. DYN_TOTAL_WORDS)`: `DYN_IDX_CAP` u32 indices
pub const DYN_INST_CAP: usize = 2048;
pub const DYN_INST_WORDS: usize = 12;
pub const DYN_GEO_BASE_W: usize = DYN_INST_CAP * DYN_INST_WORDS; // 24_576
pub const DYN_GEO_CAP: usize = 4096;
pub const DYN_GEO_WORDS: usize = 4;
pub const DYN_VERT_BASE_W: usize = DYN_GEO_BASE_W + DYN_GEO_CAP * DYN_GEO_WORDS; // 40_960 (= 163_840 B = 8192 * 20 B)
pub const DYN_VERT_FIRST: u32 = (DYN_VERT_BASE_W / 5) as u32; // 8192
pub const DYN_VERT_CAP: usize = 1_310_720;
pub const DYN_IDX_BASE_W: usize = DYN_VERT_BASE_W + DYN_VERT_CAP * 5; // 6_594_560
pub const DYN_IDX_CAP: usize = 4_194_304;
pub const DYN_TOTAL_WORDS: usize = DYN_IDX_BASE_W + DYN_IDX_CAP;
const _: () = assert!(DYN_VERT_BASE_W % 5 == 0);
/// (`--rt-shadows`, rt_leaf.rs) The traced shadow's leaf region after the shared pool, in `rt_dyn`
/// only with `--rt-shadows` (mirrored in `rt_scene.wgsl`; its own tables, so the shared pool's
/// room for props, vehicles and people is today's):
/// - `[LEAF_GEO_BASE_W .. LEAF_VERT_BASE_W)`: `LEAF_GEO_CAP` part descriptors
///   `[v_rel, i_rel, RT_DYN_PART_LEAF_CARDS (`--pane-leaf-depth`: the crown's height, f32), mask descriptor]`
/// - `[LEAF_VERT_BASE_W .. LEAF_IDX_BASE_W)`: `LEAF_VERT_CAP` 16-byte card vertices (`rt_leaf::LeafVertex`)
/// - `[LEAF_IDX_BASE_W .. LEAF_MASK_BASE_W)`: `LEAF_IDX_CAP` u32 indices
/// - `[LEAF_MASK_BASE_W .. LEAF_TOTAL_WORDS)`: a `LEAF_MASK_HEADER_W`-word header (word 0 the
///   cascades' alpha cutoff, f32) and the alpha masks, 4 texels a word
///
/// Sized from the play look's props library with the park (2026-12-13: 152 crowns, 1.20 M card
/// vertices, 2.14 M indices, 13 masks in 0.75 M words), about 85 MB in all with the pool.
pub const LEAF_GEO_BASE_W: usize = DYN_TOTAL_WORDS;
pub const LEAF_GEO_CAP: usize = 1024;
pub const LEAF_VERT_WORDS: usize = 4;
pub const LEAF_VERT_BASE_W: usize = LEAF_GEO_BASE_W + LEAF_GEO_CAP * DYN_GEO_WORDS;
pub const LEAF_VERT_CAP: usize = 1_572_864;
pub const LEAF_IDX_BASE_W: usize = LEAF_VERT_BASE_W + LEAF_VERT_CAP * LEAF_VERT_WORDS;
pub const LEAF_IDX_CAP: usize = 3_145_728;
pub const LEAF_MASK_BASE_W: usize = LEAF_IDX_BASE_W + LEAF_IDX_CAP;
pub const LEAF_MASK_HEADER_W: usize = 4;
pub const LEAF_MASK_CAP: usize = 1_048_576;
pub const LEAF_TOTAL_WORDS: usize = LEAF_MASK_BASE_W + LEAF_MASK_CAP;
const _: () = assert!(LEAF_VERT_BASE_W % LEAF_VERT_WORDS == 0);
const _: () = assert!(LEAF_TOTAL_WORDS * 4 <= 128 << 20, "rt_dyn stays within the default 128 MiB storage binding");
/// A card part's mask descriptor (geometry word 3): the mask's side as a power of two in the top
/// 5 bits, its first word (from `LEAF_MASK_BASE_W`) below; `rt_leaf::MASK_OPAQUE` none.
pub const LEAF_MASK_RES_SHIFT: u32 = 27;
const _: () = assert!(LEAF_MASK_CAP <= 1 << LEAF_MASK_RES_SHIFT);
/// (`--rt-shadows`) The instance masks: every instance but a leaf card twin is `0xff`; the card
/// twins are `RT_MASK_LEAF_CARDS`, which only the primary sun shadow's query and the window
/// glass's (`--glass-detail`, rt_reflect.wgsl `rr_leaf_hit`) include. Every other query asks for
/// `RT_MASK_SCENE`.
pub const RT_MASK_SCENE: u32 = 0x7f;
pub const RT_MASK_LEAF_CARDS: u32 = 0x80;
/// A card twin's `custom_data`: `RT_DYN_BIT | RT_LEAF_BIT | geo_base` (its model's first part
/// descriptor in the leaf region's table).
pub const RT_LEAF_BIT: u32 = 1 << 22;
const _: () = assert!(LEAF_GEO_CAP as u32 <= RT_LEAF_BIT);

/// Dynamic instance kind tags stored in `RtDynInstGpu::kind`.
pub const RT_DYN_KIND_PROP: u32 = 1;
pub const RT_DYN_KIND_VEHICLE: u32 = 2;
pub const RT_DYN_KIND_PERSON: u32 = 3;
pub const RT_DYN_KIND_FIG: u32 = 4;

/// Quantized pre-skinned pedestrian pose slots baked per `CLASS_PERSON` model.
pub const RT_PERSON_POSE_IDLE: u32 = 0;
pub const RT_PERSON_POSE_WALK_L: u32 = 1;
pub const RT_PERSON_POSE_WALK_R: u32 = 2;
pub const RT_PERSON_POSE_SIT: u32 = 3;
pub const RT_PERSON_POSE_TALK: u32 = 4;
pub const RT_PERSON_POSES: u32 = 5;

/// Encode `(agent_model_id, pose_idx)` into a unique dynamic model key id for `RT_DYN_KIND_PERSON`.
#[inline]
pub const fn person_rt_model_id(model: u32, pose: u32) -> u32 {
    model * RT_PERSON_POSES + (pose % RT_PERSON_POSES)
}

/// Dynamic model-part flags stored in `RtDynGeoGpu::part_flags`.
pub const RT_DYN_PART_OPAQUE: u32 = 0;
pub const RT_DYN_PART_GLASS: u32 = 1;
pub const RT_DYN_PART_FOLIAGE: u32 = 2;
/// (`--rt-shadows`) a leaf card twin's part (rt_leaf.rs): alpha-tested by the primary shadow ray.
pub const RT_DYN_PART_LEAF_CARDS: u32 = 3;
/// (`--rt-shadows`) `RtDynInstGpu::meta[3]` bit: the instance has a leaf card twin, so the shadow
/// ray skips its crown stand-in and takes its foliage-tagged wood as wood.
pub const RT_DYN_INST_HAS_CARDS: u32 = 1;

/// Per-vertex tag stored in `Vertex::color[3]` inside `rt_dyn` (mirrors `rt_scene.wgsl`).
pub const RT_DYN_VTAG_OPAQUE: u8 = 0;
pub const RT_DYN_VTAG_VEHICLE_PAINT: u8 = 1;
pub const RT_DYN_VTAG_GLASS: u8 = 2;
pub const RT_DYN_VTAG_FOLIAGE: u8 = 3;
pub const RT_DYN_VTAG_HEADLIGHT: u8 = 4;
pub const RT_DYN_VTAG_TAILLIGHT: u8 = 5;
pub const RT_DYN_VTAG_LAMP_GLOW: u8 = 6;
pub const RT_DYN_VTAG_PERSON: u8 = 7;
/// Emissive dynamic prop surface (glowing kiosk screen, digital shelter ad, fixture).
/// Sits above `opaque_material_tag`'s `8..=247` range so it never aliases opaque roughness/metal tags.
pub const RT_DYN_VTAG_EMISSIVE: u8 = 248;
/// A solid triangle with a foliage material. It is not a closed canopy
/// stand-in and must never be skipped as a proxy by sun or contact rays.
pub const RT_DYN_VTAG_BLADE: u8 = 249;
pub const RT_DYN_VTAG_GROVE_WOOD: u8 = 250;

/// (`--rt-emissive-bounce`) Shared emissive bounce clamp & gain constants (mirrored verbatim in `rt_scene.wgsl`).
pub const RT_EMISSIVE_DIFFUSE_KNEE: f32 = 2.5;
pub const RT_EMISSIVE_DIFFUSE_CAP: f32 = 6.0;
pub const RT_EMISSIVE_SPEC_KNEE: f32 = 8.0;
pub const RT_EMISSIVE_SPEC_CAP: f32 = 16.0;
pub const RT_EMISSIVE_BOUNCE_GAIN: f32 = 0.85;
pub const RT_EMISSIVE_LOCAL_WHITE_GAIN: f32 = 0.55;

#[inline]
fn rt_luma_cpu(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0].max(0.0) + 0.7152 * rgb[1].max(0.0) + 0.0722 * rgb[2].max(0.0)
}

#[inline]
fn rt_smoothstep_cpu(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// CPU mirror of `rt_scene.wgsl::rt_extract_material_emissive`: extracts physical linear HDR
/// emissive radiance from a `GpuMaterial`, modulating backlit textured displays/posters by
/// `albedo / max(base, 0.04)` (matching `draw.wgsl`) and applying gentle AgX rolloff on
/// vertical backlit panels.
pub fn extract_material_emissive_rgb(
    base_rgb: [f32; 3],
    emissive_rgb: [f32; 3],
    albedo_rgb: [f32; 3],
    metallic: f32,
    normal_y: f32,
    is_textured: bool,
) -> [f32; 3] {
    let raw = [
        if emissive_rgb[0].is_finite() { emissive_rgb[0].max(0.0) } else { 0.0 },
        if emissive_rgb[1].is_finite() { emissive_rgb[1].max(0.0) } else { 0.0 },
        if emissive_rgb[2].is_finite() { emissive_rgb[2].max(0.0) } else { 0.0 },
    ];
    let max_e = raw[0].max(raw[1]).max(raw[2]);
    if max_e <= 0.001 {
        return [0.0; 3];
    }
    let mut em = raw;
    if is_textured
        && ((albedo_rgb[0] - base_rgb[0]).abs() > 0.005
            || (albedo_rgb[1] - base_rgb[1]).abs() > 0.005
            || (albedo_rgb[2] - base_rgb[2]).abs() > 0.005)
    {
        for c in 0..3 {
            let ratio = (albedo_rgb[c] / base_rgb[c].max(0.04)).clamp(0.0, 2.4);
            em[c] *= ratio;
        }
    }
    if max_e < 2.4 && normal_y.abs() < 0.35 && metallic < 0.2 {
        let e_luma = rt_luma_cpu(em);
        let k = 1.0 / (1.0 + 0.22 * e_luma);
        em = [em[0] * k, em[1] * k, em[2] * k];
    }
    em
}

/// CPU mirror of `rt_scene.wgsl::rt_emissive_soft_clamp`: C1-continuous, hue-preserving
/// soft-knee firefly clamp. Linear below `knee`, smoothly compressing toward `cap` above `knee`.
pub fn clamp_emissive_bounce_rgb(rgb: [f32; 3], knee: f32, cap: f32) -> [f32; 3] {
    let clean = [
        if rgb[0].is_finite() { rgb[0].max(0.0) } else { 0.0 },
        if rgb[1].is_finite() { rgb[1].max(0.0) } else { 0.0 },
        if rgb[2].is_finite() { rgb[2].max(0.0) } else { 0.0 },
    ];
    let luma = rt_luma_cpu(clean);
    if luma <= knee || cap <= knee {
        return clean;
    }
    let excess = luma - knee;
    let headroom = cap - knee;
    let compressed = knee + headroom * excess / (excess + headroom);
    let scale = compressed / luma.max(1e-5);
    [clean[0] * scale, clean[1] * scale, clean[2] * scale]
}

/// CPU mirror of `rt_scene.wgsl::rt_hit_emissive`: evaluates firefly-clamped HDR emissive
/// mesh bounce radiance with saturation-aware double-count guarding against explicit
/// `rt_local_lights` ceiling practicals.
pub fn eval_emissive_bounce_rgb(emissive_rgb: [f32; 3], diffuse_bounce: bool, local_lights_active: bool) -> [f32; 3] {
    let em = [
        if emissive_rgb[0].is_finite() { emissive_rgb[0].max(0.0) } else { 0.0 },
        if emissive_rgb[1].is_finite() { emissive_rgb[1].max(0.0) } else { 0.0 },
        if emissive_rgb[2].is_finite() { emissive_rgb[2].max(0.0) } else { 0.0 },
    ];
    let max_c = em[0].max(em[1]).max(em[2]);
    if max_c <= 0.001 {
        return [0.0; 3];
    }
    if diffuse_bounce {
        let mut gain = RT_EMISSIVE_BOUNCE_GAIN;
        if local_lights_active {
            let min_c = em[0].min(em[1]).min(em[2]);
            let sat = (max_c - min_c) / max_c.max(1e-4);
            let bright_white = (1.0 - rt_smoothstep_cpu(0.18, 0.45, sat)) * rt_smoothstep_cpu(2.0, 4.0, rt_luma_cpu(em));
            gain = RT_EMISSIVE_BOUNCE_GAIN + (RT_EMISSIVE_LOCAL_WHITE_GAIN - RT_EMISSIVE_BOUNCE_GAIN) * bright_white;
        }
        clamp_emissive_bounce_rgb([em[0] * gain, em[1] * gain, em[2] * gain], RT_EMISSIVE_DIFFUSE_KNEE, RT_EMISSIVE_DIFFUSE_CAP)
    } else {
        clamp_emissive_bounce_rgb(em, RT_EMISSIVE_SPEC_KNEE, RT_EMISSIVE_SPEC_CAP)
    }
}

/// Opaque surfaces only. Reserve 0..=7 for unclassified and special hits.
/// The proxy has one byte after RGB. The remaining 248 codes fit 15 metallic
/// steps (including exactly 0.5) and 16 roughness steps, both linear.
pub(crate) fn opaque_material_tag(roughness: f32, metallic: f32) -> u8 {
    let rough = (roughness.clamp(0.0, 1.0) * 15.0).round() as u8;
    let metal = (metallic.clamp(0.0, 1.0) * 14.0).round() as u8;
    8 + (metal << 4) + rough
}

/// Bit flags packed into `RtDynInstGpu::meta[2]` (`extra_flags`) for vehicles (mirrors `rt_scene.wgsl`).
pub const RT_VEH_IN_BORE: u32 = 1 << 0;
pub const RT_VEH_PARKED: u32 = 1 << 1;
pub const RT_VEH_HEADLAMPS: u32 = 1 << 2;
pub const RT_VEH_BRAKING: u32 = 1 << 3;

/// Resolution of `RtScene`'s internal shore-distance texture (`RG16Float`, ClampToEdge, linear).
pub const RT_WATER_FIELD_RES: u32 = 1024;

/// Dynamic instance limits per category (total <= `DYN_INST_CAP`).
pub const MAX_RT_PROPS: usize = 1024;
pub const MAX_RT_AGENTS: usize = 256;
pub const MAX_RT_PEOPLE: usize = 192;
pub const RT_PROP_RADIUS_M: f32 = 160.0;
/// The two reaches `RtSceneStats::leaf_trees` counts in.
pub const LEAF_COUNT_M: [f32; 2] = [60.0, 150.0];
pub const RT_AGENT_RADIUS_M: f32 = 140.0;
pub const RT_PEOPLE_RADIUS_M: f32 = 120.0;
/// Default minimum frames between dynamic-only TLAS rebuilds while static geometry is unchanged (~30-40 Hz at 100+ FPS).
/// Set to 1 via `RtScene::set_dyn_tlas_min_gap(1)` when `--rt-shadows` is active so shadows stay locked to wheels & feet.
pub const DYN_TLAS_MIN_GAP: u64 = 3;
/// Vehicle motion thresholds before marking dynamic TLAS dirty (18 cm move or ~3.6° rotation; tighter when gap <= 1).
pub const DYN_AGENT_MOVE_M: f32 = 0.18;
pub const DYN_AGENT_ROT_COS: f32 = 0.9995;
pub const DYN_SHADOW_MOVE_M: f32 = 0.04;
pub const DYN_SHADOW_ROT_COS: f32 = 0.99992;
/// Prop motion thresholds before marking dynamic TLAS dirty (15 cm move or ~3° yaw).
pub const DYN_PROP_MOVE_M: f32 = 0.15;
pub const DYN_PROP_YAW_RAD: f32 = 0.052;
/// Eye altitude (m) above which overview cameras skip per-frame dynamic street vehicle/pedestrian sync.
pub const RT_OVERVIEW_SKIP_ALT_M: f32 = 420.0;
const STRIDE: u64 = std::mem::size_of::<Vertex>() as u64;

/// (`rt_scene.wgsl` `RtWaterParams`, binding 15): shore-field world frame, sea state,
/// and night local-light / neon reflection controls.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct RtWaterParams {
    /// `[origin_x, origin_z, size_x, size_z]` (world m)
    field: [f32; 4],
    /// `[sea_level_y (m), active (1/0), water_clock_s (s), wind_rough (0.04..0.55)]`
    sea: [f32; 4],
    /// `[local_lights_enabled (1/0), neon_emit_gain (1.0), max_lights (FRAME_LIGHT_CAP), changed bounds]`
    lights: [f32; 4],
    /// Pairs of world-space corners, only consulted when a sparse history goes dark.
    changes: [[[f32; 4]; 2]; 4],
    /// `[a lamp face's light this hour over its light by day (sky.rs `lamp_face_gain`), listed lamps' faces
    /// (lamps_once.rs `value`), rooms' light (rooms_traced_light.rs `bits`), their cells' means
    /// (room_bounce_mean.rs `card_word`)]`
    lamps: [f32; 4],
    /// `[their number, 0, 0, 0]`, then the openings of the rooms about the eye (room_window_rays.rs).
    openings_n: [f32; 4],
    openings: [crate::room_window_rays::Opening; crate::room_window_rays::MOST],
}

/// (tests) Where the openings' number and their table lie in the uniform.
#[cfg(test)]
pub(crate) fn water_params_layout() -> (usize, usize) {
    (std::mem::offset_of!(RtWaterParams, openings_n), std::mem::offset_of!(RtWaterParams, openings))
}

impl RtWaterParams {
    /// Update just the sea state and report a discontinuity in analytic water coverage.
    fn update_sea(&mut self, active: bool, shore_ready: bool, sea_level_y: f32, clock_s: f32, wind_rough: f32) -> bool {
        let [prev_level, prev_on, _, _] = self.sea;
        let valid_height = sea_level_y.is_finite();
        let level = if valid_height { sea_level_y } else { prev_level };
        let on = if active && shore_ready && valid_height { 1.0 } else { 0.0 };
        self.sea = [level, on, clock_s, wind_rough.clamp(0.04, 0.55)];
        // A jump beyond the finest probe's clearance invalidates its visibility and radiance.
        // Ordinary tide motion and height changes while the water is off retain the history.
        prev_on != on
            || (on != 0.0 && (level - prev_level).abs() > 0.05 * crate::radiance_cache::CASCADE_SPACING[0])
    }
}

/// Retain only active, edited static geometry. A dynamic TLAS refresh or a
/// camera crossing a residency boundary is not itself a lighting event.
#[derive(Default)]
struct StaticChanges(Vec<(Vec3, Vec3)>);

impl StaticChanges {
    fn record(&mut self, active: &[RtKey], key: RtKey, min: Vec3, max: Vec3) {
        if active.binary_search(&key).is_ok() {
            self.0.push((min, max));
        }
    }

    // Consume on the next rendered frame, never on a prepare-only submission.
    // Streaming bursts favour the four closest distinct changes. More distant
    // receivers keep the ordinary short, variance-limited history.
    fn publish(&mut self, eye: Vec3, params: &mut RtWaterParams) -> bool {
        if self.0.is_empty() && params.lights[3] == 0.0 {
            return false;
        }
        let distance = |&(lo, hi): &(Vec3, Vec3)| (lo - eye).max(eye - hi).max(Vec3::ZERO).length_squared();
        self.0.sort_unstable_by(|a, b| distance(a).total_cmp(&distance(b)));
        let mut count = 0;
        for (min, max) in self.0.drain(..) {
            let bounds = [min.extend(0.0).to_array(), max.extend(0.0).to_array()];
            if !params.changes[..count].contains(&bounds) {
                params.changes[count] = bounds;
                count += 1;
                if count == params.changes.len() {
                    break;
                }
            }
        }
        params.lights[3] = count as f32;
        true
    }
}

/// (`--local-light-updates`) Keeps a changed box for the radiance cache, up to a limit: with no
/// reader the list must not grow.
fn note_probe_change(boxes: &mut Vec<(Vec3, Vec3)>, min: Vec3, max: Vec3) {
    if boxes.len() < 64 {
        boxes.push((min, max));
    }
}

/// Whether a vehicle snapshot changed enough (count, actor, model, paint, lamp/parked flags, move or rotation) to warrant a TLAS refresh.
pub fn agents_changed(prev: &[RtAgentInstance], next: &[RtAgentInstance]) -> bool {
    agents_changed_with(prev, next, DYN_AGENT_MOVE_M, DYN_AGENT_ROT_COS)
}

fn agents_changed_with(prev: &[RtAgentInstance], next: &[RtAgentInstance], move_m: f32, rot_cos: f32) -> bool {
    if prev.len() != next.len() {
        return true;
    }
    let move2 = move_m * move_m;
    let flag_mask = crate::agents::FLAG_BRAKING | crate::agents::FLAG_HEADLAMPS | crate::agents::FLAG_PARKED | eo_agents::AGENT_IN_BORE;
    for (a, b) in prev.iter().zip(next) {
        if a.card_actor != b.card_actor || a.model != b.model || a.color != b.color || (a.flags & flag_mask) != (b.flags & flag_mask) || (a.scale - b.scale).abs() > 0.02 {
            return true;
        }
        let d2 = (Vec3::from(a.pos) - Vec3::from(b.pos)).length_squared();
        if d2 > move2 {
            return true;
        }
        let dot = (a.rot[0] * b.rot[0] + a.rot[1] * b.rot[1] + a.rot[2] * b.rot[2] + a.rot[3] * b.rot[3]).abs();
        if dot < rot_cos {
            return true;
        }
    }
    false
}

/// Upload slots can be recycled while model and pose remain unchanged. Invalidate the
/// pedestrian skip set before the normal snapshot throttle on any such handoff.
fn skin_owners_changed(prev: &[crate::rt_match::SkinPick], next: &[crate::rt_match::SkinPick]) -> bool {
    let owner = |p: &crate::rt_match::SkinPick| (p.agent, p.model, p.card_actor);
    prev.iter().map(owner).ne(next.iter().map(owner))
}

/// Whether a pedestrian snapshot changed enough (count, actor, model, pose, move or rotation) to warrant a TLAS refresh.
pub fn people_changed(prev: &[RtPersonInstance], next: &[RtPersonInstance]) -> bool {
    people_changed_with(prev, next, DYN_AGENT_MOVE_M, DYN_AGENT_ROT_COS)
}

fn people_changed_with(prev: &[RtPersonInstance], next: &[RtPersonInstance], move_m: f32, rot_cos: f32) -> bool {
    if prev.len() != next.len() {
        return true;
    }
    let move2 = move_m * move_m;
    for (a, b) in prev.iter().zip(next) {
        if a.card_actor != b.card_actor || a.model != b.model || a.pose != b.pose || (a.scale - b.scale).abs() > 0.02 || a.color_flags != b.color_flags {
            return true;
        }
        if (Vec3::from(a.pos) - Vec3::from(b.pos)).length_squared() > move2 {
            return true;
        }
        let dot = (a.rot[0] * b.rot[0] + a.rot[1] * b.rot[1] + a.rot[2] * b.rot[2] + a.rot[3] * b.rot[3]).abs();
        if dot < rot_cos {
            return true;
        }
    }
    false
}

/// Apply the usual motion thresholds to upright proxies. A loose body
/// publishes all parts at once, including tiny rotations about a fixed pivot.
pub fn props_changed(prev: &[RtPropInstance], next: &[RtPropInstance]) -> bool {
    if prev.len() != next.len() {
        return true;
    }
    let move2 = DYN_PROP_MOVE_M * DYN_PROP_MOVE_M;
    for (a, b) in prev.iter().zip(next) {
        if a.model != b.model || a.variant != b.variant || a.orientation != b.orientation {
            return true;
        }
        if matches!(a.orientation, RtPropOrientation::Loose(_)) {
            if a.pos != b.pos || a.yaw != b.yaw {
                return true;
            }
            continue;
        }
        if (a.yaw - b.yaw).abs() > DYN_PROP_YAW_RAD {
            return true;
        }
        if (Vec3::from(a.pos) - Vec3::from(b.pos)).length_squared() > move2 {
            return true;
        }
    }
    false
}

/// Encode a dynamic instance slot index into a 24-bit TLAS `custom_data` word.
#[inline]
pub fn encode_dyn_custom_data(slot: u32) -> u32 {
    debug_assert!((slot as usize) < DYN_INST_CAP);
    RT_DYN_BIT | (slot & 0x7f_ffff)
}

/// Decode a TLAS `custom_data` word: `Some(slot)` for a dynamic instance, `None` for static geometry.
#[inline]
pub fn decode_dyn_custom_data(custom_data: u32) -> Option<u32> {
    (custom_data & RT_DYN_BIT != 0).then_some(custom_data & 0x7f_ffff)
}

/// Row-major 3x4 affine transform for a prop instance matching `props_types.wgsl::pr_rot(yaw, v * scale) + pos`.
pub fn prop_transform_3x4(pos: [f32; 3], yaw: f32, scale: [f32; 3]) -> [f32; 12] {
    let (s, c) = yaw.sin_cos();
    let [sx, sy, sz] = scale;
    [c * sx, 0.0, s * sz, pos[0], 0.0, sy, 0.0, pos[1], -s * sx, 0.0, c * sz, pos[2]]
}

/// Row-major 3x4 affine transform for a vehicle/agent instance matching `agents_types.wgsl::ag_rotate(rot, v * scale) + pos`.
pub fn agent_transform_3x4(pos: [f32; 3], rot: [f32; 4], scale: f32) -> [f32; 12] {
    let q = Quat::from_xyzw(rot[0], rot[1], rot[2], rot[3]);
    let q = if q.length_squared() > 1e-8 { q.normalize() } else { Quat::IDENTITY };
    affine_3x4(Mat3::from_quat(q) * scale, pos)
}

fn affine_3x4(m: Mat3, pos: [f32; 3]) -> [f32; 12] {
    [m.x_axis.x, m.y_axis.x, m.z_axis.x, pos[0], m.x_axis.y, m.y_axis.y, m.z_axis.y, pos[1], m.x_axis.z, m.y_axis.z, m.z_axis.z, pos[2]]
}

/// One cooked prop or vehicle model for the RT dynamic geometry pool.
#[derive(Clone, Debug)]
pub struct RtDynModel {
    pub model_id: u32,
    pub vertices: Vec<Vertex>,
    /// `(local_indices, part_flags)` pairs (`RT_DYN_PART_*`), one BLAS geometry each.
    pub parts: Vec<(Vec<u32>, u32)>,
    pub radius: f32,
}

/// A set of cooked prop or vehicle models handed to `RtScene::set_prop_library` / `set_agent_library`.
#[derive(Clone, Debug, Default)]
pub struct RtDynLibrary {
    pub models: Vec<RtDynModel>,
}

/// The source geometry determines which transforms the traced copy can use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RtPropOrientation {
    /// Independently posed geometry, such as a wind-deformed tree.
    #[default]
    YawOnly,
    /// An attached rigid mesh, still at its authored yaw.
    Rigid,
    /// Exactly the roll/pitch word written to the loose prop's raster instance.
    Loose(u32),
}

/// One nearby street tree or major street prop instance streamed to `RtScene::sync_props`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtPropInstance {
    pub orientation: RtPropOrientation,
    pub pos: [f32; 3],
    pub yaw: f32,
    pub scale: [f32; 3],
    pub model: u32,
    pub variant: u32,
    /// Optional linear RGB tint override (`[1.0; 3]` for neutral).
    pub color: [f32; 3],
}

impl RtPropInstance {
    /// Match pr_local / pr_afloat_turn / pr_rot. Scale in object space,
    /// roll about +Z, pitch about +X, then turn by the world yaw.
    pub fn transform(&self) -> [f32; 12] {
        let RtPropOrientation::Loose(word) = self.orientation else {
            return prop_transform_3x4(self.pos, self.yaw, self.scale);
        };
        let unit = eo_props::boats::AFLOAT_STEP_RAD as f32;
        let roll = (word as i16) as f32 * unit;
        let pitch = (((word << 1) as i32) >> 17) as f32 * unit;
        let rotation = Mat3::from_euler(glam::EulerRot::YXZ, self.yaw, pitch, roll);
        affine_3x4(rotation * Mat3::from_diagonal(Vec3::from(self.scale)), self.pos)
    }
}

/// One nearby moving or parked vehicle instance streamed to `RtScene::sync_agents`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtAgentInstance {
    /// Optional stable simulation identity, independent of upload and TLAS order.
    pub card_actor: Option<crate::agents::CardActor>,
    pub pos: [f32; 3],
    pub rot: [f32; 4],
    pub scale: f32,
    pub model: u32,
    /// Paint colour as packed sRGB RGBA bytes (`GpuAgent::color`).
    pub color: u32,
    /// Agent flags (`GpuAgent::flags`: braking, parked, headlamps, in-bore, etc.).
    pub flags: u32,
}

/// One nearby pedestrian instance streamed to `RtScene::sync_people`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtPersonInstance {
    /// Optional stable simulation identity, independent of upload and TLAS order.
    pub card_actor: Option<crate::agents::CardActor>,
    pub pos: [f32; 3],
    pub rot: [f32; 4],
    pub scale: f32,
    pub model: u32,
    /// Quantized pose index `0..RT_PERSON_POSES` (0=idle, 1=walk-L, 2=walk-R, 3=sit, 4=talk/phone).
    pub pose: u32,
    /// Linear RGB multiplier and a 24-bit wardrobe code, or zero for ordinary tints.
    pub color_flags: [f32; 4],
    pub flags: u32,
    /// Its index in the frame's agent buffer (`--rt-scene-match` skips the ones it poses).
    pub agent: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct RtDynInstGpu {
    /// Linear RGB tint (vehicles: paint; props: variant tint), w = vehicle flags or an exact 24-bit person wardrobe code.
    color_flags: [f32; 4],
    /// `[geo_base, kind (RT_DYN_KIND_*), extra_flags, pad]`
    meta: [u32; 4],
    /// `[world_pos.x, world_pos.y, world_pos.z, approx_radius]`
    pos_radius: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<RtDynInstGpu>() == DYN_INST_WORDS * 4);

#[derive(Clone, Copy, Debug, PartialEq)]
struct DynPlaced {
    card_actor: Option<crate::agents::CardActor>,
    dent_requested: bool,
    model_key: (u32, u32), // (kind: RT_DYN_KIND_*, model_id)
    transform: [f32; 12],
    color_flags: [f32; 4],
    extra_flags: u32,
    pos: [f32; 3],
    scale_max: f32,
}

impl DynPlaced {
    /// Only the original rigid mesh has a stable local surface. A pending dent can still
    /// resolve to the whole model or to a previous copy in the published ray scene.
    fn card_transform(&self) -> Option<[f32; 12]> {
        (matches!(self.card_actor, Some(crate::agents::CardActor::Vehicle(_)))
            && self.model_key.0 == RT_DYN_KIND_VEHICLE
            && self.model_key.1 < crate::agents_dents_rays::FIRST_ID
            && !self.dent_requested
            && self.scale_max > 0.
            && self.transform.iter().all(|x| x.is_finite()))
            .then_some(self.transform)
    }
}

struct DynModelEntry {
    /// Byte/element ranges already uploaded into `dyn_buf`.
    geo_base: u32,
    parts: Vec<(u32, u32, u32, u32, u32)>, // (first_vertex_abs, vertex_count, first_index_abs, index_count, part_flags)
    triangles: u64,
    radius: f32,
    blas: Option<wgpu::Blas>,
}

/// (`--rt-shadows`) A drawn model's leaf card twin in the leaf region (rt_leaf.rs).
struct LeafModelEntry {
    geo_base: u32,
    /// (first_vertex in 16-byte vertices from the buffer's start, vertex_count, first_index_abs, index_count, always opaque)
    parts: Vec<(u32, u32, u32, u32, bool)>,
    triangles: u64,
    blas: Option<wgpu::Blas>,
}

/// (`--rt-shadows`) The leaf region's state (None without `--rt-shadows`: no region, no twins).
#[derive(Default)]
struct LeafState {
    picks: HashMap<u32, crate::rt_leaf::RtLeafPick>,
    /// Mesh per prop at the last acceleration structure build.
    selected: Vec<Option<u32>>,
    models: HashMap<u32, LeafModelEntry>,
    geo_next: u32,
    vert_next: u32,
    idx_next: u32,
    /// Next free mask word (from `LEAF_MASK_BASE_W`, after the header).
    mask_next: u32,
    /// Card twins in the last TLAS build (after the dynamic instances).
    placed: usize,
    wind_owner: Option<wgpu::Buffer>,
    wind_slots: Vec<u32>,
    // Mesh and prop index of card twins surviving the last TLAS truncation.
    wind_twins: Vec<(u32, usize)>,
}

impl LeafState {
    fn sphere(&self, p: &RtPropInstance) -> Option<(&crate::rt_leaf::RtLeafPick, Vec3, f32)> {
        let pick = self.picks.get(&p.model)?;
        let [x, y, z] = pick.center;
        let m = p.transform();
        let center = Vec3::from_array([0, 4, 8].map(|i| m[i] * x + m[i + 1] * y + m[i + 2] * z + m[i + 3]));
        let radius = pick.radius * Vec3::from_array(p.scale).abs().max_element();
        Some((pick, center, radius))
    }

    fn select_mesh(&self, p: &RtPropInstance, eye: Vec3) -> Option<u32> {
        let (pick, center, radius) = self.sphere(p)?;
        Some(pick.mesh_at((eye.distance(center) - radius).max(0.0)))
    }
}

/// The scene's tunables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtSceneConfig {
    /// City instances within this of the camera (m, to their bounds). Regional
    /// sources are admitted together by the cut and retire together with it.
    pub scene_radius_m: f32,
    pub drop_radius_m: f32,
    /// Triangles built into BLASes a frame at most (the nearest first; one larger is built alone).
    pub build_triangles: u64,
    /// The kit's near rung in place of its mid rung where both are resident.
    pub kit_near: bool,
}

impl Default for RtSceneConfig {
    fn default() -> Self {
        Self { scene_radius_m: 420.0, drop_radius_m: 640.0, build_triangles: 400_000, kit_near: true }
    }
}

impl RtSceneConfig {
    pub fn from_env() -> Self {
        Self::default()
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({ "scene_radius_m": self.scene_radius_m, "drop_radius_m": self.drop_radius_m, "build_triangles": self.build_triangles, "kit_near": self.kit_near })
    }
}

/// One geometry of a BLAS: an indexed range of the shared arena (absolute
/// vertex and index positions) and what its hit reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtGeom {
    pub base_vertex: u32,
    pub vertex_count: u32,
    pub first_index: u32,
    pub index_count: u32,
    /// The object's material (the kit palette's first entry for a kit building).
    pub material: u32,
    /// `ObjectKind` (bits 0-7) and `UV0_CUTOUT` (31).
    pub kind: u32,
}

/// Private to the traced geometry table. Leave the shared raster object
/// bits alone, especially bit 20 of its material (also pane transmittance).
const UV0_CUTOUT: u32 = 1 << 31;

/// What a BLAS is built from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RtKey {
    /// A static cell (`CELL_M` grid).
    Cell(i32, i32),
    /// A replaceable near grove crown or trunk, keyed by its initial object row.
    Grove(u32),
    /// A kit tile's rung (kit.rs `RUNG_NEAR`, `RUNG_MID`).
    Kit(u32, u8),
    /// A hand-built model (its first object).
    Model(u32),
    /// (`--supermarket`) A chunk of the initial table's traced static models (`set_traced_models`).
    StaticModel(u32),
    /// A streamed near street tile by its LOD group (`LOD_STREET_NEAR`: the cambered
    /// carriageway, kerbs, sidewalks, crosswalks, paint, banks and the street ground).
    Street(u32),
    /// (`--rt-near-streets`) A street tile's static far strips by the same LOD group
    /// (`LOD_STREET_FAR`; suppressed where `RtKey::Street` of the group is built).
    StreetFar(u32),
    /// A 128 m cell of `LOD_KIT_BOX` far building stand-ins (suppressed where `RtKey::Kit` is built).
    FarBox(i32, i32),
    /// An authored building's `LOD_FAR` stand-in box by `lod_group` (suppressed where `RtKey::Model` is built).
    FarAuthored(u32),
    /// (`--trace-authored`) Near opaque details of registered models, separate
    /// from always-drawn geometry so the detail range can retire independently.
    AuthoredDetail(u32),
    /// (`--rt-scene-match`) A grade-separated road tile's streamed near level by `lod_group`
    /// (structures.rs, once its upload lands).
    StructureNear(u32),
    /// (`--rt-scene-match`) A grade-separated road tile's static far level by `lod_group`, out of
    /// the static cells (suppressed where `RtKey::StructureNear` of its group is built).
    StructureFar(u32),
}

impl RtKey {
    fn within_scene(self, distance: f32, radius: f32) -> bool {
        distance <= radius && (!matches!(self, Self::AuthoredDetail(_)) || distance <= AUTHORED_DETAIL_M)
    }
}

/// Reverse index of the vertices actually read by each authored BLAS. Two
/// draws can share a base vertex, skip vertices or share a boundary, so the
/// validation range `base_vertex..base_vertex+vertex_count` isn't sufficient.
#[derive(Clone, Copy)]
struct VertexSpan {
    first: u32,
    end: u32,
    max_end: u32,
    key: RtKey,
}

#[derive(Default)]
struct AuthoredMotion {
    spans: Vec<VertexSpan>,
    /// Allocated only for vertices written by the host. A stationary faregate
    /// can receive identical poses every frame, and tint-only writes don't
    /// change the acceleration structure.
    last: HashMap<(RtKey, u32), [f32; 3]>,
}

/// Temporary selection at the initial scene upload. Only keys with
/// actual reverse-index spans have a motion notification path.
pub(crate) struct InitialHistory {
    monitored: HashSet<RtKey>,
    index: crate::rt_gi::lumen::history::Index,
}

impl InitialHistory {
    pub(crate) fn for_key(&self, key: RtKey) -> Option<&crate::rt_gi::lumen::history::Index> {
        self.monitored.contains(&key).then_some(&self.index)
    }
}

impl AuthoredMotion {
    fn history_sources(&self, objects: &[GpuObject]) -> Option<InitialHistory> {
        if self.spans.is_empty() { return None; }
        Some(InitialHistory {
            monitored: self.spans.iter().map(|s| s.key).collect(),
            index: crate::rt_gi::lumen::history::Index::new(objects, 0),
        })
    }

    fn register(&mut self, cells: &[(RtKey, Vec<RtGeom>, Vec3, Vec3)], indices: &[u32]) {
        let mut vertices = Vec::new();
        for &(key, ref geoms, ..) in cells {
            if !matches!(key, RtKey::StaticModel(_) | RtKey::AuthoredDetail(_)) {
                continue;
            }
            // One chunk's indices at a time. Keep only disjoint runs.
            vertices.clear();
            for g in geoms {
                let first = g.first_index as usize;
                if let Some(ix) = indices.get(first..first + g.index_count as usize) {
                    vertices.extend(ix.iter().map(|&i| g.base_vertex + i));
                }
            }
            vertices.sort_unstable();
            for &v in &vertices {
                if let Some(s) = self.spans.last_mut()
                    && s.key == key && v <= s.end
                {
                    s.end = s.end.max(v + 1);
                } else {
                    self.spans.push(VertexSpan { first: v, end: v + 1, max_end: 0, key });
                }
            }
        }
        self.spans.sort_unstable_by_key(|s| s.first);
        let mut max_end = 0;
        for s in &mut self.spans {
            max_end = max_end.max(s.end);
            s.max_end = max_end;
        }
    }

    fn edits(&mut self, first: u32, vertices: &[Vertex], mut moved: impl FnMut(RtKey)) {
        let end = first + vertices.len() as u32;
        let at = self.spans.partition_point(|s| s.max_end <= first);
        for span in &self.spans[at..] {
            if span.first >= end {
                break;
            }
            let mut changed = false;
            for i in span.first.max(first)..span.end.min(end) {
                let pos = vertices[(i - first) as usize].pos;
                changed |= self.last.insert((span.key, i), pos) != Some(pos);
            }
            if changed {
                moved(span.key);
            }
        }
    }
}

struct Built {
    blas: wgpu::Blas,
    // A new build can reuse the key, handle and hit table. Record its
    // ordinal and all subsequent in-place geometry submissions separately.
    build_serial: u64,
    geometry_updates: u64,
    /// Rebuild before putting this source back into a TLAS.
    moved: bool,
    table_at: u32,
    table_len: u32,
    /// Where its own coordinates begin (local.rs).
    origin: Vec3,
    /// Made with `ALLOW_UPDATE` (moved.rs).
    updatable: bool,
}

/// The pending kit upload owns its card plan and vertex ranges together.
pub(crate) struct KitRegistration {
    key: RtKey,
    geoms: Vec<RtGeom>,
    min: Vec3,
    max: Vec3,
    plan: Option<Box<CardPlan>>,
    ranges: Option<moved::WideRanges>,
}

enum Registration<'a> {
    Model(u32),
    History(&'a crate::rt_gi::lumen::history::Index),
    Kit(moved::WideRanges),
}

struct Entry {
    geoms: Vec<RtGeom>,
    // Lives and retires with this upload, including when the base is recycled.
    model_group: Option<u32>,
    min: Vec3,
    max: Vec3,
    triangles: u64,
    // Revoked on a failed camera admission or vertex edit. A new registration
    // gets its own attempt even when the key and GPU ranges are reused.
    card_eligible: bool,
    built: Option<Built>,
}

impl Entry {
    fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    fn ready(&self) -> bool {
        self.built.as_ref().is_some_and(|b| !b.moved)
    }

    fn distance(&self, p: Vec3) -> f32 {
        (self.min - p).max(p - self.max).max(Vec3::ZERO).length()
    }
}

fn static_sizes(geoms: &[RtGeom]) -> Vec<wgpu::BlasTriangleGeometrySizeDescriptor> {
    geoms
        .iter()
        .map(|g| wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: g.vertex_count,
            index_format: Some(wgpu::IndexFormat::Uint32), index_count: Some(g.index_count),
            flags: if g.kind & UV0_CUTOUT != 0 {
                wgpu::AccelerationStructureGeometryFlags::empty()
            } else {
                wgpu::AccelerationStructureGeometryFlags::OPAQUE
            },
        })
        .collect()
}

/// What the pass did, for the bench JSON (`RtGi::stats`).

/// What the scene did, for the bench JSON (`RtScene::stats`).
#[derive(Clone, Copy, Debug, Default)]
pub struct RtSceneStats {
    pub updates: u64,
    pub entries: usize,
    pub blas_built: usize,
    pub blas_triangles: u64,
    pub instances: usize,
    pub instance_triangles: u64,
    pub tlas_builds: u64,
    pub blas_builds: u64,
    pub built_triangles: u64,
    pub most_triangles_a_frame: u64,
    pub blas_dropped: u64,
    pub dyn_people: usize,
    pub dyn_verts_used: u32,
    pub dyn_indices_used: u32,
    pub dyn_geos_used: u32,
    pub dyn_dropped_models: u64,
    /// Models the libraries offered and models with a traced copy, and the caps in force.
    pub dyn_models_asked: u64,
    pub dyn_models_in: usize,
    pub dyn_vert_cap: usize,
    pub dyn_idx_cap: usize,
    /// (`--dented-car-rays`) The dented cars that want a dented copy, and those that have one.
    pub dented_cars: [usize; 2],
    /// Props within the traced radius (the nearest `MAX_RT_PROPS` are kept), and the instances
    /// the last TLAS was asked for, against `DYN_INST_CAP`.
    pub props_in_reach: usize,
    pub dyn_instances_asked: usize,
    /// (`--rt-near-streets`) the last TLAS's near street packs, their triangles, and the
    /// street tiles' far strips traced (`RtKey::StreetFar` not hidden by a built pack).
    pub street_instances: usize,
    pub street_triangles: u64,
    pub street_far_instances: usize,
    far_tiles: crate::reflected_city::Residency,
    /// (`--rt-shadows`, rt_leaf.rs) the leaf card twins: models uploaded and dropped (region
    /// full), the region's vertices, indices and mask words used, and twins in the last TLAS.
    pub leaf_models: usize,
    pub leaf_dropped_models: u64,
    pub leaf_geos_used: u32,
    pub leaf_verts_used: u32,
    pub leaf_indices_used: u32,
    pub leaf_mask_words: u32,
    pub leaf_instances: usize,
    /// The twins the last TLAS was asked for: the farthest are left out where the list is full.
    pub leaf_instances_asked: usize,
    /// Trees within [`LEAF_COUNT_M`] of the eye at the last TLAS, and those of them traced as
    /// their stand-in for want of leaf cards.
    pub leaf_trees: [[u32; 2]; 2],
    wind: wind::Stats,
    /// (`--rt-scene-match`) the skin pass's slots (0 without it), the bodies it posed into the last
    /// TLAS and their triangles, the slots' BLAS triangle capacity, and its words past the shared pool.
    pub skin_slots: usize,
    pub skin_people: usize,
    pub skin_triangles: u64,
    pub skin_capacity_triangles: u64,
    pub skin_region_bytes: u64,
    pub skin_colour_bytes: u64,
}

impl RtSceneStats {
    /// The traced copies' room, for the running game's status: the models that found none (they
    /// are missing from every ray) and what each pool holds of its size.
    pub fn room(&self) -> serde_json::Value {
        let of = |used: u32, cap: usize| serde_json::json!([used, cap]);
        serde_json::json!({
            "dropped_models": self.dyn_dropped_models,
            "far_tiles": self.far_tiles.report(),
            "models_asked": self.dyn_models_asked,
            "models_in": self.dyn_models_in,
            "dented_cars_and_with_copies": self.dented_cars,
            "props_in_reach": of(self.props_in_reach as u32, MAX_RT_PROPS),
            "instances_asked": of(self.dyn_instances_asked as u32, DYN_INST_CAP),
            "instance_cap_reached": self.dyn_instances_asked > DYN_INST_CAP,
            "instances": of(self.instances as u32, MAX_INSTANCES as usize),
            "leaf_instances_and_asked": [self.leaf_instances, self.leaf_instances_asked],
            "dropped_leaf_models": self.leaf_dropped_models,
            "trees_and_without_leaves": { "60_m": self.leaf_trees[0], "150_m": self.leaf_trees[1] },
            "room": {
                "leaf_parts": of(self.leaf_geos_used, LEAF_GEO_CAP),
                "parts": of(self.dyn_geos_used, DYN_GEO_CAP),
                "vertices": of(self.dyn_verts_used, self.dyn_vert_cap),
                "indices": of(self.dyn_indices_used, self.dyn_idx_cap),
                "leaf_vertices": of(self.leaf_verts_used, LEAF_VERT_CAP),
                "leaf_indices": of(self.leaf_indices_used, LEAF_IDX_CAP),
                "leaf_mask_words": of(self.leaf_mask_words, LEAF_MASK_CAP),
            },
        })
    }

    pub fn json(&self) -> serde_json::Value {
        let mut v = self.json_base();
        v["far_tiles"] = self.far_tiles.report();
        if let Some(wind) = self.wind.json() { v["wind_leaf_shadows"] = wind; }
        if self.skin_slots > 0 {
            v["skin"] = serde_json::json!({
                "slots": self.skin_slots, "people": self.skin_people, "triangles": self.skin_triangles,
                "capacity_triangles": self.skin_capacity_triangles, "region_bytes": self.skin_region_bytes, "colour_bytes": self.skin_colour_bytes,
            });
        }
        v
    }

    fn json_base(&self) -> serde_json::Value {
        serde_json::json!({
            "updates": self.updates, "entries": self.entries,
            "blas_built": self.blas_built, "blas_triangles": self.blas_triangles,
            "instances": self.instances, "instance_triangles": self.instance_triangles,
            "tlas_builds": self.tlas_builds, "blas_builds": self.blas_builds, "built_triangles": self.built_triangles,
            "most_triangles_built_a_frame": self.most_triangles_a_frame, "blas_dropped": self.blas_dropped,
            "dyn_people": self.dyn_people,
            "dyn_verts_used": self.dyn_verts_used, "dyn_indices_used": self.dyn_indices_used,
            "dyn_geos_used": self.dyn_geos_used, "dyn_dropped_models": self.dyn_dropped_models,
            "street_instances": self.street_instances, "street_triangles": self.street_triangles,
            "street_far_instances": self.street_far_instances,
            "leaf_models": self.leaf_models, "leaf_dropped_models": self.leaf_dropped_models,
            "leaf_verts_used": self.leaf_verts_used, "leaf_indices_used": self.leaf_indices_used,
            "leaf_mask_words": self.leaf_mask_words, "leaf_instances": self.leaf_instances,
        })
    }
}

const SPATIAL_CELL_M: f32 = 256.0;
const SPATIAL_MAX_CELLS: i64 = 16;

/// The props the traced scene takes, nearest first (squared distance, index), and how many are in
/// reach. The instance list is filled in this order, so where it is full the farthest are left out.
fn nearest_props(eye: Vec3, instances: &[RtPropInstance]) -> (Vec<(f32, usize)>, usize) {
    let r2 = RT_PROP_RADIUS_M * RT_PROP_RADIUS_M;
    let mut ranked: Vec<(f32, usize)> = instances
        .iter().enumerate()
        .filter_map(|(i, p)| {
            let d2 = (Vec3::from(p.pos) - eye).length_squared();
            (d2 <= r2).then_some((d2, i))
        })
        .collect();
    let in_reach = ranked.len();
    if ranked.len() > MAX_RT_PROPS {
        ranked.select_nth_unstable_by(MAX_RT_PROPS, |a, b| a.0.total_cmp(&b.0));
        ranked.truncate(MAX_RT_PROPS);
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    (ranked, in_reach)
}

/// Coarse 256 m XZ spatial index for static `RtScene` entries so per-frame `update_scene()`
/// queries only the ~25 local cells overlapping `scene_radius_m` instead of scanning all
/// ~16k citywide `Cell` / `FarBox` / `FarAuthored` entries three times per frame.
#[derive(Default)]
struct SpatialGrid {
    cells: HashMap<(i32, i32), Vec<RtKey>>,
    large: Vec<RtKey>,
}

impl SpatialGrid {
    fn cell_bounds(min: Vec3, max: Vec3) -> Option<(i32, i32, i32, i32)> {
        if !min.is_finite() || !max.is_finite() {
            return None;
        }
        let mn = min.min(max);
        let mx = min.max(max);
        let x0 = (mn.x / SPATIAL_CELL_M).floor() as i32;
        let x1 = (mx.x / SPATIAL_CELL_M).floor() as i32;
        let z0 = (mn.z / SPATIAL_CELL_M).floor() as i32;
        let z1 = (mx.z / SPATIAL_CELL_M).floor() as i32;
        let nx = (x1 as i64 - x0 as i64 + 1).max(1);
        let nz = (z1 as i64 - z0 as i64 + 1).max(1);
        if nx.saturating_mul(nz) > SPATIAL_MAX_CELLS { None } else { Some((x0, x1, z0, z1)) }
    }

    fn insert(&mut self, key: RtKey, min: Vec3, max: Vec3) {
        let Some((x0, x1, z0, z1)) = Self::cell_bounds(min, max) else {
            self.large.push(key);
            return;
        };
        for gx in x0..=x1 {
            for gz in z0..=z1 {
                self.cells.entry((gx, gz)).or_default().push(key);
            }
        }
    }

    fn remove(&mut self, key: RtKey, min: Vec3, max: Vec3) {
        let Some((x0, x1, z0, z1)) = Self::cell_bounds(min, max) else {
            if let Some(i) = self.large.iter().position(|k| *k == key) {
                self.large.swap_remove(i);
            }
            return;
        };
        for gx in x0..=x1 {
            for gz in z0..=z1 {
                if let Some(v) = self.cells.get_mut(&(gx, gz)) {
                    if let Some(i) = v.iter().position(|k| *k == key) {
                        v.swap_remove(i);
                    }
                    if v.is_empty() {
                        self.cells.remove(&(gx, gz));
                    }
                }
            }
        }
    }

    fn query_radius(&self, eye: Vec3, radius: f32, out: &mut Vec<RtKey>) {
        out.clear();
        let x0 = ((eye.x - radius) / SPATIAL_CELL_M).floor() as i32;
        let x1 = ((eye.x + radius) / SPATIAL_CELL_M).floor() as i32;
        let z0 = ((eye.z - radius) / SPATIAL_CELL_M).floor() as i32;
        let z1 = ((eye.z + radius) / SPATIAL_CELL_M).floor() as i32;
        let mut seen: HashSet<RtKey> = HashSet::new();
        for &k in &self.large {
            if seen.insert(k) {
                out.push(k);
            }
        }
        for gx in x0..=x1 {
            for gz in z0..=z1 {
                if let Some(v) = self.cells.get(&(gx, gz)) {
                    for &k in v {
                        if seen.insert(k) {
                            out.push(k);
                        }
                    }
                }
            }
        }
    }
}

/// The city streams around the eye. A regional worker already bounded the
/// full set, including off-camera casters and reflection targets. Eye
/// distance still orders their builds, but cannot remove them from the cut.
fn wanted_static(entries: &HashMap<RtKey, Entry>, eye: Vec3, city: Option<(&SpatialGrid, f32)>) -> Vec<(f32, RtKey)> {
    let Some((grid, radius)) = city else {
        return entries.iter().map(|(&key, entry)| (entry.distance(eye), key)).collect();
    };
    let mut candidates = Vec::with_capacity(256);
    grid.query_radius(eye, radius, &mut candidates);
    candidates.into_iter().filter_map(|k| {
        let e = entries.get(&k)?;
        let d = e.distance(eye);
        // Prefer an edited, resident object to an initial build.
        // A changed BLAS awaiting budget cannot contribute stale hits.
        let priority = if e.built.as_ref().is_some_and(|b| b.moved) { -1.0 } else { d };
        k.within_scene(d, radius).then_some((priority, k))
    }).collect()
}

/// Skinning is mandatory every frame. It consumes space, but cannot
/// count as progress on any of the three queues of unbuilt geometry.
struct BuildBudget {
    left: u64,
    posed_reserve: u64,
    discretionary: u64,
    pressure: u64,
}

impl BuildBudget {
    fn new(limit: u64, skin: u64, groves: u64, posed_reserve: u64) -> Self {
        Self {
            left: limit.saturating_sub(skin).saturating_sub(groves),
            posed_reserve,
            discretionary: groves,
            pressure: 0,
        }
    }

    fn take(&mut self, triangles: u64) -> bool {
        // Remember demand even at zero remaining budget and on a successful
        // retry. Sustained cold loads should not repeatedly evict warm pairs.
        self.pressure = self.pressure.max(triangles);
        if triangles > self.left.saturating_sub(self.posed_reserve) && self.discretionary != 0 {
            return false;
        }
        // One indivisible job may borrow the pose reserve or exceed the
        // remaining budget when it is the only discretionary build.
        self.left = self.left.saturating_sub(triangles);
        self.discretionary += triangles;
        true
    }
}

struct SceneState {
    /// (moved.rs) which entry reads which vertices, and which of them moved.
    moves: moved::Moves,
    history_owners: Option<Box<crate::rt_gi::lumen::history::Owners>>,
    entries: HashMap<RtKey, Entry>,
    spatial: SpatialGrid,
    /// Keys whose `Entry::built` is `Some(_)` (~50-160 entries vs ~16k total `entries`).
    built_set: HashSet<RtKey>,
    /// (`--reflected-city`) The far boxes past the detailed scene, for mirror rays alone.
    far_city: crate::reflected_city::FarCity,
    /// (`--mirrored-windows`) Which building each geometry of a kit tile is.
    windows: crate::mirrored_windows::Rows,
    table: RangeAlloc,
    /// The static TLAS instances as last built (key order).
    instances: Vec<RtKey>,
    lumen_ownership: Option<u64>,
    fixed_reference: Option<Box<fixed_reference::Sequence>>,
    /// Number of dynamic instances placed in the last TLAS build (slots `instances.len()..`).
    dyn_count: usize,
    grove_owners: Vec<grove::Owner>,
    grove_origin: Option<(crate::cluster_draw::PresentedFrame, u64, u64)>,
    grove_pairs: HashMap<RtKey, RtKey>,
    grove_pressure: grove::Pressure,
    /// Dynamic model pool (`(RT_DYN_KIND_*, model_id)` -> uploaded mesh + BLAS).
    dyn_models: HashMap<(u32, u32), DynModelEntry>,
    /// (`--dented-car-rays`) which of them are dented cars' own copies; empty without one.
    dented: dented::Pool,
    dyn_geo_next: u32,
    dyn_vert_next: u32,
    dyn_idx_next: u32,
    /// (`--whole-traced-props`) shared index lists and the second stretch.
    room: room::Room,
    /// (`--rt-shadows`) the leaf card twins (rt_leaf.rs); None without the region.
    leaf: Option<LeafState>,
    wind_witness: wind::Witness,
    posed: Option<posed::State>,
    /// The geometry table entries the libraries may take (`DYN_GEO_CAP`; less the skin slots' with `--rt-scene-match`).
    dyn_geo_cap: usize,
    /// (`--rt-scene-match`) this frame's posed bodies (`skin_people`; empty without it).
    skin_active: Vec<crate::rt_match::SkinPick>,
    player_pending: Option<crate::rt_match::player::Pending>,
    player_extra: u64,
    // One observation may be consumed by exactly one scene update.
    player_offer: Option<Box<crate::rt_match::player::admission::Offer>>,
    player_record: Option<std::sync::Arc<crate::rt_match::player::admission::Published>>,
    /// A change of ownership between skinned and quantized bodies must
    /// reach the TLAS before the next ray, even if the last slot emptied.
    skin_changed: bool,
    /// Latest nearby prop, vehicle & pedestrian snapshots synced from CPU.
    props: Vec<RtPropInstance>,
    agents: Vec<RtAgentInstance>,
    people: Vec<RtPersonInstance>,
    dyn_dirty: bool,
    /// Frame sequence and throttling counters to avoid rebuilding TLAS on every minor vehicle tick.
    frame_seq: u64,
    last_tlas_frame: u64,
    last_agent_sync_frame: u64,
    agents_synced_once: bool,
    last_people_sync_frame: u64,
    people_synced_once: bool,
    dyn_tlas_min_gap: u64,
    tlas_live: bool,
    stats: RtSceneStats,
    /// Shore-masked Bay/Pacific water uniform state (binding 15).
    water_params: RtWaterParams,
    static_changes: Option<StaticChanges>,
    /// (`--local-light-updates`) boxes where the static set changed since the radiance cache last
    /// asked: they order its work, nothing is correct or wrong by them.
    probe_changes: Vec<(Vec3, Vec3)>,
    water_shore_ready: bool,
    /// (`--interior-pbr`) the market's box's rows (None: none) and its practicals' scale and count.
    interior_box_gpu: Option<[[f32; 4]; 3]>,
    interior_params: RtInteriorParams,
    interior_light_count: u32,
}

/// The traced scene (made only with a tracing pass on a device with ray queries).
pub struct RtScene {
    pub(crate) regional: bool,
    /// (`--radiance-motion-moving-only`) statics lack the moving mask bit.
    split_masks: bool,
    /// Something static changed a hit since the guard last traced everything.
    statics_dirty: std::sync::atomic::AtomicBool,
    history_bound: bool,
    surface_cache: Option<crate::rt_gi::lumen::scene::SurfaceCache>,
    pub config: RtSceneConfig,
    device: wgpu::Device,
    queue: wgpu::Queue,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    material_buf: wgpu::Buffer,
    look_buf: wgpu::Buffer,
    geo_buf: wgpu::Buffer,
    layer_mean_buf: wgpu::Buffer,
    dyn_buf: wgpu::Buffer,
    dyn_prefix: u64,
    grove_layout: Option<grove::Layout>,
    albedo_samp: wgpu::Sampler,
    kit_albedo_view: wgpu::TextureView,
    kit_finish_views: Option<[wgpu::TextureView; 2]>,
    cloud_refl_view: wgpu::TextureView,
    water_field_tex: wgpu::Texture,
    water_field_view: wgpu::TextureView,
    water_samp: wgpu::Sampler,
    water_buf: wgpu::Buffer,
    /// Read-only `SkyGpu::lights_buffer()` (`array<SkyLight>`, binding 16, compute-only;
    /// 64 B dummy buffer until `bind_local_lights` is called).
    local_lights_buf: wgpu::Buffer,
    /// Read-only `SkyGpu::light_count_buffer()` (`array<u32>`, binding 17, compute + fragment;
    /// 32 B zeroed dummy buffer until `bind_local_lights` is called).
    local_count_buf: wgpu::Buffer,
    /// The unmodified roster and count. Fragment traces fetch Group 1's `sky_lights`
    /// and must never use another roster's count, order or spatial bins.
    sky_lights_buf: wgpu::Buffer,
    sky_count_buf: wgpu::Buffer,
    /// (`--rt-dynamic-lights`) GPU merge pass and dynamic vehicle emitter buffers (None when off).
    dyn_lights_gpu: Option<crate::rt_dynamic_lights::RtDynamicLightsGpu>,
    /// Daytime bore and explicitly lit vehicles can have no corresponding sky beam.
    di_dynamic_only: AtomicBool,
    /// (`--rt-dynamic-lights`) Pre-allocated zero-allocation per-frame vehicle emitter extractor.
    dyn_lights_extractor: Mutex<crate::rt_dynamic_lights::RtDynamicLightsExtractor>,
    /// (`--interior-pbr`) rt_scene.wgsl binding 8 (made only with its code compiled in).
    interior_buf: Option<wgpu::Buffer>,
    compiled_features: crate::look::ShaderFeatures,
    native_cache: bool,
    pub(crate) lumen_attached: bool,
    /// (`--interior-volumes`) rt_scene.wgsl binding 18 (compute-only; `blend-rt` reads Group 1's `lx_interiors`).
    interior_volumes_buf: Option<wgpu::Buffer>,
    tlas: Mutex<wgpu::Tlas>,
    tlas_refit: refit::Whole,
    /// (`--local-ray-structures`) the build transforms
    local: local::Rows,
    bgl: wgpu::BindGroupLayout,
    bg: wgpu::BindGroup,
    /// Direct car fragments need binding 5 visible, unlike city blend.
    car_fragment_bg: Option<wgpu::BindGroup>,
    /// Group 2 layout/bind group for city `draw-blend-rt`: identical to `bgl`/`bg` except
    /// binding 5 (`rt_mats`) is `COMPUTE`-only because Group 0 binding 2 already binds `materials`,
    /// freeing 1 fragment buffer slot under Apple Metal's 29-buffer stage limit.
    city_blend_bgl: wgpu::BindGroupLayout,
    city_blend_bg: wgpu::BindGroup,
    state: Mutex<SceneState>,
    authored_motion: Option<Mutex<AuthoredMotion>>,
    /// (`--rt-scene-match`) the skin pass and its slots, made when the agents attach (`attach_skin`).
    skin: std::sync::OnceLock<crate::rt_match::RtSkinGpu>,
    /// Bytes allocated on the GPU (the tables, means, shore field and dynamic pool; BLASes counted by triangle).
    pub bytes: u64,
}

/// What the renderer hands the scene at its creation.
pub struct RtSceneInit<'a> {
    pub vertex_buf: &'a wgpu::Buffer,
    pub index_buf: &'a wgpu::Buffer,
    pub material_buf: &'a wgpu::Buffer,
    pub look_buf: &'a wgpu::Buffer,
    /// The kit texture array's albedo (`D2Array`, sRGB) for textured facade & UV0 hits
    /// (rt_scene.wgsl binding 9; falls back to `rt_layer_mean` when `None`).
    pub kit_albedo_view: Option<&'a wgpu::TextureView>,
    /// The linear ORM array sharing the albedo layer indices and mip hierarchy.
    pub kit_orm_view: Option<&'a wgpu::TextureView>,
    pub kit_normal_view: Option<&'a wgpu::TextureView>,
    /// Kit map layers (the mean albedo table's length).
    pub kit_layers: u32,
}

/// rt_scene.wgsl: group 0 of every tracing pipeline and the hit's shading.
pub const SCENE_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("rt_scene.wgsl"));

pub(crate) fn selected_scene() -> String {
    let mut source = crate::reflected_city::masks(lamp_table::shader(crate::look::sf_select(&SCENE_WGSL)));
    if crate::pbr_pipeline::rt_wardrobe() {
        crate::agents::rt_wardrobe::specialize(&mut source);
    }
    let eb = rt_emissive_bounce();
    source.push_str(&format!("\nconst RT_EMISSIVE_BOUNCE: bool = {eb};\n"));
    let features = crate::look::shader_features();
    if features.source_lighting {
        // Primary DI, probes and reflected hits all read the same candela
        // record. Compile the clustered one-sided window factor once.
        let bay = crate::wgsl!("sky_light.wgsl")
            .split_once("// shared bay begin").unwrap().1
            .split_once("// shared bay end").unwrap().0;
        source.push_str(&crate::look::sf_select(bay));
    }
    const REGION_FINISH_HOOK: &str = "    // REGION_TRACE_FINISH\n";
    if features.planet_trace_finishes {
        // A regional cut reuses the city's compiled tracing pipelines. The
        // per-view marker skips the added material query for every SF hit.
        let mut code = String::from(r#"
    if (kind == 1u && g.material == 0u && lk_regional_view()) {
        let ids = vec3u(i0, g.base_vertex + rt_idx[at + 1u], g.base_vertex + rt_idx[at + 2u]);
        let mapped = rt_terrain_finish(ids, p0, p1, p2, h.barycentrics, look.cam_pos.xyz);
        if (mapped.cover > 0.) {
            r.albedo = mix(r.albedo, mapped.mean.rgb, mapped.cover);
"#);
        if features.surface_lighting {
            // Regional terrain material zero is a dielectric (rough .9,
            // metal 0). Keep low tiers' RtHit ABI independent of this branch.
            code.push_str(r#"
            r.rough = mix(r.rough, mapped.mean.w, mapped.cover);
            r.conductor_f0 = r.albedo;
"#);
        }
        code.push_str("        }\n    }\n");
        // Shader source drift must surface as a build error, not silently
        // claim the optional material route is active.
        if source.matches(REGION_FINISH_HOOK).count() != 1 {
            source.push_str("\nINVALID_REGIONAL_TRACE_FINISH_HOOK\n");
        } else {
            source = source.replace(REGION_FINISH_HOOK, &code);
        }
        source.push_str(&crate::planet::trace_finish_query_shader());
    } else {
        source = source.replace(REGION_FINISH_HOOK, "");
    }
    if features.trace_authored && features.park_aaa {
        source.push_str(&format!("const RT_UV0_CUTOUT: u32 = {UV0_CUTOUT}u;\n"));
    }
    if source.contains("fn rt_gilt_finish(") {
        let gc = &eo_landmarks::LandmarksJs::get().surfaces.kinds["gilded-cladding"];
        let n = |key| eo_landmarks::data::num(gc, key);
        let (rough, metal) = if eo_landmarks::towers_level() >= 4 {
            (eo_landmarks::towers3::GILT4_ROUGHNESS, 1.0)
        } else {
            (n("giltRoughness"), n("giltMetalness"))
        };
        source.push_str(&format!(
            "\nconst RT_GILT: vec4f = vec4f({:.6}, {:.6}, {rough:.6}, {metal:.6});\n",
            n("warmFrom"), n("warmTo")
        ));
    }
    source
}

/// A tracing pass's shader source: the ray-query extension, the look's
/// common code, the street constants, the scene (rt_scene.wgsl), then `pass`.
pub fn module_source(pass: &str) -> String {
    module_source_for(pass, true)
}

// Opaque reflections bind the per-pane table just like a draw pass.
// Passes with a separate group 1 layout can leave this binding out.
pub(crate) fn module_source_for(pass: &str, surface_optics: bool) -> String {
    // (`--supermarket`, `--interior-pbr`, `--rt-refine`, `--unified-reflect`) their blocks (`// sf:`) with their code compiled in.
    let mut pass_sel = crate::look::sf_select(pass);
    crate::rt_gi::lumen::scene::regional_queries(&mut pass_sel);
    if pass_sel.contains("/* lrc:visibility */") {
        pass_sel=pass_sel.replace("/* lrc:visibility */ return false;", r#"
        let delta=probe-origin;
        let span=length(delta);
        if(span<=1e-5){return true;}
        return !rt_hit_ex(origin,delta/span,1e-5,span,false,span+1.).hit;"#);
    }
    let rt_pass_gi_fallback = if pass_sel.contains("const RT_PASS_GI") {
        ""
    } else if pass.contains("fn rt_trace(") {
        "const RT_PASS_GI: bool = true;\n"
    } else {
        "const RT_PASS_GI: bool = false;\n"
    };
    let lamp_faces_fallback = if pass_sel.contains("const RT_LAMP_FACES") { "" } else { "const RT_LAMP_FACES: bool = false;\n" };
    let mut scene = crate::rt_gi::lumen::scene::shader(selected_scene(), &pass_sel);
    if crate::canopy::measured() {
        scene = scene.replacen("const RT_CROWN_MEASURED: bool = false;", "const RT_CROWN_MEASURED: bool = true;", 1);
    }
    if eo_sky::shops::signs_lit() {
        scene = scene.replacen("const RT_SIGNS_LIT: bool = false;", "const RT_SIGNS_LIT: bool = true;", 1).replacen(
            "const RT_SIGN_DAY_UNITS: f32 = 0.0;",
            &format!("const RT_SIGN_DAY_UNITS: f32 = {:.6e};", 1.0 / eo_look::phys::lux_per_unit()),
            1,
        );
    }
    let mut pass_sel = share_card_lighting(pass_sel, &scene);
    crate::rooms_traced_light::module(&mut pass_sel, &mut scene);
    crate::ray_turf::module(&pass_sel, &mut scene);
    crate::room_lamp_body::module(&pass_sel, &mut scene);
    crate::room_lamp_limit::module(&pass_sel, &mut scene);
    crate::ray_true_albedo::module(&mut scene);
    crate::room_base::rays(&mut scene, crate::room_base::asked()); // (`--interior-light`)
    let mut common = crate::look::look_common_source();
    const START: &str = "// begin surface optics bindings";
    const END: &str = "// end surface optics bindings";
    if !surface_optics && let Some(start) = common.find(START) && let Some(end) = common[start..].find(END) {
        common.replace_range(start..start + end + END.len(), "");
    }
    format!(
        "enable wgpu_ray_query;\n{}\n{}\n{}{lamp_faces_fallback}{}\n{}",
        common,
        crate::look::street_constants_wgsl(),
        rt_pass_gi_fallback,
        scene,
        pass_sel,
    )
}

/// With radiosity (`lumen::scene::radiosity::direct`) a card hit keeps only its
/// direct light, which `sky` does not enter. The capture pass then needs one
/// light evaluation: its sky share is that light minus itself.
pub(crate) fn share_card_lighting(mut pass: String, scene: &str) -> String {
    const TWICE: &str = "value.sky = lc_lighting(h,o,d,1.) - base;";
    if pass.contains(TWICE) && scene.contains("out = clamp(h.albedo,vec3f(0.),vec3f(1.)) * (e/LK_PI);") {
        pass = pass.replace(TWICE, "value.sky = base - base;");
    }
    pass
}

/// `rt_scene.wgsl` remapped to bind group `group` for fragment-stage inline tracing
/// (`agents_rt` at `@group(3)`, or city `draw-blend-rt` via [`city_blend_trace_wgsl`] at `@group(2)`).
/// Drops the duplicate `look` uniform (binding 0), `rt_local_lights` (binding 16, reusing Group 1
/// `sky_lights`), and `rt_interiors` (binding 18, reusing Group 1 `lx_interiors`).
pub fn blend_trace_wgsl(group: u32) -> String {
    blend_trace_wgsl_ex(group, false)
}

/// Variant of [`blend_trace_wgsl`] for city `draw-blend-rt`, which already binds the identical
/// `material_buf` at `@group(0) @binding(2) materials`: strips `@group(group) @binding(5) rt_mats`
/// and routes `rt_fetch_mat` through `materials[mi]` to save 1 fragment buffer slot on Metal.
pub fn city_blend_trace_wgsl(group: u32) -> String {
    blend_trace_wgsl_ex(group, true)
}

fn blend_trace_wgsl_ex(group: u32, share_city_materials: bool) -> String {
    // The inline ray module can share a fragment with the clustered sky.
    // Its helper names must also be valid without that sky module.
    let selected = selected_scene().replace("sky_bay_", "rt_blend_bay_");
    let mut out = String::with_capacity(selected.len());
    out.push_str(&crate::lamp_glow::mirrors_wgsl()); // panes and paint mirror a lamp's face
    for line in selected.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if trimmed.starts_with("@group(0) @binding(0) var<uniform> look:")
            || (share_city_materials && trimmed.starts_with("@group(0) @binding(5) var<storage, read> rt_mats:"))
            || trimmed.starts_with("@group(0) @binding(16) var<storage, read> rt_local_lights:")
            || trimmed.starts_with("@group(0) @binding(18) var<storage, read> rt_interiors:")
        {
            continue;
        }
        if share_city_materials && trimmed.contains("// RT_BLEND_MAT_FETCH") {
            out.push_str(
                "    let cm = materials[mi];\n    return RtMat(cm.base, cm.emissive, cm.params, cm.layer, cm.flags, cm.rough_flatten, cm.thin_absorption);\n",
            );
            continue;
        }
        if trimmed.contains("// RT_BLEND_LIGHT_FETCH") {
            out.push_str(
                "    let sl = sky_lights[i];\n    return RtLocalLight(sl.pos, sl.intensity, sl.color, sl.range, sl.dir, sl.cos_outer, sl.cos_inner, sl.kind, sl.size, sl.pad);\n",
            );
            continue;
        }
        if trimmed.contains("// RT_BLEND_INTERIOR_FETCH") {
            out.push_str("    return lx_interiors[i];\n");
            continue;
        }
        out.push_str(&line.replace("@group(0)", &format!("@group({group})")));
    }
    out
}

/// Whether a static object of the initial table is traced (`RtKey::Cell`):
/// the terrain, the street's far strips and plazas, the structures' static
/// level, the landmarks' near and always-drawn meshes, the plain extrusions.
pub fn static_object_traced(o: &GpuObject) -> bool {
    static_cell_kind(o.kind & 255, o.lod_role)
}

/// Static cell source kinds shared by the TLAS and selected mesh cards.
/// The TLAS has already validated the LOD role at registration.
pub(crate) fn static_cell_kind(kind: u32, role: u32) -> bool {
    match kind {
        1 => true,
        6 | 7 | 11 | 12 => role == LOD_STREET_FAR || role == LOD_ALWAYS,
        9 | 10 => role == LOD_LANDMARK_NEAR || role == LOD_ALWAYS || role == crate::scene::LOD_LANDMARK_FINE,
        0 => role == LOD_ALWAYS,
        _ => false,
    }
}

/// (`--rt-scene-match`) A grade-separated road's far-level object (structures.rs): its deck
/// surface, paint and concrete at `LOD_STREET_FAR`, which the raster swaps for the near level.
fn is_structure_far(o: &GpuObject) -> bool {
    matches!(o.kind & 255, 11 | 12) && o.lod_role == LOD_STREET_FAR
}

fn cell_of(min: [f32; 3], max: [f32; 3]) -> (i32, i32) {
    let c = (Vec3::from(min) + Vec3::from(max)) * 0.5;
    ((c.x / CELL_M).floor() as i32, (c.z / CELL_M).floor() as i32)
}

/// The static cells of an initial object table: each traced object
/// (`static_object_traced`) with its vertex count from its indices (where
/// they are in `indices`; an object written later, the structures' static
/// level, gets the rest of the arena from its base vertex, which the build
/// validates and Metal does not read for indexed geometry). The opaque hand-built
/// models among `models` (`set_traced_models`: the walkable market's; empty, none)
/// join too, in `RtKey::StaticModel` chunks: spans over 10 m by the static cell,
/// the rest by an 8 m cell, each chunk capped in geometries and triangles.
/// (`--rt-scene-match`) The grade-separated roads' far level leaves the cells for an entry
/// per LOD group (`static_cells_with`).
pub fn static_cells(objects: &[GpuObject], indices: &[u32], vertex_capacity: u32, models: std::ops::Range<usize>) -> Vec<(RtKey, Vec<RtGeom>, Vec3, Vec3)> {
    static_cells_split(objects, indices, vertex_capacity, models, false)
}

/// Whether a static object is a street tile's far level (its own `RtKey::StreetFar`
/// source with `--rt-near-streets`): the street surface or its paint, or a
/// grade-separated road's deck or concrete, at the far level (street.rs and
/// structures.rs trace their near packs as `RtKey::Street` of the same LOD group).
fn is_street_far_strip(o: &GpuObject) -> bool {
    matches!(o.kind & 255, 6 | 7 | 11 | 12) && o.lod_role == LOD_STREET_FAR
}

/// `static_cells`, with `split_street_far` (`--rt-near-streets`) each street tile's
/// far strips in their own source by LOD group (`RtKey::StreetFar`), so the scene
/// can stop tracing them where the tile's near pack is built; off, they join the
/// cells as before.
pub fn static_cells_split(objects: &[GpuObject], indices: &[u32], vertex_capacity: u32, models: std::ops::Range<usize>, split_street_far: bool) -> Vec<(RtKey, Vec<RtGeom>, Vec3, Vec3)> {
    let slice = if models.is_empty() { &[][..] } else { std::slice::from_ref(&models) };
    static_cells_ranges(objects, indices, vertex_capacity, slice, split_street_far)
}

/// [`static_cells`], with the grade-separated roads' far level (`StructureDeck` and `Structure`
/// objects at `LOD_STREET_FAR`) as one `RtKey::StructureFar` entry per LOD group when
/// `structures_apart` (else in the cells, as before).
pub fn static_cells_with(objects: &[GpuObject], indices: &[u32], vertex_capacity: u32, models: std::ops::Range<usize>, structures_apart: bool) -> Vec<(RtKey, Vec<RtGeom>, Vec3, Vec3)> {
    let slice = if models.is_empty() { &[][..] } else { std::slice::from_ref(&models) };
    static_cells_ranges_opt(objects, indices, vertex_capacity, slice, false, structures_apart, None)
}

/// `static_cells_split` accepting multiple disjoint `ObjectKind::Model` ranges (e.g. supermarket,
/// gas station, underground subway station, playable house) without spanning unrelated models.
pub fn static_cells_ranges(objects: &[GpuObject], indices: &[u32], vertex_capacity: u32, models: &[std::ops::Range<usize>], split_street_far: bool) -> Vec<(RtKey, Vec<RtGeom>, Vec3, Vec3)> {
    static_cells_ranges_export(objects, indices, vertex_capacity, models, split_street_far, None)
}

pub(crate) fn static_cells_ranges_export(objects: &[GpuObject], indices: &[u32], vertex_capacity: u32, models: &[std::ops::Range<usize>], split_street_far: bool, sources: Option<&nanite::Sources>) -> Vec<(RtKey, Vec<RtGeom>, Vec3, Vec3)> {
    static_cells_ranges_opt(objects, indices, vertex_capacity, models, split_street_far, crate::rt_match::structures(), sources)
}

fn static_cells_ranges_opt(objects: &[GpuObject], indices: &[u32], vertex_capacity: u32, models: &[std::ops::Range<usize>], split_street_far: bool, structures_apart: bool, sources: Option<&nanite::Sources>) -> Vec<(RtKey, Vec<RtGeom>, Vec3, Vec3)> {
    // (launch switch, not the lab's toggle: the structures are made once)
    let moving = if moved::asked() { MOVING_VERTICES.lock().unwrap().clone() } else { Vec::new() };
    static_cells_from_ranges(objects, indices, vertex_capacity, models, split_street_far, structures_apart, &moving, sources)
}

#[cfg(test)]
fn static_cells_apart(objects: &[GpuObject], indices: &[u32], vertex_capacity: u32, models: &[std::ops::Range<usize>], split_street_far: bool, structures_apart: bool, moving: &[std::ops::Range<u32>]) -> Vec<(RtKey, Vec<RtGeom>, Vec3, Vec3)> {
    static_cells_from_ranges(objects, indices, vertex_capacity, models, split_street_far, structures_apart, moving, None)
}

/// The cells with the objects that read in `moving` (sorted, apart) in `RtKey::StaticModel`
/// chunks of their own, one set per 8 m cell; none, as before.
#[allow(clippy::too_many_arguments)]
fn static_cells_from_ranges(objects: &[GpuObject], indices: &[u32], vertex_capacity: u32, models: &[std::ops::Range<usize>], split_street_far: bool, structures_apart: bool, moving: &[std::ops::Range<u32>], sources: Option<&nanite::Sources>) -> Vec<(RtKey, Vec<RtGeom>, Vec3, Vec3)> {
    let mut movers: BTreeMap<(bool, i32, i32), Vec<(RtGeom, Vec3, Vec3)>> = BTreeMap::new();
    let mut cells: HashMap<(i32, i32), (Vec<RtGeom>, Vec3, Vec3)> = HashMap::new();
    let mut groves = Vec::new();
    let mut street_far: HashMap<u32, (Vec<RtGeom>, Vec3, Vec3)> = HashMap::new();
    let mut structure_far: HashMap<u32, (Vec<RtGeom>, Vec3, Vec3)> = HashMap::new();
    let trace_authored = !models.is_empty() && crate::look::shader_features().trace_authored;
    let mut model_buckets: BTreeMap<(bool, i32, i32, i32), Vec<(RtGeom, Vec3, Vec3)>> = BTreeMap::new();
    for (i, o) in objects.iter().enumerate() {
        let detail = trace_authored && o.lod_role == LOD_AUTHORED_DETAIL;
        let authored = o.object_kind() == 4 || (trace_authored && matches!(o.object_kind(), 9 | 10));
        let model = authored && (o.lod_role == LOD_ALWAYS || detail) && o.kind & BLEND_BIT == 0 && models.iter().any(|r| r.contains(&i));
        if o.index_count < 3 || o.copy != 0 || !(model || static_object_traced(o)) || o.base_vertex < 0 {
            continue;
        }
        let base = o.base_vertex as u32;
        if base >= vertex_capacity {
            continue;
        }
        let (first, count) = (o.first_index as usize, (o.index_count / 3 * 3) as usize);
        let (low, vertex_count) = if let Some(range) = sources.and_then(|s| s.range(i, o)) {
            range
        } else if let Some(ix) = indices.get(first..first + count) {
            if moving.is_empty() {
                let Some(end) = ix.iter().copied().max().and_then(|m| m.checked_add(1)) else { continue };
                (0, end)
            } else {
                let Some(bounds) = nanite::bounds(ix) else { continue };
                bounds
            }
        } else {
            (u32::MAX, vertex_capacity - base)
        };
        if vertex_count == 0 || vertex_count > vertex_capacity - base {
            continue;
        }
        let g = RtGeom { base_vertex: base, vertex_count, first_index: o.first_index, index_count: count as u32, material: o.material, kind: o.kind & 255 };
        let moves = !moving.is_empty() && low < vertex_count
            && meets(moving, base + low, base + vertex_count);
        if moves {
            let (mn, mx) = (Vec3::from(o.min), Vec3::from(o.max));
            let c = (mn + mx) * 0.5;
            let key = (detail, (c.x / STATIC_MODEL_CELL_M).floor() as i32, (c.z / STATIC_MODEL_CELL_M).floor() as i32);
            movers.entry(key).or_default().push((g, mn, mx));
            continue;
        }
        if model {
            let (mn, mx) = (Vec3::from(o.min), Vec3::from(o.max));
            // Keep detail local even on large surfaces. Only the full index
            // range above enters a chunk, never the alternate coarse shell.
            let key = if !detail && (mx.x - mn.x).max(mx.z - mn.z) > 10.0 {
                let c = cell_of(o.min, o.max);
                (false, 0, c.0, c.1)
            } else {
                let c = (mn + mx) * 0.5;
                (detail, 1, (c.x / STATIC_MODEL_CELL_M).floor() as i32, (c.z / STATIC_MODEL_CELL_M).floor() as i32)
            };
            model_buckets.entry(key).or_default().push((g, mn, mx));
            continue;
        }
        if crate::rigid_vegetation::grove::is_source(o) {
            groves.push((RtKey::Grove(i as u32), vec![g], Vec3::from(o.min), Vec3::from(o.max)));
            continue;
        }
        if structures_apart && is_structure_far(o) {
            let e = structure_far.entry(o.lod_group).or_insert_with(|| (vec![], Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)));
            e.0.push(g);
            e.1 = e.1.min(Vec3::from(o.min));
            e.2 = e.2.max(Vec3::from(o.max));
            continue;
        }
        let e = if split_street_far && is_street_far_strip(o) {
            street_far.entry(o.lod_group).or_insert_with(|| (vec![], Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)))
        } else {
            cells.entry(cell_of(o.min, o.max)).or_insert_with(|| (vec![], Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)))
        };
        e.0.push(g);
        e.1 = e.1.min(Vec3::from(o.min));
        e.2 = e.2.max(Vec3::from(o.max));
    }
    let mut out: Vec<_> = cells.into_iter().map(|(k, (g, mn, mx))| (RtKey::Cell(k.0, k.1), g, mn, mx)).collect();
    out.extend(groves);
    out.extend(street_far.into_iter().map(|(grp, (g, mn, mx))| (RtKey::StreetFar(grp), g, mn, mx)));
    out.extend(structure_far.into_iter().map(|(grp, (g, mn, mx))| (RtKey::StructureFar(grp), g, mn, mx)));
    let mut chunk = 0u32;
    let still = model_buckets.into_iter().map(|((detail, ..), items)| (detail, items));
    for (detail, items) in still.chain(movers.into_iter().map(|((detail, ..), items)| (detail, items))) {
        let key = |id| if detail { RtKey::AuthoredDetail(id) } else { RtKey::StaticModel(id) };
        let (mut geoms, mut mn, mut mx, mut tris) = (Vec::new(), Vec3::splat(f32::MAX), Vec3::splat(f32::MIN), 0u64);
        for (g, g_min, g_max) in items {
            let g_tris = g.index_count as u64 / 3;
            if !geoms.is_empty() && (geoms.len() >= STATIC_MODEL_MAX_GEOMS || tris + g_tris > STATIC_MODEL_MAX_TRIS) {
                out.push((key(chunk), std::mem::take(&mut geoms), mn, mx));
                chunk += 1;
                (mn, mx, tris) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN), 0);
            }
            geoms.push(g);
            mn = mn.min(g_min);
            mx = mx.max(g_max);
            tris += g_tris;
        }
        if !geoms.is_empty() {
            out.push((key(chunk), geoms, mn, mx));
            chunk += 1;
        }
    }
    out.sort_by_key(|e| e.0);
    out
}

/// A model's geometries (`Renderer::upload_model`): each object's range, its
/// vertex count from its indices (`indices` start at `index_at`).
pub fn model_geoms(objects: &[GpuObject], index_at: u32, indices: &[u32]) -> (Vec<RtGeom>, Vec3, Vec3) {
    let (mut mn, mut mx) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let mut out = vec![];
    for o in objects {
        if o.index_count < 3 || o.base_vertex < 0 || o.first_index < index_at {
            continue;
        }
        let first = (o.first_index - index_at) as usize;
        let count = (o.index_count / 3 * 3) as usize;
        let Some(ix) = indices.get(first..first + count) else { continue };
        let vc = ix.iter().copied().max().map(|m| m + 1).unwrap_or(0);
        out.push(RtGeom { base_vertex: o.base_vertex as u32, vertex_count: vc, first_index: o.first_index, index_count: count as u32, material: o.material, kind: o.kind & 255 });
        mn = mn.min(Vec3::from(o.min));
        mx = mx.max(Vec3::from(o.max));
    }
    (out, mn, mx)
}

/// Far building stand-in boxes (`LOD_KIT_BOX` on the 128 m kit grid, `LOD_FAR` per authored group)
/// from the initial object table: included in the traced scene out to `scene_radius_m` wherever the
/// detailed kit tile or authored model has not replaced them, so opposing towers past the kit
/// streaming radius never vanish in glass reflections.
pub fn far_box_cells(objects: &[GpuObject], indices: &[u32], vertex_capacity: u32) -> Vec<(RtKey, Vec<RtGeom>, Vec3, Vec3)> {
    const KIT_TILE_M: f32 = crate::kit::KIT_TILE_M as f32;
    let mut kit_boxes: HashMap<(i32, i32), (Vec<RtGeom>, Vec3, Vec3)> = HashMap::new();
    let mut authored_boxes: HashMap<u32, (Vec<RtGeom>, Vec3, Vec3)> = HashMap::new();
    for o in objects {
        if o.index_count < 3 || o.copy != 0 || o.base_vertex < 0 || (o.kind & BLEND_BIT) != 0 || (o.kind & 255) != 0 {
            continue;
        }
        if o.lod_role != LOD_KIT_BOX && o.lod_role != LOD_FAR {
            continue;
        }
        let base = o.base_vertex as u32;
        if base >= vertex_capacity {
            continue;
        }
        let (first, count) = (o.first_index as usize, (o.index_count / 3 * 3) as usize);
        let vertex_count = match indices.get(first..first + count) {
            Some(ix) => ix.iter().copied().max().map(|m| m + 1).unwrap_or(0),
            None => vertex_capacity - base,
        };
        if vertex_count == 0 || base + vertex_count > vertex_capacity {
            continue;
        }
        let g = RtGeom { base_vertex: base, vertex_count, first_index: o.first_index, index_count: count as u32, material: o.material, kind: 0 };
        let (mn, mx) = (Vec3::from(o.min), Vec3::from(o.max));
        if o.lod_role == LOD_KIT_BOX {
            let c = (mn + mx) * 0.5;
            let key = ((c.x / KIT_TILE_M).floor() as i32, (c.z / KIT_TILE_M).floor() as i32);
            let e = kit_boxes.entry(key).or_insert_with(|| (vec![], Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)));
            e.0.push(g);
            e.1 = e.1.min(mn);
            e.2 = e.2.max(mx);
        } else {
            let e = authored_boxes.entry(o.lod_group).or_insert_with(|| (vec![], Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)));
            e.0.push(g);
            e.1 = e.1.min(mn);
            e.2 = e.2.max(mx);
        }
    }
    let mut out: Vec<_> = kit_boxes.into_iter().map(|((tx, tz), (g, mn, mx))| (RtKey::FarBox(tx, tz), g, mn, mx)).collect();
    out.extend(authored_boxes.into_iter().map(|(grp, (g, mn, mx))| (RtKey::FarAuthored(grp), g, mn, mx)));
    out.sort_by_key(|e| e.0);
    out
}

fn srgb_u8_to_lin(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn unpack_srgb_rgb(packed: u32) -> [f32; 3] {
    let b = packed.to_le_bytes();
    [srgb_u8_to_lin(b[0]), srgb_u8_to_lin(b[1]), srgb_u8_to_lin(b[2])]
}

fn make_dummy_2d_array(device: &wgpu::Device, queue: &wgpu::Queue, label: &str) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &[0u8; 4],
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
}

fn make_dummy_2d(device: &wgpu::Device, queue: &wgpu::Queue, label: &str) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &[0u8; 8],
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(1) },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    tex.create_view(&Default::default())
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Bilinearly resample a `(src_w x src_h)` interleaved `RG16Float` shore field into `(dst x dst)`
/// preserving exact texel-center corner alignment (`0..=src-1` -> `0..=dst-1`).
pub fn resample_shore_rg16f(src_w: u32, src_h: u32, src: &[u16], dst: u32) -> Vec<u16> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst as usize;
    if sw == 0 || sh == 0 || src.len() < sw * sh * 2 {
        let land = eo_water::field::to_half_three(-400.0);
        let zero = eo_water::field::to_half_three(0.0);
        let mut out = Vec::with_capacity(dw * dw * 2);
        for _ in 0..dw * dw {
            out.push(land);
            out.push(zero);
        }
        return out;
    }
    if sw == dw && sh == dw {
        return src[..dw * dw * 2].to_vec();
    }
    let mut out = Vec::with_capacity(dw * dw * 2);
    let sx = if dw > 1 && sw > 1 { (sw - 1) as f32 / (dw - 1) as f32 } else { 0.0 };
    let sy = if dw > 1 && sh > 1 { (sh - 1) as f32 / (dw - 1) as f32 } else { 0.0 };
    let read = |x: usize, y: usize| -> (f32, f32) {
        let i = (y * sw + x) * 2;
        (f16_to_f32(src[i]), f16_to_f32(src[i + 1]))
    };
    for dy in 0..dw {
        let fy = dy as f32 * sy;
        let y0 = (fy.floor() as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        for dx in 0..dw {
            let fx = dx as f32 * sx;
            let x0 = (fx.floor() as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;
            let (a0, a1) = read(x0, y0);
            let (b0, b1) = read(x1, y0);
            let (c0, c1) = read(x0, y1);
            let (d0, d1) = read(x1, y1);
            let r = (a0 * (1.0 - tx) + b0 * tx) * (1.0 - ty) + (c0 * (1.0 - tx) + d0 * tx) * ty;
            let g = (a1 * (1.0 - tx) + b1 * tx) * (1.0 - ty) + (c1 * (1.0 - tx) + d1 * tx) * ty;
            out.push(eo_water::field::to_half_three(r as f64));
            out.push(eo_water::field::to_half_three(g as f64));
        }
    }
    out
}

fn make_water_field_tex(device: &wgpu::Device, queue: &wgpu::Queue, res: u32) -> (wgpu::Texture, wgpu::TextureView, u64) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rt-water-shore-field"),
        size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    // Initialize to all-land (-400 m) until `set_water_shore` uploads SF's real signed shore field.
    let land = eo_water::field::to_half_three(-400.0);
    let zero = eo_water::field::to_half_three(0.0);
    let mut init = Vec::with_capacity((res * res * 2) as usize);
    for _ in 0..(res * res) {
        init.push(land);
        init.push(zero);
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&init),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(res * 4), rows_per_image: Some(res) },
        wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&Default::default());
    (tex, view, (res as u64) * (res as u64) * 4)
}

/// The mean of a kit layer's albedo (its last mip: one sRGB texel) in linear rgb.
pub fn layer_mean(albedo_mips: &[Vec<u8>]) -> [f32; 4] {
    match albedo_mips.last() {
        Some(t) if t.len() >= 4 => [srgb_u8_to_lin(t[0]), srgb_u8_to_lin(t[1]), srgb_u8_to_lin(t[2]), 1.0],
        _ => [0.5, 0.5, 0.5, 1.0],
    }
}

/// Whether `RtScene` prefers the kit near rung over the mid rung: under `--glass-rt`,
/// stepping RT kit geometry down to `RUNG_MID` on every quality tier (radially 360° resident,
/// preserves awnings/cornices/storefronts/roofs, ~50% fewer BLAS triangles, avoids near-rung
/// `--window-depth` deep-pier soffit reflections and waffle self-hits) keeps both `medium` and
/// `high` fast and clean while raster stays `RUNG_NEAR` and non-`glass_rt` RT stays unchanged.
pub fn kit_near_for(glass_rt: bool, _window_depth: bool) -> bool {
    !glass_rt
}

impl RtScene {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, init: RtSceneInit) -> Self {
        Self::new_with_cloud_refl(device, queue, init, None)
    }

    pub fn new_with_cloud_refl(device: &wgpu::Device, queue: &wgpu::Queue, init: RtSceneInit, cloud_refl_view: Option<&wgpu::TextureView>) -> Self {
        Self::new_for_view(device, queue, init, cloud_refl_view, None, false)
    }

    pub(crate) fn new_city(device: &wgpu::Device, queue: &wgpu::Queue, init: RtSceneInit,
        clouds: Option<&wgpu::TextureView>, groves: bool,
    ) -> Self {
        Self::new_for_view(device, queue, init, clouds, None, groves)
    }

    /// Use the parked renderer's material library and immutable GPU programs.
    /// Its TLAS, card pages, interior and light data have a different origin.
    pub(crate) fn new_static_region(&self, device: &wgpu::Device, queue: &wgpu::Queue,
        init: RtSceneInit, clouds: &wgpu::TextureView, plans: &RegionalPlans,
    ) -> Self {
        Self::new_for_view(device, queue, init, Some(clouds), Some((self, plans)), false)
    }

    fn new_for_view(device: &wgpu::Device, queue: &wgpu::Queue, init: RtSceneInit,
        cloud_refl_view: Option<&wgpu::TextureView>, shared: Option<(&Self, &RegionalPlans)>, groves: bool,
    ) -> Self {
        // Static cuts have one geometry per source, no streaming mutations,
        // and no writes through the dynamic registration path.
        let parked = shared.map(|(city, _)| city);
        let regional = parked.is_some();
        let entries = if regional { MAX_INSTANCES } else { TABLE_ENTRIES };
        // Bindings must match the already compiled pipelines, even if this
        // upload runs outside the original renderer's feature scope.
        let features = parked.map_or_else(crate::look::shader_features, |city| city.compiled_features);
        let native_cache = parked.map_or_else(crate::radiance_cache::native::active, |city| city.native_cache);
        let mut config = RtSceneConfig::from_env();
        // (`--rt-scene-match`) the kit's near rung where it is resident, as the raster draws it.
        config.kit_near = kit_near_for(features.glass_rt, crate::facade::window_depth_from_args()) || crate::rt_match::kit();
        let geo_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("rt-geometries"), size: entries as u64 * 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let layers = init.kit_layers.max(1);
        let layer_mean_buf = parked.map(|city| city.layer_mean_buf.clone()).unwrap_or_else(|| {
            let grey: Vec<[f32; 4]> = vec![[0.5, 0.5, 0.5, 1.0]; layers as usize];
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("rt-layer-means"), contents: bytemuck::cast_slice(&grey), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST })
        });
        // (`--rt-shadows`, rt_leaf.rs) the leaf region after the shared pool, with the pass only.
        let leaf_on = !regional && crate::rt_leaf::enabled();
        // (`--rt-scene-match`) the skin slots' words past the shared pool and leaf region.
        let skin_on = !regional && crate::rt_match::skin() && (crate::rt_match::SKIN_TOTAL_WORDS as u64 * 4) <= device.limits().max_storage_buffer_binding_size as u64;
        let posed_bytes = posed::TOTAL_WORDS as u64 * 4;
        let posed_on = skin_on && crate::rt_match::posed_fig()
            && posed_bytes <= device.limits().max_buffer_size
            && posed_bytes <= u64::from(device.limits().max_storage_buffer_binding_size);
        let dyn_buf_bytes = if regional { 64 } else if posed_on { posed::TOTAL_WORDS } else if skin_on { crate::rt_match::SKIN_TOTAL_WORDS } else if leaf_on { LEAF_TOTAL_WORDS } else { DYN_TOTAL_WORDS } as u64 * 4;
        // (`--whole-traced-props`) the second stretch past all of them, where the device can bind it.
        let mut stretch = None;
        let dyn_buf_bytes = if regional || !room::on() {
            dyn_buf_bytes
        } else {
            let (at, end) = room::Stretch::after(dyn_buf_bytes / 4);
            let limits = device.limits();
            if end * 4 <= limits.max_buffer_size.min(u64::from(limits.max_storage_buffer_binding_size)) {
                stretch = Some(at);
                end * 4
            } else {
                eprintln!("rt-scene: warning: --whole-traced-props: {} MiB of pool is past the device's binding limit", end >> 18);
                dyn_buf_bytes
            }
        };
        // Keep prefix capacity checks independent of the optional grove tail.
        let dyn_prefix = dyn_buf_bytes;
        let grove_layout = groves.then(|| {
            let limits = device.limits();
            grove::Layout::new(dyn_prefix, limits.max_buffer_size.min(limits.max_storage_buffer_binding_size),
                config.build_triangles)
        }).flatten();
        let dyn_buf_bytes = grove_layout.map_or(dyn_prefix, |l| l.bytes());
        let dyn_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-dyn-pool"),
            size: dyn_buf_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST
                | if cfg!(test) { wgpu::BufferUsages::COPY_SRC } else { wgpu::BufferUsages::empty() },
            mapped_at_creation: false,
        });
        let local = local::Rows::new(device);
        let local_bytes = local.bytes();
        let tlas = device.create_tlas(&wgpu::CreateTlasDescriptor { label: Some("rt-tlas"), max_instances: MAX_INSTANCES, flags: refit::Whole::flags(wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE), update_mode: wgpu::AccelerationStructureUpdateMode::Build });
        // (`--interior-pbr`) the enclosure and practicals share binding 8.
        let init_int = RtInteriorParams { light_scale: [0.0014, 0.0, 1.0, 0.0], ..Default::default() };
        let interior_buf = (features.interior_pbr && features.supermarket).then(|| {
            let data = RtInterior { params: init_int, lights: bytemuck::Zeroable::zeroed() };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rt-interior"),
                contents: bytemuck::bytes_of(&data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        });
        let interior_volumes_buf = features.interior_volumes_active().then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rt-interior-volumes-dummy"),
                contents: &[0u8; 128],
                usage: wgpu::BufferUsages::STORAGE,
            })
        });
        let albedo_samp = parked.map(|city| city.albedo_samp.clone()).unwrap_or_else(|| device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rt-albedo-sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        }));
        let water_samp = parked.map(|city| city.water_samp.clone()).unwrap_or_else(|| device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rt-water-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        }));
        // Never bind the parked bay in a different tangent frame. The
        // regional water geometry is carried by the resident cut itself.
        let shore_res = if regional { 1 } else { RT_WATER_FIELD_RES };
        let (water_field_tex, water_field_view, water_field_bytes) = make_water_field_tex(device, queue, shore_res);
        let init_water = RtWaterParams {
            field: [0.0, 0.0, 1.0, 1.0],
            sea: [0.0, 0.0, 0.0, 0.16],
            lights: [0.0, 1.0, crate::sky::FRAME_LIGHT_CAP as f32, 0.0],
            changes: Default::default(),
            lamps: [1.0, 0.0, 0.0, 0.0],
            openings_n: [0.0; 4],
            openings: Default::default(),
        };
        let water_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt-water-params"),
            contents: bytemuck::bytes_of(&init_water),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST | crate::restir_di::evidence::copy_src(),
        });
        let local_lights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt-local-lights-dummy"),
            contents: &[0u8; 64],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let local_count_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt-local-count-dummy"),
            contents: &[0u8; 32],
            usage: wgpu::BufferUsages::STORAGE,
        });
        let kit_finish_views = features.physical_materials.then(|| {
            [init.kit_orm_view, init.kit_normal_view].map(|view| {
                view.cloned().unwrap_or_else(|| make_dummy_2d_array(device, queue, "rt-finish-dummy"))
            })
        });
        let kit_albedo_view = match init.kit_albedo_view {
            Some(v) => v.clone(),
            None => make_dummy_2d_array(device, queue, "rt-kit-albedo-dummy"),
        };
        let cloud_refl_view = match cloud_refl_view {
            Some(v) => v.clone(),
            None => make_dummy_2d(device, queue, "rt-cloud-refl-dummy"),
        };
        let (bgl, city_blend_bgl, surface_cache) = match shared {
            Some((city, plans)) => (
                city.bgl.clone(),
                city.city_blend_bgl.clone(),
                city.surface_cache.as_ref().map(|c| c.for_region(device, plans)),
            ),
            None => Self::create_layouts(device, features),
        };
        let cache_bytes = surface_cache.as_ref().map_or(0, |c| c.bytes());
        let bg = Self::make_bg(
            device,
            &bgl,
            init.look_buf,
            &tlas,
            init.vertex_buf,
            init.index_buf,
            &geo_buf,
            init.material_buf,
            &layer_mean_buf,
            interior_buf.as_ref(),
            &kit_albedo_view,
            kit_finish_views.as_ref(),
            &albedo_samp,
            &cloud_refl_view,
            &dyn_buf,
            &water_field_view,
            &water_samp,
            &water_buf,
            &local_lights_buf,
            &local_count_buf,
            interior_volumes_buf.as_ref(),
            surface_cache.as_ref(),
        );
        let city_blend_bg = Self::make_bg(
            device,
            &city_blend_bgl,
            init.look_buf,
            &tlas,
            init.vertex_buf,
            init.index_buf,
            &geo_buf,
            init.material_buf,
            &layer_mean_buf,
            interior_buf.as_ref(),
            &kit_albedo_view,
            kit_finish_views.as_ref(),
            &albedo_samp,
            &cloud_refl_view,
            &dyn_buf,
            &water_field_view,
            &water_samp,
            &water_buf,
            &local_lights_buf,
            &local_count_buf,
            interior_volumes_buf.as_ref(),
            surface_cache.as_ref(),
        );
        let int_bytes = interior_buf.as_ref().map_or(0, |b| b.size())
            + interior_volumes_buf.as_ref().map_or(0, |b| b.size());
        Self {
            config,
            device: device.clone(),
            queue: queue.clone(),
            vertex_buf: init.vertex_buf.clone(),
            index_buf: init.index_buf.clone(),
            material_buf: init.material_buf.clone(),
            look_buf: init.look_buf.clone(),
            regional,
            split_masks: crate::rt_gi::lumen::speed::Experiment::motion_guard().build(),
            statics_dirty: std::sync::atomic::AtomicBool::new(true),
            history_bound: false,
            geo_buf,
            layer_mean_buf,
            dyn_buf,
            dyn_prefix,
            grove_layout,
            albedo_samp,
            kit_albedo_view,
            kit_finish_views,
            cloud_refl_view,
            water_field_tex,
            water_field_view,
            water_samp,
            water_buf,
            sky_lights_buf: local_lights_buf.clone(),
            sky_count_buf: local_count_buf.clone(),
            car_fragment_bg: None,
            local_lights_buf,
            local_count_buf,
            dyn_lights_gpu: None,
            di_dynamic_only: AtomicBool::new(false),
            dyn_lights_extractor: Mutex::new(crate::rt_dynamic_lights::RtDynamicLightsExtractor::new()),
            interior_buf,
            compiled_features: features,
            native_cache,
            lumen_attached: false,
            interior_volumes_buf,
            surface_cache,
            tlas: Mutex::new(tlas),
            tlas_refit: Default::default(),
            local,
            bgl,
            bg,
            city_blend_bgl,
            city_blend_bg,
            state: Mutex::new(SceneState {
                entries: HashMap::new(),
                spatial: SpatialGrid::default(),
                built_set: HashSet::new(),
                far_city: Default::default(),
                windows: Default::default(),
                history_owners: None,
                table: RangeAlloc::new(entries),
                instances: vec![],
                lumen_ownership: native_cache.then_some(0),
                fixed_reference: None,
                dyn_count: 0,
                grove_owners: Vec::new(),
                grove_origin: None,
                grove_pairs: HashMap::new(),
                grove_pressure: Default::default(),
                dyn_models: HashMap::new(),
                dented: dented::Pool::default(),
                dyn_geo_next: 0,
                dyn_vert_next: 0,
                dyn_idx_next: 0,
                room: room::Room::new(room::on(), stretch),
                leaf: leaf_on.then(|| LeafState { mask_next: LEAF_MASK_HEADER_W as u32, ..Default::default() }),
                wind_witness: Default::default(),
                dyn_geo_cap: if skin_on { crate::rt_match::SKIN_GEO_FIRST } else { DYN_GEO_CAP },
                skin_active: vec![],
                player_pending: None,
                player_extra: 0,
                player_offer: None,
                player_record: None,
                skin_changed: false,
                posed: None,
                props: vec![],
                agents: vec![],
                people: vec![],
                dyn_dirty: false,
                frame_seq: 0,
                last_tlas_frame: 0,
                last_agent_sync_frame: 0,
                agents_synced_once: false,
                last_people_sync_frame: 0,
                people_synced_once: false,
                dyn_tlas_min_gap: DYN_TLAS_MIN_GAP,
                tlas_live: false,
                stats: RtSceneStats::default(),
                water_params: init_water,
                static_changes: features.surface_lighting.then(StaticChanges::default),
                probe_changes: Vec::new(),
                moves: Default::default(),
                water_shore_ready: false,
                interior_box_gpu: None,
                interior_params: init_int,
                interior_light_count: 0,
            }),
            authored_motion: features.trace_authored.then(Default::default),
            skin: std::sync::OnceLock::new(),
            bytes: cache_bytes + entries as u64 * 16 + if regional { 0 } else { layers as u64 * 16 } + int_bytes + dyn_buf_bytes + water_field_bytes + local_bytes + std::mem::size_of::<RtWaterParams>() as u64 + 96,
        }
    }

    fn create_layouts(device: &wgpu::Device, features: crate::look::ShaderFeatures)
        -> (wgpu::BindGroupLayout, wgpu::BindGroupLayout, Option<SurfaceCache>)
    {
        let vis = wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT;
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: vis, ty, count: None };
        let ec = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let tex_arr = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false };
        let tex_2d = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        // Binding 0 (`look`) is COMPUTE-only: `blend_rt_pipeline` strips it and reads Group 1's `look`,
        // leaving a fragment slot for binding 17 (`rt_local_count`) under Metal's 29-buffer limit.
        let mut layout_entries = vec![ec(0, ubuf), e(1, wgpu::BindingType::AccelerationStructure { vertex_return: false }), e(2, sbuf), e(3, sbuf), e(4, sbuf), e(5, sbuf), e(6, sbuf)];
        if features.interior_pbr && features.supermarket {
            layout_entries.push(e(8, sbuf));
        }
        // Bindings 9-17 are always present so every RT pass samples textured facades, volumetric cloud
        // dome on secondary glass hits, dynamic instanced trees/props/vehicles/pedestrians, shore-masked
        // SF Bay / Pacific Ocean water, and real night local lights (`SkyGpu` `lt_frame` + `lt_count`).
        // Binding 16 (`rt_local_lights`) is COMPUTE-only (`blend_rt_pipeline` reads Group 1 `sky_lights`).
        layout_entries.extend([
            e(9, tex_arr),
            e(10, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            e(11, tex_2d),
            e(12, sbuf),
            e(13, tex_2d),
            e(14, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            e(15, ubuf),
            ec(16, sbuf),
            e(17, sbuf),
        ]);
        // (`--interior-volumes`) multi-volume interior descriptors: COMPUTE-only binding 18 so
        // `blend-rt` keeps zero additional fragment buffer slots (reads Group 1's `lx_interiors`).
        if features.interior_volumes_active() {
            layout_entries.push(ec(18, sbuf));
        }
        if features.physical_materials {
            layout_entries.extend([e(19, tex_arr), e(20, tex_arr)]);
        }
        let cards_on = crate::rt_gi::lumen::scene::requested(features);
        if cards_on {
            layout_entries.push(SurfaceCache::layout_entry());
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("rt-scene-bgl"), entries: &layout_entries });
        let surface_cache = cards_on.then(|| SurfaceCache::new(device, &bgl));
        let mut city_blend_entries = layout_entries;
        for entry in &mut city_blend_entries {
            if entry.binding == 5 {
                entry.visibility = wgpu::ShaderStages::COMPUTE;
            }
        }
        let city_blend_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-scene-city-blend-bgl"),
            entries: &city_blend_entries,
        });
        (bgl, city_blend_bgl, surface_cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_bg(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        look_buf: &wgpu::Buffer,
        tlas: &wgpu::Tlas,
        vertex_buf: &wgpu::Buffer,
        index_buf: &wgpu::Buffer,
        geo_buf: &wgpu::Buffer,
        material_buf: &wgpu::Buffer,
        layer_mean_buf: &wgpu::Buffer,
        interior_buf: Option<&wgpu::Buffer>,
        kit_albedo_view: &wgpu::TextureView,
        kit_finish_views: Option<&[wgpu::TextureView; 2]>,
        albedo_samp: &wgpu::Sampler,
        cloud_refl_view: &wgpu::TextureView,
        dyn_buf: &wgpu::Buffer,
        water_field_view: &wgpu::TextureView,
        water_samp: &wgpu::Sampler,
        water_buf: &wgpu::Buffer,
        local_lights_buf: &wgpu::Buffer,
        local_count_buf: &wgpu::Buffer,
        interior_volumes_buf: Option<&wgpu::Buffer>,
        surface_cache: Option<&crate::rt_gi::lumen::scene::SurfaceCache>,
    ) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: look_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: tlas.as_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: vertex_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: index_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: geo_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: material_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: layer_mean_buf.as_entire_binding() },
        ];
        if let Some(interior) = interior_buf {
            entries.push(wgpu::BindGroupEntry { binding: 8, resource: interior.as_entire_binding() });
        }
        entries.extend([
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(kit_albedo_view) },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::Sampler(albedo_samp) },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(cloud_refl_view) },
            wgpu::BindGroupEntry { binding: 12, resource: dyn_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(water_field_view) },
            wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::Sampler(water_samp) },
            wgpu::BindGroupEntry { binding: 15, resource: water_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 16, resource: local_lights_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 17, resource: local_count_buf.as_entire_binding() },
        ]);
        if let Some([view, normal]) = kit_finish_views {
            entries.push(wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::TextureView(normal) });
            entries.push(wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(view) });
        }
        if let Some(iv_buf) = interior_volumes_buf {
            entries.push(wgpu::BindGroupEntry { binding: 18, resource: iv_buf.as_entire_binding() });
        }
        if let Some(cache) = surface_cache {
            entries.push(cache.binding());
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("rt-scene-bg"), layout: bgl, entries: &entries })
    }

    fn rebuild_bg(&mut self) {
        let tlas = self.tlas.get_mut().unwrap();
        let scene_group = |lights: &wgpu::Buffer, count: &wgpu::Buffer| Self::make_bg(
            &self.device,
            &self.bgl,
            &self.look_buf,
            tlas,
            &self.vertex_buf,
            &self.index_buf,
            &self.geo_buf,
            &self.material_buf,
            &self.layer_mean_buf,
            self.interior_buf.as_ref(),
            &self.kit_albedo_view,
            self.kit_finish_views.as_ref(),
            &self.albedo_samp,
            &self.cloud_refl_view,
            &self.dyn_buf,
            &self.water_field_view,
            &self.water_samp,
            &self.water_buf,
            lights,
            count,
            self.interior_volumes_buf.as_ref(),
            self.surface_cache.as_ref(),
        );
        self.bg = scene_group(&self.local_lights_buf, &self.local_count_buf);
        // The merge prepends moving emitters and can remove or reorder sky lights.
        // Even equal counts do not make its bin indices valid for the sky array.
        self.car_fragment_bg = (!self.regional && self.dyn_lights_gpu.is_some())
            .then(|| scene_group(&self.sky_lights_buf, &self.sky_count_buf));
        self.city_blend_bg = Self::make_bg(
            &self.device,
            &self.city_blend_bgl,
            &self.look_buf,
            tlas,
            &self.vertex_buf,
            &self.index_buf,
            &self.geo_buf,
            &self.material_buf,
            &self.layer_mean_buf,
            self.interior_buf.as_ref(),
            &self.kit_albedo_view,
            self.kit_finish_views.as_ref(),
            &self.albedo_samp,
            &self.cloud_refl_view,
            &self.dyn_buf,
            &self.water_field_view,
            &self.water_samp,
            &self.water_buf,
            &self.local_lights_buf,
            &self.sky_count_buf,
            self.interior_volumes_buf.as_ref(),
            self.surface_cache.as_ref(),
        );
    }

    /// Bind `LookGpu`'s multi-volume `InteriorVolume` buffer (`interior_volumes_buffer`) into
    /// `@group(0) @binding(18)` when `INTERIOR_VOLUMES_ALL` is compiled in.
    pub fn bind_interior_volumes(&mut self, buf: &wgpu::Buffer) {
        if self.interior_volumes_buf.is_some() {
            self.interior_volumes_buf = Some(buf.clone());
            self.rebuild_bg();
        }
    }

    /// Rebind the kit albedo texture array (`D2Array`, sRGB) before storing `RtScene` in `Renderer`.
    pub fn bind_kit_albedo(&mut self, view: &wgpu::TextureView) {
        self.kit_albedo_view = view.clone();
        self.rebuild_bg();
    }

    /// Rebind the volumetric cloud reflection dome (`SkyGpu::cloud_refl_view`) before storing `RtScene`.
    pub fn bind_cloud_refl(&mut self, view: &wgpu::TextureView) {
        self.cloud_refl_view = view.clone();
        self.rebuild_bg();
    }

    // Primary lighting owns the exact beams removed from the clustered gather.
    // The merged list substitutes one approximate moving pair, intended for
    // secondary rays. Retain it when daytime emitters have no sky equivalent.
    fn di_roster(&self) -> (&wgpu::BindGroup, &wgpu::Buffer, &wgpu::Buffer, bool) {
        if let Some(group) = &self.car_fragment_bg && !self.di_dynamic_only.load(Ordering::Relaxed) {
            return (group, &self.sky_lights_buf, &self.sky_count_buf, false);
        }
        (&self.bg, &self.local_lights_buf, &self.local_count_buf, self.dyn_lights_gpu.is_some())
    }

    pub(crate) fn di_bind_group(&self) -> &wgpu::BindGroup {
        self.di_roster().0
    }

    /// The evidence reader must sample the same group-zero list as DI.
    pub(crate) fn di_inputs(&self) -> (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer, bool) {
        const _: () = assert!(std::mem::offset_of!(RtWaterParams, lights) == 32);
        let (_, lights, count, merged) = self.di_roster();
        (&self.water_buf, lights, count, merged)
    }

    /// Bind `SkyGpu`'s read-only frame light list (`lights_buffer`) and active count
    /// (`light_count_buffer`) before storing `RtScene`, replacing the legacy 28 m streetlamp
    /// grid on night RT hits when `enabled` is true (`--rt-local-lights`).
    pub fn bind_local_lights(&mut self, lights: &wgpu::Buffer, count: &wgpu::Buffer, enabled: bool) {
        self.bind_local_lights_with_dynamic(lights, count, enabled, false);
    }

    /// Bind `SkyGpu`'s frame light list with optional `--rt-dynamic-lights` moving-vehicle
    /// emitter merging into an RT-owned `rt_local_lights` buffer (when `dynamic_enabled` is
    /// false, binds `SkyGpu`'s buffers directly with zero extra allocation or passes).
    pub fn bind_local_lights_with_dynamic(&mut self, lights: &wgpu::Buffer, count: &wgpu::Buffer, enabled: bool, dynamic_enabled: bool) {
        self.sky_lights_buf = lights.clone();
        self.sky_count_buf = count.clone();
        self.di_dynamic_only.store(false, Ordering::Relaxed);
        if enabled && dynamic_enabled {
            let gpu = crate::rt_dynamic_lights::RtDynamicLightsGpu::new(&self.device, lights, count);
            self.local_lights_buf = gpu.merged_lights.clone();
            self.local_count_buf = gpu.merged_count.clone();
            self.dyn_lights_gpu = Some(gpu);
        } else {
            self.local_lights_buf = lights.clone();
            self.local_count_buf = count.clone();
            self.dyn_lights_gpu = None;
        }
        self.rebuild_bg();
        self.set_local_lights_enabled(enabled);
    }

    /// Runtime switch for real night local lights in `RtScene` (`--rt-local-lights` /
    /// `--no-rt-local-lights`): `false` restores the legacy `rt_night_streetlamps` fallback.
    pub fn set_local_lights_enabled(&self, enabled: bool) {
        self.set_local_lights_mode(if enabled { 1.0 } else { 0.0 });
    }

    fn set_local_lights_mode(&self, next: f32) {
        let mut st = self.state.lock().unwrap();
        if st.water_params.lights[0] != next {
            st.water_params.lights[0] = next;
            let wp = st.water_params;
            drop(st);
            self.queue.write_buffer(&self.water_buf, 0, bytemuck::bytes_of(&wp));
        }
    }

    /// (`--rt-dynamic-lights`) Extract up to 32 nearest moving vehicle headlights + taillights
    /// (zero per-frame heap allocation) and merge them into `rt_local_lights` ahead of RTGI/DDGI.
    pub fn sync_dynamic_lights(&self, enc: &mut wgpu::CommandEncoder, agents: Option<&crate::agents::AgentsGpu>, eye: Vec3, look: &crate::look::LookGpu) {
        self.sync_dynamic_lights_with_ts(enc, agents, eye, look, None);
    }

    /// Timestamped variant of [`Self::sync_dynamic_lights`] writing a begin/end pair at `ts`.
    pub fn sync_dynamic_lights_with_ts(
        &self,
        enc: &mut wgpu::CommandEncoder,
        agents: Option<&crate::agents::AgentsGpu>,
        eye: Vec3,
        look: &crate::look::LookGpu,
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let Some(gpu) = &self.dyn_lights_gpu else { return };
        if !look.options.rt_local_lights {
            self.di_dynamic_only.store(false, Ordering::Relaxed);
            self.set_local_lights_mode(0.0);
            return;
        }
        let ctx = crate::rt_dynamic_lights::DynamicLightContext::from_sky_terms(look.sky_terms(), look.sky.options().lights);
        let mut ext = self.dyn_lights_extractor.lock().unwrap();
        let emitters_len = if eye.y <= RT_OVERVIEW_SKIP_ALT_M {
            match agents {
                Some(a) => a.visit_rt_vehicles(|vehicles| ext.extract(eye, vehicles, ctx).len()),
                None => ext.extract(eye, &[], ctx).len(),
            }
        } else {
            ext.extract(eye, &[], ctx).len()
        };
        gpu.encode(&self.queue, enc, &ext.emitters()[..emitters_len], ts);
        self.di_dynamic_only.store(emitters_len != 0 && ctx.vehicle_lamps <= 0., Ordering::Relaxed);
        drop(ext);
        // `2.0` signals active dynamic vehicle emitters so daytime tunnels also evaluate `rt_eval_local_lights`.
        self.set_local_lights_mode(if emitters_len > 0 { 2.0 } else { 1.0 });
    }

    /// Group 0 of every tracing pipeline (rt_scene.wgsl).
    pub fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bgl
    }

    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bg
    }

    /// Group 3 for `blend_trace_wgsl(3)`. Compute probes still use `bind_group`.
    pub(crate) fn car_fragment_bind_group(&self) -> &wgpu::BindGroup {
        self.car_fragment_bg.as_ref().unwrap_or(&self.bg)
    }

    /// Group 2 layout for city `draw-blend-rt` (binding 5 `rt_mats` marked `COMPUTE`-only;
    /// city `draw-blend-rt` reads Group 0 `materials` instead).
    pub fn city_blend_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.city_blend_bgl
    }

    pub fn city_blend_bind_group(&self) -> &wgpu::BindGroup {
        &self.city_blend_bg
    }

    /// Register all `LOD_KIT_BOX` and `LOD_FAR` building stand-ins from the initial city object table.
    pub fn sync_far_boxes(&self, objects: &[GpuObject], indices: &[u32], vertex_capacity: u32) {
        let cells = far_box_cells(objects, indices, vertex_capacity);
        if crate::reflected_city::at_start() {
            self.state.lock().unwrap().far_city = crate::reflected_city::FarCity::new(objects, &cells);
        }
        for (k, g, mn, mx) in cells {
            self.add(k, g, mn, mx);
        }
    }

    /// Finish the initial static reverse index while the original draws
    /// still own their CPU indices. Streamed or replaced geometry must
    /// supply its own ranges and never inherits the initial proof.
    pub(crate) fn register_static_card_ranges(&mut self, indices: &[u32]) {
        if !moved::indexed() || self.regional || !self.surface_cache.as_ref().is_some_and(|c| c.stores_visibility()) {
            return;
        }
        let capacity = self.vertex_buf.size() / std::mem::size_of::<Vertex>() as u64;
        let st = self.state.get_mut().unwrap();
        if st.tlas_live || st.frame_seq != 0 { return; }
        for (&key, entry) in &st.entries {
            if matches!(key, RtKey::Cell(..) | RtKey::StaticModel(_) | RtKey::AuthoredDetail(_)
                | RtKey::FarBox(..) | RtKey::FarAuthored(_) | RtKey::StreetFar(_) | RtKey::StructureFar(_) | RtKey::Grove(_))
            {
                st.moves.prove_shared(key, &entry.geoms, indices, capacity);
            }
        }
    }

    /// Register or replace a streamed near street tile (`LOD_STREET_NEAR`) by its LOD group.
    pub fn sync_near_streets(&self, group: u32, geoms: Vec<RtGeom>, min: Vec3, max: Vec3) {
        self.add(RtKey::Street(group), geoms, min, max);
    }

    /// Remove an evicted near street tile (by its LOD group) from the traced scene.
    pub fn remove_near_street(&self, group: u32) {
        self.remove(RtKey::Street(group));
    }

    /// Upload cooked prop models (trees, palms, shrubs, streetlamps, poles, shelters, signs, boats, yard fences) into the dynamic RT pool.
    pub fn set_prop_library(&self, lib: RtDynLibrary) {
        self.register_dyn_library(RT_DYN_KIND_PROP, lib);
    }

    /// Upload cooked vehicle models into the dynamic RT pool.
    pub fn set_agent_library(&self, lib: RtDynLibrary) {
        self.register_dyn_library(RT_DYN_KIND_VEHICLE, lib);
    }

    /// Upload cooked pre-skinned pedestrian models (`model_id = person_rt_model_id(agent_model, pose)`) into the dynamic RT pool.
    pub fn set_person_library(&self, lib: RtDynLibrary) {
        self.register_dyn_library(RT_DYN_KIND_PERSON, lib);
    }

    /// (`--rt-shadows`, rt_leaf.rs) Upload every drawn crown's leaf card twin into the leaf region:
    /// the cascades' alpha cutoff, the alpha masks, then each model's vertices, indices and part
    /// descriptors (a model that does not fit is dropped, with a warning). Ignored without the
    /// region (no `--rt-shadows`).
    pub fn set_leaf_library(&self, lib: &crate::rt_leaf::RtLeafLibrary) {
        let mut guard = self.state.lock().unwrap();
        let st: &mut SceneState = &mut guard;
        let Some(leaf) = st.leaf.as_mut() else { return };
        let started = std::time::Instant::now();
        leaf.picks.extend(lib.picks.iter().map(|p| (p.model_id, *p)));
        let mask_byte = |w: u32| (LEAF_MASK_BASE_W as u64 + w as u64) * 4;
        self.queue.write_buffer(&self.dyn_buf, mask_byte(0), bytemuck::cast_slice(&[lib.alpha_test.to_bits(), 0, 0, 0]));
        // the masks: 4 texels a word, little-endian bytes in row order
        let mut mask_desc: Vec<u32> = Vec::with_capacity(lib.masks.len());
        for m in &lib.masks {
            let words = m.alpha.len().div_ceil(4) as u32;
            if !m.res.is_power_of_two() || m.alpha.len() != (m.res * m.res) as usize || (leaf.mask_next + words) as usize > LEAF_MASK_CAP {
                mask_desc.push(crate::rt_leaf::MASK_OPAQUE);
                continue;
            }
            let mut packed = vec![0u32; words as usize];
            for (i, a) in m.alpha.iter().enumerate() {
                packed[i / 4] |= (*a as u32) << ((i % 4) * 8);
            }
            self.queue.write_buffer(&self.dyn_buf, mask_byte(leaf.mask_next), bytemuck::cast_slice(&packed));
            mask_desc.push((m.res.trailing_zeros() << LEAF_MASK_RES_SHIFT) | leaf.mask_next);
            leaf.mask_next += words;
        }
        let mut dropped = 0u64;
        for m in &lib.models {
            if leaf.models.contains_key(&m.mesh) || m.vertices.is_empty() {
                continue;
            }
            let parts: Vec<&crate::rt_leaf::RtLeafPart> = m.parts.iter().filter(|p| p.indices.len() >= 3).collect();
            // An unavailable cutout must leave the existing proxy in place.
            if parts.iter().any(|p| p.mask != crate::rt_leaf::MASK_OPAQUE
                && mask_desc.get(p.mask as usize).is_none_or(|&d| d == crate::rt_leaf::MASK_OPAQUE)) {
                dropped += 1;
                continue;
            }
            let nv = m.vertices.len() as u32;
            let ni: u32 = parts.iter().map(|p| (p.indices.len() / 3 * 3) as u32).sum();
            let ng = parts.len() as u32;
            if ng == 0 {
                continue;
            }
            if (leaf.geo_next + ng) as usize > LEAF_GEO_CAP || (leaf.vert_next + nv) as usize > LEAF_VERT_CAP || (leaf.idx_next + ni) as usize > LEAF_IDX_CAP {
                dropped += 1;
                continue;
            }
            let v_rel = leaf.vert_next;
            let v_first = (LEAF_VERT_BASE_W / LEAF_VERT_WORDS) as u32 + v_rel;
            self.queue.write_buffer(&self.dyn_buf, (LEAF_VERT_BASE_W as u64 + v_rel as u64 * LEAF_VERT_WORDS as u64) * 4, bytemuck::cast_slice(&m.vertices));
            let g_base = leaf.geo_next;
            let mut geo_words: Vec<[u32; 4]> = Vec::with_capacity(parts.len());
            let mut metas = Vec::with_capacity(parts.len());
            let mut cursor = leaf.idx_next;
            let mut tris = 0u64;
            for p in parts {
                let count = (p.indices.len() / 3 * 3) as u32;
                let i_abs = LEAF_IDX_BASE_W as u32 + cursor;
                self.queue.write_buffer(&self.dyn_buf, i_abs as u64 * 4, bytemuck::cast_slice(&p.indices[..count as usize]));
                let desc = if p.mask == crate::rt_leaf::MASK_OPAQUE { crate::rt_leaf::MASK_OPAQUE } else { mask_desc.get(p.mask as usize).copied().unwrap_or(crate::rt_leaf::MASK_OPAQUE) };
                // no query reads a card's part word: (`--pane-leaf-depth`) there it is the crown's height
                let part = if crate::pane_mirror::leaf_depth_packed() { m.height().to_bits() } else { RT_DYN_PART_LEAF_CARDS };
                geo_words.push([v_rel, cursor, part, desc]);
                metas.push((v_first, nv, i_abs, count, desc == crate::rt_leaf::MASK_OPAQUE));
                cursor += count;
                tris += (count / 3) as u64;
            }
            self.queue.write_buffer(&self.dyn_buf, (LEAF_GEO_BASE_W as u64 + g_base as u64 * DYN_GEO_WORDS as u64) * 4, bytemuck::cast_slice(&geo_words));
            leaf.vert_next += nv;
            leaf.idx_next = cursor;
            leaf.geo_next += ng;
            leaf.models.insert(m.mesh, LeafModelEntry { geo_base: g_base, parts: metas, triangles: tris, blas: None });
        }
        if lib.every_tree {
            eprintln!("rt-scene: {}", crate::rt_leaf::every_tree::left_out(leaf.picks.values(), |m| leaf.models.contains_key(&m)));
            for p in leaf.picks.values_mut() {
                crate::rt_leaf::every_tree::settle(p, |m| leaf.models.contains_key(&m));
            }
        }
        let bare = leaf.picks.values().filter(|p| !leaf.models.contains_key(&p.near)).count();
        st.stats.leaf_dropped_models += dropped;
        st.stats.leaf_models = leaf.models.len();
        st.stats.leaf_geos_used = leaf.geo_next;
        st.stats.leaf_verts_used = leaf.vert_next;
        st.stats.leaf_indices_used = leaf.idx_next;
        st.stats.leaf_mask_words = leaf.mask_next;
        eprintln!(
            "rt-scene: leaf cards: {} models ({dropped} dropped, region full), {bare} of {} trees without a near mesh, {} masks; used geo={}/{LEAF_GEO_CAP}, verts={}/{LEAF_VERT_CAP}, idx={}/{LEAF_IDX_CAP}, mask words={}/{LEAF_MASK_CAP} ({:.0} ms)",
            leaf.models.len(),
            leaf.picks.len(),
            lib.masks.len(),
            leaf.geo_next,
            leaf.vert_next,
            leaf.idx_next,
            leaf.mask_next,
            started.elapsed().as_secs_f64() * 1e3
        );
        st.dyn_dirty = true;
    }

    /// Configure minimum frames between dynamic-only TLAS rebuilds (`1` when `--rt-shadows` is active so shadows stay locked to wheels & feet; default `DYN_TLAS_MIN_GAP`).
    pub fn set_dyn_tlas_min_gap(&self, gap: u64) {
        let mut st = self.state.lock().unwrap();
        let next = gap.max(1);
        if st.dyn_tlas_min_gap != next {
            st.dyn_tlas_min_gap = next;
            st.dyn_dirty = true;
        }
    }

    /// Upload SF Bay / Pacific signed shore field (`RG16Float`, `+` water / `-` land) into `RtScene`'s
    /// bound water texture so `rt_scene.wgsl::rt_hit` and `rt_eval_far_water` resolve shore-masked water.
    pub fn set_water_shore(&self, field: &eo_water::field::ShoreField, sea_level_y: f32) {
        let frame = [field.origin[0] as f32, field.origin[1] as f32, field.size[0] as f32, field.size[1] as f32];
        self.set_water_shore_raw(field.width as u32, field.height as u32, &field.half, frame, sea_level_y);
    }

    /// Upload a raw interleaved `RG16Float` shore field (`width x height`, 2 `u16`s/texel) and its world-space frame.
    pub fn set_water_shore_raw(&self, width: u32, height: u32, rg16f: &[u16], field_frame: [f32; 4], sea_level_y: f32) {
        // A static regional cut never borrows the city's shore field.
        if self.regional { return; }
        let res = RT_WATER_FIELD_RES;
        let data = resample_shore_rg16f(width, height, rg16f, res);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.water_field_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&data),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(res * 4), rows_per_image: Some(res) },
            wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
        );
        let mut st = self.state.lock().unwrap();
        if let Some(fixed) = &mut st.fixed_reference { fixed.invalidate(); }
        st.water_shore_ready = width > 0 && height > 0 && field_frame[2] > 1.0 && field_frame[3] > 1.0;
        st.water_params.field = field_frame;
        let ready = st.water_shore_ready;
        let [_, _, clock_s, wind_rough] = st.water_params.sea;
        st.water_params.update_sea(true, ready, sea_level_y, clock_s, wind_rough);
        let params = st.water_params;
        drop(st);
        self.mark_statics_changed();
        self.queue.write_buffer(&self.water_buf, 0, bytemuck::bytes_of(&params));
    }

    /// (`--room-window-rays`) How many openings the shaders have now.
    pub(crate) fn openings(&self) -> u32 {
        self.state.lock().unwrap().water_params.openings_n[0] as u32
    }

    /// What a lamp's face gives off this hour over the day's (sky.rs `lamp_face_gain`), for mirrors.
    pub fn sync_lamp_faces(&self, gain: f32) {
        let lamps = [gain, crate::lamps_once::card_word(), (crate::rooms_traced_light::bits() + crate::thin_cloth::card_word() + crate::ray_turf::card_word()) as f32, (crate::room_bounce_mean::card_word() + crate::room_light_frames::card_word() + crate::room_smooth::card_word()) as f32];
        let mut st = self.state.lock().unwrap();
        if st.water_params.lamps != lamps {
            st.water_params.lamps = lamps;
            let at = std::mem::offset_of!(RtWaterParams, lamps) as u64;
            self.queue.write_buffer(&self.water_buf, at, bytemuck::bytes_of(&st.water_params.lamps));
        }
        let (n, openings) = crate::room_window_rays::uniform();
        if (st.water_params.openings_n, st.water_params.openings) != (n, openings) {
            (st.water_params.openings_n, st.water_params.openings) = (n, openings);
            let at = std::mem::offset_of!(RtWaterParams, openings_n);
            self.queue.write_buffer(&self.water_buf, at as u64, &bytemuck::bytes_of(&st.water_params)[at..]);
        }
    }

    /// Update the live still sea height, animation clock, roughness, and shore-masked activity.
    /// Returns true when analytic water changes abruptly enough to invalidate the radiance cache.
    pub fn sync_water(&self, active: bool, sea_level_y: f32, clock_s: f32, wind_rough: f32) -> bool {
        let mut st = self.state.lock().unwrap();
        let previous = st.water_params.sea;
        let ready = st.water_shore_ready;
        let cut = st.water_params.update_sea(active, ready, sea_level_y, clock_s, wind_rough);
        let sea = st.water_params.sea;
        drop(st);
        // the sea's height and presence; its clock and wind move no hit of the guard
        if previous[..2] != sea[..2] { self.mark_statics_changed(); }
        if previous != sea {
            self.queue.write_buffer(
                &self.water_buf,
                std::mem::offset_of!(RtWaterParams, sea) as u64,
                bytemuck::bytes_of(&sea),
            );
        }
        cut
    }

    /// Whether a dynamic geometry model has a slot in the traced scene.
    pub fn dynamic_model_registered(&self, kind: u32, model: u32) -> bool {
        self.state.lock().unwrap().dyn_models.contains_key(&(kind, model))
    }

    /// Last dispatched skin source for a model. This is a slot selection,
    /// independent of the raster draw, TLAS admission and individual hits.
    pub fn selected_skin(&self, model: u32) -> Option<crate::rt_match::SkinPick> {
        self.state.lock().unwrap().skin_active.iter().find(|p| p.model == model).copied()
    }

    #[cfg(test)]
    pub(crate) fn player_ranges(&self, slot: u32) -> (&wgpu::Buffer, u64, u64) {
        let (v, i) = self.skin.get().unwrap().layout.words(slot as usize);
        (&self.dyn_buf, 4 * v as u64, 4 * i as u64)
    }

    /// RT byte offset, vertex count and source base for comparing against the live skin.
    #[cfg(test)]
    pub(crate) fn live_skin_readback(&self, model: u32) -> Option<(&wgpu::Buffer, u64, u32, u32)> {
        let pick = self.selected_skin(model)?;
        let (v, _) = self.skin.get()?.layout.words(pick.slot as usize);
        Some((&self.dyn_buf, v as u64 * 4, pick.live_vertex_count(), pick.live_base()?))
    }

    fn register_dyn_library(&self, kind: u32, lib: RtDynLibrary) {
        let mut st = self.state.lock().unwrap();
        let mut added = 0usize;
        let mut dropped = 0u64;
        for m in lib.models {
            if st.dyn_models.contains_key(&(kind, m.model_id)) || m.vertices.is_empty() {
                continue;
            }
            let valid_parts: Vec<&(Vec<u32>, u32)> = m.parts.iter().filter(|(ix, _)| ix.len() >= 3).collect();
            if valid_parts.is_empty() {
                continue;
            }
            let nv = m.vertices.len() as u32;
            let ng = valid_parts.len() as u32;
            st.stats.dyn_models_asked += 1;
            let lists: Vec<&[u32]> = valid_parts.iter().map(|(ix, _)| &ix[..ix.len() / 3 * 3]).collect();
            let st: &mut SceneState = &mut st;
            let placed = ((st.dyn_geo_next + ng) as usize <= st.dyn_geo_cap)
                .then(|| st.room.place(&mut st.dyn_vert_next, &mut st.dyn_idx_next, nv, &lists))
                .flatten();
            let Some(placed) = placed else {
                dropped += 1;
                continue;
            };
            let v_rel = placed.v_rel;
            let g_base = st.dyn_geo_next;
            let v_abs = DYN_VERT_FIRST + v_rel;
            let v_byte = (DYN_VERT_BASE_W as u64 + v_rel as u64 * 5) * 4;
            self.queue.write_buffer(&self.dyn_buf, v_byte, bytemuck::cast_slice(&m.vertices));
            let mut parts_meta = Vec::with_capacity(valid_parts.len());
            let mut geo_words: Vec<[u32; 4]> = Vec::with_capacity(valid_parts.len());
            let mut tris = 0u64;
            for ((list, &(i_rel, write)), (_, part_flags)) in lists.iter().zip(&placed.parts).zip(&valid_parts) {
                let count = list.len() as u32;
                let i_abs = DYN_IDX_BASE_W as u32 + i_rel;
                if write {
                    self.queue.write_buffer(&self.dyn_buf, i_abs as u64 * 4, bytemuck::cast_slice(list));
                }
                parts_meta.push((v_abs, nv, i_abs, count, *part_flags));
                geo_words.push([v_rel, i_rel, *part_flags, 0]);
                tris += (count / 3) as u64;
            }
            let g_byte = (DYN_GEO_BASE_W as u64 + g_base as u64 * DYN_GEO_WORDS as u64) * 4;
            self.queue.write_buffer(&self.dyn_buf, g_byte, bytemuck::cast_slice(&geo_words));
            st.dyn_geo_next += ng;
            st.dyn_models.insert((kind, m.model_id), DynModelEntry { geo_base: g_base, parts: parts_meta, triangles: tris, radius: m.radius.max(0.5), blas: None });
            added += 1;
        }
        if dropped > 0 {
            st.stats.dyn_dropped_models += dropped;
            let (vert_cap, idx_cap) = st.room.caps();
            eprintln!(
                "rt-scene: warning: dynamic pool saturated (kind={kind}, dropped={dropped}; used geo={}/{DYN_GEO_CAP}, verts={}/{vert_cap}, idx={}/{idx_cap})",
                st.dyn_geo_next, st.dyn_vert_next + st.room.more_verts, st.dyn_idx_next + st.room.more_idx
            );
        }
        if added > 0 {
            st.dyn_dirty = true;
        }
    }

    /// Install one immutable library before the first pose can overwrite its
    /// bind matrices. The existing prop and leaf libraries stay available.
    pub(crate) fn set_posed_fig(&self, input: posed::Input) {
        let mut st = self.state.lock().unwrap();
        if self.dyn_prefix < (posed::TOTAL_WORDS * 4) as u64 { return; }
        if st.posed.is_none() {
            match posed::State::install(input, &self.device, &self.queue, &self.dyn_buf) {
                Ok(fig) => st.posed = Some(fig),
                Err(e) => eprintln!("posed fig ray geometry declined, retaining survey proxy ({e:#})"),
            }
        }
    }

    pub fn posed_fig_model(&self) -> Option<u32> {
        self.state.lock().unwrap().posed.as_ref().map(posed::State::model)
    }

    pub fn posed_fig_stats(&self) -> Option<PosedFigStats> {
        self.state.lock().unwrap().posed.as_ref().map(posed::State::stats)
    }

    pub(crate) fn bind_wind_source(&self, instances: &wgpu::Buffer, bytes: u64) {
        let mut st = self.state.lock().unwrap();
        if self.compiled_features.rt_wind_leaf_shadows && let Some(leaf) = st.leaf.as_mut() {
            leaf.wind_owner = Some(instances.clone());
            st.stats.wind.bytes = bytes;
        }
    }

    pub fn wind_leaf_stats(&self) -> Option<serde_json::Value> {
        wind::report_witness(&mut self.state.lock().unwrap())
    }

    /// Update the nearest nearby street trees & major street props for the traced scene.
    pub fn sync_props(&self, eye: Vec3, instances: &[RtPropInstance]) {
        self.sync_props_with_fig(eye, instances, None);
    }

    /// The arena slot and instance come from the settled tile's submitted
    /// upload. A change here also invalidates sub-threshold motion and reuse.
    pub fn sync_props_with_fig(&self, eye: Vec3, instances: &[RtPropInstance], owner: Option<(u32, RtPropInstance)>) {
        self.sync_props_with_leaf_slots(eye, instances, owner, &[]);
    }

    /// Slots are submitted PropInstances addresses, in the same order as the
    /// snapshot before ranking, or u32::MAX for unsubmitted and non-leaf sources.
    pub fn sync_props_with_leaf_slots(&self, eye: Vec3, instances: &[RtPropInstance], owner: Option<(u32, RtPropInstance)>, slots: &[u32]) {
        let (ranked, in_reach) = nearest_props(eye, instances);
        let next: Vec<RtPropInstance> = ranked.iter().map(|&(_, i)| instances[i]).collect();
        let mut st = self.state.lock().unwrap();
        st.stats.props_in_reach = in_reach;
        let ownership_changed = st.posed.as_mut().is_some_and(|p| p.sync(owner, &next));
        let mut changed = ownership_changed || props_changed(&st.props, &next);
        if st.leaf.as_ref().is_some_and(|l| l.wind_owner.is_some()) {
            let addresses: Vec<_> = if slots.len() == instances.len() {
                ranked.iter().map(|&(_, i)| slots[i]).collect()
            } else {
                Vec::new()
            };
            changed |= wind::addressed_motion(&st.props, &next, &addresses);
            let leaf = st.leaf.as_mut().unwrap();
            changed |= addresses != leaf.wind_slots;
            if changed {
                leaf.wind_twins.clear(); // indices refer to the previous snapshot
            }
            leaf.wind_slots = addresses;
        }
        if changed {
            st.props = next;
            st.dyn_dirty = true;
        }
    }

    /// Update the nearest nearby moving & parked vehicles for the traced scene.
    pub fn sync_agents(&self, eye: Vec3, agents: &[RtAgentInstance]) {
        let r2 = RT_AGENT_RADIUS_M * RT_AGENT_RADIUS_M;
        let mut ranked: Vec<(f32, RtAgentInstance)> = agents
            .iter()
            .filter_map(|a| {
                let d2 = (Vec3::from(a.pos) - eye).length_squared();
                (d2 <= r2).then_some((d2, *a))
            })
            .collect();
        if ranked.len() > MAX_RT_AGENTS {
            ranked.select_nth_unstable_by(MAX_RT_AGENTS, |a, b| a.0.total_cmp(&b.0));
            ranked.truncate(MAX_RT_AGENTS);
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let next: Vec<RtAgentInstance> = ranked.into_iter().map(|(_, a)| a).collect();
        let mut st = self.state.lock().unwrap();
        let (mv, rc) = if st.dyn_tlas_min_gap <= 1 { (DYN_SHADOW_MOVE_M, DYN_SHADOW_ROT_COS) } else { (DYN_AGENT_MOVE_M, DYN_AGENT_ROT_COS) };
        if agents_changed_with(&st.agents, &next, mv, rc) {
            st.agents = next;
            st.dyn_dirty = true;
        }
    }

    /// Convenience helper for `Renderer::render`: pull the latest nearby vehicles from `AgentsGpu`.
    /// Throttled to `dyn_tlas_min_gap` frames after initial sync and skipped on high overview frames.
    pub fn sync_agents_from(&self, agents: &crate::agents::AgentsGpu, eye: Vec3) {
        {
            let mut st = self.state.lock().unwrap();
            if eye.y > RT_OVERVIEW_SKIP_ALT_M {
                if !st.agents.is_empty() {
                    st.agents.clear();
                    st.dyn_dirty = true;
                }
                return;
            }
            let gap = st.dyn_tlas_min_gap;
            if st.agents_synced_once && st.tlas_live && st.frame_seq.saturating_sub(st.last_agent_sync_frame) < gap {
                return;
            }
            st.last_agent_sync_frame = st.frame_seq;
            st.agents_synced_once = true;
        }
        let mut snap = Vec::with_capacity(MAX_RT_AGENTS);
        agents.rt_vehicles_snapshot(eye, RT_AGENT_RADIUS_M, MAX_RT_AGENTS, &mut snap);
        self.sync_dented(agents);
        self.sync_agents(eye, &snap);
    }

    /// (`--dented-car-rays`, rt_scene/dented.rs) The dented cars' own copies: at most one is
    /// written a frame, and nothing without a dented car.
    fn sync_dented(&self, agents: &crate::agents::AgentsGpu) {
        let Some((cars, largest)) = agents.dented_cars() else { return };
        let st = &mut *self.state.lock().unwrap();
        if cars.is_empty() && st.dented.is_empty() {
            return;
        }
        let key = |id| (RT_DYN_KIND_VEHICLE, id);
        let turn = st.dented.turn(&cars, st.frame_seq, st.last_tlas_frame, |id| st.dyn_models.get(&key(id)).is_some_and(|m| m.blas.is_some()));
        for id in turn.freed {
            st.dyn_models.remove(&key(id));
        }
        st.dyn_dirty |= turn.changed;
        for car in turn.next {
            let Some(whole) = st.dyn_models.get(&key(car.model)) else { continue };
            // the room first: without one no vertex is worked out, this frame or the next
            let at = dented::Cursors { vert: &mut st.dyn_vert_next, more: &mut st.room, geo: &mut st.dyn_geo_next, geo_cap: st.dyn_geo_cap };
            let Some(room) = st.dented.admit(car, whole.parts.first().map_or(0, |p| p.1), whole.parts.len(), largest, at) else { continue };
            let Some(vertices) = agents.dented_vertices(car.id) else {
                st.dented.refuse(car.id);
                continue;
            };
            let (entry, words) = dented::entry(whole, room);
            let (vert_at, geo_at) = dented::offsets(room);
            self.queue.write_buffer(&self.dyn_buf, vert_at, bytemuck::cast_slice(&vertices));
            self.queue.write_buffer(&self.dyn_buf, geo_at, bytemuck::cast_slice(&words));
            crate::devlog::info(crate::devlog::Channel::World, &format!("rt-scene: a dented car's own copy: model {}, {} vertices, {} triangles, {} held", car.model, vertices.len(), entry.triangles, st.dented.copies()));
            st.dyn_models.insert(key(car.id), entry);
            break;
        }
    }

    /// Update the nearest nearby pedestrians for the traced scene.
    pub fn sync_people(&self, eye: Vec3, people: &[RtPersonInstance]) {
        let r2 = RT_PEOPLE_RADIUS_M * RT_PEOPLE_RADIUS_M;
        let mut ranked: Vec<(f32, RtPersonInstance)> = people
            .iter()
            .filter_map(|p| {
                let d2 = (Vec3::from(p.pos) - eye).length_squared();
                (d2 <= r2).then_some((d2, *p))
            })
            .collect();
        if ranked.len() > MAX_RT_PEOPLE {
            ranked.select_nth_unstable_by(MAX_RT_PEOPLE, |a, b| a.0.total_cmp(&b.0));
            ranked.truncate(MAX_RT_PEOPLE);
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let next: Vec<RtPersonInstance> = ranked.into_iter().map(|(_, p)| p).collect();
        let mut st = self.state.lock().unwrap();
        let (mv, rc) = if st.dyn_tlas_min_gap <= 1 { (DYN_SHADOW_MOVE_M, DYN_SHADOW_ROT_COS) } else { (DYN_AGENT_MOVE_M, DYN_AGENT_ROT_COS) };
        if people_changed_with(&st.people, &next, mv, rc) {
            st.people = next;
            st.dyn_dirty = true;
        }
    }

    /// Convenience helper for `Renderer::render`: pull the latest nearby pedestrians from `AgentsGpu`.
    pub fn sync_people_from(&self, agents: &crate::agents::AgentsGpu, eye: Vec3) {
        self.sync_people_from_except(agents, eye, &[]);
    }

    /// (`--rt-scene-match`) Make the skin pass and its slots over `agents` (once; nothing without
    /// the switch's skin part or its room in the pool). Their geometry table entries are written
    /// here; their BLASes follow the pose each frame they hold a body.
    pub fn attach_skin(&self, agents: &crate::agents::AgentsGpu) {
        if self.skin.get().is_some() || (self.dyn_prefix as usize) < crate::rt_match::SKIN_TOTAL_WORDS * 4 {
            return;
        }
        let Some(inp) = agents.rt_skin_inputs() else { return };
        let Some(skin) = crate::rt_match::RtSkinGpu::new_for_scene(&self.device, &self.dyn_buf, &inp, self.surface_cache.is_some()) else {
            eprintln!("rt-scene-match: no posed body fits a skin slot; the traced people keep their quantized poses");
            return;
        };
        let l = skin.layout;
        let geos: Vec<[u32; 4]> = (0..l.slots()).map(|s| l.geo_words(s)).collect();
        let g_byte = (DYN_GEO_BASE_W + crate::rt_match::SKIN_GEO_FIRST * DYN_GEO_WORDS) as u64 * 4;
        self.queue.write_buffer(&self.dyn_buf, g_byte, bytemuck::cast_slice(&geos));
        eprintln!(
            "rt-scene-match: {} skin slots ({} hero at {} verts / {} tris, {} near at {} verts / {} tris), {} posable levels, {:.1} MiB of slots, {:.1} MiB of colours, {} BLAS triangles of capacity",
            l.slots(),
            l.hero_slots,
            l.hero_v,
            l.hero_i / 3,
            l.near_slots,
            l.near_v,
            l.near_i / 3,
            inp.sources.keys.len(),
            (l.words_used() * 4) as f64 / 1048576.0,
            skin.color_bytes as f64 / 1048576.0,
            skin.capacity_triangles()
        );
        let mut st = self.state.lock().unwrap();
        st.stats.skin_slots = l.slots();
        st.stats.skin_capacity_triangles = skin.capacity_triangles();
        st.stats.skin_region_bytes = (l.words_used() * 4) as u64;
        st.stats.skin_colour_bytes = skin.color_bytes;
        drop(st);
        let _ = self.skin.set(skin);
    }

    /// (`--rt-scene-match`) The frame's people and animals for the traced scene, in place of
    /// `sync_people_from`: the nearest within their skinned band posed by the skin pass (into
    /// `enc`, before `update`), everyone else at the quantized pose as before. Without the skin
    /// pass (not attached) it is `sync_people_from`.
    pub fn skin_people(&self, enc: &mut wgpu::CommandEncoder, agents: &crate::agents::AgentsGpu, eye: Vec3, lts: crate::lighting::Ts<'_>) {
        let Some(skin) = self.skin.get() else {
            self.sync_people_from(agents, eye);
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_RT_SKIN, "rt-skin (off)");
            return;
        };
        let mut picks = self.skin_selection(agents, eye);
        if !picks.is_empty() && crate::pbr_pipeline::metahuman_trace_pose() {
            skin.gather_portrait(agents, &mut picks);
        }
        let pending = skin.player_pair.and_then(|pair| {
            pair.offer(&picks, agents.rt_player()?, eye, agents.tiers().ped_radius[0], lts)
        });
        if pending.is_none() {
            skin.dispatch(&self.queue, enc, &picks, lts);
        }
        let offer = agents.player_observer().and_then(|probe| {
            let inputs = agents.rt_skin_inputs().filter(|i| agents.enabled() && skin.owns(i))?;
            Some(probe.observe(inputs.sources.player?, &picks, skin.layout, skin.player_pair,
                pending.is_some(), eye, agents.tiers().ped_radius[0]))
        });
        let skip: Vec<u32> = picks.iter().map(|p| p.agent).collect();
        {
            let mut st = self.state.lock().unwrap();
            if (!agents.enabled() && !st.people.is_empty())
                || skin_owners_changed(&st.skin_active, &picks)
            {
                // Agent indices are local to this upload. Never reuse the
                // old skip set, or movement thresholds, across a handoff.
                st.skin_changed = true;
                st.people_synced_once = false;
                st.people.clear();
            }
            if let Some(fixed) = &mut st.fixed_reference {
                // skin_selection has already required the bound actor library.
                // Never attest a portrait gathered from a separate GPU pose.
                fixed.offer((pending.is_none() && !picks.is_empty()
                    && picks.iter().all(|p| p.live_vertex_count() == 0))
                    .then_some(&agents.reference_pose));
            }
            st.player_offer = offer;
            st.player_record = None;
            st.player_pending = pending;
            st.player_extra = 0;
            st.skin_active = picks;
        }
        if agents.enabled() {
            self.sync_people_from_except(agents, eye, &skip);
        }
    }

    /// `sync_people_from` without the agents in `skip` (sorted or not; the skin pass's bodies).
    fn sync_people_from_except(&self, agents: &crate::agents::AgentsGpu, eye: Vec3, skip: &[u32]) {
        {
            let mut st = self.state.lock().unwrap();
            if eye.y > RT_OVERVIEW_SKIP_ALT_M {
                if !st.people.is_empty() {
                    st.people.clear();
                    st.dyn_dirty = true;
                }
                return;
            }
            let gap = st.dyn_tlas_min_gap;
            if st.people_synced_once && st.tlas_live && st.frame_seq.saturating_sub(st.last_people_sync_frame) < gap {
                return;
            }
            st.last_people_sync_frame = st.frame_seq;
            st.people_synced_once = true;
        }
        let mut snap = Vec::with_capacity(MAX_RT_PEOPLE);
        agents.rt_people_snapshot(eye, RT_PEOPLE_RADIUS_M, MAX_RT_PEOPLE + skip.len(), &mut snap);
        if !skip.is_empty() {
            snap.retain(|p| !skip.contains(&p.agent));
        }
        self.sync_people(eye, &snap);
    }

    /// Keep only geometry spans validated against every Nanite leaf. These
    /// index the same vertices, indices and materials as the hardware scene.
    pub(crate) fn register_nanite_cards(&mut self, export: Option<&nanite::Sources>, objects: &[GpuObject],
        cells: &[(RtKey, Vec<RtGeom>, Vec3, Vec3)],
    ) {
        use crate::rt_gi::lumen::scene::multiview;
        let (Some(cache), Some(export)) = (&mut self.surface_cache, export) else { return };
        if !cache.stores_visibility() || self.regional { return; }
        let spans: HashSet<_> = objects.iter().enumerate().filter_map(|(i,o)| {
            let (_, n) = export.range(i,o)?;
            Some((o.base_vertex as u32, n, o.first_index, o.index_count, o.material, o.kind & 255))
        }).collect();
        let mut sources = BTreeMap::new();
        for (key, geoms, ..) in cells {
            if geoms.iter().any(|g| g.index_count < 3 || g.vertex_count == 0) { continue; }
            let ranges: Vec<_> = geoms.iter().enumerate().filter_map(|(i,g)| {
                spans.contains(&(g.base_vertex, g.vertex_count, g.first_index, g.index_count, g.material, g.kind))
                    .then_some((i as u32, g.index_count))
            }).collect();
            if !ranges.is_empty() {
                sources.insert(*key, multiview::Source::initial(geoms.len(), ranges));
            }
        }
        // A camera export may begin empty and publish its first exact model later.
        cache.register_multiview(&self.device, &self.bgl, [&self.vertex_buf,&self.index_buf,&self.geo_buf], sources);
        self.bytes += multiview::BYTES;
    }

    /// Build once from the initial table, before the host begins submitting
    /// poses. The lookup owns no copies of the city mesh or its index array.
    pub(crate) fn register_authored_geometry(
        &self,
        cells: &mut [(RtKey, Vec<RtGeom>, Vec3, Vec3)],
        indices: &[u32],
        materials: &[crate::authored::GpuMaterial],
    ) {
        let Some(motion) = &self.authored_motion else { return };
        motion.lock().unwrap().register(cells, indices);
        if crate::look::shader_features().park_aaa {
            for (_, geoms, ..) in cells {
                for g in geoms {
                    if materials.get(g.material as usize).is_some_and(|m| m.uses_uv0_cutout()) {
                        g.kind |= UV0_CUTOUT;
                    }
                }
            }
        }
    }

    /// Match the position edits submitted to the shared vertex buffer.
    /// Writes to the same BLAS coalesce until its next build. A non-resident
    /// BLAS will pick up the latest positions when it is built.
    pub(crate) fn vertices_written(&self, first: u32, vertices: &[Vertex]) {
        // A write can precede its BLAS refit or target an untracked range.
        if let Some(fixed) = &mut self.state.lock().unwrap().fixed_reference {
            fixed.invalidate();
        }
        if moved::on() {
            return self.vertices_moved(first, vertices);
        }
        let Some(motion) = &self.authored_motion else { return };
        let mut changed = Vec::new();
        motion.lock().unwrap().edits(first, vertices, |key| changed.push(key));
        if changed.is_empty() {
            return;
        }
        let mut guard = self.state.lock().unwrap();
        let st = &mut *guard;
        for key in changed {
            // Any pose write revokes static identity for this registration,
            // including motion before a resident BLAS has been allocated.
            if let Some(owners) = &mut st.history_owners {
                if let Some(b) = st.entries.get(&key).and_then(|e| e.built.as_ref()) {
                    owners.release(key, b.table_at, b.table_len);
                }
                owners.forget(key);
            }
            // Do not reuse a card built from an obsolete vertex span.
            if let Some(cache) = &self.surface_cache {
                cache.retire_multiview(key);
                cache.register(&self.queue, key, None, CardMask::VertexEdit);
            }
            let Some(e) = st.entries.get_mut(&key) else { continue };
            e.card_eligible = false;
            let Some(b) = e.built.as_mut() else { continue };
            if !b.moved && let Some(changes) = &mut st.static_changes {
                changes.record(&st.instances, key, e.min, e.max);
            }
            b.moved = true;
        }
    }

    /// (`--refit-moved-ray-vertices`, moved.rs) every structure that holds a
    /// changed position is marked for a refit, not for a build of its own.
    fn vertices_moved(&self, first: u32, vertices: &[Vertex]) {
        let mut guard = self.state.lock().unwrap();
        let st = &mut *guard;
        // the authored path's record of the poses stays true for when the switch goes off
        if let Some(motion) = &self.authored_motion {
            motion.lock().unwrap().edits(first, vertices, |_| {});
        }
        let entries = &st.entries;
        let marked = st.moves.write(first, vertices, |k| entries.get(&k).map(|e| &e.geoms[..]));
        for (key, min, max) in marked {
            let built = st.entries.get_mut(&key).and_then(|e| {
                e.card_eligible = false;
                e.built.as_ref()
            });
            if let Some(owners) = &mut st.history_owners {
                if let Some(b) = built {
                    owners.release(key, b.table_at, b.table_len);
                }
                owners.forget(key);
            }
            // Revoke both the cached visibility and the raster export before
            // the next query. Even an off-atlas wall can change another page.
            // Leave the TLAS owner eligible for a fresh outer projection.
            if let Some(cache) = &self.surface_cache {
                cache.retire_multiview(key);
                cache.register(&self.queue, key, None, CardMask::VertexEdit);
            }
            // (a door, a lift: a moving structure)
            crate::light_by_cause::note(crate::light_by_cause::MOVER, min, max);
            if built.is_some() && let Some(changes) = &mut st.static_changes {
                changes.record(&st.instances, key, min, max);
            }
        }
    }

    pub fn moved_status(&self) -> serde_json::Value {
        self.state.lock().unwrap().moves.status()
    }

    /// Register a BLAS source (replacing one of the same key).
    pub fn add(&self, key: RtKey, geoms: Vec<RtGeom>, min: Vec3, max: Vec3) {
        self.add_prepared(key, geoms, min, max, None);
    }

    /// Borrow exactly the BLAS input ranges before an upload relinquishes
    /// its CPU buffers. No work or retained source when cards are disabled.
    pub(crate) fn prepare_cards(&self, key: RtKey, geoms: &[RtGeom], min: Vec3, max: Vec3,
        source: crate::rt_gi::lumen::scene::source::Source<'_>,
    ) -> Option<Box<crate::rt_gi::lumen::scene::source::Plan>> {
        self.surface_cache.as_ref()?.prepare(key, geoms, min, max, source)
    }

    pub(crate) fn bind_history_owners(&mut self, objects: &wgpu::Buffer) {
        if let Some(owners) = crate::rt_gi::lumen::history::Owners::new(&self.device, &self.queue, objects) {
            self.state.get_mut().unwrap().history_owners = Some(Box::new(owners));
            self.history_bound = true;
            self.bytes += crate::rt_gi::lumen::history::BYTES;
        }
    }

    pub(crate) fn history_buffers(&self) -> Option<[wgpu::Buffer; 2]> {
        Some(self.state.lock().unwrap().history_owners.as_ref()?.buffers())
    }

    pub(crate) fn initial_history(
        &mut self,
        objects: &[GpuObject],
        buffer: &wgpu::Buffer,
    ) -> Option<InitialHistory> {
        // An unmonitored range can never pass the static history proof.
        let sources = self.authored_motion.as_mut()?.get_mut().unwrap().history_sources(objects)?;
        self.bind_history_owners(buffer);
        self.history_bound.then_some(sources)
    }

    pub(crate) fn add_prepared(&self, key: RtKey, geoms: Vec<RtGeom>, min: Vec3, max: Vec3,
        plan: Option<Box<crate::rt_gi::lumen::scene::source::Plan>>,
    ) {
        self.add_registered(key, geoms, min, max, plan, None);
    }

    pub(crate) fn prepare_kit(&self, tile: (u32, u8), (geoms, min, max): (Vec<RtGeom>, Vec3, Vec3),
        source: Option<crate::rt_gi::lumen::scene::source::Source<'_>>,
    ) -> KitRegistration {
        let key = RtKey::Kit(tile.0, tile.1);
        let plan = source.and_then(|src| self.prepare_cards(key, &geoms, min, max, src));
        // Oversized draws can exceed the card planner's budget but still
        // occlude an outer card. Verify their ranges independently.
        let ranges = source.filter(|_| self.surface_cache.as_ref().is_some_and(|c| c.stores_visibility()))
            .and_then(|src| moved::WideRanges::kit(&geoms, src));
        KitRegistration { key, geoms, min, max, plan, ranges }
    }

    pub(crate) fn add_kit(&self, kit: KitRegistration) {
        let KitRegistration { key, geoms, min, max, plan, ranges } = kit;
        self.add_registered_with_views(key, geoms, min, max, plan, ranges.map(Registration::Kit), None);
    }

    /// Register the geometry even when there is no source-derived card.
    /// Terrain and refused projections keep the ordinary outer pages.
    pub(crate) fn add_region_source(&self, key: RtKey, geom: RtGeom, min: Vec3, max: Vec3,
        plans: &RegionalPlans,
    ) {
        debug_assert!(self.regional);
        let plan = self.surface_cache.as_ref().and_then(|_| plans.get(key, geom, min, max));
        self.add_registered(key, vec![geom], min, max, plan, None);
    }

    pub(crate) fn add_registered(&self, key: RtKey, geoms: Vec<RtGeom>, min: Vec3, max: Vec3,
        plan: Option<impl Into<std::sync::Arc<CardPlan>>>,
        owner_index: Option<&crate::rt_gi::lumen::history::Index>,
    ) {
        self.add_registered_with_views(key, geoms, min, max, plan, owner_index.map(Registration::History), None);
    }

    fn add_registered_with_views(&self, key: RtKey, geoms: Vec<RtGeom>, min: Vec3, max: Vec3,
        plan: Option<impl Into<std::sync::Arc<CardPlan>>>,
        registration: Option<Registration<'_>>,
        views: Option<crate::rt_gi::lumen::scene::multiview::Source>,
    ) {
        let geoms: Vec<RtGeom> = geoms.into_iter().filter(|g| g.index_count >= 3 && g.vertex_count > 0).collect();
        if geoms.is_empty() {
            self.remove(key);
            return;
        }
        let triangles = geoms.iter().map(|g| g.index_count as u64 / 3).sum();
        let mut st = self.state.lock().unwrap();
        let plan: Option<std::sync::Arc<CardPlan>> = plan.map(Into::into);
        let card_eligible = !self.regional && self.surface_cache.is_some()
            && plan.as_ref().is_none_or(|p| p.camera_eligible());
        let model_group = match &registration {
            Some(Registration::Model(group)) => Some(*group),
            _ => None,
        };
        if let Some(old) = st.entries.insert(key, Entry { geoms, model_group, min, max, triangles, card_eligible, built: None }) {
            Self::retire(&mut st, key, old);
            if let Some(cache) = &self.surface_cache {
                cache.retire_multiview(key);
            }
        }
        if moved::indexed() {
            let st = &mut *st;
            st.moves.added(key, &st.entries[&key].geoms);
        }
        match registration {
            Some(Registration::Kit(ranges)) => st.moves.install_ranges(key, ranges),
            Some(Registration::History(index)) => {
                let state = &mut *st;
                if let Some(owners) = &mut state.history_owners {
                    owners.register(key, &state.entries[&key].geoms, index);
                }
            }
            Some(Registration::Model(_)) | None => {}
        }
        if !self.regional {
            st.spatial.insert(key, min, max);
        }
        if let Some(cache) = &self.surface_cache {
            let mask = if st.entries[&key].geoms.iter().any(|g| g.kind & UV0_CUTOUT != 0) {
                CardMask::Masked
            } else { CardMask::Opaque };
            cache.register(&self.queue, key, plan, mask);
            if let Some(source) = views {
                cache.register_model_views(key, source);
            }
        }
    }

    /// (`--mirrored-windows`) Which buildings the geometries of `key` are, before they are added.
    pub(crate) fn set_windows(&self, key: RtKey, rows: Vec<((u32, u32), crate::mirrored_windows::Row)>) {
        self.state.lock().unwrap().windows.set(key, rows);
    }

    /// Forget a source (its BLAS leaves the TLAS at the next encode).
    pub fn remove(&self, key: RtKey) {
        let mut st = self.state.lock().unwrap();
        if let Some(old) = st.entries.remove(&key) {
            Self::retire(&mut st, key, old);
            st.windows.forget(key);
            if let Some(cache) = &self.surface_cache {
                cache.retire_multiview(key);
                cache.register(&self.queue, key, None, CardMask::Opaque);
            }
        }
    }

    fn retire(st: &mut SceneState, key: RtKey, old: Entry) {
        st.moves.removed(key, &old.geoms);
        st.spatial.remove(key, old.min, old.max);
        st.built_set.remove(&key);
        if let Some(owners) = &mut st.history_owners {
            if let Some(b) = &old.built {
                owners.release(key, b.table_at, b.table_len);
            }
            owners.forget(key);
        }
        if let Some(b) = old.built {
            if st.instances.binary_search(&key).is_ok() {
                crate::sky_visibility::changed(old.min, old.max);
            }
            if crate::radiance_cache::local_light_wanted() && st.instances.binary_search(&key).is_ok() {
                note_probe_change(&mut st.probe_changes, old.min, old.max);
            }
            if st.instances.binary_search(&key).is_ok() {
                crate::light_by_cause::note(crate::light_by_cause::STATIC, old.min, old.max);
            }
            // A material swap can reuse both the key and the bounds.
            if let Some(changes) = &mut st.static_changes {
                changes.record(&st.instances, key, old.min, old.max);
            }
            st.table.free(b.table_at, b.table_len);
        }
    }

    /// Whether the statics are where the radiance cache's guard last saw them
    /// all, and the structure splits the masks.
    pub(crate) fn statics_checked(&self) -> bool {
        self.split_masks && !self.statics_dirty.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The guard is about to trace every resident probe whole.
    pub(crate) fn mark_statics_checked(&self) {
        self.statics_dirty.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    fn mark_statics_changed(&self) {
        self.statics_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// The kit maps' layers landed: their mean albedo (the last mip, linear).
    pub fn set_layer_means(&self, first: usize, means: &[[f32; 4]]) {
        self.mark_statics_changed();
        if !means.is_empty() {
            if let Some(fixed) = &mut self.state.lock().unwrap().fixed_reference { fixed.invalidate(); }
            self.queue.write_buffer(&self.layer_mean_buf, first as u64 * 16, bytemuck::cast_slice(means));
        }
    }

    /// (`--interior-pbr`) Set (or clear with None and `&[]`) the market's enclosure and its
    /// practicals (at most `MAX_INTERIOR_LIGHTS`); nothing without its code compiled in.
    pub fn set_interior(&self, enclosure: Option<RtInteriorBox>, lights: &[RtInteriorLight]) {
        let Some(interior) = &self.interior_buf else { return };
        let packed = enclosure.and_then(pack_interior_box);
        let count = lights.len().min(MAX_INTERIOR_LIGHTS);
        if count > 0 && lamp_table::wanted() {
            let mut all: [RtInteriorLight; MAX_INTERIOR_LIGHTS] = bytemuck::Zeroable::zeroed();
            all[..count].copy_from_slice(&lights[..count]);
            lamp_table::fill(&mut all, count);
            self.queue.write_buffer(interior, INTERIOR_LIGHTS_OFFSET, bytemuck::cast_slice(&all));
        } else if count > 0 {
            self.queue.write_buffer(interior, INTERIOR_LIGHTS_OFFSET, bytemuck::cast_slice(&lights[..count]));
        }
        let mut st = self.state.lock().unwrap();
        if let Some(fixed) = &mut st.fixed_reference { fixed.invalidate(); }
        st.interior_box_gpu = packed;
        st.interior_light_count = count as u32;
        let [oe, ib, ya] = packed.unwrap_or([[0.0; 4]; 3]);
        st.interior_params.origin_extent = oe;
        st.interior_params.inv_basis = ib;
        st.interior_params.y_active = [ya[0], ya[1], ya[2], if lamp_table::on() { 1.0 } else { ya[3] }];
        st.interior_params.light_scale[3] = count as f32;
        let params = st.interior_params;
        drop(st);
        self.queue.write_buffer(interior, 0, bytemuck::bytes_of(&params));
    }

    /// (`--interior-pbr`) The practicals' scale at the sky's hour (nothing without an enclosure).
    pub fn sync_interior_scale(&self, look: &crate::look::LookGpu) {
        let Some(interior) = &self.interior_buf else { return };
        let mut st = self.state.lock().unwrap();
        if st.interior_box_gpu.is_none() && st.interior_light_count == 0 {
            return;
        }
        let next = interior_scale(
            self.lumen_attached.then(|| look.sky.options().lights),
            look.options.sky.lights,
            self.compiled_features.source_lighting,
            self.compiled_features.source_lighting.then(|| look.sky.source_transport()).flatten(),
            st.interior_light_count,
        );
        let table = if lamp_table::on() { 1.0 } else { 0.0 };
        if st.interior_params.light_scale != next || (lamp_table::wanted() && st.interior_params.y_active[3] != table) {
            st.interior_params.light_scale = next;
            if lamp_table::wanted() {
                st.interior_params.y_active[3] = table;
            }
            let params = st.interior_params;
            drop(st);
            self.queue.write_buffer(interior, 0, bytemuck::bytes_of(&params));
        }
    }

    /// (`--interior-pbr`) The market's box's rows for the composite (None: none, at no cost without its code).
    pub fn interior_box_gpu(&self) -> Option<[[f32; 4]; 3]> {
        self.interior_buf.as_ref()?;
        self.state.lock().unwrap().interior_box_gpu
    }

    pub fn lumen_surface_cache_active(&self) -> bool { self.surface_cache.is_some() }

    /// Region cut or departure from traced coverage. Clear the admitted
    /// owners immediately, then rebuild from the next submitted native set.
    pub(crate) fn invalidate_lumen_surface_cache(&self) {
        if let Some(cache) = &self.surface_cache {
            cache.invalidate(&self.queue);
        }
    }

    pub fn lumen_radiosity_active(&self) -> bool {
        self.surface_cache.as_ref().is_some_and(|c| c.radiosity_active())
    }

    /// (`--local-light-updates`) The static set's changed boxes since the last call.
    pub(crate) fn take_probe_changes(&self) -> Vec<(Vec3, Vec3)> {
        std::mem::take(&mut self.state.lock().unwrap().probe_changes)
    }

    // Read scene state before acquiring any radiance-cache lock. The third
    // value covers skin updates that can move vertices without a new TLAS.
    pub(crate) fn lumen_generation(&self) -> (bool, (u64, u64, u64)) {
        let st = self.state.lock().unwrap();
        let live = st.tlas_live && (!st.instances.is_empty() || st.dyn_count > 0 || st.leaf.as_ref().is_some_and(|l| l.placed > 0));
        (live, fixed_reference::raw(&st))
    }

    pub fn lumen_surface_cache_frames(&self) -> Option<u64> {
        self.surface_cache.as_ref().map(|c| c.frames())
    }

    pub fn lumen_surface_cache_report(&self, data: Option<&[u8]>) -> serde_json::Value {
        self.surface_cache.as_ref().map_or_else(
            || serde_json::json!({"bound":false,"frames":null,"counters":null}),
            |c| c.report(data),
        )
    }

    pub fn lumen_surface_cache_stats(&self) -> serde_json::Value {
        self.surface_cache.as_ref().map_or_else(|| serde_json::json!({"bound":false,"frames":null}), |c| c.stats())
    }

    pub fn lumen_surface_cache_counters(&self, enc: &mut wgpu::CommandEncoder, out: &wgpu::Buffer, offset: u64) -> bool {
        self.surface_cache.as_ref().is_some_and(|c| c.copy_counts(enc, out, offset))
    }

    pub fn stats(&self) -> RtSceneStats {
        let st = self.state.lock().unwrap();
        let mut s = st.stats;
        s.far_tiles.enabled = crate::reflected_city::on();
        s.far_tiles.regional = self.regional;
        s.far_tiles.live = st.tlas_live;
        s.far_tiles.installed = st.far_city.shown.len();
        s.entries = st.entries.len();
        s.blas_built = st.built_set.len();
        s.blas_triangles = st.built_set.iter().filter_map(|k| st.entries.get(k)).map(|e| e.triangles).sum();
        s.dyn_people = st.people.len();
        s.dyn_verts_used = st.dyn_vert_next + st.room.more_verts;
        s.dyn_indices_used = st.dyn_idx_next + st.room.more_idx;
        s.dyn_models_in = st.dyn_models.len();
        (s.dyn_vert_cap, s.dyn_idx_cap) = st.room.caps();
        s.dyn_geos_used = st.dyn_geo_next;
        s.dented_cars = st.dented.served();
        s
    }

    /// Whether a TLAS with instances is built (no pass traces before).
    pub fn live(&self) -> bool {
        let st = self.state.lock().unwrap();
        st.tlas_live && (!st.instances.is_empty() || st.dyn_count > 0 || st.leaf.as_ref().is_some_and(|l| l.placed > 0))
    }

    fn static_instance_mask(&self) -> u8 {
        let mask = crate::rt_gi::lumen::motion_guard::static_mask(self.split_masks);
        crate::ray_guards::solid(crate::reflected_city::detailed(mask))
    }

    /// The frame's scene round `eye` (once a frame, before the first pass that
    /// traces): BLAS builds within the budget, the TLAS when the set changed.
    pub fn update(&self, enc: &mut wgpu::CommandEncoder, eye: Vec3) {
        self.update_with_props(enc, eye, None, None);
    }

    /// The renderer can leave and re-enter the city before a new TLAS
    /// submission. Drop only the observation and its unpublished offer.
    /// The pending skin work and its budget still belong to the scene.
    pub(crate) fn retire_player_observation(&self) {
        let mut st = self.state.lock().unwrap();
        st.player_record = None;
        st.player_offer = None;
    }

    fn published_player(&self) -> Option<std::sync::Arc<crate::rt_match::player::admission::Published>> {
        let st = self.state.lock().unwrap();
        if !st.tlas_live || st.frame_seq != st.last_tlas_frame || st.player_pending.is_some() {
            return None;
        }
        st.player_record.as_ref().filter(|p| p.frame == st.last_tlas_frame).cloned()
    }

    pub(crate) fn player_trace(&self, inputs: &crate::rt_match::SkinInputs<'_>)
        -> Option<std::sync::Arc<crate::rt_match::player::admission::Published>> {
        self.skin.get().filter(|s| s.owns(inputs))?;
        self.published_player()
    }

    /// Copy at light-field encode time, before any subsequent scene update.
    /// A match identifies a submitted instance, not a camera-visible pixel.
    pub(crate) fn player_skin_witness(&self) -> Option<serde_json::Value> {
        self.published_player().map(|record| record.json())
    }

    fn skin_selection(&self, agents: &crate::agents::AgentsGpu, eye: Vec3) -> Vec<crate::rt_match::SkinPick> {
        let Some(skin) = self.skin.get() else { return Vec::new() };
        if !agents.enabled() || eye.y > RT_OVERVIEW_SKIP_ALT_M {
            Vec::new()
        } else {
            let mut cands = Vec::new();
            agents.rt_skin_candidates(&mut cands);
            let t = agents.tiers();
            let src = agents.rt_skin_inputs().filter(|i| skin.owns(i)).map(|i| i.sources);
            src.map_or_else(Vec::new, |src| crate::rt_match::select(eye, &cands, src, &skin.layout, t.ped_radius, t.cre_radius))
        }
    }

    pub(crate) fn update_with_props(&self, enc: &mut wgpu::CommandEncoder, eye: Vec3,
        props: Option<&crate::props::PropsGpu>, origin: Option<crate::cluster_draw::PresentedFrame>,
    ) {
        let mut guard = self.state.lock().unwrap();
        Self::stage_pose(&mut guard, props);
        guard.stats.updates += 1;
        guard.frame_seq = guard.frame_seq.wrapping_add(1);
        let groves = props.and_then(|p| p.grove_frame(&self.dyn_buf)).unwrap_or_default();
        let stamp = origin.filter(|_| grove::observation::requested())
            .and_then(|frame| groves.origin(frame));
        self.update_scene(&mut guard, enc, eye, self.config.build_triangles, false,
            props.and_then(crate::props::PropsGpu::traced_wind), groves);
        if let Some(cache) = &self.surface_cache {
            let failed = cache.focus_cards(&self.device, &self.queue, enc, [&self.vertex_buf, &self.index_buf],
                |key| {
                    let entry = guard.entries.get(&key)?;
                    (entry.card_eligible && entry.ready()).then_some(entry.geoms.as_slice())
                });
            if let Some(key) = failed && let Some(entry) = guard.entries.get_mut(&key) {
                entry.card_eligible = false;
            }
        }
        guard.grove_origin = stamp;
        if let Some(tracker) = guard.wind_witness.sun.as_mut() {
            tracker.origin = origin;
        }
        let st = &mut *guard;
        if let Some(changes) = &mut st.static_changes
            && changes.publish(eye, &mut st.water_params)
        {
            self.queue.write_buffer(&self.water_buf, 0, bytemuck::bytes_of(&st.water_params));
        }
    }

    /// Capture current card lighting once the consuming GI pass can run.
    pub(crate) fn refresh_lumen_surface_cache(&self, enc: &mut wgpu::CommandEncoder, ts: crate::lighting::Ts<'_>) {
        if let Some(cache) = &self.surface_cache {
            cache.encode(enc, &self.queue, &self.bg, lumen_evidence::take(self), ts);
        }
    }

    #[cfg(test)]
    pub(crate) fn observe_lumen_surface_cache(&self, enc: &mut wgpu::CommandEncoder) {
        self.surface_cache.as_ref().unwrap().encode(enc, &self.queue, &self.bg, true, None);
    }

    /// (bench settling, no frame drawn) Build what the camera of the last
    /// look `update` wants, several frames' budget at a time; true when nothing
    /// wanted is left unbuilt, so a capture starts on the whole traced scene.
    pub fn prepare(&self, look: &crate::look::LookGpu) -> bool {
        self.prepare_with_props(look, None)
    }

    /// A settling update can upload a new palette without drawing. Always
    /// pair its BLAS work with the same source snapshot as a rendered frame.
    fn stage_pose(st: &mut SceneState, props: Option<&crate::props::PropsGpu>) {
        if let Some(p) = &mut st.posed {
            p.stage(props.and_then(crate::props::PropsGpu::posed_frame));
        }
    }

    pub(crate) fn prepare_with_props(&self, look: &crate::look::LookGpu, props: Option<&crate::props::PropsGpu>) -> bool {
        self.sync_interior_scale(look); // (`--interior-pbr`)
        let Some((_, eye, _, _)) = look.current_camera() else { return true };
        let mut guard = self.state.lock().unwrap();
        Self::stage_pose(&mut guard, props);
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rt-scene-prepare") });
        let left = self.update_scene(&mut guard, &mut enc, eye, self.config.build_triangles * 4, true, props.and_then(crate::props::PropsGpu::traced_wind),
            props.and_then(|p| p.grove_frame(&self.dyn_buf)).unwrap_or_default());
        drop(guard);
        if let Some(p) = props { p.retire_grove_prepare(&mut enc); }
        self.queue.submit([enc.finish()]);
        left == 0
    }

    /// Builds and drops BLASes round `eye` (at most `budget` triangles, one
    /// larger alone) and rebuilds the TLAS when the traced set changed. Returns
    /// how many wanted sources are still unbuilt.
    fn update_scene(&self, st: &mut SceneState, enc: &mut wgpu::CommandEncoder, eye: Vec3, budget: u64, force_dyn: bool,
        inputs: Option<(&wgpu::Buffer, &wind::Gpu)>, groves: grove::Plan<'_>,
    ) -> usize {
        const KIT_TILE_M: f32 = crate::kit::KIT_TILE_M as f32;
        let cfg = self.config;
        refit::begin();
        let mut local = self.local.begin();
        // (the lab's `rt_local`) build every static mesh again round its new origin, all at once
        let mut budget = budget;
        for k in st.built_set.iter().filter(|_| local::on()) {
            let Some(e) = st.entries.get_mut(k) else { continue };
            let center = e.center();
            if let Some(b) = &mut e.built && !b.moved && b.origin != local::static_origin(center) {
                b.moved = true;
                budget = u64::MAX / 4;
            }
        }
        // A preparation pass may rebuild the same camera without presenting it.
        st.grove_origin = None;
        if let Some(tracker) = st.wind_witness.sun.as_mut() {
            tracker.origin = None;
        }
        let player_offer = st.player_offer.take().filter(|_| !force_dyn && !self.regional);
        st.player_record = None;
        // A published regional TLAS is complete and static. A camera move
        // may reselect cards, and a history reset still needs a full sync.
        let cache_reentered = self.surface_cache.as_ref().is_some_and(|c| c.awaiting_sync());
        if self.regional && st.tlas_live && !cache_reentered && !st.moves.owes(moved::on())
            && st.instances.len() == st.entries.len() && st.built_set.len() == st.entries.len()
        {
            if let Some(cache) = &self.surface_cache {
                cache.update_camera(&self.queue, eye);
            }
            return 0;
        }
        // 0. Identify the 128 m tiles overlapped by built kit BLASes.
        // Authored models below use the exact group of the streamed upload.
        let mark_kit_cells = |mn: Vec3, mx: Vec3, out: &mut HashSet<(i32, i32)>| {
            let tx0 = (mn.x / KIT_TILE_M).floor() as i32;
            let tx1 = (mx.x / KIT_TILE_M).floor() as i32;
            let tz0 = (mn.z / KIT_TILE_M).floor() as i32;
            let tz1 = (mx.z / KIT_TILE_M).floor() as i32;
            for tx in tx0..=tx1 {
                for tz in tz0..=tz1 {
                    out.insert((tx, tz));
                }
            }
        };
        let mut kit_covered: HashSet<(i32, i32)> = HashSet::new();
        for k in &st.built_set {
            if let RtKey::Kit(..) = k && let Some(e) = st.entries.get(k) {
                mark_kit_cells(e.min, e.max, &mut kit_covered);
            }
        }
        // 1. All admitted regional geometry or the city's local grid cells.
        let city = (!self.regional).then_some((&st.spatial, cfg.scene_radius_m));
        let mut want = wanted_static(&st.entries, eye, city);
        // Break ties in favor of structural geometry before optional details.
        let priority_key = |k| (matches!(k, RtKey::AuthoredDetail(_)), k);
        want.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| priority_key(a.1).cmp(&priority_key(b.1))));
        // (`--reflected-city`) and the far city's boxes, built after all of those.
        let mut far_want = if self.regional { Vec::new() } else { st.far_city.wanted(eye, cfg.scene_radius_m) };
        far_want.retain(|w| st.entries.contains_key(&w.1));
        // 2a. build any unbuilt dynamic model BLASes (shared per-model prop/vehicle meshes, built once).
        let grove_n = groves.len();
        let grove_build = groves.build_triangles();
        let grove_changed = groves.owners != st.grove_owners;
        // Deferred pairs participate in demand feedback, but own no
        // triangles and cannot reserve ahead of a cold ordinary build.
        let track_pressure = grove_n != 0 || groves.deferred;
        let skin_cost: u64 = st.skin_active.iter().map(|p| u64::from(p.key.index_count / 3)).sum();
        // Keep the existing cold-build policy. Only an optional upgrade
        // must wait for *all* mandatory skin and every other build.
        let skin_charge = if track_pressure { skin_cost } else { 0 };
        let posed_reserve = if grove_n != 0 {
            st.posed.as_ref().filter(|p| p.pending() > 0)
                .map_or(0, posed::State::next_build_triangles)
        } else { 0 };
        let mut builds = BuildBudget::new(budget, skin_charge, grove_build, posed_reserve);
        let mut dyn_to_build: Vec<(u32, u32)> = st.dyn_models.iter().filter(|(_, m)| m.blas.is_none()).map(|(&k, _)| k).collect();
        dyn_to_build.sort_unstable();
        let mut new_dyn_blas: Vec<((u32, u32), wgpu::Blas, Vec<wgpu::BlasTriangleGeometrySizeDescriptor>)> = vec![];
        for mk in dyn_to_build {
            let m = &st.dyn_models[&mk];
            if !builds.take(m.triangles) {
                break;
            }
            let sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor> = m
                .parts
                .iter()
                .map(|&(_, vc, _, ic, part_flags)| wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count: vc,
                    index_format: Some(wgpu::IndexFormat::Uint32),
                    index_count: Some(ic),
                    // Foliage parts are non-opaque so `rt_hit` evaluates lacy twig-gap cutout in
                    // reflections without waking the shader on any opaque geometry; shadow rays pass
                    // `RAY_FLAG_FORCE_OPAQUE` for peak hardware speed.
                    flags: if part_flags == RT_DYN_PART_FOLIAGE {
                        wgpu::AccelerationStructureGeometryFlags::empty()
                    } else {
                        wgpu::AccelerationStructureGeometryFlags::OPAQUE
                    },
                })
                .collect();
            let blas = self.device.create_blas(
                &wgpu::CreateBlasDescriptor { label: Some("rt-dyn-blas"), flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build },
                wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: sizes.clone() },
            );
            new_dyn_blas.push((mk, blas, sizes));
        }
        // 2a'. (`--rt-shadows`, rt_leaf.rs) the leaf card twins' BLASes (built once, shared): the
        // cards non-opaque (the primary shadow ray tests each candidate's texel), a crown's wood
        // traced whole opaque.
        let mut new_leaf_blas: Vec<(u32, wgpu::Blas, Vec<wgpu::BlasTriangleGeometrySizeDescriptor>)> = vec![];
        if let Some(leaf) = &st.leaf {
            let mut to_build: Vec<u32> = leaf.models.iter().filter(|(_, m)| m.blas.is_none()).map(|(&k, _)| k).collect();
            to_build.sort_unstable();
            for id in to_build {
                let m = &leaf.models[&id];
                if !builds.take(m.triangles) {
                    break;
                }
                let sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor> = m
                    .parts
                    .iter()
                    .map(|&(_, vc, _, ic, opaque)| wgpu::BlasTriangleGeometrySizeDescriptor {
                        vertex_format: wgpu::VertexFormat::Float32x3,
                        vertex_count: vc,
                        index_format: Some(wgpu::IndexFormat::Uint32),
                        index_count: Some(ic),
                        flags: if opaque { wgpu::AccelerationStructureGeometryFlags::OPAQUE } else { wgpu::AccelerationStructureGeometryFlags::empty() },
                    })
                    .collect();
                let blas = self.device.create_blas(
                    &wgpu::CreateBlasDescriptor { label: Some("rt-leaf-blas"), flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build },
                    wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: sizes.clone() },
                );
                new_leaf_blas.push((id, blas, sizes));
            }
        }
        // 2b. static builds: the nearest unbuilt first, within the remaining budget (one larger alone).
        let mut models = nanite::ModelOwners::default();
        models.select(want.iter().map(|w| w.1), &st.entries, |_, entry| entry.ready());
        let mut new_blas: Vec<(RtKey, wgpu::Blas, Vec<wgpu::BlasTriangleGeometrySizeDescriptor>)> = vec![];
        for (i, (_, k)) in want.iter().chain(&far_want).enumerate() {
            let detailed = i < want.len();
            let e = &st.entries[k];
            if e.ready() || (!detailed && new_blas.iter().any(|b| b.0 == *k)) {
                continue;
            }
            match *k {
                RtKey::Kit(t, r) => {
                    if r == crate::kit::RUNG_NEAR && !cfg.kit_near {
                        continue;
                    }
                    if r == crate::kit::RUNG_MID && cfg.kit_near && st.entries.get(&RtKey::Kit(t, crate::kit::RUNG_NEAR)).is_some_and(|n| n.built.is_some()) {
                        continue;
                    }
                }
                RtKey::FarBox(tx, tz) if detailed && kit_covered.contains(&(tx, tz)) => continue,
                RtKey::FarAuthored(_) if detailed && models.covers(*k) => continue,
                RtKey::StructureFar(g) if st.entries.get(&RtKey::StructureNear(g)).is_some_and(|n| n.built.is_some()) => continue,
                _ => {}
            }
            if (local::on() && new_blas.len() == local::STATIC_BUILDS) || !builds.take(e.triangles) {
                break;
            }
            let sizes = static_sizes(&e.geoms);
            // Positions can change without changing the topology, BLAS
            // capacity, hit table or primitive IDs. Keep those allocations.
            let blas = if let Some(b) = &e.built {
                b.blas.clone()
            } else {
                self.device.create_blas(
                    &wgpu::CreateBlasDescriptor { label: Some("rt-blas"), flags: local::flags(wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE), update_mode: wgpu::AccelerationStructureUpdateMode::Build },
                    wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: sizes.clone() },
                )
            };
            new_blas.push((*k, blas, sizes));
        }
        // the new static BLASes' geometry table entries.
        let mut tables = vec![];
        for (k, _, _) in &new_blas {
            if let Some(b) = &st.entries[k].built {
                tables.push(Some((b.table_at, b.table_len)));
                continue;
            }
            let geos = st.far_city.entries(*k, st.entries[k].geoms.iter().map(|g| [g.base_vertex, g.first_index, g.material, g.kind]).collect());
            let geos = st.windows.entries(*k, geos);
            let n = geos.len() as u32;
            let Some(at) = st.table.alloc(n) else {
                tables.push(None);
                continue;
            };
            self.queue.write_buffer(&self.geo_buf, at as u64 * 16, bytemuck::cast_slice(&geos));
            if let Some(owners) = &st.history_owners {
                owners.upload(*k, at, n);
            }
            tables.push(Some((at, n)));
        }
        // 3. drops: built static BLASes now far away (scan only `built_set`, ~50-160 keys).
        let far: Vec<RtKey> = if self.regional {
            Vec::new()
        } else {
            st.built_set.iter().copied().filter(|k| st.entries.get(k).is_some_and(|e| e.distance(eye) > st.far_city.keep_m(*k, cfg.drop_radius_m))).collect()
        };
        for k in far {
            st.built_set.remove(&k);
            if let Some(b) = st.entries.get_mut(&k).and_then(|e| e.built.take()) {
                if let Some(owners) = &st.history_owners {
                    owners.release(k, b.table_at, b.table_len);
                }
                st.table.free(b.table_at, b.table_len);
                st.stats.blas_dropped += 1;
            }
        }
        // (moved.rs) the structures whose vertices moved, after the drops above.
        let mut moved_blas: Vec<(RtKey, wgpu::Blas, Vec<wgpu::BlasTriangleGeometrySizeDescriptor>)> = vec![];
        let on = moved::on();
        if on || st.moves.owes(on) {
            let entries = &st.entries;
            let ordered = refit::ordered();
            let resident = |k| {
                let e: &Entry = entries.get(&k)?;
                let b = e.built.as_ref().filter(|b| !b.moved)?;
                Some(moved::Resident { distance: e.distance(eye), triangles: e.triangles, updatable: b.updatable })
            };
            let steps = if on { st.moves.plan(st.frame_seq, ordered, resident) } else { st.moves.release(resident) };
            for (k, step) in steps {
                let Some(e) = st.entries.get_mut(&k) else { continue };
                let sizes = static_sizes(&e.geoms);
                let Some(b) = &mut e.built else { continue };
                if moved::new_structure(step, b.updatable, ordered) {
                    b.blas = self.device.create_blas(
                        &wgpu::CreateBlasDescriptor { label: Some("rt-blas-moved"), flags: local::flags(wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE | wgpu::AccelerationStructureFlags::ALLOW_UPDATE), update_mode: wgpu::AccelerationStructureUpdateMode::Build },
                        wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: sizes.clone() },
                    );
                    b.updatable = true;
                }
                refit::refit_next(&b.blas, step == moved::Step::Refit);
                b.geometry_updates += 1;
                moved_blas.push((k, b.blas.clone(), sizes));
            }
            // the guard that traces only moving bodies has to look at every ray once
            if !moved_blas.is_empty() {
                self.mark_statics_changed();
                // Also cover a refit deferred by the BLAS budget and a later
                // rebuild under exactly the same table slot, key and bounds.
                if self.surface_cache.is_some() && moved_blas.iter().any(|(k, ..)| st.instances.contains(k)) {
                    self.invalidate_lumen_surface_cache();
                }
            }
        }
        // (`--rt-scene-match`) the posed bodies' slots: built again or refitted every frame
        // they hold one, which also rebuilds the TLAS below (a BLAS never newer than it).
        let skin = self.skin.get().filter(|_| !st.skin_active.is_empty());
        let skin_n = if skin.is_some() { st.skin_active.len() } else { 0 };
        let skin_sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor>;
        let wind_plan;
        // All BLAS build entries this frame (static + newly uploaded dynamic models).
        let mut entries: Vec<wgpu::BlasBuildEntry> = new_blas
            .iter()
            .zip(&tables)
            .filter(|(_, t)| t.is_some())
            .map(|(new, _)| new)
            // (moved.rs) not new instances: they are built here but keep their identity
            .chain(&moved_blas)
            .map(|(k, blas, sizes)| (blas, sizes, &st.entries[k], local.add(local::static_origin(st.entries[k].center()))))
            .map(|(blas, sizes, e, (transform_buffer, transform_buffer_offset))| wgpu::BlasBuildEntry {
                blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(
                    e
                        .geoms
                        .iter()
                        .zip(sizes)
                        .map(|(g, s)| wgpu::BlasTriangleGeometry { size: s, vertex_buffer: &self.vertex_buf, first_vertex: g.base_vertex, vertex_stride: STRIDE, index_buffer: Some(&self.index_buf), first_index: Some(g.first_index), transform_buffer, transform_buffer_offset })
                        .collect(),
                ),
            })
            .collect();
        for (mk, blas, sizes) in &new_dyn_blas {
            let m = &st.dyn_models[mk];
            entries.push(wgpu::BlasBuildEntry {
                blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(
                    m.parts
                        .iter()
                        .zip(sizes)
                        .map(|(&(v_abs, _, i_abs, _, _), s)| wgpu::BlasTriangleGeometry {
                            size: s,
                            vertex_buffer: &self.dyn_buf,
                            first_vertex: v_abs,
                            vertex_stride: STRIDE,
                            index_buffer: Some(&self.dyn_buf),
                            first_index: Some(i_abs),
                            transform_buffer: None,
                            transform_buffer_offset: None,
                        })
                        .collect(),
                ),
            });
        }
        if let Some(leaf) = &st.leaf {
            for (id, blas, sizes) in &new_leaf_blas {
                let m = &leaf.models[id];
                entries.push(wgpu::BlasBuildEntry {
                    blas,
                    geometry: wgpu::BlasGeometries::TriangleGeometries(
                        m.parts
                            .iter()
                            .zip(sizes)
                            .map(|(&(v_first, _, i_abs, _, _), s)| wgpu::BlasTriangleGeometry {
                                size: s,
                                vertex_buffer: &self.dyn_buf,
                                first_vertex: v_first,
                                vertex_stride: (LEAF_VERT_WORDS * 4) as u64,
                                index_buffer: Some(&self.dyn_buf),
                                first_index: Some(i_abs),
                                transform_buffer: None,
                                transform_buffer_offset: None,
                            })
                            .collect(),
                    ),
                });
            }
        }
        let n_builds = entries.len() + skin_n;
        // 4. static instances: what is wanted and built (or built this frame), suppressing superseded stand-ins.
        let built_keys: HashSet<RtKey> = new_blas.iter().zip(&tables).filter(|(_, t)| t.is_some()).map(|((k, _, _), _)| *k).collect();
        for k in &built_keys {
            if let RtKey::Kit(..) = k && let Some(e) = st.entries.get(k) {
                mark_kit_cells(e.min, e.max, &mut kit_covered);
            }
        }
        // A pending build without space in the hit table cannot replace its box.
        models.select(want.iter().map(|w| w.1), &st.entries, |k, entry| entry.ready() || built_keys.contains(&k));
        let is_built = |st: &SceneState, k: &RtKey| st.entries.get(k).is_some_and(Entry::ready) || built_keys.contains(k);
        // Skin records are appended unconditionally. Reserve them with
        // the admitted grove records before truncating any static keys.
        let static_cap = (MAX_INSTANCES as usize).saturating_sub(skin_n + grove_n);
        let candidates = want
            .iter()
            .filter_map(|(_, k)| models.take(*k, &st.entries))
            .filter(|k| is_built(&st, k))
            .filter(|k| match *k {
                RtKey::Kit(t, r) if r == crate::kit::RUNG_MID => !(cfg.kit_near && is_built(&st, &RtKey::Kit(t, crate::kit::RUNG_NEAR))),
                RtKey::Kit(_, r) if r == crate::kit::RUNG_NEAR => cfg.kit_near,
                RtKey::FarBox(tx, tz) => !kit_covered.contains(&(tx, tz)),
                // (`--rt-near-streets`) a tile's far strips only where its near pack is not built
                // (they stay built, so an evicted pack falls back to them at once)
                RtKey::StreetFar(g) => !is_built(&st, &RtKey::Street(g)),
                RtKey::StructureFar(g) => !is_built(&st, &RtKey::StructureNear(g)),
                _ => true,
            })
            .filter(|k| !groves.replaces(*k));
        let mut inst = grove::static_owners(candidates, static_cap, &st.grove_pairs);
        // Keep the forward fallback while a budgeted regional build is
        // incomplete. A partial TLAS would treat missing blockers as sky.
        if self.regional && inst.len() != st.entries.len() {
            inst.clear();
        }
        inst.sort();
        // (`--reflected-city`) the far boxes no detailed instance stands for, after all other instances.
        let mut far_inst: Vec<RtKey> = vec![];
        if !far_want.is_empty() {
            let mut near_cells = HashSet::new();
            for k in &inst {
                if let RtKey::Kit(..) = k {
                    let e = &st.entries[k];
                    mark_kit_cells(e.min, e.max, &mut near_cells);
                }
            }
            far_inst = far_want.iter().map(|w| w.1)
                .filter(|k| is_built(&st, k) && inst.binary_search(k).is_err())
                .filter(|k| match *k {
                    RtKey::FarBox(tx, tz) => !near_cells.contains(&(tx, tz)),
                    RtKey::FarAuthored(group) => !models.admitted(group, &inst),
                    _ => true,
                })
                .collect();
        }
        // Keep room for every existing instance and its possible leaf twin.
        // The posed tree either fits in full or keeps the ordinary representation.
        let others = st.props.len() + st.agents.len() + st.people.len() + skin_n;
        let room = others + posed::COUNT <= DYN_INST_CAP
            && inst.len() + grove_n + others + st.props.len() + posed::COUNT <= MAX_INSTANCES as usize;
        if !force_dyn && !st.grove_pairs.is_empty() {
            st.grove_pressure.observe(if track_pressure { builds.pressure } else { 0 });
        }
        let frame_limit = budget;
        let budget = builds.left;
        let fig = st.posed.as_mut().map_or_else(posed::Decision::default, |p| {
            p.prepare(&self.device, &self.queue, &self.dyn_buf, budget, builds.discretionary == 0, room)
        });
        // Record the same measured workload with either setting. The cold
        // build policy above uses skin_charge independently of these totals.
        let mut built_now = skin_cost + builds.discretionary + fig.built_triangles;
        st.stats.blas_builds += fig.builds;
        st.stats.built_triangles += fig.built_triangles;
        // 5. decide TLAS rebuild before computing dynamic instance 3x4 transforms (skips up to
        //    1472 sin/cos + quaternion matrix builds on throttled non-rebuild frames).
        let static_changed = inst != st.instances || far_inst != st.far_city.shown || n_builds > 0 || !st.tlas_live;
        let dyn_due = force_dyn || st.frame_seq.saturating_sub(st.last_tlas_frame) >= st.dyn_tlas_min_gap;
        // An eye can cross a shadow LOD boundary while the prop list stays identical.
        let leaf_changed = !static_changed && !st.dyn_dirty && dyn_due && st.leaf.as_ref().is_some_and(|leaf| {
            leaf.selected.len() != st.props.len() || st.props.iter().zip(&leaf.selected).any(|(p, &id)| leaf.select_mesh(p, eye) != id)
        });
        let wind = inputs.and_then(|(buffer, gpu)| {
            (st.leaf.as_ref()?.wind_owner.as_ref() == Some(buffer)).then_some(gpu)
        });
        let mut rebuild = static_changed || st.skin_changed || (st.dyn_dirty && dyn_due) || leaf_changed || cache_reentered || fig.changed;
        // Rebuild with every moving BLAS, including the first and last frame
        // of eligibility even when a stationary camera sees no other changes.
        rebuild |= st.stats.wind.placed != 0 || grove_changed || grove_build != 0;
        // (`--leaf-query-cards-only`) a flip of the toggle writes every mask again
        let remask = crate::ray_guards::masks_changed();
        rebuild |= remask;
        let wind_budget = if wind.is_some() {
            budget.saturating_sub(fig.built_triangles).saturating_sub(skin_cost.saturating_sub(skin_charge))
        } else { 0 };
        if !rebuild && let (Some(gpu), Some(leaf)) = (wind, &st.leaf) {
            rebuild = gpu.in_range(leaf, &st.props, eye, wind_budget);
        }
        let mut placed: Vec<DynPlaced> = Vec::new();
        // (mesh, snapshot index, opaque companion). The pose must follow
        // the same source through BLAS admission and TLAS truncation.
        let mut twins: Vec<(u32, usize, Option<usize>)> = Vec::new();
        if rebuild {
            if let Some(leaf) = st.leaf.as_mut() {
                leaf.selected.clear();
                for p in &st.props {
                    let mesh = leaf.select_mesh(p, eye);
                    leaf.selected.push(mesh);
                }
            }
            let new_dyn_set: HashSet<(u32, u32)> = new_dyn_blas.iter().map(|(mk, _, _)| *mk).collect();
            let dyn_ready = |mk: (u32, u32)| st.dyn_models.get(&mk).is_some_and(|m| m.blas.is_some()) || new_dyn_set.contains(&mk);
            let new_leaf_set: HashSet<u32> = new_leaf_blas.iter().map(|(id, _, _)| *id).collect();
            let leaf_ready = |id: u32| st.leaf.as_ref().is_some_and(|l| l.models.get(&id).is_some_and(|m| m.blas.is_some()) || new_leaf_set.contains(&id));
            let reserved = skin_n + fig.groups;
            let dyn_cap = DYN_INST_CAP.saturating_sub(reserved).min((MAX_INSTANCES as usize).saturating_sub(inst.len() + reserved + grove_n));
            placed.reserve(dyn_cap.min(st.props.len() + st.agents.len() + st.people.len()));
            let mut leaf_trees = [[0u32; 2]; 2];
            for (i, p) in st.props.iter().enumerate() {
                if placed.len() >= dyn_cap {
                    break;
                }
                if fig.replace.as_ref() == Some(p) {
                    continue; // retire both the ordinary geometry and its leaf-card twin
                }
                let mk = (RT_DYN_KIND_PROP, p.model);
                let wanted = st.leaf.as_ref().and_then(|l| l.selected[i]);
                let twin = wanted.filter(|&mesh| leaf_ready(mesh));
                if wanted.is_some() {
                    let d = Vec3::from_array(p.pos).distance(eye);
                    for (n, _) in leaf_trees.iter_mut().zip(LEAF_COUNT_M).filter(|(_, m)| d <= *m) {
                        *n = [n[0] + 1, n[1] + u32::from(twin.is_none())];
                    }
                }
                if !dyn_ready(mk) {
                    // a crown traced whole for the shadow (rt_leaf.rs `Twin::Whole`)
                    if let Some(mesh) = twin {
                        twins.push((mesh, i, None));
                    }
                    continue;
                }
                if let Some(mesh) = twin {
                    twins.push((mesh, i, Some(placed.len())));
                }
                let smax = p.scale[0].abs().max(p.scale[1].abs()).max(p.scale[2].abs());
                placed.push(DynPlaced {
                    model_key: mk,
                    card_actor: None,
                    dent_requested: false,
                    transform: p.transform(),
                    color_flags: [p.color[0], p.color[1], p.color[2], 0.0],
                    extra_flags: p.variant,
                    pos: p.pos,
                    scale_max: smax,
                });
            }
            for a in &st.agents {
                if placed.len() >= dyn_cap {
                    break;
                }
                let mk = (RT_DYN_KIND_VEHICLE, st.dented.model(a.model, |id| dyn_ready((RT_DYN_KIND_VEHICLE, id))));
                if !dyn_ready(mk) {
                    continue;
                }
                let rgb = unpack_srgb_rgb(a.color);
                let parked = (a.flags & crate::agents::FLAG_PARKED) != 0;
                if !parked {
                    let (at, s) = (Vec3::from_array(a.pos), a.scale.abs().max(0.5));
                    crate::light_by_cause::note(crate::light_by_cause::MOVER, at - Vec3::new(3.0, 0.2, 3.0) * s, at + Vec3::new(3.0, 2.2, 3.0) * s);
                }
                let braking = !parked && (a.flags & crate::agents::FLAG_BRAKING) != 0;
                let headlamps = !parked && (a.flags & crate::agents::FLAG_HEADLAMPS) != 0;
                let in_bore = (a.flags & eo_agents::AGENT_IN_BORE) != 0;
                let extra_flags = (u32::from(in_bore) * RT_VEH_IN_BORE)
                    | (u32::from(parked) * RT_VEH_PARKED)
                    | (u32::from(headlamps) * RT_VEH_HEADLAMPS)
                    | (u32::from(braking) * RT_VEH_BRAKING);
                placed.push(DynPlaced {
                    model_key: mk,
                    card_actor: a.card_actor,
                    dent_requested: a.model >= crate::agents_dents_rays::FIRST_ID,
                    transform: agent_transform_3x4(a.pos, a.rot, a.scale),
                    color_flags: [rgb[0], rgb[1], rgb[2], if braking { 1.0 } else { 0.0 }],
                    extra_flags,
                    pos: a.pos,
                    scale_max: a.scale.abs(),
                });
            }
            for pe in &st.people {
                if placed.len() >= dyn_cap {
                    break;
                }
                {
                    let at = Vec3::from_array(pe.pos);
                    crate::light_by_cause::note(crate::light_by_cause::MOVER, at - Vec3::new(0.6, 0.1, 0.6), at + Vec3::new(0.6, 2.0, 0.6));
                }
                if skin_n > 0 && st.skin_active.iter().any(|s| s.agent == pe.agent) {
                    continue; // (`--rt-scene-match`) posed by the skin pass
                }
                let pose_key = (RT_DYN_KIND_PERSON, person_rt_model_id(pe.model, pe.pose));
                let fallback_key = (RT_DYN_KIND_PERSON, person_rt_model_id(pe.model, RT_PERSON_POSE_IDLE));
                let mk = if dyn_ready(pose_key) {
                    pose_key
                } else if dyn_ready(fallback_key) {
                    fallback_key
                } else {
                    continue;
                };
                placed.push(DynPlaced {
                    model_key: mk,
                    card_actor: pe.card_actor,
                    dent_requested: false,
                    transform: agent_transform_3x4(pe.pos, pe.rot, pe.scale),
                    color_flags: pe.color_flags,
                    extra_flags: pe.pose,
                    pos: pe.pos,
                    scale_max: pe.scale.abs(),
                });
            }
            st.stats.leaf_trees = leaf_trees;
            // the twins go last, nearest first, in what the TLAS has left
            st.stats.leaf_instances_asked = twins.len();
            twins.truncate((MAX_INSTANCES as usize).saturating_sub(inst.len() + placed.len() + reserved + grove_n));
        }
        let mut has_cards = if twins.is_empty() { Vec::new() } else { vec![false; placed.len()] };
        for &(_, _, at) in &twins {
            if let Some(i) = at {
                has_cards[i] = true;
            }
        }
        let grove_first = inst.len() + placed.len() + skin_n + fig.groups;
        let near_inst = grove_first + grove_n + twins.len();
        st.stats.far_tiles.eligible = far_inst.len();
        far_inst.truncate((MAX_INSTANCES as usize).saturating_sub(near_inst));
        st.stats.far_tiles.over_capacity = st.stats.far_tiles.eligible - far_inst.len();
        let total_inst = near_inst + far_inst.len();
        // The last blocker can leave the set. Clear the old slots before
        // forgetting their count, so a smaller future TLAS cannot revive them.
        let tracked = grove_changed || st.skin_changed || st.stats.wind.bytes != 0 || st.posed.is_some() || self.lumen_attached || self.authored_motion.is_some()
            || self.surface_cache.is_some() || st.lumen_ownership.is_some();
        let publish = publish_trace_set(rebuild, total_inst, st.tlas_live, tracked);
        if publish { groves.encode(&self.queue, enc, &mut entries, &mut local, st.frame_seq); }
        st.stats.blas_builds += groves.builds();
        st.stats.built_triangles += grove_build;
        if publish {
            if let (Some(gpu), Some(leaf)) = (wind, &st.leaf) {
                wind_plan = gpu.plan(leaf, &st.props, &twins, eye, wind_budget);
                gpu.dispatch(enc, &self.queue, &wind_plan);
                for (i, pick) in wind_plan.picks.iter().enumerate() {
                    let (transform_buffer, transform_buffer_offset) = local.add(pick.origin);
                    entries.push(wgpu::BlasBuildEntry {
                        blas: gpu.blas[i].next(pick.mesh, st.frame_seq),
                        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                            size: &pick.size, vertex_buffer: &gpu.positions, first_vertex: pick.first_vertex, vertex_stride: 16,
                            index_buffer: Some(&self.dyn_buf), first_index: Some(pick.first_index),
                            transform_buffer, transform_buffer_offset,
                        }]),
                    });
                }
                built_now += wind_plan.triangles;
                st.stats.blas_builds += wind_plan.picks.len() as u64;
                st.stats.built_triangles += wind_plan.triangles;
            } else {
                wind_plan = wind::Plan::default();
            }
            // Only now do we know the exact remaining build capacity.
            // Keep the original occupants until static, dynamic, posed,
            // grove and moving leaf jobs have all been admitted.
            if let Some(sk) = skin {
                let mut total = skin_cost;
                if let Some(pending) = st.player_pending.take() {
                    st.player_extra = pending.admit(&mut st.skin_active, frame_limit, built_now);
                    built_now += st.player_extra;
                    total += st.player_extra;
                    sk.dispatch(&self.queue, enc, &st.skin_active, pending.lts.as_ref().map(|(q, n)| (q, *n)));
                }
                st.stats.blas_builds += skin_n as u64;
                st.stats.built_triangles += total;
                skin_sizes = st.skin_active.iter().map(|p| crate::rt_match::size_descriptor(p.key.vcount, p.key.index_count)).collect();
                for (p, s) in st.skin_active.iter().zip(&skin_sizes) {
                    let (v, i) = sk.layout.words(p.slot as usize);
                    let (transform_buffer, transform_buffer_offset) = local.add(local::origin(Vec3::from_array(p.pos)));
                    entries.push(wgpu::BlasBuildEntry {
                        blas: sk.blas[p.slot as usize].next(p.key.mesh(), st.frame_seq),
                        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                            size: s,
                            vertex_buffer: &self.dyn_buf,
                            first_vertex: (v / 5) as u32,
                            vertex_stride: STRIDE,
                            index_buffer: Some(&self.dyn_buf),
                            first_index: Some(i as u32),
                            transform_buffer,
                            transform_buffer_offset,
                        }]),
                    });
                }
            }
            st.stats.wind.placed = wind_plan.picks.len();
            st.stats.wind.triangles = wind_plan.triangles;
            st.stats.wind.candidates = wind_plan.candidates;
            st.stats.wind.preferred = wind_plan.preferred;
            st.stats.wind.projected = wind_plan.projected;
            st.stats.wind.over_slots = wind_plan.over_slots;
            st.stats.wind.over_triangles = wind_plan.over_triangles;
            // Instance membership and BLAS identity control hard resets. A
            // dynamic-only TLAS rebuild invokes per-segment checks instead.
            if st.lumen_ownership.is_some() && (!st.tlas_live || grove_changed || inst != st.instances
                || inst.iter().any(|key| built_keys.contains(key))
                || crate::reflected_city::on() && far_probe_changed(&st.far_city.shown, &far_inst, &built_keys)) {
                // (`--one-light-cache` bit 128) the sky's cells round what came and left
                if st.tlas_live && crate::one_light_cache::launched() {
                    let came = inst.iter().filter(|k| built_keys.contains(*k) || st.instances.binary_search(k).is_err());
                    let left = st.instances.iter().filter(|k| inst.binary_search(k).is_err());
                    for e in came.chain(left).filter_map(|k| st.entries.get(k)) {
                        crate::sky_visibility::changed(e.min, e.max);
                    }
                }
                // (`--light-by-cause`) what came and what left (a removed one is noted in `retire`)
                if crate::light_by_cause::mode() != 0 && st.tlas_live {
                    let came = inst.iter().filter(|k| built_keys.contains(*k) || st.instances.binary_search(k).is_err());
                    let left = st.instances.iter().filter(|k| inst.binary_search(k).is_err());
                    for e in came.chain(left).filter_map(|k| st.entries.get(k)) {
                        crate::light_by_cause::note(crate::light_by_cause::STATIC, e.min, e.max);
                    }
                }
                if crate::radiance_cache::local_light_wanted() {
                    // what came, what was rebuilt, and what left (a removed one is noted in `retire`)
                    let came = inst.iter().filter(|k| built_keys.contains(*k) || st.instances.binary_search(k).is_err());
                    let left = st.instances.iter().filter(|k| inst.binary_search(k).is_err());
                    for e in came.chain(left).filter_map(|k| st.entries.get(k)) {
                        note_probe_change(&mut st.probe_changes, e.min, e.max);
                    }
                    // (the guard that looks at moving bodies alone has to look at every ray once)
                    self.mark_statics_changed();
                }
                st.lumen_ownership = st.lumen_ownership.map(|v| v.wrapping_add(1));
            }
            let mut tlas = self.tlas.lock().unwrap();
            let table_of: HashMap<RtKey, u32> = new_blas.iter().zip(&tables).filter_map(|((k, _, _), t)| t.map(|t| (*k, t.0))).collect();
            let blas_of = |k: &RtKey| -> (&wgpu::Blas, u32, Vec3) {
                match new_blas.iter().find(|(nk, _, _)| nk == k) {
                    Some((_, b, _)) if table_of.contains_key(k) => (b, table_of[k], local::static_origin(st.entries[k].center())),
                    _ => {
                        let b = st.entries[k].built.as_ref().unwrap();
                        (&b.blas, b.table_at, b.origin)
                    }
                }
            };
            let dyn_blas_of = |mk: (u32, u32)| -> &wgpu::Blas {
                match new_dyn_blas.iter().find(|(k, _, _)| *k == mk) {
                    Some((_, b, _)) => b,
                    None => st.dyn_models[&mk].blas.as_ref().unwrap(),
                }
            };
            let leaf_blas_of = |id: u32| -> &wgpu::Blas {
                match new_leaf_blas.iter().find(|(k, _, _)| *k == id) {
                    Some((_, b, _)) => b,
                    None => st.leaf.as_ref().unwrap().models[&id].blas.as_ref().unwrap(),
                }
            };
            let old_total = st.instances.len() + st.dyn_count + st.leaf.as_ref().map_or(0, |l| l.placed) + st.far_city.shown.len();
            for (i, k) in inst.iter().enumerate() {
                let (b, at, origin) = blas_of(k);
                let mask = self.static_instance_mask();
                tlas[i] = Some(wgpu::TlasInstance::new(b, local::moved(origin), at, mask));
            }
            for (i, k) in far_inst.iter().enumerate() {
                let (b, at, origin) = blas_of(k);
                tlas[near_inst + i] = Some(wgpu::TlasInstance::new(b, local::moved(origin), at, crate::reflected_city::MASK));
            }
            if !placed.is_empty() || skin_n > 0 || fig.groups > 0 {
                let mut gpu_insts: Vec<RtDynInstGpu> = Vec::with_capacity(placed.len() + skin_n + fig.groups);
                for (di, p) in placed.iter().enumerate() {
                    let dm = &st.dyn_models[&p.model_key];
                    gpu_insts.push(RtDynInstGpu {
                        color_flags: p.color_flags,
                        meta: [dm.geo_base, p.model_key.0, p.extra_flags, if has_cards.get(di).copied().unwrap_or(false) { RT_DYN_INST_HAS_CARDS } else { 0 }],
                        pos_radius: [p.pos[0], p.pos[1], p.pos[2], dm.radius * p.scale_max],
                    });
                    let b = dyn_blas_of(p.model_key);
                    tlas[inst.len() + di] = Some(wgpu::TlasInstance::new(b, p.transform, encode_dyn_custom_data(di as u32), crate::ray_guards::solid(crate::reflected_city::detailed(0xff))));
                }
                // (`--rt-scene-match`) the posed bodies: world-space vertices, so no rotation (local.rs).
                if let Some(sk) = skin {
                    for (j, p) in st.skin_active.iter().enumerate() {
                        let di = placed.len() + j;
                        gpu_insts.push(RtDynInstGpu {
                            color_flags: p.color_flags,
                            meta: [(crate::rt_match::SKIN_GEO_FIRST + p.slot as usize) as u32, RT_DYN_KIND_PERSON, 0, 0],
                            pos_radius: [p.pos[0], p.pos[1], p.pos[2], p.radius],
                        });
                        let place = local::moved(local::origin(Vec3::from_array(p.pos)));
                        tlas[inst.len() + di] = Some(wgpu::TlasInstance::new(&sk.blas[p.slot as usize], place, encode_dyn_custom_data(di as u32), crate::ray_guards::solid(crate::reflected_city::detailed(0xff))));
                    }
                }
                if let Some(p) = &st.posed {
                    p.place(&mut tlas, inst.len(), &mut gpu_insts);
                }
                self.queue.write_buffer(&self.dyn_buf, 0, bytemuck::cast_slice(&gpu_insts));
            }
            groves.place(&mut tlas, grove_first);
            if let Some(leaf) = &st.leaf {
                for (ti, &(id, source, _)) in twins.iter().enumerate() {
                    let custom = RT_DYN_BIT | RT_LEAF_BIT | leaf.models[&id].geo_base;
                    let (blas, transform) = if let Some(i) = wind_plan.slot_of(ti) {
                        (&*wind.unwrap().blas[i], local::moved(wind_plan.picks[i].origin))
                    } else {
                        let p = &st.props[source];
                        (leaf_blas_of(id), p.transform())
                    };
                    tlas[inst.len() + placed.len() + skin_n + fig.groups + grove_n + ti] = Some(wgpu::TlasInstance::new(blas, transform, custom, RT_MASK_LEAF_CARDS as u8));
                }
            }
            local.upload(&self.queue);
            for i in total_inst..old_total.max(total_inst) {
                tlas[i] = None;
            }
            if total_inst > 0 {
                self.tlas_refit.next(&mut tlas, total_inst, !static_changed && !remask);
                enc.build_acceleration_structures(entries.iter(), std::iter::once(&*tlas));
                st.stats.tlas_builds += 1;
            } else if n_builds > 0 {
                enc.build_acceleration_structures(entries.iter(), std::iter::empty());
            }
            drop(tlas);
            if wind::witness_requested() {
                wind::publish_witness(
                    self, &mut st.wind_witness, st.leaf.as_ref(), &st.props,
                    st.frame_seq, st.stats.tlas_builds, enc, &twins, &wind_plan, wind,
                    inst.len() + placed.len() + skin_n + fig.groups + grove_n, eye, force_dyn,
                );
            }
        } else if n_builds > 0 {
            local.upload(&self.queue);
            enc.build_acceleration_structures(entries.iter(), std::iter::empty());
        }
        drop(entries);
        // the built BLASes join their entries.
        for ((k, blas, _), t) in new_blas.into_iter().zip(tables) {
            if let Some((at, n)) = t {
                if let Some(e) = st.entries.get_mut(&k) {
                    st.stats.blas_builds += 1;
                    st.stats.built_triangles += e.triangles;
                    if st.tlas_live && let Some(changes) = &mut st.static_changes {
                        changes.record(&inst, k, e.min, e.max);
                    }
                    let origin = local::static_origin(e.center());
                    e.built = Some(Built {
                        blas, build_serial: st.stats.blas_builds, geometry_updates: 0,
                        moved: false, table_at: at, table_len: n, origin, updatable: false,
                    });
                    st.moves.built(k);
                    st.built_set.insert(k);
                }
            }
        }
        for (mk, blas, _) in new_dyn_blas {
            if let Some(m) = st.dyn_models.get_mut(&mk) {
                st.stats.blas_builds += 1;
                st.stats.built_triangles += m.triangles;
                m.blas = Some(blas);
            }
        }
        if let Some(leaf) = st.leaf.as_mut() {
            for (id, blas, _) in new_leaf_blas {
                if let Some(m) = leaf.models.get_mut(&id) {
                    st.stats.blas_builds += 1;
                    st.stats.built_triangles += m.triangles;
                    m.blas = Some(blas);
                }
            }
        }
        st.stats.most_triangles_a_frame = st.stats.most_triangles_a_frame.max(built_now);
        if publish {
            if let Some(mut fixed) = st.fixed_reference.take().filter(|f| f.active()) {
                // Only a scheduled skin build may explain a new scene ID.
                // This runs after admission and before clearing the dirty bits.
                let eligible = skin_n > 0 && skin_n == st.skin_active.len()
                    && !force_dyn && !cache_reentered && !remask && !crate::lab::enabled()
                    && grove_n == 0 && !grove_changed && grove_build == 0
                    && fig.groups == 0 && !fig.changed && fig.builds == 0
                    && st.player_extra == 0 && st.stats.wind.placed == 0;
                let unchanged = st.tlas_live && n_builds == skin_n
                    && inst == st.instances && far_inst == st.far_city.shown
                    && !st.skin_changed && !st.dyn_dirty && !leaf_changed;
                fixed.publish(st, &placed, &twins, eligible, unchanged);
                st.fixed_reference = Some(fixed);
            }
            st.tlas_live = total_inst > 0;
            st.skin_changed = false;
            st.dyn_dirty = false;
            st.last_tlas_frame = st.frame_seq;
            if let Some(offer) = player_offer {
                st.player_record = Some(std::sync::Arc::new(crate::rt_match::player::admission::Published {
                    frame: st.last_tlas_frame, offer, picks: st.skin_active[..skin_n].to_vec(),
                    static_count: inst.len(), placed_count: placed.len(),
                    limit: frame_limit, built: built_now, extra: st.player_extra,
                }));
            }
            let dyn_tris: u64 = placed.iter().map(|p| st.dyn_models[&p.model_key].triangles).sum();
            let leaf_tris: u64 = st.leaf.as_ref().map_or(0, |l| twins.iter().map(|t| l.models[&t.0].triangles).sum());
            if let Some(leaf) = st.leaf.as_mut() {
                leaf.placed = twins.len();
                if leaf.wind_owner.is_some() {
                    wind::record_twins(leaf, &twins);
                }
                st.stats.leaf_models = leaf.models.len();
                st.stats.leaf_verts_used = leaf.vert_next;
                st.stats.leaf_indices_used = leaf.idx_next;
                st.stats.leaf_mask_words = leaf.mask_next;
                st.stats.leaf_instances = twins.len();
            }
            let skin_tris: u64 = if skin_n > 0 { st.skin_active.iter().map(|p| p.key.index_count as u64 / 3).sum() } else { 0 };
            st.stats.instances = total_inst;
            st.stats.instance_triangles = inst.iter().map(|k| st.entries[k].triangles).sum::<u64>() + dyn_tris + leaf_tris + skin_tris + fig.triangles + groves.triangles();
            st.stats.street_instances = inst.iter().filter(|k| matches!(k, RtKey::Street(_))).count();
            st.stats.street_triangles = inst.iter().filter(|k| matches!(k, RtKey::Street(_))).map(|k| st.entries[k].triangles).sum();
            st.stats.street_far_instances = inst.iter().filter(|k| matches!(k, RtKey::StreetFar(_))).count();
            st.stats.skin_people = skin_n;
            st.stats.skin_triangles = skin_tris;
            if let Some(cache) = &self.surface_cache {
                use crate::rt_gi::lumen::scene::{Instance, Owner};
                let static_meshes = inst.iter().enumerate().filter_map(|(slot, key)| {
                    let e = &st.entries[key];
                    let built = e.built.as_ref()?;
                    // Refitting keeps a table slot and instance transform.
                    // Confirm the vertex-range index covers this registration
                    // and all its edits are represented in the submitted BLAS.
                    let bounds = if on {
                        st.moves.card_bounds(*key, e.min, e.max)
                    } else {
                        Ok((e.min, e.max))
                    };
                    let veto = if built.moved || built.origin != local::static_origin(e.center()) {
                        Some("static transform or structure changed")
                    } else {
                        bounds.err()
                    };
                    let (min, max) = bounds.unwrap_or((e.min, e.max));
                    Some((Instance {
                        slot: slot as u32, custom: built.table_at, min, max, owner: Owner::Static(*key),
                    }, veto))
                });
                // Snapshot the identity with the exact submitted transform. A throttled
                // publication retains both, even if the next agent upload reuses a slot.
                let rigid = placed.iter().enumerate().map(|(i, p)| {
                    let half = Vec3::splat(p.scale_max * st.dyn_models[&p.model_key].radius);
                    let center = Vec3::from_array(p.pos);
                    Instance {
                        slot: (inst.len() + i) as u32, custom: encode_dyn_custom_data(i as u32),
                        min: center - half, max: center + half,
                        owner: Owner::Rigid {
                            kind: p.model_key.0, model: p.model_key.1,
                            card_actor: p.card_actor, rigid_transform: p.card_transform(),
                        },
                    }
                });
                // Live skin is published after the rigid prefix on every pose
                // build. The ray root is at the feet. Cover the body radius
                // around the root and the upright body above it. Outlying
                // limbs always retain the ordinary hit-lighting fallback.
                let skinned = st.skin_active[..skin_n].iter().enumerate().map(|(i,p)| {
                    let di = placed.len() + i;
                    let half = Vec3::splat(p.radius);
                    let root = Vec3::from_array(p.pos);
                    Instance {
                        slot: (inst.len() + di) as u32, custom: encode_dyn_custom_data(di as u32),
                        min: root - half, max: root + half + Vec3::Y * p.radius,
                        owner: Owner::Skinned { model: p.model, actor: p.agent, card_actor: p.card_actor },
                    }
                });
                // Only the sorted static prefix may own persistent intersections.
                // Rigid, skinned, posed and grove instances all carry RT_DYN_BIT.
                // Leaf twins and far boxes are outside the capture's scene mask.
                let moving = placed.len() + skin_n + fig.groups + grove_n;
                let blades = groves.card_instances(grove_first, &st.entries);
                cache.sync(&self.queue, eye, total_inst, skin_n + fig.groups + grove_n, twins.len(),
                    inst.len(), moving, static_meshes, rigid.chain(skinned).chain(blades));
            }
            st.far_city.shown = far_inst;
            st.instances = inst;
            st.dyn_count = placed.len() + skin_n + fig.groups + grove_n;
            st.stats.dyn_instances_asked = st.props.len() + st.agents.len() + st.people.len() + skin_n + fig.groups + grove_n;
            groves.publish(true);
            st.grove_owners = groves.owners;
        } else {
            groves.publish(false);
            if let Some(cache) = &self.surface_cache {
                cache.update_camera(&self.queue, eye);
            }
        }
        // still to build: wanted static (not suppressed) + any unbuilt dynamic model BLASes.
        let unbuilt_static = want
            .iter()
            .filter(|(_, k)| st.entries.get(k).is_some_and(|e| !e.ready()))
            .filter(|(_, k)| match *k {
                RtKey::Kit(_, r) if r == crate::kit::RUNG_NEAR => cfg.kit_near,
                RtKey::Kit(t, r) if r == crate::kit::RUNG_MID => !(cfg.kit_near && st.entries.get(&RtKey::Kit(t, crate::kit::RUNG_NEAR)).is_some_and(|n| n.built.is_some())),
                RtKey::FarBox(tx, tz) => !kit_covered.contains(&(tx, tz)),
                RtKey::FarAuthored(_) => !models.covers(*k),
                RtKey::StructureFar(g) => !st.entries.get(&RtKey::StructureNear(g)).is_some_and(|n| n.built.is_some()),
                _ => true,
            })
            .count();
        let unbuilt_dyn = st.dyn_models.values().filter(|m| m.blas.is_none()).count();
        let unbuilt_leaf = st.leaf.as_ref().map_or(0, |l| l.models.values().filter(|m| m.blas.is_none()).count());
        let unbuilt_far = far_want.iter().filter(|(_, k)| !st.entries[k].ready()).count();
        st.stats.far_tiles.requested = far_want.len();
        st.stats.far_tiles.pending = unbuilt_far;
        unbuilt_static + unbuilt_far + unbuilt_dyn + unbuilt_leaf + st.posed.as_ref().map_or(0, posed::State::pending)
    }
}

#[cfg(test)]
thread_local! { static TEST_RAY_QUERY: Cell<bool> = const { Cell::new(false) }; }

/// Request hardware ray queries on this test thread only. Other GPU tests
/// can create devices concurrently without racing a process-wide switch.
#[cfg(test)]
pub(crate) fn with_test_ray_queries<R>(draw: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_RAY_QUERY.set(self.0);
        }
    }
    let _reset = Restore(TEST_RAY_QUERY.replace(true));
    draw()
}

#[cfg(test)]
pub(crate) fn test_context() -> Option<crate::GpuContext> {
    let ctx = with_test_ray_queries(|| {
        crate::GpuContext::new(wgpu::Instance::default(), None, crate::GpuOptions::default())
    });
    let ctx = match ctx {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().starts_with("no GPU adapter:") => {
            eprintln!("SKIP: {e}");
            return None;
        }
        Err(e) => panic!("ray-query device: {e:#}"),
    };
    if !ctx.ray_query {
        eprintln!("SKIP: adapter {} does not expose ray queries", ctx.info.name);
        return None;
    }
    Some(ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::ObjectKind;

    /// Exercise both production light iterators and the actual dynamic merge. Compute harness
    /// only: the inline fragment helper is remapped to group 0, retaining group 1 sky lights.
    #[cfg(target_os = "macos")]
    #[test]
    fn car_fragment_lights_follow_sky_while_probes_follow_dynamic_bins() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::rt_dynamic_lights::RtDynamicLight;
        use wgpu::BufferUsages as U;

        let Some(ctx) = test_context() else { return };
        with_shader_features(ShaderFeatures { car_rt: true, ..ShaderFeatures::NONE }, || {
            let (d, q) = (&ctx.device, &ctx.queue);
            let upload = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None, contents, usage,
            });
            let buf = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
                label: None, size, usage, mapped_at_creation: false,
            });
            let vertices = [[-1., 0., -1.], [1., 0., -1.], [0., 0., 1.]]
                .map(|pos| Vertex { pos, normal: 0x7f00, color: 0xffffff });
            let vb = upload(bytemuck::cast_slice(&vertices), U::STORAGE | U::BLAS_INPUT);
            let ib = upload(bytemuck::cast_slice(&[0u32, 1, 2]), U::STORAGE | U::BLAS_INPUT);
            let mat = buf(256, U::STORAGE);
            let look = buf(crate::look::LOOK_UNIFORM_BYTES as u64, U::UNIFORM);
            let mut scene = RtScene::new(d, q, RtSceneInit {
                vertex_buf: &vb, index_buf: &ib, material_buf: &mat, look_buf: &look,
                kit_albedo_view: None, kit_orm_view: None, kit_normal_view: None, kit_layers: 1,
            });
            scene.add(RtKey::Cell(0, 0), vec![RtGeom {
                base_vertex: 0, first_index: 0, vertex_count: 3, index_count: 3,
                material: 0, kind: ObjectKind::Terrain as u32,
            }], Vec3::splat(-1.), Vec3::ONE);
            let mut enc = d.create_command_encoder(&Default::default());
            scene.update(&mut enc, Vec3::Y);
            q.submit([enc.finish()]);
            assert!(scene.live());

            let entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
                binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false, min_binding_size: None,
                },
            };
            let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None, entries: &[entry(0, false), entry(8, true)],
            });
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None, bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl)], immediate_size: 0,
            });
            let probe = r#"
@group(1) @binding(0) var<storage, read_write> answer: vec4u;
@compute @workgroup_size(1)
fn probe() {
    let count = min(rt_local_count[0], 1024u);
    var cursor = rt_candidates(vec3f(0.), count);
    var nearby = 0u;
    var energy = 0u;
    for (var i = rt_next_light(&cursor, 0u); i < count; i = rt_next_light(&cursor, i + 1u)) {
        let li = rt_fetch_local_light(i);
        if (length(li.pos) < li.range) {
            nearby += 1u;
            energy += u32(li.intensity);
        }
    }
    answer = vec4u(count, nearby, energy, arrayLength(&rt_local_count));
}
"#;
            let pipeline = |src: String| {
                let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None, source: wgpu::ShaderSource::Wgsl(src.into()),
                });
                d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None, layout: Some(&layout), module: &module, entry_point: Some("probe"),
                    compilation_options: Default::default(), cache: None,
                })
            };
            let direct = pipeline(format!(r#"enable wgpu_ray_query;
{}
{}
const RT_PASS_GI: bool = false;
@group(0) @binding(0) var<uniform> look: Look;
@group(1) @binding(8) var<storage, read> sky_lights: array<RtLocalLight>;
{}
{probe}"#, crate::look::look_common_source(), crate::look::street_constants_wgsl(), blend_trace_wgsl(0)));
            let mapped = pipeline(module_source(probe));
            let output = buf(16, U::STORAGE | U::COPY_SRC);
            let read = buf(16, U::COPY_DST | U::MAP_READ);
            let moving = RtDynamicLight {
                pos: [0., 2., 0.], range: 12., kind: 1, intensity: 911., ..Default::default()
            };
            // A near light is last in the sky array. Its moving replacement leads the merged
            // list. Then keep both, and finally rebind a short list with merging disabled.
            for (count, kind, energy, merge) in [(16u32, 1, 7u32, true), (17, 0, 13, true), (18, 1, 23, true), (2, 1, 19, false)] {
                let mut sky = [RtDynamicLight { pos: [512., 2., 512.], ..moving }; 18];
                sky[count as usize - 1] = RtDynamicLight { intensity: energy as f32, kind, ..moving };
                if count == 18 {
                    // Both lenses fall inside the same dynamic pair's replacement radius.
                    sky[16] = RtDynamicLight { intensity: 29., pos: [0.62, 2., 0.], ..moving };
                    sky[17].pos[0] = -0.62;
                }
                let lights = upload(bytemuck::cast_slice(&sky), U::STORAGE);
                // Exercise both sky counter sizes (the longer one carries lamp ownership).
                let words = (crate::sky::light_counter_bytes(count == 17) / 4) as u32;
                let mut counters = vec![0u32; words as usize];
                counters[0] = count;
                let n = upload(bytemuck::cast_slice(&counters), U::STORAGE);
                scene.bind_local_lights_with_dynamic(&lights, &n, true, merge);
                if let Some(gpu) = &scene.dyn_lights_gpu {
                    let mut enc = d.create_command_encoder(&Default::default());
                    gpu.encode(q, &mut enc, &[moving], None);
                    q.submit([enc.finish()]);
                }
                let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None, layout: &bgl, entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: output.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 8, resource: lights.as_entire_binding() },
                    ],
                });
                let sample = |pipe: &wgpu::ComputePipeline, bg: &wgpu::BindGroup| -> [u32; 4] {
                    let mut enc = d.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, bg, &[]);
                        pass.set_bind_group(1, &group, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    enc.copy_buffer_to_buffer(&output, 0, &read, 0, 16);
                    q.submit([enc.finish()]);
                    bytemuck::pod_read_unaligned(&crate::read_mapped(&ctx, &read).unwrap())
                };
                let raw = if count == 18 { [18, 2, energy + 29, words] } else { [count, 1, energy, words] };
                assert_eq!(sample(&mapped, scene.di_bind_group()), raw);
                let (_, selected, counter, merged) = scene.di_inputs();
                assert!(selected == &lights && counter == &n && !merged);
                assert_eq!(sample(&direct, scene.car_fragment_bind_group()), raw);
                assert_eq!(sample(&mapped, scene.car_fragment_bind_group()), raw);
                let expected = match (merge, kind) {
                    (true, 1) if count == 18 => [17, 1, 911, 8452],
                    (true, 1) => [count, 1, 911, 8452],
                    (true, _) => [count + 1, 2, 911 + energy, 8452],
                    _ => raw,
                };
                assert_eq!(sample(&mapped, scene.bind_group()), expected);
                scene.di_dynamic_only.store(true, Ordering::Relaxed);
                assert_eq!(sample(&mapped, scene.di_bind_group()), expected);
                assert_eq!(scene.di_inputs().3, merge);
                if merge && kind == 1 {
                    // Replay the former mismatch. The only near bin refers to sky slot 0,
                    // which is far, even though the two counts agree.
                    assert_eq!(sample(&direct, scene.bind_group()), [expected[0], 0, 0, 8452]);
                }
            }
        });
    }

    #[test]
    fn analytic_water_follows_live_tide_and_only_cuts_on_large_wet_steps() {
        let mut params = RtWaterParams {
            field: [12.0, 20.0, 100.0, 200.0],
            sea: [0.0, 1.0, 10.0, 0.16],
            lights: [1.0, 1.0, 1024.0, 1.0],
            changes: [[[8.0, 9.0, 10.0, 0.0], [11.0, 12.0, 13.0, 0.0]]; 4],
            lamps: [1.0, 0.0, 0.0, 0.0],
            openings_n: [0.0; 4],
            openings: Default::default(),
        };
        let original = params;
        let clearance = 0.05 * crate::radiance_cache::CASCADE_SPACING[0];

        assert!(!params.update_sea(true, true, clearance, 11.0, 0.2));
        assert_eq!(params.sea, [clearance, 1.0, 11.0, 0.2]);
        let small_step = clearance * 1.25;
        assert!(!params.update_sea(true, true, small_step, 12.0, 0.01));
        assert_eq!(params.sea, [small_step, 1.0, 12.0, 0.04]);

        let high_tide = clearance * 4.0;
        assert!(params.update_sea(true, true, high_tide, 13.0, 1.0));
        assert_eq!(params.sea, [high_tide, 1.0, 13.0, 0.55]);
        assert!(params.update_sea(true, true, 0.0, 14.0, 0.3));
        assert!(!params.update_sea(true, true, 0.0, 15.0, 0.3));
        assert_eq!(params.sea, [0.0, 1.0, 15.0, 0.3]);

        assert_eq!(params.field, original.field);
        assert_eq!(params.lights, original.lights);
        assert_eq!(params.changes, original.changes);
    }

    #[test]
    fn analytic_water_requires_valid_tide_and_shore_and_cuts_when_toggled() {
        let mut params = RtWaterParams::default();
        assert!(!params.update_sea(true, true, f32::NAN, 1.0, 0.2));
        assert_eq!(params.sea, [0.0, 0.0, 1.0, 0.2]);
        assert!(!params.update_sea(true, false, 0.4, 2.0, 0.2));
        assert_eq!(params.sea, [0.4, 0.0, 2.0, 0.2]);

        assert!(params.update_sea(true, true, 0.4, 3.0, 0.2));
        assert!(params.update_sea(false, true, 0.4, 4.0, 0.2));
        assert!(!params.update_sea(false, true, 2.0, 5.0, 0.2));
        assert_eq!(params.sea, [2.0, 0.0, 5.0, 0.2]);
        assert!(params.update_sea(true, true, 2.0, 6.0, 0.2));
        assert!(params.update_sea(true, false, 2.0, 7.0, 0.2));
        assert!(params.update_sea(true, true, 2.0, 8.0, 0.2));

        assert!(params.update_sea(true, true, f32::INFINITY, 9.0, 0.2));
        assert_eq!(params.sea, [2.0, 0.0, 9.0, 0.2]);
        assert!(!params.update_sea(true, true, f32::NEG_INFINITY, 10.0, 0.2));
        assert_eq!(params.sea, [2.0, 0.0, 10.0, 0.2]);
        assert!(params.update_sea(true, true, 1.0, 11.0, 0.2));
        assert_eq!(params.sea, [1.0, 1.0, 11.0, 0.2]);
    }

    #[test]
    fn lumen_far_field_new_or_replaced_tiles_invalidate_lighting_but_sort_order_does_not() {
        let a = RtKey::FarBox(1, 2);
        let b = RtKey::FarAuthored(33);
        let c = RtKey::FarBox(-1, 5);
        let none = HashSet::new();
        assert!(!far_probe_changed(&[a, b], &[a, b], &none));
        assert!(!far_probe_changed(&[a, b], &[b, a], &HashSet::from([c])));
        assert!(far_probe_changed(&[a, b], &[b, a], &HashSet::from([a])));
        assert!(far_probe_changed(&[a, b], &[a, b], &HashSet::from([b])));
        assert!(far_probe_changed(&[a, b], &[b, c], &none));
        assert!(far_probe_changed(&[a], &[], &none));
        assert!(far_probe_changed(&[], &[b], &none));
    }

    #[test]
    fn lumen_trace_set_retires_the_last_instance_only_on_rebuild() {
        // Off and untracked, never built, static-only, moving and re-entry.
        assert!(!publish_trace_set(true, 0, true, false));
        assert!(!publish_trace_set(true, 0, false, true));
        assert!(!publish_trace_set(false, 0, true, true));
        assert!(publish_trace_set(true, 0, true, true));
        assert!(publish_trace_set(true, 1, false, true));
        assert!(publish_trace_set(true, 1, true, false));
    }

    #[test]
    fn lumen_interior_rays_follow_live_power_and_keep_the_registration() {
        let frame = crate::sky::SourceTransport { indoor_units_per_cd: 0.023, sun_transmission: 0.6 };
        let scaled = [0.023, 1., 0.6, 17.];
        let legacy = [0.0014, 0., 1., 17.];
        let off = [0., 1., 1., 0.];
        for launch in [true, false] {
            for source in [true, false] {
                let active = if source { scaled } else { legacy };
                for power in [false, true, false, false, true] {
                    assert_eq!(interior_scale(Some(power), launch, source, Some(frame), 17),
                               if power { active } else { off });
                }
                let replay = if !source || launch { active } else { [0.; 4] };
                assert_eq!(interior_scale(None, launch, source, Some(frame), 17), replay);
            }
        }
        assert_eq!(interior_scale(Some(false), true, true, None, 17), off);
        assert_eq!(interior_scale(None, true, true, None, 17), [0.; 4]);
    }

    #[test]
    fn active_static_changes_publish_once() {
        let panel = RtKey::Model(20);
        let shutter = RtKey::Model(21);
        let mut params = RtWaterParams { lights: [1.0, 1.0, 1024.0, 0.0], ..Default::default() };
        let mut edits = StaticChanges::default();
        let eye = Vec3::ZERO;
        // A built but suppressed source is absent from the active TLAS.
        edits.record(&[panel], shutter, Vec3::ZERO, Vec3::ONE);
        assert!(!edits.publish(eye, &mut params));

        // A same-bounds material replacement retires and installs one box.
        let lo = Vec3::new(2.35, -3.0, 3.0);
        let hi = Vec3::new(3.65, 23.0, 3.0);
        edits.record(&[panel], panel, lo, hi);
        edits.record(&[panel], panel, lo, hi);
        assert!(edits.publish(eye, &mut params));
        assert_eq!(params.lights, [1.0, 1.0, 1024.0, 1.0]);
        assert_eq!(params.changes[0], [lo.extend(0.0).to_array(), hi.extend(0.0).to_array()]);

        // Removing the old shutter alone, without a replacement, is a change.
        edits.record(&[panel, shutter], shutter, -Vec3::ONE, Vec3::ONE);
        assert!(edits.publish(eye, &mut params));
        assert_eq!(params.changes[0][0][0], -1.0);
        assert!(edits.publish(eye, &mut params));
        assert_eq!(params.lights, [1.0, 1.0, 1024.0, 0.0]);
        assert!(!edits.publish(eye, &mut params));

        // A streaming burst stays local, never one city-wide bounding box.
        for x in (1..=8).rev() {
            let min = Vec3::X * x as f32;
            edits.record(&[panel], panel, min, min + Vec3::ONE);
        }
        assert!(edits.publish(eye, &mut params));
        assert_eq!(params.lights[3], 4.0);
        assert_eq!(params.changes.map(|pair| pair[0][0]), [1.0, 2.0, 3.0, 4.0]);
        assert!(edits.publish(eye, &mut params));
        assert_eq!(params.lights[3], 0.0);
    }

    #[test]
    fn static_cells_take_the_traced_kinds_with_their_vertex_counts() {
        let mut objs = vec![];
        let mut t = GpuObject::new(ObjectKind::Terrain, [0.0; 3], [10.0, 1.0, 10.0], 0, 6, 0);
        t.lod_role = crate::scene::LOD_TERRAIN;
        objs.push(t);
        let mut s = GpuObject::new(ObjectKind::Street, [300.0, 0.0, 0.0], [310.0, 1.0, 10.0], 6, 3, 4);
        s.lod_role = crate::scene::LOD_STREET_NEAR; // streamed: not static
        objs.push(s);
        let mut f = GpuObject::new(ObjectKind::Street, [300.0, 0.0, 0.0], [310.0, 1.0, 10.0], 6, 3, 4);
        f.lod_role = LOD_STREET_FAR;
        objs.push(f);
        let k = GpuObject::new(ObjectKind::Kit, [0.0; 3], [1.0; 3], 0, 3, 0);
        objs.push(k);
        let late = GpuObject::new(ObjectKind::Terrain, [0.0; 3], [1.0; 3], 100, 3, 50); // indices not in the table yet
        objs.push(late);
        let indices = [0, 1, 2, 2, 3, 0, 0, 1, 2];
        let cells = static_cells(&objs, &indices, 64, 0..0);
        assert_eq!(cells.len(), 2, "{cells:?}");
        let a = cells.iter().find(|c| c.0 == RtKey::Cell(0, 0)).unwrap();
        assert_eq!(a.1.len(), 2, "the terrain and the late terrain");
        assert_eq!(a.1[0].vertex_count, 4);
        assert_eq!(a.1[1].vertex_count, 64 - 50, "a range not yet written: the rest of the arena");
        let b = cells.iter().find(|c| c.0 == RtKey::Cell(1, 0)).unwrap();
        assert_eq!(b.1.len(), 1, "the far strip only");
        assert_eq!((b.1[0].base_vertex, b.1[0].vertex_count, b.1[0].kind), (4, 3, ObjectKind::Street as u32));
    }

    /// (`--rt-near-streets`) A street tile's far strips (surface and paint) become their own
    /// source by LOD group, so its near pack can stand in for them; the near level and other
    /// kinds stay where they were, and without the split the cells are exactly as before.
    #[test]
    fn street_far_strips_split_by_their_lod_group() {
        let mut objs = vec![];
        let mut t = GpuObject::new(ObjectKind::Terrain, [300.0, 0.0, 0.0], [310.0, 1.0, 10.0], 0, 6, 0);
        t.lod_role = crate::scene::LOD_TERRAIN;
        objs.push(t);
        for (kind, group) in [(ObjectKind::Street, 7u32), (ObjectKind::StreetPaint, 7), (ObjectKind::Street, 8)] {
            let mut f = GpuObject::new(kind, [300.0, 0.0, 0.0], [310.0, 1.0, 10.0], 6, 3, 4);
            f.lod_role = LOD_STREET_FAR;
            f.lod_group = group;
            objs.push(f);
        }
        let indices = [0, 1, 2, 2, 3, 0, 0, 1, 2];
        let before = static_cells(&objs, &indices, 64, 0..0);
        assert_eq!(before.len(), 1, "{before:?}");
        assert_eq!(before[0].1.len(), 4, "the terrain and three strips in one cell");
        let split = static_cells_split(&objs, &indices, 64, 0..0, true);
        assert_eq!(split.len(), 3, "{split:?}");
        let cell = split.iter().find(|c| c.0 == RtKey::Cell(1, 0)).unwrap();
        assert_eq!(cell.1.len(), 1, "the terrain stays in its cell");
        let g7 = split.iter().find(|c| c.0 == RtKey::StreetFar(7)).unwrap();
        assert_eq!(g7.1.len(), 2, "the tile's surface and paint");
        assert!(split.iter().any(|c| c.0 == RtKey::StreetFar(8) && c.1.len() == 1));
    }

    /// (`--rt-scene-match`) The grade-separated roads' far level leaves the cells for an entry per
    /// LOD group only when asked; without, the cells are as before.
    #[test]
    fn static_cells_set_the_structures_far_level_apart_only_when_asked() {
        let mut objs = vec![];
        let mut t = GpuObject::new(ObjectKind::Terrain, [0.0; 3], [10.0, 1.0, 10.0], 0, 6, 0);
        t.lod_role = crate::scene::LOD_TERRAIN;
        objs.push(t);
        for (kind, group) in [(ObjectKind::Structure, 7u32), (ObjectKind::StructureDeck, 7), (ObjectKind::Structure, 9)] {
            let mut s = GpuObject::new(kind, [2.0, 0.0, 2.0], [6.0, 8.0, 6.0], 0, 3, 0);
            s.lod_role = LOD_STREET_FAR;
            s.lod_group = group;
            objs.push(s);
        }
        let mut near = GpuObject::new(ObjectKind::Structure, [2.0, 0.0, 2.0], [6.0, 8.0, 6.0], 0, 3, 0);
        near.lod_role = crate::scene::LOD_STREET_NEAR; // streamed: never static
        near.lod_group = 7;
        objs.push(near);
        let indices = [0, 1, 2, 2, 3, 0];
        let before = static_cells_with(&objs, &indices, 64, 0..0, false);
        assert_eq!(before.len(), 1, "{before:?}");
        assert_eq!((before[0].0, before[0].1.len()), (RtKey::Cell(0, 0), 4), "the terrain and the three far parts");
        let apart = static_cells_with(&objs, &indices, 64, 0..0, true);
        let keys: Vec<(RtKey, usize)> = apart.iter().map(|e| (e.0, e.1.len())).collect();
        assert_eq!(keys, vec![(RtKey::Cell(0, 0), 1), (RtKey::StructureFar(7), 2), (RtKey::StructureFar(9), 1)]);
        assert!(apart[1].1.iter().all(|g| g.kind == ObjectKind::Structure as u32 || g.kind == ObjectKind::StructureDeck as u32));
        let off = crate::rt_match::with_enabled(false, || static_cells(&objs, &indices, 64, 0..0));
        assert_eq!(rt_static_keys(&off), rt_static_keys(&before), "off: the cells as before");
    }

    fn rt_static_keys(cells: &[(RtKey, Vec<RtGeom>, Vec3, Vec3)]) -> Vec<RtKey> {
        cells.iter().map(|e| e.0).collect()
    }

    #[test]
    fn the_config_reads_its_defaults() {
        let c = RtSceneConfig::default();
        assert!(c.drop_radius_m >= c.scene_radius_m);
    }

    /// (`--supermarket`) Only the market's opaque models join, in chunks; blended glass, streamed
    /// models and every model outside its range stay out, so without it the cells are as before.
    #[test]
    fn static_cells_take_the_markets_opaque_models_only() {
        let indices = [0u32, 1, 2, 2, 3, 0];
        let shell = GpuObject::new(ObjectKind::Model, [0.0, 0.0, 0.0], [24.0, 4.5, 24.0], 0, 6, 0);
        let shelf = GpuObject::new(ObjectKind::Model, [2.0, 0.0, 2.0], [3.0, 2.0, 3.0], 0, 6, 4);
        let mut glass = GpuObject::new(ObjectKind::Model, [0.0, 0.0, 0.0], [24.0, 4.0, 0.2], 0, 6, 8);
        glass.kind |= BLEND_BIT;
        let mut streamed = GpuObject::new(ObjectKind::Model, [50.0, 0.0, 50.0], [70.0, 12.0, 70.0], 0, 6, 12);
        streamed.lod_role = crate::scene::LOD_NEAR;
        let other = GpuObject::new(ObjectKind::Model, [90.0, 0.0, 90.0], [91.0, 1.0, 91.0], 0, 6, 16);
        let objs = vec![shell, shelf, glass, streamed, other];
        assert!(static_cells(&objs, &indices, 64, 0..0).is_empty(), "no traced models: as before");
        let cells = static_cells(&objs, &indices, 64, 0..4);
        assert_eq!(cells.len(), 2, "the shell's chunk and the fixture's: {cells:?}");
        assert!(matches!(cells[0].0, RtKey::StaticModel(0)) && matches!(cells[1].0, RtKey::StaticModel(1)));
        assert_eq!((cells[0].1.len(), cells[1].1.len()), (1, 1));
        assert_eq!(cells[1].1[0].base_vertex, 4);
    }

    #[test]
    fn trace_authored_distinguishes_uv0_masks_from_blended_panes_and_glass_transmittance() {
        use crate::authored::{GpuMaterial, F_ALPHA_MASK, F_BLEND, F_GLASS, F_TEXTURED, F_UV0_MAPS};
        use crate::look::{ShaderFeatures, with_shader_features};
        let mats = [
            F_ALPHA_MASK | F_UV0_MAPS,
            F_TEXTURED | F_GLASS | (1 << crate::rooms::PANE_TV_SHIFT),
            F_BLEND | F_GLASS | F_UV0_MAPS,
            F_UV0_MAPS,
        ].map(|flags| GpuMaterial { flags, ..GpuMaterial::vertex_colour() });
        let objs = [0, 1, 2, 3].map(|material| GpuObject {
            material, ..GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], 0, 3, 0)
        });
        let admitted = |trace_authored, park_aaa| {
            with_shader_features(ShaderFeatures { trace_authored, park_aaa, ..ShaderFeatures::NONE }, || {
                let filtered = crate::rt_static_objects(&objs, &mats);
                filtered.iter().filter(|o| o.copy == 0).map(|o| o.material).collect::<Vec<_>>()
            })
        };
        assert_eq!(admitted(false, true), [2, 3]);
        assert_eq!(admitted(true, true), [0, 1, 3]);
        assert_eq!(admitted(true, false), [1, 3]);
    }

    #[test]
    fn regional_trace_finish_shader_variants() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let probe = r#"
@group(1) @binding(0) var<storage, read_write> result: vec4f;
@compute @workgroup_size(1) fn probe() {
    let h = rt_hit_ex(vec3f(0., 2., 0.), vec3f(0., -1., 0.), 0.001, 20., false, 0.);
    result = vec4f(h.albedo, h.t);
}
"#;
        for surface_lighting in [false, true] {
            let features = ShaderFeatures {
                rt_reflect: true, surface_lighting, planet_trace_finishes: true,
                ..ShaderFeatures::NONE
            };
            with_shader_features(features, || {
                let src = module_source(probe);
                let module = wgpu::naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    wgpu::naga::valid::Capabilities::all(),
                ).validate(&module).unwrap();
            });
        }
        with_shader_features(ShaderFeatures::NONE, || {
            let off = module_source(probe);
            assert!(!off.contains("fn rt_terrain_finish("));
            assert!(!off.contains("REGION_TRACE_FINISH"));
        });
    }

    #[test]
    fn trace_authored_cutouts_validate_across_lighting_paths() {
        use crate::look::{ShaderFeatures, with_shader_features};
        for (source_lighting, photoreal, rt_leaf_shadows) in [(false, false, false), (true, true, false), (true, false, true), (false, true, true)] {
            let f = ShaderFeatures {
                trace_authored: true, park_aaa: true, rt_shadows: true, source_lighting, photoreal, rt_leaf_shadows,
                ..ShaderFeatures::ALL
            };
            with_shader_features(f, || {
                for src in [
                    crate::rt_contact::shader_source(),
                    crate::restir_di::shader_source(),
                    crate::rt_gi::shader_source(),
                    crate::rt_reflect::shader_source(),
                    crate::rt_path_trace::shader_source(),
                ] {
                    let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                }
            });
        }
    }

    #[test]
    fn trace_authored_isolates_only_the_registered_lift_from_a_static_cell() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let lift = GpuObject::new(ObjectKind::Landmark, [0.; 3], [1.; 3], 0, 3, 0);
        let wall = GpuObject { base_vertex: 3, ..lift };
        let gather = |trace_authored| {
            with_shader_features(ShaderFeatures { trace_authored, ..ShaderFeatures::NONE }, || {
                static_cells(&[lift, wall], &[0, 1, 2], 6, 0..1)
            })
        };
        let off = gather(false);
        assert_eq!(off.len(), 1);
        assert_eq!(off[0].1.len(), 2);
        let on = gather(true);
        assert_eq!(on.len(), 2);
        assert_eq!(on[0].0, RtKey::Cell(0, 0));
        assert_eq!(on[0].1[0].base_vertex, 3);
        assert_eq!(on[1].0, RtKey::StaticModel(0));
        assert_eq!(on[1].1[0].base_vertex, 0);
        assert_eq!(on[1].1[0].kind, ObjectKind::Landmark as u32);
    }

    #[test]
    fn lumen_screen_probe_temporal_only_keeps_monitored_static_ranges() {
        let mut motion = AuthoredMotion::default();
        let a = RtKey::StaticModel(7);
        let b = RtKey::AuthoredDetail(9);
        let streamed = RtKey::Model(7);
        let outside = RtKey::StaticModel(8);
        let geom = RtGeom { base_vertex: 10, first_index: 0, index_count: 3, vertex_count: 3, material: 0, kind: ObjectKind::Model as u32 };
        let cell = |key, first_index| (key, vec![RtGeom {first_index, ..geom}], Vec3::ZERO, Vec3::ONE);
        let cells = [cell(a,0),cell(b,0),cell(streamed,0),cell(outside,3)];
        let object = GpuObject::new(ObjectKind::Model,[0.;3],[1.;3],0,3,10);
        assert!(motion.history_sources(&[object]).is_none());
        motion.register(&cells, &[0,1,2]);
        let owners = motion.history_sources(&[object]).unwrap();
        assert!(owners.for_key(a).is_some() && owners.for_key(b).is_some());
        assert!(owners.for_key(streamed).is_none() && owners.for_key(outside).is_none());
        let mut notified = HashSet::new();
        motion.edits(10, &[Vertex { pos: [1.; 3], normal: 0, color: 0 }], |k| { notified.insert(k); });
        assert_eq!(owners.monitored, notified);
    }

    #[test]
    fn trace_authored_vertex_edits_observe_shared_vertices_holes_and_repeated_poses() {
        let mut motion = AuthoredMotion::default();
        let (a, b) = (RtKey::StaticModel(0), RtKey::AuthoredDetail(1));
        let geom = RtGeom { base_vertex: 11, first_index: 0, index_count: 3, vertex_count: 5, material: 0, kind: ObjectKind::Model as u32 };
        let cells = [
            (a, vec![geom], Vec3::ZERO, Vec3::ONE),
            (b, vec![RtGeom { base_vertex: 13, first_index: 3, vertex_count: 3, ..geom }], Vec3::ZERO, Vec3::ONE),
        ];
        // a uses 11,13,15. b uses 13,14,15. 12 belongs to neither.
        motion.register(&cells, &[4, 0, 2, 1, 2, 0]);
        let v = Vertex { pos: [0.; 3], normal: 0, color: 0 };
        let mut changed = |first, uploads: &[Vertex]| {
            let mut keys = Vec::new();
            motion.edits(first, uploads, |k| keys.push(k));
            keys.sort();
            keys.dedup();
            keys
        };
        assert!(changed(12, &[v]).is_empty());
        assert_eq!(changed(11, &[v, v]), [a]);
        assert_eq!(changed(13, &[v, v]), [a, b]);
        assert!(changed(13, &[Vertex { color: 20, normal: 9, ..v }]).is_empty());
        assert_eq!(changed(14, &[Vertex { pos: [0., 0., 1.], ..v }]), [b]);
        assert_eq!(changed(15, &[v, v]), [a, b]);
        assert_eq!(changed(11, &[v; 5]), [b]);
        assert!(changed(11, &[v; 5]).is_empty());
    }

    #[test]
    fn trace_authored_includes_only_registered_opaque_near_ranges() {
        use crate::look::{ShaderFeatures, with_shader_features};

        let mut detail = GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], 0, 6, 0);
        detail.lod_role = LOD_AUTHORED_DETAIL;
        detail.far_first_index = 6;
        detail.far_index_count = 3;
        let objects = [
            GpuObject { lod_role: LOD_ALWAYS, base_vertex: 4, ..detail },
            detail,
            GpuObject { far_index_count: 0, base_vertex: 8, ..detail },
            GpuObject { kind: detail.kind | BLEND_BIT, ..detail },
            GpuObject { lod_role: crate::scene::LOD_NEAR, ..detail },
            GpuObject { copy: 1, ..detail },
            GpuObject { base_vertex: 12, ..detail }, // outside the registered range
        ];
        let gather = |trace_authored| {
            with_shader_features(ShaderFeatures { trace_authored, ..ShaderFeatures::NONE }, || {
                static_cells(&objects, &[0, 1, 2, 2, 3, 0, 1, 2, 3], 16, 0..6)
            })
        };
        let off = gather(false);
        assert_eq!(off.len(), 1);
        assert_eq!(off[0].1.len(), 1);
        assert_eq!(off[0].1[0].base_vertex, 4);
        let on = gather(true);
        assert_eq!(on.len(), 2);
        assert_eq!(on[0], off[0]);
        let ranges: Vec<_> = on[1].1.iter().map(|g| (g.base_vertex, g.first_index, g.index_count)).collect();
        assert_eq!(ranges, [(0, 0, 6), (8, 0, 6)]);

        // The nearby BLAS leaves the traced set even while resident. A
        // smaller configured radius still takes precedence.
        assert!(on[1].0.within_scene(120., 420.));
        assert!(!on[1].0.within_scene(120.01, 420.));
        assert!(!on[1].0.within_scene(80., 60.));
        assert!(on[0].0.within_scene(120.01, 420.));
    }

    #[test]
    fn static_model_chunks_keep_to_their_geometry_cap() {
        let indices = [0u32, 1, 2];
        let objs: Vec<GpuObject> = (0..(STATIC_MODEL_MAX_GEOMS + 10)).map(|i| GpuObject::new(ObjectKind::Model, [1.0, 0.0, 1.0], [2.0, 1.0, 2.0], 0, 3, (i as i32) * 3)).collect();
        let cells = static_cells(&objs, &indices, (objs.len() * 3 + 3) as u32, 0..objs.len());
        assert_eq!(cells.len(), 2, "the overflow is a second chunk");
        assert_eq!((cells[0].1.len(), cells[1].1.len()), (STATIC_MODEL_MAX_GEOMS, 10));
    }

    /// (`--interior-pbr`) The box's inverse basis maps a turned, scaled basis back to its local metres.
    #[test]
    fn the_interior_box_inverts_a_turned_basis() {
        let theta = 0.62f32;
        let across = [theta.cos() * 1.05, theta.sin() * 1.05];
        let back = [-theta.sin() * 0.98, theta.cos() * 0.98];
        let origin = [120.5, -45.25];
        let b = RtInteriorBox { origin_xz: origin, across_xz: across, back_xz: back, extent_xz: [24.0, 24.0], y_range: [3.2, 7.7] };
        let [oe, ib, ya] = pack_interior_box(b).expect("a valid basis");
        assert_eq!(ya, [3.2, 7.7, 1.0, 0.0]);
        let (tx, tz) = (13.4f32, 18.7f32);
        let dp = [origin[0] + across[0] * tx + back[0] * tz - oe[0], origin[1] + across[1] * tx + back[1] * tz - oe[1]];
        let (lx, lz) = (dp[0] * ib[0] + dp[1] * ib[1], dp[0] * ib[2] + dp[1] * ib[3]);
        assert!((lx - tx).abs() < 1e-4 && (lz - tz).abs() < 1e-4, "({lx}, {lz})");
        assert!(pack_interior_box(RtInteriorBox { back_xz: across, ..b }).is_none(), "degenerate");
    }

    /// (`--interior-pbr`) The structs the traced hit reads are the shader's.
    #[test]
    fn the_interior_structs_are_the_shaders() {
        let f = crate::look::ShaderFeatures { supermarket: true, interior_pbr: true, rt_gi: true, ..crate::look::ShaderFeatures::ALL };
        let src = crate::look::with_shader_features(f, crate::rt_gi::shader_source);
        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        for (name, size) in [
            ("RtInteriorParams", std::mem::size_of::<RtInteriorParams>()),
            ("RtInteriorLight", std::mem::size_of::<RtInteriorLight>()),
            ("RtInterior", std::mem::size_of::<RtInterior>()),
        ] {
            let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).expect(name);
            let wgpu::naga::TypeInner::Struct { span, members } = &ty.inner else { panic!("{name}") };
            assert_eq!(*span as usize, size, "{name}");
            if name == "RtInterior" {
                assert_eq!(members.len(), 2);
                assert_eq!(members[0].offset, 0);
                assert_eq!(u64::from(members[1].offset), INTERIOR_LIGHTS_OFFSET);
                assert_eq!(INTERIOR_LIGHTS_OFFSET as usize, std::mem::size_of::<RtInteriorParams>());
            }
        }
    }

    #[test]
    fn dyn_custom_data_bit_roundtrips_and_separates_static_slots() {
        assert_eq!(decode_dyn_custom_data(0), None);
        assert_eq!(decode_dyn_custom_data(TABLE_ENTRIES - 1), None);
        for slot in [0u32, 1, 17, 511, (DYN_INST_CAP - 1) as u32] {
            let enc = encode_dyn_custom_data(slot);
            assert_ne!(enc & RT_DYN_BIT, 0);
            assert_eq!(decode_dyn_custom_data(enc), Some(slot));
        }
    }

    #[test]
    fn opaque_material_tags_roundtrip_without_aliasing_special_hits() {
        let mut used = [false; 256];
        for tag in [
            RT_DYN_VTAG_OPAQUE, RT_DYN_VTAG_VEHICLE_PAINT, RT_DYN_VTAG_GLASS, RT_DYN_VTAG_FOLIAGE,
            RT_DYN_VTAG_HEADLIGHT, RT_DYN_VTAG_TAILLIGHT, RT_DYN_VTAG_LAMP_GLOW, RT_DYN_VTAG_PERSON,
        ] {
            used[tag as usize] = true;
        }
        for m in 0..=14 {
            for r in 0..=15 {
                let tag = opaque_material_tag(r as f32 / 15.0, m as f32 / 14.0);
                assert!(!std::mem::replace(&mut used[tag as usize], true));
                let packed = ((tag as f32 / 255.0) * 255.0).round() as u8 - 8;
                assert_eq!((packed & 15, packed >> 4), (r, m));
            }
        }
        assert_eq!(opaque_material_tag(-1.0, -1.0), 8);
        assert_eq!(opaque_material_tag(2.0, 2.0), 247);
    }

    #[test]
    fn prop_and_agent_transforms_match_shader_conventions() {
        let apply = |m: [f32; 12], v: Vec3| Vec3::new(m[0] * v.x + m[1] * v.y + m[2] * v.z + m[3], m[4] * v.x + m[5] * v.y + m[6] * v.z + m[7], m[8] * v.x + m[9] * v.y + m[10] * v.z + m[11]);
        // Prop: pr_rot(yaw, v * scale) + pos (props_types.wgsl)
        let pos = [12.5, 3.0, -44.2];
        let yaw = 0.73f32;
        let scale = [1.2, 1.8, 0.9];
        let p = Vec3::new(2.0, 4.0, -1.5);
        let got_p = apply(prop_transform_3x4(pos, yaw, scale), p);
        let (s, c) = yaw.sin_cos();
        let vs = Vec3::new(p.x * scale[0], p.y * scale[1], p.z * scale[2]);
        let want_p = Vec3::new(vs.x * c + vs.z * s + pos[0], vs.y + pos[1], -vs.x * s + vs.z * c + pos[2]);
        assert!((got_p - want_p).length() < 1e-5, "{got_p} vs {want_p}");

        // Agent: ag_rotate(rot, v * scale) + pos (agents_types.wgsl)
        let q = Quat::from_axis_angle(Vec3::new(0.1, 0.98, -0.15).normalize(), 1.15);
        let ag_scale = 1.05f32;
        let got_a = apply(agent_transform_3x4(pos, [q.x, q.y, q.z, q.w], ag_scale), p);
        let want_a = q * (p * ag_scale) + Vec3::from(pos);
        assert!((got_a - want_a).length() < 1e-5, "{got_a} vs {want_a}");
    }

    #[test]
    fn loose_prop_transform_tracks_the_raster_word_and_nonuniform_scale() {
        use RtPropOrientation::{Loose, Rigid};
        let source = RtPropInstance {
            orientation: Rigid,
            pos: [-2., 3., 4.],
            scale: [0.5, 1.7, 0.93],
            yaw: 1.02,
            model: 1,
            variant: 0,
            color: [1.; 3],
        };
        assert_eq!(source.transform(), prop_transform_3x4(source.pos, source.yaw, source.scale));
        let rotate = |roll, pitch| RtPropInstance {
            orientation: Loose(eo_props::boats::afloat_word(roll, pitch)),
            ..source
        };
        // Include negative signed words, a near-vertical pose, and a
        // half-turn. All angles are integral multiples of the packed unit.
        for (roll, pitch) in [(0., 0.), (-3.1415, 0.42), (2.31, -1.5708), (-0.34, -0.0001)] {
            let posed = rotate(roll, pitch);
            let m = posed.transform();
            for point in [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z] {
                let p = point * Vec3::from(source.scale);
                let r = Mat3::from_rotation_z(roll as f32) * p;
                let t = Mat3::from_rotation_x(pitch as f32) * r;
                let want = Mat3::from_rotation_y(source.yaw) * t + Vec3::from(source.pos);
                let got = Vec3::from_array([0, 4, 8].map(|i| {
                    m[i] * point.x + m[i + 1] * point.y + m[i + 2] * point.z + m[i + 3]
                }));
                assert!((want - got).length() < 1e-5, "{roll}, {pitch}: {got:?} vs {want:?}");
            }
        }
        let fallen = rotate(0., 1.2);
        assert!(props_changed(&[source], &[fallen]));
        assert!(!props_changed(&[fallen], &[fallen]));
        assert!(props_changed(&[fallen], &[rotate(-0.0001, 1.2)]));
        let mut drifting = fallen;
        drifting.pos[1] += 0.01;
        assert!(props_changed(&[fallen], &[drifting]));
        assert!(props_changed(&[fallen], &[source]));
    }

    #[test]
    fn far_box_cells_buckets_kit_boxes_and_authored_standins() {
        let mut kb = GpuObject::new(ObjectKind::Building, [10.0, 0.0, 10.0], [20.0, 30.0, 20.0], 0, 6, 0);
        kb.lod_role = LOD_KIT_BOX;
        let mut fa = GpuObject::new(ObjectKind::Building, [150.0, 0.0, -40.0], [180.0, 90.0, -10.0], 6, 3, 4);
        fa.lod_role = LOD_FAR;
        fa.lod_group = 42;
        let mut always = GpuObject::new(ObjectKind::Building, [0.0; 3], [5.0; 3], 0, 3, 0);
        always.lod_role = LOD_ALWAYS;
        let mut blended = GpuObject::new(ObjectKind::Building, [0.0; 3], [5.0; 3], 0, 3, 0);
        blended.lod_role = LOD_KIT_BOX;
        blended.kind |= BLEND_BIT;
        let indices = [0, 1, 2, 2, 3, 0, 0, 1, 2];
        let cells = far_box_cells(&[kb, fa, always, blended], &indices, 64);
        assert_eq!(cells.len(), 2, "{cells:?}");
        assert!(cells.iter().any(|(k, g, _, _)| *k == RtKey::FarBox(0, 0) && g.len() == 1 && g[0].vertex_count == 4));
        assert!(cells.iter().any(|(k, g, _, _)| *k == RtKey::FarAuthored(42) && g.len() == 1 && g[0].vertex_count == 3));
    }

    #[test]
    fn rt_proxy_normal_matches_transformed_triangle() {
        let u = Vec3::new(1.0, 0.3, -0.1);
        let v = Vec3::new(-0.4, 0.8, 1.2);
        let n = u.cross(v).normalize();
        for (scale, uniform) in [([0.4, 2.2, 0.7], false), ([1.2; 3], true)] {
            let m = prop_transform_3x4([12.0, -3.0, 7.0], 0.7, scale);
            let basis = Mat3::from_cols(
                Vec3::new(m[0], m[4], m[8]),
                Vec3::new(m[1], m[5], m[9]),
                Vec3::new(m[2], m[6], m[10]),
            );
            let expected = (basis * u).cross(basis * v).normalize();
            // WGSL (n * world_to_object).xyz takes the dot with each linear column.
            let inv = basis.inverse();
            let actual = Vec3::new(n.dot(inv.x_axis), n.dot(inv.y_axis), n.dot(inv.z_axis)).normalize();
            assert!(expected.dot(actual) > 0.99999);
            assert_eq!(expected.dot((basis * n).normalize()) > 0.99999, uniform);
        }
    }

    #[test]
    fn leaf_mesh_tracks_distance_to_the_transformed_crown() {
        let mut leaves = LeafState::default();
        leaves.picks.insert(9, crate::rt_leaf::RtLeafPick {
            model_id: 9, near: 42, far: 17, close: 3, close_m: 1.0, level1_m: 50.0,
            center: [0.0, 4.0, 0.0], radius: 2.0,
        });
        let prop = RtPropInstance { orientation: Default::default(), pos: [3.0, 0.0, 0.0], yaw: 0.0, scale: [2.0; 3], model: 9, variant: 0, color: [1.0; 3] };
        let choose = |z| leaves.select_mesh(&prop, Vec3::new(3.0, 8.0, z));
        assert_eq!(choose(4.5), Some(3));
        assert_eq!(choose(5.0), Some(42));
        assert_eq!(choose(14.0), Some(42));
        assert_eq!(choose(14.1), Some(17));
    }

    #[test]
    fn rt_scene_wgsl_constants_and_naga_validate_across_permutations() {
        assert!(SCENE_WGSL.contains("r.flags = m_hit.flags & 0x00ffffffu;"), "static material high bits (landmarks F_WET_GROUND/F_LANDMARK/F_LM_FLOOD) must be masked off before ORing RT_HF_*");
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_BIT: u32 = {RT_DYN_BIT}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_INST_WORDS: u32 = {DYN_INST_WORDS}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_GEO_BASE_W: u32 = {DYN_GEO_BASE_W}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_GEO_WORDS: u32 = {DYN_GEO_WORDS}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_VERT_BASE_W: u32 = {DYN_VERT_BASE_W}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_IDX_BASE_W: u32 = {DYN_IDX_BASE_W}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_KIND_PERSON: u32 = {RT_DYN_KIND_PERSON}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_KIND_FIG: u32 = {RT_DYN_KIND_FIG}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_VTAG_PERSON: u32 = {RT_DYN_VTAG_PERSON}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_VEH_PARKED: u32 = {RT_VEH_PARKED}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_VEH_HEADLAMPS: u32 = {RT_VEH_HEADLAMPS}u;")));
        // (`--rt-shadows`, rt_leaf.rs) the leaf card twins
        assert!(SCENE_WGSL.contains(&format!("const RT_MASK_SCENE: u32 = {RT_MASK_SCENE}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_MASK_LEAF_CARDS: u32 = {RT_MASK_LEAF_CARDS}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_LEAF_BIT: u32 = {RT_LEAF_BIT}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_PART_LEAF_CARDS: u32 = {RT_DYN_PART_LEAF_CARDS}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_INST_HAS_CARDS: u32 = {RT_DYN_INST_HAS_CARDS}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_LEAF_GEO_BASE_W: u32 = {LEAF_GEO_BASE_W}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_LEAF_VERT_BASE_W: u32 = {LEAF_VERT_BASE_W}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_LEAF_IDX_BASE_W: u32 = {LEAF_IDX_BASE_W}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_LEAF_MASK_BASE_W: u32 = {LEAF_MASK_BASE_W}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_LEAF_MASK_RES_SHIFT: u32 = {LEAF_MASK_RES_SHIFT}u;")));
        assert!(SCENE_WGSL.contains(&format!("const RT_LEAF_MASK_OPAQUE: u32 = {}u;", crate::rt_leaf::MASK_OPAQUE)));
        // every query here but the primary sun shadow's leaves the card twins out (the window
        // glass's own, rt_reflect.wgsl `rr_leaf_hit`, meets them too)
        for src in [SCENE_WGSL.as_str(), crate::wgsl!("rt_contact.wgsl")] {
            for line in src.lines().filter(|l| l.contains("rayQueryInitialize(")) {
                assert!(line.contains("RT_MASK_SCENE"), "a query without the scene mask: {line}");
            }
        }
        assert_eq!(SCENE_WGSL.lines().filter(|l| l.contains("rayQueryInitialize(") && l.contains("RT_MASK_LEAF_CARDS")).count(), 1, "only rt_sun_visibility_primary meets the cards");
        assert!(SCENE_WGSL.contains(&format!("const RT_LM_SURFACE_SHIFT: u32 = {}u;", crate::landmarks::SURFACE_SHIFT)));
        assert!(SCENE_WGSL.contains(&format!("const RT_LM_SURFACE_HIGH_SHIFT: u32 = {}u;", crate::landmarks::SURFACE_HIGH_SHIFT)));
        assert!(SCENE_WGSL.contains(&format!("const RT_LM_PRECAST: u32 = {}u;", crate::landmarks::SURFACE_PRECAST)));
        assert!(SCENE_WGSL.contains(&format!("const RT_LM_FIN_CURTAIN: u32 = {}u;", crate::landmarks::SURFACE_FIN_CURTAIN)));
        assert!(SCENE_WGSL.contains(&format!("const RT_LM_GILDED: u32 = {}u;", crate::landmarks::SURFACE_GILDED_CLADDING)));
        assert!(SCENE_WGSL.contains(&format!("const RT_LM_AUTHORED: u32 = {}u;", crate::landmarks::SURFACE_AUTHORED)));
        assert!(SCENE_WGSL.contains(&format!("const RT_LM_LAKE: u32 = {}u;", crate::landmarks::SURFACE_LAKE)));
        assert!(SCENE_WGSL.contains(&format!("const RT_LM_PARK_PATH: u32 = {}u;", crate::landmarks::SURFACE_PARK_PATH)));
        assert!(SCENE_WGSL.contains(&format!("const RT_LM_PARK_TRAIL: u32 = {}u;", crate::landmarks::SURFACE_PARK_TRAIL)));
        assert!(SCENE_WGSL.contains(&format!("const RT_LM_LITTORAL: u32 = {}u;", crate::landmarks::SURFACE_LITTORAL)));
        assert!(SCENE_WGSL.contains(&format!("const RT_LM_GARDEN_SOIL: u32 = {}u;", crate::landmarks::SURFACE_GARDEN_SOIL)));
        assert!(SCENE_WGSL.contains("if (lmk == RT_LM_PARK_TRAIL)"), "park trails pack edge/canopy in vertex RGB and must decode via finish/base.rgb");
        assert!(SCENE_WGSL.contains("lmk == RT_LM_LITTORAL"), "littoral lake surface packs bank distance in vertex R and must decode to freshwater albedo");
        assert!(SCENE_WGSL.contains("lmk == RT_LM_GARDEN_SOIL"), "garden soil packs rim/mottle in vertex RG and must decode to loam albedo");
        assert!(SCENE_WGSL.contains("let is_tower_lm ="), "rt_tower_facade must stay restricted to skyline towers, not park landmarks");
        assert!(SCENE_WGSL.contains("rayQueryConfirmIntersection(&rq);"), "rt_hit must evaluate non-opaque lacy foliage cutout");
        assert!(SCENE_WGSL.contains("RAY_FLAG_FORCE_OPAQUE"), "shadow & local-light queries must stay hardware-opaque");
        assert!(SCENE_WGSL.contains("fn rt_sun_visibility("));
        assert!(SCENE_WGSL.contains("fn rt_sun_visibility_primary("));
        assert!(SCENE_WGSL.contains("fn rt_headlight_shape("));
        assert!(SCENE_WGSL.contains("fn rt_local_vis("));
        assert!(SCENE_WGSL.contains("fn rt_eval_far_water("));
        assert!(!SCENE_WGSL.contains("vis = vis * 0.62;"), "hollow building glass shells must stay 100% opaque in shadow rays");
        assert!(!SCENE_WGSL.contains("vis = vis * 0.58;"), "hollow vehicle glass cabins must stay 100% opaque in shadow rays");
        assert!(SCENE_WGSL.contains("if (night_w > 0.02 && in_enc < 0.5 && is_facade)"), "night lit-window grid must stay gated to architectural facades");
        let shadow_probe = "\n@compute @workgroup_size(1)\nfn shadow_probe() { let v = rt_sun_visibility(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0.02, 100.0); let p = rt_sun_visibility_primary(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), 0.02, 100.0); let _w = rt_eval_far_water(vec3<f32>(0.0, 5.0, 0.0), vec3<f32>(0.0, -0.5, 0.866), 1.0, 500.0, 1.0); _ = v.x + p.x + p.z + _w.w; }\n";
        let perms = [
            crate::look::ShaderFeatures::NONE,
            crate::look::ShaderFeatures::ALL,
            crate::look::ShaderFeatures { rt_shadows: true, rt_leaf_shadows: true, ..crate::look::ShaderFeatures::NONE },
            crate::look::ShaderFeatures { rt_shadows: true, rt_leaf_shadows: true, source_lighting: true, ..crate::look::ShaderFeatures::ALL },
            crate::look::ShaderFeatures { rt_reflect: true, rt_refine: true, ..crate::look::ShaderFeatures::NONE },
            crate::look::ShaderFeatures { rt_reflect: true, surface_lighting: true, ..crate::look::ShaderFeatures::NONE },
            crate::look::ShaderFeatures { rt_reflect: true, photoreal: true, ..crate::look::ShaderFeatures::NONE },
            crate::look::ShaderFeatures { rt_reflect: true, photoreal: true, surface_lighting: true, ..crate::look::ShaderFeatures::NONE },
            crate::look::ShaderFeatures { rt_gi: true, supermarket: true, interior_pbr: true, ..crate::look::ShaderFeatures::NONE },
            crate::look::ShaderFeatures { rt_reflect: true, source_lighting: true, ..crate::look::ShaderFeatures::NONE },
            crate::look::ShaderFeatures { rt_reflect: true, interior_volumes: true, enclosed_light: true, ..crate::look::ShaderFeatures::NONE },
            crate::look::ShaderFeatures {
                rt_reflect: true, source_lighting: true, interior_volumes: true,
                enclosed_light: true, supermarket: true, interior_pbr: true,
                ..crate::look::ShaderFeatures::NONE
            },
            crate::look::ShaderFeatures {
                source_lighting: true, interior_volumes: true, dynamic_lighting: true, radiance_cache: true,
                enclosed_light: true, surface_lighting: true, supermarket: true, interior_pbr: true,
                ..crate::look::ShaderFeatures::ALL
            },
        ];
        for f in perms {
            crate::look::with_shader_features(f, || {
                for (name, src) in [
                    ("rt_gi", crate::rt_gi::shader_source()),
                    ("rt_reflect", crate::rt_reflect::shader_source()),
                    ("rt_path_trace", crate::rt_path_trace::shader_source()),
                    ("rt_shadow_probe", module_source(shadow_probe)),
                ] {
                    let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name} ({f:?}): {}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("{name} validate ({f:?}): {e:#}"));
                    if name == "rt_shadow_probe" {
                        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtWaterParams")).expect("RtWaterParams");
                        let wgpu::naga::TypeInner::Struct { span, members } = &ty.inner else { panic!("RtWaterParams") };
                        // `--room-window-rays` alone adds the rooms' openings at the end (its own tests read those).
                        let openings = members.iter().any(|m| m.name.as_deref() == Some("openings"));
                        let whole = if openings { std::mem::size_of::<RtWaterParams>() } else { water_params_layout().0 };
                        assert_eq!(*span as usize, whole, "RtWaterParams span");
                        let (_, lt_ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtLocalLight")).expect("RtLocalLight");
                        let wgpu::naga::TypeInner::Struct { span: lt_span, .. } = lt_ty.inner else { panic!("RtLocalLight") };
                        assert_eq!(lt_span as usize, 64, "RtLocalLight must match SkyLight 64 B layout");
                    }
                }
                let blend = blend_trace_wgsl(2);
                assert_eq!(blend.contains("return (n * world_to_object).xyz;"), f.surface_lighting);
                assert_eq!(blend.contains("return (object_to_world * vec4<f32>(n, 0.0)).xyz;"), !f.surface_lighting);
                // Naga accepts reads of an uninitialized ray query. Both canopy
                // paths must finish their first traversal before fetching a hit.
                let hit = blend.split_once("fn rt_hit_ex(").unwrap().1;
                let start = hit.find("rayQueryInitialize(").unwrap();
                let trace = hit.find("rayQueryProceed(").unwrap();
                let read = hit.find("rayQueryGetCommittedIntersection(").unwrap();
                assert!(start < trace && trace < read, "read before first traversal ({f:?})");
                assert!(!blend.contains("@group(0)"), "blend_trace_wgsl left @group(0)");
                assert!(blend.contains("@group(2) @binding(1) var rt_acc:"));
                assert!(blend.contains("@group(2) @binding(13) var rt_water_field:"));
                assert!(blend.contains("@group(2) @binding(15) var<uniform> rt_water:"));
                assert!(!blend.contains("var<storage, read> rt_local_lights:"), "blend_trace_wgsl must strip binding 16 to preserve Metal 31-buffer budget");
                assert!(blend.contains("@group(2) @binding(5) var<storage, read> rt_mats:"));
                assert!(blend.contains("@group(2) @binding(17) var<storage, read> rt_local_count:"));
                assert!(blend.contains("let sl = sky_lights[i];"), "blend_trace_wgsl must read Group 1 sky_lights");
                assert!(!blend.contains("var<uniform> look:"));
                let city_blend = city_blend_trace_wgsl(2);
                assert!(!city_blend.contains("var<storage, read> rt_mats:"), "city_blend_trace_wgsl must strip binding 5 to stay within Metal's 29-buffer fragment limit");
                assert!(city_blend.contains("let cm = materials[mi];"), "city_blend_trace_wgsl must read Group 0 materials");
            });
        }
    }

    #[test]
    fn kit_near_steps_down_to_mid_rung_under_glass_rt() {
        assert!(kit_near_for(false, false));
        assert!(kit_near_for(false, true));
        assert!(!kit_near_for(true, false));
        assert!(!kit_near_for(true, true));
    }

    #[test]
    fn spatial_grid_matches_bruteforce_radius_queries_across_updates() {
        let mut grid = SpatialGrid::default();
        let mut items: Vec<(RtKey, Vec3, Vec3)> = vec![
            (RtKey::Cell(0, 0), Vec3::new(10.0, 0.0, 10.0), Vec3::new(120.0, 40.0, 120.0)),
            (RtKey::FarBox(1, 0), Vec3::new(240.0, 0.0, -20.0), Vec3::new(300.0, 80.0, 60.0)), // spans cell boundary
            (RtKey::FarAuthored(7), Vec3::new(1200.0, 0.0, -900.0), Vec3::new(1260.0, 120.0, -840.0)), // far away
            (RtKey::Cell(99, 99), Vec3::new(-4000.0, 0.0, -4000.0), Vec3::new(4000.0, 10.0, 4000.0)), // large citywide
        ];
        for &(k, mn, mx) in &items {
            grid.insert(k, mn, mx);
        }
        let eye = Vec3::new(180.0, 20.0, 20.0);
        let radius = 200.0;
        let mut got = Vec::new();
        grid.query_radius(eye, radius, &mut got);
        let got_near: HashSet<RtKey> = got
            .into_iter()
            .filter(|k| {
                let (_, mn, mx) = items.iter().find(|x| x.0 == *k).unwrap();
                (*mn - eye).max(eye - *mx).max(Vec3::ZERO).length() <= radius
            })
            .collect();
        let want_near: HashSet<RtKey> = items
            .iter()
            .filter(|(_, mn, mx)| (*mn - eye).max(eye - *mx).max(Vec3::ZERO).length() <= radius)
            .map(|(k, _, _)| *k)
            .collect();
        assert_eq!(got_near, want_near);
        assert!(want_near.contains(&RtKey::Cell(0, 0)));
        assert!(want_near.contains(&RtKey::FarBox(1, 0)));
        assert!(want_near.contains(&RtKey::Cell(99, 99)));
        assert!(!want_near.contains(&RtKey::FarAuthored(7)));

        // Remove multi-cell and large entries and confirm clean eviction.
        let (_, mn1, mx1) = items.remove(1);
        grid.remove(RtKey::FarBox(1, 0), mn1, mx1);
        let (_, mn_lg, mx_lg) = items.pop().unwrap();
        grid.remove(RtKey::Cell(99, 99), mn_lg, mx_lg);
        let mut after = Vec::new();
        grid.query_radius(eye, radius, &mut after);
        assert_eq!(after, vec![RtKey::Cell(0, 0)]);
    }

    /// The instance list takes props in this order, so a full list loses the farthest ones.
    #[test]
    fn props_are_taken_nearest_first_and_the_farthest_are_left_out() {
        let at = |x: f32| RtPropInstance { orientation: Default::default(), pos: [x, 0.0, 0.0], yaw: 0.0, scale: [1.0; 3], model: 0, variant: 0, color: [1.0; 3] };
        let (few, n) = nearest_props(Vec3::ZERO, &[at(90.0), at(5.0), at(RT_PROP_RADIUS_M + 1.0), at(-40.0)]);
        assert_eq!((few.iter().map(|r| r.1).collect::<Vec<_>>(), n), (vec![1, 3, 0], 3));
        let many: Vec<_> = (0..MAX_RT_PROPS + 200).map(|i| at((i * 389 % (MAX_RT_PROPS + 200)) as f32 * 0.1)).collect();
        let (kept, n) = nearest_props(Vec3::ZERO, &many);
        assert_eq!((kept.len(), n), (MAX_RT_PROPS, MAX_RT_PROPS + 200));
        assert!(kept.windows(2).all(|w| w[0].0 <= w[1].0));
        assert!(kept.iter().all(|k| many[k.1].pos[0] < MAX_RT_PROPS as f32 * 0.1 + 0.01));
    }

    #[test]
    fn lumen_card_actor_refreshes_even_if_the_upload_slot_and_geometry_match() {
        use crate::agents::CardActor::{Vehicle, Walker};
        let vehicle = RtAgentInstance {
            pos: [0.; 3], rot: [0., 0., 0., 1.], scale: 1., model: 2,
            color: 0, flags: 0, card_actor: Some(Vehicle(1)),
        };
        let walker = RtPersonInstance {
            pos: vehicle.pos, rot: vehicle.rot, scale: 1., model: 3,
            pose: RT_PERSON_POSE_IDLE, color_flags: [0.; 4], flags: 0,
            agent: 5, card_actor: Some(Walker(1)),
        };
        for id in [Some(1), Some(1 + (1 << 32)), None] {
            let car = RtAgentInstance { card_actor: id.map(Vehicle), ..vehicle };
            let person = RtPersonInstance { card_actor: id.map(Walker), ..walker };
            let changed = id != Some(1);
            assert_eq!(agents_changed(&[vehicle], &[car]), changed);
            assert_eq!(agents_changed(&[car], &[vehicle]), changed);
            assert_eq!(people_changed(&[walker], &[person]), changed);
            assert_eq!(people_changed(&[person], &[walker]), changed);
        }
        // A new upload slot for the same actor does not move a rigid pedestrian.
        assert!(!people_changed(&[walker], &[RtPersonInstance { agent: 9, ..walker }]));
    }

    #[test]
    fn lumen_card_actor_rigid_transform_excludes_pending_and_published_dents() {
        let pos = [3., 7., 2.];
        let q = Quat::from_rotation_y(0.9);
        let transform = agent_transform_3x4(pos, q.to_array(), 1.5);
        let car = DynPlaced {
            model_key: (RT_DYN_KIND_VEHICLE, 3), transform, color_flags: [0.; 4],
            extra_flags: 0, pos, scale_max: 1.5,
            card_actor: Some(crate::agents::CardActor::Vehicle(11)), dent_requested: false,
        };
        assert_eq!(car.card_transform(), Some(transform));
        let copy = (RT_DYN_KIND_VEHICLE, crate::agents_dents_rays::FIRST_ID);
        for excluded in [
            DynPlaced { dent_requested: true, ..car },
            DynPlaced { model_key: copy, ..car },
            DynPlaced { card_actor: None, ..car },
            DynPlaced { scale_max: 0., ..car },
            DynPlaced { transform: [f32::NAN; 12], ..car },
        ] {
            assert!(excluded.card_transform().is_none());
        }
    }

    #[test]
    fn agents_and_props_changed_respect_motion_thresholds() {
        let a0 = RtAgentInstance { pos: [10.0, 1.0, 20.0], rot: [0.0, 0.0, 0.0, 1.0], scale: 1.0, model: 3, color: 0xff223344, flags: 0, card_actor: None };
        let a_tiny = RtAgentInstance { pos: [10.05, 1.0, 20.05], rot: [0.0, 0.01, 0.0, 0.99995], ..a0 };
        let a_moved = RtAgentInstance { pos: [10.30, 1.0, 20.0], ..a0 };
        let q_turn = Quat::from_rotation_y(0.12);
        let a_turned = RtAgentInstance { rot: [q_turn.x, q_turn.y, q_turn.z, q_turn.w], ..a0 };
        assert!(!agents_changed(&[a0], &[a_tiny]), "sub-threshold vehicle micro-motion must not trigger TLAS rebuild");
        assert!(agents_changed(&[a0], &[a_moved]), "vehicle moving > 18 cm must refresh TLAS");
        assert!(agents_changed(&[a0], &[a_turned]), "vehicle turning > ~3.6 deg must refresh TLAS");
        assert!(agents_changed(&[a0], &[RtAgentInstance { flags: crate::agents::FLAG_BRAKING, ..a0 }]), "brake lamp change must refresh TLAS");
        assert!(agents_changed(&[a0], &[RtAgentInstance { flags: crate::agents::FLAG_PARKED, ..a0 }]), "parked state change must refresh TLAS");
        assert!(agents_changed(&[a0], &[RtAgentInstance { flags: crate::agents::FLAG_HEADLAMPS, ..a0 }]), "headlamp state change must refresh TLAS");
        assert!(agents_changed(&[a0], &[RtAgentInstance { flags: eo_agents::AGENT_IN_BORE, ..a0 }]), "tunnel bore state change must refresh TLAS");

        let p0 = RtPropInstance { orientation: Default::default(), pos: [5.0, 0.0, -8.0], yaw: 1.0, scale: [1.0; 3], model: 6, variant: 0, color: [1.0; 3] };
        let p_tiny = RtPropInstance { pos: [5.04, 0.0, -8.04], yaw: 1.01, ..p0 };
        let p_moved = RtPropInstance { pos: [5.30, 0.0, -8.0], ..p0 };
        assert!(!props_changed(&[p0], &[p_tiny]));
        assert!(props_changed(&[p0], &[p_moved]));

        let pe0 = RtPersonInstance { pos: [2.0, 0.0, 4.0], rot: [0.0, 0.0, 0.0, 1.0], scale: 1.0, model: 12, pose: RT_PERSON_POSE_IDLE, color_flags: [1., 1., 1., 0.], flags: 0, agent: 0, card_actor: None };
        let changed_dye = RtPersonInstance { color_flags: [1., 1., 1., 0xefffff as f32], ..pe0 };
        assert!(people_changed(&[pe0], &[changed_dye]), "wardrobe-only updates must reach the instance buffer");
        let pe_tiny = RtPersonInstance { pos: [2.05, 0.0, 4.05], ..pe0 };
        let pe_moved = RtPersonInstance { pos: [2.30, 0.0, 4.0], ..pe0 };
        let pe_pose = RtPersonInstance { pose: RT_PERSON_POSE_WALK_L, ..pe0 };
        assert!(!people_changed(&[pe0], &[pe_tiny]), "sub-threshold person jitter must not trigger TLAS rebuild");
        assert!(people_changed(&[pe0], &[pe_moved]), "walking person moving > 18 cm must refresh TLAS");
        assert!(people_changed(&[pe0], &[pe_pose]), "pose transition must refresh TLAS");
        assert!(people_changed_with(&[pe0], &[pe_tiny], DYN_SHADOW_MOVE_M, DYN_SHADOW_ROT_COS), "tighter --rt-shadows motion threshold must catch 7 cm steps");
    }

    #[test]
    fn person_rt_model_id_is_injective_and_shore_resample_preserves_water_and_land() {
        let mut seen = HashSet::new();
        for mid in 0..32u32 {
            for pose in 0..RT_PERSON_POSES {
                assert!(seen.insert(person_rt_model_id(mid, pose)), "collision for ({mid}, {pose})");
            }
        }
        // Empty source defaults to inland (-400 m).
        let empty = resample_shore_rg16f(0, 0, &[], 4);
        assert_eq!(empty.len(), 32);
        assert!(f16_to_f32(empty[0]) < -300.0);
        // 2x2 field: left column land (-120 m), right column Bay water (+240 m).
        let f16_land = eo_water::field::to_half_three(-120.0);
        let f16_water = eo_water::field::to_half_three(240.0);
        let f16_zero = eo_water::field::to_half_three(0.0);
        let src = [f16_land, f16_zero, f16_water, f16_zero, f16_land, f16_zero, f16_water, f16_zero];
        let dst = resample_shore_rg16f(2, 2, &src, 4);
        assert_eq!(dst.len(), 4 * 4 * 2);
        assert!(f16_to_f32(dst[0]) < -100.0, "west edge stays land: {}", f16_to_f32(dst[0]));
        assert!(f16_to_f32(dst[6]) > 200.0, "east edge stays water: {}", f16_to_f32(dst[6]));
    }

    #[test]
    fn rt_canopy_and_underground_switches_parse_last_wins_and_scope_per_thread() {
        assert_eq!(rt_canopy_last_given::<&str>(&[]), None);
        assert_eq!(rt_canopy_last_given(&["--radiance-cache", "--rt-canopy"]), Some(true));
        assert_eq!(rt_canopy_last_given(&["--rt-canopy", "--no-rt-canopy"]), Some(false));
        assert_eq!(rt_canopy_last_given(&["--no-rt-canopy", "--rt-canopy"]), Some(true));

        assert_eq!(rt_underground_last_given::<&str>(&[]), None);
        assert_eq!(rt_underground_last_given(&["--radiance-cache", "--rt-underground"]), Some(true));
        assert_eq!(rt_underground_last_given(&["--rt-underground", "--no-rt-underground"]), Some(false));
        assert_eq!(rt_underground_last_given(&["--no-rt-underground", "--rt-underground"]), Some(true));

        with_rt_canopy(true, || {
            assert!(rt_canopy());
            let other = std::thread::spawn(rt_canopy).join().unwrap();
            assert!(!other, "other thread sees process default (off)");
            with_rt_canopy(false, || assert!(!rt_canopy()));
            assert!(rt_canopy());
        });
        with_rt_underground(true, || {
            assert!(rt_underground());
            let other = std::thread::spawn(rt_underground).join().unwrap();
            assert!(!other, "other thread sees process default (off)");
            with_rt_underground(false, || assert!(!rt_underground()));
            assert!(rt_underground());
        });
    }

    #[test]
    fn static_cells_ranges_admits_disjoint_underground_and_interior_models_without_spanning_gaps() {
        let indices = [0u32, 1, 2, 2, 3, 0];
        let house = GpuObject::new(ObjectKind::Model, [0.0, 0.0, 0.0], [12.0, 8.0, 12.0], 0, 6, 0);
        let unrelated = GpuObject::new(ObjectKind::Model, [40.0, 0.0, 40.0], [45.0, 4.0, 45.0], 0, 6, 4);
        let station_shell = GpuObject::new(ObjectKind::Model, [100.0, -14.0, 100.0], [160.0, -4.0, 120.0], 0, 6, 8);
        let mut station_glass = GpuObject::new(ObjectKind::Model, [110.0, -10.0, 105.0], [115.0, -6.0, 106.0], 0, 6, 12);
        station_glass.kind |= BLEND_BIT;
        let objs = vec![house, unrelated, station_shell, station_glass];

        // Empty ranges: none of the Model objects are traced (baseline behavior).
        assert!(static_cells_ranges(&objs, &indices, 64, &[], false).is_empty());

        // Disjoint house (0..1) and underground station (2..4) skip the unrelated model at index 1
        // and exclude blended glass at index 3.
        let cells = static_cells_ranges(&objs, &indices, 64, &[0..1, 2..4], false);
        let bases: Vec<u32> = cells.iter().flat_map(|(_, gs, _, _)| gs.iter().map(|g| g.base_vertex)).collect();
        assert_eq!(bases, vec![0, 8], "expected house (base 0) and opaque station shell (base 8) only");
    }

    #[test]
    fn rt_emissive_bounce_switch_parses_last_wins_auto_resolves_and_scopes_per_thread() {
        assert!(!rt_emissive_bounce(), "process default must be off for baseline parity");
        assert_eq!(rt_emissive_bounce_last_given::<&str>(&[]), None);
        assert_eq!(rt_emissive_bounce_last_given(&["--radiance-cache", "--rt-emissive-bounce"]), Some(true));
        assert_eq!(rt_emissive_bounce_last_given(&["--rt-emissive-bounce", "--no-rt-emissive-bounce"]), Some(false));
        assert_eq!(rt_emissive_bounce_last_given(&["--no-rt-emissive-bounce", "--rt-emissive-bounce"]), Some(true));

        // Auto-on with --radiance-cache / --realtime-gi unless kill-switched; off by default otherwise.
        assert!(!rt_emissive_bounce_resolved::<&str>(&[], false));
        assert!(rt_emissive_bounce_resolved::<&str>(&[], true));
        assert!(!rt_emissive_bounce_resolved(&["--no-rt-emissive-bounce"], true));
        assert!(rt_emissive_bounce_resolved(&["--rt-emissive-bounce"], false));
        assert!(rt_emissive_bounce_resolved(&["--no-rt-emissive-bounce", "--rt-emissive-bounce"], false));

        with_rt_emissive_bounce(true, || {
            assert!(rt_emissive_bounce());
            let other = std::thread::spawn(rt_emissive_bounce).join().unwrap();
            assert!(!other, "other thread sees process default (off)");
            with_rt_emissive_bounce(false, || assert!(!rt_emissive_bounce()));
            assert!(rt_emissive_bounce());
        });
        assert!(!rt_emissive_bounce());
    }

    #[test]
    fn emissive_material_extraction_and_firefly_clamp_preserve_hue_and_guard_double_counting() {
        // Non-emissive and malformed inputs produce zero radiance.
        assert_eq!(extract_material_emissive_rgb([0.5; 3], [0.0; 3], [0.5; 3], 0.0, 0.0, false), [0.0; 3]);
        assert_eq!(extract_material_emissive_rgb([0.5; 3], [-1.0, f32::NAN, f32::INFINITY], [0.5; 3], 0.0, 0.0, false), [0.0; 3]);

        // Flat bright ceiling strip / LED fixture preserves exact linear HDR emissive.
        let led = extract_material_emissive_rgb([1.0; 3], [4.5, 0.8, 0.2], [1.0; 3], 0.0, -1.0, false);
        assert_eq!(led, [4.5, 0.8, 0.2]);

        // Textured vertical backlit display modulates backlight by sampled texture albedo and keeps hue.
        let poster = extract_material_emissive_rgb([0.5; 3], [1.2, 1.2, 1.2], [0.10, 0.80, 0.20], 0.0, 0.0, true);
        assert!(poster[1] > poster[2] && poster[2] > poster[0] && poster[0] > 0.0, "expected green-dominant backlit poster, got {poster:?}");

        // Firefly clamp: linear below knee, strictly bounded below cap above knee, exact hue ratio.
        let below = clamp_emissive_bounce_rgb([1.2, 0.4, 0.2], RT_EMISSIVE_DIFFUSE_KNEE, RT_EMISSIVE_DIFFUSE_CAP);
        assert_eq!(below, [1.2, 0.4, 0.2]);
        let hot = [40.0, 8.0, 4.0];
        let clamped = clamp_emissive_bounce_rgb(hot, RT_EMISSIVE_DIFFUSE_KNEE, RT_EMISSIVE_DIFFUSE_CAP);
        let luma = rt_luma_cpu(clamped);
        assert!(luma > RT_EMISSIVE_DIFFUSE_KNEE && luma < RT_EMISSIVE_DIFFUSE_CAP, "clamped luma = {luma}");
        assert!(((clamped[0] / clamped[1]) - (hot[0] / hot[1])).abs() < 1e-4, "hue ratio drifted: {clamped:?}");
        assert!(((clamped[1] / clamped[2]) - (hot[1] / hot[2])).abs() < 1e-4, "hue ratio drifted: {clamped:?}");

        // Double-count guard: bright neutral-white ceiling luminaire is damped when local lights are active,
        // while saturated colored neon/LED retains full bounce gain.
        let white_no_local = eval_emissive_bounce_rgb([5.0, 5.0, 5.0], true, false);
        let white_with_local = eval_emissive_bounce_rgb([5.0, 5.0, 5.0], true, true);
        assert!(rt_luma_cpu(white_with_local) < rt_luma_cpu(white_no_local) * 0.9, "white ceiling strip should damp under local lights: {white_with_local:?} vs {white_no_local:?}");

        let cyan_no_local = eval_emissive_bounce_rgb([0.1, 4.0, 4.0], true, false);
        let cyan_with_local = eval_emissive_bounce_rgb([0.1, 4.0, 4.0], true, true);
        assert!((rt_luma_cpu(cyan_with_local) - rt_luma_cpu(cyan_no_local)).abs() < 1e-4, "saturated cyan LED should keep full bounce gain: {cyan_with_local:?} vs {cyan_no_local:?}");

        // Specular reflection path preserves higher headroom than diffuse bounce.
        let spec_hot = eval_emissive_bounce_rgb([25.0, 25.0, 25.0], false, true);
        let diff_hot = eval_emissive_bounce_rgb([25.0, 25.0, 25.0], true, true);
        assert!(rt_luma_cpu(spec_hot) > rt_luma_cpu(diff_hot) && rt_luma_cpu(spec_hot) < RT_EMISSIVE_SPEC_CAP);

        // Dynamic emissive vtag sits strictly above opaque_material_tag range (8..=247).
        assert!(RT_DYN_VTAG_EMISSIVE > opaque_material_tag(1.0, 1.0));
    }

    #[test]
    fn rt_emissive_bounce_wgsl_validates_on_and_off_across_permutations_with_off_parity() {
        assert!(SCENE_WGSL.contains(&format!("const RT_DYN_VTAG_EMISSIVE: u32 = {RT_DYN_VTAG_EMISSIVE}u;")));
        assert!(SCENE_WGSL.contains("fn rt_extract_material_emissive("));
        assert!(SCENE_WGSL.contains("fn rt_emissive_soft_clamp("));
        assert!(SCENE_WGSL.contains("fn rt_hit_emissive("));

        let perms = [
            crate::look::ShaderFeatures::NONE,
            crate::look::ShaderFeatures::ALL,
            crate::look::ShaderFeatures { rt_gi: true, radiance_cache: true, ..crate::look::ShaderFeatures::NONE },
            crate::look::ShaderFeatures { rt_gi: true, radiance_cache: true, rt_refine: true, uv0_maps: true, ..crate::look::ShaderFeatures::NONE },
            crate::look::ShaderFeatures { rt_gi: true, radiance_cache: true, dynamic_lighting: true, source_lighting: true, ..crate::look::ShaderFeatures::NONE },
        ];
        for eb in [false, true] {
            with_rt_emissive_bounce(eb, || {
                for f in perms {
                    crate::look::with_shader_features(f, || {
                        let expected_const = format!("const RT_EMISSIVE_BOUNCE: bool = {eb};");
                        for (name, src) in [
                            ("rt_gi", crate::rt_gi::shader_source()),
                            ("rt_reflect", crate::rt_reflect::shader_source()),
                            ("rt_path_trace", crate::rt_path_trace::shader_source()),
                        ] {
                            assert!(src.contains(&expected_const), "{name} missing `{expected_const}`");
                            let m = wgpu::naga::front::wgsl::parse_str(&src)
                                .unwrap_or_else(|e| panic!("{name} (eb={eb}, {f:?}): {}", e.emit_to_string(&src)));
                            wgpu::naga::valid::Validator::new(
                                wgpu::naga::valid::ValidationFlags::all(),
                                wgpu::naga::valid::Capabilities::all(),
                            )
                            .validate(&m)
                            .unwrap_or_else(|e| panic!("{name} validate (eb={eb}, {f:?}): {e:#}"));
                        }
                        let blend = blend_trace_wgsl(2);
                        assert!(blend.contains(&expected_const));
                        let city_blend = city_blend_trace_wgsl(2);
                        assert!(city_blend.contains(&expected_const));
                    });
                }
            });
        }
    }
}

#[cfg(test)]
mod room_tests {
    use super::*;

    #[test]
    fn a_full_pool_shows_in_the_status() {
        let stats = RtSceneStats { dyn_dropped_models: 266, leaf_dropped_models: 957, dyn_indices_used: 4_194_258, dyn_idx_cap: DYN_IDX_CAP, dyn_instances_asked: 3000, leaf_indices_used: 3_145_707, ..Default::default() };
        let room = stats.room();
        assert_eq!(room["dropped_models"], 266);
        assert_eq!(room["dropped_leaf_models"], 957);
        assert_eq!(room["instance_cap_reached"], true);
        assert_eq!(room["room"]["indices"], serde_json::json!([4_194_258, DYN_IDX_CAP]));
        assert_eq!(room["room"]["leaf_indices"], serde_json::json!([3_145_707, LEAF_IDX_CAP]));
    }
}
