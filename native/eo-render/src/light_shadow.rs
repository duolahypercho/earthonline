//! Shadows of local lights (lighting): street lamps (`LightingOptions::
//! light_shadows`, sixteens of lamps; `light_shadow_moving` adds moving
//! casters for the nearest few) and headlights (`headlight_shadows`, the
//! nearest N moving vehicles), in one depth atlas at group 1 binding 17 with
//! its table at 18 (`LookGpu::set_light_shadows`), read by the city's local
//! lights (sky_light.wgsl `sky_local_lights_ao`, light_shadow_use.wgsl) and
//! the lit fog (lit_fog.wgsl `lf_light_visibility`).
//!
//! Everything is decided on the GPU, after the sky's light gather (the frame
//! list exists only there), in one compute pass and two depth passes:
//!
//! 1. With `--source-lighting`, use the sky gather's order and cluster lists
//!    directly. Its storey, deck and beam tests already ran before the atlas.
//!    Otherwise `ls_rank` ranks the frame's lights by their distance to the eye
//!    (ties by position, kind, intensity, then slot), so `ls_cluster` builds
//!    every light cluster's list in that order (the 32 a cluster keeps are
//!    its nearest, the same set and order frame after frame and run after
//!    run, where the gather's atomic appends shuffled them).
//! 2. `ls_vehicles`, `ls_select` (one invocation): the `lamps` nearest street
//!    lamps keep the atlas tile their luminaire (its position's bits) held
//!    the frame before; a lamp without one takes a free tile, at most
//!    `NEW_MAPS_PER_FRAME` a frame, nearest first (the map is drawn this
//!    frame, from the static scene and the parked cars, and kept while the
//!    lamp stays selected). With `light_shadow_moving` the `MOVING_LAMPS`
//!    nearest are drawn again every frame into tiles of their own with every
//!    agent. The `heads` nearest vehicles with their low beams lit get a map
//!    each every frame (one frustum over both beams, every agent but the
//!    vehicle itself). The table's rows for every tile in use.
//! 3. `ls_pads`: each frame light's spare word (`SkyLight.pad`, 0 in the
//!    gather) gets its tile + 1, or -1 (no map: only the surface's
//!    occlusion multiplies it).
//! 4. `ls_cull_*`: the city's objects (each at the level it is drawn this
//!    frame, as the sun cascade 0's casters), the props (their middle level)
//!    and the agents (vehicles' first reduced level, people's mid) against
//!    each tile drawn this frame, appended as records (tile, index range,
//!    base vertex, instance) to six lists (lamps / headlights x city / props
//!    / agents). Two short lists address the separate grove placements
//!    for moving lamps and headlights. Cached lamp maps always keep the
//!    stable original planting. `ls_scan` sums the lists' triangles.
//! 5. Two depth passes over the atlas (lamp tiles, headlight tiles), each a
//!    tile clear and ONE non-indexed indirect draw per list: the vertex
//!    stage finds its record by the triangle's index (a binary search of the
//!    sums) and pulls the index and the vertex from the geometry's own
//!    buffers (bound as storage), so no draw count is read back and no
//!    command list is compacted. Each triangle is clipped to its tile's cell
//!    (clip distances; without the device feature its fragments outside the
//!    cell are discarded); the depth kept is linear along the light's axis.
//!
//! Timed in `lighting::Q_LIGHT_SHADOWS` (the compute pass and the lamp pass)
//! and `lighting::Q_HEADLIGHT_SHADOWS` (the headlight pass). Nothing runs by
//! day with the lamps off (`SkyGpu::local_lights_on`), and with both options
//! off nothing is made: the frame is the one without them.

use crate::lighting::{self, Ts};
use crate::rigid_vegetation::grove;
use crate::look::LightingOptions;
use bytemuck::{Pod, Zeroable};
use std::sync::Mutex;

/// A tile's side (texels): 2 x tan(72 deg) x 8.84 m / 512 = 0.106 m on the
/// ground under an arterial cobra head (0.062 m under a 5.12 m column).
pub const TILE_PX: u32 = 512;
/// The atlas's format: the caster's depth along the light's axis, linear
/// over the frustum's near to far (36 m: 0.55 mm a step).
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth16Unorm;
/// New lamp maps drawn in one frame at most (nearest first; the rest wait).
pub const NEW_MAPS_PER_FRAME: u32 = 2;
/// With `light_shadow_moving`: the nearest lamps whose maps are drawn again
/// every frame with every agent, into tiles of their own.
pub const MOVING_LAMPS: u32 = 4;
/// Lamp tiles at most (`--light-shadows 48`).
pub const MAX_LAMPS: u32 = 48;
/// Headlight tiles at most (`--headlight-shadows` beyond it is clamped).
pub const MAX_HEADLIGHTS: u32 = 8;
/// Tiles drawn in one frame at most: the lamp group's, then the headlights'.
pub const LAMP_REDRAWS: u32 = NEW_MAPS_PER_FRAME + MOVING_LAMPS;
pub const REDRAWS: u32 = LAMP_REDRAWS + MAX_HEADLIGHTS;
/// Records a caster list holds (lamps / headlights x city / props / agents).
pub const REC_CAP: u32 = 8192;
pub const LISTS: u32 = 6;
// One record per admitted plant per dynamic map. Never displace ordinary
// props, or reserve two more full city lists. Align the second list to 256 B.
const GROVE_SLOTS: u32 = grove::MAX_SLOTS as u32;
const GROVE_CAP: u32 = (GROVE_SLOTS * MAX_HEADLIGHTS).next_multiple_of(8);
const ALL_LISTS: u32 = LISTS + 2;
const RECORD_BYTES: u64 = RecordLayout::LEGACY.bytes();
const LAMP_PROPS_EXTENDED_CAP: u32 = 2 * REC_CAP;
pub const LAMP_PROP_CAPACITY_SWITCHES: [&str; 2] = [
    "--light-shadow-lamp-props-capacity",
    "--no-light-shadow-lamp-props-capacity",
];

fn lamp_props_capacity_requested(args: &[String]) -> bool {
    args.iter().rev().find_map(|arg| match arg.as_str() {
        "--light-shadow-lamp-props-capacity" => Some(true),
        "--no-light-shadow-lamp-props-capacity" => Some(false),
        _ => None,
    }).unwrap_or(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RecordLayout {
    lamp_props: u32,
}
impl RecordLayout {
    const LEGACY: Self = Self { lamp_props: REC_CAP };
    const EXTENDED: Self = Self { lamp_props: LAMP_PROPS_EXTENDED_CAP };

    const fn cap(self, list: u32) -> u32 {
        if list == 1 {
            self.lamp_props
        } else if list < LISTS {
            REC_CAP
        } else {
            GROVE_CAP
        }
    }

    const fn base(self, list: u32) -> u32 {
        let base = if list < LISTS {
            list * REC_CAP
        } else {
            LISTS * REC_CAP + (list - LISTS) * GROVE_CAP
        };
        base + if list > 1 { self.lamp_props - REC_CAP } else { 0 }
    }

    const fn bytes(self) -> u64 {
        self.base(ALL_LISTS) as u64 * 32
    }

    fn choose(wanted: bool, lamps: u32, limits: &wgpu::Limits) -> Self {
        let bytes = Self::EXTENDED.bytes();
        if wanted && lamps > 0
            && limits.max_buffer_size >= bytes
            && limits.max_storage_buffer_binding_size as u64 >= bytes
        {
            Self::EXTENDED
        } else {
            Self::LEGACY
        }
    }
}
const _: () = assert!(MAX_HEADLIGHTS >= MOVING_LAMPS && GROVE_CAP <= REC_CAP);
/// Words of a list's block in the lists buffer (256 bytes: count, triangles, the draw's arguments).
const LIST_WORDS: u32 = 64;
/// The vehicle candidates' count, in the lists buffer.
const CAND_WORD: u32 = ALL_LISTS * LIST_WORDS;
const LISTS_WORDS: u32 = CAND_WORD + 4;
/// The culls' dispatch arguments (city, props, agents: four words each), a buffer of their own.
const ARGS_WORDS: u32 = 12;
/// Vehicles a frame considers for headlight maps (the nearest win).
pub const CAND_CAP: u32 = 256;
/// A street lamp's map: a spot straight down from its luminaire, this half
/// angle from the nadir (the full-cutoff pools reach 60-75 deg; the rim fades
/// to unshadowed), from LAMP_NEAR_M under the lens (its own housing is not a caster).
pub const LAMP_HALF_ANGLE_DEG: f32 = 72.0;
pub const LAMP_NEAR_M: f32 = 0.25;
/// A headlight pair's map: from between the lamps along the vehicle,
/// across the low beam's cone (sky_lights.wgsl 0.42 rad) and the lamps'
/// spread, from just over the cut-off down to the road a few metres ahead.
pub const HEAD_HALF_WIDTH_RAD: f32 = 0.42 + 0.12;
pub const HEAD_UP_DEG: f32 = 6.0;
pub const HEAD_DOWN_DEG: f32 = 32.0;
pub const HEAD_NEAR_M: f32 = 0.3;
/// The receiver's bias: its depth toward the light, and its offset along
/// its normal in texels of the map at its depth: `FLAT` where it lies along the map's image,
/// and `NORMAL_OFFSET_TEXELS` more by the sine of its tilt from it.
pub const DEPTH_BIAS_M: f32 = 0.04;
pub const NORMAL_OFFSET_FLAT_TEXELS: f32 = 0.5;
pub const NORMAL_OFFSET_TEXELS: f32 = 1.5;
/// The lookup's four bilinear compares this far from the point (texels).
pub const PCF_TEXELS: f32 = 0.75;
/// Where a map's rim starts fading to unshadowed (share of the half width).
pub const RIM_FADE: f32 = 0.85;
/// The casters' levels: props their middle level, vehicles their first
/// reduced one, people the mid tier (a lamp's map is 0.1 m a texel).
pub const PROP_LOD: u32 = 1;
pub const VEHICLE_LOD: u32 = 1;
pub const PERSON_LOD: u32 = 2;

/// What the atlas holds for a set of options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub lamps: u32,
    pub moving: u32,
    pub heads: u32,
    pub cols: u32,
    pub rows: u32,
}

impl Layout {
    /// None with both options off.
    pub fn of(o: &LightingOptions) -> Option<Layout> {
        let lamps = o.shadowed_lamps().min(MAX_LAMPS);
        let moving = if o.light_shadow_moving { MOVING_LAMPS.min(lamps) } else { 0 };
        let heads = (o.headlight_shadows as u32).min(MAX_HEADLIGHTS);
        let tiles = lamps + moving + heads;
        if tiles == 0 {
            return None;
        }
        let cols = (tiles as f64).sqrt().ceil() as u32;
        Some(Layout { lamps, moving, heads, cols, rows: tiles.div_ceil(cols) })
    }

    pub fn tiles(&self) -> u32 {
        self.lamps + self.moving + self.heads
    }

    /// The atlas's texels (width, height).
    pub fn atlas_px(&self) -> (u32, u32) {
        (self.cols * TILE_PX, self.rows * TILE_PX)
    }

    /// GPU bytes: the atlas and the buffers.
    pub fn bytes(&self) -> u64 {
        let (w, h) = self.atlas_px();
        w as u64 * h as u64 * 2 + buffer_bytes()
    }
}

fn table_rows() -> u64 {
    1 + 5 * (MAX_LAMPS + MOVING_LAMPS + MAX_HEADLIGHTS) as u64
}

/// `LsFrame` (light_shadow.wgsl): two header rows, the redraws, their planes, the selected lamps, the chosen headlamps.
fn frame_rows() -> u64 {
    2 + REDRAWS as u64 + REDRAWS as u64 * 6 + MAX_LAMPS as u64 + MAX_HEADLIGHTS as u64 * 2
}

fn buffer_bytes() -> u64 {
    let params = std::mem::size_of::<LsParams>() as u64;
    let order = crate::sky::FRAME_LIGHT_CAP as u64 * 4;
    params + order + MAX_LAMPS as u64 * 16 + frame_rows() * 16 + table_rows() * 16 + CAND_CAP as u64 * 8 + LISTS_WORDS as u64 * 4 + ARGS_WORDS as u64 * 4 + RECORD_BYTES
}

/// The props' and agents' geometry and group 2, as their own passes bind
/// them (props.rs, agents.rs keep one; the casters here read the vertex and
/// index buffers as storage).
#[derive(Clone, Debug)]
pub struct Casters {
    pub vertices: wgpu::Buffer,
    pub indices: wgpu::Buffer,
    /// prop instances / agents
    pub instances: wgpu::Buffer,
    pub models: wgpu::Buffer,
    pub meshes: wgpu::Buffer,
    pub data_bgl: wgpu::BindGroupLayout,
    pub data_bg: wgpu::BindGroup,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug, Default)]
struct LsHeader {
    /// x city objects, y prop slots in use, z agents, w props present (1) | agents present (2)
    counts: [u32; 4],
    /// x lamp tiles, y moving tiles, z headlight tiles, w columns
    tiles: [u32; 4],
    /// columns, rows, tile texels, tiles
    grid: [f32; 4],
    /// x tan of the lamp's half angle, y lamp near, z headlight near, w 1: no light reads its map (diagnostic)
    lamp: [f32; 4],
    /// x tan of the headlights' half width, y tan up, z tan down
    head: [f32; 4],
    /// x active pairs. Zero during the early update, before prop publication.
    grove: [u32; 4],
}

#[repr(C)]
struct LsParams {
    header: LsHeader,
    draws: [[u32; 8]; grove::MAX_SLOTS],
}

/// What the light shadows did, for the logs, the bench and the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LightShadowStats {
    pub layout: Option<Layout>,
    pub bytes: u64,
    /// Actual installed lamp-prop record slice (zero without an atlas).
    pub lamp_props_capacity: u32,
    /// Frames the passes ran, and frames they were skipped with an option on (no light lit).
    pub frames: u64,
    pub skipped: u64,
    /// (`--idle-lamp-maps-rest`) frames in which a depth pass with its option on was left out.
    pub rested: u64,
    /// The last frame's word for [the lamps' pass, the headlights']: "rest", or why it was not
    /// (`lamp_maps_rest::why`; "switch-off", "no-lights": no pass ran at all).
    pub rest_why: [&'static str; 2],
    /// Main-view submission only. Draw counts and winners are GPU-owned.
    pub selection_encoded: bool,
    pub depth_passes: [bool; 2],
    pub maps_read: bool,
    pub agent_slots: u32,
    pub parked_changed_bounds: u32,
    pub parked_history_reset: bool,
}

/// One frame's selection as the GPU left it (`LightShadowGpu::readback`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Selection {
    /// Tiles drawn this frame: lamp group, headlights.
    pub lamp_redraws: u32,
    pub head_redraws: u32,
    /// New lamp maps this frame, lamps selected, all new lamp maps since the start, frames.
    pub new_maps: u32,
    pub selected: u32,
    pub new_total: u32,
    pub frames: u32,
    /// The selected lamps: their luminaire's position bits and the tile shading reads (u32::MAX: none yet).
    pub lamps: Vec<([u32; 3], u32)>,
    /// The lamp tiles' keys (position bits) and whether each holds a map.
    pub tiles: Vec<([u32; 3], bool)>,
    /// The six caster lists' records (count, triangles).
    pub lists: Vec<(u32, u32)>,
    /// Current grove records and triangles after frustum culling, in
    /// moving lamp maps and headlight maps respectively.
    pub grove_lists: [(u32, u32); 2],
    /// Vehicle candidates and the vehicles chosen for headlight maps.
    pub candidates: u32,
    pub vehicles: u32,
    /// The frame's lights that read a map: street lamps, headlamps.
    pub lamps_shadowed: u32,
    pub headlamps_shadowed: u32,
}

/// The constants the lookup (light_shadow_use.wgsl) is compiled with, and
/// the file; `on` false compiles the city's light shadow test out (the far
/// layer's variant).
pub fn use_wgsl(on: bool) -> String {
    let (c, k) = crate::sky::led_params();
    format!(
        "\n// generated by light_shadow.rs use_wgsl\nconst LS_SHADER: bool = {on};\nconst LS_DEPTH_BIAS_M: f32 = {DEPTH_BIAS_M:.6};\nconst LS_NORMAL_OFFSET_TEXELS: f32 = {NORMAL_OFFSET_TEXELS:.6};\nconst LS_NORMAL_OFFSET_FLAT_TEXELS: f32 = {NORMAL_OFFSET_FLAT_TEXELS:.6};\nconst LS_PCF_TEXELS: f32 = {PCF_TEXELS:.6};\nconst LS_RIM_FADE: f32 = {RIM_FADE:.6};\nconst LS_LED_RGB: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\nconst LS_LED_KEY: vec3<f32> = vec3<f32>({:.6}, {:.6}, {:.6});\nconst LS_LED_KEY_TOLERANCE: f32 = {:.6};\n{}",
        c[0],
        c[1],
        c[2],
        k[0],
        k[1],
        k[2],
        k[3],
        crate::wgsl!("light_shadow_use.wgsl")
    )
}

/// The constants both of this module's shaders are compiled with.
fn constants_wgsl(records: RecordLayout) -> String {
    let lamp_props = records.lamp_props;
    format!(
        "\n// generated by light_shadow.rs\nconst LS_MAX_LAMPS: u32 = {MAX_LAMPS}u;\nconst LS_MAX_HEADS: u32 = {MAX_HEADLIGHTS}u;\nconst LS_NEW_MAPS: u32 = {NEW_MAPS_PER_FRAME}u;\nconst LS_LAMP_REDRAWS: u32 = {LAMP_REDRAWS}u;\nconst LS_REDRAWS: u32 = {REDRAWS}u;\nconst LS_PLANES: u32 = {}u;\nconst LS_HEAD_LAMPS: u32 = {}u;\nconst LS_REC_CAP: u32 = {REC_CAP}u;\nconst LS_LAMP_PROPS_CAP: u32 = {lamp_props}u;\nconst LS_LISTS: u32 = {LISTS}u;\nconst LS_GROVE_SLOTS: u32 = {GROVE_SLOTS}u;\nconst LS_GROVE_CAP: u32 = {GROVE_CAP}u;\nconst LS_LIST_WORDS: u32 = {LIST_WORDS}u;\nconst LS_CAND_WORD: u32 = {CAND_WORD}u;\nconst LS_CAND_CAP: u32 = {CAND_CAP}u;\nconst LS_FRAME_CAP: u32 = {}u;\nconst LS_CLUSTER_CAP: u32 = {}u;\nconst LS_PROP_LOD: u32 = {PROP_LOD}u;\nconst LS_VEHICLE_LOD: u32 = {VEHICLE_LOD}u;\nconst LS_PERSON_LOD: u32 = {PERSON_LOD}u;\nconst LS_TILE_PX: f32 = {TILE_PX}.0;\n",
        REDRAWS * 6,
        MAX_HEADLIGHTS * 2,
        crate::sky::FRAME_LIGHT_CAP,
        crate::sky::CLUSTER_CAP,
    ) + r#"
fn ls_record_base(list: u32) -> u32 {
    let extra = select(0u, LS_LAMP_PROPS_CAP - LS_REC_CAP, list > 1u);
    return min(list, LS_LISTS) * LS_REC_CAP
        + (max(list, LS_LISTS) - LS_LISTS) * LS_GROVE_CAP + extra;
}

fn ls_record_cap(list: u32) -> u32 {
    if (list == 1u) { return LS_LAMP_PROPS_CAP; }
    return select(LS_REC_CAP, LS_GROVE_CAP, list >= LS_LISTS);
}
"#
}

/// The compute passes' WGSL (sky_common.wgsl, the sea, the constants, light_shadow.wgsl).
pub fn compute_source() -> String {
    compute_source_for(RecordLayout::LEGACY)
}

fn compute_source_for(records: RecordLayout) -> String {
    compute_source_for_beams(records, crate::lamp_beams::on())
}

fn compute_source_for_beams(records: RecordLayout, car_beams: bool) -> String {
    use crate::lamp_beams::{AUTO, BROKEN_SHIFT, DRIVEN, HIGH, HIGH_REACH_M, LOW, LOW_REACH_M};
    let mode = DRIVEN | LOW | HIGH | AUTO;
    let beams = format!(r#"
{lamp_flags}
const LS_CAR_BEAMS: bool = {car_beams};
const LS_HEAD_MODE: u32 = {mode}u;
const LS_DRIVEN: u32 = {DRIVEN}u;
const LS_HIGH: u32 = {HIGH}u;
const LS_BROKEN_SHIFT: u32 = {BROKEN_SHIFT}u;
const LS_LOW_REACH: f32 = {LOW_REACH_M:?};
const LS_HIGH_REACH: f32 = {HIGH_REACH_M:?};
"#, lamp_flags = crate::wgsl!("lamp_flags.wgsl"));
    format!("{}\n{}\n{}\n{}\n{}\n{}", crate::wgsl!("sky_common.wgsl"), crate::sky::sea_wgsl(), constants_wgsl(records), crate::shop_lights::wgsl() + &crate::sky::lamp_bounce_wgsl() + &crate::sky::night_kinds_wgsl(), beams, crate::wgsl!("light_shadow.wgsl"))
}

/// The depth passes' WGSL for one kind of caster: "clear" / "city" (the
/// common part), "props" (+ props_types.wgsl), "agents" (+ agents_types.wgsl,
/// agents_common.wgsl). `clip`: the device has clip distances (each
/// triangle clipped to its tile; else the fragments outside it are discarded,
/// which costs the fragments of a triangle that reaches far past it).
pub fn draw_source(kind: &str, clip: bool) -> String {
    let out = format!(
        "struct LsOut {{\n    @builtin(position) clip: vec4<f32>,\n{}    @location(0) lin: f32,\n    @location(1) @interpolate(flat) cell: vec4<f32>,\n    @location(2) uv: vec2<f32>,\n    @location(3) @interpolate(flat) mat: vec2<u32>,\n}};\n// what the fragment stage takes (no clip distances)\nstruct LsIn {{\n    @builtin(position) clip: vec4<f32>,\n    @location(0) lin: f32,\n    @location(1) @interpolate(flat) cell: vec4<f32>,\n    @location(2) uv: vec2<f32>,\n    @location(3) @interpolate(flat) mat: vec2<u32>,\n}};\nfn ls_clip_to_tile(o: ptr<function, LsOut>, d: vec4<f32>) {{\n{}}}\n",
        if clip { "    @builtin(clip_distances) sides: array<f32, 4>,\n" } else { "" },
        if clip { "    (*o).sides = array<f32, 4>(d.x, d.y, d.z, d.w);\n" } else { "" }
    );
    let common = format!("{}\n{out}\n{}", constants_wgsl(RecordLayout::LEGACY), crate::wgsl!("light_shadow_draw.wgsl"));
    let body = match kind {
        "props" => format!("{}\n{}\n{}", crate::props::pr_types_src(), common, crate::wgsl!("light_shadow_props.wgsl")),
        "agents" => format!("{}\n{}\n{}\n{}", crate::wgsl!("agents_types.wgsl"), crate::wgsl!("agents_common.wgsl"), common, crate::wgsl!("light_shadow_agents.wgsl")),
        _ => common,
    };
    if clip { format!("enable clip_distances;\n{body}") } else { body }
}

// One retained map may cover several parked cars. Compare the actual uploads
// by value, independent of streaming order, against the last atlas selection
// (not the last upload, which may have happened with every lamp switched off).
type ParkedKey = [u32; 16];

#[derive(Default)]
struct ParkedRoster {
    current: Vec<ParkedKey>,
    applied: Vec<ParkedKey>,
    known: bool,
    applied_unknown: bool,
    changes: Vec<[u32; 4]>,
}

pub(crate) struct ParkedCasters {
    active: std::sync::atomic::AtomicBool,
    bounds: Vec<Option<([f32; 3], f32)>>,
    roster: Mutex<ParkedRoster>,
}

impl ParkedCasters {
    pub(crate) fn new(models: &[eo_agents::GpuModel], active: bool) -> Self {
        Self {
            active: active.into(),
            bounds: models.iter().map(|m| (m.class == eo_agents::CLASS_VEHICLE).then_some((m.center, m.radius))).collect(),
            roster: Mutex::default(),
        }
    }

    fn set_active(&self, active: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.active.load(Relaxed) != active {
            *self.roster.lock().unwrap() = ParkedRoster::default();
            self.active.store(active, Relaxed);
        }
    }

    pub(crate) fn upload(&self, agents: &[eo_agents::GpuAgent]) {
        if !self.active.load(std::sync::atomic::Ordering::Relaxed) { return; }
        let mut roster = self.roster.lock().unwrap();
        roster.known = true;
        roster.current.clear();
        for a in agents {
            // Same as ls_cull_agents. The crowd uses the parked bit for
            // physiology, so only a vehicle can enter a retained lamp map.
            let parked = (a.flags & crate::agents::FLAG_PARKED != 0 && a.speed.abs() < 0.1)
                || (a.flags == 2 && a.speed == 0.0 && a.anim == 0.0);
            if parked && self.bounds.get(a.model as usize).is_some_and(Option::is_some) {
                roster.current.push(bytemuck::cast(*a));
            }
        }
        roster.current.sort_unstable();
        roster.current.dedup();
    }

    fn sphere(&self, key: ParkedKey) -> [u32; 4] {
        use glam::Vec3;
        let a: eo_agents::GpuAgent = bytemuck::cast(key);
        let (center, radius) = self.bounds[a.model as usize].unwrap();
        let v = Vec3::from_array(center) * a.scale;
        let q = Vec3::new(a.rot[0], a.rot[1], a.rot[2]);
        let t = 2.0 * q.cross(v);
        let c = Vec3::from_array(a.pos) + (v + a.rot[3] * t + q.cross(t));
        // Conservative at side planes even with a different FMA rounding
        // between this transform and ls_rotate on the GPU.
        let r = radius * a.scale.abs();
        let guard = 16.0 * f32::EPSILON * (c.abs().max_element() + r + 1.0);
        [c.x, c.y, c.z, r + guard].map(f32::to_bits)
    }

    fn changes<T>(&self, live: bool, consume: impl FnOnce(&[[u32; 4]]) -> T) -> T {
        use std::cmp::Ordering;
        let mut guard = self.roster.lock().unwrap();
        let ParkedRoster { current, applied, known, applied_unknown, changes } = &mut *guard;
        let current = if live { current.as_slice() } else { &[] };
        let unknown = live && !*known;
        if unknown == *applied_unknown && current == applied.as_slice() {
            return consume(&[]);
        }

        // Reuse the caster list's storage before the culls overwrite it.
        // Row zero holds the count, then at most two full agent rosters.
        const { assert!((2 * crate::agents::AGENT_CAPACITY as u64 + 1) * 16 <= RECORD_BYTES); }
        changes.clear();
        changes.push([0; 4]);
        if unknown != *applied_unknown {
            // Live activation with agents uploaded while lamp maps were off.
            // Do not reuse untracked depth across a change of roster owner.
            changes[0][0] = u32::MAX;
        } else {
            let (mut old, mut new) = (applied.iter().peekable(), current.iter().peekable());
            while let (Some(a), Some(b)) = (old.peek(), new.peek()) {
                match a.cmp(b) {
                    Ordering::Less => changes.push(self.sphere(*old.next().unwrap())),
                    Ordering::Greater => changes.push(self.sphere(*new.next().unwrap())),
                    Ordering::Equal => { old.next(); new.next(); }
                }
            }
            changes.extend(old.chain(new).map(|&key| self.sphere(key)));
            changes[0][0] = changes.len() as u32 - 1;
        }
        *applied_unknown = unknown;
        applied.clear();
        applied.extend_from_slice(current);
        consume(changes)
    }
}

struct Gpu {
    layout: Layout,
    records: RecordLayout,
    atlas_draw: wgpu::TextureView,
    atlas_sample: wgpu::TextureView,
    params: wgpu::Buffer,
    frame: wgpu::Buffer,
    table: wgpu::Buffer,
    state: wgpu::Buffer,
    lists: wgpu::Buffer,
    args: wgpu::Buffer,
    args_bg: wgpu::BindGroup,
    order: wgpu::Buffer,
    cand: wgpu::Buffer,
    recs: wgpu::Buffer,
    compute_bgl: wgpu::BindGroupLayout,
    /// Only the original atlas path overwrites the gather's cluster lists.
    legacy_clusters: Option<[wgpu::ComputePipeline; 2]>,
    /// vehicles, select, pads, cull city, cull props, cull agents, scan, retire parked
    pipes: [wgpu::ComputePipeline; 8],
    draw_bgl: wgpu::BindGroupLayout,
    clear_bgl: wgpu::BindGroupLayout,
    clear_pipe: wgpu::RenderPipeline,
    clear_bg: wgpu::BindGroup,
    city_pipe: wgpu::RenderPipeline,
    /// per list (lamps city, props, agents, headlights city, props, agents)
    list_bgs: Vec<Option<wgpu::BindGroup>>,
    props_pipe: Option<wgpu::RenderPipeline>,
    agents_pipe: Option<wgpu::RenderPipeline>,
    /// the compute group, and whether it was made with the props' and agents' buffers.
    compute_bg: Option<(wgpu::BindGroup, bool, bool)>,
    /// Whether the city's geometry fits a storage binding (else its casters are left out).
    city_ok: bool,
    /// This frame's: props present, agents present (`update`).
    have: (bool, bool),
    grove_active: bool,
    atlas: wgpu::Texture,
}

/// (the resident lab) The lamp and headlight shadows' pipelines: the computes (vehicles, select,
/// pads, the three culls, scan; the original atlas path's rank and cluster) and the casters
/// (clear, city, props, agents: those made so far).
pub(crate) struct LabLampShadow {
    compute: [wgpu::ComputePipeline; 8],
    legacy: Option<[wgpu::ComputePipeline; 2]>,
    clear: wgpu::RenderPipeline,
    city: wgpu::RenderPipeline,
    props: Option<wgpu::RenderPipeline>,
    agents: Option<wgpu::RenderPipeline>,
}

impl LightShadowGpu {
    /// (the resident lab) The pipelines built again from the shader sources in force (None
    /// before the maps are first made).
    pub(crate) fn lab_pipes_build(&self) -> Option<LabLampShadow> {
        let g = self.gpu.lock().unwrap();
        let gpu = g.as_ref()?;
        let d = &self.device;
        let cm = crate::pipeline_threads::module(&d, Some("light_shadow.wgsl"), &compute_source_for(gpu.records));
        let again = |old: &wgpu::ComputePipeline, e: &str, groups: u32| {
            let bgls: Vec<wgpu::BindGroupLayout> = (0..groups).map(|i| old.get_bind_group_layout(i)).collect();
            let refs: Vec<Option<&wgpu::BindGroupLayout>> = bgls.iter().map(Some).collect();
            let l = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(e), bind_group_layouts: &refs, immediate_size: 0 });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(e), layout: Some(&l), module: &cm, entry_point: Some(e), compilation_options: Default::default(), cache: None })
        };
        let names = ["ls_vehicles", "ls_select", "ls_pads", "ls_cull_city", "ls_cull_props", "ls_cull_agents", "ls_scan", "ls_retire_parked"];
        let compute = std::array::from_fn(|k| again(&gpu.pipes[k], names[k], if names[k] == "ls_select" { 2 } else { 1 }));
        let legacy = gpu.legacy_clusters.as_ref().map(|[a, b]| [again(a, "ls_rank", 1), again(b, "ls_cluster", 1)]);
        let clip = d.features().contains(wgpu::Features::CLIP_DISTANCES);
        let caster = |old: &wgpu::RenderPipeline, label: &str, kind: &str, vs: &str, fs: &str| {
            let data = old.get_bind_group_layout(2);
            depth_pipeline(d, label, &draw_source(kind, clip), vs, fs, &[Some(&gpu.draw_bgl), None, Some(&data)], wgpu::CompareFunction::Less)
        };
        Some(LabLampShadow {
            compute,
            legacy,
            clear: depth_pipeline(d, "light-shadow-clear", &draw_source("clear", clip), "ls_clear_vs", "ls_clear_fs", &[Some(&gpu.clear_bgl)], wgpu::CompareFunction::Always),
            city: depth_pipeline(d, "light-shadow-city", &draw_source("city", clip), "ls_city_vs", "ls_cast_fs", &[Some(&gpu.draw_bgl)], wgpu::CompareFunction::Less),
            props: gpu.props_pipe.as_ref().map(|p| caster(p, "light-shadow-props", "props", "ls_prop_vs", "ls_prop_fs")),
            agents: gpu.agents_pipe.as_ref().map(|p| caster(p, "light-shadow-agents", "agents", "ls_agent_vs", "ls_cast_fs")),
        })
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipelines drawn with until now
    /// (`p` itself when the maps are gone).
    pub(crate) fn lab_pipes_swap(&self, p: LabLampShadow) -> LabLampShadow {
        use std::mem::replace as r;
        let mut g = self.gpu.lock().unwrap();
        let Some(gpu) = g.as_mut() else { return p };
        let keep = |slot: &mut Option<wgpu::RenderPipeline>, n: Option<wgpu::RenderPipeline>| match (n, slot.as_mut()) {
            (Some(n), Some(s)) => Some(r(s, n)),
            (n, _) => n,
        };
        LabLampShadow {
            compute: r(&mut gpu.pipes, p.compute),
            legacy: match (p.legacy, gpu.legacy_clusters.as_mut()) {
                (Some(n), Some(s)) => Some(r(s, n)),
                (n, _) => n,
            },
            clear: r(&mut gpu.clear_pipe, p.clear),
            city: r(&mut gpu.city_pipe, p.city),
            props: keep(&mut gpu.props_pipe, p.props),
            agents: keep(&mut gpu.agents_pipe, p.agents),
        }
    }
}

pub struct LightShadowGpu {
    device: wgpu::Device,
    gpu: Mutex<Option<Gpu>>,
    stats: Mutex<LightShadowStats>,
    /// Diagnostic (`set_maps_read`): the maps drawn but read by no light.
    maps_unread: std::sync::atomic::AtomicBool,
}

/// Submission can include an empty depth pass. Use the same conservative
/// light-source gates as the optional resting path, even when that switch
/// is off. Passing a gate does not establish a winning light or a texel.
fn local_shadow_sources(s: LightShadowStats, sources: [&'static str; 2]) -> [(bool, &'static str); 2] {
    std::array::from_fn(|i| {
        if !s.depth_passes[i] {
            (false, "no_depth_pass")
        } else if i == 1 && s.agent_slots == 0 {
            (false, "no_agents")
        } else if sources[i] == crate::lamp_maps_rest::REST {
            (false, "no_source")
        } else {
            (sources[i] != "no-gather", sources[i])
        }
    })
}

impl crate::Renderer {
    /// Reports the main-view atlas work actually encoded. Per-light winners
    /// and their depth remain in the explicit, untimed AtlasCandidate probe.
    pub fn local_shadow_receiver_report(&self) -> serde_json::Value {
        let s = self.light_shadow.stats();
        let layout = Layout::of(&self.look.options.lighting);
        let current = self.planet.is_none() && layout.is_some() && s.layout == layout && s.selection_encoded;
        // Query only for a diagnostics request. No extra readback or render pass.
        let sources = current.then(|| local_shadow_sources(s, self.look.sky.lamp_maps_why()));
        let reason = if self.planet.is_some() {
            Some("regional_view")
        } else if layout.is_none() {
            Some("disabled")
        } else if s.layout != layout {
            Some("pending_layout")
        } else if !s.selection_encoded {
            Some(if s.rest_why[0] == "no-lights" { "no_lights" } else { "not_ready" })
        } else if !s.maps_read {
            Some("maps_unread")
        } else if !s.depth_passes.iter().any(|&v| v) {
            Some("resting")
        } else if sources.is_some_and(|groups| groups.iter().all(|g| !g.0)) {
            Some("no_shadow_sources")
        } else {
            None
        };
        let source_gates = sources.map(|[(lamps, lamp_gate), (heads, head_gate)]| serde_json::json!({
            "lamps": {"possible": lamps, "gate": lamp_gate},
            "headlights": {"possible": heads, "gate": head_gate},
            "scope": "CPU eligibility only. Selected tiles and depth require the local_shadow_atlas probe."
        }));
        serde_json::json!({
            "scope": "main_view_atlas_submission",
            "source_gates": source_gates,
            "active": reason.is_none(),
            "fallback_reason": reason,
            "owner": "raster_depth_atlas",
            "device_ray_queries": self.light_shadow.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
            "selection_encoded": current,
            "lamp_depth_encoded": current && s.depth_passes[0],
            "headlight_depth_encoded": current && s.depth_passes[1],
            "maps_read_enabled": current && s.maps_read,
            "agent_slots": if current { s.agent_slots } else { 0 },
            "parked_changed_bounds": if current { s.parked_changed_bounds } else { 0 },
            "parked_history_reset": current && s.parked_history_reset,
            "atlas_and_buffer_bytes": s.bytes,
            "lamp_capacity": s.layout.map_or(0, |l| l.lamps),
            "moving_capacity": s.layout.map_or(0, |l| l.moving),
            "headlight_capacity": s.layout.map_or(0, |l| l.heads),
            "selection_frames": s.frames,
            "skipped_frames": s.skipped,
        })
    }
}

impl LightShadowGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        Self { device: device.clone(), gpu: Mutex::new(None), stats: Mutex::new(LightShadowStats::default()), maps_unread: std::sync::atomic::AtomicBool::new(false) }
    }

    /// Diagnostic (the capture cards' `EO_LIGHT_SHADOW_MAPS_OFF=1`): with
    /// `false` every light is drawn as with the options on (the selection,
    /// the stable clusters, the LED colour, the occlusion) but none reads its
    /// map, so a pair shows the shadows alone.
    pub fn set_maps_read(&self, on: bool) {
        self.maps_unread.store(!on, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn stats(&self) -> LightShadowStats {
        *self.stats.lock().unwrap()
    }

    /// GPU bytes held (0 until an option is first used).
    pub fn bytes(&self) -> u64 {
        self.stats.lock().unwrap().bytes
    }

    /// Before the look's update, every frame: the atlas made (or let go)
    /// for the options, bound at group 1, and this frame's parameters.
    pub(crate) fn update(&self, r: &crate::Renderer, queue: &wgpu::Queue) {
        let layout = Layout::of(&r.look.options.lighting);
        if let Some(agents) = r.agents.get() {
            agents.parked_casters.set_active(layout.is_some_and(|l| l.lamps > 0));
        }
        let mut g = self.gpu.lock().unwrap();
        if g.as_ref().map(|g| g.layout) != layout {
            *g = layout.map(|l| Gpu::new(&self.device, r, l));
            // The gather already accounts for the shared rank buffer.
            let bytes = g.as_ref().map_or(0, |gpu| {
                gpu.layout.bytes() + gpu.records.bytes() - RECORD_BYTES
                    - if gpu.legacy_clusters.is_none() { gpu.order.size() } else { 0 }
            });
            match g.as_ref() {
                Some(gpu) => {
                    r.look.set_light_shadows(Some(&gpu.atlas_sample), Some(&gpu.table));
                    let (w, h) = gpu.layout.atlas_px();
                    eprintln!(
                        "light shadows: {} lamp tiles (+{} moving), {} headlight tiles, atlas {} x {} ({} x {} of {} px), {:.1} MB",
                        gpu.layout.lamps,
                        gpu.layout.moving,
                        gpu.layout.heads,
                        w,
                        h,
                        gpu.layout.cols,
                        gpu.layout.rows,
                        TILE_PX,
                        bytes as f64 / 1e6
                    );
                }
                None => r.look.set_light_shadows(None, None),
            }
            let lamp_props_capacity = g.as_ref().map_or(0, |gpu| gpu.records.lamp_props);
            crate::cache_log::note("lamp_shadow_tiles", "atlas rebuilt", layout.map_or(0, |l| u64::from(l.lamps)));
            *self.stats.lock().unwrap() = LightShadowStats { layout, bytes, lamp_props_capacity, ..Default::default() };
        }
        let Some(gpu) = g.as_mut() else { return };
        let props = r.props.get().filter(|p| p.enabled() && p.high_water() > 0);
        let agents = r.agents.get().filter(|a| a.enabled() && a.count() > 0);
        gpu.have = (props.is_some(), agents.is_some());
        gpu.ensure_casters(&self.device, r);
        let l = gpu.layout;
        gpu.grove_active = false;
        let p = LsHeader {
            grove: [0; 4],
            counts: [if gpu.city_ok { r.object_count } else { 0 }, props.map(|p| p.high_water()).unwrap_or(0), agents.map(|a| a.count()).unwrap_or(0), props.is_some() as u32 | (agents.is_some() as u32) << 1],
            tiles: [l.lamps, l.moving, l.heads, l.cols],
            grid: [l.cols as f32, l.rows as f32, TILE_PX as f32, l.tiles() as f32],
            lamp: [LAMP_HALF_ANGLE_DEG.to_radians().tan(), LAMP_NEAR_M, HEAD_NEAR_M, if self.maps_unread.load(std::sync::atomic::Ordering::Relaxed) { 1.0 } else { 0.0 }],
            head: [HEAD_HALF_WIDTH_RAD.tan(), HEAD_UP_DEG.to_radians().tan(), HEAD_DOWN_DEG.to_radians().tan(), 0.0],
        };
        queue.write_buffer(&gpu.params, 0, bytemuck::bytes_of(&p));
    }

    /// Called after the current prop publication. The early update above
    /// always zeroes the count, including on an owner rollback or a cut.
    pub(crate) fn update_grove(&self, queue: &wgpu::Queue, grove: &grove::Runtime, sky: &crate::sky::SkyGpu) {
        let mut guard = self.gpu.lock().unwrap();
        let Some(gpu) = guard.as_mut() else { return };
        if !gpu.have.0 || (gpu.layout.heads == 0 && gpu.layout.moving == 0)
            || !sky.shadow_lights_on(gpu.layout.lamps > 0) {
            return;
        }
        let mut rows = [0u32; 4 + 8 * grove::MAX_SLOTS];
        let mut n = 0;
        grove.local_draws(|[crown, trunk], source, first, base, count| {
            let start = 4 + 8 * n;
            rows[start..start + 8].copy_from_slice(&[crown, trunk, source, 0, first, base as u32, count / 3, 0]);
            n += 1;
        });
        if n != 0 {
            rows[0] = n as u32;
            let at = std::mem::offset_of!(LsHeader, grove) as u64;
            queue.write_buffer(&gpu.params, at, bytemuck::cast_slice(&rows[..4 + 8 * n]));
            gpu.grove_active = true;
        }
    }

    /// The lamp and headlight maps for this frame: after the sky-lights pass
    /// (this frame's light list and clusters) and before the early city
    /// pass. Lamps (and the selection) are timed in `lighting::Q_LIGHT_SHADOWS`,
    /// headlights in `lighting::Q_HEADLIGHT_SHADOWS`.
    pub(crate) fn encode(&self, enc: &mut wgpu::CommandEncoder, r: &crate::Renderer, ts: Ts<'_>) {
        let o = r.look.options.lighting;
        let lamps_on = o.light_shadows > 0;
        let heads_on = o.headlight_shadows > 0;
        let off = |enc: &mut wgpu::CommandEncoder, why: &str| {
            lighting::empty_span(enc, ts, lighting::Q_LIGHT_SHADOWS, &format!("light shadows ({why})"));
            lighting::empty_span(enc, ts, lighting::Q_HEADLIGHT_SHADOWS, &format!("headlight shadows ({why})"));
        };
        let mut g = self.gpu.lock().unwrap();
        let Some(gpu) = g.as_mut() else {
            off(enc, "off");
            return;
        };
        if !r.look.sky.shadow_lights_on(lamps_on) {
            // No active sources need maps. The gather's records keep their 0.
            let mut stats = self.stats.lock().unwrap();
            stats.skipped += 1;
            stats.rest_why = ["no-lights"; 2];
            stats.selection_encoded = false;
            stats.depth_passes = [false; 2];
            stats.maps_read = false;
            stats.agent_slots = 0;
            stats.parked_changed_bounds = 0;
            stats.parked_history_reset = false;
            drop(stats);
            off(enc, "no lights");
            return;
        }
        let Some((cbg, _, _)) = gpu.compute_bg.as_ref() else {
            let mut stats = self.stats.lock().unwrap();
            stats.selection_encoded = false;
            stats.rest_why = ["not-ready"; 2];
            off(enc, "not ready");
            return;
        };
        let l = gpu.layout;
        // (`--idle-lamp-maps-rest`) a group no light can be in this frame draws nothing: its
        // depth pass is left out. The compute pass runs as always.
        let why = if crate::lamp_maps_rest::wanted() { r.look.sky.lamp_maps_why() } else { ["switch-off"; 2] };
        let drawn = [lamps_on && why[0] != crate::lamp_maps_rest::REST, heads_on && why[1] != crate::lamp_maps_rest::REST];
        {
            let mut stats = self.stats.lock().unwrap();
            stats.rest_why = [if lamps_on { why[0] } else { "option-off" }, if heads_on { why[1] } else { "option-off" }];
            stats.rested += u64::from(drawn != [lamps_on, heads_on]);
        }
        let mut parked_delta = 0;
        let agents = r.agents.get().filter(|_| gpu.have.1).map(|a| a.count()).unwrap_or(0);
        enc.clear_buffer(&gpu.lists, 0, None);
        // the selection and the culls: the lamps' slot (the headlights' when only they are on).
        let first = if lamps_on { lighting::Q_LIGHT_SHADOWS } else { lighting::Q_HEADLIGHT_SHADOWS };
        if !lamps_on {
            lighting::empty_span(enc, ts, lighting::Q_LIGHT_SHADOWS, "light shadows (off)");
        }
        {
            // the span's end is the compute pass's where the depth pass that writes it rests
            let rests = if lamps_on { !drawn[0] } else { !drawn[1] };
            let tw = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + first), end_of_pass_write_index: rests.then_some(b + first + 1) });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light shadows (select, cull)"), timestamp_writes: tw });
            pass.set_bind_group(0, cbg, &[]);
            let lights = crate::sky::FRAME_LIGHT_CAP.div_ceil(64);
            if let Some([rank, cluster]) = &gpu.legacy_clusters {
                pass.set_pipeline(rank);
                pass.dispatch_workgroups(lights, 1, 1);
                pass.set_pipeline(cluster);
                pass.dispatch_workgroups(crate::sky::CLUSTERS.iter().product::<u32>(), 1, 1);
            }
            if l.lamps > 0 && let Some(agents) = r.agents.get() {
                agents.parked_casters.changes(gpu.have.1, |rows| {
                    if !rows.is_empty() {
                        parked_delta = rows[0][0];
                        r.queue.write_buffer(&gpu.recs, 0, bytemuck::cast_slice(rows));
                        pass.set_pipeline(&gpu.pipes[7]);
                        pass.dispatch_workgroups(l.lamps.div_ceil(64), 1, 1);
                    }
                });
            }
            if l.heads > 0 && agents > 0 {
                pass.set_pipeline(&gpu.pipes[0]);
                pass.dispatch_workgroups(agents.div_ceil(64), 1, 1);
            }
            pass.set_pipeline(&gpu.pipes[1]);
            pass.set_bind_group(1, &gpu.args_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&gpu.pipes[2]);
            pass.dispatch_workgroups(lights, 1, 1);
            for (k, p) in gpu.pipes[3..6].iter().enumerate() {
                pass.set_pipeline(p);
                pass.dispatch_workgroups_indirect(&gpu.args, 16 * k as u64);
            }
            pass.set_pipeline(&gpu.pipes[6]);
            pass.dispatch_workgroups(if gpu.grove_active { ALL_LISTS } else { LISTS }, 1, 1);
        }
        for (group, on, slot) in [(0u32, lamps_on, lighting::Q_LIGHT_SHADOWS), (1, heads_on, lighting::Q_HEADLIGHT_SHADOWS)] {
            if !on {
                if group == 1 {
                    lighting::empty_span(enc, ts, slot, "headlight shadows (off)");
                }
                continue;
            }
            if !drawn[group as usize] {
                if group == 1 && lamps_on {
                    lighting::empty_span(enc, ts, slot, "headlight shadows (resting)");
                }
                continue;
            }
            let tw = ts.map(|(q, b)| wgpu::RenderPassTimestampWrites {
                query_set: q,
                beginning_of_pass_write_index: (group == 1 && lamps_on).then_some(b + slot),
                end_of_pass_write_index: Some(b + slot + 1),
            });
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if group == 0 { "light shadows (lamps)" } else { "light shadows (headlights)" }),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &gpu.atlas_draw, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
                timestamp_writes: tw,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            // the tiles drawn this frame cleared to the far plane
            pass.set_pipeline(&gpu.clear_pipe);
            pass.set_bind_group(0, &gpu.clear_bg, &[]);
            let redraws = if group == 0 { 0..LAMP_REDRAWS } else { LAMP_REDRAWS..REDRAWS };
            pass.draw(0..6, redraws);
            for (k, pipe) in [Some(&gpu.city_pipe), gpu.props_pipe.as_ref(), gpu.agents_pipe.as_ref()].into_iter().enumerate() {
                let list = group * 3 + k as u32;
                let (Some(pipe), Some(bg)) = (pipe, gpu.list_bgs[list as usize].as_ref()) else { continue };
                if k == 1 && !gpu.have.0 || k == 2 && !gpu.have.1 {
                    continue;
                }
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                if k == 1 {
                    pass.set_bind_group(2, &r.props.get().unwrap().casters.data_bg, &[]);
                } else if k == 2 {
                    pass.set_bind_group(2, &r.agents.get().unwrap().casters.data_bg, &[]);
                }
                pass.draw_indirect(&gpu.lists, (list * LIST_WORDS) as u64 * 4 + 16);
            }
            if gpu.grove_active && (group != 0 || l.moving != 0) {
                let list = LISTS + group;
                // Same prop arena, wind and material shader. The placement
                // address space belongs to the grove, not street props.
                let grove = r.props.get().unwrap().local_shadow_grove().unwrap();
                pass.set_pipeline(gpu.props_pipe.as_ref().unwrap());
                pass.set_bind_group(0, gpu.list_bgs[list as usize].as_ref().unwrap(), &[]);
                pass.set_bind_group(2, grove.local_data(), &[]);
                pass.draw_indirect(&gpu.lists, (list * LIST_WORDS) as u64 * 4 + 16);
            }
        }
        let mut stats = self.stats.lock().unwrap();
        stats.frames += 1;
        stats.selection_encoded = true;
        stats.depth_passes = drawn;
        stats.maps_read = !self.maps_unread.load(std::sync::atomic::Ordering::Relaxed);
        stats.agent_slots = agents;
        stats.parked_history_reset = parked_delta == u32::MAX;
        stats.parked_changed_bounds = if stats.parked_history_reset { 0 } else { parked_delta };
    }

    /// The selection as the GPU last left it (tests and diagnostics; waits for the GPU).
    pub fn readback(&self, ctx: &crate::GpuContext) -> Option<Selection> {
        let g = self.gpu.lock().unwrap();
        let gpu = g.as_ref()?;
        let read = |b: &wgpu::Buffer, size: u64| -> Option<Vec<u32>> {
            let s = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("light-shadow-read"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(b, 0, &s, 0, size);
            ctx.queue.submit([enc.finish()]);
            crate::read_mapped(ctx, &s).ok().map(|v| bytemuck::pod_collect_to_vec(&v))
        };
        let f = read(&gpu.frame, frame_rows() * 16)?;
        let st = read(&gpu.state, MAX_LAMPS as u64 * 16)?;
        let li = read(&gpu.lists, LISTS_WORDS as u64 * 4)?;
        let sel_at = (2 + REDRAWS + REDRAWS * 6) as usize * 4;
        let selected = f[3];
        Some(Selection {
            lamp_redraws: f[0],
            head_redraws: f[1],
            new_maps: f[2],
            selected,
            new_total: f[4],
            frames: f[5],
            vehicles: f[6],
            candidates: f[7],
            lamps: (0..selected as usize).map(|s| ([f[sel_at + s * 4], f[sel_at + s * 4 + 1], f[sel_at + s * 4 + 2]], f[sel_at + s * 4 + 3])).collect(),
            tiles: (0..gpu.layout.lamps as usize).map(|t| ([st[t * 4], st[t * 4 + 1], st[t * 4 + 2]], st[t * 4 + 3] == 1)).collect(),
            lists: (0..LISTS as usize).map(|k| (li[k * LIST_WORDS as usize], li[k * LIST_WORDS as usize + 1])).collect(),
            grove_lists: std::array::from_fn(|i| {
                let w = (LISTS as usize + i) * LIST_WORDS as usize;
                (li[w], li[w + 1])
            }),
            lamps_shadowed: li[CAND_WORD as usize + 1],
            headlamps_shadowed: li[CAND_WORD as usize + 2],
        })
    }

    /// The atlas as last drawn: width, height and its depths (16 bits, row
    /// by row; 1 the far plane). Waits for the GPU (diagnostics: the capture
    /// cards' `EO_LIGHT_SHADOW_ATLAS`).
    pub fn atlas_readback(&self, ctx: &crate::GpuContext) -> Option<(u32, u32, Vec<u16>)> {
        let g = self.gpu.lock().unwrap();
        let gpu = g.as_ref()?;
        let (w, h) = gpu.layout.atlas_px();
        let row = (w * 2).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let b = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("light-shadow-atlas-read"), size: row as u64 * h as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &gpu.atlas, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::DepthOnly },
            wgpu::TexelCopyBufferInfo { buffer: &b, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        ctx.queue.submit([enc.finish()]);
        let raw = crate::read_mapped(ctx, &b).ok()?;
        Some((w, h, raw.chunks(row as usize).flat_map(|r| bytemuck::pod_collect_to_vec::<u8, u16>(&r[..(w * 2) as usize])).collect()))
    }

    /// The frame's lights in atlas selection order, from the gather or `ls_rank`: each one's
    /// position, kind and spare word (tests: the order of the lights
    /// themselves, whatever slots the gather's appends gave them).
    pub fn order_readback(&self, ctx: &crate::GpuContext, sky: &crate::sky::SkyGpu) -> Option<Vec<([f32; 3], u32, f32)>> {
        let g = self.gpu.lock().unwrap();
        let gpu = g.as_ref()?;
        let cap = crate::sky::FRAME_LIGHT_CAP as u64;
        let s = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("light-shadow-order-read"), size: cap * 4 + 16 + cap * 64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&gpu.order, 0, &s, 0, cap * 4);
        enc.copy_buffer_to_buffer(&sky.counter, 0, &s, cap * 4, 16);
        enc.copy_buffer_to_buffer(&sky.frame_lights, 0, &s, cap * 4 + 16, cap * 64);
        ctx.queue.submit([enc.finish()]);
        let w: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &s).ok()?);
        let n = (w[cap as usize] as usize).min(cap as usize);
        let lights = &w[cap as usize + 4..];
        Some(w[..n].iter().map(|&i| {
            let l = &lights[i as usize * 16..i as usize * 16 + 16];
            ([f32::from_bits(l[0]), f32::from_bits(l[1]), f32::from_bits(l[2])], l[13], f32::from_bits(l[15]))
        }).collect())
    }
}

/// Instrument only the winning still, once the image read completed. No
/// extra bindings, counters or writes in the lighting or caster pipelines.
fn atlas_probe_source(records: RecordLayout) -> String {
    constants_wgsl(records) + r#"
@group(0) @binding(0) var atlas: texture_depth_2d;
@group(0) @binding(1) var<storage, read> chart: array<vec4f>;
@group(0) @binding(2) var<storage, read> lists: array<u32>;
@group(0) @binding(3) var<storage, read> records: array<u32>;
@group(0) @binding(4) var<storage, read_write> result: array<atomic<u32>>;
// The same LtParams prefix and unclamped gather counter as ls_select.
struct ProbeLights { counts: vec4u, scale: vec4f }
@group(0) @binding(5) var<uniform> gather: ProbeLights;
@group(0) @binding(6) var<storage, read> light_count: array<u32>;
// Only the winning-still probe sees these. Read the same frame descriptor
// and the same 64-byte instances as ls_select, never a later CPU ordering.
@group(0) @binding(7) var<storage, read> selections: array<vec4u>;
@group(0) @binding(8) var<storage, read> instances: array<vec4u>;
@group(0) @binding(9) var<storage, read_write> selected_agents: array<u32>;

// 64 groups of 64 lanes per tile. Count every non-clear texel, record
// extrema and a position-sensitive checksum for fixed-view repeat tests.
// In the first eight rows also total the current indirect records by
// destination tile. Unwritten record tails never supply evidence.
@compute @workgroup_size(64)
fn atlas_probe(@builtin(global_invocation_id) id: vec3u) {
    let tile = id.y;
    if (tile == 0u && id.x < min(selections[0].y, LS_MAX_HEADS)) {
        let draw = selections[2u + LS_LAMP_REDRAWS + id.x];
        let first = 17u * id.x;
        if (draw.y == 2u && draw.z < arrayLength(&instances) / 4u) {
            selected_agents[first] = draw.z + 1u;
            for (var j = 0u; j < 16u; j++) {
                selected_agents[first + 1u + j] = instances[4u * draw.z + j / 4u][j % 4u];
            }
        }
    }
    if (tile == 0u && id.x == 0u) {
        let tail = arrayLength(&result) - 2u;
        atomicStore(&result[tail], light_count[0]);
        atomicStore(&result[tail + 1u], bitcast<u32>(gather.scale.w));
    }
    let stride = 4096u;
    if (tile < LS_LISTS + 2u) {
        let list = tile;
        let cap = ls_record_cap(list);
        let first = ls_record_base(list);
        let k = select(list % 3u, 3u, list >= LS_LISTS);
        for (var i = id.x; i < min(lists[list * LS_LIST_WORDS], cap); i += stride) {
            let r = (first + i) * 8u;
            let p = records[r] * 12u + 4u + 2u * k;
            atomicAdd(&result[p], 1u);
            atomicAdd(&result[p + 1u], records[r + 2u]);
            // ls_cull_agents writes one record per slot and redraw. Only
            // an explicit live ownership check supplies the extra space.
            let base = LS_MAX_HEADS * 17u;
            if (k == 2u && arrayLength(&selected_agents) > base) {
                let slot = records[r + 4u] & 0x0fffffffu;
                let at = base + (i + select(0u, LS_REC_CAP, list == 5u)) * 18u;
                if (slot < arrayLength(&instances) / 4u) {
                    selected_agents[at] = records[r];
                    selected_agents[at + 1u] = slot + 1u;
                    for (var j = 0u; j < 16u; j++) {
                        selected_agents[at + 2u + j] = instances[4u * slot + j / 4u][j % 4u];
                    }
                }
            }
        }
    }
    let grid = vec4u(chart[0]);
    if (tile >= grid.w || chart[5u + 5u * tile].z < 0.5) {
        return;
    }
    let origin = vec2u(tile % grid.x, tile / grid.x) * grid.z;
    var n = 0u;
    var lo = 65535u;
    var hi = 0u;
    var checksum = 0u;
    for (var i = id.x; i < grid.z * grid.z; i += stride) {
        let xy = origin + vec2u(i % grid.z, i / grid.z);
        let z = u32(round(65535.0 * textureLoad(atlas, vec2i(xy), 0)));
        if (z == 65535u) { continue; }
        n += 1u;
        lo = min(lo, z);
        hi = max(hi, z);
        checksum += (i * 2654435761u + 1u) * (65535u - z);
    }
    if (n > 0u) {
        let p = tile * 12u;
        atomicAdd(&result[p], n);
        atomicMax(&result[p + 1u], 65535u - lo);
        atomicMax(&result[p + 2u], hi);
        atomicAdd(&result[p + 3u], checksum);
    }
}
"#
}

const HEAD_WORDS: usize = 1 + size_of::<eo_agents::GpuAgent>() / 4;
const _: () = assert!(HEAD_WORDS == 17);
const CASTER_WORDS: usize = 1 + HEAD_WORDS;
const CASTER_LIST_WORDS: usize = REC_CAP as usize * CASTER_WORDS;

/// One submitted agent draw. Its tile's depth combines all casters.
/// Match these temporary bytes to the accepted upload before naming a source.
pub struct AtlasCaster {
    pub tile: u32,
    pub slot: u32,
    pub agent: eo_agents::GpuAgent,
}

fn atlas_probe(
    ctx: &crate::GpuContext, gpu: &Gpu, sky: &crate::sky::SkyGpu, instances: &wgpu::Buffer,
    include_casters: bool,
) -> anyhow::Result<(Vec<u32>, Vec<u32>, Option<f64>)> {
    use wgpu::BufferUsages as U;
    let d = &ctx.device;
    let label = Some("saved local shadow tiles");
    let clock = ctx.timestamps.then(|| d.create_query_set(&wgpu::QuerySetDescriptor { label, ty: wgpu::QueryType::Timestamp, count: 2 }));
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label, source: wgpu::ShaderSource::Wgsl(atlas_probe_source(gpu.records).into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label, layout: None, module: &module, entry_point: Some("atlas_probe"),
        compilation_options: Default::default(), cache: None,
    });
    let buf = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
        label, size, usage, mapped_at_creation: false,
    });
    let bins = buf(gpu.layout.tiles() as u64 * 48 + 8, U::STORAGE | U::COPY_SRC);
    // Inspect the same winners as ls_select. Both tails may hold old data.
    let instance_words = MAX_HEADLIGHTS as usize * HEAD_WORDS
        + if include_casters { 2 * CASTER_LIST_WORDS } else { 0 };
    let heads = buf((instance_words * 4) as u64, U::STORAGE | U::COPY_SRC);
    let inputs = [&gpu.frame, &gpu.lists, &gpu.table, &bins, &gpu.cand, &gpu.order, &heads];
    let size = inputs.iter().map(|b| b.size()).sum::<u64>();
    let read = buf(size, U::COPY_DST | U::MAP_READ);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label, layout: &pipe.get_bind_group_layout(0), entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&gpu.atlas_draw) },
            wgpu::BindGroupEntry { binding: 1, resource: gpu.table.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: gpu.lists.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: gpu.recs.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: bins.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: sky.lt_params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: sky.counter.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: gpu.frame.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: instances.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: heads.as_entire_binding() },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let timestamp_writes = crate::lighting::compute_writes(clock.as_ref().map(|q| (q, 0)), 0);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label, timestamp_writes });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(64, gpu.layout.tiles().max(ALL_LISTS), 1);
    }
    let mut pos = 0;
    for b in inputs {
        enc.copy_buffer_to_buffer(b, 0, &read, pos, b.size());
        pos += b.size();
    }
    ctx.queue.submit([enc.finish()]);
    let mut data: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &read)?);
    let selected = data.split_off(data.len() - instance_words);
    let took = clock.map(|q| span_ms(ctx, &q)).transpose()?;
    Ok((data, selected, took))
}

/// The time between the two stamps of `clock`, whose commands the GPU has ended: Metal gives
/// no counters to a command buffer that writes them.
fn span_ms(ctx: &crate::GpuContext, clock: &wgpu::QuerySet) -> anyhow::Result<f64> {
    use wgpu::BufferUsages as U;
    let buf = |usage| ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("pass span"), size: 16, usage, mapped_at_creation: false });
    let (resolved, read) = (buf(U::QUERY_RESOLVE | U::COPY_SRC), buf(U::COPY_DST | U::MAP_READ));
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.resolve_query_set(clock, 0..2, &resolved, 0);
    enc.copy_buffer_to_buffer(&resolved, 0, &read, 0, 16);
    ctx.queue.submit([enc.finish()]);
    let ticks: Vec<u64> = bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &read)?);
    Ok(ticks[1].saturating_sub(ticks[0]) as f64 * ctx.queue.get_timestamp_period() as f64 / 1e6)
}

/// Counters bracket one still draw. A retained map from a previous night
/// or a city visited before a regional cut is never a measurement.
pub struct AtlasCandidate<'a> {
    renderer: &'a crate::Renderer,
    index: usize,
    before: LightShadowStats,
}

fn atlas_skip(before: LightShadowStats, after: LightShadowStats, regional: bool) -> Option<&'static str> {
    if regional {
        Some("regional_view")
    } else if after.layout.is_none() {
        Some("disabled")
    } else if before.layout != after.layout {
        Some("layout_changed")
    } else if after.frames == before.frames && after.skipped.checked_sub(before.skipped) == Some(1) {
        Some("no_shadow_sources")
    } else if after.frames.checked_sub(before.frames) != Some(1) || after.skipped != before.skipped {
        Some("unpaired_pass")
    } else {
        None
    }
}

/// A requested live frame can process a settings event between drawing and
/// presentation. Hold the table identity without borrowing the whole renderer.
/// A replaced atlas cannot stand in for the one bound to that draw.
pub struct LiveAtlasCandidate {
    index: usize,
    before: LightShadowStats,
    table: Option<wgpu::Buffer>,
}

impl LiveAtlasCandidate {
    pub fn begin(renderer: &crate::Renderer, index: usize) -> Self {
        let shadow = &renderer.light_shadow;
        let guard = shadow.gpu.lock().unwrap();
        Self { index, before: shadow.stats(), table: guard.as_ref().map(|gpu| gpu.table.clone()) }
    }

    /// Consume once, after the requested offscreen image drains the queue.
    pub fn read(self, renderer: &crate::Renderer, ctx: &crate::GpuContext, saved: usize)
        -> anyhow::Result<serde_json::Value>
    {
        AtlasCandidate { renderer, index: self.index, before: self.before }
            .read_scoped(ctx, saved, Some(&self.table), None)
    }

    /// For an explicitly requested native frame only. One read of the
    /// same atlas and indirect records as the ordinary winning-frame probe.
    pub fn read_with_casters(self, renderer: &crate::Renderer, ctx: &crate::GpuContext, saved: usize)
        -> anyhow::Result<(serde_json::Value, Vec<AtlasCaster>)>
    {
        let mut casters = Vec::new();
        let report = AtlasCandidate { renderer, index: self.index, before: self.before }
            .read_scoped(ctx, saved, Some(&self.table), Some(&mut casters))?;
        Ok((report, casters))
    }
}

impl<'a> AtlasCandidate<'a> {
    pub fn begin(renderer: &'a crate::Renderer, index: usize) -> Self {
        Self { renderer, index, before: renderer.light_shadow.stats() }
    }

    /// After the saved image drains the queue, still under its GPU lease.
    pub fn read(self, ctx: &crate::GpuContext, saved: usize) -> anyhow::Result<serde_json::Value> {
        self.read_scoped(ctx, saved, None, None)
    }

    fn read_scoped(self, ctx: &crate::GpuContext, saved: usize, live: Option<&Option<wgpu::Buffer>>,
        casters: Option<&mut Vec<AtlasCaster>>) -> anyhow::Result<serde_json::Value>
    {
        use anyhow::ensure;
        ensure!(self.index == saved, "local atlas candidate {} for saved frame {saved}", self.index);
        let shadow = &self.renderer.light_shadow;
        let guard = shadow.gpu.lock().unwrap();
        let after = shadow.stats();
        if let Some(status) = atlas_skip(self.before, after, self.renderer.planet_scene().is_some()) {
            return Ok(serde_json::json!({"frame": saved, "status": status}));
        }
        let gpu = guard.as_ref().ok_or_else(|| anyhow::anyhow!("missing local atlas"))?;
        ensure!(Some(gpu.layout) == after.layout, "local atlas layout changed");
        if let Some(table) = live {
            ensure!(table.as_ref() == Some(&gpu.table), "local atlas replaced before readback");
        }
        let agents = self.renderer.agents.get().map(|a| a.sky_buffers());
        // Without agents the shader selects zero vehicles. A read-only
        // placeholder keeps the probe layout valid for lamp-only scenes.
        let (instances, _, count) = agents.unwrap_or((&gpu.table, &gpu.table, 0));
        let (data, selected, took) = atlas_probe(ctx, gpu, &self.renderer.look.sky, instances, casters.is_some())?;
        let (lights, clusters) = self.renderer.look.sky.lights_readback(ctx)?;
        let maps_enabled = !shadow.maps_unread.load(std::sync::atomic::Ordering::Relaxed);
        let mut report = atlas_report(gpu.layout, gpu.records, after.frames as u32, &data, &lights, &clusters, maps_enabled)?;
        let (winners, rows) = selected.split_at(MAX_HEADLIGHTS as usize * HEAD_WORDS);
        attach_winning_agents(&mut report, winners, count)?;
        if let Some(out) = casters {
            *out = checked_casters(&report, rows, count)?;
        }
        report["frame"] = saved.into();
        report["readback_ms"] = took.into();
        report["city_geometry_bound"] = gpu.city_ok.into();
        report["grove_descriptors_live"] = gpu.grove_active.into();
        Ok(report)
    }
}

/// Cross-check the per-tile counts already measured by the independent
/// draw bins. An absent row, duplicate or descriptor from another list
/// cannot stand in for the same number of submitted records.
fn checked_casters(report: &serde_json::Value, rows: &[u32], count: u32) -> anyhow::Result<Vec<AtlasCaster>> {
    use anyhow::ensure;
    let tiles = report["tiles"].as_array().ok_or_else(|| anyhow::anyhow!("missing local tiles"))?;
    ensure!(rows.len() == 2 * CASTER_LIST_WORDS, "invalid caster readback length");
    let mut seen = std::collections::HashSet::new();
    let mut records = std::collections::BTreeMap::new();
    let mut out = Vec::new();
    for (index, key) in ["lamp_agents", "headlight_agents"].iter().enumerate() {
        let n = report["commands"][*key]["records"].as_u64()
            .filter(|n| *n <= u64::from(REC_CAP)).ok_or_else(|| anyhow::anyhow!("invalid {key} count"))?;
        let start = index * CASTER_LIST_WORDS;
        let (used, unused) = rows[start..start + CASTER_LIST_WORDS].split_at(n as usize * CASTER_WORDS);
        ensure!(unused.iter().all(|&v| v == 0), "unexpected {key} row");
        for words in used.chunks_exact(CASTER_WORDS) {
            let tile = words[0];
            let slot = words[1].checked_sub(1).filter(|&s| s < count)
                .ok_or_else(|| anyhow::anyhow!("missing current {key} instance"))?;
            ensure!(seen.insert((tile, slot)), "duplicate local caster");
            *records.entry((tile, index == 1)).or_insert(0u64) += 1;
            out.push(AtlasCaster { tile, slot, agent: bytemuck::pod_read_unaligned(bytemuck::cast_slice(&words[2..])) });
        }
    }
    for t in tiles {
        let id = t["tile"].as_u64().ok_or_else(|| anyhow::anyhow!("missing local tile id"))? as u32;
        let n = records.remove(&(id, t["class"] == "headlight")).unwrap_or_default();
        ensure!(n == t["redraw_casters"]["agents"]["records"].as_u64().unwrap_or_default(),
            "local caster count mismatch at tile {id}");
    }
    ensure!(records.is_empty(), "caster on invalid map");
    out.sort_unstable_by_key(|c| (c.tile, c.slot));
    Ok(out)
}

/// Join only the verified winners to the captured instance rows, in rank order.
/// The probe output is fresh zero-initialised storage. A written tail signals
/// a descriptor mismatch even if a shorter prefix happens to agree.
fn attach_winning_agents(report: &mut serde_json::Value, selected: &[u32], count: u32) -> anyhow::Result<()> {
    use anyhow::ensure;
    let winners = report["selected_vehicles"].as_u64();
    let pairs = report["headlamp_pairs"].as_array_mut()
        .ok_or_else(|| anyhow::anyhow!("missing headlamp winners"))?;
    ensure!(selected.len() == MAX_HEADLIGHTS as usize * HEAD_WORDS
        && pairs.len() <= MAX_HEADLIGHTS as usize && winners == Some(pairs.len() as u64),
        "inconsistent headlamp probe length");
    let (used, tail) = selected.split_at(pairs.len() * HEAD_WORDS);
    ensure!(tail.iter().all(|&word| word == 0), "unexpected headlamp descriptor");
    for (i, (pair, words)) in pairs.iter().zip(used.chunks_exact(HEAD_WORDS)).enumerate() {
        let slot = words[0].checked_sub(1).filter(|&s| s < count);
        ensure!(slot.is_some() && pair["vehicle"].as_u64() == slot.map(u64::from),
            "headlamp pair {i} has no matching live GPU instance");
    }
    for (pair, words) in pairs.iter_mut().zip(used.chunks_exact(HEAD_WORDS)) {
        pair["agent_words"] = serde_json::json!(&words[1..]);
    }
    Ok(())
}

const PROBE_SOURCE_WORDS: usize = (2 + 2 * CAND_CAP + crate::sky::FRAME_LIGHT_CAP) as usize;

fn atlas_report(
    l: Layout, records: RecordLayout, expected: u32, data: &[u32], lights: &[crate::sky::GpuLight], clusters: &[Vec<u32>],
    maps_enabled: bool,
) -> anyhow::Result<serde_json::Value> {
    use anyhow::ensure;
    use glam::Vec3;
    use serde_json::json;
    const CLASSES: [&str; 4] = ["city", "props", "agents", "grove"];
    let n = l.tiles() as usize;
    let f_words = frame_rows() as usize * 4;
    let t_words = table_rows() as usize * 4;
    ensure!(data.len() == f_words + LISTS_WORDS as usize + t_words + 12 * n + PROBE_SOURCE_WORDS,
        "truncated local atlas");
    let (f, data) = data.split_at(f_words);
    let (lists, data) = data.split_at(LISTS_WORDS as usize);
    let (table, data) = data.split_at(t_words);
    let (bins, data) = data.split_at(12 * n);
    let (gather, data) = data.split_at(2);
    let (cand, order) = data.split_at(2 * CAND_CAP as usize);
    let raw = gather[0];
    let head_range = f32::from_bits(gather[1]);
    ensure!(raw.min(crate::sky::FRAME_LIGHT_CAP) as usize == lights.len(), "gather count changed");
    ensure!(head_range.is_finite() && head_range > 0., "invalid headlight range");
    ensure!(f[5] == expected, "stale local atlas, GPU {} vs submitted {expected}", f[5]);
    ensure!(f[0] <= LAMP_REDRAWS && f[1] <= l.heads && f[3] <= l.lamps, "invalid local selection");
    let c = CAND_WORD as usize;
    ensure!(f[6] == f[1] && f[7] == lists[c].min(CAND_CAP) && f[1] == f[7].min(l.heads),
        "inconsistent headlight counts");
    // Each ls_vehicles invocation contributes at most one agent. The
    // atomic insertion order is arbitrary, even at equal distance.
    let mut vehicles = Vec::with_capacity(f[7] as usize);
    let mut agents = std::collections::HashSet::new();
    for row in cand[..2 * f[7] as usize].chunks_exact(2) {
        let d2 = f32::from_bits(row[0]);
        ensure!(d2.is_finite() && !d2.is_sign_negative() && agents.insert(row[1]),
            "invalid headlight candidate");
        vehicles.push((row[0], row[1]));
    }
    vehicles.sort_unstable(); // ls_pair_less: squared distance bits, then agent index
    let xyz = |p: &[u32]| [p[0], p[1], p[2]].map(f32::from_bits);
    let chart: Vec<f32> = table.iter().copied().map(f32::from_bits).collect();
    ensure!(chart[..4] == [l.cols as f32, l.rows as f32, TILE_PX as f32, n as f32], "atlas extent mismatch");
    let sel = (2 + REDRAWS + REDRAWS * 6) as usize * 4;
    // A moving map overrides shading for a selected lamp. Its static
    // cache entry must still be present, even with no light assigned.
    let lamps = &f[sel..sel + f[3] as usize * 4];
    let mut selected = Vec::new();
    let mut mapped = 0;
    for (s, p) in lamps.chunks_exact(4).enumerate() {
        let id = (p[3] != u32::MAX).then_some(p[3]);
        ensure!(xyz(p).iter().all(|v| v.is_finite())
            && lamps[..s*4].chunks_exact(4).all(|q| q[..3] != p[..3]), "invalid lamp head");
        if let Some(i) = id {
            if mapped < l.moving {
                ensure!(i == l.lamps + mapped, "wrong moving lamp selection");
            } else {
                ensure!(i < l.lamps, "invalid static lamp selection");
            }
            ensure!(chart[22 + 20 * i as usize] == 1., "missing selected lamp map");
            mapped += 1;
        }
        selected.push(json!({"head_m": xyz(p), "selected_tile": id}));
    }
    ensure!(f[2] <= NEW_MAPS_PER_FRAME && f[0] == f[2] + mapped.min(l.moving),
        "inconsistent lamp redraw count");
    let mut beams = Vec::new();
    let heads = sel + MAX_LAMPS as usize * 4;
    let pairs = &f[heads..heads + f[1] as usize * 8];
    for (i, pair) in pairs.chunks_exact(8).enumerate() {
        let tile = l.lamps + l.moving + i as u32;
        ensure!([pair[3], pair[7]] == [(tile as f32).to_bits(); 2], "wrong headlamp pair");
        beams.push(json!({"tile":tile, "positions_m":[xyz(pair), xyz(&pair[4..])]}));
    }
    let mut redraws = vec![None; n];
    for r in (0..f[0]).chain(LAMP_REDRAWS..LAMP_REDRAWS + f[1]) {
        let rd = &f[8 + 4 * r as usize..];
        let id = rd[0] as usize;
        ensure!(id < n && redraws[id].is_none(), "duplicate or invalid local redraw");
        let mode = if rd[0] < l.lamps { 0 } else if rd[0] < l.lamps + l.moving { 1 } else { 2 };
        ensure!(rd[1] == mode && (mode == 2) == (r >= LAMP_REDRAWS)
            && (mode == 0) == (r < f[2]), "wrong local redraw class");
        if mode == 2 {
            let h = r - LAMP_REDRAWS;
            ensure!(rd[0] == l.lamps + l.moving + h && rd[2] == vehicles[h as usize].1,
                "wrong vehicle map at rank {h}");
        }
        redraws[id] = Some(rd[2]);
    }

    // A quarter fraction on a road pool belongs to the gather. Match
    // visibility's integer tile selection, including duplicate emitters.
    let mut members = vec![Vec::new(); n];
    let mut linked = vec![0usize; n];
    let mut cluster_hits = vec![0usize; lights.len()];
    for &id in clusters.iter().flatten() {
        ensure!((id as usize) < lights.len(), "unknown clustered light");
        cluster_hits[id as usize] += 1;
    }
    let mut assigned = [0u32; 2];
    let mut lamp_far = Vec::with_capacity(selected.len());
    let mut beam_matches = vec![0usize; beams.len()];
    let mut seen = vec![false; lights.len()];
    ensure!(lights.len() <= order.len(), "truncated light ranking");
    for &index in &order[..lights.len()] {
        let i = index as usize;
        ensure!(i < lights.len() && !seen[i], "invalid light ranking");
        seen[i] = true;
        let light = &lights[i];
        // Match ls_head_of and ls_pads, including their first-pair rule.
        let mut beam_side = None;
        let slot = if light.kind == 1 {
            pairs.chunks_exact(4).position(|p| {
                Vec3::from_array(xyz(p)).distance(Vec3::from_array(light.pos)) < 1e-3
            }).map(|h| {
                beam_matches[h / 2] += 1;
                beam_side = Some(h % 2);
                l.lamps + l.moving + (h / 2) as u32
            })
        } else if matches!(light.kind, 0 | 3 | 11) && light.intensity > 0. {
            let mut head = light.pos;
            if light.kind == 3 && light.size > 0. { head[1] -= light.size; }
            // Reconstruct the first L distinct eligible heads in GPU rank order.
            // Duplicates share the first emitter's reach, even with pads disabled.
            let key = head.map(f32::to_bits);
            let rank = lamp_far.len();
            let mut found = lamps[..4 * rank].chunks_exact(4).position(|p| p[..3] == key);
            if found.is_none() && rank < l.lamps as usize {
                ensure!(rank < selected.len() && lamps[4 * rank..4 * rank + 3] == key,
                    "missing or out-of-order lamp at rank {rank}");
                let lift = if light.kind == 3 { light.size } else { 0. };
                lamp_far.push((light.range + lift).max(LAMP_NEAR_M + 1.));
                found = Some(rank);
            }
            found.and_then(|s| {
                let id = lamps[s * 4 + 3];
                (id != u32::MAX).then_some(id)
            })
        } else {
            None
        };
        let expected_pad = if maps_enabled { slot.map_or(-1., |id| (id + 1) as f32) } else { -1. };
        // (`storey_lamps.rs`) an interior practical without a map holds the height it stops at.
        let storey = slot.is_none() && matches!(light.kind, crate::shop_lights::SHOP_LIGHT_KIND | crate::interior_volumes::INTERIOR_SHADOW_LIGHT_KIND) && light.pad < -500. && crate::storey_lamps::active()
            && (-200. ..light.pos[1]).contains(&(light.pad + crate::storey_lamps::PAD_BASE));
        ensure!(storey || light.pad == expected_pad
            || (matches!(light.kind, 0 | 3) && light.pad == expected_pad + 0.25),
            "local light {i} at {:?} has pad {} for selected tile {slot:?}", light.pos, light.pad);
        if light.pad < 1. { continue; }
        let id = light.pad as usize - 1;
        assigned[(light.kind == 1) as usize] += 1;
        linked[id] += usize::from(cluster_hits[i] != 0);
        let kind = match light.kind {
            0 => "fallback_lamp", 1 => "low_beam", 3 => "prop_lamp", _ => "interior_practical",
        };
        members[id].push(json!({"kind":light.kind, "type":kind, "source_m":light.pos, "range_m":light.range,
            "beam_index_in_pair":beam_side, "cluster_memberships":cluster_hits[i]}));
    }
    ensure!(lamp_far.len() == selected.len(), "selected lamp missing from gathered lights");
    // Candidate culling is independent of gather capacity and cluster
    // assignment. An allocated headlight map can have no linked beam.
    let first_head = (l.lamps + l.moving) as usize;
    for (h, pair) in beams.iter_mut().enumerate() {
        let id = first_head + h;
        pair["vehicle"] = vehicles[h].1.into();
        pair["gathered_beams"] = beam_matches[h].into();
        pair["assigned_beams"] = members[id].len().into();
        pair["clustered_assignments"] = linked[id].into();
    }
    let mut cached_heads = vec![false; selected.len()];
    ensure!(assigned == [lists[c + 1], lists[c + 2]], "local light slots changed after selection");
    let mut tiles = Vec::new();
    let mut with_depth = 0;
    let mut linked_with_depth = 0;
    let mut summed = [[0u32; 2]; ALL_LISTS as usize];
    for id in 0..n {
        let t = &chart[4 + 20 * id..][..20];
        let b = &bins[id * 12..][..12];
        let redraw = redraws[id];
        if t[18] != 1. {
            ensure!(redraw.is_none() && members[id].is_empty() && b == [0; 12], "invalid tile in use");
            // -1 reserves the same lamp key under a current moving map.
            // Validate its owner and range, but never report usable depth.
            if t[18] != -1. { continue; }
        }
        let beam = id >= (l.lamps + l.moving) as usize;
        let cached = id < l.lamps as usize;
        ensure!(cached || redraw.is_some(), "dynamic tile retained without a redraw");
        let (near, far) = (t[16], t[17]);
        ensure!(t.iter().all(|v| v.is_finite()) && far > near && near > 0., "invalid local frustum");
        let count = b[0];
        ensure!(count <= TILE_PX * TILE_PX && b[1] <= 65535 && b[2] < 65535, "invalid depth count");
        let z = |x: u32| near + x as f32 / 65535. * (far - near);
        let depths = (count > 0).then(|| [z(65535 - b[1]), z(b[2])]);
        if count != 0 {
            with_depth += 1;
            if linked[id] > 0 { linked_with_depth += 1; }
        }
        let mut casters = json!({});
        for (k, class) in CLASSES.iter().enumerate() {
            let words = [b[4 + 2 * k], b[5 + 2 * k]];
            let list = if k == 3 { LISTS as usize + beam as usize } else { k + 3 * beam as usize };
            ensure!(redraw.is_some() || words == [0, 0], "caster on cached tile");
            ensure!(k != 3 || !cached || words == [0, 0], "grove list on static lamp");
            for (out, x) in summed[list].iter_mut().zip(words) { *out += x; }
            if words[0] > 0 {
                casters[*class] = json!({"records":words[0], "triangles":words[1]});
            }
        }
        if redraw.is_some() {
            ensure!(count == 0 || b[4..].iter().any(|&v| v != 0), "depth on empty redraw");
        }
        // The world-to-view rows are orthonormal. Invert the translation
        // for the physical lamp head or midpoint between a pair of beams.
        let origin: [f32; 3] = std::array::from_fn(|j| -(t[j]*t[3] + t[4+j]*t[7] + t[8+j]*t[11]));
        if beam {
            ensure!(near == HEAD_NEAR_M && far == head_range.max(HEAD_NEAR_M + 1.),
                "stale headlight interval at tile {id}: {near}..{far}");
            let h = id - first_head;
            let p = &pairs[8 * h..];
            let mid = 0.5 * (Vec3::from_array(xyz(p)) + Vec3::from_array(xyz(&p[4..])));
            // The two float32 matrix products lose precision at city-scale coordinates.
            let tolerance = 1e-3 + 16. * f32::EPSILON * mid.length();
            ensure!(Vec3::from_array(origin).distance(mid) <= tolerance, "wrong headlamp origin {id}");
        } else {
            let s = lamps.chunks_exact(4).position(|p| xyz(p) == origin && p[3] != u32::MAX)
                .ok_or_else(|| anyhow::anyhow!("tile {id} has no mapped lamp at {origin:?}"))?;
            let shade = lamps[s * 4 + 3];
            ensure!(shade == id as u32 || (cached && shade >= l.lamps), "wrong lamp origin {id}");
            ensure!(near == LAMP_NEAR_M && far == lamp_far[s],
                "stale lamp reach at tile {id}: {near}..{far}, expected far {:?}", lamp_far[s]);
            if cached {
                ensure!(!cached_heads[s], "duplicate static lamp map");
                cached_heads[s] = true;
                if t[18] == -1. {
                    ensure!(shade >= l.lamps && shade < l.lamps + l.moving && redraws[shade as usize].is_some(),
                        "reserved lamp without a current moving map");
                    selected[s]["pending_static_tile"] = id.into();
                    continue;
                }
                selected[s]["static_tile"] = id.into();
            }
        }
        tiles.push(json!({
            "tile": id, "class": if cached { "lamp" } else if beam { "headlight" } else { "moving_lamp" },
            "origin_m":origin, "axis":&t[8..11], "near_far_m":[near, far], "projection":&t[12..16],
            "vehicle": if beam { redraw } else { None }, "redrawn":redraw.is_some(),
            "slot_assignments":members[id], "clustered_assignments":linked[id],
            "redraw_casters":casters, "nonclear_texels":count, "axial_depth_m":depths, "depth_checksum":b[3],
        }));
    }
    ensure!(cached_heads.iter().filter(|v| **v).count() == mapped as usize, "missing static lamp map");
    let mut commands = json!({});
    for (i, totals) in summed.iter().enumerate() {
        let args = &lists[i * LIST_WORDS as usize..];
        let cap = records.cap(i as u32);
        ensure!(totals == &[args[0].min(cap), args[1]] && args[4] == args[1] * 3
            && (args[4] == 0 || args[5] == 1), "unmatched local caster list {i}");
        let key = ["lamp_city", "lamp_props", "lamp_agents", "headlight_city", "headlight_props",
            "headlight_agents", "moving_lamp_grove", "headlight_grove"][i];
        commands[key] = json!({"records":totals[0], "capacity":cap, "demand":args[0], "overflow":args[0].saturating_sub(cap),
            "triangles":totals[1], "indirect_vertices":args[4]});
    }
    Ok(json!({
        "status":"measured", "atlas_sequence":f[5], "atlas_px":l.atlas_px(), "tile_px":TILE_PX,
        "gather":{"raw":raw, "stored":lights.len(), "capacity":crate::sky::FRAME_LIGHT_CAP,
            "saturated":raw >= crate::sky::FRAME_LIGHT_CAP, "overflow":raw - lights.len() as u32},
        "headlight_range_m":head_range,
        "vehicles_without_gathered_beams":beam_matches.iter().filter(|m| **m == 0).count(),
        "vehicles_without_assigned_beams":members[first_head..].iter().take(beams.len()).filter(|m| m.is_empty()).count(),
        "vehicles_without_clustered_assignments":linked[first_head..].iter().take(beams.len()).filter(|m| **m == 0).count(),
        "map_assignments_enabled":maps_enabled, "mapped_lamps":mapped,
        "selected_lamp_count":f[3], "selected_lamps":selected, "headlight_candidates":f[7],
        "headlight_candidate_overflow":lists[c] - f[7],
        "selected_vehicles":f[1], "headlamp_pairs":beams,
        "lamp_redraws":f[0], "new_lamp_maps":f[2], "headlight_redraws":f[1],
        "lamp_assignments":assigned[0], "headlamp_assignments":assigned[1],
        "valid_tiles":tiles.len(), "assigned_tiles":members.iter().filter(|m| !m.is_empty()).count(),
        "tiles_with_depth":with_depth, "clustered_tiles_with_depth":linked_with_depth,
        "commands":commands, "tiles":tiles,
        "scope":"Records are pre-raster. Depth combines all casters. Cluster membership does not establish a pixel lookup."
    }))
}

impl Gpu {
    fn new(d: &wgpu::Device, r: &crate::Renderer, layout: Layout) -> Gpu {
        use wgpu::BufferUsages as U;
        let (w, h) = layout.atlas_px();
        let atlas = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("light-shadow-atlas"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let atlas_draw = atlas.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), ..Default::default() });
        let atlas_sample = atlas.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let buf = |label: &str, size: u64, usage: wgpu::BufferUsages| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let params = buf("light-shadow-params", std::mem::size_of::<LsParams>() as u64, U::UNIFORM | U::COPY_DST);
        let frame = buf("light-shadow-frame", frame_rows() * 16, U::STORAGE | U::COPY_SRC);
        let table = buf("light-shadow-table", table_rows() * 16, U::STORAGE | U::COPY_SRC);
        // the lamp tiles' keys: zero (none held) at the start.
        let state = buf("light-shadow-state", MAX_LAMPS as u64 * 16, U::STORAGE | U::COPY_SRC);
        let lists = buf("light-shadow-lists", LISTS_WORDS as u64 * 4, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        let args = buf("light-shadow-dispatch", ARGS_WORDS as u64 * 4, U::STORAGE | U::INDIRECT);
        // Both rankings give every eligible luminaire (kinds 0, 3 and 11)
        // the same distance and tie breaks. Selection still tests every
        // candidate, independent of the 32 entries a shading cluster keeps.
        let shared_order = r.look.sky.shadow_order();
        let order = shared_order.cloned().unwrap_or_else(|| buf("light-shadow-order", crate::sky::FRAME_LIGHT_CAP as u64 * 4, U::STORAGE | U::COPY_SRC));
        let cand = buf("light-shadow-candidates", CAND_CAP as u64 * 8, U::STORAGE | U::COPY_SRC);
        let requested = lamp_props_capacity_requested(crate::rt_gi::process_args());
        let records = RecordLayout::choose(requested, layout.lamps, &d.limits());
        if requested && layout.lamps > 0 && records == RecordLayout::LEGACY {
            eprintln!("light-shadow lamp prop capacity unavailable at this device's storage buffer limits");
        }
        let recs = buf("light-shadow-records", records.bytes(), U::STORAGE | U::COPY_DST);

        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let cs = wgpu::ShaderStages::COMPUTE;
        let compute_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light-shadow-compute-bgl"),
            entries: &[
                entry(0, cs, ubuf),
                entry(1, cs, ubuf),
                entry(2, cs, ubuf),
                entry(3, cs, sbuf(false)),
                entry(4, cs, sbuf(true)),
                entry(5, cs, sbuf(false)),
                entry(6, cs, sbuf(false)),
                entry(7, cs, sbuf(false)),
                entry(8, cs, sbuf(false)),
                entry(9, cs, sbuf(false)),
                entry(10, cs, sbuf(false)),
                entry(11, cs, sbuf(false)),
                entry(12, cs, sbuf(false)),
                entry(13, cs, sbuf(true)),
                entry(14, cs, sbuf(true)),
                entry(15, cs, sbuf(true)),
                entry(16, cs, sbuf(true)),
                entry(17, cs, sbuf(true)),
                entry(18, cs, sbuf(true)),
                entry(19, cs, sbuf(true)),
                entry(20, cs, sbuf(true)),
            ],
        });
        let args_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("light-shadow-dispatch-bgl"), entries: &[entry(0, cs, sbuf(false))] });
        let args_bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("light-shadow-dispatch-bg"), layout: &args_bgl, entries: &[wgpu::BindGroupEntry { binding: 0, resource: args.as_entire_binding() }] });
        let cm = crate::pipeline_threads::module(&d, Some("light_shadow.wgsl"), &compute_source_for(records));
        let cl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("light-shadow-compute"), bind_group_layouts: &[Some(&compute_bgl)], immediate_size: 0 });
        // ls_select alone writes the culls' dispatch arguments (group 1).
        let sl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("light-shadow-select"), bind_group_layouts: &[Some(&compute_bgl), Some(&args_bgl)], immediate_size: 0 });
        let pipeline = |e: &str| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(e), layout: Some(if e == "ls_select" { &sl } else { &cl }),
            module: &cm, entry_point: Some(e), compilation_options: Default::default(), cache: None,
        });
        let legacy_clusters = shared_order.is_none().then(|| ["ls_rank", "ls_cluster"].map(pipeline));
        let pipes = ["ls_vehicles", "ls_select", "ls_pads", "ls_cull_city", "ls_cull_props", "ls_cull_agents", "ls_scan", "ls_retire_parked"].map(pipeline);

        let vs = wgpu::ShaderStages::VERTEX;
        let clip = d.features().contains(wgpu::Features::CLIP_DISTANCES);
        let draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light-shadow-draw-bgl"),
            entries: &[entry(0, vs, sbuf(true)), entry(1, vs, sbuf(true)), entry(2, vs, sbuf(true)), entry(3, vs, sbuf(true)), entry(4, vs, sbuf(true))],
        });
        let clear_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("light-shadow-clear-bgl"), entries: &[entry(0, vs, sbuf(true)), entry(5, vs, sbuf(true))] });
        let clear_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light-shadow-clear-bg"),
            layout: &clear_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: table.as_entire_binding() }, wgpu::BindGroupEntry { binding: 5, resource: frame.as_entire_binding() }],
        });
        let clear_pipe = depth_pipeline(d, "light-shadow-clear", &draw_source("clear", clip), "ls_clear_vs", "ls_clear_fs", &[Some(&clear_bgl)], wgpu::CompareFunction::Always);
        let city_pipe = depth_pipeline(d, "light-shadow-city", &draw_source("city", clip), "ls_city_vs", "ls_cast_fs", &[Some(&draw_bgl)], wgpu::CompareFunction::Less);
        let limit = d.limits().max_storage_buffer_binding_size as u64;
        let city_ok = r.vertex_buf.size() <= limit && r.index_buf.size() <= limit;
        if !city_ok {
            eprintln!("light shadows: the city's geometry ({} + {} B) is over a storage binding ({limit} B): its casters are left out", r.vertex_buf.size(), r.index_buf.size());
        }
        let mut gpu = Gpu {
            layout,
            records,
            atlas_draw,
            atlas_sample,
            params,
            frame,
            table,
            state,
            lists,
            args,
            args_bg,
            order,
            cand,
            recs,
            compute_bgl,
            legacy_clusters,
            pipes,
            draw_bgl,
            clear_bgl,
            clear_pipe,
            clear_bg,
            city_pipe,
            list_bgs: vec![None; ALL_LISTS as usize],
            grove_active: false,
            props_pipe: None,
            agents_pipe: None,
            compute_bg: None,
            city_ok,
            have: (false, false),
            atlas,
        };
        if city_ok {
            for list in [0, 3] {
                gpu.list_bgs[list] = Some(gpu.list_bg(d, list as u32, &r.vertex_buf, &r.index_buf));
            }
        }
        let _ = &gpu.clear_bgl;
        gpu
    }

    /// The draw group of list `list`: the table, its block, its records, the geometry.
    fn list_bg(&self, d: &wgpu::Device, list: u32, vertices: &wgpu::Buffer, indices: &wgpu::Buffer) -> wgpu::BindGroup {
        fn range(b: &wgpu::Buffer, offset: u64, size: u64) -> wgpu::BindingResource<'_> {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset, size: std::num::NonZeroU64::new(size) })
        }
        let (first, cap) = (self.records.base(list), self.records.cap(list));
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light-shadow-list-bg"),
            layout: &self.draw_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.table.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: range(&self.lists, (list * LIST_WORDS) as u64 * 4, LIST_WORDS as u64 * 4) },
                wgpu::BindGroupEntry { binding: 2, resource: range(&self.recs, first as u64 * 32, cap as u64 * 32) },
                wgpu::BindGroupEntry { binding: 3, resource: vertices.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: indices.as_entire_binding() },
            ],
        })
    }

    /// The props' and agents' pipelines and groups once they exist, and the
    /// compute group with whichever of them are present (dummies otherwise).
    fn ensure_casters(&mut self, d: &wgpu::Device, r: &crate::Renderer) {
        let props = r.props.get().map(|p| &p.casters);
        let agents = r.agents.get().map(|a| &a.casters);
        let clip = d.features().contains(wgpu::Features::CLIP_DISTANCES);
        if let (Some(c), None) = (props, &self.props_pipe) {
            self.props_pipe = Some(depth_pipeline(d, "light-shadow-props", &draw_source("props", clip), "ls_prop_vs", "ls_prop_fs", &[Some(&self.draw_bgl), None, Some(&c.data_bgl)], wgpu::CompareFunction::Less));
            for list in [1, 4, LISTS as usize, LISTS as usize + 1] {
                self.list_bgs[list] = Some(self.list_bg(d, list as u32, &c.vertices, &c.indices));
            }
        }
        if let (Some(c), None) = (agents, &self.agents_pipe) {
            // (`--car-damage`) the lamps' shadows follow the dents (agents_dents.rs)
            let dents = r.agents.get().is_some_and(|a| a.dents_on());
            self.agents_pipe = Some(depth_pipeline(d, "light-shadow-agents", &crate::agents_dents::splice_if(draw_source("agents", clip), dents), "ls_agent_vs", "ls_cast_fs", &[Some(&self.draw_bgl), None, Some(&c.data_bgl)], wgpu::CompareFunction::Less));
            for list in [2, 5] {
                self.list_bgs[list] = Some(self.list_bg(d, list as u32, &c.vertices, &c.indices));
            }
        }
        let want = (props.is_some(), agents.is_some());
        if self.compute_bg.as_ref().is_some_and(|(_, p, a)| (*p, *a) == want) {
            return;
        }
        let dummy = d.create_buffer(&wgpu::BufferDescriptor { label: Some("light-shadow-dummy"), size: 256, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false });
        let sky = &r.look.sky;
        fn b(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
        }
        let (pi, pm, pme) = props.map(|c| (&c.instances, &c.models, &c.meshes)).unwrap_or((&dummy, &dummy, &dummy));
        let (ai, am, ame) = agents.map(|c| (&c.instances, &c.models, &c.meshes)).unwrap_or((&dummy, &dummy, &dummy));
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light-shadow-compute-bg"),
            layout: &self.compute_bgl,
            entries: &[
                b(0, &sky.uniform),
                b(1, &sky.lt_params),
                b(2, &self.params),
                b(3, &sky.frame_lights),
                b(4, &sky.counter),
                b(5, &sky.clusters),
                b(6, &self.order),
                b(7, &self.state),
                b(8, &self.frame),
                b(9, &self.table),
                b(10, &self.cand),
                b(11, &self.lists),
                b(12, &self.recs),
                b(13, &r.object_buf),
                b(14, &r.group_buf),
                b(15, pi),
                b(16, pm),
                b(17, pme),
                b(18, ai),
                b(19, am),
                b(20, ame),
            ],
        });
        crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
        self.compute_bg = Some((bg, want.0, want.1));
    }
}

/// A depth-only pipeline into the atlas (no colour target; the fragment
/// stage writes the linear depth, or the far plane for a clear).
fn depth_pipeline(d: &wgpu::Device, label: &str, src: &str, vs: &str, fs: &str, groups: &[Option<&wgpu::BindGroupLayout>], compare: wgpu::CompareFunction) -> wgpu::RenderPipeline {
    let module = crate::pipeline_threads::module(&d, Some(label), &src);
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: groups, immediate_size: 0 });
    let bias = if compare == wgpu::CompareFunction::Less {
        wgpu::DepthBiasState { constant: 1, slope_scale: crate::look::SLOPE_BIAS_SCALE, clamp: crate::look::SLOPE_BIAS_CLAMP }
    } else {
        Default::default()
    };
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState { format: FORMAT, depth_write_enabled: Some(true), depth_compare: Some(compare), stencil: Default::default(), bias }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(fs), compilation_options: Default::default(), targets: &[] }),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    mod grove_depth;

    fn validate(label: &str, src: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{label}: {e:?}"));
        module
    }

    #[test]
    fn source_lighting_cluster_bound() {
        use crate::look::{ShaderFeatures, sf_select, with_shader_features};
        use crate::sky;
        assert_eq!((sky::CLUSTER_CAP, sky::FRAME_LIGHT_CAP), (64, 1024));
        for source_lighting in [false, true] {
            for photoreal in [false, true] {
                let f = ShaderFeatures { source_lighting, photoreal, garage_lights: photoreal, ..ShaderFeatures::NONE };
                with_shader_features(f, || {
                    let src = format!("{}\n{}\nconst LT_TILE_M: f32 = {:.1};\n{}{}",
                        crate::wgsl!("sky_common.wgsl"), sky::sea_wgsl(), eo_street::STREET_TILE_M,
                        crate::shop_lights::wgsl() + &sky::cine_lamps_wgsl(false) + &sky::night_photometry_wgsl()
                            + &sky::lamp_bounce_wgsl() + &sky::lamp_units_wgsl(),
                        sf_select(crate::wgsl!("sky_lights.wgsl")));
                    let m = validate("light cell selection", &src);
                    assert!(m.entry_points.iter().any(|e| e.name == "lights_cluster" && e.workgroup_size == [64, 1, 1]));
                    assert_eq!(m.functions.iter().any(|(_, f)| f.name.as_deref() == Some("lt_cell_trim")), source_lighting);
                    // A whole-vector bitcast of a storage vec3 validates in
                    // WGSL but fails when Metal lays the position out packed.
                    #[cfg(target_os = "macos")]
                    {
                        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                            .validate(&m).unwrap();
                        let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                        let msl = naga::back::msl::write_string(&m, &info, &opts, &Default::default()).unwrap().0;
                        assert!(msl.contains("lights_cluster"));
                        for line in msl.lines() {
                            assert!(!(line.contains("as_type<metal::uint3>(") && line.contains(".pos)")),
                                "invalid cast of a packed lamp position: {line}");
                        }
                    }
                });
            }
        }

        // Independent receiver at the left edge of cell (8, 4, 7). The
        // old shrunken sphere excludes a grazing light that reaches it.
        let p = glam::Vec3::new(0.04, 8., -4.);
        let bulb = glam::Vec3::new(-3.86, 8.35, -4.);
        assert!(p.distance(bulb) < 4. && (p - bulb).normalize().dot(-glam::Vec3::Y) > -0.33);
        assert!(-bulb.x > 0.88 * 4.);
        // For the away-facing bank even the cell corner nearest the beam
        // is behind the -0.33 cutoff. Its entire range is a safe bound.
        let z0 = 0.5 * 600_f32.powf(7. / 24.);
        let z1 = 0.5 * 600_f32.powf(8. / 24.);
        let y0 = 8. - z1 * (26_f32.to_radians()).tan() / 9.;
        assert!(-0.6 * (y0 - 8.2) + 0.8 * (1.05 - z0) < -0.33 * 4.);
    }

    // Unoccluded irradiance on a fixed horizontal receiver from actual GPU
    // records, before AO, shadowing, BRDF or camera response. These are
    // downward X-tubes without the supermarket diffuser or station override.
    fn tube_irradiance(l: &crate::sky::GpuLight) -> f64 {
        use glam::DVec3;
        assert!(matches!(l.kind, 4 | 11) && l.cos_outer < 0.);
        let d = DVec3::from_array(l.pos.map(f64::from)) - DVec3::new(0.1, 8., -4.);
        let r2 = d.length_squared();
        let wi = d.normalize();
        let ca = -wi.dot(DVec3::from_array(l.dir.map(f64::from)));
        let u = ((ca - f64::from(l.cos_outer)) / f64::from(l.cos_inner - l.cos_outer)).clamp(0., 1.);
        let cone = u * u * (3. - 2. * u);
        let radial = (1. - (r2 / f64::from(l.range).powi(2)).powi(2)).max(0.).powi(2);
        let y = DVec3::from_array(l.color.map(f64::from)).dot(DVec3::new(0.2126, 0.7152, 0.0722));
        f64::from(l.intensity) * y * wi.y.max(0.) * cone * radial / r2.max(0.04)
    }

    // (`--idle-lamp-maps-rest`) by day far above a platform, then down to it, up and down again:
    // the atlas after each frame is what it is without the switch, texel for texel.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn idle_lamp_maps_rest_leaves_the_atlas() {
        use crate::camera::Camera;
        use crate::look::{LookOptions, ShaderFeatures, with_shader_features};
        use crate::scene::{GpuObject, ObjectKind, Vertex};
        use crate::shop_lights::{INTERIOR_TUBE_X_KIND, interior_practical};
        use crate::sky::SkyOptions;
        use crate::{GpuContext, GpuOptions, Renderer};

        let _held = crate::lab::test_toggles();
        let opts = GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
        let lighting = LightingOptions { light_shadows: 1, ..LightingOptions::OFF };
        let features = ShaderFeatures { lx_bits: lighting.mask(), interior_volumes: true, source_lighting: true, ..ShaderFeatures::NONE };
        let run = |rest: &str| {
            crate::lab::set_toggles(Some([("idle_lamp_maps_rest".to_string(), rest.to_string())].into()));
            with_shader_features(features, || {
                let floor = [[-5., -9., -9.], [0., -9., 1.], [5., -9., -9.]].map(|pos| Vertex { pos, normal: 0, color: 0xff80_8080 });
                let obj = GpuObject::new(ObjectKind::Building, [-5., -9., -9.], [5., -9., 1.], 0, 3, 0);
                let mut r = Renderer::from_parts(&ctx, &floor, &[0, 1, 2], &[obj], wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
                let sky = SkyOptions { lights: true, clouds: false, fog: false, taa: false, ..SkyOptions::default() };
                let opts = LookOptions { sky, lighting, interior_volumes: true, ..r.look.options };
                r.look.set_options(&ctx.device, opts);
                r.look.set_time_of_day(13.);
                // the city by day as it is in the game: tunnels drawn, so the bores' pool keeps the
                // passes running, with no bore's lamp resident (without it they never run at all)
                r.look.sky.set_bore(None, true);
                // The bare renderer assumes tunnel props are resident until
                // the prop stream publishes its first list. This scene has none.
                r.look.sky.set_tunnel_prop_lamps(false);
                r.look.sky.set_shop_lights(&ctx.queue, &[interior_practical([0., -6., -4.], [0., -1., 0.], [1.; 3], 200., 4., 0.4, INTERIOR_TUBE_X_KIND, true)]);
                let mut seen = Vec::new();
                for height in [30., 30., -7., -7., 30., -7.] {
                    let cam = Camera::new(glam::Vec3::new(0., height, 0.), 0., 0., 16. / 9.);
                    r.update(&ctx.queue, &cam);
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    r.look.encode_sky_lights(&mut enc, None, None, None);
                    r.light_shadow.encode(&mut enc, &r, None);
                    ctx.queue.submit([enc.finish()]);
                    let sel = r.light_shadow.readback(&ctx).unwrap();
                    seen.push((r.light_shadow.atlas_readback(&ctx).unwrap().2, sel));
                }
                (seen, r.light_shadow.stats())
            })
        };
        let (before, off) = run("0");
        let (after, on) = run("1");
        assert_eq!(off.rested, 0);
        assert_eq!(on.rested, 3, "the three frames above rest");
        for (frame, (a, b)) in before.iter().zip(&after).enumerate() {
            assert_eq!(a.1, b.1, "selection of frame {frame}");
            assert!(a.0 == b.0, "atlas of frame {frame}");
        }
        assert_eq!(after[2].1.lamps_shadowed, 1, "{:?}", after[2].1);
        assert!(after[2].0.iter().any(|&v| v != u16::MAX && v != 0), "the floor casts into the map");
    }

    // Inspect both production compute passes in one encoder. The receiver is
    // 4 m ahead, at eye height. Its cell spans y=7.77..8.23. A lower tube at
    // y=5 with r=4 overlaps by sphere, but its downward beam cannot reach it.
    /// The shadow pass relists the cells without source lighting; it holds the gather's rule for a
    /// ceiling practical and for a lamp's storey (sky_lights.wgsl `lt_cluster_hit`).
    #[test]
    fn the_shadow_list_holds_the_gathers_cluster_rule() {
        let (gather, relist) = (crate::wgsl!("sky_lights.wgsl"), crate::wgsl!("light_shadow.wgsl"));
        for rule in ["center = l.pos + l.dir * (0.25 * l.range);", "rad = 0.88 * l.range;", "< l.pad + 1000.0"] {
            assert!(gather.contains(rule) && relist.contains(rule), "{rule}");
        }
    }

    /// The pressure test's low bank: inside a ceiling practical's narrowed sphere for its cell,
    /// and far enough under the cell that the source-lit cone refuses it.
    const PRESSURE_BANK_Y: f32 = 5.6;

    /// `source_lighting_cluster_pressure`'s first bank without source lighting, lamp by lamp, by
    /// the rule both passes hold (sky_lights.wgsl `lt_cluster_hit` and the garage tests;
    /// light_shadow.wgsl `ls_cluster`): the cell fills, the far practical is left out.
    #[test]
    fn the_pressure_banks_cell_fills_without_the_card() {
        use crate::sky::{CLUSTER_CAP, CLUSTERS, CLUSTER_FAR_M, CLUSTER_NEAR_M};
        let cap = CLUSTER_CAP as usize;
        // cell (8, 4, 7) of the camera at (0, 8, 0) looking down -z
        let sy = (0.5 * crate::camera::GAME_FOV_Y_DEG.to_radians()).tan();
        let sx = sy * 16.0 / 9.0;
        let z = |k: u32| CLUSTER_NEAR_M * (CLUSTER_FAR_M / CLUSTER_NEAR_M).powf(k as f32 / CLUSTERS[2] as f32);
        let (z0, z1) = (z(7), z(8));
        let (x0, x1) = (-1.0 + 2.0 * 8.0 / CLUSTERS[0] as f32, -1.0 + 2.0 * 9.0 / CLUSTERS[0] as f32);
        let (y1, y0) = (1.0 - 2.0 * 4.0 / CLUSTERS[1] as f32, 1.0 - 2.0 * 5.0 / CLUSTERS[1] as f32);
        let lo = [(x0 * z0).min(x0 * z1) * sx, (y0 * z0).min(y0 * z1) * sy, z0];
        let hi = [(x1 * z0).max(x1 * z1) * sx, (y1 * z0).max(y1 * z1) * sy, z1];
        let view = |p: [f32; 3]| [p[0], p[1] - 8.0, -p[2]];
        let in_sphere = |c: [f32; 3], r: f32| {
            let v = view(c);
            (0..3).map(|k| (v[k] - v[k].clamp(lo[k], hi[k])).powi(2)).sum::<f32>() <= r * r
        };
        // a ceiling practical: the narrowed sphere
        let practical = |p: [f32; 3]| in_sphere([p[0], p[1] - 1.0, p[2]], 0.88 * 4.0);
        // a garage luminaire: full sphere, its lens's storey down `size` (2 m) meeting the cell
        let garage = |p: [f32; 3]| in_sphere(p, 4.0) && 8.0 + hi[1] >= p[1] - 2.0 && 8.0 + lo[1] <= p[1];
        // a deck piece spanning heights y - 1 to y + 1 about the cell's ground
        let deck = |y: f32| (8.0 + 0.5 * (lo[1] + hi[1]) - y).abs() <= 1.06 + 0.5 * (hi[1] - lo[1]);
        let bank = |i: u32| [i as f32 * 0.01, PRESSURE_BANK_Y, -2.8];
        // (name, position, kept, ranked with the shops). Both passes rank by the same key
        // (`lt_rank_key`, `ls_key`): a tube without a map is a shop-kind light and goes after the
        // mapped tubes and the garage's lamps and decks.
        let mut lamps: Vec<(String, [f32; 3], bool, bool)> = (0..CLUSTER_CAP + 4).map(|i| (format!("bank {i}"), bank(i), practical(bank(i)), true)).collect();
        for (name, p) in [("far practical", [0.05, 11.0, -4.2]), ("key +", [0.5, 9.5, -4.0]), ("key -", [-0.5, 9.5, -4.0]), ("unlit", [0.0, 8.5, -2.0])] {
            lamps.push((name.into(), p, practical(p), !name.starts_with("key")));
        }
        for y in [6.5, 9.5] {
            lamps.push((format!("garage {y}"), [0.1, y, -3.0], garage([0.1, y, -3.0]), false));
        }
        for y in [8.0, 5.0] {
            lamps.push((format!("deck {y}"), [0.0, y, -4.0], deck(y), false));
        }
        assert_eq!(lamps.len(), cap + 4 + 8, "76 records");
        let out: Vec<&str> = lamps.iter().filter(|l| !l.2).map(|l| l.0.as_str()).collect();
        assert_eq!(out, ["garage 6.5", "deck 5"], "every other lamp belongs to the cell");
        let mut kept: Vec<_> = lamps.iter().filter(|l| l.2).collect();
        let d2 = |p: [f32; 3]| p[0] * p[0] + (p[1] - 8.0).powi(2) + p[2] * p[2];
        kept.sort_by(|a, b| (a.3, d2(a.1)).partial_cmp(&(b.3, d2(b.1))).unwrap());
        kept.truncate(cap);
        assert_eq!(kept.len(), cap);
        assert!(!kept.iter().any(|l| l.0 == "far practical"), "the negative control saturates");
        for name in ["garage 9.5", "deck 8", "key +", "key -"] {
            assert!(kept.iter().any(|l| l.0 == name), "{name} holds its place in both lists");
        }
        // the shadow pass's key has no rank of its own for a garage's lights
        let key = |src: &str, from: &str| src.split(from).nth(1).and_then(|s| s.split("return").next()).unwrap_or("").to_string();
        let relist_text = crate::wgsl!("light_shadow.wgsl");
        assert!(!key(&relist_text, "fn ls_key(").contains("GL_KIND"));
        let gather_text = crate::wgsl!("sky_lights.wgsl");
        assert!(!key(&gather_text, "fn lt_shop_tier(").contains("GL_KIND"));
        // source lit, the tube's cone (cos -0.33 over its 4 m) refuses the whole bank
        assert!(-(8.0 + lo[1] - PRESSURE_BANK_Y) < -0.33 * 4.0);
        let (gather, relist) = (crate::wgsl!("sky_lights.wgsl"), crate::wgsl!("light_shadow.wgsl"));
        for rule in ["yc + yh < s0 || yc - yh > s1", "dot(q, q) - dy * dy <= GL_HAND_FAR_M * GL_HAND_FAR_M", "return dot(d, d) <= cr * cr;"] {
            assert!(gather.contains(rule) && relist.contains(rule), "{rule}");
        }
    }

    #[test]
    fn source_lighting_cluster_pressure() {
        use crate::camera::Camera;
        use crate::garage_lights::{DECK_ENTRY_KIND, DECK_KIND, ENTRY_KIND};
        use crate::look::{LookOptions, ShaderFeatures, with_shader_features};
        use crate::scene::{GpuObject, ObjectKind, Vertex};
        use crate::shop_lights::{GpuShopLight, INTERIOR_SHADOW_LIGHT_KIND, INTERIOR_TUBE_X_KIND, interior_practical};
        use crate::sky::{CLUSTER_CAP, CLUSTERS, SkyOptions};
        use crate::{GpuContext, GpuOptions, Renderer};

        let opts = GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cam = Camera::new(glam::Vec3::new(0., 8., 0.), 0., 0., 16. / 9.);
        let cell = (8 + CLUSTERS[0] * (4 + CLUSTERS[1] * 7)) as usize;
        let tube = |pos, mapped| interior_practical(pos, [0., -1., 0.], [1.; 3], 200., 4., 0.4, INTERIOR_TUBE_X_KIND, mapped);
        let target = tube([0.05, 11., -4.2], false);
        let key = [0.5, -0.5].map(|x| tube([x, 9.5, -4.], true));
        let garage = |y| GpuShopLight { kind: ENTRY_KIND, pos: [0.1, y, -3.], area: 2., ..target };
        // A deck's radiance is encoded in size. Its intensity must stay zero.
        let deck = |y: f32| GpuShopLight {
            kind: DECK_ENTRY_KIND, pos: [0., y - 1., -4.], dir: [1., y + 1., 0.],
            colour: [-4., 4., 1.], area: 0., open: 0., ..target
        };
        let mut lamps: Vec<_> = (0..CLUSTER_CAP + 4).map(|i| tube([i as f32 * 0.01, PRESSURE_BANK_Y, -2.8], false)).collect();
        lamps.extend([target, key[0], key[1], garage(6.5), garage(9.5), deck(8.), deck(5.)]);
        lamps.push(GpuShopLight { candela: 0., pos: [0., 8.5, -2.], ..target });

        for source_lighting in [false, true] {
            let lighting = LightingOptions { light_shadows: 1, ..LightingOptions::OFF };
            let features = ShaderFeatures {
                lx_bits: lighting.mask(), interior_volumes: true, garage_lights: true, source_lighting,
                ..ShaderFeatures::NONE
            };
            with_shader_features(features, || {
                let floor = [[-5., 7., -6.], [0., 7., 0.], [5., 7., -6.]].map(|pos| Vertex { pos, normal: 0, color: 0xff80_8080 });
                let obj = GpuObject::new(ObjectKind::Building, [-5., 7., -6.], [5., 7., 0.], 0, 3, 0);
                let mut r = Renderer::from_parts(&ctx, &floor, &[0, 1, 2], &[obj], wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
                let sky = SkyOptions { lights: true, clouds: false, fog: false, taa: false, ..SkyOptions::default() };
                let opts = LookOptions { sky, lighting, interior_volumes: true, ..r.look.options };
                r.look.set_options(&ctx.device, opts);
                r.look.set_time_of_day(21.);
                let sky = &r.look.sky;
                let before = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("clusters before atlas"), size: sky.clusters.size(), mapped_at_creation: false,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                });
                let draw_at = |camera: &Camera| {
                    r.update(&ctx.queue, camera);
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    r.look.encode_sky_lights(&mut enc, None, None, None);
                    enc.copy_buffer_to_buffer(&sky.clusters, 0, &before, 0, before.size());
                    r.light_shadow.encode(&mut enc, &r, None);
                    ctx.queue.submit([enc.finish()]);
                    let words: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &before).unwrap());
                    let (lights, after) = sky.lights_readback(&ctx).unwrap();
                    let gather = |i: usize| {
                        let a = after.len() + i * CLUSTER_CAP as usize;
                        &words[a..a + words[i] as usize]
                    };
                    if source_lighting {
                        for (i, ids) in after.iter().enumerate() {
                            assert_eq!(gather(i), ids.as_slice(), "atlas changed cluster {i}");
                        }
                    }
                    let first = gather(cell).to_vec();
                    (lights, first, after)
                };
                let draw = || draw_at(&cam);
                for frame in 0..2 {
                    if frame == 1 {
                        // The disabled gather must clear the old prefix. On
                        // resumption reverse the inputs and require tile reuse.
                        r.look.set_sky_options(SkyOptions { lights: false, ..opts.sky });
                        let evidence = AtlasCandidate::begin(&r, frame);
                        let (lights, _, cells) = draw();
                        assert_eq!(evidence.read(&ctx, frame).unwrap()["status"], "no_shadow_sources");
                        assert!(lights.is_empty() && cells.iter().all(Vec::is_empty));
                        assert_eq!(r.light_shadow.stats().frames, 1);
                        r.look.set_sky_options(opts.sky);
                        lamps.reverse();
                    }
                    sky.set_shop_lights(&ctx.queue, &lamps);
                    let evidence = AtlasCandidate::begin(&r, frame);
                    let (lights, first, cells) = draw();
                    if frame == 1 {
                        let proof = evidence.read(&ctx, frame).unwrap();
                        assert_eq!(proof["status"], "measured");
                        assert_eq!(proof["lamp_redraws"], 0);
                        assert_eq!(proof["lamp_assignments"], 2);
                        let (width, _, pixels) = r.light_shadow.atlas_readback(&ctx).unwrap();
                        for tile in proof["tiles"].as_array().unwrap() {
                            let id = tile["tile"].as_u64().unwrap() as u32;
                            let x = id % (width / TILE_PX) * TILE_PX;
                            let y = id / (width / TILE_PX) * TILE_PX;
                            let mut covered = 0;
                            for row in y..y + TILE_PX {
                                let i = (row * width + x) as usize;
                                covered += pixels[i..i + TILE_PX as usize].iter().filter(|&&v| v != u16::MAX).count();
                            }
                            assert!(covered > 0, "floor did not cast into practical map");
                            assert_eq!(tile["nonclear_texels"], covered);
                        }
                    }
                    let at = |pos| lights.iter().position(|l| l.pos == pos).expect("missing gathered lamp") as u32;
                    let ids = &cells[cell];
                    let practical = at(target.pos);
                    eprintln!("source_lighting={source_lighting} frame={frame} records={} first={} final={} retained={}",
                        lights.len(), first.len(), ids.len(), ids.contains(&practical));
                    assert_eq!(lights.len(), lamps.len() - usize::from(source_lighting));
                    // one rule in both passes: without source lighting the gather's own list is full
                    // and has left the far practical out, and the shadow pass lists the same
                    assert_eq!(first.contains(&practical), source_lighting);
                    if !source_lighting {
                        assert_eq!(&first, ids, "the two passes' lists");
                    }
                    if source_lighting {
                        assert_eq!(first.len(), 5, "two keys, a tube, one garage fixture and one deck");
                        assert!(ids.contains(&at(garage(9.5).pos)) && !ids.contains(&at(garage(6.5).pos)));
                        let deck_id = at([0., 8., -4.]);
                        let sentinel = lights[deck_id as usize];
                        assert_eq!((sentinel.kind, sentinel.intensity), (DECK_KIND, 0.));
                        assert!(sentinel.size > 0. && ids.contains(&deck_id));
                        assert!(!ids.contains(&at([0., 5., -4.])));
                        assert!(key.iter().all(|k| ids.contains(&at(k.pos))));
                    } else {
                        assert_eq!(ids.len(), CLUSTER_CAP as usize);
                        assert!(!ids.contains(&practical), "negative control did not reproduce saturation");
                    }
                    let sel = r.light_shadow.readback(&ctx).unwrap();
                    assert_eq!((sel.selected, sel.new_total, sel.lamps_shadowed), (2, 2, 2), "{sel:?}");
                    let ordered = r.light_shadow.order_readback(&ctx, sky).unwrap();
                    let mapped: Vec<_> = ordered.into_iter().filter(|l| l.1 == INTERIOR_SHADOW_LIGHT_KIND).collect();
                    for (i, k) in key.iter().enumerate() {
                        assert_eq!(sel.lamps[i], (k.pos.map(f32::to_bits), i as u32));
                        assert_eq!(mapped[i], (k.pos, INTERIOR_SHADOW_LIGHT_KIND, (i + 1) as f32));
                    }
                    let saved = if source_lighting { sky.shadow_order().unwrap().size() } else { 0 };
                    assert_eq!(r.light_shadow.bytes() + saved, Layout::of(&lighting).unwrap().bytes());
                }
                // A replacement source at an unchanged head changes the depth
                // interval. Refresh once per change, then reuse the new map.
                for (frame, range, redraws) in [(2, 6., 1), (3, 6., 0), (4, 4., 1), (5, 4., 0)] {
                    let changed = GpuShopLight { range, ..key[0] };
                    sky.set_shop_lights(&ctx.queue, &[changed, key[1]]);
                    let evidence = AtlasCandidate::begin(&r, frame);
                    draw();
                    let proof = evidence.read(&ctx, frame).unwrap();
                    assert_eq!(proof["new_lamp_maps"], redraws);
                    assert_eq!(proof["lamp_assignments"], 2);
                    assert_eq!(proof["gather"]["raw"], 2);
                }
                // Shared GPU lists, before and after shadow assignment.
                // Position is the persistent ID, unlike the atomic gather slot.
                let records_at = |src: &[GpuShopLight], dx: f32| {
                    sky.set_shop_lights(&ctx.queue, src);
                    let mut moved = cam;
                    moved.eye.x += dx;
                    let (lights, first, cells) = draw_at(&moved);
                    assert_eq!(lights.len(), src.len());
                    let positions = |ids: &[u32]| ids.iter().map(|&i| lights[i as usize].pos).collect::<Vec<_>>();
                    let final_ids = positions(&cells[cell]);
                    assert_eq!(positions(&first), final_ids);
                    (final_ids, lights)
                };
                let selected = |src: &[GpuShopLight], dx| records_at(src, dx).0;

                // A valid edge of a tube's lobe and an entire bank facing
                // away. No hit goes away when pressure drops below capacity.
                let grazing = tube([-3.86, 8.35, -4.], false);
                let mut away: Vec<_> = (0..CLUSTER_CAP + 4).map(|i| GpuShopLight {
                    dir: [0., -0.6, 0.8], ..tube([0.005 * i as f32, 8.2, -1.05], false)
                }).collect();
                away.extend([target, grazing]);
                let seen = selected(&away, 0.);
                // under capacity too the two passes list the same lamps (`records_at`)
                selected(&[target, grazing], 0.);
                if source_lighting {
                    assert_eq!(seen, [target.pos, grazing.pos]);
                } else {
                    assert_eq!(seen.len(), CLUSTER_CAP as usize);
                    assert!(!seen.contains(&grazing.pos) && !seen.contains(&target.pos));
                }

                // Eye distance swaps the two edge lamps on a 4 cm move.
                // Their receiver, power, cones and storey never change.
                let lamp = |x, cd| GpuShopLight { candela: cd, ..tube([x, 9.5, -4.], false) };
                // At x=±0.5 the squared distances cross 18.5, which is
                // also the rounding boundary after adding the shop tier.
                let bright = lamp(0.5, 2000.);
                let dim = lamp(-0.5, 1.);
                let half = CLUSTER_CAP as i32 / 2 - 1;
                let mut bank: Vec<_> = (-half..=half).map(|i| lamp(i as f32 * 0.01, 8.)).collect();
                let core = bank.clone();
                bank.push(dim);
                assert_eq!(selected(&bank, 0.).len(), CLUSTER_CAP as usize, "exact capacity");
                bank.push(bright);
                let left = selected(&bank, -0.02);
                bank.reverse();
                let right = selected(&bank, 0.02);
                eprintln!("source_lighting={source_lighting} bright retained: left={} right={}",
                    left.contains(&bright.pos), right.contains(&bright.pos));
                assert!(right.contains(&bright.pos) && !right.contains(&dim.pos));
                assert_eq!(left.contains(&bright.pos), source_lighting);
                assert_eq!(left.contains(&dim.pos), !source_lighting);
                // Cross the two factors independently. In the second bank
                // 32 low-output mapped fixtures precede the sole bright
                // unshadowed tube in the global (atlas) list.
                for mixed in [false, true] {
                    let mut group = bank.clone();
                    if mixed {
                        for weak in group.iter_mut().filter(|p| p.pos != bright.pos) {
                            *weak = GpuShopLight { candela: 1., ..tube(weak.pos, true) };
                        }
                    }
                    let mut reference = [0.; 2];
                    for reversed in [false, true] {
                        if reversed { group.reverse(); }
                        for (eye, dx) in [-0.02, 0.02].into_iter().enumerate() {
                            let (ids, records) = records_at(&group, dx);
                            assert_eq!(ids.len(), CLUSTER_CAP as usize);
                            assert_eq!(records.iter().filter(|l| l.kind == 11).count(), if mixed { CLUSTER_CAP as usize } else { 0 });
                            assert!(records.iter().any(|l| l.kind == 4 && l.pos == bright.pos));
                            if mixed {
                                let atlas = r.light_shadow.order_readback(&ctx, sky).unwrap();
                                assert!(atlas[..CLUSTER_CAP as usize].iter().all(|l| l.1 == 11));
                                assert_eq!(atlas[CLUSTER_CAP as usize].0, bright.pos, "atlas priority changed");
                            }
                            let total = records.iter().map(tube_irradiance).sum::<f64>();
                            let kept = records.iter().filter(|l| ids.contains(&l.pos)).map(tube_irradiance).sum::<f64>();
                            let fraction = kept / total;
                            eprintln!("source_lighting={source_lighting} mixed={mixed} reversed={reversed} x={dx} incident Y {kept:.7} / {total:.7} retained {fraction:.6}");
                            assert!(total > 0. && fraction.is_finite());
                            let retained = source_lighting || (!mixed && eye == 1);
                            assert_eq!(ids.contains(&bright.pos), retained);
                            if retained {
                                assert!(fraction > 0.999, "strong emitter lost");
                            } else {
                                // (0.15 with 32 places in a cell; twice as many small lamps stay now)
                                assert!(fraction < 0.25, "legacy pressure did not lose the main source");
                            }
                            if reversed {
                                assert!((fraction - reference[eye]).abs() < 1e-6, "gather order changed energy");
                            } else {
                                reference[eye] = fraction;
                            }
                        }
                    }
                    if source_lighting {
                        assert!((reference[1] - reference[0]).abs() < 0.001, "stationary receiver flicker");
                        if mixed {
                            group.push(deck(8.));
                            let kept = selected(&group, 0.);
                            assert!(kept.contains(&bright.pos) && kept.contains(&[0., 8., -4.]));
                        }
                    }
                }
                if source_lighting {
                    // The best light arrives in batch three. A full batch
                    // must not terminate traversal early or keep stale hits.
                    bank.extend((0..128).map(|i| GpuShopLight {
                        pos: [0.002 * i as f32, 9.5, -3.8], ..lamp(0., 0.5)
                    }));
                    let late = selected(&bank, -0.02);
                    for ids in [&left, &right, &late] {
                        assert_eq!(ids.len(), CLUSTER_CAP as usize);
                        assert!(ids.contains(&bright.pos) && core.iter().all(|p| ids.contains(&p.pos)));
                    }
                    assert_eq!(selected(&[dim], 0.), [dim.pos]);
                    assert!(selected(&[], 0.).is_empty());
                }
            });
        }
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "validation error: {err:?}");
    }

    #[test]
    fn source_lighting_cluster_rear_reach() {
        use crate::camera::Camera;
        use crate::look::{LookOptions, ShaderFeatures, with_shader_features};
        use crate::scene::{GpuObject, ObjectKind, Vertex};
        use crate::shop_lights::GpuShopLight;
        use crate::sky::{CLUSTERS, SkyOptions};
        use crate::{GpuContext, GpuOptions, Renderer};
        use eo_sky::lights::{LampKind, LampLight};

        let opts = GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required");
        let cam = Camera::new(glam::Vec3::new(0., 8., 0.), 0., 0., 16. / 9.);
        // Cell (8,4,0) begins 0.5 m in front of the camera. The 4.2 m
        // pair behind the eye reaches that cell only with the night gain.
        // The 5.8 m pair cannot reach it even at maximum gain.
        let z = [2_f32, 4.2, 5.8];
        let lamps = z.map(|z| LampLight {
            pos: [0., 9.65, f64::from(z)], dir: [0., -1., 0.], color: [1.; 3], range: 4.,
            candela: eo_sky::photometry::LAMP_POOL_PEAK_LUX * (4. / eo_sky::cine_lamps::RANGE_MOUNTING_HEIGHTS).powi(2),
            cos_outer: 75_f64.to_radians().cos(), cos_inner: 60_f64.to_radians().cos(), kind: LampKind::Street,
        });
        let shops = z.map(|z| GpuShopLight {
            pos: [0., 8.2, z], dir: [0., 0., -1.], colour: [1.; 3], range: 4., candela: 300.,
            open: 0., span: 24., area: 1., security: 0., kind: 0,
        });
        for source_lighting in [false, true] {
            let f = ShaderFeatures { photoreal: true, shop_light: true, source_lighting, ..ShaderFeatures::NONE };
            with_shader_features(f, || {
                let floor = [[-5., 7., -6.], [0., 7., 0.], [5., 7., -6.]].map(|pos| Vertex { pos, normal: 0, color: 0xff80_8080 });
                let obj = GpuObject::new(ObjectKind::Building, [-5., 7., -6.], [5., 7., 0.], 0, 3, 0);
                let mut r = Renderer::from_parts(&ctx, &floor, &[0, 1, 2], &[obj], wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
                let sky = SkyOptions { lights: true, shop_light: 1, clouds: false, fog: false, taa: false, ..SkyOptions::default() };
                let opts = LookOptions { sky, photoreal: true, lighting: LightingOptions::OFF, ..r.look.options };
                r.look.set_options(&ctx.device, opts);
                r.look.set_time_of_day(21.);
                let sky = &r.look.sky;
                sky.set_lamps(&ctx.queue, &lamps);
                sky.set_shop_lights(&ctx.queue, &shops);
                r.update(&ctx.queue, &cam);
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                r.look.encode_sky_lights(&mut enc, None, None, None);
                ctx.queue.submit([enc.finish()]);
                let (records, cells) = sky.lights_readback(&ctx).unwrap();
                let ids = &cells[(8 + 4 * CLUSTERS[0]) as usize];
                assert!(records.iter().all(|l| (l.range - 4.).abs() < 1e-5));
                for kind in [0, 4] {
                    for z in z {
                        let expected = z == 2. || (source_lighting && z == 4.2);
                        let slot = records.iter().position(|l| l.kind == kind && l.pos[2] == z);
                        assert_eq!(slot.is_some(), expected, "rear gather {kind}, {z}");
                        assert_eq!(slot.is_some_and(|i| ids.contains(&(i as u32))), expected, "rear cluster {kind}, {z}");
                    }
                }
            });
        }
    }

    #[test]
    fn local_shadow_sources_distinguish_submission_from_eligible_lights() {
        let s = LightShadowStats { depth_passes: [true; 2], agent_slots: 2, ..Default::default() };
        let dark = crate::lamp_maps_rest::REST;
        assert_eq!(local_shadow_sources(s, [dark; 2]), [(false, "no_source"); 2]);
        let bright = ["practical", "headlights"];
        assert_eq!(local_shadow_sources(s, bright), [(true, "practical"), (true, "headlights")]);
        let empty = LightShadowStats { agent_slots: 0, ..s };
        assert_eq!(local_shadow_sources(empty, bright), [(true, "practical"), (false, "no_agents")]);
        let heads = LightShadowStats { depth_passes: [false, true], ..s };
        assert_eq!(local_shadow_sources(heads, bright), [(false, "no_depth_pass"), (true, "headlights")]);
        assert!(local_shadow_sources(s, ["no-gather"; 2]).iter().all(|g| !g.0));
    }

    #[test]
    fn atlas_evidence_caster_draws_reject_crossed_lists_and_stale_slots() {
        let report = serde_json::json!({
            "commands":{"lamp_agents":{"records":1},"headlight_agents":{"records":1}},
            "tiles":[
                {"tile":16,"class":"moving_lamp","redraw_casters":{"agents":{"records":1}}},
                {"tile":20,"class":"headlight","redraw_casters":{"agents":{"records":1}}}
            ]
        });
        let mut rows = vec![0; 2 * CASTER_LIST_WORDS];
        rows[..3].copy_from_slice(&[16,2,12f32.to_bits()]);
        rows[CASTER_LIST_WORDS..][..3].copy_from_slice(&[20,1,18f32.to_bits()]);
        let casters = checked_casters(&report, &rows, 2).unwrap();
        assert_eq!(casters.len(), 2);
        assert_eq!((casters[0].slot, casters[0].agent.pos[0]), (1,12.));
        assert_eq!((casters[1].slot, casters[1].agent.pos[0]), (0,18.));
        assert!(checked_casters(&report, &rows, 1).is_err());
        rows.swap(0, CASTER_LIST_WORDS);
        assert!(checked_casters(&report, &rows, 2).is_err());
        rows.swap(0, CASTER_LIST_WORDS);
        rows[CASTER_WORDS] = 16;
        assert!(checked_casters(&report, &rows, 2).is_err());
    }

    #[test]
    fn atlas_evidence_skips_stale_disabled_and_regional_views() {
        for records in [RecordLayout::LEGACY, RecordLayout::EXTENDED] {
            validate("atlas probe", &atlas_probe_source(records));
            validate("record compute", &compute_source_for(records));
        }
        let l = Layout::of(&LightingOptions { light_shadows: 1, ..LightingOptions::OFF });
        let a = LightShadowStats { layout: l, frames: 3, ..Default::default() };
        let b = LightShadowStats { frames: 4, ..a };
        assert_eq!(atlas_skip(a, b, false), None);
        assert_eq!(atlas_skip(a, a, false), Some("unpaired_pass"));
        assert_eq!(atlas_skip(a, b, true), Some("regional_view"));
        assert_eq!(atlas_skip(a, LightShadowStats { skipped: 1, ..a }, false), Some("no_shadow_sources"));
        assert_eq!(atlas_skip(a, LightShadowStats::default(), false), Some("disabled"));
    }

    #[test]
    fn atlas_evidence_separates_tile_depth_draws_and_cluster_links() {
        let l = Layout { lamps: 1, moving: 1, heads: 1, cols: 2, rows: 2 };
        let size = 4 * frame_rows() as usize + LISTS_WORDS as usize + 4 * table_rows() as usize + 36;
        let mut data = vec![0u32; size + PROBE_SOURCE_WORDS];
        data[size..size + 2].copy_from_slice(&[2, 45f32.to_bits()]);
        let (cand, order) = data[size + 2..].split_at_mut(2 * CAND_CAP as usize);
        // The closer agent wins despite a larger index. Ignore the stale third entry.
        cand[..6].copy_from_slice(&[36f32.to_bits(), 91, 16f32.to_bits(), 92, 0, 93]);
        order[..2].copy_from_slice(&[0, 1]);
        let (f, rest) = data.split_at_mut(4 * frame_rows() as usize);
        f[..8].copy_from_slice(&[1, 1, 0, 1, 1, 31, 1, 2]);
        f[8..12].copy_from_slice(&[1, 1, 0, 0]);
        let h = 8 + 4 * LAMP_REDRAWS as usize;
        f[h..h+4].copy_from_slice(&[2, 2, 92, 0]);
        let sel = 4 * (2 + REDRAWS + REDRAWS * 6) as usize;
        f[sel..sel + 3].copy_from_slice(&[1., 4., 2.].map(f32::to_bits));
        f[sel + 3] = 1;
        let heads = sel + 4 * MAX_LAMPS as usize;
        f[heads..heads + 8].copy_from_slice(&[7., 1., 2., 2., 9., 1., 2., 2.].map(f32::to_bits));
        let (lists, rest) = rest.split_at_mut(LISTS_WORDS as usize);
        let (table, bins) = rest.split_at_mut(4 * table_rows() as usize);
        table[..4].copy_from_slice(&[2., 2., TILE_PX as f32, 3.].map(f32::to_bits));
        for i in 0..3 {
            shadow_test_tile(table, i, if i == 2 { 8. } else { 1. }, i == 2);
        }
        // Cached tile with depth but no source assignment. Moving lamp
        // has a grove command, headlight has a slot and an empty map.
        bins[..4].copy_from_slice(&[42, 500, 65375, 711]);
        bins[12..16].copy_from_slice(&[13, 600, 65100, 377]);
        bins[22..24].copy_from_slice(&[1, 123]);
        let g = (LISTS * LIST_WORDS) as usize;
        lists[g..g+6].copy_from_slice(&[1, 123, 0, 0, 369, 1]);
        lists[CAND_WORD as usize..CAND_WORD as usize + 3].copy_from_slice(&[2, 1, 1]);
        let mut sources = [(3, 2.25, [1., 5., 2.]), (1, 3., [7., 1., 2.])].map(|(kind, pad, pos)| {
            crate::sky::GpuLight { kind, pad, pos, size: 1., range: if kind == 1 { 45. } else { 11. },
                intensity: 5., ..Default::default() }
        });
        assert!(atlas_report(l, RecordLayout::LEGACY, 32, &data, &sources, &[], true).is_err());
        let a = atlas_report(l, RecordLayout::LEGACY, 31, &data, &sources, &[vec![0, 1]], true).unwrap();
        assert_eq!(a["selected_lamps"][0]["selected_tile"], 1);
        assert_eq!(a["selected_lamps"][0]["static_tile"], 0);
        assert_eq!(a["valid_tiles"], 3);
        assert_eq!(a["tiles_with_depth"], 2);
        assert_eq!(a["assigned_tiles"], 2);
        assert_eq!(a["clustered_tiles_with_depth"], 1);
        assert_eq!(a["tiles"][0]["redrawn"], false);
        assert_eq!(a["tiles"][1]["redraw_casters"]["grove"]["triangles"], 123);
        assert_eq!(a["tiles"][2]["vehicle"], 92);
        assert!(a["tiles"][2]["axial_depth_m"].is_null());
        let table = 4 * frame_rows() as usize + LISTS_WORDS as usize;
        for tile in 0..3 {
            let mut wrong = data.clone();
            wrong[table + 4 + 20 * tile + 17] = 13f32.to_bits();
            assert!(atlas_report(l, RecordLayout::LEGACY, 31, &wrong, &sources, &[], true).is_err());
        }
        let mut wrong = data.clone();
        wrong[table + 4 + 20 * 2 + 16] = LAMP_NEAR_M.to_bits();
        assert!(atlas_report(l, RecordLayout::LEGACY, 31, &wrong, &sources, &[], true).is_err());
        // The vehicle wins a map but its beams are absent from a full
        // gather. Overflow alone cannot identify which lights were lost.
        let mut full = data.clone();
        let cap = crate::sky::FRAME_LIGHT_CAP;
        full[size] = cap + 3;
        full[4 * frame_rows() as usize + CAND_WORD as usize + 2] = 0;
        let order = size + 2 + 2 * CAND_CAP as usize;
        for i in 0..cap { full[order + i as usize] = i; }
        let mut gathered = vec![crate::sky::GpuLight { kind: 2, pad: -1., ..Default::default() }; cap as usize];
        gathered[0] = sources[0];
        let proof = atlas_report(l, RecordLayout::LEGACY, 31, &full, &gathered, &[], true).unwrap();
        assert_eq!(proof["gather"]["overflow"], 3);
        assert_eq!(proof["gather"]["saturated"], true);
        assert_eq!(proof["vehicles_without_gathered_beams"], 1);
        assert_eq!(proof["vehicles_without_assigned_beams"], 1);
        assert_eq!(proof["vehicles_without_clustered_assignments"], 1);
        assert_eq!(proof["headlamp_pairs"][0]["vehicle"], 92);
        // Exercise the same validated winner produced by atlas_report even
        // when the gather is full and its two beams have no links.
        let mut joined = proof.clone();
        let mut selected = [0u32; MAX_HEADLIGHTS as usize * HEAD_WORDS];
        let instance = [0x8000_0000u32; HEAD_WORDS - 1];
        selected[0] = 93;
        selected[1..HEAD_WORDS].copy_from_slice(&instance);
        attach_winning_agents(&mut joined, &selected, 93).unwrap();
        assert_eq!(joined["headlamp_pairs"][0]["agent_words"], serde_json::json!(instance));
        assert!(attach_winning_agents(&mut joined, &selected, 92).is_err());
        selected[HEAD_WORDS] = 1;
        assert!(attach_winning_agents(&mut joined, &selected, 93).is_err());
        selected[HEAD_WORDS] = 0;
        selected[0] = 92;
        assert!(attach_winning_agents(&mut joined, &selected, 93).is_err());
        assert_eq!(a["vehicles_without_clustered_assignments"], 0);
        sources[0].pad = 1.25; // the static backup instead of the moving map
        assert!(atlas_report(l, RecordLayout::LEGACY, 31, &data, &sources, &[], true).is_err());
        sources[0].pad = 2.25;
        data[4 * frame_rows() as usize + g + 4] = 0;
        assert!(atlas_report(l, RecordLayout::LEGACY, 31, &data, &sources, &[], true).is_err());
    }

    fn shadow_test_tile(table: &mut [u32], id: usize, x: f32, beam: bool) {
        let t = &mut table[4 + 20 * id..];
        let rows = if beam {
            [1., 0., 0., -x, 0., 1., 0., -1., 0., 0., 1., -2.]
        } else {
            [1., 0., 0., -x, 0., 0., 1., -2., 0., -1., 0., 4.]
        };
        t[..12].copy_from_slice(&rows.map(f32::to_bits));
        let (near, far) = if beam { (HEAD_NEAR_M, 45.) } else { (LAMP_NEAR_M, 12.) };
        t[16..20].copy_from_slice(&[near, far, 1., 0.01].map(f32::to_bits));
    }

    #[test]
    fn atlas_evidence_rejects_swapped_slots_with_unchanged_counts() {
        let l = Layout { lamps: 2, moving: 0, heads: 2, cols: 2, rows: 2 };
        let frame = 4 * frame_rows() as usize;
        let chart = frame + LISTS_WORDS as usize;
        let tail = chart + 4 * table_rows() as usize + 48;
        let mut data = vec![0u32; tail + PROBE_SOURCE_WORDS];
        let start = tail + 2;
        data[tail..start].copy_from_slice(&[4, 45f32.to_bits()]);
        let (cand, order) = data[start..].split_at_mut(2 * CAND_CAP as usize);
        cand[..4].copy_from_slice(&[25f32.to_bits(), 91, 25f32.to_bits(), 90]);
        order[..4].copy_from_slice(&[0, 1, 2, 3]);
        data[..8].copy_from_slice(&[0, 2, 0, 2, 2, 31, 2, 2]);
        let sel = 4 * (2 + REDRAWS + REDRAWS * 6) as usize;
        let mut sources = Vec::new();
        data[chart..chart + 4].copy_from_slice(&[2., 2., TILE_PX as f32, 4.].map(f32::to_bits));
        for (i, x) in [10f32, 20.].into_iter().enumerate() {
            let r = 8 + 4 * (LAMP_REDRAWS as usize + i);
            data[r..r + 4].copy_from_slice(&[2 + i as u32, 2, 90 + i as u32, 0]);
            let lamp = sel + i * 4;
            let beam = sel + 4 * MAX_LAMPS as usize + 8 * i;
            let pad = i as f32 + 1.;
            let tile = pad + 1.;
            data[lamp..lamp + 3].copy_from_slice(&[x, 4., 2.].map(f32::to_bits));
            data[lamp + 3] = i as u32;
            data[beam..beam + 8].copy_from_slice(
                &[x - 1., 1., 2., tile, x + 1., 1., 2., tile].map(f32::to_bits));
            shadow_test_tile(&mut data[chart..], i, x, false);
            shadow_test_tile(&mut data[chart..], i + 2, x, true);
            for (kind, pos, pad) in [(11, [x, 4., 2.], pad), (1, [x + 1., 1., 2.], tile + 1.)] {
                let range = if kind == 1 { 45. } else { 12. };
                sources.push(crate::sky::GpuLight { kind, pos, pad, range, intensity: 1., ..Default::default() });
            }
        }
        let counts = frame + CAND_WORD as usize + 1;
        data[counts - 1..counts + 2].copy_from_slice(&[2, 2, 2]);
        let read = |data: &[u32], sources: &[crate::sky::GpuLight], on| atlas_report(l, RecordLayout::LEGACY, 31, data, sources, &[], on);
        let result = read(&data, &sources, true).unwrap();
        assert_eq!(result["tiles"][3]["slot_assignments"][0]["beam_index_in_pair"], 1);
        assert_eq!(result["vehicles_without_gathered_beams"], 0);
        assert_eq!(result["vehicles_without_clustered_assignments"], 2);
        // Keep source pads, cached maps and slot identities intact.
        let mut swapped = data.clone();
        for j in 0..4 { swapped.swap(sel + j, sel + 4 + j); }
        assert!(read(&swapped, &sources, true).is_err());
        // Remove even the second lamp's map and assignment. Every remaining
        // tile is internally consistent but the ranked source was skipped.
        let mut omitted = data.clone();
        let mut remaining = sources.clone();
        omitted[3] = 1;
        omitted[chart + 4 + 20 + 18] = 0;
        omitted[counts] = 1;
        remaining[2].pad = -1.;
        assert!(read(&omitted, &remaining, true).is_err());
        let mut wrong = data.clone();
        let agent = 8 + 4 * LAMP_REDRAWS as usize + 2;
        wrong.swap(agent, agent + 4);
        assert!(read(&wrong, &sources, true).is_err());
        for k in [6, 7, counts - 1] {
            let mut wrong = data.clone();
            wrong[k] = u32::MAX;
            assert!(read(&wrong, &sources, true).is_err());
        }
        let mut full = data.clone();
        full[7] = CAND_CAP;
        full[counts - 1] = CAND_CAP + 1;
        for i in 2..CAND_CAP as usize {
            full[start + i * 2..start + i * 2 + 2].copy_from_slice(&[36f32.to_bits(), 100 + i as u32]);
        }
        assert_eq!(read(&full, &sources, true).unwrap()["headlight_candidate_overflow"], 1);
        for i in 0..2 {
            let mut wrong = sources.clone();
            wrong[i].pad += 1.;
            wrong[i + 2].pad -= 1.;
            assert!(read(&data, &wrong, true).is_err());
            let mut wrong = data.clone();
            let x_offset = chart + 7 + 40 * i;
            wrong.swap(x_offset, x_offset + 20);
            assert!(read(&wrong, &sources, true).is_err());
        }
        let mut wrong = data.clone();
        wrong.swap(sel + 3, sel + 7);
        assert!(read(&wrong, &sources, true).is_err());
        assert!(read(&data, &sources, false).is_err());
        for light in &mut sources { light.pad = -1.; }
        data[counts..counts + 2].fill(0);
        assert!(read(&data, &sources, true).is_err());
        assert_eq!(read(&data, &sources, false).unwrap()["assigned_tiles"], 0);
        // Equal heads with different ranges use the first ranked light,
        // even when the map assignment diagnostic suppresses every pad.
        let other = crate::sky::GpuLight { range: 9., ..sources[0] };
        sources.push(other);
        data[tail] = sources.len() as u32;
        let order = start + 2 * CAND_CAP as usize;
        data[order + 4] = 4;
        assert!(read(&data, &sources, false).is_ok());
        data.swap(order, order + 4);
        assert!(read(&data, &sources, false).is_err());
    }

    #[test]
    fn parked_lamp_roster_tracks_selection_across_uploads_and_pose_changes() {
        use eo_agents::{GpuAgent, GpuModel};
        let models = [
            GpuModel { class: eo_agents::CLASS_VEHICLE, center: [0., 1., 0.], radius: 2., ..Default::default() },
            GpuModel { class: eo_agents::CLASS_PERSON, ..Default::default() },
        ];
        let cars = ParkedCasters::new(&models, true);
        let a = GpuAgent { pos: [2., 0., 0.], scale: 1., flags: eo_agents::CAR_EMPTY, ..Default::default() };
        let b = GpuAgent { pos: [40., 0., 0.], ..a };
        let crowd = GpuAgent { model: 1, ..a };
        let changes = |live| cars.changes(live, |rows| rows.to_vec());
        cars.upload(&[a, crowd, b]);
        let initial = changes(true);
        assert_eq!(initial[0][0], 2);
        assert_eq!(initial[1][1], 1f32.to_bits());
        cars.upload(&[b]);
        cars.upload(&[b, a, crowd]);
        assert!(changes(true).is_empty());
        // A partially opened door changes depth even without translation.
        cars.upload(&[b, GpuAgent { clip_phase: 0.5, ..a }]);
        let door = changes(true);
        assert_eq!(door[0][0], 2);
        assert_eq!(door[1], door[2]);
        cars.upload(&[b, GpuAgent { pos: [90., 0., 0.], ..a }]);
        let mut xs: Vec<_> = changes(true)[1..].iter().map(|b| f32::from_bits(b[0])).collect();
        xs.sort_by(f32::total_cmp);
        assert_eq!(xs, [2., 90.]);
        assert_eq!(changes(false)[0][0], 2);
        assert!(changes(false).is_empty());
        assert_eq!(changes(true)[0][0], 2);
        cars.set_active(false);
        cars.upload(&[a]);
        cars.set_active(true);
        assert_eq!(changes(true)[0][0], u32::MAX);
        assert!(changes(true).is_empty());
        cars.upload(&[b]);
        assert_eq!(changes(true)[0][0], u32::MAX);
        assert!(changes(true).is_empty());
    }

    #[test]
    fn the_shaders_parse_and_validate() {
        let m = validate("compute", &compute_source());
        for e in ["ls_rank", "ls_cluster", "ls_vehicles", "ls_select", "ls_pads", "ls_cull_city", "ls_cull_props", "ls_cull_agents", "ls_scan", "ls_retire_parked"] {
            assert!(m.entry_points.iter().any(|p| p.name == e), "{e}");
        }
        for k in ["clear", "city", "props", "agents"] {
            validate(k, &draw_source(k, false));
            validate(k, &draw_source(k, true));
        }
        // the city shader with the lookup compiled in and out
        validate("city", &crate::look::city_shader_source());
        validate("far", &crate::look::city_shader_source_far());
    }

    // Dispatch the real candidate pass before its single-slot selection.
    // A closer dark car must not displace a working pair or a single beam.
    #[test]
    fn local_shadow_headlight_candidates_follow_the_live_switch_gpu() {
        use crate::lamp_beams::{AUTO, BROKEN_SHIFT, DRIVEN, HIGH, LOW, SIDE};
        use wgpu::BufferUsages as U;
        use wgpu::util::DeviceExt;
        let options = crate::GpuOptions::default();
        let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options) else {
            eprintln!("no GPU adapter for headlight candidates");
            return;
        };
        let d = &ctx.device;
        let flags = [
            DRIVEN, DRIVEN | SIDE, DRIVEN | LOW | (3 << BROKEN_SHIFT),
            DRIVEN | LOW | (1 << BROKEN_SHIFT), DRIVEN | HIGH, DRIVEN | AUTO, 0,
            eo_agents::CAR_EMPTY,
        ];
        let mut cars: Vec<_> = flags.iter().enumerate().map(|(i, &flags)| eo_agents::GpuAgent {
            pos: [0., 0., -(i as f32 + 1.)], scale: 1., rot: [0., 0., 0., 1.],
            flags, ..Default::default()
        }).collect();
        // A lateral slice of the cluster test admits |x| <= 0.9 * range.
        // At 63 m only the left low beam is visible (the lenses are ±0.62 m).
        for (x, flags) in [(50., LOW), (63., LOW | (1 << BROKEN_SHIFT)), (63., LOW | (2 << BROKEN_SHIFT)),
                           (64.5, LOW), (64.5, HIGH)] {
            cars.push(eo_agents::GpuAgent {
                pos: [x, 0., 0.], scale: 1., rot: [0., 0., 0., 1.], flags: DRIVEN | flags, ..Default::default()
            });
        }
        let first_bore = cars.len() as u32;
        for (flags, depth) in [
            (0, 12.), // depth bits would otherwise report two broken headlamps
            (0, 0.25), // depth bit 20 looks like the off switch
            (eo_agents::AGENT_PLAYER | DRIVEN, 1.),
            (eo_agents::AGENT_PLAYER | DRIVEN | AUTO, f64::INFINITY),
            (eo_agents::AGENT_PLAYER | DRIVEN | LOW | (3 << BROKEN_SHIFT), 1.),
            (eo_agents::AGENT_PLAYER | DRIVEN | HIGH | (1 << BROKEN_SHIFT), 12.),
        ] {
            let mut a = eo_agents::GpuAgent {
                pos: [0., 0., -5.], scale: 1., rot: [0., 0., 0., 1.],
                flags, color: 0xff00_0000, ..Default::default()
            };
            eo_agents::feed::vehicle_bore(&mut a, Some(depth));
            cars.push(a);
        }
        let n = cars.len() as u32;
        let make = |usage, contents: &[u8]| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, usage, contents });
        let module = validate("candidate uniforms", &compute_source());
        let (_, sky) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("Sky")).unwrap();
        let naga::TypeInner::Struct { members, .. } = &sky.inner else { unreachable!() };
        let right = members.iter().find(|m| m.name.as_deref() == Some("cam_right")).unwrap();
        let mut uniform = crate::sky::SkyUniform::zeroed();
        bytemuck::cast_slice_mut::<_, f32>(std::slice::from_mut(&mut uniform))[right.offset as usize / 4] = 1.;
        let sky = make(U::UNIFORM, bytemuck::bytes_of(&uniform));
        let gather = make(U::UNIFORM, &crate::sky::vehicle_gather_fixture(n));
        let mut params = vec![0u8; size_of::<LsParams>()];
        params[..size_of::<LsHeader>()].copy_from_slice(bytemuck::bytes_of(&LsHeader {
            counts: [0, 0, n, 2], tiles: [0, 0, 1, 1], ..Default::default()
        }));
        let header = make(U::UNIFORM, &params);
        let instances = make(U::STORAGE, bytemuck::cast_slice(&cars));
        let model = make(U::STORAGE, bytemuck::bytes_of(&eo_agents::GpuModel::default()));
        for enabled in [false, true] {
            let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None, source: wgpu::ShaderSource::Wgsl(compute_source_for_beams(RecordLayout::LEGACY, enabled).into()),
            });
            let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: None, module: &shader, entry_point: Some("ls_vehicles"),
                compilation_options: Default::default(), cache: None,
            });
            let candidates = make(U::STORAGE | U::COPY_SRC, &[0; 8 * CAND_CAP as usize]);
            let lists = make(U::STORAGE | U::COPY_SRC, &[0; 4 * LISTS_WORDS as usize]);
            let entries = [(0, &sky), (1, &gather), (2, &header), (10, &candidates), (11, &lists), (18, &instances), (19, &model)]
                .map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() });
            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
            let read = d.create_buffer(&wgpu::BufferDescriptor {
                label: None, size: 4 + 8 * u64::from(n), usage: U::COPY_DST | U::MAP_READ, mapped_at_creation: false,
            });
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&lists, 4 * u64::from(CAND_WORD), &read, 0, 4);
            enc.copy_buffer_to_buffer(&candidates, 0, &read, 4, 8 * u64::from(n));
            ctx.queue.submit([enc.finish()]);
            let words: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            let mut owners: Vec<_> = words[1..].chunks_exact(2).take(words[0] as usize).map(|p| p[1]).collect();
            owners.sort_unstable();
            let bore = owners.split_off(owners.partition_point(|&i| i < first_bore));
            assert_eq!(bore, if enabled { vec![13, 14, 16, 18] } else { vec![13, 14, 15, 16, 17, 18] });
            let edge = owners.split_off(owners.partition_point(|&i| i < flags.len() as u32));
            assert_eq!(owners, if enabled { vec![3, 4, 5, 6] } else { vec![0, 1, 2, 3, 4, 5, 6] });
            assert_eq!(edge, if enabled { vec![8, 10, 12] } else { vec![] });
            eprintln!("car beams enabled={enabled}, centre candidates {owners:?}, edge candidates {edge:?}");
        }
    }

    #[test]
    fn the_layout_follows_the_options() {
        let o = |l: u8, m: bool, h: u8| LightingOptions { light_shadows: l, light_shadow_moving: m, headlight_shadows: h, ..LightingOptions::OFF };
        assert_eq!(Layout::of(&o(0, false, 0)), None);
        assert_eq!(Layout::of(&o(0, true, 0)), None, "moving casters need lamps");
        // the high tier: 16 lamps, 2 headlights: 18 tiles in 5 x 4 (2560 x 2048, 10.5 MB of atlas)
        let hi = Layout::of(&o(1, false, 2)).unwrap();
        assert_eq!((hi.lamps, hi.moving, hi.heads, hi.cols, hi.rows), (16, 0, 2, 5, 4));
        assert_eq!(hi.atlas_px(), (2560, 2048));
        // hyper: 48 lamps, 4 moving, 8 headlights: 60 tiles in 8 x 8 (32 MB of atlas)
        let hy = Layout::of(&o(3, true, 8)).unwrap();
        assert_eq!((hy.lamps, hy.moving, hy.heads, hy.cols, hy.rows), (48, 4, 8, 8, 8));
        assert_eq!(hy.atlas_px(), (4096, 4096));
        assert_eq!(Layout::of(&o(0, false, 200)).unwrap().heads, MAX_HEADLIGHTS);
        for l in [hi, hy] {
            assert!(l.cols * l.rows >= l.tiles() && (l.cols - 1) * l.rows < l.tiles());
        }
        // the redraws a frame: the budget of new maps plus the moving ones and the headlights
        assert_eq!(REDRAWS, NEW_MAPS_PER_FRAME + MOVING_LAMPS + MAX_HEADLIGHTS);
    }

    /// Dispatch the real cull and prefix scan. Only the first pair hands
    /// off. Its neighbour and the static tile must keep their city ranges.
    #[test]
    fn grove_ownership_in_moving_lamp_and_headlight_lists() {
        use crate::scene::{GpuObject, LOD_LANDMARK_NEAR, ObjectKind};
        use crate::{GpuContext, GpuOptions};
        use wgpu::BufferUsages as U;

        let opts = GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP local shadow GPU readback: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let d = &ctx.device;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(compute_source().into()),
        });
        let pipeline = |name| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some(name),
            compilation_options: Default::default(), cache: None,
        });
        let cull = pipeline("ls_cull_city");
        let scan = pipeline("ls_scan");
        let buf = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage, mapped_at_creation: false,
        });
        let params = buf(std::mem::size_of::<LsParams>() as u64, U::UNIFORM | U::COPY_DST);
        let frame = buf(frame_rows() * 16, U::STORAGE | U::COPY_DST);
        let objects = buf(4 * 64, U::STORAGE | U::COPY_DST);
        let groups = buf(32, U::STORAGE | U::COPY_DST);
        let lists = buf(LISTS_WORDS as u64 * 4, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let recs = buf(RECORD_BYTES, U::STORAGE | U::COPY_SRC);
        let read = buf(lists.size() + 32, U::MAP_READ | U::COPY_DST);
        let bind = |pipe: &wgpu::ComputePipeline, inputs: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = inputs.iter().map(|&(binding, b)| wgpu::BindGroupEntry {
                binding, resource: b.as_entire_binding(),
            }).collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries,
            })
        };
        let cull_bg = bind(&cull, &[(2, &params), (8, &frame), (11, &lists), (12, &recs), (13, &objects), (14, &groups)]);
        let scan_bg = bind(&scan, &[(11, &lists), (12, &recs)]);
        let mut rows = vec![[0u32; 4]; frame_rows() as usize];
        rows[0] = [2, 2, 0, 0];
        rows[2] = [4, 0, 0, 0];
        rows[3] = [5, 1, 0, 0];
        let h = LAMP_REDRAWS as usize;
        rows[2 + h] = [6, 2, 0, 0];
        rows[3 + h] = [7, 2, 0, 0];
        // Only the second headlight faces away from both shrubs.
        rows[2 + REDRAWS as usize + (h + 1) * 6] = [1f32.to_bits(), 0, 0, (-20f32).to_bits()];
        ctx.queue.write_buffer(&frame, 0, bytemuck::cast_slice(&rows));
        ctx.queue.write_buffer(&groups, 20, &1u32.to_ne_bytes());
        let mut plant = GpuObject::new(ObjectKind::Landmark, [-1.; 3], [1.; 3], 0, 3, 0);
        plant.lod_role = LOD_LANDMARK_NEAR;
        plant.lod_group = 0;
        plant.far_first_index = 1;
        let mut owners = [plant; 4];
        for admitted in [false, true, false] {
            owners[0].far_first_index = if admitted { 2 } else { 1 };
            owners[2].far_first_index = owners[0].far_first_index;
            ctx.queue.write_buffer(&objects, 0, bytemuck::cast_slice(&owners));
            let mut header = LsHeader::default();
            header.counts[0] = 4;
            header.grove[0] = u32::from(admitted);
            ctx.queue.write_buffer(&params, 0, bytemuck::bytes_of(&header));
            if admitted {
                let draw = [0u32, 2, 123, 0, 765, 5500, 987, 0];
                ctx.queue.write_buffer(&params, std::mem::size_of::<LsHeader>() as u64, bytemuck::cast_slice(&draw));
            }
            let mut enc = d.create_command_encoder(&Default::default());
            enc.clear_buffer(&lists, 0, None);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&cull);
                pass.set_bind_group(0, &cull_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&scan);
                pass.set_bind_group(0, &scan_bg, &[]);
                pass.dispatch_workgroups(ALL_LISTS, 1, 1);
            }
            enc.copy_buffer_to_buffer(&lists, 0, &read, 0, lists.size());
            enc.copy_buffer_to_buffer(&recs, RECORD_BYTES - GROVE_CAP as u64 * 32, &read, lists.size(), 32);
            ctx.queue.submit([enc.finish()]);
            let got: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            let counts = |i: u32| {
                let w = (i * LIST_WORDS) as usize;
                (got[w], got[w + 1], got[w + 4])
            };
            assert_eq!(counts(0), if admitted { (6, 6, 18) } else { (8, 8, 24) });
            assert_eq!(counts(3), if admitted { (2, 2, 6) } else { (4, 4, 12) });
            for list in LISTS..ALL_LISTS {
                assert_eq!(counts(list), if admitted { (1, 987, 2961) } else { (0, 0, 0) });
            }
            if admitted {
                assert_eq!(&got[LISTS_WORDS as usize..], &[6, 765, 987, 5500, 123, 0, 0, 0]);
            }
        }
    }


    #[test]
    fn lamp_props_capacity_is_opt_in_and_respects_buffer_limits() {
        let [on, off] = LAMP_PROP_CAPACITY_SWITCHES.map(str::to_owned);
        assert!(!lamp_props_capacity_requested(&[]));
        assert!(lamp_props_capacity_requested(&[off.clone(), on.clone()]));
        assert!(!lamp_props_capacity_requested(&[on, off]));
        let mut limits = wgpu::Limits::default();
        limits.max_buffer_size = RecordLayout::EXTENDED.bytes();
        limits.max_storage_buffer_binding_size = RecordLayout::EXTENDED.bytes();
        assert_eq!(RecordLayout::choose(false, 16, &limits), RecordLayout::LEGACY);
        assert_eq!(RecordLayout::choose(true, 0, &limits), RecordLayout::LEGACY);
        assert_eq!(RecordLayout::choose(true, 16, &limits), RecordLayout::EXTENDED);
        limits.max_storage_buffer_binding_size -= 1;
        assert_eq!(RecordLayout::choose(true, 16, &limits), RecordLayout::LEGACY);
        limits.max_storage_buffer_binding_size += 1;
        limits.max_buffer_size -= 1;
        assert_eq!(RecordLayout::choose(true, 16, &limits), RecordLayout::LEGACY);

        for layout in [RecordLayout::LEGACY, RecordLayout::EXTENDED] {
            let mut end = 0u32;
            for list in 0..ALL_LISTS {
                assert_eq!(layout.base(list), end);
                assert_eq!(u64::from(layout.base(list)) * 32 % 256, 0);
                if list != 1 {
                    assert_eq!(layout.cap(list), RecordLayout::LEGACY.cap(list));
                }
                end += layout.cap(list);
            }
            assert_eq!(layout.bytes(), u64::from(end) * 32);
        }
        assert_eq!(RecordLayout::EXTENDED.bytes() - RECORD_BYTES, REC_CAP as u64 * 32);
        assert!(RecordLayout::LEGACY.cap(1) < 10650);
        assert!(RecordLayout::EXTENDED.cap(1) >= 10650);
    }

    #[test]
    #[ignore = "explicit local GPU record and depth-draw lookup fixture"]
    fn lamp_props_capacity_recovers_measured_demand_without_displacing_other_lists_gpu() {
        use wgpu::BufferUsages as U;
        let options = crate::GpuOptions::default();
        let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options)
            .expect("native lamp caster fixture requires a GPU adapter");
        let d = &ctx.device;
        assert_eq!(RecordLayout::choose(true, 16, &d.limits()), RecordLayout::EXTENDED);
        // The measured Pioneer lamp prop demand was 8192 + 2458.
        const DEMAND: u32 = 10650;
        let draw = crate::wgsl!("light_shadow_draw.wgsl");
        let rec_start = draw.find("struct LsRec {").unwrap();
        let rec_end = rec_start + draw[rec_start..].find("\n};").unwrap() + 3;
        let find_start = draw.find("fn ls_find(").unwrap();
        let find_end = find_start + draw[find_start..].find("\n}").unwrap() + 2;
        // Execute the actual vertex-stage lookup function against the same
        // sliced record binding used by a caster draw. The old fixed cap
        // would return the wrong record for a triangle beyond 8192.
        let lookup_source = format!(r#"
{}
const LS_REC_CAP: u32 = {REC_CAP}u;
@group(0) @binding(1) var<storage, read> ls_list: array<u32>;
@group(0) @binding(2) var<storage, read> ls_recs: array<LsRec>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;
{}
@compute @workgroup_size(1)
fn probe() {{
    let j = ls_find(ls_list[1] - 1u);
    result[0] = j;
    result[1] = ls_recs[j].payload;
}}
"#, &draw[rec_start..rec_end], &draw[find_start..find_end]);
        let lookup_module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None, source: wgpu::ShaderSource::Wgsl(lookup_source.into()),
        });
        let lookup = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &lookup_module, entry_point: Some("probe"),
            compilation_options: Default::default(), cache: None,
        });
        let buf = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage, mapped_at_creation: false,
        });
        fn range(b: &wgpu::Buffer, offset: u64, size: u64) -> wgpu::BindingResource<'_> {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: b, offset, size: std::num::NonZeroU64::new(size),
            })
        }
        for records in [RecordLayout::LEGACY, RecordLayout::EXTENDED] {
            let source = compute_source_for(records) + &format!(r#"
@compute @workgroup_size(64)
fn fixture(@builtin(global_invocation_id) id: vec3u) {{
    if (id.x < {DEMAND}u) {{
        ls_append(1u, LsRec(0u, 3u * id.x, 1u, 0, id.x, 0u, 0u, 0u));
    }}
    if (id.x == 0u) {{
        for (var list = 0u; list < LS_LISTS + 2u; list++) {{
            if (list != 1u) {{
                ls_append(list, LsRec(list, 0u, 2u, 0, 0x12340000u + list, 0u, 0u, 0u));
            }}
        }}
    }}
}}
"#);
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None, source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipe = |name| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: None, module: &module, entry_point: Some(name),
                compilation_options: Default::default(), cache: None,
            });
            let append = pipe("fixture");
            let scan = pipe("ls_scan");
            let lists = buf(LISTS_WORDS as u64 * 4, U::STORAGE | U::COPY_SRC);
            let recs = buf(records.bytes(), U::STORAGE | U::COPY_SRC);
            let result = buf(8, U::STORAGE | U::COPY_SRC);
            let read = buf(lists.size() + recs.size() + result.size(), U::MAP_READ | U::COPY_DST);
            let entries = [
                wgpu::BindGroupEntry { binding: 11, resource: lists.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: recs.as_entire_binding() },
            ];
            let bind = |pipe: &wgpu::ComputePipeline| d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries,
            });
            let groups = [bind(&append), bind(&scan)];
            let draw_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &lookup.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: range(&lists, u64::from(LIST_WORDS) * 4, u64::from(LIST_WORDS) * 4) },
                    wgpu::BindGroupEntry { binding: 2, resource: range(&recs, u64::from(records.base(1)) * 32, u64::from(records.cap(1)) * 32) },
                    wgpu::BindGroupEntry { binding: 3, resource: result.as_entire_binding() },
                ],
            });
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&append);
                pass.set_bind_group(0, &groups[0], &[]);
                pass.dispatch_workgroups(DEMAND.div_ceil(64), 1, 1);
                pass.set_pipeline(&scan);
                pass.set_bind_group(0, &groups[1], &[]);
                pass.dispatch_workgroups(ALL_LISTS, 1, 1);
                pass.set_pipeline(&lookup);
                pass.set_bind_group(0, &draw_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&lists, 0, &read, 0, lists.size());
            enc.copy_buffer_to_buffer(&recs, 0, &read, lists.size(), recs.size());
            enc.copy_buffer_to_buffer(&result, 0, &read, lists.size() + recs.size(), result.size());
            ctx.queue.submit([enc.finish()]);
            let words: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            let (lists, words) = words.split_at(LISTS_WORDS as usize);
            let (recs, lookup) = words.split_at((records.bytes() / 4) as usize);
            let rec = |list, i| &recs[(records.base(list) as usize + i) * 8..][..8];
            let stored = DEMAND.min(records.cap(1));
            for list in 0..ALL_LISTS {
                let a = &lists[(list * LIST_WORDS) as usize..];
                if list == 1 {
                    assert_eq!((a[0], a[1], a[4], a[5]), (DEMAND, stored, 3 * stored, 1));
                } else {
                    assert_eq!((a[0], a[1], a[4], a[5]), (1, 2, 6, 1));
                    assert_eq!(rec(list, 0), &[list, 0, 2, 0, 0x12340000 + list, 0, 0, 0]);
                }
            }
            let mut ids = Vec::with_capacity(stored as usize);
            for i in 0..stored as usize {
                let r = rec(1, i);
                assert_eq!(r[6], i as u32, "incorrect scan prefix at {i}");
                assert_eq!(r[2], 1);
                assert_eq!(r[1], 3 * r[4]);
                assert!(r[4] < DEMAND);
                ids.push(r[4]);
            }
            assert_eq!(lookup, &[stored - 1, rec(1, stored as usize - 1)[4]]);
            ids.sort_unstable();
            assert!(ids.windows(2).all(|pair| pair[0] != pair[1]));
            if records == RecordLayout::EXTENDED {
                assert_eq!(ids, (0..DEMAND).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn the_records_layouts_match() {
        // the structs the shaders copy (sizes as their Rust sources have them).
        assert_eq!(std::mem::size_of::<crate::props::GpuPropInstance>(), 48);
        assert_eq!(std::mem::size_of::<crate::props_lib::GpuPropModel>(), 64);
        assert_eq!(std::mem::size_of::<crate::props_lib::GpuPropMesh>(), 32);
        assert_eq!(std::mem::size_of::<eo_agents::GpuAgent>(), 64);
        assert_eq!(std::mem::size_of::<crate::scene::GpuObject>(), 64);
        assert_eq!(std::mem::size_of::<crate::sky::GpuLight>(), 64);
        let m = validate("compute", &compute_source());
        let size = |name: &str| m.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).map(|(_, t)| t.inner.size(m.to_ctx())).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(size("LsPrInstance"), 48);
        assert_eq!(size("LsPrModel"), 64);
        assert_eq!(size("LsPrMesh"), 32);
        assert_eq!(size("LsAgAgent"), 64);
        assert_eq!(size("LsAgModel"), std::mem::size_of::<eo_agents::GpuModel>() as u32);
        assert_eq!(size("LsAgMesh"), std::mem::size_of::<eo_agents::GpuMesh>() as u32);
        assert_eq!(size("LsObject"), 64);
        assert_eq!(size("LsLight"), 64);
        assert_eq!(size("LsParams"), std::mem::size_of::<LsParams>() as u32);
        assert_eq!(size("LsFrame"), (frame_rows() * 16) as u32);
        assert_eq!(size("LsRec"), 32);
        // the sky's light parameters as the gather declares them (sky.rs composes it: its `// sf:` blocks
        // resolved; the market's row, `--supermarket`, after these, is not the shadows' to read)
        let sky = naga::front::wgsl::parse_str(&format!("{}\n{}\nconst LT_TILE_M: f32 = 1.0;\n{}{}", crate::wgsl!("sky_common.wgsl"), crate::sky::sea_wgsl(), crate::shop_lights::wgsl() + &crate::sky::cine_lamps_wgsl(true) + &crate::sky::night_photometry_wgsl() + &crate::sky::lamp_bounce_wgsl() + &crate::sky::lamp_units_wgsl(), crate::look::sf_select(crate::wgsl!("sky_lights.wgsl")))).unwrap();
        let lt = sky.types.iter().find(|(_, t)| t.name.as_deref() == Some("LtParams")).map(|(_, t)| t.inner.size(sky.to_ctx())).unwrap();
        assert_eq!(size("LsLt"), lt);
        assert_eq!(size("LsLt") as usize, crate::sky::vehicle_gather_fixture(0).len());
    }
}

#[cfg(test)]
mod bias_tests {
    use super::*;

    /// `ls_light_visibility` for a lamp's map, in the map's own plane (x across, z down the
    /// axis): a caster `plate(x) -> depth`, a receiver point and its normal.
    fn visibility(plate: impl Fn(f32) -> f32, p: [f32; 2], n: [f32; 2]) -> f32 {
        let tn = LAMP_HALF_ANGLE_DEG.to_radians().tan();
        let per_m = 2.0 * tn / TILE_PX as f32;
        let slope = n[0].abs();
        let d = (NORMAL_OFFSET_FLAT_TEXELS + NORMAL_OFFSET_TEXELS * slope) * per_m * p[1];
        let q = [p[0] + n[0] * d, p[1] + n[1] * d];
        // the depth a texel holds: where its ray meets the caster
        let texel = |i: f32| {
            let u = (i + 0.5) / TILE_PX as f32 * 2.0 - 1.0;
            let mut z = q[1];
            for _ in 0..40 {
                z = plate(u * tn * z);
            }
            z
        };
        let at = (q[0] / (q[1] * tn) * 0.5 + 0.5) * TILE_PX as f32 - 0.5;
        let lit = |i: f32| f32::from(u8::from(q[1] - DEPTH_BIAS_M <= texel(i)));
        [-PCF_TEXELS, PCF_TEXELS]
            .map(|h| {
                let c = at + h;
                let (i, f) = (c.floor(), c - c.floor());
                lit(i) * (1.0 - f) + lit(i + 1.0) * f
            })
            .iter()
            .sum::<f32>()
            / 2.0
    }

    /// A car's roof (curved, 3 m radius) under a lamp, tilted 15, 45 and 75 degrees to the map's
    /// image, shadows none of itself; the road 15 cm under a level plate is dark.
    #[test]
    fn a_curved_plate_does_not_shadow_itself_and_a_low_gap_stays_dark() {
        for tilt in [0.0f32, 15.0, 45.0, 75.0] {
            let k = tilt.to_radians().tan();
            // depth down the axis: 7.4 m at the middle (a 8.84 m lamp over a 1.45 m roof)
            let plate = move |x: f32| 7.4 - k * (x - 0.6) + (x - 0.6) * (x - 0.6) / (2.0 * 3.0);
            for step in -10..=10 {
                let x = 0.6 + step as f32 * 0.013;
                let dz = -k + (x - 0.6) / 3.0;
                let len = (1.0 + dz * dz).sqrt();
                // the normal toward the lamp
                let n = [dz / len, -1.0 / len];
                let v = visibility(plate, [x, plate(x)], n);
                assert!(v > 0.999, "tilt {tilt}: {v} at {x}");
            }
        }
        for h in [8.84f32, 12.0] {
            let ground = visibility(|_| h - 0.15, [1.3, h], [0.0, -1.0]);
            assert_eq!(ground, 0.0, "15 cm under a plate, lamp {h} m up");
        }
    }
}
