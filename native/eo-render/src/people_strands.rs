//! True Metal GPU 3D Strand Hair Renderer (`--strand-hair`).
//!
//! Consumes compact binary `.eohair` grooms (`#207`/`#209`) for scalp hair, 3D strand
//! eyebrows, curved 3D eyelashes, and facial stubble/beards:
//! 1. **Compute Skin & Sway (`strand_sim_cs`):** Skins every strand root directly from
//!    the live morphed+skinned LOD0 `hero_out` triangle + barycentrics,
//!    integrates damped spring inertia & SF breeze sway with teleport-snap & skull-sphere
//!    collision protection.
//! 2. **Deep Opacity Map (`384x384`, 4 transmittance slabs):** Soft volumetric hair-on-hair
//!    and hair-on-forehead self-shadowing from the key/sun direction.
//! 3. **Camera-Facing Tapered Micro-Ribbon Draw (`strand_core` + `strand_fringe`):**
//!    Minimum `>= 1.15 px` AA width with sub-pixel coverage compensation, distance-based
//!    prefix strand thinning (`100%` 0-6 m -> `50%` 6-11 m -> `25%` 11-16 m -> baked card
//!    proxy > 16 m), Marschner `R / TT / TRT` + Dual-Scattering, and night energy safety.
//!
//! Zero cost (`0` bytes, `0` pipelines, `0` passes) when `HeroPeopleFeatures::strand_hair`
//! is off (`medium` default).

use crate::camera::Camera;
use crate::look::{HDR_FORMAT, LookGpu};
use crate::people_hero::{HERO_MAX_INSTANCES, HeroInstanceData, HeroPeopleFeatures};
use crate::{DEPTH_FORMAT, IDS_FORMAT};
use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::sync::Mutex;

mod order;
mod stacks;
pub use stacks::{EARLY_SWITCHES as RECORD_EARLY_SWITCHES, SPREAD_SWITCHES, SWITCHES as STACKS_SWITCHES};

pub const STRAND_MAX_JOBS: usize = 256;

/// Retain the exact job IDs issued by the main opaque strand pass. A
/// scheduled groom can be omitted because its core cannot cover a sample.
#[derive(Clone, Copy, Default)]
pub struct StrandCameraDraws {
    pub core: u32,
    pub fringe: u32,
    pub resolved: u32,
    pub stacks: bool,
    jobs: [u64; STRAND_MAX_JOBS.div_ceil(64)],
}

impl StrandCameraDraws {
    fn core_job(&mut self, job: u32) {
        self.core += 1;
        self.jobs[job as usize / 64] |= 1 << (job % 64);
    }

    fn issued(&self, job: u32) -> bool {
        self.jobs[job as usize / 64] & (1 << (job % 64)) != 0
    }
}

pub const STRAND_SIM_VERT_CAP: u32 = 1_835_008; // ~183k live strands @ 10 verts (84 MiB live+prev only when ON; +0 B on medium)
pub const STRAND_DOM_SIZE: u32 = 384;
pub const EOHAIR_MAGIC: [u8; 4] = *b"EOHR";
pub const EOHAIR_VERSION: u32 = 1;

#[inline]
fn pack_f16x4(v: [f32; 4]) -> [u32; 2] {
    let x = crate::people_hero::f32_to_f16_bits(v[0]) as u32;
    let y = crate::people_hero::f32_to_f16_bits(v[1]) as u32;
    let z = crate::people_hero::f32_to_f16_bits(v[2]) as u32;
    let w = crate::people_hero::f32_to_f16_bits(v[3]) as u32;
    [x | (y << 16), z | (w << 16)]
}

/// (`--strand-core-skip` / `--no-strand-core-skip`, off) Leave out the measured
/// scalp's city-pass core draw while none of its fragments can survive.
pub const CORE_SKIP_SWITCHES: [&str; 2] = ["--strand-core-skip", "--no-strand-core-skip"];

/// Whether `arg` is one of this module's switches, for eo-app's command line.
pub fn accepts(arg: &str) -> bool {
    [CORE_SKIP_SWITCHES, STACKS_SWITCHES, RECORD_EARLY_SWITCHES, SPREAD_SWITCHES].as_flattened().contains(&arg)
}

/// Whether the scalp may copy the scene's depth (`--strand-stacks`).
pub(crate) fn copies_depth() -> bool {
    stacks::switch()
}

/// The switch, or the lab's `strand_core_skip` while it is set.
fn core_skip_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        std::env::args().filter(|a| CORE_SKIP_SWITCHES.contains(&a.as_str())).last().is_some_and(|a| a == CORE_SKIP_SWITCHES[0])
    });
    crate::lab::toggle_bool("strand_core_skip", on)
}

/// How far a measured scalp knot can be from the live eye midpoint, in metres
/// at unit scale. The pinned groom's rest knots are all within 0.214 m and are
/// rigid to their root triangle (stiffness 1); the rest covers live skinning.
const MEASURED_KNOT_REACH: f32 = 0.45;
/// The most coverage a skipped core draw may still reach. `strand_core_eval`
/// keeps a measured fragment only from 0.99.
const CORE_SKIP_MAX_COVERAGE: f32 = 0.98;

/// Whether no fragment of a measured core draw can survive. A measured
/// fragment's coverage is the overlap of its pixel with the shaft, at most
/// `2 * radius_px`, and `radius_px = radius * focal_y / distance` at the knots.
fn measured_core_is_empty(head_distance: f32, scale: f32, max_radius_mm: f32, focal_y: f32) -> bool {
    let nearest = head_distance - MEASURED_KNOT_REACH * scale;
    let radius = max_radius_mm * 0.001 * scale;
    nearest > 0.0 && radius.is_finite() && 2.0 * radius * focal_y < CORE_SKIP_MAX_COVERAGE * nearest
}

/// Two-pass fair-share strand budget allocator for crowded scenes (e.g. 16 simultaneous subjects).
///
/// Each entry in `demands` is `(kind, desired_strands, verts_per_strand)`.
/// - When total demand fits inside `vert_cap`, every job keeps 100% of `desired_strands` (bit-identical to Phase 1!).
/// - When demand exceeds `vert_cap`, tiny essential facial grooms (`eyebrow`/`eyelash`/`stubble`/`beard`) are
///   reserved first (up to 25% of `vert_cap`), and the remaining vertex budget is distributed proportionally across
///   all scalp jobs so NO visible hero is ever truncated bald!
pub fn allocate_fair_strand_budgets(demands: &[(u32, u32, u32)], vert_cap: u32) -> Vec<u32> {
    let n = demands.len();
    if n == 0 || vert_cap == 0 {
        return vec![0; n];
    }
    let mut facial_verts = 0u64;
    let mut scalp_verts = 0u64;
    for &(kind, desired, vps) in demands {
        let v = desired as u64 * vps.max(2) as u64;
        if kind == STRAND_KIND_SCALP {
            scalp_verts += v;
        } else {
            facial_verts += v;
        }
    }
    let total_verts = facial_verts + scalp_verts;
    if total_verts <= vert_cap as u64 {
        return demands.iter().map(|&(_, d, _)| d).collect();
    }

    let facial_cap = (vert_cap as u64 / 4).min(facial_verts);
    let facial_scale = if facial_verts > facial_cap && facial_verts > 0 {
        facial_cap as f64 / facial_verts as f64
    } else {
        1.0
    };
    let mut out = vec![0u32; n];
    let mut used = 0u32;

    // Pass 1: allocate facial detail grooms first (guarantees brows/lashes/beards on every close-up citizen).
    for (i, &(kind, desired, vps)) in demands.iter().enumerate() {
        if kind == STRAND_KIND_SCALP || desired == 0 {
            continue;
        }
        let vps = vps.max(2);
        let target = ((desired as f64 * facial_scale).floor() as u32).clamp(1, desired);
        let rem = vert_cap.saturating_sub(used) / vps;
        let alloc = target.min(rem);
        out[i] = alloc;
        used += alloc * vps;
    }

    // Pass 2: distribute all remaining vertex budget proportionally across every active scalp groom.
    let scalp_rem_cap = vert_cap.saturating_sub(used);
    let scalp_scale = if scalp_verts > 0 {
        (scalp_rem_cap as f64 / scalp_verts as f64).min(1.0)
    } else {
        0.0
    };
    for (i, &(kind, desired, vps)) in demands.iter().enumerate() {
        if kind != STRAND_KIND_SCALP || desired == 0 {
            continue;
        }
        let vps = vps.max(2);
        let target = ((desired as f64 * scalp_scale).floor() as u32).clamp(1, desired);
        let rem = vert_cap.saturating_sub(used) / vps;
        let alloc = target.min(rem);
        out[i] = alloc;
        used += alloc * vps;
    }
    out
}

pub use eo_agents::{
    EOHAIR_KIND_BEARD, EOHAIR_KIND_EYEBROW, EOHAIR_KIND_EYELASH, EOHAIR_KIND_SCALP, EOHAIR_KIND_STUBBLE,
    EoHairStrand, HeroStrandGroom, HeroStrandInstance,
};

pub const STRAND_KIND_SCALP: u32 = EOHAIR_KIND_SCALP;
pub const STRAND_KIND_EYEBROW: u32 = EOHAIR_KIND_EYEBROW;
pub const STRAND_KIND_EYELASH: u32 = EOHAIR_KIND_EYELASH;
pub const STRAND_KIND_STUBBLE: u32 = EOHAIR_KIND_STUBBLE;
pub const STRAND_KIND_BEARD: u32 = EOHAIR_KIND_BEARD;

/// CPU groom payload uploaded into the contiguous GPU strand catalog.
#[derive(Clone, Debug, Default)]
pub struct StrandGroomInput {
    pub kind: u32,
    pub flags: u32,
    pub verts_per_strand: u32,
    pub default_color_lin: [f32; 3],
    pub strands: Vec<EoHairStrand>,
    pub control_verts: Vec<[f32; 4]>,
}

impl From<&HeroStrandGroom> for StrandGroomInput {
    fn from(g: &HeroStrandGroom) -> Self {
        Self {
            kind: g.kind,
            flags: g.flags,
            verts_per_strand: g.verts_per_strand,
            default_color_lin: g.default_color_lin,
            strands: g.strands.clone(),
            control_verts: g.control_verts.clone(),
        }
    }
}

/// Parse a binary `.eohair` file matching the locked `#207` format (accepting 64, 72, or 80 byte header).
pub fn parse_eohair(bytes: &[u8]) -> Result<StrandGroomInput> {
    if bytes.len() < 64 {
        bail!("eohair truncated: {} bytes < 64 header", bytes.len());
    }
    if bytes[0..4] != EOHAIR_MAGIC {
        bail!("eohair bad magic: {:?}", &bytes[0..4]);
    }
    let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let f32_at = |off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let version = u32_at(4);
    if version != EOHAIR_VERSION {
        bail!("eohair unsupported version {version} (expected {EOHAIR_VERSION})");
    }
    let kind = u32_at(8);
    let flags = u32_at(12);
    let strand_count = u32_at(16) as usize;
    let verts_per_strand = u32_at(20);
    if verts_per_strand < 2 || verts_per_strand > 16 {
        bail!("eohair invalid verts_per_strand={verts_per_strand} (expected 2..=16)");
    }
    let strands_bytes = strand_count * 32;
    let verts_count = strand_count * verts_per_strand as usize;
    let verts_bytes = verts_count * 16;
    let body_bytes = strands_bytes + verts_bytes;
    let (hdr_len, default_color_lin) = if bytes.len() == 64 + body_bytes {
        let r = f32_at(56);
        let g = f32_at(60);
        let c = if r.is_finite() && g.is_finite() && (0.0..=2.0).contains(&r) && (0.0..=2.0).contains(&g) {
            [r, g, (g * 0.72).clamp(0.0, 1.0)]
        } else {
            [0.14, 0.09, 0.06]
        };
        (64usize, c)
    } else if bytes.len() == 72 + body_bytes || bytes.len() == 80 + body_bytes {
        (bytes.len() - body_bytes, [f32_at(56), f32_at(60), f32_at(64)])
    } else {
        bail!("eohair size mismatch: {} bytes for {} strands x {} verts (body {body_bytes})", bytes.len(), strand_count, verts_per_strand);
    };
    let mut strands = vec![EoHairStrand::default(); strand_count];
    bytemuck::cast_slice_mut(&mut strands).copy_from_slice(&bytes[hdr_len..hdr_len + strands_bytes]);
    let mut control_verts = vec![[0.0f32; 4]; verts_count];
    bytemuck::cast_slice_mut(&mut control_verts).copy_from_slice(&bytes[hdr_len + strands_bytes..hdr_len + body_bytes]);
    Ok(StrandGroomInput { kind, flags, verts_per_strand, default_color_lin, strands, control_verts })
}

/// Smooth distance strand-thinning fraction in `[0.0 ..= 1.0]` (`100%` 0-6 m -> `50%` 6-11 m ->
/// `25%` 11-16 m -> `0%` > 16 m for scalp hair; tighter range for brows/lashes/stubble/beards).
pub fn strand_keep_ratio(dist_m: f32, kind: u32) -> f32 {
    if !dist_m.is_finite() || dist_m < 0.0 {
        return 0.0;
    }
    if kind == STRAND_KIND_SCALP {
        if dist_m <= 6.0 {
            1.0
        } else if dist_m <= 11.0 {
            let t = (dist_m - 6.0) / 5.0;
            1.0 - 0.50 * t
        } else if dist_m <= 16.0 {
            let t = (dist_m - 11.0) / 5.0;
            0.50 - 0.25 * t
        } else {
            0.0
        }
    } else if dist_m <= 4.5 {
        1.0
    } else if dist_m <= 9.5 {
        let t = (dist_m - 4.5) / 5.0;
        1.0 - 0.65 * t
    } else {
        0.0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct StrandJobGpu {
    hero_slot: u32,
    hero_dst_base: u32,
    face_first_index: u32,
    src_strand_base: u32,
    src_vert_base: u32,
    dst_vert_base: u32,
    active_strands: u32,
    verts_per_strand: u32,
    params: [f32; 4],
    color_tint: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<StrandJobGpu>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct StrandSimUniform {
    counts: [u32; 4],
    wind_time: [f32; 4],
    phys: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct HeroStrandDomUniform {
    pub light_vp: [[f32; 4]; 4],
    pub params: [f32; 4],
    pub bounds: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<HeroStrandDomUniform>() == 96);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct StrandDrawUniform {
    screen: [f32; 4],
}

const DOM_REACH_M: f32 = 14.;
const PORTRAIT_FIBRES: u32 = 4_608;
const PORTRAIT_KNOTS: u32 = PORTRAIT_FIBRES * order::KNOTS;
const LIVE_BYTES: u64 = STRAND_SIM_VERT_CAP as u64 * 32;
const JOB_BYTES: u64 = (STRAND_MAX_JOBS * std::mem::size_of::<StrandJobGpu>()) as u64;

fn strand_resource_bytes(roots: u64, controls: u64, knots: u32) -> u64 {
    let uniforms = std::mem::size_of::<StrandSimUniform>()
        + std::mem::size_of::<HeroStrandDomUniform>()
        + std::mem::size_of::<StrandDrawUniform>();
    // One single-sample Depth32Float and one Rgba16Float, both without mips.
    let dom = u64::from(STRAND_DOM_SIZE).pow(2) * (4 + 8);
    u64::from(knots) * (32 + 16) + JOB_BYTES + uniforms as u64 + dom + roots + controls
}

#[derive(Clone, Copy, Debug)]
struct GroomMeta {
    kind: u32,
    measured: bool,
    strand_offset: u32,
    strand_count: u32,
    vert_offset: u32,
    verts_per_strand: u32,
    default_color_lin: [f32; 3],
    /// The widest knot radius as uploaded (f16), in the fourth component's unit (mm when measured).
    max_radius: f32,
}

#[derive(Clone, Copy, Debug)]
struct ActiveDraw {
    measured: bool,
    /// The measured core draw can produce no fragment this frame (`measured_core_is_empty`).
    core_empty: bool,
    ordered: bool,
    job_idx: u32,
    hero_slot: u32,
    active_strands: u32,
    vert_count: u32,
    dom_vert_count: u32,
    casts_dom: bool,
}

pub(super) fn supported(limits: wgpu::Limits) -> bool {
    LIVE_BYTES <= limits.max_buffer_size && LIVE_BYTES <= u64::from(limits.max_storage_buffer_binding_size)
        && limits.max_storage_buffers_per_shader_stage >= 8
}

/// Morph and strand jobs use the compact slot, while rig_info.x retains
/// the original palette index. Drop jobs for rejected and invisible heroes.
pub(super) fn compact_jobs(input: &[HeroStrandInstance], slots: &[Option<u32>]) -> Vec<HeroStrandInstance> {
    input.iter().filter_map(|job| {
        let hero_slot = (*slots.get(job.hero_slot as usize)?)?;
        Some(HeroStrandInstance { hero_slot, ..*job })
    }).collect()
}

fn all_fit(demands: &[(u32, u32, u32)], capacity: u32) -> bool {
    let mut left = u64::from(capacity);
    for &(_, n, knots) in demands {
        let Some(next) = left.checked_sub(u64::from(n) * u64::from(knots)) else { return false };
        left = next;
    }
    true
}

#[derive(Clone, Copy)]
struct Scalp {
    index: usize,
    head: Vec3,
    distance: f32,
    limit: u32,
}

// The hero upload compacts only source-mesh jobs. A portrait lens can
// resolve the full head beyond the usual 4 m, up to the opacity map's reach.
// Reject unresolved heads before ranking so they cannot hide a usable one.
fn select_scalp(
    jobs: &[HeroStrandInstance], catalog: &[GroomMeta], visible_heads: &[Option<Vec3>],
    eye: Vec3, portrait: Option<(&[HeroInstanceData], f32)>,
) -> Option<Scalp> {
    jobs.iter().enumerate().filter_map(|(index, job)| {
        let g = catalog.get(job.groom_id as usize)?;
        if !g.measured || g.strand_count == 0 { return None; }
        let slot = job.hero_slot as usize;
        let head = (*visible_heads.get(slot)?)?;
        let distance = eye.distance(head);
        if !distance.is_finite() || distance > DOM_REACH_M { return None; }
        let limit = if let Some((instances, focal_y)) = portrait
            && job.flags & crate::people_hero::HERO_JOB_PORTRAIT != 0
        {
            let scale = instances.get(slot)?.pos_scale[3].max(0.25);
            portrait_fibres(distance, scale, focal_y).min(g.strand_count)
        } else if distance < 4. {
            g.strand_count
        } else {
            return None;
        };
        (limit > 0).then_some(Scalp { index, head, distance, limit })
    }).min_by(|a, b| a.distance.total_cmp(&b.distance))
}

fn preprocess_ifdef(src: &str, key: &str) -> String {
    let start_tag = format!("#ifdef_{key}");
    let mut out = String::with_capacity(src.len());
    let mut active = true;
    for line in src.lines() {
        let t = line.trim();
        if t.starts_with("#ifdef_") {
            active = t == start_tag;
            continue;
        }
        if t.starts_with("#endif_") {
            active = true;
            continue;
        }
        if active {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub fn sim_shader_source() -> String {
    preprocess_ifdef(crate::wgsl!("people_hero_strands.wgsl"), "sim")
}

pub fn order_shader_source() -> String {
    crate::wgsl!("people_strands/order.wgsl").to_string()
}

pub fn dom_shader_source() -> String {
    preprocess_ifdef(crate::wgsl!("people_hero_strands.wgsl"), "dom")
}

pub fn draw_shader_source(features: HeroPeopleFeatures, debug_ids: bool) -> String {
    let header = format!(
        "{}\n{}\n{}\n{}\n{}\n",
        crate::look::look_common_source(),
        features.wgsl_consts(),
        crate::lamp_beams::splice(crate::wgsl!("people_hero_common.wgsl").to_string()),
        crate::wgsl!("people_hero_collection.wgsl"),
        crate::people_hero::hero_ambient_source(),
    );
    let body = preprocess_ifdef(crate::wgsl!("people_hero_strands.wgsl"), "draw");
    let ids = if debug_ids {
        "\nstruct HeroIdsOut { @location(0) color: vec4<f32>, @location(1) ids: vec2<u32> };\n\
         @fragment fn strand_core_fs_ids(in: StrandVertOut) -> HeroIdsOut { var o: HeroIdsOut; o.color = strand_core_eval(in); o.ids = vec2<u32>(0xffffffffu, 0xffffffffu); return o; }\n\
         @fragment fn strand_fringe_fs_ids(in: StrandVertOut) -> HeroIdsOut { var o: HeroIdsOut; o.color = strand_fringe_eval(in); o.ids = vec2<u32>(0xffffffffu, 0xffffffffu); return o; }\n"
    } else {
        ""
    };
    crate::people_hero::bounce_light::apply(format!("{header}{body}\n{ids}"))
}

fn measured_shader_source(features: HeroPeopleFeatures, debug_ids: bool) -> String {
    let mut source = draw_shader_source(features, debug_ids);
    source.push_str(crate::wgsl!("city_probe/scalp/measured.wgsl"));
    source
}

/// (`--strand-stacks`) The draw module with the pass that records and shades its fragments
/// apart, for lists of `list` records.
pub fn stacks_draw_source(features: HeroPeopleFeatures, list: u32) -> String {
    let mut source = draw_shader_source(features, false);
    source.push_str(&stacks::constants(list));
    source.push_str(crate::wgsl!("people_strands/stacks_draw.wgsl"));
    source
}

/// (`--strand-stacks`) The passes that order and blend the recorded fragments.
pub fn stacks_order_source(list: u32) -> String {
    let mut source = stacks::constants(list);
    source.push_str(crate::wgsl!("people_strands/stacks.wgsl"));
    source
}

struct CatalogBuffers {
    strands: wgpu::Buffer,
    control_verts: wgpu::Buffer,
    grooms: Vec<GroomMeta>,
    sim_bg: wgpu::BindGroup,
    draw_bg: wgpu::BindGroup,
}

#[derive(Default)]
struct FrameState {
    total_strands: u32,
    active_draws: Vec<ActiveDraw>,
    dom_active: bool,
    dom_generation: u64,
    // Exact measured slot in the DOM uniform written by this preparation.
    measured_dom_slot: Option<u32>,
    frame_index: u32,
    last_cam: Option<Vec3>,
    snap_pending: bool,
}

impl FrameState {
    fn prepare_camera(&mut self, eye: Vec3) -> bool {
        self.snap_pending |= self.last_cam.is_none_or(|p| p.distance(eye) > 8.0);
        self.last_cam = Some(eye);
        self.snap_pending
    }

    // Empty or unencoded preparations must not consume a pending snap.
    fn begin_dispatch(&mut self) -> Option<(u32, bool, Vec<ActiveDraw>)> {
        if self.total_strands == 0 { return None; }
        self.snap_pending = false;
        Some((self.total_strands, self.dom_active, self.active_draws.clone()))
    }
}

// The attached curl mass already covers the scalp. Add a stable prefix of
// the priority-sorted fibres as their spacing becomes resolvable. At most
// one 16-knot fibre per 80 pixels of the projected head square, with a
// fixed upper bound. The mesh alone is sufficient at gameplay distance.
fn portrait_fibres(distance: f32, scale: f32, focal_y: f32) -> u32 {
    let head_px = 0.24 * scale * focal_y / distance.max(0.05);
    let area = (head_px * head_px - 224.0 * 224.0).max(0.0);
    ((area / 80.) as u32).min(PORTRAIT_FIBRES)
}

pub struct PeopleStrandsGpu {
    portrait: bool,
    sim_bgl: wgpu::BindGroupLayout,
    sim_pipe: wgpu::ComputePipeline,
    dom_depth_pipe: wgpu::RenderPipeline,
    dom_depth_bg: wgpu::BindGroup,
    dom_accum_pipe: wgpu::RenderPipeline,
    dom_accum_bg: wgpu::BindGroup,
    draw_bgl: wgpu::BindGroupLayout,
    core_pipe: wgpu::RenderPipeline,
    fringe_pipe: wgpu::RenderPipeline,
    resolved_pipe: Option<wgpu::RenderPipeline>,
    ordered: Option<(order::Order, wgpu::RenderPipeline)>,
    stacks: Option<stacks::Stacks>,
    scalp_study: Option<crate::city_probe::scalp::study::Resources>,
    core_ids_pipe: Option<wgpu::RenderPipeline>,
    fringe_ids_pipe: Option<wgpu::RenderPipeline>,

    sim_u_buf: wgpu::Buffer,
    jobs_buf: wgpu::Buffer,
    live_verts_buf: wgpu::Buffer,
    prev_pos_buf: wgpu::Buffer,
    pub dom_u_buf: wgpu::Buffer,
    draw_u_buf: wgpu::Buffer,

    _dom_depth_tex: wgpu::Texture,
    pub dom_depth_view: wgpu::TextureView,
    _dom_slab_tex: wgpu::Texture,
    pub dom_slab_view: wgpu::TextureView,

    hero_out_buf: wgpu::Buffer,
    ag_indices_buf: wgpu::Buffer,
    hero_instances_buf: wgpu::Buffer,

    catalog: Mutex<CatalogBuffers>,
    state: Mutex<FrameState>,
}

impl PeopleStrandsGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d: &wgpu::Device,
        q: &wgpu::Queue,
        features: HeroPeopleFeatures,
        hero_bgl: &wgpu::BindGroupLayout,
        look_bgl: &wgpu::BindGroupLayout,
        hero_out_buf: &wgpu::Buffer,
        ag_indices_buf: &wgpu::Buffer,
        hero_instances_buf: &wgpu::Buffer,
        sample_count: u32,
        debug_ids: bool,
        measured_scalp: bool,
        portrait_only: bool,
    ) -> Self {
        Self::new_with_taps(false, d, q, features, hero_bgl, look_bgl, hero_out_buf, ag_indices_buf,
            hero_instances_buf, sample_count, debug_ids, measured_scalp, portrait_only)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_taps(
        lamp_taps: bool,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        features: HeroPeopleFeatures,
        hero_bgl: &wgpu::BindGroupLayout,
        look_bgl: &wgpu::BindGroupLayout,
        hero_out_buf: &wgpu::Buffer,
        ag_indices_buf: &wgpu::Buffer,
        hero_instances_buf: &wgpu::Buffer,
        sample_count: u32,
        debug_ids: bool,
        measured_scalp: bool,
        portrait_only: bool,
    ) -> Self {
        // Mixed catalogs reserve all of the shared pool for the cast.
        // A cast of measured scalps submits the nearest prefix once.
        let capacity = if features.people_portrait && portrait_only {
            PORTRAIT_KNOTS
        } else { STRAND_SIM_VERT_CAP };
        let cs = wgpu::ShaderStages::COMPUTE;
        let vs = wgpu::ShaderStages::VERTEX;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let storage_ro = |b, vis| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let storage_rw = |b, vis| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let uniform = |b, vis| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };

        let sim_u_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-sim-u"),
            size: std::mem::size_of::<StrandSimUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let jobs_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-jobs"),
            size: JOB_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let live_verts_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-live"),
            size: u64::from(capacity) * 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let prev_pos_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-prev"),
            size: u64::from(capacity) * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dom_u_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-dom-u"),
            size: std::mem::size_of::<HeroStrandDomUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        q.write_buffer(&dom_u_buf, 0, bytemuck::bytes_of(&HeroStrandDomUniform::default()));
        let draw_u_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-draw-u"),
            size: std::mem::size_of::<StrandDrawUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dom_depth_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("hero-strands-dom-depth"),
            size: wgpu::Extent3d { width: STRAND_DOM_SIZE, height: STRAND_DOM_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dom_depth_view = dom_depth_tex.create_view(&Default::default());
        let dom_slab_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("hero-strands-dom-slab"),
            size: wgpu::Extent3d { width: STRAND_DOM_SIZE, height: STRAND_DOM_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dom_slab_view = dom_slab_tex.create_view(&Default::default());

        // 1. Compute simulation pipeline (`strand_sim_cs`)
        let sim_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("people_hero_strands_sim.wgsl"),
            source: wgpu::ShaderSource::Wgsl(sim_shader_source().into()),
        });
        let sim_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-strands-sim-bgl"),
            entries: &[
                uniform(0, cs),
                storage_ro(1, cs),
                storage_ro(2, cs),
                storage_ro(3, cs),
                storage_ro(4, cs),
                storage_ro(5, cs),
                storage_ro(6, cs),
                storage_rw(7, cs),
                storage_rw(8, cs),
            ],
        });
        let sim_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero-strands-sim-layout"), bind_group_layouts: &[Some(&sim_bgl)], immediate_size: 0 });
        let sim_pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hero-strands-sim"),
            layout: Some(&sim_layout),
            module: &sim_mod,
            entry_point: Some("strand_sim_cs"),
            compilation_options: Default::default(),
            cache: None,
        });

        // 2. Deep Opacity Map (`256x256` depth + 4-layer additive transmittance slab)
        let dom_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("people_hero_strands_dom.wgsl"),
            source: wgpu::ShaderSource::Wgsl(dom_shader_source().into()),
        });
        let dom_depth_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-strands-dom-depth-bgl"),
            entries: &[uniform(0, vs), storage_ro(1, vs), storage_ro(2, vs)],
        });
        let dom_depth_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero-strands-dom-depth-layout"), bind_group_layouts: &[Some(&dom_depth_bgl)], immediate_size: 0 });
        let dom_depth_pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hero-strands-dom-depth"),
            layout: Some(&dom_depth_layout),
            vertex: wgpu::VertexState { module: &dom_mod, entry_point: Some("strand_dom_depth_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let dom_depth_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-strands-dom-depth-bg"),
            layout: &dom_depth_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dom_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: live_verts_buf.as_entire_binding() },
            ],
        });

        let dom_accum_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-strands-dom-accum-bgl"),
            entries: &[
                uniform(0, vf),
                storage_ro(1, vs),
                storage_ro(2, vs),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
            ],
        });
        let dom_accum_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero-strands-dom-accum-layout"), bind_group_layouts: &[Some(&dom_accum_bgl)], immediate_size: 0 });
        let dom_accum_pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hero-strands-dom-accum"),
            layout: Some(&dom_accum_layout),
            vertex: wgpu::VertexState { module: &dom_mod, entry_point: Some("strand_dom_accum_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &dom_mod,
                entry_point: Some("strand_dom_accum_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let dom_accum_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-strands-dom-accum-bg"),
            layout: &dom_accum_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dom_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: live_verts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&dom_depth_view) },
            ],
        });

        // 3. Camera-facing tapered micro-ribbon Marschner draw pipelines (`core` + `fringe`)
        let draw_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("people_hero_strands_draw.wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::light_samples::lamp_receivers::hero(
                draw_shader_source(features, debug_ids), lamp_taps, true).into()),
        });
        let draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-strands-draw-bgl"),
            entries: &[storage_ro(0, vs), storage_ro(1, vs), storage_ro(2, vs), uniform(3, vf)],
        });
        let draw_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hero-strands-draw-layout"),
            bind_group_layouts: &[Some(hero_bgl), Some(look_bgl), Some(&draw_bgl)],
            immediate_size: 0,
        });
        let sections = [Some(wgpu::VertexBufferLayout {
            array_stride: 4,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![0 => Uint32],
        })];
        let make_draw_pipe = |label: &str, fragment: &wgpu::ShaderModule, fs: &str, blend: Option<wgpu::BlendState>, depth_write: bool, cmp: wgpu::CompareFunction, ids: bool, resolved: bool, ordered: bool| {
            // After resolve alpha stores camera distance. Blended hair
            // affects radiance only, never the focus metadata.
            let write_mask = if resolved { wgpu::ColorWrites::COLOR } else { wgpu::ColorWrites::ALL };
            let mut targets = vec![Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend, write_mask })];
            if ids {
                targets.push(Some(wgpu::ColorTargetState { format: IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }));
            }
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&draw_layout),
                vertex: wgpu::VertexState {
                    module: &draw_mod,
                    entry_point: Some(if ordered { "strand_ordered_vs" } else if resolved { "strand_resolved_vs" } else { "strand_draw_vs" }),
                    compilation_options: Default::default(),
                    buffers: if ordered { &sections } else { &[] },
                },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(cmp),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
                fragment: Some(wgpu::FragmentState { module: fragment, entry_point: Some(fs), compilation_options: Default::default(), targets: &targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        let core_pipe = make_draw_pipe("hero-strands-core", &draw_mod, "strand_core_fs", None, true, wgpu::CompareFunction::Greater, false, false, false);
        let fringe_pipe = make_draw_pipe("hero-strands-fringe", &draw_mod, "strand_fringe_fs", Some(wgpu::BlendState::ALPHA_BLENDING), false, wgpu::CompareFunction::GreaterEqual, false, false, false);
        let core_ids_pipe = debug_ids.then(|| make_draw_pipe("hero-strands-core-ids", &draw_mod, "strand_core_fs_ids", None, true, wgpu::CompareFunction::Greater, true, false, false));
        let fringe_ids_pipe = debug_ids.then(|| make_draw_pipe("hero-strands-fringe-ids", &draw_mod, "strand_fringe_fs_ids", Some(wgpu::BlendState::ALPHA_BLENDING), false, wgpu::CompareFunction::GreaterEqual, true, false, false));
        let resolved_pipe = measured_scalp.then(|| make_draw_pipe(
            "hero-strands-resolved", &draw_mod, "strand_fringe_fs", Some(wgpu::BlendState::ALPHA_BLENDING),
            false, wgpu::CompareFunction::GreaterEqual, false, true, false));
        let ordered = (measured_scalp && features.strand_depth_order).then(|| {
            // The fragment emits covered radiance and remaining transmittance.
            // The only blend product left is destination times transmittance.
            // The list overflow draw shares this pipeline and preserves focus.
            let blend = wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::SrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::REPLACE,
            };
            let pipe = make_draw_pipe(
                "hero-strands-ordered", &draw_mod, "strand_ordered_fs", Some(blend),
                false, wgpu::CompareFunction::GreaterEqual, false, true, true);
            (order::Order::new(d, &live_verts_buf), pipe)
        });
        let stacks = (ordered.is_some() && stacks::switch()).then(|| {
            let sources = (crate::light_samples::lamp_receivers::hero(
                stacks_draw_source(features, stacks::LIST), lamp_taps, true), stacks_order_source(stacks::LIST));
            stacks::Stacks::new(d, q, sources, hero_bgl, look_bgl, stacks::LIST)
        });
        let scalp_study = ordered.as_ref().and_then(|_| {
            crate::city_probe::scalp::study::Resources::create(d, || {
                let fragment = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("measured scalp trial"),
                    source: wgpu::ShaderSource::Wgsl(measured_shader_source(features, debug_ids).into()),
                });
                make_draw_pipe("hero-strands-measured-study", &fragment, "strand_measured_fs",
                    Some(wgpu::BlendState::ALPHA_BLENDING), false,
                    wgpu::CompareFunction::GreaterEqual, false, true, true)
            })
        });

        let empty_cat = Self::build_catalog_buffers(
            d,
            q,
            &sim_bgl,
            &draw_bgl,
            &sim_u_buf,
            &jobs_buf,
            hero_out_buf,
            ag_indices_buf,
            hero_instances_buf,
            &live_verts_buf,
            &prev_pos_buf,
            &draw_u_buf,
            &[],
        );

        Self {
            portrait: features.people_portrait,
            sim_bgl,
            sim_pipe,
            dom_depth_pipe,
            dom_depth_bg,
            dom_accum_pipe,
            dom_accum_bg,
            draw_bgl,
            core_pipe,
            fringe_pipe,
            resolved_pipe,
            ordered,
            stacks,
            scalp_study,
            core_ids_pipe,
            fringe_ids_pipe,
            sim_u_buf,
            jobs_buf,
            live_verts_buf,
            prev_pos_buf,
            dom_u_buf,
            draw_u_buf,
            _dom_depth_tex: dom_depth_tex,
            dom_depth_view,
            _dom_slab_tex: dom_slab_tex,
            dom_slab_view,
            hero_out_buf: hero_out_buf.clone(),
            ag_indices_buf: ag_indices_buf.clone(),
            hero_instances_buf: hero_instances_buf.clone(),
            catalog: Mutex::new(empty_cat),
            state: Mutex::new(FrameState::default()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_catalog_buffers(
        d: &wgpu::Device,
        q: &wgpu::Queue,
        sim_bgl: &wgpu::BindGroupLayout,
        draw_bgl: &wgpu::BindGroupLayout,
        sim_u_buf: &wgpu::Buffer,
        jobs_buf: &wgpu::Buffer,
        hero_out_buf: &wgpu::Buffer,
        ag_indices_buf: &wgpu::Buffer,
        hero_instances_buf: &wgpu::Buffer,
        live_verts_buf: &wgpu::Buffer,
        prev_pos_buf: &wgpu::Buffer,
        draw_u_buf: &wgpu::Buffer,
        grooms: &[StrandGroomInput],
    ) -> CatalogBuffers {
        let mut all_strands: Vec<EoHairStrand> = Vec::new();
        let mut all_verts: Vec<[u32; 2]> = Vec::new();
        let mut meta = Vec::with_capacity(grooms.len());
        let max_bind = d.limits().max_storage_buffer_binding_size as usize;
        let max_strands_cap = (max_bind / std::mem::size_of::<EoHairStrand>()).max(1);
        let max_verts_cap = (max_bind / std::mem::size_of::<[u32; 2]>()).max(2);
        for g in grooms {
            let s_off = all_strands.len() as u32;
            let v_off = all_verts.len() as u32;
            let vps = g.verts_per_strand.clamp(2, 16);
            let max_s_here = max_strands_cap.saturating_sub(all_strands.len());
            let max_v_here = max_verts_cap.saturating_sub(all_verts.len()) / vps as usize;
            let s_cnt = g.strands.len().min(g.control_verts.len() / vps as usize).min(max_s_here).min(max_v_here);
            let measured = g.kind == STRAND_KIND_SCALP && g.flags & 2 != 0;
            // Validate the *whole* source first. A malformed or clipped
            // entry cannot replace the fallback. For the bounded catalog,
            // upload only the priority prefix which can fit a live job.
            let complete = !measured || (s_cnt == g.strands.len() && vps == 16);
            let stored = if measured && complete {
                s_cnt.min(live_verts_buf.size() as usize / (32 * vps as usize))
            } else { s_cnt };
            all_strands.extend_from_slice(&g.strands[..stored]);
            all_verts.reserve(stored * vps as usize);
            for &cv in &g.control_verts[..stored * vps as usize] {
                all_verts.push(pack_f16x4(cv));
            }
            // Rounded up by one f16 step, so the packed radius never exceeds it.
            let max_radius = g.control_verts[..s_cnt * vps as usize].iter().fold(0.0f32, |m, cv| m.max(cv[3])) * (1.0 + 1.0 / 1024.0);
            meta.push(GroomMeta {
                max_radius,
                kind: g.kind,
                measured,
                strand_offset: s_off,
                strand_count: if complete { s_cnt as u32 } else { 0 },
                vert_offset: v_off,
                verts_per_strand: vps,
                default_color_lin: g.default_color_lin,
            });
        }
        if all_strands.is_empty() {
            all_strands.push(EoHairStrand::default());
        }
        if all_verts.is_empty() {
            all_verts.push(pack_f16x4([0.0; 4]));
            all_verts.push(pack_f16x4([0.0, 0.0, 0.01, 1.0]));
        }
        let strands_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-cat"),
            size: (all_strands.len() * std::mem::size_of::<EoHairStrand>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        q.write_buffer(&strands_buf, 0, bytemuck::cast_slice(&all_strands));
        let verts_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-cverts"),
            size: (all_verts.len() * std::mem::size_of::<[u32; 2]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        q.write_buffer(&verts_buf, 0, bytemuck::cast_slice(&all_verts));

        let sim_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-strands-sim-bg"),
            layout: sim_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sim_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: strands_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: verts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: hero_out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ag_indices_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: hero_instances_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: live_verts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: prev_pos_buf.as_entire_binding() },
            ],
        });
        let draw_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-strands-draw-bg"),
            layout: draw_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: strands_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: live_verts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: draw_u_buf.as_entire_binding() },
            ],
        });
        CatalogBuffers { strands: strands_buf, control_verts: verts_buf, grooms: meta, sim_bg, draw_bg }
    }

    /// Replace the uploaded `.eohair` strand groom catalog.
    pub fn upload_grooms(&self, d: &wgpu::Device, q: &wgpu::Queue, grooms: &[StrandGroomInput]) {
        let cat = Self::build_catalog_buffers(
            d,
            q,
            &self.sim_bgl,
            &self.draw_bgl,
            &self.sim_u_buf,
            &self.jobs_buf,
            &self.hero_out_buf,
            &self.ag_indices_buf,
            &self.hero_instances_buf,
            &self.live_verts_buf,
            &self.prev_pos_buf,
            &self.draw_u_buf,
            grooms,
        );
        *self.catalog.lock().unwrap() = cat;
    }

    /// Replace the uploaded catalog directly from `eo_agents::HeroStrandGroom` entries.
    pub fn upload_hero_grooms(&self, d: &wgpu::Device, q: &wgpu::Queue, grooms: &[HeroStrandGroom]) {
        let inputs: Vec<StrandGroomInput> = grooms.iter().map(StrandGroomInput::from).collect();
        self.upload_grooms(d, q, &inputs);
    }

    pub fn groom_count(&self) -> usize {
        self.catalog.lock().unwrap().grooms.len()
    }

    /// Logical GPU bytes owned by strands, including the current catalog
    /// or its empty stand-ins. Excludes shared skinning inputs, CPU copies,
    /// transient uploads and driver allocation overhead.
    pub fn bytes(&self) -> u64 {
        let cat = self.catalog.lock().unwrap();
        strand_resource_bytes(cat.strands.size(), cat.control_verts.size(), (self.live_verts_buf.size() / 32) as u32)
            + self.ordered.as_ref().map_or(0, |(order, _)| order.bytes())
            + self.stacks.as_ref().map_or(0, |s| s.bytes())
            + self.scalp_study.as_ref().map_or(0, |s| s.indices.size())
    }

    /// Measured sections scheduled for the resolved fringe in the current frame.
    pub fn ordered_sections(&self) -> u32 {
        self.state.lock().unwrap().active_draws.iter()
            .filter(|d| d.ordered).map(|d| d.active_strands * order::SECTIONS).sum()
    }

    /// Only a current simulation followed by a completed opacity pass counts.
    pub(crate) fn dom_generation(&self) -> u64 {
        self.state.lock().unwrap().dom_generation
    }

    pub fn has_active_strands(&self) -> bool {
        self.state.lock().unwrap().total_strands > 0
    }

    /// Snapshot of active `(hero_slot, active_strands)` jobs scheduled for the current frame.
    pub fn active_job_strands(&self) -> Vec<(u32, u32)> {
        self.state.lock().unwrap().active_draws.iter().map(|d| (d.hero_slot, d.active_strands)).collect()
    }

    pub(super) fn retire_simulation(&self) {
        *self.state.lock().unwrap() = FrameState::default();
    }

    /// Build per-frame distance-thinned fair-share strand jobs, DOM light frustum, and uniforms.
    /// Each compact slot supplies the live world-space head centre only
    /// when its scaled head sphere intersects this camera's frustum.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_frame(
        &self,
        q: &wgpu::Queue,
        cam: &Camera,
        key_dir: Vec3,
        wind_xy_gust: [f32; 3],
        time_sec: f32,
        dt_sec: f32,
        height: u32,
        temporal: [f32; 2],
        hero_instances: &[HeroInstanceData],
        hero_dst_bases: &[u32],
        strand_instances: &[HeroStrandInstance],
        visible_heads: &[Option<Vec3>],
    ) {
        let cat = self.catalog.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        st.frame_index = st.frame_index.wrapping_add(1);
        let reset_snap = st.prepare_camera(cam.eye);
        st.active_draws.clear();
        st.total_strands = 0;
        st.dom_active = false;
        st.measured_dom_slot = None;

        if strand_instances.is_empty() || cat.grooms.is_empty() || hero_instances.is_empty() {
            q.write_buffer(&self.dom_u_buf, 0, bytemuck::bytes_of(&HeroStrandDomUniform::default()));
            return;
        }

        let h = height.max(1) as f32;
        let focal_y = 0.5 * h / (cam.fov_y_deg.to_radians() * 0.5).tan().max(1e-3);
        // Pass 1: gather all eligible in-range grooms and their distance-LOD desired counts.
        struct PendingJob {
            si: HeroStrandInstance,
            slot: usize,
            g: GroomMeta,
            scale: f32,
            head_pos: Vec3,
            dist_m: f32,
            keep: f32,
            desired: u32,
        }
        let mut pending: Vec<PendingJob> = Vec::with_capacity(strand_instances.len().min(STRAND_MAX_JOBS));
        let mut demands: Vec<(u32, u32, u32)> = Vec::with_capacity(strand_instances.len().min(STRAND_MAX_JOBS));
        let selected = select_scalp(strand_instances, &cat.grooms, visible_heads, cam.eye,
            self.portrait.then_some((hero_instances, focal_y)));
        for (index, &si) in strand_instances.iter().enumerate() {
            if pending.len() >= STRAND_MAX_JOBS {
                break;
            }
            let slot = si.hero_slot as usize;
            let gid = si.groom_id as usize;
            if slot >= hero_instances.len() || slot >= hero_dst_bases.len() || slot >= HERO_MAX_INSTANCES || gid >= cat.grooms.len() {
                continue;
            }
            let inst = hero_instances[slot];
            let g = cat.grooms[gid];
            if g.strand_count == 0 { continue; }
            let scale = inst.pos_scale[3].max(0.25);
            let (head_pos, dist_m, limit) = if g.measured {
                let Some(scalp) = selected.filter(|s| s.index == index) else { continue; };
                (scalp.head, scalp.distance, scalp.limit)
            } else {
                let head = Vec3::from_slice(&inst.pos_scale[0..3]) + Vec3::new(0.0, 1.58 * scale, 0.0);
                (head, head.distance(cam.eye), g.strand_count)
            };
            let keep = strand_keep_ratio(dist_m, g.kind);
            if keep <= 0.0 {
                continue;
            }
            let desired = ((g.strand_count as f32 * keep).ceil() as u32).min(limit);
            if desired == 0 {
                continue;
            }
            demands.push((g.kind, desired, g.verts_per_strand));
            pending.push(PendingJob { si, slot, g, scale, head_pos, dist_m, keep, desired });
        }

        if pending.is_empty() {
            q.write_buffer(&self.dom_u_buf, 0, bytemuck::bytes_of(&HeroStrandDomUniform::default()));
            return;
        }

        // Pass 2: fair-share vertex allocation (100% pass-through when total <= STRAND_SIM_VERT_CAP;
        // proportional scalp scaling + full facial reservation when 12–16+ heroes crowd close-up!).
        // The optional measured scalp consumes only spare capacity. Do not
        // thin existing subjects or hide the proxy if the full job cannot fit.
        let capacity = (self.live_verts_buf.size() / 32) as u32;
        let measured = pending.iter().position(|pj| pj.g.measured);
        if let Some(i) = measured {
            if !all_fit(&demands, capacity) {
                pending.remove(i);
                demands.remove(i);
            }
        }
        let allocs = allocate_fair_strand_budgets(&demands, capacity);
        let mut scalp_slot = None;
        // (job, head distance, scale, widest radius) of the measured job.
        let mut scalp_reach = None;

        let mut jobs: Vec<StrandJobGpu> = Vec::with_capacity(pending.len());
        let mut dst_vert_cursor = 0u32;
        let mut cluster_min = Vec3::splat(f32::INFINITY);
        let mut cluster_max = Vec3::splat(f32::NEG_INFINITY);
        let mut has_dom_casters = false;

        for (pj, &active_raw) in pending.iter().zip(&allocs) {
            let rem = capacity.saturating_sub(dst_vert_cursor) / pj.g.verts_per_strand;
            let active = active_raw.min(pj.g.strand_count).min(rem);
            if active == 0 {
                continue;
            }
            let inst = hero_instances[pj.slot];
            let eff_keep = pj.keep * (active as f32 / pj.desired.max(1) as f32);
            let rad_lod_scale = (1.0 / eff_keep.clamp(0.16, 1.0).sqrt()).min(2.2);
            let mut tint = if pj.si.color_tint[3] > 0.01 {
                [pj.si.color_tint[0], pj.si.color_tint[1], pj.si.color_tint[2], pj.si.color_tint[3]]
            } else {
                [pj.g.default_color_lin[0], pj.g.default_color_lin[1], pj.g.default_color_lin[2], 1.0]
            };
            if pj.g.measured {
                // Negative alpha is GPU-only. The ECS tint remains in [0,1].
                // It marks mm radius in each control point's fourth component.
                // A decimated fibre covers the projected width of a small
                // bundle. Preserve that bound in the tile culling pass too.
                let width = if self.portrait && pj.si.flags & crate::people_hero::HERO_JOB_PORTRAIT != 0 {
                    (pj.g.strand_count as f32 / active as f32).sqrt().min(1.22)
                } else { 1. };
                tint[3] = -width;
                scalp_slot = Some(pj.slot);
                scalp_reach = Some((jobs.len() as u32, pj.dist_m, pj.scale, pj.g.max_radius * width));
            }
            let job_idx = jobs.len() as u32;
            jobs.push(StrandJobGpu {
                hero_slot: pj.si.hero_slot,
                hero_dst_base: hero_dst_bases[pj.slot],
                face_first_index: pj.si.face_first_index,
                src_strand_base: pj.g.strand_offset,
                src_vert_base: pj.g.vert_offset,
                dst_vert_base: dst_vert_cursor,
                active_strands: active,
                verts_per_strand: pj.g.verts_per_strand,
                params: [pj.g.kind as f32, rad_lod_scale, inst.hair_dynamics[3], pj.dist_m],
                color_tint: tint,
            });
            // Only one measured job is scheduled. Its order
            // stream is local to that job, including when other grooms
            // precede it in the compacted list.
            let ordered = pj.g.measured && pj.g.verts_per_strand == order::KNOTS && self.ordered.is_some();
            if ordered && let Some((order, _)) = &self.ordered {
                order.prepare(q, job_idx, &jobs[job_idx as usize], pj.head_pos, pj.scale, cam.forward());
            }
            dst_vert_cursor += active * pj.g.verts_per_strand;
            st.total_strands += active;

            let casts_dom = pj.g.kind == STRAND_KIND_SCALP || pj.g.kind == STRAND_KIND_BEARD;
            if casts_dom && pj.dist_m <= DOM_REACH_M {
                let pad = Vec3::splat(0.32 * pj.scale);
                cluster_min = cluster_min.min(pj.head_pos - pad);
                cluster_max = cluster_max.max(pj.head_pos + pad);
                has_dom_casters = true;
            }
            let segs = pj.g.verts_per_strand - 1;
            st.active_draws.push(ActiveDraw {
                measured: pj.g.measured,
                core_empty: false,
                ordered,
                job_idx,
                hero_slot: pj.si.hero_slot,
                active_strands: active,
                vert_count: active * segs * 6,
                dom_vert_count: active.div_ceil(2) * segs * 6,
                casts_dom,
            });
        }

        if jobs.is_empty() {
            q.write_buffer(&self.dom_u_buf, 0, bytemuck::bytes_of(&HeroStrandDomUniform::default()));
            return;
        }
        q.write_buffer(&self.jobs_buf, 0, bytemuck::cast_slice(&jobs));

        let sim_u = StrandSimUniform {
            counts: [jobs.len() as u32, st.total_strands, st.frame_index, reset_snap as u32],
            wind_time: [wind_xy_gust[0], wind_xy_gust[1], wind_xy_gust[2], time_sec],
            phys: [dt_sec.clamp(0.001, 0.05), 14.0, 9.81, 0.0],
        };
        q.write_buffer(&self.sim_u_buf, 0, bytemuck::bytes_of(&sim_u));

        q.write_buffer(&self.draw_u_buf, 0, bytemuck::bytes_of(&StrandDrawUniform { screen: [temporal[0], temporal[1], focal_y, 0.48] }));

        // Tight orthographic Deep Opacity Map frustum fitted around active close-up hero cluster (covers wide 16-hero lineups)
        if has_dom_casters && cluster_min.x.is_finite() {
            let center = 0.5 * (cluster_min + cluster_max);
            let radius = (0.5 * (cluster_max - cluster_min)).length().clamp(0.45, 8.5);
            let l_dir = key_dir.normalize_or(Vec3::new(0.3, 0.9, 0.3));
            let up = if l_dir.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
            let near = 0.05f32;
            let far = radius * 2.4;
            let span = (far - near).max(0.1);
            let eye = center + l_dir * (radius * 1.2);
            let fwd = -l_dir;
            let right = fwd.cross(up).normalize_or(Vec3::X);
            let cam_up = right.cross(fwd);
            let inv_r = 1.0 / radius;
            let inv_s = 1.0 / span;
            let light_vp = Mat4::from_rows(
                glam::Vec4::new(right.x * inv_r, right.y * inv_r, right.z * inv_r, -eye.dot(right) * inv_r),
                glam::Vec4::new(cam_up.x * inv_r, cam_up.y * inv_r, cam_up.z * inv_r, -eye.dot(cam_up) * inv_r),
                glam::Vec4::new(fwd.x * inv_s, fwd.y * inv_s, fwd.z * inv_s, -(eye.dot(fwd) + near) * inv_s),
                glam::Vec4::new(0.0, 0.0, 0.0, 1.0),
            );
            let dom_u = HeroStrandDomUniform {
                light_vp: light_vp.to_cols_array_2d(),
                // z = 0 disabled, 1 ordinary, 2+slot measured. Only this
                // accepted compact slot may suppress its scalp proxies.
                params: [span, 1.35, scalp_slot.map_or(1., |s| s as f32 + 2.), 2.0 / STRAND_DOM_SIZE as f32],
                bounds: [center.x, center.y, center.z, radius],
            };
            q.write_buffer(&self.dom_u_buf, 0, bytemuck::bytes_of(&dom_u));
            st.dom_active = true;
            st.measured_dom_slot = scalp_slot.map(|slot| slot as u32);
            // Only with the slot written above does the shader take the
            // measured coverage, and only then does the bound hold. The
            // resolved pipeline exists exactly where it draws these edges.
            if let Some((job, distance, scale, radius)) = scalp_reach
                && self.resolved_pipe.is_some()
                && measured_core_is_empty(distance, scale, radius, focal_y)
            {
                for draw in st.active_draws.iter_mut().filter(|d| d.job_idx == job) {
                    draw.core_empty = true;
                }
            }
        } else {
            q.write_buffer(&self.dom_u_buf, 0, bytemuck::bytes_of(&HeroStrandDomUniform::default()));
        }
    }

    /// Encode compute strand skinning/sway + 256x256 4-layer Deep Opacity Map pass.
    pub fn encode_sim_and_dom(&self, enc: &mut wgpu::CommandEncoder) {
        let Some((total_strands, dom_active, draws)) = self.state.lock().unwrap().begin_dispatch() else {
            return;
        };
        use crate::lab::{leaves_out, part};
        if !leaves_out(part::HAIR_SIM) {
            let cat = self.catalog.lock().unwrap();
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hero-strands-sim"), timestamp_writes: None });
            cpass.set_pipeline(&self.sim_pipe);
            cpass.set_bind_group(0, &cat.sim_bg, &[]);
            cpass.dispatch_workgroups(total_strands.div_ceil(64), 1, 1);
        }
        if let Some((order, _)) = &self.ordered && let Some(draw) = draws.iter().find(|d| d.ordered) && !leaves_out(part::HAIR_ORDER) {
            order.encode(enc, draw.active_strands);
        }
        if dom_active && !leaves_out(part::HAIR_DOM) {
            self.encode_dom(enc, &draws);
            if !leaves_out(part::HAIR_SIM) {
                let mut state = self.state.lock().unwrap();
                state.dom_generation = state.dom_generation.wrapping_add(1);
            }
        }
    }

    /// The Deep Opacity Map of the strands as they lie now.
    fn encode_dom(&self, enc: &mut wgpu::CommandEncoder, draws: &[ActiveDraw]) {
        // Pass B1: Light-space nearest-hair depth pre-pass (`Depth32Float`, `Less`)
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(crate::small_tiles::label("hero-strands-dom-depth")),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.dom_depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.dom_depth_pipe);
            rpass.set_bind_group(0, &self.dom_depth_bg, &[]);
            for d in draws {
                if d.casts_dom && d.dom_vert_count > 0 {
                    rpass.draw(0..d.dom_vert_count, d.job_idx..d.job_idx + 1);
                }
            }
        }
        // Pass B2: Additive 4-slab optical density accumulation (`Rgba16Float`, `ADD`)
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(crate::small_tiles::label("hero-strands-dom-accum")),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.dom_slab_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.dom_accum_pipe);
            rpass.set_bind_group(0, &self.dom_accum_bg, &[]);
            for d in draws {
                if d.casts_dom && d.dom_vert_count > 0 {
                    rpass.draw(0..d.dom_vert_count, d.job_idx..d.job_idx + 1);
                }
            }
        }
    }

    /// Pass C1: Opaque core strand depth+color pass (runs inside city pass, `depth_write = true`).
    pub fn draw_core(&self, pass: &mut wgpu::RenderPass<'_>, hero_bg: &wgpu::BindGroup, look: &LookGpu, debug_ids: bool) {
        self.draw_core_with(pass, hero_bg, look, debug_ids, core_skip_wanted());
    }

    fn draw_core_with(&self, pass: &mut wgpu::RenderPass<'_>, hero_bg: &wgpu::BindGroup, look: &LookGpu, debug_ids: bool, skip_empty: bool) {
        let draws = self.state.lock().unwrap().active_draws.clone();
        if draws.is_empty() {
            return;
        }
        let cat = self.catalog.lock().unwrap();
        let pipe = if debug_ids { self.core_ids_pipe.as_ref().unwrap_or(&self.core_pipe) } else { &self.core_pipe };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, hero_bg, &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &cat.draw_bg, &[]);
        for d in &draws {
            // ID views keep every draw.
            if skip_empty && d.core_empty && !debug_ids {
                continue;
            }
            if d.vert_count > 0 {
                pass.draw(0..d.vert_count, d.job_idx..d.job_idx + 1);
                crate::people_hero::record_strands(|s| s.core_job(d.job_idx));
            }
        }
    }

    /// Use exactly the jobs present at the measured draw site. A job's
    /// first instance indexes the live vertices of a single compacted slot.
    pub(super) fn replay_cores(
        &self, pass: &mut wgpu::RenderPass<'_>, hero_bg: &wgpu::BindGroup, look: &LookGpu,
        calls: StrandCameraDraws, keys: &[Option<u64>], queried: &mut Vec<(u64, bool)>,
    ) -> Result<()> {
        if calls.core == 0 {
            return Ok(());
        }
        let draws = self.state.lock().unwrap().active_draws.clone();
        let cat = self.catalog.lock().unwrap();
        pass.set_pipeline(&self.core_pipe);
        pass.set_bind_group(0, hero_bg, &[]);
        look.bind_main_resolved(pass);
        pass.set_bind_group(2, &cat.draw_bg, &[]);
        let mut issued = 0;
        for d in draws.iter().filter(|d| calls.issued(d.job_idx)) {
            issued += 1;
            let Some(&Some(key)) = keys.get(d.hero_slot as usize) else { continue };
            pass.begin_occlusion_query(queried.len() as u32);
            pass.draw(0..d.vert_count, d.job_idx..d.job_idx + 1);
            pass.end_occlusion_query();
            queried.push((key, true));
        }
        anyhow::ensure!(issued == calls.core, "strand jobs changed before the depth receipt");
        Ok(())
    }

    pub(super) fn measured_slot(&self) -> Option<u32> {
        self.state.lock().unwrap().active_draws.iter().find(|d| d.measured).map(|d| d.hero_slot)
    }

    /// Draw only measured edges here. The atmosphere has already been
    /// composited against any uncovered sky behind the translucent fibres.
    pub(super) fn draw_resolved(
        &self, pass: &mut wgpu::RenderPass<'_>, hero_bg: &wgpu::BindGroup, look: &LookGpu,
        mut receipt: Option<&mut crate::city_probe::scalp::Record>,
    ) {
        use crate::city_probe::scalp::study::{eligible, INDEX, SHADER};
        let Some(resolved) = self.resolved_pipe.as_ref() else { return };
        let (draws, live_dom) = {
            let st = self.state.lock().unwrap();
            (st.active_draws.clone(), st.measured_dom_slot)
        };
        let cat = self.catalog.lock().unwrap();
        pass.set_pipeline(resolved);
        pass.set_bind_group(0, hero_bg, &[]);
        look.bind_main_resolved(pass);
        pass.set_bind_group(2, &cat.draw_bg, &[]);
        for d in draws.iter().filter(|d| d.measured) {
            crate::people_hero::record_strands(|s| s.resolved += 1);
            if d.ordered && let Some((order, pipe)) = &self.ordered {
                let flags = receipt.as_ref().map_or(0, |r| eligible(r.request, d.hero_slot, live_dom));
                let trial = self.scalp_study.as_ref().filter(|_| flags != 0);
                let fragment = trial.filter(|_| flags & SHADER != 0);
                let indices = trial.filter(|_| flags & INDEX != 0).map(|s| &s.indices);
                pass.set_pipeline(fragment.map_or(pipe, |s| &s.shader));
                pass.set_vertex_buffer(0, order.stream.slice(..));
                let instances = d.active_strands * order::SECTIONS;
                if let Some(buf) = indices {
                    pass.set_index_buffer(buf.slice(..), wgpu::IndexFormat::Uint16);
                    pass.draw_indexed(0..24, 0, 0..instances);
                } else {
                    pass.draw(0..24, 0..instances);
                }
                if let Some(r) = receipt.as_deref_mut() {
                    r.issued(d.hero_slot, d.job_idx, d.active_strands, true, 24, instances);
                    let applied = u8::from(indices.is_some()) * INDEX | u8::from(fragment.is_some()) * SHADER;
                    r.ordered(applied, live_dom, &order.stream, indices);
                }
                continue;
            }
            pass.draw(0..d.vert_count, d.job_idx..d.job_idx + 1);
            if let Some(r) = receipt.as_deref_mut() {
                r.issued(d.hero_slot, d.job_idx, d.active_strands, false, d.vert_count, 1);
            }
        }
    }

    /// (`--strand-stacks`) Draws the measured scalp by recorded fragments instead of
    /// `draw_resolved`. False, with nothing encoded, when the frame needs the ordered draw.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_stacks(
        &self, enc: &mut wgpu::CommandEncoder, hero_bg: &wgpu::BindGroup, hero_frame: &wgpu::Buffer, look: &LookGpu,
        color: &wgpu::TextureView, depth: &wgpu::TextureView, stamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> bool {
        match &self.stacks {
            Some(stacks) if stacks::wanted() => self.draw_stacks_with(stacks, enc, hero_bg, hero_frame, look, color, depth, stamps),
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_stacks_with(
        &self, stacks: &stacks::Stacks, enc: &mut wgpu::CommandEncoder, hero_bg: &wgpu::BindGroup, hero_frame: &wgpu::Buffer,
        look: &LookGpu, color: &wgpu::TextureView, depth: &wgpu::TextureView, stamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) -> bool {
        let Some((_, ordered)) = &self.ordered else { return false };
        let cat = self.catalog.lock().unwrap();
        let Some(scalp) = self.stacked_scalp(&cat, hero_frame, look, depth) else { return false };
        stacks.encode(enc, &stacks::Frame { scalp, hero_bg, draw_bg: &cat.draw_bg, ordered, color, stamps })
    }

    /// (`--strand-record-early`) Records the fragments `draw_stacks` draws later in this frame.
    /// `depth` holds the opaque scene.
    pub(super) fn record_stacks(&self, enc: &mut wgpu::CommandEncoder, hero_frame: &wgpu::Buffer, look: &LookGpu, depth: &wgpu::TextureView) {
        if let Some(stacks) = self.stacks.as_ref().filter(|_| stacks::early_wanted()) {
            self.record_stacks_with(stacks, enc, hero_frame, look, depth);
        }
    }

    fn record_stacks_with(&self, stacks: &stacks::Stacks, enc: &mut wgpu::CommandEncoder, hero_frame: &wgpu::Buffer, look: &LookGpu, depth: &wgpu::TextureView) {
        let cat = self.catalog.lock().unwrap();
        if let Some(scalp) = self.stacked_scalp(&cat, hero_frame, look, depth) {
            stacks.record_early(enc, &scalp);
        }
    }

    /// The measured scalp, when the stacks can draw it. The recorded coverage and shading are
    /// those the shader takes for the slot in the DOM uniform; any other scalp keeps the ordered
    /// draw.
    fn stacked_scalp<'a>(&'a self, cat: &'a CatalogBuffers, hero_frame: &'a wgpu::Buffer, look: &'a LookGpu, depth: &'a wgpu::TextureView) -> Option<stacks::Scalp<'a>> {
        let (order, _) = self.ordered.as_ref()?;
        let st = self.state.lock().unwrap();
        let mut measured = st.active_draws.iter().filter(|d| d.measured);
        let (Some(d), None) = (measured.next(), measured.next()) else { return None };
        (d.ordered && st.measured_dom_slot == Some(d.hero_slot)).then(|| stacks::Scalp {
            look,
            hero_frame,
            strands: [&self.jobs_buf, &cat.strands, &self.live_verts_buf, &self.draw_u_buf],
            order,
            sections: d.active_strands * order::SECTIONS,
            depth,
            frame: st.frame_index,
        })
    }

    /// Pass C2: Feathered antialiased strand edges & tips (runs AFTER `ssss_v_fs` with `ALPHA_BLENDING`).
    pub fn draw_fringe(&self, pass: &mut wgpu::RenderPass<'_>, hero_bg: &wgpu::BindGroup, look: &LookGpu, debug_ids: bool) {
        let draws = self.state.lock().unwrap().active_draws.clone();
        if draws.is_empty() {
            return;
        }
        let cat = self.catalog.lock().unwrap();
        if draws.iter().all(|d| d.measured) { return; }
        let pipe = if debug_ids { self.fringe_ids_pipe.as_ref().unwrap_or(&self.fringe_pipe) } else { &self.fringe_pipe };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, hero_bg, &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &cat.draw_bg, &[]);
        for d in draws.iter().filter(|d| !d.measured) {
            if d.vert_count > 0 {
                pass.draw(0..d.vert_count, d.job_idx..d.job_idx + 1);
                crate::people_hero::record_strands(|s| s.fringe += 1);
            }
        }
    }

    pub fn live_verts_buf(&self) -> &wgpu::Buffer {
        &self.live_verts_buf
    }
}

#[test]
fn strand_draw_capture_scopes_core_jobs_to_the_issuing_frame() {
    use crate::people_hero::{capture_hero_camera_draws, record_strands};
    record_strands(|s| s.core_job(10));
    let calls = capture_hero_camera_draws(|| {
        record_strands(|s| s.core_job(0));
        record_strands(|s| s.core_job(64));
        record_strands(|s| s.core_job(STRAND_MAX_JOBS as u32 - 1));
        record_strands(|s| s.fringe += 1);
        let nested = capture_hero_camera_draws(|| record_strands(|s| s.resolved += 1));
        assert_eq!(nested.strands.core, 0);
        assert_eq!(nested.strands.resolved, 1);
    });
    let s = calls.strands;
    assert_eq!((s.core, s.fringe, s.resolved), (3, 1, 0));
    assert!(s.issued(0) && s.issued(64) && s.issued(STRAND_MAX_JOBS as u32 - 1));
    assert!(!s.issued(10) && !s.issued(63) && !s.issued(65));
}

#[cfg(test)]
mod core_skip_tests;
#[cfg(test)]
mod map_tests;

#[cfg(test)]
mod measured_tests {
    use super::*;

    #[test]
    fn measured_scalp_specialized_fragment_validates() {
        for features in [HeroPeopleFeatures::NONE, HeroPeopleFeatures::ALL] {
            for debug_ids in [false, true] {
                let src = measured_shader_source(features, debug_ids);
                let module = wgpu::naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                let usage = wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all(),
                ).validate(&module).unwrap();
                let entry = |name| module.entry_points.iter().position(|p| {
                    p.stage == wgpu::naga::ShaderStage::Fragment && p.name == name
                }).unwrap();
                let original = usage.get_entry_point(entry("strand_fringe_fs"));
                let measured = usage.get_entry_point(entry("strand_measured_fs"));
                for (id, var) in module.global_variables.iter() {
                    if var.binding.is_some() {
                        assert!(original[id].contains(measured[id]), "new resource access {:?}", var.name);
                    }
                }
            }
        }
    }

    #[test]
    fn stationary_cut_snaps_only_on_the_first_active_strand_dispatch() {
        let eye = Vec3::new(7., 1.6, -5.);
        let mut st = FrameState::default();
        assert!(st.prepare_camera(eye));
        st.total_strands = 1;
        assert!(st.begin_dispatch().is_some());
        assert!(!st.prepare_camera(eye));
        st = FrameState::default();
        assert!(st.prepare_camera(eye));
        assert!(st.begin_dispatch().is_none());
        assert!(st.prepare_camera(eye));
        st.total_strands = 1;
        assert!(st.prepare_camera(eye));
        assert!(st.begin_dispatch().is_some());
        assert!(!st.prepare_camera(eye));
    }

    #[test]
    fn measured_scalp_bytes_replace_the_empty_catalog() {
        let root = std::mem::size_of::<EoHairStrand>() as u64;
        let knot = std::mem::size_of::<[u32; 2]>() as u64;
        // Empty binds a single root and two knots. The full scalp replaces
        // them with one record and sixteen half-precision knots per curve.
        assert_eq!(strand_resource_bytes(root, 2 * knot, STRAND_SIM_VERT_CAP), 89_866_448);
        let curves = 111_789;
        assert_eq!(strand_resource_bytes(curves * root, curves * 16 * knot, STRAND_SIM_VERT_CAP), 107_752_640);
    }

    #[test]
    fn portrait_pool_fits_the_whole_prefix_and_rejects_partial_scalps() {
        let job = (STRAND_KIND_SCALP, PORTRAIT_FIBRES, order::KNOTS);
        assert!(all_fit(&[job], PORTRAIT_KNOTS));
        assert!(!all_fit(&[job], PORTRAIT_KNOTS - 1));
        let roots = u64::from(PORTRAIT_FIBRES) * size_of::<EoHairStrand>() as u64;
        let controls = u64::from(PORTRAIT_KNOTS) * 8;
        assert!(strand_resource_bytes(roots, controls, PORTRAIT_KNOTS) < 13 * 1024 * 1024);
    }

    #[test]
    fn portrait_fibres_follow_projection_and_have_a_ceiling() {
        let focal = 540. / 25_f32.to_radians().tan();
        assert_eq!(portrait_fibres(1.25, 1., focal), 0);
        let cropped = portrait_fibres(1.25, 1., 2800.);
        assert!(cropped > 0 && cropped < PORTRAIT_FIBRES);
        assert_eq!(portrait_fibres(2.5, 2., 2800.), cropped);
        assert_eq!(portrait_fibres(2.5, 1., 5600.), cropped);
        assert_eq!(portrait_fibres(0., 1., 5600.), 4_608);
    }

    fn nearest_scalp(jobs: &[HeroStrandInstance], catalog: &[GroomMeta], heads: &[Option<Vec3>], eye: Vec3) -> Option<usize> {
        select_scalp(jobs, catalog, heads, eye, None).map(|s| s.index)
    }

    #[test]
    fn measured_portrait_scalp_requires_a_resolved_source_head_within_opacity_reach() {
        let groom = GroomMeta {
            measured: true, kind: STRAND_KIND_SCALP, strand_count: 111789,
            verts_per_strand: 16, strand_offset: 0, vert_offset: 0, default_color_lin: [0.; 3], max_radius: 0.1,
        };
        let job = HeroStrandInstance { flags: crate::people_hero::HERO_JOB_PORTRAIT, ..Default::default() };
        let full = HeroInstanceData { pos_scale: [0., 0., 0., 1.], ..Default::default() };
        let focal = |fov: f32| 540. / (0.5 * fov.to_radians()).tan();
        let pick = |jobs: &[HeroStrandInstance], distance: f32, fov| {
            select_scalp(jobs, &[groom], &[Some(Vec3::Z * distance)], Vec3::ZERO, Some((&[full], focal(fov))))
        };
        let source = compact_jobs(&[job], &[Some(0)]);
        let near = pick(&source, 1.25, 18.).unwrap();
        let far = pick(&source, 6.75, 4.4).unwrap();
        assert!(far.limit > 0 && far.limit < near.limit && near.limit <= PORTRAIT_FIBRES);
        assert_eq!(far.head, Vec3::Z * 6.75);
        assert!(pick(&source, 6.75, 18.).is_none());
        assert!(pick(&source, DOM_REACH_M, 1.5).is_some());
        assert!(pick(&source, DOM_REACH_M + 0.1, 1.5).is_none());
        assert!(pick(&compact_jobs(&[job], &[None]), 6.75, 4.4).is_none());
        assert!(select_scalp(&source, &[groom], &[None], Vec3::ZERO, Some((&[full], focal(4.4)))).is_none());
        assert!(select_scalp(&source, &[groom], &[Some(far.head)], Vec3::ZERO, Some((&[], focal(4.4)))).is_none());

        let ordinary = [HeroStrandInstance { flags: 0, ..job }];
        assert!(pick(&ordinary, 3.99, 4.4).is_some());
        assert!(pick(&ordinary, 4., 4.4).is_none());
        assert!(nearest_scalp(&source, &[groom], &[Some(far.head)], Vec3::ZERO).is_none());

        let small = HeroInstanceData { pos_scale: [0., 0., 0., 0.3], ..full };
        let heads = [Some(Vec3::Z * 5.), Some(far.head)];
        let jobs = [job, HeroStrandInstance { hero_slot: 1, ..job }];
        let selected = select_scalp(&jobs, &[groom], &heads, Vec3::ZERO, Some((&[small, full], focal(4.4))));
        assert_eq!(selected.unwrap().index, 1, "a nearer unresolved head cannot claim the only slot");
    }

    #[test]
    fn measured_scalp_follows_the_same_compact_subject_and_rejects_hidden_jobs() {
        let job = |hero_slot| HeroStrandInstance { hero_slot, face_first_index: 318, ..Default::default() };
        let jobs = compact_jobs(&[job(0), job(1), job(2), job(3), job(72)], &[None, Some(0), None, Some(1)]);
        assert_eq!(jobs, [job(0), job(1)]);
        let scalp = GroomMeta {
            measured: true, kind: STRAND_KIND_SCALP, strand_count: 111789,
            verts_per_strand: 16, strand_offset: 0, vert_offset: 0, default_color_lin: [0.; 3], max_radius: 0.1,
        };
        let heads = [Some(Vec3::Z * 3.), Some(Vec3::Z)];
        assert_eq!(nearest_scalp(&jobs, &[scalp], &heads, Vec3::ZERO), Some(1));
        assert_eq!(nearest_scalp(&jobs, &[scalp], &heads, Vec3::Z * 2.5), Some(0));
        assert_eq!(nearest_scalp(&jobs, &[scalp], &heads, Vec3::Z * 9.), None);
        assert_eq!(nearest_scalp(&jobs, &[scalp], &[None, None], Vec3::ZERO), None);
        assert_eq!(nearest_scalp(&jobs, &[GroomMeta { measured: false, ..scalp }], &heads, Vec3::ZERO), None);
        assert_eq!(nearest_scalp(&jobs, &[GroomMeta { strand_count: 0, ..scalp }], &heads, Vec3::ZERO), None);
    }

    #[test]
    fn measured_scalp_rejects_closer_hidden_heads_but_keeps_partial_silhouettes() {
        use crate::people_hero::visible_portrait_head;
        let cam = Camera::new(Vec3::new(128., 1.6, -47.), 0.8, 0., 1.);
        let planes = crate::camera::frustum_planes(cam.view_proj());
        let scalp = GroomMeta {
            measured: true, kind: STRAND_KIND_SCALP, strand_count: 111789,
            verts_per_strand: 16, strand_offset: 0, vert_offset: 0, default_color_lin: [0.; 3], max_radius: 0.1,
        };
        let jobs = [0, 1].map(|hero_slot| HeroStrandInstance { hero_slot, ..Default::default() });
        let front = cam.eye + cam.forward() * 3.;
        let pick = |view, near, radius| {
            let heads = [visible_portrait_head(view, near, radius), visible_portrait_head(view, front, 0.25)];
            nearest_scalp(&jobs, &[scalp], &heads, cam.eye)
        };
        let behind = cam.eye - cam.forward();
        assert_eq!(pick(Some(&planes), behind, 0.25), Some(1));
        assert_eq!(pick(None, behind, 0.25), None);
        // Place the near centre exactly 18 cm beyond the right plane.
        // A 25 cm head overlaps, a half-scale one lies fully outside.
        let edge = cam.eye + cam.forward() + cam.right() * (0.5 * cam.fov_y_deg.to_radians()).tan();
        let near = edge - planes[1].truncate() * 0.18;
        assert_eq!(pick(Some(&planes), near, 0.25), Some(0));
        assert_eq!(pick(Some(&planes), near, 0.125), Some(1));
    }

    #[test]
    fn measured_scalp_fits_only_as_a_complete_job() {
        let measured = (STRAND_KIND_SCALP, 111789, 16);
        let available = STRAND_SIM_VERT_CAP - measured.1 * measured.2;
        let full = [measured, (STRAND_KIND_EYEBROW, available / 4, 4)];
        let all_fit = |input: &[(u32,u32,u32)]| super::all_fit(input, STRAND_SIM_VERT_CAP);
        assert!(all_fit(&full));
        assert_eq!(allocate_fair_strand_budgets(&full, STRAND_SIM_VERT_CAP), [111789, available / 4]);
        assert!(!all_fit(&[measured, (STRAND_KIND_EYEBROW, available / 4 + 1, 4)]));
        assert!(!all_fit(&[measured, measured]));
        assert!(!all_fit(&[(STRAND_KIND_SCALP, u32::MAX, u32::MAX)]));
    }
}
