//! ReSTIR DI / MegaLights-style stochastic many-light shadowing (`--restir-di`, opt-in).
//!
//! Runs a 4-stage half-resolution compute pipeline over [`RtScene`]'s unified
//! `rt_local_lights` buffer (streetlamps, shop lights, underground station tubes,
//! BART doorway spill lights, and up to 32 moving vehicle headlights/taillights
//! in physical candela units):
//!
//! 1. `restir_initial`: Workgroup-shared 8x8 tile AABB light culling (`var<workgroup>`, up to
//!    64 lights/tile): exact RIS over every overlapping light when `tile_count <= 16`,
//!    `M = 16` tile-culled RIS when `17..=64`, clamped fallback on overflow, + 1 hardware
//!    ray query (`rayQueryInitialize`/`rayQueryProceed`) against `rt_acc` with normal-offset
//!    + distance-adaptive slope bias to prevent light leaking through thin walls, doors, and
//!    ceilings.
//! 2. `restir_temporal`: Temporal reservoir reuse via `prev_vp` reprojection,
//!    disocclusion rejection (`rel_depth > 0.05` or `dot(n, prev_n) < 0.85`),
//!    history clamp `M <= 20`, and unbiased 2-domain MIS weighting.
//! 3. `restir_spatial`: Spatial reservoir reuse across 3 R2 low-discrepancy disk
//!    neighbors (`radius = 12..16 px`) with depth/normal edge rejection and
//!    final shadowed diffuse irradiance (`Rgba16Float`, `a = confidence`).
//! 4. `restir_bilateral`: Fast 3x3 edge-preserving bilateral filter with a 3x3 neighborhood
//!    firefly clamp smoothing residual 1-spp noise while keeping crisp shadow boundaries.
//!
//! Reuses `RtScene`'s `@group(0)` (`look`, `rt_acc`, `rt_local_lights`, `rt_local_count`)
//! with zero extra light-buffer VRAM duplication.

pub mod evidence;
mod receivers;

use crate::rt_scene::RtScene;
use glam::Vec3;

/// Default initial stochastic candidate count per pixel (`M_init`).
pub const M_INIT: u32 = 8;
/// Maximum temporal reservoir history count (`M <= 20` for instant headlight/camera response).
pub const MAX_TEMPORAL_M: u32 = 20;
/// Spatial neighbor count per pixel (R2 disk).
pub const SPATIAL_NEIGHBORS: u32 = 3;
/// Default spatial reuse disk radius in half-resolution pixels (`12..16 px`).
pub const SPATIAL_RADIUS_PX: f32 = 14.0;
/// Relative depth rejection threshold for temporal/spatial reuse and bilateral filtering.
pub const DEPTH_REL_TOL: f32 = 0.05;
/// Minimum normal dot product for temporal/spatial reuse and bilateral filtering.
pub const NORMAL_DOT_MIN: f32 = 0.85;
/// Base outward normal offset (m) for thin-wall anti-light-leak visibility rays.
pub const NORMAL_BIAS_M: f32 = 0.025;
/// Maximum culled lights stored per 8x8 workgroup tile in `restir_initial`.
pub const TILE_MAX_LIGHTS: u32 = 64;
/// Exact-enumeration threshold per 8x8 tile: evaluate every light when `tile_count <= 16`.
pub const TILE_EXACT_MAX: u32 = 16;
/// Stochastic candidate draws per pixel when `tile_count > 16`.
pub const TILE_STOCHASTIC_M: u32 = 16;
/// Safety clamp on `W` in the rare `tile_count > 64` overflow fallback.
pub const OVERFLOW_W_CLAMP: f32 = 24.0;
/// Sentinel index for an empty reservoir.
pub const INVALID_LIGHT: u32 = u32::MAX;

const SURF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// Per-pixel ReSTIR DI reservoir stored in half-resolution GPU storage buffers
/// (32 bytes, matches `restir_di.wgsl::DiReservoir`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DiReservoir {
    /// Current local light rank (raw slot unless ordered, `u32::MAX` when empty).
    pub light_idx: u32,
    /// Running sum of RIS weights (`w_sum`).
    pub weight_sum: f32,
    /// Number of candidates seen (`M`), clamped to [`MAX_TEMPORAL_M`].
    pub m: u32,
    /// Unbiased contribution weight `W = weight_sum / (M * p_hat(y))`.
    pub w: f32,
    /// Target PDF `p_hat(y)` at the reservoir's creation point.
    pub p_hat: f32,
    /// World-space light position snapshot (guards temporal reuse against light-list order shifts).
    pub light_pos_x: f32,
    pub light_pos_y: f32,
    pub light_pos_z: f32,
}

impl Default for DiReservoir {
    fn default() -> Self {
        Self {
            light_idx: INVALID_LIGHT,
            weight_sum: 0.0,
            m: 0,
            w: 0.0,
            p_hat: 0.0,
            light_pos_x: 0.0,
            light_pos_y: 0.0,
            light_pos_z: 0.0,
        }
    }
}

/// Per-frame uniform buffer for `restir_di.wgsl` (192 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RestirUniform {
    /// Current frame world -> clip view-projection matrix.
    pub cur_vp: [[f32; 4]; 4],
    /// Previous frame world -> clip view-projection matrix.
    pub prev_vp: [[f32; 4]; 4],
    /// `xyz` = camera world position (m), `w` = `1.0` when previous history is valid else `0.0`.
    pub cam_pos_valid: [f32; 4],
    /// `x` = half_w, `y` = half_h, `z` = full_w, `w` = full_h.
    pub size: [u32; 4],
    /// `x` = frame_idx, `y` = `M_init`, `z` = `MAX_TEMPORAL_M`, `w` = `SPATIAL_NEIGHBORS`.
    pub params: [u32; 4],
    /// `x` = spatial_radius_px, `y` = depth_rel_tol, `z` = normal_dot_min, `w` = normal_bias_m.
    pub tuning: [f32; 4],
}

const FINAL_ON: &str = "--restir-final-visibility";
const FINAL_OFF: &str = "--no-restir-final-visibility";
pub const FINAL_VISIBILITY_SWITCHES: [&str; 2] = [FINAL_ON, FINAL_OFF];

fn final_requested(args: &[String]) -> bool {
    args.iter().rev().find_map(|arg| match arg.as_str() {
        FINAL_ON => Some(true),
        FINAL_OFF => Some(false),
        _ => None,
    }).unwrap_or(false)
}

fn final_visibility() -> bool {
    // Same-launch lab comparisons may roll back a requested check. They
    // cannot create it when the launch configuration excluded it.
    final_requested(crate::rt_gi::process_args())
        && (!crate::lab::enabled() || crate::lab::toggle_bool("di_final_visibility", true))
}

pub mod penumbra; // (`--lamp-pick-fresh`, `--lamp-shadow-history`, `--lamp-tube-shadows`)

const ORDER_ON: &str = "--restir-ordered-proposals";
const ORDER_OFF: &str = "--no-restir-ordered-proposals";
pub const ORDERED_PROPOSAL_SWITCHES: [&str; 2] = [ORDER_ON, ORDER_OFF];
// The first 4 KiB remain the exact rank-to-slot witness.
const ORDER_BYTES: u64 = 1024 * 4;
// Fifteen payload words and two u32 validity lanes per raw slot or canonical rank.
const ORDER_RANK_RECORD_BYTES: u64 = 17 * 4;
const ORDER_BUFFER_BYTES: u64 = ORDER_BYTES + 1024 * ORDER_RANK_RECORD_BYTES;

fn order_requested(args: &[String]) -> bool {
    args.iter().rev().find_map(|arg| match arg.as_str() {
        ORDER_ON => Some(true),
        ORDER_OFF => Some(false),
        _ => None,
    }).unwrap_or(false)
}

// Cache only the immutable launch request. Each lab arm still selects
// its own specialization when constructing the pass.
pub(super) fn order_launch_requested() -> bool {
    static REQUESTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REQUESTED.get_or_init(|| order_requested(crate::rt_gi::process_args()))
}

fn ordered_proposals() -> bool {
    order_launch_requested()
        && (!crate::lab::enabled() || crate::lab::toggle_bool("di_ordered_proposals", true))
}

const SPLIT_ON: &str = "--restir-split-direct";
const SPLIT_OFF: &str = "--no-restir-split-direct";
pub const SPLIT_DIRECT_SWITCHES: [&str; 2] = [SPLIT_ON, SPLIT_OFF];

fn split_requested(args: &[String]) -> bool {
    args.iter().rev().find_map(|arg| match arg.as_str() {
        SPLIT_ON => Some(true),
        SPLIT_OFF => Some(false),
        _ => None,
    }).unwrap_or(false)
}

fn split_enabled(visibility: bool, ordered: bool) -> bool {
    visibility && ordered && split_requested(crate::rt_gi::process_args())
        && (!crate::lab::enabled() || crate::lab::toggle_bool("di_split_direct", true))
}

fn order_supported(limits: &wgpu::Limits) -> bool {
    // Worst case: 11 scene storage buffers (including both interiors
    // and the surface cache), one permutation and three temporal buffers.
    limits.max_storage_buffers_per_shader_stage >= 15
        && limits.max_bindings_per_bind_group >= 6
        && limits.max_buffer_size >= ORDER_BUFFER_BYTES
        && limits.max_storage_buffer_binding_size >= ORDER_BUFFER_BYTES
        && limits.max_compute_invocations_per_workgroup >= 64
        && limits.max_compute_workgroup_size_x >= 64
        && limits.max_compute_workgroups_per_dimension >= 16
        && limits.max_compute_workgroup_storage_size >= 3 * 1024
}

const SKY_BINDING: u32 = 6;

fn sky_supported(limits: &wgpu::Limits, bytes: u64) -> bool {
    // Look, interior (if present), water, DI and the existing sky.
    limits.max_bindings_per_bind_group > SKY_BINDING
        && limits.max_uniform_buffers_per_shader_stage >= 5
        && bytes >= std::mem::size_of::<crate::sky::SkyUniform>() as u64
        && bytes <= u64::from(limits.max_uniform_buffer_binding_size)
}

// The allocation can outlive the traced view, and a DRS subrect can
// change without a resize. Only an uninterrupted pair may reuse history.
#[derive(Default)]
struct OrderedView {
    active: Option<(u32, u32)>,
}

fn ordered_history(
    valid: bool,
    ordered: Option<&mut OrderedView>,
    active: Option<(u32, u32)>,
    sky_cut: bool,
) -> bool {
    let Some(view) = ordered else { return valid };
    let active = active.filter(|&(w, h)| w != 0 && h != 0);
    let continued = active.is_some() && view.active == active;
    view.active = active;
    valid && continued && !sky_cut
}

// Raw slots and canonical ranks share one payload history. The order of
// light records is independent of the viewport used for reprojection.
struct LightIdentity {
    ordered: bool,
    indices: wgpu::Buffer,
    pipe: wgpu::ComputePipeline,
}

impl LightIdentity {
    fn ordered_indices(&self) -> Option<&wgpu::Buffer> {
        self.ordered.then_some(&self.indices)
    }
}

impl RestirDi {
    fn ordered_indices(&self) -> Option<&wgpu::Buffer> {
        self.light_identity.as_ref().and_then(LightIdentity::ordered_indices)
    }

    fn sample_mode(&self) -> penumbra::Mode {
        self.penumbra.as_ref().map_or_else(Default::default, |_| penumbra::wanted())
    }

    fn history_validation(&self) -> &'static str {
        if self.encoded_mode.history { "fresh_shadow_share" }
        else if self.encoded_mode.fresh || self.no_history { "fresh_only" }
        else if self.ordered_indices().is_some() { "ordered_rank_payload" }
        else if self.light_identity.is_some() { "raw_slot_payload" }
        else { "fresh_only_device_limits" }
    }

    // The existing uniform gates both the payload records and reprojection.
    // Do not rewind the seed, ping-pong parity or camera chain on a cut.
    pub(super) fn observe_view(&mut self, active: Option<(u32, u32)>, sky_cut: bool) {
        if let Some(r) = &mut self.recorder {
            r.observe_view(active, sky_cut, self.has_history, self.targets.full_size,
                self.history_view.active, self.parity);
        }
        self.has_history = ordered_history(
            self.has_history, Some(&mut self.history_view), active, sky_cut,
        );
    }
}

impl crate::Renderer {
    pub(super) fn invalidate_ordered_di(&self) {
        // Unsupported camera, departed region, lost TLAS or skipped input.
        // A later composite in this view will publish its own routes.
        if let Some(comp) = &self.rt_composite {
            comp.clear_direct_routes();
        }
        if let Some(state) = &self.restir_di {
            let pass = &mut state.lock().unwrap().pass;
            pass.receivers = None;
            pass.observe_view(None, false);
        }
    }

    /// Start a private staged series on the next common shader seed, like
    /// a locked clip. Never relabel a completed draw or swap the bank to
    /// force a match. A false result needs one real draw before the edit.
    pub fn align_lamp_capture_phase(&self) -> bool {
        let period = crate::CAPTURE_PHASE_PERIOD;
        if let Some(state) = &self.restir_di {
            let mut st = state.lock().unwrap();
            if st.pass.parity != 0 {
                return false;
            }
            st.frame_idx = (st.frame_idx / period + 1).wrapping_mul(period);
            // No history from the variable startup interval. The next
            // render starts a continuous sequence through every later edit.
            st.pass.observe_view(None, false);
            st.pass.receivers = None;
        }
        self.look.align_frame_phase(period);
        true
    }

    /// The attached standalone pass actually compiled the rank pipeline.
    pub fn restir_ordered_proposals(&self) -> bool {
        self.restir_di.as_ref().is_some_and(|s| s.lock().unwrap().pass.ordered_indices().is_some())
    }

    pub fn restir_split_direct(&self) -> bool {
        self.restir_di.as_ref().is_some_and(|s| s.lock().unwrap().pass.split_direct)
    }

    /// Active specialization of the attached direct illumination pass.
    pub fn restir_final_visibility(&self) -> bool {
        self.restir_di.as_ref().is_some_and(|s| s.lock().unwrap().pass.final_visibility)
    }
}

/// Composed WGSL compute shader source (prepended with `rt_scene.wgsl` via `rt_scene::module_source`).
pub fn shader_source() -> String {
    let visible = final_visibility();
    let ordered = ordered_proposals();
    with_edge_samples(identity_source(visible, ordered, split_enabled(visible, ordered), true, ""))
}

// The native final passes already bind the full G-buffer and ray scene.
// Keep the isolated half-resolution kernels usable without a scene.
pub(super) fn with_edge_samples(src: String) -> String {
    const CALL: &str = "// rdi:edge rdi_edge_samples(hp);";
    assert_eq!(src.matches(CALL).count(), 1 + usize::from(src.contains("fn restir_history_resolve(")));
    let mut src = src.replace(CALL, "rdi_edge_samples(hp);");
    src.push('\n');
    src.push_str(&crate::wgsl!("restir_di/edge.wgsl"));
    src
}

#[cfg(test)]
fn visibility_source(check: bool) -> String {
    specialized_source(check, false, false)
}

#[cfg(test)]
fn specialized_source(check: bool, ordered: bool, split: bool) -> String {
    specialized_source_with(check, ordered, split, "")
}

/// Penumbra passes share the ordered payload layout.
fn specialized_source_with(check: bool, ordered: bool, split: bool, extra: &str) -> String {
    identity_source(check, ordered, split, ordered, extra)
}

fn identity_source(check: bool, ordered: bool, split: bool, validate: bool, extra: &str) -> String {
    assert!(!split || (ordered && check));
    assert!(!ordered || validate);
    // Small storage limits keep the original layout. Without a witness
    // no prior slot is safe, so only current and spatial samples survive.
    let src: &str = &crate::wgsl!("restir_di.wgsl");
    let raw;
    let body = if !validate && let Some((before, tail)) = src.split_once("// rdi:ordered-begin")
        && let Some((_, after)) = tail.split_once("// rdi:ordered-end")
    {
        raw = format!("{before}
fn rdi_light_at(i: u32) -> RtLocalLight {{ return rt_local_lights[i]; }}
fn rdi_order_tile(tid: u32) {{}}
fn rdi_tile_at(k: u32) -> u32 {{ return rdi_tile_lights[k]; }}
fn rdi_rank_history_matches(i: u32) -> bool {{ return false; }}
{after}");
        raw.as_str()
    } else {
        src
    };
    // Only the split layout reads two banks during spatial reuse.
    let bank = if split { "rdi_res_in_b" } else { "rdi_res_in_a" };
    // The traced scene binds the same volume table as the clustered lamp loop.
    let rooms = crate::interior_volumes::wgsl_all().replace("lx_interiors", "rt_interiors");
    crate::rt_scene::module_source(&format!(
        "const RDI_ORDERED: bool = {ordered};\nconst RDI_FINAL_VISIBILITY: bool = {check};\nconst RDI_SPLIT_DIRECT: bool = {split};\n{rooms}\n{body}\n\
        fn rdi_spatial_donor(i: u32) -> DiReservoir {{ return {bank}[i]; }}\n{extra}"
    ))
}

// Only the native renderer supplies the sky. Standalone callers keep
// their existing layout and range taper. Main and penumbra modules share
// the same bind group and the clustered light-to-surface extinction.
fn sky_window(mut src: String, bound: bool) -> String {
    if bound {
        let sky = crate::wgsl!("sky_light.wgsl");
        let shared = sky
            .split_once("// shared lamp window begin").unwrap().1
            .split_once("// shared lamp window end").unwrap().0;
        assert_eq!(src.matches("// rdi:sky-window ").count(), 1);
        src = src.replacen("// rdi:sky-window ", "", 1);
        assert_eq!(src.matches("// rdi:road ").count(), 4);
        src = src.replace("// rdi:road ", "");
        let angles = crate::look::sf_select(sky
            .split_once("// shared road angle begin").unwrap().1
            .split_once("// shared road angle end").unwrap().0);
        src.push_str(&format!("\n@group(1) @binding({SKY_BINDING}) var<uniform> skyu: Sky;\n{shared}\n{angles}"));
    }
    src
}

type FrameBgKey = (wgpu::Texture, wgpu::Texture, wgpu::Texture, wgpu::Texture);

struct Targets {
    full_size: (u32, u32),
    half_size: (u32, u32),
    _res_init: wgpu::Buffer,
    _res_hist: [wgpu::Buffer; 2],
    _surf: [wgpu::TextureView; 2],
    _rad_raw: wgpu::TextureView,
    rad_out: wgpu::TextureView,
    bg_initial: [wgpu::BindGroup; 2],
    bg_temporal: [wgpu::BindGroup; 2],
    bg_spatial: [wgpu::BindGroup; 2],
    bg_bilateral: [wgpu::BindGroup; 2],
    bytes: u64,
}

fn make_tex(
    device: &wgpu::Device,
    label: &str,
    size: (u32, u32),
    format: wgpu::TextureFormat,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

fn make_res_buf(device: &wgpu::Device, label: &str, count: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: count.max(1) * std::mem::size_of::<DiReservoir>() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | evidence::copy_src(),
        mapped_at_creation: false,
    })
}

/// Half-resolution ReSTIR DI / MegaLights stochastic many-light shadowing pass.
pub struct RestirDi {
    final_visibility: bool,
    split_direct: bool,
    /// (`--lamp-pick-fresh`) no pass reads the reservoir histories: one record each.
    no_history: bool,
    encoded_mode: penumbra::Mode,
    shadow_history_input: bool,
    recorder: Option<Box<evidence::Recorder>>,
    source_probe: Option<wgpu::ComputePipeline>,
    uniform_buf: wgpu::Buffer,
    sky: Option<wgpu::Buffer>,
    bgl_frame: wgpu::BindGroupLayout,
    bgl_initial: wgpu::BindGroupLayout,
    bgl_temporal: wgpu::BindGroupLayout,
    bgl_spatial: wgpu::BindGroupLayout,
    bgl_bilateral: wgpu::BindGroupLayout,
    light_identity: Option<LightIdentity>,
    /// (`--lamp-pick-fresh`, `--lamp-shadow-history`, `--lamp-tube-shadows`) built when asked for, or in a lab.
    penumbra: Option<Box<penumbra::Penumbra>>,
    pipe_initial: wgpu::ComputePipeline,
    pipe_temporal: wgpu::ComputePipeline,
    pipe_spatial: wgpu::ComputePipeline,
    pipe_bilateral: wgpu::ComputePipeline,
    targets: Targets,
    frame_bg: Option<(FrameBgKey, wgpu::BindGroup)>,
    has_history: bool,
    history_view: OrderedView,
    receivers: Option<receivers::Submission>,
    parity: usize,
}

impl RestirDi {
    /// Final shadowed local-light diffuse irradiance output format (`Rgba16Float`, `a = confidence`).
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

    /// Construct the ReSTIR DI compute pipelines and initial half-resolution targets.
    ///
    /// Reuses `rt.bind_group_layout()` at `@group(0)` (which already supplies `look: Look`,
    /// `rt_acc`, `rt_local_lights`, and `rt_local_count` with `COMPUTE` visibility).
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        rt: &RtScene,
        _look_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        Self::new_with_sky(device, width, height, rt, None)
    }

    pub(crate) fn new_with_sky(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        rt: &RtScene,
        sky: Option<&wgpu::Buffer>,
    ) -> Self {
        let sky = sky.filter(|b| b.usage().contains(wgpu::BufferUsages::UNIFORM)
            && sky_supported(&device.limits(), b.size()));
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("restir-di-uniform"),
            size: std::mem::size_of::<RestirUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST
                | if cfg!(test) { wgpu::BufferUsages::COPY_SRC } else { evidence::copy_src() },
            mapped_at_creation: false,
        });

        let e = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let ubuf = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let sbuf_ro = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let sbuf_rw = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let tex = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let depth_tex = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let store = |format| wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let bgl = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };

        let requested = ordered_proposals();
        let validate = order_supported(&device.limits());
        let ordered = requested && validate;
        if requested && !ordered {
            eprintln!("--restir-ordered-proposals unavailable at these device limits, retaining the raw light list");
        }
        let mut frame_entries = vec![e(0, ubuf), e(1, depth_tex), e(2, tex), e(3, tex), e(4, tex)];
        if validate { frame_entries.push(e(5, sbuf_rw)); }
        if sky.is_some() { frame_entries.push(e(SKY_BINDING, ubuf)); }
        let bgl_frame = bgl("restir-di-bgl-frame", &frame_entries);
        let bgl_initial = bgl(
            "restir-di-bgl-initial",
            &[e(2, sbuf_rw), e(5, store(SURF_FORMAT))],
        );
        let bgl_temporal = bgl(
            "restir-di-bgl-temporal",
            &[e(0, sbuf_ro), e(1, sbuf_ro), e(2, sbuf_rw), e(3, tex), e(4, tex)],
        );
        let final_visibility = final_visibility();
        let split_direct = split_enabled(final_visibility, ordered);
        let spatial_entries = [
            e(0, sbuf_ro), e(3, tex), e(7, store(Self::FORMAT)), e(1, sbuf_ro),
        ];
        let bgl_spatial = bgl(
            "restir-di-bgl-spatial",
            &spatial_entries[..3 + usize::from(split_direct)],
        );
        let bgl_bilateral = bgl(
            "restir-di-bgl-bilateral",
            &[e(3, tex), e(6, tex), e(7, store(Self::FORMAT))],
        );

        let mut src = with_edge_samples(sky_window(
            identity_source(final_visibility, ordered, split_direct, validate, ""), sky.is_some(),
        ));
        if evidence::enabled() {
            src.push_str(evidence::source::shader());
        }
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("restir_di.wgsl"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });

        let make_pipe = |entry_point: &str, stage_bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry_point),
                bind_group_layouts: &[Some(rt.bind_group_layout()), Some(&bgl_frame), Some(stage_bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let light_identity = validate.then(|| LightIdentity {
            ordered,
            indices: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("restir-di-light-identity"),
                size: ORDER_BUFFER_BYTES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            pipe: make_pipe("restir_order", &bgl_initial),
        });
        let source_probe = evidence::enabled().then(|| {
            let layout = bgl("shot-di-source-probe", &[e(3, tex), e(6, tex), e(10, sbuf_rw)]);
            make_pipe("di_source_probe", &layout)
        });
        let pipe_initial = make_pipe("restir_initial", &bgl_initial);
        let pipe_temporal = make_pipe("restir_temporal", &bgl_temporal);
        let pipe_spatial = make_pipe("restir_spatial", &bgl_spatial);
        let pipe_bilateral = make_pipe("restir_bilateral", &bgl_bilateral);

        let penumbra = (split_direct && penumbra::built())
            .then(|| Box::new(penumbra::Penumbra::new(device, rt, &bgl_frame, &bgl_initial, &bgl_temporal, &bgl_spatial, sky.is_some())));

        let no_history = penumbra.is_some()
            && penumbra::no_reservoir_history(penumbra::fresh_launched(), crate::lab::enabled(), evidence::enabled());

        let targets = Self::make_targets(
            device,
            width.max(1),
            height.max(1),
            &bgl_initial,
            &bgl_temporal,
            &bgl_spatial,
            &bgl_bilateral,
            split_direct,
            no_history,
        );

        Self {
            final_visibility,
            split_direct,
            no_history,
            encoded_mode: penumbra::Mode::default(),
            shadow_history_input: false,
            recorder: None,
            source_probe,
            uniform_buf,
            sky: sky.cloned(),
            bgl_frame,
            bgl_initial,
            bgl_temporal,
            bgl_spatial,
            bgl_bilateral,
            light_identity,
            penumbra,
            pipe_initial,
            pipe_temporal,
            pipe_spatial,
            pipe_bilateral,
            targets,
            frame_bg: None,
            has_history: false,
            history_view: OrderedView::default(),
            receivers: None,
            parity: 0,
        }
    }

    fn make_targets(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        bgl_initial: &wgpu::BindGroupLayout,
        bgl_temporal: &wgpu::BindGroupLayout,
        bgl_spatial: &wgpu::BindGroupLayout,
        bgl_bilateral: &wgpu::BindGroupLayout,
        split_direct: bool,
        no_history: bool,
    ) -> Targets {
        let full_size = (width.max(1), height.max(1));
        let half_size = ((full_size.0 / 2).max(1), (full_size.1 / 2).max(1));
        let px = half_size.0 as u64 * half_size.1 as u64;

        let res_init = make_res_buf(device, "restir-di-res-init", px);
        let kept = if no_history { 1 } else { px };
        let res_hist = [
            make_res_buf(device, "restir-di-res-hist0", kept),
            make_res_buf(device, "restir-di-res-hist1", kept),
        ];
        let surf = [
            make_tex(device, "restir-di-surf0", half_size, SURF_FORMAT),
            make_tex(device, "restir-di-surf1", half_size, SURF_FORMAT),
        ];
        let rad_raw = make_tex(device, "restir-di-rad-raw", half_size, Self::FORMAT);
        // Keep the original half-grid in the upper left. The other parity
        // regions hold only current-frame coverage and edge irradiance.
        // Splitting by the active extent keeps DRS and odd edges addressable.
        let rad_out = make_tex(device, "restir-di-rad-out", full_size, Self::FORMAT);

        use wgpu::BindingResource::TextureView as T;
        let be = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let bg = |label, layout, entries: &[wgpu::BindGroupEntry]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries,
            })
        };

        let bg_initial = [0, 1].map(|p| {
            bg(
                "restir-di-bg-initial",
                bgl_initial,
                &[be(2, res_init.as_entire_binding()), be(5, T(&surf[p]))],
            )
        });
        let bg_temporal = [0, 1].map(|p| {
            bg(
                "restir-di-bg-temporal",
                bgl_temporal,
                &[
                    be(0, res_init.as_entire_binding()),
                    be(1, res_hist[1 - p].as_entire_binding()),
                    be(2, res_hist[p].as_entire_binding()),
                    be(3, T(&surf[p])),
                    be(4, T(&surf[1 - p])),
                ],
            )
        });
        let bg_spatial = [0, 1].map(|p| {
            let entries = [
                be(0, res_hist[p].as_entire_binding()),
                be(3, T(&surf[p])),
                be(7, T(&rad_raw)),
                be(1, res_init.as_entire_binding()),
            ];
            bg("restir-di-bg-spatial", bgl_spatial, &entries[..3 + usize::from(split_direct)])
        });
        let bg_bilateral = [0, 1].map(|p| {
            bg(
                "restir-di-bg-bilateral",
                bgl_bilateral,
                &[be(3, T(&surf[p])), be(6, T(&rad_raw)), be(7, T(&rad_out))],
            )
        });

        let res_bytes = (px + 2 * kept) * std::mem::size_of::<DiReservoir>() as u64;
        let surf_bytes = 2 * px * 16;
        let rad_bytes = (px + u64::from(full_size.0) * u64::from(full_size.1)) * 8;
        let bytes = res_bytes + surf_bytes + rad_bytes;

        Targets {
            full_size,
            half_size,
            _res_init: res_init,
            _res_hist: res_hist,
            _surf: surf,
            _rad_raw: rad_raw,
            rad_out,
            bg_initial,
            bg_temporal,
            bg_spatial,
            bg_bilateral,
            bytes,
        }
    }

    /// Reallocate half-resolution reservoirs and textures when the viewport size changes.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let full_size = (width.max(1), height.max(1));
        if self.targets.full_size == full_size {
            return;
        }
        self.targets = Self::make_targets(
            device,
            full_size.0,
            full_size.1,
            &self.bgl_initial,
            &self.bgl_temporal,
            &self.bgl_spatial,
            &self.bgl_bilateral,
            self.split_direct,
            self.no_history,
        );
        self.frame_bg = None;
        self.has_history = false;
    }

    /// Packed irradiance. Half-resolution anchors keep their original coordinates.
    /// Remaining texels carry edge irradiance with alpha one for a resolved receiver.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.targets.rad_out
    }

    /// Total GPU bytes allocated for half-resolution reservoirs and intermediate/output textures.
    pub fn target_bytes(&self) -> u64 {
        self.targets.bytes + self.light_identity.as_ref().map_or(0, |_| ORDER_BUFFER_BYTES)
    }

    /// Encode the 4-stage ReSTIR DI compute pipeline (`restir_initial`, `restir_temporal`,
    /// `restir_spatial`, `restir_bilateral`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        rt: &RtScene,
        _look_bg: &wgpu::BindGroup,
        depth: &wgpu::TextureView,
        gb_a: &wgpu::TextureView,
        gb_b: &wgpu::TextureView,
        gb_n: &wgpu::TextureView,
        cur_vp: [[f32; 4]; 4],
        prev_vp: [[f32; 4]; 4],
        cam_pos: [f32; 3],
        frame_idx: u32,
        ts: crate::lighting::Ts<'_>,
    ) {
        if !rt.live() {
            crate::lighting::empty_span(encoder, ts, crate::lighting::Q_RESTIR_DI, "restir-di (no rt)");
            self.has_history = false;
            return;
        }
        let dt = depth.texture();
        let full_w = dt.width().max(1);
        let full_h = dt.height().max(1);
        if self.targets.full_size != (full_w, full_h) {
            self.resize(device, full_w, full_h);
        }

        let key: FrameBgKey = (
            dt.clone(),
            gb_a.texture().clone(),
            gb_b.texture().clone(),
            gb_n.texture().clone(),
        );
        if self.frame_bg.as_ref().is_none_or(|(k, _)| *k != key) {
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(gb_a) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(gb_b) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(gb_n) },
            ];
            if let Some(order) = &self.light_identity {
                entries.push(wgpu::BindGroupEntry { binding: 5, resource: order.indices.as_entire_binding() });
            }
            if let Some(sky) = &self.sky {
                entries.push(wgpu::BindGroupEntry { binding: SKY_BINDING, resource: sky.as_entire_binding() });
            }
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("restir-di-bg-frame"),
                layout: &self.bgl_frame,
                entries: &entries,
            });
            self.frame_bg = Some((key, bg));
        }

        // A DRS subrect shares the allocation but has its own camera and
        // reservoir stride. Match the composite's half-size rounding.
        let (full_w, full_h) = self.history_view.active
            .map_or((full_w, full_h), |(w, h)| (w.min(full_w), h.min(full_h)));
        let (half_w, half_h) = ((full_w / 2).max(1), (full_h / 2).max(1));
        let mode = self.sample_mode();
        let history_valid = self.penumbra.as_mut().is_some_and(|p| p.begin(device, mode, &self.targets, self.has_history));
        let uni = RestirUniform {
            cur_vp,
            prev_vp,
            cam_pos_valid: [cam_pos[0], cam_pos[1], cam_pos[2], if self.has_history { 1.0 } else { 0.0 }],
            size: [half_w, half_h, full_w, full_h],
            params: [frame_idx, M_INIT | u32::from(mode.top) << 16, MAX_TEMPORAL_M, if mode.history { u32::from(history_valid) } else { SPATIAL_NEIGHBORS }],
            tuning: [SPATIAL_RADIUS_PX, DEPTH_REL_TOL, NORMAL_DOT_MIN, NORMAL_BIAS_M],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uni));

        let p = self.parity;
        let groups = (half_w.div_ceil(8), half_h.div_ceil(8));
        let frame_bg = &self.frame_bg.as_ref().unwrap().1;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("restir-di"),
                timestamp_writes: crate::lighting::compute_writes(ts, crate::lighting::Q_RESTIR_DI),
            });
            pass.set_bind_group(0, rt.di_bind_group(), &[]);
            pass.set_bind_group(1, frame_bg, &[]);

            // Same timestamp scope and live RT bindings. Dispatch boundaries
            // order the rank writes before every consumer, including overflow.
            if let Some(order) = &self.light_identity {
                pass.set_pipeline(&order.pipe);
                pass.set_bind_group(2, &self.targets.bg_initial[p], &[]);
                pass.dispatch_workgroups(16, 1, 1);
            }
            if let Some(extra) = self.penumbra.as_ref().filter(|_| mode.any()) {
                extra.encode(&mut pass, mode, &self.targets, &self.pipe_bilateral, p, groups);
            } else {
                pass.set_pipeline(&self.pipe_initial);
                pass.set_bind_group(2, &self.targets.bg_initial[p], &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);

                pass.set_pipeline(&self.pipe_temporal);
                pass.set_bind_group(2, &self.targets.bg_temporal[p], &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);

                pass.set_pipeline(&self.pipe_spatial);
                pass.set_bind_group(2, &self.targets.bg_spatial[p], &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);

                pass.set_pipeline(&self.pipe_bilateral);
                pass.set_bind_group(2, &self.targets.bg_bilateral[p], &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
        }

        self.encoded_mode = mode;
        self.shadow_history_input = history_valid;
        if let Some(r) = &mut self.recorder {
            r.record(device, encoder, rt, frame_bg, self.source_probe.as_ref(), &self.uniform_buf, &self.targets, p, uni, mode,
                     self.light_identity.as_ref().and_then(LightIdentity::ordered_indices));
        }
        self.parity = 1 - self.parity;
        self.has_history = true;
    }
}

/// CPU mirror of `restir_di.wgsl::rdi_shadow_origin` (normal-offset + distance-adaptive slope bias).
pub fn cpu_shadow_origin(world: Vec3, n: Vec3, l: Vec3, view_dist: f32, light_dist: f32) -> Vec3 {
    let nl = n.dot(l).clamp(0.0, 1.0);
    let sin_theta = (1.0 - nl * nl).max(0.0).sqrt();
    let base_bias = NORMAL_BIAS_M + 0.0025 * view_dist;
    let normal_offset = (base_bias * (1.0 + 1.5 * sin_theta)).min(0.18f32.min(light_dist * 0.25));
    world + n * normal_offset
}

/// CPU mirror of `restir_di.wgsl` RIS reservoir update + temporal `M` clamping (for unit tests).
pub fn cpu_ris_sample(p_hats: &[f32], m_init: u32, rng_state: &mut u64) -> DiReservoir {
    let n = p_hats.len();
    if n == 0 || m_init == 0 {
        return DiReservoir::default();
    }
    let next_u64 = |s: &mut u64| -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s
    };
    let mut res = DiReservoir::default();
    let inv_source_pdf = n as f32;
    for _ in 0..m_init {
        let idx = (next_u64(rng_state) >> 32) as usize % n;
        let p_hat = p_hats[idx].max(0.0);
        let w_i = p_hat * inv_source_pdf;
        res.weight_sum += w_i;
        res.m += 1;
        let u = ((next_u64(rng_state) >> 40) as f32) * (1.0 / 16777216.0);
        if w_i > 0.0 && u * res.weight_sum < w_i {
            res.light_idx = idx as u32;
            res.p_hat = p_hat;
        }
    }
    if res.light_idx != INVALID_LIGHT && res.p_hat > 1e-8 && res.m > 0 {
        res.w = res.weight_sum / (res.m as f32 * res.p_hat);
    }
    res
}

/// CPU mirror of `restir_di.wgsl::restir_initial` workgroup tile-culled RIS sampling.
///
/// `all_p_hats` holds target PDFs for every light in the city-wide list (`0..n_lights`);
/// `tile_lights` holds the indices of lights whose bounding sphere overlaps the 8x8 tile AABB.
pub fn cpu_tile_culled_ris_sample(
    all_p_hats: &[f32],
    tile_lights: &[usize],
    rng_state: &mut u64,
) -> DiReservoir {
    let n_lights = all_p_hats.len();
    let tile_count = tile_lights.len();
    if n_lights == 0 || tile_count == 0 {
        return DiReservoir::default();
    }
    let next_u64 = |s: &mut u64| -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s
    };
    let mut res = DiReservoir::default();
    let w_norm_denom: f32;
    let clamp_w: bool;

    if tile_count <= TILE_EXACT_MAX as usize {
        for &cand_idx in tile_lights {
            let p_hat = all_p_hats[cand_idx].max(0.0);
            res.weight_sum += p_hat;
            let u = ((next_u64(rng_state) >> 40) as f32) * (1.0 / 16777216.0);
            if p_hat > 0.0 && u * res.weight_sum < p_hat {
                res.light_idx = cand_idx as u32;
                res.p_hat = p_hat;
            }
        }
        res.m = M_INIT;
        w_norm_denom = 1.0;
        clamp_w = false;
    } else if tile_count <= TILE_MAX_LIGHTS as usize {
        let m_draws = TILE_STOCHASTIC_M;
        let inv_source_pdf = tile_count as f32;
        for _ in 0..m_draws {
            let cand_idx = tile_lights[(next_u64(rng_state) >> 32) as usize % tile_count];
            let p_hat = all_p_hats[cand_idx].max(0.0);
            let w_i = p_hat * inv_source_pdf;
            res.weight_sum += w_i;
            let u = ((next_u64(rng_state) >> 40) as f32) * (1.0 / 16777216.0);
            if w_i > 0.0 && u * res.weight_sum < w_i {
                res.light_idx = cand_idx as u32;
                res.p_hat = p_hat;
            }
        }
        res.m = M_INIT;
        w_norm_denom = m_draws as f32;
        clamp_w = false;
    } else {
        let m_draws = TILE_STOCHASTIC_M;
        let inv_source_pdf = n_lights as f32;
        for _ in 0..m_draws {
            let cand_idx = (next_u64(rng_state) >> 32) as usize % n_lights;
            let p_hat = all_p_hats[cand_idx].max(0.0);
            let w_i = p_hat * inv_source_pdf;
            res.weight_sum += w_i;
            let u = ((next_u64(rng_state) >> 40) as f32) * (1.0 / 16777216.0);
            if w_i > 0.0 && u * res.weight_sum < w_i {
                res.light_idx = cand_idx as u32;
                res.p_hat = p_hat;
            }
        }
        res.m = M_INIT;
        w_norm_denom = m_draws as f32;
        clamp_w = true;
    }

    if res.light_idx != INVALID_LIGHT && res.p_hat > 1e-8 && res.m > 0 {
        let mut w_val = res.weight_sum / (w_norm_denom * res.p_hat);
        if clamp_w {
            w_val = w_val.min(OVERFLOW_W_CLAMP);
        }
        res.w = w_val;
    } else {
        res.w = 0.0;
        res.weight_sum = 0.0;
    }
    res
}

/// CPU mirror of temporal reservoir MIS merge with `M <= MAX_TEMPORAL_M` clamping.
pub fn cpu_temporal_merge(
    cur: DiReservoir,
    mut prev: DiReservoir,
    p_prev_at_cur: f32,
    u: f32,
) -> DiReservoir {
    prev.m = prev.m.min(MAX_TEMPORAL_M);
    let m_cur = cur.m as f32;
    let m_prev = prev.m as f32;
    let mut out = DiReservoir::default();
    let mut w_sum = 0.0f32;

    if cur.light_idx != INVALID_LIGHT && cur.w > 0.0 && cur.p_hat > 1e-8 {
        let mis_cur = (m_cur * cur.p_hat) / (m_cur * cur.p_hat + m_prev * cur.p_hat).max(1e-8);
        let w_c = mis_cur * cur.p_hat * cur.w;
        w_sum += w_c;
        if w_c > 0.0 {
            out.light_idx = cur.light_idx;
            out.p_hat = cur.p_hat;
        }
    }
    if prev.light_idx != INVALID_LIGHT && prev.w > 0.0 && p_prev_at_cur > 1e-8 && prev.m > 0 {
        let p_prev_at_prev = prev.p_hat.max(p_prev_at_cur);
        let mis_prev = (m_prev * p_prev_at_prev) / (m_cur * p_prev_at_cur + m_prev * p_prev_at_prev).max(1e-8);
        let w_p = mis_prev * p_prev_at_cur * prev.w;
        w_sum += w_p;
        if w_p > 0.0 && u * w_sum < w_p {
            out.light_idx = prev.light_idx;
            out.p_hat = p_prev_at_cur;
        }
    }
    out.m = (cur.m + prev.m).min(MAX_TEMPORAL_M);
    out.weight_sum = w_sum;
    if out.light_idx != INVALID_LIGHT && out.p_hat > 1e-8 && w_sum > 0.0 {
        out.w = w_sum / out.p_hat;
    }
    out
}

#[cfg(test)]
mod edge;
#[cfg(test)]
mod ordered;
#[cfg(test)]
mod ownership;
#[cfg(test)]
mod splitlight;
#[cfg(test)]
mod visibility;

#[cfg(test)]
mod tests {
    use super::*;

    /// `restir_bilateral` on flat geometry (a port): a 5x5 field of one radiance with one
    /// spike 500 times it keeps its mean under `--true-sources`, and loses it without.
    #[test]
    fn the_true_bilateral_keeps_a_spikes_light() {
        const N: i32 = 17;
        let run = |truth: bool| {
            let x = |q: (i32, i32)| if q == (N / 2, N / 2) { 50.0f64 } else { 0.1 };
            let k = [0.0625, 0.25, 0.375, 0.25, 0.0625];
            let inside = |a: i32, b: i32| (0..N).contains(&a) && (0..N).contains(&b);
            let mut total = 0.0;
            for y in 0..N {
                for h in 0..N {
                    let nb: Vec<f64> = (-1..=1)
                        .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
                        .filter(|&(dx, dy)| (dx, dy) != (0, 0) && inside(h + dx, y + dy))
                        .map(|(dx, dy)| x((h + dx, y + dy)))
                        .collect();
                    let mean = nb.iter().sum::<f64>() / nb.len() as f64;
                    let cap = if truth { f64::MAX } else { (mean * 3.5).max(0.5) };
                    let sigma = (1.35 * mean.max(x((h, y)).min(cap))).max(0.35);
                    let (mut sum, mut w_sum) = (0.0, 0.0);
                    for dy in -2..=2i32 {
                        for dx in -2..=2i32 {
                            if !inside(h + dx, y + dy) {
                                continue;
                            }
                            let v = x((h + dx, y + dy)).min(cap);
                            let w = k[(dx + 2) as usize] * k[(dy + 2) as usize] * if truth { 1.0 } else { (-(v - mean).abs() / sigma).exp() };
                            sum += v * w;
                            w_sum += w;
                        }
                    }
                    total += (sum / w_sum).min(cap);
                }
            }
            let input = (N * N - 1) as f64 * 0.1 + 50.0;
            total / input
        };
        let (on, off) = (run(true), run(false));
        println!("kept: {on:.4} under --true-sources, {off:.4} without");
        assert!((on - 1.0).abs() < 1e-3, "{on}");
        assert!(off < 0.8, "{off}");
        let shader = crate::wgsl!("restir_di.wgsl");
        assert!(shader.contains("3.0e38, TRUE_SOURCES)") && shader.contains("1.0, TRUE_SOURCES);"));
    }

    #[test]
    fn restir_di_wgsl_validates_and_struct_layouts_match() {
        let variants = [
            ("none", crate::look::ShaderFeatures::NONE),
            ("restir_only", crate::look::ShaderFeatures { restir_di: true, ..crate::look::ShaderFeatures::NONE }),
            ("all_plus_restir", crate::look::ShaderFeatures { restir_di: true, ..crate::look::ShaderFeatures::ALL }),
            ("market_source_restir", crate::look::ShaderFeatures {
                restir_di: true, rt_interior_emitters: true, source_lighting: true,
                supermarket: true, interior_pbr: true, station_patina: true,
                dynamic_lighting: true, radiance_cache: true,
                ..crate::look::ShaderFeatures::NONE
            }),
            (
                "realtime_gi_plus_restir",
                crate::look::ShaderFeatures {
                    rt_gi: true,
                    radiance_cache: true,
                    restir_di: true,
                    dynamic_lighting: true,
                    interior_volumes: true,
                    ..crate::look::ShaderFeatures::NONE
                },
            ),
        ];

        for (name, features) in variants {
            let src = crate::look::with_shader_features(features, shader_source);
            let module = wgpu::naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
            let info = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));

            let struct_span = |ty_name: &str| -> usize {
                let (_, ty) = module
                    .types
                    .iter()
                    .find(|(_, t)| t.name.as_deref() == Some(ty_name))
                    .unwrap_or_else(|| panic!("{name}: missing struct {ty_name}"));
                let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else {
                    panic!("{name}: {ty_name} is not a struct");
                };
                span as usize
            };

            assert_eq!(struct_span("DiReservoir"), std::mem::size_of::<DiReservoir>(), "{name}: DiReservoir size mismatch");
            assert_eq!(struct_span("RestirUniform"), std::mem::size_of::<RestirUniform>(), "{name}: RestirUniform size mismatch");
            assert_eq!(std::mem::size_of::<DiReservoir>(), 32);
            assert_eq!(std::mem::size_of::<RestirUniform>(), 192);

            for ep in ["restir_initial", "restir_temporal", "restir_spatial", "restir_bilateral"] {
                assert!(
                    module.entry_points.iter().any(|e| e.name == ep),
                    "{name}: missing compute entry point {ep}"
                );
            }

            #[cfg(target_os = "macos")]
            {
                let opts = wgpu::naga::back::msl::Options {
                    lang_version: (2, 4),
                    ..Default::default()
                };
                let (msl, _) = wgpu::naga::back::msl::write_string(
                    &module,
                    &info,
                    &opts,
                    &wgpu::naga::back::msl::PipelineOptions::default(),
                )
                .unwrap_or_else(|e| panic!("{name}: Metal MSL translation failed: {e:?}"));
                assert!(
                    msl.contains("threadgroup_barrier") && msl.contains("rdi_tile_lights"),
                    "{name}: expected workgroup-shared tile culling in Metal 2.4 MSL output"
                );
            }
            let _ = info;
        }
    }

    #[test]
    fn cpu_ris_is_unbiased_and_temporal_m_clamps_to_20() {
        // Synthetic many-light scene with 64 lights spanning streetlamps, shop lights, and bright headlights.
        let mut lights_p_hat = vec![0.0f32; 64];
        for (i, p) in lights_p_hat.iter_mut().enumerate() {
            *p = match i {
                0..=3 => 25.0,    // nearby headlights / hero streetlamps
                4..=15 => 4.5,    // mid-range streetlamps
                16..=39 => 0.8,   // shop windows / distant lamps
                _ => 0.0,         // back-facing / out-of-range
            };
        }
        let exact_total: f64 = lights_p_hat.iter().map(|&v| v as f64).sum();

        // Monte Carlo check over 60,000 independent RIS draws (M_init = 8):
        // E[p_hat(y) * W] must converge to exact_total (unbiased energy conservation).
        let trials = 60_000usize;
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let mut sum_est = 0.0f64;
        for _ in 0..trials {
            let r = cpu_ris_sample(&lights_p_hat, M_INIT, &mut rng);
            if r.light_idx != INVALID_LIGHT {
                sum_est += lights_p_hat[r.light_idx as usize] as f64 * r.w as f64;
            }
        }
        let mean_est = sum_est / trials as f64;
        let rel_err = (mean_est - exact_total).abs() / exact_total;
        assert!(
            rel_err < 0.02,
            "RIS estimator biased: mean={mean_est:.4}, exact={exact_total:.4}, rel_err={rel_err:.4}"
        );

        // Temporal merge M clamping: merging many frames must never exceed MAX_TEMPORAL_M (20),
        // and must preserve unbiased energy when merging steady-state reservoirs.
        let mut hist = DiReservoir::default();
        let mut merged_sum = 0.0f64;
        let temporal_trials = 20_000usize;
        for t in 0..temporal_trials {
            let cur = cpu_ris_sample(&lights_p_hat, M_INIT, &mut rng);
            let p_prev_at_cur = if hist.light_idx != INVALID_LIGHT {
                lights_p_hat[hist.light_idx as usize]
            } else {
                0.0
            };
            let u = ((t as u32).wrapping_mul(2654435761) >> 8) as f32 * (1.0 / 16777216.0);
            hist = cpu_temporal_merge(cur, hist, p_prev_at_cur, u);
            assert!(hist.m <= MAX_TEMPORAL_M, "temporal M exceeded 20: {}", hist.m);
            if t >= 100 && hist.light_idx != INVALID_LIGHT {
                merged_sum += lights_p_hat[hist.light_idx as usize] as f64 * hist.w as f64;
            }
        }
        let temporal_mean = merged_sum / (temporal_trials - 100) as f64;
        let temporal_err = (temporal_mean - exact_total).abs() / exact_total;
        assert!(
            temporal_err < 0.04,
            "temporal MIS merge biased: mean={temporal_mean:.4}, exact={exact_total:.4}, rel_err={temporal_err:.4}"
        );
    }

    #[test]
    fn normal_offset_visibility_bias_prevents_thin_wall_light_leaking() {
        // Thin wall at x = 0.0 (thickness 0.08 m, spanning x in [-0.08, 0.0]).
        // Receiver is on the front face at x = 0.0 with outward normal +X.
        // A light is behind the thin wall at x = -2.0 (occluded) vs in front at x = +4.0 (visible).
        let receiver = Vec3::new(0.0, 1.5, 0.0);
        let n = Vec3::new(1.0, 0.0, 0.0);

        for view_dist in [1.0f32, 10.0, 40.0] {
            // Case A: Light behind the thin wall (at grazing angle too).
            let light_behind = Vec3::new(-0.20, 4.5, 0.0);
            let to_behind = light_behind - receiver;
            let dist_behind = to_behind.length();
            let origin_behind = cpu_shadow_origin(receiver, n, to_behind / dist_behind, view_dist, dist_behind);
            // Biased origin MUST stay strictly on the +X (front) side of the wall so the ray
            // towards `light_behind` crosses the wall plane x = 0.0 and gets occluded!
            assert!(
                origin_behind.x > 0.015,
                "origin must stay strictly in front of thin wall at view_dist={view_dist}: got x={}",
                origin_behind.x
            );
            // Ray parameter t where ray crosses wall plane x = 0.0:
            let dir_behind = (light_behind - origin_behind).normalize();
            let t_wall = -origin_behind.x / dir_behind.x;
            let max_t = (light_behind - origin_behind).length() - 0.06f32.min(0.05 * (light_behind - origin_behind).length());
            assert!(
                t_wall > 0.015 && t_wall < max_t,
                "shadow ray must intersect thin wall before reaching occluded light: t_wall={t_wall}, max_t={max_t}"
            );

            // Case B: Visible light in front of the wall at grazing incidence.
            let light_front = Vec3::new(0.5, 6.0, 0.0);
            let to_front = light_front - receiver;
            let dist_front = to_front.length();
            let origin_front = cpu_shadow_origin(receiver, n, to_front / dist_front, view_dist, dist_front);
            assert!(origin_front.x > receiver.x, "origin must lift off receiver to avoid self-intersection");
            assert!(origin_front.x < light_front.x, "origin must not overshoot front light");
        }
    }

    #[test]
    fn tile_culled_ris_eliminates_outdoor_firefly_variance_and_handles_overflow() {
        // Outdoor night scenario (like Geary Underpass / Kerouac Alley):
        // 1024 city-wide lights, only 4 within range of this 8x8 tile.
        let mut all_p_hats = vec![0.0f32; 1024];
        all_p_hats[17] = 12.0;
        all_p_hats[104] = 3.5;
        all_p_hats[512] = 1.2;
        all_p_hats[889] = 0.3;
        let tile_sparse = vec![17usize, 104, 512, 889];
        let exact_sparse: f64 = tile_sparse.iter().map(|&i| all_p_hats[i] as f64).sum();

        let trials = 10_000usize;
        let mut rng_naive = 0x1111_2222_3333_4444u64;
        let mut rng_tile = 0x1111_2222_3333_4444u64;
        let mut naive_sq_err = 0.0f64;
        let mut naive_max_spike = 0.0f64;
        let mut tile_max_err = 0.0f64;

        for _ in 0..trials {
            let r_naive = cpu_ris_sample(&all_p_hats, M_INIT, &mut rng_naive);
            let est_naive = if r_naive.light_idx != INVALID_LIGHT {
                all_p_hats[r_naive.light_idx as usize] as f64 * r_naive.w as f64
            } else {
                0.0
            };
            naive_sq_err += (est_naive - exact_sparse).powi(2);
            naive_max_spike = naive_max_spike.max(est_naive);

            let r_tile = cpu_tile_culled_ris_sample(&all_p_hats, &tile_sparse, &mut rng_tile);
            assert_ne!(r_tile.light_idx, INVALID_LIGHT, "exact tile RIS must never miss active tile lights");
            let est_tile = all_p_hats[r_tile.light_idx as usize] as f64 * r_tile.w as f64;
            tile_max_err = tile_max_err.max((est_tile - exact_sparse).abs());
        }
        let naive_rms = (naive_sq_err / trials as f64).sqrt();
        assert!(
            naive_max_spike > exact_sparse * 20.0 && naive_rms > exact_sparse * 2.0,
            "sanity check: naive uniform RIS over 1024 lights produces huge fireflies (max={naive_max_spike:.1}, rms={naive_rms:.1})"
        );
        assert!(
            tile_max_err < 1e-4,
            "exact tile RIS (<=16 lights) must have zero luminance variance: max_err={tile_max_err}"
        );

        // Dense tile (40 overlapping lights out of 1024): M = 16 stochastic draws from tile list.
        let mut dense_p_hats = vec![0.0f32; 1024];
        let tile_dense: Vec<usize> = (0..40).map(|k| k * 23).collect();
        for (k, &idx) in tile_dense.iter().enumerate() {
            dense_p_hats[idx] = if k < 4 { 10.0 } else if k < 16 { 2.5 } else { 0.4 };
        }
        let exact_dense: f64 = tile_dense.iter().map(|&i| dense_p_hats[i] as f64).sum();
        let mut dense_sum = 0.0f64;
        let dense_trials = 40_000usize;
        for _ in 0..dense_trials {
            let r = cpu_tile_culled_ris_sample(&dense_p_hats, &tile_dense, &mut rng_tile);
            if r.light_idx != INVALID_LIGHT {
                dense_sum += dense_p_hats[r.light_idx as usize] as f64 * r.w as f64;
            }
        }
        let dense_mean = dense_sum / dense_trials as f64;
        let dense_rel_err = (dense_mean - exact_dense).abs() / exact_dense;
        assert!(
            dense_rel_err < 0.02,
            "dense tile RIS (17..64 lights) biased: mean={dense_mean:.4}, exact={exact_dense:.4}, rel_err={dense_rel_err:.4}"
        );

        // Rare overflow (>64 lights overlapping one tile): fallback clamps W <= 24.0.
        let mut overflow_p_hats = vec![0.0f32; 1024];
        let tile_overflow: Vec<usize> = (0..80).collect();
        for &idx in &tile_overflow {
            overflow_p_hats[idx] = 1.0;
        }
        for _ in 0..2_000 {
            let r = cpu_tile_culled_ris_sample(&overflow_p_hats, &tile_overflow, &mut rng_tile);
            assert!(
                r.w <= OVERFLOW_W_CLAMP + 1e-6,
                "overflow fallback must clamp W <= {OVERFLOW_W_CLAMP}, got {}",
                r.w
            );
        }
    }

    #[test]
    fn restir_di_feature_flag_is_off_by_default_and_folded_in_props() {
        let opts = crate::look::LookOptions::default();
        assert!(!opts.restir_di, "LookOptions::restir_di must default to false");
        assert!(!crate::look::ShaderFeatures::NONE.restir_di);
        assert!(!crate::look::ShaderFeatures::ALL.restir_di);
        assert!(crate::look::ShaderFeatures::NONE.wgsl().contains("const SF_RESTIR_DI: bool = false;"));
        let on = crate::look::ShaderFeatures {
            restir_di: true,
            ..crate::look::ShaderFeatures::NONE
        };
        assert!(on.wgsl().contains("const SF_RESTIR_DI: bool = true;"));
        crate::look::with_shader_features(on, || {
            let props = crate::look::props_city_source(crate::look::city_shader_source_variant_probes(
                crate::ambient::ShaderLevels::Plane,
                crate::look::ShadowLevels::Near,
                false,
            ));
            assert!(
                props.contains("const SF_RESTIR_DI: bool = false;"),
                "props_city_source must fold SF_RESTIR_DI to false for Metal prop-cutout headroom"
            );
        });
    }
}
