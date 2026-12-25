/*!
# Metal API internals.

## Pipeline Layout

In Metal, immediates, vertex buffers, and resources in the bind groups
are all placed together in the native resource bindings, which work similarly to D3D11:
there are tables of textures, buffers, and samplers.

We put immediates first (if any) in the table, followed by bind group 0
resources, followed by other bind groups. The vertex buffers are bound at the very
end of the VS buffer table.

!*/

#[allow(
    deprecated,
    reason = "MTLFeatureSet` is superseded by `MTLGpuFamily`.
        However, `MTLGpuFamily` is only supported starting MacOS 10.15, whereas our minimum target is MacOS 10.13,
        See https://github.com/gpuweb/gpuweb/issues/1069 for minimum spec.
        TODO: Eventually all deprecated features should be abstracted and use new api when available."
)]
mod adapter;
mod command;
mod conv;
mod device;
mod library_from_metallib;
// Earth Online change: optional profiling of the render thread's submissions.
#[cfg(target_os = "macos")]
pub mod frame_timing;
// Earth Online change: see `frame_order.rs`.
pub mod frame_order;
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): early fragment tests for marked modules.
mod early_tests;
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): the layer a triangle is drawn into.
mod layer_output;
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): what every pass reads and writes.
mod hazard_log;
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md).
mod indirect_commands;
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): the residency sets kept between submits.
mod residency_kept;
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): timestamp resolves after their samples.
mod sample_gate;
mod sample_ranges;
pub use sample_ranges::{add as add_sample, Outstanding, Sampled};
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): encodings in one command buffer.
mod merge;
pub use merge::{may_join, Before, Place, Refusal, Work};

/// Earth Online change: where one recording's encodings stand (`merge.rs`).
#[derive(Default)]
struct Chain {
    /// The last buffer made that is committed in the order encoded.
    tail: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    discarded: bool,
    /// Of the encoding in progress.
    level: u8,
    place: merge::Place,
    joined: bool,
    had_pass: bool,
    transition_pending: bool,
}

static MERGE_COMMAND_BUFFERS: atomic::AtomicU8 = atomic::AtomicU8::new(0);
static JOINED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static REFUSED: [atomic::AtomicU64; 4] = [const { atomic::AtomicU64::new(0) }; 4];
/// An instance drops the labels, or has wgpu-core check indirect arguments.
static LABELS_DROPPED: atomic::AtomicBool = atomic::AtomicBool::new(false);
static INDIRECT_CHECKED: atomic::AtomicBool = atomic::AtomicBool::new(false);
/// Encode into as few command buffers as possible (`may_join`'s level; 0: off). It also
/// makes each buffer at its first command. Read at `begin_encoding`.
pub fn set_merge_command_buffers(level: u8) {
    MERGE_COMMAND_BUFFERS.store(level, atomic::Ordering::Relaxed);
}
fn merge_command_buffers() -> u8 {
    MERGE_COMMAND_BUFFERS.load(atomic::Ordering::Relaxed)
}
/// Since the start: the encodings that went into the buffer before them, and those the level
/// asked for that did not, by `Refusal`.
pub fn command_buffer_joins() -> (u64, [u64; 4]) {
    (
        JOINED.load(atomic::Ordering::Relaxed),
        core::array::from_fn(|i| REFUSED[i].load(atomic::Ordering::Relaxed)),
    )
}
pub use residency_kept::{
    KeptSets, Parts, Steady, KEEP as KEPT_SET_LOOKUPS, SETTLE as STEADY_LOOKUPS,
    WORTH as STEADY_WORTH,
};
pub use indirect_commands::{
    indirect_command_draws, set_indirect_command_draws, set_indirect_command_draws_active,
    set_indirect_command_ray_draws, set_indirect_command_colour_draws,
    set_indirect_command_draws_level, probe_indirect_command_draws, indirect_command_pipelines,
};
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): pipelines built on worker threads.
mod pipeline_dump;
mod pipeline_reuse;
mod own_archive;
pub use own_archive::{own_archives, set_own_archives, set_refused_texts, OwnArchives};
mod pipeline_threads;
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): settled uniform values built into pipelines.
mod settled;
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): the arguments of indirect draws checked on request.
mod indirect_check;
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): a library that watches Metal, on request.
mod observer;
// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): bodies' ray structures built side by side.
mod parallel_builds;
mod structure_order;
mod stuck;
mod surface;
mod time;

use alloc::{
    string::{String, ToString as _},
    sync::Arc,
    vec::Vec,
};
use core::{fmt, iter, ops, ptr::NonNull, sync::atomic};
use std::sync::OnceLock;

use bitflags::bitflags;
use hashbrown::HashMap;
use naga::FastHashMap;
use objc2::{
    available,
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::ns_string;
use objc2_metal::{
    MTLAccelerationStructure, MTLAccelerationStructureCommandEncoder, MTLArgumentBuffersTier,
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCounterSampleBuffer, MTLCullMode,
    MTLDepthClipMode, MTLDepthStencilState, MTLDevice, MTLDrawable, MTLIndexType,
    MTLLanguageVersion, MTLLibrary, MTLPrimitiveType, MTLReadWriteTextureTier,
    MTLRenderCommandEncoder, MTLRenderPipelineState, MTLRenderStages, MTLResource,
    MTLResourceUsage, MTLSamplerState, MTLSharedEvent, MTLSize, MTLTexture, MTLTextureType,
    MTLTriangleFillMode, MTLWinding,
};
use objc2_quartz_core::CAMetalLayer;
use parking_lot::{Condvar, Mutex, RwLock};

#[derive(Clone, Debug)]
pub struct Api;

type ResourceIndex = u32;

impl crate::Api for Api {
    const VARIANT: wgt::Backend = wgt::Backend::Metal;

    type Instance = Instance;
    type Surface = Surface;
    type Adapter = Adapter;
    type Device = Device;

    type Queue = Queue;
    type CommandEncoder = CommandEncoder;
    type CommandBuffer = CommandBuffer;

    type Buffer = Buffer;
    type Texture = Texture;
    type SurfaceTexture = SurfaceTexture;
    type TextureView = TextureView;
    type Sampler = Sampler;
    type QuerySet = QuerySet;
    type Fence = Fence;

    type BindGroupLayout = BindGroupLayout;
    type BindGroup = BindGroup;
    type PipelineLayout = PipelineLayout;
    type ShaderModule = ShaderModule;
    type RenderPipeline = RenderPipeline;
    type RayTracingPipeline = RayTracingPipeline;
    type ComputePipeline = ComputePipeline;
    type PipelineCache = PipelineCache;

    type AccelerationStructure = AccelerationStructure;
}

crate::impl_dyn_resource!(
    Adapter,
    AccelerationStructure,
    BindGroup,
    BindGroupLayout,
    Buffer,
    CommandBuffer,
    CommandEncoder,
    ComputePipeline,
    Device,
    Fence,
    Instance,
    PipelineCache,
    PipelineLayout,
    QuerySet,
    Queue,
    RenderPipeline,
    RayTracingPipeline,
    Sampler,
    ShaderModule,
    Surface,
    SurfaceTexture,
    Texture,
    TextureView
);

/// Provides availability information about Mac APIs.
///
/// This may include Metal features that depend only on software support.
/// Features with varying hardware support are in [`CapabilitiesQuery`]
///
/// When feature detection is only needed once, it may also be done inline.
struct OsFeatures;

impl OsFeatures {
    fn display_sync() -> bool {
        // https://developer.apple.com/documentation/quartzcore/cametallayer/displaysyncenabled
        available!(macos = 10.13) || cfg!(target_abi = "macabi")
    }
}

#[derive(Debug)]
pub struct Instance {
    flags: wgt::InstanceFlags,
}

impl Instance {
    pub fn create_surface_from_layer(&self, layer: &CAMetalLayer) -> Surface {
        Surface::from_layer(layer)
    }
}

impl crate::Instance for Instance {
    type A = Api;

    unsafe fn init(desc: &crate::InstanceDescriptor<'_>) -> Result<Self, crate::InstanceError> {
        profiling::scope!("Init Metal Backend");
        // We do not enable metal validation based on the validation flags as it affects the entire
        // process. Instead, we enable the validation inside the test harness itself in tests/src/native.rs.
        // Earth Online change (`merge.rs`).
        if desc.flags.contains(wgt::InstanceFlags::DISCARD_HAL_LABELS) {
            LABELS_DROPPED.store(true, atomic::Ordering::Relaxed);
        }
        if desc.flags.contains(wgt::InstanceFlags::VALIDATION_INDIRECT_CALL) {
            INDIRECT_CHECKED.store(true, atomic::Ordering::Relaxed);
        }
        observer::load(); // Earth Online change
        Ok(Instance { flags: desc.flags })
    }

    unsafe fn create_surface(
        &self,
        display_handle: raw_window_handle::RawDisplayHandle,
        window_handle: raw_window_handle::RawWindowHandle,
    ) -> Result<Surface, crate::InstanceError> {
        let layer = match (display_handle, window_handle) {
            (
                raw_window_handle::RawDisplayHandle::AppKit(_),
                raw_window_handle::RawWindowHandle::AppKit(handle),
            ) => unsafe { raw_window_metal::Layer::from_ns_view(handle.ns_view) },
            (
                raw_window_handle::RawDisplayHandle::UiKit(_),
                raw_window_handle::RawWindowHandle::UiKit(handle),
            ) => unsafe { raw_window_metal::Layer::from_ui_view(handle.ui_view) },
            _ => {
                return Err(crate::InstanceError::new(format!(
                    "window handle {window_handle:?} is not a Metal-compatible handle"
                )))
            }
        };

        // SAFETY: The layer is an initialized instance of `CAMetalLayer`, and
        // we transfer the retain count to `Retained` using `into_raw`.
        let layer = unsafe {
            Retained::from_raw(layer.into_raw().cast::<CAMetalLayer>().as_ptr()).unwrap()
        };

        Ok(Surface::new(layer))
    }

    unsafe fn enumerate_adapters(
        &self,
        _surface_hint: Option<&Surface>,
    ) -> Vec<crate::ExposedAdapter<Api>> {
        let devices = objc2_metal::MTLCopyAllDevices();
        let instance_flags = self.flags;
        let mut adapters: Vec<crate::ExposedAdapter<Api>> = devices
            .into_iter()
            .map(|d| AdapterShared::expose(d, instance_flags))
            .collect();
        adapters.sort_by_key(|ad| {
            (
                ad.adapter.shared.private_caps.low_power,
                ad.adapter.shared.private_caps.headless,
            )
        });
        adapters
    }
}

bitflags!(
    /// Similar to `MTLCounterSamplingPoint`, but a bit higher abstracted for our purposes.
    #[derive(Debug, Copy, Clone)]
    pub struct TimestampQuerySupport: u32 {
        /// On creating Metal encoders.
        const STAGE_BOUNDARIES = 1 << 1;
        /// Within existing draw encoders.
        const ON_RENDER_ENCODER = Self::STAGE_BOUNDARIES.bits() | (1 << 2);
        /// Within existing dispatch encoders.
        const ON_COMPUTE_ENCODER = Self::STAGE_BOUNDARIES.bits() | (1 << 3);
        /// Within existing blit encoders.
        const ON_BLIT_ENCODER = Self::STAGE_BOUNDARIES.bits() | (1 << 4);

        /// Within any wgpu render/compute pass.
        const INSIDE_WGPU_PASSES = Self::ON_RENDER_ENCODER.bits() | Self::ON_COMPUTE_ENCODER.bits();
    }
);

#[allow(dead_code)]
struct CapabilitiesQuery {
    msl_version: MTLLanguageVersion,
    fragment_rw_storage: bool,
    read_write_texture_tier: MTLReadWriteTextureTier,
    msaa_desktop: bool,
    msaa_apple3: bool,
    msaa_apple7: bool,
    resource_heaps: bool,
    argument_buffers: Option<MTLArgumentBuffersTier>,
    mutable_comparison_samplers: bool,
    sampler_clamp_to_border: bool,
    indirect_draw_dispatch: bool,
    base_vertex_first_instance_drawing: bool,
    dual_source_blending: bool,
    low_power: bool,
    headless: bool,
    layered_rendering: bool,
    function_specialization: bool,
    depth_clip_mode: bool,
    texture_cube_array: bool,
    supports_float_filtering: bool,
    format_depth24_stencil8: bool,
    format_depth32_stencil8_filter: bool,
    format_depth32_stencil8_none: bool,
    format_min_srgb_channels: u8,
    format_b5: bool,
    format_bc: bool,
    format_eac_etc: bool,
    format_astc: bool,
    format_astc_hdr: bool,
    format_astc_3d: bool,
    format_any8_unorm_srgb_all: bool,
    format_any8_unorm_srgb_no_write: bool,
    format_any8_snorm_all: bool,
    format_r16_norm_all: bool,
    format_r32_all: bool,
    format_r32_no_write: bool,
    format_r32float_no_write_no_filter: bool,
    format_r32float_no_filter: bool,
    format_r32float_all: bool,
    format_rgba8_srgb_all: bool,
    format_rgba8_srgb_no_write: bool,
    format_rgb10a2_unorm_all: bool,
    format_rgb10a2_unorm_no_write: bool,
    format_rgb10a2_uint_write: bool,
    format_rg11b10_all: bool,
    format_rg11b10_no_write: bool,
    format_rgb9e5_all: bool,
    format_rgb9e5_no_write: bool,
    format_rgb9e5_filter_only: bool,
    format_rg32_color: bool,
    format_rg32_color_write: bool,
    format_rg32float_all: bool,
    format_rg32float_color_blend: bool,
    format_rg32float_no_filter: bool,
    format_rgba32int_color: bool,
    format_rgba32int_color_write: bool,
    format_rgba32float_color: bool,
    format_rgba32float_color_write: bool,
    format_rgba32float_all: bool,
    format_depth16unorm: bool,
    format_depth16unorm_filter: bool,
    format_depth32float_filter: bool,
    format_depth32float_none: bool,
    format_bgr10a2_all: bool,
    format_bgr10a2_no_write: bool,
    max_textures_per_stage: (ResourceIndex, ResourceIndex),
    max_binding_array_elements: ResourceIndex,
    max_sampler_binding_array_elements: ResourceIndex,
    buffer_alignment: u64,
    constant_buffer_offset_alignment: u32,
    max_buffer_size: u64,
    max_texture_size: u64,
    max_texture_3d_size: u64,
    max_texture_layers: u64,
    max_fragment_input_components: u64,
    max_color_render_targets: u8,
    max_color_attachment_bytes_per_sample: u8,
    max_inter_stage_shader_variables: u32,
    max_threads_per_group: u32,
    max_total_threadgroup_memory: u32,
    sample_count_mask: crate::TextureFormatCapabilities,
    supports_debug_markers: bool,
    supports_binary_archives: bool,
    supports_arrays_of_textures: bool,
    supports_arrays_of_textures_write: bool,
    supports_depth_clip_control: bool,
    supports_shader_primitive_index: bool,
    has_unified_memory: Option<bool>,
    timestamp_query_support: TimestampQuerySupport,
    supports_simd_scoped_operations: bool,
    supports_cooperative_matrix: bool,
    int64: bool,
    int64_atomics_min_max: bool,
    int64_atomics: bool,
    float_atomics: bool,
    mesh_shaders: bool,
    max_task_workgroup_count: u32,
    max_mesh_workgroup_count: u32,
    max_task_payload_size: u32,
    supported_vertex_amplification_factor: u32,
    shader_barycentrics: bool,
    supports_memoryless_storage: bool,
    supports_raytracing: bool,
    shader_per_vertex: bool,
    supports_multisample_array: bool,
}

#[derive(Debug)]
struct PrivateCapabilities {
    msl_version: MTLLanguageVersion,
    low_power: bool,
    headless: bool,
    has_unified_memory: Option<bool>,
    timestamp_query_support: TimestampQuerySupport,
    supports_memoryless_storage: bool,
    mesh_shaders: bool,
}

#[derive(Debug)]
struct PrivateTextureFormatCapabilities {
    read_write_texture_tier: MTLReadWriteTextureTier,
    sample_count_mask: crate::TextureFormatCapabilities,
    int64_atomics: bool,
    msaa_desktop: bool,
    msaa_apple3: bool,
    msaa_apple7: bool,
    format_r32float_all: bool,
    format_rgba8_srgb_all: bool,
    format_rgb10a2_uint_write: bool,
    format_rgb10a2_unorm_all: bool,
    format_rg11b10_all: bool,
    format_rg32float_all: bool,
    format_rgba32float_all: bool,
    format_depth16unorm: bool,
    format_depth16unorm_filter: bool,
    format_depth32float_filter: bool,
    format_depth24_stencil8: bool,
    format_bc: bool,
    format_eac_etc: bool,
    format_astc: bool,
    format_astc_hdr: bool,
}

#[derive(Clone, Debug)]
struct PrivateDisabilities {
    /// Near depth is not respected properly on some Intel GPUs.
    broken_viewport_near_depth: bool,
    /// Multi-target clears don't appear to work properly on Intel GPUs.
    #[allow(dead_code)]
    broken_layered_clear_image: bool,
}

#[derive(Debug)]
struct Settings {
    retain_command_buffer_references: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            retain_command_buffer_references: true,
        }
    }
}

#[derive(Debug)]
struct AdapterShared {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    disabilities: PrivateDisabilities,
    private_caps: PrivateCapabilities,
    private_texture_format_caps: PrivateTextureFormatCapabilities,
    settings: Settings,
    presentation_timer: time::PresentationTimer,
    /// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): the Metal
    /// libraries and pipeline states kept for reuse (`set_pipeline_reuse`).
    kept: pipeline_reuse::Kept,
    /// Earth Online change: see `structure_order.rs`.
    structure_order: structure_order::Order,
    /// Earth Online change: see `parallel_builds.rs`.
    scratch_ring: parallel_builds::Ring,
    /// Earth Online change: `indirect_commands`' kernels and command buffers.
    indirect: Arc<indirect_commands::Shared>,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(AdapterShared: Send, Sync);

impl AdapterShared {
    fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        capabilities_query: &CapabilitiesQuery,
    ) -> Self {
        let private_caps = capabilities_query.private_capabilities();
        let private_texture_format_caps = capabilities_query.private_texture_format_capabilities();
        log::debug!("{private_caps:#?}");
        log::debug!("{private_texture_format_caps:#?}");

        Self {
            disabilities: PrivateDisabilities::new(&device),
            private_caps,
            private_texture_format_caps,
            device,
            settings: Settings::default(),
            presentation_timer: time::PresentationTimer::new(),
            kept: Default::default(),
            structure_order: Default::default(),
            scratch_ring: Default::default(),
            indirect: Default::default(),
        }
    }

    fn expose(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        instance_flags: wgt::InstanceFlags,
    ) -> crate::ExposedAdapter<Api> {
        autoreleasepool(|_| {
            let name = device.name().to_string();
            let capabilities_query = CapabilitiesQuery::new(&device);
            let shared = AdapterShared::new(device, &capabilities_query);
            let features = capabilities_query.features();
            let capabilities = capabilities_query.capabilities(instance_flags);
            crate::ExposedAdapter {
                info: wgt::AdapterInfo {
                    name,
                    // These are hardcoded based on typical values for Metal devices
                    //
                    // See <https://github.com/gpuweb/gpuweb/blob/main/proposals/subgroups.md#adapter-info>
                    // for more information.
                    subgroup_min_size: 4,
                    subgroup_max_size: 64,
                    transient_saves_memory: Some(shared.private_caps.supports_memoryless_storage),
                    ..wgt::AdapterInfo::new(shared.private_caps.device_type(), wgt::Backend::Metal)
                },
                features,
                capabilities,
                adapter: Adapter::new(Arc::new(shared)),
            }
        })
    }
}

#[derive(Debug)]
pub struct Adapter {
    shared: Arc<AdapterShared>,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(Adapter: Send, Sync);

#[derive(Debug)]
pub struct Queue {
    shared: Arc<QueueShared>,
    timestamp_period: f32,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(Queue: Send, Sync);

impl Queue {
    pub unsafe fn queue_from_raw(
        raw: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        timestamp_period: f32,
    ) -> Self {
        Self {
            shared: Arc::new(QueueShared {
                raw,
                command_buffer_created_not_submitted: atomic::AtomicUsize::new(0),
                pending_waits: Mutex::new(Vec::new()),
                pending_signals: Mutex::new(Vec::new()),
                relay: OnceLock::new(),
                residency: Default::default(),
                samples: Default::default(),
            }),
            timestamp_period,
        }
    }

    pub fn as_raw(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.shared.raw
    }

    /// Enable strict GPU-side ordering for [`Self::add_wait_event`].
    ///
    /// By default, `add_wait_event` encodes the wait on a separate
    /// internal command buffer. Metal allows independent command
    /// buffers in a queue to overlap on the GPU, so a wait CB does
    /// not strictly gate subsequent user command buffers when those
    /// CBs share no Metal-tracked resources with it. Single-stream
    /// pipelines often serialize anyway because the GPU has no other
    /// concurrent work to fill the slot, but mixed workloads (decode
    /// + compute + render) can race.
    ///
    /// When enabled, every [`crate::CommandEncoder::begin_encoding`]
    /// pre-encodes a wait on an internal `MTLSharedEvent` at the start
    /// of the new command buffer; every [`crate::Queue::submit`] then
    /// signals that event after draining the staged external waits.
    /// All command buffers since the previous submit are released in
    /// lockstep once the foreign signals arrive, regardless of GPU
    /// concurrency.
    ///
    /// Costs one extra `encodeWaitForEvent` per command buffer plus
    /// one extra internal command buffer per submit on this queue.
    /// Other queues are unaffected.
    ///
    /// Idempotent. Cannot be disabled - once enabled, the queue stays
    /// in strict mode for its lifetime, since command buffers already
    /// encoded would be stranded if the relay stopped firing.
    pub fn enable_strict_event_sync(&self) -> Result<(), crate::DeviceError> {
        if self.shared.relay.get().is_some() {
            return Ok(());
        }
        let event = self
            .shared
            .raw
            .device()
            .newSharedEvent()
            .ok_or(crate::DeviceError::OutOfMemory)?;
        let _ = self.shared.relay.set(Relay {
            event,
            next_release_value: atomic::AtomicU64::new(1),
            commit_lock: Mutex::new(()),
        });
        Ok(())
    }

    /// Stage an `MTLCommandBuffer::encodeWaitForEvent(event, value)` for
    /// the next [`crate::Queue::submit`]. Lets external producers be waited
    /// on without a CPU block.
    ///
    /// By default the wait is encoded onto a dedicated internal command
    /// buffer committed before the submit's user CBs - best-effort under
    /// cross-CB GPU concurrency, see [`Self::enable_strict_event_sync`]
    /// for strict gating. With strict mode enabled, the wait is chained
    /// through an internal relay event that gates every user command
    /// buffer encoded since the previous submit.
    ///
    /// Staging is queue-wide, not per-thread or per-submit: any
    /// `add_wait_event` call is consumed by whichever
    /// [`crate::Queue::submit`] runs next on this queue. If you stage
    /// events from multiple threads, coordinate the staging and the
    /// submit yourself, or another thread's submit may drain your
    /// pending waits.
    pub fn add_wait_event(&self, event: Retained<ProtocolObject<dyn MTLSharedEvent>>, value: u64) {
        self.shared.pending_waits.lock().push((event, value));
    }

    /// Remove `event` from the pending wait list if it is still present.
    /// Returns `true` if it was found and removed.
    pub fn remove_wait_event(&self, event: &ProtocolObject<dyn MTLSharedEvent>) -> bool {
        let target: *const ProtocolObject<dyn MTLSharedEvent> = event;
        let mut waits = self.shared.pending_waits.lock();
        let before = waits.len();
        waits.retain(|(e, _)| Retained::as_ptr(e) != target);
        waits.len() != before
    }

    /// Stage an `MTLCommandBuffer::encodeSignalEvent(event, value)` for
    /// the next [`crate::Queue::submit`]. The signal is encoded after
    /// the submit's own completion signal, so a foreign API waiting on
    /// `(event, value)` observes the wgpu work as done.
    ///
    /// Staging is queue-wide, not per-thread or per-submit: see
    /// [`Self::add_wait_event`] for the threading caveat.
    pub fn add_signal_event(
        &self,
        event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
        value: u64,
    ) {
        self.shared.pending_signals.lock().push((event, value));
    }

    /// Remove `event` from the pending signal list if it is still present.
    /// Returns `true` if it was found and removed.
    pub fn remove_signal_event(&self, event: &ProtocolObject<dyn MTLSharedEvent>) -> bool {
        let target: *const ProtocolObject<dyn MTLSharedEvent> = event;
        let mut signals = self.shared.pending_signals.lock();
        let before = signals.len();
        signals.retain(|(e, _)| Retained::as_ptr(e) != target);
        signals.len() != before
    }
}

type PendingEvents = Mutex<Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>>;

/// Internal relay used by [`Queue::enable_strict_event_sync`] to chain
/// staged waits across all CBs in a submit.
///
/// `begin_encoding` reads `next_release_value` and pre-encodes
/// `encodeWaitForEvent(event, expected)` at the start of each CB.
/// `submit` claims the value via `fetch_add`, encodes the foreign
/// waits + `encodeSignalEvent(event, claimed)` on a wait CB, and
/// commits it. `commit_lock` serializes the claim+commit pair so
/// concurrent submits land their signals in monotonic *commit* order
/// on the CPU. GPU-side execution of the resulting wait CBs may still
/// reorder under concurrency; see the comment in `submit` for why
/// that's harmless.
#[derive(Debug)]
struct Relay {
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    next_release_value: atomic::AtomicU64,
    commit_lock: Mutex<()>,
}

#[derive(Debug)]
pub struct QueueShared {
    raw: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    // Tracks command buffers created via `CommandEncoder::begin_encoding` that
    // have not yet been submitted or discarded. Used to proactively fail
    // before hitting Metal's `maxCommandBufferCount`.
    //
    // (In a few places we call `.commandBuffer{,WithUnretainedReferences}` directly
    // to create command buffers for internal purposes. In those cases we always
    // commit the buffer immediately, so we don't adjust the counter for them.)
    command_buffer_created_not_submitted: atomic::AtomicUsize,
    pending_waits: PendingEvents,
    pending_signals: PendingEvents,
    relay: OnceLock<Relay>,
    /// Earth Online change: see `set_keep_residency_set`.
    residency: Mutex<Residency>,
    /// Earth Online change: see `sample_gate.rs`.
    samples: sample_gate::Samples,
}

/// Earth Online change: the kept sets of one queue: the steady one and those of the rest.
#[derive(Debug, Default)]
pub(super) struct Residency {
    steady: residency_kept::Steady,
    base: Option<Arc<KeptSet>>,
    rest: residency_kept::KeptSets<KeptSet>,
}

/// Earth Online change: a committed residency set and what is in it.
pub(super) struct KeptSet {
    set: Retained<ProtocolObject<dyn objc2_metal::MTLResidencySet>>,
    /// Held so that the set's members live as long as it does.
    _structures: Vec<Retained<ProtocolObject<dyn MTLAccelerationStructure>>>,
}

// SAFETY: a committed Metal residency set is only used, never changed, and Metal's objects may
// be retained and released from any thread.
unsafe impl Send for KeptSet {}
unsafe impl Sync for KeptSet {}

impl fmt::Debug for KeptSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("KeptSet")
    }
}

#[derive(Debug)]
pub struct Device {
    shared: Arc<AdapterShared>,
    features: wgt::Features,
    counters: Arc<wgt::HalCounters>,
    limits: wgt::Limits,
}

#[derive(Debug)]
pub struct Surface {
    render_layer: Mutex<Retained<CAMetalLayer>>,
    swapchain_format: RwLock<Option<wgt::TextureFormat>>,
    extent: RwLock<wgt::Extent3d>,
}

unsafe impl Send for Surface {}
unsafe impl Sync for Surface {}

#[derive(Debug)]
pub struct SurfaceTexture {
    texture: Texture,
    // Useful for UI-intensive applications that are sensitive to
    // window resizing.
    drawable: Retained<ProtocolObject<dyn MTLDrawable>>,
    present_with_transaction: bool,
}

impl crate::DynSurfaceTexture for SurfaceTexture {}

impl core::borrow::Borrow<Texture> for SurfaceTexture {
    fn borrow(&self) -> &Texture {
        &self.texture
    }
}

impl core::borrow::Borrow<dyn crate::DynTexture> for SurfaceTexture {
    fn borrow(&self) -> &dyn crate::DynTexture {
        &self.texture
    }
}

unsafe impl Send for SurfaceTexture {}
unsafe impl Sync for SurfaceTexture {}

impl crate::Queue for Queue {
    type A = Api;

    unsafe fn submit(
        &self,
        command_buffers: &[&CommandBuffer],
        _surface_textures: &[&SurfaceTexture],
        (signal_fence, signal_value): (&Fence, crate::FenceValue),
    ) -> Result<(), crate::DeviceError> {
        autoreleasepool(|_| {
            // Drain caller-staged waits onto a dedicated command buffer
            // committed before the user CBs.
            //
            // When strict event sync is enabled, this CB also signals
            // the relay event to release every user CB encoded since
            // the previous submit (see `Queue::enable_strict_event_sync`).
            // The `commit_lock` is held across `fetch_add` + `commit` so
            // concurrent submits land their relay signals in monotonic
            // *commit* order on the CPU side; otherwise a later-claimed
            // signal could commit first and the subsequent backward
            // signal would temporarily regress the relay's signaledValue.
            //
            // GPU-side ordering across independent wait CBs remains
            // best-effort: Metal may run them in parallel, so a wait CB
            // with foreign waits can fire its signal after a later
            // submit's wait-free signal. CBs already released stay
            // released (`MTLSharedEvent` waits are `>=`), and future
            // submits' signals catch the value back up, so the regression
            // is harmless - but users wanting strict GPU-side ordering
            // across concurrent submits must serialize submits themselves.
            //
            // Without strict mode, we only emit a wait CB when there are
            // pending waits - keeps the common-case submit overhead-free.
            {
                let relay = self.shared.relay.get();
                let mut waits = self.shared.pending_waits.lock();
                if relay.is_some() || !waits.is_empty() {
                    let _commit_guard = relay.map(|r| r.commit_lock.lock());
                    // We do not bother adjusting `command_buffer_created_not_submitted`
                    // because we immediately commit this buffer.
                    let wait_cb = self
                        .shared
                        .raw
                        .commandBufferWithUnretainedReferences()
                        .ok_or(crate::DeviceError::Lost)?;
                    wait_cb.setLabel(Some(ns_string!("(wgpu internal) Wait")));
                    for (event, value) in waits.drain(..) {
                        wait_cb.encodeWaitForEvent_value(event.as_ref(), value);
                    }
                    if let Some(relay) = relay {
                        let release = relay
                            .next_release_value
                            .fetch_add(1, atomic::Ordering::AcqRel);
                        wait_cb.encodeSignalEvent_value(relay.event.as_ref(), release);
                    }
                    #[cfg(target_os = "macos")]
                    frame_timing::observe(&wait_cb, false);
                    wait_cb.commit();
                }
            }

            // Earth Online change (`frame_order.rs`). Buffers that were never made, or that
            // joined the one before (`merge.rs`), are not moved about.
            let moved: Vec<&CommandBuffer>;
            let movable = command_buffers.iter().all(|b| b.raw.is_some());
            if frame_order::on() && !movable {
                frame_order::kept_unmade();
            }
            let command_buffers = if frame_order::on() && movable {
                let held: Vec<frame_order::Held> =
                    command_buffers.iter().map(|b| b.held.clone()).collect();
                moved = frame_order::submission(&held)
                    .into_iter()
                    .map(|i| command_buffers[i])
                    .collect();
                &moved[..]
            } else {
                command_buffers
            };

            let extra_command_buffer = {
                let fence_sync = Arc::clone(&signal_fence.sync);
                let block = block2::RcBlock::new(move |_cmd_buf| {
                    *fence_sync.0.lock() = signal_value;
                    fence_sync.1.notify_all();
                });

                // Earth Online change: the last buffer that exists carries the fence.
                let last = command_buffers.iter().rev().find_map(|b| b.raw.as_ref());
                let raw = match last {
                    Some(raw) => raw.clone(),
                    None => {
                        // We do not bother adjusting `command_buffer_created_not_submitted`
                        // because we immediately commit this buffer.
                        self.shared
                            .raw
                            .commandBufferWithUnretainedReferences()
                            .ok_or(crate::DeviceError::Lost)?
                    }
                };
                // Earth Online change: when the submit's last buffer was left unmade the
                // signal goes on an earlier one, which keeps its pass's label (stuck.rs).
                if command_buffers.last().is_none_or(|b| b.raw.is_some()) || raw.label().is_none() {
                    raw.setLabel(Some(ns_string!("(wgpu internal) Signal")));
                }
                unsafe { raw.addCompletedHandler(block2::RcBlock::as_ptr(&block)) };

                signal_fence.maintain();
                signal_fence
                    .pending_command_buffers
                    .write()
                    .push((signal_value, raw.clone()));

                if let Some(shared_event) = &signal_fence.shared_event {
                    raw.encodeSignalEvent_value(shared_event.as_ref(), signal_value);
                }

                // Drain caller-staged signals after our own signal so each
                // additional event value publishes once the submit completes.
                {
                    let mut signals = self.shared.pending_signals.lock();
                    for (event, value) in signals.drain(..) {
                        raw.encodeSignalEvent_value(event.as_ref(), value);
                    }
                }

                // only return an extra one if it's extra
                match last {
                    Some(_) => None,
                    None => Some(raw),
                }
            };

            // Earth Online change: observe the buffers before commit.
            hazard_log::submitted(command_buffers.iter().map(|b| &b.hazards));
            // Earth Online change: one left unmade, or joined to the one before (`merge.rs`),
            // was counted out in `end_encoding`. What it sampled belongs to the buffer that
            // holds its commands, so each is committed when the next one's turn comes.
            let commit = |cmd_buffer: &CommandBuffer,
                          gates: Vec<&sample_gate::Gate>,
                          sampled: Vec<sample_ranges::Sampled>| {
                let Some(raw) = cmd_buffer.raw.as_ref() else {
                    return;
                };
                // Earth Online change: the pass's indirect commands are encoded first.
                if let Some(prelude) = &cmd_buffer.prelude {
                    #[cfg(target_os = "macos")]
                    frame_timing::observe(prelude, true);
                    stuck::watch(prelude);
                    prelude.commit();
                    self.shared
                        .command_buffer_created_not_submitted
                        .fetch_sub(1, atomic::Ordering::AcqRel);
                }
                #[cfg(target_os = "macos")]
                frame_timing::observe(raw, true);
                stuck::watch(raw);
                // Earth Online change (`sample_gate.rs`).
                self.shared.samples.submit(raw, &gates, sampled);
                raw.commit();
                // One command buffer per Metal buffer made moves from the
                // "created but not yet submitted" bucket into the submitted
                // set, so update the counter.
                let previous = self
                    .shared
                    .command_buffer_created_not_submitted
                    .fetch_sub(1, atomic::Ordering::AcqRel);
                debug_assert!(previous > 0);
            };
            let mut held: Option<(&CommandBuffer, Vec<_>, Vec<_>)> = None;
            for &cmd_buffer in command_buffers {
                settled::submitted(&cmd_buffer.settled);
                if cmd_buffer.raw.is_some() {
                    let next = (
                        cmd_buffer,
                        cmd_buffer.gates.iter().collect(),
                        cmd_buffer.sampled.clone(),
                    );
                    if let Some((owner, gates, sampled)) = held.replace(next) {
                        commit(owner, gates, sampled);
                    }
                } else if let Some((_, gates, sampled)) = &mut held {
                    gates.extend(cmd_buffer.gates.iter());
                    for range in &cmd_buffer.sampled {
                        sample_ranges::add(sampled, range.set, range.first);
                        sample_ranges::add(sampled, range.set, range.last);
                    }
                }
            }
            if let Some((owner, gates, sampled)) = held {
                commit(owner, gates, sampled);
            }

            if let Some(raw) = extra_command_buffer {
                #[cfg(target_os = "macos")]
                // With every buffer of the submit left unmade, this one stands for the
                // caller's work.
                frame_timing::observe(&raw, !command_buffers.is_empty());
                raw.commit();
            }
            Ok(())
        })
    }
    unsafe fn present(
        &self,
        _surface: &Surface,
        texture: SurfaceTexture,
    ) -> Result<(), crate::SurfaceError> {
        autoreleasepool(|_| {
            // We do not bother adjusting `command_buffer_created_not_submitted`
            // because we immediately commit this buffer.
            let command_buffer = self.shared.raw.commandBuffer().unwrap();
            command_buffer.setLabel(Some(ns_string!("(wgpu internal) Present")));

            // https://developer.apple.com/documentation/quartzcore/cametallayer/1478157-presentswithtransaction?language=objc
            if !texture.present_with_transaction {
                command_buffer.presentDrawable(&texture.drawable);
            }

            // Earth Online change: presentation is timed separately.
            #[cfg(target_os = "macos")]
            frame_timing::observe_present(&command_buffer);
            command_buffer.commit();

            if texture.present_with_transaction {
                command_buffer.waitUntilScheduled();
                texture.drawable.present();
            }
        });
        Ok(())
    }

    unsafe fn get_timestamp_period(&self) -> f32 {
        self.timestamp_period
    }

    unsafe fn wait_for_idle(&self) -> Result<(), crate::DeviceError> {
        autoreleasepool(|_| {
            let command_buffer = self.shared.raw.commandBuffer().unwrap();
            command_buffer.setLabel(Some(ns_string!("(wgpu internal) wait_for_idle")));
            command_buffer.commit();
            command_buffer.waitUntilCompleted();
        });
        Ok(())
    }
}

#[derive(Debug)]
pub struct Buffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    size: wgt::BufferAddress,
    /// Earth Online change: what a uniform buffer holds (`settled.rs`).
    settled: Option<Arc<settled::Block>>,
    /// Earth Online change: wgpu-core filled it for one copy.
    staging: bool,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl crate::DynBuffer for Buffer {}

impl Buffer {
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLBuffer>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }
}

impl crate::BufferBinding<'_, Buffer> {
    fn resolve_size(&self) -> wgt::BufferAddress {
        match self.size {
            Some(size) => size.get(),
            None => self.buffer.size - self.offset,
        }
    }
}

#[derive(Debug)]
pub struct Texture {
    raw: Retained<ProtocolObject<dyn MTLTexture>>,
    format: wgt::TextureFormat,
    raw_type: MTLTextureType,
    array_layers: u32,
    mip_levels: u32,
    copy_size: crate::CopyExtent,

    // The `drop_guard` field must be the last field of this struct so it is dropped last.
    // Do not add new fields after it.
    _drop_guard: Option<crate::DropGuard>,
}

impl Texture {
    pub fn raw_handle(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.raw
    }
}

impl crate::DynTexture for Texture {}

unsafe impl Send for Texture {}
unsafe impl Sync for Texture {}

#[derive(Debug)]
pub struct TextureView {
    raw: Retained<ProtocolObject<dyn MTLTexture>>,
    aspects: crate::FormatAspects,
    /// Earth Online change: the array layers it shows, for `LAYER_OUTPUT_LABEL_MARK`.
    layers: u32,
}

impl crate::DynTextureView for TextureView {}

unsafe impl Send for TextureView {}
unsafe impl Sync for TextureView {}

impl TextureView {
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLTexture>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }
}

#[derive(Debug)]
pub struct Sampler {
    raw: Retained<ProtocolObject<dyn MTLSamplerState>>,
}

impl crate::DynSampler for Sampler {}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(Sampler: Send, Sync);

impl Sampler {
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLSamplerState>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }
}

#[derive(Debug)]
pub struct BindGroupLayout {
    /// Sorted list of BGL entries.
    entries: Arc<[wgt::BindGroupLayoutEntry]>,
}

impl crate::DynBindGroupLayout for BindGroupLayout {}

#[derive(Clone, Debug, Default)]
struct ResourceData<T> {
    buffers: T,
    textures: T,
    samplers: T,
}

#[derive(Clone, Debug, Default)]
struct MultiStageData<T> {
    vs: T,
    fs: T,
    cs: T,
    ts: T,
    ms: T,
}

const NAGA_STAGES: MultiStageData<naga::ShaderStage> = MultiStageData {
    vs: naga::ShaderStage::Vertex,
    fs: naga::ShaderStage::Fragment,
    cs: naga::ShaderStage::Compute,
    ts: naga::ShaderStage::Task,
    ms: naga::ShaderStage::Mesh,
};

impl<T> ops::Index<naga::ShaderStage> for MultiStageData<T> {
    type Output = T;
    fn index(&self, stage: naga::ShaderStage) -> &T {
        match stage {
            naga::ShaderStage::Vertex => &self.vs,
            naga::ShaderStage::Fragment => &self.fs,
            naga::ShaderStage::Compute => &self.cs,
            naga::ShaderStage::Task => &self.ts,
            naga::ShaderStage::Mesh => &self.ms,
            naga::ShaderStage::RayGeneration
            | naga::ShaderStage::AnyHit
            | naga::ShaderStage::ClosestHit
            | naga::ShaderStage::Miss => unimplemented!(),
        }
    }
}

impl<T> MultiStageData<T> {
    fn map_ref<Y>(&self, fun: impl Fn(&T) -> Y) -> MultiStageData<Y> {
        MultiStageData {
            vs: fun(&self.vs),
            fs: fun(&self.fs),
            cs: fun(&self.cs),
            ts: fun(&self.ts),
            ms: fun(&self.ms),
        }
    }
    fn map<Y>(self, fun: impl Fn(T) -> Y) -> MultiStageData<Y> {
        MultiStageData {
            vs: fun(self.vs),
            fs: fun(self.fs),
            cs: fun(self.cs),
            ts: fun(self.ts),
            ms: fun(self.ms),
        }
    }
    fn iter<'a>(&'a self) -> impl Iterator<Item = &'a T> {
        iter::once(&self.vs)
            .chain(iter::once(&self.fs))
            .chain(iter::once(&self.cs))
            .chain(iter::once(&self.ts))
            .chain(iter::once(&self.ms))
    }
    fn iter_mut<'a>(&'a mut self) -> impl Iterator<Item = &'a mut T> {
        iter::once(&mut self.vs)
            .chain(iter::once(&mut self.fs))
            .chain(iter::once(&mut self.cs))
            .chain(iter::once(&mut self.ts))
            .chain(iter::once(&mut self.ms))
    }
}

type MultiStageResourceCounters = MultiStageData<ResourceData<ResourceIndex>>;
type MultiStageResources = MultiStageData<naga::back::msl::EntryPointResources>;

#[derive(Clone, Debug)]
struct BindGroupLayoutInfo {
    base_resource_indices: MultiStageResourceCounters,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct ImmediateDataInfo {
    count: u32,
    buffer_index: ResourceIndex,
}

#[derive(Clone, Debug)]
pub struct PipelineLayout {
    bind_group_infos: [Option<BindGroupLayoutInfo>; crate::MAX_BIND_GROUPS],
    immediates_infos: MultiStageData<Option<ImmediateDataInfo>>,
    total_immediates: u32,
    per_stage_map: MultiStageResources,
    binding_array_length_map: FastHashMap<naga::ResourceBinding, u32>,
}

impl crate::DynPipelineLayout for PipelineLayout {}

#[derive(Debug)]
enum BufferLikeResource {
    Buffer {
        ptr: NonNull<ProtocolObject<dyn MTLBuffer>>,
        offset: wgt::BufferAddress,
        dynamic_index: Option<u32>,

        /// The buffer's size, if it is a [`Storage`] binding. Otherwise `None`.
        ///
        /// Buffers with the [`wgt::BufferBindingType::Storage`] binding type can
        /// hold WGSL runtime-sized arrays. When one does, we must pass its size to
        /// shader entry points to implement bounds checks and WGSL's `arrayLength`
        /// function. See `device::CompiledShader::sized_bindings` for details.
        ///
        /// [`Storage`]: wgt::BufferBindingType::Storage
        binding_size: Option<wgt::BufferSize>,

        binding_location: u32,
    },

    /// Bindless storage `binding_array`: one argument [`MTLBuffer`] (pointer table) plus element
    /// byte sizes `(array index, size)` for `_buffer_sizes` / runtime-sized arrays.
    ///
    /// [`MTLBuffer`]: objc2_metal::MTLBuffer
    StorageBindingArray {
        ptr: NonNull<ProtocolObject<dyn MTLBuffer>>,
        array_element_sizes: Vec<(u32, wgt::BufferSize)>,
        binding_location: u32,
    },
    AccelerationStructure(NonNull<ProtocolObject<dyn MTLAccelerationStructure>>),
}

#[derive(Debug)]
struct UseResourceInfo {
    uses: MTLResourceUsage,
    stages: MTLRenderStages,
    visible_in_compute: bool,
}

impl Default for UseResourceInfo {
    fn default() -> Self {
        Self {
            uses: MTLResourceUsage::empty(),
            stages: MTLRenderStages::empty(),
            visible_in_compute: false,
        }
    }
}

/// The range setters in Metal take parallel arrays of buffer pointers and
/// offsets. Prepare them once for immutable bindings, in the same stage
/// order as `BindGroup::buffers`. The bind group owns the resources as usual.
#[derive(Debug)]
struct BufferBatch {
    buffers: Vec<NonNull<ProtocolObject<dyn MTLBuffer>>>,
    offsets: Vec<usize>,
}

impl BufferBatch {
    fn new(bindings: &[BufferLikeResource]) -> Option<Self> {
        let mut buffers = Vec::with_capacity(bindings.len());
        let mut offsets = Vec::with_capacity(bindings.len());
        for resource in bindings {
            let (buffer, offset) = match *resource {
                BufferLikeResource::Buffer {
                    ptr,
                    offset,
                    dynamic_index: None,
                    ..
                } => (ptr, offset as usize),
                BufferLikeResource::StorageBindingArray { ptr, .. } => (ptr, 0),
                // Keep per-binding encoding for dynamic offsets and acceleration
                // structures. The latter share slots but need a different setter.
                _ => return None,
            };
            buffers.push(buffer);
            offsets.push(offset);
        }
        Some(Self { buffers, offsets })
    }
}

#[derive(Debug, Default)]
pub struct BindGroup {
    counters: MultiStageResourceCounters,
    buffers: Vec<BufferLikeResource>,
    buffer_batch: Option<BufferBatch>,
    /// Earth Online change: its uniform buffers whose contents are followed (`settled.rs`).
    uniforms: Option<Arc<[settled::Uniform]>>,
    samplers: Vec<NonNull<ProtocolObject<dyn MTLSamplerState>>>,
    textures: Vec<NonNull<ProtocolObject<dyn MTLTexture>>>,

    argument_buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    resources_to_use: HashMap<NonNull<ProtocolObject<dyn MTLResource>>, UseResourceInfo>,
}

impl crate::DynBindGroup for BindGroup {}

unsafe impl Send for BindGroup {}
unsafe impl Sync for BindGroup {}

#[derive(Debug)]
pub enum ShaderModuleSource {
    Naga(crate::NagaShader),
    Passthrough(PassthroughShader),
}

#[derive(Debug)]
pub struct PassthroughShader {
    pub library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pub num_workgroups: HashMap<String, (u32, u32, u32)>,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(PassthroughShader: Send, Sync);

#[derive(Clone, Debug)]
pub struct ShaderModule {
    /// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): shared, so a
    /// pipeline built on a worker thread holds the module it was created with.
    source: Arc<ShaderModuleSource>,
    vertex_library: Arc<pipeline_threads::VertexLibrary<Retained<ProtocolObject<dyn MTLLibrary>>>>,
    runtime_checks: wgt::ShaderRuntimeChecks,
    /// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): whether the
    /// MSL of this module is compiled in Metal's relaxed math mode instead of
    /// Apple's default (fast). True when the module's label contains
    /// [`RELAXED_MATH_LABEL_MARK`].
    relaxed_math: bool,
    /// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): whether this
    /// module's fragment functions test depth before they run. True when the
    /// module's label contains [`EARLY_TESTS_LABEL_MARK`].
    early_tests: bool,
    /// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): whether this
    /// module's vertex functions may pick the layer they draw into. True when the
    /// module's label contains [`LAYER_OUTPUT_LABEL_MARK`].
    layer_output: bool,
}

/// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): a shader module
/// whose label contains this mark has its MSL compiled in Metal's relaxed math
/// mode (`MTLMathMode::Relaxed`, fast functions: the fast mode's optimisations
/// without assuming there is no NaN or infinity; before macOS 15 / iOS 18,
/// fast math off), every other module as before.
pub const RELAXED_MATH_LABEL_MARK: &str = "[relaxed-math]";

/// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): a shader module
/// whose label contains this mark has `[[early_fragment_tests]]` on its
/// fragment functions, so a fragment the depth test rejects does not run, even
/// in a function that writes a buffer or a texture. naga's MSL writer cannot
/// emit the attribute. It is left off a function that writes depth, and off a
/// pipeline that writes depth or stencil (a discarded fragment would then have
/// written them already).
pub const EARLY_TESTS_LABEL_MARK: &str = "[early-tests]";

/// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): in a shader module
/// whose label contains this mark, a vertex output `@location(15)
/// @interpolate(flat)` of type `u32` is the layer that the triangle is drawn
/// into. The pass attaches views of several layers and has no multiview mask.
/// Fragment functions must not read the location.
pub const LAYER_OUTPUT_LABEL_MARK: &str = "[layer-at-15]";

/// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): a render pass
/// whose label contains this mark is drawn in tiles of 16 by 16 pixels.
pub const SMALL_TILES_LABEL_MARK: &str = "[small-tiles]";

static SMALL_TILE_PASSES: atomic::AtomicU64 = atomic::AtomicU64::new(0);

/// Earth Online change: the passes begun in small tiles so far, for tests.
pub fn small_tile_passes() -> u64 {
    SMALL_TILE_PASSES.load(atomic::Ordering::Relaxed)
}

pub use early_tests::early_tests_marked;
/// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): whether the modules
/// made from now on keep the counter naga adds to each loop.
static LOOP_GUARDS: atomic::AtomicBool = atomic::AtomicBool::new(true);
/// Leave out (false) the counter naga adds to every loop of a shader module made
/// after this call. The counter ends a loop after 2^64 turns; Apple's compiler
/// cannot unroll a loop that has one. Every loop of the shaders must end by itself.
pub fn set_loop_guards(on: bool) {
    LOOP_GUARDS.store(on, atomic::Ordering::Relaxed);
}
/// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): whether an encoding's
/// Metal command buffer waits for a command that needs it.
static LAZY_COMMAND_BUFFERS: atomic::AtomicBool = atomic::AtomicBool::new(false);
/// Make (true) each Metal command buffer at its first command, so an encoding with none,
/// as wgpu's barrier-only "Pre Pass" is on Metal, is never made or committed. The other
/// buffers hold the same commands and are committed in the same order. Read at
/// `begin_encoding`, so it can change between any two.
pub fn set_lazy_command_buffers(on: bool) {
    LAZY_COMMAND_BUFFERS.store(on, atomic::Ordering::Relaxed);
}
/// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): whether the residency set of the
/// ray structures is kept while their list is the same.
static KEEP_RESIDENCY_SET: atomic::AtomicBool = atomic::AtomicBool::new(false);
static RESIDENCY_SETS_MADE: atomic::AtomicU64 = atomic::AtomicU64::new(0);
/// Lookups, members added to sets, and the last lookup's steady and other members.
static RESIDENCY_USE: [atomic::AtomicU64; 4] = [const { atomic::AtomicU64::new(0) }; 4];
/// `[lookups, members added, steady members, other members]`: the first two since the
/// start, the last two of the newest lookup.
pub fn residency_use() -> [u64; 4] {
    core::array::from_fn(|i| RESIDENCY_USE[i].load(atomic::Ordering::Relaxed))
}
/// Keep (true) the residency set of the ray structures until their list changes, in place of a
/// new one at every submit. Can change between any two submits.
pub fn set_keep_residency_set(on: bool) {
    KEEP_RESIDENCY_SET.store(on, atomic::Ordering::Relaxed);
}
fn keep_residency_set() -> bool {
    KEEP_RESIDENCY_SET.load(atomic::Ordering::Relaxed)
}
/// The residency sets made for ray structures since the start.
pub fn residency_sets_made() -> u64 {
    RESIDENCY_SETS_MADE.load(atomic::Ordering::Relaxed)
}
fn lazy_command_buffers() -> bool {
    LAZY_COMMAND_BUFFERS.load(atomic::Ordering::Relaxed)
}
/// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): whether `PREFER_FAST_TRACE`
/// reaches Metal, which wgpu leaves out.
static FAST_TRACE: atomic::AtomicBool = atomic::AtomicBool::new(false);
/// Build the acceleration structures made with `PREFER_FAST_TRACE` for the fastest rays
/// Metal offers (macOS 26 and later). Set it before the first structure: the sizes asked
/// for and the later builds must agree.
pub fn set_fast_trace(on: bool) {
    FAST_TRACE.store(on, atomic::Ordering::Relaxed);
}
fn fast_trace() -> bool {
    FAST_TRACE.load(atomic::Ordering::Relaxed)
        && objc2::available!(macos = 26.0, ios = 26.0, tvos = 26.0, visionos = 26.0)
}
fn loop_guards_kept(mut checks: wgt::ShaderRuntimeChecks) -> wgt::ShaderRuntimeChecks {
    checks.force_loop_bounding &= LOOP_GUARDS.load(atomic::Ordering::Relaxed);
    checks
}
pub use pipeline_reuse::{pipeline_reuse, pipeline_reuse_kept, set_pipeline_reuse};
pub use settled::{
    remember_settled_uniforms, set_settled_uniforms, settle_uniforms_after, settle_uniforms_first,
    settled_uniforms, settled_uniforms_frame, settled_uniforms_pixels, settled_uniforms_rows,
    use_settled_uniforms, SettledRow, SettledUniforms,
};
pub use parallel_builds::build_side_by_side;
pub use structure_order::{order_acceleration_structures, trace_in_turn};
pub use indirect_check::{indirect_check_counts, set_indirect_check, IndirectCounts};
pub use pipeline_threads::{
    built_for_size,
    defer_pipelines, defer_pipelines_detached, pipeline_threads, set_pipeline_observer,
    set_pipeline_threads, PendingPipelines, PipelineBuilt,
};

impl crate::DynShaderModule for ShaderModule {}

#[derive(Debug)]
struct PipelineStageInfo {
    #[allow(dead_code)]
    library: Option<Retained<ProtocolObject<dyn MTLLibrary>>>,
    immediates: Option<ImmediateDataInfo>,

    /// The buffer argument table index at which we pass runtime-sized arrays' buffer sizes.
    ///
    /// See `device::CompiledShader::sized_bindings` for more details.
    sizes_slot: Option<naga::back::msl::Slot>,

    /// Bindings of all WGSL `storage` globals that contain runtime-sized arrays.
    ///
    /// See `device::CompiledShader::sized_bindings` for more details.
    sized_bindings: Vec<(naga::ResourceBinding, u32)>,

    /// Info on all bound vertex buffers.
    vertex_buffer_mappings: Vec<naga::back::msl::VertexBufferMapping>,

    /// The workgroup size for compute, task or mesh stages
    raw_wg_size: MTLSize,

    /// The workgroup memory sizes for compute task or mesh stages
    work_group_memory_sizes: Vec<u32>,

    /// Earth Online change: the shader traces rays (see `structure_order.rs`).
    traces: bool,
}

// TODO(madsmtm): Derive this when a release with
// https://github.com/madsmtm/objc2/issues/804 is available (likely 0.4).
impl Default for PipelineStageInfo {
    fn default() -> Self {
        Self {
            library: Default::default(),
            immediates: Default::default(),
            sizes_slot: Default::default(),
            sized_bindings: Default::default(),
            vertex_buffer_mappings: Default::default(),
            raw_wg_size: MTLSize {
                width: 0,
                height: 0,
                depth: 0,
            },
            work_group_memory_sizes: Default::default(),
            traces: false,
        }
    }
}

impl PipelineStageInfo {
    fn clear(&mut self) {
        self.immediates = None;
        self.sizes_slot = None;
        self.sized_bindings.clear();
        self.vertex_buffer_mappings.clear();
        self.library = None;
        self.work_group_memory_sizes.clear();
        self.traces = false;
        self.raw_wg_size = MTLSize {
            width: 0,
            height: 0,
            depth: 0,
        };
    }

    fn assign_from(&mut self, other: &Self) {
        self.immediates = other.immediates;
        self.sizes_slot = other.sizes_slot;
        self.sized_bindings.clear();
        self.sized_bindings.extend_from_slice(&other.sized_bindings);
        self.vertex_buffer_mappings.clear();
        self.vertex_buffer_mappings
            .extend_from_slice(&other.vertex_buffer_mappings);
        self.library = Some(other.library.as_ref().unwrap().clone());
        self.raw_wg_size = other.raw_wg_size;
        self.traces = other.traces;
        self.work_group_memory_sizes.clear();
        self.work_group_memory_sizes
            .extend_from_slice(&other.work_group_memory_sizes);
    }
}

/// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): a render
/// pipeline built where it was created or on a worker thread
/// ([`defer_pipelines`]); it derefs to the built pipeline, waiting for it.
#[derive(Debug)]
pub struct RenderPipeline(
    pipeline_threads::Handle<BuiltRenderPipeline>,
    Option<Arc<settled::Twins<pipeline_threads::OwnedRenderPipelineDescriptor>>>,
);

impl ops::Deref for RenderPipeline {
    type Target = BuiltRenderPipeline;
    fn deref(&self) -> &BuiltRenderPipeline {
        self.0.get()
    }
}

impl RenderPipeline {
    /// The pipeline built where it was created.
    fn into_built(self) -> BuiltRenderPipeline {
        match self.0 {
            pipeline_threads::Handle::Built(built) => built,
            pipeline_threads::Handle::Deferred(_) => unreachable!("a worker builds where it is"),
        }
    }
}

#[derive(Debug)]
pub struct BuiltRenderPipeline {
    /// Earth Online change: the vertex buffers' strides, for `indirect_check.rs`.
    vertex_steps: Arc<[indirect_check::VertexStep]>,
    raw: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// Earth Online change: the build for `indirect_commands`.
    indirect: Option<Arc<indirect_commands::IndirectPipeline>>,
    vs_info: Option<PipelineStageInfo>,
    fs_info: Option<PipelineStageInfo>,
    ts_info: Option<PipelineStageInfo>,
    ms_info: Option<PipelineStageInfo>,
    raw_primitive_type: MTLPrimitiveType,
    raw_triangle_fill_mode: MTLTriangleFillMode,
    raw_front_winding: MTLWinding,
    raw_cull_mode: MTLCullMode,
    raw_depth_clip_mode: Option<MTLDepthClipMode>,
    depth_stencil: Option<(
        Retained<ProtocolObject<dyn MTLDepthStencilState>>,
        wgt::DepthBiasState,
    )>,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(RenderPipeline: Send, Sync);

impl crate::DynRenderPipeline for RenderPipeline {}

/// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): a compute
/// pipeline built where it was created or on a worker thread
/// ([`defer_pipelines`]); it derefs to the built pipeline, waiting for it.
#[derive(Debug)]
pub struct ComputePipeline(
    pipeline_threads::Handle<BuiltComputePipeline>,
    Option<Arc<settled::Twins<pipeline_threads::OwnedComputePipelineDescriptor>>>,
);

impl ops::Deref for ComputePipeline {
    type Target = BuiltComputePipeline;
    fn deref(&self) -> &BuiltComputePipeline {
        self.0.get()
    }
}

impl ComputePipeline {
    /// The pipeline built where it was created.
    fn into_built(self) -> BuiltComputePipeline {
        match self.0 {
            pipeline_threads::Handle::Built(built) => built,
            pipeline_threads::Handle::Deferred(_) => unreachable!("a worker builds where it is"),
        }
    }
}

#[derive(Debug)]
pub struct BuiltComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    cs_info: PipelineStageInfo,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(ComputePipeline: Send, Sync);

impl crate::DynComputePipeline for ComputePipeline {}

#[derive(Debug)]
pub struct RayTracingPipeline {}

impl crate::DynRayTracingPipeline for RayTracingPipeline {}

#[derive(Debug, Clone)]
pub struct QuerySet {
    raw_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    //Metal has a custom buffer for counters.
    counter_sample_buffer: Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    ty: wgt::QueryType,
}

impl crate::DynQuerySet for QuerySet {}

unsafe impl Send for QuerySet {}
unsafe impl Sync for QuerySet {}

#[derive(Debug)]
pub struct Fence {
    sync: Arc<(Mutex<crate::FenceValue>, Condvar)>,
    /// The pending fence values have to be ascending.
    pending_command_buffers: RwLock<Vec<PendingCommandBuffer>>,
    shared_event: Option<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
}

type PendingCommandBuffer = (
    crate::FenceValue,
    Retained<ProtocolObject<dyn MTLCommandBuffer>>,
);

impl crate::DynFence for Fence {}

unsafe impl Send for Fence {}
unsafe impl Sync for Fence {}

impl Fence {
    fn get_latest(&self) -> crate::FenceValue {
        let mut max_value = *self.sync.0.lock();
        let pending_command_buffers = self.pending_command_buffers.read();
        for &(value, ref cmd_buf) in pending_command_buffers.iter() {
            match cmd_buf.status() {
                MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error => {
                    max_value = value;
                }
                _ => {}
            }
        }
        max_value
    }

    fn maintain(&self) {
        let latest = self.get_latest();
        self.pending_command_buffers
            .write()
            .retain(|&(value, _)| value > latest);
    }

    pub fn raw_shared_event(&self) -> Option<&ProtocolObject<dyn MTLSharedEvent>> {
        self.shared_event.as_deref()
    }
}

struct IndexState {
    buffer_ptr: NonNull<ProtocolObject<dyn MTLBuffer>>,
    offset: wgt::BufferAddress,
    /// Earth Online change: the bound bytes, for `indirect_check.rs`.
    size: wgt::BufferAddress,
    stride: wgt::BufferAddress,
    raw_type: MTLIndexType,
}

#[derive(Default)]
struct Temp {
    binding_sizes: Vec<u32>,
}

// Any state in this struct that may be dirty after an abandoned encoding must
// be reset in `discard_encoding` for possible encoder reuse.
struct CommandState {
    blit: Option<Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>>,
    acceleration_structure_builder:
        Option<Retained<ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>>>,
    /// Earth Online change: this encoder holds builds that a build of instances must wait for.
    builds_apart: bool,
    render: Option<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>>,
    compute: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    raw_primitive_type: MTLPrimitiveType,
    index: Option<IndexState>,
    /// Earth Online change: see `indirect_check.rs`.
    check: indirect_check::Watch,
    stage_infos: MultiStageData<PipelineStageInfo>,
    sizes_dirty: MultiStageData<bool>,
    /// Earth Online change: stages with a ray structure bound, not yet ordered after its build.
    structures_due: MultiStageData<bool>,

    /// Sizes of currently bound [`wgt::BufferBindingType::Storage`] buffers.
    ///
    /// Specifically:
    ///
    /// - The keys are [`ResourceBinding`] values (that is, the WGSL `@group`
    ///   and `@binding` attributes) for `var<storage>` global variables in the
    ///   current module that contain runtime-sized arrays.
    ///
    /// - The values are the actual sizes of the buffers currently bound to
    ///   provide those globals' contents, which are needed to implement bounds
    ///   checks and the WGSL `arrayLength` function.
    ///
    /// For each stage `S` in `stage_infos`, we consult this to find the sizes
    /// of the buffers listed in `stage_infos.S.sized_bindings`, which we must
    /// pass to the entry point.
    ///
    /// See `device::CompiledShader::sized_bindings` for more details.
    ///
    /// [`ResourceBinding`]: naga::ResourceBinding
    storage_buffer_length_map: FastHashMap<(naga::ResourceBinding, u32), wgt::BufferSize>,

    vertex_buffer_size_map: FastHashMap<u32, wgt::BufferSize>,

    immediates: Vec<u32>,

    /// Timer query that should be executed when the next pass starts.
    pending_timer_queries: Vec<(QuerySet, u32)>,

    /// Earth Online change: picks the pipelines with settled values (`settled.rs`).
    settled: settled::Picker,
    /// Earth Online change: what the passes use (`hazard_log.rs`).
    hazards: hazard_log::Recorder,
    /// Earth Online change: the pipeline the render pass has set, if it has an
    /// indirect build (with that pipeline's direct state, set again after).
    indirect_pipeline: Option<(
        Arc<indirect_commands::IndirectPipeline>,
        Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    )>,
    indirect: indirect_commands::Pass,
    /// Earth Online change: a settled variant is set in place of the pipeline
    /// `indirect_pipeline` belongs to.
    indirect_varied: bool,
    /// Earth Online change: this command buffer samples counters (`sample_gate.rs`), and
    /// what holds back its resolves.
    sampled: Vec<sample_ranges::Sampled>,
    gates: Vec<sample_gate::Gate>,
}

// Any state in this struct that may be dirty after an abandoned encoding must
// be reset in `discard_encoding` for possible encoder reuse.
pub struct CommandEncoder {
    shared: Arc<AdapterShared>,
    queue_shared: Arc<QueueShared>,
    raw_cmd_buf: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// Earth Online change: an encoding is open and its command buffer is not made yet
    /// (`set_lazy_command_buffers`), with the label to give it.
    deferred: bool,
    deferred_label: Option<String>,
    /// Earth Online change: see `merge.rs`.
    chain: Chain,
    /// Earth Online change: see `frame_order.rs`.
    held: frame_order::Held,
    state: CommandState,
    temp: Temp,
    counters: Arc<wgt::HalCounters>,
}

impl fmt::Debug for CommandEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandEncoder")
            .field("raw_cmd_buf", &self.raw_cmd_buf)
            .finish()
    }
}

unsafe impl Send for CommandEncoder {}
unsafe impl Sync for CommandEncoder {}

#[derive(Debug)]
pub struct CommandBuffer {
    /// Earth Online change: None for an encoding that made no Metal buffer.
    raw: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// Earth Online change: committed just before `raw` (`indirect_commands`).
    prelude: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// Earth Online change: the residency set this submission uses (`set_keep_residency_set`).
    kept: OnceLock<[Option<Arc<KeptSet>>; 2]>,
    /// Earth Online change: see `sample_gate.rs`.
    sampled: Vec<sample_ranges::Sampled>,
    gates: Vec<sample_gate::Gate>,
    queue_shared: Arc<QueueShared>,
    /// Earth Online change: see `frame_order.rs`.
    held: frame_order::Held,
    /// Earth Online change: for `settled::submitted`.
    settled: settled::Taken,
    /// Earth Online change: for `hazard_log::submitted`.
    hazards: hazard_log::Recorded,
}

impl crate::DynCommandBuffer for CommandBuffer {}

unsafe impl Send for CommandBuffer {}
unsafe impl Sync for CommandBuffer {}

#[derive(Debug)]
pub struct PipelineCache;

impl crate::DynPipelineCache for PipelineCache {}

#[derive(Debug)]
pub struct AccelerationStructure {
    raw: Retained<ProtocolObject<dyn MTLAccelerationStructure>>,
    /// Earth Online change: see `refit_next_build`.
    refit_next: RefitMark,
}

/// Earth Online change: what the next recorded build of a structure was asked to be.
/// wgpu records the commands here only at `finish`, so a mark set over one that is
/// still unread (two builds in one encoder, or an encoder that was dropped) cannot
/// be matched to its build: it then stands for a full build, which is always right.
#[derive(Debug, Default)]
pub struct RefitMark(atomic::AtomicU8);

impl RefitMark {
    const NONE: u8 = 0;
    const BUILD: u8 = 1;
    const REFIT: u8 = 2;

    /// True when the last mark was never read: this one then asks for a full build.
    pub fn set(&self, refit: bool) -> bool {
        let next = if refit { Self::REFIT } else { Self::BUILD };
        let was = self.0.fetch_update(atomic::Ordering::AcqRel, atomic::Ordering::Acquire, |was| {
            Some(if was == Self::NONE { next } else { Self::BUILD })
        });
        was != Ok(Self::NONE)
    }

    /// Whether the build being encoded is a refit; reads the mark away.
    pub fn take(&self) -> bool {
        self.0.swap(Self::NONE, atomic::Ordering::AcqRel) == Self::REFIT
    }
}

/// Earth Online change: refits encoded since the start.
static REFITS: atomic::AtomicU64 = atomic::AtomicU64::new(0);
pub fn acceleration_structure_refits() -> u64 {
    REFITS.load(atomic::Ordering::Relaxed)
}

impl AccelerationStructure {
    /// Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): encode the next build of
    /// this structure as a refit in place (`on`) or as a build. wgpu-core only ever builds.
    /// It must have been made with `ALLOW_UPDATE` and built from the same primitives. Set it
    /// before each build is recorded. True when the last mark was still unread: this
    /// build and that one are then full (`RefitMark`).
    pub fn refit_next_build(&self, on: bool) -> bool {
        self.refit_next.set(on)
    }
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLAccelerationStructure>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }
}

impl crate::DynAccelerationStructure for AccelerationStructure {}
unsafe impl Send for AccelerationStructure {}
unsafe impl Sync for AccelerationStructure {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsType {
    Macos,
    Ios,
    Tvos,
    VisionOs,
}
