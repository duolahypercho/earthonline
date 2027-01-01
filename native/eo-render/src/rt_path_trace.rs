//! Opt-in multi-bounce real-time path tracer (`--path-trace` / `--realtime-pt`):
//! hardware ray queries (`EXPERIMENTAL_RAY_QUERY`) against the full traced city
//! (`rt_scene.rs`), half resolution, tracing multi-bounce diffuse and optional
//! GGX specular paths from the G-buffer (`rt_composite.rs`).
//!
//! Supported NVIDIA real-time path tracing upgrades (each individually gated):
//! * `--sharc`:        world-space Spatial Hash Radiance Cache terminal closure
//!                     (`rt_sharc.rs` bound at `@group(3)`).
//! * `--restir-gi`:    Ouyang et al. 2021 spatiotemporal path reservoir reuse
//!                     with exact solid-angle Jacobian + visibility check.
//! * `--pt-specular`:  unified multi-bounce GGX VNDF specular path tracer with
//!                     NRD ReBLUR-style virtual-motion temporal reprojection &
//!                     contact-hardening hit-distance edge-stopping denoiser.
//! * `--pt-reference`: unbiased 4-bounce stationary progressive Monte Carlo
//!                     reference mode (up to 1,024 spp, zero spatial blur/clamp)
//!                     for ground-truth lighting verification.

use crate::lighting;
use crate::rt_scene::RtScene;
use glam::{Mat4, Vec3};
use std::sync::Mutex;
use wgpu::util::DeviceExt;

mod reference;

/// The stationary history limit of the native reference tracer.
pub const REFERENCE_FRAMES: usize = 1024;

const RESULT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const Z_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const G_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const MOMENTS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const GI_RESERVOIR_BYTES: u64 = 48;

/// The path tracer's tunables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtPathTraceConfig {
    /// A ray's reach (m).
    pub reach_m: f32,
    /// The ray's origin off the surface along its normal: a constant (m) and per metre of view depth.
    pub origin_m: f32,
    pub origin_per_m: f32,
    /// Maximum bounces per path (2 real-time, 4 in reference mode or 8 with true sources).
    pub max_bounces: u32,
    /// Maximum frames averaged while the camera is moving.
    pub max_frames_moving: f32,
    /// Maximum frames progressively accumulated while the camera is stationary.
    pub max_frames_stationary: f32,
    /// The path-traced indirect fades out from this view depth to that (m).
    pub fade_start_m: f32,
    pub fade_end_m: f32,
    /// Exposure-scaled firefly luminance clamp.
    pub clamp: f32,
    /// A-trous denoiser passes (0: none; steps 1, 2, 4; bypassed once stationary converges).
    pub atrous: u32,
    /// Blend weight against the rig's indirect terms (1: full replacement).
    pub weight: f32,
    /// 1: draw the path-traced indirect radiance alone.
    pub debug: u32,
    /// Active upgrades mirrored from `ShaderFeatures` for bench JSON reporting.
    pub sharc: bool,
    pub restir_gi: bool,
    pub pt_specular: bool,
    pub pt_reference: bool,
}

impl Default for RtPathTraceConfig {
    fn default() -> Self {
        Self {
            reach_m: 140.0,
            origin_m: 0.015,
            origin_per_m: 0.002,
            max_bounces: 2,
            max_frames_moving: 24.0,
            max_frames_stationary: 256.0,
            fade_start_m: 260.0,
            fade_end_m: 360.0,
            clamp: 14.0,
            atrous: 3,
            weight: 1.0,
            debug: 0,
            sharc: false,
            restir_gi: false,
            pt_specular: false,
            pt_reference: false,
        }
    }
}

impl RtPathTraceConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        let sf = crate::look::shader_features();
        cfg.sharc = sf.sharc;
        cfg.restir_gi = sf.restir_gi;
        cfg.pt_specular = sf.pt_specular;
        cfg.pt_reference = sf.pt_reference;
        if sf.pt_reference {
            // (`--true-sources`) the reference keeps its bounces: nothing closes the sum for it
            cfg.max_bounces = if crate::true_sources::on() { 8 } else { 4 };
            cfg.max_frames_stationary = REFERENCE_FRAMES as f32;
        }
        cfg
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "reach_m": self.reach_m,
            "origin_m": self.origin_m,
            "origin_per_m": self.origin_per_m,
            "max_bounces": self.max_bounces,
            "max_frames_moving": self.max_frames_moving,
            "max_frames_stationary": self.max_frames_stationary,
            "fade_start_m": self.fade_start_m,
            "fade_end_m": self.fade_end_m,
            "clamp": self.clamp,
            "atrous": self.atrous,
            "weight": self.weight,
            "debug": self.debug,
            "sharc": self.sharc,
            "restir_gi": self.restir_gi,
            "pt_specular": self.pt_specular,
            "pt_reference": self.pt_reference,
        })
    }
}

/// The uniform buffer layout (`rt_path_trace.wgsl::RtPathTrace`, 192 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct RtPathTraceUniform {
    cam: [f32; 4],
    fwd: [f32; 4],
    prev_vp: [[f32; 4]; 4],
    prev_cam: [f32; 4],
    prev_fwd: [f32; 4],
    params: [f32; 4],
    limits: [f32; 4],
    size: [u32; 4],
    prev_size: [u32; 4],
}

/// Per-run statistics for bench JSON (`RtPathTrace::stats`).
#[derive(Clone, Copy, Debug, Default)]
pub struct RtPathTraceStats {
    pub frames: u64,
    pub traced_frames: u64,
    pub stationary_frames: u64,
    /// Consecutive compatible reference dispatches, before per-pixel rejection.
    pub reference_frames: u64,
    pub reference_reset: Option<&'static str>,
    pub spec_frames: u64,
    pub encode_ms_sum: f64,
    pub encode_ms_max: f64,
}

impl RtPathTraceStats {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "frames": self.frames,
            "traced_frames": self.traced_frames,
            "stationary_frames": self.stationary_frames,
            "reference_frames": self.reference_frames,
            "reference_reset": self.reference_reset,
            "spec_frames": self.spec_frames,
            "encode_cpu_ms_mean": if self.frames > 0 { self.encode_ms_sum / self.frames as f64 } else { 0.0 },
            "encode_cpu_ms_max": self.encode_ms_max,
        })
    }
}

#[derive(Clone, Copy)]
struct Cam {
    vp: Mat4,
    eye: Vec3,
    fwd: Vec3,
    half: (u32, u32),
    reference: Option<Reference>,
}

#[derive(Clone, Copy)]
struct Reference {
    frame: u32,
    extent: (u32, u32),
    fov: f32,
    scene: (u64, u64, u64),
    lights: bool,
    sky: crate::radiance_cache::LightingSnapshot,
}

impl Cam {
    /// Reprojected real-time light must never become part of a stationary
    /// reference mean. Projection jitter is parallel to the view axis
    /// in row 1, so its cross product leaves lens roll unchanged.
    fn reference_reset(self, previous: Option<Self>) -> Option<&'static str> {
        let now = self.reference?;
        let Some((old, before)) = previous.and_then(|p| p.reference.map(|r| (p, r))) else {
            return Some("no prior reference");
        };
        let roll = |p: Self| p.vp.row(1).truncate().cross(p.fwd).normalize_or_zero();
        if now.frame != before.frame && now.frame != before.frame.wrapping_add(1) {
            Some("skipped view")
        } else if now.extent != before.extent {
            Some("viewport changed")
        } else if self.eye != old.eye || self.fwd != old.fwd || now.fov != before.fov || roll(self).dot(roll(old)) <= 0.999999 {
            Some("camera changed")
        } else if now.lights != before.lights || now.sky != before.sky {
            Some("lighting changed")
        } else if now.scene != before.scene {
            Some("traced scene changed")
        } else {
            None
        }
    }
}

/// The reference is the existing native path tracer in stationary mode.
/// Its temporal depth is a maximum, never a per-pixel sample guarantee.
pub fn reference_status(pt: Option<&RtPathTrace>, look: &crate::look::LookGpu) -> serde_json::Value {
    let requested = look.options.lighting.pt_reference || pt.is_some_and(|p| p.config.pt_reference);
    let pass = pt.filter(|p| p.config.pt_reference);
    let frame = look.sky.frame_index();
    let latest = pass.and_then(|p| {
        let st = p.state.lock().unwrap();
        st.made?.reference.filter(|v| v.frame == frame).map(|_| st.stats)
    });
    let reason = if !requested { Some("not requested") }
        else if pt.is_none() { Some("requires path tracing, ray queries and a live traced view") }
        else if pass.is_none() { Some("real-time path tracer selected") }
        else if latest.is_none() { Some("no reference dispatch for this view") }
        else { None };
    serde_json::json!({
        "requested":requested, "compiled":pass.is_some(), "active":latest.is_some(), "reason":reason,
        "submitted_frames":pass.map(|p|p.stats().traced_frames),
        "stationary_run":latest.map(|s|s.reference_frames),
        "reset":latest.and_then(|s|s.reference_reset),
        "max_frames":pass.map(|p|p.config.max_frames_stationary),
        "max_bounces":pass.map(|p|p.config.max_bounces),
        "restir_gi":pass.is_some_and(|p|p.has_restir_gi),
        "specular":pass.is_some_and(|p|p.has_pt_specular),
        "scope":"Consecutive compatible native reference dispatches. Individual receivers can reject history."
    })
}

struct SpecTargets {
    moments: [wgpu::TextureView; 2],
    out_view: wgpu::TextureView,
    z_view: wgpu::TextureView,
    trace: [wgpu::BindGroup; 2],
    temporal: [wgpu::BindGroup; 2],
    atrous: [Vec<wgpu::BindGroup>; 2],
}

struct Targets {
    moments: [wgpu::TextureView; 2],
    alloc_half: (u32, u32),
    out_view: wgpu::TextureView,
    z_view: wgpu::TextureView,
    trace: [wgpu::BindGroup; 2],
    restir_temporal: Option<[wgpu::BindGroup; 2]>,
    restir_spatial: Option<[wgpu::BindGroup; 2]>,
    temporal: [wgpu::BindGroup; 2],
    atrous: [Vec<wgpu::BindGroup>; 2],
    spec: Option<SpecTargets>,
    bytes: u64,
}

struct State {
    frame: u32,
    made: Option<Cam>,
    targets: Option<Targets>,
    frame_bg: Option<(([wgpu::Texture; 5], Option<wgpu::Texture>), wgpu::BindGroup)>,
    stats: RtPathTraceStats,
}

/// Output of one path-tracing frame: diffuse GI view+depth, plus optional
/// unified multi-bounce specular view+depth when `--pt-specular` is active.
pub struct RtPathTraceOutput {
    pub gi: (wgpu::TextureView, wgpu::TextureView),
    pub spec: Option<(wgpu::TextureView, wgpu::TextureView)>,
}

/// The opt-in multi-bounce path tracing pass (created only with `--path-trace`
/// on a device supporting ray queries).
pub struct RtPathTrace {
    pub config: RtPathTraceConfig,
    has_sharc: bool,
    has_restir_gi: bool,
    binds_initial_reservoir: bool,
    has_pt_specular: bool,
    device: wgpu::Device,
    queue: wgpu::Queue,
    uni_buf: wgpu::Buffer,
    dummy_vel: wgpu::TextureView,
    step_bufs: Vec<wgpu::Buffer>,
    spec_step_bufs: Vec<wgpu::Buffer>,
    bgl_frame: wgpu::BindGroupLayout,
    bgl_trace: wgpu::BindGroupLayout,
    bgl_restir_temporal: Option<wgpu::BindGroupLayout>,
    bgl_restir_spatial: Option<wgpu::BindGroupLayout>,
    bgl_temporal: wgpu::BindGroupLayout,
    bgl_atrous: wgpu::BindGroupLayout,
    bgl_spec_trace: Option<wgpu::BindGroupLayout>,
    trace: wgpu::ComputePipeline,
    restir_temporal: Option<wgpu::ComputePipeline>,
    restir_spatial: Option<wgpu::ComputePipeline>,
    temporal: wgpu::ComputePipeline,
    atrous: wgpu::ComputePipeline,
    spec_trace: Option<wgpu::ComputePipeline>,
    spec_temporal: Option<wgpu::ComputePipeline>,
    spec_atrous: Option<wgpu::ComputePipeline>,
    state: Mutex<State>,
}

/// The pass's WGSL shader source (compiled with ray queries).
pub fn shader_source() -> String {
    let sf = crate::look::shader_features();
    let mut pass = String::from(crate::wgsl!("rt_path_trace.wgsl"));
    if sf.sharc {
        pass = format!("{}\n{}", crate::rt_sharc::sample_wgsl_at(3), pass);
    }
    crate::rt_scene::module_source(&pass)
}

fn target(device: &wgpu::Device, label: &str, size: (u32, u32), format: wgpu::TextureFormat) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

impl RtPathTrace {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, scene: &RtScene) -> Self {
        Self::new_with_sharc(device, queue, scene, None)
    }

    pub fn new_with_sharc(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &RtScene,
        sharc_bgl: Option<&wgpu::BindGroupLayout>,
    ) -> Self {
        let sf = crate::look::shader_features();
        let config = RtPathTraceConfig::from_env();
        let has_sharc = sf.sharc && sharc_bgl.is_some();
        let has_restir_gi = sf.restir_gi && !sf.pt_reference;
        let has_pt_specular = sf.pt_specular;

        let uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-path-trace"),
            size: std::mem::size_of::<RtPathTraceUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_vel = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("rt-pt-vel-dummy"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rg16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let passes = config.atrous.max(1);
        let step_bufs = (0..passes)
            .map(|k| {
                let step = if config.atrous == 0 { 0 } else { 1u32 << k };
                let last = (k + 1 == passes) as u32;
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rt-path-trace-step"),
                    contents: bytemuck::cast_slice(&[step, last, k, 0u32]),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            })
            .collect();

        let spec_passes = 3u32;
        let spec_step_bufs = (0..spec_passes)
            .map(|k| {
                let step = 1u32 << k;
                let last = (k + 1 == spec_passes) as u32;
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rt-path-trace-spec-step"),
                    contents: bytemuck::cast_slice(&[step, last, k, 0u32]),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            })
            .collect();

        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let ro_buf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let rw_buf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None };
        let tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let depth_tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let store = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 };

        let bgl_frame = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-path-trace-bgl-frame"),
            entries: &[e(0, ubuf), e(1, depth_tex), e(2, tex), e(3, tex), e(4, tex), e(5, tex), e(6, tex)],
        });
        let mut trace_entries = vec![e(4, store(RESULT_FORMAT)), e(5, store(G_FORMAT))];
        if sf.restir_gi {
            trace_entries.push(e(9, rw_buf));
        }
        let bgl_trace = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-path-trace-bgl-trace"),
            entries: &trace_entries,
        });
        let bgl_restir_temporal = has_restir_gi.then(|| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rt-path-trace-bgl-restir-temporal"),
                entries: &[e(1, tex), e(2, tex), e(9, rw_buf), e(10, ro_buf), e(11, ro_buf)],
            })
        });
        let bgl_restir_spatial = has_restir_gi.then(|| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rt-path-trace-bgl-restir-spatial"),
                entries: &[e(1, tex), e(4, store(RESULT_FORMAT)), e(10, ro_buf)],
            })
        });
        let bgl_temporal = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-path-trace-bgl-temporal"),
            entries: &[e(0, tex), e(1, tex), e(2, tex), e(3, tex), e(8, tex), e(4, store(RESULT_FORMAT)), e(5, store(MOMENTS_FORMAT))],
        });
        let bgl_atrous = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-path-trace-bgl-atrous"),
            entries: &[e(0, tex), e(1, tex), e(2, tex), e(4, store(RESULT_FORMAT)), e(6, store(Z_FORMAT)), e(7, ubuf)],
        });
        let bgl_spec_trace = has_pt_specular.then(|| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rt-path-trace-bgl-spec-trace"),
                entries: &[e(4, store(RESULT_FORMAT)), e(5, store(G_FORMAT))],
            })
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_path_trace.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let pipe = |label: &str, bgl: &wgpu::BindGroupLayout, with_sharc: bool| {
            let mut layouts: Vec<Option<&wgpu::BindGroupLayout>> = vec![Some(scene.bind_group_layout()), Some(&bgl_frame), Some(bgl)];
            if with_sharc {
                if let Some(sbgl) = sharc_bgl {
                    layouts.push(Some(sbgl));
                }
            }
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &layouts,
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(label),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let trace = pipe("pt_trace", &bgl_trace, has_sharc);
        let restir_temporal = bgl_restir_temporal.as_ref().map(|b| pipe("pt_gi_res_temporal", b, false));
        let restir_spatial = bgl_restir_spatial.as_ref().map(|b| pipe("pt_gi_res_spatial", b, false));
        let temporal = pipe("pt_temporal", &bgl_temporal, false);
        let atrous = pipe("pt_atrous", &bgl_atrous, false);
        let spec_trace = bgl_spec_trace.as_ref().map(|b| pipe("pt_spec_trace", b, has_sharc));
        let spec_temporal = has_pt_specular.then(|| pipe("pt_spec_temporal", &bgl_temporal, false));
        let spec_atrous = has_pt_specular.then(|| pipe("pt_spec_atrous", &bgl_atrous, false));

        Self {
            config,
            has_sharc,
            has_restir_gi,
            binds_initial_reservoir: sf.restir_gi,
            has_pt_specular,
            device: device.clone(),
            queue: queue.clone(),
            uni_buf,
            dummy_vel,
            step_bufs,
            spec_step_bufs,
            bgl_frame,
            bgl_trace,
            bgl_restir_temporal,
            bgl_restir_spatial,
            bgl_temporal,
            bgl_atrous,
            bgl_spec_trace,
            trace,
            restir_temporal,
            restir_spatial,
            temporal,
            atrous,
            spec_trace,
            spec_temporal,
            spec_atrous,
            state: Mutex::new(State { frame: 0, made: None, targets: None, frame_bg: None, stats: RtPathTraceStats::default() }),
        }
    }

    pub fn stats(&self) -> RtPathTraceStats {
        self.state.lock().unwrap().stats
    }

    pub fn has_pt_specular(&self) -> bool {
        self.has_pt_specular
    }

    /// Bytes of the half-resolution targets (once allocated).
    pub fn target_bytes(&self) -> u64 {
        self.state.lock().unwrap().targets.as_ref().map(|t| t.bytes).unwrap_or(0)
    }

    /// Describe the diffuse GI result for `RtComposite`.
    pub fn composite_input<'a>(&self, result: &'a wgpu::TextureView, z: &'a wgpu::TextureView) -> crate::rt_composite::RtResult<'a> {
        crate::rt_composite::RtResult {
            result,
            z,
            weight: self.config.weight,
            fade: (self.config.fade_start_m, self.config.fade_end_m),
            keep: 0.0,
            debug: self.config.debug,
        }
    }

    /// Describe the unified GGX specular PT result for `RtComposite`.
    /// Covers glossy roughnesses up to `0.62` and hands matte surfaces smoothly
    /// to the filtered hemisphere/SHaRC diffuse path (matching `RtReflect`).
    pub fn specular_composite_input<'a>(&self, result: &'a wgpu::TextureView, z: &'a wgpu::TextureView) -> crate::rt_composite::RtResult<'a> {
        crate::rt_composite::RtResult {
            result,
            z,
            weight: self.config.weight,
            fade: (self.config.fade_start_m, self.config.fade_end_m),
            keep: if self.config.pt_reference { 1.0 } else { 0.62 },
            debug: 0,
        }
    }

    fn make_targets(&self, alloc_half: (u32, u32)) -> Targets {
        let d = &self.device;
        let px = alloc_half.0 as u64 * alloc_half.1 as u64;
        let raw = target(d, "rt-pt-raw", alloc_half, RESULT_FORMAT);
        let gi_resampled = self.has_restir_gi.then(|| target(d, "rt-pt-gi-res", alloc_half, RESULT_FORMAT));
        let hist = [target(d, "rt-pt-hist-0", alloc_half, RESULT_FORMAT), target(d, "rt-pt-hist-1", alloc_half, RESULT_FORMAT)];
        let mom = [target(d, "rt-pt-mom-0", alloc_half, MOMENTS_FORMAT), target(d, "rt-pt-mom-1", alloc_half, MOMENTS_FORMAT)];
        let g = [target(d, "rt-pt-g-0", alloc_half, G_FORMAT), target(d, "rt-pt-g-1", alloc_half, G_FORMAT)];
        let ping = [target(d, "rt-pt-a-0", alloc_half, RESULT_FORMAT), target(d, "rt-pt-a-1", alloc_half, RESULT_FORMAT)];
        let z_view = target(d, "rt-pt-z", alloc_half, Z_FORMAT);

        fn tv(v: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
            wgpu::BindingResource::TextureView(v)
        }
        fn mk_bg(d: &wgpu::Device, label: &str, layout: &wgpu::BindGroupLayout, entries: &[(u32, wgpu::BindingResource<'_>)]) -> wgpu::BindGroup {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries.iter().map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() }).collect::<Vec<_>>(),
            })
        }

        let mut total_bytes = px * 108;
        let res_bufs = self.binds_initial_reservoir.then(|| {
            let sz = px.max(1) * GI_RESERVOIR_BYTES;
            total_bytes += sz * 3;
            let mk = |label| {
                d.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: sz,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            };
            (mk("rt-pt-gi-res-init"), [mk("rt-pt-gi-res-0"), mk("rt-pt-gi-res-1")])
        });

        let trace = std::array::from_fn(|p| {
            if let Some((r_init, _)) = &res_bufs {
                mk_bg(d, "rt-pt-trace", &self.bgl_trace, &[(4, tv(&raw)), (5, tv(&g[p])), (9, r_init.as_entire_binding())])
            } else {
                mk_bg(d, "rt-pt-trace", &self.bgl_trace, &[(4, tv(&raw)), (5, tv(&g[p]))])
            }
        });

        let (restir_temporal, restir_spatial) = if let (Some((r_init, r_hist)), Some(bgl_rt), Some(bgl_rs), Some(res_tex)) =
            (&res_bufs, &self.bgl_restir_temporal, &self.bgl_restir_spatial, &gi_resampled)
        {
            total_bytes += px * 8;
            let rt = std::array::from_fn(|p| {
                let prev = 1 - p;
                mk_bg(
                    d,
                    "rt-pt-restir-temporal",
                    bgl_rt,
                    &[
                        (1, tv(&g[p])),
                        (2, tv(&g[prev])),
                        (9, r_hist[p].as_entire_binding()),
                        (10, r_init.as_entire_binding()),
                        (11, r_hist[prev].as_entire_binding()),
                    ],
                )
            });
            let rs = std::array::from_fn(|p| {
                mk_bg(d, "rt-pt-restir-spatial", bgl_rs, &[(1, tv(&g[p])), (4, tv(res_tex)), (10, r_hist[p].as_entire_binding())])
            });
            (Some(rt), Some(rs))
        } else {
            (None, None)
        };

        let temporal_src = gi_resampled.as_ref().unwrap_or(&raw);
        let temporal = std::array::from_fn(|p| {
            let prev = 1 - p;
            mk_bg(
                d,
                "rt-pt-temporal",
                &self.bgl_temporal,
                &[(0, tv(temporal_src)), (1, tv(&g[p])), (2, tv(&g[prev])), (3, tv(&hist[prev])), (8, tv(&mom[prev])), (4, tv(&hist[p])), (5, tv(&mom[p]))],
            )
        });
        let passes = self.step_bufs.len();
        let atrous = std::array::from_fn(|p| {
            (0..passes)
                .map(|k| {
                    let src = if k == 0 { &hist[p] } else { &ping[(k - 1) & 1] };
                    let dst = &ping[k & 1];
                    mk_bg(
                        d,
                        "rt-pt-atrous",
                        &self.bgl_atrous,
                        &[(0, tv(src)), (1, tv(&g[p])), (2, tv(&mom[p])), (4, tv(dst)), (6, tv(&z_view)), (7, self.step_bufs[k].as_entire_binding())],
                    )
                })
                .collect()
        });
        let out_view = ping[(passes - 1) & 1].clone();

        let spec = self.bgl_spec_trace.as_ref().map(|bgl_st| {
            let s_raw = target(d, "rt-pt-spec-raw", alloc_half, RESULT_FORMAT);
            let s_hist = [target(d, "rt-pt-spec-hist-0", alloc_half, RESULT_FORMAT), target(d, "rt-pt-spec-hist-1", alloc_half, RESULT_FORMAT)];
            let s_mom = [target(d, "rt-pt-spec-mom-0", alloc_half, MOMENTS_FORMAT), target(d, "rt-pt-spec-mom-1", alloc_half, MOMENTS_FORMAT)];
            let s_g = [target(d, "rt-pt-spec-g-0", alloc_half, G_FORMAT), target(d, "rt-pt-spec-g-1", alloc_half, G_FORMAT)];
            let s_ping = [target(d, "rt-pt-spec-a-0", alloc_half, RESULT_FORMAT), target(d, "rt-pt-spec-a-1", alloc_half, RESULT_FORMAT)];
            let s_z = target(d, "rt-pt-spec-z", alloc_half, Z_FORMAT);
            let s_trace = std::array::from_fn(|p| mk_bg(d, "rt-pt-spec-trace", bgl_st, &[(4, tv(&s_raw)), (5, tv(&s_g[p]))]));
            let s_temporal = std::array::from_fn(|p| {
                let prev = 1 - p;
                mk_bg(
                    d,
                    "rt-pt-spec-temporal",
                    &self.bgl_temporal,
                    &[(0, tv(&s_raw)), (1, tv(&s_g[p])), (2, tv(&s_g[prev])), (3, tv(&s_hist[prev])), (8, tv(&s_mom[prev])), (4, tv(&s_hist[p])), (5, tv(&s_mom[p]))],
                )
            });
            let sp = self.spec_step_bufs.len();
            let s_atrous = std::array::from_fn(|p| {
                (0..sp)
                    .map(|k| {
                        let src = if k == 0 { &s_hist[p] } else { &s_ping[(k - 1) & 1] };
                        let dst = &s_ping[k & 1];
                        mk_bg(
                            d,
                            "rt-pt-spec-atrous",
                            &self.bgl_atrous,
                            &[(0, tv(src)), (1, tv(&s_g[p])), (2, tv(&s_mom[p])), (4, tv(dst)), (6, tv(&s_z)), (7, self.spec_step_bufs[k].as_entire_binding())],
                        )
                    })
                    .collect()
            });
            let s_bytes = px * 108;
            total_bytes += s_bytes;
            SpecTargets { moments: s_mom, out_view: s_ping[(sp - 1) & 1].clone(), z_view: s_z, trace: s_trace, temporal: s_temporal, atrous: s_atrous }
        });

        Targets { moments: mom, alloc_half, out_view, z_view, trace, restir_temporal, restir_spatial, temporal, atrous, spec, bytes: total_bytes }
    }

    /// Encode trace, optional ReSTIR GI, temporal accumulation, a-trous denoising,
    /// and optional unified multi-bounce GGX specular PT for this frame.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        scene: &RtScene,
        look: &crate::look::LookGpu,
        depth: &wgpu::TextureView,
        gb_n: &wgpu::TextureView,
        gb_b: &wgpu::TextureView,
        gb_c: &wgpu::TextureView,
        gb_d: &wgpu::TextureView,
        ts: lighting::Ts<'_>,
    ) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        self.encode_full(enc, scene, look, depth, gb_n, gb_b, gb_c, gb_d, None, None, None, ts).map(|o| o.gi)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_full(
        &self,
        enc: &mut wgpu::CommandEncoder,
        scene: &RtScene,
        look: &crate::look::LookGpu,
        depth: &wgpu::TextureView,
        gb_n: &wgpu::TextureView,
        gb_b: &wgpu::TextureView,
        gb_c: &wgpu::TextureView,
        gb_d: &wgpu::TextureView,
        velocity: Option<&wgpu::TextureView>,
        sharc_bg: Option<&wgpu::BindGroup>,
        active_size: Option<(u32, u32)>,
        ts: lighting::Ts<'_>,
    ) -> Option<RtPathTraceOutput> {
        let t0 = std::time::Instant::now();
        let camera = look.current_camera();
        let mut st = self.state.lock().unwrap();
        st.stats.frames += 1;
        let mut previous = st.made.take();
        let run = std::mem::take(&mut st.stats.reference_frames);
        st.stats.reference_reset = None;
        let Some((vp, eye, fwd, fov)) = camera else {
            lighting::empty_span(enc, ts, lighting::Q_RT_GI, "rt-pt (no camera)");
            if self.has_pt_specular {
                lighting::empty_span(enc, ts, lighting::Q_RT_REFLECT, "rt-pt-spec (no camera)");
            }
            return None;
        };
        if !scene.live() || (self.has_sharc && sharc_bg.is_none()) {
            lighting::empty_span(enc, ts, lighting::Q_RT_GI, "rt-pt (missing scene or cache)");
            if self.has_pt_specular {
                lighting::empty_span(enc, ts, lighting::Q_RT_REFLECT, "rt-pt-spec (missing scene or cache)");
            }
            return None;
        }
        let dt = depth.texture();
        let alloc_full = (dt.width().max(1), dt.height().max(1));
        let alloc_half = ((alloc_full.0 / 2).max(1), (alloc_full.1 / 2).max(1));
        let full = active_size.map_or(alloc_full, |(w, h)| (w.clamp(1, alloc_full.0), h.clamp(1, alloc_full.1)));
        let half = ((full.0 / 2).max(1), (full.1 / 2).max(1));
        if st.targets.as_ref().map(|t| t.alloc_half) != Some(alloc_half) {
            st.targets = Some(self.make_targets(alloc_half));
            previous = None;
        }
        let vel_view = velocity.unwrap_or(&self.dummy_vel);
        let key = ([depth, gb_n, gb_b, gb_c, gb_d].map(|v| v.texture().clone()), velocity.map(|v| v.texture().clone()));
        if st.frame_bg.as_ref().is_none_or(|(k, _)| *k != key) {
            let tv = |v| wgpu::BindingResource::TextureView(v);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt-path-trace-frame"),
                layout: &self.bgl_frame,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uni_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: tv(depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: tv(gb_n) },
                    wgpu::BindGroupEntry { binding: 3, resource: tv(gb_b) },
                    wgpu::BindGroupEntry { binding: 4, resource: tv(gb_c) },
                    wgpu::BindGroupEntry { binding: 5, resource: tv(gb_d) },
                    wgpu::BindGroupEntry { binding: 6, resource: tv(vel_view) },
                ],
            });
            st.frame_bg = Some((key, bg));
        }

        let reference = self.config.pt_reference.then(|| Reference {
            frame: look.sky.frame_index(),
            extent: full,
            fov,
            scene: scene.lumen_generation().1,
            lights: look.sky.options().lights,
            sky: crate::radiance_cache::LightingSnapshot::from_look(look, eye, false),
        });
        let current = Cam { vp, eye, fwd, half, reference };
        let mut prev = previous.filter(|p| crate::camera::history_continues(p.vp, p.eye, vp, eye));
        if reference.is_some() {
            st.stats.reference_reset = current.reference_reset(prev);
            if st.stats.reference_reset.is_some() {
                prev = None;
            }
            st.stats.reference_frames = if prev.is_some() { run + 1 } else { 1 };
        }
        let stationary = prev.is_some_and(|p| (p.eye - eye).length_squared() < 1e-8 && p.fwd.dot(fwd) > 0.999999);
        if stationary {
            st.stats.stationary_frames += 1;
        }
        let u = RtPathTraceUniform {
            cam: [eye.x, eye.y, eye.z, st.frame as f32],
            fwd: [fwd.x, fwd.y, fwd.z, self.config.reach_m],
            prev_vp: prev.map(|c| c.vp.to_cols_array_2d()).unwrap_or(Mat4::IDENTITY.to_cols_array_2d()),
            prev_cam: prev.map(|c| [c.eye.x, c.eye.y, c.eye.z, 1.0]).unwrap_or([0.0; 4]),
            prev_fwd: prev.map(|c| [c.fwd.x, c.fwd.y, c.fwd.z, if stationary { 1.0 } else { 0.0 }]).unwrap_or([0.0; 4]),
            params: [self.config.origin_m, self.config.origin_per_m, self.config.max_bounces as f32, self.config.max_frames_moving],
            limits: [self.config.fade_start_m, self.config.fade_end_m, self.config.clamp, self.config.max_frames_stationary],
            size: [half.0, half.1, full.0, full.1],
            prev_size: [prev.map_or(half.0, |c| c.half.0), prev.map_or(half.1, |c| c.half.1), alloc_half.0, alloc_half.1],
        };
        self.queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&u));

        let p = (st.frame & 1) as usize;
        let gx = half.0.div_ceil(8);
        let gy = half.1.div_ceil(8);
        let frame_bg = &st.frame_bg.as_ref().unwrap().1;
        let targets = st.targets.as_ref().unwrap();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rt-path-trace"),
                timestamp_writes: lighting::compute_writes(ts, lighting::Q_RT_GI),
            });
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, frame_bg, &[]);
            pass.set_pipeline(&self.trace);
            pass.set_bind_group(2, &targets.trace[p], &[]);
            if self.has_sharc {
                if let Some(sbg) = sharc_bg {
                    pass.set_bind_group(3, sbg, &[]);
                }
            }
            pass.dispatch_workgroups(gx, gy, 1);

            if let (Some(p_rt), Some(bg_rt), Some(p_rs), Some(bg_rs)) = (
                &self.restir_temporal,
                &targets.restir_temporal,
                &self.restir_spatial,
                &targets.restir_spatial,
            ) {
                pass.set_pipeline(p_rt);
                pass.set_bind_group(2, &bg_rt[p], &[]);
                pass.dispatch_workgroups(gx, gy, 1);

                pass.set_pipeline(p_rs);
                pass.set_bind_group(2, &bg_rs[p], &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }

            pass.set_pipeline(&self.temporal);
            pass.set_bind_group(2, &targets.temporal[p], &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(&self.atrous);
            for bg in &targets.atrous[p] {
                pass.set_bind_group(2, bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }

        let spec_out = if let (Some(sp_t), Some(sp_tmp), Some(sp_at), Some(st_tgt)) =
            (&self.spec_trace, &self.spec_temporal, &self.spec_atrous, &targets.spec)
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rt-path-trace-spec"),
                timestamp_writes: lighting::compute_writes(ts, lighting::Q_RT_REFLECT),
            });
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, frame_bg, &[]);
            pass.set_pipeline(sp_t);
            pass.set_bind_group(2, &st_tgt.trace[p], &[]);
            if self.has_sharc {
                if let Some(sbg) = sharc_bg {
                    pass.set_bind_group(3, sbg, &[]);
                }
            }
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(sp_tmp);
            pass.set_bind_group(2, &st_tgt.temporal[p], &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(sp_at);
            for bg in &st_tgt.atrous[p] {
                pass.set_bind_group(2, bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            Some((st_tgt.out_view.clone(), st_tgt.z_view.clone()))
        } else {
            None
        };

        let gi_out = (targets.out_view.clone(), targets.z_view.clone());
        st.frame = st.frame.wrapping_add(1);
        st.made = Some(current);
        st.stats.traced_frames += 1;
        if spec_out.is_some() {
            st.stats.spec_frames += 1;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        st.stats.encode_ms_sum += ms;
        st.stats.encode_ms_max = st.stats.encode_ms_max.max(ms);
        Some(RtPathTraceOutput { gi: gi_out, spec: spec_out })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_reference_resets_on_view_light_and_scene_changes_but_keeps_jitter() {
        let camera = crate::camera::Camera::new(Vec3::ZERO, 0., -0.3, 1.6);
        let first = Reference {
            frame: 10, extent: (640, 360), fov: camera.fov_y_deg.to_radians(),
            scene: (1, 2, 3), lights: true,
            sky: crate::radiance_cache::LightingSnapshot::new(Vec3::Y, [1.; 3], [0.5; 3], Vec3::ZERO, false),
        };
        let vp = camera.view_proj();
        let old = Cam { vp, eye: Vec3::ZERO, fwd: vp.row(3).truncate(), half: (320, 180), reference: Some(first) };
        let next = Reference { frame: 11, ..first };
        let current = Cam { reference: Some(next), ..old };
        let change = |c: Cam| c.reference_reset(Some(old));
        assert_eq!(change(current), None);
        let mut jitter = camera;
        jitter.jitter = [0.0004, -0.0003];
        assert_eq!(change(Cam { vp: jitter.view_proj(), ..current }), None);
        jitter.roll = 0.1;
        assert_eq!(change(Cam { vp: jitter.view_proj(), ..current }), Some("camera changed"));
        assert_eq!(change(Cam { eye: Vec3::X, ..current }), Some("camera changed"));
        for (key, reason) in [
            (Reference { frame: 12, ..next }, "skipped view"),
            (Reference { fov: first.fov + 0.1, ..next }, "camera changed"),
            (Reference { extent: (641, 360), ..next }, "viewport changed"),
            (Reference { lights: false, ..next }, "lighting changed"),
            (Reference { scene: (1, 2, 4), ..next }, "traced scene changed"),
        ] {
            assert_eq!(change(Cam { reference: Some(key), ..current }), Some(reason));
        }
        assert_eq!(current.reference_reset(None), Some("no prior reference"));
        assert_eq!(change(Cam { reference: None, ..current }), None);
    }

    #[test]
    fn path_trace_shader_validates_and_matches_uniform_size() {
        use crate::look::{ShaderFeatures, with_shader_features};
        for surface_lighting in [false, true] {
            for photoreal in [false, true] {
                let f = ShaderFeatures { surface_lighting, photoreal, rt_refine: photoreal, source_lighting: true, ..ShaderFeatures::ALL };
                validate(&with_shader_features(ShaderFeatures { source_lighting: false, ..f }, shader_source));
                let src = with_shader_features(f, shader_source);
                assert_eq!(src.contains("rt_sun_visible(hp_w, sky_dir"), surface_lighting);
                assert_eq!(src.contains("next_energy < 0.35"), !surface_lighting);
                validate(&src);
            }
        }
    }

    #[test]
    fn realtime_pt_shader_variants_validate() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let combos = [
            (true, false, false, false),
            (true, true, false, false),
            (true, true, true, false),
            (false, true, true, false),
            (true, false, true, true),
            (false, false, true, true),
        ];
        for (sharc, restir_gi, pt_specular, pt_reference) in combos {
            let f = ShaderFeatures {
                path_trace: true,
                sharc,
                restir_gi,
                pt_specular,
                pt_reference,
                ..ShaderFeatures::ALL
            };
            let src = with_shader_features(f, shader_source);
            assert_eq!(src.contains("sharc_query_jittered"), sharc && (!pt_reference || pt_specular));
            assert_eq!(src.contains("fn pt_gi_res_temporal"), restir_gi);
            assert_eq!(src.contains("fn pt_spec_trace"), pt_specular);
            validate(&src);
        }
    }

    fn validate(src: &str) {
        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtPathTrace")).expect("RtPathTrace");
        let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
        assert_eq!(span as usize, std::mem::size_of::<RtPathTraceUniform>());
    }
}
