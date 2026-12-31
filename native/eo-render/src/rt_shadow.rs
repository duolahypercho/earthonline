//! Primary hardware ray-traced sun shadows (`--rt-shadows`, Pillar 4A; opt-in,
//! off in every quality tier including `medium`): half-resolution solar-disc
//! trace (`0.5334 deg`) against the full traced scene (`rt_scene.rs`: buildings,
//! streets, vehicles, pedestrians, street props, and dappled tree canopies),
//! velocity- and blocker-aware temporal accumulation with tight 3x3 variance
//! clamping (zero moving-agent ghost trails), and 2x penumbra-scaled edge-aware
//! a-trous filtering (`rt_shadow.wgsl`).
//!
//! `rt_composite.rs` blends the filtered shadow onto the HDR buffer using the
//! exact energy-preserving delta `fade * gk.rgb * (vis_rt - gk.a)` from
//! `GSlot::K`, replacing raster CSM + screen-space contact shadows cleanly
//! inside `fade_start_m..fade_end_m` (140..180 m) without double-shadowing or
//! re-evaluating material albedos.

use crate::lighting;
use crate::rt_scene::{RtScene, wind::sun};
#[cfg(test)]
pub(crate) mod sun_fixture;
use glam::{Mat4, Vec3};
use std::sync::Mutex;
use wgpu::util::DeviceExt;

const RESULT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const Z_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const G_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const MOMENTS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Primary RT sun shadow tunables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtShadowConfig {
    /// Shadow ray reach (m).
    pub reach_m: f32,
    /// Ray origin normal offset: base (m) and per metre of view depth.
    pub origin_m: f32,
    pub origin_per_m: f32,
    /// Maximum frames averaged in temporal history (capped tighter for close blockers).
    pub max_frames: f32,
    /// View depth where RT shadows start fading back to raster CSM (m) and where they end (m).
    pub fade_start_m: f32,
    pub fade_end_m: f32,
    /// Physical solar disc angular diameter (degrees, 0.5334 deg).
    pub sun_diameter_deg: f32,
    /// Edge-aware a-trous filter passes (default 2: steps 1 and 2).
    pub atrous: u32,
    /// Weight against raster shadows (1.0 = full replacement inside fade_start_m).
    pub weight: f32,
    /// Debug view (`EO_RT_SHADOW_DEBUG`): 0 off, 1 vis_rt, 2 vis_csm, 3 diff, 4 blocker dist.
    pub debug: u32,
}

impl Default for RtShadowConfig {
    fn default() -> Self {
        Self {
            reach_m: 380.0,
            origin_m: 0.015,
            origin_per_m: 0.0018,
            max_frames: 8.0,
            fade_start_m: 140.0,
            fade_end_m: 180.0,
            sun_diameter_deg: eo_look::penumbra::SUN_DIAMETER_DEG as f32,
            atrous: 2,
            weight: 1.0,
            debug: 0,
        }
    }
}

impl RtShadowConfig {
    /// No cascade is defined in a remote tangent frame. Retain the normal
    /// caster reach and fade receivers within the cut's terrain support.
    pub(crate) fn for_view(self, regional: bool) -> Self {
        if !regional {
            return self;
        }
        Self {
            fade_start_m: 320.,
            fade_end_m: 384.,
            // Limit detached shadows on the outer, coarser terrain.
            origin_per_m: self.origin_per_m * 0.5,
            ..self
        }
    }

    /// (`--sun-footprint`) the traced answer out to where the scene holds the casters of this sun.
    pub(crate) fn for_footprint(self, scene_radius_m: f32, drop_radius_m: f32, sin_alt: f32) -> Self {
        let (fade_start_m, fade_end_m) = crate::sun_rule::traced_fade(scene_radius_m, sin_alt);
        Self { fade_start_m, fade_end_m, reach_m: drop_radius_m.max(self.reach_m), ..self }
    }

    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("EO_RT_SHADOW_DEBUG") {
            if let Ok(d) = v.parse::<u32>() {
                cfg.debug = d;
            }
        }
        cfg
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "reach_m": self.reach_m,
            "origin_m": self.origin_m,
            "origin_per_m": self.origin_per_m,
            "max_frames": self.max_frames,
            "fade_start_m": self.fade_start_m,
            "fade_end_m": self.fade_end_m,
            "sun_diameter_deg": self.sun_diameter_deg,
            "atrous": self.atrous,
            "weight": self.weight,
            "debug": self.debug,
        })
    }
}

/// Uniform matching `rt_shadow.wgsl::RtShad`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct RtShad {
    cam: [f32; 4],
    fwd: [f32; 4],
    prev_vp: [[f32; 4]; 4],
    prev_cam: [f32; 4],
    prev_fwd: [f32; 4],
    params: [f32; 4],
    limits: [f32; 4],
    size: [u32; 4],
    rule: [f32; 4],
}

/// Per-frame pass stats for bench JSON (`RtShadow::stats`).
#[derive(Clone, Copy, Debug, Default)]
pub struct RtShadowStats {
    pub frames: u64,
    pub traced_frames: u64,
    pub encode_ms_sum: f64,
    pub encode_ms_max: f64,
}

impl RtShadowStats {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "frames": self.frames,
            "traced_frames": self.traced_frames,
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
    hour: f64,
    prev_half: Option<(u32, u32)>,
}

struct MovingGoldViews {
    raw: wgpu::TextureView,
    refined: Option<wgpu::TextureView>,
    history: [wgpu::TextureView; 2],
    moments: [wgpu::TextureView; 2],
    geometry: [wgpu::TextureView; 2],
}

struct Edge {
    out: wgpu::TextureView,
    z: wgpu::TextureView,
    groups: [wgpu::BindGroup; 2],
}

struct Targets {
    full: Option<(u32, u32)>,
    edge: Option<Edge>,
    size: (u32, u32),
    out_view: wgpu::TextureView,
    z_view: wgpu::TextureView,
    trace: [wgpu::BindGroup; 2],
    /// (`--rt-contact`) the contact refinement's group (the trace's sample -> the refined one).
    refine: Option<wgpu::BindGroup>,
    temporal: [wgpu::BindGroup; 2],
    atrous: [Vec<wgpu::BindGroup>; 2],
    moving_gold: Option<MovingGoldViews>,
    bytes: u64,
}

struct State {
    /// (fade start, fade end, reach) of the last trace, for the composite.
    limits: Option<(f32, f32, f32)>,
    frame: u32,
    made: Option<Cam>,
    targets: Option<Targets>,
    frame_bg: Option<((wgpu::Texture, wgpu::Texture), wgpu::BindGroup)>,
    /// Active DRS sub-rectangle inside the full-size targets (`None` when DRS is off).
    active_size: Option<(u32, u32)>,
    stats: RtShadowStats,
}

/// Primary hardware RT sun shadow pass (created only with `--rt-shadows` on a ray-query device).
pub struct RtShadow {
    pub config: RtShadowConfig,
    device: wgpu::Device,
    queue: wgpu::Queue,
    uni_buf: wgpu::Buffer,
    step_bufs: Vec<wgpu::Buffer>,
    bgl_frame: wgpu::BindGroupLayout,
    bgl_trace: wgpu::BindGroupLayout,
    bgl_temporal: wgpu::BindGroupLayout,
    bgl_atrous: wgpu::BindGroupLayout,
    trace: wgpu::ComputePipeline,
    sun: Option<sun::Recorder>,
    temporal: wgpu::ComputePipeline,
    atrous: wgpu::ComputePipeline,
    edge: wgpu::ComputePipeline,
    /// (`--rt-contact`, `ShaderFeatures::rt_contact`) the contact refinement (rt_shadow.wgsl `rs_refine`) and its layout.
    refine: Option<(wgpu::BindGroupLayout, wgpu::ComputePipeline)>,
    state: Mutex<State>,
}

/// Full shader source (ray-query extension + look common + rt_scene + rt_shadow).
pub fn shader_source() -> String {
    crate::rt_scene::module_source(crate::wgsl!("rt_shadow.wgsl"))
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

// Match the checked GPU initialization in reload.rs. A recoverable
// validation/backend/allocation failure is confined to the optional trace
// candidate; the ordinary module and pipelines remain outside these scopes.
fn checked_sun_init<T>(device: &wgpu::Device, make: impl FnOnce() -> Result<T, &'static str>) -> Result<T, String> {
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = std::panic::catch_unwind(std::panic::AssertUnwindSafe(make));
    let errors = [
        pollster::block_on(validation.pop()),
        pollster::block_on(internal.pop()),
        pollster::block_on(oom.pop()),
    ];
    if let Some(error) = errors.into_iter().flatten().next() {
        return Err(error.to_string().chars().take(1400).collect());
    }
    value.map_err(|_| "primary sun witness initialization panicked".to_owned())?
        .map_err(str::to_owned)
}

impl RtShadow {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, scene: &RtScene) -> Self {
        Self::new_inner(device, queue, scene, sun::requested())
    }

    fn new_inner(device: &wgpu::Device, queue: &wgpu::Queue, scene: &RtScene, observe: bool) -> Self {
        Self::new_inner_with_observer_shader(device, queue, scene, observe, |source| source)
    }

    // The fixture can deliberately invalidate only the optional module.
    fn new_inner_with_observer_shader(device: &wgpu::Device, queue: &wgpu::Queue, scene: &RtScene,
        observe: bool, observer_shader: impl FnOnce(String) -> String,
    ) -> Self {
        let source = shader_source();
        let config = RtShadowConfig::from_env();
        let uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-shadow"),
            size: std::mem::size_of::<RtShad>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let passes = config.atrous.max(1);
        let step_bufs = (0..passes)
            .map(|k| {
                let step = if config.atrous == 0 { 0 } else { 1u32 << k };
                let last = (k + 1 == passes) as u32;
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rt-shadow-step"),
                    contents: bytemuck::cast_slice(&[step, last, k, 0u32]),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            })
            .collect();
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let depth_tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let store = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 };

        let bgl_frame = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-shadow-bgl-frame"),
            entries: &[e(0, ubuf), e(1, depth_tex), e(2, tex)],
        });
        let trace_slots = [
            e(4, store(RESULT_FORMAT)), e(5, store(G_FORMAT)),
            e(10, wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false, min_binding_size: wgpu::BufferSize::new(sun::BYTES),
            }),
        ];
        let trace_layout = |observed: bool| device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-shadow-bgl-trace"),
            entries: &trace_slots[..if observed { 3 } else { 2 }],
        });
        let bgl_temporal = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-shadow-bgl-temporal"),
            entries: &[
                e(0, tex),
                e(1, tex),
                e(2, tex),
                e(3, tex),
                e(8, tex),
                e(4, store(RESULT_FORMAT)),
                e(9, store(MOMENTS_FORMAT)),
            ],
        });
        let bgl_atrous = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-shadow-bgl-atrous"),
            entries: &[e(0, tex), e(1, tex), e(4, store(RESULT_FORMAT)), e(6, store(Z_FORMAT)), e(7, ubuf)],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_shadow.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.as_str().into()),
        });
        let pipe = |module: &wgpu::ShaderModule, label: &str, bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl_frame), Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module,
                entry_point: Some(label),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let candidate = if observe && !scene.regional {
            match checked_sun_init(device, || {
                let (sensor, instrumented) = sun::Recorder::candidate(scene, &source)?;
                let observed = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("rt_shadow_wind_witness.wgsl"),
                    source: wgpu::ShaderSource::Wgsl(observer_shader(instrumented).into()),
                });
                let layout = trace_layout(true);
                let trace = pipe(&observed, "rs_trace", &layout);
                // Verify the exact binding shape and formats now. The trace
                // pipeline and storage-size contract are independent of the
                // target extent; real targets will still be created normally.
                let a = target(device, "wind sun validation result", (1, 1), RESULT_FORMAT);
                let b = target(device, "wind sun validation receiver", (1, 1), G_FORMAT);
                let _bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wind sun validation bindings"), layout: &layout, entries: &[
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&a) },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&b) },
                        wgpu::BindGroupEntry { binding: 10, resource: sensor.buffer.as_entire_binding() },
                    ],
                });
                Ok((layout, trace, sensor))
            }) {
                Ok(candidate) => {
                    candidate.2.installed(scene);
                    Some(candidate)
                }
                Err(error) => {
                    sun::Recorder::initialization_failed(scene, error);
                    None
                }
            }
        } else { None };
        let (bgl_trace, trace, sun) = match candidate {
            Some((layout, trace, sensor)) => (layout, trace, Some(sensor)),
            None => {
                let layout = trace_layout(false);
                let trace = pipe(&module, "rs_trace", &layout);
                (layout, trace, None)
            }
        };
        let temporal = pipe(&module, "rs_temporal", &bgl_temporal);
        let atrous = pipe(&module, "rs_atrous", &bgl_atrous);
        let edge = pipe(&module, "rs_edge", &bgl_atrous);
        // (`--rt-contact`) only with its code compiled in: the pass as before without it.
        let refine = crate::look::shader_features().rt_contact.then(|| {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("rt-shadow-bgl-refine"),
                entries: &[e(0, tex), e(4, store(RESULT_FORMAT))],
            });
            let p = pipe(&module, "rs_refine", &bgl);
            (bgl, p)
        });
        Self {
            config,
            device: device.clone(),
            queue: queue.clone(),
            uni_buf,
            step_bufs,
            bgl_frame,
            bgl_trace,
            bgl_temporal,
            bgl_atrous,
            trace,
            sun,
            temporal,
            atrous,
            edge,
            refine,
            state: Mutex::new(State { limits: None, frame: 0, made: None, targets: None, frame_bg: None, active_size: None, stats: RtShadowStats::default() }),
        }
    }

    /// Set the active DRS render sub-rectangle (`None` when DRS is off or at full scale).
    /// Targets stay allocated at the full depth size (zero reallocation).
    pub fn set_active_size(&self, active: Option<(u32, u32)>) {
        self.state.lock().unwrap().active_size = active;
    }

    pub(crate) fn invalidate_region(&self) {
        // Distinct tangent frames may have the same local camera and hour.
        let mut state = self.state.lock().unwrap();
        state.made = None;
        self.retire_wind_observation();
    }

    /// A skipped trace has no current primary ray, even if its TLAS remains live.
    pub(crate) fn retire_wind_observation(&self) {
        if let Some(sun) = &self.sun { sun.invalidate(); }
    }

    /// (tests) The next frame is the first again: no history, and the first frame's ray seeds.
    #[cfg(test)]
    pub(crate) fn restart(&self) {
        let mut state = self.state.lock().unwrap();
        (state.frame, state.made) = (0, None);
        self.retire_wind_observation();
    }

    pub fn stats(&self) -> RtShadowStats {
        self.state.lock().unwrap().stats
    }

    /// Bytes of the half-resolution intermediate targets (once allocated).
    pub fn target_bytes(&self) -> u64 {
        self.state.lock().unwrap().targets.as_ref().map(|t| t.bytes).unwrap_or(0)
    }

    fn make_targets(&self, size: (u32, u32), full: Option<(u32, u32)>) -> Targets {
        let d = &self.device;
        let cur = target(d, "rt-shadow-sample", size, RESULT_FORMAT);
        let g = [target(d, "rt-shadow-g0", size, G_FORMAT), target(d, "rt-shadow-g1", size, G_FORMAT)];
        let hist = [target(d, "rt-shadow-hist0", size, RESULT_FORMAT), target(d, "rt-shadow-hist1", size, RESULT_FORMAT)];
        let mom = [target(d, "rt-shadow-moments0", size, MOMENTS_FORMAT), target(d, "rt-shadow-moments1", size, MOMENTS_FORMAT)];
        let ping = [target(d, "rt-shadow-a", size, RESULT_FORMAT), target(d, "rt-shadow-b", size, RESULT_FORMAT)];
        let out = target(d, "rt-shadow", size, RESULT_FORMAT);
        let z = target(d, "rt-shadow-z", size, Z_FORMAT);
        use wgpu::BindingResource::TextureView as T;
        let bg = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("rt-shadow-bg"), layout, entries })
        };
        let be = |binding: u32, resource| wgpu::BindGroupEntry { binding, resource };
        let trace = [0, 1].map(|p| match &self.sun {
            Some(sun) => bg(&self.bgl_trace, &[be(4, T(&cur)), be(5, T(&g[p])), be(10, sun.buffer.as_entire_binding())]),
            None => bg(&self.bgl_trace, &[be(4, T(&cur)), be(5, T(&g[p]))]),
        });
        // (`--rt-contact`) the refined sample, which the temporal stage reads in place of the trace's.
        let refined = self.refine.as_ref().map(|_| target(d, "rt-shadow-refined", size, RESULT_FORMAT));
        let refine = self.refine.as_ref().zip(refined.as_ref()).map(|((bgl, _), r)| bg(bgl, &[be(0, T(&cur)), be(4, T(r))]));
        let sample = refined.as_ref().unwrap_or(&cur);
        let temporal = [0, 1].map(|p| {
            bg(
                &self.bgl_temporal,
                &[
                    be(0, T(sample)),
                    be(1, T(&g[p])),
                    be(2, T(&g[1 - p])),
                    be(3, T(&hist[1 - p])),
                    be(8, T(&mom[1 - p])),
                    be(4, T(&hist[p])),
                    be(9, T(&mom[p])),
                ],
            )
        });
        let passes = self.step_bufs.len();
        let atrous = [0, 1].map(|p| {
            let mut src = &hist[p];
            let mut v = vec![];
            for k in 0..passes {
                let dst = if k + 1 == passes { &out } else { &ping[k % 2] };
                v.push(bg(
                    &self.bgl_atrous,
                    &[be(0, T(src)), be(1, T(&g[p])), be(4, T(dst)), be(6, T(&z)), be(7, self.step_bufs[k].as_entire_binding())],
                ));
                src = dst;
            }
            v
        });
        let edge = full.map(|s| {
            let e_out = target(d, "rt-shadow-full", s, RESULT_FORMAT);
            let e_z = target(d, "rt-shadow-full-z", s, Z_FORMAT);
            let groups = [0, 1].map(|p| {
                let slots = [(0, &out), (1, &g[p]), (4, &e_out), (6, &e_z)];
                let mut entries: Vec<_> = slots.iter().map(|&(binding, v)| wgpu::BindGroupEntry { binding, resource: T(v) }).collect();
                entries.push(wgpu::BindGroupEntry { binding: 7, resource: self.step_bufs[0].as_entire_binding() });
                bg(&self.bgl_atrous, &entries)
            });
            Edge { out: e_out, z: e_z, groups }
        });
        let px = size.0 as u64 * size.1 as u64;
        // cur(8) + g[2](32) + hist[2](16) + mom[2](16) + ping[2](16) + out(8) + z(4) = 100 B/half-px
        let bytes = px * (8 + 2 * 16 + 2 * 8 + 2 * 8 + 2 * 8 + 8 + 4 + if refined.is_some() { 8 } else { 0 });
        // These are handles to existing pass targets, not replacement or
        // additional texture allocations. Keep them only for the opt-in proof.
        let moving_gold = crate::light_samples::moving_gold_requested().then(|| MovingGoldViews {
            raw: cur, refined, history: hist, moments: mom, geometry: g,
        });
        let bytes = bytes + full.map_or(0, |s| s.0 as u64 * s.1 as u64 * 12);
        Targets { size, full, edge, out_view: out, z_view: z, trace, refine, temporal, atrous, moving_gold, bytes }
    }

    /// Encode trace, temporal accumulation, and 2x a-trous filtering at half
    /// resolution (`lighting::Q_RT_SHADOW`). Returns `(shadow_view, z_view)` for
    /// `RtComposite::encode_all`, or `None` when idle.
    pub fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        scene: &RtScene,
        look: &crate::look::LookGpu,
        depth: &wgpu::TextureView,
        gb_n: &wgpu::TextureView,
        ts: lighting::Ts<'_>,
    ) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        self.encode_with_samples(enc, scene, look, depth, gb_n, ts, None)
    }

    pub(crate) fn encode_with_samples(
        &self,
        enc: &mut wgpu::CommandEncoder,
        scene: &RtScene,
        look: &crate::look::LookGpu,
        depth: &wgpu::TextureView,
        gb_n: &wgpu::TextureView,
        ts: lighting::Ts<'_>,
        samples: Option<&crate::light_samples::Samples>,
    ) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        let t0 = std::time::Instant::now();
        let mut guard = self.state.lock().unwrap();
        let st: &mut State = &mut guard;
        st.stats.frames += 1;
        // Also invalidate the previous dispatch on night and idle returns.
        self.retire_wind_observation();
        let dt = depth.texture();
        let alloc_full = (dt.width(), dt.height());
        let usable = dt.sample_count() == 1
            && dt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
            && dt.format() == crate::DEPTH_FORMAT
            && gb_n.texture().width() == alloc_full.0
            && gb_n.texture().height() == alloc_full.1;
        if !look.sun_shadow_active() && self.config.debug == 0 {
            st.made = None;
            lighting::empty_span(enc, ts, lighting::Q_RT_SHADOW, "rt-shadow (night)");
            return None;
        }
        let Some((vp, eye, fwd, _)) = look.current_camera().filter(|_| usable && scene.live()) else {
            st.made = None;
            lighting::empty_span(enc, ts, lighting::Q_RT_SHADOW, "rt-shadow (idle)");
            return None;
        };
        let cfg = self.config.for_view(scene.regional);
        let alloc_half = ((alloc_full.0 / 2).max(1), (alloc_full.1 / 2).max(1));
        // (`--sun-footprint`, sun_rule.rs) a full-resolution answer, fixed rays, reach by the scene
        let sharp = crate::sun_rule::footprint_on();
        let full = sharp.then_some(alloc_full);
        let cfg = if sharp && !scene.regional { cfg.for_footprint(scene.config.scene_radius_m, scene.config.drop_radius_m, look.key_sine()) } else { cfg };
        st.limits = Some((cfg.fade_start_m, cfg.fade_end_m, cfg.reach_m));
        if st.targets.as_ref().map(|t| (t.size, t.full)) != Some((alloc_half, full)) {
            st.targets = Some(self.make_targets(alloc_half, full));
            st.made = None;
        }
        let size_full = st.active_size.map_or(alloc_full, |(w, h)| (w.clamp(1, alloc_full.0.max(1)), h.clamp(1, alloc_full.1.max(1))));
        let size = ((size_full.0 / 2).max(1), (size_full.1 / 2).max(1));
        let key = (dt.clone(), gb_n.texture().clone());
        if st.frame_bg.as_ref().is_none_or(|(k, _)| *k != key) {
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt-shadow-bg-frame"),
                layout: &self.bgl_frame,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uni_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(gb_n) },
                ],
            });
            st.frame_bg = Some((key, bg));
        }
        st.frame = st.frame.wrapping_add(1);
        let hour = look.time_of_day();
        // Drop history cleanly if time of day jumped (e.g. scrubbing or pose switch).
        let prev = st.made.filter(|p| (hour - p.hour).abs() <= 0.02 && crate::camera::history_continues(p.vp, p.eye, vp, eye));
        if prev.is_none() {
            crate::cache_log::history("shadow_history", st.made.is_some(), u64::from(size.0) * u64::from(size.1));
        }
        let tan_half = (0.5 * (cfg.sun_diameter_deg as f64).to_radians()).tan() as f32;
        let air = if sharp && crate::sun_rule::interior_daylight()
            && crate::room_air::on() && look.sky.god_rays_on()
            && look.in_interior_volume(eye.to_array())
            && (!crate::lumen_haze::wanted() || crate::lumen_haze::beams::wanted())
        {
            // Use the same clear aerosol as the near march. Its sun term is
            // replaced only on paths that end in the eye's room.
            let sigma = crate::lumen_haze::extinction()[0];
            if sigma > 0. {
                look.sky.traced_room_air(&self.queue);
            }
            sigma
        } else {
            0.0
        };
        let u = RtShad {
            cam: [eye.x, eye.y, eye.z, (st.frame % (1 << 23)) as f32],
            fwd: [fwd.x, fwd.y, fwd.z, cfg.reach_m],
            prev_vp: prev.map(|p| p.vp.to_cols_array_2d()).unwrap_or([[0.0; 4]; 4]),
            prev_cam: prev.map(|p| p.eye.extend(1.0).to_array()).unwrap_or([0.0; 4]),
            prev_fwd: prev
                .map(|p| {
                    let packed = p.prev_half.map_or(0.0, |(w, h)| (w.min(4095) + h.min(4095) * 4096) as f32);
                    p.fwd.extend(packed).to_array()
                })
                .unwrap_or([0.0; 4]),
            params: [cfg.origin_m, cfg.origin_per_m, tan_half, cfg.max_frames],
            limits: [cfg.fade_start_m, cfg.fade_end_m, cfg.weight, cfg.debug as f32],
            size: [size.0, size.1, size_full.0, size_full.1],
            rule: [u32::from(sharp) as f32, crate::sun_rule::SHARP_PX, air, 0.0],
        };
        self.queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&u));
        let p = (st.frame % 2) as usize;
        let t = st.targets.as_ref().unwrap();
        let ticket = self.sun.as_ref().and_then(|s| s.begin(scene, enc, u.size, u.cam, u.fwd, prev.is_some()));
        {
            let groups = (size.0.div_ceil(8), size.1.div_ceil(8));
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rt-shadow"),
                timestamp_writes: lighting::compute_writes(ts, lighting::Q_RT_SHADOW),
            });
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &st.frame_bg.as_ref().unwrap().1, &[]);
            pass.set_pipeline(&self.trace);
            pass.set_bind_group(2, &t.trace[p], &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
            if let (Some((_, refine)), Some(b)) = (&self.refine, &t.refine) {
                pass.set_pipeline(refine); // (`--rt-contact`) the contact refinement
                pass.set_bind_group(2, b, &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
            pass.set_pipeline(&self.temporal);
            pass.set_bind_group(2, &t.temporal[p], &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
            pass.set_pipeline(&self.atrous);
            for b in &t.atrous[p] {
                pass.set_bind_group(2, b, &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
            if let Some(edge) = &t.edge {
                pass.set_pipeline(&self.edge);
                pass.set_bind_group(2, &edge.groups[p], &[]);
                pass.dispatch_workgroups(size_full.0.div_ceil(8), size_full.1.div_ceil(8), 1);
            }
        }
        if let (Some(sensor), Some(ticket)) = (&self.sun, ticket) {
            sensor.finish(scene, enc, ticket);
        }
        // Current raw trace, contact refinement and temporal bank, after
        // successful dispatch. A-trous reads the bank but writes other
        // textures, so these are the actual original inputs. Never report
        // partially dispatched DRS allocations as full-rate camera evidence.
        if size_full == alloc_full
            && let Some(m) = samples.filter(|m| m.moving_gold_diagnostics())
            && let Some(v) = &t.moving_gold
        {
            m.record_sun(st.frame, prev.is_some(), self.refine.is_some() && t.refine.is_some());
            m.capture(enc, "sun_trace_raw", &v.raw);
            if let Some(refined) = &v.refined {
                m.capture(enc, "sun_contact", refined);
            }
            m.capture(enc, "sun_temporal", &v.history[p]);
            m.capture(enc, "sun_moments", &v.moments[p]);
            m.capture(enc, "sun_geometry", &v.geometry[p]);
        }
        let out = t.edge.as_ref().map_or_else(|| (t.out_view.clone(), t.z_view.clone()), |e| (e.out.clone(), e.z.clone()));
        st.made = Some(Cam { vp, eye, fwd, hour, prev_half: st.active_size.map(|_| size) });
        st.stats.traced_frames += 1;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        st.stats.encode_ms_sum += ms;
        st.stats.encode_ms_max = st.stats.encode_ms_max.max(ms);
        Some(out)
    }

    /// Composite input for `RtComposite::encode_all` (`keep` carries `reach_m` for the shadow pass).
    pub fn composite_input<'a>(&self, result: &'a wgpu::TextureView, z: &'a wgpu::TextureView) -> crate::rt_composite::RtResult<'a> {
        self.composite_input_for_view(result, z, false)
    }

    pub(crate) fn composite_input_for_view<'a>(&self, result: &'a wgpu::TextureView, z: &'a wgpu::TextureView, regional: bool) -> crate::rt_composite::RtResult<'a> {
        let mut c = self.config.for_view(regional);
        if let Some(limits) = self.state.lock().unwrap().limits {
            (c.fade_start_m, c.fade_end_m, c.reach_m) = limits;
        }
        crate::rt_composite::RtResult { result, z, weight: c.weight, fade: (c.fade_start_m, c.fade_end_m), keep: c.reach_m, debug: c.debug }
    }

    /// Current result views (tests).
    pub fn result_views(&self) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        self.state.lock().unwrap().targets.as_ref().map(|t| (t.out_view.clone(), t.z_view.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wgsl_functions(functions: &[(&str, &str)]) -> String {
        let mut src = String::new();
        for &(shader, name) in functions {
            let body = &shader[shader.find(&format!("fn {name}(")).unwrap()..];
            src.push_str(&body[..body.find("\n}").unwrap() + 2]);
            src.push('\n');
        }
        src
    }

    #[test]
    fn interior_daylight_gpu_shaft_respects_the_lit_path_and_room_boundary() {
        let mut src = wgsl_functions(&[(crate::wgsl!("rt_shadow.wgsl"), "rs_air")]);
        // A window lights only the interval [1, 3] metres in a four metre
        // room. Sum the strata covering one reconstruction kernel.
        src += r#"
struct Rs { cam: vec4f, fwd: vec4f, rule: vec4f }
struct Look { sun: vec3f }
struct Iv { seal_sky: f32, seal_sun: f32 }
var<private> look: Look;
var<private> rs: Rs;
var<private> shutter: f32;
fn rt_iv_eval(p: vec3f) -> Iv { return Iv(select(0., 1., p.x >= 0. && p.x < 4.01), shutter); }
fn rt_solar_transmission() -> f32 { return 1.; }
fn rt_sun_visibility_primary(p: vec3f, l: vec3f, bias: f32, reach: f32) -> vec3f {
    return vec3f(select(0., 1., p.x >= 1. && p.x <= 3.), 0., 0.);
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = 2u * (4u * id.y + id.x);
    look.sun.y = 1.;
    rs.rule.z = .001;
    let n = vec3f(-1., 0., 0.);
    let sun = vec3f(0., 1., 0.);
    let c = vec3f(4., 0., 0.);
    let open = rs_air(c, n, id.xy, sun);
    let short = rs_air(c * .2, n, id.xy, sun);
    let outside = rs_air(c * 2., n, id.xy, sun);
    shutter = 1.;
    let shut = rs_air(c, n, id.xy, sun);
    shutter = 0.;
    rs.cam.x = -1.;
    let street = rs_air(c, n, id.xy, sun);
    rs.cam.x = 0.;
    rs.rule.z = 0.;
    results[i] = vec4f(open, short, outside, shut);
    results[i+1u] = vec4f(street, rs_air(c, n, id.xy, sun), 0., 0.);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 4, 4) else { return };
        assert!(rows.iter().all(|r| r[1..].iter().all(|v| *v == 0.)));
        assert!((rows.iter().map(|r| r[0]).sum::<f32>() / 16. - 2.).abs() < 1e-5);
    }

    // Uniform sky and normal-incidence sunlight each supply unit radiance.
    // Check the transmitted energy, blockers, untagged hits and the room boundary.
    #[test]
    fn interior_daylight_gpu_cloth_conserves_energy() {
        let scene = crate::wgsl!("rt_scene.wgsl");
        let mut src = wgsl_functions(&[
            (scene, "rt_basis"), (scene, "rt_cosine"), (scene, "rt_cloth_daylight"),
        ]);
        src += r#"
const LK_PI = 3.14159265;
struct Camera { sun: vec3f, key_dir: vec4f, key: vec3f }
struct Iv { seal_sky: f32, seal_sun: f32 }
struct RtHit { n: vec3f, albedo: vec3f, cloth_ratio: f32 }
var<private> look: Camera;
var<private> inside: f32;
var<private> shutter: bool;
fn rt_iv_eval(p: vec3f) -> Iv { return Iv(inside, 0.); }
fn rt_solar_transmission() -> f32 { return 1.; }
fn rt_blocked(p: vec3f, d: vec3f, lo: f32, hi: f32) -> bool {
    return shutter || d.z <= 0. || p.z <= 0.;
}
fn rt_sun_visible(p: vec3f, d: vec3f, hi: f32) -> f32 {
    return select(1., 0., rt_blocked(p, d, 0., hi));
}
fn rt_sky_radiance(d: vec3f) -> vec3f { return vec3f(1.); }
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = 2u * (2u * id.y + id.x);
    inside = f32(id.x);
    shutter = id.y == 1u;
    look.sun.y = 1.;
    look.key_dir = vec4f(0., 0., 1., 1.);
    look.key = vec3f(LK_PI);
    var h = RtHit(vec3f(0., 0., -1.), vec3f(.37, .95, 0.), .20 / .37);
    results[i] = vec4f(rt_cloth_daylight(h, vec3f(0.), 10.), 0.);
    h.cloth_ratio = 0.;
    results[i+1u] = vec4f(rt_cloth_daylight(h, vec3f(0.), 10.), 0.);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 2, 2) else { return };
        for (i, row) in rows.iter().enumerate() {
            let mut expected = [0.; 8];
            if i == 1 {
                expected[0] = 0.40;
                expected[1] = 0.10;
            }
            assert!(row.iter().zip(expected).all(|(x, y)| (*x - y).abs() < 0.0001), "{i} {row:?}");
        }
    }

    #[test]
    fn regional_shadows_use_the_supported_cut_without_changing_city_fades() {
        let base = RtShadowConfig::default();
        let regional = base.for_view(true);
        assert_eq!(base.for_view(false), base);
        assert!(regional.fade_start_m > base.fade_end_m);
        assert!(regional.reach_m + regional.fade_end_m <= crate::planet::LIGHTING_REACH_M);
        assert!(regional.origin_per_m * regional.fade_end_m < 0.4);
    }

    #[test]
    fn regional_primary_rays_fit_even_with_grazing_and_glass_bias() {
        let sun = RtShadowConfig::default().for_view(true);
        let gi = crate::rt_gi::RtGiConfig::default();
        let refl = crate::rt_reflect::RtReflectConfig::default();
        let sun_bias = sun.origin_m + sun.origin_per_m * sun.fade_end_m + 0.015 * (1. + 0.01 * sun.fade_end_m);
        let gi_bias = gi.origin_m + gi.origin_per_m * gi.fade_end_m;
        let glass_bias = refl.origin_m.max(0.065) + refl.origin_per_m.max(0.0028) * refl.fade_end_m;
        for (end, reach, bias) in [
            (sun.fade_end_m, sun.reach_m, sun_bias),
            (gi.fade_end_m, gi.reach_m, gi_bias),
            (refl.fade_end_m, refl.reach_m, glass_bias),
        ] {
            assert!(end.min(sun.fade_end_m) + bias + reach <= crate::planet::LIGHTING_REACH_M);
        }
    }

    // Use all three production position reconstructions. Supply one synthetic
    // depth sample and an inverse projection with a non-unit homogeneous W.
    #[test]
    fn regional_receivers_gpu_follow_the_cut_and_keep_axial_depth() {
        let common = crate::wgsl!("look_common.wgsl");
        let composite = crate::wgsl!("rt_composite.wgsl");
        let mut src = wgsl_functions(&[
            (common, "lk_regional_view"), (common, "lk_smooth"), (common, "lk_rt_cut_end"),
            (common, "lk_rt_radius_squared"), (common, "lk_rt_receiver"),
            (composite, "rc_receiver_radius"), (composite, "rc_receiver_fade"),
            (crate::wgsl!("rt_shadow.wgsl"), "rs_pos"), (crate::wgsl!("rt_reflect.wgsl"), "rr_pos"),
            (crate::wgsl!("rt_gi.wgsl"), "rt_pos_from_depth"), (crate::wgsl!("rt_gi.wgsl"), "rt_pos"),
        ]);
        for target in ["rs_depth", "rt_depth", "rr_depth"] {
            src = src.replace(&format!("textureLoad({target}, p, 0)"), "0.25");
        }
        let city = RtShadowConfig::default();
        let cut = city.for_view(true);
        let gi = crate::rt_gi::RtGiConfig::default();
        let refl = crate::rt_reflect::RtReflectConfig::default();
        let limits = [
            (city.fade_start_m, city.fade_end_m), (cut.fade_start_m, cut.fade_end_m),
            (gi.fade_start_m, gi.fade_end_m), (refl.fade_start_m, refl.fade_end_m),
        ];
        for (name, (lo, hi)) in ["CITY", "CUT", "GI", "REFL"].into_iter().zip(limits) {
            src += &format!("const {name} = vec2f({lo:?}, {hi:?});\n");
        }
        // Eye XZ, camera-relative XZ. Views face along positive or negative X.
        let cases: [[f32; 4]; 12] = [
            [200., 0., 300., 0.], [0., 0., 300., -250.], [348., 0., -390., 0.],
            [-200., 0., -152., 0.], [0., 0., 352., 0.], [0., -200., 198., -64.],
            [200., 0., 142., 0.], [200., 0., 180., 0.], [200., 0., 183., 0.],
            [200., 0., 184., 0.], [348., 0., -348., 0.], [1200., -600., 80., 50.],
        ];
        let points = cases.map(|[x, z, dx, dz]| format!("vec4f({x:?}, {z:?}, {dx:?}, {dz:?})"));
        src += &format!("const CASES = array({});\n", points.join(", "));
        src += r#"
struct Camera { cam_pos: vec4f, lx: array<vec4f, 1>, inv_view_proj: mat4x4f }
struct PassData { size: vec4u, fade: vec2f, limits: vec2f }
var<private> look: Camera;
var<private> rs: PassData;
var<private> rt: PassData;
var<private> rr: PassData;
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {
    let regional = id.y == 1u;
    let c = CASES[id.x];
    look.lx[0].x = bitcast<f32>(select(0x3f800000u, 0x3f800100u, regional));
    look.cam_pos = vec4f(c.x, 812., c.y, 1.);
    look.inv_view_proj[3] = vec4f(c.z, 0., c.w, 1.) * .5;
    rs.size = vec4u(1u);
    rr.size = rs.size;
    rt.size = rs.size;
    rs.limits = select(CITY, CUT, regional);
    rt.fade = GI;
    rr.limits = REFL;
    let sun = rs_pos(vec2i(0));
    let vd = abs(sun.x);
    let r = rc_receiver_radius(sun.xyz);
    let i = 2u * (id.y * grid.x + id.x);
    results[i] = vec4f(sun.w, rt_pos(vec2i(0)).w, rr_pos(vec2i(0)).w, vd);
    results[i+1u] = vec4f(rc_receiver_fade(rs.limits, vd, r),
        rc_receiver_fade(GI, vd, r), rc_receiver_fade(REFL, vd, r), r);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, cases.len() as u32, 2) else { return };
        for (i, row) in rows.iter().enumerate() {
            let regional = i >= cases.len();
            let [x, z, dx, dz] = cases[i % cases.len()];
            let radius = if regional { (x + dx).hypot(z + dz) } else { 0. };
            assert_eq!(row[3], dx.abs());
            assert!((row[7] - radius).abs() < 0.001, "case {i}: {row:?}");
            for (j, (start, end)) in [limits[regional as usize], limits[2], limits[3]].into_iter().enumerate() {
                let radial_end = end.min(cut.fade_end_m);
                assert_eq!(row[j], if radius < radial_end { 0.25 } else { 0. }, "case {i}, pass {j}");
                let fade = |far: f32, d: f32| 1. - eo_look::math::smoothstep(start as f64, far as f64, d as f64) as f32;
                let expected = fade(end, dx.abs()).min(fade(radial_end, radius));
                assert!((row[j + 4] - expected).abs() < 1e-5, "case {i}, pass {j}: {row:?}, expected {expected}");
            }
        }
    }

    #[test]
    fn regional_secondary_gpu_traces_lighting_without_crossing_missing_geometry() {
        let scene = crate::wgsl!("rt_scene.wgsl");
        let mut src = wgsl_functions(&[
            (crate::wgsl!("look_common.wgsl"), "lk_regional_view"),
            (scene, "rt_secondary_reach"),
            (scene, "rt_secondary_hit_ex"),
        ]);
        // A blocker 269 m away sits one metre beyond the supported disk
        // when tracing from x=500. Also exercise the no-query rim case.
        src += r#"
struct Camera { lx: array<vec4f, 1> }
var<private> look: Camera;
struct RtHit { hit: bool, t: f32, n: vec3f, flags: u32 }
fn rt_hit_ex(o: vec3f, d: vec3f, near: f32, far: f32, back: bool, cutoff: f32) -> RtHit {
    let hit = near < 269. && far >= 269.;
    return RtHit(hit, min(269., far), vec3f(1., 0., 0.), select(1u, 2u, back && cutoff == 0.));
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    look.lx[0].x = bitcast<f32>(select(0x3f800000u, 0x3f800100u, id.y == 1u));
    let d = vec3f(1., 0., 0.);
    let o = vec3f(select(498., 500., id.x == 1u), 812., 0.);
    let h = rt_secondary_hit_ex(o, d, 0., 760., true, 0.);
    let rim = rt_secondary_hit_ex(vec3f(768., 812., 0.), d, .001, 760., false, 761.);
    let i = 2u * (2u * id.y + id.x);
    results[i] = vec4f(select(0., 1., h.hit), h.t, h.n.y, f32(h.flags));
    results[i+1u] = vec4f(select(0., 1., rim.hit), rim.t, rim.n.y, f32(rim.flags));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 2, 2) else { return };
        let supported = [1., 269., 0., 2., 1., 269., 0., 1.];
        assert_eq!(rows[0], supported);
        assert_eq!(rows[1], supported);
        assert_eq!(rows[2], [1., 269., 0., 2., 0., 0., 1., 0.]);
        let edge = [0., 268., 0., 2., 0., 0., 1., 0.];
        assert!(rows[3].iter().zip(edge).all(|(x, y)| (*x - y).abs() < 0.001), "{rows:?}");
    }

    #[test]
    fn regional_secondary_gpu_keeps_supported_blockers_and_raster_fallback() {
        let flags = crate::look::ShaderFeatures { source_lighting: true, ..crate::look::ShaderFeatures::NONE };
        let scene = crate::look::with_shader_features(flags, || crate::look::sf_select(crate::wgsl!("rt_scene.wgsl")));
        let mut src = wgsl_functions(&[
            (crate::wgsl!("look_common.wgsl"), "lk_regional_view"),
            (crate::wgsl!("look_light.wgsl"), "lk_full_reflection"),
            (&scene, "rt_secondary_reach"), (&scene, "rt_sun_visibility"),
        ]);
        // Replay the two pipeline specializations. Stand in for geometry
        // with one blocker immediately inside or outside the resident disk.
        src += r#"
struct Camera { lx: array<vec4f, 1> }
var<private> look: Camera;
var<private> LK_RT_OPAQUE_REFL: bool;
var<private> blocker: f32;
fn rt_key_segment(o: vec3f, d: vec3f, near: f32, far: f32, primary: bool) -> vec3f {
    if (near < blocker && blocker <= far) { return vec3f(0., blocker, 0.); }
    return vec3f(1., far, 0.);
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = 2u * (2u * id.y + id.x);
    look.lx[0].x = bitcast<f32>(select(0x3f800000u, 0x3f800100u, id.y == 1u));
    let o = vec3f(500., 812., 0.);
    let d = vec3f(1., 0., 0.);
    blocker = select(267., 269., id.x == 1u);
    let shade = rt_sun_visibility(o, d, .006, 760.);
    if (id.x == 0u) {
        results[i] = vec4f(shade, rt_secondary_reach(o, -d, 760.), rt_secondary_reach(o, d.yzx, 760.));
        results[i+1u] = vec4f(rt_secondary_reach(o, d.zxy, 760.),
            rt_secondary_reach(o, vec3f(.5, sqrt(.75), 0.), 760.),
            rt_secondary_reach(vec3f(767.9375, 0., 0.), d, 760.),
            rt_secondary_reach(vec3f(769., 0., 0.), -d, 760.));
    } else {
        results[i] = vec4f(shade, rt_secondary_reach(o, d, 220.), rt_secondary_reach(o, d, 440.));
        let p = vec3f(200., 812., 100.);
        let cold = lk_full_reflection(p, 100.);
        LK_RT_OPAQUE_REFL = true;
        results[i+1u] = select(vec4f(0.), vec4f(1.), vec4<bool>(
            cold, lk_full_reflection(p, 100.), lk_full_reflection(p, 310.), lk_full_reflection(o, 200.)));
    }
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 2, 2) else { return };
        let radius = crate::planet::LIGHTING_REACH_M;
        let reach = radius - 500.;
        let tangent = (radius * radius - 500. * 500.).sqrt();
        let expected = [
            [0., 267., 760., 760., 760., 760., 760., 760.],
            [0., 269., 220., 440., 1., 1., 0., 1.],
            [0., 267., 760., tangent, 760., 2. * reach, 0.0625, 0.],
            [1., reach, 220., reach, 0., 1., 0., 0.],
        ];
        for (row, want) in rows.into_iter().zip(expected) {
            assert!(row.iter().zip(want).all(|(x, y)| (*x - y).abs() < 0.001), "{row:?} expected {want:?}");
        }
    }

    #[test]
    fn the_uniform_matches_its_wgsl_struct() {
        let src = shader_source();
        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtShad")).expect("RtShad");
        let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
        assert_eq!(span as usize, std::mem::size_of::<RtShad>());
    }

    #[test]
    fn the_config_reads_its_defaults() {
        let c = RtShadowConfig::default();
        let s = crate::rt_scene::RtSceneConfig::default();
        assert!(c.fade_start_m < c.fade_end_m && c.fade_end_m <= s.scene_radius_m);
        assert!(c.reach_m <= s.scene_radius_m);
        assert!((c.sun_diameter_deg - 0.5334).abs() < 1e-4);
        assert_eq!(c.atrous, 2);
        assert!(c.max_frames >= 4.0 && c.max_frames <= 16.0);
    }

    #[test]
    fn shadow_map_hold_gpu_needs_distinct_far_and_near_support_without_retaining_stale_casters() {
        // Exercise the selected temporal stage with deterministic ray and
        // reprojection samples. Keep the temporal math and both outputs.
        let features = crate::look::ShaderFeatures {
            rt_shadows: true, rt_map_hold: true, rt_contact: true, ..crate::look::ShaderFeatures::NONE
        };
        let pass = crate::look::with_shader_features(features, shader_source);
        // Compile the unmodified rollback recurrence beside the opt-in one.
        let off = crate::look::with_shader_features(
            crate::look::ShaderFeatures { rt_map_hold: false, ..features }, shader_source,
        );
        let rollback = wgsl_functions(&[(&off, "rs_temporal")]).replace("fn rs_temporal(", "fn rs_rollback(");
        let mut src = (wgsl_functions(&[(&pass, "rs_far_vote"), (&pass, "rs_temporal")]) + &rollback)
            .replace("@builtin(global_invocation_id) ", "")
            .replace("textureLoad(", "sample_input(")
            .replace("textureStore(", "save_value(");
        src.push_str(r#"
struct Scene {
    size: vec4u, fwd: vec4f, cam: vec4f, prev_cam: vec4f,
    prev_fwd: vec4f, prev_vp: mat4x4f, params: vec4f,
}
var<private> rs: Scene;
var<private> mode: u32;
var<private> anchor: vec2i;
var<private> value: vec4f;
var<private> moments: vec4f;
var<private> previous: vec4f;
var<private> previous_moments: vec4f;
var<private> returned: bool;
const rs_in_a = 0u;
const rs_in_b = 1u;
const rs_in_c = 2u;
const rs_in_d = 3u;
const rs_in_e = 4u;
const rs_out_a = 5u;
const rs_out_m = 6u;
var<private> rollback: bool;
fn lk_regional_view() -> bool { return mode == 4u || mode == 12u || mode == 28u; }
fn rs_pos(p: vec2i) -> vec4f { return vec4f(0., 0., 2., 1.); }
fn save_value(i: u32, q: vec2i, z: vec4f) {
    if (i == rs_out_a) { value = z; } else { moments = z; }
}
fn sample_input(i: u32, q: vec2i, mip: i32) -> vec4f {
    let second = all(q == anchor + vec2i(0, 1));
    if (i == rs_in_b || i == rs_in_c) {
        return vec4f(0., 0., 1., select(2., 8., second && (mode == 6u || mode == 29u)));
    }
    if (mode >= 18u) {
        // Fractional reprojection in 20 mixes a far hit and an old local
        // contact. 21 uses the measured 3x3 distances at SoMa (509,897)
        // and a synthetic compatible history, not a recovered previous ray.
        let prior_crown = select(0., 1., mode == 25u);
        if (i == rs_in_d || i == rs_in_e) {
            var old = select(152., 92., mode == 19u);
            var v = 0.0438232421875;
            if (mode == 20u) {
                old = select(152., 2., q.x > anchor.x);
                v = select(2.*v, 0., q.x > anchor.x);
            }
            if (mode == 32u) { old = 8.; }
            if (mode == 33u) { old = 361.; }
            if (mode == 34u) { old = 380.; v = 1.; }
            if (i == rs_in_d) { return vec4f(v, old, v*(1.-v), prior_crown); }
            return vec4f(3., v, v, select(prior_crown, old, rollback));
        }
        var d = select(2., 3., mode == 22u);
        let offset = q - anchor;
        if (mode == 21u && all(abs(offset) <= vec2i(1))) {
            let metres = array<f32, 9>(2.166015625, 2.158203125, 2.173828125,
                2.15625, 2.15234375, 2.154296875, 2.138671875, 2.1484375, 2.140625);
            d = metres[4 + offset.x + 3 * offset.y];
        }
        if (second && mode == 26u) { d = 3.125; }
        if (second && mode == 31u) { d = 0.; }
        if (mode == 35u) { d = 152.; }
        let v = select(0., .25, second && mode == 23u);
        // A mixed refined quad can carry a distant vote even though its
        // nearest blocker is close and all its subrays were occluded.
        let vote = rs_far_vote(v, select(d, 152., second && mode == 27u));
        return vec4f(v, d, select(vote, 0., rollback), select(0., 1., second && mode == 24u));
    }
    if (returned) {
        if (i == rs_in_d) { return previous; }
        if (i == rs_in_e) { return previous_moments; }
        if (mode == 15u) { return vec4f(0., 2., 0., 0.); }
        if (mode == 16u) { return vec4f(1., 380., 0., 0.); }
        return vec4f(0., 0., 0., 0.);
    }
    if (i == rs_in_d) {
        // Same receiver, a different blocker. The last frame was under
        // a moving contact or midway through its distance handoff.
        if (mode >= 10u) {
            return vec4f(.2, select(2., 92., mode == 11u), 0., 0.);
        }
        return vec4f(0., 2., 0., 0.35);
    }
    if (i == rs_in_e) { return vec4f(3., 0., 0., select(0., 1., mode == 9u)); }
    if (mode >= 10u) {
        // Current solar-disc rays alternate between a far building and
        // misses. In cases 13 and 14 there is one actual hit or none.
        let hit = ((mode < 13u || mode >= 15u) && q.x != 1) || (mode == 13u && all(q == anchor));
        let distance = select(rs.fwd.w, select(152., 300., mode >= 15u), hit);
        let vis = select(1., 0., hit);
        return vec4f(vis, distance, rs_far_vote(vis, distance), 0.);
    }
    var distance = 2.;
    if (mode == 2u || (mode < 7u && (all(q == anchor) || (second && mode != 1u && mode != 3u)))) {
        distance = 160.;
    }
    let vis = select(0., 1., mode == 5u && second);
    return vec4f(vis, distance, rs_far_vote(vis, distance), select(0.,1.,mode==8u));
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) gid: vec3u) {
    mode = gid.x;
    rollback = gid.y != 0u;
    anchor = select(vec2i(2),vec2i(0),mode==3u || mode==30u);
    rs.size = vec4u(5u, 5u, 10u, 10u);
    rs.fwd.w = 380.;
    rs.prev_cam.w = select(0.,1.,mode >= 7u);
    rs.prev_vp[3].w = 1.;
    if (mode == 20u) { rs.prev_vp[3].x = 0.2; }
    rs.prev_fwd.z = 1.;
    rs.params.w = 8.;
    let invocation = vec3u(vec2u(anchor), 0u);
    if (rollback) { rs_rollback(invocation); } else { rs_temporal(invocation); }
    if (!rollback && mode >= 15u && mode <= 17u) {
        // Feed the first temporal output back unmodified. The contact
        // returns over a 300 m high-rise in the very next presentation.
        previous = value;
        previous_moments = moments;
        returned = true;
        rs_temporal(vec3u(vec2u(anchor), 0u));
    }
    let slot = 2u * mode + gid.y * (arrayLength(&results) / 2u);
    results[slot] = value;
    results[slot+1u] = moments;
}
"#);
        let Some(samples) = crate::metal_energy_tests::read_grid(src, 36, 2) else { return };
        let (rows, off) = samples.split_at(36);
        assert!((0.34..=0.35).contains(&rows[0][3]));
        assert_eq!(rows[0][7], 0., "far evidence must not masquerade as crown history");
        for i in 1..=7 {
            // One far, all far, one repeated at border, regional, miss,
            // discontinuity, and prior-frame far evidence with none now.
            assert_eq!(rows[i][3], 0., "case {i}: {:?}", rows[i]);
            assert_eq!(rows[i][7], 0.);
        }
        assert!(rows[7][4] > 1., "must have consumed history");
        assert_eq!((rows[8][3], rows[8][7]), (1., 1.));
        assert!((0.54..=0.56).contains(&rows[9][3]));
        assert_eq!(rows[9][7], rows[9][3], "true crown history still decays");
        for i in 10..=11 {
            let r = rows[i];
            assert!(r[0] > 0. && r[0] < 1., "keep the traced penumbra: {r:?}");
            assert!(r[1] >= 130., "a departed caster changed the handoff: {r:?}");
            assert!((0.34..=0.35).contains(&r[3]), "lost far support through the filter: {r:?}");
            assert_eq!(r[7], 0., "overlap became persistent canopy coverage");
        }
        for i in 12..=14 {
            assert_eq!(rows[i][3], 0., "regional, one ray and misses cannot vote: {i}");
        }
        assert_eq!(rows[15][1], 2., "a new contact must own its physical penumbra");
        assert!(rows[15][0] < 0.1, "a new opaque contact inherited sunlight");
        assert!(rows[16][1] >= 130., "an open ray became a contact");
        assert_ne!(rows[17][1], 0., "backfacing zero distance cannot assert contact");
        for r in &rows[15..18] {
            assert_eq!(r[3], 0., "stale far support leaked into the next frame");
            assert_eq!(r[7], 0., "overlap leaked into crown history");
        }

        // All nine current texels are blocked and close. The rollback
        // uses two-frame history: half the prior visibility, half each
        // distance. Check that this really is the old failure first.
        for (i, old, near) in [
            (18, 152., 2.), (19, 92., 2.), (20, 77., 2.),
            (21, 152., 2.15234375), (22, 152., 3.),
        ] {
            let r = off[i];
            assert!((r[0] - 0.02191162109375).abs() < 1e-6, "rollback {i}: {r:?}");
            assert!((r[1] - (old + near) * 0.5).abs() < 1e-5, "rollback {i}: {r:?}");
            assert_eq!((r[4], r[7]), (2., r[1]));
            assert_eq!(rows[i], [0., near, 0., 0., 1., 0., 0., 0.], "new contact {i}");
        }
        // One partial neighbor, current/prior crown, longer blocker,
        // far subray, regional, missing depth support, clamped duplicate,
        // back face, short history, reach limit, miss and all-far control.
        for i in 23..36 {
            let (r, b) = (rows[i], off[i]);
            assert!(r[4] > 1., "unexpected reset {i}: {r:?}");
            for j in 0..7 {
                if i == 33 && j == 1 {
                    // Existing far-to-near distance handoff still applies.
                    assert_eq!(r[1], 2.);
                } else {
                    assert!((r[j] - b[j]).abs() < 1e-5, "control {i}: {r:?} vs {b:?}");
                }
            }
            assert_eq!(r[7], r[3], "unexpected crown evidence in control {i}");
        }
        assert_eq!(rows[24][3], 1.);
        assert!(rows[25][3] > 0.);
        assert!(rows[35][0] > 0. && rows[35][1] >= 130.);
    }

    #[test]
    fn shadow_shader_validates_across_feature_variants() {
        for rt_map_hold in [false, true] {
            for (rt_contact, rt_refine) in [(false, false), (false, true), (true, false), (true, true)] {
                for interior_pbr in [false, true] {
                    for glass_rt in [false, true] {
                        let f = crate::look::ShaderFeatures {
                            rt_shadows: true,
                            rt_map_hold,
                            rt_contact,
                            rt_reflect: glass_rt,
                            glass_rt,
                            rt_refine,
                            supermarket: interior_pbr,
                            interior_pbr,
                            unified_reflect: glass_rt,
                            ..crate::look::ShaderFeatures::NONE
                        };
                        let src = crate::look::with_shader_features(f, shader_source);
                        assert!(src.contains("fn rs_trace(") && src.contains("fn rs_temporal(") && src.contains("fn rs_atrous("));
                        assert!(src.contains("rt_sun_visibility_primary("));
                        let m = wgpu::naga::front::wgsl::parse_str(&src)
                            .unwrap_or_else(|e| panic!("rt_contact={rt_contact} rt_refine={rt_refine} interior_pbr={interior_pbr} glass_rt={glass_rt}: {}", e.emit_to_string(&src)));
                        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                            .validate(&m)
                            .unwrap_or_else(|e| panic!("rt_contact={rt_contact} rt_refine={rt_refine} interior_pbr={interior_pbr} glass_rt={glass_rt}: {e:?}"));
                        for ep in ["rs_trace", "rs_temporal", "rs_atrous", "rs_edge"] {
                            assert!(m.entry_points.iter().any(|e| e.name == ep), "missing entry point {ep}");
                        }
                        // (`--rt-contact`) the contact refinement only with its code compiled in
                        assert_eq!(m.entry_points.iter().any(|e| e.name == "rs_refine"), rt_contact);
                        assert_eq!(src.contains("// (`--rt-contact`)"), rt_contact);
                    }
                }
        }
        }
    }
}
