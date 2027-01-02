//! NVIDIA ReSTIR DI (Bitterli et al. 2020 / RTXDI) Spatiotemporal Reservoir
//! Resampling for Direct Illumination (`--restir-di` / `--realtime-pt`).
//!
//! Skips unshadowed clustered direct local lights inside ReSTIR DI's coverage
//! directly in `look_light.wgsl` (eliminating `GSlot::L` MRT overhead) and
//! computes hardware ray-traced, physically shadowed direct lighting over all
//! active scene lights (`rt_local_lights` + `rt_int.lights`: streetlamps, shop
//! windows, neon signs, moving vehicle headlights/taillights, and interior
//! fixtures), recovering `f0` from `GSlot::D`.
//!
//! Stages (all inside one compute pass timed under `lighting::Q_RT_RESTIR_DI`):
//! 1. `di_initial`:        exact per-froxel cluster RIS (`sky_clusters`, <= 32
//!                         lights/froxel + interior fixtures) + 1 hardware
//!                         visibility ray (instant `DI_NONE` early-out on unlit
//!                         daytime / roof texels)
//! 2. `di_temporal`:       static-world reprojected temporal combine + tag check
//!                         + 9-tap dilated dynamic agent reactive clamping
//! 3. `di_spatial_shade`:  4-neighbor unbiased pairwise-MIS spatial reuse + 1
//!                         area-jittered shadow ray + diffuse+GGX BRDF shading
//! 4. `di_rad_temporal`:   NRD-style temporal radiance accumulation + moments
//! 5. `di_atrous`:         2-pass variance-guided edge-stopping penumbra filter

use crate::lighting;
use crate::rt_scene::RtScene;
use glam::{Mat4, Vec3};
use std::sync::Mutex;
use wgpu::util::DeviceExt;

const RESULT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const Z_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const G_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const DI_RESERVOIR_BYTES: u64 = 16;

/// ReSTIR DI tunables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtRestirDiConfig {
    pub reach_m: f32,
    pub origin_m: f32,
    pub origin_per_m: f32,
    /// Maximum temporal reservoir history cap (in frames).
    pub max_temporal_frames: f32,
    /// Spatial reuse search radius in half-resolution pixels.
    pub spatial_radius_px: f32,
    /// View-depth fade start and end (m) back to raster clustered lights.
    pub fade_start_m: f32,
    pub fade_end_m: f32,
    /// Exposure-scaled firefly luminance clamp.
    pub clamp: f32,
    /// Edge-aware penumbra a-trous filter passes (0..=2).
    pub atrous: u32,
    /// Composite blend weight (1.0 = full replacement).
    pub weight: f32,
    /// Unbiased reference mode (disables spatial reuse & firefly clamp).
    pub reference: bool,
    /// Debug visualization (0 off, 1 ReSTIR DI alone).
    pub debug: u32,
}

impl Default for RtRestirDiConfig {
    fn default() -> Self {
        Self {
            reach_m: 160.0,
            origin_m: 0.018,
            origin_per_m: 0.002,
            max_temporal_frames: 20.0,
            spatial_radius_px: 14.0,
            fade_start_m: 140.0,
            fade_end_m: 200.0,
            clamp: 24.0,
            atrous: 2,
            weight: 1.0,
            reference: false,
            debug: 0,
        }
    }
}

impl RtRestirDiConfig {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "reach_m": self.reach_m,
            "max_temporal_frames": self.max_temporal_frames,
            "spatial_radius_px": self.spatial_radius_px,
            "fade_start_m": self.fade_start_m,
            "fade_end_m": self.fade_end_m,
            "atrous": self.atrous,
            "weight": self.weight,
            "reference": self.reference,
            "debug": self.debug,
        })
    }
}

/// Uniform matching `rt_restir_di.wgsl::RtRestirDi` (256 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct RtRestirDiUniform {
    cam: [f32; 4],
    fwd: [f32; 4],
    prev_vp: [[f32; 4]; 4],
    prev_cam: [f32; 4],
    prev_fwd: [f32; 4],
    params: [f32; 4],
    limits: [f32; 4],
    size: [u32; 4],
    prev_size: [u32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cluster: [f32; 4],
    cl_grid: [u32; 4],
}

/// Per-run ReSTIR DI telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct RtRestirDiStats {
    pub frames: u64,
    pub traced_frames: u64,
    pub encode_ms_sum: f64,
    pub encode_ms_max: f64,
}

impl RtRestirDiStats {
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
    half: (u32, u32),
}

struct Targets {
    alloc_half: (u32, u32),
    out_view: wgpu::TextureView,
    z_view: wgpu::TextureView,
    init_bg: [wgpu::BindGroup; 2],
    temporal_bg: [wgpu::BindGroup; 2],
    spatial_bg: [wgpu::BindGroup; 2],
    rad_temporal_bg: [wgpu::BindGroup; 2],
    atrous_bg: [Vec<wgpu::BindGroup>; 2],
    bytes: u64,
}

struct State {
    frame: u32,
    made: Option<Cam>,
    targets: Option<Targets>,
    frame_bg: Option<((wgpu::Texture, wgpu::Texture, Option<wgpu::Texture>), wgpu::BindGroup)>,
    stats: RtRestirDiStats,
}

/// Hardware ray-traced ReSTIR DI pass (`--restir-di` / `--realtime-pt`).
pub struct RtRestirDi {
    pub config: RtRestirDiConfig,
    device: wgpu::Device,
    queue: wgpu::Queue,
    uni_buf: wgpu::Buffer,
    dummy_vel: wgpu::TextureView,
    step_bufs: Vec<wgpu::Buffer>,
    bgl_frame: wgpu::BindGroupLayout,
    bgl_init: wgpu::BindGroupLayout,
    bgl_temporal: wgpu::BindGroupLayout,
    bgl_spatial: wgpu::BindGroupLayout,
    bgl_rad_temporal: wgpu::BindGroupLayout,
    bgl_atrous: wgpu::BindGroupLayout,
    init_pipe: wgpu::ComputePipeline,
    temporal_pipe: wgpu::ComputePipeline,
    spatial_pipe: wgpu::ComputePipeline,
    rad_temporal_pipe: wgpu::ComputePipeline,
    atrous_pipe: wgpu::ComputePipeline,
    state: Mutex<State>,
}

/// WGSL shader source for `rt_restir_di.wgsl` composed via `rt_scene::module_source`.
pub fn shader_source() -> String {
    crate::rt_scene::module_source(crate::wgsl!("rt_restir_di.wgsl"))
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

impl RtRestirDi {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, scene: &RtScene, reference: bool) -> Self {
        let mut config = RtRestirDiConfig::default();
        config.reference = reference;

        let uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-restir-di-uni"),
            size: std::mem::size_of::<RtRestirDiUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_vel = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("rt-restir-di-vel-dummy"),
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
                    label: Some("rt-restir-di-step"),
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
            label: Some("rt-restir-di-bgl-frame"),
            entries: &[
                e(0, ubuf),
                e(1, depth_tex),
                e(2, tex),
                e(3, tex),
                e(4, tex),
                e(5, tex),
                e(6, tex),
                e(7, ro_buf),
                e(8, ro_buf),
                e(9, ro_buf),
            ],
        });
        let bgl_init = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-restir-di-bgl-init"),
            entries: &[e(6, rw_buf), e(9, store(G_FORMAT))],
        });
        let bgl_temporal = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-restir-di-bgl-temporal"),
            entries: &[e(6, rw_buf), e(7, ro_buf), e(8, ro_buf), e(10, tex), e(11, tex)],
        });
        let bgl_spatial = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-restir-di-bgl-spatial"),
            entries: &[e(7, ro_buf), e(10, tex), e(13, store(RESULT_FORMAT))],
        });
        let bgl_rad_temporal = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-restir-di-bgl-rad-temporal"),
            entries: &[
                e(10, tex),
                e(11, tex),
                e(12, tex),
                e(13, store(RESULT_FORMAT)),
                e(16, tex),
                e(17, tex),
                e(18, store(RESULT_FORMAT)),
            ],
        });
        let bgl_atrous = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-restir-di-bgl-atrous"),
            entries: &[e(10, tex), e(12, tex), e(13, store(RESULT_FORMAT)), e(14, store(Z_FORMAT)), e(15, ubuf), e(17, tex)],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_restir_di.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let make_pipe = |label: &str, stage_bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl_frame), Some(stage_bgl)],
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
        let init_pipe = make_pipe("di_initial", &bgl_init);
        let temporal_pipe = make_pipe("di_temporal", &bgl_temporal);
        let spatial_pipe = make_pipe("di_spatial_shade", &bgl_spatial);
        let rad_temporal_pipe = make_pipe("di_rad_temporal", &bgl_rad_temporal);
        let atrous_pipe = make_pipe("di_atrous", &bgl_atrous);

        Self {
            config,
            device: device.clone(),
            queue: queue.clone(),
            uni_buf,
            dummy_vel,
            step_bufs,
            bgl_frame,
            bgl_init,
            bgl_temporal,
            bgl_spatial,
            bgl_rad_temporal,
            bgl_atrous,
            init_pipe,
            temporal_pipe,
            spatial_pipe,
            rad_temporal_pipe,
            atrous_pipe,
            state: Mutex::new(State { frame: 0, made: None, targets: None, frame_bg: None, stats: RtRestirDiStats::default() }),
        }
    }

    pub fn stats(&self) -> RtRestirDiStats {
        self.state.lock().unwrap().stats
    }

    pub fn target_bytes(&self) -> u64 {
        self.state.lock().unwrap().targets.as_ref().map_or(0, |t| t.bytes)
    }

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

    fn make_targets(&self, alloc_half: (u32, u32)) -> Targets {
        let d = &self.device;
        let px = alloc_half.0 as u64 * alloc_half.1 as u64;
        let res_bytes = px.max(1) * DI_RESERVOIR_BYTES;
        let mk_res = |label| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: res_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let res_init = mk_res("rt-di-res-init");
        let res_hist = [mk_res("rt-di-res-hist-0"), mk_res("rt-di-res-hist-1")];
        let g = [target(d, "rt-di-g-0", alloc_half, G_FORMAT), target(d, "rt-di-g-1", alloc_half, G_FORMAT)];
        let raw = target(d, "rt-di-raw", alloc_half, RESULT_FORMAT);
        let rad_hist = [target(d, "rt-di-hist-0", alloc_half, RESULT_FORMAT), target(d, "rt-di-hist-1", alloc_half, RESULT_FORMAT)];
        let rad_mom = [target(d, "rt-di-mom-0", alloc_half, RESULT_FORMAT), target(d, "rt-di-mom-1", alloc_half, RESULT_FORMAT)];
        let ping = [target(d, "rt-di-a-0", alloc_half, RESULT_FORMAT), target(d, "rt-di-a-1", alloc_half, RESULT_FORMAT)];
        let z_view = target(d, "rt-di-z", alloc_half, Z_FORMAT);

        let tv = |v| wgpu::BindingResource::TextureView(v);
        let bg = |label, layout, entries: &[(u32, wgpu::BindingResource<'_>)]| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries.iter().map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() }).collect::<Vec<_>>(),
            })
        };

        let init_bg = std::array::from_fn(|p| {
            bg("rt-di-init", &self.bgl_init, &[(6, res_init.as_entire_binding()), (9, tv(&g[p]))])
        });
        let temporal_bg = std::array::from_fn(|p| {
            let prev = 1 - p;
            bg(
                "rt-di-temporal",
                &self.bgl_temporal,
                &[
                    (6, res_hist[p].as_entire_binding()),
                    (7, res_init.as_entire_binding()),
                    (8, res_hist[prev].as_entire_binding()),
                    (10, tv(&g[p])),
                    (11, tv(&g[prev])),
                ],
            )
        });
        let spatial_bg = std::array::from_fn(|p| {
            bg("rt-di-spatial", &self.bgl_spatial, &[(7, res_hist[p].as_entire_binding()), (10, tv(&g[p])), (13, tv(&raw))])
        });
        let rad_temporal_bg = std::array::from_fn(|p| {
            let prev = 1 - p;
            bg(
                "rt-di-rad-temporal",
                &self.bgl_rad_temporal,
                &[
                    (10, tv(&g[p])),
                    (11, tv(&g[prev])),
                    (12, tv(&raw)),
                    (13, tv(&rad_hist[p])),
                    (16, tv(&rad_hist[prev])),
                    (17, tv(&rad_mom[prev])),
                    (18, tv(&rad_mom[p])),
                ],
            )
        });
        let passes = self.step_bufs.len();
        let atrous_bg = std::array::from_fn(|p| {
            (0..passes)
                .map(|k| {
                    let src = if k == 0 { &rad_hist[p] } else { &ping[(k - 1) & 1] };
                    let dst = &ping[k & 1];
                    bg(
                        "rt-di-atrous",
                        &self.bgl_atrous,
                        &[
                            (10, tv(&g[p])),
                            (12, tv(src)),
                            (13, tv(dst)),
                            (14, tv(&z_view)),
                            (15, self.step_bufs[k].as_entire_binding()),
                            (17, tv(&rad_mom[p])),
                        ],
                    )
                })
                .collect()
        });
        let out_view = ping[(passes - 1) & 1].clone();
        // 3 reservoir buffers (48 B/px) + 2 rgba32f G (32 B/px) + 7 rgba16f (56 B/px) + 1 r32f (4 B/px) = 140 B/half-res texel.
        Targets { alloc_half, out_view, z_view, init_bg, temporal_bg, spatial_bg, rad_temporal_bg, atrous_bg, bytes: px * 140 }
    }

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
        velocity: Option<&wgpu::TextureView>,
        compact_ab: bool,
        active_size: Option<(u32, u32)>,
        ts: lighting::Ts<'_>,
    ) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        let t0 = std::time::Instant::now();
        let Some((vp, eye, fwd, _)) = look.current_camera() else {
            lighting::empty_span(enc, ts, lighting::Q_RT_RESTIR_DI, "rt-restir-di (no camera)");
            return None;
        };
        let mut st = self.state.lock().unwrap();
        st.stats.frames += 1;
        if !scene.live() {
            lighting::empty_span(enc, ts, lighting::Q_RT_RESTIR_DI, "rt-restir-di (no tlas)");
            return None;
        }
        let dt = depth.texture();
        let alloc_full = (dt.width().max(1), dt.height().max(1));
        let alloc_half = ((alloc_full.0 / 2).max(1), (alloc_full.1 / 2).max(1));
        let full = active_size.map_or(alloc_full, |(w, h)| (w.clamp(1, alloc_full.0), h.clamp(1, alloc_full.1)));
        let half = ((full.0 / 2).max(1), (full.1 / 2).max(1));

        if st.targets.as_ref().map(|t| t.alloc_half) != Some(alloc_half) {
            st.targets = Some(self.make_targets(alloc_half));
            st.made = None;
        }

        let vel_view = velocity.unwrap_or(&self.dummy_vel);
        let key = (dt.clone(), gb_d.texture().clone(), velocity.map(|v| v.texture().clone()));
        if st.frame_bg.as_ref().is_none_or(|(k, _)| *k != key) {
            let tv = |v| wgpu::BindingResource::TextureView(v);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt-restir-di-frame-bg"),
                layout: &self.bgl_frame,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uni_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: tv(depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: tv(gb_n) },
                    wgpu::BindGroupEntry { binding: 3, resource: tv(gb_b) },
                    wgpu::BindGroupEntry { binding: 4, resource: tv(gb_c) },
                    wgpu::BindGroupEntry { binding: 5, resource: tv(gb_d) },
                    wgpu::BindGroupEntry { binding: 6, resource: tv(vel_view) },
                    wgpu::BindGroupEntry { binding: 7, resource: look.sky.clusters_buffer().as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: look.sky.lights_buffer().as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: look.sky.light_count_buffer().as_entire_binding() },
                ],
            });
            st.frame_bg = Some((key, bg));
        }

        let prev = st.made.filter(|p| crate::camera::history_continues(p.vp, p.eye, vp, eye));
        if prev.is_none() {
            crate::cache_log::history("restir_history", st.made.is_some(), u64::from(half.0) * u64::from(half.1));
        }
        let stationary = prev.is_some_and(|p| (p.eye - eye).length_squared() < 1e-8 && p.fwd.dot(fwd) > 0.999999);
        let (cam_right, cam_up, cluster, cl_grid) = look.sky.cluster_di_params();
        let u = RtRestirDiUniform {
            cam: [eye.x, eye.y, eye.z, st.frame as f32],
            fwd: [fwd.x, fwd.y, fwd.z, self.config.reach_m],
            prev_vp: prev.map_or(Mat4::IDENTITY.to_cols_array_2d(), |c| c.vp.to_cols_array_2d()),
            prev_cam: prev.map_or([0.0; 4], |c| [c.eye.x, c.eye.y, c.eye.z, 1.0]),
            prev_fwd: prev.map_or([0.0; 4], |c| [c.fwd.x, c.fwd.y, c.fwd.z, if stationary { 1.0 } else { 0.0 }]),
            params: [self.config.origin_m, self.config.origin_per_m, self.config.max_temporal_frames, self.config.spatial_radius_px],
            limits: [self.config.fade_start_m, self.config.fade_end_m, self.config.clamp, if self.config.reference { 1.0 } else { 0.0 }],
            size: [half.0, half.1, full.0, full.1],
            prev_size: [prev.map_or(half.0, |c| c.half.0), prev.map_or(half.1, |c| c.half.1), if compact_ab { 1 } else { 0 }, 0],
            cam_right,
            cam_up,
            cluster,
            cl_grid,
        };
        self.queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&u));

        let p = (st.frame & 1) as usize;
        let gx = half.0.div_ceil(8);
        let gy = half.1.div_ceil(8);
        let frame_bg = &st.frame_bg.as_ref().unwrap().1;
        let targets = st.targets.as_ref().unwrap();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rt-restir-di"),
                timestamp_writes: lighting::compute_writes(ts, lighting::Q_RT_RESTIR_DI),
            });
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, frame_bg, &[]);

            pass.set_pipeline(&self.init_pipe);
            pass.set_bind_group(2, &targets.init_bg[p], &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(&self.temporal_pipe);
            pass.set_bind_group(2, &targets.temporal_bg[p], &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(&self.spatial_pipe);
            pass.set_bind_group(2, &targets.spatial_bg[p], &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(&self.rad_temporal_pipe);
            pass.set_bind_group(2, &targets.rad_temporal_bg[p], &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(&self.atrous_pipe);
            for bg in &targets.atrous_bg[p] {
                pass.set_bind_group(2, bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }

        let out = (targets.out_view.clone(), targets.z_view.clone());
        st.frame = st.frame.wrapping_add(1);
        st.made = Some(Cam { vp, eye, fwd, half });
        st.stats.traced_frames += 1;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        st.stats.encode_ms_sum += ms;
        st.stats.encode_ms_max = st.stats.encode_ms_max.max(ms);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pt_modes_preserve_practical_ownership_and_shader() {
        use crate::look::{ShaderFeatures, with_shader_features};
        let high = ShaderFeatures {
            rt_interior_emitters: true, source_lighting: true, supermarket: true,
            interior_pbr: true, station_patina: true, radiance_cache: true,
            dynamic_lighting: true, restir_di: true,
            ..ShaderFeatures::NONE
        };
        assert!(high.rt_interior_emitters_active());
        assert!(!ShaderFeatures { supermarket: false, ..high }.rt_interior_emitters_active());
        assert!(!ShaderFeatures { source_lighting: false, ..high }.rt_interior_emitters_active());
        for mode in [
            ShaderFeatures { pt_restir_di: true, restir_di: false, ..high },
            ShaderFeatures { path_trace: true, ..high },
            ShaderFeatures { pt_specular: true, ..high },
            ShaderFeatures { pt_reference: true, ..high },
            ShaderFeatures { restir_gi: true, ..high },
            ShaderFeatures { sharc: true, ..high },
            ShaderFeatures {
                path_trace: true, pt_restir_di: true, restir_di: false,
                pt_specular: true, sharc: true, restir_gi: true, ..high
            },
        ] {
            assert!(!mode.rt_interior_emitters_active());
            let legacy = ShaderFeatures { rt_interior_emitters: false, ..mode };
            let src = with_shader_features(mode, shader_source);
            assert!(src == with_shader_features(legacy, shader_source), "changed PT shader");
            if mode.pt_restir_di {
                let m = wgpu::naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            }
        }
    }

    #[test]
    fn pt_direct_keeps_near_points_and_rejects_lamps_below_their_storey() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::wgsl_cpu::{Shader, V};
        let flags = ShaderFeatures { pt_restir_di: true, source_lighting: true, ..ShaderFeatures::NONE };
        let src = with_shader_features(flags, shader_source);
        let mut shader = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap());
        shader.stub("di_ggx_spec", V::vec(&[0.; 3]));
        let evaluate = |distance: f32, range: f32, pad: f32, cone: [f32; 2]| {
            // Aim upwards. Only a full-sphere point illuminates the surface below.
            let up = V::vec(&[0., 1., 0.]);
            let lamp = V::L(vec![
                V::vec(&[0., distance, 0.]), V::F(1.), V::vec(&[1.; 3]), V::F(range),
                up.clone(), V::F(cone[0]), V::F(cone[1]), V::U(2), V::F(0.), V::F(pad),
            ]);
            let args = vec![lamp, V::vec(&[0.; 3]), up.clone(), up, V::vec(&[1.; 3]), V::vec(&[0.; 3]), V::F(0.7)];
            let result = shader.call("di_eval_light", args).unwrap();
            result.list()[0].list()[0].f()
        };
        for range in [0.04_f32, 0.16, 0.4, 2.] {
            let dist = range * 0.5;
            let expected = (1.0_f32 - 0.5_f32.powi(4)).powi(2) / (dist * dist).max(0.04);
            for pad in [0., -1000., -1001.] {
                assert!((evaluate(dist, range, pad, [-2., -1.]) - expected).abs() < 1e-5);
            }
            assert_eq!(evaluate(dist, range, -999., [-2., -1.]), 0.);
            assert_eq!(evaluate(range, range, 0., [-2., -1.]), 0.);
            assert_eq!(evaluate(dist, range, 0., [0., 0.6]), 0.);
        }
    }

    #[test]
    fn pt_direct_frame_owns_the_practical_once_including_reuse_and_reference() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::wgsl_cpu::{Shader, V};

        for source_lighting in [false, true] {
            for pt_reference in [false, true] {
                let flags = ShaderFeatures {
                    pt_restir_di: true, supermarket: true, interior_pbr: true, source_lighting,
                    pt_reference, ..ShaderFeatures::NONE
                };
                let src = with_shader_features(flags, shader_source);
                let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap();
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                let mut shader = Shader::new(m);
                let words = |xs: &[u32]| V::L(xs.iter().copied().map(V::U).collect());
                // One pixel, a clear ray and unit diffuse response. W times the
                // chosen PDF measures the initial RIS sum independently of its pick.
                shader.stub("di_pos", V::vec(&[0., 0., 1., 1.]));
                shader.stub("di_cluster_cell", words(&[2, 0]));
                shader.stub("di_frame_count", V::U(2));
                shader.stub("di_visibility", V::F(1.));
                shader.stub("rt_rand2", V::vec(&[0.5, 0.5]));
                shader.stub("di_ggx_spec", V::vec(&[0.; 3]));
                let V::L(mut di) = shader.zeros("RtRestirDi") else { unreachable!() };
                di[shader.member("RtRestirDi", "fwd")] = V::vec(&[0., 0., 1., 160.]);
                di[shader.member("RtRestirDi", "size")] = words(&[1; 4]);
                di[shader.member("RtRestirDi", "limits")] = V::vec(&[140., 200., 24., u32::from(pt_reference) as f32]);
                shader.store(&shader.global("di"), V::L(di));
                shader.picture("di_gb_n", 1, vec![V::vec(&[0.5, 1., 0.5, 1.])]);
                shader.picture("di_gb_b", 1, vec![V::vec(&[1.; 4])]);
                for name in ["di_gb_c", "di_gb_d", "di_g_out"] {
                    shader.picture(name, 1, vec![V::vec(&[0.; 4])]);
                }
                let lamp = |kind, power, pad| V::L(vec![
                    V::vec(&[0., 2., 1.]), V::F(power), V::vec(&[1.; 3]), V::F(4.),
                    V::vec(&[0., -1., 0.]), V::F(-0.3), V::F(0.45), V::U(kind), V::F(0.5), V::F(pad),
                ]);
                let fixture = V::L(vec![
                    V::vec(&[0., 2., 1., 4.]), V::vec(&[1., 1., 1., 3.]),
                    V::vec(&[0.; 4]), V::vec(&[0.; 4]),
                ]);
                let run = |records: Vec<V>, count: usize| {
                    let params = V::L(vec![
                        V::vec(&[-2., 0., 4., 2.]), V::vec(&[1., 0., 0., 1.]),
                        V::vec(&[-1., 3., 1., 0.]), V::vec(&[1., 1., 1., count as f32]),
                    ]);
                    let fixtures = V::L(vec![fixture.clone(); 64]);
                    shader.store(&shader.global("rt_int"), V::L(vec![params, fixtures]));
                    let mut ids = [2u32; 2]; // unused slots are beyond the current frame count
                    for (i, _) in records.iter().enumerate() { ids[i] = i as u32; }
                    shader.store(&shader.global("di_clusters"), words(&ids));
                    shader.store(&shader.global("di_sky_lights"), V::L(records));
                    shader.enter("di_initial", vec![words(&[0; 3])]);
                    let out = shader.load(&shader.global("di_res_out"));
                    let res = out.list()[0].list();
                    res[1].f() * res[3].f()
                };
                let reused_power = |j: u32, z: f32| {
                    let lamp = shader.call("di_reused_light", vec![V::U(2 + j), V::U(2), V::vec(&[0., 0., z])]).unwrap();
                    lamp.list()[1].f()
                };
                let unit = (1.0_f32 - 0.5_f32.powi(4)).powi(2) / (4. + 0.45 * 0.5 + 0.22);
                let check = |got: f32, power: f32| assert!((got - unit * power).abs() < 0.0001, "{got} for {power} cd");
                check(run(vec![], 1), 3.);
                assert_eq!(reused_power(0, 1.), 3.);
                assert_eq!(reused_power(0, 3.), 0.);
                check(run(vec![lamp(4, 5., 0.)], 1), 5.);
                assert_eq!(reused_power(0, 1.), 0.);
                check(run(vec![lamp(11, 5., -999.)], 1), 0.);
                assert_eq!(reused_power(0, 1.), 0.);
                check(run(vec![lamp(11, 0., -1.)], 1), 0.);
                check(run(vec![lamp(11, 5., 1.)], 2), 8.);
                assert_eq!(reused_power(1, 1.), 3.);
                check(run(vec![lamp(4, 5., 0.), lamp(11, 7., 1.)], 2), 12.);
                check(run(vec![lamp(11, 7., 1.), lamp(4, 5., 0.)], 2), 12.);
                check(run(vec![lamp(4, 5., 0.)], 64), 5. + 63. * 3.);
                assert_eq!(reused_power(63, 1.), 3.);
            }
        }
    }

    #[test]
    fn restir_di_shader_validates_and_matches_uniform_size() {
        use crate::look::{ShaderFeatures, with_shader_features};
        for interior_pbr in [false, true] {
            for source_lighting in [false, true] {
                for photoreal in [false, true] {
                    for night_light in [false, true] {
                        let f = ShaderFeatures { interior_pbr, source_lighting, photoreal, night_light, ..ShaderFeatures::ALL };
                        let src = with_shader_features(f, shader_source);
                        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                            .validate(&m)
                            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtRestirDi")).expect("RtRestirDi");
                        let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
                        assert_eq!(span as usize, std::mem::size_of::<RtRestirDiUniform>());
                        assert_eq!(std::mem::size_of::<RtRestirDiUniform>(), 256);
                    }
                }
            }
        }
    }
}
