//! Opt-in multi-bounce path tracer (`--path-trace`): hardware ray queries
//! (wgpu `EXPERIMENTAL_RAY_QUERY`) against the static city (`rt_scene.rs`),
//! half resolution, tracing diffuse cosine paths of up to `max_bounces` bounces
//! (Russian roulette, next-event direct sun on the first hit, the analytic sky
//! on a miss) from the G-buffer (`rt_composite.rs`), with progressive temporal
//! accumulation when the camera is stationary, reprojected variance-clamped
//! blending when moving, and an SVGF-style a-trous filter (`rt_path_trace.wgsl`).
//! It takes the one-bounce GI's place (`rt_gi.rs` is not made with it).
//!
//! The switch: `LightingOptions::path_trace` / `ShaderFeatures::path_trace`
//! (`--path-trace` / `--no-path-trace`; off by default, no tier turns it on);
//! gated on `GpuContext::ray_query` (Metal) with a single-sample target. When
//! off, shader text (`// sf:PATH_TRACE`), layouts and passes are unchanged.

use crate::lighting;
use crate::rt_scene::RtScene;
use glam::{Mat4, Vec3};
use std::sync::Mutex;
use wgpu::util::DeviceExt;

const RESULT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const Z_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const G_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const MOMENTS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

/// The path tracer's tunables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtPathTraceConfig {
    /// A ray's reach (m).
    pub reach_m: f32,
    /// The ray's origin off the surface along its normal: a constant (m) and per metre of view depth.
    pub origin_m: f32,
    pub origin_per_m: f32,
    /// Maximum bounces per path (2-3 typical; clamped to 1..=4 in shader).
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
        }
    }
}

impl RtPathTraceConfig {
    pub fn from_env() -> Self {
        Self::default()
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
        })
    }
}

/// The uniform buffer layout (rt_path_trace.wgsl `RtPathTrace`).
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
}

/// Per-run statistics for bench JSON (`RtPathTrace::stats`).
#[derive(Clone, Copy, Debug, Default)]
pub struct RtPathTraceStats {
    pub frames: u64,
    pub traced_frames: u64,
    pub stationary_frames: u64,
    pub encode_ms_sum: f64,
    pub encode_ms_max: f64,
}

impl RtPathTraceStats {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "frames": self.frames,
            "traced_frames": self.traced_frames,
            "stationary_frames": self.stationary_frames,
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
}

struct Targets {
    size: (u32, u32),
    out_view: wgpu::TextureView,
    z_view: wgpu::TextureView,
    trace: [wgpu::BindGroup; 2],
    temporal: [wgpu::BindGroup; 2],
    atrous: [Vec<wgpu::BindGroup>; 2],
    bytes: u64,
}

struct State {
    frame: u32,
    made: Option<Cam>,
    targets: Option<Targets>,
    frame_bg: Option<((wgpu::Texture, wgpu::Texture), wgpu::BindGroup)>,
    stats: RtPathTraceStats,
}

/// The opt-in multi-bounce path tracing pass (created only with `--path-trace`
/// on a device supporting ray queries).
pub struct RtPathTrace {
    pub config: RtPathTraceConfig,
    device: wgpu::Device,
    queue: wgpu::Queue,
    uni_buf: wgpu::Buffer,
    step_bufs: Vec<wgpu::Buffer>,
    bgl_frame: wgpu::BindGroupLayout,
    bgl_trace: wgpu::BindGroupLayout,
    bgl_temporal: wgpu::BindGroupLayout,
    bgl_atrous: wgpu::BindGroupLayout,
    trace: wgpu::ComputePipeline,
    temporal: wgpu::ComputePipeline,
    atrous: wgpu::ComputePipeline,
    state: Mutex<State>,
}

/// The pass's WGSL shader source (compiled with ray queries).
pub fn shader_source() -> String {
    crate::rt_scene::module_source(crate::wgsl!("rt_path_trace.wgsl"))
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
        let config = RtPathTraceConfig::from_env();
        let uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-path-trace"),
            size: std::mem::size_of::<RtPathTraceUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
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

        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let depth_tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let store = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 };

        let bgl_frame = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-path-trace-bgl-frame"),
            entries: &[e(0, ubuf), e(1, depth_tex), e(2, tex), e(3, tex), e(4, tex), e(5, tex)],
        });
        let bgl_trace = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-path-trace-bgl-trace"),
            entries: &[e(4, store(RESULT_FORMAT)), e(5, store(G_FORMAT))],
        });
        let bgl_temporal = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-path-trace-bgl-temporal"),
            entries: &[e(0, tex), e(1, tex), e(2, tex), e(3, tex), e(8, tex), e(4, store(RESULT_FORMAT)), e(5, store(MOMENTS_FORMAT))],
        });
        let bgl_atrous = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-path-trace-bgl-atrous"),
            entries: &[e(0, tex), e(1, tex), e(2, tex), e(4, store(RESULT_FORMAT)), e(6, store(Z_FORMAT)), e(7, ubuf)],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_path_trace.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let pipe = |label: &str, bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl_frame), Some(bgl)],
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
        let trace = pipe("pt_trace", &bgl_trace);
        let temporal = pipe("pt_temporal", &bgl_temporal);
        let atrous = pipe("pt_atrous", &bgl_atrous);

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
            temporal,
            atrous,
            state: Mutex::new(State { frame: 0, made: None, targets: None, frame_bg: None, stats: RtPathTraceStats::default() }),
        }
    }

    pub fn stats(&self) -> RtPathTraceStats {
        self.state.lock().unwrap().stats
    }

    /// Bytes of the half-resolution targets (once allocated).
    pub fn target_bytes(&self) -> u64 {
        self.state.lock().unwrap().targets.as_ref().map(|t| t.bytes).unwrap_or(0)
    }

    /// Describe a traced result for `RtComposite::encode`.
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

    fn make_targets(&self, size: (u32, u32)) -> Targets {
        let d = &self.device;
        let raw = target(d, "rt-pt-raw", size, RESULT_FORMAT);
        let hist = [target(d, "rt-pt-hist-0", size, RESULT_FORMAT), target(d, "rt-pt-hist-1", size, RESULT_FORMAT)];
        let mom = [target(d, "rt-pt-mom-0", size, MOMENTS_FORMAT), target(d, "rt-pt-mom-1", size, MOMENTS_FORMAT)];
        let g = [target(d, "rt-pt-g-0", size, G_FORMAT), target(d, "rt-pt-g-1", size, G_FORMAT)];
        let ping = [target(d, "rt-pt-a-0", size, RESULT_FORMAT), target(d, "rt-pt-a-1", size, RESULT_FORMAT)];
        let z_view = target(d, "rt-pt-z", size, Z_FORMAT);
        let tv = |v| wgpu::BindingResource::TextureView(v);
        let bg = |label, layout, entries: &[(u32, wgpu::BindingResource<'_>)]| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries.iter().map(|(binding, resource)| wgpu::BindGroupEntry { binding: *binding, resource: resource.clone() }).collect::<Vec<_>>(),
            })
        };
        let px = size.0 as u64 * size.1 as u64;
        let trace = std::array::from_fn(|p| bg("rt-pt-trace", &self.bgl_trace, &[(4, tv(&raw)), (5, tv(&g[p]))]));
        let temporal = std::array::from_fn(|p| {
            let prev = 1 - p;
            bg(
                "rt-pt-temporal",
                &self.bgl_temporal,
                &[(0, tv(&raw)), (1, tv(&g[p])), (2, tv(&g[prev])), (3, tv(&hist[prev])), (8, tv(&mom[prev])), (4, tv(&hist[p])), (5, tv(&mom[p]))],
            )
        });
        let passes = self.step_bufs.len();
        let atrous = std::array::from_fn(|p| {
            (0..passes)
                .map(|k| {
                    let src = if k == 0 { &hist[p] } else { &ping[(k - 1) & 1] };
                    let dst = &ping[k & 1];
                    bg(
                        "rt-pt-atrous",
                        &self.bgl_atrous,
                        &[(0, tv(src)), (1, tv(&g[p])), (2, tv(&mom[p])), (4, tv(dst)), (6, tv(&z_view)), (7, self.step_bufs[k].as_entire_binding())],
                    )
                })
                .collect()
        });
        let out_view = ping[(passes - 1) & 1].clone();
        // 5 rgba16float (8 B) + 4 rgba32float (16 B) + 1 r32float (4 B) = 108 B / half-res texel.
        Targets { size, out_view, z_view, trace, temporal, atrous, bytes: px * 108 }
    }

    /// Encode trace, temporal accumulation and a-trous denoising for this frame.
    /// Returns `(radiance_view, view_depth_view)` at half resolution, or `None`
    /// if the TLAS is not live yet.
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
        let t0 = std::time::Instant::now();
        let Some((vp, eye, fwd, _)) = look.current_camera() else {
            lighting::empty_span(enc, ts, lighting::Q_RT_GI, "rt-pt (no camera)");
            return None;
        };
        let mut st = self.state.lock().unwrap();
        st.stats.frames += 1;
        if !scene.live() {
            lighting::empty_span(enc, ts, lighting::Q_RT_GI, "rt-pt (no tlas)");
            return None;
        }
        let dt = depth.texture();
        let full = (dt.width(), dt.height());
        let half = ((full.0 / 2).max(1), (full.1 / 2).max(1));
        if st.targets.as_ref().map(|t| t.size) != Some(half) {
            st.targets = Some(self.make_targets(half));
            st.made = None;
        }
        let key = (dt.clone(), gb_n.texture().clone());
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
                ],
            });
            st.frame_bg = Some((key, bg));
        }

        let prev = st.made;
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
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(&self.temporal);
            pass.set_bind_group(2, &targets.temporal[p], &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(&self.atrous);
            for bg in &targets.atrous[p] {
                pass.set_bind_group(2, bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }

        let out = (targets.out_view.clone(), targets.z_view.clone());
        st.frame = st.frame.wrapping_add(1);
        st.made = Some(Cam { vp, eye, fwd });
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
