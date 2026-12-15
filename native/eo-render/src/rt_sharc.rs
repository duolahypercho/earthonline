//! NVIDIA-style Spatial Hash Radiance Cache (SHaRC, `--sharc` / `--realtime-pt`):
//! lock-free, distance-adaptive, normal-partitioned world-space hash grid storing
//! multi-bounce diffuse incident irradiance for terminal bounce closure in the
//! unified path tracer (`rt_path_trace.rs`).
//!
//! Unlike probe-grid DDGI, SHaRC keys cells by `(floor(world_p / voxel_size(lod)),
//! normal_bin, lod)` so opposing sides of thin architectural walls never share a
//! cell (zero wall light leaking), and querying incident irradiance preserves crisp
//! per-triangle texture albedo on every bounced hit.
//!
//! GPU memory footprint (fixed, zero reallocation on camera travel):
//! - `sharc_tags`:     524,288 * 4 B =  2.0 MiB (atomic hash tags)
//! - `sharc_accum`:    524,288 * 16 B = 8.0 MiB (per-frame fixed-point RGB + count)
//! - `sharc_resolved`: 524,288 * 16 B = 8.0 MiB (temporally blended irradiance + conf)
//! - `sharc_meta`:     524,288 * 4 B =  2.0 MiB (packed sample count + stale counter)
//! Total: 20.0 MiB.

use crate::lighting;
use crate::rt_scene::RtScene;
use glam::Vec3;
use std::sync::Mutex;

/// Hash table capacity (power of two): 524,288 world-space cells.
pub const SHARC_CAPACITY: u32 = 1 << 19;

/// Reusable read-only SHaRC query WGSL library (`@group(3)` bindings by default).
pub const SAMPLE_WGSL: &str = include_str!("rt_sharc_sample.wgsl");

/// SHaRC update + resolve compute WGSL.
const UPDATE_WGSL: &str = include_str!("rt_sharc.wgsl");

/// Return [`SAMPLE_WGSL`] with `@group(3)` remapped to `@group(group)`.
pub fn sample_wgsl_at(group: u32) -> String {
    let src = crate::look::sf_select(SAMPLE_WGSL);
    if group == 3 { src } else { src.replace("@group(3)", &format!("@group({group})")) }
}

/// Shared SHaRC struct & hash/LOD math without read-only storage bindings
/// (used by `rt_sharc.wgsl` so `sharc_update` and `sharc_resolve` never alias
/// RO + RW views of the same buffer in one dispatch).
fn common_math_wgsl() -> String {
    let end = SAMPLE_WGSL.find("fn sharc_lookup_lod").expect("sharc_lookup_lod marker");
    SAMPLE_WGSL[..end]
        .lines()
        .filter(|line| !line.trim_start().starts_with("@group(3)"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Full compute shader source for `rt_sharc.wgsl` composed via `rt_scene::module_source`.
pub fn shader_source() -> String {
    let body = format!("{}\n{}", common_math_wgsl(), UPDATE_WGSL);
    crate::rt_scene::module_source(&body)
}

/// Tunables for the SHaRC spatial hash radiance cache.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtSharcConfig {
    /// Base voxel edge length (m) at LOD 0 near the camera.
    pub base_voxel_m: f32,
    /// Camera distance (m) at which LOD transitions from 0 to 1 (doubles per level).
    pub lod_distance_m: f32,
    /// Maximum LOD level (0..=10).
    pub max_lod: u32,
    /// Fixed-point integer quantization scale for atomic RGB accumulation.
    pub radiance_scale: f32,
    /// Maximum temporal EMA history frames per voxel.
    pub max_ema_frames: f32,
    /// Frames untouched before a hash slot is evicted.
    pub stale_frames: u32,
    /// Full-res pixel stride for sparse cache-update seed rays (e.g. 6 -> 1/36 of pixels).
    pub update_stride: u32,
    /// Bounces traced per sparse cache path (2..=3).
    pub max_bounces: u32,
}

impl Default for RtSharcConfig {
    fn default() -> Self {
        Self {
            base_voxel_m: 0.5,
            lod_distance_m: 16.0,
            max_lod: 7,
            radiance_scale: 512.0,
            max_ema_frames: 24.0,
            stale_frames: 32,
            update_stride: 6,
            max_bounces: 3,
        }
    }
}

impl RtSharcConfig {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "capacity": SHARC_CAPACITY,
            "base_voxel_m": self.base_voxel_m,
            "lod_distance_m": self.lod_distance_m,
            "max_lod": self.max_lod,
            "max_ema_frames": self.max_ema_frames,
            "stale_frames": self.stale_frames,
            "update_stride": self.update_stride,
            "max_bounces": self.max_bounces,
        })
    }
}

/// Uniform matching `rt_sharc_sample.wgsl::SharcUniform` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct SharcUniform {
    cam_lod: [f32; 4],
    params: [f32; 4],
    cfg: [u32; 4],
    grid: [u32; 4],
}

/// Per-run SHaRC telemetry for bench/shot JSON.
#[derive(Clone, Copy, Debug, Default)]
pub struct RtSharcStats {
    pub frames: u64,
    pub updated_frames: u64,
    pub encode_ms_sum: f64,
    pub encode_ms_max: f64,
}

impl RtSharcStats {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "frames": self.frames,
            "updated_frames": self.updated_frames,
            "encode_cpu_ms_mean": if self.frames > 0 { self.encode_ms_sum / self.frames as f64 } else { 0.0 },
            "encode_cpu_ms_max": self.encode_ms_max,
        })
    }
}

struct State {
    frame: u32,
    update_bg: Option<((wgpu::Texture, wgpu::Texture), wgpu::BindGroup)>,
    stats: RtSharcStats,
}

/// Hardware-ray-queried NVIDIA-style Spatial Hash Radiance Cache (`--sharc`).
pub struct RtSharc {
    pub config: RtSharcConfig,
    device: wgpu::Device,
    queue: wgpu::Queue,
    uni_buf: wgpu::Buffer,
    tags_buf: wgpu::Buffer,
    accum_buf: wgpu::Buffer,
    resolved_buf: wgpu::Buffer,
    _meta_buf: wgpu::Buffer,
    sample_bgl: wgpu::BindGroupLayout,
    sample_bg: wgpu::BindGroup,
    uni_bg: wgpu::BindGroup,
    update_bgl: wgpu::BindGroupLayout,
    resolve_bg: wgpu::BindGroup,
    update_pipe: wgpu::ComputePipeline,
    resolve_pipe: wgpu::ComputePipeline,
    bytes: u64,
    state: Mutex<State>,
}

impl RtSharc {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, scene: &RtScene) -> Self {
        let config = RtSharcConfig::default();
        let cap = SHARC_CAPACITY as u64;
        let tags_bytes = cap * 4;
        let accum_bytes = cap * 16;
        let resolved_bytes = cap * 16;
        let meta_bytes = cap * 4;

        let uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-sharc-uniform"),
            size: std::mem::size_of::<SharcUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let storage_buf = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let tags_buf = storage_buf("rt-sharc-tags", tags_bytes);
        let accum_buf = storage_buf("rt-sharc-accum", accum_bytes);
        let resolved_buf = storage_buf("rt-sharc-resolved", resolved_bytes);
        let meta_buf = storage_buf("rt-sharc-meta", meta_bytes);

        let e = |binding, vis, ty| wgpu::BindGroupLayoutEntry { binding, visibility: vis, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let ro_buf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let rw_buf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None };
        let depth_tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let f_tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };

        let vis_cf = wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT;
        let sample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-sharc-sample-bgl"),
            entries: &[e(0, vis_cf, ubuf), e(1, vis_cf, ro_buf), e(2, vis_cf, ro_buf)],
        });
        let sample_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt-sharc-sample-bg"),
            layout: &sample_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uni_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: resolved_buf.as_entire_binding() },
            ],
        });

        let cs = wgpu::ShaderStages::COMPUTE;
        let uni_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-sharc-uni-bgl"),
            entries: &[e(0, cs, ubuf)],
        });
        let uni_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt-sharc-uni-bg"),
            layout: &uni_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uni_buf.as_entire_binding() }],
        });
        let update_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-sharc-update-bgl"),
            entries: &[e(0, cs, depth_tex), e(1, cs, f_tex), e(2, cs, rw_buf), e(3, cs, rw_buf), e(6, cs, ro_buf)],
        });
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-sharc-resolve-bgl"),
            entries: &[e(2, cs, rw_buf), e(3, cs, rw_buf), e(4, cs, rw_buf), e(5, cs, rw_buf)],
        });
        let resolve_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt-sharc-resolve-bg"),
            layout: &resolve_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 2, resource: tags_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: accum_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: resolved_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: meta_buf.as_entire_binding() },
            ],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_sharc.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let make_pipe = |label: &str, stage_bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&uni_bgl), Some(stage_bgl)],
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
        let update_pipe = make_pipe("sharc_update", &update_bgl);
        let resolve_pipe = make_pipe("sharc_resolve", &resolve_bgl);

        Self {
            config,
            device: device.clone(),
            queue: queue.clone(),
            uni_buf,
            tags_buf,
            accum_buf,
            resolved_buf,
            _meta_buf: meta_buf,
            sample_bgl,
            sample_bg,
            uni_bg,
            update_bgl,
            resolve_bg,
            update_pipe,
            resolve_pipe,
            bytes: tags_bytes + accum_bytes + resolved_bytes + meta_bytes,
            state: Mutex::new(State { frame: 0, update_bg: None, stats: RtSharcStats::default() }),
        }
    }

    pub fn sample_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.sample_bgl
    }

    pub fn sample_bind_group(&self) -> &wgpu::BindGroup {
        &self.sample_bg
    }

    pub fn target_bytes(&self) -> u64 {
        self.bytes
    }

    pub fn stats(&self) -> RtSharcStats {
        self.state.lock().unwrap().stats
    }

    /// Encode sparse multi-bounce SHaRC cache update + EMA resolve for this frame.
    pub fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        scene: &RtScene,
        eye: Vec3,
        depth: &wgpu::TextureView,
        gb_n: &wgpu::TextureView,
        active_size: Option<(u32, u32)>,
        ts: lighting::Ts<'_>,
    ) {
        let t0 = std::time::Instant::now();
        let mut st = self.state.lock().unwrap();
        st.stats.frames += 1;
        if !scene.live() {
            lighting::empty_span(enc, ts, lighting::Q_RT_SHARC, "rt-sharc (no tlas)");
            return;
        }
        let dt = depth.texture();
        let alloc = (dt.width().max(1), dt.height().max(1));
        let full = active_size.map_or(alloc, |(w, h)| (w.clamp(1, alloc.0), h.clamp(1, alloc.1)));
        let stride = self.config.update_stride.max(1);
        let tiles_x = full.0.div_ceil(stride);
        let tiles_y = full.1.div_ceil(stride);

        let u = SharcUniform {
            cam_lod: [eye.x, eye.y, eye.z, self.config.base_voxel_m],
            params: [self.config.lod_distance_m, self.config.max_lod as f32, self.config.radiance_scale, self.config.max_ema_frames],
            cfg: [SHARC_CAPACITY, st.frame, self.config.stale_frames, 1],
            grid: [full.0, full.1, stride, self.config.max_bounces],
        };
        self.queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&u));

        let key = (dt.clone(), gb_n.texture().clone());
        if st.update_bg.as_ref().is_none_or(|(k, _)| *k != key) {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt-sharc-update-bg"),
                layout: &self.update_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(gb_n) },
                    wgpu::BindGroupEntry { binding: 2, resource: self.tags_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.accum_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.resolved_buf.as_entire_binding() },
                ],
            });
            st.update_bg = Some((key, bg));
        }

        let update_bg = &st.update_bg.as_ref().unwrap().1;
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("rt-sharc"),
                timestamp_writes: lighting::compute_writes(ts, lighting::Q_RT_SHARC),
            });
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &self.uni_bg, &[]);
            pass.set_pipeline(&self.update_pipe);
            pass.set_bind_group(2, update_bg, &[]);
            pass.dispatch_workgroups(tiles_x.div_ceil(8), tiles_y.div_ceil(8), 1);

            pass.set_pipeline(&self.resolve_pipe);
            pass.set_bind_group(2, &self.resolve_bg, &[]);
            pass.dispatch_workgroups(SHARC_CAPACITY.div_ceil(64), 1, 1);
        }

        st.frame = st.frame.wrapping_add(1);
        st.stats.updated_frames += 1;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        st.stats.encode_ms_sum += ms;
        st.stats.encode_ms_max = st.stats.encode_ms_max.max(ms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharc_shader_validates_and_matches_uniform_size() {
        use crate::look::{ShaderFeatures, with_shader_features};
        for source_lighting in [false, true] {
            for enclosed in [false, true] {
                let f = ShaderFeatures { source_lighting, enclosed_light: enclosed, ..ShaderFeatures::ALL };
                let src = with_shader_features(f, shader_source);
                let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("SharcUniform")).expect("SharcUniform");
                let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
                assert_eq!(span as usize, std::mem::size_of::<SharcUniform>());
            }
        }
    }
}
