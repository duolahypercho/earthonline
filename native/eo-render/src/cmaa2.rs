//! Pure-WGSL Conservative Morphological Anti-Aliasing 2 (CMAA2) compute pass (`--cmaa2` / `--no-cmaa2`).
//!
//! Runs strictly on the native-resolution non-history post-resolve HDR target (`Rgba16Float`),
//! after post-resolve wire overlays and before DoF / Motion Blur / Bloom / Display Post:
//! - Pass 1 (`cmaa2_detect_edges`): symmetrical canonical right/bottom perceptual edge detection
//!   with CMAA2 Local Contrast Adaptation into a portable `R32Uint` storage texture.
//! - Pass 2 (`cmaa2_blend`): exact symmetric 4-bit edge reconstruction, 1-px stroke/dot and
//!   U-shape preservation, Z-shape analytical trapezoid coverage and conservative one-sided
//!   L-shape blending in perceptual HDR space, preserving `.a` verbatim for downstream
//!   `--cine-camera` DoF.
//!
//! Both dispatches execute inside a single `ComputePass` carrying optional GPU timestamp writes
//! so `pass_timer_census.py` stays clean and default runs (`cmaa2: false`) allocate 0 bytes.

use bytemuck::{Pod, Zeroable};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// Default perceptual contrast threshold (`0.0..=1.0` perceptual space).
pub const DEFAULT_EDGE_THRESHOLD: f32 = 0.10;
/// Default CMAA2 Local Contrast Adaptation factor suppressing noisy texture micro-contrast.
pub const DEFAULT_LOCAL_CONTRAST_ADAPTATION: f32 = 0.15;
/// Default upper clamp on per-pixel sub-pixel blend weight.
pub const DEFAULT_MAX_BLEND: f32 = 0.75;

/// Runtime parameters for the CMAA2 spatial anti-aliasing pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cmaa2Params {
    pub enabled: bool,
    pub exposure: f32,
    pub edge_threshold: f32,
    pub local_contrast_adaptation: f32,
    pub max_blend: f32,
}

impl Default for Cmaa2Params {
    fn default() -> Self {
        Self {
            enabled: true,
            exposure: 1.0,
            edge_threshold: DEFAULT_EDGE_THRESHOLD,
            local_contrast_adaptation: DEFAULT_LOCAL_CONTRAST_ADAPTATION,
            max_blend: DEFAULT_MAX_BLEND,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Cmaa2Uniform {
    dims: [u32; 4],
    params: [f32; 4],
}

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const EDGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

/// Complete WGSL source for `cmaa2.wgsl`.
pub fn shader_source() -> String {
    crate::wgsl!("cmaa2.wgsl").to_string()
}

struct CachedBinds {
    src: wgpu::Texture,
    detect: wgpu::BindGroup,
    blend: wgpu::BindGroup,
}

struct Targets {
    size: (u32, u32),
    edges: wgpu::TextureView,
    out: wgpu::TextureView,
    binds: Vec<CachedBinds>,
    bytes: u64,
}

/// Self-contained 2-dispatch compute CMAA2 pass (zero per-frame allocations in steady state).
pub struct Cmaa2Pass {
    device: wgpu::Device,
    uniform: wgpu::Buffer,
    detect_bgl: wgpu::BindGroupLayout,
    blend_bgl: wgpu::BindGroupLayout,
    detect_pipe: wgpu::ComputePipeline,
    blend_pipe: wgpu::ComputePipeline,
    targets: Mutex<Option<Targets>>,
    enabled: AtomicBool,
    written: Mutex<Option<(u32, u32)>>,
}

fn tv(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) }
}

impl Cmaa2Pass {
    pub fn new(device: &wgpu::Device) -> Self {
        let cs = wgpu::ShaderStages::COMPUTE;
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<Cmaa2Uniform>() as u64),
        };
        let t2_f32 = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let t2_u32 = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let store = |format| wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        };

        let detect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cmaa2-detect-bgl"),
            entries: &[e(0, ubuf), e(1, t2_f32), e(2, store(EDGE_FORMAT))],
        });
        let blend_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cmaa2-blend-bgl"),
            entries: &[e(0, ubuf), e(1, t2_f32), e(3, t2_u32), e(4, store(HDR_FORMAT))],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cmaa2.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let make_pipe = |label: &str, entry: &str, bgl: &wgpu::BindGroupLayout| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let detect_pipe = make_pipe("cmaa2-detect-edges", "cmaa2_detect_edges", &detect_bgl);
        let blend_pipe = make_pipe("cmaa2-blend", "cmaa2_blend", &blend_bgl);

        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cmaa2-uniform"),
            size: std::mem::size_of::<Cmaa2Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            device: device.clone(),
            uniform,
            detect_bgl,
            blend_bgl,
            detect_pipe,
            blend_pipe,
            targets: Mutex::new(None),
            enabled: AtomicBool::new(false),
            written: Mutex::new(None),
        }
    }

    /// Bytes of size-dependent GPU textures plus uniform buffer.
    pub fn bytes(&self) -> u64 {
        let tb = self.targets.lock().unwrap().as_ref().map_or(0, |t| t.bytes);
        tb + self.uniform.size()
    }

    /// Upload per-frame CMAA2 parameters before encoding.
    pub fn update(&self, queue: &wgpu::Queue, out_size: (u32, u32), params: Cmaa2Params) {
        self.enabled.store(params.enabled, Ordering::Relaxed);
        let (w, h) = (out_size.0.max(1), out_size.1.max(1));
        if !params.enabled {
            *self.written.lock().unwrap() = None;
            return;
        }
        let exposure = if params.exposure.is_finite() { params.exposure.max(1e-4) } else { 1.0 };
        let threshold = if params.edge_threshold.is_finite() { params.edge_threshold.clamp(0.005, 0.5) } else { DEFAULT_EDGE_THRESHOLD };
        let lca = if params.local_contrast_adaptation.is_finite() {
            params.local_contrast_adaptation.clamp(0.0, 0.5)
        } else {
            DEFAULT_LOCAL_CONTRAST_ADAPTATION
        };
        let max_blend = if params.max_blend.is_finite() { params.max_blend.clamp(0.0, 0.95) } else { DEFAULT_MAX_BLEND };
        let u = Cmaa2Uniform { dims: [w, h, 0, 0], params: [exposure, threshold, lca, max_blend] };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        *self.written.lock().unwrap() = Some((w, h));
    }

    fn ensure(&self, size: (u32, u32)) {
        let mut g = self.targets.lock().unwrap();
        if g.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let d = &self.device;
        let tex = |label: &str, format, extra: wgpu::TextureUsages| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | extra,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let edges = tex("cmaa2-edges", EDGE_FORMAT, wgpu::TextureUsages::empty());
        let out = tex("cmaa2-out", HDR_FORMAT, wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT);
        let px = size.0 as u64 * size.1 as u64;
        let bytes = px * 4 + px * 8;
        *g = Some(Targets { size, edges, out, binds: Vec::new(), bytes });
    }

    /// Encode the 2-dispatch CMAA2 compute pass onto `src` -> `Some(cmaa2_out)` when active.
    ///
    /// `ts`: `Option<(&wgpu::QuerySet, u32)>` — exact begin query slot (writes `slot` and `slot + 1`).
    /// When disabled, writes an empty timed compute pass if `ts.is_some()` and returns `None`.
    pub fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::TextureView,
        out_size: (u32, u32),
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) -> Option<wgpu::TextureView> {
        let size = (out_size.0.max(1), out_size.1.max(1));
        let on = self.enabled.load(Ordering::Relaxed);
        let st = src.texture();
        let src_ok = out_size.0 > 0
            && out_size.1 > 0
            && st.width() == size.0
            && st.height() == size.1
            && st.sample_count() == 1
            && st.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING);
        if !on || !src_ok || *self.written.lock().unwrap() != Some(size) {
            if ts.is_some() {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("cmaa2 (off)"),
                    timestamp_writes: ts.map(|(q, b)| wgpu::ComputePassTimestampWrites {
                        query_set: q,
                        beginning_of_pass_write_index: Some(b),
                        end_of_pass_write_index: Some(b + 1),
                    }),
                });
            }
            return None;
        }
        self.ensure(size);
        let mut g = self.targets.lock().unwrap();
        let t = g.as_mut().unwrap();
        let idx = match t.binds.iter().position(|b| &b.src == st) {
            Some(i) => i,
            None => {
                let d = &self.device;
                let u0 = wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() };
                let detect = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cmaa2-detect-bg"),
                    layout: &self.detect_bgl,
                    entries: &[u0.clone(), tv(1, src), tv(2, &t.edges)],
                });
                let blend = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cmaa2-blend-bg"),
                    layout: &self.blend_bgl,
                    entries: &[u0, tv(1, src), tv(3, &t.edges), tv(4, &t.out)],
                });
                crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 2);
                if t.binds.len() >= 8 {
                    t.binds.remove(0);
                }
                t.binds.push(CachedBinds { src: st.clone(), detect, blend });
                t.binds.len() - 1
            }
        };

        let gx = size.0.div_ceil(8);
        let gy = size.1.div_ceil(8);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cmaa2"),
                timestamp_writes: ts.map(|(q, b)| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: Some(b),
                    end_of_pass_write_index: Some(b + 1),
                }),
            });
            pass.set_pipeline(&self.detect_pipe);
            pass.set_bind_group(0, &t.binds[idx].detect, &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(&self.blend_pipe);
            pass.set_bind_group(0, &t.binds[idx].blend, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }

        Some(t.out.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn cmaa2_wgsl_and_msl_validate() {
        let src = shader_source();
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("cmaa2.wgsl: {}", e.emit_to_string(&src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("cmaa2.wgsl: {}", e.emit_to_string(&src)));
        assert!(m.entry_points.iter().any(|e| e.name == "cmaa2_detect_edges"));
        assert!(m.entry_points.iter().any(|e| e.name == "cmaa2_blend"));
        #[cfg(target_os = "macos")]
        {
            let mut opts = naga::back::msl::Options::default();
            opts.lang_version = (2, 3);
            let _ = naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default())
                .unwrap_or_else(|e| panic!("cmaa2.wgsl MSL translation failed: {e:?}"));
        }
        #[cfg(not(target_os = "macos"))]
        let _ = info;
    }

    #[test]
    fn cmaa2_defaults_and_uniform_layout() {
        let p = Cmaa2Params::default();
        assert!(p.enabled);
        assert_eq!(p.exposure, 1.0);
        assert_eq!(p.edge_threshold, DEFAULT_EDGE_THRESHOLD);
        assert_eq!(p.local_contrast_adaptation, DEFAULT_LOCAL_CONTRAST_ADAPTATION);
        assert_eq!(p.max_blend, DEFAULT_MAX_BLEND);
        assert_eq!(std::mem::size_of::<Cmaa2Uniform>(), 32);
    }
}
