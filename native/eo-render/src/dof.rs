//! Subtle real-time gameplay depth of field (`--dof` / `--no-dof`).
//!
//! Runs strictly on the non-history post-resolve HDR target, before motion blur,
//! bloom, tone mapping, and `eo-ui` HUD:
//! - Pass 0 (`dof_autofocus`): 1-workgroup center-Gaussian 30th-percentile
//!   near-distance autofocus (`DOF_FOCUS_RATE = 3.5/s`, prevents sky from pulling
//!   focus behind near subjects) with optional explicit focus override.
//! - Pass 1 (`dof_coc_down`): half-resolution depth-aware Far/Near CoC downsample
//!   from true reversed-Z `depth` + fused `8x8` tile max near/far CoC reduction.
//! - Pass 2 (`dof_dilate` + `dof_gather`): `3x3` tile near-CoC dilation and
//!   16-tap rotated Vogel disc separated Near + Far scatter-as-gather (smooth
//!   foreground bleed over sharp backgrounds, zero background bleed).
//! - Pass 3 (`dof_composite`): full-resolution bilateral far upsample +
//!   premultiplied near overlay with lossless tile early-out and exact `.a`
//!   preservation (for downstream `--cine-camera` distance/sky detection).

use crate::camera::Camera;
use crate::lighting;
use bytemuck::{Pod, Zeroable};
use std::sync::Mutex;

/// Default maximum CoC blur radius in full-resolution pixels at 1080p.
pub const DEFAULT_MAX_RADIUS_PX: f32 = 7.0;
/// Default in-focus deadzone radius in full-resolution pixels at 1080p.
pub const DEFAULT_DEADZONE_PX: f32 = 0.75;
/// Reference focal length (mm on 24 mm vertical sensor height at 52 deg FOV).
pub const REF_FOCAL_MM: f64 = 24.6;

/// At full daylight, closing the aperture four stops quarters the pupil
/// diameter and the blur radius. Follow the sky's twilight transition back
/// to the original lens at night. Preserve explicit focus and exposure.
fn aperture_scale(cinematic_surfaces: bool, nightness: f32, override_d: f32) -> f32 {
    if !cinematic_surfaces || override_d > 0.0 {
        return 1.0;
    }
    0.25 + 0.75 * nightness
}

/// Runtime parameters for the gameplay depth-of-field pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DofParams {
    pub enabled: bool,
    /// Optional explicit focus distance in metres (`None` uses automatic center-weighted AF).
    pub focus_override_m: Option<f32>,
    /// Maximum CoC blur radius in full-resolution pixels at 1080p (default 7.0).
    pub max_radius_px: f32,
    /// In-focus deadzone radius in full-resolution pixels at 1080p (default 0.75).
    pub deadzone_px: f32,
    /// Night share `0.0..=1.0` (slightly opens aperture at night for subtle lamp bokeh).
    pub nightness: f32,
    /// (`--house-cycles-pbr`) Inside an `InteriorVolume`, keep near-field foreground (< 4.5 m)
    /// razor-sharp at 4K and stop down to architectural f/11 depth of field.
    pub indoor_crisp: bool,
}

impl Default for DofParams {
    fn default() -> Self {
        Self {
            enabled: true,
            focus_override_m: None,
            max_radius_px: DEFAULT_MAX_RADIUS_PX,
            deadzone_px: DEFAULT_DEADZONE_PX,
            nightness: 0.0,
            indoor_crisp: false,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct DofUniform {
    size: [f32; 4],
    half: [f32; 4],
    lens: [f32; 4],
    cfg: [f32; 4],
}

/// Size of `DofState` storage buffer in `dof.wgsl`.
pub const DOF_STATE_BYTES: u64 = 16;

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const TILE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;

/// Complete WGSL source for `dof.wgsl` composed after `sky_common.wgsl`.
pub fn shader_source() -> String {
    format!("{}\n{}", crate::wgsl!("sky_common.wgsl"), crate::look::sf_select(crate::wgsl!("dof.wgsl")))
}

struct CachedBinds {
    src: wgpu::Texture,
    depth: wgpu::Texture,
    sky: wgpu::Buffer,
    autofocus: wgpu::BindGroup,
    coc_down: wgpu::BindGroup,
    composite: wgpu::BindGroup,
}

struct Targets {
    size: (u32, u32),
    half: (u32, u32),
    tiles: (u32, u32),
    prep_far: wgpu::TextureView,
    prep_near: wgpu::TextureView,
    _tile_raw: wgpu::TextureView,
    tile_dilated: wgpu::TextureView,
    far_layer: wgpu::TextureView,
    near_layer: wgpu::TextureView,
    out: wgpu::TextureView,
    dilate_bg: wgpu::BindGroup,
    gather_bg: wgpu::BindGroup,
    binds: Vec<CachedBinds>,
    bytes: u64,
}

/// Self-contained 3-pass half-resolution compute Depth of Field pass.
pub struct DofPass {
    device: wgpu::Device,
    uniform: wgpu::Buffer,
    state: wgpu::Buffer,
    bgl: [wgpu::BindGroupLayout; 5],
    pipes: [wgpu::ComputePipeline; 5],
    targets: Mutex<Option<Targets>>,
    enabled: std::sync::atomic::AtomicBool,
    focus_override: Mutex<Option<f32>>,
    written: Mutex<Option<(u32, u32)>>,
}

fn tv(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) }
}

impl DofPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let cs = wgpu::ShaderStages::COMPUTE;
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let t2 = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let depth2 = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let store = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 };
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };

        let bgl = [
            // 0: dof_autofocus
            layout("dof-af-bgl", &[e(0, ubuf), e(1, ubuf), e(2, depth2), e(3, sbuf(false))]),
            // 1: dof_coc_down
            layout("dof-coc-bgl", &[e(0, ubuf), e(2, depth2), e(4, sbuf(true)), e(5, t2), e(6, store(HDR_FORMAT)), e(7, store(HDR_FORMAT)), e(8, store(TILE_FORMAT))]),
            // 2: dof_dilate
            layout("dof-dilate-bgl", &[e(0, ubuf), e(9, t2), e(8, store(TILE_FORMAT))]),
            // 3: dof_gather
            layout("dof-gather-bgl", &[e(0, ubuf), e(9, t2), e(10, t2), e(11, t2), e(12, store(HDR_FORMAT)), e(13, store(HDR_FORMAT))]),
            // 4: dof_composite
            layout("dof-comp-bgl", &[e(0, ubuf), e(2, depth2), e(4, sbuf(true)), e(5, t2), e(9, t2), e(10, t2), e(14, t2), e(15, t2), e(16, store(HDR_FORMAT))]),
        ];

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dof.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let names = ["dof_autofocus", "dof_coc_down", "dof_dilate", "dof_gather", "dof_composite"];
        let pipes = std::array::from_fn(|i| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(names[i]),
                bind_group_layouts: &[Some(&bgl[i])],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(names[i]),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(names[i]),
                compilation_options: Default::default(),
                cache: None,
            })
        });

        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dof-uniform"),
            size: std::mem::size_of::<DofUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dof-state"),
            size: DOF_STATE_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        Self {
            device: device.clone(),
            uniform,
            state,
            bgl,
            pipes,
            targets: Mutex::new(None),
            enabled: std::sync::atomic::AtomicBool::new(false),
            focus_override: Mutex::new(None),
            written: Mutex::new(None),
        }
    }

    /// Bytes of size-dependent GPU textures plus uniform/state buffers.
    pub fn bytes(&self) -> u64 {
        let tb = self.targets.lock().unwrap().as_ref().map_or(0, |t| t.bytes);
        tb + self.uniform.size() + self.state.size()
    }

    /// Optional explicit focus distance override in metres (`None` restores automatic center AF).
    pub fn set_focus_override(&self, focus_m: Option<f32>) {
        *self.focus_override.lock().unwrap() = focus_m.filter(|m| m.is_finite() && *m > 0.05);
    }

    /// Upload per-frame camera lens parameters before encoding.
    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, out_size: (u32, u32), nightness: f32, params: DofParams) {
        self.enabled.store(params.enabled, std::sync::atomic::Ordering::Relaxed);
        let (w, h) = (out_size.0.max(2), out_size.1.max(2));
        if !params.enabled {
            *self.written.lock().unwrap() = None;
            return;
        }
        let hw = w.div_ceil(2).max(1);
        let hh = h.div_ceil(2).max(1);
        let tw = hw.div_ceil(8).max(1);
        let th = hh.div_ceil(8).max(1);
        let tan_half_y = (0.5 * cam.fov_y_deg as f64).to_radians().tan().max(0.05);
        let f_mm = 12.0 / tan_half_y; // 24 mm vertical sensor height -> 24.6 mm at 52 deg
        let focal_scale = ((f_mm / REF_FOCAL_MM).powi(2)).clamp(0.5, 2.5) as f32;
        let scale_y = h as f32 / 1080.0;
        let max_r_half = (0.5 * params.max_radius_px.clamp(1.0, 16.0) * scale_y).max(0.5);
        let deadzone_half = (0.5 * params.deadzone_px.clamp(0.0, 4.0) * scale_y).max(0.0);
        let override_m = params.focus_override_m.or_else(|| *self.focus_override.lock().unwrap());
        let override_d = override_m.filter(|m| m.is_finite() && *m > 0.05).map_or(0.0, |m| 1.0 / m);
        let nightness = nightness.max(params.nightness).clamp(0.0, 1.0);
        let indoor_scale = if params.indoor_crisp && override_d <= 0.0 { 0.25 } else { 1.0 };
        let coc_scale = focal_scale * aperture_scale(crate::cine_post::cinematic_surfaces(), nightness, override_d) * indoor_scale;
        let cfg_w = if params.indoor_crisp && override_d <= 0.0 { 2.0 } else { 1.0 };
        let u = DofUniform {
            size: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
            half: [hw as f32, hh as f32, tw as f32, th as f32],
            lens: [cam.near.max(0.05), cam.far.max(cam.near + 1.0), coc_scale, override_d],
            cfg: [max_r_half, deadzone_half, nightness, cfg_w],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        *self.written.lock().unwrap() = Some((w, h));
    }

    fn ensure(&self, size: (u32, u32)) {
        let mut g = self.targets.lock().unwrap();
        if g.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let d = &self.device;
        let half = (size.0.div_ceil(2).max(1), size.1.div_ceil(2).max(1));
        let tiles = (half.0.div_ceil(8).max(1), half.1.div_ceil(8).max(1));
        let tex = |label: &str, s: (u32, u32), format, extra: wgpu::TextureUsages| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: s.0, height: s.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | extra,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let none = wgpu::TextureUsages::empty();
        let prep_far = tex("dof-prep-far", half, HDR_FORMAT, none);
        let prep_near = tex("dof-prep-near", half, HDR_FORMAT, none);
        let tile_raw = tex("dof-tile-raw", tiles, TILE_FORMAT, none);
        let tile_dilated = tex("dof-tile-dilated", tiles, TILE_FORMAT, none);
        let far_layer = tex("dof-far", half, HDR_FORMAT, none);
        let near_layer = tex("dof-near", half, HDR_FORMAT, none);
        let out = tex("dof-out", size, HDR_FORMAT, wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT);

        let u0 = wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() };
        let dilate_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dof-dilate-bg"),
            layout: &self.bgl[2],
            entries: &[u0.clone(), tv(9, &tile_raw), tv(8, &tile_dilated)],
        });
        let gather_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dof-gather-bg"),
            layout: &self.bgl[3],
            entries: &[u0, tv(9, &tile_dilated), tv(10, &prep_far), tv(11, &prep_near), tv(12, &far_layer), tv(13, &near_layer)],
        });
        let px = |s: (u32, u32)| s.0 as u64 * s.1 as u64;
        let bytes = px(half) * 8 * 4 + px(tiles) * 8 * 2 + px(size) * 8;
        *g = Some(Targets {
            size,
            half,
            tiles,
            prep_far,
            prep_near,
            _tile_raw: tile_raw,
            tile_dilated,
            far_layer,
            near_layer,
            out,
            dilate_bg,
            gather_bg,
            binds: Vec::new(),
            bytes,
        });
    }

    /// Encode the 3-pass DoF chain onto `src` -> `Some(dof_out)` when active,
    /// or write an empty `Q_DOF` timestamp span and return `None` when disabled.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        sky_buf: &wgpu::Buffer,
        out_size: (u32, u32),
        lts: lighting::Ts<'_>,
    ) -> Option<wgpu::TextureView> {
        let on = self.enabled.load(std::sync::atomic::Ordering::Relaxed);
        let dt = depth.texture();
        let size = (out_size.0.max(2), out_size.1.max(2));
        if !on || *self.written.lock().unwrap() != Some(size) || dt.sample_count() != 1 || !dt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) {
            lighting::empty_span(enc, lts, lighting::Q_DOF, "dof (off)");
            return None;
        }
        self.ensure(size);
        let mut g = self.targets.lock().unwrap();
        let t = g.as_mut().unwrap();
        let st = src.texture();
        let idx = match t.binds.iter().position(|b| &b.src == st && &b.depth == dt && &b.sky == sky_buf) {
            Some(i) => i,
            None => {
                let d = &self.device;
                let u0 = wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() };
                let autofocus = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("dof-af-bg"),
                    layout: &self.bgl[0],
                    entries: &[
                        u0.clone(),
                        wgpu::BindGroupEntry { binding: 1, resource: sky_buf.as_entire_binding() },
                        tv(2, depth),
                        wgpu::BindGroupEntry { binding: 3, resource: self.state.as_entire_binding() },
                    ],
                });
                let coc_down = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("dof-coc-bg"),
                    layout: &self.bgl[1],
                    entries: &[
                        u0.clone(),
                        tv(2, depth),
                        wgpu::BindGroupEntry { binding: 4, resource: self.state.as_entire_binding() },
                        tv(5, src),
                        tv(6, &t.prep_far),
                        tv(7, &t.prep_near),
                        tv(8, &t._tile_raw),
                    ],
                });
                let composite = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("dof-comp-bg"),
                    layout: &self.bgl[4],
                    entries: &[
                        u0,
                        tv(2, depth),
                        wgpu::BindGroupEntry { binding: 4, resource: self.state.as_entire_binding() },
                        tv(5, src),
                        tv(9, &t.tile_dilated),
                        tv(10, &t.prep_far),
                        tv(14, &t.far_layer),
                        tv(15, &t.near_layer),
                        tv(16, &t.out),
                    ],
                });
                if t.binds.len() >= 8 {
                    t.binds.remove(0);
                }
                t.binds.push(CachedBinds { src: st.clone(), depth: dt.clone(), sky: sky_buf.clone(), autofocus, coc_down, composite });
                t.binds.len() - 1
            }
        };

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("dof"),
                timestamp_writes: lighting::compute_writes(lts, lighting::Q_DOF),
            });
            pass.set_pipeline(&self.pipes[0]);
            pass.set_bind_group(0, &t.binds[idx].autofocus, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.pipes[1]);
            pass.set_bind_group(0, &t.binds[idx].coc_down, &[]);
            pass.dispatch_workgroups(t.half.0.div_ceil(8), t.half.1.div_ceil(8), 1);

            pass.set_pipeline(&self.pipes[2]);
            pass.set_bind_group(0, &t.dilate_bg, &[]);
            pass.dispatch_workgroups(t.tiles.0.div_ceil(8), t.tiles.1.div_ceil(8), 1);

            pass.set_pipeline(&self.pipes[3]);
            pass.set_bind_group(0, &t.gather_bg, &[]);
            pass.dispatch_workgroups(t.half.0.div_ceil(8), t.half.1.div_ceil(8), 1);

            pass.set_pipeline(&self.pipes[4]);
            pass.set_bind_group(0, &t.binds[idx].composite, &[]);
            pass.dispatch_workgroups(t.size.0.div_ceil(8), t.size.1.div_ceil(8), 1);
        }

        Some(t.out.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn cinematic_surfaces_only_stop_down_daylight_autofocus() {
        assert_eq!(aperture_scale(true, 0.0, 0.0), 0.25);
        assert_eq!(aperture_scale(true, 0.5, 0.0), 0.625);
        assert_eq!(aperture_scale(true, 1.0, 0.0), 1.0);
        for night in [0.0, 0.5, 1.0] {
            assert_eq!(aperture_scale(false, night, 0.0), 1.0);
            assert_eq!(aperture_scale(true, night, 0.5), 1.0);
        }
    }

    #[test]
    fn dof_shader_validates_and_structs_match() {
        validate_dof_shader();
    }

    #[test]
    fn anamorphic_dof_preserves_the_pass_layout() {
        let f = crate::look::ShaderFeatures { anamorphic: true, ..crate::look::ShaderFeatures::ALL };
        crate::look::with_shader_features(f, validate_dof_shader);
    }

    fn validate_dof_shader() {
        let src = shader_source();
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("dof.wgsl: {}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("dof.wgsl validate: {e:?}"));
        let (_, ty) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("DofUniform")).expect("DofUniform");
        let naga::TypeInner::Struct { span, .. } = &ty.inner else { panic!("DofUniform struct") };
        assert_eq!(*span as usize, std::mem::size_of::<DofUniform>());
        let (_, st) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("DofState")).expect("DofState");
        let naga::TypeInner::Struct { span: sspan, .. } = &st.inner else { panic!("DofState struct") };
        assert_eq!(*sspan as u64, DOF_STATE_BYTES);
        for entry in ["dof_autofocus", "dof_coc_down", "dof_dilate", "dof_gather", "dof_composite"] {
            assert!(module.entry_points.iter().any(|e| e.name == entry), "missing entry {entry}");
        }
    }

    /// GPU test: blurred near foreground bleeds smoothly across a sharp in-focus
    /// background silhouette (no hard cutout), sharp foreground does NOT receive
    /// background bleed, and `.a` distance encoding is preserved verbatim.
    #[test]
    fn dof_near_foreground_bleeds_over_sharp_background_without_bg_bleed() {
        let opts = crate::GpuOptions::default();
        let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
            return;
        };
        let d = &ctx.device;
        let q = &ctx.queue;
        let (w, h) = (128u32, 540u32);
        let cam = Camera::new(glam::Vec3::ZERO, 0.0, 0.0, w as f32 / h as f32);
        let rev_z = |z_m: f32| -> f32 { cam.near / (cam.far - cam.near) * (cam.far / z_m - 1.0) };

        let make_pass = |anamorphic| {
            let f = crate::look::ShaderFeatures { anamorphic, ..crate::look::ShaderFeatures::ALL };
            crate::look::with_shader_features(f, || DofPass::new(d))
        };
        let dof = make_pass(false);
        let sky_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dof-test-sky"),
            size: std::mem::size_of::<crate::sky::SkyUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let depth_copy_shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dof-test-depth-blit"),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var src_d: texture_2d<f32>;\n\
                 @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {\n\
                   let x = f32(i32(i & 1u) * 4 - 1); let y = f32(i32(i >> 1u) * 4 - 1);\n\
                   return vec4<f32>(x, y, 0.0, 1.0);\n\
                 }\n\
                 @fragment fn fs(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {\n\
                   return textureLoad(src_d, vec2<i32>(p.xy), 0).r;\n\
                 }\n"
                    .into(),
            ),
        });
        let depth_copy_pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("dof-test-depth-pipe"),
            layout: None,
            vertex: wgpu::VertexState { module: &depth_copy_shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &depth_copy_shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[] }),
            multiview_mask: None,
            cache: None,
        });
        let run_case = |dof: &DofPass, left_z: f32, right_z: f32, focus_m: f32| -> Vec<[f32; 4]> {
            let src_tex = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("dof-test-src"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let depth_stage = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("dof-test-depth-stage"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let depth_tex = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("dof-test-depth"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            // Left half = bright red (1, 0, 0), alpha = 12.0; Right half = bright green (0, 1, 0), alpha = 42.0
            let f16 = crate::ambient_bake::f16_bits;
            let mut src_bytes = Vec::with_capacity((w * h * 8) as usize);
            let mut depth_bytes = Vec::with_capacity((w * h * 4) as usize);
            let (dl, dr) = (rev_z(left_z), rev_z(right_z));
            for _y in 0..h {
                for x in 0..w {
                    let left = x < w / 2;
                    let px = if left { [f16(1.0), f16(0.0), f16(0.0), f16(12.0)] } else { [f16(0.0), f16(1.0), f16(0.0), f16(42.0)] };
                    for v in px {
                        src_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    depth_bytes.extend_from_slice(&(if left { dl } else { dr }).to_le_bytes());
                }
            }
            q.write_texture(
                src_tex.as_image_copy(),
                &src_bytes,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            q.write_texture(
                depth_stage.as_image_copy(),
                &depth_bytes,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            dof.update(
                q,
                &cam,
                (w, h),
                0.0,
                DofParams { enabled: true, focus_override_m: Some(focus_m), max_radius_px: DEFAULT_MAX_RADIUS_PX, deadzone_px: DEFAULT_DEADZONE_PX, nightness: 0.0, indoor_crisp: false },
            );
            let src_v = src_tex.create_view(&Default::default());
            let depth_stage_v = depth_stage.create_view(&Default::default());
            let depth_v = depth_tex.create_view(&Default::default());
            let depth_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dof-test-depth-bg"),
                layout: &depth_copy_pipe.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&depth_stage_v) }],
            });
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dof-test-depth-blit"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_v,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rp.set_pipeline(&depth_copy_pipe);
                rp.set_bind_group(0, &depth_bg, &[]);
                rp.draw(0..3, 0..1);
            }
            let out_v = dof.encode(&mut enc, &src_v, &depth_v, &sky_buf, (w, h), None).expect("dof output");
            assert!(out_v.texture().usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT), "dof-out must support RENDER_ATTACHMENT for downstream overlays");
            let row = (w * 8).div_ceil(256) * 256;
            let read = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dof-test-read"),
                size: (row * h) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_texture_to_buffer(
                out_v.texture().as_image_copy(),
                wgpu::TexelCopyBufferInfo { buffer: &read, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            q.submit([enc.finish()]);
            let raw = crate::read_mapped(&ctx, &read).unwrap();
            let f16_to_f32 = |bits: u16| -> f32 {
                let s = ((bits >> 15) & 1) as u32;
                let e = ((bits >> 10) & 0x1f) as i32;
                let m = (bits & 0x3ff) as u32;
                let val = if e == 0 { (m as f32) * 2f32.powi(-24) } else { (1.0 + m as f32 / 1024.0) * 2f32.powi(e - 15) };
                if s != 0 { -val } else { val }
            };
            let mut out = Vec::with_capacity((w * h) as usize);
            for y in 0..h as usize {
                let slice = &raw[y * row as usize..y * row as usize + (w * 8) as usize];
                for chunk in slice.chunks_exact(8) {
                    let u = |o| u16::from_le_bytes([chunk[o], chunk[o + 1]]);
                    out.push([f16_to_f32(u(0)), f16_to_f32(u(2)), f16_to_f32(u(4)), f16_to_f32(u(6))]);
                }
            }
            out
        };

        // Case 1: Near blurred red foreground (0.6 m) against sharp green background (20 m, focused at 20 m).
        // Red foreground MUST bleed smoothly across x = w/2 + 2 onto the sharp green background!
        let px_near = run_case(&dof, 0.6, 20.0, 20.0);
        let mid_y = (h / 2) as usize;
        let bg_near_edge = px_near[mid_y * w as usize + (w / 2 + 2) as usize];
        let bg_far_right = px_near[mid_y * w as usize + (w - 4) as usize];
        assert!(bg_near_edge[0] > 0.05 && bg_near_edge[1] > 0.1, "near foreground must bleed softly over sharp background: {bg_near_edge:?}");
        assert!(bg_far_right[0] < 0.01 && bg_far_right[1] > 0.99, "distant sharp background stays untouched: {bg_far_right:?}");
        assert!((bg_near_edge[3] - 42.0).abs() < 0.2, "alpha must be preserved verbatim: {bg_near_edge:?}");

        // Case 2: Sharp red foreground (1.5 m, focused at 1.5 m) against blurred green far background (200 m).
        // Blurred far background MUST NOT bleed onto the sharp red foreground!
        let px_far = run_case(&dof, 1.5, 200.0, 1.5);
        let fg_near_edge = px_far[mid_y * w as usize + (w / 2 - 2) as usize];
        assert!(fg_near_edge[0] > 0.99 && fg_near_edge[1] < 0.01, "blurred background must not bleed onto sharp foreground: {fg_near_edge:?}");
        assert!((fg_near_edge[3] - 12.0).abs() < 0.2, "foreground alpha must be preserved verbatim: {fg_near_edge:?}");

        // Compare the red foreground's horizontal spread over all tap rotations.
        let oval = make_pass(true);
        let narrower = run_case(&oval, 0.6, 20.0, 20.0);
        let spill = |image: &[[f32; 4]]| -> f32 {
            image.chunks_exact(w as usize).flat_map(|row| &row[(w / 2) as usize..]).map(|p| p[0]).sum()
        };
        let spread = spill(&narrower);
        assert!(spread > 0.0 && spread < spill(&px_near), "the oval must reduce horizontal foreground spread");
        let sharp = run_case(&oval, 1.5, 200.0, 1.5);
        let edge = sharp[mid_y * w as usize + (w / 2 - 2) as usize];
        assert!(edge[0] > 0.99 && edge[1] < 0.01 && (edge[3] - 12.0).abs() < 0.2, "the sharp foreground stays intact: {edge:?}");
    }
}
