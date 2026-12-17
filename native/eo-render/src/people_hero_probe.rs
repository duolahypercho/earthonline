//! Local 64x64 SF Street Reflection & 2nd-Order SH9 Bounce Probe (`--hero-probe`).
//!
//! Captures the real San Francisco scene (buildings, storefronts, night streetlights,
//! Bay Market interior shelves, sky) around the active close-up human/camera cluster
//! into a lightweight `64x64x6` Rgba16Float cubemap (amortized 1 face/frame, on cold start
//! and camera cuts > 10 m as well, ~0.12-0.18 ms/frame; captured round the eye while a hero
//! is drawn, after it moved 6 m).
//!
//! Convolved on the GPU into:
//! - 5 glossy mip levels (`64..4`) sampled by `people_hero_eye.wgsl` (wet corneas &
//!   tear menisci reflect the real local SF street, neon, sky & Bay Market interior!)
//! - 2nd-order cosine-convolved RGB Spherical Harmonics (`SH9`): its first row is the
//!   probe's place and validity the eyes read; the fill no longer takes the SH (a hero's
//!   diffuse light is the city's, people_hero_common.wgsl `hero_indirect_irradiance`).
//!
//! Zero cost (`0` bytes, `0` passes) when `HeroPeopleFeatures::hero_probe` is off (`medium`).

use crate::camera::frustum_planes;
use crate::probe::{PROBE_FORMAT, face_view_proj};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::sync::Mutex;

pub const HERO_PROBE_SIZE: u32 = 64;
pub const HERO_PROBE_MIPS: u32 = 5; // 64 -> 32 -> 16 -> 8 -> 4
pub const HERO_PROBE_NEAR_M: f32 = 0.22;
pub const HERO_PROBE_FAR_M: f32 = 90.0;
pub const HERO_PROBE_KIT_BOX_M: f32 = 45.0;
pub const HERO_PROBE_HYSTERESIS_M: f32 = 16.0;
pub const HERO_PROBE_CUT_M: f32 = 24.0;
pub const HERO_PROBE_DRAW_CAP: u32 = 512;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HProbeCullUniform {
    planes: [[f32; 4]; 6],
    cam: [f32; 4],
    object_count: u32,
    kit_box_m: f32,
    max_draws: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HProbeMetaUniform {
    pos_valid: [f32; 4],
}

fn preprocess_ifdef(src: &str, key: &str) -> String {
    let start_tag = format!("#ifdef_{key}");
    let end_tag = format!("#endif_{key}");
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
            if t != end_tag && !t.starts_with("#endif_") {
                continue;
            }
            continue;
        }
        if active {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub fn cull_shader_source() -> String {
    preprocess_ifdef(crate::wgsl!("people_hero_probe.wgsl"), "cull")
}

pub fn bake_shader_source() -> String {
    format!("{}\n{}", crate::look::look_common_source(), preprocess_ifdef(crate::wgsl!("people_hero_probe.wgsl"), "bake"))
}

struct State {
    front_pos: Option<Vec3>,
    hour: f64,
    sky_up: f64,
    /// Pending faces to capture this frame (`0..6`).
    pending_faces: Vec<u32>,
    /// Active amortized capture `(pos, next_face)`.
    capturing: Option<(Vec3, u32)>,
    /// Whether this frame completes a capture and runs fill+mip+SH9.
    finish_pos: Option<Vec3>,
    captures: u64,
}

pub struct HeroProbeInit<'a> {
    pub objects: &'a wgpu::Buffer,
    pub groups: &'a wgpu::Buffer,
    pub object_count: u32,
    pub look_buf: &'a wgpu::Buffer,
    pub draw_module: &'a wgpu::ShaderModule,
    pub draw_layout: &'a wgpu::PipelineLayout,
    pub vertex_stride: u64,
    pub attrs: &'a [wgpu::VertexAttribute],
    pub depth_format: wgpu::TextureFormat,
}

pub struct HeroProbeGpu {
    _raw_tex: wgpu::Texture,
    raw_layers: [wgpu::TextureView; 6],
    _cube_tex: wgpu::Texture,
    pub cube_view: wgpu::TextureView,
    depth: wgpu::TextureView,
    pub frame_bufs: [wgpu::Buffer; 6],
    cull_bufs: [wgpu::Buffer; 6],
    meta_buf: wgpu::Buffer,
    draws: wgpu::Buffer,
    counters: wgpu::Buffer,
    pub sh_buf: wgpu::Buffer,
    cull_pipeline: wgpu::ComputePipeline,
    cull_bgs: [wgpu::BindGroup; 6],
    fill_pipeline: wgpu::ComputePipeline,
    mip_pipeline: wgpu::ComputePipeline,
    sh_pipeline: wgpu::ComputePipeline,
    fill_bg: wgpu::BindGroup,
    mip_bgs: Vec<wgpu::BindGroup>,
    sh_bg: wgpu::BindGroup,
    draw_pipeline: wgpu::RenderPipeline,
    /// the face pass's depth format (the resident lab builds it again).
    depth_format: wgpu::TextureFormat,
    object_count: u32,
    draw_cap: u32,
    state: Mutex<State>,
    pub bytes: u64,
}

impl HeroProbeGpu {
    /// (the resident lab) The pipelines built again from the WGSL in force: cull, fill, levels,
    /// SH; the face pass with `module` (the probes' lean city shader made again).
    pub(crate) fn lab_pipes_build(&self, d: &wgpu::Device, face: &crate::probe::LabFace, module: &wgpu::ShaderModule) -> ([wgpu::ComputePipeline; 4], wgpu::RenderPipeline) {
        use crate::lab::compute_again as again;
        let bake = bake_shader_source();
        (
            [
                again(d, &self.cull_pipeline, 1, "people_hero_probe_cull.wgsl", cull_shader_source(), "hprobe_cull"),
                again(d, &self.fill_pipeline, 1, "people_hero_probe_bake.wgsl", bake.clone(), "hprobe_fill"),
                again(d, &self.mip_pipeline, 1, "people_hero_probe_bake.wgsl", bake.clone(), "hprobe_mip"),
                again(d, &self.sh_pipeline, 1, "people_hero_probe_bake.wgsl", bake, "hprobe_sh"),
            ],
            crate::probe::face_pipeline(d, "hero-probe-face-draw", &face.1, module, face.2, &face.3, self.depth_format, PROBE_FORMAT),
        )
    }

    /// (the resident lab) Capture with `p` from now on; returns the pipelines used until now.
    pub(crate) fn lab_pipes_swap(&mut self, ([a, b, c, e], f): ([wgpu::ComputePipeline; 4], wgpu::RenderPipeline)) -> ([wgpu::ComputePipeline; 4], wgpu::RenderPipeline) {
        use std::mem::replace as r;
        ([r(&mut self.cull_pipeline, a), r(&mut self.fill_pipeline, b), r(&mut self.mip_pipeline, c), r(&mut self.sh_pipeline, e)], r(&mut self.draw_pipeline, f))
    }

    pub fn new(d: &wgpu::Device, init: &HeroProbeInit<'_>) -> Self {
        let size = HERO_PROBE_SIZE;
        let draw_cap = init.object_count.clamp(1, HERO_PROBE_DRAW_CAP);
        let tex_desc = |label, mips, usage| wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PROBE_FORMAT,
            usage,
            view_formats: &[],
        };
        let raw_tex = d.create_texture(&tex_desc("hero-probe-raw", 1, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING));
        let raw_layers = std::array::from_fn(|f| {
            raw_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: f as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        let raw_array = raw_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let cube_tex = d.create_texture(&tex_desc("hero-probe-cube", HERO_PROBE_MIPS, wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING));
        let cube_view = cube_tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let mip_views: Vec<wgpu::TextureView> = (0..HERO_PROBE_MIPS)
            .map(|m| {
                cube_tex.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    base_mip_level: m,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let depth_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("hero-probe-depth"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: init.depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth = depth_tex.create_view(&Default::default());

        let frame_bufs = std::array::from_fn(|f| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if f == 0 { "hero-probe-frame" } else { "hero-probe-frame-n" }),
                size: 160,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let cull_bufs = std::array::from_fn(|_| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hero-probe-cull"),
                size: std::mem::size_of::<HProbeCullUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let meta_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-probe-meta"),
            size: std::mem::size_of::<HProbeMetaUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draws = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-probe-draws"),
            size: draw_cap as u64 * crate::DRAW_ARGS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let counters = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-probe-counters"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sh_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-probe-sh9"),
            size: 10 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let cs = wgpu::ShaderStages::COMPUTE;
        let cull_mod = crate::pipeline_threads::module(d, Some("people_hero_probe_cull.wgsl"), &cull_shader_source());
        let cull_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-probe-cull-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let cull_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero-probe-cull-layout"), bind_group_layouts: &[Some(&cull_bgl)], immediate_size: 0 });
        let cull_pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hero-probe-cull"),
            layout: Some(&cull_layout),
            module: &cull_mod,
            entry_point: Some("hprobe_cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cull_bgs = std::array::from_fn(|f| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hero-probe-cull-bg"),
                layout: &cull_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cull_bufs[f].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: init.objects.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: init.groups.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: draws.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: counters.as_entire_binding() },
                ],
            })
        });

        let bake_mod = crate::pipeline_threads::module(d, Some("people_hero_probe_bake.wgsl"), &bake_shader_source());
        let bake_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-probe-bake-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: cs, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: cs, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: PROBE_FORMAT, view_dimension: wgpu::TextureViewDimension::D2Array }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let bake_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero-probe-bake-layout"), bind_group_layouts: &[Some(&bake_bgl)], immediate_size: 0 });
        let make_cs = |label, entry| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&bake_layout),
                module: &bake_mod,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let sh_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-probe-sh-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: cs, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let sh_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero-probe-sh-layout"), bind_group_layouts: &[Some(&sh_bgl)], immediate_size: 0 });
        let fill_pipeline = make_cs("hero-probe-fill", "hprobe_fill");
        let mip_pipeline = make_cs("hero-probe-mip", "hprobe_mip");
        let sh_pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hero-probe-sh"),
            layout: Some(&sh_layout),
            module: &bake_mod,
            entry_point: Some("hprobe_sh"),
            compilation_options: Default::default(),
            cache: None,
        });

        let make_bake_bg = |src: &wgpu::TextureView, dst: &wgpu::TextureView| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hero-probe-bake-bg"),
                layout: &bake_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: init.look_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(dst) },
                    wgpu::BindGroupEntry { binding: 3, resource: sh_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: meta_buf.as_entire_binding() },
                ],
            })
        };
        let fill_bg = make_bake_bg(&raw_array, &mip_views[0]);
        let mip_bgs = (1..HERO_PROBE_MIPS as usize).map(|m| make_bake_bg(&mip_views[m - 1], &mip_views[m])).collect();
        // Reduce 16x16x6 (mip 2) into 2nd-order cosine-convolved SH9 (read-only on cube_tex!)
        let sh_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-probe-sh-bg"),
            layout: &sh_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: init.look_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&mip_views[2.min(mip_views.len() - 1)]) },
                wgpu::BindGroupEntry { binding: 3, resource: sh_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: meta_buf.as_entire_binding() },
            ],
        });

        let draw_pipeline = crate::probe::face_pipeline(d, "hero-probe-face-draw", init.draw_layout, init.draw_module, init.vertex_stride, init.attrs, init.depth_format, PROBE_FORMAT);

        let mip_bytes: u64 = (0..HERO_PROBE_MIPS).map(|m| ((size >> m).max(1) as u64).pow(2) * 8 * 6).sum();
        let bytes = size as u64 * size as u64 * 8 * 6 + mip_bytes + size as u64 * size as u64 * 4 + draw_cap as u64 * crate::DRAW_ARGS_BYTES + 2048;

        Self {
            _raw_tex: raw_tex,
            raw_layers,
            _cube_tex: cube_tex,
            cube_view,
            depth,
            frame_bufs,
            cull_bufs,
            meta_buf,
            draws,
            counters,
            sh_buf,
            cull_pipeline,
            cull_bgs,
            fill_pipeline,
            mip_pipeline,
            sh_pipeline,
            fill_bg,
            mip_bgs,
            sh_bg,
            draw_pipeline,
            depth_format: init.depth_format,
            object_count: init.object_count,
            draw_cap,
            state: Mutex::new(State { front_pos: None, hour: f64::NAN, sky_up: f64::NAN, pending_faces: Vec::new(), capturing: None, finish_pos: None, captures: 0 }),
            bytes,
        }
    }

    pub fn captures(&self) -> u64 {
        self.state.lock().unwrap().captures
    }

    pub fn reset(&self) {
        let mut s = self.state.lock().unwrap();
        s.front_pos = None;
        s.capturing = None;
        s.pending_faces.clear();
        s.finish_pos = None;
    }

    /// Defer this frame's hero-probe face capture to the next frame when sun cascades,
    /// far shadows, or the main scene probe already run (never defers cold start so
    /// initial captures and still warmups complete on frame 6).
    pub fn defer_this_frame(&self) {
        let mut s = self.state.lock().unwrap();
        if s.front_pos.is_none() || s.pending_faces.is_empty() {
            return;
        }
        let first_face = s.pending_faces[0];
        let pos = s.finish_pos.or_else(|| s.capturing.map(|(p, _)| p));
        if let Some(p) = pos {
            s.capturing = Some((p, first_face));
        }
        s.pending_faces.clear();
        s.finish_pos = None;
    }

    /// Schedule local probe face update(s) around `anchor` (nearest active human cluster eye height,
    /// falling back to `cam.eye`). Uses 1-face/frame amortization during smooth motion, and a full
    /// 6-face burst on cold start or >10 m camera teleport cuts.
    pub fn update(&self, queue: &wgpu::Queue, anchor: Vec3, hour: f64, sky_up: f64, on: bool, frame_template: &[f32; 40]) {
        let mut s = self.state.lock().unwrap();
        s.pending_faces.clear();
        s.finish_pos = None;
        if !on {
            return;
        }
        let cold_or_cut = s.front_pos.is_none_or(|p| p.distance(anchor) > HERO_PROBE_CUT_M);
        let clock_moved = !s.hour.is_finite() || (hour - s.hour).abs() > 0.10;
        let sky_moved = !s.sky_up.is_finite() || (sky_up - s.sky_up).abs() > 0.12 * s.sky_up.abs().max(1e-6);

        let write_face = |face: u32, pos: Vec3| {
            let vp = face_view_proj(pos, face, HERO_PROBE_NEAR_M, HERO_PROBE_FAR_M);
            let planes = frustum_planes(vp).map(|p| p.to_array());
            let cull = HProbeCullUniform {
                planes,
                cam: [pos.x, pos.y, pos.z, HERO_PROBE_FAR_M],
                object_count: self.object_count,
                kit_box_m: HERO_PROBE_KIT_BOX_M,
                max_draws: self.draw_cap,
                pad: 0,
            };
            queue.write_buffer(&self.cull_bufs[face as usize], 0, bytemuck::bytes_of(&cull));
            let mut fu = *frame_template;
            fu[..16].copy_from_slice(&vp.to_cols_array());
            fu[16..20].copy_from_slice(&[pos.x, pos.y, pos.z, 1.0]);
            fu[32..36].copy_from_slice(&[0.0; 4]);
            fu[38] = 1.0; // probe pass flag: no screen-space AO, fog by distance
            queue.write_buffer(&self.frame_bufs[face as usize], 0, bytemuck::cast_slice(&fu));
        };

        if cold_or_cut && s.capturing.is_none_or(|(p, _)| p.distance(anchor) > HERO_PROBE_CUT_M) {
            // A new place (first use, or the eye jumped): a capture there from its first face, one
            // face a frame as any other. Six faces in one frame (12,288 indirect draws) hitched the
            // frame a hero first came into view; the probe the shaders read stays the last one
            // (weighted by distance) until this one is whole.
            s.capturing = Some((anchor, 0));
            s.hour = hour;
            s.sky_up = sky_up;
        }
        if s.capturing.is_none() {
            let moved = s.front_pos.is_none_or(|p| p.distance(anchor) > HERO_PROBE_HYSTERESIS_M);
            if moved || clock_moved || sky_moved {
                s.capturing = Some((anchor, 0));
                s.hour = hour;
                s.sky_up = sky_up;
            }
        }
        if let Some((pos, face)) = s.capturing {
            write_face(face, pos);
            s.pending_faces.push(face);
            if face == 5 {
                s.finish_pos = Some(pos);
                s.capturing = None;
                queue.write_buffer(&self.meta_buf, 0, bytemuck::bytes_of(&HProbeMetaUniform { pos_valid: [pos.x, pos.y, pos.z, 1.0] }));
            } else {
                s.capturing = Some((pos, face + 1));
            }
        }
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, vertex: &wgpu::Buffer, index: &wgpu::Buffer, draw_bgs: &[wgpu::BindGroup; 6], look: &crate::look::LookGpu) {
        let (faces, finish_pos) = {
            let mut s = self.state.lock().unwrap();
            let faces = std::mem::take(&mut s.pending_faces);
            let finish = s.finish_pos.take();
            (faces, finish)
        };
        if faces.is_empty() {
            return;
        }
        for face in faces {
            crate::clear_list(enc, &self.draws, 0, self.draw_cap, crate::DRAW_ARGS_BYTES);
            enc.clear_buffer(&self.counters, 0, None);
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hero-probe-cull"), timestamp_writes: None });
                cpass.set_pipeline(&self.cull_pipeline);
                cpass.set_bind_group(0, &self.cull_bgs[face as usize], &[]);
                cpass.dispatch_workgroups(self.object_count.div_ceil(64).max(1), 1, 1);
            }
            {
                let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("hero-probe-face"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.raw_layers[face as usize],
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&self.draw_pipeline);
                rpass.set_bind_group(0, &draw_bgs[face as usize], &[]);
                look.bind_main(&mut rpass);
                rpass.set_vertex_buffer(0, vertex.slice(..));
                rpass.set_index_buffer(index.slice(..), wgpu::IndexFormat::Uint32);
                rpass.multi_draw_indexed_indirect(&self.draws, 0, self.draw_cap);
            }
        }
        if let Some(pos) = finish_pos {
            let size = HERO_PROBE_SIZE;
            {
                let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hero-probe-bake"), timestamp_writes: None });
                cpass.set_pipeline(&self.fill_pipeline);
                cpass.set_bind_group(0, &self.fill_bg, &[]);
                cpass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), 6);
                cpass.set_pipeline(&self.mip_pipeline);
                for (m, bg) in self.mip_bgs.iter().enumerate() {
                    let ms = (size >> (m + 1)).max(1);
                    cpass.set_bind_group(0, bg, &[]);
                    cpass.dispatch_workgroups(ms.div_ceil(8), ms.div_ceil(8), 6);
                }
                cpass.set_pipeline(&self.sh_pipeline);
                cpass.set_bind_group(0, &self.sh_bg, &[]);
                cpass.dispatch_workgroups(1, 1, 1);
            }
            let mut s = self.state.lock().unwrap();
            s.front_pos = Some(pos);
            s.captures += 1;
        }
    }
}

/// CPU reference 2nd-order cosine-convolved SH9 irradiance evaluation (mirrors `hero_probe_sh` in WGSL).
pub fn eval_sh9_irradiance(sh: &[[f32; 3]; 9], n: Vec3) -> [f32; 3] {
    let d = n.normalize_or(Vec3::Y);
    let y = [
        0.282095,
        0.488603 * d.y,
        0.488603 * d.z,
        0.488603 * d.x,
        1.092548 * d.x * d.y,
        1.092548 * d.y * d.z,
        0.315392 * (3.0 * d.z * d.z - 1.0),
        1.092548 * d.x * d.z,
        0.546274 * (d.x * d.x - d.y * d.y),
    ];
    let mut out = [0.0f32; 3];
    for j in 0..9 {
        out[0] += sh[j][0] * y[j];
        out[1] += sh[j][1] * y[j];
        out[2] += sh[j][2] * y[j];
    }
    [out[0].max(0.0), out[1].max(0.0), out[2].max(0.0)]
}
