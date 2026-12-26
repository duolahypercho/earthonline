//! (`--car-tyre-fx`; off by default) Draws the rubber sliding tyres leave and the smoke and dust
//! off them, in the city pass after the mesh decals: depth tested, never written. Two fixed
//! buffers, [`MARKS`] x 48 B and [`PUFFS`] x 48 B (108 KB), and one draw each. Made only when
//! there is something to draw.

use std::sync::atomic::{AtomicU32, Ordering};

pub const MARKS: usize = 2048;
pub const PUFFS: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Mark {
    pub from_hw: [f32; 4],
    pub to_dark: [f32; 4],
    pub normal: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Puff {
    pub at_radius: [f32; 4],
    pub albedo_alpha: [f32; 4],
    pub ground: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    light: [f32; 4],
}

pub struct TyreFxGpu {
    marks_pipe: wgpu::RenderPipeline,
    puffs_pipe: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    marks: wgpu::Buffer,
    puffs: wgpu::Buffer,
    bg: wgpu::BindGroup,
    count: [AtomicU32; 2],
}

impl TyreFxGpu {
    pub fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat, msaa: u32) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let storage = wgpu::BufferBindingType::Storage { read_only: true };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tyre-fx-bgl"),
            entries: &[entry(0, wgpu::BufferBindingType::Uniform), entry(1, storage), entry(2, storage)],
        });
        let buffer = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size as u64, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
        };
        let uniforms = buffer("tyre-fx-uniforms", std::mem::size_of::<Uniforms>(), wgpu::BufferUsages::UNIFORM);
        let marks = buffer("tyre-fx-marks", MARKS * std::mem::size_of::<Mark>(), wgpu::BufferUsages::STORAGE);
        let puffs = buffer("tyre-fx-puffs", PUFFS * std::mem::size_of::<Puff>(), wgpu::BufferUsages::STORAGE);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tyre-fx-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: marks.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: puffs.as_entire_binding() },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("tyre-fx-layout"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("tyre_fx.wgsl"), source: wgpu::ShaderSource::Wgsl(crate::wgsl!("tyre_fx.wgsl").into()) });
        // rubber multiplies what is there, so sun, shade, night and fog need no work of their own
        let multiply = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::Src, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let pipe = |label, vs, fs, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: color_format, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    // reversed Z, as the mesh decals
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 },
                }),
                multisample: wgpu::MultisampleState { count: msaa.max(1), mask: !0, alpha_to_coverage_enabled: false },
                multiview_mask: None,
                cache: None,
            })
        };
        let marks_pipe = pipe("tyre-marks", "mark_vs", "mark_fs", multiply);
        let puffs_pipe = pipe("tyre-puffs", "puff_vs", "puff_fs", wgpu::BlendState::ALPHA_BLENDING);
        Self { marks_pipe, puffs_pipe, uniforms, marks, puffs, bg, count: Default::default() }
    }

    pub fn set(&self, queue: &wgpu::Queue, marks: &[Mark], puffs: &[Puff]) {
        let (m, p) = (marks.len().min(MARKS), puffs.len().min(PUFFS));
        if m > 0 {
            queue.write_buffer(&self.marks, 0, bytemuck::cast_slice(&marks[..m]));
        }
        if p > 0 {
            queue.write_buffer(&self.puffs, 0, bytemuck::cast_slice(&puffs[..p]));
        }
        self.count[0].store(m as u32, Ordering::Relaxed);
        self.count[1].store(p as u32, Ordering::Relaxed);
    }

    pub fn live(&self) -> bool {
        self.count.iter().any(|c| c.load(Ordering::Relaxed) > 0)
    }

    pub fn update_frame(&self, queue: &wgpu::Queue, view_proj: glam::Mat4, cam: glam::Vec3, sun_dir: glam::Vec3, sun: [f32; 3], sky: [f32; 3]) {
        // a soft cloud scatters the sky's light and what of the sun comes down on it
        let up = sun_dir.y.max(0.0);
        let light: [f32; 3] = std::array::from_fn(|k| (sky[k] + 0.5 * up * sun[k]) / std::f32::consts::PI);
        let u = Uniforms { view_proj: view_proj.to_cols_array_2d(), cam_pos: [cam.x, cam.y, cam.z, 1.0], light: [light[0], light[1], light[2], 0.0] };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&u));
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        let [marks, puffs] = [0, 1].map(|k| self.count[k].load(Ordering::Relaxed));
        pass.set_bind_group(0, &self.bg, &[]);
        if marks > 0 {
            pass.set_pipeline(&self.marks_pipe);
            pass.draw(0..6, 0..marks);
        }
        if puffs > 0 {
            pass.set_pipeline(&self.puffs_pipe);
            pass.draw(0..6, 0..puffs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tyre_fx_shader_validates_in_naga_and_msl() {
        let src = crate::wgsl!("tyre_fx.wgsl");
        let module = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("tyre_fx.wgsl: {}", e.emit_to_string(src)));
        let info = wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .expect("tyre_fx.wgsl validates");
        #[cfg(target_os = "macos")]
        {
            let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            wgpu::naga::back::msl::write_string(&module, &info, &opts, &wgpu::naga::back::msl::PipelineOptions::default()).expect("tyre_fx.wgsl translates to MSL");
        }
        #[cfg(not(target_os = "macos"))]
        let _ = info;
        assert_eq!((std::mem::size_of::<Mark>(), std::mem::size_of::<Puff>()), (48, 48));
    }
}
