//! (`--decals-by-cause`, Priority 6 / SU3) Depth-biased Mesh Decal pass.
//!
//! Renders world-oriented decal quads (manhole covers, storm grates, worn doorway
//! thresholds, wall utility plaques, street stencils, seam patches) in the opaque-end
//! HDR pass with reversed-Z `GreaterEqual` + positive depth bias (zero z-fighting,
//! zero depth write, premultiplied alpha blending), lit by the scene's sun/ambient rig.

use bytemuck::{Pod, Zeroable};
use std::sync::Mutex;

/// Maximum authored/procedural mesh decals buffered per scene.
pub const MAX_MESH_DECALS: usize = 8192;

pub const DECAL_KIND_GRATE: u32 = 0;
pub const DECAL_KIND_MANHOLE: u32 = 1;
pub const DECAL_KIND_THRESHOLD: u32 = 2;
pub const DECAL_KIND_PLAQUE: u32 = 3;
pub const DECAL_KIND_STAIN: u32 = 4;

/// GPU instance record for one world-space Mesh Decal (64 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MeshDecal {
    /// World center (`xyz`) and kind (`w` as f32 bits of `u32`).
    pub center_kind: [f32; 4],
    /// Unit surface normal (`xyz`) and half-width along tangent (`w`, metres).
    pub normal_hw: [f32; 4],
    /// Unit tangent (`xyz`) and half-height along bitangent (`w`, metres).
    pub tangent_hh: [f32; 4],
    /// Linear RGBA albedo tint (`rgb`) + roughness override (`a`, `0..1`).
    pub tint_rough: [f32; 4],
}

impl MeshDecal {
    pub fn new(
        center: [f32; 3],
        normal: [f32; 3],
        tangent: [f32; 3],
        half_extents: [f32; 2],
        kind: u32,
        tint: [f32; 3],
        rough: f32,
    ) -> Self {
        Self {
            center_kind: [center[0], center[1], center[2], f32::from_bits(kind)],
            normal_hw: [normal[0], normal[1], normal[2], half_extents[0]],
            tangent_hh: [tangent[0], tangent[1], tangent[2], half_extents[1]],
            tint_rough: [tint[0], tint[1], tint[2], rough.clamp(0.05, 1.0)],
        }
    }
}

/// Camera + lighting uniform for the Mesh Decal pass.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_col: [f32; 4],
    amb_col: [f32; 4],
}

pub struct MeshDecalsGpu {
    pipeline: wgpu::RenderPipeline,
    /// (the resident lab) the draw's builder, kept.
    lab: crate::lab::Builder<wgpu::RenderPipeline>,
    uniform_buf: wgpu::Buffer,
    instance_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    count: Mutex<u32>,
    /// The records before the manholes.
    others: Mutex<u32>,
}

impl MeshDecalsGpu {
    /// (the resident lab) The draw built again from the shader sources in force.
    pub(crate) fn lab_pipe_build(&self) -> Option<wgpu::RenderPipeline> {
        self.lab.as_ref().map(|b| b())
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipeline drawn with until now.
    pub(crate) fn lab_pipe_swap(&mut self, p: wgpu::RenderPipeline) -> wgpu::RenderPipeline {
        std::mem::replace(&mut self.pipeline, p)
    }

    pub fn new(device: &wgpu::Device, color_format: wgpu::TextureFormat, msaa: u32) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mesh-decals-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh-decals-uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh-decals-instances"),
            size: (MAX_MESH_DECALS * std::mem::size_of::<MeshDecal>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mesh-decals-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: instance_buf.as_entire_binding() },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh-decals-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        // (the resident lab keeps this builder to build the draw again)
        let (pipeline, lab) = {
            let (device, layout) = (device.clone(), layout.clone());
            crate::lab::built(move || {
        let device = &device;
        let src = crate::wgsl!("mesh_decals.wgsl");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh_decals.wgsl"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh-decals-pipe"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                // Reversed-Z: closer fragments have LARGER depth; positive bias avoids z-fighting.
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState { count: msaa.max(1), mask: !0, alpha_to_coverage_enabled: false },
            multiview_mask: None,
            cache: None,
        })
            })
        };
        Self { pipeline, lab, uniform_buf, instance_buf, bg, count: Mutex::new(0), others: Mutex::new(0) }
    }

    pub fn set_decals(&self, queue: &wgpu::Queue, decals: &[MeshDecal]) {
        // the manholes last, so `--iron-covers` can leave them out of the draw
        let mut list: Vec<MeshDecal> = decals[..decals.len().min(MAX_MESH_DECALS)].to_vec();
        list.sort_by_key(|d| d.center_kind[3].to_bits() == DECAL_KIND_MANHOLE);
        let n = list.len();
        if n > 0 {
            queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&list));
        }
        *self.count.lock().unwrap() = n as u32;
        *self.others.lock().unwrap() = list.iter().filter(|d| d.center_kind[3].to_bits() != DECAL_KIND_MANHOLE).count() as u32;
    }

    pub fn count(&self) -> u32 {
        *self.count.lock().unwrap()
    }

    pub fn update_frame(&self, queue: &wgpu::Queue, view_proj: glam::Mat4, cam_pos: glam::Vec3, sun_dir: glam::Vec3, sun_col: [f32; 3], amb_col: [f32; 3]) {
        let u = Uniforms {
            view_proj: view_proj.to_cols_array_2d(),
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            sun_col: [sun_col[0], sun_col[1], sun_col[2], 1.0],
            amb_col: [amb_col[0], amb_col[1], amb_col[2], 1.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        // (`--iron-covers`) the pavement draws its own covers (cc0.wgsl DK_MANHOLE); these
        // stood on the centre line, white with the sky's mirror and cut by the paint
        let iron = crate::lab::toggle_bool("iron_covers", crate::surface_wear::iron_covers());
        let n = if iron { *self.others.lock().unwrap() } else { self.count() };
        if n == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bg, &[]);
        pass.draw(0..6, 0..n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_decal_shader_validates_in_naga_and_msl() {
        let src = crate::wgsl!("mesh_decals.wgsl");
        let module = wgpu::naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("mesh_decals.wgsl: {}", e.emit_to_string(src)));
        let info = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("mesh_decals.wgsl validates");
        #[cfg(target_os = "macos")]
        {
            let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            wgpu::naga::back::msl::write_string(&module, &info, &opts, &wgpu::naga::back::msl::PipelineOptions::default())
                .expect("mesh_decals.wgsl translates to MSL");
        }
        #[cfg(not(target_os = "macos"))]
        let _ = info;
        assert_eq!(std::mem::size_of::<MeshDecal>(), 64);
    }
}
