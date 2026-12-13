//! Opt-in inspector overlay. One bind group per depth target, no city pipeline changes.
use crate::{GpuContext, camera::Camera};
use glam::Vec3;
use wgpu::*;

const SOURCE: &str = include_str!("lab_smoke.wgsl");

pub struct Smoke {
    pipeline: RenderPipeline,
    uniform: Buffer,
    group: BindGroup,
}

impl Smoke {
    pub fn new(device: &Device, format: TextureFormat, depth: &TextureView, samples: u32) -> Self {
        let source = if samples == 1 {
            SOURCE.into()
        } else {
            SOURCE
                .replace("texture_depth_2d", "texture_depth_multisampled_2d")
                .into()
        };
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("lab smoke"),
            source: ShaderSource::Wgsl(source),
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("lab smoke"),
            layout: None,
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::COLOR,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&BufferDescriptor {
            label: Some("lab smoke"),
            size: 96,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = Self::bind(device, &pipeline, &uniform, depth);
        Self {
            pipeline,
            uniform,
            group,
        }
    }

    fn bind(
        device: &Device,
        pipeline: &RenderPipeline,
        uniform: &Buffer,
        depth: &TextureView,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("lab smoke"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(depth),
                },
            ],
        })
    }

    pub fn resize(&mut self, device: &Device, depth: &TextureView) {
        self.group = Self::bind(device, &self.pipeline, &self.uniform, depth);
    }

    pub fn encode(
        &self,
        ctx: &GpuContext,
        enc: &mut CommandEncoder,
        output: &TextureView,
        cam: &Camera,
        light: &eo_look::LookFrame,
        center: Vec3,
        seconds: f32,
        density: f32,
        timestamp_writes: Option<RenderPassTimestampWrites<'_>>,
    ) {
        let half = (cam.fov_y_deg.to_radians() * 0.5).tan();
        let key = Vec3::from_array(light.key_dir.map(|v| v as f32));
        let data = [
            cam.eye.extend(cam.near),
            cam.forward().extend(cam.far),
            (cam.right() * half * cam.aspect).extend(density),
            (cam.up() * half).extend(0.0),
            center.extend(seconds),
            key.extend(light.shadow_strength as f32),
        ];
        ctx.queue
            .write_buffer(&self.uniform, 0, bytemuck::cast_slice(&data));
        let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
            label: Some("lab smoke"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: output,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                },
            })],
            timestamp_writes,
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lab_smoke_pipelines() {
        let opts = crate::GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).unwrap();
        for samples in [1, 4] {
            let format = TextureFormat::Rgba8UnormSrgb;
            let targets = crate::Targets::new(&ctx.device, 64, 64, format, samples);
            let _ = Smoke::new(&ctx.device, format, &targets.depth, samples);
        }
    }
}
