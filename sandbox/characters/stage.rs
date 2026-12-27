// SPDX-License-Identifier: Apache-2.0
//! A neutral, open-air sweep and the renderer's unmodified output target.
use anyhow::Result;
use eo_render::{
    GpuContext, Renderer, Targets,
    camera::Camera,
    read_mapped,
    scene::{GpuObject, ObjectKind, Scene, Vertex, rgba},
    wgpu,
};
use std::{fs::File, path::Path};

pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

pub fn scene() -> Scene {
    let mut vertices = vec![];
    let mut indices = vec![];
    let color = rgba(128, 130, 132);
    // Continuous radius behind the subject keeps a horizon line out of the face.
    let section = [(0., 12.), (0., -2.)]
        .into_iter()
        .chain((1..=24).map(|k| {
            let a = k as f32 / 24. * std::f32::consts::FRAC_PI_2;
            (1. - a.cos(), -2. - a.sin())
        }))
        .chain([(7., -3.)]);
    for (i, (y, z)) in section.enumerate() {
        for x in [-12., 12.] {
            vertices.push(Vertex {
                pos: [x, y, z],
                normal: 0,
                color,
            });
        }
        if i != 0 {
            let a = (i as u32 - 1) * 2;
            indices.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3]);
        }
    }
    let world_min = [-12., 0., -3.];
    let world_max = [12., 7., 12.];
    let object = GpuObject::new(
        ObjectKind::Landmark,
        world_min,
        world_max,
        0,
        indices.len() as u32,
        0,
    );
    Scene {
        vertices,
        indices,
        objects: vec![object],
        stats: Default::default(),
        world_min,
        world_max,
    }
}

pub struct Target {
    color: wgpu::Texture,
    targets: Targets,
    buffer: wgpu::Buffer,
    size: wgpu::Extent3d,
}

impl Target {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("character sandbox"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let targets = Targets::new(device, width, height, FORMAT, 1);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("portrait readback"),
            size: u64::from(width * height * 4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            color,
            targets,
            buffer,
            size,
        }
    }

    pub fn render(&self, ctx: &GpuContext, renderer: &Renderer, cam: &Camera) -> Result<Vec<u8>> {
        let view = self.color.create_view(&Default::default());
        for pass in 0..8 {
            renderer.update(&ctx.queue, cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            renderer.encode(&mut enc, &view, None, &self.targets.depth, None);
            if pass == 7 {
                enc.copy_texture_to_buffer(
                    self.color.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(self.size.width * 4),
                            rows_per_image: Some(self.size.height),
                        },
                    },
                    self.size,
                );
            }
            ctx.queue.submit([enc.finish()]);
        }
        read_mapped(ctx, &self.buffer)
    }

    pub fn write(&self, file: &Path, bytes: &[u8]) -> Result<()> {
        let mut encoder = png::Encoder::new(File::create(file)?, self.size.width, self.size.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.write_header()?.write_image_data(bytes)?;
        Ok(())
    }
}
