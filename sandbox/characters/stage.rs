// SPDX-License-Identifier: Apache-2.0
//! A neutral, open-air sweep and the renderer's unmodified output target.
use anyhow::{Context, Result, ensure};
use eo_render::{
    GpuContext, Renderer, Targets,
    camera::Camera,
    people_hero::{HeroCameraDrawCalls, capture_hero_camera_draws},
    read_mapped,
    scene::{GpuObject, ObjectKind, Scene, Vertex, rgba},
    wgpu,
};
use std::{fs::File, path::Path};

pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

pub const SHADE_X: f32 = 10.;

pub fn scene(shade: bool) -> Scene {
    let mut vertices = vec![];
    let mut indices = vec![];
    let color = rgba(128, 130, 132);
    // Continuous radius behind the subject keeps a horizon line out of the face.
    let section = [(0., 12., glam::Vec3::Y), (0., -2., glam::Vec3::Y)]
        .into_iter()
        .chain((1..=24).map(|k| {
            let a = k as f32 / 24. * std::f32::consts::FRAC_PI_2;
            (
                1. - a.cos(),
                -2. - a.sin(),
                glam::Vec3::new(0., a.cos(), a.sin()),
            )
        }))
        .chain([(7., -3., glam::Vec3::Z)]);
    for (i, (y, z, n)) in section.enumerate() {
        for x in [-16., 26.] {
            vertices.push(Vertex {
                pos: [x, y, z],
                normal: eo_assets::glb::pack_normal(n),
                color,
            });
        }
        if i != 0 {
            let a = (i as u32 - 1) * 2;
            indices.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3]);
        }
    }
    if shade {
        // Fixed, double-sided awning over a second mark. Move camera
        // and performer together so sun and open shade share a lens.
        let base = vertices.len() as u32;
        for (x, z) in [(-3.4, 4.), (3.4, 4.), (-3.4, -2.9), (3.4, -2.9)] {
            vertices.push(Vertex {
                pos: [SHADE_X + x, 2.75, z],
                normal: 0,
                color,
            });
        }
        indices.extend([0, 1, 2, 2, 1, 3, 2, 1, 0, 3, 1, 2].map(|i| base + i));
    }
    let world_min = [-16., 0., -3.];
    let world_max = [26., 7., 12.];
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

    pub fn render(
        &self, ctx: &GpuContext, renderer: &Renderer, cam: &Camera, measure_depth: bool,
    ) -> Result<(Vec<u8>, Option<HeroCameraDrawCalls>)> {
        let mut calls = None;
        let view = self.color.create_view(&Default::default());
        // One local probe face per submission. Once all six are current,
        // recut the history, then accumulate the same eight samples for
        // each still. This keeps the previous view out of the eye and skin.
        const PROBE_FACES: usize = 6;
        const FRAMES: usize = PROBE_FACES + 8;
        for pass in 0..FRAMES {
            if pass == PROBE_FACES {
                renderer.look.sky.lab_recut_shots();
                renderer.look.invalidate();
                renderer
                    .look
                    .align_frame_phase(eo_render::CAPTURE_PHASE_PERIOD);
            }
            renderer.update(&ctx.queue, cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            let mut encode = || renderer.encode(&mut enc, &view, None, &self.targets.depth, None);
            if measure_depth && pass + 1 == FRAMES {
                renderer.set_keep_depth(true);
                calls = Some(capture_hero_camera_draws(encode));
                renderer.set_keep_depth(false);
            } else {
                encode();
            }
            if pass + 1 == FRAMES {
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
        Ok((read_mapped(ctx, &self.buffer)?, calls))
    }

    // Positive and negative controls for the benchmark using one real actor.
    // Reuse the captured commands. The negative control only changes the
    // depth consumed by the replay, after the beauty pass has been read.
    pub fn check_depth(
        &self, ctx: &GpuContext, renderer: &Renderer, cam: &Camera,
        calls: HeroCameraDrawCalls,
    ) -> Result<serde_json::Value> {
        let gpu = renderer.agents.get().context("missing actors")?;
        let commands = gpu.commands_readback(ctx)?;
        let opaque = commands.get(..gpu.mesh_count as usize).context("missing camera draws")?;
        let scatter = gpu.camera_scatter_readback(ctx)?.context("missing camera scatter")?;
        let replay = |depth: &wgpu::TextureView| {
            renderer.opaque_walker_coverage(ctx, cam, depth, &[(0, 0)], opaque, &scatter, calls)
        };
        let measured = replay(&self.targets.depth)?;
        ensure!(measured["hero_visible_keys"] == serde_json::json!([0]),
            "the measured portrait must pass the opaque query, got {measured}");
        let blocked = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("opaque query near-plane control"),
            size: self.size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: eo_render::DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }).create_view(&Default::default());
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("opaque query near-plane control"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &blocked, stencil_ops: None,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.), store: wgpu::StoreOp::Store,
                    }),
                }),
                timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            });
        }
        ctx.queue.submit([enc.finish()]);
        let hidden = replay(&blocked)?;
        ensure!(hidden["queries"] == measured["queries"]
            && hidden["tested_walker_keys"] == measured["tested_walker_keys"]
            && hidden["visible_opaque_walkers"] == 0,
            "an occluded portrait passed the opaque query, got {hidden}");
        Ok(serde_json::json!({"captured":measured, "blocked":hidden}))
    }

    pub fn write(&self, file: &Path, bytes: &[u8]) -> Result<()> {
        let mut encoder = png::Encoder::new(File::create(file)?, self.size.width, self.size.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.write_header()?.write_image_data(bytes)?;
        Ok(())
    }
}
