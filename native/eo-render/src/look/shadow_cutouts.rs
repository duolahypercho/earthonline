//! Optional UV0 alpha testing on the existing static sun draw. Both the
//! cascades and virtual pages bind the same pipelines and material table.
use crate::authored::GpuMaterial;
use wgpu::{BindGroupEntry, BindGroupLayoutEntry, BindingType, ShaderStages};

pub(crate) struct Maps<'a> {
    pub materials: &'a wgpu::Buffer,
    pub albedo: &'a wgpu::Texture,
    pub sampler: &'a wgpu::Sampler,
    pub layers: Vec<u32>,
    pub uv_pairs: u32,
}

pub(crate) fn layers(materials: &[GpuMaterial], capacity: u32) -> Vec<u32> {
    let mut ids: Vec<_> = materials
        .iter()
        .filter(|m| m.uses_uv0_cutout() && !m.is_blend())
        .filter_map(|m| u32::try_from(m.layer).ok())
        .filter(|i| *i < capacity)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

pub(super) fn bind(
    d: &wgpu::Device,
    views: &wgpu::Buffer,
    objects: &wgpu::Buffer,
    masks: Option<&Maps<'_>>,
) -> (wgpu::BindGroupLayout, wgpu::BindGroup) {
    let entry = |binding, visibility, ty| BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    };
    let storage = BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let mut layout = vec![
        entry(
            0,
            ShaderStages::VERTEX,
            BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: None,
            },
        ),
        entry(1, ShaderStages::VERTEX, storage),
    ];
    let mut entries = vec![
        BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: views,
                offset: 0,
                size: std::num::NonZeroU64::new(80),
            }),
        },
        BindGroupEntry {
            binding: 1,
            resource: objects.as_entire_binding(),
        },
    ];
    let view;
    if let Some(m) = masks {
        layout.extend([
            entry(2, ShaderStages::VERTEX, storage),
            entry(
                3,
                ShaderStages::FRAGMENT,
                BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
            ),
            entry(
                4,
                ShaderStages::FRAGMENT,
                BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
        ]);
        view = crate::array_view(m.albedo);
        entries.extend([
            BindGroupEntry {
                binding: 2,
                resource: m.materials.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(m.sampler),
            },
        ]);
    }
    let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("shadow-depth-bgl"),
        entries: &layout,
    });
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shadow-depth-bg"),
        layout: &bgl,
        entries: &entries,
    });
    (bgl, bg)
}

impl super::LookGpu {
    pub(crate) fn shadow_mask_write(&self, layer: u32) -> bool {
        if self.shadow_cutout_layers.binary_search(&layer).is_err() {
            return false;
        }
        self.state.lock().unwrap().force_all = true;
        true
    }

    pub fn sun_cutout_status(&self) -> serde_json::Value {
        let f = &self.compiled;
        let fallback = if !self.options.sun_cutout_shadows {
            Some("disabled")
        } else if !f.sun_cutout_shadows {
            Some("pipeline unavailable")
        } else if !(f.park_aaa && f.uv0_maps) {
            Some("camera cutouts unavailable")
        } else if self.shadow_cutout_layers.is_empty() {
            Some("no opaque UV0 mask layers")
        } else if !self.shadows_on() || !self.sun_shadow_active() {
            Some("sun shadows inactive")
        } else {
            None
        };
        serde_json::json!({"requested":self.options.sun_cutout_shadows,"active":fallback.is_none(),
            "fallback":fallback,"layers":self.shadow_cutout_layers.len(),"source":"kit albedo alpha","restart":true,
            "slope_bias":self.options.shadow_slope_bias || self.options.z_stabilize})
    }
}

#[cfg(test)]
mod aperture_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authored::{F_ALPHA_MASK, F_BLEND, F_UV0_MAPS};

    fn material(layer: i32, flags: u32) -> GpuMaterial {
        let mut m = GpuMaterial::vertex_colour();
        m.flags = flags;
        m.layer = layer;
        m.base[3] = 0.5;
        m
    }
    #[test]
    fn sun_cutout_layers_follow_camera_flags_and_skip_transmittance_bits() {
        let mask = F_UV0_MAPS | F_ALPHA_MASK;
        let m = [
            material(2, mask),
            material(0, F_ALPHA_MASK),
            material(1, F_UV0_MAPS),
            material(0, mask | F_BLEND),
            material(3, mask),
            material(-1, mask),
            material(2, mask),
            material(1, mask),
        ];
        assert_eq!(layers(&m, 3), [1, 2]);
        assert!(layers(&m[1..4], 3).is_empty());
    }

    #[test]
    #[ignore = "requires a native GPU with Depth16Unorm copies"]
    fn sun_cutout_depth_gpu_preserves_holes_and_solid_casters() -> anyhow::Result<()> {
        use crate::scene::{GpuObject, ObjectKind, Vertex};
        use crate::{GpuContext, GpuOptions};
        use wgpu::util::DeviceExt;
        let options = GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options)?;
        let d = &ctx.device;
        let buffer = |usage, contents: &[u8]| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                usage,
                contents,
            })
        };
        let texture = |size, format, usage| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let mut matrix = [0f32; 20];
        matrix[..16].copy_from_slice(&glam::Mat4::IDENTITY.to_cols_array());
        let views = buffer(wgpu::BufferUsages::UNIFORM, bytemuck::cast_slice(&matrix));
        let caster = GpuObject::new(ObjectKind::Model, [-1.; 3], [1.; 3], 0, 6, 0);
        let objects = buffer(
            wgpu::BufferUsages::STORAGE,
            bytemuck::cast_slice(&[
                GpuObject {
                    material: 0,
                    ..caster
                },
                GpuObject {
                    material: 1,
                    ..caster
                },
            ]),
        );
        let mut face = material(0, F_UV0_MAPS | F_ALPHA_MASK);
        face.emissive[3] = -2.;
        let rows = [
            face,
            material(0, F_ALPHA_MASK),
            material(-2, 0),
            material(-1, 0),
        ];
        // The last column of one row and first column of the next straddle
        // the material tail. UV1 is mirrored so reading it reverses the test.
        let mut pairs = [[0.; 4]; 5];
        pairs[3] = [0., 0.5, 1., 0.5];
        pairs[4] = [1., 0.5, 0., 0.5];
        let materials = buffer(
            wgpu::BufferUsages::STORAGE,
            &crate::material_bytes(&rows, &pairs),
        );
        let map_size = wgpu::Extent3d {
            width: 2,
            height: 1,
            depth_or_array_layers: 1,
        };
        let albedo = texture(
            map_size,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let sampler = d.create_sampler(&Default::default());
        let masks = Maps {
            materials: &materials,
            albedo: &albedo,
            sampler: &sampler,
            layers: vec![0],
            uv_pairs: pairs.len() as u32,
        };
        let verts = [[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]].map(|[x, y]| Vertex {
            pos: [x, y, 0.5],
            normal: 0,
            color: crate::authored::pack_uv0_f16([0.5 * (1. + x), 0.5]),
        });
        let paired = verts.map(|v| Vertex {
            color: 0x7c00_0000 | if v.pos[0] < 0. { 3 } else { 4 },
            ..v
        });
        let missing = verts.map(|v| Vertex {
            color: 0x7c00_0005,
            ..v
        });
        let vb = buffer(
            wgpu::BufferUsages::VERTEX,
            bytemuck::cast_slice(&[verts, paired, missing]),
        );
        let ib = buffer(
            wgpu::BufferUsages::INDEX,
            bytemuck::cast_slice(&[0u32, 1, 2, 2, 1, 3]),
        );
        let size = wgpu::Extent3d {
            width: 128,
            height: 4,
            depth_or_array_layers: 1,
        };
        let depth = texture(
            size,
            super::super::SHADOW_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let target = depth.create_view(&Default::default());
        let stage = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 1024,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for enabled in [false, true] {
            let (bgl, bg) = super::bind(d, &views, &objects, enabled.then_some(&masks));
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipelines = super::super::shadow_depth_make(
                d,
                &layout,
                std::mem::size_of::<Vertex>() as u64,
                enabled.then_some(masks.uv_pairs),
            );
            for (index, pipeline) in pipelines.iter().enumerate() {
                // Upload into the same resident texture without rebinding. Swap
                // which half is above the material's cutoff on the second draw.
                let mut bytes = [255u8; 8];
                bytes[3 + 4 * index] = 127;
                bytes[3 + 4 * (1 - index)] = 128;
                ctx.queue.write_texture(
                    albedo.as_image_copy(),
                    &bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(8),
                        rows_per_image: Some(1),
                    },
                    map_size,
                );
                let mut enc = d.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &target,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &bg, &[0]);
                    pass.set_vertex_buffer(0, vb.slice(..));
                    pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                    // Direct UV0, glass transmittance, UV pair, invalid ID.
                    for (row, base, instance) in [(0, 0, 0), (1, 0, 1), (2, 4, 0), (3, 8, 0)] {
                        pass.set_scissor_rect(0, row, 128, 1);
                        pass.draw_indexed(0..6, base, instance..instance + 1);
                    }
                }
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        aspect: wgpu::TextureAspect::DepthOnly,
                        ..depth.as_image_copy()
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &stage,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(256),
                            rows_per_image: Some(4),
                        },
                    },
                    size,
                );
                ctx.queue.submit([enc.finish()]);
                let pixels = crate::read_mapped(&ctx, &stage)?;
                assert_eq!(pixels.len(), 1024);
                for (i, pixel) in pixels.chunks_exact(2).enumerate() {
                    let z = u16::from_le_bytes([pixel[0], pixel[1]]);
                    if enabled && (i / 128) % 2 == 0 && (i % 128) / 64 == index {
                        assert_eq!(z, u16::MAX, "hole at {i}");
                    } else {
                        assert!((32767..=32768).contains(&z), "solid at {i} was {z}");
                    }
                }
            }
        }
        Ok(())
    }
}
