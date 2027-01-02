//! A real, fully mipmapped kit tile. The close and minified draws address
//! exact texel centers, so the expected result comes from the authored mask.
use super::*;
use crate::authored::{
    F_ALPHA_MASK, F_BLEND, F_UV0_MAPS, MaterialTable, Uv0HeroLibrary, pack_uv0_f16,
};
use crate::scene::{GpuObject, ObjectKind, Vertex};
use crate::{GpuContext, GpuOptions, KitUpload};
use wgpu::util::DeviceExt;

fn sheet() -> anyhow::Result<(GpuMaterial, KitUpload)> {
    let kit = eo_assets::kit::KitLibrary::load()?;
    let (mesh, _) = eo_assets::kit::perforated_screen(&kit)?;
    let mut table = MaterialTable::new();
    let mut lib = Uv0HeroLibrary::new("screen/");
    let id = lib.insert_mesh("sheet", mesh, true, &mut table).materials[0];
    let maps = lib.take_texture_maps();
    assert!(table.gpu[id as usize].mark_perforated_sheet());
    // The launch rebases UV0 layers after cooking, before scene upload.
    lib.bind_texture_layers(&mut table, 1);
    let m = table.gpu[id as usize];
    assert_eq!(m.layer, 1);
    assert_eq!(m.base[3], 0.5);
    assert_eq!(m.flags, F_UV0_MAPS | F_ALPHA_MASK);
    for physical_materials in [false, true] {
        let features = crate::look::ShaderFeatures {
            physical_materials,
            ..crate::look::ShaderFeatures::NONE
        };
        let rows = table.profiles_for_upload(&table.gpu, features, true, 1, false);
        let packed = crate::material_bytes(&rows, &[[0.; 4]]);
        let start = id as usize * size_of::<GpuMaterial>();
        assert_eq!(
            &packed[start..start + size_of::<GpuMaterial>()],
            bytemuck::bytes_of(&m)
        );
    }
    let o = GpuObject {
        material: id,
        ..GpuObject::new(ObjectKind::Model, [-1.; 3], [1.; 3], 0, 6, 0)
    };
    assert!(crate::cluster_geometry::submission::camera_cutout(
        &o, &table.gpu
    ));
    Ok((m, KitUpload::build_with_materials(&maps, true)))
}

#[test]
fn sun_cutout_aperture_profile_preserves_camera_and_filtered_controls() -> anyhow::Result<()> {
    let (face, maps) = sheet()?;
    let levels = &maps.layers[0][0];
    assert!(levels[0].chunks_exact(4).any(|p| p[3] == 0));
    assert!(
        levels[4..]
            .iter()
            .all(|level| level.chunks_exact(4).all(|p| p[3] >= 128))
    );
    assert_eq!(layers(&[face], 2), [1]);
    assert!(layers(&[face], 1).is_empty());
    let plain = GpuMaterial {
        thin_absorption: 0.,
        ..face
    };
    let pbr = crate::brdf::PbrFeatures(crate::brdf::PbrFeatures::ALL);
    assert_eq!(pbr.for_table(&[face]), pbr.for_table(&[plain]));
    assert!(!crate::finish::city_uses_brushing(
        &[face],
        crate::look::CITY_GENERAL
    ));
    for mut other in [
        GpuMaterial {
            flags: plain.flags | F_BLEND,
            ..plain
        },
        GpuMaterial {
            flags: F_UV0_MAPS,
            ..plain
        },
        GpuMaterial { layer: -1, ..plain },
        GpuMaterial {
            thin_absorption: -131.,
            ..plain
        },
        GpuMaterial {
            emissive: [0., 0., 0., -5.],
            ..plain
        },
    ] {
        let before = other;
        assert!(!other.mark_perforated_sheet());
        assert_eq!(other, before);
    }
    Ok(())
}

#[test]
#[ignore = "requires a native GPU with Depth16Unorm copies"]
fn sun_cutout_aperture_depth_gpu_matches_the_cooked_sheet_when_minified() -> anyhow::Result<()> {
    let (face, maps) = sheet()?;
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
    let mut matrix = [0f32; 20];
    matrix[..16].copy_from_slice(&glam::Mat4::IDENTITY.to_cols_array());
    let views = buffer(wgpu::BufferUsages::UNIFORM, bytemuck::cast_slice(&matrix));
    let rows = [
        face,
        GpuMaterial {
            thin_absorption: 0.,
            ..face
        },
        GpuMaterial {
            flags: F_UV0_MAPS,
            ..face
        },
    ];
    let materials = buffer(wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(&rows));
    let objects = [0, 1, 2].map(|material| GpuObject {
        material,
        ..GpuObject::new(ObjectKind::Model, [-1.; 3], [1.; 3], 0, 6, 0)
    });
    let objects = buffer(wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(&objects));
    let (albedo, _) = crate::texture_array(
        &ctx,
        "screen",
        wgpu::TextureFormat::Rgba8UnormSrgb,
        maps.res,
        2,
    );
    crate::write_array_layer(&ctx.queue, &albedo, 1, &maps.layers[0][0]);
    let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        anisotropy_clamp: 16,
        ..Default::default()
    });
    let masks = Maps {
        materials: &materials,
        albedo: &albedo,
        sampler: &sampler,
        layers: layers(&rows, 2),
        uv_pairs: 0,
    };
    // Coprime strides visit the full pattern under minification. A regular
    // gradient lookup then reads opaque averages above the cutoff.
    const N: u32 = 128;
    const STRIDES: [[u32; 2]; 2] = [[1, 1], [39, 41]];
    const CASES: [(usize, u32); 6] = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (1, 0)];
    let verts = STRIDES.map(|[sx, sy]| {
        [[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]].map(|[x, y]| Vertex {
            pos: [x, y, 0.5],
            normal: 0,
            color: pack_uv0_f16([
                (1. + x) * 0.5 * (sx * N) as f32 / maps.res as f32,
                (1. - y) * 0.5 * (sy * N) as f32 / maps.res as f32,
            ]),
        })
    });
    let vb = buffer(wgpu::BufferUsages::VERTEX, bytemuck::cast_slice(&verts));
    let ib = buffer(
        wgpu::BufferUsages::INDEX,
        bytemuck::cast_slice(&[0u32, 1, 2, 2, 1, 3]),
    );
    let size = wgpu::Extent3d {
        width: N,
        height: N * CASES.len() as u32,
        depth_or_array_layers: 1,
    };
    let depth = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: super::super::SHADOW_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = depth.create_view(&Default::default());
    let stage = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(N * size.height * 2),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    for enabled in [false, true] {
        let (bgl, bg) = bind(d, &views, &objects, enabled.then_some(&masks));
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        for pipeline in super::super::shadow_depth_make(
            d,
            &layout,
            size_of::<Vertex>() as u64,
            enabled.then_some(0),
        ) {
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
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[0]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                for (band, (stride, instance)) in CASES.into_iter().enumerate() {
                    pass.set_viewport(0., (band as u32 * N) as f32, N as f32, N as f32, 0., 1.);
                    pass.draw_indexed(0..6, 4 * stride as i32, instance..instance + 1);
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
                        bytes_per_row: Some(2 * N),
                        rows_per_image: Some(size.height),
                    },
                },
                size,
            );
            ctx.queue.submit([enc.finish()]);
            let data = crate::read_mapped(&ctx, &stage)?;
            assert_eq!(data.len(), stage.size() as usize);
            let mut open = [0; CASES.len()];
            for (i, pair) in data.chunks_exact(2).enumerate() {
                let i = i as u32;
                let band = (i / (N * N)) as usize;
                let (stride, instance) = CASES[band];
                let [sx, sy] = STRIDES[stride];
                let x = ((i % N) * sx + sx / 2) % maps.res;
                let y = ((i / N % N) * sy + sy / 2) % maps.res;
                let alpha = maps.layers[0][0][0][((y * maps.res + x) * 4 + 3) as usize];
                let hole =
                    enabled && (instance == 0 || (instance == 1 && stride == 0)) && alpha < 128;
                let z = u16::from_le_bytes([pair[0], pair[1]]);
                if hole {
                    assert_eq!(z, u16::MAX, "closed aperture at {i}, band {band}");
                    open[band] += 1;
                } else {
                    assert!(
                        (32767..=32768).contains(&z),
                        "unexpected depth {z} at {i}, band {band}"
                    );
                }
            }
            if enabled {
                assert!(open[0] > 0 && open[0] == open[1] && open[0] == open[2]);
                assert_eq!(open[2], open[5]);
                assert_eq!([open[3], open[4]], [0, 0]);
            }
        }
    }
    Ok(())
}
