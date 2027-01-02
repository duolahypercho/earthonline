use super::*;
use crate::{GpuContext, GpuOptions};
use wgpu::util::DeviceExt;

#[test]
fn nanite_winner_comparison_shader_validates() {
    let code = source(17);
    let m = wgpu::naga::front::wgsl::parse_str(&code)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&m)
        .unwrap();
}

#[test]
fn nanite_winner_comparison_distinguishes_coverage_depth_material_and_camera_gpu() {
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite winner comparison: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    if d.limits().max_storage_buffers_per_shader_stage < 9 {
        eprintln!("SKIP Nanite comparison bindings");
        return;
    }
    let active = pipeline(d, 2);
    let buffer = |words: &[u32]| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage: Usage::STORAGE,
        })
    };
    let out = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            usage,
            size: BYTES,
            mapped_at_creation: false,
        })
    };
    let results = out(Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST);
    let stage = out(Usage::MAP_READ | Usage::COPY_DST);
    let size = wgpu::Extent3d {
        width: 12,
        height: 1,
        depth_or_array_layers: 1,
    };
    let target = |format, usage| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            format,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | usage,
            view_formats: &[],
        })
    };
    let depth = target(crate::DEPTH_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT);
    let ids = target(crate::IDS_FORMAT, wgpu::TextureUsages::COPY_DST);
    let view = depth.create_view(&Default::default());
    let exported = ids.create_view(&Default::default());
    let z = 0.5f32.to_bits();
    let a = [256, z];
    let b = [257, z];
    let front = [257, 0.75f32.to_bits()];
    let back = [257, 0.25f32.to_bits()];
    let invalid = [512, z];
    let full = [a, b, back, front, a, b, a, a, b, a, invalid, b];
    let table = super::super::super::material_table(&[[5, 77, 0, 0]], |_| [2, 2]).unwrap();
    for (inject, extended, stale) in [
        (false, false, false),
        (true, false, false),
        (false, true, true),
        (false, true, false),
        (false, false, false),
    ] {
        let mut pixels = full;
        let mut reference = full;
        let mut keys = [[5u32, 77]; 12];
        let mut stamps = vec![0u32; if extended { 44 } else { 28 }];
        stamps[16] = 0x80000080 | a[0];
        stamps[17] = b[0];
        stamps[18] = 0x80000080 | b[0];
        stamps[19] = 0x80000080 | b[0];
        if extended {
            // Four retained and two tiny stamps. One entered without
            // returning and two never entered. Leave two pixels unstamped.
            stamps[20] = 0xc0000080 | a[0];
            stamps[21] = 0xe0000080 | b[0];
            stamps[22] = 0x40000080 | a[0];
            stamps[23] = 0x40000000 | a[0];
            stamps[24] = 0x60000000 | b[0];
            stamps[25] = 0xc0000080 | a[0];
            stamps[28..36].copy_from_slice(&[4, 3, 2, 1, 2, 0, 0, 0]);
            stamps[36..44].copy_from_slice(&[2, 1, 1, 3, 4, 0, 0, 0]);
            if stale {
                stamps[20] ^= 0x20000000; // wrong path
                stamps[21] ^= 1; // wrong face
            }
        }
        if inject {
            pixels[4] = [0; 2]; // missing
            reference[5] = [0; 2]; // unexpected
            pixels[6] = b; // equal depth, other face
            pixels[7][1] += 1; // one reversed depth bit
            keys[8][1] += 1; // material
            keys[9][0] += 1; // scene object
            // pixel 10 combines an invalid slot on both paths
            stamps[27] = a[0]; // stale stamp, last hit belongs to face 1
        } else {
            pixels[10] = a;
            reference[10] = a;
        }
        ctx.queue.write_texture(
            ids.as_image_copy(),
            bytemuck::cast_slice(&keys),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(12 * 8),
                rows_per_image: Some(1),
            },
            size,
        );
        let mut enc = d.create_command_encoder(&Default::default());
        drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.5),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        }));
        compare(
            d,
            &mut enc,
            &active,
            [
                &buffer(bytemuck::cast_slice(&pixels)),
                &buffer(bytemuck::cast_slice(&reference)),
                &buffer(&[99, 88, 6, 1, 72, 0, 0]),
                &buffer(&[3, 1, 72, 0, 0]),
                &buffer(&[5, 77, 0, 0]),
                &buffer(&table),
                &buffer(&stamps),
                &buffer(&[u32::from(inject)]),
                &results,
            ],
            &exported,
            &view,
            (12, 1),
        );
        enc.copy_buffer_to_buffer(&results, 0, &stage, 0, BYTES);
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(&ctx, &stage).unwrap();
        let w: &[u32] = bytemuck::cast_slice(&bytes);
        assert_eq!(&w[0..3], &[12, 1, u32::from(inject)]);
        assert_eq!(&w[19..22], &[1, 1, 1]);
        assert_eq!(w[23], 1);
        if inject {
            assert_eq!(&w[3..13], &[11, 11, 1, 1, 1, 1, 1, 1, 1, 7]);
            assert_eq!(&w[13..19], &[2, 1, 1, 1, 0, 0]);
            assert_eq!(w[22], 1);
            assert!((4..=10).contains(&w[24]));
        } else {
            assert_eq!(&w[3..13], &[12, 12, 0, 0, 0, 0, 0, 0, 0, 0]);
            assert_eq!(&w[13..19], &[4, 1, 1, 6, 0, 0]);
            assert_eq!(w[22], 0);
            assert_eq!(&w[24..32], &[0; 8]);
        }
        if extended {
            assert_eq!(&w[32..40], &stamps[28..36]);
            assert_eq!(&w[48..56], &stamps[36..44]);
            let lost = u32::from(stale);
            assert_eq!(&w[40..48], &[4 - lost, 0, 0, 2 - lost, 0, 0, lost, 1]);
            assert_eq!(&w[56..64], &[2 - lost, 0, 0, 1 - lost, 0, 0, lost, 0]);
            assert_eq!(&w[64..], &[1, 2, 0, 0, 2, 1, 1, 1]);
        } else {
            assert_eq!(&w[32..], &[0; 40]);
        }
    }
}
