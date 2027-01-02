use super::*;
use crate::{GpuContext, GpuOptions};
use wgpu::util::DeviceExt;

#[test]
fn nanite_winner_comparison_shader_validates() {
    for binned in [false, true] {
        let code = source(17, binned);
        let m = wgpu::naga::front::wgsl::parse_str(&code)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&m)
            .unwrap();
    }
}

#[test]
fn nanite_winner_comparison_distinguishes_coverage_depth_material_and_camera_gpu() {
    comparison_fixture(false);
}

#[test]
fn nanite_winner_comparison_bin_owners_gpu() {
    comparison_fixture(true);
}

fn comparison_fixture(binned: bool) {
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
    if d.limits().max_storage_buffers_per_shader_stage < 9 + u32::from(binned) {
        eprintln!("SKIP Nanite comparison bindings");
        return;
    }
    let active = pipeline(d, 2, binned);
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
    let bins = target(crate::city_bins::IDS, wgpu::TextureUsages::COPY_DST);
    let bin_view = bins.create_view(&Default::default());
    // Six rows. Only object five publishes a first-triangle address.
    let mut words = [0; 10 + 4 + 257];
    words[..10].copy_from_slice(&[6, 12, 0, 0, 0, 0, 0, 8, 256, 257]);
    words[10] = 256; // A paint mask that would look like a valid face key.
    *words.last_mut().unwrap() = 0x80000001;
    let z = 0.5f32.to_bits();
    let a = [256, z];
    let b = [257, z];
    let front = [257, 0.75f32.to_bits()];
    let back = [257, 0.25f32.to_bits()];
    let invalid = [512, z];
    let full = [a, b, back, front, a, b, a, a, b, a, invalid, b];
    let table = super::super::super::material_table(&[[5, 77, 0, 0]], |_| [2, 2]).unwrap();
    // Inject one invalid mapping per draw for deterministic witnesses, then
    // exercise multiple simultaneous faults and verify the next draw clears it.
    let bin_faults = (1..=5)
        .filter(|_| binned)
        .map(|fault| (false, true, false, fault));
    let cases = [
        (false, false, false, 0),
        (true, false, false, 0),
        (false, true, true, 0),
        (false, true, false, 0),
        (false, false, false, 0),
    ];
    // Exercise a mapped draw immediately before the final legacy clear.
    let draws = bin_faults.chain(cases).flat_map(|case| {
        let mapped = case == (false, true, false, 0);
        std::iter::once((case, false)).chain(mapped.then_some((case, true)))
    });
    for ((inject, extended, stale, fault), mapped) in draws {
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
            } else if mapped {
                stamps[2] = (7 << 2) | 3;
                stamps[20] |= 1 << 25; // retained map returned
                stamps[21] |= 3 << 25; // tiny fallback with a mismatch
                stamps[25] |= 2 << 25; // retained fallback
            } else {
                stamps[2] = 1;
                stamps[20] |= 0x10000000; // retained, consumed
                stamps[21] |= 0x18000000; // tiny, consumed with a normal mismatch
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
        let mut owners = words;
        let wrong_object = matches!(fault, 3 | 5);
        if wrong_object {
            owners[6] = 8; // another routed object points at the same key
        }
        let owners = buffer(&owners);
        if fault == 2 {
            pixels[10] = [0; 2];
            reference[10] = [0; 2];
            keys[10] = [u32::MAX; 2];
        } else if fault != 0 {
            pixels[10][1] = z + 1;
            reference[10] = pixels[10];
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
        if binned {
            let mut faces = full.map(|v| [6u32, v[0] & 1]);
            if fault != 0 {
                faces[10] = [
                    if wrong_object { 5 } else { 6 },
                    match fault {
                        1 => 2, // the first paint word must never be read as a key
                        4 | 5 => 1,
                        _ => 0,
                    },
                ];
            }
            if stale {
                faces[4] = [1, 0]; // An ordinary object at equal depth.
                faces[5] = [6, 0]; // Right object, wrong triangle.
                faces[6] = [6, 2]; // Corrupt rank into the paint table.
            }
            ctx.queue.write_texture(
                bins.as_image_copy(),
                bytemuck::cast_slice(&faces),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(12 * 8),
                    rows_per_image: Some(1),
                },
                size,
            );
        }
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
                &buffer(&[5, 77, 0, if binned && stale { 1 << 31 } else { 0 }]),
                &buffer(&table),
                &buffer(&stamps),
                &buffer(&[u32::from(inject)]),
                &results,
            ],
            &exported,
            &view,
            (12, 1),
            binned.then_some((&bin_view, &owners)),
        );
        enc.copy_buffer_to_buffer(&results, 0, &stage, 0, BYTES);
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(&ctx, &stage).unwrap();
        let w: &[u32] = bytemuck::cast_slice(&bytes);
        assert_eq!(&w[0..3], &[12, 1, u32::from(inject)]);
        // The UV0 suffix follows, and never replaces, the invalid bin witness.
        if mapped {
            assert_eq!(
                &w[128..],
                &[1, 7, 1, 0, 0, u32::from(binned), 0, 0, 2, 1, 1, 0]
            );
        } else {
            assert_eq!(&w[128..], &[0; 12]);
        }
        if fault != 0 {
            assert_eq!(w[73], 1);
            assert_eq!(&w[108..110], &[fault, 10]);
            assert_eq!(w[110], if wrong_object { 5 } else { 6 });
            assert_eq!(&w[112..115], &[8, 8, 10]);
            assert_eq!(&w[116..118], &pixels[10]);
            assert_eq!(&w[118..120], &reference[10]);
            assert_eq!(w[120], z);
            assert_eq!(&w[121..123], &keys[10]);
            assert_eq!(w[123], stamps[26]);
            if fault == 1 {
                assert_eq!(w[111], 2);
                assert_eq!(w[115], 0);
                assert_eq!(&w[124..128], &[u32::MAX; 4]);
            } else {
                let face = u32::from(fault >= 4);
                assert_eq!(w[111], face);
                assert_eq!(w[115], 256 + face);
                assert_eq!(&w[124..128], &[5, 77, 0, 0]);
            }
            // Both paths agree even when the bin mapping was invalid.
            assert_eq!(w[12], 0);
            assert_eq!(&w[24..32], &[0; 8]);
            continue;
        }
        if binned && stale {
            assert!(matches!(
                (w[108], w[109], w[111], w[115]),
                (1, 6, 2, 0) | (4, 5, 0, 256)
            ));
        } else {
            assert_eq!(&w[108..128], &[0; 20]);
        }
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
            assert_eq!(&w[64..72], &[1, 2, 0, 0, 2, 1, 1, 1]);
        } else {
            assert_eq!(&w[32..72], &[0; 40]);
        }
        if mapped {
            assert_eq!(&w[96..108], &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        } else if extended && !stale {
            assert_eq!(
                &w[96..108],
                &[1, 2, 0, 0, 2 * u32::from(binned), 0, 0, 1, 0, 1, 0, 0]
            );
        } else {
            assert_eq!(&w[96..108], &[0; 12]);
        }
        if !binned || !extended {
            assert_eq!(&w[72..96], &[0; 24]);
        } else if stale {
            assert_eq!(&w[72..76], &[1, 2, 2, 3]);
            // Even matching faces get no opaque credit on a cutout.
            assert_eq!(&w[76..94], &[0; 18]);
            assert_eq!(&w[94..96], &[12, 9]);
        } else {
            assert_eq!(&w[72..76], &[1, 0, 2, 0]);
            assert_eq!(&w[76..82], &[2, 1, 1, 1, 1, 1]);
            assert_eq!(&w[82..88], &[4, 0, 0, 2, 0, 0]);
            assert_eq!(&w[88..94], &[2, 0, 0, 1, 0, 0]);
            assert_eq!(&w[94..96], &[0, 0]);
        }
    }
}
