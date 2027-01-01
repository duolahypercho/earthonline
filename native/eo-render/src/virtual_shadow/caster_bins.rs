//! Run the production C0 cull and page binning back to back. The oracle
//! intersects the known world intervals, independent of both GPU culls.

use super::super::{BIN_BYTES, COMMANDS, SLOTS, cull_source, page_limits};
use crate::scene::{BLEND_BIT, GpuObject, ObjectKind};
use wgpu::{BufferUsages as U, util::DeviceExt};

#[test]
fn vsm_caster_bins_match_world_intervals_and_isolate_overflow_gpu() {
    let options = crate::GpuOptions::default();
    let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options) else {
        eprintln!("no GPU adapter for sun page bins");
        return;
    };
    let d = &ctx.device;
    let pipeline = |entry: &str, source: String| {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(entry), source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some(entry),
            compilation_options: Default::default(), cache: None,
        })
    };
    let sun = pipeline("shadow_cull", include_str!("../look_shadow_cull.wgsl").to_string());
    let bin = pipeline("bin_pages", cull_source());
    let init = |usage, contents: &[u8]| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, usage, contents,
    });
    let buffer = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage, mapped_at_creation: false,
    });
    let cap = COMMANDS as usize;
    let count = 2 * cap + 1;
    let live = [(0, 0.), (3, 2.), (7, 4.)];
    for compact in [false, true] {
        // Preserve the legacy receive-only cases. With virtual terrain
        // enabled, check both sides of the camera's grid selection.
        for (pressure, terrain_distance, classify) in [
            (0, None, false), (cap - 2, None, false), (cap - 1, None, false),
            (cap - 2, Some(0.0), false), (cap - 1, Some(crate::TERRAIN_LOD_DISTANCE_M + 10.0), false),
            (cap - 2, None, true), (cap - 1, None, true),
        ] {
            // Holes between the live commands and the last slot receive
            // shadows but never cast. The final building must survive.
            let terrain = GpuObject::new(ObjectKind::Terrain, [-10.; 3], [10.; 3], 0, 3, 0);
            let mut hole = terrain;
            if terrain_distance.is_some() { hole.index_count = 0; }
            let mut objects = vec![hole; count];
            let mut expected: [Vec<[u32; 5]>; SLOTS] = std::array::from_fn(|_| vec![]);
            let mut total = 0u32;
            let mut place = |id: usize, x: f32, z: f32, blend: bool| {
                let mut obj = GpuObject::new(ObjectKind::Building, [x - 0.125, -0.25, z - 0.5],
                    [x + 0.125, 0.25, z + 0.5], id as u32 * 6, 6, id as i32 * 4);
                if blend { obj.kind |= BLEND_BIT; }
                objects[id] = obj;
                if blend || z.abs() > 200.5 { return; }
                total += 1;
                for (slot, centre) in live {
                    if (x - centre).abs() <= 1.125 {
                        expected[slot].push([6, 1, obj.first_index, obj.base_vertex as u32, id as u32]);
                    }
                }
            };
            place(0, 0., 0., false);
            place(1, 1.125, 150., false); // tangent to slot 0, inside slot 3
            place(2, 2., 201., false); // outside the C0 depth interval
            place(3, 0., 0., true);
            place(4, 8., 0., false); // in C0, outside every requested page
            for k in 0..pressure { place(k + 5, 0., 1., false); }
            place(count - 1, 4., -150., false);
            // The same world intervals must survive C0's LOD policy. The
            // second group selects the reduced kit. A far caster crosses
            // both the high-pressure page and its unaffected neighbour.
            let mut levels = [[0u32; 8]; 2];
            if classify {
                objects[0].lod_role = crate::scene::LOD_KIT_NEAR;
                objects[0].lod_group = 0;
                objects[1].lod_role = crate::scene::LOD_FAR;
                objects[1].lod_group = 0;
                objects[5].lod_role = crate::scene::LOD_KIT_MID;
                objects[5].lod_group = 1;
                levels[1][7] = 1;
            }
            if let Some(eye) = terrain_distance {
                // A tile without levels, a split tile and a translucent
                // non-caster. All overlap only slot seven.
                for (id, role) in [(count - 4, 0), (count - 3, 3), (count - 2, 3)] {
                    let mut tile = terrain;
                    tile.min = [3.5, -1., -1.];
                    tile.max = [4.5, 1., 1.];
                    tile.lod_role = role;
                    tile.first_index = 90;
                    tile.far_first_index = 180;
                    tile.far_index_count = 6;
                    if id == count - 2 { tile.kind |= BLEND_BIT; }
                    objects[id] = tile;
                    if id == count - 2 { continue; }
                    total += 1;
                    let (n, first) = if role == 3 && eye > crate::TERRAIN_LOD_DISTANCE_M {
                        (6, 180)
                    } else { (3, 90) };
                    expected[7].push([n, 1, first, 0, id as u32]);
                }
                expected[7].sort_unstable_by_key(|c| c[4]);
            }
            // C0 is 100 x 100 m with the entire 400 m light depth.
            // ShadowCull's first 18 rows are the three boxes' planes.
            let mut params = [[0f32; 4]; 33];
            for a in 0..3 {
                for side in 0..2 {
                    let plane = &mut params[a * 2 + side];
                    plane[a] = if side == 0 { 1. } else { -1. };
                    plane[3] = if a == 2 { 200. } else { 50. };
                }
            }
            params[18] = [4., 0., terrain_distance.unwrap_or(0.), crate::TERRAIN_LOD_DISTANCE_M];
            params[19] = [count as u32, u32::from(compact), 1, u32::from(terrain_distance.is_some())].map(f32::from_bits);
            let mut views = [[0f32; 64]; 3 + SLOTS];
            for (slot, centre) in live {
                let vp = glam::Mat4::from_scale_rotation_translation(
                    glam::Vec3::new(1., 1., 1. / 400.), glam::Quat::IDENTITY, glam::Vec3::new(-centre, 0., 0.5));
                views[3 + slot][..16].copy_from_slice(&vp.to_cols_array());
                views[3 + slot][17] = 1.;
            }
            views[3][18] = u32::from(compact) as f32;
            let c0 = init(U::UNIFORM, bytemuck::cast_slice(&params));
            let pages = init(U::UNIFORM, bytemuck::cast_slice(&views));
            let objs = init(U::STORAGE, bytemuck::cast_slice(&objects));
            let groups = init(U::STORAGE, bytemuck::cast_slice(&levels));
            let commands = buffer(3 * count as u64 * crate::DRAW_ARGS_BYTES, U::STORAGE);
            let counts = buffer(64, U::STORAGE | U::COPY_SRC);
            let bins = buffer(BIN_BYTES, U::STORAGE | U::COPY_SRC);
            let draws = buffer(SLOTS as u64 * u64::from(COMMANDS) * crate::DRAW_ARGS_BYTES, U::STORAGE | U::COPY_SRC);
            let read = buffer(4 + BIN_BYTES + draws.size(), U::COPY_DST | U::MAP_READ);
            let mut enc = d.create_command_encoder(&Default::default());
            let mut run = |pipe: &wgpu::ComputePipeline, first: u32, buffers: &[&wgpu::Buffer], workgroups| {
                let entries: Vec<_> = buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry {
                    binding: first + i as u32, resource: b.as_entire_binding(),
                }).collect();
                let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            };
            run(&sun, 0, &[&c0, &objs, &groups, &commands, &counts], (count as u32).div_ceil(64));
            let (workgroups, limit) = page_limits(count as u32, compact, Some(total));
            run(&bin, 1, &[&objs, &commands, &counts, &pages, &draws, &bins], workgroups);
            enc.copy_buffer_to_buffer(&counts, 0, &read, 0, 4);
            enc.copy_buffer_to_buffer(&bins, 0, &read, 4, BIN_BYTES);
            enc.copy_buffer_to_buffer(&draws, 0, &read, 4 + BIN_BYTES, draws.size());
            ctx.queue.submit([enc.finish()]);
            let data: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            assert_eq!(data[0], total);
            let (bins, draws) = data[1..].split_at(BIN_BYTES as usize / 4);
            let mut overflow = 0;
            for (slot, wanted) in expected.iter().enumerate() {
                assert_eq!(bins[slot] as usize, wanted.len(), "compact={compact} slot={slot}");
                let start = slot * cap * 5;
                let mut actual: Vec<[u32; 5]> = draws[start..start + 5 * cap].chunks_exact(5)
                    .take(wanted.len().min(cap)).map(|row| row.try_into().unwrap()).collect();
                assert!(actual.len() <= limit as usize);
                actual.sort_unstable_by_key(|c| c[4]);
                if wanted.len() > cap {
                    overflow |= 1u32 << slot;
                    assert!(actual.windows(2).all(|p| p[0][4] < p[1][4]));
                    assert!(actual.iter().all(|cmd| wanted.contains(cmd)));
                } else {
                    assert_eq!(&actual, wanted, "compact={compact} slot={slot}");
                }
            }
            assert_eq!(bins[SLOTS] & 0xff, overflow);
            assert_eq!(bins[SLOTS + 1], if terrain_distance.is_some() { 1 << 7 } else { 0 });
            assert_eq!(overflow, u32::from(pressure == cap - 1));
            let classes = if classify { [1, 9, 1, 0x81] } else { [0, 0, 0, 0x89] };
            assert_eq!(bins[SLOTS + 2].to_le_bytes(), classes);
            assert_eq!(bins[SLOTS + 3], 0); // no posed lists here
            eprintln!("C0 compact={compact}, groups={workgroups}, page counts {:?}, overflow={overflow}", &bins[..SLOTS]);
        }
    }
}
