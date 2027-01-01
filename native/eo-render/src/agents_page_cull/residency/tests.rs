use super::super::{CameraCull, PERSON, PeopleCull, SkinTable};
use super::*;
use eo_agents::{AgentVertex, GpuAgent, GpuMesh, GpuModel};
use wgpu::util::DeviceExt;

// Both sections straddle a physical page in the middle of a triangle.
// One is baked and one follows a live palette. Each vertex has four
// influences and uses the original signed base and material role.
const COUNT: u32 = PAGE_INDICES as u32 + 2;
const RIG: [u32; 3] = [1, 4, 4];

fn with_skins(check: impl FnOnce(&Skins<'_>)) {
    let models = [0, 1].map(|k| GpuModel {
        meshes: [k; 4],
        class: PERSON,
        ..Default::default()
    });
    let meshes = [0, 1].map(|k| GpuMesh {
        first_index: 3 + k * COUNT,
        index_count: COUNT,
        base_vertex: -1,
        pad: [4 * k, 4, k],
        ..Default::default()
    });
    let mut vertices = Vec::new();
    let mut indices = vec![0u32; 3];
    for (i, role) in [eo_agents::M_ROLE_BODY_SKIN, eo_agents::M_ROLE_CLOTH]
        .into_iter()
        .enumerate()
    {
        for (x, y) in [(0., 0.), (0.08, 0.), (0., 0.08)] {
            vertices.push(AgentVertex {
                pos: [x, 0.8 + y, 0.],
                joints: [0, 1, 2, 3],
                weights: [96, 80, 56, 23],
                tag: eo_agents::tag_with_role(i as u32, 0, role),
                ..Default::default()
            });
        }
        indices.extend((0..COUNT).map(|j| 1 + 3 * i as u32 + j % 3));
    }
    let bones = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]].repeat(8);
    check(&Skins {
        models: &models,
        meshes: &meshes,
        indices: &indices,
        vertices: &vertices,
        bones: &bones,
        clip_base: [0; 4],
        clip_frames: [1; 4],
    });
}

#[test]
fn nanite_skinned_resident_pages_reject_partial_runs_reuse_and_stale_reads() {
    with_skins(|skins| {
        let mut header = [
            [3, COUNT],
            [u32::MAX, 8],
            [2, 384],
            [3 + COUNT, COUNT],
            [u32::MAX, 12],
            [LIVE | 2, 384],
        ];
        let cap = (skins.indices.len() as u64 + PAGE_INDICES as u64) * 4;
        assert!(Pool::new(skins, &header, cap - 4, |n, _| n).is_none());
        let mut pool = Pool::new(skins, &header, cap, |n, _| n).unwrap();
        assert_eq!(pool.published.len(), 1);
        let mut row = [0; 2 * ROW];
        row[..2].copy_from_slice(&[COUNT, 6]);
        row[ROW..ROW + 2].copy_from_slice(&[COUNT, 6]);
        assert_eq!(
            pool.demand(&row),
            vec![2],
            "live camera section has priority"
        );
        row.fill(0);
        row[..2].copy_from_slice(&[COUNT, COUNT]);
        assert!(!pool.install(1, &row, |_, _| panic!("partial install")));
        row[1] = 6;
        row[ROW + VIEW..ROW + VIEW + 2].copy_from_slice(&[COUNT, 6]);
        assert!(pool.install(2, &row, |at, slice| {
            assert_eq!(at, skins.indices.len() as u32);
            assert_eq!(slice, &skins.indices[3..3 + PAGE_INDICES]);
        }));
        assert_eq!(&pool.mapping()[2..6], &[pool.prefix, 0, 0, 0]);
        row[..2].fill(0);
        assert!(pool.install(3, &row, |_, slice| {
            assert_eq!(
                slice,
                &skins.indices[3 + COUNT as usize..3 + COUNT as usize + PAGE_INDICES]
            );
        }));
        assert_eq!(&pool.mapping()[2..6], &[0, 0, pool.prefix, 0]);
        row[..2].copy_from_slice(&[COUNT, 6]);
        assert!(!pool.install(2, &row, |_, _| panic!("late feedback")));
        assert!(pool.install(4, &row, |_, _| {}));
        assert_eq!((pool.uploads, pool.evictions, pool.generation), (3, 2, 3));
        row[..2].copy_from_slice(&[COUNT + 1, 6]);
        row[ROW + VIEW + 1] = COUNT + 3;
        assert!(pool.demand(&row).is_empty());
        header[1][0] = 0;
        header[5][0] = 2;
        assert!(Pool::new(skins, &header, cap, |n, _| n).is_none());
    });
}

#[test]
fn nanite_skinned_resident_indices_drive_camera_velocity_and_sun_after_eviction_gpu() {
    use crate::{GpuContext, GpuOptions};
    use bytemuck::Zeroable;
    use wgpu::BufferUsages as U;
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP skin index residency: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    with_skins(|skins| {
        let d = &ctx.device;
        let table = SkinTable::build(d, skins, true, Some(RIG), |n, _| n.min(2));
        assert_eq!(table.meshes, 2);
        let ibuf = table
            .index_buffer(d, skins.indices, U::INDEX | U::STORAGE | U::COPY_SRC)
            .unwrap();
        let buffer = |contents: &[u8], usage| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let agent = GpuAgent {
            rot: [0., 0., 0., 1.],
            scale: 1.,
            ..Default::default()
        };
        let agents = buffer(bytemuck::cast_slice(&[agent; 2]), U::STORAGE | U::COPY_DST);
        let mut list = [0u32; 18];
        list[1] = 1;
        let visible = buffer(bytemuck::cast_slice(&list), U::STORAGE);
        let mut p = crate::agents::AgParams::zeroed();
        p.counts = [2, 2, 2, 2];
        let params = buffer(bytemuck::bytes_of(&p), U::UNIFORM);
        let mut views = [[0f32; 64]; 11];
        views[3][0] = 0.1;
        views[3][5] = 0.1;
        let pages = buffer(bytemuck::cast_slice(views.as_flattened()), U::UNIFORM);
        let cmds = buffer(
            bytemuck::cast_slice(&[0u32; 30]),
            U::STORAGE | U::COPY_SRC | U::COPY_DST,
        );
        let stats = buffer(bytemuck::cast_slice(&[0u32; 12]), U::STORAGE);
        let sun = PeopleCull::new(d, &table, &agents, &cmds, &visible, &pages, 2, 2);
        let camera = CameraCull::new(d, table, &agents, &cmds, &visible, &params, &stats).unwrap();
        let run = |k: usize, unusual: bool, resident: bool| {
            camera.upload_pages(&ctx.queue, &ibuf);
            camera.upload_pose(&ctx.queue, &skins.bones[12..]);
            let a = GpuAgent {
                model: k as u32,
                ..agent
            };
            let b = GpuAgent {
                clip: if unusual { 4 } else { 0 },
                pos: [0.1, 0., 0.],
                ..a
            };
            ctx.queue
                .write_buffer(&agents, 0, bytemuck::cast_slice(&[a, b]));
            let first = skins.meshes[k].first_index;
            let original = [COUNT, 2, first, u32::MAX, 0];
            let mut rows = [[0; 5]; 6];
            rows[k] = original;
            rows[4 + k] = original;
            ctx.queue
                .write_buffer(&cmds, 0, bytemuck::cast_slice(&rows));
            let stage = d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 80 + ibuf.size(),
                usage: U::MAP_READ | U::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = d.create_command_encoder(&Default::default());
            camera.begin(&mut enc);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                camera.encode(&mut pass, 2);
            }
            sun.encode(&ctx.queue, &mut enc, 1);
            enc.copy_buffer_to_buffer(&cmds, 0, &stage, 0, 40);
            enc.copy_buffer_to_buffer(&sun.cmds, 0, &stage, 40, 40);
            enc.copy_buffer_to_buffer(&ibuf, 0, &stage, 80, ibuf.size());
            ctx.queue.submit([enc.finish()]);
            let words: Vec<u32> =
                bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &stage).unwrap());
            let mut expected = rows[..2].to_vec();
            if resident {
                expected[k][2] = skins.indices.len() as u32;
            }
            assert_eq!(&words[..10], expected.as_flattened());
            expected[k][4] = 2;
            assert_eq!(&words[10..20], expected.as_flattened());
            // The original stream for ray and nonpaged fallback never changes.
            assert_eq!(&words[20..20 + skins.indices.len()], skins.indices);
            let start = 20 + expected[k][2] as usize;
            assert_eq!(
                &words[start..start + COUNT as usize],
                &skins.indices[first as usize..(first + COUNT) as usize]
            );
        };
        for k in [0, 1, 0] {
            // Copy at the following begin, consume the ready read on the
            // next begin and publish at the first subsequent frame update.
            for _ in 0..3 {
                run(k, false, false);
            }
            for _ in 0..3 {
                run(k, false, true);
            }
            let report = camera.status();
            let measured = &report["sample"]["index_pages"];
            assert_eq!(measured["generation"], report["index_pages"]["generation"]);
            for view in ["camera", "sun"] {
                assert_eq!(measured[view]["resident_commands"], 1);
                assert_eq!(measured[view]["live_resident_commands"], k);
                assert_eq!(measured[view]["missing_commands"], 0);
                assert_eq!(measured[view]["witness"]["mesh"], k);
                assert_eq!(measured[view]["witness"]["rig"], json!(skins.meshes[k].pad));
            }
            // The unsupported second instance vetoes a resident first instance.
            run(k, true, false);
        }
        let report = camera.status();
        assert_eq!(report["index_pages"]["uploaded"], 6);
        assert_eq!(report["index_pages"]["evicted"], 4);
        assert_eq!(report["index_pages"]["resident"], 2);
    });
}
