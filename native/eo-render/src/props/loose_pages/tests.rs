use super::*;
use crate::{
    GpuContext, GpuOptions,
    props::{self, GpuPropInstance, PrParams},
};
use bytemuck::Zeroable;
const MODEL: usize = eo_props::Model::SignPost as usize;
const FIRST: u32 = 3;
const HALF: u32 = 3 * CLUSTER_TRIANGLES as u32;
const COUNT: u32 = HALF + 3;
const BASE: i32 = -3;

fn geometry() -> (
    Vec<GpuPropModel>,
    [GpuPropMesh; 2],
    Vec<PropVertex>,
    Vec<u32>,
) {
    let mut models = vec![GpuPropModel::default(); MODEL + 1];
    models[MODEL].meshes = [1, u32::MAX, u32::MAX, u32::MAX];
    let mesh = GpuPropMesh {
        first: FIRST,
        count: COUNT,
        base_vertex: BASE,
        ..Default::default()
    };
    let mut indices = vec![0; FIRST as usize];
    indices.extend([3u32, 4, 5].repeat(CLUSTER_TRIANGLES));
    indices.extend([6, 7, 8]);
    let mut vertices = Vec::new();
    for x in [-3., 3.] {
        for (dx, y) in [(0., 0.), (0.1, 0.), (0., 0.1)] {
            vertices.push(PropVertex {
                pos: [x + dx, y, 0.5],
                ..Default::default()
            });
        }
    }
    (models, [GpuPropMesh::default(), mesh], vertices, indices)
}

fn types() -> String {
    props::pr_types_src_from(props::PrTypesFacts {
        loose: true,
        ..props::pr_types_facts(None)
    })
}

#[test]
fn nanite_piece_pages_shader_validates() {
    crate::cache_visibility_test::validate(&shader(&types()));
}

#[test]
fn nanite_piece_pages_decode_signed_tiles_without_aliasing_missing_samples() {
    assert_eq!(instance_tile(0), None);
    assert_eq!(instance_tile(0x8000), None);
    assert_eq!(instance_tile(0x8000_0000), None);
    assert_eq!(instance_tile(0x8000_8000), Some([0, 0]));
    assert_eq!(instance_tile(0xffff_0001), Some([-32767, 32767]));
}

#[test]
fn nanite_piece_pages_require_complete_opaque_source_and_tail_space() {
    let (models, meshes, mut vertices, indices) = geometry();
    let make = |mesh, vertices: &[PropVertex]| {
        Catalogue::new(&models, &[meshes[0], mesh], vertices, &indices, 512)
    };
    let source = meshes[1];
    let catalogue = make(source, &vertices).unwrap();
    assert_eq!(catalogue.ranges, vec![None, Some((FIRST, COUNT, BASE))]);
    assert_eq!(catalogue.bounds[models.len() + 5], [2, HALF]);
    // Single-leaf fixtures such as sign plates remain eligible too.
    assert!(make(GpuPropMesh { count: 3, ..source }, &vertices).is_some());
    for invalid in [
        GpuPropMesh {
            base_vertex: -4,
            ..source
        },
        GpuPropMesh {
            count: COUNT + 3,
            ..source
        },
        GpuPropMesh {
            count: COUNT - 1,
            ..source
        },
        GpuPropMesh {
            cut_count: 3,
            ..source
        },
        GpuPropMesh {
            glass_slot: 1,
            ..source
        },
        GpuPropMesh { pad: 1, ..source },
    ] {
        assert!(make(invalid, &vertices).is_none());
    }
    vertices[5].pad = 1;
    assert!(make(source, &vertices).is_none());
    vertices[5].pad = 0;
    vertices[5].pos[0] = f32::NAN;
    assert!(make(source, &vertices).is_none());
    let prefix = indices.len() + 17;
    let limit = (prefix + crate::cluster_geometry::PAGE_INDICES) as u64 * 4;
    assert!(Pool::rigid(&indices, prefix, &catalogue.ranges, limit - 4, |n, _| n).is_none());
    let pool = Pool::rigid(&indices, prefix, &catalogue.ranges, limit, |n, _| n).unwrap();
    assert_eq!(pool.index_bytes(), limit);
}

#[test]
fn nanite_piece_pages_gpu_follow_packed_pose_across_both_views_and_restore() {
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(c) => c,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP rigid prop pages: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    let q = &ctx.queue;
    let (models, meshes, vertices, indices) = geometry();
    let catalogue = Catalogue::new(&models, &meshes, &vertices, &indices, 512).unwrap();
    // The existing streamed plant tail is not part of any resident section.
    let prefix = indices.len() as u32 + 17;
    let pool = Pool::rigid(
        &indices,
        prefix as usize,
        &catalogue.ranges,
        1 << 20,
        |n, _| n,
    )
    .unwrap();
    let create = |bytes: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytes,
            usage,
        })
    };
    let mut initial = vec![0xdeadbeefu32; pool.index_bytes() as usize / 4];
    initial[..indices.len()].copy_from_slice(&indices);
    let ibuf = create(
        bytemuck::cast_slice(&initial),
        U::INDEX | U::COPY_DST | U::COPY_SRC,
    );
    let mut params = PrParams::zeroed();
    params.counts = [2, 2, 2, models.len() as u32];
    params.mode = [3, 3, 0, 0];
    params.planes = [
        [1., 0., 0., 1.],
        [-1., 0., 0., 1.],
        [0., 1., 0., 1.],
        [0., -1., 0., 1.],
        [0., 0., 1., 0.],
        [0., 0., -1., 1.],
    ];
    let both = create(bytemuck::bytes_of(&params), U::UNIFORM);
    params.mode = [1, 1, 0, 0];
    let camera = create(bytemuck::bytes_of(&params), U::UNIFORM);
    let mut views = [0f32; 192];
    views[..16].copy_from_slice(&glam::Mat4::IDENTITY.to_cols_array());
    let shadows = create(bytemuck::cast_slice(&views), U::UNIFORM);
    let models_gpu = create(bytemuck::cast_slice(&models), U::STORAGE);
    // Mesh 1 compacts into indirect slot zero. The other views and slots
    // contain sentinels so any accidental write is visible.
    let mut rows = [u32::MAX; 12];
    rows[0] = 1 << 20;
    rows[1] = 1 << 20;
    rows[6] = (1 << 20) | 1;
    rows[7] = (1 << 20) | 1;
    let records = create(bytemuck::cast_slice(&rows), U::STORAGE | U::COPY_DST);
    let visible = create(bytemuck::cast_slice(&[0u32, 1, 0, 1]), U::STORAGE);
    let commands = create(&[0; 12 * 2 * 5 * 4], U::STORAGE | U::COPY_SRC | U::COPY_DST);
    let stats = create(&[0; 64], U::STORAGE | U::COPY_DST);
    let instances = create(&[0; 96], U::STORAGE | U::COPY_DST);
    let pages = Pages::new(
        d,
        catalogue,
        pool,
        &types(),
        Inputs {
            instances: &instances,
            models: &models_gpu,
            records: &records,
            visible: &visible,
            commands: &commands,
            stats: &stats,
            cascades: &shadows,
            params: [&both, &camera],
        },
    );
    let stage = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: commands.size() + ibuf.size() + pages.counts.size(),
        usage: U::MAP_READ | U::COPY_DST,
        mapped_at_creation: false,
    });
    let render_at = |roll: f64, mixed: bool, late: bool, loose: bool, stale: bool, z: f32| {
        let mut post = GpuPropInstance {
            pos: [-3., 0., z],
            scale: [1.; 3],
            model: MODEL as u32,
            ..Default::default()
        };
        let other = GpuPropInstance {
            pos: [3., 0., 0.],
            ..post
        };
        if loose {
            post.lamp = 0x4c4f4f53;
            post.pad = eo_props::boats::afloat_word(roll, 0.);
        }
        pages.set_parts(loose.then_some((17, 0)).into_iter());
        q.write_buffer(&instances, 0, bytemuck::cast_slice(&[post, other]));
        let mut source = [0u32; 12 * 2 * 5];
        for (at, base) in [(0, 0), (20, 2)] {
            source[at..at + 5].copy_from_slice(&[
                COUNT,
                1 + u32::from(mixed),
                FIRST,
                if stale { 0 } else { BASE as u32 },
                base,
            ]);
        }
        source[40..45].copy_from_slice(&[123, 2, 3, 4, 5]);
        source[80..85].copy_from_slice(&[234, 2, 3, 4, 5]);
        q.write_buffer(&commands, 0, bytemuck::cast_slice(&source));
        q.write_buffer(&stats, 0, bytemuck::cast_slice(&[1000u32; 16]));
        pages.upload(q, &ibuf);
        let mut enc = d.create_command_encoder(&Default::default());
        pages.begin(&mut enc, true);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pages.encode(&mut pass, late);
        }
        enc.copy_buffer_to_buffer(&commands, 0, &stage, 0, commands.size());
        enc.copy_buffer_to_buffer(&ibuf, 0, &stage, commands.size(), ibuf.size());
        enc.copy_buffer_to_buffer(
            &pages.counts,
            0,
            &stage,
            commands.size() + ibuf.size(),
            pages.counts.size(),
        );
        q.submit([enc.finish()]);
        let bytes = crate::read_mapped(&ctx, &stage).unwrap();
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
        let (draws, rest) = words.split_at(source.len());
        let (arena, feedback) = rest.split_at(initial.len());
        assert_eq!(&arena[..prefix as usize], &initial[..prefix as usize]);
        if loose && !stale && feedback[0] > 0 {
            let (offset, count) = if mixed {
                (0, COUNT)
            } else if roll == 0. {
                (HALF, 3)
            } else {
                (0, HALF)
            };
            for at in [0, 20] {
                if late && at == 20 {
                    continue;
                }
                source[at] = count;
                source[at + 2] = prefix + offset;
                let start = (prefix + offset) as usize;
                let old = (FIRST + offset) as usize;
                assert_eq!(
                    &arena[start..start + count as usize],
                    &indices[old..old + count as usize]
                );
            }
        }
        assert_eq!(
            draws, source,
            "roll={roll}, mixed={mixed}, late={late}, stale={stale}"
        );
        feedback[..COUNTERS].to_vec()
    };
    let render = |roll, mixed, late, loose, stale| render_at(roll, mixed, late, loose, stale, 0.);
    let cold = render(0., false, false, true, false);
    assert_eq!(&cold[..6], &[0, 0, 0, 0, 1, 1]);
    // Let the real asynchronous request ring publish a complete page.
    let mut warm = cold;
    for _ in 0..8 {
        warm = render(0., false, false, true, false);
        if warm[0] > 0 {
            break;
        }
    }
    assert_eq!(&warm[..6], &[1, 1, 1, 1, 0, 0]);
    // Same slot and packed pose, opposite side of z = 0. Both frusta
    // still contain the same leaf at z = 0.5 relative to the post.
    let moved = render_at(0., false, false, true, false, -0.125);
    for view in 0..2 {
        assert_eq!(instance_tile(warm[30 + view]), Some([-1, 0]));
        assert_eq!(instance_tile(moved[30 + view]), Some([-1, -1]));
        assert_eq!(warm[13 + 10 * view], moved[13 + 10 * view]);
    }
    let turned = render(std::f64::consts::PI, false, false, true, false);
    assert_eq!(&turned[..4], &[1, 1, 1, 1]);
    assert_eq!(&render(0., true, false, true, false)[..4], &[1, 1, 0, 0]);
    let late = render(0., false, true, true, false);
    assert_eq!(&late[..4], &[1, 0, 1, 0]);
    assert_eq!(instance_tile(late[30]), Some([-1, 0]));
    assert_eq!(instance_tile(late[31]), None);
    assert_eq!(&render(0., false, false, true, true)[8..10], &[1, 1]);
    assert!(pages.status()["sample"].is_object());
    let submitted = pages.frames.load(Ordering::Relaxed);
    render(0., false, false, false, false);
    assert_eq!(pages.frames.load(Ordering::Relaxed), submitted);
    assert!(pages.status()["sample"].is_null());
}
