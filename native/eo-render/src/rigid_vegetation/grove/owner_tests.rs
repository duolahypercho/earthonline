use super::*;
use crate::{
    authored::GpuLodGroup,
    camera::frustum_planes,
    landmarks::{chunk_plantings, push_chunks},
    scene::{LOD_LANDMARK_NEAR, ObjectKind, Scene},
};
use eo_landmarks::grove::{self, Tree};
use glam::Vec3;
use wgpu::util::DeviceExt;

fn shrub_rows() -> (Site, Vec<GpuObject>) {
    let site = &grove::SITES[0];
    let tea = Tree {
        at: [0., 0., -10.],
        height: 4.5,
        radius: 2.6,
        species: grove::TEA_TREE,
        seed: 232,
    };
    let trees = [
        tea,
        Tree {
            species: grove::MONTEREY_PINE,
            seed: 423,
            ..tea
        },
        Tree {
            species: grove::UNDERSTORY,
            at: [0., 0., 10.],
            seed: 11,
            ..tea
        },
    ];
    let (remaining, _) = grove::split_for_models(&trees);
    let landmark =
        grove::landmark4_with(site, [0.; 2], &remaining, &trees, &|_, _| Some(0.)).unwrap();
    let plants = grove::low_sources(site, &trees, &landmark).unwrap();
    let mut spans = HashMap::new();
    let mut site = Site::split(&landmark, plants, 3, &mut spans).unwrap();
    let mut scene = Scene {
        vertices: vec![],
        indices: vec![],
        objects: vec![],
        stats: Default::default(),
        world_min: [f32::MAX; 3],
        world_max: [f32::MIN; 3],
    };
    for (i, d) in landmark.draws.iter().enumerate() {
        let Some(ranges) = spans.get(&(i + 3)) else {
            assert!(matches!(d.key.as_str(), "floor" | "far"));
            continue;
        };
        let chunks = chunk_plantings(&d.mesh, ranges);
        assert_eq!(chunks.len(), 2);
        for (c, span) in chunks.iter().zip(ranges) {
            for (a, &b) in c.idx.iter().zip(&d.mesh.indices[span.clone()]) {
                let v = 3 * b as usize;
                assert_eq!(&c.verts[*a as usize].pos[..], &d.mesh.positions[v..v + 3]);
            }
        }
        let start = scene.objects.len();
        push_chunks(
            &mut scene,
            chunks,
            ObjectKind::Landmark,
            LOD_LANDMARK_NEAR,
            0,
            i as u32,
        );
        site.record(&d.key, start, &mut scene.objects[start..]);
    }
    assert!(site.matches(&scene.objects));
    (site, scene.objects)
}

#[test]
fn only_the_two_original_owners_change_and_rollback_restores_every_word() {
    let (mut site, mut objects) = shrub_rows();
    let original = objects.clone();
    objects[2].index_count -= 3;
    assert!(!site.matches(&objects));
    objects.clone_from(&original);
    for (active, changed) in [
        ([true, false], true),
        ([true, false], false),
        ([false, true], true),
        ([false; 2], true),
    ] {
        let mut writes = 0;
        assert_eq!(
            site.publish(&active, |start, rows| {
                writes += 1;
                objects[start..start + rows.len()].copy_from_slice(rows);
            }),
            changed
        );
        assert_eq!(writes, if changed { 2 } else { 0 });
        for (i, &on) in active.iter().enumerate() {
            assert_eq!(site.replaced(i), Some([on; 2]));
        }
        for (i, o) in objects.iter().enumerate() {
            let mut expected = original[i];
            if active[i % 2] {
                expected.far_first_index = REPLACED;
            }
            assert_eq!(*o, expected);
            assert!(is_source(o));
        }
    }
    assert_eq!(objects, original);
}

#[test]
fn current_camera_and_c0_choose_separate_sides_of_the_same_pair() {
    let (site, _) = shrub_rows();
    let north = Camera::new(Vec3::new(0., 2., 0.), 0., 0., 16. / 9.);
    let south = Camera {
        yaw: std::f32::consts::PI,
        ..north
    };
    let view = |camera: &Camera, sun: Option<&Camera>, enter| {
        let planes = |cam: &Camera| frustum_planes(cam.view_proj()).map(|p| p.to_array());
        let mut d = [Demand::default(); 2];
        site.demand(
            &View {
                camera,
                planes: planes(camera),
                c0: sun.map(planes),
                focal: 1.,
                enter,
            },
            &mut d,
        );
        d.map(|p| (p.camera > 0, p.c0 > 0))
    };
    assert_eq!(
        view(&north, Some(&south), 100.),
        [(true, false), (false, true)]
    );
    assert_eq!(
        view(&south, Some(&south), 100.),
        [(false, false), (true, true)]
    );
    assert_eq!(view(&south, None, 100.), [(false, false), (true, false)]);
    assert_eq!(view(&north, Some(&north), 0.), [(false, false); 2]);
    let far = Camera {
        eye: Vec3::new(0., 2., 120.),
        ..north
    };
    assert_eq!(view(&far, Some(&far), 500.), [(false, false); 2]);
}

#[test]
fn gpu_landmark_culls_agree_on_the_pair_and_keep_outer_cascades() {
    use wgpu::BufferUsages as U;
    let opts = crate::GpuOptions::default();
    let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts)
    else {
        eprintln!("SKIP: no GPU adapter");
        return;
    };
    let (mut site, mut objects) = shrub_rows();
    let d = &ctx.device;
    let buffer = |usage, contents: &[u8]| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            usage,
            contents,
        })
    };
    let scene = buffer(U::STORAGE | U::COPY_DST, bytemuck::cast_slice(&objects));
    let group = GpuLodGroup {
        center: [0.; 3],
        radius: 1.,
        ready: 0,
        detailed: 1,
        kind: 3,
        level: 0,
    };
    let groups = buffer(U::STORAGE, bytemuck::bytes_of(&group));
    let mut shadow = [0u32; 132];
    shadow[76] = objects.len() as u32;
    shadow[78] = 7;
    let sun = buffer(U::UNIFORM, bytemuck::cast_slice(&shadow));
    let counters = buffer(U::STORAGE, &[0; 64]);
    let camera = buffer(U::UNIFORM, &[0; 512]);
    let hlod = buffer(U::STORAGE, &[0; 16]);
    let near = buffer(U::STORAGE | U::COPY_SRC, &[0; 16]);
    let casts = buffer(U::STORAGE | U::COPY_SRC, &[0; 240]);
    let shader = crate::city_cull_source(false, false)
        + r#"
@compute @workgroup_size(4)
fn selected(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    draws[i] = lod_select(i, objects[i]).x + hlod_state[0];
}
"#;
    let dispatch = |src: &str, entry: &str, bindings: &[(u32, &wgpu::Buffer)]| {
        let module = crate::pipeline_threads::module(d, None, src);
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let entries = bindings
            .iter()
            .map(|&(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        (pipe, bg)
    };
    let eye = dispatch(
        &shader,
        "selected",
        &[
            (0, &camera),
            (1, &scene),
            (2, &near),
            (4, &groups),
            (7, &hlod),
        ],
    );
    let light = dispatch(
        crate::wgsl!("../../look_shadow_cull.wgsl"),
        "shadow_cull",
        &[
            (0, &sun),
            (1, &scene),
            (2, &groups),
            (3, &casts),
            (4, &counters),
        ],
    );
    for active in [[true, false], [false, true], [false; 2]] {
        site.publish(&active, |start, rows| {
            objects[start..start + rows.len()].copy_from_slice(rows);
            ctx.queue.write_buffer(
                &scene,
                (start * std::mem::size_of::<GpuObject>()) as u64,
                bytemuck::cast_slice(rows),
            );
        });
        let mut enc = d.create_command_encoder(&Default::default());
        for (pipe, bg) in [&eye, &light] {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256,
            usage: U::MAP_READ | U::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&near, 0, &read, 0, 16);
        enc.copy_buffer_to_buffer(&casts, 0, &read, 16, 240);
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(&ctx, &read).unwrap();
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        for i in 0..4 {
            let original = u32::from(!active[i % 2]);
            assert_eq!(words[i], original);
            for c in 0..3 {
                let cmd = &words[4 + 5 * (4 * c + i)..];
                assert_eq!(cmd[0], objects[i].index_count);
                assert_eq!(cmd[1], if c == 0 { original } else { 1 });
                assert_eq!(cmd[2], objects[i].first_index);
            }
        }
    }
}

#[test]
fn full_site_rolls_back_in_two_descriptor_writes_without_geometry() {
    let (mut site, original) = shrub_rows();
    let mut objects = original.clone();
    for selected in [[true, true], [false, false]] {
        let mut owner_bytes = 0;
        let mut owner_writes = 0;
        assert!(site.publish(&selected, |first, rows| {
            owner_bytes += std::mem::size_of_val(rows);
            owner_writes += 1;
            objects[first..first + rows.len()].copy_from_slice(rows);
        }));
        assert_eq!(owner_bytes, std::mem::size_of_val(original.as_slice()));
        assert_eq!(owner_writes, 2);
    }
    assert_eq!(objects, original);
}
