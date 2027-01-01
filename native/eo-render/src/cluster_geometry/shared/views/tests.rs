use super::*;
use crate::{
    GpuContext, GpuOptions,
    cluster_geometry::{Cluster, MISSING},
    scene::ObjectKind,
};
use bytemuck::Zeroable;
use wgpu::BufferUsages as Usage;

const WINDOWS: [(f32, f32); 6] = [
    (-6., -4.),
    (-1., 1.),
    (4., 6.),
    (-6., 6.),
    (2., 3.),
    (-4.5, -4.5),
];
const X: [f32; 3] = [-5., 0., 5.];

fn fixture() -> (Cooked, GpuObject) {
    let object = GpuObject::new(ObjectKind::Model, [-5.5, 0., 2.], [5.5, 1., 2.], 12, 9, 7);
    let mut mesh = Cooked {
        shared: true,
        object_ids: vec![0],
        coarse_indices: vec![0, 3, 6],
        ..Cooked::default()
    };
    mesh.page_report.applied = true;
    mesh.page_report.nanite_lod = true;
    for (id, x) in X.into_iter().enumerate() {
        mesh.clusters.push(Cluster {
            min: [x - 0.5, 0., 2.],
            max: [x + 0.5, 1., 2.],
            coarse_first: id as u32,
            coarse_count: 3,
            page: MISSING,
            ..Cluster::zeroed()
        });
    }
    (mesh, object)
}

#[test]
fn nanite_aux_views_keep_legacy_interface_for_unusable_tables() {
    let (mut mesh, mut object) = fixture();
    assert!(collect(&mesh, &[object], true, |_, _, _| {}).is_some());
    object.index_count += 3;
    assert!(collect(&mesh, &[object], true, |_, _, _| {}).is_none());
    object.index_count -= 3;
    mesh.page_report.nanite_lod = false;
    assert!(collect(&mesh, &[object], true, |_, _, _| {}).is_none());
}

#[test]
fn nanite_aux_views_gpu_culls_match_all_source_triangles() {
    compare_views(false);
}

#[test]
fn nanite_aux_views_streamed_bank_matches_source_and_ignores_rebased_draws() {
    compare_views(true);
}

fn compare_views(streamed: bool) {
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP auxiliary Nanite cull readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    let (mesh, object) = fixture();
    let leaves = if streamed {
        let empty = Cooked {
            stream_kit: Some(crate::cluster_geometry::KitConfig {
                camera: true,
                cache_dir: None,
                storage: crate::cluster_geometry::Storage::Shared,
            }),
            shared: true,
            ..Default::default()
        };
        let buffer = table(d, &empty, &[object], |_, _, _| {}).unwrap();
        let last = crate::cluster_draw::ClusterDraw::secondary_shape().0 - 1;
        assert_eq!(
            publish(
                &ctx.queue,
                &buffer,
                last,
                0,
                (object.first_index, object.index_count),
                &mesh
            ),
            Some(3)
        );
        buffer
    } else {
        table(d, &mesh, &[object], |_, _, _| {}).unwrap()
    };
    let init = |bytes: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytes,
            usage,
        })
    };
    let objects = init(bytemuck::bytes_of(&object), Usage::STORAGE);
    let groups = init(&[0; 32], Usage::STORAGE);
    let mut planes = vec![0u32; 36 * 4];
    for (k, (l, r)) in WINDOWS.into_iter().enumerate() {
        planes[k * 24..k * 24 + 8]
            .copy_from_slice(&[1., 0., 0., -l, -1., 0., 0., r].map(f32::to_bits));
    }
    let faces = init(bytemuck::cast_slice(&planes), Usage::UNIFORM);
    let shadow_module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            shadow(crate::wgsl!("../../../look_shadow_cull.wgsl").to_string()).into(),
        ),
    });
    let probe_module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            probe(crate::wgsl!("../../../probe_cull.wgsl").to_string()).into(),
        ),
    });
    let run = |entry: &str, params: Vec<u32>| {
        let sun = entry == "shadow_cull";
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: if sun { &shadow_module } else { &probe_module },
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniform = init(bytemuck::cast_slice(&params), Usage::UNIFORM);
        let output = || init(&[0; 64], Usage::STORAGE | Usage::COPY_SRC);
        let draws = output();
        let counters = output();
        let mut bindings = vec![
            (0, &uniform),
            (1, &objects),
            (2, &groups),
            (4, &counters),
            (6, &leaves),
        ];
        if entry != "probe_count" {
            bindings.push((3, &draws));
        }
        if !sun {
            bindings.push((5, &faces));
        }
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &bindings
                .into_iter()
                .map(|(binding, b)| wgpu::BindGroupEntry {
                    binding,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 128,
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&draws, 0, &read, 0, 64);
        enc.copy_buffer_to_buffer(&counters, 0, &read, 64, 64);
        ctx.queue.submit([enc.finish()]);
        bytemuck::pod_collect_to_vec::<u8, u32>(&crate::read_mapped(&ctx, &read).unwrap())
    };

    // Unculled camera source. Each disconnected triangle has one vertex at
    // either side of the interval, so clipping is exact, including contact.
    let source = |view: usize| {
        let (left, right) = WINDOWS[view];
        X.iter()
            .enumerate()
            .filter(|(_, x)| **x + 0.5 >= left && **x - 0.5 <= right)
            .map(|(i, _)| i as u32)
            .collect::<Vec<_>>()
    };
    let check = |draw: &[u32], count: u32, view: usize| {
        let expected = source(view);
        assert_eq!(count, u32::from(!expected.is_empty()));
        if expected.is_empty() {
            return;
        }
        let first = (draw[2] - object.first_index) / 3;
        let actual: Vec<_> = (first..first + draw[0] / 3).collect();
        assert_eq!(actual, expected, "view {view}");
        assert_eq!((draw[1], draw[3], draw[4]), (1, 7, 0));
    };
    for compact in [0, 1] {
        let mut params = vec![0; 132];
        params[..72].copy_from_slice(&planes[..72]);
        params[76..79].copy_from_slice(&[1, compact, 7]);
        let out = run("shadow_cull", params);
        for i in 0..3 {
            check(&out[i * 5..], out[16 + i], i);
        }
    }
    for i in 0..6 {
        let mut params = vec![0; 32];
        params[..24].copy_from_slice(&planes[i * 24..i * 24 + 24]);
        params[27] = 100f32.to_bits();
        params[28] = 1;
        let out = run("probe_cull", params.clone());
        check(&out, out[16], i);
        if i == 0 {
            let counts = run("probe_count", params);
            assert_eq!(&counts[20..26], &[1, 1, 1, 1, 0, 1]);
        }
    }
    if streamed {
        // A newly relocated draw cannot be trimmed with another owner's bounds.
        publish(
            &ctx.queue,
            &leaves,
            0,
            0,
            (object.first_index + 3, object.index_count),
            &mesh,
        )
        .unwrap();
        let mut params = vec![0; 32];
        params[..24].copy_from_slice(&planes[..24]);
        params[27] = 100f32.to_bits();
        params[28] = 1;
        let out = run("probe_cull", params);
        assert_eq!(&out[..3], &[object.index_count, 1, object.first_index]);
    }
}
