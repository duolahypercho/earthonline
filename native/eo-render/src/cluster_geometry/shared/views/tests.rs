use super::*;
use crate::{
    GpuContext, GpuOptions,
    cluster_geometry::{Cluster, MISSING},
    scene::ObjectKind,
};
use bytemuck::Zeroable;
use wgpu::{Buffer, BufferUsages as Usage};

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
    compare_views(false, source::Capture(false));
}

#[test]
fn nanite_aux_views_streamed_bank_matches_source_and_ignores_rebased_draws() {
    compare_views(true, source::Capture(false));
}

#[test]
fn nanite_aux_views_exclude_old_frame_and_count_only_the_drawn_face() {
    let mut observations = Observed::default();
    let frame = crate::FrameBounds {
        frame: 10,
        probe: Some((glam::Vec3::ZERO, 2, 7)),
        ..Default::default()
    };
    let read = |buf, lane| match (buf, lane) {
        (crate::FB_PROBE, 0) => 6,
        (crate::FB_PROBE, 10) => 5,
        (crate::FB_PROBE, 11) => 1,
        _ => 0,
    };
    observations.record(frame, None, read);
    observations.record(crate::FrameBounds { frame: 9, ..frame }, None, |_, _| 0);
    observations.record(
        crate::FrameBounds {
            frame: 11,
            probe_count: Some(glam::Vec3::ZERO),
            ..Default::default()
        },
        None,
        read,
    );
    let report = observations.report(12, 8);
    assert_eq!(report["probe"]["frame"], 10);
    assert_eq!(report["probe"]["face"], 2);
    assert_eq!(report["probe"]["trimmed"], 5);
    assert_eq!(report["probe"]["rejected"], 1);
    assert_eq!(report["probe"]["within_bounds"], true);
    assert!(report["sun"].is_null());
    for (now, start) in [(10, 10), (9, 1), (15, 1)] {
        assert!(observations.report(now, start)["probe"].is_null());
    }
    observations.record(
        crate::FrameBounds {
            frame: 13,
            probe: Some((glam::Vec3::ZERO, 3, 4)),
            ..frame
        },
        None,
        read,
    );
    assert_eq!(observations.report(14, 0)["probe"]["within_bounds"], false);
}

fn projected_materials() -> Vec<crate::authored::GpuMaterial> {
    let mut materials = vec![crate::authored::GpuMaterial::vertex_colour(); 130];
    materials[31].rough_flatten =
        crate::landmarks::detail_surface_tag(Some("park-bridge-cobble"), None).unwrap();
    materials[129] = materials[31];
    materials[129].layer = crate::park_pbr4k::GEOMETRIC_HEIGHT;
    materials
}

#[test]
fn nanite_aux_views_clip_projected_bindings_preserve_bank_and_static_offsets() {
    let materials = projected_materials();
    let original = vec![[1, 1, 4, 2], [2, 3, 12, 9], [1; 4], [2; 4], [3; 4], [4; 4]];
    let mut rows = original.clone();
    source::mark_projected(&mut rows, &materials, 8);
    assert_eq!(
        rows, original,
        "a tight binding must retain the original table"
    );
    source::mark_projected(&mut rows, &materials, 9);
    assert_eq!(rows[0], [1, 5, 7, 2]);
    assert_eq!(rows[1..4], original[1..4]);
    assert_eq!(
        rows[4..7],
        [[130, 0, 0, 0], [1u32 << 31, 0, 0, 0], [2, 0, 0, 0]]
    );
    assert_eq!(rows[7..], original[4..]);
}

#[test]
fn nanite_aux_views_clip_keeps_original_counter_layout_when_disabled() {
    for enabled in [false, true] {
        let c = source::Capture(enabled);
        assert_eq!(c.offset(crate::FB_SHADOW), crate::FB_SHADOW);
        assert_eq!(c.offset(crate::FB_PROBE), crate::FB_SHADOW + c.bytes(true));
        assert_eq!(
            c.offset(crate::FB_TREES),
            c.offset(crate::FB_PROBE) + c.bytes(false) + 16
        );
        assert_eq!(c.offset(crate::FB_HLOD), c.offset(crate::FB_TREES) + 32);
        assert_eq!(c.offset(crate::FB_BYTES), c.offset(crate::FB_HLOD) + 32);
        assert_eq!(c.offset(crate::FB_BYTES) > crate::FB_BYTES, enabled);
    }
}

#[test]
fn nanite_aux_views_clip_source_uses_delayed_serial_and_refuses_short_lists() {
    let frame = crate::FrameBounds {
        frame: 51,
        probe: Some((glam::Vec3::ZERO, 4, 1)),
        ..Default::default()
    };
    let mut reads = Observed::default();
    let word = |at, lane| {
        assert_eq!(at, crate::FB_PROBE);
        match lane {
            0 | 10 => 1,
            _ => 0,
        }
    };
    reads.record(frame, Some(30), word);
    reads.record(crate::FrameBounds { frame: 50, ..frame }, Some(29), word);
    let out = reads.report(53, 49);
    let src = &out["probe"]["sources"];
    assert_eq!(src["serial"], 30);
    assert_eq!(src["view"], 4);
    // A trimmed command with no source record must not certify the list.
    assert_eq!(src["valid"], false);
    assert!(reads.report(53, 51)["probe"].is_null());
    assert!(reads.report(56, 49)["probe"].is_null());
    reads.record(crate::FrameBounds { frame: 54, ..frame }, None, word);
    assert!(reads.report(55, 49)["probe"]["sources"].is_null());
}

#[test]
fn nanite_aux_views_clip_source_matches_actual_gpu_commands() {
    compare_views(false, source::Capture(true));
    compare_views(true, source::Capture(true));
}

fn compare_views(streamed: bool, capture: source::Capture) {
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
        let buffer = table(d, &empty, &[object], true, |_, _, _| {}).unwrap();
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
        table(d, &mesh, &[object], true, |_, _, _| {}).unwrap()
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
            capture
                .shader(
                    shadow(crate::wgsl!("../../../look_shadow_cull.wgsl").to_string()),
                    true,
                )
                .into(),
        ),
    });
    let probe_module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            capture
                .shader(
                    probe(crate::wgsl!("../../../probe_cull.wgsl").to_string()),
                    false,
                )
                .into(),
        ),
    });
    let dispatch = |entry: &str, params: Vec<u32>, objects: &Buffer, leaves: &Buffer| {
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
        let extent = capture.bytes(sun).max(64);
        let counters = init(&vec![0; extent as usize], Usage::STORAGE | Usage::COPY_SRC);
        let mut bindings = vec![
            (0, &uniform),
            (1, objects),
            (2, &groups),
            (4, &counters),
            (6, leaves),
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
            size: 64 + extent,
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
        enc.copy_buffer_to_buffer(&counters, 0, &read, 64, extent);
        ctx.queue.submit([enc.finish()]);
        bytemuck::pod_collect_to_vec::<u8, u32>(&crate::read_mapped(&ctx, &read).unwrap())
    };

    let run = |entry: &str, params| dispatch(entry, params, &objects, &leaves);
    if capture.0 && !streamed {
        // One shared geometric cell, one unsliced original, and a material
        // outside the projected family. The same cull emits all three.
        let materials = projected_materials();
        let cells = [129, 31, 32].map(|material| GpuObject {
            kind: ObjectKind::Landmark as u32,
            material,
            ..object
        });
        let table =
            table_with_sources(d, &mesh, &cells, true, Some(&materials), |_, _, _| {}).unwrap();
        let draws = init(bytemuck::cast_slice(&cells), Usage::STORAGE);
        for (window, kept) in [(0, 3u32), (3, 9)] {
            let mut params = vec![0; 132];
            params[..24].copy_from_slice(&planes[24 * window..24 * (window + 1)]);
            params[76..79].copy_from_slice(&[3, 1, 1]);
            let out = dispatch("shadow_cull", params, &draws, &table);
            let data = source::read(42, true, 0, 3, |lane| out[16 + lane]);
            assert_eq!(data["valid"], true, "{data}");
            assert_eq!(data["commands"], 3);
            assert_eq!(out[22], u32::from(kept < 9));
            let projected = &data["projected"];
            let rows = projected["spans"].as_array().unwrap();
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0]["object"], 1);
            assert_eq!(rows[0]["leaves"], 0);
            assert_eq!(rows[0]["count"], 9);
            assert_eq!(rows[1], data["spans"][0]);
            assert_eq!(rows[1]["leaves"], 3);
            assert_eq!(rows[1]["count"], kept);
            for row in rows {
                let slot = row["slot"].as_u64().unwrap() as usize;
                let command = &out[5 * slot..][..5];
                assert_eq!(row["object"], command[4]);
                assert_eq!(row["material"], cells[command[4] as usize].material);
                assert_eq!(row["first"], command[2]);
                assert_eq!(row["count"], command[0]);
                assert_eq!(row["base_vertex"], command[3] as i32);
            }
            assert_eq!(
                source::read(42, true, 0, 2, |lane| out[16 + lane])["valid"],
                false
            );
        }
    }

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
    let check_source = |out: &[u32], sun: bool, view: usize, shared: bool| {
        if !capture.0 {
            return;
        }
        let cmd = if sun { view } else { 0 };
        let read = |lane| out[16 + lane];
        let data = source::read(18, sun, view as u32, 1, read);
        assert_eq!(data["valid"], true, "{data}");
        let spans = data["spans"].as_array().unwrap();
        assert_eq!(spans.len(), out[16 + cmd] as usize);
        if spans.is_empty() {
            return;
        }
        let row = &spans[0];
        let draw = &out[5 * cmd..];
        assert_eq!(row["object"], draw[4]);
        assert_eq!(row["slot"], 0);
        assert_eq!(row["base_vertex"], draw[3] as i32);
        assert_eq!(row["first"], draw[2]);
        assert_eq!(row["count"], draw[0]);
        assert_eq!(row["source_first"], object.first_index);
        assert_eq!(row["source_count"], object.index_count);
        assert_eq!(row["leaves"], if shared { 3 } else { 0 });
        assert_eq!(row["min"], serde_json::json!(object.min));
        assert_eq!(row["max"], serde_json::json!(object.max));
        assert_eq!(data["planes"][0][3], -WINDOWS[view].0);
        if shared && streamed {
            assert_eq!(
                row["bank"],
                crate::cluster_draw::ClusterDraw::secondary_shape().0 - 1
            );
        } else {
            assert!(row["bank"].is_null());
        }
        assert_eq!(source::read(18, sun, view as u32, 0, read)["valid"], false);
    };
    for compact in [0, 1] {
        let mut params = vec![0; 132];
        params[..72].copy_from_slice(&planes[..72]);
        params[76..79].copy_from_slice(&[1, compact, 7]);
        let out = run("shadow_cull", params);
        assert_eq!([out[22], out[23], out[30], out[31]], [1, 1, 1, 0]);
        for i in 0..3 {
            check(&out[i * 5..], out[16 + i], i);
            if compact == 1 {
                check_source(&out, true, i, true);
            }
        }
    }
    for i in 0..6 {
        let mut params = vec![0; 32];
        params[..24].copy_from_slice(&planes[i * 24..i * 24 + 24]);
        params[27] = 100f32.to_bits();
        params[28] = 1;
        let out = run("probe_cull", params.clone());
        check(&out, out[16], i);
        check_source(&out, false, i, true);
        let n = source(i).len();
        assert_eq!(out[26], u32::from(n > 0 && n < X.len()));
        assert_eq!(out[27], u32::from(n == 0));
        if i == 0 {
            let counts = run("probe_count", params);
            assert_eq!(&counts[20..26], &[1, 1, 1, 1, 0, 1]);
            assert!(counts[28..].iter().all(|v| *v == 0));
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
        assert_eq!(&out[26..28], &[0, 0]);
        check_source(&out, false, 0, false);
    }
}
