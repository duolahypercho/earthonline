//! End-to-end selection and index readback through the native camera pipeline.
#[path = "camera_feedback.rs"]
mod camera_feedback;
mod page_consumption;

use super::*;
use crate::cluster_geometry::{MISSING, PageReport, nanite_pages::triangles};
use crate::scene::GpuObject;

#[test]
fn nanite_frontier_route_reads_end_at_root_selection() {
    use wgpu::naga::{front::wgsl, valid};
    for raster in [false, true] {
        let src = selection_source(true, true, true, raster);
        let m = wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        // The seed group has a route buffer. Neither ping-pong group has
        // one. Reflect reachable resources so changes in helpers count too.
        let (routes, _) = m.global_variables.iter()
            .find(|(_, v)| v.binding.as_ref().is_some_and(|b| b.group == 0 && b.binding == 4))
            .unwrap();
        let reads = |name| {
            let entry = m.entry_points.iter().position(|e| e.name == name).unwrap();
            !info.get_entry_point(entry)[routes].is_empty()
        };
        assert!(reads("seed_frontier"));
        assert!(!reads("walk_frontier"));
    }
}

#[test]
fn nanite_native_sparse_frontiers_and_compressed_draws() {
    let opts = crate::GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite queue GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    let mut cam = Camera::new(glam::Vec3::ZERO, 0., 0., 1.);
    cam.fov_y_deg = 90.;
    let mut cull = crate::CullParams::zeroed();
    cull.planes = crate::frustum_planes(cam.view_proj()).map(|v| v.to_array());
    let mut vectors = Vec::from(triangles::test_vectors());
    vectors.push((0..197 * 3).map(|i| u32::MAX - i * 317 % 64513).collect());
    let compressed = vectors.len() as u32;
    // More roots than the depth-two group capacity, with one deep object.
    // Singletons stop early; the remaining queue switches to a deeper descent.
    const OBJECTS: usize = 1031;
    let mut objects = vec![GpuObject::zeroed(); OBJECTS];
    let mut mesh = Cooked {
        page_report: PageReport {
            requested: true,
            applied: true,
            nanite_lod: true,
            ..Default::default()
        },
        shared: true,
        pages: vec![Vec::new()],
        ..Default::default()
    };
    let mut source = Vec::<u32>::new();
    for (i, obj) in objects.iter_mut().enumerate() {
        obj.base_vertex = -2;
        obj.kind = 4;
        obj.first_index = source.len() as u32;
        mesh.object_ids.push(i as u32);
        let size = if i == 0 { 4103 } else { 1 };
        for j in 0..size {
            let mut c = Cluster {
                object_id: i as u32,
                min: [-0.25, -0.25, -11.],
                max: [0.25, 0.25, -10.],
                coarse_first: mesh.coarse_indices.len() as u32,
                coarse_count: 3,
                page: MISSING,
                ..Cluster::zeroed()
            };
            if let Some(input) = i.checked_sub(1).and_then(|x| vectors.get(x)) {
                c.error_m = 0.5;
                c.coarse_count = input.len() as u32;
                c.fine_first = mesh.pages[0].len() as u32;
                c.fine_count = c.coarse_count;
                c.page = 0;
                mesh.coarse_indices.extend_from_slice(input);
                mesh.pages[0].extend((0..c.fine_count).step_by(3));
            } else {
                mesh.coarse_indices.push(3 * j);
            }
            for _ in 0..c.coarse_count / 3 {
                let first = source.len() as u32 + 2;
                source.extend_from_slice(&[first, first + 2, first + 1]);
            }
            mesh.clusters.push(c);
        }
        obj.index_count = source.len() as u32 - obj.first_index;
    }
    let total = mesh.clusters.len() as u32;
    let init = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let ob = init(bytemuck::cast_slice(&objects), Usage::STORAGE);
    let params = init(bytemuck::bytes_of(&cull), Usage::UNIFORM | Usage::COPY_DST);
    let counts = init(
        bytemuck::cast_slice(&[0u32; crate::COUNTER_WORDS]),
        Usage::STORAGE,
    );
    let plan = arena::Plan::reserve(&mesh, 20, source.len() as u64 * 4, &d.limits())
        .unwrap()
        .unwrap();
    let ib = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: plan.ib_bytes,
        usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: plan.ib_bytes,
        usage: Usage::COPY_DST | Usage::MAP_READ,
        mapped_at_creation: false,
    });
    let commands = init(
        bytemuck::cast_slice(&vec![[0u32; 5]; OBJECTS]),
        Usage::STORAGE | Usage::COPY_DST,
    );
    let arena = plan.bind(&ob, &ib, &commands);
    let first = arena.output();
    ctx.queue
        .write_buffer(&ib, 0, bytemuck::cast_slice(&source));
    let draw = ClusterDraw::new(
        &ctx,
        mesh,
        &ob,
        &params,
        &counts,
        1,
        1,
        1.,
        None,
        Some(arena),
        None,
    )
    .unwrap();
    const RETURN_FRAME: u64 = 3050;
    let run = |active: bool, frame: u64| {
        draw.update(&ctx.queue, &cam, 256);
        let routes: Vec<_> = (0..OBJECTS as u32)
            .map(|id| if active { id + 2 } else { 1 })
            .collect();
        ctx.queue
            .write_buffer(&draw.routes, 0, bytemuck::cast_slice(&routes));
        let cmds: Vec<_> = objects
            .iter()
            .enumerate()
            .map(|(i, o)| [0, 1, first + o.first_index, 0, i as u32])
            .collect();
        ctx.queue
            .write_buffer(&commands, 0, bytemuck::cast_slice(&cmds));
        let mut enc = d.create_command_encoder(&Default::default());
        draw.clear(&mut enc);
        enc.clear_buffer(&ib, u64::from(first) * 4, None);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            draw.encode(&mut pass);
        }
        let presented = PresentedFrame { frame, revision: Some((0xab, frame + 7)) };
        draw.feedback_for(&mut enc, Some(presented), false);
        assert!(draw.observe_nanite(presented).is_none());
        enc.copy_buffer_to_buffer(&ib, 0, &read, 0, read.size());
        let submitted = ctx.queue.submit([enc.finish()]);
        // Match the offscreen presentation boundary, before any image readback.
        ctx.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submitted),
            timeout: None,
        }).unwrap();
        let before = draw.stats().nanite_runtime();
        let observed = draw.observe_nanite(presented).unwrap();
        assert_eq!(draw.observe_nanite(presented).unwrap(), observed);
        assert_eq!(draw.stats().nanite_runtime(), before);
        assert_eq!(observed["consumed_serial"], before["feedback"]["consumed_serial"]);
        assert_eq!(observed["observed_serial"], before["feedback"]["submitted_serial"]);
        assert_eq!(observed["retired_through"], before["feedback"]["retired_through"]);
        let all: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        if frame == RETURN_FRAME {
            // The image is available, but no city update has consumed its feedback.
            let pending = draw.stats().nanite_runtime();
            assert_eq!(pending["feedback"]["state"], "unmeasured");
            assert_eq!(pending["feedback"]["submitted_frame"], frame);
            assert!(pending["feedback"]["source_serial"].is_null());
            assert!(pending["candidates"].is_null());
            draw.update(&ctx.queue, &cam, 256);
        } else {
            draw.take_feedback(&ctx.queue);
        }
        assert_eq!(&all[..source.len()], &source);
        let stats = draw.stats();
        let runtime = stats.nanite_runtime();
        let sample = &runtime["feedback"];
        assert!(draw.observe_nanite(presented).is_none());
        assert_eq!(observed["observed_slot"], sample["source_slot"]);
        assert_eq!(observed["observed_frame"], sample["source_frame"]);
        assert_eq!(observed["observed_revision"], sample["source_revision"]);
        for key in ["candidates", "decoded", "visited", "overflow", "visibility_input", "shading_triangles", "static_assembly"] {
            assert_eq!(observed[key], runtime[key], "{key}");
        }
        assert_eq!(sample["source_serial"], stats.submitted_serial);
        assert_eq!(sample["source_frame"], frame);
        assert_eq!(sample["source_revision"], format!("ab-{}", frame + 7));
        assert!(sample["source_slot"].as_u64().is_some_and(|slot| slot < FEEDBACK_SLOTS as u64));
        assert_eq!(sample["age_frames"], 0);
        assert_eq!(runtime["candidates"], stats.nanite.candidates);
        assert_eq!(runtime["decoded"], stats.nanite.decoded);
        assert_eq!(sample["source_shading_active"], false);
        assert!(runtime["visibility_input"].is_null());
        assert!(runtime["shading_triangles"].is_null());
        (stats, all[first as usize..].to_vec())
    };
    let (cold, coarse) = run(true, 3019);
    assert_eq!(cold.nanite.fallback, None);
    assert!(cold.nanite_runtime()["static_assembly"].is_null());
    assert!(cold.nanite.depth > 3 && cold.nanite.dispatches > 1);
    assert_eq!(
        (cold.nanite.candidates, cold.visible, cold.nanite.overflow),
        (total, total, 0)
    );
    assert_eq!(
        (cold.nanite.decoded, cold.fallback, cold.uploaded_pages),
        (compressed, compressed, 1)
    );
    for (v, o) in vectors.iter().zip(&objects[1..]) {
        let offset = o.first_index as usize;
        assert_eq!(
            &coarse[offset..offset + v.len()],
            v,
            "compressed GPU triangle order"
        );
    }
    assert!(draw.rejected_candidates().is_empty());
    assert!(draw.snapshot().is_empty());
    draw.set_diagnostics(true);
    let (hidden, blank) = run(false, 3020);
    let rejected = draw.rejected_candidates();
    assert_eq!(rejected.len(), total.div_ceil(draw.sample_stride) as usize);
    assert!(draw.snapshot().is_empty());
    for (i, sample) in rejected.iter().enumerate() {
        assert_eq!(sample.cluster_id, i as u32 * draw.sample_stride);
        assert_eq!(sample.object_id, sample.cluster_id.saturating_sub(4102));
        assert_eq!(sample.reason, "inactive object");
    }
    assert_eq!(
        (
            hidden.nanite.candidates,
            hidden.visible,
            hidden.requested_pages
        ),
        (0, 0, 0)
    );
    assert!(blank.iter().all(|&word| word == 0));
    let empty = &hidden.nanite_runtime()["static_assembly"];
    assert_eq!(empty["supplier"], "memory");
    assert!(empty["verified_uploads_before_draw"].is_null());
    assert_eq!(empty["resident_leaf_detail_triangles"], 0);
    let (near, hot) = run(true, 3031);
    assert!(draw.rejected_candidates().is_empty());
    assert_eq!(draw.snapshot().len(), rejected.len());
    assert_eq!(
        (near.nanite.candidates, near.visible, near.nanite.overflow),
        (total, total, 0)
    );
    assert_eq!(
        (near.nanite.decoded, near.fallback, near.fine),
        (0, 0, compressed)
    );
    let cuts = &near.nanite_runtime()["static_assembly"];
    let detail: usize = vectors.iter().map(|v| v.len() / 3).sum();
    assert_eq!(cuts["resident_leaf_detail_triangles"], detail);
    assert_eq!(cuts["resident_child_triangles"], 0);
    assert_eq!(cuts["pinned_triangles"], near.triangles as usize - detail);
    // Workgroups can append in arbitrary order, but may not drop,
    // duplicate or rotate triangles, nor write outside the parent range.
    let sorted = |v: &[u32]| {
        let mut triangles: Vec<[u32; 3]> =
            v.chunks_exact(3).map(|s| s.try_into().unwrap()).collect();
        triangles.sort_unstable();
        triangles
    };
    for obj in &objects {
        let range = obj.first_index as usize..(obj.first_index + obj.index_count) as usize;
        assert_eq!(sorted(&source[range.clone()]), sorted(&hot[range]));
    }
    eprintln!("cold {:?} resident {:?}", cold.nanite, near.nanite);
    draw.park();
    let (returned, _) = run(true, RETURN_FRAME);
    assert_eq!(returned.nanite.candidates, total);
    assert_eq!(returned.visible, total);

    // The deep object's internal nodes prune thousands of leaves. The
    // sampled descendants still have an active owner, even if all of
    // them miss a clip plane and never reach the draw selector.
    cull.planes[0] = [1., 0., 0., -10.];
    ctx.queue.write_buffer(&params, 0, bytemuck::bytes_of(&cull));
    let (outside, _) = run(true, RETURN_FRAME + 1);
    assert_eq!(outside.visible, 0);
    assert_eq!(outside.nanite.candidates, 0);
    let clipped = draw.rejected_candidates();
    assert_eq!(clipped.len(), rejected.len());
    assert!(clipped.iter().all(|r| r.reason == "outside frustum"));
}

#[test]
fn nanite_mixed_queue_skips_hidden_and_vacant_banks() {
    use crate::{cluster_geometry::Storage, scene::ObjectKind};

    let opts = crate::GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite mixed queue GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    let q = &ctx.queue;
    let cluster = Cluster {
        min: [-0.25, -0.25, -11.],
        max: [0.25, 0.25, -10.],
        coarse_count: 3,
        page: MISSING,
        ..Cluster::zeroed()
    };
    let triangle = || Cooked {
        shared: true,
        object_ids: vec![0],
        clusters: vec![cluster],
        coarse_indices: vec![0],
        ..Default::default()
    };
    let mesh = Cooked {
        page_report: PageReport {
            requested: true,
            applied: true,
            nanite_lod: true,
            ..Default::default()
        },
        stream_kit: Some(KitConfig {
            camera: false,
            cache_dir: None,
            storage: Storage::Shared,
        }),
        ..triangle()
    };
    let source = [[1u32, 2, 3], [4, 5, 6], [7, 8, 9]];
    let objects = [0, 1, 2].map(|id| GpuObject {
        first_index: id * 3,
        index_count: 3,
        kind: if id == 0 { 4 } else { ObjectKind::Kit as u32 },
        ..GpuObject::zeroed()
    });
    let init = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let ob = init(bytemuck::cast_slice(&objects), Usage::STORAGE);
    let params = init(
        bytemuck::bytes_of(&crate::CullParams::zeroed()),
        Usage::UNIFORM,
    );
    let counts = init(
        bytemuck::cast_slice(&[0u32; crate::COUNTER_WORDS]),
        Usage::STORAGE,
    );
    let commands = init(
        bytemuck::cast_slice(&[[0u32; 5]; 3]),
        Usage::STORAGE | Usage::COPY_DST,
    );
    let plan = arena::Plan::reserve(&mesh, 20, size_of_val(&source) as u64, &d.limits())
        .unwrap()
        .unwrap();
    let ib = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: plan.ib_bytes,
        usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    q.write_buffer(&ib, 0, bytemuck::cast_slice(&source));
    let arena = plan.bind(&ob, &ib, &commands);
    let outputs = [arena.output(), arena.kit_output(0), arena.kit_output(1)];
    let draw = ClusterDraw::new(
        &ctx,
        mesh,
        &ob,
        &params,
        &counts,
        1,
        1,
        1.,
        None,
        Some(arena),
        None,
    )
    .unwrap();
    let candidates = &draw.traversal.as_ref().unwrap().candidates;
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 64, // header, three candidate IDs and three triangles
        usage: Usage::COPY_DST | Usage::MAP_READ,
        mapped_at_creation: false,
    });
    let camera = Camera::new(glam::Vec3::ZERO, 0., 0., 1.);
    draw.set_diagnostics(true);
    for id in [1, 2] {
        let candidate = kit::Candidate {
            object: 0,
            kind: ObjectKind::Kit,
            materials: vec![0],
            vertex_start: 0,
            vertex_count: 3,
            min: cluster.min.into(),
            max: cluster.max.into(),
            mesh: Arc::new(triangle()),
        };
        draw.offer_kit(id, id, 1, vec![candidate]);
        draw.update(q, &camera, 256);
    }
    let check = |routes: [u32; 3], expected: &[u32]| {
        let cmds = [0u32, 1, 2].map(|i| [0, 1, outputs[i as usize], 0, i]);
        q.write_buffer(&commands, 0, bytemuck::cast_slice(&cmds));
        q.write_buffer(&draw.routes, 0, bytemuck::cast_slice(&routes));
        let mut enc = d.create_command_encoder(&Default::default());
        draw.clear(&mut enc);
        enc.clear_buffer(&ib, u64::from(outputs[0]) * 4, None);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            draw.encode(&mut pass);
        }
        draw.feedback(&mut enc);
        enc.copy_buffer_to_buffer(candidates, 0, &read, 0, 28);
        for (i, first) in outputs.into_iter().enumerate() {
            enc.copy_buffer_to_buffer(&ib, u64::from(first) * 4, &read, 28 + i as u64 * 12, 12);
        }
        q.submit([enc.finish()]);
        let mut words: Vec<u32> =
            bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        assert_eq!(words[..3], [expected.len() as u32, 1, 1]);
        let ids = &mut words[4..4 + expected.len()];
        ids.sort_unstable();
        assert_eq!(ids, expected);
        draw.take_feedback(q);
        let visible: Vec<_> = draw.snapshot().iter().map(|s| s.cluster_id).collect();
        assert_eq!(visible, expected);
        let hidden: Vec<_> = draw.rejected_candidates().iter().map(|s| {
            assert_eq!(s.reason, "inactive object");
            s.object_id
        }).collect();
        let absent: Vec<_> = (0..3).filter(|&i| routes[i] == 1).map(|i| i as u32).collect();
        assert_eq!(hidden, absent);
        for (i, indices) in words[7..].chunks_exact(3).enumerate() {
            assert_eq!(indices, if routes[i] >= 2 { source[i] } else { [0; 3] });
        }
    };
    let second = 1 + draw.bank_clusters as u32;
    check([2, 3, 4], &[0, 1, second]);
    check([1, 1, 4], &[second]);
    check([1, 1, 1], &[]);
    // Early and late HZB culls share a clear. The late pass resets
    // object 0's route, draws object 2 and leaves object 1 inactive.
    q.write_buffer(&commands, 0, bytemuck::cast_slice(
        &[0u32, 1, 2].map(|i| [0, 1, outputs[i as usize], 0, i]),
    ));
    for (early, routes) in [(true, [2u32, 1, 1]), (false, [1u32, 1, 4])] {
        q.write_buffer(&draw.routes, 0, bytemuck::cast_slice(&routes));
        let mut enc = d.create_command_encoder(&Default::default());
        if early { draw.clear(&mut enc); }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            draw.encode(&mut pass);
        }
        if !early { draw.feedback(&mut enc); }
        q.submit([enc.finish()]);
    }
    d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    draw.take_feedback(q);
    let selected: Vec<_> = draw.snapshot().iter().map(|s| (s.object_id, s.cluster_id)).collect();
    assert_eq!(selected, [(0, 0), (2, second)]);
    let rejected = draw.rejected_candidates();
    assert_eq!(rejected.len(), 1);
    assert_eq!((rejected[0].object_id, rejected[0].reason), (1, "inactive object"));
    draw.remove_kit(q, 1);
    // A vacant slot next to a live slot must not shift the latter's ID.
    check([2, 0, 4], &[0, second]);
}
