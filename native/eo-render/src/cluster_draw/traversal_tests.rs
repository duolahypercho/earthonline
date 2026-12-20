//! End-to-end selection and index readback through the native camera pipeline.
#[path = "camera_feedback.rs"]
mod camera_feedback;

use super::*;
use crate::cluster_geometry::{MISSING, PageReport, nanite_pages::triangles};
use crate::scene::GpuObject;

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
    let params = init(bytemuck::bytes_of(&cull), Usage::UNIFORM);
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
        for key in ["candidates", "decoded", "visited", "overflow", "visibility_input", "shading_triangles"] {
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
    let (hidden, blank) = run(false, 3020);
    assert_eq!(
        (
            hidden.nanite.candidates,
            hidden.visible,
            hidden.requested_pages
        ),
        (0, 0, 0)
    );
    assert!(blank.iter().all(|&word| word == 0));
    let (near, hot) = run(true, 3031);
    assert_eq!(
        (near.nanite.candidates, near.visible, near.nanite.overflow),
        (total, total, 0)
    );
    assert_eq!(
        (near.nanite.decoded, near.fallback, near.fine),
        (0, 0, compressed)
    );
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
}
