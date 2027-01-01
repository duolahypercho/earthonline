//! Run the physical camera cache through the same demand, upload, cut and
//! index assembly used for opaque gameplay. Read command and indices together.
use super::*;

#[test]
fn nanite_camera_consumes_verified_pages_after_retirement_gpu() {
    let opts = crate::GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite physical page readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let path = std::env::temp_dir().join(format!(
        "eo-camera-pages-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let (vertices, indices, object) = crate::cluster_geometry::test_grid(64);
    let open = || {
        crate::cluster_geometry::cook_camera_pages(
            &vertices,
            &indices,
            &[object],
            &[0],
            Some(&path),
            &[],
            true,
        )
        .unwrap()
    };
    assert!(!open().cache_hit);
    let mesh = open();
    let pages = mesh.pages.len();
    assert!(mesh.cache_hit && mesh.runtime.is_some() && mesh.page_report.nanite_lod);
    assert!(pages > 1 && pages <= arena::SLOTS && mesh.pages.iter().all(Vec::is_empty));
    let d = &ctx.device;
    let mut camera = Camera::new(glam::Vec3::new(32., 32., 128.), 0., 0., 1.);
    camera.fov_y_deg = 90.;
    let mut clip = crate::CullParams::zeroed();
    clip.planes = crate::frustum_planes(camera.view_proj()).map(|v| v.to_array());
    clip.cam = camera.eye.extend(1.).to_array();
    let init = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let objects = init(bytemuck::bytes_of(&object), Usage::STORAGE);
    let uniforms = init(bytemuck::bytes_of(&clip), Usage::UNIFORM);
    let totals = init(
        bytemuck::cast_slice(&[0u32; crate::COUNTER_WORDS]),
        Usage::STORAGE,
    );
    let commands = init(&[0; 20], Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST);
    let plan = arena::Plan::reserve(
        &mesh,
        (vertices.len() * 20) as u64,
        (indices.len() * 4) as u64,
        &d.limits(),
    )
    .unwrap()
    .unwrap();
    let ib = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: plan.ib_bytes,
        mapped_at_creation: false,
        usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC | Usage::INDEX,
    });
    let staging = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 20 + plan.ib_bytes,
        mapped_at_creation: false,
        usage: Usage::COPY_DST | Usage::MAP_READ,
    });
    let arena = plan.bind(&objects, &ib, &commands);
    let first = arena.output();
    ctx.queue
        .write_buffer(&ib, 0, bytemuck::cast_slice(&indices));
    // Retain every installed page, but allow just one upload per feedback
    // update. A missing sibling or stale generation must keep the parent.
    let draw = ClusterDraw::new(
        &ctx,
        mesh,
        &objects,
        &uniforms,
        &totals,
        pages,
        1,
        0.00001,
        None,
        Some(arena),
        None,
    )
    .unwrap();
    draw.set_diagnostics(true);
    let start = draw.stats().nanite.reads;
    assert!(start.active && start.directory_bytes > 0 && start.verified_bytes == 0);
    assert_eq!(start.upload_limit, 1);
    let run = |frame| {
        draw.update(&ctx.queue, &camera, 256);
        let before = draw.stats().nanite.reads.uploaded_pages;
        ctx.queue
            .write_buffer(&draw.routes, 0, bytemuck::bytes_of(&2u32));
        ctx.queue
            .write_buffer(&commands, 0, bytemuck::cast_slice(&[0, 1, first, 0, 0]));
        let mut enc = d.create_command_encoder(&Default::default());
        draw.clear(&mut enc);
        enc.clear_buffer(&ib, u64::from(first) * 4, None);
        draw.encode(&mut enc.begin_compute_pass(&Default::default()));
        let presented = PresentedFrame {
            frame,
            revision: Some((0xa5, 3)),
        };
        draw.feedback_for(&mut enc, Some(presented), false);
        enc.copy_buffer_to_buffer(&commands, 0, &staging, 0, 20);
        enc.copy_buffer_to_buffer(&ib, 0, &staging, 20, ib.size());
        let submitted = ctx.queue.submit([enc.finish()]);
        d.poll(wgpu::PollType::Wait {
            submission_index: Some(submitted),
            timeout: None,
        })
        .unwrap();
        let bytes = crate::read_mapped(&ctx, &staging).unwrap();
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
        let pending = draw.observe_nanite(presented).unwrap();
        draw.take_feedback(&ctx.queue);
        let stats = draw.stats();
        let live = stats.nanite_runtime();
        let assembled = &live["static_assembly"];
        assert_eq!(&pending["static_assembly"], assembled);
        assert_eq!(assembled["supplier"], "physical_cache");
        assert_eq!(assembled["verified_uploads_before_draw"], before);
        assert_eq!(stats.submitted_serial, stats.consumed_serial);
        assert!(
            stats.uploaded_pages <= 1 && stats.nanite.reads.depth <= stats.nanite.reads.queue_limit
        );
        let n = stats.nanite;
        assert_eq!(n.overflow, 0);
        let resident = n.static_child_triangles + n.static_fine_triangles;
        assert_eq!(n.static_pinned_triangles + resident, stats.triangles);
        assert!(n.static_packed_resident_triangles <= resident);
        assert_eq!(
            words[..5],
            [stats.triangles * 3, 1, first, object.base_vertex as u32, 0]
        );
        assert_eq!(&words[5..5 + indices.len()], indices.as_slice());
        let at = 5 + first as usize;
        (stats, words[at..at + words[0] as usize].to_vec())
    };
    let drain = || {
        let mut stream = draw.stream.lock().unwrap();
        crate::cluster_geometry::fine_reads::drain_for_test(stream.fine_reads.as_mut().unwrap());
    };
    let (cold, parent) = run(1);
    assert!(cold.nanite.static_fallback_triangles > 0 && cold.nanite.reads.depth > 0);
    assert_eq!(cold.nanite.static_pinned_triangles, cold.triangles);
    assert_eq!(cold.nanite.reads.uploaded_pages, 0);
    draw.park();
    assert!(draw.stats().nanite_runtime()["static_assembly"].is_null());
    drain();
    let (returned, retry) = run(2);
    assert!(returned.nanite.reads.stale > 0);
    assert_eq!(returned.nanite.reads.uploaded_pages, 0);
    let sorted = |v: &[u32]| {
        let mut triangles: Vec<[u32; 3]> =
            v.chunks_exact(3).map(|s| s.try_into().unwrap()).collect();
        triangles.sort_unstable();
        triangles
    };
    assert_eq!(sorted(&parent), sorted(&retry));
    let mut complete = false;
    for i in 0..2 * pages + 3 {
        drain();
        let (s, triangles) = run(3 + i as u64);
        if s.fallback != 0 {
            continue;
        }
        let n = s.nanite;
        assert!(n.reads.uploaded_pages > 0 && n.reads.verified_bytes > 0);
        assert_eq!(n.reads.peak_uploads_per_update, 1);
        assert_eq!(n.reads.failures, 0);
        assert!(n.static_child_triangles + n.static_fine_triangles > 0);
        assert_eq!(n.static_fallback_triangles, 0);
        assert_eq!(
            sorted(&triangles),
            sorted(&indices[object.first_index as usize..])
        );
        complete = true;
        break;
    }
    assert!(
        complete,
        "camera never refined after the verified page reads"
    );
    drop(draw);
    std::fs::remove_dir_all(path).unwrap();
}
