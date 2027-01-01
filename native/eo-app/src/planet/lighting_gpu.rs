//! The ordinary flight cut and raster targets, with regional illumination
//! enabled. Debug IDs use a different attachment layout and cannot prove
//! that opaque regional pixels reached a ray dispatch.
use super::*;
use eo_render::{look, radiance_cache, rt_gi, rt_reflect, rt_scene};

#[path = "surface_gpu.rs"]
mod surface_gpu;

#[derive(Clone, Copy)]
enum Check<'a> {
    Comparison,
    Flight,
    Surface(&'a Path),
}

struct RayRequest(bool);
impl Drop for RayRequest {
    fn drop(&mut self) {
        rt_scene::set_wanted(self.0);
    }
}

#[test]
fn planet_lumen_registered_surface_and_retirement() -> Result<()> {
    check_lighting(Check::Comparison)
}

#[test]
fn planet_lumen_one_flight_across_registered_packages() -> Result<()> {
    check_lighting(Check::Flight)
}

// One device and the normal regional flight worker. Debug IDs expose actual
// depth-tested regional objects and materials. This test proves the exact
// opaque camera replacement; the separate lighting tests exercise the MRTs.
#[test]
#[ignore = "requires Canberra and Berlin packages and a device; run the selected test alone"]
fn planet_regional_clusters_real_cuts() -> Result<()> {
    require_serial_gpu_case(true)?;
    let campus = PathBuf::from(std::env::var_os("EO_PLANET_CANBERRA")
        .context("set EO_PLANET_CANBERRA")?);
    let berlin = PathBuf::from(std::env::var_os("EO_PLANET_BERLIN")
        .context("set EO_PLANET_BERLIN")?);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    let features = look::ShaderFeatures {
        z_stabilize: true,
        physical_materials: true,
        ..look::ShaderFeatures::NONE
    };
    look::with_shader_features(features, || cluster_real_cuts(&ctx, &campus, &berlin))
}

fn cluster_real_cuts(ctx: &GpuContext, campus: &Path, berlin: &Path) -> Result<()> {
    let grid = tests::grid();
    let lib = KitLibrary::load()?;
    let (set, authored) = registry(&grid, &lib)?;
    let mut renderer = registered_renderer(ctx, &lib, &authored, true)?;
    renderer.set_keep_depth(true);
    let sf = Frame::sf();
    let mut opt = tests::region_options(
        campus, false, &format!("{},{},700", sf.center_lat, sf.center_lon),
    )?;
    opt.add_package(berlin.to_path_buf());
    opt.clusters = true;
    let mut cook = Cook::new(&opt, None)?;
    cook.palette = Some((set, authored.clone()));
    let mut fly = FlyMode::default();
    let mut flight = Flight::start_cooked(cook, &opt, GeoFrame::new(sf, 1., 1.), &mut fly, &grid)?;
    assert!(flight.active.is_none());
    assert!(renderer.planet_cluster_status().is_none());
    let save = std::env::var_os("EO_PLANET_TEST_FRAMES");
    let (width, height) = if save.is_some() { (1920, 1080) } else { (W, H) };
    let matched_optics = std::env::var("EO_PLANET_CLUSTER_MATCHED_OPTICS").as_deref() == Ok("1");
    let mut optics_ok = true;
    for (key, name, way) in [
        ("Digit6", "campus", 37526820),
        ("Digit7", "berlin", 1571120657),
    ] {
        let retired = flight.active.as_ref()
            .map(|cut| (Arc::downgrade(&cut.scene), Arc::downgrade(&cut.ground)));
        assert!(flight.key(key));
        tests::settle(&mut flight, &mut fly, &grid);
        aim(&flight, &mut fly, way)?;
        let (cam, scene, space) = flight.view(&fly, width as f32 / height as f32)
            .context("missing regional cut")?;
        assert!(!space && !scene.buildings.objects.is_empty());
        renderer.set_planet(ctx, Some(scene), false);
        if let Some((old_scene, old_ground)) = retired {
            assert!(old_scene.upgrade().is_none() && old_ground.upgrade().is_none());
        }
        let planned = renderer.planet_cluster_status().context("missing cluster status")?;
        assert_eq!(planned["requested"], true, "{name}: {planned}");
        assert_eq!(planned["attached"], true, "{name}: {planned}");
        assert_eq!(planned["active"], false, "{name}: {planned}");
        assert_eq!(planned["submissions"], 0, "{name}: {planned}");
        let objects = &scene.buildings.objects;
        let opaque = objects.iter().filter(|o| !is_glass_part(o)).count();
        let leaves: usize = objects.iter().filter(|o| !is_glass_part(o)).map(|o| {
            (o.index_count as usize).div_ceil(3 * eo_render::cluster_geometry::CLUSTER_TRIANGLES)
        }).sum();
        assert_eq!(planned["leaves"], leaves);
        assert_eq!(planned["routed_objects"], opaque);
        assert_eq!(planned["glass_objects"], objects.len() - opaque);
        assert!(planned["cpu_bytes"].as_u64().unwrap() > 0);
        assert!(planned["gpu_bytes"].as_u64().unwrap() > 0);

        // Change both position and heading, and use an explicit optical
        // offset on the second view. Returning to the first must rebuild
        // exactly its command mask, including slots disabled by either view.
        let away = Camera {
            eye: cam.eye + cam.right() * 3.,
            yaw: cam.yaw + std::f32::consts::PI,
            jitter: [1. / width as f32, -1. / height as f32],
            ..cam
        };
        let poses = [cam, away, cam];
        if matched_optics {
            reset_cluster_optics(&renderer);
        }
        let seed = cluster_camera_frame(ctx, &mut renderer, &cam, width, height, None, matched_optics)?;
        let indirect_seed = matched_optics.then_some(seed);
        let mut accelerated = Vec::new();
        let mut masks = Vec::new();
        for (at, camera) in poses.iter().enumerate() {
            let label = format!("{name}-regional-clusters-on-{at}");
            let frame = cluster_camera_frame(
                ctx, &mut renderer, camera, width, height, save.as_ref().map(|_| label.as_str()),
                matched_optics,
            )?;
            let live = renderer.planet_cluster_status().unwrap();
            assert_eq!(live["active"], true, "{label}: {live}");
            assert_eq!(live["submissions"], at + 2, "{label}: {live}");
            let (mask, pixels) = verify_regional_commands(&label, scene, &frame);
            if at == 0 {
                assert!(pixels[0] > 100, "{label}: missing visible opaque fixture pixels");
            }
            eprintln!("{label}: selected {} / {leaves} leaves, {} opaque and {} glass winner pixels, {live}",
                mask.iter().filter(|&&on| on).count(), pixels[0], pixels[1]);
            masks.push(mask);
            accelerated.push(frame);
        }
        assert_ne!(masks[0], masks[1], "{name}: camera movement left the exact command mask unchanged");
        assert_eq!(masks[0], masks[2], "{name}: camera return retained stale command slots");

        // Independent control: replay the seed and the first view on the
        // same indirect owner after resetting the optical inputs, before
        // the original geometry-only rollback.
        if let Some(seed) = &indirect_seed {
            reset_cluster_optics(&renderer);
            let repeated_seed = cluster_camera_frame(ctx, &mut renderer, &cam, width, height, None, true)?;
            let (first_mask, _) = verify_regional_commands(&format!("{name}-indirect-seed"), scene, seed);
            let (second_mask, _) = verify_regional_commands(&format!("{name}-indirect-repeat-seed"), scene, &repeated_seed);
            assert_eq!(first_mask, second_mask);
            assert_eq!(first_mask, masks[0]);
            optics_ok &= compare_cluster_optics(&format!("{name}-indirect-repeat-seed"), scene, seed, &repeated_seed);
            let repeated = cluster_camera_frame(ctx, &mut renderer, &cam, width, height, None, true)?;
            let (mask, _) = verify_regional_commands(&format!("{name}-indirect-repeat-camera"), scene, &repeated);
            assert_eq!(mask, masks[0]);
            optics_ok &= compare_cluster_optics(&format!("{name}-indirect-repeat-camera"), scene, &accelerated[0], &repeated);
        }

        // Retain the cut across a discontinuous jump. The old camera is no
        // longer a readback source, even before the next update or encode.
        {
            let size = renderer.planet_cluster_evidence_bytes(false).unwrap();
            let dst = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None, size, usage: wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            renderer.invalidate_planet_history();
            let retired = renderer.planet_cluster_status().unwrap();
            assert_eq!(retired["attached"], true);
            assert_eq!(retired["active"], false);
            assert_eq!(retired["submissions"], poses.len() + 1 + if matched_optics { 2 } else { 0 });
            assert_eq!(renderer.planet_cluster_evidence_bytes(false), Some(size));
            assert!(!renderer.copy_planet_cluster_evidence(&mut enc, &dst, 0, false));
        }

        // Strip only the selection plan from the worker's same geometry,
        // so direct rollback cannot be confounded by different cut cooking.
        let old = Arc::downgrade(scene);
        renderer.set_planet(ctx, None, false);
        assert!(renderer.planet_cluster_status().is_none());
        let mut cut = flight.active.take().context("missing current cut")?;
        let original = Arc::try_unwrap(cut.scene).ok().context("regional camera retained the retired source cut")?;
        assert!(old.upgrade().is_none());
        cut.scene = Arc::new(original.without_regional_clusters());
        flight.active = Some(cut);
        let direct = &flight.active().scene;
        renderer.set_planet(ctx, Some(direct), false);
        let state = renderer.planet_cluster_status().context("missing direct-cut status")?;
        assert_eq!(state["requested"], false, "{name}: {state}");
        assert_eq!(state["attached"], false, "{name}: {state}");
        assert_eq!(state["active"], false, "{name}: {state}");
        if matched_optics {
            reset_cluster_optics(&renderer);
        }
        let seed = cluster_camera_frame(ctx, &mut renderer, &cam, width, height, None, matched_optics)?;
        let direct_seed = if let Some(indirect_seed) = &indirect_seed {
            optics_ok &= compare_cluster_optics(&format!("{name}-matched-seed"), direct, indirect_seed, &seed);
            Some(seed)
        } else { None };
        drop(indirect_seed);
        let mut direct_first = None;
        for (at, (camera, on)) in poses.iter().zip(accelerated).enumerate() {
            let label = format!("{name}-regional-clusters-off-{at}");
            let off = cluster_camera_frame(
                ctx, &mut renderer, camera, width, height, save.as_ref().map(|_| label.as_str()),
                matched_optics,
            )?;
            assert!(off.evidence.is_empty());
            assert_eq!(renderer.planet_cluster_status().unwrap()["active"], false);
            let changed_ids = on.ids.iter().zip(&off.ids).filter(|(a, b)| a != b).count();
            let changed_depth = on.ids.iter().enumerate().filter(|&(i, id)| {
                id.0 != u32::MAX && on.depth[i] != off.depth[i]
            }).count();
            let changed_rgb = on.rgba.chunks_exact(4).zip(off.rgba.chunks_exact(4))
                .filter(|(a, b)| a[..3] != b[..3]).count();
            eprintln!("{label}: {changed_ids} object/material-ID, {changed_depth} registered-depth and {changed_rgb} RGB pixel differences");
            assert_eq!(changed_ids, 0, "{label}: changed camera winners");
            assert_eq!(changed_depth, 0, "{label}: changed registered depth");
            if matched_optics {
                optics_ok &= compare_cluster_optics(&label, direct, &on, &off);
                if at == 0 {
                    direct_first = Some(off);
                }
            }
        }
        // Direct-route repeat control has the same reset and exactly the
        // same two input frames as the indirect-route repeat.
        if let (Some(seed), Some(first)) = (direct_seed, direct_first) {
            reset_cluster_optics(&renderer);
            let repeated_seed = cluster_camera_frame(ctx, &mut renderer, &cam, width, height, None, true)?;
            assert!(repeated_seed.evidence.is_empty());
            optics_ok &= compare_cluster_optics(&format!("{name}-direct-repeat-seed"), direct, &seed, &repeated_seed);
            let repeated = cluster_camera_frame(ctx, &mut renderer, &cam, width, height, None, true)?;
            assert!(repeated.evidence.is_empty());
            optics_ok &= compare_cluster_optics(&format!("{name}-direct-repeat-camera"), direct, &first, &repeated);
        }
    }
    let old_scene = Arc::downgrade(&flight.active().scene);
    let old_ground = Arc::downgrade(&flight.active().ground);
    assert!(flight.key("Digit5"));
    tests::settle(&mut flight, &mut fly, &grid);
    renderer.set_planet(ctx, None, false);
    assert!(flight.active.is_none() && flight.view(&fly, 1.).is_none());
    assert!(old_scene.upgrade().is_none() && old_ground.upgrade().is_none());
    assert!(renderer.planet_cluster_status().is_none());
    assert!(renderer.planet_cluster_evidence_bytes(true).is_none());
    ensure!(optics_ok, "matched optical parity or repeat control differed; inspect per-arm HDR/RGB counts");
    Ok(())
}

// The same reset protocol as the registered regional roof/CC0 proof.
// Do not disable AO, shadows, material paths or any chosen sky features.
fn reset_cluster_optics(renderer: &Renderer) {
    renderer.invalidate_planet_history();
    renderer.look.sky.set_clock(20., 0.);
    renderer.look.align_frame_phase(eo_render::CAPTURE_PHASE_PERIOD);
    renderer.lab_restart_frames();
    assert_eq!(renderer.look.sky.world_time(), 20.);
    assert_eq!(renderer.look.sky.frame_dt(), 0.);
    assert_eq!(renderer.look.sky.frame_index() % eo_render::CAPTURE_PHASE_PERIOD, 0);
}

struct ClusterCameraFrame {
    rgba: Vec<u8>,
    ids: Vec<(u32, u32)>,
    depth: Vec<u32>,
    evidence: Vec<u32>,
    // Optional diagnostic only, separate from the command ownership gates.
    hdr: Option<Vec<u64>>,
    optics: Option<serde_json::Value>,
}

fn compare_cluster_optics(label: &str, scene: &Scene, a: &ClusterCameraFrame, b: &ClusterCameraFrame) -> bool {
    let a_hdr = a.hdr.as_ref().expect("missing first HDR receipt");
    let b_hdr = b.hdr.as_ref().expect("missing second HDR receipt");
    assert_eq!(a.ids.len(), b.ids.len());
    assert_eq!(a.ids.len(), a_hdr.len());
    assert_eq!(a_hdr.len(), b_hdr.len());
    assert_eq!(a.rgba.len(), b.rgba.len());
    assert_eq!(a.rgba.len(), a.ids.len() * 4);
    let same_state = a.optics.is_some() && a.optics == b.optics;
    // Counts in opaque Kit, glass Kit, and unregistered terrain/sky pixels.
    let mut hdr_changed = [0usize; 3];
    let mut rgb_changed = [0usize; 3];
    let mut max_rgb_delta = [0u8; 3];
    let mut pixels = [0usize; 3];
    let rgb_mask = 0x0000_ffff_ffff_ffffu64;
    let mut examples = Vec::new();
    for (i, &(id, _)) in a.ids.iter().enumerate() {
        let class = if id == u32::MAX { 2 } else {
            usize::from(is_glass_part(&scene.buildings.objects[id as usize]))
        };
        pixels[class] += 1;
        for word in [a_hdr[i], b_hdr[i]] {
            assert!((0..3).all(|c| ((word >> (16 * c)) as u16 & 0x7c00) != 0x7c00),
                "{label}: nonfinite HDR sample");
        }
        hdr_changed[class] += usize::from((a_hdr[i] & rgb_mask) != (b_hdr[i] & rgb_mask));
        let delta = (0..3).map(|c| a.rgba[i*4+c].abs_diff(b.rgba[i*4+c])).max().unwrap();
        rgb_changed[class] += usize::from(delta > 0);
        max_rgb_delta[class] = max_rgb_delta[class].max(delta);
        if examples.len() < 24 && (delta > 0 || (a_hdr[i] ^ b_hdr[i]) & rgb_mask != 0) {
            let halves = |v: u64| [v as u16, (v >> 16) as u16, (v >> 32) as u16];
            examples.push(serde_json::json!({
                "pixel":i, "id":a.ids[i], "depth":f32::from_bits(a.depth[i]),
                "hdr":[halves(a_hdr[i]),halves(b_hdr[i])], "rgb8_delta":delta,
            }));
        }
    }
    let same_ids = a.ids == b.ids;
    let same_depth = a.depth == b.depth;
    eprintln!("{label} optical parity {}",
        serde_json::json!({
            "pixel_classes":["opaque","glass","terrain_or_sky"],"pixels":pixels,
            "hdr_rgb_bit_differences":hdr_changed,"rgb8_differences":rgb_changed,
            "max_rgb8_channel_delta":max_rgb_delta,"same_ids":same_ids,
            "same_full_depth":same_depth,"matched_optical_state":same_state,"examples":examples,
            "first":a.optics,"second":b.optics,
        }));
    same_state && same_ids && same_depth && hdr_changed == [0; 3] && rgb_changed == [0; 3]
}

fn cluster_camera_frame(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    cam: &Camera,
    width: u32,
    height: u32,
    label: Option<&str>,
    matched_optics: bool,
) -> Result<ClusterCameraFrame> {
    let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
    let texture = |format| ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("regional cluster camera"),
        size, format, dimension: wgpu::TextureDimension::D2,
        mip_level_count: 1, sample_count: 1, view_formats: &[],
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::TEXTURE_BINDING,
    });
    let color = texture(FORMAT);
    let ids = texture(eo_render::IDS_FORMAT);
    let depth = texture(eo_render::DEPTH_FORMAT);
    let plane = u64::from(width) * u64::from(height) * 4;
    let evidence_bytes = renderer.planet_cluster_evidence_bytes(true).unwrap_or(0);
    let hdr_bytes = if matched_optics { 2 * plane } else { 0 };
    let evidence_offset = 4 * plane + hdr_bytes;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("regional camera and exact commands"),
        size: evidence_offset + evidence_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    renderer.look.sky.snap_adaptation();
    renderer.update(&ctx.queue, cam);
    assert_eq!(renderer.look.sky.jitter(), [0.; 2]);
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    renderer.encode_with_ids(
        &mut enc, &color.create_view(&Default::default()), None,
        &depth.create_view(&Default::default()), Some(&ids.create_view(&Default::default())), None,
    );
    assert_eq!(
        renderer.copy_planet_cluster_evidence(&mut enc, &buffer, evidence_offset, true),
        evidence_bytes != 0,
    );
    for (t, offset, bpp) in [
        (&color, 0, 4), (&ids, plane, 8), (&depth, 3 * plane, 4),
    ] {
        let mut src = t.as_image_copy();
        if offset == 3 * plane {
            src.aspect = wgpu::TextureAspect::DepthOnly;
        }
        enc.copy_texture_to_buffer(src, wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset, bytes_per_row: Some(width * bpp), rows_per_image: Some(height),
            },
        }, size);
    }
    if matched_optics {
        let hdr = renderer.look.hdr_target(width, height);
        assert_eq!(hdr.texture().format(), eo_render::look::HDR_FORMAT);
        enc.copy_texture_to_buffer(hdr.texture().as_image_copy(), wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 4 * plane, bytes_per_row: Some(width * 8), rows_per_image: Some(height),
            },
        }, size);
    }
    ctx.queue.submit([enc.finish()]);
    let bytes = eo_render::read_mapped(ctx, &buffer)?;
    let (rgba, data) = bytes.split_at(plane as usize);
    let (ids, data) = data.split_at(2 * plane as usize);
    let (depth, data) = data.split_at(plane as usize);
    let (hdr, evidence) = data.split_at(hdr_bytes as usize);
    let optics = matched_optics.then(|| {
        let sky = &renderer.look.sky;
        let status = sky.lighting_state();
        let (vp, eye, forward, fov) = renderer.look.current_camera().expect("no submitted camera");
        serde_json::json!({
            "hour":renderer.look.time_of_day(),"world_s":sky.world_time(),"dt":sky.frame_dt(),
            "phase":sky.frame_index() % eo_render::CAPTURE_PHASE_PERIOD,
            "jitter":sky.jitter(),"drawn_exposure":sky.drawn_exposure(),
            "history_valid":status["history_valid"],"history_frames":status["history_frames"],
            "cpu_meter_read":status["cpu_meter_read"],"camera":status["camera"],
            "ao_target":renderer.look.ao_target_views().is_some(),
            "ssr":sky.options().ssr,"any_post":sky.options().any_post(),
            "view_proj_cols":vp.to_cols_array_2d(),"eye":eye.to_array(),"forward":forward.to_array(),"fov_rad":fov,
        })
    });
    if let (Some(label), Some(dir)) = (label, std::env::var_os("EO_PLANET_TEST_FRAMES")) {
        std::fs::create_dir_all(&dir)?;
        let file = std::fs::File::create(Path::new(&dir).join(format!("{label}.png")))?;
        let mut png = png::Encoder::new(file, width, height);
        png.set_color(png::ColorType::Rgba);
        png.write_header()?.write_image_data(rgba)?;
    }
    Ok(ClusterCameraFrame {
        rgba: rgba.to_vec(),
        ids: ids.chunks_exact(8).map(|b| (
            u32::from_le_bytes(b[..4].try_into().unwrap()),
            u32::from_le_bytes(b[4..].try_into().unwrap()),
        )).collect(),
        depth: bytemuck::pod_collect_to_vec(depth),
        evidence: bytemuck::pod_collect_to_vec(evidence),
        hdr: matched_optics.then(|| bytemuck::pod_collect_to_vec(hdr)),
        optics,
    })
}

fn verify_regional_commands(label: &str, scene: &Scene, frame: &ClusterCameraFrame) -> (Vec<bool>, [usize; 2]) {
    const HEADER: usize = 28;
    const CHUNK: u32 = 3 * eo_render::cluster_geometry::CLUSTER_TRIANGLES as u32;
    let (header, commands) = frame.evidence.split_at(HEADER);
    let n: usize = scene.buildings.objects.iter().filter(|o| !is_glass_part(o))
        .map(|o| o.index_count.div_ceil(CHUNK) as usize).sum();
    assert!((1..=32_768).contains(&n));
    assert_eq!(commands.len(), n * 10, "expected selected and submitted indirect slots");
    let (commands, submitted) = commands.split_at(n * 5);
    let mut records = commands.chunks_exact(5);
    assert!(records.remainder().is_empty());
    let mut mask = Vec::new();
    let mut selected = vec![false; scene.buildings.objects.len()];
    let mut triangles = 0;
    for (id, o) in scene.buildings.objects.iter().enumerate().filter(|(_, o)| !is_glass_part(o)) {
        let mut first = o.first_index;
        let end = first.checked_add(o.index_count).unwrap();
        while first < end {
            let count = (end - first).min(CHUNK);
            let cmd = records.next().expect("missing original span");
            let visible = cmd[0] != 0;
            if visible {
                assert_eq!(cmd, [count, 1, first, o.base_vertex as u32, id as u32]);
                triangles += count / 3;
                selected[id] = true;
            } else {
                assert_eq!(cmd, [0; 5]);
            }
            mask.push(visible);
            first += count;
        }
    }
    assert!(records.next().is_none(), "unowned command slot");
    assert_eq!(header[15] as usize, mask.iter().filter(|&&v| v).count());
    assert_eq!([header[18], header[27]], [triangles; 2]);
    {
        use crate::planet::cluster_submission::regional_run_expansion;
        let (draws, faces) = regional_run_expansion(commands, submitted)
            .expect("actual regional indirect commands failed expansion");
        assert_eq!(faces, triangles, "submitted geometry differs from selected triangles");
        if label.ends_with("-on-0") {
            assert!(draws > 0 && draws < header[15] as usize, "fixture must join at least one visible draw");
        }
        // Both slices preserve the exact GPU bytes read from this frame.
        let digest = |v: &[u32]| eo_data::tables::sha256_hex(bytemuck::cast_slice(v));
        eprintln!("regional submission {}", serde_json::json!({
            "view":label, "slots":mask.len(), "selected":header[15], "draws":draws, "triangles":faces,
            "raw_sha256":digest(commands), "submitted_sha256":digest(submitted),
        }));
    }
    let mut pixels = [0; 2];
    for (i, &(id, material)) in frame.ids.iter().enumerate() {
        if id == u32::MAX {
            assert_eq!(material, u32::MAX);
            continue;
        }
        let object = &scene.buildings.objects[id as usize];
        let primitive = &scene.buildings.primitives[id as usize];
        assert_eq!((primitive.scene_id, primitive.resolved_material), (id, material));
        let depth = f32::from_bits(frame.depth[i]);
        assert!(depth.is_finite() && depth > 0.);
        let glass = is_glass_part(object);
        if !glass {
            assert!(selected[id as usize], "opaque depth winner lacks a submitted source span");
        }
        pixels[usize::from(glass)] += 1;
    }
    (mask, pixels)
}

fn check_lighting(test: Check<'_>) -> Result<()> {
    let surface = matches!(test, Check::Surface(_));
    let campus = std::env::var_os("EO_PLANET_CANBERRA");
    let berlin = std::env::var_os("EO_PLANET_BERLIN").map(PathBuf::from);
    if !surface && (campus.is_none() || berlin.is_none()) {
        eprintln!("SKIP optional Canberra and Berlin package pair absent");
        return Ok(());
    }
    let campus =
        campus.context("set EO_PLANET_CANBERRA for the isolated regional material check")?;
    let _ray_request = RayRequest(rt_scene::wanted());
    rt_scene::set_wanted(true);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    if !ctx.ray_query {
        anyhow::ensure!(
            !surface,
            "native ray queries required for the regional material check"
        );
        eprintln!("SKIP no native ray queries");
        return Ok(());
    }
    let features = look::ShaderFeatures {
        rt_gi: true,
        rt_reflect: true,
        rt_shadows: true,
        physical_materials: true,
        radiance_cache: true,
        surface_lighting: true,
        ..look::ShaderFeatures::NONE
    };
    let run = || exercise(&ctx, Path::new(&campus), berlin.as_deref(), test);
    let with_refl = || rt_reflect::with_lumen_reflections(true, run);
    let with_cache = || radiance_cache::with_lumen_radiance_cache(true, with_refl);
    let with_bounce = || rt_gi::with_lumen_radiosity(true, with_cache);
    let with_cards = || rt_gi::with_lumen_surface_cache(true, with_bounce);
    let with_screen = || rt_gi::with_lumen_screen_trace(true, with_cards);
    let with_visibility = || rt_gi::with_lumen_probe_visibility(true, with_screen);
    look::with_shader_features(features, || {
        rt_gi::with_lumen_screen_probes(true, with_visibility)
    })
}

fn exercise(ctx: &GpuContext, campus: &Path, berlin: Option<&Path>, test: Check<'_>) -> Result<()> {
    let grid = tests::grid();
    let lib = KitLibrary::load()?;
    let (set, authored) = registry(&grid, &lib)?;
    let (mut renderer, means) = renderer_and_means(ctx, &lib, &authored, false)?;
    renderer.set_keep_depth(true);
    let mut options = renderer.look.options;
    options.lighting.rt_gi = true;
    options.lighting.rt_reflect = true;
    options.shadows = true;
    options.rt_shadows = true;
    options.radiance_cache = true;
    options.physical_materials = true;
    renderer.look.set_options(&ctx.device, options);
    let initial = renderer.rt_scene().context("parked city")?.stats();
    let scaled = std::env::var_os("EO_PLANET_TEST_FRAMES").is_some();
    let (width, height) = if scaled { (1920, 1080) } else { (W, H) };
    if let Check::Surface(cache) = test {
        return surface_gpu::compare(
            ctx,
            &mut renderer,
            (set, authored),
            &means,
            cache,
            campus,
            width,
            height,
        );
    }
    let berlin = berlin.context("set EO_PLANET_BERLIN for the two-stop route")?;
    if matches!(test, Check::Flight) {
        return fly_route(
            ctx,
            &mut renderer,
            &grid,
            campus,
            berlin,
            (set, authored),
            width,
            height,
        );
    }
    for (name, file, pos, way) in [
        ("campus", campus, "-35.278,149.1186,806", 37526820),
        ("berlin", berlin, "52.51994,13.405,100", 1571120657),
    ] {
        let mut opt = tests::region_options(file, false, pos)?;
        opt.lumen = true;
        let mut cook = Cook::new(&opt, None)?;
        cook.palette = Some((set.clone(), authored.clone()));
        let mut fly = FlyMode::default();
        let flight = Flight::start_cooked(
            cook,
            &opt,
            GeoFrame::new(Frame::sf(), 1., 1.),
            &mut fly,
            &grid,
        )?;
        let center = aim(&flight, &mut fly, way)?;
        let aspect = width as f32 / height as f32;
        let (cam, scene, space) = flight.view(&fly, aspect).context("regional view")?;
        assert!(!space && !scene.objects.is_empty());
        let expected = scene.buildings.indices.len() / 3;
        renderer.set_planet(ctx, Some(scene), false);
        let fresh = renderer
            .planet_lighting_status()
            .context("missing regional status")?;
        assert_eq!(fresh["attached"], true, "{fresh}");
        assert_eq!(fresh["building_triangles"], expected, "{fresh}");
        assert_eq!(fresh["opaque_submissions"], 0);
        let gi = renderer.rt_gi().context("GI")?.stats();
        let refl = renderer.rt_reflect().context("reflections")?.stats();
        let shadow = renderer.rt_shadow().context("sun rays")?.stats();
        let probes = renderer.radiance_cache().context("radiance cache")?.stats();
        let lit = draw(
            ctx,
            &mut renderer,
            &cam,
            width,
            height,
            4,
            &format!("{name}-regional-lit"),
        )?;
        let rt = renderer
            .view_rt_scene()
            .context("regional acceleration structure")?;
        let stats = rt.stats();
        let status = renderer.planet_lighting_status().unwrap();
        let cards = rt.lumen_surface_cache_stats();
        let after = renderer.rt_gi().unwrap().stats();
        let reflected = renderer.rt_reflect().unwrap().stats();
        let traced = renderer.rt_shadow().unwrap().stats();
        let cache = renderer.radiance_cache().unwrap().stats();
        eprintln!(
            "regional {name} {status} cards {cards} GI {} rays {} cache {} reflections {}",
            after.screen_probe_frames - gi.screen_probe_frames,
            traced.traced_frames - shadow.traced_frames,
            cache.probes_updated - probes.probes_updated,
            reflected.lumen_reflection_frames - refl.lumen_reflection_frames
        );
        assert!(rt.live() && stats.instances > 0 && stats.instance_triangles > 0);
        assert!(status["opaque_submissions"].as_u64().unwrap() >= 2);
        assert!(rt.lumen_surface_cache_active() && rt.lumen_radiosity_active());
        assert!(cards["frames"].as_u64().unwrap() > 0 && cards["cards"].as_u64().unwrap() > 0);
        assert!(after.screen_probe_frames > gi.screen_probe_frames);
        assert!(after.probe_visibility_frames > gi.probe_visibility_frames);
        assert!(reflected.lumen_reflection_frames > refl.lumen_reflection_frames);
        assert!(traced.traced_frames > shadow.traced_frames);
        assert!(cache.probes_updated > probes.probes_updated);
        assert_eq!(
            renderer.rt_scene().unwrap().stats().updates,
            initial.updates
        );
        renderer.invalidate_planet_history();
        assert!(
            !rt.lumen_surface_cache_stats()["ready"]
                .as_bool()
                .unwrap_or(true)
        );

        let reflection = read_rays(
            ctx,
            renderer
                .rt_reflect()
                .unwrap()
                .result_views()
                .context("reflection results")?,
        )?;
        let reflected = reflection
            .iter()
            .filter(|(rgba, depth)| *depth > 0. && rgba[..3].iter().any(|v| *v > 1e-4))
            .count();
        eprintln!("regional {name} positive-depth reflected samples {reflected}");
        assert!(
            reflected > 8,
            "dispatch had no reflective receivers on {name}"
        );
        // Aim from the shade side so both the ground immediately behind
        // the surveyed building and the sunlit margin stay in view.
        let sun = renderer.look.frame().key_dir;
        let to_sun = glam::Vec3::new(sun[0] as f32, 0., sun[2] as f32).normalize();
        let mut back = cam;
        let side = glam::Vec3::Y.cross(to_sun);
        let distant = name == "berlin";
        let direction = (to_sun + 0.44 * side).normalize();
        back.eye = center - direction * if distant { 210. } else { 70. }
            + glam::Vec3::Y * if distant { 105. } else { 30. };
        let target = center - 6.0 * to_sun;
        let d = target - back.eye;
        back.yaw = d.x.atan2(-d.z);
        back.pitch = d.y.atan2(d.x.hypot(d.z));
        back.fov_y_deg = 52.;
        shadow_pair(ctx, &mut renderer, &back, width, height, name, distant)?;
        // Orbit, then the same package with the lighting switch rolled
        // back. A parked TLAS must never qualify for either of these.
        renderer.set_planet(ctx, Some(scene), true);
        assert!(renderer.view_rt_scene().is_none());
        let orbit = renderer.planet_lighting_status().unwrap();
        assert_eq!(orbit["card_history"]["ready"], false);
        assert_eq!(orbit["card_history"]["fallback"], "orbital view");
        assert!(orbit["card_history"]["atlas"].is_null());
        let since_shadow_pair = renderer.rt_gi().unwrap().stats().screen_probe_frames;
        opt.lumen = false;
        let mut forward = Cook::new(&opt, None)?;
        forward.palette = Some((set.clone(), authored.clone()));
        let off = forward.build(opt.start.unwrap(), None)?;
        assert_eq!(off.scene.triangles(), scene.triangles());
        renderer.set_planet(ctx, Some(&off.scene), false);
        assert!(renderer.view_rt_scene().is_none());
        let disabled = renderer.planet_lighting_status().unwrap();
        assert_eq!(disabled["card_history"]["ready"], false);
        assert!(disabled["card_history"]["atlas"].is_null());
        assert_eq!(disabled["card_history"]["fallback"], disabled["fallback_reason"]);
        let original = draw(
            ctx,
            &mut renderer,
            &cam,
            width,
            height,
            4,
            &format!("{name}-regional-forward"),
        )?;
        let changed = lit
            .chunks_exact(4)
            .zip(original.chunks_exact(4))
            .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 3))
            .count();
        eprintln!("regional {name} {width}x{height} changed pixels {changed}");
        assert!(changed > 100);
        assert_eq!(
            since_shadow_pair,
            renderer.rt_gi().unwrap().stats().screen_probe_frames
        );
        renderer.set_planet(ctx, None, false);
        assert!(std::ptr::eq(
            renderer.view_rt_scene().unwrap(),
            renderer.rt_scene().unwrap()
        ));
    }
    Ok(())
}

fn aim(flight: &Flight, fly: &mut FlyMode, way: u64) -> Result<glam::Vec3> {
    let scene = &flight.active().scene;
    let placement = &scene
        .objects
        .iter()
        .find(|(p, _)| p.object.key == way)
        .context("missing registered test way")?
        .0;
    let mut dir = DVec3::from_array(placement.in_frame(scene.frame).translation) - fly.eye;
    dir.y += (placement.local_bounds.max[1] + placement.local_bounds.min[1]) * 0.5;
    fly.yaw = dir.x.atan2(-dir.z);
    fly.pitch = dir.y.atan2(dir.x.hypot(dir.z));
    let center = DVec3::from_array(placement.in_frame(scene.frame).translation).as_vec3();
    Ok(center)
}

fn fly_route(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    grid: &ElevationGrid,
    campus: &Path,
    berlin: &Path,
    palette: (Arc<KitSet>, Arc<AuthoredSet>),
    width: u32,
    height: u32,
) -> Result<()> {
    let sf = Frame::sf();
    let mut opt = tests::region_options(
        campus,
        false,
        &format!("{},{},700", sf.center_lat, sf.center_lon),
    )?;
    opt.add_package(berlin.to_path_buf());
    opt.lumen = true;
    opt.surface_detail = true;
    let mut cook = Cook::new(&opt, None)?;
    cook.palette = Some(palette);
    let mut fly = FlyMode::default();
    let mut flight = Flight::start_cooked(cook, &opt, GeoFrame::new(sf, 1., 1.), &mut fly, grid)?;
    assert!(flight.active.is_none());
    let initial = renderer.rt_scene().context("city trace")?.stats().updates;
    let mut atlases = Vec::new();
    for (key, name, way) in [
        ("Digit6", "campus-a", 37526820),
        ("Digit7", "berlin", 1571120657),
        ("Digit6", "campus-b", 37526820),
    ] {
        let retired = flight
            .active
            .as_ref()
            .map(|cut| (Arc::downgrade(&cut.scene), Arc::downgrade(&cut.ground)));
        assert!(flight.key(key));
        tests::settle(&mut flight, &mut fly, grid);
        aim(&flight, &mut fly, way)?;
        let (cam, scene, space) = flight
            .view(&fly, width as f32 / height as f32)
            .context("regional view after travel")?;
        assert!(!space);
        assert!(renderer.set_planet(ctx, Some(scene), space));
        if let Some((old_scene, old_ground)) = retired {
            assert!(old_scene.upgrade().is_none() && old_ground.upgrade().is_none());
        }
        let fresh = renderer
            .planet_lighting_status()
            .context("new trace scene")?;
        assert_eq!(fresh["attached"], true, "{fresh}");
        let cut = &fresh["card_history"];
        let atlas = cut["atlas"].as_u64().context("regional atlas")?;
        assert!(!atlases.contains(&atlas), "retired atlas revived: {fresh}");
        assert_eq!(cut["previous_atlas"].as_u64(), atlases.last().copied());
        let reason = if atlases.is_empty() { "entered region" } else { "tangent frame changed" };
        assert_eq!(cut["cut"], reason);
        assert!(cut["first_capture"].is_null() && cut["last_capture"].is_null());
        assert_eq!(cut["ready"], false);
        atlases.push(atlas);
        let submitted = &fresh["submissions_since_attach"];
        assert_eq!(submitted.as_object().unwrap().len(), 7);
        assert!(
            submitted.as_object().unwrap().values().all(|n| n == 0),
            "{fresh}"
        );
        assert!(
            fresh["input_reserved_bytes"].as_u64().unwrap()
                <= fresh["input_limit_bytes"].as_u64().unwrap()
        );
        let worker = &fresh["worker_cards"];
        assert!(worker["registered"].as_u64().unwrap() > 0);
        assert_eq!(worker["registered"], worker["eligible"]);
        let pre = crate::flags::rendering_status(renderer);
        assert!(pre["lumen"]["radiance_coverage"].is_null());
        assert!(pre["nanite_pages"].is_null());
        draw(
            ctx,
            renderer,
            &cam,
            width,
            height,
            3,
            &format!("travel-{name}"),
        )?;
        assert!(!renderer.set_planet(ctx, Some(scene), space));
        let live = crate::flags::rendering_status(renderer);
        let lit = &live["planet"]["lighting"];
        let history = &lit["card_history"];
        assert_eq!(history["atlas"], atlas);
        assert_eq!(history["first_capture"]["reused_pages"], 0);
        assert!(history["first_capture"]["recaptured_pages"].as_u64().unwrap() > 0);
        assert!(history["last_capture"]["reused_pages"].as_u64().unwrap() > 0, "{history}");
        eprintln!("travel {name} card ownership {history}");
        let surface = &live["planet"]["surface"];
        assert_eq!(lit["live"], true, "{lit}");
        assert_eq!(
            lit["tlas_triangles"].as_u64().unwrap(),
            lit["ground_triangles"].as_u64().unwrap() + lit["building_triangles"].as_u64().unwrap(),
            "the published cut must include every admitted triangle"
        );
        assert_eq!(live["gpu_passes"]["tlas_live"], true);
        assert_eq!(surface["active"], true, "{surface}");
        assert!(surface["traced_submissions"].as_u64().unwrap() > 0);
        let counts = &lit["submissions_since_attach"];
        assert!(
            counts
                .as_object()
                .unwrap()
                .values()
                .all(|n| n.as_u64().unwrap() > 0),
            "{lit}"
        );
        let cards = renderer
            .view_rt_scene()
            .unwrap()
            .lumen_surface_cache_stats();
        assert_eq!(cards["shared_pipelines"], true);
        assert_eq!(cards["registered_sources"], worker["registered"]);
        assert!(cards["page_budget"]["clustered"].as_u64().unwrap() > 0);
        assert!(
            cards["cards"].as_u64().unwrap() <= cards["page_budget"]["capacity"].as_u64().unwrap()
        );
        assert!(
            live["lumen"]["radiance_coverage"].is_object(),
            "{}",
            live["lumen"]
        );
        eprintln!(
            "travel {name}: {counts}, cards {}, budget {}, surface {surface}",
            cards["cards"], cards["page_budget"]["capacity"]
        );
        if key == "Digit7" {
            // Test a same-cut loss of ray eligibility and a return to
            // exactly the old camera, which defeats motion-only rejection.
            let mut high = cam;
            high.eye.y += 650.;
            draw(ctx, renderer, &high, width, height, 1, "travel-high")?;
            let gap = crate::flags::rendering_status(renderer);
            let paused = &gap["planet"]["lighting"];
            assert_eq!(paused["in_range"], false);
            assert_eq!(paused["live"], false);
            assert_eq!(paused["card_history"]["atlas"], atlas);
            assert_eq!(paused["card_history"]["ready"], false);
            assert!(paused["card_history"]["last_capture"].is_null());
            assert!(paused["card_history"]["first_capture"].is_null());
            assert!(paused["card_history"]["invalidations"].as_u64().unwrap()
                > history["invalidations"].as_u64().unwrap());
            assert_eq!(paused["submissions_since_attach"], *counts);
            assert_eq!(gap["gpu_passes"]["rt_gi"], false);
            assert!(gap["lumen"]["radiance_coverage"].is_null());
            assert_eq!(
                renderer
                    .view_rt_scene()
                    .unwrap()
                    .lumen_surface_cache_stats()["ready"],
                false
            );
            draw(ctx, renderer, &cam, width, height, 2, "travel-reenter")?;
            let resumed = renderer.planet_lighting_status().unwrap();
            assert_eq!(resumed["live"], true);
            let reentry = &resumed["card_history"];
            assert_eq!(reentry["atlas"], atlas);
            assert_eq!(reentry["first_capture"]["reused_pages"], 0);
            assert!(reentry["first_capture"]["recaptured_pages"].as_u64().unwrap() > 0);
            assert!(reentry["first_capture"]["frame"].as_u64().unwrap()
                > history["last_capture"]["frame"].as_u64().unwrap());
            for (pass, before) in counts.as_object().unwrap() {
                assert!(
                    resumed["submissions_since_attach"][pass].as_u64().unwrap()
                        > before.as_u64().unwrap(),
                    "{pass}: {resumed}"
                );
            }
        }
    }
    let scene = Arc::downgrade(&flight.active().scene);
    let ground = Arc::downgrade(&flight.active().ground);
    assert!(flight.key("Digit5"));
    tests::settle(&mut flight, &mut fly, grid);
    renderer.set_planet(ctx, None, false);
    assert!(flight.active.is_none() && flight.view(&fly, 1.).is_none());
    assert!(scene.upgrade().is_none() && ground.upgrade().is_none());
    assert!(
        renderer.planet_lighting_status().is_none() && renderer.planet_surface_status().is_none()
    );
    assert_eq!(renderer.rt_scene().unwrap().stats().updates, initial);
    assert!(std::ptr::eq(
        renderer.view_rt_scene().unwrap(),
        renderer.rt_scene().unwrap()
    ));
    Ok(())
}

fn draw(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    cam: &Camera,
    width: u32,
    height: u32,
    frames: u32,
    label: &str,
) -> Result<Vec<u8>> {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = |format| {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            format,
            dimension: wgpu::TextureDimension::D2,
            mip_level_count: 1,
            sample_count: 1,
            view_formats: &[],
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
        })
    };
    let color = texture(FORMAT);
    let depth = texture(eo_render::DEPTH_FORMAT);
    let total = u64::from(width * height * 4);
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: total,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    renderer.look.sky.snap_adaptation();
    for i in 0..frames {
        renderer.update(&ctx.queue, cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        renderer.encode(
            &mut enc,
            &color.create_view(&Default::default()),
            None,
            &depth.create_view(&Default::default()),
            None,
        );
        if i + 1 == frames {
            enc.copy_texture_to_buffer(
                color.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width * 4),
                        rows_per_image: Some(height),
                    },
                },
                size,
            );
        }
        ctx.queue.submit([enc.finish()]);
    }
    let rgba = eo_render::read_mapped(ctx, &buffer)?;
    assert!(
        rgba.chunks_exact(4)
            .any(|p| p[0] > 16 || p[1] > 16 || p[2] > 16)
    );
    if let Some(dir) = std::env::var_os("EO_PLANET_TEST_FRAMES") {
        std::fs::create_dir_all(&dir)?;
        let file = std::fs::File::create(Path::new(&dir).join(format!("{label}.png")))?;
        let mut png = png::Encoder::new(file, width, height);
        png.set_color(png::ColorType::Rgba);
        png.write_header()?.write_image_data(&rgba)?;
    }
    Ok(rgba)
}

fn read_plane(ctx: &GpuContext, view: &wgpu::TextureView, bpp: u32) -> Result<Vec<u8>> {
    let texture = view.texture();
    let row = texture.width() * bpp;
    let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("regional illumination readback"),
        size: u64::from(stride) * u64::from(texture.height()),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    ctx.queue.submit([enc.finish()]);
    Ok(eo_render::read_mapped(ctx, &buffer)?
        .chunks_exact(stride as usize)
        .flat_map(|r| r[..row as usize].iter().copied())
        .collect())
}

/// Only the stored positive-depth results are receivers. Count the
/// actual samples of a pass even when the dispatch covered the whole sky.
fn read_rays(
    ctx: &GpuContext,
    views: (wgpu::TextureView, wgpu::TextureView),
) -> Result<Vec<([f32; 4], f32)>> {
    use eo_farshore::half::f16;
    let (color, depth) = views;
    assert_eq!(color.texture().format(), wgpu::TextureFormat::Rgba16Float);
    assert_eq!(depth.texture().format(), wgpu::TextureFormat::R32Float);
    assert_eq!(color.texture().size(), depth.texture().size());
    let rgba = read_plane(ctx, &color, 8)?;
    let z = read_plane(ctx, &depth, 4)?;
    Ok(rgba
        .chunks_exact(8)
        .zip(z.chunks_exact(4))
        .map(|(c, d)| {
            let depth = f32::from_le_bytes(d.try_into().unwrap());
            let rgba = std::array::from_fn(|i| {
                f16::from_bits(u16::from_le_bytes([c[i * 2], c[i * 2 + 1]])).to_f32()
            });
            assert!(depth.is_finite() && rgba.iter().all(|v| v.is_finite()));
            (rgba, depth)
        })
        .collect())
}

fn shadow_pair(
    ctx: &GpuContext,
    renderer: &mut Renderer,
    cam: &Camera,
    width: u32,
    height: u32,
    name: &str,
    distant: bool,
) -> Result<()> {
    renderer.invalidate_planet_history();
    let lit = draw(
        ctx,
        renderer,
        cam,
        width,
        height,
        3,
        &format!("{name}-shadow"),
    )?;
    let sh = renderer.rt_shadow().context("primary RT sun")?;
    let samples = read_rays(ctx, sh.result_views().context("sun results")?)?;
    let before = sh.stats().traced_frames;
    let options = renderer.look.options;
    let mut unshadowed = options;
    unshadowed.shadows = false;
    renderer.look.set_options(&ctx.device, unshadowed);
    renderer.invalidate_planet_history();
    let control = draw(
        ctx,
        renderer,
        cam,
        width,
        height,
        3,
        &format!("{name}-no-shadow"),
    )?;
    assert_eq!(renderer.rt_shadow().unwrap().stats().traced_frames, before);
    renderer.look.set_options(&ctx.device, options);
    renderer.invalidate_planet_history();
    let mut occluded = 0;
    let mut darkened = 0;
    let mut clear = 0;
    let mut changed_clear = 0;
    let min_depth = if distant { 180. } else { 0. };
    for (i, (rgba, depth)) in samples.into_iter().enumerate() {
        if depth <= min_depth {
            continue;
        }
        let (x, y) = (i % (width / 2) as usize, i / (width / 2) as usize);
        let first = (y * 2 * width as usize + x * 2) * 4;
        let attenuation = (0..3)
            .map(|j| i32::from(control[first + j]) - i32::from(lit[first + j]))
            .sum::<i32>();
        if rgba[0] < 0.35 && rgba[1] > 0.0 {
            occluded += 1;
            darkened += usize::from(attenuation > 12);
        } else if rgba[0] > 0.99 {
            clear += 1;
            changed_clear += usize::from(attenuation > 12);
        }
    }
    eprintln!(
        "regional {name} darkened {darkened}/{occluded} blocked, {changed_clear}/{clear} clear"
    );
    assert!(
        darkened >= 8 && clear >= 32,
        "no visible ray shadow on {name}"
    );
    assert!(
        darkened * clear > changed_clear * occluded,
        "only a global change on {name}"
    );
    Ok(())
}
