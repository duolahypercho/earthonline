//! Coit Tower and City Hall through the production camera and shadow passes.
#[path = "cluster_gameplay/trace.rs"]
mod trace;

use eo_landmarks::{LandmarkSet, LandmarksJs, set, suspension::DeckStandards};
use eo_render::{
    authored::MaterialTable,
    cluster_geometry::{self, Cooked},
    landmarks::{self, LandmarkStatic},
    scene::{LOD_LANDMARK_NEAR, Scene, SceneStats},
};

pub(super) fn landmark(id: &str) -> (Scene, MaterialTable, LandmarkStatic, Cooked) {
    let paths = eo_data::DataPaths::discover().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let elevations = eo_data::ElevationGrid::load(&paths).unwrap();
    let js = LandmarksJs::get();
    let d = set::ground_scale_shift(js, id);
    let ground = set::ground_of(js, id, &|x, z| elevations.sample(x + d[0], z + d[1]));
    let options = set::Options {
        towers2: true,
        ..set::Options::off()
    };
    let mut tower =
        set::build_landmark(js, id, &ground, &DeckStandards::load(&ca).unwrap(), options).unwrap();
    tower.translate(d);
    let mut set = LandmarkSet::default();
    set.landmarks.push(tower);
    let mut scene = Scene {
        vertices: vec![],
        indices: vec![],
        objects: vec![],
        stats: SceneStats::default(),
        world_min: [f32::MAX; 3],
        world_max: [f32::MIN; 3],
    };
    let mut materials = MaterialTable::new();
    let st = landmarks::append(&mut scene, &set, &mut materials, 0);
    let ids: Vec<_> = scene
        .objects
        .iter()
        .enumerate()
        .filter(|(_, o)| o.lod_role == LOD_LANDMARK_NEAR)
        .map(|(i, _)| i as u32)
        .collect();
    let cooked =
        cluster_geometry::cook(&scene.vertices, &scene.indices, &scene.objects, &ids).unwrap();
    (scene, materials, st, cooked)
}

use eo_render::{
    CityClasses, DEPTH_FORMAT, GpuContext, GpuOptions, IDS_FORMAT, Renderer, RendererInit,
    camera::Camera,
    cluster_draw::ClusterStats,
    look::{LookOptions, SHADOW_COUNTER_WORDS},
    read_mapped, wgpu,
};
use glam::Vec3;
const W: u32 = 512;
const H: u32 = 512;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

struct Shot {
    visibility_hits: Option<usize>,
    ids: Vec<[u32; 2]>,
    shadows: [u32; 3],
    shadow_frames: Vec<(u32, [u32; 3])>,
    selected: ClusterStats,
    cold: ClusterStats,
    reduced: usize,
    original: Vec<u32>,
}

// Read only the final frame. These copies and checks run after the timed
// work, before another frame can reuse the visibility attachments.
fn check_visibility(
    ctx: &GpuContext,
    r: &Renderer,
    tag: &str,
    view: &eo_render::cluster_draw::VisibilityView,
    depth: &wgpu::Texture,
    ordinary: &[[u32; 2]],
    selected: &ClusterStats,
) -> (usize, serde_json::Value) {
    assert_eq!((view.width, view.height), (W, H));
    assert_eq!(view.ids.format(), IDS_FORMAT);
    assert_eq!(view.depth.format(), DEPTH_FORMAT);
    let n = u64::from(W * H);
    let cmd_bytes = view.slots.len() as u64 * 20;
    let read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Nanite final visibility readback"),
        size: n * 24 + cmd_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    for (tex, offset, bpp) in [
        (depth, 0, 4),
        (&view.depth, n * 4, 4),
        (&view.ids, n * 8, 8),
    ] {
        let mut src = tex.as_image_copy();
        if tex.format() == DEPTH_FORMAT {
            src.aspect = wgpu::TextureAspect::DepthOnly;
        }
        enc.copy_texture_to_buffer(
            src,
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(W * bpp),
                    rows_per_image: Some(H),
                },
            },
            depth.size(),
        );
    }
    enc.copy_buffer_to_buffer(&view.pixels, 0, &read, n * 16, n * 8);
    enc.copy_buffer_to_buffer(
        &view.commands,
        view.command_offset,
        &read,
        n * 24,
        cmd_bytes,
    );
    ctx.queue.submit([enc.finish()]);
    let bytes = read_mapped(ctx, &read).unwrap();
    let (main_z, rest) = bytes.split_at((n * 4) as usize);
    let (vis_z, rest) = rest.split_at((n * 4) as usize);
    let (ids, rest) = rest.split_at((n * 8) as usize);
    let (pixels, commands) = rest.split_at((n * 8) as usize);
    let main_z: Vec<u32> = bytemuck::pod_collect_to_vec(main_z);
    let vis_z: Vec<u32> = bytemuck::pod_collect_to_vec(vis_z);
    let ids: Vec<[u32; 2]> = bytemuck::pod_collect_to_vec(ids);
    let pixels: Vec<[u32; 2]> = bytemuck::pod_collect_to_vec(pixels);
    let commands: Vec<[u32; 5]> = bytemuck::pod_collect_to_vec(commands);
    let objects = r.objects_readback(ctx).unwrap();
    let mut eligible = vec![false; objects.len()];
    let mut active = 0;
    let mut triangles = 0u64;
    let mut clusters = 0;
    for (slot, &[object, material, cluster, start]) in view.slots.iter().enumerate() {
        let o = &objects[object as usize];
        eligible[object as usize] = true;
        if o.object_kind() != eo_render::scene::ObjectKind::Kit as u32 {
            assert_eq!(o.material, material, "{tag}: slot {slot} owner");
        }
        assert!(
            cluster < selected.clusters,
            "{tag}: invalid cluster {cluster}"
        );
        if start == 0 {
            assert!(
                slot == 0 || view.slots[slot - 1][2] < cluster,
                "{tag}: repeated or unordered cluster"
            );
            clusters += 1;
        } else {
            assert_eq!(
                view.slots[slot - 1],
                [object, material, cluster, start.checked_sub(128).unwrap()]
            );
        }
        let [count, instances, first, base, instance] = commands[slot];
        if count == 0 {
            assert_eq!(commands[slot], [0; 5], "{tag}: stale command {slot}");
            continue;
        }
        assert!(count <= 384 && count % 3 == 0);
        assert_eq!(
            (instances, base as i32, instance),
            (1, o.base_vertex, slot as u32)
        );
        assert!(start.checked_add(count / 3).unwrap() <= o.index_count / 3);
        if start != 0 {
            assert_eq!(commands[slot - 1][0], 384);
            assert_eq!(commands[slot - 1][2].checked_add(384), Some(first));
        }
        active += 1;
        triangles += u64::from(count / 3);
    }
    assert!(triangles <= u64::from(selected.triangles));
    if clusters == selected.clusters && selected.kit_visible == 0 {
        assert_eq!(
            triangles,
            u64::from(selected.triangles),
            "{tag}: incomplete commands"
        );
    }

    let mut hits = 0;
    let mut matching = 0;
    let mut occluded = 0;
    let mut ties = 0;
    let mut contributors = vec![false; view.slots.len()];
    for (i, &[low, high]) in pixels.iter().enumerate() {
        let [object, material] = ordinary[i];
        let comparable = object != u32::MAX && eligible[object as usize];
        if low == 0 {
            assert_eq!(
                (high, ids[i], vis_z[i]),
                (0, [u32::MAX; 2], 0),
                "{tag}: dirty clear at {i}"
            );
            assert!(
                !comparable,
                "{tag}: visibility missed object {object} at {i}"
            );
            continue;
        }
        let slot = (low >> 8).checked_sub(1).expect("invalid visible slot") as usize;
        let primitive = low & 255;
        let [owner, resolved, _, _] = view.slots[slot];
        assert!(
            primitive < commands[slot][0] / 3,
            "{tag}: primitive {primitive} outside slot {slot}"
        );
        assert_eq!(
            view.decode([low, high]),
            Some((view.slots[slot], primitive, f32::from_bits(high)))
        );
        assert_eq!(
            ids[i],
            [owner, resolved],
            "{tag}: visibility resolve at {i}"
        );
        assert_eq!(vis_z[i], high, "{tag}: resolve depth at {i}");
        contributors[slot] = true;
        hits += 1;

        // Ordinary draws can include excluded materials in front of the
        // cluster subset. Reversed depth must actually explain the occlusion.
        let z = f32::from_bits(main_z[i]);
        assert!((0.0..=1.0).contains(&z));
        if !comparable {
            assert!(
                object != u32::MAX && z >= f32::from_bits(high),
                "{tag}: spurious hit at {i}"
            );
            occluded += 1;
            continue;
        }
        assert_eq!(main_z[i], high, "{tag}: ordinary depth at {i}");
        if object == owner {
            assert_eq!(material, resolved, "{tag}: ordinary material at {i}");
            matching += 1;
        } else {
            // A depth tie can select different coincident objects. The
            // ordinary pass uses draw order and atomicMax uses packed ID.
            ties += 1;
        }
    }
    assert_eq!(hits, matching + ties + occluded);
    assert!(
        ties == 0 || matching > 0,
        "{tag}: no comparable identity matched"
    );
    if selected.visible == 0 {
        assert_eq!((active, hits), (0, 0), "{tag}: stale hidden selection");
    }
    let summary = serde_json::json!({
        "width": W, "height": H, "atomic64": view.atomic64,
        "slots": view.slots.len(), "active_slots": active,
        "contributing_slots": contributors.iter().filter(|&&v|v).count(),
        "triangles":triangles, "hit_pixels":hits, "clear_pixels":pixels.len()-hits,
        "ordinary_id_depth_matches":matching, "equal_depth_other_object":ties,
        "occluded_by_ordinary":occluded,
    });
    eprintln!("{tag}: visibility {summary}");
    (hits, summary)
}

fn render(
    ctx: &GpuContext,
    r: &Renderer,
    cam: &Camera,
    tag: &str,
    occlusion: bool,
    frames: usize,
) -> Shot {
    let d = &ctx.device;
    r.set_occlusion(occlusion);
    let extent = wgpu::Extent3d {
        width: W,
        height: H,
        depth_or_array_layers: 1,
    };
    let tex = |format| {
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        if format == DEPTH_FORMAT {
            usage |= wgpu::TextureUsages::TEXTURE_BINDING;
        }
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let color = tex(FORMAT);
    let ids = tex(IDS_FORMAT);
    let cv = color.create_view(&Default::default());
    let iv = ids.create_view(&Default::default());
    let depth = tex(DEPTH_FORMAT);
    let dv = depth.create_view(&Default::default());
    // Initialize the actual render dimensions before projecting geometric error.
    let hdr = r.look.hdr_target(W, H);
    let pixels = u64::from(W * H);
    let shadow_at = pixels * 20;
    let shadow_stride = (SHADOW_COUNTER_WORDS * 4) as u64;
    let mut masks = Vec::with_capacity(frames);
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: shadow_at + shadow_stride * frames as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // The first two renderer queries enclose the complete early LOD + cull
    // pass, including assembly. Time only the explicit fixture capture.
    let timing = (ctx.timestamps
        && frames == STEADY_FRAMES
        && std::env::var_os("EO_CLUSTER_GAMEPLAY_DIR").is_some())
    .then(|| {
        let queries = d.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("landmark LOD and cull"),
            ty: wgpu::QueryType::Timestamp,
            count: eo_render::QUERIES_PER_FRAME,
        });
        let resolve = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let data = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: frames as u64 * 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        (queries, resolve, data)
    });
    let mut cold = ClusterStats::default();
    for frame in 0..frames {
        r.update(&ctx.queue, cam);
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode_with_ids(
            &mut enc,
            &cv,
            None,
            &dv,
            Some(&iv),
            timing.as_ref().map(|t| (&t.0, 0)),
        );
        if let Some((queries, resolve, data)) = &timing {
            enc.resolve_query_set(queries, 0..2, resolve, 0);
            enc.copy_buffer_to_buffer(resolve, 0, data, frame as u64 * 16, 16);
        }
        masks.push(r.look.encoded_shadow_mask());
        enc.copy_buffer_to_buffer(
            r.look.shadow_counter_buffer(),
            0,
            &read,
            shadow_at + shadow_stride * frame as u64,
            shadow_stride,
        );
        ctx.queue.submit(r.finish_frame(enc));
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if frame == 0
            && let Some(pass) = &r.cluster_draw
        {
            pass.take_feedback(&ctx.queue);
            cold = pass.stats();
        }
    }
    let mut enc = d.create_command_encoder(&Default::default());
    for (tex, offset, bpp) in [
        (&ids, 0, 8),
        (hdr.texture(), 8 * pixels, 8),
        (&color, 16 * pixels, 4),
    ] {
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(W * bpp),
                    rows_per_image: Some(H),
                },
            },
            extent,
        );
    }
    ctx.queue.submit([enc.finish()]);
    let bytes = read_mapped(ctx, &read).unwrap();
    let (ids, hdr) = bytes.split_at((8 * pixels) as usize);
    let (hdr, color) = hdr.split_at((8 * pixels) as usize);
    let (color, shadow) = color.split_at((4 * pixels) as usize);
    assert!(
        hdr.chunks_exact(2)
            .all(|h| u16::from_le_bytes([h[0], h[1]]) & 0x7c00 != 0x7c00),
        "{tag}: non-finite HDR"
    );
    let shadow: Vec<u32> = bytemuck::pod_collect_to_vec(shadow);
    // The renderer clears counters each frame, but reuses cached shadow maps.
    // Keep every refresh for parity checks and the latest counts for each cascade.
    let mut shadows = [0u32; 3];
    let mut shadow_frames = Vec::with_capacity(frames);
    for (mask, words) in masks
        .into_iter()
        .zip(shadow.chunks_exact(SHADOW_COUNTER_WORDS))
    {
        let counts: [u32; 3] = words[3..6].try_into().unwrap();
        shadow_frames.push((mask, counts));
        for c in 0..3 {
            if mask & (1 << c) != 0 {
                shadows[c] = counts[c];
            }
        }
    }
    let ids: Vec<[u32; 2]> = bytemuck::pod_collect_to_vec(ids);
    let selected = if let Some(pass) = &r.cluster_draw {
        pass.take_feedback(&ctx.queue);
        let stats = pass.stats();
        assert!(stats.submitted_serial > 0, "{tag}: no cluster pass");
        assert_eq!(
            stats.submitted_serial, stats.consumed_serial,
            "{tag}: stale selection"
        );
        stats
    } else {
        ClusterStats::default()
    };
    let reduced = r.cluster_draw.as_ref().map_or(0, |p| {
        p.snapshot()
            .iter()
            .filter(|s| s.selected == "coarse")
            .count()
    });
    let original = r.drawn_readback(ctx).unwrap().1;
    let visibility = r
        .cluster_draw
        .as_ref()
        .and_then(|c| c.visibility())
        .map(|view| check_visibility(ctx, r, tag, &view, &depth, &ids, &selected));
    if let Some(dir) = std::env::var_os("EO_CLUSTER_GAMEPLAY_DIR") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("cluster-gameplay-{tag}.png"));
        let samples: Vec<_> = r
            .cluster_draw
            .as_ref()
            .map(|pass| pass.snapshot())
            .unwrap_or_default()
            .into_iter()
            .map(|s| {
                serde_json::json!({
                    "cluster_id": s.cluster_id, "object_id": s.object_id,
                    "min": s.min, "max": s.max, "selected": s.selected, "error_px": s.error_px
                })
            })
            .collect();
        let scale = eo_data::groundscale::scale();
        let (lat, lon) =
            eo_data::Frame::sf().unproject(cam.eye.x as f64 / scale, cam.eye.z as f64 / scale);
        let lod_cull_us = timing.map(|(_, _, data)| {
            let bytes = read_mapped(ctx, &data).unwrap();
            let stamps: Vec<[u64; 2]> = bytemuck::pod_collect_to_vec(&bytes);
            let period = ctx.queue.get_timestamp_period() as f64;
            // Eight settling frames let page demand converge before sampling.
            stamps[8..]
                .iter()
                .map(|&[start, end]| {
                    assert!(end > start && start != 0, "invalid GPU timestamp pair");
                    (end - start) as f64 * period / 1000.
                })
                .collect::<Vec<_>>()
        });
        let mut metadata = serde_json::json!({
            "early_lod_cull_us":lod_cull_us,
            "name":tag,"width":W,"height":H,"eye":cam.eye.to_array(),"lat":lat,"lon":lon,
            "yaw":cam.yaw.to_degrees(),"pitch":cam.pitch.to_degrees(),"fov":cam.fov_y_deg,
            "view_projection_columns":cam.view_proj().to_cols_array_2d(),
            "shadow_triangles":shadows,"shadow_frames":shadow_frames,"samples":samples,
            "objects":selected.objects,"clusters":selected.clusters,"pages":selected.pages,"slots":selected.slots,
            "submitted_serial":selected.submitted_serial,"consumed_serial":selected.consumed_serial,
            "missed_copies":selected.missed_copies,
            "visible":selected.visible,"triangles":selected.triangles,"fine":selected.fine,"coarse":selected.coarse,
            "fallback":selected.fallback,"pinned_index_bytes":selected.pinned_index_bytes,
            "requested_pages":selected.requested_pages,"missing_pages":selected.missing_pages,
            "uploaded_pages":selected.uploaded_pages,
            "resident_pages":selected.resident_pages,"peak_resident_pages":selected.peak_resident_pages,
            "page_bytes":cluster_geometry::PAGE_INDICES*4,"uploaded_bytes":selected.uploaded_bytes,
            "buffer_bytes":selected.buffer_bytes,
            "cold_fallback":cold.fallback,
            "nanite_pages":selected.page_report.applied,
            "nanite_runtime":selected.nanite.json(),
            "nanite_lod":selected.page_report.nanite_lod,
            "original_pages":selected.page_report.original_pages,
            "static_payload_bytes":selected.page_report.payload_bytes
        });
        metadata["visibility"] = visibility
            .as_ref()
            .map(|(_, stats)| stats.clone())
            .unwrap_or_default();
        std::fs::write(
            path.with_extension("json"),
            serde_json::to_vec_pretty(&metadata).unwrap(),
        )
        .unwrap();
        let mut encoder = png::Encoder::new(
            std::io::BufWriter::new(std::fs::File::create(path).unwrap()),
            W,
            H,
        );
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(color)
            .unwrap();
    }
    let hit = ids.iter().filter(|p| p[0] != u32::MAX).count();
    if frames > 1 {
        eprintln!("{tag}: {hit} covered pixels, shadows {shadows:?}, {selected:?}");
    }
    Shot {
        visibility_hits: visibility.map(|(hits, _)| hits),
        ids,
        shadows,
        shadow_frames,
        selected,
        cold,
        reduced,
        original,
    }
}

fn context() -> Option<GpuContext> {
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP cluster gameplay GPU readback: {e}");
            return None;
        }
        Err(e) => panic!("{e}"),
    };
    Some(ctx)
}

#[test]
fn sf_landmark_parent_routes_and_materials_survive_cluster_selection() {
    let Some(ctx) = context() else { return };
    for id in ["coit-tower", "city-hall"] {
        exercise(&ctx, id, false);
    }
}

#[test]
#[ignore = "explicit matched motion capture, set EO_CLUSTER_GAMEPLAY_DIR"]
fn capture_sf_cluster_motion() {
    assert!(std::env::var_os("EO_CLUSTER_GAMEPLAY_DIR").is_some());
    let ctx = context().expect("a GPU adapter is required for motion capture");
    for id in ["coit-tower", "city-hall"] {
        exercise(&ctx, id, true);
    }
}

fn exercise(ctx: &GpuContext, id: &str, motion: bool) {
    let (scene, materials, st, cooked) = landmark(id);
    let ids = cooked.object_ids.clone();
    assert!(!ids.is_empty());
    assert!(!cooked.pages.is_empty());
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let init = landmark_init(&scene, &materials, &st);
    let center = Vec3::from(st.groups[0].center);
    let height = scene.world_max[1] - scene.world_min[1];
    let front = scene.world_max[2] - center.z;
    let pose = |z: f32, yaw: f32| {
        Camera::new(center + Vec3::Z * (front + z), yaw, 0., W as f32 / H as f32)
    };
    let far = LandmarksJs::get().rules.near_m + LandmarksJs::get().rules.hysteresis_m + 100.;
    // Put the eye between two independently projected one-pixel thresholds.
    // Both sides see the original, unmodified mesh and materials.
    let focal = H as f32 * 0.5 / (pose(1., 0.).fov_y_deg.to_radians() * 0.5).tan();
    let mut transitions: Vec<_> = cooked
        .clusters
        .iter()
        .filter(|c| c.error_m > 0.)
        .map(|c| c.max[2] + c.error_m * focal - scene.world_max[2])
        .collect();
    transitions.sort_unstable_by(f32::total_cmp);
    let min = transitions[0];
    let max = *transitions.last().unwrap();
    assert!(max > min);
    let views = [
        ("near", pose(1.3 * height, 0.), false),
        ("mixed", pose(0.5 * (min + max), 0.), true),
        ("coarse", pose(max + height, 0.), true),
        ("far", pose(far as f32, 0.), true),
        ("hidden", pose(30., std::f32::consts::PI), true),
    ];
    let make = |clusters: Option<Cooked>| {
        CityClasses::with(true, || {
            let mut r =
                Renderer::from_init_with_clusters(ctx, &init, None, None, clusters).unwrap();
            let options = LookOptions {
                ao: false,
                shadows: true,
                ..r.look.options
            };
            r.look.set_options(&ctx.device, options);
            r.look.set_time_of_day(14.);
            if let Some(c) = &r.cluster_draw {
                c.set_diagnostics(true);
            }
            r
        })
    };
    if motion {
        let mut reference = Vec::new();
        let mut split_frames = 0;
        for (state, data) in [("off", None), ("on", Some(cooked))] {
            let r = make(data);
            for frame in 0..=96 {
                // Ease from the distant coarse pose through the one-pixel
                // transition to the close view. Advance one real frame per sample.
                let (a, b, start) = if frame <= 48 {
                    (views[2].1, views[1].1, 0)
                } else {
                    (views[1].1, views[0].1, 48)
                };
                let t = (frame - start) as f32 / 48.;
                let mut cam = a;
                cam.eye = a.eye.lerp(b.eye, t * t * (3. - 2. * t));
                let tag = format!("{id}-{state}-{frame:03}");
                let shot = render(ctx, &r, &cam, &tag, true, if frame == 0 { 4 } else { 1 });
                let mut hits = 0usize;
                let mut coverage = Vec::with_capacity(shot.ids.len());
                for [object, material] in shot.ids {
                    coverage.push(object != u32::MAX);
                    if object != u32::MAX {
                        assert_eq!(
                            scene.objects[object as usize].material, material,
                            "{tag}: material"
                        );
                        hits += 1;
                    }
                }
                assert!(hits > 0, "{tag}: missing geometry");
                if state == "off" {
                    reference.push((hits, shot.shadows, shot.shadow_frames, coverage));
                } else {
                    let (before, shadows, ref per_frame, ref occupied) = reference[frame];
                    // Total area cannot reveal a hole offset by added pixels
                    // elsewhere. Exclude the one-pixel silhouette band.
                    let width = W as usize;
                    for (i, &covered) in coverage.iter().enumerate() {
                        if covered
                            || !occupied[i]
                            || i < width
                            || i >= occupied.len() - width
                            || i % width == 0
                            || i % width == width - 1
                        {
                            continue;
                        }
                        assert!(
                            [i - width, i, i + width]
                                .iter()
                                .any(|&j| !occupied[j - 1] || !occupied[j] || !occupied[j + 1]),
                            "{tag}: lost interior coverage at ({}, {})",
                            i % width,
                            i / width,
                        );
                    }
                    let samples = r.cluster_draw.as_ref().unwrap().snapshot();
                    if samples.iter().any(|a| {
                        a.selected == "fine"
                            && samples
                                .iter()
                                .any(|b| b.object_id == a.object_id && b.selected == "coarse")
                    }) {
                        split_frames += 1;
                    }
                    assert_eq!(per_frame, &shot.shadow_frames, "{tag}: cascade refresh");
                    assert_eq!(shadows, shot.shadows, "{tag}: shadow casters");
                    assert!(
                        before.min(hits) * 100 >= before.max(hits) * 98,
                        "{tag}: coverage"
                    );
                    assert!(shot.selected.visible > 0);
                    if frame == 0 {
                        assert_eq!(shot.selected.fine, 0);
                    }
                    if frame == 96 {
                        assert!(shot.selected.fine > 0);
                    }
                }
            }
        }
        assert!(split_frames > 0, "{id}: no mixed detail within one mesh");
        eprintln!("{id}: {split_frames} mixed-detail frames within individual meshes");
        if let Some(e) = pollster::block_on(scope.pop()) {
            panic!("validation: {e}");
        }
        return;
    }
    let run = |label: &str, clusters: Option<Cooked>| {
        let r = make(clusters);
        let shots = views.map(|(tag, cam, occlusion)| {
            render(ctx, &r, &cam, &format!("{id}-{tag}-{label}"), occlusion, 4)
        });
        // Let a reflection probe finish at a fixed pose. Its six faces read
        // the full source mesh even while the camera refines its own draw.
        let radiance = if r.compact && matches!(label, "paged" | "shared") {
            r.probe.reset();
            let cam = pose(8., 0.);
            render(ctx, &r, &cam, &format!("{id}-probe-{label}"), false, 20);
            let stats = r.probe.stats();
            assert!(stats.captures > 0 && stats.faces >= 6);
            assert!(r.probe.front().1.is_some_and(|p| p == cam.eye));
            Some(stats.lobe_radiance.expect("reflection probe readback"))
        } else {
            None
        };
        (shots, radiance)
    };
    let (original, _) = run("off", None);
    let (clustered, _) = run("on", Some(cooked));
    for ((view, _, _), (a, b)) in views.into_iter().zip(original.iter().zip(&clustered)) {
        assert_eq!(
            a.shadows, b.shadows,
            "{view}: source caster triangles differed"
        );
        assert_eq!(
            a.shadow_frames, b.shadow_frames,
            "{view}: per-frame cascade refresh differed"
        );
        let mut hits = [0usize; 2];
        let mut overlap = 0;
        for (i, shot) in [a, b].iter().enumerate() {
            for &[object, material] in &shot.ids {
                if object == u32::MAX {
                    continue;
                }
                assert_eq!(
                    material, scene.objects[object as usize].material,
                    "{view}: unexpected material on object {object}"
                );
                hits[i] += 1;
            }
        }
        if view == "hidden" {
            assert_eq!(hits, [0, 0]);
            assert_eq!(b.selected.visible, 0);
            assert_eq!(b.selected.requested_pages, 0);
            continue;
        }
        assert!(hits[0] > 0 && hits[1] > 0, "{view}: no covered geometry");
        if view == "far" {
            assert_eq!(b.selected.visible, 0);
            assert_eq!(b.selected.requested_pages, 0);
            assert!(a.ids == b.ids, "the unclustered far replacement changed");
            continue;
        }
        assert!(
            a.original.iter().any(|v| ids.contains(v)),
            "{view}: selected parent missing in control"
        );
        assert!(
            !b.original.iter().any(|v| ids.contains(v)),
            "{view}: duplicate parent submission"
        );
        assert!(b.selected.visible > 0);
        assert!(
            b.ids.iter().any(|p| ids.contains(&p[0])),
            "{view}: selected parent disappeared"
        );
        for (p, q) in a.ids.iter().zip(&b.ids) {
            if p[0] != u32::MAX && q[0] != u32::MAX {
                overlap += 1;
            }
        }
        assert!(
            overlap * 100 >= hits[0].max(hits[1]) * 98,
            "{view}: coverage {hits:?}, overlap {overlap}"
        );
    }
    let near = &clustered[0];
    assert!(near.shadows.iter().any(|&n| n > 0), "no near caster");
    assert!(near.cold.fallback > 0);
    assert!(near.selected.fine > 0);
    if id == "city-hall" {
        assert!(
            near.selected.peak_resident_pages > 1,
            "City Hall did not stream multiple pages"
        );
    }
    assert!(clustered[1].selected.fine > 0 && clustered[1].reduced > 0);
    assert!(clustered[2].reduced > 0);
    assert_eq!(clustered[2].selected.fine, 0);
    assert_eq!(clustered[2].selected.requested_pages, 0);
    // Paged vertices reuse exactly one city command per parent. Exercise the
    // real early and late passes, including a switch back to the ordinary LOD.
    let paged = cluster_geometry::cook_virtual_cached(
        &scene.vertices,
        &scene.indices,
        &scene.objects,
        &ids,
        None,
    )
    .unwrap();
    let (assembled, reference_light) = run("paged", Some(paged));
    let shared = cluster_geometry::cook_shared_cached(
        &scene.vertices,
        &scene.indices,
        &scene.objects,
        &ids,
        None,
    )
    .unwrap();
    let (reused, shared_light) = run("shared", Some(shared));
    if let Some(a) = reference_light {
        let b = shared_light.unwrap();
        eprintln!("{id} reflection probe radiance {a} vs {b}");
        assert!(
            (a - b).abs() <= 1e-4 * a.abs().max(1.),
            "{id}: probe changed"
        );
    }
    for ((view, _, _), (a, b)) in views.into_iter().zip(assembled.iter().zip(&reused)) {
        assert!(b.selected.shared_geometry);
        assert_eq!(b.selected.vertex_capacity_bytes, 0);
        assert_eq!(b.selected.pinned_vertex_bytes, 0);
        assert_eq!(b.selected.vertex_bytes_streamed, 0);
        assert!(
            b.selected.buffer_bytes + a.selected.vertex_capacity_bytes <= a.selected.buffer_bytes
        );
        assert_eq!(a.cold.fallback, b.cold.fallback, "{view}: cold fallback");
        assert_eq!(
            a.selected.triangles, b.selected.triangles,
            "{view}: triangles"
        );
        assert_eq!(a.selected.fine, b.selected.fine, "{view}: refinement");
        assert_eq!(a.shadows, b.shadows, "{view}: caster triangles");
        assert_eq!(a.shadow_frames, b.shadow_frames, "{view}: cascade refresh");
        assert!(
            a.ids == b.ids,
            "{id} {view}: object or material coverage changed"
        );
    }
    assert!(assembled[0].cold.fallback > 0);
    assert!(assembled[0].selected.vertex_bytes_streamed > 0);
    for ((view, _, _), (control, shot)) in views.into_iter().zip(original.iter().zip(&assembled)) {
        assert_eq!(control.shadow_frames, shot.shadow_frames);
        assert_eq!(control.shadows, shot.shadows);
        if matches!(view, "far" | "hidden") {
            assert!(control.ids == shot.ids);
            assert_eq!(shot.selected.visible, 0);
            continue;
        }
        assert!(shot.selected.visible > 0 && shot.selected.pinned_vertex_bytes > 0);
        assert!(shot.ids.iter().any(|p| ids.contains(&p[0])));
        for &parent in &ids {
            assert!(shot.original.iter().filter(|&&v| v == parent).count() <= 1);
        }
        for &[object, material] in &shot.ids {
            if object != u32::MAX {
                assert_eq!(material, scene.objects[object as usize].material);
            }
        }
        let coverage = |s: &Shot| s.ids.iter().filter(|p| p[0] != u32::MAX).count();
        let shared = control
            .ids
            .iter()
            .zip(&shot.ids)
            .filter(|(a, b)| a[0] != u32::MAX && b[0] != u32::MAX)
            .count();
        assert!(
            shared * 100 >= coverage(control).max(coverage(shot)) * 98,
            "{view}: lost coverage"
        );
    }
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("validation: {e}");
    }
}

fn landmark_init<'a>(
    scene: &'a Scene,
    materials: &'a MaterialTable,
    st: &'a LandmarkStatic,
) -> RendererInit<'a> {
    RendererInit {
        vertices: &scene.vertices,
        indices: &scene.indices,
        objects: &scene.objects,
        extra_vertices: 0,
        extra_indices: 0,
        materials: &materials.gpu,
        groups: &st.groups,
        hlod_enter_m: 320.,
        hlod_exit_m: 380.,
        kit_layers: 0,
        kit_res: 1,
        color_format: FORMAT,
        sample_count: 1,
        multiplier: 1,
        debug_ids: true,
        blend_first_object: scene.objects.len() as u32,
    }
}

#[test]
fn nanite_pages_render_the_same_landmark_cuts() {
    let Some(ctx) = context() else { return };
    eprintln!("Nanite fixture GPU {:?}", ctx.adapter.get_info());
    for id in ["coit-tower", "city-hall"] {
        let (scene, materials, st, base) = landmark(id);
        let center = Vec3::from(st.groups[0].center);
        let h = scene.world_max[1] - scene.world_min[1];
        let eye = Vec3::new(center.x, center.y, scene.world_max[2] + 1.3 * h);
        let init = landmark_init(&scene, &materials, &st);
        compare_static_pages(&ctx, &init, id, &base.object_ids, eye);
    }
}

const STEADY_FRAMES: usize = 24;

// Exercise the same single-target camera entry the game uses. The
// diagnostic ID target can change both the pipeline and trace eligibility.
#[test]
fn nanite_native_camera_matches_opaque_depth_without_debug_ids() {
    let Some(ctx) = context() else { return };
    let (scene, materials, st, base) = landmark("coit-tower");
    let center = Vec3::from(st.groups[0].center);
    let height = scene.world_max[1] - scene.world_min[1];
    let eye = Vec3::new(center.x, center.y, scene.world_max[2] + 1.3 * height);
    let cam = Camera::new(eye, 0., 0., W as f32 / H as f32);
    let mut init = landmark_init(&scene, &materials, &st);
    init.debug_ids = false;
    let mesh = cluster_geometry::cook_nanite_cached(
        init.vertices,
        init.indices,
        init.objects,
        &base.object_ids,
        None,
        &[],
    )
    .unwrap();
    assert!(mesh.page_report.nanite_groups && mesh.page_report.applied);
    let mut control = None;
    for (label, geometry) in [("ordinary", None), ("nanite", Some(mesh))] {
        let mut renderer = CityClasses::with(true, || {
            Renderer::from_init_with_clusters(&ctx, &init, None, None, geometry).unwrap()
        });
        renderer.set_keep_depth(true);
        renderer.look.set_options(
            &ctx.device,
            LookOptions {
                ao: false,
                shadows: true,
                ..renderer.look.options
            },
        );
        renderer.look.set_time_of_day(14.);
        renderer.set_occlusion(true);
        let extent = wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        };
        let target = |format| {
            ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Nanite normal camera fixture"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let depth = target(DEPTH_FORMAT);
        let color = target(FORMAT);
        let dv = depth.create_view(&Default::default());
        let cv = color.create_view(&Default::default());
        let bytes = u64::from(W * H * 4);
        let buffer = |size, usage| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let copy = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let read = buffer(2 * bytes, copy);
        const QUERIES: u32 = eo_render::QUERIES_PER_FRAME * STEADY_FRAMES as u32;
        const QUERY_BYTES: u64 = QUERIES as u64 * 8;
        let timing = ctx.timestamps.then(|| {
            let q = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("Normal camera cull through post"),
                ty: wgpu::QueryType::Timestamp,
                count: QUERIES,
            });
            let resolve = buffer(
                QUERY_BYTES,
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            );
            let all = buffer(QUERY_BYTES, copy);
            (q, resolve, all)
        });
        for frame in 0..STEADY_FRAMES {
            renderer.update(&ctx.queue, &cam);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            renderer.encode(
                &mut enc,
                &cv,
                None,
                &dv,
                timing
                    .as_ref()
                    .map(|t| (&t.0, eo_render::QUERIES_PER_FRAME * frame as u32)),
            );
            if frame + 1 == STEADY_FRAMES {
                for (tex, offset) in [(&color, 0), (&depth, bytes)] {
                    enc.copy_texture_to_buffer(
                        tex.as_image_copy(),
                        wgpu::TexelCopyBufferInfo {
                            buffer: &read,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset,
                                bytes_per_row: Some(W * 4),
                                rows_per_image: Some(H),
                            },
                        },
                        extent,
                    );
                }
            }
            ctx.queue.submit(renderer.finish_frame(enc));
            ctx.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        let raw = read_mapped(&ctx, &read).unwrap();
        let (rgba, depth) = raw.split_at(bytes as usize);
        let z: Vec<f32> = bytemuck::pod_collect_to_vec(depth);
        assert!(z.iter().all(|v| (0.0..=1.0).contains(v)));
        let covered = z.iter().filter(|v| **v > 0.).count();
        assert!(covered > 1_000);
        let mut runtime = serde_json::Value::Null;
        if let Some(c) = &renderer.cluster_draw {
            c.take_feedback(&ctx.queue);
            let stats = c.stats();
            assert_eq!(stats.submitted_serial, stats.consumed_serial);
            assert!(stats.page_report.nanite_groups && stats.nanite.candidates > 0);
            assert_eq!(stats.nanite.overflow, 0);
            if c.visibility().is_some() {
                assert!(stats.nanite.shading_triangles > 0);
                assert!(stats.nanite.shading_triangles < stats.nanite.visibility_input);
            }
            runtime = stats.nanite.json();
        }
        // Resolve with a separate encoder after the complete frame, as in
        // the app benchmark. A split pass may have submitted the cull before
        // the original command encoder reaches post-processing.
        let gpu_ms: Vec<f64> = timing
            .map(|(q, resolve, all)| {
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                enc.resolve_query_set(&q, 0..QUERIES, &resolve, 0);
                enc.copy_buffer_to_buffer(&resolve, 0, &all, 0, QUERY_BYTES);
                ctx.queue.submit([enc.finish()]);
                let stamps: Vec<u64> =
                    bytemuck::pod_collect_to_vec(&read_mapped(&ctx, &all).unwrap());
                let ms = f64::from(ctx.queue.get_timestamp_period()) / 1e6;
                stamps
                    .chunks_exact(eo_render::QUERIES_PER_FRAME as usize)
                    .skip(8)
                    .map(|s| {
                        let end = s[eo_render::look::Q_POST as usize + 1];
                        assert!(
                            s[0] != 0 && end > s[0] && end != u64::MAX,
                            "invalid GPU timestamp range {s:?}"
                        );
                        (end - s[0]) as f64 * ms
                    })
                    .collect()
            })
            .unwrap_or_default();
        eprintln!(
            "camera {label} {covered} depth samples, cull through post ms {gpu_ms:?}, {runtime}"
        );
        if let Some(dir) = std::env::var_os("EO_CLUSTER_GAMEPLAY_DIR") {
            let path = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&path).unwrap();
            let p = path.join(format!("coit-camera-{label}.png"));
            let mut png = png::Encoder::new(
                std::io::BufWriter::new(std::fs::File::create(&p).unwrap()),
                W,
                H,
            );
            png.set_color(png::ColorType::Rgba);
            png.set_depth(png::BitDepth::Eight);
            png.write_header().unwrap().write_image_data(rgba).unwrap();
            std::fs::write(p.with_extension("json"), serde_json::to_vec_pretty(&serde_json::json!({
                "debug_ids":false,"label":label,"width":W,"height":H,
                "eye":eye.to_array(), "depth_samples":covered, "gpu_cull_through_post_ms":gpu_ms,
                "nanite_runtime": runtime
            })).unwrap()).unwrap();
        }
        if let Some((base_depth, base_rgba)) = &control {
            assert!(base_depth == depth, "camera depth changed");
            assert!(base_rgba == rgba, "camera color changed");
        } else {
            control = Some((depth.to_vec(), rgba.to_vec()));
        }
    }
}

/// Sibling rigid fixtures pass scene-local object IDs and an eye facing -Z.
/// The init must enable debug IDs and use the same ordinary material table.
pub(super) fn compare_static_pages(
    ctx: &GpuContext,
    init: &RendererInit<'_>,
    id: &str,
    ids: &[u32],
    eye: Vec3,
) {
    compare_static_pages_with_maps(ctx, init, id, ids, eye, None);
}

/// With an atlas, every supplied object must use packed UV0 on its vertices.
pub(super) fn compare_static_pages_with_maps(
    ctx: &GpuContext,
    init: &RendererInit<'_>,
    id: &str,
    ids: &[u32],
    eye: Vec3,
    maps: Option<&eo_assets::extension_atlas::Atlas>,
) {
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let cook = |layout, cache: Option<&std::path::Path>| {
        if maps.is_some() {
            cluster_geometry::cook_mapped_static_cached(
                init.vertices,
                init.indices,
                init.objects,
                ids,
                cache,
                ids,
                layout,
            )
            .unwrap()
        } else {
            let build = if layout {
                cluster_geometry::cook_static_pages_cached
            } else {
                cluster_geometry::cook_shared_cached
            };
            build(init.vertices, init.indices, init.objects, ids, cache).unwrap()
        }
    };
    let before = cook(false, None);
    let dir = std::env::temp_dir().join(format!("eo-nanite-{}-{id}", std::process::id()));
    let timed = || {
        let start = std::time::Instant::now();
        let mesh = cook(true, Some(&dir));
        assert!(mesh.page_report.applied, "{id}: {:?}", mesh.page_report);
        eprintln!(
            "startup: {id} static geometry {:.3} ms, cache hit {}",
            start.elapsed().as_secs_f64() * 1e3,
            mesh.cache_hit
        );
        mesh
    };
    let after = timed();
    let mut lod = timed();
    let native = || {
        cluster_geometry::cook_nanite_cached(
            init.vertices,
            init.indices,
            init.objects,
            ids,
            Some(&dir),
            if maps.is_some() { ids } else { &[] },
        )
        .unwrap()
    };
    let native_cold = native();
    let native_warm = native();
    assert!(
        native_cold.page_report.applied,
        "{id}: {:?}",
        native_cold.page_report
    );
    assert!(native_warm.page_report.nanite_lod && native_warm.page_report.applied);
    assert!(!native_cold.cache_hit && native_warm.cache_hit);
    assert_eq!(native_warm.clusters, native_cold.clusters);
    assert_eq!(native_warm.coarse_indices, native_cold.coarse_indices);
    assert_eq!(native_warm.pages, native_cold.pages);
    assert_ne!(native_warm.cache_id, lod.cache_id);
    assert!(!after.cache_hit && lod.cache_hit);
    assert_eq!(after.pages, lod.pages);
    assert_eq!(after.clusters, lod.clusters);
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(after.page_report.applied, "{id}: {:?}", after.page_report);
    assert_eq!(before.object_ids, after.object_ids);
    let moved = before
        .clusters
        .iter()
        .zip(&after.clusters)
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "{id}: {moved} clusters moved, {} -> {} pages",
        before.pages.len(),
        after.pages.len()
    );
    assert!(moved > 0);
    // Centre a view between the box and sphere thresholds of a reduced
    // leaf. The sphere's angular correction can only increase its error.
    let focal = H as f32 * 0.5 / (Camera::new(eye, 0., 0., 1.).fov_y_deg.to_radians() * 0.5).tan();
    let threshold = before
        .clusters
        .iter()
        .filter(|c| c.children == 0 && c.error_m > 0.)
        .map(|c| {
            let lo = Vec3::from(c.min);
            let hi = Vec3::from(c.max);
            let padding = ((hi - lo).length() - (hi.z - lo.z)) * 0.5;
            (hi.z + c.error_m * focal + padding * 0.5, padding)
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
        .0;
    let transition = Camera::new(Vec3::new(eye.x, eye.y, threshold), 0., 0., 1.);
    let run = |label, mesh| {
        // Exercise normal split classes for both the landmarks and mapped models.
        let mut r = CityClasses::with(true, || {
            Renderer::from_init_with_maps(ctx, init, None, None, Some(mesh), maps).unwrap()
        });
        r.look.set_options(
            &ctx.device,
            LookOptions {
                ao: false,
                shadows: true,
                ..r.look.options
            },
        );
        r.look.set_time_of_day(14.);
        r.cluster_draw.as_ref().unwrap().set_diagnostics(true);
        let cam = Camera::new(eye, 0., 0., W as f32 / H as f32);
        let hidden = Camera::new(eye, std::f32::consts::PI, 0., W as f32 / H as f32);
        [
            render(ctx, &r, &cam, &format!("{id}-cold-{label}"), false, 1),
            render(
                ctx,
                &r,
                &cam,
                &format!("{id}-near-{label}"),
                true,
                STEADY_FRAMES,
            ),
            render(ctx, &r, &hidden, &format!("{id}-hidden-{label}"), true, 2),
            render(
                ctx,
                &r,
                &transition,
                &format!("{id}-transition-{label}"),
                false,
                8,
            ),
        ]
    };
    lod.page_report.nanite_lod = true;
    let reference = run(
        if maps.is_some() {
            "uv0-control"
        } else {
            "baseline"
        },
        before,
    );
    let pilot = run("nanite-pages", after);
    for (a, b) in reference.iter().zip(&pilot) {
        assert!(b.selected.page_report.applied && b.selected.shared_geometry);
        assert!(!a.selected.page_report.requested);
        assert!(b.selected.nanite.streaming && !a.selected.nanite.streaming);
        assert_eq!(b.selected.nanite.fallback, None);
        assert!(b.selected.nanite.encoded_bytes <= b.selected.nanite.logical_bytes);
        assert_eq!(b.selected.nanite.nodes, 0);
        assert_eq!(a.selected.triangles, b.selected.triangles);
        assert_eq!(a.selected.fine, b.selected.fine);
        assert_eq!(a.shadow_frames, b.shadow_frames);
        assert!(a.ids == b.ids, "{id}: changed object or material coverage");
    }
    assert!(pilot[0].selected.fallback > 0 && pilot[0].selected.fine == 0);
    assert!(pilot[1].selected.fine > 0 && pilot[1].selected.fallback == 0);
    assert!(pilot[1].ids.iter().any(|p| ids.contains(&p[0])));
    assert_eq!(pilot[2].selected.visible, 0);
    assert_eq!(pilot[2].selected.requested_pages, 0);
    let native = run("nanite-native", native_warm);
    for (frame, original) in native.iter().zip(&reference) {
        assert!(frame.selected.nanite.streaming && frame.selected.nanite.nodes > 0);
        assert_eq!(frame.selected.nanite.fallback, None);
        assert_eq!(frame.selected.nanite.overflow, 0);
        assert_eq!(frame.shadow_frames, original.shadow_frames);
    }
    assert_eq!(native[2].selected.visible, 0);
    assert_eq!(native[2].selected.requested_pages, 0);
    assert_eq!(native[1].selected.fallback, 0);
    assert!(native[1].ids.iter().any(|p| ids.contains(&p[0])));
    let projected = run("nanite-lod", lod);
    if projected[1].visibility_hits.is_some() {
        assert!(native[1].visibility_hits.is_some_and(|n| n > 0));
        assert_eq!(native[2].visibility_hits, Some(0));
        assert!(native[1].selected.page_report.nanite_groups);
        let n = native[1].selected.nanite;
        assert!(
            n.visibility_input > 0 && n.shading_triangles > 0,
            "{id}: no camera material draws"
        );
        assert!(n.shading_triangles <= n.visibility_input);
        assert_eq!(native[2].selected.nanite.shading_triangles, 0);
    }
    assert!(projected[0].selected.fallback > 0);
    if matches!(id, "coit-tower" | "city-hall")
        && ctx
            .device
            .features()
            .contains(wgpu::Features::PRIMITIVE_INDEX)
        && ctx.device.limits().max_storage_buffers_per_shader_stage >= 11
        && ctx
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
    {
        assert!(
            projected[1].visibility_hits.is_some_and(|hits| hits > 0),
            "{id}: missing or empty hardware visibility"
        );
    }
    if projected[1].visibility_hits.is_some() {
        assert_eq!(
            projected[2].visibility_hits,
            Some(0),
            "{id}: hidden hardware visibility"
        );
    }
    assert!(projected[1].selected.page_report.nanite_lod);
    let traversal = projected[1].selected.nanite;
    assert!(traversal.nodes > 0 && traversal.depth > 0 && traversal.dispatches > 0);
    assert!(traversal.visited > 0 && traversal.candidates >= projected[1].selected.visible);
    assert_eq!(projected[2].selected.nanite.candidates, 0);
    assert!(projected.iter().all(|s| s.selected.nanite.overflow == 0));
    if matches!(id, "city-hall" | "coit-tower") {
        assert!(traversal.compressed_clusters > 0);
        assert!(projected.iter().any(|s| s.selected.nanite.decoded > 0));
    }
    assert!(projected[1].selected.fine > 0 && projected[1].selected.fallback == 0);
    assert_eq!(projected[2].selected.visible, 0);
    for (a, b) in pilot.iter().zip(&projected) {
        assert_eq!(a.shadow_frames, b.shadow_frames);
        for &[object, material] in &b.ids {
            if object != u32::MAX {
                assert_eq!(material, init.objects[object as usize].material);
            }
        }
    }
    assert!(projected[1].ids.iter().any(|p| ids.contains(&p[0])));
    assert!(projected[1].selected.triangles >= pilot[1].selected.triangles);
    eprintln!(
        "{id} transition triangles {} -> {}",
        pilot[3].selected.triangles, projected[3].selected.triangles
    );
    if maps.is_some() {
        // Separately compare the mapped source with the real kill switch.
        // With no UV-aware reductions the original may be entirely pinned.
        let original = cluster_geometry::cook_shared_cached(
            init.vertices,
            init.indices,
            init.objects,
            ids,
            None,
        )
        .unwrap();
        let off = run("baseline", original);
        assert_eq!(off[1].shadow_frames, projected[1].shadow_frames);
        assert_eq!(off[1].selected.triangles, projected[1].selected.triangles);
        assert!(
            off[1].ids == projected[1].ids,
            "{id}: full-detail ID mismatch"
        );
    }
    if matches!(id, "coit-tower" | "city-hall") {
        assert!(projected[3].selected.triangles > pilot[3].selected.triangles);
        let occupied = |s: &Shot| s.ids.iter().filter(|p| p[0] != u32::MAX).count();
        let overlap = projected[3]
            .ids
            .iter()
            .zip(&pilot[3].ids)
            .filter(|(a, b)| a[0] != u32::MAX && b[0] != u32::MAX)
            .count();
        assert!(
            overlap > 0 && overlap * 100 >= occupied(&pilot[3]).max(occupied(&projected[3])) * 98,
            "{id}: lost coverage across the detail threshold"
        );
    }
    if let Some(e) = pollster::block_on(scope.pop()) {
        panic!("validation: {e}");
    }
}

/// `--city-bins` where Nanite's clusters own part of the faces: both draw, the depth is the one
/// by class to the bit and the picture is it but for rounding (one step of 255 in one pixel of
/// a thousand at most: a bin's shader is another program, see city_bins/gpu_tests.rs).
#[test]
#[ignore = "builds a shader for each material on a ray-query GPU; run it alone"]
fn city_bins_leave_nanite_its_faces() {
    use eo_render::look::{self, ShaderFeatures};
    let wanted = eo_render::rt_scene::wanted();
    eo_render::rt_scene::set_wanted(true);
    let Some(ctx) = context() else { return };
    assert!(ctx.ray_query);
    let (scene, materials, st, base) = landmark("coit-tower");
    let center = Vec3::from(st.groups[0].center);
    let height = scene.world_max[1] - scene.world_min[1];
    let eye = Vec3::new(center.x, center.y, scene.world_max[2] + 1.3 * height);
    let cam = Camera::new(eye, 0., 0., W as f32 / H as f32);
    let mut init = landmark_init(&scene, &materials, &st);
    init.debug_ids = false;
    let mesh = cluster_geometry::cook_nanite_cached(init.vertices, init.indices, init.objects, &base.object_ids, None, &[]).unwrap();
    eo_render::lab::keep_builders(true);
    eo_render::city_solid::set_on(true);
    eo_render::city_bins::set_on(true);
    let set = |on: bool| eo_render::lab::set_toggles(Some([("city_solid", 1), ("city_bins", u32::from(on))].map(|(k, v)| (k.to_string(), v.to_string())).into()));
    let features = ShaderFeatures { car_rt: true, ..ShaderFeatures::NONE };
    look::with_shader_features(features, || CityClasses::with(true, || {
        let mut r = Renderer::from_init_with_clusters(&ctx, &init, None, None, Some(mesh)).unwrap();
        r.set_keep_depth(true);
        r.set_occlusion(true);
        r.look.set_time_of_day(14.);
        let target = |format| ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: None, size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let (depth, color) = (target(DEPTH_FORMAT), target(FORMAT));
        let (dv, cv) = (depth.create_view(&Default::default()), color.create_view(&Default::default()));
        let bytes = u64::from(W * H * 4);
        // the picture, then the depth, eight frames past a camera cut
        let frame = || {
            r.look.sky.set_clock(0.0, 0.0);
            r.look.sky.snap_adaptation();
            r.update(&ctx.queue, &Camera { eye: cam.eye + Vec3::Y * 100.0, ..cam });
            r.look.align_frame_phase(1 << 14);
            r.lab_restart_frames();
            let read = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 2 * bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
            for n in 0..8 {
                r.update(&ctx.queue, &cam);
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                r.encode(&mut enc, &cv, None, &dv, None);
                if n == 7 {
                    for (tex, offset) in [(&color, 0), (&depth, bytes)] {
                        enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &read, layout: wgpu::TexelCopyBufferLayout { offset, bytes_per_row: Some(W * 4), rows_per_image: Some(H) } }, tex.size());
                    }
                }
                ctx.queue.submit(r.finish_frame(enc));
                ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            }
            let raw = read_mapped(&ctx, &read).unwrap();
            [raw[..bytes as usize].to_vec(), raw[bytes as usize..].to_vec()]
        };
        let count = |key: &str| r.city_bins_status()[key].as_u64().unwrap_or_else(|| panic!("{key}: {}", r.city_bins_status()));
        set(true);
        let (start, mut still) = (std::time::Instant::now(), 0);
        while still < 8 {
            frame();
            still = if count("building") == 0 && count("materials_on_screen") > 0 { still + 1 } else { 0 };
            assert!(start.elapsed().as_secs() < 300, "the shaders are not ready: {}", r.city_bins_status());
        }
        set(false);
        (0..2).for_each(|_| { frame(); });
        let pool: Vec<_> = (0..5).map(|_| frame()).collect();
        let (mut worst, mut far) = ([[0usize; 2]; 2], 0u8);
        for on in [false, true, true, false, true, false] {
            set(on);
            let before = count("frames");
            let new = frame();
            assert_eq!(count("frames") > before, on, "the bins drew the city, or did not, against the toggle");
            for (t, w) in worst[usize::from(on)].iter_mut().enumerate() {
                let odd: Vec<_> = (0..(W * H) as usize).filter(|&p| pool.iter().all(|old| old[t][4 * p..4 * p + 4] != new[t][4 * p..4 * p + 4])).collect();
                *w = (*w).max(odd.len());
                if t == 0 {
                    let nearest = |&p: &usize| pool.iter().map(|old| (4 * p..4 * p + 4).map(|k| old[0][k].abs_diff(new[0][k])).max().unwrap()).min().unwrap();
                    far = far.max(odd.iter().map(nearest).max().unwrap_or(0));
                }
            }
        }
        let c = r.cluster_draw.as_ref().expect("clusters");
        c.take_feedback(&ctx.queue);
        let own = c.stats().nanite.shading_triangles;
        println!("bins beside nanite: {own} triangles shaded by Nanite, {} covered pixels; picture and depth never seen before: by class {:?}, by bins {:?}, {far} of 255 at most\n  {}",
            pool[0][1].chunks_exact(4).filter(|d| d != &[0; 4]).count(), worst[0], worst[1], r.city_bins_status());
        assert!(c.visibility().is_some() && own > 0, "Nanite owns no face here");
        assert_eq!(count("failed"), 0);
        assert_eq!(worst[0], [0; 2], "the ordinary picture never repeats, so nothing can be compared");
        assert_eq!(worst[1][1], 0, "another depth with the bins");
        assert!(far <= 1 && worst[1][0] <= (W * H) as usize / 1000, "another picture with the bins: {} pixels, {far} of 255", worst[1][0]);
    }));
    eo_render::city_bins::set_on(false);
    eo_render::city_solid::set_on(false);
    eo_render::lab::set_toggles(None);
    eo_render::lab::keep_builders(false);
    eo_render::rt_scene::set_wanted(wanted);
}
