//! `--city-clusters` against the faces pass of the lists: the face ids, the
//! depth, the colour and every attachment of the G-buffer, from one renderer
//! whose clusters the lab's toggle turns on and off.
use super::*;
use crate::camera::Camera;
use crate::city_bins::gpu_tests::{City, SIZE, frame, hold, materials, read};
use crate::look::{self, ShaderFeatures};
use crate::scene::ObjectKind;
use crate::{CityClasses, KitUpload, Renderer, RendererInit, read_mapped};
use glam::Vec3;
use wgpu::ShaderStages;
use std::time::{Duration, Instant};

/// The kit's palette entry in `materials()`.
const KIT: u32 = 3;

#[test]
#[ignore = "requires a GPU: the prefix-sum kernels against a sum on the processor"]
fn city_clusters_prefix_sum_gpu() {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(scan_source().into()) });
    let steps = ["up0", "up1", "top", "down1", "down0"].map(|e| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some(e), compilation_options: Default::default(), cache: None })
    });
    let buffer = |size, usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
    let data = buffer(SCAN_WORDS * 4, Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC);
    let length = buffer(16, Usage::UNIFORM | Usage::COPY_DST);
    let out = buffer(SCAN_WORDS * 4, Usage::MAP_READ | Usage::COPY_DST);
    for n in [1u32, 65, 4096, 4097, CAP] {
        let values: Vec<u32> = (0..n.div_ceil(64) * 64).map(|i| if i < n { i.wrapping_mul(2_654_435_761) >> 29 } else { 0 }).collect();
        ctx.queue.write_buffer(&data, 0, bytemuck::cast_slice(&values));
        ctx.queue.write_buffer(&length, 0, bytemuck::cast_slice(&[n, 0, 0, 0]));
        let blocks = n.div_ceil(64);
        let tops = blocks.div_ceil(64);
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (pipeline, groups) in steps.iter().zip([blocks.div_ceil(64), tops.div_ceil(64), 1, tops.div_ceil(64), blocks.div_ceil(64)]) {
                // (each step has the layout of its own entry point)
                let layout = pipeline.get_bind_group_layout(0);
                let group = bind(d, &layout, &[(0, &data), (1, &length)]);
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
        enc.copy_buffer_to_buffer(&data, 0, &out, 0, SCAN_WORDS * 4);
        ctx.queue.submit([enc.finish()]);
        let got: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(&ctx, &out).unwrap());
        let mut at = 0;
        for i in 0..n as usize {
            assert_eq!(got[i], at, "n {n}, place {i}");
            at += values[i];
        }
        assert_eq!(got[SCAN_WORDS as usize - 1], at, "n {n}: the total");
    }
}

/// The scene of the bins' test, and kit objects of more than one cluster with
/// faces on one plane: within a cluster, across two, and across two objects.
fn city() -> City {
    let mut c = City::default();
    for k in (0..6).rev() {
        let (z, x) = (-9.0 - k as f32 * 3.0, (k % 3) as f32 * 1.7 - 2.5);
        c.add(ObjectKind::Building, 0, &[([x - 3.0, 0.0, z - 0.3], [x + 3.0, 2.0 + k as f32 * 0.8, z], 0xff40_60a0 + k * 0x0010_0803)]);
    }
    c.add(ObjectKind::Terrain, 0, &[([-300.0, -1.0, -300.0], [300.0, 0.0, 300.0], 0xff80_8080)]);
    // 40 boxes of 12 triangles: clusters of 128 end inside the eleventh, twenty-second and
    // thirty-second. Box 30 lies where box 2 does, in another cluster and another material.
    let boxes: Vec<_> = (0..40u32)
        .map(|k| {
            let at = if k == 30 { 2 } else { k };
            let (x, y) = (-4.0 + (at % 8) as f32 * 0.9, 0.1 + (at / 8) as f32 * 0.7);
            ([x, y, -6.0], [x + 0.8, y + 0.6, -5.7], 0x0080_a0c0 | (k % 4) << 24)
        })
        .collect();
    c.add(ObjectKind::Kit, KIT, &boxes);
    // two objects with a face in one plane, and one of them again in another material
    c.add(ObjectKind::Kit, KIT, &[([1.0, 0.2, -5.0], [2.0, 1.4, -4.6], 0x0180_a0c0), ([1.0, 0.2, -5.0], [2.0, 1.4, -4.6], 0x0380_a0c0)]);
    c.add(ObjectKind::Kit, KIT, &[([1.5, 0.2, -5.0], [2.5, 1.4, -4.6], 0x0290_90a0)]);
    // far and thin, and one behind everything, which the pyramid can drop
    for k in 0..20 {
        let x = -9.0 + k as f32 * 0.9;
        c.add(ObjectKind::Kit, KIT, &[([x, 6.0, -60.0], [x + 0.4, 9.0, -59.5], 0x0080_a0c0 | (k % 4) << 24)]);
    }
    c.add(ObjectKind::Kit, KIT, &[([-1.0, 0.2, -40.0], [1.0, 1.0, -39.0], 0x0080_a0c0)]);
    c
}

/// The table's records of the scene's kit objects, cooked as the kit worker does.
fn give_records(ctx: &crate::GpuContext, r: &Renderer, c: &City) -> usize {
    let clusters = r.city_clusters().expect("the renderer has no clusters");
    let mut given = 0;
    for (id, o) in c.objects.iter().enumerate().filter(|(_, o)| o.object_kind() == ObjectKind::Kit as u32) {
        let indices = &c.indices[o.first_index as usize..(o.first_index + o.index_count) as usize];
        let vertices = 1 + *indices.iter().max().unwrap();
        let base = o.base_vertex as usize;
        let mut pack = crate::kit::Pack {
            vertices: c.vertices[base..base + vertices as usize].to_vec(),
            indices: indices.to_vec(),
            ..Default::default()
        };
        pack.buildings.push(crate::kit::PackBuilding { vertex_count: vertices, index_count: o.index_count, ..Default::default() });
        let arrival = crate::kit::PackArrival {
            pack, source: crate::kit::PackSource::Cooked, ms: 0., stats: Default::default(),
            vbytes: vec![], ibytes: vec![], nv: 0, ni: 0, opaque_glass_counts: vec![],
        }
        .into_upload();
        let range = cook(&arrival).remove(0);
        clusters.set(&ctx.queue, id as u32, 1, o.material, &[Placed { object: id as u32, first_index: o.first_index, range, step: 1 }]);
        given += 1;
    }
    given
}

/// The switches the tests set, put back when a test ends, however it ends. Kept
/// builders are keyed by the device, and two tests' devices compare equal (each
/// is the first of its own instance): a test that failed must not leave its
/// modules to the next one.
struct Restore;

impl Drop for Restore {
    fn drop(&mut self) {
        set_on(false);
        set_models_on(false);
        indexed::set_first_slots(indexed::FIRST);
        set_limit(CAP);
        crate::city_bins::set_on(false);
        crate::city_solid::set_on(false);
        crate::lab::set_toggles(None);
        crate::lab::keep_builders(false);
    }
}

/// `step`: the lab's `city_clusters`; ten more: with the models' clusters.
fn toggles(step: u32) {
    let all = [("city_solid", 1), ("city_bins", 1), ("city_clusters", step % MODELS), ("cluster_models", step / MODELS)];
    crate::lab::set_toggles(Some(all.map(|(k, v)| (k.to_string(), v.to_string())).into()));
}

const MODELS: u32 = 10;

/// `--cluster-models`: models against their lists, the index buffer starting at
/// two clusters so that it grows, with what does not fit left to the lists.
#[test]
#[ignore = "requires a ray-query GPU: builds the city's shaders; run it alone"]
fn city_clusters_draw_the_models_with_the_same_ids_depth_and_gbuffer_gpu() {
    let _restore = Restore;
    set_models_on(true);
    indexed::set_first_slots(2);
    compare(models(city()), [1, 1 + MODELS]);
}

/// Model objects of more than one cluster (by vertices: a box has two a
/// triangle), two of them with one index list, faces on one plane within a
/// cluster, across clusters and across objects, small far ones and a hidden one.
fn models(mut c: City) -> City {
    let block = |x: f32, z: f32, tint: u32| {
        let mut boxes: Vec<_> = (0..30u32)
            .map(|k| {
                let (i, j) = ((k % 6) as f32 * 0.45, (k / 6) as f32 * 0.45);
                ([x + i, 0.1 + j, z - 0.3], [x + i + 0.4, 0.5 + j, z], 0xff40_70a0 + tint + (k % 5) * 0x0008_0408)
            })
            .collect();
        boxes[29] = boxes[1];
        boxes
    };
    c.add(ObjectKind::Model, 3, &block(-3.0, -5.0, 0));
    c.add(ObjectKind::Model, 4, &block(-2.1, -5.0, 0x0020_0000));
    for k in 0..20 {
        let x = -9.0 + k as f32 * 0.9;
        c.add(ObjectKind::Model, 3, &[([x, 6.0, -60.0], [x + 0.4, 9.0, -59.5], 0xff80_a0c0)]);
    }
    c.add(ObjectKind::Model, 4, &[([-1.0, 0.2, -40.0], [1.0, 1.0, -39.0], 0xff80_a0c0)]);
    c
}

#[test]
#[ignore = "requires a ray-query GPU: builds the city's shaders; run it alone"]
fn city_clusters_draw_the_same_ids_depth_and_gbuffer_gpu() {
    compare(city(), [0, 1]);
}

/// Streets alone: step 1 (the kit's walls by cluster in both) against step 2.
#[test]
#[ignore = "requires a ray-query GPU: builds the city's shaders; run it alone"]
fn city_clusters_draw_the_streets_with_the_same_ids_depth_and_gbuffer_gpu() {
    compare(streets(city()), [1, 2]);
}

/// Street draws of more than one cluster, with faces on one plane: within a
/// draw, across two street draws, and with the ground under them.
fn streets(mut c: City) -> City {
    let street = 1;
    let row = |z: f32, y: f32| (0..24u32).map(|k| {
        let x = -6.0 + k as f32 * 0.5;
        ([x, y - 0.2, z - 1.0], [x + 0.5, y, z], 0xff60_6060 + (k % 3) * 0x0010_1010)
    }).collect::<Vec<_>>();
    let mut near = row(-3.0, 0.03);
    near.push(near[4]);
    c.add(ObjectKind::Street, street, &near);
    c.add(ObjectKind::Street, street, &row(-3.0, 0.03)[3..]);
    // in the ground's own plane
    c.add(ObjectKind::Street, street, &row(-1.6, 0.0));
    c.add(ObjectKind::Street, street, &row(-18.0, 0.4));
    c
}

/// Landmarks, structures and skirts alone: step 2 against step 3.
#[test]
#[ignore = "requires a ray-query GPU: builds the city's shaders; run it alone"]
fn city_clusters_draw_the_landmarks_with_the_same_ids_depth_and_gbuffer_gpu() {
    compare(landmarks(streets(city())), [2, 3]);
}

/// Draws of the kinds of step 3, each of more than one cluster, with faces on
/// one plane: within a draw, across two of one kind and across two kinds.
fn landmarks(mut c: City) -> City {
    let wall = |x: f32, z: f32, tint: u32| (0..26u32).map(|k| {
        let (i, j) = ((k % 7) as f32 * 0.4, (k / 7) as f32 * 0.5);
        ([x + i, 0.3 + j, z - 0.2], [x + i + 0.4, 0.8 + j, z], 0xff50_5050 + tint + (k % 5) * 0x0008_0810)
    }).collect::<Vec<_>>();
    let mut near = wall(-3.4, -3.6, 0);
    near.push(near[9]);
    c.add(ObjectKind::Landmark, 0, &near);
    c.add(ObjectKind::Landmark, 0, &wall(-3.0, -3.6, 0x0020_0000)[4..]);
    c.add(ObjectKind::LandmarkNoShadow, 0, &wall(-1.8, -3.6, 0x0000_2000));
    c.add(ObjectKind::Structure, 0, &wall(0.8, -4.2, 0));
    c.add(ObjectKind::StructureDeck, 0, &wall(1.2, -4.2, 0x0010_1010));
    c.add(ObjectKind::Skirt, 0, &wall(2.4, -3.2, 0x0018_1000));
    c.add(ObjectKind::Landmark, 0, &wall(-4.0, -30.0, 0));
    c
}

/// The pictures of `c` with the lab's `city_clusters` at `steps[0]` against
/// `steps[1]`; where the ids differ, which pairs of faces won.
fn compare(c: City, steps: [u32; 2]) {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let materials = materials();
    let _restore = Restore;
    crate::lab::keep_builders(true);
    crate::city_solid::set_on(true);
    crate::city_bins::set_on(true);
    set_on(true);
    toggles(steps[1]);
    let mut wrong = vec![];
    let features = ShaderFeatures { rt_gi: true, rt_reflect: true, rt_shadows: true, park_aaa: true, uv0_maps: true, ..ShaderFeatures::NONE };
    crate::rt_scene::with_test_ray_queries(|| look::with_shader_features(features, || CityClasses::with(true, || {
        let r = Renderer::from_init(&ctx, &RendererInit {
            vertices: &c.vertices, indices: &c.indices, objects: &c.objects, extra_vertices: 0, extra_indices: 0,
            materials: &materials, groups: &[], hlod_enter_m: 0.0, hlod_exit_m: 0.0, kit_layers: 1, kit_res: 1,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, multiplier: 1, debug_ids: false,
            blend_first_object: 0,
        }).unwrap();
        r.set_occlusion(true);
        r.look.set_time_of_day(13.0);
        let maps = KitUpload { res: 1, layers: vec![[vec![vec![160, 140, 110, 255]], vec![vec![128, 128, 255, 255]], vec![vec![255, 170, 0, 255]]]] };
        r.upload_kit(&ctx.queue, &maps).unwrap();
        let kits = give_records(&ctx, &r, &c);
        // the renderer made the static draws' records itself
        let statics = c.objects.iter().filter(|o| static_step(o).is_some()).count();
        assert_eq!(r.city_clusters_status().unwrap()["table_objects"].as_u64(), Some((kits + statics) as u64));
        let walls = Vec3::new(0.3, 1.6, 0.0);
        for (name, eye, yaw, pitch, after) in [
            ("walls", walls, 0.0, 0.0, 8),
            ("just after a cut: the late lists", walls, 0.0, 0.0, 1),
            ("along the walls", Vec3::new(-5.0, 1.0, -4.5), 1.3, 0.0, 8),
            ("above", Vec3::new(4.0, 14.0, 4.0), 0.0, -0.6, 8),
        ] {
            let cam = Camera::new(eye, yaw, pitch, SIZE.0 as f32 / SIZE.1 as f32);
            toggles(steps[1]);
            // until the shaders of the bins and of the clusters are there
            let start = Instant::now();
            let mut still = 0;
            while still < 8 {
                frame(&ctx, &r, &cam, 8);
                let ready = r.city_bins_status()["building"] == 0 && r.city_clusters_status().unwrap()["ready"] == true;
                still = if ready { still + 1 } else { 0 };
                assert!(start.elapsed() < Duration::from_secs(300), "the shaders are not ready: {}", r.city_bins_status());
                std::thread::sleep(Duration::from_millis(20));
            }
            hold(&r, true);
            frame(&ctx, &r, &cam, after);
            let mut runs = [vec![], vec![]];
            for on in [false, true, true, false] {
                toggles(steps[usize::from(on)]);
                let before = r.city_clusters_status().unwrap()["frames"].as_u64();
                let mut pictures = frame(&ctx, &r, &cam, after);
                pictures.push(read(&ctx, &r.city_bins.as_ref().unwrap().ids_texture(), wgpu::TextureAspect::All));
                runs[usize::from(on)].push(pictures);
                let after = r.city_clusters_status().unwrap()["frames"].as_u64();
                assert_eq!(after > before, steps[usize::from(on)] > 0, "{name}: the clusters drew, or did not, against the toggle");
            }
            hold(&r, false);
            let [by_lists, by_clusters] = &runs;
            pairs(name, &c, &by_lists[0][8].0, &by_clusters[0][8].0);
            assert!(by_lists[0].last().unwrap().0.iter().any(|&b| b != 0), "{name}: no face");
            println!("{name}\n  {}", r.city_clusters_status().unwrap());
            for (t, picture) in ["depth", "colour", "A", "B", "N", "C", "D", "K", "ids"].into_iter().enumerate() {
                let differ = |a: &[u8], b: &[u8]| a.chunks(by_lists[0][t].1).zip(b.chunks(by_lists[0][t].1)).filter(|(x, y)| x != y).count();
                let repeats = [by_lists, by_clusters].map(|runs| differ(&runs[0][t].0, &runs[1][t].0));
                let pixels = differ(&by_lists[0][t].0, &by_clusters[0][t].0);
                // said at once: a later assertion must not hide a view's result
                println!("  {name}: {picture}: {pixels} pixels differ; between equal runs {repeats:?}");
                if pixels != 0 || repeats != [0; 2] {
                    wrong.push(format!("{name}: {picture}: {pixels} pixels differ; between equal runs {repeats:?}"));
                }
            }
            // The counts of this view's own frame: the status's are a frame or
            // more old, and the frame before this one is the cut's.
            let [before_early, before_late] = if steps[0] == 0 { [[0; 4]; 2] } else {
                toggles(steps[0]);
                frame(&ctx, &r, &cam, after);
                r.city_clusters().unwrap().last_counts(&ctx)
            };
            toggles(steps[1]);
            frame(&ctx, &r, &cam, after);
            let [early, late] = r.city_clusters().unwrap().last_counts(&ctx);
            assert!(early[0] + late[0] > before_early[0] + before_late[0], "{name}: step {} took no more draws", steps[1]);
            println!("  {name}: candidates, drawn, triangles, left to the lists: early {early:?}, late {late:?}");
            if steps[1] >= MODELS {
                let m = &r.city_clusters_status().unwrap()["models"];
                assert!(m["index_grown"].as_u64() > Some(0) && m["table_objects"].as_u64() > Some(20), "{name}: {m}");
            }
            assert!(early[1] + late[1] > 0, "{name}: no cluster was drawn: early {early:?}, late {late:?}");
            if name.contains("after a cut") {
                assert!(late[1] > 0, "{name}: the late lists' clusters took no part: early {early:?}, late {late:?}");
            }
        }
        // without the switch a renderer has no table, no kernels and no draw of them
        set_on(false);
        let off = Renderer::from_init(&ctx, &RendererInit {
            vertices: &c.vertices, indices: &c.indices, objects: &c.objects, extra_vertices: 0, extra_indices: 0,
            materials: &materials, groups: &[], hlod_enter_m: 0.0, hlod_exit_m: 0.0, kit_layers: 1, kit_res: 1,
            color_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, multiplier: 1, debug_ids: false,
            blend_first_object: 0,
        }).unwrap();
        assert!(off.city_bins.is_some() && off.city_clusters_status().is_none());
    })));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Says which faces won where the two id pictures differ: (object, kind,
/// triangle) by the first against the second, and the pixels of each pair.
fn pairs(name: &str, c: &City, a: &[u8], b: &[u8]) {
    let face = |p: &[u8]| {
        let word = |k: usize| u32::from_le_bytes(p[k..k + 4].try_into().unwrap());
        let object = word(0).checked_sub(1);
        (object, object.map(|o| c.objects[o as usize].kind & 255), word(4))
    };
    let mut seen = std::collections::BTreeMap::new();
    for (x, y) in a.chunks(8).zip(b.chunks(8)).filter(|(x, y)| x != y) {
        *seen.entry((face(x), face(y))).or_insert(0u32) += 1;
    }
    for ((x, y), pixels) in seen.iter().take(40) {
        println!("  {name}: tie or miss: {x:?} against {y:?}, {pixels} pixels");
    }
}

/// Six clusters' worth of commands against a limit of seven candidates: every
/// triangle of every command is drawn once, by a cluster or by its list.
#[test]
#[ignore = "requires a GPU: the cull's kernels with more candidates than they hold"]
fn city_clusters_over_the_limit_leave_whole_commands_to_the_lists_gpu() {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let _restore = Restore;
    // nothing another test of this process kept may serve this device
    crate::lab::keep_builders(false);
    for limit in [CAP, 7, 3, 2] {
        overflow(&ctx, limit);
    }
}

fn overflow(ctx: &crate::GpuContext, limit: u32) {
    let d = &ctx.device;
    set_limit(limit);
    let buffer = |size: u64, usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
    let storage = Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC;
    // clusters of each object's command; the fifth object has no records
    let clusters = [3u32, 3, 2, 1, 1];
    let records = 4usize;
    let layout = |entries: &[wgpu::BindGroupLayoutEntry]| d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries });
    let compute = ShaderStages::COMPUTE;
    let hzb_layout = layout(&[
        wgpu::BindGroupLayoutEntry { binding: 0, visibility: compute, count: None, ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false } },
        buffer_entry(1, compute, wgpu::BufferBindingType::Uniform),
    ]);
    let empty = layout(&[]);
    // a view that holds every box: x, y, z a thousandth, w one
    let params = buffer(512, Usage::UNIFORM | Usage::COPY_DST);
    let mut view = [0.0f32; 60];
    for (k, v) in [(44, 0.001), (49, 0.001), (54, 0.001), (59, 1.0)] {
        view[k] = v;
    }
    ctx.queue.write_buffer(&params, 0, bytemuck::cast_slice(&view));
    let n = clusters.len() as u32;
    let draws = buffer(u64::from(n) * 20, storage);
    let counters = buffer(128, storage);
    ctx.queue.write_buffer(&counters, 0, bytemuck::cast_slice(&[n]));
    let geometry = buffer(1024, storage);
    let c = CityClusters::new(d, Init {
        faces: None, draw_layout: &empty, look_layout: &empty, hzb_layout: &hzb_layout, cull_params: &params,
        draws: &draws, counters: &counters, indices: &geometry, vertices: &geometry, objects: n,
        materials: &[crate::GpuMaterial::vertex_colour()],
    });
    let mut commands = vec![];
    for (object, &k) in clusters.iter().enumerate() {
        // (the last cluster of each is one triangle)
        let count = 3 * (CHUNK * (k - 1) + 1);
        let first = 1000 * object as u32;
        commands.extend([count, 1, first, 0, object as u32]);
        if object < records {
            let range = Range { first: 0, count, palette: [1, 0, 0, 0], records: (0..k).map(|i| Record { lo: [-1.0; 3], hi: [1.0; 3], moves: 0, span: i * CHUNK * CHUNK + if i + 1 == k { 0 } else { CHUNK - 1 } }).collect() };
            c.set(&ctx.queue, object as u32, 1, 0, &[Placed { object: object as u32, first_index: first, range, step: 1 }]);
        }
    }
    ctx.queue.write_buffer(&draws, 0, bytemuck::cast_slice(&commands));
    // a pyramid with nothing drawn: nothing is behind it
    let hzb = d.create_texture(&wgpu::TextureDescriptor {
        label: None, size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::R32Float, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
    });
    let info = buffer(16, Usage::UNIFORM | Usage::COPY_DST);
    ctx.queue.write_buffer(&info, 0, bytemuck::cast_slice(&[64.0f32, 64.0, 0.0, 0.0]));
    let hzb_view = hzb.create_view(&Default::default());
    let hzb_group = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &hzb_layout, entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hzb_view) },
        wgpu::BindGroupEntry { binding: 1, resource: info.as_entire_binding() },
    ] });
    let list = [List { base: 0, word: 0, bound: n }];
    let frame = c.prepare(&ctx.queue, &list, &[], (64, 64), 1).expect("a frame");
    let read = |b: &wgpu::Buffer| -> Vec<u32> {
        let out = buffer(b.size(), Usage::MAP_READ | Usage::COPY_DST);
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(b, 0, &out, 0, b.size());
        ctx.queue.submit([enc.finish()]);
        bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &out).unwrap())
    };
    // the clusters take the commands that fit, in order
    let mut used = 0;
    let taken: Vec<bool> = clusters.iter().enumerate().map(|(o, &k)| {
        let fits = o < records && used + k <= limit;
        used += if o < records { k } else { 0 };
        fits
    }).collect();
    let left = (0..records).filter(|&o| !taken[o]).count() as u32;

    let mut enc = d.create_command_encoder(&Default::default());
    c.early(&mut enc, &frame);
    ctx.queue.submit([enc.finish()]);
    let (hidden, visible, args) = (read(&draws), read(&c.sides_visible), read(&c.sides[0].args));
    let drawn = args[GROUPS * 4 + 1] as usize;
    let mut seen = vec![];
    for slot in 0..drawn {
        let [object, first, count]: [u32; 3] = visible[4 * slot..4 * slot + 3].try_into().unwrap();
        seen.extend((first..first + count).map(|t| (object, t)));
    }
    let want: Vec<(u32, u32)> = (0..records as u32)
        .filter(|&o| taken[o as usize])
        .flat_map(|o| (0..CHUNK * (clusters[o as usize] - 1) + 1).map(move |t| (o, t)))
        .collect();
    assert_eq!(seen, want, "limit {limit}: each triangle of the taken commands once, in order");
    for (o, &t) in taken.iter().enumerate() {
        assert_eq!(hidden[5 * o + 1], u32::from(!t), "limit {limit}: object {o} draws in one of the two");
    }
    assert_eq!(args[GROUPS * 4 + 3], left, "limit {limit}: commands left to the lists");

    // the late phase draws nothing a second time, and the restore gives the commands back
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        c.late(&mut pass, &frame, &hzb_group);
    }
    c.restore(&mut enc, &frame);
    ctx.queue.submit([enc.finish()]);
    let (restored, late) = (read(&draws), read(&c.sides[1].args));
    assert_eq!(late[GROUPS * 4 + 1], 0, "limit {limit}: nothing drawn twice");
    assert_eq!(late[GROUPS * 4 + 3], left);
    assert!((0..n as usize).all(|o| restored[5 * o + 1] == 1), "limit {limit}: {restored:?}");
    set_limit(CAP);
}
