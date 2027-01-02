//! Read existing receiver depths only after the winning capture has submitted.
//! A depth reports a supported receiver. It says nothing about which ray hit
//! a card, or how much of the filtered result survived the composite.
use super::{GpuContext, Renderer, Result, Value, ensure, json};

fn grid(bytes: &[u8], stride: usize, pitch: usize, w: usize, h: usize, front: bool) -> Result<Value> {
    ensure!(w > 0 && h > 0 && pitch >= w * stride && bytes.len() == pitch * h, "invalid depth grid");
    let (nx, ny) = (w.min(32), h.min(18));
    let mut tiles = vec![(0usize, 0usize); nx * ny];
    let mut total = 0usize;
    let mut nearest = 0f32;
    for (y, row) in bytes.chunks_exact(pitch).enumerate() {
        for (x, pixel) in row.chunks_exact(stride).take(w).enumerate() {
            // Both result_views return receiver depth in x, negative for no
            // result. Directional GI adds a ratio in y. Probe visibility adds
            // local support and ownership in zw. Neither changes depth validity.
            let z = f32::from_le_bytes(pixel[..4].try_into().unwrap());
            ensure!(z.is_finite(), "non-finite receiver depth at {x}, {y}");
            let (valid, samples) = &mut tiles[y * ny / h * nx + x * nx / w];
            *samples += 1;
            if front {
                ensure!((0.0..=1.0).contains(&z), "invalid reversed depth at {x}, {y}");
                nearest = nearest.max(z);
            }
            if z > 0. || (!front && z == 0.) {
                *valid += 1;
                total += 1;
            }
        }
    }
    let rows: Vec<String> = tiles.chunks_exact(nx).map(|row| row.iter().map(|&(seen, n)| {
        match seen {
            0 => '.',
            x if x == n => '#',
            x if 2 * x >= n => '+',
            _ => '-',
        }
    }).collect()).collect();
    let mut map = json!({"size":[w,h], "valid":total, "no_result":w*h-total, "rows":rows});
    if front {
        map["nearest_reversed_depth"] = json!((total > 0).then_some(nearest));
    }
    Ok(map)
}

pub(super) fn read(ctx: &GpuContext, depth: &wgpu::Texture, active: Option<(u32, u32)>) -> Result<Value> {
    let stride = match depth.format() {
        wgpu::TextureFormat::R32Float | wgpu::TextureFormat::R32Uint => 4,
        wgpu::TextureFormat::Rg32Float => 8,
        wgpu::TextureFormat::Rgba32Float => 16,
        format => anyhow::bail!("unexpected receiver format {format:?}"),
    };
    let mut size = depth.size();
    let front = depth.format() == wgpu::TextureFormat::R32Uint;
    let divisor = if front { 1 } else { 2 };
    if let Some((w, h)) = active {
        size.width = size.width.min((w / divisor).max(1));
        size.height = size.height.min((h / divisor).max(1));
    }
    let pitch = (stride * size.width).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let dst = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("saved Lumen receiver depths"), size: u64::from(pitch) * u64::from(size.height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(depth.as_image_copy(), wgpu::TexelCopyBufferInfo {
        buffer: &dst, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch), rows_per_image: None },
    }, size);
    ctx.queue.submit([enc.finish()]);
    grid(&crate::read_mapped(ctx, &dst)?, stride as usize, pitch as usize, size.width as usize, size.height as usize, front)
}

pub(super) fn report(ctx: &GpuContext, renderer: &Renderer, frame: &Value) -> Result<Value> {
    let passes = &frame["draw_submissions"]["passes"];
    let active = renderer.look.drs_active().then(|| renderer.drs_active_size());
    let sample = |views: Option<(wgpu::TextureView, wgpu::TextureView)>| {
        views.map(|(_, depth)| read(ctx, depth.texture(), active)).transpose()
    };
    // Candidate::read already verified the GI trace and card generation.
    // Never open a reflection target left by another view or earlier frame.
    let gi = sample(renderer.rt_gi().and_then(|p| p.result_views()))?;
    let reflections = if passes["rt_reflection_trace"]["status"] == "submitted" {
        sample(renderer.rt_reflect().and_then(|p| p.result_views()))?
    } else { None };
    let front = renderer.glass_hit.lock().unwrap().as_ref().and_then(|g| g.front.clone());
    let front = front.map(|target| read(ctx, target.texture(), active)).transpose()?;
    let cards = &frame["surface_cache"];
    let counts = &cards["counters"];
    let directional = &cards["radiance_cache"];
    Ok(json!({
        "shot_frame":frame["shot_frame"], "gi":gi, "reflections":reflections,
        "thin_sheet_front":front,
        "glass_layers":crate::sky::glass_history::observations::report(ctx, renderer, active)?,
        "translucency_volume":crate::lumen_haze::observation(ctx, &renderer.lit_fog)?,
        "legend":". none, - under half, + at least half, # all. Top row first.",
        "trace_submissions": {
            "screen_gi":passes["screen_trace_gi"]["status"],
            "screen_reflections":passes["screen_trace_reflections"]["status"],
            "ray_gi":frame["gi_trace"], "ray_reflections":passes["rt_reflection_trace"]["status"],
            "ray_glass":passes["rt_glass_trace"]["status"]
        },
        "card_generation":cards["generation"], "page_activity":cards["lifecycle"]["visibility"],
        "awaiting_sync":cards["lifecycle"]["awaiting_sync"],
        "unsupported_card_hits":counts["unsupported"], "unregistered_card_hits":counts["unregistered"],
        "coverage_rejections":counts["no_coverage_reason"],
        "stale_motion_rejections":directional["reject"]["stale_motion"],
        "expired_probes":directional["revalidation"]["expired_probes"],
        "scope":"GI and reflection depth support uses only the half-resolution depth lane, excluding direction and probe metadata. Thin sheet front is full-resolution nearest eligible depth, null without observed inline glass. Card and probe diagnostics are frame totals."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::util::{DeviceExt, TextureDataOrder};

    #[test]
    fn lumen_evidence_coverage_counts_only_valid_depth() {
        let depths = [1f32, -1., 1., 1., 1., -1., -1., -1.];
        let mut values = vec![-1.; 128];
        values[..8].copy_from_slice(&depths);
        let map = grid(bytemuck::cast_slice(&values), 4, 512, 128, 1, false).unwrap();
        assert_eq!(map["valid"], 4);
        assert_eq!(map["rows"][0], format!("+-{}", ".".repeat(30)));
        values[5] = f32::NAN;
        assert!(grid(bytemuck::cast_slice(&values), 4, 512, 128, 1, false).is_err());
    }

    #[test]
    fn lumen_evidence_receiver_grid_ignores_inactive_texels_gpu() {
        let options = crate::GpuOptions::default();
        let Ok(ctx) = GpuContext::new(GpuContext::create_instance(&options), None, options) else {
            eprintln!("no GPU adapter for Lumen receiver maps");
            return;
        };
        for (format, lanes) in [
            (wgpu::TextureFormat::R32Float, 1),
            (wgpu::TextureFormat::Rg32Float, 2),
            (wgpu::TextureFormat::Rgba32Float, 4),
        ] {
            let mut data = vec![];
            for z in [1f32, -1., 0., 5., -1., 3., -1., 7., 9., 9., 9., 9.] {
                // Positive diagnostics on misses and absent support on
                // receivers must neither fill a hole nor erase a receiver.
                let support = if z < 0. { 1. } else { 0. };
                data.extend_from_slice(&[z, 0.75, support, support * 3.][..lanes]);
            }
            let depth = ctx.device.create_texture_with_data(&ctx.queue, &wgpu::TextureDescriptor {
                label: None, size: wgpu::Extent3d { width: 4, height: 3, depth_or_array_layers: 1 },
                format, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
            }, TextureDataOrder::LayerMajor, bytemuck::cast_slice(&data));
            let before = read(&ctx, &depth, None).unwrap();
            assert_eq!(before["rows"], json!(["#.##", ".#.#", "####"]));
            let map = read(&ctx, &depth, Some((7, 5))).unwrap();
            assert_eq!(map["rows"], json!(["#.#", ".#."]));
            assert_eq!(map["valid"], 3);
            assert_eq!(map["no_result"], 3);
            assert_eq!(before, read(&ctx, &depth, None).unwrap());
            eprintln!("{format:?} active receiver map {map}");
        }
    }

    /// A saved draw, including the normal GI and reflection dispatches. No
    /// asset pack, city load, launch flags or environment settings required.
    #[test]
    #[ignore = "requires a ray-query adapter and full native lighting pipelines"]
    fn lumen_evidence_saved_draw_maps_actual_receivers_gpu() {
        assert!(replay_camera(CameraCase::Opaque).is_none());
    }

    #[test]
    #[ignore = "requires ray queries, native glass and R32Uint image atomics"]
    fn lumen_front_receiver_dry_camera_gpu() {
        assert!(replay_camera(CameraCase::Glass).is_none());
    }

    #[derive(Clone, Copy)]
    enum CameraCase {
        Opaque,
        Glass,
        OrderedGlass { nanite: bool },
    }

    struct GlassReadback {
        front: Value,
        rgb: [[f64; 3]; 3],
    }

    #[test]
    #[ignore = "requires hardware ray queries, image atomics and native clustered drawing"]
    fn nanite_city_overlapping_glass_matches_renderer_gpu() {
        let _toggles = crate::lab::test_toggles();
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) { crate::glass_runs::ASKED.set(self.0); }
        }
        let _restore = Restore(crate::glass_runs::ASKED.replace(Some(true)));
        let [ordinary, clustered] = [false, true].map(|nanite|
            replay_camera(CameraCase::OrderedGlass { nanite }).unwrap());
        assert_eq!(ordinary.front, clustered.front, "the nearest visible sheet changed");
        let mut worst = 0f64;
        for (a, b) in ordinary.rgb.into_iter().flatten().zip(clustered.rgb.into_iter().flatten()) {
            assert!(a.is_finite() && a > 0. && b.is_finite() && b > 0.);
            worst = worst.max((a-b).abs() / a);
        }
        eprintln!("overlap HDR means ordinary {:?} clustered {:?}, peak relative difference {worst}", ordinary.rgb, clustered.rgb);
        assert!(worst < 0.002);
    }

    fn cook_wall(city: &crate::city_bins::gpu_tests::City, materials: &crate::authored::MaterialTable)
        -> crate::cluster_geometry::Cooked
    {
        use crate::cluster_geometry::submission::{Key, Primitive, validate_and_cook};
        let all: Vec<_> = city.objects.iter().enumerate().map(|(id, o)| Primitive {
            key: Key { source: "layered glass".into(), object: id as u64, part: 0 },
            revision: [id as u8; 32], scene_id: id as u32, rigid: true,
            original_material: o.material, resolved_material: o.material,
        }).collect();
        let (batch, cooked) = validate_and_cook(&city.vertices, &city.indices, &city.objects,
            materials, &all, None, true).unwrap();
        assert_eq!(batch.object_ids, [1], "only the opaque wall can be replaced");
        let pages = cooked.page_report;
        assert!(pages.applied && pages.nanite_lod && pages.nanite_groups, "{pages:?}");
        cooked
    }

    // This centre patch lies behind both sheets and in front of the wall.
    fn overlap_rgb(hdr: &[u8]) -> [f64; 3] {
        let (w, h) = crate::city_bins::gpu_tests::SIZE;
        let mut sum = [0.; 3];
        for y in h / 2 - 12..h / 2 + 12 {
            for x in w / 2 - 32..w / 2 + 32 {
                let i = 8 * (y * w + x) as usize;
                let pixel = bytemuck::pod_read_unaligned::<[u16; 4]>(&hdr[i..i+8]);
                for k in 0..3 { sum[k] += f64::from(crate::scene_light::f16_to_f32(pixel[k])); }
            }
        }
        sum.map(|v| v / (64. * 24.))
    }

    fn replay_camera(case: CameraCase) -> Option<GlassReadback> {
        use super::super::{Candidate, TEST_OBSERVE};
        use crate::authored::{GpuMaterial, F_BLEND, F_GLASS, F_TEXTURED, F_THIN_GLASS};
        use crate::city_bins::gpu_tests::{City, SIZE, read as pixels};
        use crate::look::{LightingOptions, LookOptions, ShaderFeatures};
        use crate::{Targets, camera::Camera, look, rt_gi, rt_reflect, scene::ObjectKind};
        use glam::Vec3;

        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) { TEST_OBSERVE.set(self.0); }
        }
        let _reset = Reset(TEST_OBSERVE.replace(true));
        let glass = !matches!(case, CameraCase::Opaque);
        let ordered = matches!(case, CameraCase::OrderedGlass { .. });
        let clustered = matches!(case, CameraCase::OrderedGlass { nanite: true });
        let mut city = City::default();
        city.add(ObjectKind::Terrain, 0, &[([2., -1., 2.], [46., 0., 54.], 0xff80_8080)]);
        let (wall, right) = if ordered { (3, 38.) } else { (0, 23.) };
        city.add(ObjectKind::Building, wall, &[([12., 0., 13.], [right, 8., 17.], 0xffc0_c0c0)]);
        let blend_first_object = city.objects.len() as u32;
        if glass {
            // The high colour byte indexes the kit palette. Both sheets
            // use its first material, so the offset must stay zero.
            for z in [26., 22.] {
                city.add(ObjectKind::Kit, 1, &[([22., 0.6, z - 0.01], [28., 2.6, z], 0x00ff_ffff)])
                    .kind |= crate::scene::BLEND_BIT;
            }
        }
        let (w, h) = SIZE;
        let pitch = if glass { 0. } else { -0.17 };
        let cam = Camera::new(Vec3::new(25., 1.6, 32.), 0., pitch, w as f32 / h as f32);
        let lighting = LightingOptions { rt_gi: true, rt_reflect: true, ..LightingOptions::OFF };
        let options = LookOptions { ao: false, lighting, glass_rt: glass, ..LookOptions::default() };
        let features = ShaderFeatures { glass_reproject: glass, ..ShaderFeatures::of(&options, false, false, false) };
        let ctx = look::with_shader_features(features, crate::rt_scene::test_context)
            .expect("receiver proof requires hardware ray queries");
        let replay = || {
            let d = &ctx.device;
            let format = wgpu::TextureFormat::Rgba8UnormSrgb;
            let mut r = if glass {
                let pane = GpuMaterial {
                    flags: F_TEXTURED | F_BLEND | F_GLASS | F_THIN_GLASS, layer: 0,
                    params: [0.09, 0., -1.5, 1.], thin_absorption: 0.25, ..GpuMaterial::vertex_colour()
                };
                let mut materials = crate::authored::MaterialTable::new();
                materials.gpu.push(pane);
                if ordered {
                    materials.gpu.push(GpuMaterial { thin_absorption: 0.95, ..pane });
                    materials.gpu.push(GpuMaterial { emissive: [4., 3., 2., 0.], ..GpuMaterial::vertex_colour() });
                }
                let cooked = clustered.then(|| cook_wall(&city, &materials));
                let r = Renderer::from_init_with_clusters(&ctx, &crate::RendererInit {
                    vertices: &city.vertices, indices: &city.indices, objects: &city.objects, extra_vertices: 0, extra_indices: 0,
                    materials: &materials.gpu, groups: &[], hlod_enter_m: 0., hlod_exit_m: 0.,
                    kit_layers: 1, kit_res: 1, color_format: format, sample_count: 1, multiplier: 1, debug_ids: false,
                    blend_first_object,
                }, None, None, cooked).unwrap();
                if ordered {
                    r.set_occlusion(true);
                    r.await_glass_runs();
                }
                if clustered {
                    r.cluster_draw.as_ref().unwrap().set_diagnostics(true);
                }
                r.upload_kit(&ctx.queue, &crate::KitUpload {
                    res: 1, layers: vec![[vec![vec![180,210,230,255]], vec![vec![128,128,255,255]], vec![vec![255,23,0,255]]]],
                }).unwrap();
                r
            } else {
                Renderer::from_parts(&ctx, &city.vertices, &city.indices, &city.objects, format, 1).unwrap()
            };
            r.look.set_options(d, options);
            r.look.set_time_of_day(15.);
            let out = d.create_texture(&wgpu::TextureDescriptor {
                label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
            });
            let view = out.create_view(&Default::default());
            let targets = Targets::new(d, w, h, format, 1);
            let draw = || {
                r.update(&ctx.queue, &cam);
                let mut enc = d.create_command_encoder(&Default::default());
                r.encode(&mut enc, &view, None, &targets.depth, None);
                ctx.queue.submit([enc.finish()]);
            };
            for _ in 0..4 { draw(); }
            let candidate = Candidate::sample(&r, 4, draw);
            let hdr = || pixels(&ctx, r.look.hdr_target(w, h).texture(), wgpu::TextureAspect::All).0;
            let before = hdr();
            let frame = candidate.read(&ctx, 4).unwrap();
            assert_eq!(frame["status"], "recorded", "{frame}");
            let map = &frame["receivers"];
            assert_eq!(map["shot_frame"], 4);
            if glass {
                let pane = &map["thin_sheet_front"];
                assert_eq!(pane["size"], json!([w,h]), "{map}");
                assert!(pane["valid"].as_u64().unwrap() > 0 && pane["no_result"].as_u64().unwrap() > 0, "{pane}");
                let q = cam.view_proj() * Vec3::new(25., 1.6, 26.).extend(1.);
                let actual = pane["nearest_reversed_depth"].as_f64().unwrap();
                let expected = f64::from(q.z / q.w);
                assert!((actual - expected).abs() < expected * 0.003, "{actual} vs {expected}");
                eprintln!("dry camera front depth {actual}, projected {expected}");
            } else {
                assert!(map["thin_sheet_front"].is_null());
            }
            assert_eq!(map["trace_submissions"]["ray_reflections"], "submitted");
            assert!(map["card_generation"].as_u64().unwrap() > 0);
            assert!(map["unsupported_card_hits"].is_u64());
            assert!(map["coverage_rejections"]["wrong_geometry"].is_u64());
            for key in ["gi", "reflections"] {
                let receiver = &map[key];
                assert_eq!(receiver["size"], json!([w/2, h/2]));
                assert_eq!(receiver["rows"].as_array().unwrap().len(), 18);
                assert_eq!(receiver["valid"].as_u64().unwrap() + receiver["no_result"].as_u64().unwrap(),
                    u64::from(w / 2) * u64::from(h / 2));
            }
            assert!(map["gi"]["valid"].as_u64().unwrap() > 0 && map["gi"]["no_result"].as_u64().unwrap() > 0, "{map}");
            assert!(before.iter().any(|&b| b != 0) && before == hdr(), "receiver read changed saved HDR");
            eprintln!("Lumen saved draw {map}");
            let layers = ordered.then(|| {
                if clustered {
                    let clusters = r.cluster_draw.as_ref().unwrap();
                    clusters.capture_feedback(&ctx);
                    let stats = clusters.stats();
                    assert!(stats.page_report.applied && stats.objects == 1 && stats.submitted_serial > 0);
                    assert_eq!(stats.consumed_serial, stats.submitted_serial);
                    assert!(stats.visible > 0 && stats.triangles > 0);
                    eprintln!("clustered wall serial {} visible {} triangles {}", stats.consumed_serial, stats.visible, stats.triangles);
                }
                // The nearer pane is submitted first. Actual commands must reverse it.
                let far = blend_first_object + 1;
                let order = [far, blend_first_object];
                assert_eq!(r.submitted_glass_order(&ctx), order);
                let submitted = &map["glass_submission"];
                assert_eq!(submitted["state"], "measured", "{submitted}");
                assert_eq!(submitted["shot_frame"], 4);
                assert_eq!(submitted["owner"], "ordered_material");
                assert_eq!(submitted["clustered"], clustered);
                assert_eq!(submitted["commands"]["issued"], order.len());
                assert_eq!(submitted["commands"]["ordered"]["matches_ranked_order"], true);
                let change = |material| {
                    r.debug_set_object_material(&ctx.queue, far, material);
                    draw();
                    assert_eq!(r.submitted_glass_order(&ctx), order);
                    overlap_rgb(&hdr())
                };
                let rgb = [overlap_rgb(&before), change(2), change(1)];
                eprintln!("clustered={clustered} pane commands {order:?}, rear absorption 0.25/0.95/0.25 HDR {rgb:?}");
                for k in 0..3 {
                    let [clear, dark, restored] = rgb.map(|sample| sample[k]);
                    assert!(dark < 0.9 * clear.min(restored), "rear absorption missing: {rgb:?}");
                    assert!((clear-restored).abs() < 0.1 * (clear-dark), "rear absorption persisted: {rgb:?}");
                }
                if clustered {
                    let fallback = std::cell::Cell::new(false);
                    r.check_clustered_glass_warmup(&ctx, &order, || {
                        if crate::lab::toggle_bool("glass_by_material", true) {
                            draw();
                        } else {
                            let off = Candidate::sample(&r, 5, draw).read(&ctx, 5).unwrap();
                            let cull = &off["receivers"]["glass_submission"];
                            assert_eq!(cull["owner"], "cull_list", "{cull}");
                            assert_eq!(cull["state"], "measured");
                            assert_eq!(cull["scatters"], 0);
                            assert!(cull["commands"]["ordered"].is_null());
                            assert_eq!(cull["commands"]["set_sha256"], submitted["commands"]["set_sha256"]);
                            fallback.set(true);
                        }
                    });
                    assert!(fallback.get());
                } else {
                    assert_eq!(r.glass_runs_status()["clustered"]["owner"], "ordinary");
                }
                GlassReadback { front: map["thin_sheet_front"].clone(), rgb }
            });
            let stale = Candidate::sample(&r, 5, draw);
            draw();
            assert!(stale.read(&ctx, 5).is_err(), "a newer frame cannot supply this map");
            layers
        };
        look::with_shader_features(features, || rt_gi::with_lumen_surface_cache(true, || {
            rt_gi::with_lumen_radiosity(false, || rt_reflect::with_lumen_reflections(true, replay))
        }))
    }
}
