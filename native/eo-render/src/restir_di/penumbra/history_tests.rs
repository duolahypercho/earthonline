//! Exercise the native fresh-pick history with a fixed surface, a real
//! triangle occluder, roster edits and a spatial edge within each tile.
use super::{Mode, source};
use crate::look::{ShaderFeatures, with_shader_features};
use crate::restir_di::*;
use crate::restir_di::evidence::source as observed;
use crate::rt_scene::exact_tests::{Mesh, tlas};
use crate::sky::GpuLight;
use wgpu::{BindingResource::TextureView as T, BufferUsages as B, util::DeviceExt};

const WH: (u32, u32) = (32, 1);
const ROW: u64 = WH.0 as u64 * 8;

fn fixture(mode: Mode, three_lamps: bool) -> String {
    let mut src = with_shader_features(ShaderFeatures { restir_di: true, ..ShaderFeatures::NONE }, || {
        source(mode)
    });
    // Supply just the roster count and G-buffer samples. With identity VP,
    // both positions reproject between texels 15 and 16. Normals and depths
    // match even as the receiver crosses the lamp's range boundary.
    for (name, body) in [
        ("rdi_light_count", "return u32(rdi.cam_pos_valid.x);"),
        (
            "rdi_load_surface",
            r#"
            let z = select(rdi.cam_pos_valid.y, rdi.cam_pos_valid.z, (hp.x & 1) != 0);
            return RdiSurface(vec3f(0.,0.,z), vec3f(0.,1.,0.), 4., .5, true);
        "#,
        ),
    ] {
        let pos = src.find(&format!("fn {name}(")).unwrap();
        let start = pos + src[pos..].find('{').unwrap() + 1;
        let end = start + src[start..].find("\n}").unwrap();
        src.replace_range(start..end, body);
    }
    if three_lamps {
        // Hold the random draw on the first positive residual throughout
        // the sequence. Read the GPU picks back to verify it never chose 2.
        let start = src.find("fn rdi_begin_pixel(").unwrap();
        let end = start + src[start..].find("\n}").unwrap();
        src.insert_str(end, "\n    rdi_pick_u = 0.;");
    }
    src
}

#[test]
#[ignore = "requires a native inline ray-query GPU"]
fn lamp_shadow_history_missing_supported_and_replaced_sources_gpu() {
    check_support(true, false);
}

#[test]
#[ignore = "requires a native inline ray-query GPU"]
fn lamp_history_rejects_unpicked_third_light_only_where_it_contributed_gpu() {
    check_support(true, true);
}

#[test]
#[ignore = "requires a native inline ray-query GPU"]
fn lamp_fresh_bilateral_keeps_range_edges_and_blocked_support_gpu() {
    check_support(false, false);
}

fn check_support(with_history: bool, three_lamps: bool) {
    let ctx = crate::rt_scene::test_context().expect("a ray-query GPU adapter is required");
    let d = &ctx.device;
    let init = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage })
    };
    let buf =
        |size, usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
    use crate::rt_scene::{RT_DYN_BIT, RT_LEAF_BIT, RT_MASK_LEAF_CARDS};
    // The fourth scene puts the same triangle across the beam, but it
    // is a leaf-card twin for alpha-tested sun and glass rays only.
    let scenes = [
        (10., 0, 0xff),
        (0., 0, 0xff),
        (0., RT_DYN_BIT, 0xff),
        (0., RT_DYN_BIT | RT_LEAF_BIT, RT_MASK_LEAF_CARDS as u8),
    ].map(|(x, custom, mask)| {
        tlas(
            &ctx,
            &[Mesh {
                verts: vec![[x - 0.5, 2., -1.], [x + 0.5, 2., -1.], [x, 2., 1.]],
                opaque: mask != RT_MASK_LEAF_CARDS as u8,
                custom,
                mask,
            }],
        )
    });
    let mut record = [0u32; 64];
    record[5] = 2; // RT_DYN_KIND_VEHICLE
    let dynamic = init(bytemuck::cast_slice(&record), B::STORAGE);
    let mode = Mode { fresh: true, history: with_history, ..Default::default() };
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lamp history support"),
        source: wgpu::ShaderSource::Wgsl((fixture(mode, three_lamps) + observed::shader()).into()),
    });
    let passes = [
        "restir_order",
        "restir_initial",
        if with_history { "restir_shade_ratio" } else { "restir_shade" },
        if with_history { "restir_history_carry" } else { "restir_bilateral" },
        "restir_history_blend",
        "restir_history_resolve",
        "di_source_probe",
    ]
    .map(|name| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: None,
            module: &module,
            entry_point: Some(name),
            compilation_options: Default::default(),
            cache: None,
        })
    });

    let red = GpuLight {
        pos: [0., 4., 0.],
        intensity: 128.,
        color: [1., 0., 0.],
        range: 6.,
        kind: 2,
        dir: [0., -1., 0.],
        cos_inner: 0.8,
        cos_outer: 0.2,
        ..Default::default()
    };
    let blue = GpuLight { color: [0., 0., 1.], ..red };
    let far = GpuLight { pos: [0., 4., 10.], ..blue };
    let both = [red, far];
    // Each row specifies expected ages independently of the shader. An
    // absent source has no history. A fully blocked one still accumulates.
    let mut rows: Vec<(&str, &[GpuLight], [f32; 2], usize, [f32; 2])> =
        vec![("clear", &both, [0.; 2], 0, [1.; 2]), ("stable", &both, [0.; 2], 0, [2.; 2])];
    rows.push(("sun card only", &both, [0.; 2], 3, [3.; 2]));
    rows.extend(std::iter::repeat_n(("outside", &both[..], [5.; 2], 0, [0.; 2]), 16));
    let replacement = [blue, far];
    // The stronger red light keeps rank 0 even with the weaker blue
    // contribution. Removing blue changes support without changing red.
    let overlaps = [red, GpuLight { intensity: 144., ..blue }];
    let changed = [red, GpuLight { intensity: 160., ..blue }];
    // The triangle at y=2 blocks only the vertical beam. The offset ray
    // passes to its right. Swap the two colours while retaining support.
    let only_blue = [red, GpuLight { pos: [2., 4., 0.], ..blue }];
    let only_red = [GpuLight { pos: [2., 4., 0.], ..red }, blue];
    let dim_blue = [only_red[0], GpuLight { intensity: 0.01, ..blue }];
    // The offset lamp remains visible when the red lamp is blocked.
    // Its share rounds away if the mover flag adds 2 before storage.
    let dim_visible = [red, GpuLight { intensity: 0.5, ..only_blue[1] }];
    // Top mode traces the three red lamps separately. Both residuals
    // clear the blocker, but only one of them can win the draw.
    let five = [
        red, GpuLight { intensity: 112., ..red }, GpuLight { intensity: 96., ..red },
        GpuLight { pos: [2., 4., 0.], intensity: 16., ..blue },
        GpuLight { pos: [-2., 4., 0.], intensity: 16., color: [0., 1., 0.], ..red },
    ];
    rows.extend([
        ("restored", &both[..], [0.; 2], 0, [1.; 2]),
        ("mixed", &both[..], [0., 5.], 0, [2., 0.]),
        ("one supported donor", &both[..], [0.; 2], 0, [3.; 2]),
        ("removed", &[], [0.; 2], 0, [0.; 2]),
        ("reinstalled", &both[..], [0.; 2], 0, [1.; 2]),
        ("same rank replacement", &replacement[..], [0.; 2], 1, [1.; 2]),
        ("occluded", &replacement[..], [0.; 2], 1, [2.; 2]),
        ("other leader", &replacement[..], [10.; 2], 1, [1.; 2]),
        ("two leaders", &replacement[..], [0., 10.], 1, [1., 2.]),
        ("changed payload", &both[..], [0.; 2], 0, [1.; 2]),
        ("moving blocker", &both[..], [0.; 2], 2, [1.; 2]),
        ("departed", &both[..], [0.; 2], 0, [1.; 2]),
        ("two contributors", &overlaps[..], [0.; 2], 0, [1.; 2]),
        ("two stable", &overlaps[..], [0.; 2], 0, [2.; 2]),
        ("secondary replaced", &changed[..], [0.; 2], 1, [1.; 2]),
        ("secondary removed", &overlaps[..1], [0.; 2], 0, [1.; 2]),
        ("left donor only", &overlaps[..1], [0., 5.], 0, [2., 0.]),
        ("exposed odd cell", &overlaps[..1], [0.; 2], 0, [1.; 2]),
        ("blue clear", &only_blue, [0.; 2], 1, [1.; 2]),
        ("blue clear", &only_blue, [0.; 2], 1, [2.; 2]),
        ("red clear", &only_red, [0.; 2], 1, [1.; 2]),
        ("red clear", &only_red, [0.; 2], 1, [2.; 2]),
        ("dim blue blocked", &dim_blue, [0.; 2], 1, [1.; 2]),
        ("blocked pair edge", &overlaps, [0., 3.], 1, [1.; 2]),
        ("top residual", &five, [0.; 2], 1, [1.; 2]),
        ("top residual", &five, [0.; 2], 1, [2.; 2]),
        // Keep the same rays and change only the blocker classification.
        // Static history warms, the moving hit resets it, and the hold
        // prevents the next static frame from inheriting the old age.
        ("dim blue visible", &dim_visible, [0.; 2], 1, [1.; 2]),
        ("dim blue visible", &dim_visible, [0.; 2], 1, [2.; 2]),
        ("dim blue visible", &dim_visible, [0.; 2], 2, [1.; 2]),
        ("dim blue visible", &dim_visible, [0.; 2], 1, [1.; 2]),
        ("dark static", &both[..1], [0.; 2], 1, [1.; 2]),
        ("dark mover", &both[..1], [0.; 2], 2, [1.; 2]),
    ]);
    if !with_history {
        // In the fresh control use the same lamp, surface depth and normals.
        // At z=5 the point is outside its 6 m reach. At z=3 the ray passes
        // beyond the triangle. Both points at z=0 have physical support.
        rows = vec![
            ("lit", &both[..1], [0.; 2], 0, [1.; 2]),
            ("range edge", &both[..1], [0., 5.], 0, [1., 0.]),
            ("reversed edge", &both[..1], [5., 0.], 0, [0., 1.]),
            ("outside", &both[..1], [5.; 2], 0, [0.; 2]),
            ("blocked", &both[..1], [0.; 2], 1, [1.; 2]),
            ("shadow edge", &both[..1], [0., 3.], 1, [1.; 2]),
            ("removed", &[], [0.; 2], 0, [0.; 2]),
            ("restored", &both[..1], [0.; 2], 0, [1.; 2]),
        ];
    }
    let weak = GpuLight { pos: [0., 4., 1.], intensity: 48., range: 4.5, color: [0., 1., 0.], ..red };
    let three = [overlaps[0], overlaps[1], weak];
    let relocated = [overlaps[0], overlaps[1], GpuLight { pos: [1., 4., 0.], ..weak }];
    if three_lamps {
        // Only the even cells can see the weak light. Rotating the third
        // source through 90 degrees preserves their unshadowed sum exactly.
        let z = [0., -4.];
        rows = vec![
            ("pair", &overlaps, z, 0, [1., 1.]),
            ("new weak source", &three, z, 0, [1., 2.]),
            ("steady three", &three, z, 0, [2., 3.]),
            ("equal-power replacement", &relocated, z, 0, [1., 4.]),
            ("steady replacement", &relocated, z, 0, [2., 5.]),
            ("third removed", &overlaps, z, 0, [1., 6.]),
            ("steady pair", &overlaps, z, 0, [2., 7.]),
        ];
    }
    let taps = [[0, 0], [1, 0]];
    let source_start = rows.len() as u64 * ROW * 3;
    let step = observed::bytes(taps.len()) as u64;
    let pick_start = source_start + rows.len() as u64 * step;
    let pick_bytes = std::mem::size_of::<DiReservoir>() as u64;
    let extra = if three_lamps { pick_bytes * rows.len() as u64 } else { 0 };
    let output = buf(pick_start + extra, B::COPY_DST | B::MAP_READ);
    let order = buf(ORDER_BUFFER_BYTES, B::STORAGE);
    let picks = buf(WH.0 as u64 * pick_bytes, B::STORAGE | B::COPY_SRC);
    let surf = ["current", "previous"].map(|name| make_tex(d, name, WH, SURF_FORMAT));
    let [raw, carried, filtered] =
        ["incident", "carried", "resolve"].map(|name| make_tex(d, name, WH, RestirDi::FORMAT));
    let kept = ["history 0", "history 1"].map(|name| make_tex(d, name, WH, RestirDi::FORMAT));
    fn be(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource }
    }
    let mut enc = d.create_command_encoder(&Default::default());
    for (i, &(_, list, z, scene, _)) in rows.iter().enumerate() {
        let cur = i % 2;
        let prev = 1 - cur;
        let lights = init(bytemuck::cast_slice(if list.is_empty() { &both[..1] } else { list }), B::STORAGE);
        let vp = glam::Mat4::IDENTITY.to_cols_array_2d();
        let mut prev_vp = vp;
        if three_lamps {
            // Reproject z=0 to cell 14 and z=-4 to cell 15.
            prev_vp[3][0] = 2. * (28. + 0.5) / (2 * WH.0) as f32 - 1.;
            prev_vp[2][0] = -1. / (2 * WH.0) as f32;
        } else if rows[i].0 == "exposed odd cell" {
            // Both points reproject to full pixel 30, the exact centre of
            // half cell 15. Cell 14 had light, but 15 had no support.
            prev_vp[3][0] = 2. * (30. + 0.5) / (2 * WH.0) as f32 - 1.;
        }
        let params = RestirUniform {
            cur_vp: vp,
            prev_vp,
            cam_pos_valid: [list.len() as f32, z[0], z[1], if i > 0 { 1. } else { 0. }],
            size: [WH.0, WH.1, 2 * WH.0, 2 * WH.1],
            params: [
                i as u32,
                M_INIT | u32::from(mode.top || list.len() == 5) << 16,
                MAX_TEMPORAL_M,
                if mode.history { u32::from(i > 0) } else { SPATIAL_NEIGHBORS },
            ],
            tuning: [SPATIAL_RADIUS_PX, DEPTH_REL_TOL, NORMAL_DOT_MIN, NORMAL_BIAS_M],
        };
        let u = init(bytemuck::bytes_of(&params), B::UNIFORM);
        let mut run = |stage: usize, inputs: &[wgpu::BindGroupEntry<'_>]| {
            let pipe = &passes[stage];
            let bind = |index, entries: &[wgpu::BindGroupEntry<'_>]| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipe.get_bind_group_layout(index),
                    entries,
                })
            };
            let mut trace = vec![];
            if stage <= 2 || stage == 6 {
                trace.push(be(16, lights.as_entire_binding()));
                if stage != 0 {
                    trace.push(be(1, scenes[scene].as_binding()));
                    trace.push(be(12, dynamic.as_entire_binding()));
                }
            }
            let mut frame = vec![be(0, u.as_entire_binding())];
            if stage < 3 {
                frame.push(be(5, order.as_entire_binding()));
            }
            if stage == 6 {
                observed::encode(d, &mut enc, pipe, &bind(0, &trace), &bind(1, &frame), &raw, &filtered,
                    &taps, &output, source_start + i as u64 * step);
                return;
            }
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bind(0, &trace), &[]);
            pass.set_bind_group(1, &bind(1, &frame), &[]);
            if stage == 0 {
                pass.dispatch_workgroups(16, 1, 1);
            } else {
                pass.set_bind_group(2, &bind(2, inputs), &[]);
                pass.dispatch_workgroups(WH.0.div_ceil(8), 1, 1);
            }
        };
        run(0, &[]);
        let mut initial = vec![be(2, picks.as_entire_binding()), be(5, T(&surf[cur]))];
        if with_history { initial.push(be(9, T(&kept[cur]))); }
        run(1, &initial);
        if with_history {
            run(
                3,
                &[
                    be(1, picks.as_entire_binding()),
                    be(3, T(&surf[cur])),
                    be(4, T(&surf[prev])),
                    be(6, T(&raw)),
                    be(8, T(&kept[prev])),
                    be(9, T(&carried)),
                    be(11, T(&kept[cur])),
                ],
            );
        }
        let mut shade = vec![be(1, picks.as_entire_binding()), be(7, T(&raw))];
        if with_history { shade.extend([be(9, T(&kept[prev])), be(11, T(&kept[cur]))]); }
        run(2, &shade);
        if with_history {
            run(4, &[be(3, T(&surf[cur])), be(6, T(&raw)), be(8, T(&carried)), be(9, T(&kept[cur]))]);
            run(5, &[be(3, T(&surf[cur])), be(6, T(&raw)), be(7, T(&filtered)),
                     be(8, T(&kept[cur])), be(11, T(&kept[prev]))]);
        } else {
            run(3, &[be(3, T(&surf[cur])), be(6, T(&raw)), be(7, T(&filtered))]);
        }
        run(6, &[]);
        if three_lamps {
            enc.copy_buffer_to_buffer(&picks, 0, &output, pick_start + i as u64 * pick_bytes, pick_bytes);
        }
        for (k, image) in [&raw, &kept[cur], &filtered].into_iter().enumerate() {
            if !with_history && k == 1 { continue; }
            enc.copy_texture_to_buffer(
                image.texture().as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &output,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: (i * 3 + k) as u64 * ROW,
                        bytes_per_row: Some(ROW as u32),
                        rows_per_image: None,
                    },
                },
                image.texture().size(),
            );
        }
    }
    ctx.queue.submit([enc.finish()]);
    let data = crate::read_mapped(&ctx, &output).unwrap();
    if !with_history {
        // Print both sides of every edge before the first assertion. A
        // coverage failure must not hide a simultaneous RGB regression.
        for (i, &(name, list, _, _, _)) in rows.iter().enumerate() {
            let at = source_start as usize + i * step as usize;
            let audit = observed::report(&data[at..at+step as usize], i as u64, &taps, list, false).unwrap();
            for x in 0..2 {
                let tap = &audit["samples"][x];
                eprintln!("{name} x={x} sources={} visible={} raw={} filtered={}",
                    tap["sources"], tap["centre_visible_rgb"], tap["prefilter_rgba"], tap["filtered_rgba"]);
            }
        }
    }
    let mut dim_reference = None;
    for (i, &(name, list, z, scene, expected)) in rows.iter().enumerate() {
        if three_lamps {
            let at = (pick_start + i as u64 * pick_bytes) as usize;
            let pick = bytemuck::pod_read_unaligned::<DiReservoir>(&data[at..at + pick_bytes as usize]);
            assert_eq!((pick.w, pick.light_idx), (0., 1), "{name} must not trace the changed light");
            assert_eq!(pick.light_pos_y > 0., list.len() == 3, "{name} weak source missing");
            if name == "equal-power replacement" {
                let prior = bytemuck::pod_read_unaligned::<DiReservoir>(&data[at - pick_bytes as usize..at]);
                assert_eq!([pick.light_pos_x, pick.light_pos_y, pick.light_pos_z],
                    [prior.light_pos_x, prior.light_pos_y, prior.light_pos_z],
                    "replacement must challenge the payload witness, not just a change in brightness");
            }
        }
        let solid_blocker = matches!(scene, 1 | 2);
        let at = source_start as usize + i * step as usize;
        let audit = observed::report(&data[at..at+step as usize], i as u64, &taps, list, with_history).unwrap();
        for x in 0..WH.0 as usize {
            let [free, history, resolved] = [0, 1, 2].map(|stage| {
                let start = (3 * i + stage) * ROW as usize + x * 8;
                bytemuck::pod_read_unaligned::<[u16; 4]>(&data[start..start + 8]).map(crate::scene_light::f16_to_f32)
            });
            if !with_history {
                let source = &audit["samples"][x % 2];
                let lamps = source["sources"].as_array().unwrap();
                let supported = expected[x % 2] != 0.;
                assert_eq!(lamps.len(), usize::from(supported), "{name} support x={x}");
                let blocked = solid_blocker && z[x % 2] == 0.;
                if supported {
                    assert_eq!(lamps[0]["centre_visible"], !blocked, "{name} centre ray");
                }
                let reference = source["centre_visible_rgb"][0].as_f64().unwrap();
                assert!((f64::from(free[0]) - reference).abs() <= 0.0011 * reference, "{name} raw {free:?}");
                assert_eq!(resolved[3], 1., "{name} coverage");
                assert_eq!(&resolved[1..3], &[0., 0.], "{name} colour");
                if name == "shadow edge" {
                    // Both valid samples participate, including the black
                    // one. Dropping all black samples fails this check.
                    let bright = audit["samples"][1]["centre_visible_rgb"][0].as_f64().unwrap();
                    assert!(resolved[0] > 0. && f64::from(resolved[0]) < bright, "{name} {resolved:?}");
                } else {
                    // Outside the range the result is exactly zero. Inside,
                    // only equally lit or equally blocked neighbours contribute.
                    assert!((f64::from(resolved[0]) - reference).abs() <= 0.0011 * reference,
                        "{name} x={x} expected={reference} filtered={resolved:?}");
                }
                continue;
            }
            let age = expected[x % 2];
            if name == "dim blue visible" {
                let tap = &audit["samples"][x % 2];
                let visible = &tap["centre_visible_rgb"];
                let blue = visible[2].as_f64().unwrap();
                assert!(free[0] > 0. && free[2] > 0. && blue > 0.);
                assert_eq!(visible[0].as_f64(), Some(0.));
                let red = tap["unshadowed_rgb"][0].as_f64().unwrap();
                let expected = 0.0722 * blue / (0.2126 * red + 0.0722 * blue);
                assert!(expected > 0. && expected < 1. / 1024.);
                let share = free[3].abs();
                assert!((f64::from(share) - expected).abs() <= 0.002 * expected,
                    "{name} scene={scene} expected share {expected} got {free:?}");
                assert_eq!(free[3] < 0., scene == 2, "{name} mover flag");
                assert_eq!(tap["current_share"], serde_json::json!(share), "{name} reported share");
                assert_eq!(&history[..3], &[share, share, age], "{name} scene={scene} x={x}");
                assert_eq!([resolved[0], resolved[1], resolved[3]], [0., 0., 1.]);
                assert!((f64::from(resolved[2]) - blue).abs() <= 0.002 * blue,
                    "{name} scene={scene} x={x} expected {blue} got {resolved:?}");
                let reference = dim_reference.get_or_insert((share, resolved));
                assert_eq!(*reference, (share, resolved), "{name} changed with blocker class");
                continue;
            }
            if name == "dim blue blocked" {
                let tap = &audit["samples"][x % 2];
                assert!(tap["unshadowed_rgb"][2].as_f64().unwrap() > 0.);
                assert_eq!(tap["centre_visible_rgb"][2].as_f64(), Some(0.));
                assert!(free[2] > 0. && free[3] > 0.999);
                assert!(resolved[0] > 0.);
                assert_eq!(resolved[2], 0., "{name} x={x} {resolved:?}");
                assert_eq!(history[2], age);
                continue;
            }
            if name == "top residual" {
                let tap = &audit["samples"][x % 2];
                let lamps = tap["sources"].as_array().unwrap();
                assert_eq!(lamps.len(), 5);
                assert_eq!(lamps.iter().filter(|s| s["centre_visible"] == true).count(), 2);
                assert_eq!(history[2], age, "{name} x={x}");
                assert!(free[0] > 0. && free[1] > 0. && free[2] > 0.);
                for c in 0..3 {
                    let expected = tap["centre_visible_rgb"][c].as_f64().unwrap();
                    assert_eq!(expected > 0., c != 0);
                    assert!((f64::from(resolved[c]) - expected).abs() <= 1e-5 + 0.002 * expected,
                        "{name} x={x} expected {expected} got {resolved:?}");
                }
                continue;
            }
            if name == "blocked pair edge" {
                let tap = &audit["samples"][x % 2];
                let lamps = tap["sources"].as_array().unwrap();
                assert_eq!(lamps.len(), 2);
                assert!(lamps.iter().all(|s| s["centre_visible"] == (x % 2 == 1)));
                assert_eq!(history[2], age, "{name} x={x}");
                assert!(free[0] > 0. && free[2] > 0.);
                if x % 2 == 0 {
                    assert_eq!(resolved, [0., 0., 0., 1.], "{name} x={x}");
                } else {
                    assert!(resolved[0] > 0. && resolved[2] > 0., "{name} x={x}");
                }
                continue;
            }
            if matches!(name, "blue clear" | "red clear") {
                let lit = if name == "blue clear" { 2 } else { 0 };
                let sample = &audit["samples"][x % 2];
                let sources = sample["sources"].as_array().unwrap();
                assert_eq!(sources.len(), 2);
                assert_eq!(sources.iter().filter(|s| s["centre_visible"] == true).count(), 1);
                assert_eq!(history[2], age, "{name} x={x}");
                assert!(free[0] > 0. && free[2] > 0. && free[3] > 0. && free[3] < 1.);
                assert_eq!(resolved[3], 1.);
                for c in 0..3 {
                    let expected = sample["centre_visible_rgb"][c].as_f64().unwrap();
                    assert_eq!(expected > 0., c == lit, "{name} {sample}");
                    assert!((f64::from(resolved[c]) - expected).abs() <= 0.002 * expected,
                        "{name} x={x} resolved {resolved:?}, expected {expected} in {c}");
                }
                if x == 0 { eprintln!("{name} age={age} visible {resolved:?}"); }
                continue;
            }
            if x < taps.len() {
                let tap = &audit["samples"][x];
                assert_eq!(tap["prefilter_rgba"], serde_json::json!(free), "{name} raw");
                assert_eq!(tap["filtered_rgba"], serde_json::json!(resolved), "{name} applied");
                let sources = tap["sources"].as_array().unwrap();
                assert_eq!(sources.is_empty(), age == 0., "{name} support");
                let blocked = solid_blocker && z[x] == 0.;
                for lamp in sources {
                    assert_eq!(lamp["centre_visible"], !blocked, "{name} centre ray");
                }
                if sources.len() == 1 {
                    let slot = sources[0]["raw_slot"].as_u64().unwrap() as usize;
                    let reference = f64::from(list[slot].intensity) * (1. - (4f64 / 6.).powi(4)).powi(2) / 16.;
                    for c in 0..3 {
                        let before = f64::from(list[slot].color[c]) * reference;
                        let after = if blocked { 0. } else { before };
                        assert!((tap["unshadowed_rgb"][c].as_f64().unwrap() - before).abs() < 1e-4, "{name} incident");
                        assert!((tap["centre_visible_rgb"][c].as_f64().unwrap() - after).abs() < 1e-4, "{name} visible");
                        assert!((f64::from(resolved[c]) - after).abs() <= 0.0011 * after, "{name} split output");
                    }
                }
            }
            assert_eq!(history[2], age, "{name} x={x} history={history:?}");
            if age == 0. {
                assert_eq!(free, [0.; 4], "{name} x={x}");
                assert_eq!(history, [0.; 4], "{name} x={x}");
                assert_eq!(resolved, [0., 0., 0., 1.], "{name} x={x}");
            } else {
                assert!(free[..3].iter().sum::<f32>() > 0., "{name} x={x}");
                let blocked = solid_blocker && z[x % 2] == 0.;
                let share = if blocked { 0. } else { 1. };
                if scene == 2 {
                    assert!(blocked, "{name} must exercise a fully blocked moving shadow");
                    assert_eq!(free[3], 2., "{name} x={x}");
                } else {
                    assert_eq!(free[3], share, "{name} x={x}");
                }
                assert_eq!(audit["samples"][x % 2]["current_share"].as_f64(), Some(f64::from(share)), "{name}");
                assert_eq!(&history[..2], &[share, share], "{name} x={x}");
                for c in 0..3 {
                    assert_eq!(resolved[c], free[c] * share, "{name} x={x} c={c}");
                }
            }
            if x == 0 {
                eprintln!("{name} incident={free:?} history={history:?} resolved={resolved:?}");
            }
        }
    }
}
