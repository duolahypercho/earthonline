//! Match the CPU lexicographic order against a real ordered GPU dispatch.
//! The fixture supplies a horizontal receiver and controlled active light
//! count. The tile cull, initial sampler, visibility ray and rank are native.

use super::*;
use crate::look::{ShaderFeatures, with_shader_features};
use crate::sky::GpuLight;
use wgpu::util::DeviceExt;

#[test]
fn ordered_proposals_history_cannot_bridge_view_loss() {
    let full = Some((1920, 1080));
    let mut view = OrderedView::default();
    assert!(!ordered_history(false, Some(&mut view), full, false));
    assert!(ordered_history(true, Some(&mut view), full, false));
    // Scene loss or missing attachments skip the dispatch. On re-entry
    // even a stale valid bit and identical pose cannot resurrect history.
    for absent in [None, Some((0, 1080)), Some((1920, 0))] {
        assert!(!ordered_history(true, Some(&mut view), absent, false));
        assert!(!ordered_history(true, Some(&mut view), full, false));
        assert!(ordered_history(true, Some(&mut view), full, false));
    }
    // An allocation invalidation still wins over a continuous viewport.
    assert!(!ordered_history(false, Some(&mut view), full, false));
}

#[test]
fn ordered_proposals_history_rejects_both_sky_recut_frames_and_active_extent_changes() {
    let full = Some((1920, 1080));
    let mut view = OrderedView::default();
    assert!(!ordered_history(false, Some(&mut view), full, false));
    // Time/weather jumps can hold the producer reset for two draws.
    for (cut, expected) in [(false, true), (true, false), (true, false), (false, true)] {
        assert_eq!(ordered_history(true, Some(&mut view), full, cut), expected);
    }
    // Same allocation and even the same rounded half extents.
    for active in [Some((1919, 1080)), Some((1919, 1079)), full] {
        assert!(!ordered_history(true, Some(&mut view), active, false));
        assert!(ordered_history(true, Some(&mut view), active, false));
    }
    // No view tracker leaves caller-managed history untouched. The renderer tracks both source orders.
    for raw in [false, true] {
        assert_eq!(ordered_history(raw, None, None, true), raw);
        assert_eq!(ordered_history(raw, None, full, false), raw);
    }
}

#[test]
#[ignore = "requires a GPU with hardware ray queries"]
fn restir_drs_play_view_reconstructs_active_pixels_and_restarts_history_gpu() {
    use crate::{Renderer, camera::Camera, drs::DrsConfig, look::{LightingOptions, LookOptions},
        scene::{GpuObject, ObjectKind, Vertex}, sky::SkyOptions};
    use wgpu::{BufferUsages as B, TextureUsages as T};
    let ctx = crate::rt_scene::test_context().expect("ray query device");
    let (d, q) = (&ctx.device, &ctx.queue);
    let opts = LookOptions {
        physical_materials: true, lighting: LightingOptions::OFF, restir_di: true, ao: false,
        sky: SkyOptions { taa: true, drs_target_fps: 60., ..SkyOptions::off() },
        ..Default::default()
    };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || crate::rt_scene::with_test_ray_queries(|| {
        let verts = [[-12., 0., -12.], [-12., 0., 12.], [12., 0., 12.], [12., 0., -12.]]
            .map(|pos| Vertex { pos, normal: 0x00007f00, color: 0xff808080 });
        let ground = GpuObject::new(ObjectKind::Terrain, [-12., -0.01, -12.], [12., 0., 12.], 0, 6, 0);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut r = Renderer::from_parts(&ctx, &verts, &[0, 1, 2, 2, 3, 0], &[ground], format, 1).unwrap();
        r.look.set_options(d, opts);
        assert!(r.look.drs_active());
        let size = wgpu::Extent3d { width: 160, height: 128, depth_or_array_layers: 1 };
        let target = |format, usage| d.create_texture(&wgpu::TextureDescriptor {
            label: None, size, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[],
        }).create_view(&Default::default());
        let color = target(format, T::RENDER_ATTACHMENT | T::COPY_SRC);
        let depth = target(crate::DEPTH_FORMAT, T::RENDER_ATTACHMENT | T::TEXTURE_BINDING | T::COPY_SRC);
        let bytes = std::mem::size_of::<RestirUniform>() as u64;
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: bytes, usage: B::COPY_DST | B::MAP_READ, mapped_at_creation: false,
        });
        let draw = |scale, active: [u32; 2]| {
            r.set_drs_config(DrsConfig { target_fps: 60., min_scale: scale, max_scale: scale, ..Default::default() });
            r.update(q, &Camera::new(Vec3::new(0., 1., 2.), 0., 0., 1.25));
            let mut enc = d.create_command_encoder(&Default::default());
            r.encode(&mut enc, &color, None, &depth, None);
            let pass = r.restir_di.as_ref().unwrap().lock().unwrap();
            enc.copy_buffer_to_buffer(&pass.pass.uniform_buf, 0, &read, 0, bytes);
            let frame = pass.frame_idx - 1;
            drop(pass);
            q.submit([enc.finish()]);
            let uniform = bytemuck::pod_read_unaligned::<RestirUniform>(&crate::read_mapped(&ctx, &read).unwrap());
            let report = r.restir_receiver_report();
            assert_eq!(report["dispatch"], frame, "{report}");
            assert_eq!(report["lamp_window_sky_bound"], sky_supported(&d.limits(), r.look.sky.uniform.size()));
            assert_eq!(report["allocation_size"], serde_json::json!([160, 128]));
            assert_eq!(report["active_size"], serde_json::json!(active));
            assert_eq!(uniform.params[0], frame);
            assert_eq!(uniform.size, [active[0] / 2, active[1] / 2, active[0], active[1]]);
            uniform.cam_pos_valid[3]
        };
        for (scale, extent) in [(1., [160, 128]), (0.75, [120, 96]), (0.5, [80, 64]), (1., [160, 128])] {
            assert_eq!(draw(scale, extent), 0., "change to {scale} must reset history");
            draw(scale, extent);
            draw(scale, extent);
            assert_eq!(draw(scale, extent), 1., "history should resume at {scale}");
        }
        r.look.sky.invalidate_region();
        assert_eq!(draw(1., [160, 128]), 0., "same-size cut must reset history");
        eprintln!("DI fixed 160x128 allocation, active 160x128 to 120x96 to 80x64 to 160x128, 17 GPU uniform reads and sky reset");
    }));
}

#[test]
fn ordered_proposals_respect_opt_in_and_storage_limits() {
    let [on, off] = SPLIT_DIRECT_SWITCHES.map(String::from);
    assert!(!split_requested(&[]));
    assert!(!split_requested(&[on.clone(), off.clone()]));
    assert!(split_requested(&[off, on]));
    let [on, off] = ORDERED_PROPOSAL_SWITCHES;
    let enabled = |args: &[&str]| order_requested(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    assert!(!enabled(&["--lumen", "--restir-di", FINAL_ON]));
    assert!(enabled(&[off, on]));
    assert!(!enabled(&[on, off, "--restir-di"]));
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffers_per_shader_stage = 15;
    assert!(order_supported(&limits));
    limits.max_storage_buffers_per_shader_stage = 14;
    assert!(!order_supported(&limits));
    limits.max_storage_buffers_per_shader_stage = 15;
    limits.max_storage_buffer_binding_size = ORDER_BUFFER_BYTES;
    assert!(order_supported(&limits));
    limits.max_storage_buffer_binding_size -= 1;
    assert!(!order_supported(&limits));
}

fn production(base: ShaderFeatures, visibility: bool, order: bool) -> String {
    with_shader_features(ShaderFeatures { restir_di: true, ..base }, || specialized_source(visibility, order, false))
}

#[test]
fn ordered_proposals_compile_with_both_shadow_policies_and_leave_legacy_layout_intact() {
    use wgpu::naga::{front::wgsl, valid::*};
    for base in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
        for visibility in [true, false] {
            for ordered in [false, true] {
                let src = production(base, visibility, ordered);
                let module = wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module).unwrap();
                let extra = module.global_variables.iter().any(|(_, v)| {
                    v.binding.as_ref().is_some_and(|b| b.group == 1 && b.binding == 5)
                });
                assert_eq!(extra, ordered);
                assert_eq!(module.entry_points.iter().any(|e| e.name == "restir_order"), ordered);
                let structure = |name| module.types.iter().find_map(|(_, ty)| {
                    if ty.name.as_deref() != Some(name) { return None; }
                    if let wgpu::naga::TypeInner::Struct { members, span } = &ty.inner {
                        Some((members.iter().map(|m| m.offset).collect::<Vec<_>>(), *span))
                    } else { panic!("unexpected {name} layout") }
                });
                if ordered {
                    assert_eq!(structure("RdiOrderData"),
                        Some((vec![0, ORDER_BYTES as u32], ORDER_BUFFER_BYTES as u32)));
                    assert_eq!(structure("RdiRankRecord"),
                        Some((vec![0, 60, 64], ORDER_RANK_RECORD_BYTES as u32)));
                } else {
                    assert!(structure("RdiOrderData").is_none());
                    assert!(structure("RdiRankRecord").is_none());
                }
            }
        }
    }
}

#[test]
fn raw_slot_payloads_validate_with_both_shadow_policies() {
    use wgpu::naga::{front::wgsl, valid::*};
    for base in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
        for visible in [false, true] {
            let src = with_shader_features(ShaderFeatures { restir_di: true, ..base }, ||
                identity_source(visible, false, false, true, ""));
            let module = wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module).unwrap();
        }
    }
}

fn scene() -> String {
    history_scene(true)
}

fn history_scene(ordered: bool) -> String {
    let mut src = with_shader_features(ShaderFeatures { restir_di: true, ..ShaderFeatures::NONE }, ||
        identity_source(true, ordered, false, true, ""));
    for (name, body) in [
        ("rdi_light_count", "return min(rdi.size.z, min(arrayLength(&rt_local_lights), 1024u));"),
        ("rdi_load_surface", r#"
            let p = vec3f(0.04*f32(hp.x), 0., 0.04*f32(hp.y));
            return RdiSurface(p, vec3f(0.,1.,0.), 4., 0.5, true);
        "#),
    ] {
        let pos = src.find(&format!("fn {name}(")).unwrap();
        let first = pos + src[pos..].find('{').unwrap() + 1;
        let last = first + src[first..].find("\n}").unwrap();
        src.replace_range(first..last, body);
    }
    src
}

fn lamps(n: usize, rejected: bool) -> Vec<GpuLight> {
    let mut v = Vec::new();
    for i in 0..n.max(1) {
        let mut l = GpuLight {
            pos: [0., 4., 0.], intensity: 64., range: 20., color: [1.,0.5,0.25],
            dir: [0.,-1.,0.], cos_inner: 0.8, cos_outer: 0.2, ..Default::default()
        };
        // One independent differing word per lamp, including co-located
        // practicals. The 16th is identical to the first except for padding.
        match i {
            0 => l.pad = 2.,
            1 => l.pos[0] = -1.,
            2 => l.pos[1] = 4.5,
            3 => l.pos[2] = 1.,
            4 => l.intensity = 53.,
            5..=7 => l.color[i-5] *= 0.5,
            8 => l.range = 18.,
            9..=11 => l.dir[i-9] = 0.5,
            12 => l.cos_outer = 0.3,
            13 => l.cos_inner = 0.7,
            14 => l.size = 0.25,
            15 => l.pad = 1.,
            16 => l.kind = 3,
            _ => l.pos[0] = i as f32 * 0.001,
        }
        if rejected {
            l.kind = 5;
        }
        v.push(l);
    }
    v
}

fn reference(lights: &[GpuLight], n: usize) -> Vec<u32> {
    let mut order = (0..n as u32).collect::<Vec<_>>();
    order.sort_by_key(|&i| {
        let mut key = bytemuck::cast::<GpuLight, [u32;16]>(lights[i as usize]);
        key[15] = i;
        key
    });
    order
}

// Record the candidate list on the native dispatch, then repeat the same
// sampler and visibility ray with the known list supplied by the host.
// Overflow deliberately exposes only a count: every rank is eligible.
const TILE_WORDS: usize = 2 + 64;
fn expected_tile(n: usize, rejected: bool) -> [u32; TILE_WORDS] {
    let mut tile = [0; TILE_WORDS];
    tile[0] = 1; // replay
    if n == 513 || n == 1023 {
        tile[1] = 1;
        tile[2] = (n - 1) as u32;
    } else if !rejected {
        // All the ordinary fixtures overlap the tile. At 65 and 1024
        // their brightest bin alone overflows, so there is no cutoff.
        tile[1] = n as u32;
        if n <= 64 {
            for i in 0..n { tile[2 + i] = i as u32; }
        }
    }
    tile
}

fn tile_replay_source() -> String {
    let mut src = scene();
    let hook = "rdi_order_tile(tid);";
    let end = src.find(hook).expect("ordered tile boundary") + hook.len();
    src.insert_str(end, r#"
    if (fixture[0] == 0u) {
        let count = atomicLoad(&rdi_tile_count);
        if (tid == 0u) { fixture[1] = count; }
        if (count <= 64u && tid < count) { fixture[tid + 2u] = rdi_tile_at(tid); }
    } else {
        if (tid == 0u) { atomicStore(&rdi_tile_count, fixture[1]); }
        rdi_ordered_tile[tid] = fixture[tid + 2u];
    }
    workgroupBarrier();
    "#);
    src.push_str("\n@group(2) @binding(8) var<storage, read_write> fixture: array<u32, 66>;\n");
    src
}

#[test]
fn ordered_proposals_recover_same_initial_reservoir_across_atomic_permutations_gpu() {
    const PX: usize = 7 * 3;
    const BYTES: u64 = PX as u64 * std::mem::size_of::<DiReservoir>() as u64;
    const TILE_BYTES: u64 = TILE_WORDS as u64 * 4;
    const STEP: u64 = ORDER_BYTES + 2 * BYTES + TILE_BYTES;
    let ctx = crate::rt_scene::test_context().expect("a ray-query GPU adapter is required");
    let d = &ctx.device;
    let init = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents, usage,
    });
    // A real TLAS with its triangle outside all paths to the lights.
    let vertices = [[-0.4f32,2.,-0.5], [0.4,2.,-0.5], [0.,2.,0.5]];
    let vb = init(bytemuck::cast_slice(&vertices), wgpu::BufferUsages::BLAS_INPUT);
    let size = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: 3,
        index_format: None, index_count: None, flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let flags = wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
    let update_mode = wgpu::AccelerationStructureUpdateMode::Build;
    let blas = d.create_blas(
        &wgpu::CreateBlasDescriptor { label: None, flags, update_mode },
        wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
    );
    let clear = {
        let x = 10.;
        let mut scene = d.create_tlas(&wgpu::CreateTlasDescriptor { label: None, max_instances: 1, flags, update_mode });
        scene[0] = Some(wgpu::TlasInstance::new(&blas, [1.,0.,0.,x, 0.,1.,0.,0., 0.,0.,1.,0.], 0, 0xff));
        scene
    };
    let entry = wgpu::BlasBuildEntry {
        blas: &blas,
        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
            size: &size, vertex_buffer: &vb, first_vertex: 0, vertex_stride: 12,
            index_buffer: None, first_index: None, transform_buffer: None, transform_buffer_offset: None,
        }]),
    };
    let mut enc = d.create_command_encoder(&Default::default());
    enc.build_acceleration_structures(std::iter::once(&entry), std::iter::once(&clear));
    ctx.queue.submit([enc.finish()]);
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ordered proposal oracle"), source: wgpu::ShaderSource::Wgsl(tile_replay_source().into()),
    });
    let [order, initial] = ["restir_order", "restir_initial"].map(|name| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name), layout: None, module: &module, entry_point: Some(name),
            compilation_options: Default::default(), cache: None,
        })
    });
    fn be(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource }
    }
    let buf = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage, mapped_at_creation: false,
    });
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let permutation = buf(ORDER_BUFFER_BYTES, usage);
    let res = buf(BYTES, usage);
    let surf = make_tex(d, "order test", (7,3), SURF_FORMAT);
    // Leave old ranks resident across a 1024 -> 0 -> 1 contraction.
    let cases = [(1024,false), (0,false), (1,false), (16,false), (17,false),
                 (64,false), (65,false), (11,true), (513,false), (1023,false)];
    let dst = buf(STEP * cases.len() as u64 * 2, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let mut enc = d.create_command_encoder(&Default::default());
    let mut refs = Vec::new();
    for (n, rejected) in cases {
        let mut rows = lamps(n, rejected);
        if n == 513 || n == 1023 {
            // The last canonical rank alone survives. On the sparse tile
            // the others are ineligible. On the dense tile the next bin
            // ties across the cut, so no member of that bin may sneak in.
            let last = GpuLight { pos: [0.1, 4., 0.], kind: 2, ..rows[0] };
            rows.fill(GpuLight {
                pos: [0., 4., 0.], intensity: 1., kind: if n == 513 { 5 } else { 2 }, ..last
            });
            rows[n - 1] = last;
        }
        for flip in [false, true] {
            if flip { rows.reverse(); }
            let u = RestirUniform {
                cur_vp: glam::Mat4::IDENTITY.to_cols_array_2d(), prev_vp: glam::Mat4::IDENTITY.to_cols_array_2d(),
                cam_pos_valid: [0.,4.,0.,0.], size: [7,3,n as u32,6],
                params: [23,M_INIT,MAX_TEMPORAL_M,0],
                tuning: [SPATIAL_RADIUS_PX,DEPTH_REL_TOL,NORMAL_DOT_MIN,NORMAL_BIAS_M],
            };
            let uniform = init(bytemuck::bytes_of(&u), wgpu::BufferUsages::UNIFORM);
            let lights = init(bytemuck::cast_slice(&rows), wgpu::BufferUsages::STORAGE);
            let bind = |pipe: &wgpu::ComputePipeline, index, entries: &[wgpu::BindGroupEntry<'_>]| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None, layout: &pipe.get_bind_group_layout(index), entries,
                })
            };
            let frame = [be(0, uniform.as_entire_binding()), be(5, permutation.as_entire_binding())];
            let rank_groups = [bind(&order, 0, &[be(16, lights.as_entire_binding())]), bind(&order, 1, &frame)];
            let fixture = buf(TILE_BYTES, usage);
            let replay = init(bytemuck::cast_slice(&expected_tile(n, rejected)), usage);
            let result_group = |tile: &wgpu::Buffer| bind(&initial, 2, &[
                be(2, res.as_entire_binding()), be(5, wgpu::BindingResource::TextureView(&surf)),
                be(8, tile.as_entire_binding()),
            ]);
            let init_groups = [
                bind(&initial, 0, &[be(1, clear.as_binding()), be(16, lights.as_entire_binding())]),
                bind(&initial, 1, &frame),
            ];
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&order);
                for (i, bg) in rank_groups.iter().enumerate() { pass.set_bind_group(i as u32, bg, &[]); }
                pass.dispatch_workgroups(16,1,1);
            }
            let offset = refs.len() as u64 * STEP;
            for (i, input) in [&fixture, &replay].into_iter().enumerate() {
                let output = result_group(input);
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&initial);
                for (i, bg) in init_groups.iter().enumerate() { pass.set_bind_group(i as u32, bg, &[]); }
                pass.set_bind_group(2, &output, &[]);
                pass.dispatch_workgroups(1,1,1);
                drop(pass);
                enc.copy_buffer_to_buffer(&res, 0, &dst, offset + ORDER_BYTES + i as u64 * BYTES, BYTES);
            }
            enc.copy_buffer_to_buffer(&permutation, 0, &dst, offset, ORDER_BYTES);
            enc.copy_buffer_to_buffer(&fixture, 0, &dst, offset + ORDER_BYTES + 2 * BYTES, TILE_BYTES);
            refs.push(reference(&rows, n));
        }
    }
    ctx.queue.submit([enc.finish()]);
    let bytes = crate::read_mapped(&ctx, &dst).unwrap();
    for (case, &(n, rejected)) in cases.iter().enumerate() {
        let [a,b] = [0,1].map(|side| {
            let row = case*2+side;
            let start = row * STEP as usize;
            let end = start + ORDER_BYTES as usize;
            assert_eq!(&bytes[start..start+n*4], bytemuck::cast_slice::<u32,u8>(&refs[row]), "rank for n={n}");
            let replay = end + BYTES as usize;
            let tile = replay + BYTES as usize;
            let actual = &bytes[tile+4..tile+TILE_BYTES as usize];
            assert_eq!(actual, bytemuck::cast_slice::<u32,u8>(&expected_tile(n, rejected)[1..]),
                       "tile for n={n}, side={side}");
            assert_eq!(bytes[end..replay], bytes[replay..tile], "reference draw for n={n}, side={side}");
            bytemuck::pod_read_unaligned::<[DiReservoir;PX]>(&bytes[end..replay])
        });
        assert_eq!(a,b,"raw gather permutation changed canonical proposal at n={n}");
        if n == 0 || rejected {
            assert!(a.iter().all(|r| r.light_idx == INVALID_LIGHT && r.w == 0.));
        } else {
            assert!(a.iter().all(|r| r.light_idx < n as u32 && r.w > 0. && r.w.is_finite() && r.p_hat > 0.));
            if n == 513 || n == 1023 {
                assert!(a.iter().all(|r| r.light_idx == n as u32 - 1), "wrong tile support for n={n}");
            }
            if n == 64 {
                assert!(a.iter().any(|r| r.light_idx != a[0].light_idx), "per-pixel proposals froze");
            }
        }
    }
}

#[test]
#[ignore = "explicit local ray-query GPU fixture"]
fn ordered_proposals_temporal_rejects_changed_or_retired_rank_gpu() {
    check_temporal_identity(true);
}

#[test]
#[ignore = "explicit local ray-query GPU fixture"]
fn raw_slot_temporal_rejects_changed_or_retired_light_gpu() {
    check_temporal_identity(false);
}

fn check_temporal_identity(ordered: bool) {
    let ctx = crate::rt_scene::test_context().expect("a ray-query GPU adapter is required");
    let d = &ctx.device;
    let init = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents, usage,
    });
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("light identity fixture"), source: wgpu::ShaderSource::Wgsl(history_scene(ordered).into()),
    });
    // This fixture runs the actual rank and temporal entry points. It
    // supplies an unambiguous prior reservoir and known same-surface
    // G-buffer values; no TLAS is required by either entry point.
    let [rank, temporal] = ["restir_order", "restir_temporal"].map(|name| {
        d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name), layout: None, module: &module, entry_point: Some(name),
            compilation_options: Default::default(), cache: None,
        })
    });
    let surf = d.create_texture_with_data(
        &ctx.queue,
        &wgpu::TextureDescriptor {
            label: None, size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: SURF_FORMAT, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&[0f32, 1., 0., 4.]),
    ).create_view(&Default::default());
    const RES: u64 = std::mem::size_of::<DiReservoir>() as u64;
    const STEP: u64 = RES + 12;
    let buf = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage, mapped_at_creation: false,
    });
    let storage = wgpu::BufferUsages::STORAGE;
    let rw = storage | wgpu::BufferUsages::COPY_SRC;
    let order = buf(ORDER_BUFFER_BYTES, rw);
    let merged = buf(RES, rw);
    let a = GpuLight {
        intensity: 32., pos: [0.,4.,0.], range: 20., color: [1.,0.5,0.25],
        dir: [0.,-1.,0.], cos_inner: 0.8, cos_outer: 0.2, ..Default::default()
    };
    let b = GpuLight { intensity: 64., ..a };
    let c = GpuLight { intensity: 48., ..a };
    let moving = GpuLight { pos: [0.,4.25,0.], ..c };
    let canonical = vec![
        ("fresh history", vec![a,b], false, 0u32, a, false),
        ("identical payloads, reordered upload", vec![b,a], true, 0, a, true),
        ("only unused padding changed", vec![GpuLight { pad: 1., ..a }, b], true, 0, a, true),
        ("co-located emitter changed", vec![b,c], true, 0, a, false),
        ("unchanged after replacement", vec![c,b], true, 0, c, true),
        ("rank 1 retired", vec![c], true, 1, b, false),
        ("other rank remains continuous after shrink", vec![c], true, 0, c, true),
        ("rank 1 reappears after retirement", vec![b,c], true, 1, b, false),
        ("rank 1 continuous again", vec![c,b], true, 1, b, true),
        ("all ranks retired", vec![], true, 0, c, false),
        ("identical payload reappears after empty frame", vec![c], true, 0, c, false),
        ("continuous after empty frame", vec![c], true, 0, c, true),
        ("moving emitter inside prior 1.5 m guard", vec![moving], true, 0, c, false),
        ("history reset with identical payload", vec![moving], false, 0, moving, false),
        ("continuous after reset", vec![moving], true, 0, moving, true),
    ];
    let cases = if ordered { canonical } else {
        let blue = GpuLight { color: [0.1, 0.25, 1.], ..c };
        let wider = GpuLight { size: 0.8, ..blue };
        let shorter = GpuLight { range: 16., ..wider };
        let turned = GpuLight { cos_outer: 0.45, ..shorter };
        let close = GpuLight { pos: [0., 4.25, 0.], ..turned };
        let fast = GpuLight { pos: [0., 10., 0.], ..close };
        let dark = GpuLight { intensity: 0., ..fast };
        vec![
            ("cold raw history", vec![b,a], false, 0, b, false),
            ("stable unsorted slot", vec![b,a], true, 0, b, true),
            ("same lights swapped slots", vec![a,b], true, 0, b, false),
            ("unrelated shadow pad changed", vec![GpuLight { pad: 1., ..a }, b], true, 0, a, true),
            ("co-located replacement", vec![c,b], true, 0, a, false),
            ("colour changed", vec![blue,b], true, 0, c, false),
            ("radius changed", vec![wider,b], true, 0, blue, false),
            ("range changed", vec![shorter,b], true, 0, wider, false),
            ("cone changed", vec![turned,b], true, 0, shorter, false),
            ("motion inside old tolerance", vec![close,b], true, 0, turned, false),
            ("fast motion", vec![fast,b], true, 0, close, false),
            ("moved light steady", vec![fast,b], true, 0, fast, true),
            ("slot retired", vec![fast], true, 1, b, false),
            ("same slot returns", vec![fast,b], true, 1, b, false),
            ("same slot stable", vec![fast,b], true, 1, b, true),
            ("power off", vec![dark,b], true, 0, fast, false),
            ("power on", vec![fast,b], true, 0, dark, false),
            ("all slots removed", vec![], true, 0, fast, false),
            ("restored after empty frame", vec![fast], true, 0, fast, false),
            ("continued after restore", vec![fast], true, 0, fast, true),
            ("invalidated view", vec![fast], false, 0, fast, false),
        ]
    };
    // Keep a nonempty current result through these stale-history cases.
    // The temporal output must equal all eight input words.
    let fresh = |label: &str| match label {
        "co-located replacement" | "colour changed" | "radius changed" | "fast motion" => DiReservoir {
            light_idx: 0, weight_sum: 0.75, m: 1, w: 1.5, p_hat: 0.5,
            light_pos_x: 0., light_pos_y: if label == "fast motion" { 10. } else { 4. }, light_pos_z: 0.,
        },
        _ => DiReservoir::default(),
    };
    let dst = buf(STEP * cases.len() as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let bind = |pipe: &wgpu::ComputePipeline, index, entries: &[wgpu::BindGroupEntry<'_>]| {
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipe.get_bind_group_layout(index), entries,
        })
    };
    fn be(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource }
    }
    let mut enc = d.create_command_encoder(&Default::default());
    for (i, (label, rows, available, prev_rank, prev_light, _)) in cases.iter().enumerate() {
        let current = init(bytemuck::bytes_of(&fresh(label)), storage);
        let n = rows.len() as u32;
        // Preserve a valid binding when the active count is zero.
        let empty = [GpuLight::default()];
        let lights = init(bytemuck::cast_slice(if rows.is_empty() { &empty } else { rows.as_slice() }), storage);
        let u = RestirUniform {
            cur_vp: glam::Mat4::IDENTITY.to_cols_array_2d(),
            prev_vp: glam::Mat4::IDENTITY.to_cols_array_2d(),
            cam_pos_valid: [0.,4.,0., if *available { 1. } else { 0. }],
            size: [1,1,n,2], params: [i as u32, M_INIT, MAX_TEMPORAL_M, 0],
            tuning: [SPATIAL_RADIUS_PX, DEPTH_REL_TOL, NORMAL_DOT_MIN, NORMAL_BIAS_M],
        };
        let uniform = init(bytemuck::bytes_of(&u), wgpu::BufferUsages::UNIFORM);
        let history = DiReservoir {
            light_idx: *prev_rank, weight_sum: 4., m: 4, w: 1., p_hat: 1.,
            light_pos_x: prev_light.pos[0], light_pos_y: prev_light.pos[1], light_pos_z: prev_light.pos[2],
        };
        let previous = init(bytemuck::bytes_of(&history), storage);
        let frame = [be(0, uniform.as_entire_binding()), be(5, order.as_entire_binding())];
        let scene = [be(16, lights.as_entire_binding())];
        let groups_rank = [bind(&rank, 0, &scene), bind(&rank, 1, &frame)];
        let groups_temporal = [
            bind(&temporal, 0, &scene), bind(&temporal, 1, &frame),
            bind(&temporal, 2, &[
                be(0, current.as_entire_binding()), be(1, previous.as_entire_binding()),
                be(2, merged.as_entire_binding()), be(3, wgpu::BindingResource::TextureView(&surf)),
                be(4, wgpu::BindingResource::TextureView(&surf)),
            ])
        ];
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&rank);
            for (j, bg) in groups_rank.iter().enumerate() { pass.set_bind_group(j as u32, bg, &[]); }
            pass.dispatch_workgroups(16, 1, 1);
            pass.set_pipeline(&temporal);
            for (j, bg) in groups_temporal.iter().enumerate() { pass.set_bind_group(j as u32, bg, &[]); }
            pass.dispatch_workgroups(1, 1, 1);
        }
        let offset = i as u64 * STEP;
        enc.copy_buffer_to_buffer(&merged, 0, &dst, offset, RES);
        let flags = ORDER_BYTES + u64::from(*prev_rank) * ORDER_RANK_RECORD_BYTES + 15 * 4;
        enc.copy_buffer_to_buffer(&order, flags, &dst, offset + RES, 8);
        enc.copy_buffer_to_buffer(&order, u64::from(*prev_rank) * 4, &dst, offset + RES + 8, 4);
    }
    ctx.queue.submit([enc.finish()]);
    let bytes = crate::read_mapped(&ctx, &dst).unwrap();
    for (i, (label, rows, _, prev_rank, _, admitted)) in cases.iter().enumerate() {
        let start = i * STEP as usize;
        let pos = start + RES as usize;
        let flags: [u32; 2] = bytemuck::pod_read_unaligned(&bytes[pos..pos+8]);
        if !ordered && (*prev_rank as usize) < rows.len() {
            let slot: u32 = bytemuck::pod_read_unaligned(&bytes[pos+8..pos+12]);
            assert_eq!(slot, *prev_rank, "{label}: the raw upload order changed");
        }
        assert_eq!(flags, [u32::from((*prev_rank as usize) < rows.len()), u32::from(*admitted)], "{label}");
        let result: DiReservoir = bytemuck::pod_read_unaligned(&bytes[start..start+RES as usize]);
        if *admitted {
            assert_eq!(result.light_idx, *prev_rank, "{label}");
            assert_eq!(result.m, 4, "{label}");
            assert!(result.w > 0. && result.w.is_finite() && result.p_hat > 0., "{label}: {result:?}");
        } else if fresh(label).m != 0 {
            assert_eq!(result, fresh(label), "{label}: stale light altered fresh energy");
        } else {
            assert_eq!(result, DiReservoir::default(), "{label}");
        }
    }
    eprintln!("ordered={ordered}, {} temporal identity cases, {} admitted", cases.len(), cases.iter().filter(|c| c.5).count());
}
