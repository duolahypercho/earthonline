//! Static, opaque cohort only. The trace scene always contains the original
//! triangles. Compare it with the settled near cut, never a reduced far cut.
use super::{
    Camera, CityClasses, DEPTH_FORMAT, FORMAT, GpuContext, H, LookOptions, MaterialTable, Renderer,
    RendererInit, Vec3, W, cluster_geometry, context, read_mapped, wgpu,
};
use cluster_geometry::submission::{self, Key, Primitive};
use eo_render::{
    brdf::PbrFeatures,
    look::{self, ShaderFeatures},
    rigid_vegetation::source::{TREE_ID, VerifiedFig},
    rt_composite::GSlot,
    rt_scene,
};
use sha2::{Digest, Sha256};
use wgpu::util::DeviceExt;

struct RestoreTrace(bool, Vec<std::ops::Range<usize>>);

impl Drop for RestoreTrace {
    fn drop(&mut self) {
        rt_scene::set_traced_model_ranges(std::mem::take(&mut self.1));
        rt_scene::set_wanted(self.0);
    }
}

#[test]
#[ignore = "optional verified fig, ray queries and process-wide traced model ranges. Run alone with --test-threads=1"]
fn nanite_fig_near_cut_preserves_gbuffer_and_tlas() -> anyhow::Result<()> {
    let _restore = RestoreTrace(rt_scene::wanted(), rt_scene::traced_model_ranges());
    rt_scene::set_wanted(true);
    let Some(ctx) = context() else { return Ok(()) };
    if !ctx.ray_query
        || !ctx
            .device
            .features()
            .contains(wgpu::Features::PRIMITIVE_INDEX)
        || ctx.device.limits().max_storage_buffers_per_shader_stage < 11
        || !ctx
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
    {
        eprintln!(
            "SKIP fig trace: adapter lacks native ray queries or visibility raster capabilities"
        );
        return Ok(());
    }
    let Some(fig) = VerifiedFig::load()? else {
        eprintln!("SKIP fig trace: optional verified source unavailable");
        return Ok(());
    };
    let mut table = MaterialTable::new();
    table.gltf_materials = true;
    table.gltf_factors_only = false;
    let slots = fig.register(&mut table)?;
    let mut wood = fig.wood.prefix(3)?;
    assert_eq!((wood.vertices.len(), wood.indices.len() / 3), (6098, 7526));
    for (i, vertex) in wood.vertices.iter_mut().enumerate() {
        vertex.color = table.packed_gltf_uv(fig.wood.model(), i);
    }
    for (role, object) in wood.objects.iter_mut().enumerate() {
        assert_eq!(object.material as usize, role);
        assert_eq!(object.base_vertex, 0);
        object.material = slots[role];
        assert!(!slots[..role].contains(&object.material));
    }
    rt_scene::set_traced_models(0..wood.objects.len());
    let init = RendererInit {
        vertices: &wood.vertices,
        indices: wood.indices,
        objects: &wood.objects,
        extra_vertices: 0,
        extra_indices: 0,
        materials: &table.gpu,
        groups: &[],
        hlod_enter_m: 320.,
        hlod_exit_m: 380.,
        kit_layers: 0,
        kit_res: 1,
        color_format: FORMAT,
        sample_count: 1,
        multiplier: 1,
        debug_ids: false,
        blend_first_object: wood.objects.len() as u32,
    };
    let revision: [u8; 32] = Sha256::new()
        .chain_update(bytemuck::cast_slice::<_, u8>(init.vertices))
        .chain_update(bytemuck::cast_slice::<_, u8>(init.indices))
        .finalize()
        .into();
    let parts: Vec<_> = wood
        .object_ids
        .iter()
        .map(|&id| Primitive {
            key: Key {
                source: "ficus-microcarpa/v1".into(),
                object: u64::from(TREE_ID),
                part: id,
            },
            revision,
            scene_id: id,
            original_material: fig.wood.model().parts[id as usize].material,
            resolved_material: init.objects[id as usize].material,
            rigid: true,
        })
        .collect();
    let (batch, mesh) = submission::validate_and_cook(
        init.vertices,
        init.indices,
        init.objects,
        &table,
        &parts,
        None,
        true,
    )?;
    assert_eq!(batch.uv0_objects, wood.object_ids);
    assert!(mesh.page_report.nanite_groups && mesh.page_report.applied);
    assert_eq!(mesh.object_ids, wood.object_ids);
    let lo = init
        .vertices
        .iter()
        .map(|v| Vec3::from(v.pos))
        .reduce(Vec3::min)
        .unwrap();
    let hi = init
        .vertices
        .iter()
        .map(|v| Vec3::from(v.pos))
        .reduce(Vec3::max)
        .unwrap();
    let mut eye = (lo + hi) * 0.5;
    eye.z = hi.z + (hi - lo).max_element() * 0.83;
    let cam = Camera::new(eye, 0., 0., W as f32 / H as f32);
    let mut features = ShaderFeatures::NONE;
    features.rt_gi = true;
    features.pbr = PbrFeatures(PbrFeatures::GLTF);
    look::with_shader_features(features, || -> anyhow::Result<()> {
        let mut reference: Option<(Vec<u32>, Vec<u32>)> = None;
        for (label, geometry) in [("ordinary", None), ("Nanite", Some(mesh))] {
            let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let enabled = geometry.is_some();
            let mut renderer = CityClasses::with(true, || {
                Renderer::from_init_with_maps(
                    &ctx,
                    &init,
                    None,
                    None,
                    geometry,
                    Some(&table.gltf_maps),
                )
            })?;
            assert_eq!(renderer.cluster_draw.is_some(), enabled);
            renderer.set_keep_depth(true);
            renderer.look.set_options(
                &ctx.device,
                LookOptions {
                    ao: false,
                    shadows: false,
                    pbr: features.pbr,
                    lighting: look::LightingOptions {
                        rt_gi: true,
                        ..look::LightingOptions::OFF
                    },
                    ..renderer.look.options
                },
            );
            renderer.look.set_time_of_day(14.);
            renderer.set_occlusion(false);
            let (depth, normals, ids) = render(&ctx, &renderer, &cam)?;
            if let Some((z, n)) = &reference {
                for i in 0..depth.len() {
                    assert_eq!(depth[i], z[i], "depth at pixel {i}");
                    assert_eq!(normals[i], n[i], "packed normal/eligibility at pixel {i}");
                }
            }
            let mut per_object = [0usize; 3];
            let mut covered = 0;
            for (i, (&z, &n)) in depth.iter().zip(&normals).enumerate() {
                let z = f32::from_bits(z);
                assert!((0.0..=1.0).contains(&z));
                if z == 0. {
                    assert_eq!(n >> 30, 0, "background eligibility at {i}");
                    if let Some(ids) = &ids {
                        assert_eq!(ids[i], [u32::MAX; 2]);
                    }
                    continue;
                }
                covered += 1;
                assert_eq!(n >> 30, 2, "opaque coverage at {i}");
                let normal = Vec3::from(
                    [0, 10, 20].map(|shift| ((n >> shift) & 1023u32) as f32 * (2.0 / 1023.) - 1.),
                );
                assert!(
                    (normal.length() - 1.).abs() < 0.003,
                    "normal {normal:?} at {i}"
                );
                if let Some(ids) = &ids {
                    let [role, material] = ids[i];
                    assert_eq!(material, init.objects[role as usize].material, "pixel {i}");
                    per_object[role as usize] += 1;
                }
            }
            assert!(covered > 1_000);
            if enabled {
                assert!(per_object.iter().all(|&n| n > 0));
            }
            let scene = renderer.rt_scene().expect("trace scene");
            let stats = scene.stats();
            assert!(scene.live() && stats.tlas_builds > 0 && stats.instances > 0);
            assert_eq!(stats.instance_triangles, (init.indices.len() / 3) as u64);
            assert!(renderer.look.options.z_stabilize);
            let temporal = renderer.look.sky.jitter();
            let rendered_cam = Camera {
                jitter: [cam.jitter[0] + temporal[0], cam.jitter[1] + temporal[1]],
                ..cam
            };
            let (vp, eye, _, _) = renderer.look.current_camera().expect("last frame camera");
            assert_eq!((vp, eye), (rendered_cam.view_proj(), cam.eye));
            let probes = probes(&init, &rendered_cam, &depth, ids.as_deref());
            query(&ctx, scene, cam.eye, &probes)?;
            if let Some(error) = pollster::block_on(scope.pop()) {
                panic!("{label}: {error}");
            }
            eprintln!(
                "{label}: {covered} covered samples, {} TLAS triangles, {} checked source hits, one miss",
                stats.instance_triangles,
                probes.len() - 1
            );
            if !enabled {
                reference = Some((depth, normals));
            }
        }
        Ok(())
    })
}

type Frame = (Vec<u32>, Vec<u32>, Option<Vec<[u32; 2]>>);

fn render(ctx: &GpuContext, r: &Renderer, cam: &Camera) -> anyhow::Result<Frame> {
    let d = &ctx.device;
    let size = wgpu::Extent3d {
        width: W,
        height: H,
        depth_or_array_layers: 1,
    };
    let target = |format| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
    };
    let color = target(FORMAT);
    let depth = target(DEPTH_FORMAT);
    for frame in 0..12 {
        r.update(&ctx.queue, cam);
        if frame == 0 {
            assert!((0..8).any(|_| r.rt_prepare()));
        }
        let mut enc = d.create_command_encoder(&Default::default());
        r.encode(&mut enc, &color, None, &depth, None);
        ctx.queue.submit(r.finish_frame(enc));
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }
    let visibility = r.cluster_draw.as_ref().map(|c| {
        c.take_feedback(&ctx.queue);
        let s = c.stats();
        assert_eq!(s.submitted_serial, s.consumed_serial);
        assert!(s.nanite.candidates > 0 && s.nanite.shading_triangles > 0);
        assert_eq!(s.nanite.fallback, None);
        assert_eq!((s.nanite.overflow, s.missing_pages, s.fallback), (0, 0, 0));
        assert_eq!(
            s.triangles, s.source_triangles,
            "fixture needs the same near cut as the trace scene"
        );
        c.visibility().expect("Nanite visibility")
    });
    let normal = r
        .rt_composite()
        .unwrap()
        .view(GSlot::N)
        .expect("normal attachment");
    assert_eq!(normal.texture().format(), wgpu::TextureFormat::Rgb10a2Unorm);
    let bytes = u64::from(W * H * 4);
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes * if visibility.is_some() { 4 } else { 2 },
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    let mut copy = |t: &wgpu::Texture, offset, bpp| {
        assert_eq!(t.size(), size);
        enc.copy_texture_to_buffer(
            t.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(W * bpp),
                    rows_per_image: Some(H),
                },
            },
            size,
        )
    };
    copy(r.scene_depth(&depth).texture(), 0, 4);
    copy(normal.texture(), bytes, 4);
    if let Some(v) = &visibility {
        copy(&v.ids, 2 * bytes, 8);
    }
    ctx.queue.submit([enc.finish()]);
    let raw = read_mapped(ctx, &read)?;
    let (z, rest) = raw.split_at(bytes as usize);
    let (n, ids) = rest.split_at(bytes as usize);
    Ok((
        bytemuck::pod_collect_to_vec(z),
        bytemuck::pod_collect_to_vec(n),
        visibility.map(|_| bytemuck::pod_collect_to_vec(ids)),
    ))
}

struct Probe {
    dir: [f32; 4],
    pixel: usize,
    // Source index offset, material, object kind, first index, vertex IDs.
    source: [u32; 7],
    distance: f32,
}

// draw.wgsl assigns rigid opaque models rank 5 and a stable slot in 1..=31.
// Undo only look_common.wgsl::zstab_project's clip.z scale for the metric
// ray check. At the fig's 8 m near bound even the smallest bias exceeds 1 mm.
// The depth comparison between ordinary and Nanite still uses raw D32 bits.
fn model_depth_scale(o: &eo_render::scene::GpuObject) -> f32 {
    let kind = o.kind & 255;
    assert_eq!(kind, eo_render::scene::ObjectKind::Model as u32);
    assert_eq!(o.kind & 256, 0);
    let [a, b, c] =
        [0, 1, 2].map(|i| ((o.min[i] + o.max[i]) * 50.).round_ties_even() as i32 as u32);
    let mut hash = a.wrapping_mul(73_856_093)
        ^ b.wrapping_mul(19_349_663)
        ^ c.wrapping_mul(83_492_791)
        ^ ((o.material << 8) ^ kind).wrapping_mul(2_654_435_761);
    for _ in 0..2 {
        hash = (hash ^ (hash >> 16)).wrapping_mul(0x045d_9f3b);
    }
    let slot = 1 + ((hash ^ (hash >> 16)) % 31);
    1.0 - (3.0 * 4.5e-5 + slot as f32 * 1.2e-6)
}

// Independent two-sided CPU ray oracle against the original index ranges.
// Ignore edge samples where raster fill and ray ownership can legitimately differ.
fn probes(
    init: &RendererInit<'_>,
    cam: &Camera,
    depth: &[u32],
    ids: Option<&[[u32; 2]]>,
) -> Vec<Probe> {
    let inv = cam.view_proj_rel().inverse();
    let scales: Vec<_> = init.objects.iter().map(model_depth_scale).collect();
    let mut interiors = [0; 3];
    let mut min_error = [f32::INFINITY; 3];
    let mut result = Vec::new();
    let mut hits = [0; 3];
    assert!(depth.len().is_power_of_two());
    for step in 0..depth.len().min(8192) {
        // Odd stride permutes this power-of-two viewport.
        let i = step * 9973 % depth.len();
        let z = f32::from_bits(depth[i]);
        if z == 0. {
            continue;
        }
        let x = (i as u32 % W) as f32 + 0.5;
        let y = (i as u32 / W) as f32 + 0.5;
        // Reversed-Z near plane is 1. Construct an independent ray through
        // the pixel centre before using readback depth or object identity.
        let ndc = Vec3::new(2. * x / W as f32 - 1., 1. - 2. * y / H as f32, 1.);
        let dir = inv.project_point3(ndc).normalize();
        let mut best = f32::INFINITY;
        let mut nearest = None;
        for (at, tri) in init.indices.chunks_exact(3).enumerate() {
            let [a, b, c] = [0, 1, 2].map(|j| Vec3::from(init.vertices[tri[j] as usize].pos));
            let e1 = b - a;
            let e2 = c - a;
            let p = dir.cross(e2);
            let det = e1.dot(p);
            if det.abs() < 1e-10 {
                continue;
            }
            let s = cam.eye - a;
            let u = s.dot(p) / det;
            if !(0.0..=1.).contains(&u) {
                continue;
            }
            let q = s.cross(e1);
            let v = dir.dot(q) / det;
            if v < 0. || u + v > 1. {
                continue;
            }
            let t = e2.dot(q) / det;
            if t > 0. && t < best {
                best = t;
                nearest = Some((at as u32 * 3, tri, u.min(v).min(1. - u - v)));
            }
        }
        let Some((at, tri, margin)) = nearest else {
            continue;
        };
        if margin < 0.1 {
            continue;
        }
        let (role, o) = init
            .objects
            .iter()
            .enumerate()
            .find(|(_, o)| (o.first_index..o.first_index + o.index_count).contains(&at))
            .unwrap();
        let target = inv.project_point3(Vec3::new(ndc.x, ndc.y, z / scales[role]));
        let error = (best - target.length()).abs();
        interiors[role] += 1;
        min_error[role] = min_error[role].min(error);
        if !error.is_finite() || error > 0.001 || hits[role] >= 4 {
            continue;
        }
        if let Some(ids) = ids {
            assert_eq!(ids[i], [role as u32, o.material], "raster owner at {i}");
        }
        result.push(Probe {
            dir: dir.extend(0.).to_array(),
            pixel: i,
            source: [
                at,
                o.material,
                o.kind & 255,
                o.first_index,
                tri[0],
                tri[1],
                tri[2],
            ],
            distance: best,
        });
        hits[role] += 1;
        if hits == [4; 3] {
            break;
        }
    }
    assert_eq!(
        hits, [4; 3],
        "need visible interiors of trunk, branch and twig; found {interiors:?}, closest depth errors in m {min_error:?}, scales {scales:?}, jitter {:?}",
        cam.jitter
    );
    result.push(Probe {
        dir: (-cam.forward()).extend(0.).to_array(),
        pixel: usize::MAX,
        source: [u32::MAX; 7],
        distance: 0.,
    });
    result
}

// Read the same BLAS geometry and original index arena as production rays.
// IDs alone cannot tell a stale trace arena from the current selected surface.
const TRACE: &str = r#"
@group(1) @binding(0) var<storage, read> fig_rays: array<vec4f>;
@group(1) @binding(1) var<storage, read_write> fig_hits: array<vec4u>;
@compute @workgroup_size(1)
fn probe_fig(@builtin(global_invocation_id) gid: vec3u) {
    let j = gid.x * 2u;
    var q: ray_query;
    rayQueryInitialize(&q, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE,
        0.001, 1000., fig_rays[0].xyz, fig_rays[1u + gid.x].xyz));
    while (rayQueryProceed(&q)) {}
    let h = rayQueryGetCommittedIntersection(&q);
    if (h.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
        let g = rt_geos[h.instance_custom_data + h.geometry_index];
        let at = g.first_index + 3u * h.primitive_index;
        fig_hits[j] = vec4u(at, g.material, g.kind & 255u, g.first_index);
        fig_hits[j+1u] = vec4u(vec3u(g.base_vertex) + vec3u(rt_idx[at], rt_idx[at+1u], rt_idx[at+2u]), bitcast<u32>(h.t));
    } else {
        fig_hits[j] = vec4u(0xffffffffu);
        fig_hits[j+1u] = vec4u(vec3u(0xffffffffu), 0u);
    }
}
"#;

fn query(
    ctx: &GpuContext,
    scene: &rt_scene::RtScene,
    eye: Vec3,
    probes: &[Probe],
) -> anyhow::Result<()> {
    let d = &ctx.device;
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fig registration"),
        source: wgpu::ShaderSource::Wgsl(rt_scene::module_source(TRACE).into()),
    });
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[0, 1].map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: binding == 0,
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }),
    });
    let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("probe_fig"),
        compilation_options: Default::default(),
        cache: None,
    });
    let rays: Vec<[f32; 4]> = std::iter::once(eye.extend(1.).to_array())
        .chain(probes.iter().map(|p| p.dir))
        .collect();
    let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&rays),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = probes.len() as u64 * 32;
    let buffer = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, scene.bind_group(), &[]);
        pass.set_bind_group(1, &group, &[]);
        pass.dispatch_workgroups(probes.len() as u32, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    ctx.queue.submit([enc.finish()]);
    let hits: Vec<[u32; 8]> = bytemuck::pod_collect_to_vec(&read_mapped(ctx, &read)?);
    assert_eq!(hits.len(), probes.len());
    for (p, hit) in probes.iter().zip(hits) {
        assert_eq!(&hit[..7], &p.source, "TLAS source at pixel {}", p.pixel);
        let t = f32::from_bits(hit[7]);
        assert!(
            (t - p.distance).abs() < 0.001,
            "pixel {}: TLAS {t} vs CPU {}",
            p.pixel,
            p.distance
        );
    }
    Ok(())
}
