//! Compare a single six-instance raster draw against the active first-hit
//! pipeline. Both paths cover the same six pages, including empty margins.
//! This fixture exercises opaque paint and building glazing, without changing
//! capture policy for cutouts, deformed geometry or the other material paths.
use super::super::{self as atlas, RES, SIDES};
use crate::cluster_geometry::{cook_nanite_cached, shared::faces};
use crate::look::{self, ShaderFeatures};
use crate::rt_gi::lumen::speed::gpu::waves::read_buffer;
use crate::rt_scene::{RtGeom, RtKey, RtScene, RtSceneInit};
use crate::scene::{GpuObject, ObjectKind, Vertex};
use glam::Vec3;
use wgpu::util::DeviceExt;
use wgpu::{BufferUsages as B, TextureUsages as T};

/// Six two-layer panels. The smaller, brighter foreground panels force
/// the depth test to choose a different material in the center of each page.
fn panels() -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = vec![];
    let mut indices = vec![];
    const N: u32 = 10;
    for view in 0..SIDES {
        let axis = view as usize / 2;
        let side = if view % 2 == 0 { -1. } else { 1. };
        for (width, z, shade) in [(0.5, 2., 190u32), (1.5, 1.75, 52)] {
            let base = vertices.len() as u32;
            for y in 0..=N {
                for x in 0..=N {
                    let mut pos = [0.; 3];
                    pos[axis] = side * z;
                    pos[(axis + 1) % 3] = width * (2. * x as f32 / N as f32 - 1.);
                    pos[(axis + 2) % 3] = width * (2. * y as f32 / N as f32 - 1.);
                    let normal = (if side > 0. { 127 } else { 129 }) << (8 * axis);
                    let color = shade | ((45 + view * 25) << 8) | ((192 - view * 12) << 16);
                    vertices.push(Vertex { pos, normal, color });
                    if x < N && y < N {
                        let a = base + y * (N + 1) + x;
                        let b = a + N + 1;
                        let mut quad = [a, a + 1, b + 1, a, b + 1, b];
                        if side < 0. {
                            quad.reverse();
                        }
                        indices.extend(quad);
                    }
                }
            }
        }
    }
    (vertices, indices)
}

// One row of six 16 x 16 pages. Atlas Y increases in the same direction
// as ray-origin Y, hence the reflection in clip space. Use the native
// tower material at the rasterized point to mark rejected window pixels.
const RASTER: &str = r#"
struct Output {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(flat) colour: u32,
    @location(1) @interpolate(flat) normal: vec3f,
    @location(2) world: vec3f,
}
@vertex fn project(@location(0) position: vec3f, @location(1) colour: u32,
    @builtin(instance_index) page: u32) -> Output {
    let p = position * .5;
    let axis = page / 2u;
    let local = vec3f(p[(axis+1u)%3u], p[(axis+2u)%3u], p[axis]);
    let sign_z = select(-1.,1.,(page&1u)!=0u);
    let x = (local.x + 1. + 2.*f32(page))/6. - 1.;
    var normal = vec3f(0.);
    normal[axis] = sign_z;
    return Output(vec4f(x,-local.y,(1.-sign_z*local.z)*.5,1.),colour,normal,position);
}
@fragment fn shade(pixel: Output) -> @location(0) vec4f {
    let c = unpack4x8unorm(pixel.colour).rgb;
    let linear = select(pow((c+.055)/1.055,vec3f(2.4)), c/12.92, c<=vec3f(.04045));
    let base = min(linear,vec3f(.95));
    if (BUILDING) {
        let surface = rt_tower_facade(base,pixel.world,pixel.normal,.01+4.*pixel.clip.z,false);
        // A pane is the first hit but never a diffuse receiver. Retain
        // its depth test so geometry behind it cannot leak into the page.
        return vec4f(surface.rgb,select(pixel.clip.z,-2.,surface.a>.35));
    }
    return vec4f(base,pixel.clip.z);
}"#;

#[test]
fn lumen_nanite_multiview_cards_match_first_hits_gpu() {
    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let features = ShaderFeatures {
        rt_gi: true,
        surface_lighting: true,
        ..ShaderFeatures::NONE
    };
    look::with_shader_features(features, || {
        atlas::with_lumen_surface_cache(true, || {
            atlas::radiosity::with_lumen_radiosity(false, || {
                compare(&ctx, ObjectKind::StreetPaint);
                compare(&ctx, ObjectKind::Building);
                // Ordinary play uses local BLAS origins and permits in-place
                // refits. Idle instances still need cold multiview capture,
                // warm page reuse and immediate retirement on replacement.
                crate::rt_scene::local::with(true, || {
                    crate::rt_scene::moved::with(true, || {
                        crate::rt_scene::lumen_evidence::far::observing(|| compare(&ctx, ObjectKind::Building))
                    })
                });
            })
        })
    });
}

fn compare(ctx: &crate::GpuContext, kind: ObjectKind) {
    let building = matches!(kind, ObjectKind::Building);
    let (vertices, indices) = panels();
    let object = GpuObject::new(kind, [-2.; 3], [2.; 3], 0, indices.len() as u32, 0);
    let mesh = cook_nanite_cached(&vertices, &indices, &[object], &[0], None, &[]).unwrap();
    assert!(mesh.shared && mesh.page_report.applied && mesh.page_report.nanite_lod);
    let leaves: Vec<_> = mesh.clusters.iter().filter(|c| c.children == 0).collect();
    assert!(leaves.len() > 1);
    let mut leaf_stream = Vec::with_capacity(indices.len());
    let mut seen = vec![false; indices.len() / 3];
    for leaf in &leaves {
        for &offset in faces(&mesh, leaf) {
            let i = offset as usize;
            assert_eq!(i % 3, 0);
            assert!(!std::mem::replace(&mut seen[i / 3], true));
            leaf_stream.extend_from_slice(&indices[i..i + 3]);
        }
    }
    assert!(seen.iter().all(|&v| v));

    let (d, q) = (&ctx.device, &ctx.queue);
    let upload = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    // Reserve a separate, off-centre blocker just in front of the wide
    // positive-X panel. It is not submitted until the mixed coverage case.
    let mut arena = vertices.clone();
    let mut elements = indices.clone();
    let blocker = RtGeom {
        base_vertex: arena.len() as u32,
        first_index: elements.len() as u32,
        vertex_count: 4,
        index_count: 6,
        kind: kind as u32,
        material: 0,
    };
    let lo = Vec3::new(1.9, 0.64, 0.1);
    let hi = Vec3::new(1.9, 1.14, 0.54);
    for (y, z) in [(lo.y, lo.z), (hi.y, lo.z), (hi.y, hi.z), (lo.y, hi.z)] {
        arena.push(Vertex { pos: [lo.x, y, z], normal: 127, color: 0x123456 });
    }
    elements.extend([0, 1, 2, 0, 2, 3]);
    let vb = upload(
        bytemuck::cast_slice(&arena),
        B::STORAGE | B::BLAS_INPUT | B::VERTEX,
    );
    let ib = upload(bytemuck::cast_slice(&elements), B::STORAGE | B::BLAS_INPUT);
    let leaf_indices = upload(bytemuck::cast_slice(&leaf_stream), B::INDEX);
    let mut uniform = vec![0f32; look::LOOK_UNIFORM_BYTES / 4];
    uniform[2] = 1.;
    uniform[4..8].copy_from_slice(&[1., 1.5, 2., 1.]);
    let look = upload(bytemuck::cast_slice(&uniform), B::UNIFORM);
    let mut material = [0f32; 64];
    material[..4].fill(0.8);
    let mat = upload(bytemuck::cast_slice(&material), B::STORAGE);
    let mut scene = RtScene::new(
        d,
        q,
        RtSceneInit {
            vertex_buf: &vb,
            index_buf: &ib,
            material_buf: &mat,
            look_buf: &look,
            kit_albedo_view: None,
            kit_orm_view: None,
            kit_normal_view: None,
            kit_layers: 1,
        },
    );
    let cell = (
        RtKey::Cell(0, 0),
        vec![RtGeom {
            base_vertex: 0,
            first_index: 0,
            vertex_count: vertices.len() as u32,
            index_count: indices.len() as u32,
            material: 0,
            kind: kind as u32,
        }],
        Vec3::splat(-2.),
        Vec3::splat(2.),
    );

    scene.add(cell.0, cell.1.clone(), cell.2, cell.3);
    let mut enc = d.create_command_encoder(&Default::default());
    scene.update(&mut enc, Vec3::ZERO);
    scene.refresh_lumen_surface_cache(&mut enc, None);
    let rays = read_pages(d, &mut enc, &scene);
    let raster = raster_pages(
        d,
        &mut enc,
        &vb,
        &leaf_indices,
        leaf_stream.len() as u32,
        building,
    );
    q.submit([enc.finish()]);
    let count = &scene.lumen_surface_cache_stats()["lifecycle"]["visibility"]["recaptured_pages"];
    assert_eq!(count, SIDES);
    fn values(ctx: &crate::GpuContext, buffer: &wgpu::Buffer) -> Vec<[f32; 4]> {
        bytemuck::pod_collect_to_vec(&read_buffer(ctx, buffer))
    }
    let (ray, raster) = (values(ctx, &rays), values(ctx, &raster));
    assert_eq!(ray.len(), (RES * RES * SIDES) as usize);
    assert_eq!(ray.len(), raster.len());
    // Exercise the runtime source handoff with identical BLAS, materials,
    // page budget and observers. A hot frame must not redraw the six views.
    let mut export = crate::rt_scene::nanite::Sources::default();
    let mut scratch = Vec::new();
    let _ = crate::cluster_geometry::shared::views::collect(
        &mesh,
        &[object],
        false,
        |id, obj, group| {
            export
                .add(id, obj, group, &indices, &[], &mut scratch)
                .unwrap();
        },
    );
    scene.register_nanite_cards(Some(&export), &[object], std::slice::from_ref(&cell));
    scene.invalidate_lumen_surface_cache();
    let counters = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: atlas::COUNTER_BYTES,
        usage: B::COPY_SRC | B::COPY_DST,
        mapped_at_creation: false,
    });
    fn assert_same(phase: &str, reference: &[[f32; 4]], actual: &[[f32; 4]]) {
        assert_eq!(reference.len(), actual.len());
        for (i, (a, b)) in reference.iter().zip(actual).enumerate() {
            assert_eq!(a[3] >= 0., b[3] >= 0., "{phase} coverage {i}");
            assert!((a[3] - b[3]).abs() < 1e-5, "{phase} depth {i} {a:?} {b:?}");
            for k in 0..3 {
                assert!(
                    (a[k] - b[k]).abs() < 0.001,
                    "{phase} material {i} {a:?} {b:?}"
                );
            }
        }
    }
    let mut cold_raster = [0; 2];
    for phase in ["cold", "warm", "replaced"] {
        if phase == "replaced" {
            scene.add(cell.0, cell.1.clone(), cell.2, cell.3);
        }
        let mut enc = d.create_command_encoder(&Default::default());
        scene.update(&mut enc, Vec3::ZERO);
        scene.observe_lumen_surface_cache(&mut enc);
        assert!(scene.lumen_surface_cache_counters(&mut enc, &counters, 0));
        let actual = read_pages(d, &mut enc, &scene);
        q.submit([enc.finish()]);
        let stats = scene.lumen_surface_cache_report(Some(&read_buffer(ctx, &counters)));
        let pass = &stats["multiview"];
        let covered = &stats["counters"]["multiview"];
        assert_eq!(pass["active"], phase == "cold");
        assert_eq!(pass["total_pages"], SIDES);
        assert_eq!(pass["total_draws"], 1);
        assert_eq!(pass["registered_sources"], u32::from(phase != "replaced"));
        let direct = covered["raster_hits"].as_u64().unwrap();
        assert_eq!(direct > 0, phase == "cold");
        if phase == "cold" {
            assert_eq!(pass["last_cold_batch"]["isolated_pages"], SIDES);
            assert_eq!(covered["covered_texels"], 864);
            cold_raster = [direct, covered["confirmed_hits"].as_u64().unwrap()];
        }
        let retained = ["retained_raster_hits", "retained_confirmed_hits"]
            .map(|key| covered[key].as_u64().unwrap());
        let expected = if phase == "warm" && crate::rt_scene::lumen_evidence::enabled() {
            cold_raster
        } else { [0, 0] };
        assert_eq!(retained, expected, "{phase} raster provenance");
        let retraced = stats["counters"]["visibility"]["retraced_texels"]
            .as_u64()
            .unwrap();
        let reused = stats["counters"]["visibility"]["reused_texels"]
            .as_u64()
            .unwrap();
        assert_eq!(direct + retraced + reused, u64::from(RES * RES * SIDES));
        eprintln!("native multiview {phase} raster={direct} ray={retraced} reused={reused}");
        assert_same(phase, &ray, &values(ctx, &actual));
    }
    // A local static occluder cannot force ray validation on the whole
    // page. Its own covered texels must still reject the rear triangle.
    if !building {
        let sample = |scene: &RtScene| {
            scene.invalidate_lumen_surface_cache();
            let mut enc = d.create_command_encoder(&Default::default());
            scene.update(&mut enc, Vec3::ZERO);
            scene.observe_lumen_surface_cache(&mut enc);
            assert!(scene.lumen_surface_cache_counters(&mut enc, &counters, 0));
            let data = read_pages(d, &mut enc, scene);
            q.submit([enc.finish()]);
            let stats = scene.lumen_surface_cache_report(Some(&read_buffer(ctx, &counters)));
            (values(ctx, &data), stats)
        };
        let key = RtKey::Cell(1, 0);
        scene.add(key, vec![blocker], lo, hi);
        let (first, control) = sample(&scene);
        assert_eq!(control["cards"], 2 * SIDES);
        assert_eq!(control["multiview"]["active"], false);
        let pixel = ((RES + 8) * RES + 11) as usize;
        assert!(ray[pixel][3] >= 0. && first[pixel][3] < 0., "other owner wins");
        scene.register_nanite_cards(Some(&export), &[object], std::slice::from_ref(&cell));
        let (mixed, current) = sample(&scene);
        assert_eq!(current["cards"], control["cards"]);
        let batch = &current["multiview"]["last_cold_batch"];
        assert_eq!(batch["mixed_pages"], SIDES);
        let hits = &current["counters"]["multiview"];
        for field in ["raster_hits", "confirmed_hits", "ray_fallbacks"] {
            assert!(hits[field].as_u64().unwrap() > 0, "{field} {hits}");
        }
        assert_same("partially obstructed", &first, &mixed);

        // Move the same blocker into the source BLAS, but keep it out of
        // the Nanite export. No direct raster ownership is possible now.
        scene.remove(key);
        let mut partial = cell.clone();
        partial.1.push(blocker);
        scene.add(partial.0, partial.1.clone(), partial.2, partial.3);
        let (first, control) = sample(&scene);
        assert_eq!(control["multiview"]["active"], false);
        assert!(first[pixel][3] >= 0. && first[pixel][3] < ray[pixel][3], "near geometry wins");
        scene.register_nanite_cards(Some(&export), &[object], &[partial]);
        let (actual, current) = sample(&scene);
        assert_eq!(current["cards"], control["cards"]);
        assert_eq!(current["multiview"]["last_cold_batch"]["partial_pages"], SIDES);
        let hits = &current["counters"]["multiview"];
        assert_eq!(hits["raster_hits"], 0);
        assert!(hits["confirmed_hits"].as_u64().unwrap() > 0);
        assert!(hits["ray_fallbacks"].as_u64().unwrap() > 0);
        assert_same("incomplete source", &first, &actual);
    }
    if crate::rt_scene::lumen_evidence::enabled() {
        // Trace the same triangle before and after retiring a streamed cut.
        // The replacement occupies the same key and geometry slot.
        scene.remove(cell.0);
        let mut panel = GpuObject::new(ObjectKind::Model, [-2.; 3], [2.; 3], 0, indices.len() as u32, 0);
        panel.lod_group = 7;
        panel.lod_role = crate::scene::LOD_NEAR;
        let mut last_build = 0;
        for publication in [1u32, 0, 2] {
            let mut model = crate::rt_scene::nanite::Model::checked(&[panel], 0, 0,
                |_, _| Some(vertices.len() as u32)).unwrap();
            if publication != 0 {
                model.views = atlas::multiview::Source::streamed(&model.geoms, vec![Some((42, true))]);
            }
            model.publish(&scene, 42);
            let mut enc = d.create_command_encoder(&Default::default());
            scene.update(&mut enc, Vec3::ZERO);
            scene.observe_lumen_surface_cache(&mut enc);
            let _ = read_pages(d, &mut enc, &scene);
            assert!(scene.lumen_surface_cache_counters(&mut enc, &counters, 0));
            q.submit([enc.finish()]);
            let bytes = read_buffer(ctx, &counters);
            let mut stats = scene.lumen_surface_cache_report(Some(&bytes));
            crate::rt_scene::lumen_evidence::attach_model(&scene, &bytes, &mut stats["counters"]).unwrap();
            let model = &stats["counters"]["nanite_models"];
            assert_eq!(model["hits"], u32::from(publication != 0), "{stats}");
            assert_eq!(stats["counters"]["coverage_by_class"]["static"]["lookups"], 1);
            if publication != 0 {
                assert_eq!(model["witness"]["base"], 42);
                assert_eq!(model["witness"]["object"], 42);
                assert_eq!(model["witness"]["publication"], publication);
                assert_eq!(model["witness"]["camera_parent_offered"], true);
                let owner = &model["witness"]["ray_owner"];
                assert_eq!(owner["group"], panel.lod_group);
                assert_eq!(owner["active_models"], 1);
                assert_eq!(owner["active_boxes"], 0);
                assert!(owner["mask"].as_u64().unwrap() > 0);
                assert_eq!(owner["first_index"], panel.first_index);
                assert_eq!(owner["index_count"], panel.index_count);
                assert_eq!(owner["material"], panel.material);
                assert_eq!(owner["triangles"], panel.index_count / 3);
                assert_eq!(owner["geometry_updates"], 0);
                let build = owner["build_serial"].as_u64().unwrap();
                assert!(build > last_build, "a replacement must have a fresh BLAS build");
                last_build = build;
            } else {
                assert!(model["witness"].is_null());
            }
        }
    }
    let mut panes = 0;
    for page in 0..SIDES {
        let mut glass = 0;
        let mut valid = 0;
        let mut near = 0;
        for y in 0..RES {
            for x in 0..RES {
                let a = ray[((page * RES + y) * RES + x) as usize];
                let b = raster[((y * SIDES + page) * RES + x) as usize];
                assert_eq!(a[3] >= 0., b[3] >= 0., "coverage {page}/{x}/{y}");
                if a[3] < 0. {
                    if b[3] == -2. {
                        glass += 1;
                    } else {
                        assert_eq!(b[3], -1.);
                    }
                    continue;
                }
                valid += 1;
                near += u32::from(a[3] < 0.01);
                assert!(
                    (a[3] - b[3]).abs() < 1e-5,
                    "depth {page}/{x}/{y} {a:?} {b:?}"
                );
                for k in 0..3 {
                    assert!(
                        (a[k] - b[k]).abs() < 0.001,
                        "material {page}/{x}/{y} {a:?} {b:?}"
                    );
                }
            }
        }
        assert_eq!((valid + glass, near), (144, 16), "page {page}");
        if building && page / 2 != 1 {
            assert!(
                glass > 0 && valid > 0,
                "pane and masonry required on side {page}"
            );
        } else {
            assert_eq!((valid, near), (144, 16), "page {page}");
        }
        panes += glass;
    }
    eprintln!(
        "Nanite card raster {} leaves, 1 draw, 6 pages, 864 covered including {panes} panes, 672 empty, 96 foreground texels",
        leaves.len()
    );
}

fn read_pages(d: &wgpu::Device, enc: &mut wgpu::CommandEncoder, scene: &RtScene) -> wgpu::Buffer {
    let module=d.create_shader_module(wgpu::ShaderModuleDescriptor{label:None,
        source:wgpu::ShaderSource::Wgsl((atlas::capture_source()+r#"
@group(1) @binding(0) var<storage,read_write> saved: array<vec4f>;
@compute @workgroup_size(64)
fn read_pages(@builtin(global_invocation_id) id: vec3u) {
    if (id.x == 0u && lc.settings.y != 0u) {
        let o = vec3f(5., .12, .19);
        let d = vec3f(-1., 0., 0.);
        let hit = rt_hit(o, d, 0., 12.);
        _ = lc_surface(hit, o + hit.t*d, 1., bitcast<f32>(lc.settings.w));
    }
    // Slot order can change after the second BLAS is submitted. Read
    // the original owner's six directions through the native directory.
    let slot = select(0u, 1u, lc.settings.x == 2u && lc.meshes[0].extent.x < 1.);
    let area = LC_WIDTH * LC_WIDTH;
    let page = lc.heads[slot*6u + id.x / area] - 1u;
    let t = lc.texels[page * area + id.x % area];
    saved[id.x] = vec4f(unpack2x16float(t.material.x), unpack2x16float(t.material.y).x, t.lit_depth.w);
}"#).into())});
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            ..atlas::SurfaceCache::layout_entry()
        }],
    });
    let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pl),
        module: &module,
        entry_point: Some("read_pages"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(16 * SIDES * RES * RES),
        usage: B::COPY_SRC | B::STORAGE,
        mapped_at_creation: false,
    });
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buf.as_entire_binding(),
        }],
    });
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, scene.bind_group(), &[]);
        pass.set_bind_group(1, &bg, &[]);
        pass.dispatch_workgroups(SIDES * RES * RES / 64, 1, 1);
    }
    buf
}

fn raster_pages(
    d: &wgpu::Device,
    enc: &mut wgpu::CommandEncoder,
    vb: &wgpu::Buffer,
    ib: &wgpu::Buffer,
    n: u32,
    building: bool,
) -> wgpu::Buffer {
    let size = wgpu::Extent3d {
        width: SIDES * RES,
        height: RES,
        depth_or_array_layers: 1,
    };
    let texture = |format, usage| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let colour = wgpu::TextureFormat::Rgba32Float;
    let depth = wgpu::TextureFormat::Depth32Float;
    let output = texture(colour, T::RENDER_ATTACHMENT | T::COPY_SRC);
    let z = texture(depth, T::RENDER_ATTACHMENT);
    let source = atlas::capture_source();
    let facade = &source[source.find("fn rt_tower_facade(").unwrap()..];
    let facade = &facade[..facade.find("\n}").unwrap() + 2];
    let raster = format!("{facade}\nconst BUILDING = {building};\n{RASTER}");
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(raster.into()),
    });
    let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("project"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint32,
                        offset: 16,
                        shader_location: 1,
                    },
                ],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("shade"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: colour,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: depth,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &output.create_view(&Default::default()),
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        a: -1.,
                        ..wgpu::Color::BLACK
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &z.create_view(&Default::default()),
                stencil_ops: None,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.),
                    store: wgpu::StoreOp::Discard,
                }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_vertex_buffer(0, vb.slice(..));
        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..n, 0, 0..SIDES);
    }
    let buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(16 * SIDES * RES * RES),
        usage: B::COPY_SRC | B::COPY_DST,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        output.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16 * SIDES * RES),
                rows_per_image: Some(RES),
            },
        },
        size,
    );
    buf
}
