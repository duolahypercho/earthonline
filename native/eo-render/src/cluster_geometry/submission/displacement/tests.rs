use super::*;
use crate::{
    authored::{MaterialTable, Uv0HeroLibrary, Uv0HeroPlacement, Uv0HeroStats},
    cluster_geometry::{
        shared::views,
        submission::{self, Key, Primitive},
    },
    rt_scene::nanite::Sources,
    scene::Scene,
};
use eo_assets::{
    glb::AlphaMode,
    park_models::{DecodedImage, ParkAssetMaterial, ParkAssetPart},
};

fn chart() -> ParkAssetMesh {
    let side = eo_assets::kit::HIGH_RES;
    let rgba = (0..side * side)
        .flat_map(|i| [255, 128, 0, if i % side < side / 2 { 0 } else { 255 }])
        .collect();
    let material = ParkAssetMaterial {
        name: "relief:height-32mm:stone".into(),
        base_color: [1.; 4],
        metallic: 0.,
        roughness: 0.5,
        emissive: [0.; 3],
        emissive_strength: 1.,
        alpha_mode: AlphaMode::Opaque,
        alpha_cutoff: 0.5,
        double_sided: false,
        albedo: None,
        normal: None,
        orm: Some(DecodedImage {
            width: side as u32,
            height: side as u32,
            rgba,
        }),
    };
    ParkAssetMesh {
        positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
        normals: vec![[0., 0., 1.]; 4],
        uvs: vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]],
        indices: vec![0, 1, 2, 0, 2, 3],
        parts: vec![ParkAssetPart {
            material: 0,
            first_index: 0,
            index_count: 6,
            min: [0.; 3],
            max: [1., 1., 0.],
        }],
        materials: vec![material],
        min: [0.; 3],
        max: [1., 1., 0.],
        missing_uv_primitives: 0,
    }
}

#[test]
fn nanite_displacement_budget_and_seams_retain_original_chart() {
    let mut lib = Uv0HeroLibrary::new("test/");
    let mut materials = MaterialTable::new();
    let mut mesh = chart();
    mesh.positions.push(mesh.positions[0]);
    mesh.normals.push(mesh.normals[0]);
    mesh.uvs.push([0.8, 0.]);
    mesh.indices[3] = 4;
    let id = lib
        .insert_mesh("seam", mesh, false, &mut materials)
        .materials[0];
    let count = materials.gpu.len();
    assert_eq!(lib.cook_displacement("seam", &mut materials, 2048), None);
    assert_eq!(lib.get("seam").unwrap().materials, [id]);
    assert_eq!(lib.get("seam").unwrap().mesh.indices, [0, 1, 2, 4, 2, 3]);
    assert_eq!(materials.gpu.len(), count);
    assert!(materials.gpu[id as usize].params[3] < 0.);
    lib.insert_mesh("whole", chart(), false, &mut materials);
    assert_eq!(lib.cook_displacement("whole", &mut materials, 7), None);
    assert_eq!(lib.get("whole").unwrap().mesh.indices, [0, 1, 2, 0, 2, 3]);
    assert_eq!(lib.cook_displacement("whole", &mut materials, 8), Some(8));
    assert_eq!(lib.cook_displacement("whole", &mut materials, 8), None);
}

#[test]
fn nanite_displacement_rejects_t_junctions_before_replacing_parallax() {
    // Split only one side of the diagonal. The inserted corner has the
    // same position, normal and UV as the unsplit side interpolates.
    // A single subdivision still samples the height step at different
    // points on the two sides, opening a seam in the full shadow/ray mesh.
    let mut library = Uv0HeroLibrary::new("loaded/");
    let mut materials = MaterialTable::new();
    materials.enable_height_charts(16, 16);
    for (name, t) in [("middle", 0.5), ("off_center", 0.31)] {
        let mut mesh = chart();
        mesh.positions.push([t, t, 0.]);
        mesh.normals.push([0., 0., 1.]);
        mesh.uvs.push([t, t]);
        mesh.indices = vec![0, 1, 2, 0, 4, 3, 4, 2, 3];
        mesh.parts[0].index_count = 9;
        let row = library.insert_mesh(name, mesh, false, &mut materials).materials[0];
        let count = materials.gpu.len();
        library.prepare_static_chart(name, &mut materials);
        assert_eq!(materials.gpu.len(), count, "no second row for {name}");
        assert!(materials.gpu[row as usize].params[3] < 0.);
        assert_eq!(library.get(name).unwrap().mesh.indices.len(), 9);
        assert_eq!(library.cook_displacement(name, &mut materials, 16), None);
    }
    // Splitting both sides with the same corner is a conforming chart.
    // Neither rejected chart can consume the shared triangle budget.
    let mut mesh = chart();
    mesh.positions.push([0.5, 0.5, 0.]);
    mesh.normals.push([0., 0., 1.]);
    mesh.uvs.push([0.5, 0.5]);
    mesh.indices = vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
    mesh.parts[0].index_count = 12;
    library.insert_mesh("paired", mesh, false, &mut materials);
    library.prepare_static_chart("paired", &mut materials);
    let report = materials.displacement_stats(&[], &[]);
    assert_eq!((report.tagged_assets, report.diced_assets), (3, 1));
}

#[test]
fn nanite_displacement_rejects_duplicate_and_misoriented_edges() {
    let mut library = Uv0HeroLibrary::new("test/");
    let mut materials = MaterialTable::new();
    for (name, triangles) in [
        ("reversed", vec![0, 1, 2, 0, 3, 2]),
        ("nonmanifold", vec![0, 1, 2, 0, 2, 3, 0, 1, 2]),
    ] {
        let mut mesh = chart();
        mesh.parts[0].index_count = triangles.len() as u32;
        mesh.indices = triangles;
        library.insert_mesh(name, mesh, false, &mut materials);
        assert_eq!(library.cook_displacement(name, &mut materials, 16), None);
    }
}

#[test]
fn nanite_displacement_places_one_metric_surface_and_preserves_motion_and_scaled_instances() {
    let mut library = Uv0HeroLibrary::new("loaded/");
    let mut materials = MaterialTable::new();
    let original = library.insert_mesh("step", chart(), false, &mut materials).materials[0];
    library.prepare_static_chart("step", &mut materials);
    assert!(!materials.displacement_stats(&[], &[]).requested);
    materials.enable_height_charts(3125, 2048);
    library.prepare_static_chart("step", &mut materials);
    library.prepare_static_chart("step", &mut materials);
    library.insert_mesh("exhausted", chart(), false, &mut materials);
    library.prepare_static_chart("exhausted", &mut materials);
    let mut untagged = chart();
    untagged.materials[0].name = "stone".into();
    library.insert_mesh("plain", untagged, false, &mut materials);
    library.prepare_static_chart("plain", &mut materials);
    let report = materials.displacement_stats(&[], &[]);
    assert_eq!((report.tagged_assets, report.diced_assets), (2, 1));
    assert_eq!(library.take_texture_maps().len(), 1);
    library.bind_texture_layers(&mut materials, 8);
    let mut scene = Scene {
        vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(),
        world_min: [0.; 3], world_max: [0.; 3],
    };
    let mut stats = Uv0HeroStats::default();
    let still = || Uv0HeroPlacement::new([0.; 3], 0.);
    assert!(library.append_instance(&mut scene, &materials, "step", still(), &mut stats));
    assert_eq!(scene.objects.len(), 1);
    let o = scene.objects[0];
    assert_ne!(o.material, original);
    assert_eq!(materials.gpu[o.material as usize].layer, 8);
    assert_eq!(materials.gpu[o.material as usize].params[3], 0.);
    assert_eq!(o.index_count, 2048 * 3);
    check_edges(&scene);
    let at = Vec3::new(0.04, 0.3, 1.);
    let point = trace(&scene, &scene.indices, at, -Vec3::Z).unwrap();
    assert!((point.z + 0.032).abs() < 1e-5);
    let mesh = crate::cluster_geometry::cook_camera_pages(
        &scene.vertices, &scene.indices, &scene.objects, &[0], None, &[0], true,
    ).unwrap();
    assert!(mesh.page_report.nanite_lod && !mesh.pages.is_empty());
    assert!(library.append_instance_with_bounds(
        &mut scene, &materials, "step", still(), Some(([-1.; 3], [2.; 3])), &mut stats,
    ).is_some());
    assert!(library.append_instance(&mut scene, &materials, "step", still().with_scale([1., 2., 1.]), &mut stats));
    for key in ["plain", "exhausted"] {
        assert!(library.append_instance(&mut scene, &materials, key, still(), &mut stats));
    }
    assert_eq!(scene.objects.len(), 5);
    assert!(scene.objects[1..].iter().all(|o| o.index_count == 6));
    assert!(scene.objects[1..=2].iter().all(|o| o.material == original));
    assert_eq!(materials.gpu[original as usize].layer, 8);
    assert!(materials.gpu[original as usize].params[3] < 0.);
    let stats = materials.displacement_stats(&scene.objects, &mesh.object_ids);
    assert_eq!((stats.placed, stats.clustered, stats.placed_triangles), (1, 1, 2048));
}

// A true opaque ray hit. Optional shadow bounds restrict candidate triangles
// to spans that can touch this projected point.
fn trace(scene: &Scene, indices: &[u32], origin: Vec3, dir: Vec3) -> Option<Vec3> {
    let mut nearest = f32::INFINITY;
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(scene.vertices[tri[k] as usize].pos));
        let q = origin - a;
        let h = dir.cross(c - a);
        let det = (b - a).dot(h);
        if det.abs() <= 1e-10 {
            continue;
        }
        let u = q.dot(h) / det;
        let v = dir.dot(q.cross(b - a)) / det;
        if u < -1e-6 || v < -1e-6 || u + v > 1.000001 {
            continue;
        }
        let t = (c - a).dot(q.cross(b - a)) / det;
        if t > 1e-5 {
            nearest = nearest.min(t);
        }
    }
    nearest.is_finite().then(|| origin + dir * nearest)
}

fn check_edges(scene: &Scene) {
    let mut edges = HashMap::new();
    for tri in scene.indices.chunks_exact(3) {
        for i in 0..3 {
            let a = tri[i];
            let b = tri[(i + 1) % 3];
            let entry = edges.entry((a.min(b), a.max(b))).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += if a < b { 1 } else { -1 };
        }
    }
    let mut outline = 0;
    for ((a, b), (count, orientation)) in edges {
        if count == 1 {
            let [x, y] = [a, b].map(|i| scene.vertices[i as usize].pos);
            assert!(
                (0..2).any(|k| x[k] == y[k] && (x[k] == 0. || x[k] == 1.)),
                "interior crack"
            );
            outline += 1;
        } else {
            assert_eq!((count, orientation), (2, 0));
        }
    }
    assert_eq!(outline, 4 * 32);
}

#[test]
#[ignore = "requires native GPU for the material parallax trace"]
fn nanite_displacement_matches_parallax_and_moves_the_true_silhouette_gpu() {
    let mut library = Uv0HeroLibrary::new("test/");
    let mut materials = MaterialTable::new();
    let original = library
        .insert_mesh("step", chart(), false, &mut materials)
        .materials[0];
    let empty = || Scene {
        vertices: vec![],
        indices: vec![],
        objects: vec![],
        stats: Default::default(),
        world_min: [0.; 3],
        world_max: [0.; 3],
    };
    let mut flat = empty();
    assert!(library.append_instance(
        &mut flat,
        &materials,
        "step",
        Uv0HeroPlacement::new([0.; 3], 0.),
        &mut Uv0HeroStats::default()
    ));
    let depth = -materials.gpu[original as usize].params[3];
    assert!((depth - 0.032).abs() < 1e-6);
    assert_eq!(
        library.cook_displacement("step", &mut materials, 2048),
        Some(2048)
    );
    let new_id = library.get("step").unwrap().materials[0];
    assert_ne!(original, new_id);
    assert_eq!(materials.gpu[original as usize].params[3], -depth);
    assert_eq!(materials.gpu[new_id as usize].params[3], 0.);
    library.bind_texture_layers(&mut materials, 4);
    assert_eq!(materials.gpu[original as usize].layer, 4);
    assert_eq!(materials.gpu[new_id as usize].layer, 4);
    let mut scene = empty();
    assert!(library.append_instance(
        &mut scene,
        &materials,
        "step",
        Uv0HeroPlacement::new([0.; 3], 0.),
        &mut Uv0HeroStats::default()
    ));
    assert_eq!((scene.objects.len(), scene.vertices.len()), (1, 33 * 33));
    check_edges(&scene);
    let object = scene.objects[0];
    assert_eq!((object.min[2], object.max[2]), (-depth, 0.));
    let owner = Primitive {
        key: Key {
            source: "step".into(),
            object: 1,
            part: 0,
        },
        revision: [3; 32],
        scene_id: 0,
        original_material: original,
        resolved_material: new_id,
        rigid: true,
    };
    let (_, mesh) = submission::validate_and_cook(
        &scene.vertices,
        &scene.indices,
        &scene.objects,
        &materials,
        &[owner],
        None,
        true,
    )
    .unwrap();
    assert!(mesh.page_report.nanite_lod && !mesh.pages.is_empty());
    // The production LOD predicate must refine the cooked surface near
    // the viewer and admit its pinned parent at distance.
    let source = crate::wgsl!("../../nanite_pages/lod.wgsl")
        .split_once("fn evaluate_lod(")
        .unwrap()
        .0;
    let shader = crate::wgsl_cpu::Shader::new(wgpu::naga::front::wgsl::parse_str(source).unwrap());
    use crate::wgsl_cpu::V;
    let error = mesh
        .clusters
        .iter()
        .filter(|c| c.parent == 0)
        .map(|c| c.error_m)
        .fold(0.0f32, f32::max);
    let refine = |z: f32| {
        shader
            .call(
                "nanite_cut",
                vec![V::vec(&[z, z]), V::F(1000.), V::F(error), V::F(0.)],
            )
            .unwrap()
    };
    assert_eq!(refine(1.), V::B(true));
    assert_eq!(refine(2000.), V::B(false));
    let mut rays = Sources::default();
    let mut ray_indices = Vec::new();
    let mut shadow_indices = Vec::new();
    let table = views::collect(&mesh, &scene.objects, true, |id, obj, leaves| {
        rays.add(id, obj, leaves, &scene.indices, &[], &mut Vec::new())
            .unwrap();
        for &(c, faces) in leaves {
            let views::Faces::Offsets(offsets) = faces else {
                panic!("eager displacement cook must expose every original face");
            };
            for &i in offsets {
                ray_indices.extend_from_slice(&scene.indices[i as usize..][..3]);
            }
            if c.min[1] <= 0.437 && c.max[1] >= 0.437 {
                shadow_indices.extend_from_slice(
                    &scene.indices[offsets[0] as usize..*offsets.last().unwrap() as usize + 3],
                );
            }
        }
    })
    .unwrap();
    assert!(table[1][1] > 1);
    assert_eq!(ray_indices.len(), scene.indices.len());
    // The same material has a flat silhouette with shading-only parallax.
    // At the low side a grazing ray now passes above the surface.
    let origin = Vec3::new(0.01, 0.437, 0.0);
    let view = Vec3::new(-1., 0., -1.);
    assert!(trace(&flat, &flat.indices, origin - view, view).is_some());
    assert!(trace(&scene, &ray_indices, origin - view, view).is_none());
    let near = Vec3::new(0.04, 0.437, 0.) - view;
    assert!(trace(&scene, &ray_indices, near, view).is_some());
    let map = library.take_texture_maps().remove(0);
    let gpu = parallax(&map, depth);
    for (i, x) in [0.497, 0.75].into_iter().enumerate() {
        let eye = Vec3::new(x, 0.437, 0.) - view;
        let p = trace(&scene, &ray_indices, eye, view).unwrap();
        assert_eq!(trace(&scene, &scene.indices, eye, view), Some(p));
        assert!(
            (p.x - gpu[i * 2]).abs() < 1e-4,
            "GPU parallax {gpu:?} vs hit {p:?}"
        );
        assert!((p.z - if i == 0 { -depth } else { 0. }).abs() < 1e-5);
        let sun = Vec3::new(3., 0., 1.);
        let blocked = trace(&scene, &shadow_indices, p, sun).is_some();
        assert_eq!(blocked, i == 0);
        assert_eq!(blocked, trace(&scene, &ray_indices, p, sun).is_some());
        assert_eq!(blocked, gpu[i * 2 + 1] < 0.5);
    }
    eprintln!(
        "32 mm step, 2048 triangles, {} shared leaves, parallax u and sun {:?}",
        table[1][1], gpu
    );
}

fn parallax(map: &BakedMaps, depth: f32) -> Vec<f32> {
    use wgpu::util::{DeviceExt, TextureDataOrder};
    let opts = crate::GpuOptions::default();
    let ctx =
        crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts).unwrap();
    let d = &ctx.device;
    let texture = d.create_texture_with_data(
        &ctx.queue,
        &wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: map.res as u32,
                height: map.res as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        TextureDataOrder::LayerMajor,
        &map.orm,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let source = crate::wgsl!("../../../parallax.wgsl").to_owned()
        + r#"
@group(0) @binding(0) var<storage,read_write> out: array<f32>;
@group(0) @binding(1) var tex: texture_2d_array<f32>;
@group(0) @binding(2) var smp: sampler;
@compute @workgroup_size(1)
fn compare(@builtin(global_invocation_id) id: vec3u) {
    let uv=vec2f(select(.497,.75,id.x==1u),.437);
    let p=pom_surface(tex,smp,0,3u,uv,vec2f(.001,0.),vec2f(0.,.001),
        vec3f(.001,0.,0.),vec3f(0.,.001,0.),vec3f(1.,0.,1.),normalize(vec3f(3.,0.,1.)),out[4],true);
    out[2u*id.x] = p.x;
    out[2u*id.x+1u] = pom_sun_visibility;
}
"#;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("compare"),
        compilation_options: Default::default(),
        cache: None,
    });
    let out = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&[0., 0., 0., 0., depth]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(2, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, 16);
    ctx.queue.submit([enc.finish()]);
    bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap())
}

fn adaptive_scene() -> (Scene, MaterialTable, Cooked) {
    let mut materials = MaterialTable::new();
    materials.enable_height_charts(3125, 2048);
    let mut library = Uv0HeroLibrary::new("test/");
    library.insert_mesh("step", chart(), false, &mut materials);
    library.prepare_static_chart("step", &mut materials);
    library.bind_texture_layers(&mut materials, 4);
    let mut scene = Scene {
        vertices: vec![],
        indices: vec![],
        objects: vec![],
        stats: Default::default(),
        world_min: [0.; 3],
        world_max: [0.; 3],
    };
    assert!(library.append_instance(
        &mut scene,
        &materials,
        "step",
        Uv0HeroPlacement::new([0.; 3], 0.),
        &mut Uv0HeroStats::default(),
    ));
    let mesh = crate::cluster_geometry::cook_camera_scene(
        &scene.vertices,
        &scene.indices,
        &scene.objects,
        &[0],
        None,
        &[0],
        true,
        &materials,
        true,
    )
    .unwrap();
    assert!(mesh.page_report.nanite_lod && mesh.shared);
    assert_eq!(mesh.height_objects, [0]);
    assert_eq!(mesh.clusters.len(), 16);
    (scene, materials, mesh)
}

#[test]
fn nanite_displacement_adaptive_requires_complete_source_and_zero_parallax() {
    let (scene, mut materials, mut mesh) = adaptive_scene();
    let full = mesh.coarse_indices.clone();
    let mut rays = Sources::default();
    let mut offsets = Vec::new();
    let table = views::collect(&mesh, &scene.objects, true, |id, obj, leaves| {
        rays.add(id, obj, leaves, &scene.indices, &[], &mut Vec::new())
            .unwrap();
        for (_, faces) in leaves {
            let views::Faces::Offsets(indices) = *faces else {
                panic!("missing source");
            };
            offsets.extend_from_slice(indices);
        }
    })
    .unwrap();
    assert_eq!(table[1][1] as usize, mesh.clusters.len());
    offsets.sort_unstable();
    assert!(
        offsets
            .into_iter()
            .eq((0..scene.indices.len() as u32).step_by(3))
    );
    let prepare = |mesh: &mut Cooked, m: &MaterialTable| {
        install_camera(
            mesh,
            &scene.vertices,
            &scene.indices,
            &scene.objects,
            &m.gpu,
        );
    };
    let row = scene.objects[0].material as usize;
    assert_eq!(materials.gpu[row].params[3], 0.);
    materials.gpu[row].params[3] = -0.032;
    prepare(&mut mesh, &materials);
    assert_eq!(mesh.displacement.adaptive_charts, 0);
    assert_eq!(mesh.coarse_indices, full);
    materials.gpu[row].params[3] = 0.;
    // Even a bad final leaf must leave all earlier source words intact.
    mesh.height_objects.push(0);
    let last = mesh.coarse_indices.len() - 1;
    mesh.coarse_indices.swap(last, last - 1);
    let reordered = mesh.coarse_indices.clone();
    prepare(&mut mesh, &materials);
    assert_eq!(mesh.displacement.adaptive_charts, 0);
    assert_eq!(mesh.coarse_indices, reordered);
    assert!(mesh.clusters.iter().all(|c| c.fine_first == 0));
    mesh.coarse_indices = full;
    mesh.height_objects.push(0);
    prepare(&mut mesh, &materials);
    assert_eq!(mesh.displacement.adaptive_charts, 1);
    assert_eq!(mesh.displacement.adaptive_patches, 512);
    assert!(mesh.clusters.iter().all(|c| c.fine_first == MISSING));
}

#[test]
#[ignore = "requires native GPU for the shared camera assembler"]
fn nanite_displacement_adaptive_shared_camera_gpu() {
    use wgpu::{BufferUsages as Usage, util::DeviceExt};
    let (mut scene, materials, mut mesh) = adaptive_scene();
    install_camera(
        &mut mesh,
        &scene.vertices,
        &scene.indices,
        &scene.objects,
        &materials.gpu,
    );
    assert_eq!(mesh.displacement.adaptive_charts, 1);
    let opts = crate::GpuOptions::default();
    let ctx =
        crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts).unwrap();
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            crate::cluster_draw::selection_source(true, true, false, false).into(),
        ),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("assemble_shared"),
        compilation_options: Default::default(),
        cache: None,
    });
    let original = scene.indices.clone();
    let n = original.len();
    let run = |depth: f32, route: u32| {
        let mut clip = [0f32; 28];
        clip[24..].copy_from_slice(&[0.5, 0.5, depth, 1.]);
        let projection = [
            0,
            0,
            (-1f32).to_bits(),
            800f32.to_bits(),
            0.1f32.to_bits(),
            1f32.to_bits(),
            0,
            0x80000 | crate::cluster_geometry::PAGE_INDICES as u32,
            0,
            43,
            mesh.clusters.len() as u32,
            0,
        ];
        let mut stream = original.clone();
        stream.resize(2 * n, u32::MAX);
        let upload = |bytes: &[u8], usage| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage,
            })
        };
        let storage = |words: &[u32]| {
            upload(
                bytemuck::cast_slice(words),
                Usage::STORAGE | Usage::COPY_SRC,
            )
        };
        let buffers = [
            upload(bytemuck::cast_slice(&clip), Usage::UNIFORM),
            upload(bytemuck::cast_slice(&projection), Usage::UNIFORM),
            upload(bytemuck::cast_slice(&mesh.clusters), Usage::STORAGE),
            upload(bytemuck::cast_slice(&scene.objects), Usage::STORAGE),
            storage(&[route]),
            storage(&[MISSING]),
            storage(&[0, 1, n as u32, 0, 0]),
            storage(&[0; 43]),
            storage(&[0; 16]),
            storage(&mesh.coarse_indices),
            storage(&stream),
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (4 + 2 * n) as u64 * 4,
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(mesh.clusters.len() as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&buffers[6], 0, &read, 0, 4);
        enc.copy_buffer_to_buffer(&buffers[7], 35 * 4, &read, 4, 8);
        enc.copy_buffer_to_buffer(&buffers[8], 2 * 4, &read, 12, 4);
        enc.copy_buffer_to_buffer(&buffers[10], 0, &read, 16, (2 * n) as u64 * 4);
        ctx.queue.submit([enc.finish()]);
        let words: Vec<u32> =
            bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        let count = words[0] as usize;
        assert_eq!(words[1], if route == 2 { 512 } else { 0 });
        assert_eq!(words[2], words[0] / 3);
        assert_eq!(words[3], words[2]);
        assert_eq!(&words[4..4 + n], &original);
        assert!(words[4 + n + count..].iter().all(|&i| i == MISSING));
        words[4 + n..4 + n + count].to_vec()
    };
    let sorted = |indices: &[u32]| {
        let mut faces: Vec<_> = indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        faces.sort_unstable();
        faces
    };
    assert!(run(1., 0).is_empty());
    let near = run(1., 2);
    assert_eq!(sorted(&near), sorted(&original));
    let far = run(2000., 2);
    assert!(far.len() > n / 4 && far.len() < near.len());
    // Every open edge of each cut must still be an original chart edge,
    // including at transitions between workgroups.
    for cut in [near, far] {
        scene.indices = cut;
        check_edges(&scene);
        for face in scene.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(scene.vertices[face[i] as usize].pos));
            assert!((b - a).cross(c - a).z > 0.);
        }
    }
}
