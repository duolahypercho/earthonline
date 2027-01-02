use super::*;

#[test]
fn regional_selection_keeps_the_cut_while_city_selection_follows_the_eye() {
    let mut grid = SpatialGrid::default();
    let mut entries = HashMap::new();
    let cfg = RtSceneConfig::default();
    let near = RtKey::Cell(0, 0);
    let wall = RtKey::StaticModel(1);
    let ridge = RtKey::Cell(2, 0);
    for (key, p) in [
        (near, Vec3::X * cfg.scene_radius_m),
        (wall, Vec3::new(360., 30., 270.)),
        (ridge, Vec3::new(crate::planet::LIGHTING_REACH_M, 0., 0.)),
    ] {
        grid.insert(key, p, p);
        entries.insert(key, Entry { geoms: vec![], model_group: None, min: p, max: p, triangles: 1, card_eligible: false, built: None });
    }
    let selected = |eye, city| wanted_static(&entries, eye, city).into_iter().map(|(_, k)| k).collect::<HashSet<_>>();
    let local = Some((&grid, cfg.scene_radius_m));
    assert_eq!(selected(Vec3::ZERO, local), HashSet::from([near]));
    let all = HashSet::from([near, wall, ridge]);
    assert_eq!(selected(Vec3::ZERO, None), all);
    let shifted = Vec3::new(-348., 420., 0.);
    assert!(selected(shifted, local).is_empty());
    assert_eq!(selected(shifted, None), all);
    assert!(selected(Vec3::X * crate::planet::LIGHTING_REACH_M, local).contains(&ridge));
}

/// Reuse only within a single attached tangent frame. The second cut
/// deliberately recycles the first cut's local key, bounds, slot and offsets.
#[cfg(target_os = "macos")]
#[test]
fn regional_cards_gpu_rebase_rejects_recycled_local_owners() {
    use crate::look::{self, ShaderFeatures};
    use crate::rt_gi::{self, lumen::speed::gpu::waves::read_buffer};
    use crate::scene::ObjectKind;
    use wgpu::BufferUsages as B;

    let Some(ctx) = test_context() else { return };
    let features = ShaderFeatures { rt_gi: true, surface_lighting: true, ..ShaderFeatures::NONE };
    let run = || {
        let (d, q) = (&ctx.device, &ctx.queue);
        let upload = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents, usage,
        });
        let geometry = |half: f32| {
            let vertices = [[-half, -2., -2.], [half, -2., -2.], [0., 2., -2.]]
                .map(|pos| Vertex { pos, normal: 0x7f0000, color: 0xffffff });
            upload(bytemuck::cast_slice(&vertices), B::STORAGE | B::BLAS_INPUT)
        };
        let ib = upload(bytemuck::cast_slice(&[0u32, 1, 2]), B::STORAGE | B::BLAS_INPUT);
        // Use the native opaque material. Filling every word with the same
        // float also sets glass flags and metalness in the packed table.
        let materials = [crate::authored::GpuMaterial::vertex_colour(); 4];
        let mat = upload(bytemuck::cast_slice(&materials), B::STORAGE);
        let mut uniform = vec![0f32; look::LOOK_UNIFORM_BYTES / 4];
        uniform[2] = 1.;
        uniform[4..8].copy_from_slice(&[1., 1.5, 2., 1.]);
        let light = upload(bytemuck::cast_slice(&uniform), B::UNIFORM);
        let wide = geometry(2.);
        let thin = geometry(0.5);
        let init = || RtSceneInit {
            vertex_buf: &wide, index_buf: &ib, material_buf: &mat, look_buf: &light,
            kit_albedo_view: None, kit_orm_view: None, kit_normal_view: None, kit_layers: 1,
        };
        let city = RtScene::new(d, q, init());
        let plans = RegionalPlans::default();
        let counts = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: crate::rt_gi::lumen::scene::COUNTER_BYTES,
            usage: B::COPY_SRC | B::COPY_DST, mapped_at_creation: false,
        });
        let capture = |scene: &RtScene, eye, warm| {
            let mut enc = d.create_command_encoder(&Default::default());
            scene.update(&mut enc, eye);
            assert!(scene.live());
            scene.observe_lumen_surface_cache(&mut enc);
            assert!(scene.lumen_surface_cache_counters(&mut enc, &counts, 0));
            q.submit([enc.finish()]);
            let data = read_buffer(&ctx, &counts);
            let report = scene.lumen_surface_cache_report(Some(&data));
            let history = scene.card_residency().unwrap();
            let visibility = &report["counters"]["visibility"];
            let valid = report["counters"]["valid_texels"].as_u64().unwrap();
            let pages = report["cards"].as_u64().unwrap();
            let texels = pages * 16 * 16;
            assert!(pages > 0 && valid > 0, "regional capture warm={warm}, eye={eye:?}: {report}");
            assert_eq!(history["first_capture"]["reused_pages"], 0);
            assert_eq!(history["first_capture"]["recaptured_pages"], pages);
            assert_eq!(history["last_capture"]["reused_pages"], if warm { pages } else { 0 });
            assert_eq!(visibility["reused_texels"], if warm { texels } else { 0 });
            assert_eq!(visibility["retraced_texels"], if warm { 0 } else { texels });
            valid
        };
        let attach = |vertices: &wgpu::Buffer| {
            let mut region = city.new_static_region(d, q, RtSceneInit {
                vertex_buf: vertices, ..init()
            }, &city.cloud_refl_view, &plans);
            region.lumen_attached = true;
            region.add_region_source(RtKey::Cell(0, 0), RtGeom {
                base_vertex: 0, first_index: 0, vertex_count: 3, index_count: 3,
                material: 0, kind: ObjectKind::Terrain as u32,
            }, Vec3::new(-2., -2., -3.), Vec3::new(2., 2., -2.), &plans);
            region
        };
        let a = attach(&wide);
        let before = capture(&a, Vec3::ZERO, false);
        let owner = a.card_ownership().unwrap();
        assert_eq!(capture(&a, Vec3::X * 12., true), before);
        assert!(lumen_evidence::live::sample_cache(&a, owner).is_ok());
        a.invalidate_lumen_surface_cache();
        assert!(lumen_evidence::live::sample_cache(&a, owner).is_err());
        assert!(a.card_residency().unwrap()["first_capture"].is_null());
        assert_eq!(capture(&a, Vec3::ZERO, false), before);
        drop(a);

        let b = attach(&thin);
        assert_ne!(owner[0], b.card_ownership().unwrap()[0]);
        assert!(lumen_evidence::live::sample_cache(&b, owner).is_err());
        let after = capture(&b, Vec3::ZERO, false);
        assert!(after < before, "new cut still sees the wider triangle");
        assert_eq!(capture(&b, Vec3::Z, true), after);
        assert_eq!(city.lumen_surface_cache_frames(), Some(0));
        eprintln!("regional cards changed from {before} to {after} valid texels after rebase");
    };
    look::with_shader_features(features, || {
        rt_gi::with_lumen_surface_cache(true, || rt_gi::with_lumen_radiosity(false, run))
    });
}

/// Exercise the actual scene bind group and ray helpers, including a
/// receiver 300 m from the origin and a wall 450 m out along its bearing.
#[cfg(target_os = "macos")]
#[test]
fn regional_tlas_gpu_local_structures_hit_the_same_casters() {
    super::local::with(true, regional_tlas_gpu_publishes_a_whole_cut_and_hits_distant_casters);
}

#[cfg(target_os = "macos")]
#[test]
fn regional_tlas_gpu_publishes_a_whole_cut_and_hits_distant_casters() {
    use crate::look::{ShaderFeatures, with_shader_features};
    use crate::scene::ObjectKind;

    let Some(ctx) = test_context() else { return };
    let features = ShaderFeatures { rt_shadows: true, rt_reflect: true, ..ShaderFeatures::NONE };
    with_shader_features(features, || {
        let d = &ctx.device;
        let q = &ctx.queue;
        let vertices = [
            [238., 800., 178.],
            [242., 800., 178.],
            [240., 800., 182.],
            [360., 828., 268.],
            [360., 828., 272.],
            [360., 832., 270.],
            [760., 808., -2.],
            [760., 808., 2.],
            [760., 812., 0.],
        ]
        .map(|pos| Vertex { pos, normal: 0x0000_7f00, color: 0x00ff_ffff });
        let upload = |contents| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::BLAS_INPUT,
            })
        };
        let buf = |size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
        };
        let vb = upload(bytemuck::cast_slice(&vertices));
        let ib = upload(bytemuck::cast_slice(&[0u32, 1, 2].repeat(3)));
        let mat = buf(256, wgpu::BufferUsages::STORAGE);
        let look = buf(crate::look::LOOK_UNIFORM_BYTES as u64, wgpu::BufferUsages::UNIFORM);
        let init = || RtSceneInit {
            vertex_buf: &vb,
            index_buf: &ib,
            material_buf: &mat,
            look_buf: &look,
            kit_albedo_view: None,
            kit_normal_view: None,
            kit_orm_view: None,
            kit_layers: 1,
        };
        let city = RtScene::new(d, q, init());
        let plans = RegionalPlans::default();
        let mut region = city.new_static_region(d, q, init(), &city.cloud_refl_view, &plans);
        region.lumen_attached = true;
        region.config.build_triangles = 1;
        for (i, triangle) in vertices.chunks_exact(3).enumerate() {
            let (key, kind) = match i {
                0 => (RtKey::Cell(0, 0), ObjectKind::Terrain),
                _ => (RtKey::StaticModel(i as u32), ObjectKind::Kit),
            };
            let base = 3 * i as u32;
            let g = RtGeom {
                base_vertex: base,
                first_index: base,
                vertex_count: 3,
                index_count: 3,
                material: 0,
                kind: kind as u32,
            };
            let points = || triangle.iter().map(|v| Vec3::from(v.pos));
            let min = points().reduce(Vec3::min).unwrap();
            let max = points().reduce(Vec3::max).unwrap();
            region.add_region_source(key, g, min, max, &plans);
            city.add(key, vec![g], min, max);
        }
        let step = |scene: &RtScene, eye| {
            let mut enc = d.create_command_encoder(&Default::default());
            scene.update(&mut enc, eye);
            q.submit([enc.finish()]);
        };
        let eye = Vec3::Y * 810.;
        // Move beyond the wall's city drop radius while still building.
        // The last frame must retain the already built blocker.
        let shifted = eye - Vec3::X * 348.;
        for (i, camera) in [eye, eye, shifted].into_iter().enumerate() {
            step(&region, camera);
            assert_eq!(region.stats().blas_built, i + 1);
            assert_eq!(region.live(), i == 2, "only trace the complete cut");
        }
        step(&region, eye);
        step(&region, shifted);
        step(&region, eye);
        let stats = region.stats();
        assert_eq!((stats.instances, stats.blas_dropped, stats.tlas_builds), (3, 0, 1));
        step(&city, eye);
        assert_eq!(city.stats().instances, 1);
        step(&city, eye + Vec3::X * 360.);
        assert_eq!(city.stats().instances, 3);
        step(&city, eye);
        assert_eq!((city.stats().instances, city.stats().blas_dropped), (1, 1));

        let probe = r#"
@group(1) @binding(0) var<storage, read_write> result: vec4f;
@compute @workgroup_size(1)
fn probe() {
    let o = vec3f(240., 800., 180.);
    let d = normalize(vec3f(120., 30., 90.));
    let primary = rt_sun_visibility_primary(o, d, 0.004, 380.);
    let miss = rt_sun_visibility_primary(o, d, 0.004, 140.);
    let edge = rt_hit_ex(vec3f(384., 800., 0.), normalize(vec3f(376., 10., 0.)), 0.004, 380., false, 381.);
    result = vec4f(primary.xy, miss.x, select(-1., edge.t, edge.hit));
}
"#;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(module_source(probe).into()),
        });
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            }],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(region.bind_group_layout()), Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module: &module,
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let output = buf(16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let readback = buf(16, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: output.as_entire_binding() }],
        });
        let trace = |scene: &RtScene| -> [f32; 4] {
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, scene.bind_group(), &[]);
                pass.set_bind_group(1, &group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&output, 0, &readback, 0, 16);
            q.submit([enc.finish()]);
            bytemuck::pod_read_unaligned(&crate::read_mapped(&ctx, &readback).unwrap())
        };
        assert_eq!(trace(&city), [1., 380., 1., -1.]);
        let [visible, wall, short, edge] = trace(&region);
        assert_eq!((visible, short), (0., 1.));
        assert!((wall - 150f32.hypot(30.)).abs() < 0.01, "{wall}");
        assert!((edge - 376f32.hypot(10.)).abs() < 0.01, "{edge}");
    });
}
