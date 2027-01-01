use super::*;
use crate::{
    look::{ShaderFeatures, with_shader_features},
    props::{GpuPropInstance, wind_probe_params},
    props_lib::{P_BIG, P_TEX, PropMaterial, PropVertex},
    rt_scene::{RtSceneInit, module_source, static_cells, test_context},
    scene::{LOD_LANDMARK_NEAR, ObjectKind, Vertex},
};
use glam::Vec3;
use wgpu::{BufferUsages as U, util::DeviceExt};

fn pair(slot: usize) -> Pair {
    Pair { slot, generation: 7, indices: 6, vertices: 6, wood_vertices: 3, reach: None }
}

fn original(row: u32) -> GpuObject {
    let mut o = GpuObject::new(ObjectKind::Landmark, [3.99, -1., -1.], [4.01, 1., 15.], row * 3, 3, 0);
    o.lod_role = LOD_LANDMARK_NEAR;
    o.far_first_index = 1;
    o
}

#[test]
fn grove_rt_limits_keep_existing_slots_and_camera_priority() {
    let prefix = (super::super::posed::TOTAL_WORDS * 4) as u64;
    assert!(Layout::new(prefix, prefix, 400_000).is_none());
    let layout = Layout::new(prefix, 128 << 20, 400_000).unwrap();
    assert!(layout.bytes() <= 128 << 20);
    for i in 0..MAX_SLOTS {
        assert!(layout.instance(i) >= layout.prefix);
        assert_eq!(layout.instance(i) % 12, 0);
        assert_eq!(layout.geometry(i) % 4, 0);
        assert!(layout.instance(i) + 12 <= layout.geometry(0));
        assert!(layout.geometry(i) + 4 <= layout.data);
        assert_eq!((layout.instance(i) as u32 / 12) & RT_LEAF_BIT, 0);
    }
    let camera = Demand { camera: 100, c0: 0 };
    let sun = Demand { camera: 0, c0: 40 };
    let mut a = [Some(pair(0)), Some(pair(1))];
    let mut request = Snapshot { allowance: 2, ready: vec![true; 2], ..Default::default() };
    assert_eq!(layout.admit(&request, &[sun, camera], &mut a, |_,_| None).deferred, 1);
    assert_eq!(a, [None, Some(pair(1))]);
    request.allowance = 0;
    assert_eq!(layout.admit(&request, &[sun, camera], &mut a, |_,_| None).deferred, 1);
    assert_eq!(a, [None, None]);
    request.allowance = 2;
    let mut a = [Some(pair(1))];
    assert_eq!(layout.admit(&request, &[sun], &mut a, |_,_| None).deferred, 0);
    assert_eq!(a[0], Some(pair(1)));
}

#[test]
fn grove_rt_sustained_pressure_keeps_a_subset_and_charges_only_new_builds() {
    let layout = Layout::new((super::super::DYN_TOTAL_WORDS * 4) as u64, 128 << 20, 400_000).unwrap();
    let mut pressure = Pressure::default();
    let camera = Demand { camera: 16_384, c0: 0 };
    let sun = Demand { camera: 0, c0: 80 };
    let demand = [camera, camera, camera, sun, sun, sun, sun, sun];
    let mut previous = None;
    for frame in 0..60 {
        // Missing one large ordinary job every third frame must not
        // alternately disable all groves and re-upload them.
        pressure.observe(if frame % 3 == 0 { 210_000 } else { 0 });
        let mut pairs = std::array::from_fn::<_, 8, _>(|slot| {
            Some(Pair { indices: 75_000, vertices: 26_000, ..pair(slot) })
        });
        let allowance = pressure.allowance(400_000, 52_000, 31_000, 7_000);
        let request = Snapshot { allowance, ready: vec![true; pairs.len()], ..Default::default() };
        let a = layout.admit(&request, &demand, &mut pairs, |_, _| None);
        assert_eq!(pairs.iter().flatten().count(), 4);
        assert!(pairs[..4].iter().all(Option::is_some));
        assert_eq!(a.deferred, 4);
        assert_eq!(allowance, 100_000);
        let quiet = Snapshot { allowance: 0, ..request };
        let retained = layout.admit(&quiet, &demand, &mut pairs, |_, p| a.vertices[p.slot]);
        assert_eq!(retained.deferred, 0);
        assert_eq!(retained.vertices, a.vertices);
        if let Some(last) = previous { assert_eq!(last, a.vertices); }
        previous = Some(a.vertices);
    }
    for _ in 0..4 { pressure.observe(0); }
    assert_eq!(pressure.allowance(400_000, 52_000, 31_000, 7_000), 310_000);
}

#[test]
fn grove_rt_camera_can_displace_a_clean_caster_in_the_posed_tail() {
    let prefix = (super::super::posed::TOTAL_WORDS * 4) as u64;
    let layout = Layout::new(prefix, 128 << 20, 400_000).unwrap();
    let tea = |slot| Pair { vertices: 27_325, indices: 85_584, ..pair(slot) };
    let sun = Demand { camera: 0, c0: 120 };
    let camera = Demand { camera: 16_400, c0: 20 };
    let demand = [sun, camera];
    let mut request = Snapshot { allowance: 400_000, ready: vec![true; 2], ..Default::default() };
    let mut first = [Some(tea(0)), None];
    let warm = layout.admit(&request, &demand, &mut first, |_, _| None);
    let at = warm.vertices[0].unwrap();
    assert!(at + words(tea(0)) <= layout.end && at + 2 * words(tea(0)) > layout.end);
    let both = [Some(tea(0)), Some(tea(1))];
    // If the replacement cannot be built, retain the old caster.
    request.allowance = 0;
    let mut pairs = both;
    let held = layout.admit(&request, &demand, &mut pairs, |_, p| warm.vertices[p.slot]);
    assert_eq!(pairs, first);
    assert_eq!(held.deferred, 1);

    request.allowance = u64::from(tea(1).indices / 3);
    let mut pairs = both;
    let eye = layout.admit(&request, &demand, &mut pairs, |_, p| held.vertices[p.slot]);
    assert_eq!(pairs, [None, Some(tea(1))]);
    assert_eq!(eye.vertices[0], None);
    assert_eq!(eye.vertices[1], Some(at));
    // With wind back on, every allocation is dirty on every frame.
    for _ in 0..8 {
        let mut pairs = both;
        let moving = layout.admit(&request, &demand, &mut pairs, |_, _| None);
        assert_eq!(pairs, [None, Some(tea(1))]);
        assert_eq!(moving.deferred, 1);
        assert_eq!(moving.vertices, eye.vertices);
    }
}

#[test]
fn grove_rt_compaction_charges_relocated_clean_geometry() {
    let prefix = (super::super::posed::TOTAL_WORDS * 4) as u64;
    let layout = Layout::new(prefix, 128 << 20, 400_000).unwrap();
    let small = Pair { vertices: 8_000, indices: 12_000, ..pair(1) };
    let tea = Pair { vertices: 27_325, indices: 85_584, ..pair(2) };
    let both = [Some(small), Some(tea)];
    let demand = [Demand { camera: 16_500, c0: 0 }, Demand { camera: 16_400, c0: 1 }];
    let head = layout.data.next_multiple_of(VERTEX);
    let old = head + 150_000;
    assert!(old - head < words(tea) && old + words(small) + words(tea) > layout.end);
    let cost = u64::from((small.indices + tea.indices) / 3);
    for (allowance, fits) in [(cost - 1, false), (cost, true)] {
        let range = Snapshot { allowance, ready: vec![true; 2], ..Default::default() };
        let mut pairs = both;
        let plan = layout.admit(&range, &demand, &mut pairs, |i, _| (i == 0).then_some(old));
        assert_eq!(pairs[0], Some(small));
        assert_eq!(pairs[1].is_some(), fits);
        assert_eq!(plan.deferred, usize::from(!fits));
        assert_eq!(plan.vertices[1], Some(if fits { head } else { old }));
        assert_eq!(plan.vertices[2], fits.then_some(head + words(small)));
        let warm = Snapshot { allowance: 0, ..range };
        let held = layout.admit(&warm, &demand, &mut pairs, |_, p| plan.vertices[p.slot]);
        assert_eq!(held.vertices, plan.vertices);
    }
}

#[test]
fn grove_rt_fragmented_tail_moves_only_the_affordable_owner() {
    let prefix = (super::super::posed::TOTAL_WORDS * 4) as u64;
    let layout = Layout::new(prefix, 128 << 20, 400_000).unwrap();
    let head = layout.data.next_multiple_of(VERTEX);
    let anchor = Pair { vertices: 18_000, indices: 30_000, ..pair(7) };
    let small = Pair { vertices: 4_800, indices: 6_000, ..pair(5) };
    let incoming = Pair { vertices: 20_000, indices: 30_000, ..pair(3) };
    let wanted = [Some(anchor), Some(small), Some(incoming)];
    let old = [Some(head + 80_000), Some(head + 250_000), None];
    let demand = [16_800, 16_700, 16_600].map(|camera| Demand { camera, c0: 0 });
    // No existing gap fits the new 130k words. Moving the 30k range
    // into the first hole leaves the 120k anchor at its original address.
    assert!(head + 330_000 <= layout.end && layout.end < head + 410_000);
    for (allowance, fits) in [(11_999, false), (12_000, true), (22_000, true)] {
        let request = Snapshot { allowance, ready: vec![true; 3], ..Default::default() };
        let mut pairs = wanted;
        let plan = layout.admit(&request, &demand, &mut pairs, |i, _| old[i]);
        assert_eq!(pairs, [Some(anchor), Some(small), fits.then_some(incoming)]);
        assert_eq!(plan.deferred, usize::from(!fits));
        assert_eq!(plan.vertices[anchor.slot], old[0]);
        assert_eq!(plan.vertices[small.slot], if fits { Some(head) } else { old[1] });
        assert_eq!(plan.vertices[incoming.slot], fits.then_some(head + 200_000));
        let quiet = Snapshot { allowance: 0, ..request };
        let retained = layout.admit(&quiet, &demand, &mut pairs, |_, p| plan.vertices[p.slot]);
        assert_eq!(retained.vertices, plan.vertices);
    }
}

#[test]
fn grove_rt_relocates_before_displacing_an_expensive_clean_caster() {
    let prefix = (super::super::posed::TOTAL_WORDS * 4) as u64;
    let layout = Layout::new(prefix, 128 << 20, 400_000).unwrap();
    let head = layout.data.next_multiple_of(VERTEX);
    let first = Pair { vertices: 4_800, indices: 6_000, ..pair(5) };
    let sun = Pair { vertices: 16_000, indices: 30_000, ..pair(8) };
    let eye = Pair { vertices: 20_000, indices: 30_000, ..pair(2) };
    let demand = [
        Demand { camera: 16_800, c0: 0 },
        Demand { camera: 0, c0: 100 },
        Demand { camera: 16_500, c0: 5 },
    ];
    let old = [Some(head + 100_000), Some(head + 210_000), None];
    assert!(head + 320_000 <= layout.end && layout.end < head + 450_000);
    for (allowance, preserve) in [(11_999, false), (12_000, true)] {
        let request = Snapshot { allowance, ready: vec![true; 3], ..Default::default() };
        let mut pairs = [Some(first), Some(sun), Some(eye)];
        let plan = layout.admit(&request, &demand, &mut pairs, |i, _| old[i]);
        assert_eq!(pairs, [Some(first), preserve.then_some(sun), Some(eye)]);
        assert_eq!(plan.deferred, usize::from(!preserve));
        assert_eq!(plan.vertices[sun.slot], preserve.then_some(head + 210_000));
        assert_eq!(plan.vertices[first.slot], if preserve { Some(head) } else { old[0] });
        assert_eq!(plan.vertices[eye.slot], Some(head + if preserve { 30_000 } else { 130_000 }));
        let quiet = Snapshot { allowance: 0, ..request };
        let retained = layout.admit(&quiet, &demand, &mut pairs, |_, p| plan.vertices[p.slot]);
        assert_eq!(retained.vertices, plan.vertices);
    }

    // Charging the same 2k move would deny this extra camera-visible
    // plant. Keeping the old position frees its build budget instead.
    let extra = Pair { slot: 4, ..first };
    let mut pairs = [Some(first), Some(sun), Some(eye), Some(extra)];
    let demand = [demand[0], demand[1], demand[2], Demand { camera: 16_400, c0: 0 }];
    let request = Snapshot { allowance: 12_000, ready: vec![true; 4], ..Default::default() };
    let plan = layout.admit(&request, &demand, &mut pairs, |i, _| old.get(i).copied().flatten());
    assert_eq!(pairs, [Some(first), None, Some(eye), Some(extra)]);
    assert_eq!(plan.deferred, 1);
    assert_eq!(plan.vertices[first.slot], old[0]);
    assert_eq!(plan.vertices[eye.slot], Some(head + 130_000));
    assert_eq!(plan.vertices[extra.slot], Some(head));
}

#[test]
fn grove_rt_displacement_prefers_two_cameras_to_a_clean_sun_only_slot() {
    let prefix = (super::super::posed::TOTAL_WORDS * 4) as u64;
    let layout = Layout::new(prefix, 128 << 20, 400_000).unwrap();
    let head = layout.data.next_multiple_of(VERTEX);
    let low = Pair { vertices: 16_000, indices: 30_000, ..pair(1) };
    let sun = Pair { slot: 7, ..low };
    let high = Pair { vertices: 20_000, indices: 30_000, ..pair(4) };
    let demand = [
        Demand { camera: 16_400, c0: 0 },
        Demand { camera: 0, c0: 100 },
        Demand { camera: 16_500, c0: 5 },
    ];
    let request = Snapshot { allowance: 10_000, ready: vec![true; 3], ..Default::default() };
    for (camera, caster) in [(50_000, 210_000), (210_000, 50_000)] {
        let old = [Some(head + camera), Some(head + caster), None];
        let mut pairs = [Some(low), Some(sun), Some(high)];
        let plan = layout.admit(&request, &demand, &mut pairs, |i, _| old[i]);
        assert_eq!(pairs, [Some(low), None, Some(high)]);
        assert_eq!(plan.deferred, 1);
        assert_eq!(plan.vertices[low.slot], old[0]);
        let at = plan.vertices[high.slot].unwrap();
        let kept = old[0].unwrap();
        assert!(at + words(high) <= kept || at >= kept + words(low));
        assert!(at + words(high) <= layout.end);
    }
}

#[test]
fn grove_rt_cold_stream_progresses_under_skin_and_wind_without_settling() {
    use super::super::BuildBudget;
    let layout = Layout::new((super::super::DYN_TOTAL_WORDS * 4) as u64, 128 << 20, 400_000).unwrap();
    let mut pressure = Pressure::default();
    let demand = [Demand { camera: 16_385, c0: 0 }; 8];
    let mut remaining = 16;
    for frame in 0..22 {
        let allowance = pressure.allowance(400_000, 52_000, 31_000, 7_000);
        let request = Snapshot { allowance, ready: vec![true; 8], ..Default::default() };
        let mut pairs = std::array::from_fn::<_, 8, _>(|slot| {
            Some(Pair { indices: 75_000, vertices: 26_000, ..pair(slot) })
        });
        layout.admit(&request, &demand, &mut pairs, |_, _| None);
        let moving = pairs.iter().flatten().count() as u64 * 25_000;
        assert_eq!(moving, if frame == 0 || frame == 21 { 200_000 } else { 0 });
        let mut budget = BuildBudget::new(400_000, 52_000, moving, 31_000);
        if remaining > 0 && budget.take(350_000) {
            remaining -= 1;
            assert_eq!(budget.left, 0);
            assert_eq!(budget.discretionary, 350_000);
            assert!(!budget.take(1));
        }
        pressure.observe(budget.pressure);
    }
    assert_eq!(remaining, 0);

    // Even a zero remainder must record the first waiting leaf job.
    let mut full = BuildBudget::new(400_000, 100_000, 300_000, 0);
    assert!(!full.take(80_000));
    assert_eq!(full.pressure, 80_000);
    let mut reserved = BuildBudget::new(400_000, 52_000, 0, 31_000);
    assert!(reserved.take(330_000));
    assert_eq!(reserved.left, 18_000);
    assert!(!reserved.take(1));
}

#[test]
fn grove_rt_tlas_boundary_never_keeps_half_a_fallback() {
    let [a,b,c,d] = [0,1,2,3].map(RtKey::Grove);
    let ordinary = RtKey::Cell(1,1);
    let pairs = std::collections::HashMap::from([(a,b),(b,a),(c,d),(d,c)]);
    for remaining in 0..=5 {
        let selected = static_owners([a,c,ordinary,d,b].into_iter(), remaining, &pairs);
        assert!(selected.len() <= remaining);
        assert_eq!(selected.contains(&a), selected.contains(&b));
        assert_eq!(selected.contains(&c), selected.contains(&d));
    }
    assert_eq!(static_owners([a,c,d].into_iter(), 3, &pairs), vec![c,d]);
    assert_eq!(static_owners([a,ordinary,b].into_iter(), 1, &pairs), vec![ordinary]);
}

#[test]
fn grove_rt_ownership_is_whole_and_generation_sensitive() {
    let mut regular = original(2);
    regular.far_first_index = 0;
    let cells = static_cells(&[original(0), original(1), regular], &[0,1,2].repeat(3), 3, 0..0);
    assert_eq!(cells.len(), 3);
    assert_eq!(cells.iter().filter(|(key, ..)| matches!(key, RtKey::Grove(_))).count(), 2);
    let mut plan = Plan::default();
    let owner = Owner { epoch: 1, rows: [0,1], pair: pair(0) };
    for k in [RtKey::Grove(0), RtKey::Grove(1)] { assert!(!plan.replaces(k)); }
    plan.owners.push(owner);
    for k in [RtKey::Grove(0), RtKey::Grove(1)] { assert!(plan.replaces(k)); }
    assert!(!plan.replaces(RtKey::Grove(2)));
    assert!(!plan.replaces(RtKey::Cell(0, 0)));
    let mut recycled = owner;
    recycled.pair.generation += 1;
    assert!(plan.owners != [recycled]);
    assert!(plan.owners != [Owner { epoch: 2, ..owner }]);
    let stamp = |flags, t| pose(flags, t, [0.,1.], 0.4, 0.2);
    assert_eq!(stamp(0, 2.), stamp(0, 3.));
    assert_ne!(stamp(F_WIND, 2.), stamp(F_WIND, 3.));
    assert_ne!(stamp(F_WIND, 2.), stamp(F_WIND | F_WEATHER_WIND, 2.));
}

#[test]
fn grove_rt_pose_abi() {
    use wgpu::naga;
    let code = shader(&crate::props::pr_types_src());
    let m = naga::front::wgsl::parse_str(&code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
    let (_, job) = m.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("GroveJob")).unwrap();
    let naga::TypeInner::Struct { span, .. } = job.inner else { panic!() };
    assert_eq!(span as usize, std::mem::size_of::<Job>());
}

#[test]
fn grove_rt_gpu_local_structures_trace_the_same_blades() {
    crate::rt_scene::local::with(true, grove_rt_gpu_swaps_both_originals_and_traces_physical_blades);
    crate::rt_scene::refit::with(true, || crate::rt_scene::local::with(true, grove_rt_gpu_swaps_both_originals_and_traces_physical_blades));
}

#[test]
fn grove_rt_gpu_swaps_both_originals_and_traces_physical_blades() {
    trace_grove(false);
}

#[test]
fn lumen_surface_cache_gpu_grove_blades_follow_pose_generation_and_removal() {
    crate::rt_gi::with_lumen_surface_cache(true, || {
        crate::rt_gi::with_lumen_radiosity(false, || trace_grove(true))
    });
}

fn trace_grove(cards: bool) {
    use crate::rt_gi::lumen::scene as cache;
    let Some(ctx) = test_context() else { return };
    let features = ShaderFeatures {
        rt_gi: cards, rt_shadows: true, rt_leaf_shadows: true, rt_reflect: true,
        source_lighting: true, surface_lighting: true, photoreal: true,
        park_aaa: true, trace_authored: true, ..ShaderFeatures::NONE
    };
    with_shader_features(features, || {
        let d = &ctx.device;
        let q = &ctx.queue;
        let upload = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents, usage,
        });
        let alloc = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage, mapped_at_creation: false,
        });
        let face = |x: f32, z: f32| [[x,-1.,z-0.75], [x,1.,z], [x,-1.,z+0.75]];
        let shell: Vec<_> = [0.,6.,8.,14.].into_iter().flat_map(|z| face(4., z))
            .map(|pos| Vertex { pos, normal: 0, color: 0x00ffffff }).collect();
        let indices: Vec<u32> = (0..12).collect();
        let vb = upload(bytemuck::cast_slice(&shell), U::STORAGE | U::BLAS_INPUT);
        let ib = upload(bytemuck::cast_slice(&indices), U::STORAGE | U::BLAS_INPUT);
        let material = alloc(256, U::STORAGE);
        let look = alloc(crate::look::LOOK_UNIFORM_BYTES as u64, U::UNIFORM);
        let scene = RtScene::new_city(d, q, RtSceneInit {
            vertex_buf: &vb, index_buf: &ib, material_buf: &material, look_buf: &look,
            kit_albedo_view: None, kit_orm_view: None, kit_normal_view: None, kit_layers: 1,
        }, None, true);
        let mut objects = [0,1,2,3].map(original);
        if cards {
            // Include each pair's rest triangles and displaced detailed pose
            // in its own local projection, as the live grove source does.
            for (row, o) in objects.iter_mut().enumerate() {
                let z = 8. * (row / 2) as f32;
                o.min = [3., -1., z - 1.];
                o.max = [6., 1., z + 7.];
            }
        }
        for (key, g, lo, hi) in static_cells(&objects, &indices, 12, 0..0) {
            scene.add(key, g, lo, hi);
        }
        assert!(scene.grove_bank(vec![[0,0]], &objects).is_none());
        let bank = scene.grove_bank(vec![[0,1],[2,3]], &objects).unwrap();
        let mut detail = vec![PropVertex::default(); 3];
        for (owner, x) in [4., 5.].into_iter().enumerate() {
            for z in [0.,2.] {
                detail.extend(face(x,z).map(|pos| PropVertex {
                    pos, normal: [127,0,0,0], material: owner as u32,
                    color: [180,140,84,255], pad: 1f32.to_bits(), ..Default::default()
                }));
            }
        }
        detail.extend_from_within(3..9);
        detail.extend(face(4., 3.5).map(|pos| PropVertex {
            pos, material: 0, normal: [127,0,0,0], ..Default::default()
        }));
        let v = upload(bytemuck::cast_slice(&detail), U::STORAGE);
        let ix = upload(bytemuck::cast_slice(&[0u32,0,0,0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3,4,5,6,7,8]), U::STORAGE);
        let params = upload(&wind_probe_params(0., 2), U::UNIFORM | U::COPY_DST);
        let plants = [2.,10.].map(|z| GpuPropInstance {
            pos: [0.,0.,z], model: eo_props::Model::Tree as u32,
            scale: [1.; 3], ..Default::default()
        });
        let positions = upload(bytemuck::cast_slice(&plants), U::STORAGE | U::COPY_DST);
        let mats = [
            PropMaterial { base: [1.;4], params: [0.85,0.,1.,0.], layer: -1, ..Default::default() },
            PropMaterial { base: [1.;4], params: [0.70,0.,1.,0.], flags: P_BIG | P_TEX, ..Default::default() },
        ];
        let materials = upload(bytemuck::cast_slice(&mats), U::STORAGE);
        let extent = wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 };
        let atlas = d.create_texture(&wgpu::TextureDescriptor {
            label: None, size: extent, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        q.write_texture(atlas.as_image_copy(), &[180,128,192,255], wgpu::TexelCopyBufferLayout {
            offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1),
        }, extent);
        let atlas = atlas.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default()
        });
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor::default());
        let gpu = Gpu::new(d, &crate::props::pr_types_src(), bank, 1, [&params, &positions, &v, &ix],
            &materials, &atlas, &sampler);
        assert!(gpu.plan(&ib, 0, std::iter::empty()).is_none());

        // Use the actual contact query without the screen-space pass.
        let contact = crate::wgsl!("../../rt_contact.wgsl");
        let from = contact.find("fn ct_coincident(").unwrap();
        let end = contact[from..].find("    return reach;\n}").unwrap()
            + from + "    return reach;\n}".len();
        let probe = r#"
@group(1) @binding(0) var<storage,read_write> result: array<vec4f,9>;
fn masked(o: vec3f, mask: u32) -> f32 {
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, mask, 0.001, 9., o, vec3f(1.,0.,0.)));
    while (rayQueryProceed(&rq)) {}
    let h = rayQueryGetCommittedIntersection(&rq);
    return select(-1., h.t, h.kind == RAY_QUERY_INTERSECTION_TRIANGLE);
}
fn blade_id(o: vec3f, d: vec3f, face: u32) -> f32 {
    let h = rt_covered_hit(o, d, 0.005, 9., RAY_FLAG_TERMINATE_ON_FIRST_HIT);
    if (h.kind != RAY_QUERY_INTERSECTION_TRIANGLE) { return -1.; }
    if (h.geometry_index != 0u || h.primitive_index != face) { return -2.; }
    return f32(h.instance_custom_data);
}
@compute @workgroup_size(1)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    let i = 3u * id.x;
    let z = 8. * f32(id.x);
    let d = vec3f(1.,0.,0.);
    let o = vec3f(0.,0.,z+4.);
    let wood = rt_hit_ex(vec3f(0.,0.,z+2.), d, 0.01, 9., false, 0.);
    let blade = rt_hit_ex(o, d, 0.01, 9., true, 0.);
    let shadow = rt_sun_visibility_primary(o, d, 0.01, 9.);
    result[i] = vec4f(rt_local_vis(vec3f(0.,0.,z),d,9.), rt_local_vis(vec3f(0.,0.,z+6.),d,9.),
        select(-1., wood.t, wood.hit), select(-1., shadow.y, blade.hit && shadow.x == 0.));
    let start = o + d * (blade.t - 0.055);
    result[i+1u] = vec4f(masked(o, 127u), masked(o, 128u),
        ct_hit(start,d,0.001,0.12,start,d), blade.n.x);
    result[i+2u] = vec4f(blade.albedo, blade.rough);
    let far = o + 9. * d;
    result[6u+id.x] = vec4f(rt_local_vis(o,d,9.), rt_local_vis(far,-d,9.),
        blade_id(o,d,1u), blade_id(far,-d,1u));
    if (id.x == 0u) {
        let extra = vec3f(0.,0.,5.5);
        let opposite = extra + d * 9.;
        result[8] = vec4f(rt_local_vis(extra,d,9.), rt_local_vis(opposite,-d,9.),
            blade_id(extra,d,2u), blade_id(opposite,-d,2u));
    }
}
"#;
        let probe = format!("{}\n{probe}", &contact[from..end]);
        let source = if cards {
            // Resolve the two real hits on this BLAS through the production
            // lookup. A trunk hit must not become a blade contribution.
            cache::capture_source() + &probe.replace("    let shadow =", r#"
    if (blade.hit) {
        let resolved = lc_surface(blade, o + d * blade.t, 1., bitcast<f32>(lc.settings.w));
    }
    if (wood.hit) {
        let resolved = lc_surface(wood, vec3f(0.,0.,z+2.) + d * wood.t, 1., bitcast<f32>(lc.settings.w));
    }
    let shadow ="#)
        } else {
            module_source(&probe)
        };
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None, source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None, entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false, min_binding_size: None },
            }],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl)], immediate_size: 0,
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: Some(&layout), module: &module, entry_point: Some("probe"),
            compilation_options: Default::default(), cache: None,
        });
        let output = alloc(144, U::STORAGE | U::COPY_SRC);
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &bgl, entries: &[wgpu::BindGroupEntry {
                binding: 0, resource: output.as_entire_binding(),
            }],
        });
        let survey = cards.then(|| alloc(cache::COUNTER_BYTES, U::MAP_READ | U::COPY_DST));
        let submit = |serial, demand: [Demand;2], time: f32, generation, active: [bool;2], expected_builds| {
            let readback = alloc(144, U::MAP_READ | U::COPY_DST);
            q.write_buffer(&params, 0, &wind_probe_params(time, 2));
            // A stale generation must fail even if the slot ID is unchanged.
            let mut current = plants;
            if generation == 8 { current[0].pos[0] -= 0.25; }
            q.write_buffer(&positions, 0, bytemuck::cast_slice(&current));
            let mut pending = std::array::from_fn::<_, 2, _>(|i| {
                (demand[i].camera.max(demand[i].c0) > 0).then_some(Pair {
                    generation: if i == 0 { generation } else { 7 },
                    indices: if i == 0 && generation == 10 { 9 } else { 6 },
                    vertices: if i == 0 && generation == 10 { 9 } else { 6 },
                    ..pair(1+2*i)
                })
            });
            let snapshot = gpu.snapshot((&scene, None, Vec3::ZERO), pose(F_WIND, time, [1., 0.], 0.6, 0.));
            gpu.admit(snapshot, &demand, &mut pending, serial);
            assert_eq!(pending.map(|p| p.is_some()), active);
            let draws = pending.into_iter().enumerate().filter_map(|(i,p)| {
                let first = if i == 0 && generation == 10 { 15 } else { 3 + i as u32 * 6 };
                p.map(|p| (i as u32, p, first, first))
            });
            let plan = gpu.plan(&scene.dyn_buf, serial, draws).unwrap();
            assert_eq!(plan.builds(), expected_builds);
            let mut enc = d.create_command_encoder(&Default::default());
            scene.update_scene(&mut scene.state.lock().unwrap(), &mut enc, Vec3::ZERO, 400_000, false, None, plan);
            // Inspect the final descriptor table before a later queued frame
            // can overwrite it. The independent ray readback below checks its effect.
            {
                let st = scene.state.lock().unwrap();
                let trace = gpu.state.lock().unwrap();
                let tlas = scene.tlas.lock().unwrap();
                assert_eq!(trace.encoded.unwrap().0, serial);
                assert_eq!(trace.cache.len(), active.iter().filter(|&&a| a).count());
                for (i, item) in trace.cache.iter().enumerate() {
                    let src = item.job[0] as usize;
                    assert!(active[src]);
                    assert_eq!(item.pose[1], time.to_bits());
                    assert_eq!(item.owner.pair.generation, if src == 0 { generation } else { 7 });
                    let [at, custom, mask] = observation::placed(&st, &tlas, i, item).unwrap();
                    assert_eq!(at, st.instances.len() + i);
                    assert_eq!(mask, RT_MASK_SCENE as usize);
                    assert_eq!(custom, RT_DYN_BIT as usize | (gpu.bank.layout.instance(1 + 2 * src) / DYN_INST_WORDS));
                }
                for (src, rows) in gpu.bank.rows.iter().enumerate() {
                    for &row in rows {
                        let (original, valid) = observation::original(&st, &tlas, row);
                        assert!(valid);
                        assert_eq!(original.is_some(), !active[src], "frame {serial}, row {row}");
                    }
                }
            }
            if cards {
                scene.observe_lumen_surface_cache(&mut enc);
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, scene.bind_group(), &[]);
                pass.set_bind_group(1, &group, &[]);
                pass.dispatch_workgroups(2, 1, 1);
            }
            enc.copy_buffer_to_buffer(&output, 0, &readback, 0, 144);
            if let Some(counts) = &survey {
                assert!(scene.lumen_surface_cache_counters(&mut enc, counts, 0));
            }
            q.submit([enc.finish()]);
            if let Some(counts) = &survey {
                let raw = crate::read_mapped(&ctx, counts).unwrap();
                let report = scene.lumen_surface_cache_report(Some(&raw));
                let expected = active.iter().filter(|&&on| on).count() as u32;
                let registered = &report["registration_by_class"];
                let coverage = &report["counters"]["coverage_by_class"];
                let leaf = &coverage["leaf"];
                assert_eq!(registered["leaf"]["admitted"], expected, "frame {serial}: {registered}");
                assert_eq!(leaf["lookups"], expected, "frame {serial}: {coverage}");
                assert_eq!(leaf["matched"], expected, "frame {serial}: {coverage}");
                assert_eq!(leaf["captured_texels"].as_u64().unwrap() > 0, expected > 0);
                assert_eq!(coverage["rigid"]["lookups"], expected);
                assert_eq!(coverage["rigid"]["matched"], 0, "frame {serial}: {coverage}");
                assert_eq!(coverage["rigid"]["captured_texels"], 0);
            }
            (serial, generation, active, readback)
        };
        let verify = |(serial, generation, active, readback): (u64, u64, [bool; 2], Buffer)| {
            let result: [[f32;4];9] = bytemuck::pod_read_unaligned(&crate::read_mapped(&ctx, &readback).unwrap());
            let slot_one = (RT_DYN_BIT | (gpu.bank.layout.instance(1) / DYN_INST_WORDS) as u32) as f32;
            let third_face = if generation == 10 { [0.,0.,slot_one,slot_one] } else { [1.,1.,-1.,-1.] };
            assert_eq!(result[8], third_face, "frame {serial}, resized blade must follow the active range");
            for i in 0..2 {
                let [a,b,wood,blade] = result[i*3];
                let [ray,card,contact,n] = result[i*3+1];
                if !active[i] {
                    assert_eq!(result[6+i], [1.,1.,-1.,-1.], "frame {serial}, retired grove {i}");
                    assert_eq!([a,b,wood,blade,ray,card], [0.,0.,-1.,-1.,-1.,-1.]);
                    continue;
                }
                let slot = 1 + 2 * i;
                let custom = (RT_DYN_BIT | (gpu.bank.layout.instance(slot) / DYN_INST_WORDS) as u32) as f32;
                assert_eq!(result[6+i], [0.,0.,custom,custom], "frame {serial}, local shadows {i}, {result:?}");
                assert_eq!([a,b,card], [1.,1.,-1.]);
                assert!((ray - blade).abs() < 0.002 && (contact - 0.055).abs() < 0.002,
                    "frame {serial}, grove {i}, expected blade {blade}, ray {ray}, contact {contact}: {result:?}");
                assert!(n < -0.99 && (blade - (4. + i as f32)).abs() < 0.7);
                assert!((wood - (4. + i as f32)).abs() < 0.7);
                let [r,g,b,rough] = result[i*3+2];
                let decode = |byte: f32| ((byte / 255. + 0.055) / 1.055).powf(2.4);
                for ((actual, pigment), atlas) in [r,g,b].into_iter().zip([180.,140.,84.]).zip([180.,128.,192.]) {
                    let target = decode(pigment) * if i == 0 { 1. } else { decode(atlas) };
                    assert!((actual - target).abs() < 0.008, "{actual} vs {target}");
                }
                assert!((rough - [0.85,0.70][i]).abs() < 0.008);
            }
            result
        };
        let step = |serial, demand, time, generation, active, builds| {
            verify(submit(serial, demand, time, generation, active, builds))
        };
        let camera = Demand { camera: 1, c0: 0 };
        let sun = Demand { camera: 0, c0: 1 };
        let off = Demand::default();
        step(1, [camera,sun], 1., 7, [false;2], 0); // fallback BLASes cold
        let initial = step(2, [camera,sun], 1., 7, [true;2], 2);
        let before = scene.stats().tlas_builds;
        step(3, [sun,camera], 1., 7, [true;2], 0);
        assert_eq!(scene.stats().tlas_builds, before);
        step(4, [off,camera], 1., 7, [false,true], 0);
        let shifted = step(5, [camera,sun], 1., 8, [true;2], 1);
        let restored = step(6, [camera,sun], 1., 9, [true;2], 1);
        assert!((restored[0][3] - shifted[0][3]) > 0.2);
        assert!((restored[0][3] - initial[0][3]).abs() < 0.002);
        let moved = step(7, [camera,camera], 3., 9, [true;2], 2);
        assert!((moved[0][3] - initial[0][3]).abs() > 0.05);
        gpu.park();
        assert_eq!(gpu.report(7)["instances"], 0);
        gpu.idle(8);
        assert!(gpu.report(8)["encoded"].is_null());
        step(9, [off,off], 3., 9, [false;2], 0);
        step(10, [camera,sun], 3., 9, [true;2], 2);
        step(11, [camera,sun], 3., 10, [true;2], 1);
        step(12, [camera,sun], 3., 11, [true;2], 1);
        assert_eq!(gpu.report(12)["allocated_blas_slots"], 2);

        if cards { return; } // The independent burst test below must never map survey counters.
        // No map or CPU fence between submissions. Every readback must
        // retain the shape and pose that belonged to its own TLAS.
        let burst = [
            (10, 1., true, 2), (11, 1., true, 1), (8, 1., true, 1),
            (10, 3., true, 2), (9, 3., false, 0), (9, 3., true, 1),
            (10, 1., true, 2), (9, 3., false, 1), (10, 3., true, 1),
            (9, 1., true, 2), (8, 1., true, 1), (9, 3., true, 2),
        ].into_iter().enumerate().map(|(i, (generation, time, present, builds))| {
            let demand = [if present { camera } else { off }, sun];
            (time, submit(13 + i as u64, demand, time, generation, [present, true], builds))
        }).collect::<Vec<_>>();
        assert!((moved[3][3] - initial[3][3]).abs() > 0.002);
        for (time, proof) in burst {
            let (serial, generation, active, _) = &proof;
            let reference = if time == 3. { &moved } else if *generation == 8 { &shifted } else { &initial };
            let (serial, active) = (*serial, *active);
            let frame = verify(proof);
            for i in 0..2 {
                if active[i] {
                    assert!((frame[3*i][3] - reference[3*i][3]).abs() < 0.002,
                        "frame {serial}, grove {i}, wrong wind pose");
                }
            }
        }
    });
}
