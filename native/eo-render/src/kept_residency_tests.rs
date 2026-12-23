//! `--keep-residency-set` (vendored HAL, `metal/residency_kept.rs`): which list gets which set
//! (on the processor), and rays against structures that come and go (on the GPU).

use crate::pipeline_threads::set_keep_residency_set;
use std::cell::Cell;
use std::sync::Arc;
use wgpu_hal::metal::{KEPT_SET_LOOKUPS, KeptSets, STEADY_LOOKUPS, STEADY_WORTH, Steady, residency_sets_made};

#[test]
fn a_set_is_made_again_only_when_its_list_changes() {
    let made = Cell::new(0);
    let mut sets = KeptSets::<Vec<usize>>::default();
    let mut get = |sets: &mut KeptSets<Vec<usize>>, list: &[usize]| {
        sets.get(list.iter().copied(), || {
            made.set(made.get() + 1);
            list.to_vec()
        })
    };
    let first = get(&mut sets, &[1, 2, 3]);
    assert!(Arc::ptr_eq(&first, &get(&mut sets, &[1, 2, 3])));
    assert_eq!(made.get(), 1);
    // Order and repeats are not a change.
    assert!(Arc::ptr_eq(&first, &get(&mut sets, &[3, 1, 2, 1, 3])));
    // The same count with one structure changed, one more, one fewer.
    for (i, list) in [&[1, 2, 4][..], &[1, 2, 3, 4], &[1, 2]].into_iter().enumerate() {
        assert_eq!(*get(&mut sets, list), list);
        assert_eq!(made.get(), 2 + i);
    }
    // Two lists in turn both stay.
    for _ in 0..3 * KEPT_SET_LOOKUPS {
        get(&mut sets, &[7]);
        get(&mut sets, &[8]);
    }
    assert_eq!((made.get(), sets.len()), (6, 2));
    // A list no longer asked for leaves, with its hold on the structures.
    let gone = get(&mut sets, &[9]);
    for _ in 0..KEPT_SET_LOOKUPS {
        get(&mut sets, &[7]);
    }
    assert_eq!(Arc::strong_count(&gone), 1, "a dropped structure stayed held");
    assert_eq!(sets.len(), 1);
}

#[test]
fn every_member_of_a_list_is_in_the_steady_set_or_the_rest() {
    let mut steady = Steady::default();
    // 100 structures that stay, one that changes every time, and two lists in turn.
    let stay: Vec<usize> = (1..=100).collect();
    let mut remade = 0;
    for turn in 0..10 * STEADY_LOOKUPS as usize {
        let mut list = stay.clone();
        list.push(1000 + turn % 3);
        if turn % 2 == 0 {
            list.push(2000);
        }
        list.push(1); // named twice
        let parts = steady.split(list.iter().copied());
        remade += u32::from(parts.base_changed);
        for m in &list {
            assert!(steady.base().contains(m) || parts.rest.contains(m), "turn {turn}: {m} is in neither");
        }
        assert!(parts.rest.iter().all(|m| list.contains(m) && !steady.base().contains(m)));
        if turn >= STEADY_LOOKUPS as usize {
            assert_eq!(steady.base(), stay, "turn {turn}");
            assert!(parts.rest.len() <= 2, "turn {turn}: {:?}", parts.rest);
        }
    }
    assert_eq!(remade, 1, "a churning list made the steady set again");
    // A structure that goes leaves the steady set at the next look; few newcomers wait in the rest.
    let less: Vec<usize> = (2..=100).chain(3000..3000 + STEADY_WORTH).collect();
    for _ in 0..2 * STEADY_LOOKUPS {
        let parts = steady.split(less.iter().copied());
        assert!(less.iter().all(|m| steady.base().contains(m) || parts.rest.contains(m)));
    }
    assert!(!steady.base().contains(&1), "a destroyed structure stayed");
}

const RAY: &str = r#"
enable wgpu_ray_query;
@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var<storage, read_write> hit: array<f32>;
@compute @workgroup_size(1) fn main() {
    var q: ray_query;
    rayQueryInitialize(&q, scene, RayDesc(0u, 0xffu, 0.001, 100.0, vec3f(0.0), vec3f(0.0, 0.0, -1.0)));
    while rayQueryProceed(&q) {}
    let h = rayQueryGetCommittedIntersection(&q);
    hit[0] = select(h.t, -1.0, h.kind == RAY_QUERY_INTERSECTION_NONE);
}
"#;

fn buffer(d: &wgpu::Device, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
}

/// Traces one ray at a scene of bodies that come and go. Returns each trace's distance and
/// the sets made for it.
fn traced(ctx: &crate::GpuContext) -> Vec<(f32, u64)> {
    let d = &ctx.device;
    let size = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: 3,
        index_format: None,
        index_count: None,
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    // A triangle across the ray at `depth`.
    let body = |depth: f32| {
        let blas = d.create_blas(
            &wgpu::CreateBlasDescriptor { label: None, flags: wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD, update_mode: wgpu::AccelerationStructureUpdateMode::Build },
            wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
        );
        let corners = buffer(d, 36, wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST);
        ctx.queue.write_buffer(&corners, 0, bytemuck::cast_slice(&[-1.0, -1.0, -depth, 1.0, -1.0, -depth, 0.0, 1.0, -depth]));
        let mut enc = d.create_command_encoder(&Default::default());
        enc.build_acceleration_structures(
            std::iter::once(&wgpu::BlasBuildEntry {
                blas: &blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                    size: &size, vertex_buffer: &corners, first_vertex: 0, vertex_stride: 12, index_buffer: None, first_index: None, transform_buffer: None, transform_buffer_offset: None,
                }]),
            }),
            std::iter::empty::<&wgpu::Tlas>(),
        );
        ctx.queue.submit([enc.finish()]);
        blas
    };
    let mut scene = d.create_tlas(&wgpu::CreateTlasDescriptor { label: None, max_instances: 2, flags: wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD, update_mode: wgpu::AccelerationStructureUpdateMode::Build });
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("kept-ray"), source: wgpu::ShaderSource::Wgsl(RAY.into()) });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: None, compilation_options: Default::default(), cache: None });
    let hit = buffer(d, 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let out = buffer(d, 4, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);

    let mut got = Vec::new();
    let mut trace = |scene: &mut wgpu::Tlas, bodies: &[&wgpu::Blas], build: bool| {
        if build {
            for i in 0..2 {
                scene[i] = bodies.get(i).map(|b| wgpu::TlasInstance::new(b, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 0, 0xff));
            }
        }
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: scene.as_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: hit.as_entire_binding() },
        ] });
        let before = residency_sets_made();
        let mut enc = d.create_command_encoder(&Default::default());
        if build {
            enc.build_acceleration_structures(std::iter::empty::<&wgpu::BlasBuildEntry>(), std::iter::once(&*scene));
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&hit, 0, &out, 0, 4);
        ctx.queue.submit([enc.finish()]);
        out.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        d.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let t = bytemuck::pod_read_unaligned(&out.slice(..).get_mapped_range().expect("range"));
        out.unmap();
        got.push((t, residency_sets_made() - before));
    };
    let (far, near) = (body(3.0), body(1.0));
    trace(&mut scene, &[&far, &near], true);
    trace(&mut scene, &[&far, &near], false);
    // Drop the near body, add another between, and free the dropped one.
    let middle = body(2.0);
    trace(&mut scene, &[&far, &middle], true);
    drop(near);
    trace(&mut scene, &[&far, &middle], false);
    drop(middle);
    trace(&mut scene, &[&far], true);
    got
}

/// The switch is process-wide: run it alone.
#[test]
#[ignore = "requires a GPU adapter; traces rays"]
fn kept_residency_sets_trace_what_fresh_ones_do() {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    set_keep_residency_set(false);
    let fresh = traced(&ctx);
    set_keep_residency_set(true);
    let kept = traced(&ctx);
    set_keep_residency_set(false);
    let distances = |v: &[(f32, u64)]| v.iter().map(|x| x.0).collect::<Vec<_>>();
    println!("fresh {fresh:?}\nkept {kept:?}");
    assert_eq!(distances(&fresh), [1.0, 1.0, 2.0, 2.0, 3.0]);
    assert_eq!(distances(&kept), distances(&fresh));
    let made = |v: &[(f32, u64)]| v.iter().map(|x| x.1).collect::<Vec<_>>();
    assert_eq!(made(&fresh), [1, 1, 1, 1, 1], "a set for every submit with rays");
    assert_eq!(made(&kept), [1, 0, 1, 0, 1], "a set only for a changed list");
}
