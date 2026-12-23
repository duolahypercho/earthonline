//! The map in small tiles against the map in the usual ones. Needs a GPU.
use super::super::core_skip_tests::Rig;
use super::super::stacks::tests::{CURVES, least_ms, scalp};
use super::super::{ActiveDraw, STRAND_DOM_SIZE};
use super::*;
use crate::read_mapped;

thread_local! {
    pub(super) static ASKED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Draws the map; every texel's nearest depth and four densities.
fn map(rig: &Rig, draws: &[ActiveDraw]) -> Vec<[u32; 5]> {
    let d = &rig.ctx.device;
    let source = format!(
        "@group(0) @binding(0) var depth: texture_depth_2d;
        @group(0) @binding(1) var slabs: texture_2d<f32>;
        @group(0) @binding(2) var<storage, read_write> out: array<f32>;
        @compute @workgroup_size(8, 8) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {{
            let at = (id.y * {STRAND_DOM_SIZE}u + id.x) * 5u;
            let slab = textureLoad(slabs, id.xy, 0);
            out[at] = textureLoad(depth, id.xy, 0);
            out[at + 1u] = slab.x;
            out[at + 2u] = slab.y;
            out[at + 3u] = slab.z;
            out[at + 4u] = slab.w;
        }}"
    );
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(STRAND_DOM_SIZE).pow(2) * 20,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let (found, out) = (buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC), buffer(wgpu::BufferUsages::MAP_READ));
    let view = |view| wgpu::BindingResource::TextureView(view);
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: view(&rig.strands.dom_depth_view) },
            wgpu::BindGroupEntry { binding: 1, resource: view(&rig.strands.dom_slab_view) },
            wgpu::BindGroupEntry { binding: 2, resource: found.as_entire_binding() },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    rig.strands.encode_dom(&mut enc, draws);
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(STRAND_DOM_SIZE / 8, STRAND_DOM_SIZE / 8, 1);
    }
    enc.copy_buffer_to_buffer(&found, 0, &out, 0, out.size());
    rig.ctx.queue.submit([enc.finish()]);
    bytemuck::pod_collect_to_vec(&read_mapped(&rig.ctx, &out).unwrap())
}

#[test]
fn small_tiles_draw_the_same_map() {
    let Some(rig) = Rig::new() else { return };
    rig.strands.upload_grooms(&rig.ctx.device, &rig.ctx.queue, &[scalp(CURVES)]);
    rig.prepare_near(1.5, crate::camera::GAME_NEAR_M);
    // One step of the simulation, then the same strands for every map.
    let mut enc = rig.ctx.device.create_command_encoder(&Default::default());
    rig.strands.encode_sim_and_dom(&mut enc);
    rig.ctx.queue.submit([enc.finish()]);
    let draws = rig.strands.state.lock().unwrap().active_draws.clone();
    let passes = wgpu_hal::metal::small_tile_passes;
    let mut ms = [f64::INFINITY; 2];
    let mut maps = vec![];
    for _ in 0..3 {
        for (small, ms) in [false, true].into_iter().zip(&mut ms) {
            ASKED.set(Some(small));
            let before = passes();
            maps.push(map(&rig, &draws));
            assert_eq!(passes() - before, if small { 2 } else { 0 }, "passes in small tiles");
            *ms = ms.min(least_ms(&rig, &|enc, _, _| rig.strands.encode_dom(enc, &draws)));
        }
    }
    let hair = maps[0].iter().filter(|t| f32::from_bits(t[0]) < 1.0).count();
    assert!(hair > 1000, "{hair} texels hold hair");
    for (i, other) in maps.iter().enumerate().skip(1) {
        let differ = maps[0].iter().zip(other).filter(|(a, b)| a != b).count();
        assert_eq!(differ, 0, "texels of map {i} with other bits");
    }
    eprintln!("{hair} texels with hair, the same bits in {} maps; {:.2} ms in the usual tiles, {:.2} in small ones", maps.len(), ms[0], ms[1]);
}

#[test]
fn small_tiles_switch_is_registered_and_the_mark_is_the_librarys() {
    assert!(SWITCHES.iter().all(|s| super::super::accepts(s)));
    ASKED.set(Some(true));
    assert!(labels().iter().all(|label| label.contains(wgpu_hal::metal::SMALL_TILES_LABEL_MARK)));
    ASKED.set(Some(false));
    assert!(labels().iter().all(|label| !label.contains('[')));
}
