//! (`--micro-shadow`) the material occlusion's shadow over the key light, on the GPU: the
//! WGSL the city's shaders compile (micro_shadow.rs `wgsl`) gives the CPU twin's share of the
//! key over a grid of n.l and occlusion, keeps an open surface's key whole, never brightens,
//! and its occlusion setter keeps the most occluded layer's.

use eo_render::micro_shadow::{micro_shadow, wgsl};
use eo_render::{GpuContext, GpuOptions, read_mapped, wgpu};

const NL: usize = 21; // n.l from -1 to 1
const AO: usize = 11; // occlusion from 0 to 1
const N: usize = NL * AO;

fn ctx() -> GpuContext {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts).expect("a GPU adapter is required")
}

/// The term over the grid (index `i * AO + j`: n.l `i / 10 - 1`, ao `j / 10`), then the
/// setter's result after three layers (0.9, 0.7, 0.95), then 1.0 after a reset.
fn gpu_values() -> Vec<f32> {
    let ctx = ctx();
    let d = &ctx.device;
    let code = format!(
        "{}\n{}",
        wgsl(true),
        format!(
            r#"
        @group(0) @binding(0) var<storage, read_write> out: array<f32, {len}>;
        @compute @workgroup_size(1)
        fn check() {{
            for (var i = 0u; i < {nl}u; i++) {{
                for (var j = 0u; j < {ao}u; j++) {{
                    let nl = f32(i) / 10.0 - 1.0;
                    let ao = f32(j) / 10.0;
                    out[i * {ao}u + j] = lk_micro_shadow(nl, ao);
                }}
            }}
            lk_mat_ao_set(0.9);
            lk_mat_ao_set(0.7);
            lk_mat_ao_set(0.95);
            out[{n}u] = lk_mat_ao;
            lk_mat_ao = 1.0;
            lk_mat_ao_set(1.3);
            out[{n}u + 1u] = lk_mat_ao;
        }}"#,
            len = N + 2,
            nl = NL,
            ao = AO,
            n = N
        )
    );
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("micro shadow"), source: wgpu::ShaderSource::Wgsl(code.into()) });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("check"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = (4 * (N + 2)) as u64;
    let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    ctx.queue.submit([enc.finish()]);
    let bytes = read_mapped(&ctx, &read).unwrap();
    bytes.chunks_exact(4).take(N + 2).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

#[test]
fn micro_shadow_on_the_gpu_is_the_cpu_twin_and_never_brightens() {
    let v = gpu_values();
    for i in 0..NL {
        for j in 0..AO {
            let (nl, ao) = (i as f32 / 10.0 - 1.0, j as f32 / 10.0);
            let g = v[i * AO + j];
            assert!((g - micro_shadow(nl, ao)).abs() < 1e-5, "n.l {nl} ao {ao}: GPU {g}, CPU {}", micro_shadow(nl, ao));
            assert!((0.0..=1.0).contains(&g), "n.l {nl} ao {ao}: {g} outside [0, 1]");
            if j == AO - 1 {
                assert_eq!(g, 1.0, "an open surface keeps the key whole at n.l {nl}");
            }
        }
    }
    // a low light (n.l 0.2) on an occluded texel (ao 0.7) loses more than half the key
    let low = v[12 * AO + 7];
    assert!(low < 0.5 && low > 0.0, "n.l 0.2 ao 0.7: {low}");
    // the setter keeps the most occluded of the layers, and never above 1
    assert!((v[N] - 0.7).abs() < 1e-6, "three layers: {}", v[N]);
    assert_eq!(v[N + 1], 1.0, "a factor above 1 clamps");
}
