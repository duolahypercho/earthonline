// SPDX-License-Identifier: Apache-2.0
use crate::{GpuContext, GpuOptions, read_mapped};
use glam::{Vec3, vec3};

const SOURCE: &str = include_str!("lock_clearance.wgsl");
const CHECK: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<vec4f>;

fn probe(rest: vec3f, posed: vec3f, attrs: vec4u, joint: u32, flags: u32, spine: mat3x4f) -> vec4f {
    let eyes = vec4f(0., 0., 0.0875, 0.25);
    let enabled = (flags & HERO_JOB_LOCK_CLEARANCE) != 0u
        && lock_tip(attrs, joint, eyes.w, eyes.y - rest.y);
    if !enabled {
        return vec4f(posed, 0.);
    }
    return vec4f(lock_clearance(rest, posed, eyes, spine), 1.);
}

@compute @workgroup_size(1)
fn check() {
    let identity = mat3x4f(vec4f(1.,0.,0.,0.), vec4f(0.,1.,0.,0.), vec4f(0.,0.,1.,0.));
    let tilted = mat3x4f(vec4f(0.,-1.,0.,0.075), vec4f(1.,0.,0.,0.02), vec4f(0.,0.,1.,-0.035));
    let lock = vec4u(8u, 110u, 1u, 0x86u);
    let wisp = vec4u(1u, 110u, 1u, 0x86u);
    let rest = vec3f(0.12, -0.14, 0.);
    let down = rest - vec3f(0., 0.04, 0.);
    let released = rest + vec3f(0., 0.04, 0.);
    let rotated = vec3f(0.215, 0.14, -0.035);
    let active_flag = LOCK_MASK;
    out[0] = probe(rest, rest, lock, 5u, active_flag, identity);
    out[1] = probe(rest, down, lock, 5u, active_flag, identity);
    out[2] = probe(rest, released, lock, 5u, active_flag, identity);
    out[3] = probe(vec3f(0., 0.05, 0.), down, lock, 5u, active_flag, identity);
    out[4] = probe(rest, down, lock, 5u, 0u, identity);
    out[5] = probe(rest, down, lock, 4u, active_flag, identity);
    out[6] = probe(rest, down, vec4u(2u, 110u, 1u, 0x87u), 5u, active_flag, identity);
    out[7] = probe(rest, down, wisp, 5u, active_flag, identity);
    out[8] = probe(rest, rotated, lock, 5u, active_flag, tilted);
    out[9] = probe(rest, rotated + vec3f(0.04, 0., 0.), lock, 5u, active_flag, tilted);
    out[10] = probe(rest, vec3f(0.07,-0.14,0.), lock, 5u, active_flag, identity);
    let middle = vec3f(0.12, -0.25 * (0.065 + 0.5) * 0.5, 0.);
    out[11] = probe(middle, middle - vec3f(0.,0.04,0.), lock, 5u, active_flag, identity);
}"#;

fn readback(ctx: &GpuContext, source: String) -> Vec<[f32; 4]> {
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lock clearance"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("check"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = 12 * 16;
    let buffer = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    ctx.queue.submit([enc.finish()]);
    read_mapped(ctx, &read)
        .unwrap()
        .chunks_exact(16)
        .map(|v| std::array::from_fn(|i| f32::from_le_bytes(v[i * 4..i * 4 + 4].try_into().unwrap())))
        .collect()
}

#[test]
fn portrait_lock_clearance_tracks_the_torso_and_respects_the_attachment() {
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP hair clearance GPU test: {e}");
            return;
        }
        Err(e) => panic!("GPU context: {e}"),
    };
    let mask = super::HERO_JOB_LOCK_CLEARANCE;
    let rows = readback(
        &ctx,
        format!("const LOCK_MASK: u32 = {mask}u;\n{SOURCE}\n{CHECK}"),
    );
    assert_eq!(rows.len(), 12);
    let p = |i: usize| Vec3::from_slice(&rows[i]);
    let rest = vec3(0.12, -0.14, 0.);
    let down = rest - Vec3::Y * 0.04;
    let rot = |q: Vec3| vec3(-q.y + 0.075, q.x + 0.02, q.z - 0.035);
    assert!(p(0).distance(rest) < 1e-5);
    assert!(p(2).distance(rest + Vec3::Y * 0.04) < 1e-5);
    for i in 3..=6 {
        assert_eq!(rows[i][3], 0.);
        assert!(p(i).distance(down) < 1e-5);
    }
    // A descending lock clears most of a 40 mm drop. The same support
    // follows a rotated spine, including flyaways and the previous pose.
    let lift = p(1).y - down.y;
    assert!((0.030..=0.0401).contains(&lift));
    assert!(p(7).distance(p(1)) < 1e-5);
    assert!(p(8).distance(rot(rest)) < 1e-5);
    assert!(p(9).distance(rot(p(1))) < 1e-5);
    assert!(p(10).x > 0.09 && p(10).x < 0.115);
    let part = p(11).y + 0.25 * (0.065 + 0.50) * 0.5 + 0.04;
    assert!(part > 0. && part < lift);
}
