// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in ../LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See ../UPSTREAM.json for upstream files, changes and licence details.

//! Visible-normal controls. The material inputs are synthetic records and no
//! visibility, depth, vegetation assets or stochastic opacity are involved.

use crate::{GpuContext, GpuOptions, read_mapped, wgpu};
use anyhow::{Result, ensure};
use glam::{DVec3, Vec3};
use wgpu::BufferUsages as U;

const SHADER: &str = concat!(
    include_str!("hit.wgsl"),
    "\n",
    r#"
struct VisibleProbe {
    normal: vec4f,
    tangent: vec4f,
    flags: vec4u,
}
@group(0) @binding(0) var<storage,read_write> frames: array<VisibleProbe>;

@compute @workgroup_size(64)
fn check_visible_frame(@builtin(global_invocation_id) id: vec3u) {
    let k = id.x;
    if k >= arrayLength(&frames) { return; }
    var pose = FigVoxPose(vec4f(1,0,0,0), vec4f(0,1,0,0), vec4f(0,0,1,0));
    var eye = vec3f(3,4,-5);
    var n = vec3f(0,0,1);
    var t = vec3f(1,0,0);
    var w = 1.;
    var pole = n;
    var pixel = vec2u(960u,540u);
    var phase = 37u;
    var ratio = 0.5;
    var d = vec3f(1.);
    switch k {
        case 0u: { ratio = 0.125; }
        case 1u: {}
        case 2u: { ratio = 0.75; }
        case 3u, 4u: {
            // Exactly opposed sphere sample, both ends of the interval.
            pixel = select(vec2u(970u,482u), vec2u(1001u,595u), k == 4u);
            phase = 19u;
            ratio = 0.;
            eye = select(n,-n,k == 4u);
        }
        case 5u: {
            pose = FigVoxPose(vec4f(-2,0,0,0),vec4f(0,0.4,0,0),vec4f(0,0,1.1,0));
            pixel = vec2u(0u);
            phase = 0u;
        }
        case 6u, 7u: {
            w = select(-1.,1.,k==7u);
            n = normalize(vec3f(1,-2,3));
            t = normalize(vec3f(2,1,0));
            pole = normalize(vec3f(1,2,4));
            d = vec3f(0.961899,0.682069,0.620172);
            ratio = 0.125;
        }
        case 8u, 9u: {
            let a = radians(select(0.25,0.26,k==9u));
            eye = -n;
            ratio = 0.;
            pole = vec3f(sin(a),0.,-cos(a));
        }
        case 10u: { ratio = 1.; eye = n; }
        case 11u: { eye = t; ratio = 0.; }
        case 12u: { eye = vec3f(0.); }
        case 13u: { ratio = -1.; }
        case 14u: { d.z = 0.; }
        case 15u: { pose.row2 = pose.row1; }
        default: {
            let slot = k - 16u;
            pixel = vec2u(832u + (slot & 255u), 412u + (slot >> 8u));
            phase = 19u;
        }
    }
    let s = FigVoxSample(vec4u(91u,5u | 64u | (37u<<16u),0u,1u | (16u<<16u)),
                         vec4f(pole, ratio),vec4f(n,0.));
    let data = FigVoxMapped(vec4f(0.1,0.5,0.04,w),vec4f(n,0.),vec4f(t,w),vec4f(1.));
    let m = fig_vox_mapped(data,pose,0.02,1.);
    let f = fig_vox_visible_scaled(s,fig_vox_surface(s,pose,eye),m,pose,eye,d,pixel,phase);
    let front = dot(m.normal,eye) >= 0.;
    var signed_n = select(-f.normal, f.normal, front);
    if dot(f.normal,eye) <= 0. { signed_n = m.normal; }
    var ok = (dot(signed_n,eye) >= 0.) == front;
    if k < 12u && all(d == vec3f(1.)) {
        let direct = fig_vox_visible_frame(s, data, pose, eye, pixel, phase);
        ok = ok && direct.valid == f.valid && distance(direct.normal,f.normal) < 0.00002
            && distance(direct.tangent,f.tangent) < 0.00002;
    }
    frames[k] = VisibleProbe(vec4f(f.normal, f32(f.valid)), f.tangent,
        vec4u(fig_vox_noise(pixel, phase),select(0u,1u,ok),select(0u,1u,front)));
}
"#
);

#[test]
fn visible_frame_shader_validates() {
    use wgpu::naga;
    let m = naga::front::wgsl::parse_str(SHADER)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(SHADER)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(SHADER)));
}

// The f64 controls use the actual yaw, explicit world coordinates and
// Rodrigues rotation. The shader factors out the common proper rotation.
const NORMAL: [[f32; 3]; 2] = [
    [-0.31736757, -0.24835452, -0.91520375],
    [-0.1429533, -0.500619, -0.8537827],
];
const TANGENT: [[f32; 3]; 2] = [
    [0.78292435, 0.47593135, -0.40064797],
    [0.81152797, 0.43451908, -0.3906604],
];

fn rotate(t: DVec3, n: DVec3, dest: DVec3) -> DVec3 {
    let c = n.cross(dest);
    let axis = c.normalize();
    let (s, k) = c.length().atan2(n.dot(dest)).sin_cos();
    k * t + s * axis.cross(t) + (1. - k) * axis.dot(t) * axis
}

#[test]
fn visible_frame_reference_preserves_signed_uvs_on_back_faces() {
    let scale = DVec3::new(0.961899, 0.682069, 0.620172);
    let yaw = glam::DMat3::from_rotation_y(-0.92530555);
    let n = (yaw * (DVec3::new(1., -2., 3.) / scale)).normalize();
    let t = (yaw * (DVec3::new(2., 1., 0.) * scale)).normalize();
    let axis = (yaw * (DVec3::new(1., 2., 4.) / scale)).normalize();
    let v = (yaw * (DVec3::new(3., 4., -5.) * scale)).normalize();
    assert!(n.dot(v) < 0.);
    let x = rotate(t, n, axis);
    let phi = std::f64::consts::TAU * 41951. / 65535.;
    let z = 1. - 2. * 49109. / 65535.;
    let r = (1.0_f64 - z * z).sqrt();
    let e = DVec3::new(r * phi.cos(), r * phi.sin(), z);
    let alpha = DVec3::new(0.25, 0.25, 1.);
    for (i, w) in [-1., 1.].into_iter().enumerate() {
        let frame = glam::DMat3::from_cols(x, w * axis.cross(x), axis);
        let local = (alpha * (frame.transpose() * v)).normalize();
        let world = frame * (alpha * (local + e)).normalize();
        let u = rotate(t, -n, world);
        assert!(world.dot(v) > 0.);
        let signed = -world;
        let original_n = (scale * (yaw.transpose() * signed)).normalize();
        let original_u = ((yaw.transpose() * u) / scale).normalize();
        let bw = yaw * (original_n.cross(original_u) / scale);
        let restored = bw.cross(signed).normalize();
        assert!(restored.distance(u) < 1e-12);
        assert!((original_n.as_vec3() + Vec3::from_array(NORMAL[i])).length() < 2e-6);
        assert!((original_u.as_vec3() - Vec3::from_array(TANGENT[i])).length() < 2e-6);
    }
}

// Include a 256x256 isotropic sweep. Every normal is returned, so a failed
// seed, tangent orientation or validity bit remains distinguishable.
#[test]
#[ignore = "requires a GPU adapter"]
fn selected_visible_frames_match_world_controls() -> Result<()> {
    let count = 65536_u32 + 16;
    let bytes = 48 * u64::from(count);
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    let device = &ctx.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fig visible normal controls"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("check_visible_frame"),
        compilation_options: Default::default(),
        cache: None,
    });
    let make = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    };
    let dst = make(U::STORAGE | U::COPY_SRC);
    let read = make(U::MAP_READ | U::COPY_DST);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: dst.as_entire_binding(),
        }],
    });
    let mut cmd = device.create_command_encoder(&Default::default());
    {
        let mut pass = cmd.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }
    cmd.copy_buffer_to_buffer(&dst, 0, &read, 0, bytes);
    ctx.queue.submit([cmd.finish()]);
    let results = read_mapped(&ctx, &read)?;
    ensure!(results.len() == bytes as usize);
    let view = Vec3::new(3., 4., -5.).normalize();
    let mut moments = [0f64; 3];
    for (k, b) in results.chunks_exact(48).enumerate() {
        let row: [[u32; 4]; 3] = bytemuck::pod_read_unaligned(b);
        let [x, y, z, v] = row[0].map(f32::from_bits);
        let [a, b, c, w] = row[1].map(f32::from_bits);
        let n = Vec3::new(x, y, z);
        let t = Vec3::new(a, b, c);
        ensure!(
            n.is_finite() && t.is_finite() && w.is_finite(),
            "non-finite frame {k}"
        );
        if (12..16).contains(&k) {
            ensure!(v == 0., "malformed control {k} accepted");
            continue;
        }
        ensure!(
            v == 1. && row[2][2] == 1,
            "invalid selected frame or changed winding {k}"
        );
        ensure!(
            (n.length() - 1.).abs() < 2e-5
                && (t.length() - 1.).abs() < 2e-5
                && n.dot(t).abs() < 2e-5,
            "invalid basis {k}"
        );
        ensure!(
            w == if k == 5 || k == 6 { -1. } else { 1. },
            "wrong tangent handedness {k}"
        );
        let expected = match k {
            0 => Some([-0.0687866, -0.0802711, -0.9943968]),
            1 => Some([-0.1049263, -0.0843348, -0.9908976]),
            2 => Some([-0.0321555, 0.099314, -0.9945365]),
            3 | 10 | 11 => Some([0., 0., 1.]),
            4 => Some([0., 0., -1.]),
            6 | 7 => {
                ensure!(
                    row[2][3] == 0 && (t - Vec3::from_array(TANGENT[k - 6])).length() < 3e-5,
                    "back face tangent {k} {t:?}"
                );
                Some(NORMAL[k - 6])
            }
            8 | 9 => {
                let a = if k == 8 { 0.25_f32 } else { 0.26_f32 }.to_radians();
                ensure!(
                    (t - Vec3::new(a.cos(), 0., a.sin())).length() < 3e-5,
                    "discontinuous +U {k}"
                );
                Some([a.sin(), 0., -a.cos()])
            }
            _ => None,
        };
        if let Some(e) = expected {
            ensure!(
                (n - Vec3::from_array(e)).length() < 3e-5,
                "normal {k} {n:?}"
            );
        }
        let noise = match k {
            3 => [4990, 65535],
            4 => [24165, 0],
            5 => [7000, 6616],
            _ => [41951, 49109],
        };
        if k < 12 {
            ensure!(row[2][..2] == noise, "bad noise {k}");
        } else {
            let dot = f64::from(view.dot(n));
            ensure!(dot >= -1e-5, "inverted sample {k}");
            moments[0] += dot;
            moments[1] += dot * dot;
            moments[2] += u32::from(dot < 0.5) as f64;
        }
    }
    let actual = moments.map(|x| x / 65536.);
    for (a, b) in actual.into_iter().zip([0.6669179, 0.5005268, 0.2502289]) {
        ensure!((a - b).abs() < 0.00015, "visible distribution {actual:?}");
    }
    Ok(())
}
