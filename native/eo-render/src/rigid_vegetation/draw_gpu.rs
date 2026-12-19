//! Optional release-device check of the vertex reader shared by the raster,
//! velocity and sun passes. It uses the checked application payload and
//! exercises a nonzero last visible slot in the final fade view.
use super::*;
use crate::{GpuContext, GpuOptions, props, read_mapped};
use glam::Mat3;
use wgpu::{BufferUsages as U, util::DeviceExt};

fn point(t: super::super::skeleton::Transform, v: Vec3) -> Vec3 {
    Vec3::from_array(t.map(|r| Vec3::new(r[0], r[1], r[2]).dot(v) + r[3]))
}

#[test]
#[ignore = "requires a GPU adapter and the verified optional fig set"]
fn matched_gpu_pose_reads_every_wood_and_blade_vertex() -> Result<()> {
    let f = VerifiedFig::load()?.context("missing verified vegetation set")?;
    let mut prep = Prepared::make(&f, 871, 701, 11, props::INSTANCE_CAPACITY)?;
    let packed = f.packed_leaves(16)?;
    let skel = &prep.draw.skeleton;
    let mut pose = skel.bind_pose();
    let wind = Wind {
        direction_xz: [0.4, -0.9],
        amplitude_m: 0.59,
        speed: 0.73,
        speed_m_s: 9.8,
        seconds: 0.93,
    };
    let mut prior = None;
    for frame in 0..=48 {
        let w = Wind {
            seconds: wind.seconds + frame as f32 / 60.,
            ..wind
        };
        skel.update(&mut pose, 0.7, w, prior)?;
        prior = Some(w);
    }
    ensure!(pose.current()[4] == pose.previous()[4] && pose.current()[5] != pose.previous()[5]);
    let now = point(pose.current()[5], f.joints[5].pivot.into());
    let parent = point(pose.current()[4], f.joints[5].pivot.into());
    ensure!(
        now.distance(parent) < 2e-6,
        "moving leader detached from fixed trunk"
    );
    ensure!(
        f.wood.model().indices[..1046 * 3]
            .chunks_exact(3)
            .all(|tri| {
                let ids = [0, 1, 2].map(|i| f.wood_joints[tri[i] as usize]);
                ids[0] != ids[1] || ids[1] != ids[2]
            }),
        "trunk transitions lost per-vertex attachment"
    );
    let values = bytemuck::cast_slice::<_, u32>(pose.matrices());
    prep.draw.words[HEADER..HEADER + values.len()].copy_from_slice(values);
    let options = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options)?;
    let device = &ctx.device;
    let total = f.wood_joints.len() + f.instances.len() * prep.draw.words[2] as usize;
    let last = props::INSTANCE_CAPACITY * props::VIEWS as u32 - 1;
    // Use the exact fragment material resolver in the same device readback.
    let source = crate::props_yards::draw_wgsl();
    let begin = source
        .find("fn pr_fig_mapped(")
        .context("missing fig surface resolver")?;
    let (resolver, _) = source[begin..]
        .split_once("// fig:end")
        .context("missing fig resolver boundary")?;
    let shader = format!(
        "{}\nconst PR_FIG:bool=true;\n{}\n{}\n{resolver}\nconst LAST:u32={last}u;\n{}",
        super::shader(),
        crate::wgsl!("assembly/skin.wgsl"),
        crate::wgsl!("draw.wgsl"),
        READER
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fig-assembly-contract"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("fig-assembly-contract"),
        layout: None,
        module: &module,
        entry_point: Some("verify_fig"),
        compilation_options: Default::default(),
        cache: None,
    });
    let lamps = super::lamp_buffer(device, &prep.draw.words)?;
    let vbo = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fig-template"),
        contents: bytemuck::cast_slice(&prep.vertices),
        usage: U::STORAGE,
    });
    let mats = materials(23, 11);
    let map_materials = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("fig-verified-surface-slots"),
        contents: bytemuck::cast_slice(&mats),
        usage: U::STORAGE,
    });
    let bytes = total as u64 * 80 + 256 * 8 * 4 + 6 * 16;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fig-pose"),
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    };
    let result = buffer(U::COPY_SRC | U::STORAGE);
    let read = buffer(U::COPY_DST | U::MAP_READ);
    let entries: [wgpu::BindGroupEntry<'_>; 4] =
        [(0, &vbo), (1, &result), (2, &map_materials), (3, &lamps)].map(|(binding, buffer)| {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(2),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(2, &group, &[]);
        pass.dispatch_workgroups((total as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&result, 0, &read, 0, bytes);
    ctx.queue.submit([encoder.finish()]);
    let raw = read_mapped(&ctx, &read)?;
    let mut errors = [0f32; 4];
    let mut moving = 0;
    let mut seen = vec![false; f.instances.len()];
    let (vertices, probes) = raw.split_at(total * 80);
    ensure!(probes.len() == 256 * 32 + 6 * 16);
    let (probes, responses) = probes.split_at(256 * 32);
    // Recover the authored neutral from the original 8-bit palette independently
    // of the f32 gains used by the runtime material table.
    let bark = [153., 149., 139.].map(|s: f64| (((s / 255. + 0.055) / 1.055).powf(2.4)) as f32);
    let tint = [0.135, 0.291, 0.073];
    for (role, entry) in responses.chunks_exact(16).enumerate() {
        let actual: [f32; 4] = bytemuck::pod_read_unaligned(entry);
        for lane in 0..3 {
            let expected = if matches!(role, 3 | 4) {
                tint[lane]
            } else {
                tint[lane] * bark[lane]
            };
            ensure!(
                (actual[lane] - expected).abs() < 2e-5,
                "wrong neutral tint: role {role}, channel {lane}: {} vs {expected}",
                actual[lane]
            );
        }
        ensure!(
            actual[3] == if role == 5 { 1.0 } else { 0.48 },
            "wrong normal scale for role {role}"
        );
    }
    eprintln!("fig mapped neutral, tint and normal checks 6/6 passed");
    for (t, sample) in probes.chunks_exact(32).enumerate() {
        let read: [f32; 8] = bytemuck::pod_read_unaligned(sample);
        let a = t as f32 / 255.;
        let hero = 0.32 + 0.68 * a;
        let expected = [a, a, a, a, hero, hero, 1., 1.];
        ensure!(
            read.iter()
                .zip(expected)
                .all(|(got, want)| (*got - want).abs() < 3e-6),
            "mapped AO mismatch at {t}: {read:?} vs {expected:?}"
        );
    }
    eprintln!("fig AO device checks 256 × 8 passed");
    let mut cursor = vertices.chunks_exact(80);
    let mut check = |source: &super::super::RigidSource,
                     streams: &source::SourceStreams,
                     v: usize,
                     now: super::super::skeleton::Transform,
                     old: super::super::skeleton::Transform,
                     material: u32|
     -> Result<()> {
        let word: [u32; 20] =
            bytemuck::pod_read_unaligned(cursor.next().context("truncated pose readback")?);
        let value = word.map(f32::from_bits);
        let p = Vec3::from_array(source.model().positions[v]);
        let n = Vec3::from_array(streams.normals[v]);
        let t = streams.tangents[v];
        let a = point(now, p);
        let b = point(old, p);
        moving += usize::from(a.distance(b) > 0.000001);
        let matrix = Mat3::from_cols_array_2d(&[0, 1, 2].map(|c| now.map(|r| r[c])));
        let normal = (matrix.inverse().transpose() * n).normalize();
        let tangent = (matrix * Vec3::new(t[0], t[1], t[2])).normalize();
        for (j, q) in [a, b, normal, tangent].into_iter().enumerate() {
            let delta = q.distance(Vec3::from_slice(&value[j * 4..]));
            ensure!(
                delta.is_finite() && delta < 0.00002,
                "invalid fig lane {j}, vertex {v}: {delta}"
            );
            errors[j] = errors[j].max(delta);
        }
        ensure!(
            value[3] == last as f32 && value[7] == material as f32 && value[15] == t[3],
            "incorrect visibility, material or handedness"
        );
        ensure!(
            value[11] == streams.colors[v][0]
                && value[16..18] == source.model().uv0[v]
                && value[18..] == streams.colors[v][1..],
            "UV0 or linear color drift"
        );
        Ok(())
    };
    for (i, &joint) in f.wood_joints.iter().enumerate() {
        let joint = joint as usize;
        check(
            &f.wood,
            &f.wood_streams,
            i,
            pose.current()[joint],
            pose.previous()[joint],
            prep.vertices[i].material,
        )?;
    }
    let width = prep.draw.words[2] as usize;
    for (i, &id) in packed.ids().iter().enumerate() {
        let n = &f.instances[id as usize];
        ensure!(n.source_blade == id && !std::mem::replace(&mut seen[id as usize], true));
        let a = assembly::skin::skin(&packed, i, pose.current())?;
        let b = assembly::skin::skin(&packed, i, pose.previous())?;
        for j in 0..width {
            check(
                &f.leaves,
                &f.leaf_streams,
                width * n.prototype as usize + j,
                a,
                b,
                16,
            )?;
        }
    }
    ensure!(cursor.next().is_none() && seen.iter().all(|v| *v) && moving > f.instances.len());
    eprintln!(
        "fig pose device={} vertices={total} moving={moving} max errors {errors:?}, draw width {} repeats {} words {} vertex bytes {} index bytes {}",
        ctx.info.name,
        prep.batch.width,
        prep.batch.repeats,
        prep.draw.words.len(),
        std::mem::size_of_val(prep.vertices.as_slice()),
        std::mem::size_of_val(prep.indices.as_slice())
    );
    Ok(())
}

const READER: &str = r#"
@group(2) @binding(0) var<storage, read> vertices: array<u32>;
@group(2) @binding(1) var<storage, read_write> results: array<vec4f>;
@group(2) @binding(2) var<storage, read> map_slots: array<vec4f>;
@compute @workgroup_size(64)
fn verify_fig(@builtin(global_invocation_id) id: vec3u) {
    let root = pr_fig_start();
    let nwood = pr_lamps[root + 13u];
    let columns = pr_lamps[root + 2u];
    let n = id.x;
    let total = nwood + columns * pr_lamps[root + 3u];
    if (n >= total) { return; }
    if (n < 6u) {
        let bark = pow((vec3f(153., 149., 139.) / 255.0 + 0.055) / 1.055, vec3f(2.4));
        let c = vec3f(0.135, 0.291, 0.073) * map_slots[n * 4u].rgb * bark;
        results[5u * total + 512u + n] = vec4f(c, map_slots[n * 4u + 2u].z);
    }
    if (n < 256u) {
        let sample = f32(n) / 255.0;
        let i = 5u * total + 2u * n;
        results[i] = vec4f(
            pr_fig_mapped_ao(-12.,  1., sample, true),
            pr_fig_mapped_ao(-13., -1., sample, true),
            pr_fig_mapped_ao(-12., -1., sample, false),
            pr_fig_mapped_ao(-13.,  1., sample, false));
        results[i+1u] = vec4f(
            pr_fig_mapped_ao(12., 1., sample, true),
            pr_fig_mapped_ao(-12., 0., sample, true),
            pr_fig_mapped_ao(12., 1., sample, false),
            pr_fig_mapped_ao(-12., 0., sample, false));
    }
    var raw = LAST;
    var v = n;
    if (n >= nwood) {
        let size = columns * pr_lamps[root];
        raw = LAST * pr_lamps[root + 1u] + (n - nwood) / size;
        v = nwood + (n - nwood) % size;
    }
    let s = 8u * v;
    let pos = bitcast<vec3f>(vec3u(vertices[s], vertices[s+1u], vertices[s+2u]));
    let input = PrPageVertex(pos, vec4f(0.), vec2f(0.), vec4f(0.), vertices[s+6u], bitcast<f32>(vertices[s+7u]));
    let now = pr_fig_vertex(input, raw, false);
    let old = pr_fig_vertex(input, raw, true);
    results[n*5u] = vec4f(now.surface.pos, f32(pr_fig_visible(raw, input.sway)));
    results[n*5u+1u] = vec4f(old.surface.pos, f32(now.surface.material));
    results[n*5u+2u] = vec4f(now.surface.normal.xyz, now.surface.color.r);
    results[n*5u+3u] = now.tangent;
    results[n*5u+4u] = vec4f(now.surface.uv, now.surface.color.gb);
}"#;
