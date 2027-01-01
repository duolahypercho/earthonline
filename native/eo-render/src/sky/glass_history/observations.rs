//! A confirmed shot can inspect the same packed planes as sky resolve.
//! No resource, draw, or copy is added to ordinary play.
use crate::{GpuContext, Renderer};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use wgpu::BufferUsages as B;

const WORDS: usize = 8 + 2 * 24;
const BYTES: u64 = (WORDS * 4) as u64;

fn source((w, h): (u32, u32)) -> String {
    format!(
        "const ACTIVE_SIZE = vec2u({w}u, {h}u);\n{}\n{}",
        crate::wgsl!("resolve.wgsl"),
        crate::wgsl!("observations.wgsl")
    )
}

pub(crate) fn report(ctx: &GpuContext, r: &Renderer, active: Option<(u32, u32)>) -> Result<Value> {
    let status = r.glass_history_status();
    if status["layered_target"] != true {
        let reason = status["fallback_reason"]
            .as_str()
            .unwrap_or("only_single_image_history");
        return Ok(json!({"state":"unavailable","reason":reason}));
    }
    // An unbound or diagnostic view clears this handle before drawing.
    let (target, size) = {
        let lock = r.glass_hit.lock().unwrap();
        let hit = lock
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("lost current glass target"))?;
        (hit.view.clone(), hit.size)
    };
    let (w, h) = active.unwrap_or(size);
    ensure!(
        w > 0
            && h > 0
            && w <= size.0
            && h <= size.1
            && target.texture().width() == size.0 * 3
            && target.texture().height() == size.1 * 4,
        "inconsistent glass history dimensions"
    );

    let d = &ctx.device;
    let label = Some("saved layered glass observations");
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label,
        source: wgpu::ShaderSource::Wgsl(source((w, h)).into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label,
        layout: None,
        module: &shader,
        entry_point: Some("observe_panes"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: BYTES,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(B::STORAGE | B::COPY_SRC | B::COPY_DST);
    let dst = buffer(B::MAP_READ | B::COPY_DST);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&target),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    enc.clear_buffer(&out, 0, None);
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label,
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &dst, 0, BYTES);
    ctx.queue.submit([enc.finish()]);
    decode(&crate::read_mapped(ctx, &dst)?, (w, h))
}

fn decode(bytes: &[u8], (width, height): (u32, u32)) -> Result<Value> {
    ensure!(bytes.len() == BYTES as usize, "truncated pane counts");
    let [
        one,
        excess,
        invalid,
        pairs,
        reflected,
        shifted,
        changed,
        bad,
    ]: [u32; 8] = bytemuck::pod_read_unaligned(&bytes[..32]);
    let pixels = u64::from(width) * u64::from(height);
    let writers = [one, excess, invalid, pairs]
        .into_iter()
        .map(u64::from)
        .sum::<u64>();
    ensure!(
        pixels > 0
            && writers <= pixels
            && bad == 0
            && reflected <= pairs
            && changed <= shifted
            && shifted <= pairs,
        "inconsistent visible glass coverage"
    );
    let sample = |i: usize, count: u32| -> Result<Value> {
        if count == 0 {
            return Ok(Value::Null);
        }
        let off = 32 + 96 * i;
        let data: [[f32; 4]; 6] = bytemuck::pod_read_unaligned(&bytes[off..off + 96]);
        let [
            [x, y, z0, z1],
            [m0, m1, t0, t1],
            [x0, y0, x1, y1],
            [r, g, b, z2],
            [u, v, w, mirror],
            [a, c, d, t],
        ] = data;
        ensure!(
            data.iter().flatten().all(|v| v.is_finite())
                && x >= 0.
                && y >= 0.
                && x.fract() == 0.
                && y.fract() == 0.
                && x < width as f32
                && y < height as f32
                && z0 > 0.
                && z0 < z1
                && z1 < z2
                && m0 > 0.
                && m1 > 0.
                && (0.0..=1.0).contains(&t0)
                && (0.0..=1.0).contains(&t1)
                && (t - t0 * t1).abs() <= 1e-6
                && (mirror == 0. || mirror == m0 || mirror == m1)
                && [r, g, b, u, v, w, a, c, d].iter().all(|n| *n >= 0.)
                && (i == 0 || [u, v, w] != [a, c, d]),
            "invalid layered glass sample"
        );
        Ok(json!({
            "pixel":[x as u32,y as u32],"depth_m":[z0,z1],"opaque_depth_m":z2,
            "mirror_m":[m0,m1],"selected_mirror_m":mirror,"through":[t0,t1],"combined_through":t,
            "front_shift_px":[x0,y0],"rear_shift_px":[x1,y1],"backing_rgb":[r,g,b],
            "straight_term_rgb":[u,v,w],"resolved_term_rgb":[a,c,d],
        }))
    };
    Ok(
        json!({"state":"measured","size":[width,height],"no_writer":pixels-writers,"single":one,
        "more_than_two":excess,"invalid_pair":invalid,"ordered":pairs,"mirror_selected":reflected,
        "nonzero_slab_shift":shifted,"changed_backing":changed,
        "ordered_sample":sample(0,pairs)?,"changed_sample":sample(1,changed)?,
        "scope":"Visible packed panes on the saved draw. The shared resolve evaluates transmitted backing only. Mirror selection does not imply accepted history."}),
    )
}

#[test]
fn lumen_glass_history_observation_rejects_unpaired_depth_and_energy() {
    use wgpu::naga;
    let m = naga::front::wgsl::parse_str(&source((23, 7))).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
    let mut bytes = [0; BYTES as usize];
    assert_eq!(decode(&bytes, (23, 7)).unwrap()["no_writer"], 161);
    bytes[..32].copy_from_slice(bytemuck::cast_slice(&[2u32, 3, 4, 1, 1, 0, 0, 0]));
    assert!(decode(&bytes, (23, 7)).is_err());
    let mut sample = [
        [3f32, 5., 2., 4.],
        [6., 8., 0.5, 0.25],
        [0.; 4],
        [1., 0., 0., 10.],
        [0.125, 0., 0., 6.],
        [0.125, 0., 0., 0.125],
    ];
    bytes[32..128].copy_from_slice(bytemuck::cast_slice(&sample));
    let record = decode(&bytes, (23, 7)).unwrap();
    assert_eq!(record["ordered"], 1);
    assert_eq!(record["ordered_sample"]["combined_through"], 0.125);
    assert!(record["changed_sample"].is_null());
    sample[5][3] = 0.25;
    bytes[32..128].copy_from_slice(bytemuck::cast_slice(&sample));
    assert!(decode(&bytes, (23, 7)).is_err());
    assert!(decode(&bytes[4..], (23, 7)).is_err());
}
