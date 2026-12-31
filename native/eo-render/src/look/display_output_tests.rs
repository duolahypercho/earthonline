//! Run the shared camera finish on synthetic pixels with the real look uniform.
use bytemuck::Zeroable;
use wgpu::util::DeviceExt;

#[test]
fn display_output_gpu_preserves_sdr_and_separates_clipped_highlights() {
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP display output GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };

    // Feed identical graded whites but different exposed energies into the
    // production finish. A transform of only the clipped RGB cannot pass.
    let source = super::with_shader_features(super::ShaderFeatures::NONE, || {
        format!("{}\n{}\n", super::look_common_source(), super::DISPLAY_SHADER)
    }) + r#"
@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var<storage, read_write> pixels: array<vec4f>;
var<private> skyu: Sky;

@compute @workgroup_size(1)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let sample = pixels[i];
    let gray = vec3f(sample.w);
    if (i < 2u) {
        pixels[i] = vec4f(display_linear(vec3f(0.25, 0.5, 0.75), sample.rgb, sample.w), 1.);
    } else if (i >= 10u) {
        pixels[i] = finish_agx(sample.rgb, vec2f(0.));
    } else {
        pixels[i] = finish_output(gray, sample.rgb);
    }
}
"#;
    let input: [[f32; 4]; 14] = [
        [32., 8., 2., 0.], [32., 8., 2., 1.], // disabled and no current headroom
        [0., 0., 0., 0.], [0.5, 0.5, 0.5, 0.5], [1., 1., 1., 1.],
        [2., 2., 2., 1.], [4., 4., 4., 1.], [16., 16., 16., 1.], [65504., 65504., 65504., 1.],
        [8., 4., 2., 1.],
        [0.18, 0.18, 0.18, 1.], [4., 4., 4., 1.], [16., 16., 16., 1.], [65504., 65504., 65504., 1.],
    ];
    let mut look = super::LookUniform::zeroed();
    look.post2[2] = 1.; // linear target
    look.shadow_tint[3] = 4.; // two stops of display headroom
    let device = &ctx.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("display output test"), source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &module, entry_point: Some("probe"), compilation_options: Default::default(), cache: None,
    });
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::bytes_of(&look), usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let pixels = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::cast_slice(&input), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: pixels.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let table = crate::agx::upload(device);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipeline.get_bind_group_layout(0),
        entries: &crate::agx::bind(&table, vec![
            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: pixels.as_entire_binding() },
        ]),
    });
    let run = || {
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(input.len() as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&pixels, 0, &read, 0, pixels.size());
        ctx.queue.submit([enc.finish()]);
        bytemuck::pod_collect_to_vec::<_, [f32; 4]>(&crate::read_mapped(&ctx, &read).unwrap())
    };
    let out = run();

    for p in &out[..2] {
        assert_eq!(*p, [0.25, 0.5, 0.75, 1.]);
    }
    for &[r, g, b, a] in &out {
        assert_eq!(a, 1.);
        assert!([r, g, b].into_iter().all(|v| (0.0..=4.0).contains(&v)), "{out:?}");
    }
    assert_eq!(out[2], [0., 0., 0., 1.]);
    assert!((out[3][0] - 0.214041).abs() < 1e-5, "mid-gray must be decoded once: {out:?}");
    assert!((out[4][0] - 1.).abs() < 1e-5);
    assert!(out[4..9].windows(2).all(|w| w[0][0] < w[1][0]), "{out:?}");
    assert!(out[5][0] > 1. && out[8][0] > 3.9, "{out:?}");
    for &[r, g, b, _] in &out[3..9] {
        assert!((r - g).abs() < 1e-5 && (g - b).abs() < 1e-5, "{out:?}");
    }
    // The colored excess over the graded white has the source's 4:2:1 ratio.
    let [r, g, b, _] = out[9].map(|c| c - out[4][0]);
    assert!(b > 0. && (r - 2. * g).abs() < 1e-5 && (g - 2. * b).abs() < 1e-5, "{out:?}");

    // A highlight which reached white on the SDR AgX view must retain
    // its relative brightness on a display with extra headroom.
    assert!(out[11][0] > 1. && out[13][0] > 3.9, "{out:?}");
    assert!(out[10..14].windows(2).all(|w| w[0][0] < w[1][0]));
    look.shadow_tint[3] = 0.;
    ctx.queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&look));
    ctx.queue.write_buffer(&pixels, 0, bytemuck::cast_slice(&input));
    let sdr = run();
    assert!((sdr[10][0] - out[10][0]).abs() < 1e-5);
    assert!(sdr[10..].iter().all(|p| p[0] <= 1.00001));

    // Changing paper white moves the diffuse patch. The same display
    // peak must hold for the brightest patch at both ends of the slider.
    for paper in [0.5, 1.5] {
        look.post2[2] = paper;
        look.shadow_tint[3] = 3.0 / paper;
        ctx.queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&look));
        ctx.queue.write_buffer(&pixels, 0, bytemuck::cast_slice(&input));
        let calibrated = run();
        assert!((calibrated[3][0] - 0.214041 * paper).abs() < 1e-5);
        assert!((calibrated[4][0] - paper).abs() < 1e-5);
        assert!((2.99..=3.).contains(&calibrated[13][0]), "{calibrated:?}");
        assert!((2.99..=3.).contains(&calibrated[8][0]), "{calibrated:?}");
        assert!(calibrated[4..9].windows(2).all(|p| p[0][0] < p[1][0]));
    }
}
