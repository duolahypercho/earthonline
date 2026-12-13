//! Drive both production codecs through actual render targets. A software
//! encode/decode round trip misses UNORM rounding and half-float cancellation.

use crate::ambient_bake::{f16_bits, f16_value};
use crate::look::{HDR_FORMAT, ShaderFeatures, sf_select, with_shader_features};
use wgpu::util::DeviceExt;
const PAIRS: [[f32; 3]; 6] = [
    [0.00970; 3],
    [0.00974; 3],
    [0.0; 3],
    [0.00048, 0.0002, 0.0001],
    [0.5, 0.25, 0.125],
    [16.0, 8.0, 4.0],
];
const GAINS: [f32; 3] = [0.352756, 1.0, 35.5];
// Straddle the old shared-tag cuts and the log join by one float32 ULP
// as well as a wider sweep. Keep both weak channels fixed.
const CUTS: [f32; 4] = [1.0 / 512.0, 0.125, 8.0, 63.0 / 4096.0];
const RAMP_LEN: usize = CUTS.len() * 5;
const SAMPLES: usize = PAIRS.len() + 2 * RAMP_LEN;
const COUNT: usize = SAMPLES * GAINS.len() * 3 * 2;
const WIDTH: usize = COUNT + 1024;
const HDR_OFFSET: usize = (WIDTH * 4).next_multiple_of(256);
// The HDR attachment as the raster pass wrote it, before the composite blends into it.
const MID_OFFSET: usize = HDR_OFFSET + (WIDTH * 8).next_multiple_of(256);

const FIXTURE: &str = r#"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}
fn fixture_gain(i: u32) -> f32 {
    return array(0.352756f, 1.0f, 35.5f)[i / SAMPLE_COUNT % 3u];
}
struct Raster {
    @location(0) hdr: vec4f,
    @location(1) diffuse: vec4f,
}
@group(0) @binding(1) var<storage, read> reference_centers: array<f32>;
@fragment fn raster(@builtin(position) p: vec4f) -> Raster {
    let i = u32(p.x);
    if (i >= CASE_COUNT) {
        // Encode every center on the GPU. The second pass reads it back
        // through the texture and adds the decoded value to black.
        let d = vec3f(reference_centers[i - CASE_COUNT]);
        return Raster(vec4f(0., 0., 0., 1.), rc_encode_diffuse(d, 1.));
    }
    let k = i % SAMPLE_COUNT;
    var d: vec3f;
    var direct = vec3f(0.);
    if (k < 6u) {
        d = array(vec3f(.00970), vec3f(.00974), vec3f(0.),
                  vec3f(.00048, .0002, .0001), vec3f(.5, .25, .125), vec3f(16., 8., 4.))[k];
        if (k < 2u) { direct = vec3f(.001); }
    } else {
        let step_i = (k - 6u) % 20u;
        let cut = array(1.0f / 512.0f, 0.125f, 8.0f, 63.0f / 4096.0f)[step_i / 5u];
        let bits = bitcast<u32>(cut);
        let peak = array(cut * (255. / 256.), bitcast<f32>(bits - 1u), cut,
                         bitcast<f32>(bits + 1u), cut * (257. / 256.))[step_i % 5u];
        d = vec3f(peak, .001, .0002);
        if (k >= 26u) { direct = vec3f(.015625, .001, .001); }
    }
    let a = rc_encode_diffuse(d, fixture_gain(i));
    let hdr = rc_preserve_residual(vec4f(d + direct, 1.), d, a, fixture_gain(i));
    return Raster(hdr, a);
}
@group(0) @binding(0) var packed_a: texture_2d<f32>;
@fragment fn replace_diffuse(@builtin(position) p: vec4f) -> @location(0) vec4f {
    let i = u32(p.x);
    let a = textureLoad(packed_a, vec2i(p.xy), 0);
    if (i >= CASE_COUNT) { return vec4f(rc_decode_diffuse(a, 1.), 0.); }
    let w = .5 * f32(i / (SAMPLE_COUNT * 3u) % 3u);
    let red = select(.002, .015625, i % SAMPLE_COUNT >= 6u);
    let traced = select(vec3f(0.), vec3f(red, .003, .005), i >= CASE_COUNT / 2u);
    return vec4f(w * (traced - rc_decode_diffuse(a, fixture_gain(i))), 0.);
}
"#;

fn shader(cache_precision: bool) -> String {
    let features = ShaderFeatures {
        cache_precision,
        dynamic_lighting: true,
        radiance_cache: true,
        ..ShaderFeatures::NONE
    };
    let src = with_shader_features(features, || {
        sf_select(&crate::wgsl!("cache_precision.wgsl"))
    });
    format!("{src}\nconst SAMPLE_COUNT = {SAMPLES}u;\nconst CASE_COUNT = {COUNT}u;\n{FIXTURE}")
}

#[test]
fn cache_precision_attachments_validate() {
    for enabled in [false, true] {
        crate::cache_visibility_test::validate(&shader(enabled));
    }
}

fn draw(ctx: &crate::GpuContext, cache_precision: bool) -> Vec<u8> {
    let device = &ctx.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cache precision"),
        source: wgpu::ShaderSource::Wgsl(shader(cache_precision).into()),
    });
    let extent = wgpu::Extent3d {
        width: WIDTH as u32,
        height: 1,
        depth_or_array_layers: 1,
    };
    let make = |format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let hdr = make(HDR_FORMAT);
    let packed = make(wgpu::TextureFormat::Rgb10a2Unorm);
    let color = hdr.create_view(&Default::default());
    let a = packed.create_view(&Default::default());
    let target = |format, blend| {
        Some(wgpu::ColorTargetState {
            format,
            blend,
            write_mask: wgpu::ColorWrites::ALL,
        })
    };
    let pipe = |entry, targets: &[Option<wgpu::ColorTargetState>]| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets,
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let raster = pipe(
        "raster",
        &[target(hdr.format(), None), target(packed.format(), None)],
    );
    let centers: Vec<_> = (0..1024).map(reference_value).collect();
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cache CPU reference centers"),
        contents: bytemuck::cast_slice(&centers),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let inputs = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &raster.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 1,
            resource: buffer.as_entire_binding(),
        }],
    });
    let add = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    let blend = wgpu::BlendState {
        color: add,
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Zero,
            ..add
        },
    };
    let composite = pipe("replace_diffuse", &[target(hdr.format(), Some(blend))]);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &composite.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&a),
        }],
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (MID_OFFSET + 8 * WIDTH) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    let attach = |view, load| {
        Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })
    };
    {
        let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[attach(&color, clear), attach(&a, clear)],
            ..Default::default()
        });
        pass.set_pipeline(&raster);
        pass.set_bind_group(0, &inputs, &[]);
        pass.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        hdr.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &read,
            layout: wgpu::TexelCopyBufferLayout {
                offset: MID_OFFSET as u64,
                ..Default::default()
            },
        },
        extent,
    );
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[attach(&color, wgpu::LoadOp::Load)],
            ..Default::default()
        });
        pass.set_pipeline(&composite);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    for (tex, offset) in [(&packed, 0), (&hdr, HDR_OFFSET as u64)] {
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    ..Default::default()
                },
            },
            extent,
        );
    }
    ctx.queue.submit([enc.finish()]);
    crate::read_mapped(ctx, &read).unwrap()
}

// Independent double-precision reference. Use the physical join and the
// code join explicitly, then round to the same half-float storage as HDR.
fn reference_code(x: f32) -> u32 {
    let u = (1.0 + 4096.0 * f64::from(x)).log2();
    let q = if x <= 63.0 / 4096.0 {
        96.0 * u
    } else {
        576.0 + (u - 6.0) * 447.0 / 22.0
    };
    q.round() as u32
}

fn reference_value(code: u32) -> f32 {
    let u = if code <= 576 {
        f64::from(code) / 96.0
    } else {
        6.0 + f64::from(code - 576) * 22.0 / 447.0
    };
    let x = ((u.exp2() - 1.0) / 4096.0).min(65504.0);
    f16_value(f16_bits(x as f32))
}

#[test]
fn cache_precision_log_range_is_monotone() {
    assert_eq!(reference_value(0), 0.0);
    assert_eq!(reference_value(576), 63.0 / 4096.0);
    assert_eq!(reference_value(1023), 65504.0);
    for q in 0..1024 {
        let value = reference_value(q);
        assert_eq!(reference_code(value), q);
        assert!(q == 0 || value > reference_value(q - 1));
    }
    let mut last = 0;
    for bits in 0..=0x7bff {
        let x = f16_value(bits);
        let q = reference_code(x);
        assert!(
            q >= last && q < 1024,
            "descending or invalid code {q} for {x}"
        );
        let error = (reference_value(q) - x).abs();
        if (0.009..=0.010).contains(&x) {
            assert!(error < 0.00005, "dim {x}, error {error}");
        }
        if x >= 0.0001 {
            assert!(error <= 0.018 * x, "HDR {x}, error {error}");
        }
        last = q;
    }
}

// One half-float step at the binade of `x`.
fn half_step(x: f32) -> f32 {
    let bits = f16_bits(x.abs());
    f16_value(bits + 1) - f16_value(bits)
}

fn check_code_strip(bytes: &[u8]) {
    let mut last = [0.0; 3];
    for q in 0..1024 {
        let i = COUNT + q as usize;
        let word = u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(word >> 30, 3);
        for (c, previous) in last.iter_mut().enumerate() {
            assert_eq!((word >> (10 * c)) & 1023, q, "channel {c} code {q}");
            let b = HDR_OFFSET + 8 * i + 2 * c;
            let bits = u16::from_le_bytes([bytes[b], bytes[b + 1]]);
            let x = f16_value(bits);
            let expected = reference_value(q);
            assert!(
                x.is_finite() && bits.abs_diff(f16_bits(expected)) <= 1,
                "channel {c} code {q} decoded {x} vs {expected}"
            );
            if q == 0 || q == 1023 {
                assert_eq!(x, expected);
            }
            assert!(
                q == 0 || x > *previous,
                "channel {c} code {q} not increasing"
            );
            *previous = x;
        }
    }
}

#[test]
fn cache_precision_gpu_packed_attachment_preserves_dim_energy() {
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP packed cache GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    assert_eq!(HDR_FORMAT, wgpu::TextureFormat::Rgba16Float);
    let mut samples: Vec<_> = PAIRS
        .iter()
        .copied()
        .enumerate()
        .map(|(k, d)| (d, [if k < 2 { 0.001 } else { 0.0 }; 3]))
        .collect();
    for direct in [[0.0; 3], [0.015625, 0.001, 0.001]] {
        for cut in CUTS {
            let lower = f32::from_bits(cut.to_bits() - 1);
            let upper = f32::from_bits(cut.to_bits() + 1);
            for peak in [cut * (255. / 256.), lower, cut, upper, cut * (257. / 256.)] {
                samples.push(([peak, 0.001, 0.0002], direct));
            }
        }
    }
    assert_eq!(samples.len(), SAMPLES);
    for enabled in [false, true] {
        let bytes = draw(&ctx, enabled);
        if enabled {
            check_code_strip(&bytes);
        }
        let mut boundary = [0.0; 2];
        let mut worst = 0.0_f32;
        // Per store (raster, blend): samples below, on and above the exact value.
        let (mut tally, mut beyond, mut worst_steps, mut bad) = ([[0u32; 3]; 2], 0u32, 0.0_f32, vec![]);
        for i in 0..COUNT {
            let k = i % SAMPLES;
            let (diffuse, direct) = samples[k];
            let gain = GAINS[i / SAMPLES % GAINS.len()];
            let w = 0.5 * ((i / (SAMPLES * GAINS.len())) % 3) as f32;
            let lit = i >= COUNT / 2;
            let red = if k < PAIRS.len() { 0.002 } else { 0.015625 };
            let word = u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
            assert_eq!(word >> 30, 3, "precision={enabled} pixel {i}");
            let scale = 1. / gain;
            for (c, d) in diffuse.into_iter().enumerate() {
                let untouched = direct[c];
                let q = (word >> (10 * c)) & 1023;
                assert_eq!(
                    q,
                    if enabled {
                        reference_code(d)
                    } else {
                        (1023.0 * d / (d + scale)).round() as u32
                    },
                    "precision={enabled} pixel {i} channel {c} gain={gain}"
                );
                let b = HDR_OFFSET + 8 * i + 2 * c;
                let out = f16_value(u16::from_le_bytes([bytes[b], bytes[b + 1]]));
                let t = if lit { [red, 0.003, 0.005][c] } else { 0.0 };
                // Reference from the actual UNORM word, allowing two half-float roundings.
                let decoded = if enabled {
                    reference_value(q)
                } else {
                    scale * q as f32 / (1023 - q) as f32
                };
                let raster = (if enabled { decoded } else { d }) + untouched;
                let delta = w * (t - decoded);
                let expected = raster + delta;
                let tolerance = 2e-7 + 0.0015 * (d + untouched + delta.abs());
                assert!(
                    (out - expected).abs() < tolerance,
                    "precision={enabled} pixel {i} channel {c}: {out} vs {expected}, code={q}"
                );
                if enabled {
                    assert!(out >= 0.0, "negative light at pixel {i} channel {c}: {out}");
                    if k >= PAIRS.len() && c != 0 {
                        // Compare to the first peak of this direct/weight/gain/return group.
                        // Even a single half-float step in a fixed channel indicates coupling.
                        let first = i - (k - PAIRS.len()) % RAMP_LEN;
                        let p = HDR_OFFSET + 8 * first + 2 * c;
                        assert_eq!(
                            &bytes[b..b + 2],
                            &bytes[p..p + 2],
                            "weak channel {c} changed with red at pixel {i}"
                        );
                        if w < 1. || untouched > 0. || lit {
                            assert!(out > 0.0, "lost weak channel {c} at pixel {i}");
                        }
                    }
                    if w == 1. && !lit {
                        // A black probe must leave the unrelated light. It passes two
                        // half-float stores: the raster write of (direct + decode), then
                        // the blend that subtracts decode. Judge each store on its own,
                        // from the attachment as that pass left it, then the sum.
                        let mb = MID_OFFSET + 8 * i + 2 * c;
                        let mid = f16_value(u16::from_le_bytes([bytes[mb], bytes[mb + 1]]));
                        let sum = ((d + untouched) - d) + decoded;
                        let left = mid - decoded;
                        let (s1, s2) = (half_step(sum), half_step(left));
                        for (store, got, exact, step) in [(0, mid, sum, s1), (1, out, left, s2)] {
                            tally[store][if got < exact { 0 } else if got == exact { 1 } else { 2 }] += 1;
                            beyond += (exact - got > 0.5 * step * 1.001) as u32;
                            if (got - exact).abs() > step {
                                bad.push(format!("pixel {i} channel {c} store {store}: {got} vs exact {exact}, step={step}"));
                            }
                        }
                        if (out - untouched).abs() > s1 + s2 {
                            bad.push(format!("pixel {i} channel {c}: direct={untouched} result={out} steps={s1}+{s2}"));
                        }
                        worst_steps = worst_steps.max((out - untouched).abs() / s1);
                        if untouched == 0.0 {
                            assert_eq!(out, 0.0, "diffuse residue at pixel {i} channel {c}");
                        } else {
                            assert!(out > 0.0, "lost direct light at pixel {i} channel {c}");
                        }
                    }
                    if w == 1. && lit && k >= PAIRS.len() {
                        assert!(
                            out > untouched,
                            "lost traced light at pixel {i} channel {c}"
                        );
                    }
                }
                if k == 2 && !lit {
                    assert_eq!(out, 0.0, "black acquired light");
                }
                if k < 2 {
                    // Independent energy target, with no quantized values or gain in it.
                    let ideal = untouched + (1. - w) * d + w * t;
                    worst = worst.max((out - ideal).abs());
                    if enabled {
                        assert!(
                            (out - ideal).abs() < 0.00005,
                            "gain={gain} w={w} traced={t} diffuse={d}: {out} vs {ideal}"
                        );
                    }
                    if gain == GAINS[0] && w == 1. && !lit && c == 0 {
                        boundary[k] = out;
                    }
                }
            }
        }
        eprintln!("cache precision={enabled} HDR boundary={boundary:?} worst dim error={worst}");
        if enabled {
            eprintln!(
                "cache stores below/on/above: raster={:?} blend={:?} beyond half step below={beyond} worst end-to-end={worst_steps} steps",
                tally[0], tally[1]
            );
            assert!(bad.is_empty(), "{} stores out of bound, first {:?}", bad.len(), &bad[..bad.len().min(4)]);
            // Round to nearest never lands more than half a step below. Truncation
            // never lands above. Both at once is neither.
            let above = tally[0][2] + tally[1][2];
            assert!(above == 0 || beyond == 0, "mixed rounding: {above} above, {beyond} beyond half a step below");
        }
        if !enabled {
            assert!(
                boundary[0] > 0.0023 && boundary[1] < -0.0003,
                "legacy 3→4 code transition absent: {boundary:?}"
            );
        }
    }
}
