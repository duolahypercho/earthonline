//! EO_TEST_SCALP_REPLAY=1 after a failed byte comparison. Inspect only the first
//! failing pixel and the live lists of the failed draw. Never rerun the simulation.
use super::*;

const MAX: u32 = 512;
const HEADER: u32 = 6;
const STRIDE: u32 = 8;

// Reuse the actual order bindings and texel/over functions. Group 1 binds a private
// report at args and the original shaded texture. No writes to the stack buffers.
pub(super) fn source(list: u32) -> String {
    stacks_order_source(list)
        + r#"
@compute @workgroup_size(1)
fn inspect_pixel() {
    let x = args[0];
    let y = args[1];
    let held = vec4f(unpack2x16float(args[2]), unpack2x16float(args[3]));
    let tile = (y / 8u) * columns() + x / 8u;
    let pixel = tile * SK_LISTS + (y % 8u) * 8u + x % 8u;
    let first = bases[pixel];
    let end = bases[pixel + 1u];
    args[0] = first;
    args[1] = end;
    args[2] = pixel;
    args[3] = size.sections;
    if (first >= end || end > arrayLength(&sorted) || end - first > (arrayLength(&args) - 6u) / 8u) {
        return;
    }
    args[4] = placed[first].x;
    args[5] = placed[first].y;
    var color = held.rgb;
    for (var i = first; i < end; i++) {
        let p = 6u + 8u * (i - first);
        let src = texel(i);
        let tag = tags[sorted[i]];
        color = over(src, color);
        args[p] = tag.x;
        args[p + 1u] = tag.y;
        args[p + 2u] = pack2x16float(color.rg);
        args[p + 3u] = pack2x16float(vec2f(color.b, held.a));
        for (var c = 0u; c < 4u; c++) {
            args[p + 4u + c] = bitcast<u32>(src[c]);
        }
    }
}

struct ReplayVertex {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(flat) slot: u32,
}
@vertex fn replay_vs(@builtin(vertex_index) i: u32, @builtin(instance_index) slot: u32) -> ReplayVertex {
    return ReplayVertex(vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.), slot);
}
@vertex fn replay_depth_vs(@builtin(vertex_index) i: u32, @builtin(instance_index) slot: u32) -> ReplayVertex {
    return ReplayVertex(vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 1., 1.), slot);
}
@fragment fn replay_fs(in: ReplayVertex) -> @location(0) vec4f {
    return texel(in.slot);
}
@fragment fn replay_discard_fs(in: ReplayVertex) -> @location(0) vec4f {
    let src = texel(in.slot);
    if (src.a >= 0.99 || src.a <= 0.) { discard; }
    return src;
}
"#
}

// Destination FMA, source FMA, separate products. Match cut() in stacks.wgsl.
fn blend_models(s: f32, a: f32, dst: [f32; 3]) -> [f32; 3] {
    let cut = |v: f32| {
        if v.abs() < 1.0 / 16384.0 {
            (v * 16777216.0).trunc() / 16777216.0
        } else {
            f32::from_bits(v.to_bits() & 0xffffe000)
        }
    };
    let weight = 1.0 - a;
    [
        cut(dst[0].mul_add(weight, s * a)),
        cut(s.mul_add(a, dst[1] * weight)),
        cut(dst[2] * weight + s * a),
    ]
}

// Compare all RGB words after each list, including the channels that already match.
fn check_rounding(bad: &[usize], raw: &[u32], under: &[u8], reference: &[u8], actual: &[u8]) {
    let mut checked = 0;
    let mut ordered = [0usize; 3];
    let mut tiled = [0usize; 3];
    for (&p, r) in bad
        .iter()
        .zip(raw.chunks_exact((HEADER + MAX * STRIDE) as usize))
    {
        let count = r[1].saturating_sub(r[0]);
        if count == 0 || count > MAX {
            continue;
        }
        checked += 1;
        for c in 0..3 {
            let start = p * 8 + 2 * c;
            let channel = |s: &[u8]| u16::from_le_bytes([s[start], s[start + 1]]);
            let mut dst = [crate::scene_light::f16_to_f32(channel(under)); 3];
            for row in r[HEADER as usize..]
                .chunks_exact(STRIDE as usize)
                .take(count as usize)
            {
                let a = f32::from_bits(row[7]);
                let s = f32::from_bits(row[4 + c]);
                dst = blend_models(s, a, dst);
            }
            for (i, v) in dst.into_iter().enumerate() {
                ordered[i] += usize::from(f32_to_f16_bits(v) != channel(reference));
                tiled[i] += usize::from(f32_to_f16_bits(v) != channel(actual));
            }
        }
    }
    eprintln!(
        "scalp rounding {checked}/{} pixels, differing RGB channels [destination FMA, source FMA, separate] ordered={ordered:?} tiled={tiled:?}",
        bad.len()
    );
}

type Pixel = [u16; 4];

struct BlendCase {
    rank: usize,
    seed: Pixel,
    expected: [Pixel; 3],
}

fn predict(row: &[u32], seed: Pixel) -> [Pixel; 3] {
    // The ordered pipeline writes RGB only. Predict all four stored lanes.
    let mut expected = [seed; 3];
    for c in 0..3 {
        let d = crate::scene_light::f16_to_f32(seed[c]);
        let values = blend_models(f32::from_bits(row[4 + c]), f32::from_bits(row[7]), [d; 3]);
        for (out, value) in expected.iter_mut().zip(values) {
            out[c] = f32_to_f16_bits(value);
        }
    }
    expected
}

fn cases(rank: usize, row: &[u32], prior: Pixel) -> Vec<BlendCase> {
    let mut cases = Vec::new();
    let alpha = f32::from_bits(row[7]);
    if !(alpha > 0. && alpha < 0.99) || row[4..7].iter().any(|&v| !f32::from_bits(v).is_finite()) {
        return cases;
    }
    // Start with the actual ordered prefix. RGB blends independently, so
    // one sweep of positive normal half words covers all three channels.
    // Any disagreement separates at least two model pairs, leaving at
    // most one more useful seed. Never spend a draw on a three-way tie.
    let mut seen = [false; 3];
    for seed in std::iter::once(prior).chain((0x0400..=0x7bff).map(|v| [v, v, v, prior[3]])) {
        let expected = predict(row, seed);
        let [d, s, p] = expected;
        let differs = [d != s, d != p, s != p];
        if (0..3).any(|i| differs[i] && !seen[i]) {
            cases.push(BlendCase {
                rank,
                seed,
                expected,
            });
            for i in 0..3 {
                seen[i] |= differs[i];
            }
            if seen == [true; 3] {
                break;
            }
        }
    }
    cases
}

#[test]
fn scalp_replay_blend_discriminators() {
    // Captured rank 3 and its ordered prefix. Only blue separates the
    // destination FMA from the two other models for this source.
    let mut row = [0, 0, 0, 0, 0x3d440200, 0x3d6825b7, 0x3d767060, 0x3dcd13c0];
    let prior = [0x2c58, 0x2855, 0x4d5c, 0x530e];
    let actual = cases(3, &row, prior);
    let d = [0x2c37, 0x289f, 0x4cd2, prior[3]];
    let s = [0x2c37, 0x289f, 0x4cd3, prior[3]];
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].seed, prior);
    assert_eq!(actual[0].expected, [d, s, s]);

    // A different red channel also separates the two other models.
    row[4] = 0.1f32.to_bits();
    let synthetic = cases(0, &row, prior);
    assert_eq!(synthetic.len(), 2);
    assert_eq!(synthetic[1].seed, [0x2199, 0x2199, 0x2199, prior[3]]);
    assert_eq!(
        synthetic[1].expected.map(|p| p[0]),
        [0x2514, 0x2514, 0x2515]
    );
    row[7] = 0.99f32.to_bits();
    assert!(cases(0, &row, prior).is_empty());
    assert!(cases(0, &[0; 8], prior).is_empty());
    // An active black fragment with an exact half weight separates no models.
    let mut tie = [0; 8];
    tie[7] = 0.5f32.to_bits();
    assert!(cases(0, &tie, prior).is_empty());
}

pub(super) fn first_pixel(
    rig: &Rig,
    stacks: &Stacks,
    used: u32,
    under: &[u8],
    reference: &[u8],
    actual: &[u8],
) {
    if std::env::var_os("EO_TEST_SCALP_REPLAY").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return;
    }
    if used == 0 {
        eprintln!("scalp replay unavailable: no ranked fragments on fallback");
        return;
    }
    let Some(pixel) = reference
        .chunks_exact(8)
        .zip(actual.chunks_exact(8))
        .position(|(a, b)| a != b)
    else {
        return;
    };
    let x = pixel as u32 % SIZE.0;
    let y = pixel as u32 / SIZE.0;
    let at = pixel * 8;
    let background = &under[at..at + 8];
    let d = &rig.ctx.device;
    let q = &rig.ctx.queue;
    let report = words(
        d,
        "scalp replay",
        HEADER + MAX * STRIDE,
        U::STORAGE | U::COPY_SRC | U::COPY_DST,
    );

    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("scalp test replay"),
        source: wgpu::ShaderSource::Wgsl(source(stacks.list).into()),
    });
    let bg_layout = layout(
        d,
        "scalp replay",
        &[
            (0, S::COMPUTE, storage(false)),
            (
                1,
                S::COMPUTE | S::FRAGMENT,
                texture(wgpu::TextureSampleType::Float { filterable: false }),
            ),
        ],
    );
    let bg = bind(
        d,
        &bg_layout,
        &[
            (0, report.as_entire_binding()),
            (1, wgpu::BindingResource::TextureView(&stacks.shaded_view)),
        ],
    );
    let order_bg = stacks
        .target
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .order
        .clone();
    let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&stacks.order_bgl), Some(&bg_layout)],
        immediate_size: 0,
    });
    let inspect = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("inspect_pixel"),
        compilation_options: ordered_blend_options(),
        cache: None,
    });
    // Read bounded lists from the failing draw. No extra rasterization or
    // shader substitution can change the inputs to this rounding comparison.
    let bad: Vec<_> = reference
        .chunks_exact(8)
        .zip(actual.chunks_exact(8))
        .enumerate()
        .filter_map(|(i, (a, b))| (a != b).then_some(i))
        .take(128)
        .collect();
    let inputs: Vec<[u32; 4]> = bad
        .iter()
        .map(|&i| {
            let [rg, ba] = bytemuck::pod_read_unaligned::<[u32; 2]>(&under[8 * i..8 * i + 8]);
            [i as u32 % SIZE.0, i as u32 / SIZE.0, rg, ba]
        })
        .collect();
    let seeds = words(
        d,
        "scalp replay seeds",
        inputs.len() as u32 * 4,
        U::COPY_SRC | U::COPY_DST,
    );
    q.write_buffer(&seeds, 0, bytemuck::cast_slice(&inputs));
    let out = stage(d, report.size() * bad.len() as u64);
    let mut enc = d.create_command_encoder(&Default::default());
    for i in 0..bad.len() as u64 {
        enc.copy_buffer_to_buffer(&seeds, i * 16, &report, 0, 16);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&inspect);
            pass.set_bind_group(0, &order_bg, &[]);
            pass.set_bind_group(1, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&report, 0, &out, i * report.size(), report.size());
    }
    q.submit([enc.finish()]);
    let raw: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(&rig.ctx, &out).unwrap());
    check_rounding(&bad, &raw, under, reference, actual);
    let [first, end, key, sections, rg, ba] = raw[..HEADER as usize] else {
        unreachable!()
    };
    eprintln!(
        "scalp replay ({x},{y}) pixel={key} slots={first}..{end} used={used} sections={sections}"
    );
    if first >= end || end > used || end - first > MAX {
        eprintln!("scalp replay requires a valid nonempty range with at most {MAX} sources");
        return;
    }
    let n = (end - first) as usize;
    let rows: Vec<_> = raw[HEADER as usize..]
        .chunks_exact(STRIDE as usize)
        .take(n)
        .collect();
    for (i, row) in rows.iter().enumerate() {
        if row[0] != key || row[1] >> 3 >= sections || (i > 0 && rows[i - 1][1] >= row[1]) {
            eprintln!(
                "scalp replay invalid rank {i} pixel={} place={} expected pixel={key} and strictly increasing valid places",
                row[0], row[1]
            );
            return;
        }
    }

    // One hardware source-over per slot. Compare each prefix against the original
    // ordered pipeline drawing only that slot's triangle, in the original viewport.
    let texture_pipeline = |depth: bool, discard: bool| {
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some(if depth {
                    "replay_depth_vs"
                } else {
                    "replay_vs"
                }),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: depth.then_some(wgpu::DepthStencilState {
                format: rig.depth.format(),
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(if discard {
                    "replay_discard_fs"
                } else {
                    "replay_fs"
                }),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: rig.color.format(),
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let hardware = texture_pipeline(false, false);
    let (_, ordered) = rig.strands.ordered.as_ref().unwrap();
    let draw_bg = rig.strands.catalog.lock().unwrap().draw_bg.clone();
    let color = rig.color.create_view(&Default::default());
    let depth = rig.depth.create_view(&Default::default());
    let pixel_copy = || wgpu::TexelCopyTextureInfo {
        origin: wgpu::Origin3d { x, y, z: 0 },
        ..rig.color.as_image_copy()
    };
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };
    // Keep each 8-byte snapshot in its own pitched row, including the
    // untouched background. Adjacent one-pixel copies with an implicit
    // pitch on Metal gave an impossible blend for the first triangle.
    let pitch = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let snapshot = |enc: &mut wgpu::CommandEncoder, result: &wgpu::Buffer, rank: usize| {
        enc.copy_texture_to_buffer(
            pixel_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: result,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: rank as u64 * u64::from(pitch),
                    bytes_per_row: Some(pitch),
                    rows_per_image: Some(1),
                },
            },
            size,
        );
    };

    // None uses the original ordered pipeline, vertex stream and triangle.
    let draw = |enc: &mut wgpu::CommandEncoder,
                i: usize,
                texture: Option<(&wgpu::RenderPipeline, bool)>| {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("scalp replay prefix"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: texture.is_none_or(|(_, depth)| depth).then_some(
                wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: None,
                    stencil_ops: None,
                },
            ),
            ..Default::default()
        });
        pass.set_scissor_rect(x, y, 1, 1);

        if let Some((pipeline, _)) = texture {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &order_bg, &[]);
            pass.set_bind_group(1, &bg, &[]);
            let slot = first + i as u32;
            pass.draw(0..3, slot..slot + 1);
        } else {
            pass.set_pipeline(ordered);
            draw_triangle(rig, &mut pass, &draw_bg, rows[i][1]);
        }
    };
    let [geometry, shaded] = [None, Some((&hardware, false))].map(|texture| {
        q.write_texture(pixel_copy(), background, Default::default(), size);
        let result = stage(d, (n + 1) as u64 * u64::from(pitch));

        let mut enc = d.create_command_encoder(&Default::default());
        snapshot(&mut enc, &result, 0);
        for i in 0..rows.len() {
            draw(&mut enc, i, texture);
            snapshot(&mut enc, &result, i + 1);
        }
        q.submit([enc.finish()]);
        read_mapped(&rig.ctx, &result)
            .unwrap()
            .chunks_exact(pitch as usize)
            .map(|r| bytemuck::pod_read_unaligned::<[u32; 2]>(&r[..8]))
            .collect::<Vec<_>>()
    });
    let seed = bytemuck::pod_read_unaligned::<[u32; 2]>(background);
    if geometry[0] != seed || shaded[0] != seed {
        eprintln!(
            "scalp replay invalid background expected={seed:08x?} geometry={:08x?} hardware={:08x?}",
            geometry[0], shaded[0]
        );
        return;
    }
    let (geometry, shaded) = (&geometry[1..], &shaded[1..]);
    eprintln!(
        "scalp replay seed={seed:08x?} rank0 geometry={:08x?} hardware={:08x?} over={:08x?}",
        geometry[0],
        shaded[0],
        &rows[0][2..4]
    );
    let mut changed = false;
    for (i, row) in rows.iter().enumerate() {
        let over = [row[2], row[3]];
        if geometry[i] != shaded[i] || shaded[i] != over {
            let previous = if i == 0 { seed } else { geometry[i - 1] };
            eprintln!(
                "scalp replay first differing prefix rank={i} place={} section={} triangle={} src_rgba32={:08x?} previous={previous:08x?} geometry={:08x?} hardware={:08x?} over={over:08x?}",
                row[1],
                row[1] >> 3,
                row[1] & 7,
                &row[4..8],
                geometry[i],
                shaded[i]
            );
            source_pair(rig, stacks, x, y, first + i as u32, row);
            changed = true;
            break;
        }
    }
    let packed = [rg, ba];
    let full = |bytes: &[u8]| bytemuck::pod_read_unaligned::<[u32; 2]>(&bytes[at..at + 8]);
    eprintln!(
        "scalp replay prefixes_equal={} ordered={:08x?} geometry={:08x?} hardware={:08x?} over={:08x?} packed={packed:08x?} tiled={:08x?}",
        !changed,
        full(reference),
        geometry[n - 1],
        shaded[n - 1],
        &rows[n - 1][2..4],
        full(actual)
    );

    // Probe one triangle at a time over exactly the same underlay as
    // each texture control. Up to eight ranks, two seeds per rank and five
    // draws per seed, all at the original sample position and scissor.
    let ranks = n.min(8);
    let probes: Vec<_> = (0..ranks)
        .flat_map(|i| {
            let prior = if i == 0 { seed } else { geometry[i - 1] };
            cases(i, rows[i], bytemuck::cast(prior))
        })
        .collect();
    if probes.is_empty() {
        eprintln!("scalp blend inconclusive: no discriminating seed for first {ranks} ranks");
        return;
    }
    let with_depth = texture_pipeline(true, false);
    let with_discard = texture_pipeline(false, true);
    let with_both = texture_pipeline(true, true);
    let modes = [
        None,
        Some((&hardware, false)),
        Some((&with_depth, true)),
        Some((&with_discard, false)),
        Some((&with_both, true)),
    ];
    let mut bytes = vec![0u8; probes.len() * pitch as usize];
    for (probe, line) in probes.iter().zip(bytes.chunks_exact_mut(pitch as usize)) {
        line[..8].copy_from_slice(bytemuck::bytes_of(&probe.seed));
    }
    let seeds = words(
        d,
        "scalp blend seeds",
        bytes.len() as u32 / 4,
        U::COPY_DST | U::COPY_SRC,
    );
    q.write_buffer(&seeds, 0, &bytes);
    let out = stage(d, (2 * bytes.len() * modes.len()) as u64);
    let mut enc = d.create_command_encoder(&Default::default());
    for (i, probe) in probes.iter().enumerate() {
        for (j, mode) in modes.iter().enumerate() {
            enc.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &seeds,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: i as u64 * u64::from(pitch),
                        bytes_per_row: Some(pitch),
                        rows_per_image: Some(1),
                    },
                },
                pixel_copy(),
                size,
            );
            let start = 2 * (i * modes.len() + j);
            snapshot(&mut enc, &out, start);
            draw(&mut enc, probe.rank, *mode);
            snapshot(&mut enc, &out, start + 1);
        }
    }
    q.submit([enc.finish()]);
    let samples = read_mapped(&rig.ctx, &out).unwrap();
    report_blends(&probes, &rows, &samples, pitch as usize);
}

fn report_blends(probes: &[BlendCase], rows: &[&[u32]], samples: &[u8], pitch: usize) {
    let modes = [
        "geometry",
        "texel",
        "texel+depth",
        "texel+discard",
        "texel+depth+discard",
    ];
    let mut mismatches = [[0usize; 3]; 5];
    let read = |i: usize| bytemuck::pod_read_unaligned::<Pixel>(&samples[i * pitch..i * pitch + 8]);
    for (i, probe) in probes.iter().enumerate() {
        let row = rows[probe.rank];
        let mut results = [[0; 4]; 5];
        for (j, mode) in modes.iter().enumerate() {
            let start = 2 * (i * modes.len() + j);
            let seed = read(start);
            let result = read(start + 1);
            if seed != probe.seed || result[3] != seed[3] {
                eprintln!(
                    "scalp blend invalid seed/alpha rank={} mode={mode} expected={:04x?} initial={seed:04x?} result={result:04x?}",
                    probe.rank, probe.seed
                );
                return;
            }
            results[j] = result;
            for (count, predicted) in mismatches[j].iter_mut().zip(probe.expected) {
                *count += (0..4).filter(|&c| result[c] != predicted[c]).count();
            }
        }
        eprintln!(
            "scalp blend rank={} place={} src_rgba32={:08x?} seed={:04x?} [destFMA,srcFMA,separate]={:04x?} {modes:?}={results:04x?}",
            probe.rank,
            row[1],
            &row[4..8],
            probe.seed,
            probe.expected
        );
    }
    eprintln!(
        "scalp blend {} isolated seeds, mismatched RGBA16 channels [destFMA,srcFMA,separate] {modes:?}={mismatches:?}. Zero indicates consistency assuming the saved source. Multiple zeros are inconclusive. This cannot establish geometry shader output equality or the GPU instruction used.",
        probes.len()
    );
}

// Keep the original full ordered shader intact in the preblend pass. A
// separate fragment entry observes the same ordered vertex inputs. Binding
// 8 is private scratch, 11 and 12 are the failed draw's live record and index.
fn inputs_source(list: u32) -> String {
    stacks_draw_source(HeroPeopleFeatures::ALL, list)
        + r#"
@fragment
fn inspect_ordered(in: StrandVertOut) -> @location(0) vec4f {
    sk_records[0] = StrandRecord(in.world_t.xyz, strand_measured_coverage(in),
        in.tan_edge.xyz, in.smeta.z, in.color_cov.rgb, in.clip.z);
    sk_records[1] = sk_shade[sk_sorted[sk_args[0]]];
    return vec4f(in.tan_edge.w, in.color_cov.w, in.world_t.w, select(0., 1., strand_is_measured(in)));
}
"#
}

fn draw_triangle(
    rig: &Rig,
    pass: &mut wgpu::RenderPass<'_>,
    draw_bg: &wgpu::BindGroup,
    place: u32,
) {
    let (order, _) = rig.strands.ordered.as_ref().unwrap();
    pass.set_bind_group(0, &rig.hero_bg, &[]);
    rig.look.bind_main_resolved(pass);
    pass.set_bind_group(2, draw_bg, &[]);
    pass.set_vertex_buffer(0, order.stream.slice(..));
    let section = place >> 3;
    let vertex = (place & 7) * 3;
    pass.draw(vertex..vertex + 3, section..section + 1);
}

fn source_pair(rig: &Rig, stacks: &Stacks, x: u32, y: u32, slot: u32, row: &[u32]) {
    let d = &rig.ctx.device;
    let q = &rig.ctx.queue;
    let (_, ordered) = rig.strands.ordered.as_ref().unwrap();
    let draw_bg = rig.strands.catalog.lock().unwrap().draw_bg.clone();
    let depth = rig.depth.create_view(&Default::default());
    let target = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("scalp diagnostic source"),
        size: rig.color.size(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: T::RENDER_ATTACHMENT | T::COPY_SRC,
        view_formats: &[],
    });
    let color = target.create_view(&Default::default());
    let pitch = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let records = words(
        d,
        "scalp source records",
        2 * RECORD_WORDS,
        U::STORAGE | U::COPY_SRC,
    );
    let index = words(d, "scalp source slot", 1, U::STORAGE | U::COPY_DST);
    q.write_buffer(&index, 0, bytemuck::bytes_of(&slot));
    let out = stage(d, 2 * pitch + records.size());
    let inputs = layout(
        d,
        "scalp source inputs",
        &[
            (8, S::FRAGMENT, storage(false)),
            (10, S::FRAGMENT, storage(true)),
            (11, S::FRAGMENT, storage(true)),
            (12, S::FRAGMENT, storage(true)),
        ],
    );
    let bg = bind(
        d,
        &inputs,
        &[
            (8, records.as_entire_binding()),
            (10, index.as_entire_binding()),
            (11, stacks.records.as_entire_binding()),
            (12, stacks.sorted.as_entire_binding()),
        ],
    );
    // The Rig uses ALL, no IDs and no lamp taps. Keep the geometry, depth
    // and fragment entry identical, changing only the color target state.
    let original = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("people_hero_strands_draw.wgsl"),
        source: wgpu::ShaderSource::Wgsl(draw_shader_source(HeroPeopleFeatures::ALL, false).into()),
    });
    let observer = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("scalp interpolants"),
        source: wgpu::ShaderSource::Wgsl(inputs_source(stacks.list).into()),
    });
    let mut enc = d.create_command_encoder(&Default::default());
    let groups = [0, 1, 2].map(|i| ordered.get_bind_group_layout(i));
    for (probe, shader, entry) in [
        (false, &original, "strand_fringe_fs"),
        (true, &observer, "inspect_ordered"),
    ] {
        let mut layouts = groups.iter().map(Some).collect::<Vec<_>>();
        if probe {
            layouts.push(Some(&inputs));
        }
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &layouts,
            immediate_size: 0,
        });
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if probe {
                "scalp interpolants"
            } else {
                "hero-strands-ordered"
            }),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &original,
                entry_point: Some("strand_ordered_vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 4,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Uint32],
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: rig.depth.format(),
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &[Some(target.format().into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: None,
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_scissor_rect(x, y, 1, 1);
            if probe {
                pass.set_bind_group(3, &bg, &[]);
            }
            draw_triangle(rig, &mut pass, &draw_bg, row[1]);
        }
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                origin: wgpu::Origin3d { x, y, z: 0 },
                ..target.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &out,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: if probe { pitch } else { 0 },
                    bytes_per_row: Some(pitch as u32),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }
    enc.copy_buffer_to_buffer(&records, 0, &out, 2 * pitch, records.size());
    q.submit([enc.finish()]);
    let data: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(&rig.ctx, &out).unwrap());
    let stride = pitch as usize / 4;
    let ordered = &data[..4];
    let deferred = &row[4..8];
    let extra = &data[stride..stride + 4];
    eprintln!(
        "scalp source slot={slot} place={} ordered_rgba32={ordered:08x?} tiled_rgba32={deferred:08x?} rgb_equal={} alpha_equal={} edge_radius_t_measured={extra:08x?}",
        row[1],
        ordered[..3] == deferred[..3],
        ordered[3] == deferred[3]
    );
    if extra[3] != 1f32.to_bits() || ordered[3] == 0 {
        eprintln!("scalp source missing measured ordered fragment at this pixel");
        return;
    }
    let (direct, tiled) = data[2 * stride..].split_at(RECORD_WORDS as usize);
    for (label, i) in [
        ("world_alpha", 0),
        ("tangent_optics", 4),
        ("color_depth", 8),
    ] {
        eprintln!(
            "scalp inputs {label} ordered={:08x?} tiled={:08x?}",
            &direct[i..i + 4],
            &tiled[i..i + 4]
        );
    }
    eprintln!(
        "scalp inputs equal={} ordered_alpha_matches={} tiled_alpha_matches={}",
        direct == tiled,
        direct[3] == ordered[3],
        tiled[3] == deferred[3]
    );
}

#[test]
fn scalp_replay_inputs_validate() {
    let text = inputs_source(LIST);
    let module = wgpu::naga::front::wgsl::parse_str(&text)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
}
