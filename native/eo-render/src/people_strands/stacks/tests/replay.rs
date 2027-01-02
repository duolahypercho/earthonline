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
@fragment fn replay_fs(in: ReplayVertex) -> @location(0) vec4f {
    return texel(in.slot);
}
"#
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
    q.write_buffer(&report, 0, bytemuck::cast_slice(&[x, y]));
    q.write_buffer(&report, 8, background);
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
        compilation_options: Default::default(),
        cache: None,
    });
    let out = stage(d, report.size());
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&inspect);
        pass.set_bind_group(0, &order_bg, &[]);
        pass.set_bind_group(1, &bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&report, 0, &out, 0, report.size());
    q.submit([enc.finish()]);
    let raw: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(&rig.ctx, &out).unwrap());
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
    let hardware = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("replay_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("replay_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: rig.color.format(),
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::COLOR,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let (order, ordered) = rig.strands.ordered.as_ref().unwrap();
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
    let [geometry, shaded] = [true, false].map(|draw_geometry| {
        q.write_texture(pixel_copy(), background, Default::default(), size);
        // Keep each 8-byte snapshot in its own pitched row, including the
        // untouched background. Adjacent one-pixel copies with an implicit
        // pitch on Metal gave an impossible blend for the first triangle.
        let pitch = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let result = stage(d, (n + 1) as u64 * u64::from(pitch));
        let snapshot = |enc: &mut wgpu::CommandEncoder, rank: usize| {
            enc.copy_texture_to_buffer(
                pixel_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &result,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: rank as u64 * u64::from(pitch),
                        bytes_per_row: Some(pitch),
                        rows_per_image: Some(1),
                    },
                },
                size,
            );
        };
        let mut enc = d.create_command_encoder(&Default::default());
        snapshot(&mut enc, 0);
        for (i, row) in rows.iter().enumerate() {
            {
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
                    depth_stencil_attachment: draw_geometry.then_some(
                        wgpu::RenderPassDepthStencilAttachment {
                            view: &depth,
                            depth_ops: None,
                            stencil_ops: None,
                        },
                    ),
                    ..Default::default()
                });
                pass.set_scissor_rect(x, y, 1, 1);
                if draw_geometry {
                    pass.set_pipeline(ordered);
                    pass.set_bind_group(0, &rig.hero_bg, &[]);
                    rig.look.bind_main_resolved(&mut pass);
                    pass.set_bind_group(2, &draw_bg, &[]);
                    pass.set_vertex_buffer(0, order.stream.slice(..));
                    let section = row[1] >> 3;
                    let vertex = (row[1] & 7) * 3;
                    pass.draw(vertex..vertex + 3, section..section + 1);
                } else {
                    pass.set_pipeline(&hardware);
                    pass.set_bind_group(0, &order_bg, &[]);
                    pass.set_bind_group(1, &bg, &[]);
                    let slot = first + i as u32;
                    pass.draw(0..3, slot..slot + 1);
                }
            }
            snapshot(&mut enc, i + 1);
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
}
