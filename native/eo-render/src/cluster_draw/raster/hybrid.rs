//! Admission experiment. The same draw records, GPU visibility writes and
//! material identities are used on both paths. Preprojected, unclipped
//! static groups only. Keep runtime hardware selection until an end-to-end
//! saving including projection, classification and compaction is demonstrated.
use super::*;
const SIZE: u32 = 128;
const SLOTS: u32 = 32;
const WORDS: u64 = (SIZE * SIZE * 8) as u64;

const VS: &str = r#"
struct VOut {
    @builtin(position) clip: vec4f,
    @location(4) @interpolate(flat) object: u32,
}
const objects = array<f32, 1>(0.);
@vertex
fn vs(@location(0) pos: vec3f, @builtin(instance_index) inst: u32,) -> VOut {
    let o = objects[inst];
    var out: VOut;
    out.clip = vec4f(pos.x / 64. - 1., 1. - pos.y / 64., pos.z, 1.);
    out.object = inst;
    return out;
}
"#;

// Triangles with both windings, exact half-pixel ties, shared edges,
// offscreen samples, zero area and coplanar overlapping primitives.
fn vertices(size: f32) -> Vec<[f32; 4]> {
    let mut stream = Vec::new();
    for face in 0u32..SLOTS * 128 {
        let cell = (face / 2) % 1024;
        let x = (cell % 32) as f32 * 4. + [0., 0.5, 0.25, -0.75][cell as usize % 4];
        let y = (cell / 32) as f32 * 4. + 0.5;
        let z = [0.25, 0.75, 0.75, 0.5][(face / 1024) as usize];
        let p = |dx, dy| [x + dx, y + dy, z, f32::from_bits(face / 128)];
        let mut tri = if face.is_multiple_of(2) {
            [p(0., 0.), p(size, 0.), p(0., size)]
        } else {
            [p(size, size), p(size, 0.), p(0., size)]
        };
        if face.is_multiple_of(113) {
            tri[1] = tri[2];
        }
        stream.extend(tri);
    }
    stream
}

#[test]
#[ignore = "requires GPU timestamp queries and fragment storage"]
fn nanite_hybrid_triangle_winners_gpu() {
    compare(false);
}

#[test]
#[ignore = "requires GPU timestamp queries and fragment storage"]
fn nanite_programmable_window_motion_gpu() {
    compare(true);
}

// The front layer moves two pixels each way. Its depth encodes the
// animation phase on this orthographic test card. Behind the cutouts
// there is static opaque geometry that must still win depth.
fn compare(masked: bool) {
    let opts = crate::GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).unwrap();
    let d = &ctx.device;
    assert!(
        d.features()
            .contains(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::PRIMITIVE_INDEX)
    );
    let wide = d.features().contains(ATOMIC64);
    let slots = (0..SLOTS)
        .map(|s| [0u32, s + 410, s, 0])
        .collect::<Vec<_>>();
    let upload = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let buffer = |size, usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let commands = (0..SLOTS)
        .flat_map(|i| [384u32, 1, 384 * i, 0, i])
        .collect::<Vec<_>>();
    let table = material_table(&slots, |_| [128, 0]).unwrap();
    let raster = Raster {
        commands: upload(
            bytemuck::cast_slice(&commands),
            Usage::STORAGE | Usage::INDIRECT,
        ),
        first: 0,
        records: upload(bytemuck::cast_slice(&slots), Usage::STORAGE | Usage::VERTEX),
        material_words: upload(bytemuck::cast_slice(&table), Usage::STORAGE),
        streamed: None,
        slots: slots.into(),
        atomic64: wide,
        gpu: OnceLock::new(),
        frame: Mutex::new(None),
    };
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let empty = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[],
    });
    let mut fragment = raster_source(wide);
    let mut vs = VS.to_string();
    if masked {
        vs = vs.replace(
            "pos.x /",
            "(pos.x + select(0., (pos.z - .75) * 32., pos.z > .5)) /",
        );
        fragment = fragment.replace(
            "let pixel = nanite_visibility_pixel",
            r#"
            if (in.clip.z > .5) {
                let uv = vec2u(in.clip.xy + vec2f(8.0 - (in.clip.z - .75)*32., 0.)) % 8u;
                if (all(uv >= vec2u(1u)) && all(uv < vec2u(7u))) { discard; }
            }
            let pixel = nanite_visibility_pixel"#,
        );
    }
    raster.install_shaders(
        d,
        &layout,
        &layout,
        &vs,
        &wgpu::vertex_attr_array![0 => Float32x3],
        &fragment,
    );
    let gpu = raster.gpu.get().unwrap();
    let frame = raster.create_frame(d, gpu, SIZE, SIZE).unwrap();
    let dims = upload(bytemuck::cast_slice(&[SIZE, SIZE, 0, 0]), Usage::UNIFORM);
    let indices = (0..SLOTS * 384).collect::<Vec<_>>();
    let ib = upload(bytemuck::cast_slice(&indices), Usage::INDEX);
    let mut pipelines = Vec::new();
    for i in 0..gpu.passes.len() {
        let write = if wide {
            "write_visibility(hit, primitive);"
        } else if i == 0 {
            "write_z(hit);"
        } else {
            "write_id(hit, primitive);"
        };
        let src = raster_source(wide)
            .replace("@group(2)", "@group(0)")
            .replace("@fragment", "")
            .replace("@builtin(primitive_index) ", "")
            + &crate::wgsl!("hybrid.wgsl")
                .replace("// WRITE_WINNER", write)
                .replace(
                    "const WINDOW = false;",
                    if masked {
                        "const WINDOW = true;"
                    } else {
                        "const WINDOW = false;"
                    },
                );
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("small triangles"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        pipelines.push(d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("tiny"),
            compilation_options: Default::default(),
            cache: None,
        }));
    }
    let queries = d.create_query_set(&wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Timestamp,
        count: 8,
    });
    let resolved = buffer(256, Usage::QUERY_RESOLVE | Usage::COPY_SRC);
    let stage = buffer(2 * WORDS + 64, Usage::MAP_READ | Usage::COPY_DST);
    let mut previous: Option<Vec<u64>> = None;
    for (phase, size) in (if masked {
        vec![4.; 3]
    } else {
        vec![0.5, 1., 2., 4., 8., 15.]
    })
    .into_iter()
    .enumerate()
    {
        let mut positions = vertices(size);
        let dx = (phase as f32 - 1.) * 2.;
        if masked {
            // Neither quad touches the viewport at rest. The first
            // stays out. The second enters when the frame moves right.
            for (start, offset) in [(3068, -12.), (3070, -4.25)] {
                let quad = &mut positions[start * 3..(start + 2) * 3];
                let (x, y) = (quad[0][0], quad[0][1]);
                for v in quad {
                    v[0] += offset - x;
                    v[1] -= y;
                }
            }
            for p in &mut positions {
                if p[2] > 0.5 {
                    p[2] = 0.75 + dx / 32.;
                }
            }
        }
        let vb = positions
            .iter()
            .map(|v| crate::scene::Vertex {
                pos: [v[0], v[1], v[2]],
                normal: 0,
                color: 0,
            })
            .collect::<Vec<_>>();
        let vb = upload(bytemuck::cast_slice(&vb), Usage::VERTEX);
        if masked {
            // Only compute culls, using the motion envelope. Hardware
            // receives every original vertex and runs the deformation.
            let mut culled = 0;
            for tri in positions.chunks_exact_mut(3) {
                let animated = tri[0][2] > 0.5;
                let pad = if animated { 2. } else { 0. };
                if tri.iter().all(|p| p[0] + pad < 0.)
                    || tri.iter().all(|p| p[0] - pad >= SIZE as f32)
                {
                    tri.fill([0.; 4]);
                    culled += 1;
                } else if animated {
                    for p in tri {
                        p[0] += dx;
                    }
                }
            }
            assert_eq!(culled, 2);
        }
        let src = upload(bytemuck::cast_slice(&positions), Usage::STORAGE);
        let groups = pipelines
            .iter()
            .map(|p| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &p.get_bind_group_layout(0),
                    entries: &[&frame.view.pixels, &dims, &src]
                        .map(|b| b.as_entire_binding())
                        .into_iter()
                        .enumerate()
                        .map(|(binding, resource)| wgpu::BindGroupEntry {
                            binding: binding as u32,
                            resource,
                        })
                        .collect::<Vec<_>>(),
                })
            })
            .collect::<Vec<_>>();
        let mut hw = Vec::new();
        let mut sw = Vec::new();
        for round in 0..9 {
            let mut enc = d.create_command_encoder(&Default::default());
            for mode in [round % 2, 1 - round % 2] {
                enc.clear_buffer(&frame.view.pixels, 0, None);
                for (i, pipe) in gpu.passes.iter().enumerate() {
                    let q = mode * 4 + 2 * i as u32;
                    if mode == 0 {
                        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                            depth_stencil_attachment: Some(
                                wgpu::RenderPassDepthStencilAttachment {
                                    view: &frame.depth,
                                    depth_ops: Some(wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(0.),
                                        store: wgpu::StoreOp::Discard,
                                    }),
                                    stencil_ops: None,
                                },
                            ),
                            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                                query_set: &queries,
                                beginning_of_pass_write_index: Some(q),
                                end_of_pass_write_index: Some(q + 1),
                            }),
                            ..Default::default()
                        });
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, &empty, &[]);
                        pass.set_bind_group(1, &empty, &[]);
                        pass.set_bind_group(2, &frame.raster, &[]);
                        pass.set_vertex_buffer(0, vb.slice(..));
                        pass.set_vertex_buffer(1, raster.records.slice(..));
                        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.multi_draw_indexed_indirect(&raster.commands, 0, SLOTS);
                    } else {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: None,
                            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                                query_set: &queries,
                                beginning_of_pass_write_index: Some(q),
                                end_of_pass_write_index: Some(q + 1),
                            }),
                        });
                        pass.set_pipeline(&pipelines[i]);
                        pass.set_bind_group(0, &groups[i], &[]);
                        pass.dispatch_workgroups(SLOTS * 2, 1, 1);
                    }
                }
                enc.copy_buffer_to_buffer(
                    &frame.view.pixels,
                    0,
                    &stage,
                    u64::from(mode) * WORDS,
                    WORDS,
                );
            }
            enc.resolve_query_set(&queries, 0..8, &resolved, 0);
            enc.copy_buffer_to_buffer(&resolved, 0, &stage, 2 * WORDS, 64);
            ctx.queue.submit([enc.finish()]);
            let data = crate::read_mapped(&ctx, &stage).unwrap();
            let words: Vec<u64> = bytemuck::pod_collect_to_vec(&data);
            let (a, rest) = words.split_at(WORDS as usize / 8);
            let (b, times) = rest.split_at(a.len());
            let mut hits = 0;
            for (pixel, (&expected, &got)) in a.iter().zip(b).enumerate() {
                assert_eq!(
                    expected, got,
                    "{size}px, pixel {pixel}: {expected:x} vs {got:x}"
                );
                if expected != 0 {
                    let s = frame.view.decode([got as u32, (got >> 32) as u32]).unwrap();
                    assert_eq!(s.0[1], s.0[2] + 410);
                    hits += 1;
                }
            }
            assert!(hits > 0, "empty raster at {size}px");
            if masked && round == 0 {
                if dx > 0. {
                    // Slot 23, one of the last two primitives. Removing
                    // the motion expansion must lose this winner.
                    assert_eq!((b[0] as u32) >> 8, 24);
                    assert!((b[0] as u32 & 255) >= 126);
                }
                let mut front = 0;
                let mut back = 0;
                for (i, &v) in b.iter().enumerate() {
                    if v == 0 {
                        continue;
                    }
                    let x = ((i as i32 % SIZE as i32) - dx as i32).rem_euclid(8);
                    let y = (i / SIZE as usize) % 8;
                    let hole = (1..7).contains(&x) && (1..7).contains(&y);
                    if f32::from_bits((v >> 32) as u32) > 0.5 {
                        assert!(!hole, "opaque winner inside opening");
                        front += 1;
                    } else if hole {
                        back += 1;
                    }
                }
                assert!(front > 4000 && back > 4000);
                if let Some(ref last) = previous {
                    let changed = last.iter().zip(b).filter(|(a, b)| a != b).count();
                    assert!(changed > 2000, "stale coverage under motion");
                }
                previous = Some(b.to_vec());
                eprintln!("window shift {dx}, frame {front}, through {back}, {hits} covered");
            }
            let cost = |start: usize| {
                let ticks = (0..gpu.passes.len())
                    .map(|i| {
                        let t = start + i * 2;
                        times[t + 1].checked_sub(times[t]).unwrap()
                    })
                    .sum::<u64>();
                ticks as f64 * ctx.queue.get_timestamp_period() as f64 / 1000.
            };
            if round > 1 {
                hw.push(cost(0));
                sw.push(cost(4));
            }
        }
        hw.sort_by(f64::total_cmp);
        sw.sort_by(f64::total_cmp);
        assert!(hw[3] > 0. && sw[3] > 0.);
        eprintln!(
            "4096 triangles {size}px, 64-bit={wide}, hardware {:.3} us, compute {:.3} us",
            hw[3], sw[3]
        );
    }
}
