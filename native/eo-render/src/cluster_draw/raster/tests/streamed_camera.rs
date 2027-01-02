//! Exercise the actual shared-bank selection, raster and shading lifecycle.
use super::*;
use crate::{
    COUNTER_WORDS, Camera, CullParams, RendererInit,
    authored::GpuMaterial,
    cluster_draw::{ClusterDraw, arena, kit},
    cluster_geometry::{CLUSTER_TRIANGLES, Cooked, KitConfig, MISSING, Storage},
    scene::{GpuObject, LOD_NEAR, ObjectKind},
};
use bytemuck::Zeroable;
use glam::Vec3;
use std::cell::Cell;

// Leave one row for the neighboring model, the door's second pose and clear pixels.
// Every triangle in the wide bank must win its own pixel in both GPU passes.
const WIDTH: u32 = 256;
const HEIGHT: u32 = 129;
const WIDE_FACES: u32 = 32_768;
const WIDE_WORDS: u32 = WIDE_FACES * 3;
const WIDE_SLOTS: usize = WIDE_FACES as usize / CLUSTER_TRIANGLES;
const WIDE_HEAD: u32 = 64;
const WIDE_LEAF: u32 = WIDE_HEAD + WIDE_FACES - 1;
const LANDMARK_MATERIAL: u32 = 207;
const LANDMARK_TAIL: u32 = WIDE_FACES - CLUSTER_TRIANGLES as u32;
const KIT: u32 = 1;
const MODEL: u32 = 2;
const KIT_FACES: usize = 63;
const BOUNDS: ([f32; 3], [f32; 3]) = ([-1., -1., -5.], [1., 1., -4.]);
const ATTRS: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Uint32,
        offset: 16,
        shader_location: 1,
    },
];

// Read the live scene object and the kit's per-vertex material offset.
// The geometry projects analytically to individual pixel centers.
const PROJECTION: &str = r#"
struct Object {
    lo: vec3f, index_count: u32,
    hi: vec3f, first_index: u32,
    base_vertex: i32, kind: u32, copy: u32, material: u32,
    lod: vec4u,
}
@group(0) @binding(0) var<storage, read> objects: array<Object>;
struct VOut {
    @builtin(position) clip: vec4f,
    @location(4) @interpolate(flat) object: u32,
    @location(5) @interpolate(flat) material: u32,
}
@vertex
fn vs(@location(0) pos: vec3f, @location(1) color: u32,
      @builtin(instance_index) inst: u32,) -> VOut {
    let o = objects[inst];
    var out: VOut;
    out.clip = vec4f(pos.xy, 0.5, 1.);
    out.object = inst;
    out.material = o.material + select(0u, color >> 24u, o.kind == 5u);
    return out;
}
@fragment
fn fs_ids(in: VOut) -> @location(0) vec2u {
    return vec2u(in.object, in.material);
}
"#;

fn face(vertices: &mut Vec<Vertex>, pixel: u32, offset: u32, base: u32) -> [u32; 3] {
    let first = vertices.len() as u32 - base;
    let x = pixel % WIDTH;
    let y = pixel / WIDTH;
    for (dx, dy) in [(0.1, 0.1), (0.9, 0.1), (0.5, 0.9)] {
        vertices.push(Vertex {
            pos: [
                2. * (x as f32 + dx) / WIDTH as f32 - 1.,
                1. - 2. * (y as f32 + dy) / HEIGHT as f32,
                -4.5,
            ],
            normal: 0,
            color: offset << 24,
        });
    }
    [first, first + 1, first + 2]
}

// Parallel appends may reorder triangles. Check each oriented source triple
// exactly once in the assembled and material buffers, independently of IDs.
fn check_wide_indices(words: &[u32], phase: &str) {
    assert_eq!(words.len(), WIDE_WORDS as usize);
    let mut seen = vec![false; WIDE_FACES as usize];
    for tri in words.chunks_exact(3) {
        let first = tri[0];
        assert!(first < WIDE_WORDS && first % 3 == 0, "{phase} bad source {tri:?}");
        assert_eq!(tri, [first, first + 1, first + 2], "{phase} winding");
        let hit = &mut seen[(first / 3) as usize];
        assert!(!*hit, "{phase} duplicated triangle {tri:?}");
        *hit = true;
    }
    assert!(seen.into_iter().all(|hit| hit), "{phase} incomplete bank");
}

// Translate the final visibility block by a pixel, leaving a clear gap
// at its start. This makes the last 128 faces independently identifiable.
fn landmark_pixel(ordinal: u32) -> u32 {
    WIDE_HEAD + ordinal + u32::from(ordinal >= LANDMARK_TAIL)
}

fn landmark_ordinal(pixel: u32) -> Option<u32> {
    if (WIDE_HEAD..WIDE_HEAD + LANDMARK_TAIL).contains(&pixel) {
        Some(pixel - WIDE_HEAD)
    } else if (landmark_pixel(LANDMARK_TAIL)..=landmark_pixel(WIDE_FACES - 1)).contains(&pixel) {
        Some(pixel - WIDE_HEAD - 1)
    } else {
        None
    }
}

fn kit_mesh(base_material: u32, offsets: &[u32]) -> kit::Candidate {
    let mut mesh = Cooked {
        shared: true,
        object_ids: vec![0],
        ..Default::default()
    };
    for i in 0..offsets.len() as u32 {
        mesh.coarse_indices.push(3 * i);
        mesh.clusters.push(Cluster {
            min: BOUNDS.0,
            max: BOUNDS.1,
            coarse_first: i,
            coarse_count: 3,
            page: MISSING,
            ..Cluster::zeroed()
        });
    }
    kit::Candidate {
        object: 0,
        kind: ObjectKind::Kit,
        materials: offsets.iter().map(|i| base_material + i).collect(),
        vertex_start: 0,
        vertex_count: offsets.len() as u32 * 3,
        min: BOUNDS.0.into(),
        max: BOUNDS.1.into(),
        mesh: Arc::new(mesh),
    }
}

fn material_pipeline(
    d: &wgpu::Device,
    city: &wgpu::BindGroupLayout,
    light: &wgpu::BindGroupLayout,
    shading: &shading::Shading,
) -> wgpu::RenderPipeline {
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Streamed city material IDs"),
        source: wgpu::ShaderSource::Wgsl(ownership::source(PROJECTION.to_owned()).into()),
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(city), Some(light), Some(&shading.ownership.layout)],
        immediate_size: 0,
    });
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &ATTRS,
            })],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_ids"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: crate::IDS_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[test]
fn nanite_streamed_camera_reuses_banks_on_gpu() {
    let opts = crate::GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP streamed Nanite GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    let q = &ctx.queue;
    if d.limits().max_storage_buffers_per_shader_stage < 11
        || !d.features().contains(wgpu::Features::PRIMITIVE_INDEX)
        || !ctx
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
    {
        eprintln!("SKIP streamed Nanite: hardware visibility unavailable");
        return;
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let offsets: Vec<_> = (0..KIT_FACES as u32).collect();
    for &i in &offsets {
        indices.extend(face(&mut vertices, i, i, 0));
    }
    let new_kit_base = vertices.len() as u32;
    let new_kit_first = indices.len() as u32;
    for (pixel, offset) in [(64, 3), (65, 5)] {
        indices.extend(face(&mut vertices, pixel, offset, new_kit_base));
    }

    // A cooked static prefix followed by an animated door and a fixed
    // interior face. Both the prefix and the door's rest pose are outside
    // the cull frustum. Only the parent can bound the swinging face.
    let door_base = vertices.len() as u32;
    let door_first = indices.len() as u32;
    let mut local = Vec::new();
    let mut faces = face(&mut local, 0, 1, 0).repeat(CLUSTER_TRIANGLES * 2);
    faces.extend(face(&mut local, 65, 5, 0));
    for v in &mut local {
        v.pos[0] += 10.;
    }
    faces.extend(face(&mut local, 64, 3, 0));
    let door_count = faces.len() as u32;
    let hi = [12., 1., -4.];
    vertices.extend_from_slice(&local);
    indices.extend_from_slice(&faces);
    let arrival = crate::kit::PackArrival {
        pack: crate::kit::Pack {
            rung: crate::kit::RUNG_NEAR,
            buildings: vec![crate::kit::PackBuilding {
                min: BOUNDS.0,
                max: hi,
                vertex_count: local.len() as u32,
                index_count: door_count,
                door_first: 3,
                door_count: 3,
                ..Default::default()
            }],
            vertices: local,
            indices: faces,
            ..Default::default()
        },
        source: crate::kit::PackSource::Cooked,
        ms: 0.,
        stats: Default::default(),
        vbytes: vec![],
        ibytes: vec![],
        nv: 0,
        ni: 0,
        opaque_glass_counts: vec![],
    }
    .into_upload();
    // Use the same near-pack worker input as the small moving case. The
    // irreducible prefix and the live suffix fill the entire 98,304-index
    // bank. Palette changes fall on pairs of 128-face visibility slots.
    let wide_base = vertices.len() as u32;
    let wide_first = indices.len() as u32;
    let mut wide = crate::kit::Pack {
        rung: crate::kit::RUNG_NEAR,
        buildings: vec![crate::kit::PackBuilding {
            min: BOUNDS.0,
            max: BOUNDS.1,
            vertex_count: WIDE_WORDS,
            index_count: WIDE_WORDS,
            door_first: WIDE_WORDS - 3,
            door_count: 3,
            ..Default::default()
        }],
        ..Default::default()
    };
    for i in 0..WIDE_FACES {
        let offset = 1 + (i / 256) % 7;
        wide.indices.extend(face(&mut wide.vertices, WIDE_HEAD + i, offset, 0));
    }
    vertices.extend_from_slice(&wide.vertices);
    indices.extend_from_slice(&wide.indices);
    let mut wide_arrival = crate::kit::PackArrival {
        pack: wide,
        source: crate::kit::PackSource::Cooked,
        ms: 0.,
        stats: Default::default(),
        vbytes: vec![],
        ibytes: vec![],
        nv: 0,
        ni: 0,
        opaque_glass_counts: vec![],
    }
    .into_upload();
    // A separate immutable static range, including one extra valid triangle
    // for the over-limit fallback. Unlike kit palettes, kind 9 uses the row's
    // material even when the packed vertex colour has a high byte.
    let landmark_base = vertices.len() as u32;
    let landmark_first = indices.len() as u32;
    for i in 0..WIDE_FACES {
        indices.extend(face(&mut vertices, landmark_pixel(i), 19, landmark_base));
    }
    // The over-limit triangle alone fills the untouched separator.
    indices.extend(face(&mut vertices, WIDE_HEAD + LANDMARK_TAIL, 19, landmark_base));
    let model_base = vertices.len() as u32;
    let model_first = indices.len() as u32;
    indices.extend(face(&mut vertices, 0, 0, model_base));
    indices.extend(vec![0; (CLUSTER_TRIANGLES - 1) * 3]);
    indices.extend(face(&mut vertices, 63, 0, model_base));

    let object = |kind, first, count, base, material| {
        let mut o = GpuObject::new(kind, BOUNDS.0, BOUNDS.1, first, count, base);
        o.material = material;
        o.lod_role = LOD_NEAR;
        o
    };
    let old_kit = object(ObjectKind::Kit, 0, KIT_FACES as u32 * 3, 0, 100);
    let new_kit = object(ObjectKind::Kit, new_kit_first, 6, new_kit_base as i32, 180);
    let model = object(
        ObjectKind::Model,
        model_first,
        (CLUSTER_TRIANGLES as u32 + 1) * 3,
        model_base as i32,
        220,
    );
    let objects = [GpuObject::zeroed(), old_kit, model];
    let materials = [GpuMaterial::vertex_colour(); 256];
    let init = RendererInit {
        vertices: &vertices,
        indices: &indices,
        objects: &objects,
        extra_vertices: 0,
        extra_indices: 0,
        materials: &materials,
        groups: &[],
        hlod_enter_m: 0.,
        hlod_exit_m: 0.,
        kit_layers: 0,
        kit_res: 0,
        color_format: crate::IDS_FORMAT,
        sample_count: 1,
        multiplier: 1,
        debug_ids: true,
        blend_first_object: objects.len() as u32,
    };
    let cooked = Cooked {
        stream_kit: Some(KitConfig {
            camera: true,
            cache_dir: None,
            storage: Storage::Shared,
        }),
        shared: true,
        ..Default::default()
    };
    let plan = arena::Plan::reserve(
        &cooked,
        size_of_val(vertices.as_slice()) as u64,
        size_of_val(indices.as_slice()) as u64,
        &d.limits(),
    )
    .unwrap()
    .unwrap();
    let buffer = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let rw = Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC;
    let vb = buffer(
        bytemuck::cast_slice(&vertices),
        Usage::VERTEX | Usage::COPY_DST,
    );
    let ib = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: plan.ib_bytes,
        usage: rw | Usage::INDEX,
        mapped_at_creation: false,
    });
    q.write_buffer(&ib, 0, bytemuck::cast_slice(&indices));
    let ob = buffer(bytemuck::cast_slice(&objects), rw);
    let params = buffer(bytemuck::bytes_of(&CullParams::zeroed()), Usage::UNIFORM);
    let counts = buffer(bytemuck::cast_slice(&[0u32; COUNTER_WORDS]), rw);
    let camera = buffer(
        bytemuck::cast_slice(&[[0u32; 5]; 3 * 15]),
        rw | Usage::INDIRECT,
    );
    let pass = ClusterDraw::new(
        &ctx,
        cooked,
        &ob,
        &params,
        &counts,
        1,
        1,
        1.,
        None,
        Some(plan.bind(&vb, &ib, &camera)),
        Some(&init),
    )
    .unwrap();
    let raster = pass.raster.as_ref().expect("streamed camera raster");
    let shading = pass.shading.as_ref().expect("streamed camera shading");
    let city = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let scene = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &city,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ob.as_entire_binding(),
        }],
    });
    let light = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let empty = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &light,
        entries: &[],
    });
    raster.install(d, &city, &light, PROJECTION, &ATTRS);
    let pipeline = material_pipeline(d, &city, &light, shading);
    let pitch = (WIDTH * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let plane = u64::from(pitch * HEIGHT);
    let assembled = 3 * plane + camera.size();
    let bank_bytes = u64::from(WIDE_WORDS) * 4;
    let shaded = assembled + bank_bytes;
    let visibility_args = shaded + bank_bytes;
    let staging = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: visibility_args + (WIDE_SLOTS as u64 + 2) * crate::DRAW_ARGS_BYTES,
        usage: Usage::COPY_DST | Usage::MAP_READ,
        mapped_at_creation: false,
    });
    let mut cam = Camera::new(Vec3::ZERO, 0., 0., 1.);
    cam.fov_y_deg = 90.;
    let serial = Cell::new(0);
    let door_pixel = Cell::new(65);
    // Reuse the released kit scene row for the landmark; its static source
    // has a distinct base vertex, index range and fixed material.
    let landmark_row: Cell<Option<GpuObject>> = Cell::new(None);
    let landmark_registered = Cell::new(false);
    let mut landmarks = crate::landmarks::LandmarkStatic::default();
    landmarks.note_rigid(KIT as usize);

    let frame = |phase: &str, kit_count: usize, exact: bool| {
        let wide = kit_count == WIDE_SLOTS;
        serial.set(serial.get() + 1);
        pass.test_feedback(serial.get(), &[KIT, MODEL]);
        let landmark = landmark_row.get();
        let stock_landmark = landmark.filter(|_| !wide);
        if let Some(row) = landmark {
            let rows = [GpuObject::zeroed(), row, model];
            pass.discover_city(
                &rows,
                landmark_registered.get().then_some(&landmarks),
                &cam,
            );
        }
        pass.update(q, &cam, HEIGHT);
        let roster = pass.roster();
        let active = roster["active"].as_array().unwrap();
        assert_eq!(
            active.len(),
            usize::from(kit_count > 0) + usize::from(exact),
            "{phase} roster"
        );
        // Inject only the parent cull's visible routes and empty draw ranges.
        // The actual selection/assembly pipeline writes all triangle commands.
        let mut routes = [0; 3];
        let mut draws = [[0u32; 5]; 3 * 15];
        if let Some(row) = stock_landmark {
            draws[KIT as usize] = [
                row.index_count,
                1,
                row.first_index,
                row.base_vertex as u32,
                KIT,
            ];
        }
        for item in active {
            let id = item["object"].as_u64().unwrap() as u32;
            let bank = item["bank"].as_u64().unwrap() as usize;
            let first = pass.arena.as_ref().unwrap().kit_output(bank);
            routes[id as usize] = id + 2;
            draws[id as usize] = [0, 1, first, 0, id];
        }
        let mut membership_read = d.create_command_encoder(&Default::default());
        membership_read.copy_buffer_to_buffer(&pass.routes, 0, &staging, 0, 24);
        q.submit([membership_read.finish()]);
        let membership: Vec<u32> =
            bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &staging).unwrap());
        for id in [KIT as usize, MODEL as usize] {
            assert_eq!(
                membership[id] > 0,
                routes[id] > 0,
                "{phase} parent membership {id}"
            );
        }
        if wide {
            let start = draws[KIT as usize][2];
            if landmark.is_some() {
                let row = active.iter().find(|item| item["object"] == KIT).unwrap();
                assert_eq!(row["source"], "Landmark", "{phase} source kind");
                assert_eq!(row["pages"], 0, "{phase} exact replay has no pages");
                assert_eq!(pass.arena.as_ref().unwrap().kit_stride(), WIDE_WORDS);
                let (_, banks) = pass.coverage_roster();
                let bank = banks.iter().find(|bank| bank.object == KIT).unwrap();
                assert!(bank.exact_replay, "{phase} immutable source replay");
                assert!(bank.slots.is_empty(), "{phase} no page leases");
                assert_eq!(bank.clusters.len() * 2, WIDE_SLOTS);
                assert_eq!(
                    bank.clusters.iter().map(|c| c.coarse_count).sum::<u32>(),
                    WIDE_WORDS,
                    "{phase} bank index capacity"
                );
            }
            assert_eq!(membership[3 + KIT as usize], start, "{phase} kit route");
            if exact {
                let neighbor = draws[MODEL as usize][2];
                assert_eq!(membership[3 + MODEL as usize], neighbor, "{phase} model route");
                assert_eq!(neighbor, start + WIDE_WORDS, "{phase} adjacent bank");
            }
        }
        q.write_buffer(&pass.routes, 0, bytemuck::cast_slice(&routes));
        q.write_buffer(&camera, 0, bytemuck::cast_slice(&draws));
        q.write_buffer(&counts, 0, bytemuck::cast_slice(&[0u32; COUNTER_WORDS]));
        let mut enc = d.create_command_encoder(&Default::default());
        pass.clear(&mut enc);
        {
            let mut compute = enc.begin_compute_pass(&Default::default());
            pass.encode(&mut compute);
        }
        let kit_start = u64::from(draws[KIT as usize][2]);
        if wide {
            enc.copy_buffer_to_buffer(&ib, 4 * kit_start, &staging, assembled, bank_bytes);
        }
        raster.encode_with(
            d,
            &mut enc,
            &scene,
            |p| p.set_bind_group(1, &empty, &[]),
            &vb,
            &ib,
            (WIDTH, HEIGHT),
        );
        let view = raster.view().unwrap();
        assert_eq!(
            view.slots.len(),
            kit_count + 2 * usize::from(exact),
            "{phase} slots"
        );
        let copy_ids = |enc: &mut wgpu::CommandEncoder, offset| {
            enc.copy_texture_to_buffer(
                view.ids.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset,
                        bytes_per_row: Some(pitch),
                        rows_per_image: Some(HEIGHT),
                    },
                },
                wgpu::Extent3d {
                    width: WIDTH,
                    height: HEIGHT,
                    depth_or_array_layers: 1,
                },
            );
        };
        copy_ids(&mut enc, plane);
        enc.copy_buffer_to_buffer(&view.pixels, 0, &staging, 0, u64::from(WIDTH * HEIGHT * 8));
        if wide {
            enc.copy_buffer_to_buffer(
                &view.commands,
                view.command_offset,
                &staging,
                visibility_args,
                view.slots.len() as u64 * crate::DRAW_ARGS_BYTES,
            );
        }
        shading.encode(d, &mut enc, &view, [u32::MAX; 16]);
        if wide {
            let delta = pass.arena.as_ref().unwrap().shading().unwrap().1;
            assert!(delta >= 2 * WIDE_WORDS);
            let first = kit_start + u64::from(delta);
            enc.copy_buffer_to_buffer(&ib, 4 * first, &staging, shaded, bank_bytes);
        }
        {
            let ids = view.ids.create_view(&Default::default());
            let depth = view.depth.create_view(&Default::default());
            let camera_bg = shading.camera();
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Streamed material ownership"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &ids,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: u32::MAX as f64,
                            g: u32::MAX as f64,
                            b: 0.,
                            a: 0.,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rp.set_pipeline(&pipeline);
            rp.set_bind_group(0, &scene, &[]);
            rp.set_bind_group(1, &empty, &[]);
            rp.set_bind_group(2, &camera_bg, &[]);
            rp.set_vertex_buffer(0, vb.slice(..));
            rp.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.multi_draw_indexed_indirect(&camera, 0, 3);
        }
        copy_ids(&mut enc, 2 * plane);
        enc.copy_buffer_to_buffer(&camera, 0, &staging, 3 * plane, camera.size());
        // The first bank has one visible pixel per triangle. Read its real
        // shading counters on the existing image readback completion.
        let first = (serial.get() == 1).then_some(crate::cluster_draw::PresentedFrame {
            frame: serial.get(),
            revision: Some((0xab, 1)),
        });
        if first.is_some() {
            pass.feedback_for(&mut enc, first, true);
        }
        q.submit([enc.finish()]);
        let words: Vec<u32> =
            bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &staging).unwrap());
        if wide {
            for begin in [assembled, shaded] {
                let at = (begin / 4) as usize;
                check_wide_indices(&words[at..at + WIDE_WORDS as usize], phase);
            }
        }
        let mut keys = std::collections::HashSet::new();
        let mut kit_visible = 0;
        let mut model_visible = 0;
        for pixel in 0..WIDTH * HEIGHT {
            let x = pixel % WIDTH;
            let y = pixel / WIDTH;
            let want = if exact && matches!(pixel, 0 | 63) {
                model_visible += 1;
                [MODEL, 220]
            } else if wide && landmark.is_some() && landmark_ordinal(pixel).is_some() {
                kit_visible += 1;
                [KIT, LANDMARK_MATERIAL]
            } else if wide && landmark.is_none()
                && ((WIDE_HEAD..WIDE_LEAF).contains(&pixel) || pixel == door_pixel.get()) {
                kit_visible += 1;
                let ordinal = pixel.min(WIDE_LEAF) - WIDE_HEAD;
                [KIT, 181 + (ordinal / 256) % 7]
            } else if kit_count == KIT_FACES && pixel < KIT_FACES as u32 {
                kit_visible += 1;
                [KIT, 100 + pixel]
            } else if matches!(kit_count, 2 | 4) && (pixel == 64 || pixel == door_pixel.get()) {
                kit_visible += 1;
                [KIT, if pixel == 64 { 183 } else { 185 }]
            } else {
                [u32::MAX; 2]
            };
            let at = (2 * pixel) as usize;
            let packed = [words[at], words[at + 1]];
            let decoded = view
                .decode(packed)
                .map_or([u32::MAX; 2], |(slot, primitive, _)| {
                    if wide && slot[0] == KIT {
                        assert!(keys.insert((slot[2], slot[3] + primitive)),
                                "{phase} aliased slot at pixel {pixel}");
                    } else {
                        assert_eq!(primitive, 0, "{phase} primitive at pixel {pixel}");
                    }
                    [slot[0], slot[1]]
                });
            assert_eq!(decoded, want, "{phase} visibility record at pixel {pixel}");
            if wide && want[0] == KIT {
                // Distinct visibility IDs alone cannot detect triangles
                // mislabeled within the same palette. Follow the GPU slot
                // command to the actual assembled source triple.
                let (slot, primitive, _) = visibility::unpack(packed).unwrap();
                let at = (visibility_args / 4) as usize + slot as usize * 5;
                let cmd = &words[at..at + 5];
                assert_eq!(
                    (cmd[1], cmd[3], cmd[4]),
                    (1, landmark.map_or(wide_base, |row| row.base_vertex as u32), slot),
                    "{phase} slot draw at pixel {pixel}"
                );
                assert!(
                    primitive < cmd[0] / 3,
                    "{phase} primitive outside slot at pixel {pixel}"
                );
                let first = u64::from(cmd[2]) + 3 * u64::from(primitive);
                assert!(
                    first >= kit_start && first + 3 <= kit_start + u64::from(WIDE_WORDS),
                    "{phase} primitive outside kit bank at pixel {pixel}"
                );
                let at = (assembled / 4 + first - kit_start) as usize;
                let ordinal = if landmark.is_some() {
                    landmark_ordinal(pixel).unwrap()
                } else {
                    pixel.min(WIDE_LEAF) - WIDE_HEAD
                };
                let expected = 3 * ordinal;
                assert_eq!(
                    &words[at..at + 3],
                    &[expected, expected + 1, expected + 2],
                    "{phase} source face at pixel {pixel}"
                );
            }
            let at = (plane / 4) as usize + (y * (pitch / 4) + 2 * x) as usize;
            assert_eq!(
                &words[at..at + 2],
                &want,
                "{phase} visibility export at pixel {pixel}"
            );
            let at = at + (plane / 4) as usize;
            let shaded_want = if stock_landmark.is_some_and(|row| {
                landmark_ordinal(pixel).is_some()
                    || (row.index_count > WIDE_WORDS && pixel == WIDE_HEAD + LANDMARK_TAIL)
            }) {
                [KIT, LANDMARK_MATERIAL]
            } else {
                want
            };
            assert_eq!(
                &words[at..at + 2],
                &shaded_want,
                "{phase} shaded material at pixel {pixel}"
            );
        }
        if wide {
            assert_eq!(keys.len(), WIDE_FACES as usize, "{phase} wide visibility");
        }
        let draw_words = &words[(3 * plane / 4) as usize..];
        for (id, visible) in [(KIT, kit_visible), (MODEL, model_visible)] {
            let cmd = &draw_words[id as usize * 5..id as usize * 5 + 5];
            if id == KIT && stock_landmark.is_some() {
                assert_eq!(cmd, &draws[id as usize], "{phase} ordinary fallback draw");
                continue;
            }
            assert_eq!(
                cmd[0],
                visible * 3,
                "{phase} object {id} shaded index count"
            );
            if visible > 0 {
                let delta = pass.arena.as_ref().unwrap().shading().unwrap().1;
                assert_eq!(
                    cmd[2],
                    draws[id as usize][2] + delta,
                    "{phase} object {id} output range"
                );
                assert_eq!(cmd[4], id);
            }
        }
        if let Some(presented) = first {
            let measured = pass.observe_nanite(presented).unwrap();
            assert_eq!(measured["source_shading_active"], true);
            assert_eq!(measured["visibility_input"], KIT_FACES as u32);
            assert_eq!(measured["shading_triangles"], kit_visible);
            assert_eq!(measured["consumed_serial"], 0);
            let captured = pass.capture_cutouts(&ctx);
            if let Some((serial, rows)) = captured {
                assert_eq!(serial, measured["observed_serial"]);
                assert_eq!(serde_json::json!(rows), measured["cutout_samples_by_scene_row"]);
            } else {
                assert!(measured["cutout_samples_by_scene_row"].is_null());
            }
            pass.take_feedback(q);
            let runtime = pass.stats().nanite_runtime();
            assert_eq!(runtime["shading_triangles"], measured["shading_triangles"]);
            assert_eq!(runtime["feedback"]["source_serial"], measured["observed_serial"]);
        }
        (view, [words[0], words[1]])
    };

    pass.offer_kit(11, KIT, 1, vec![kit_mesh(100, &offsets)]);
    let (first, old_hit) = frame("kit alone", KIT_FACES, false);
    pass.queue_model(
        MODEL,
        &[model],
        &vertices[model_base as usize..],
        &indices,
        0,
    );
    frame("model pending", KIT_FACES, false);
    pass.model_resident(MODEL);
    frame("mixed 65 slots", KIT_FACES, true);
    pass.remove_kit(q, 11);
    frame("shrink through lane 63", 0, true);
    q.write_buffer(
        &ob,
        u64::from(KIT) * size_of::<GpuObject>() as u64,
        bytemuck::bytes_of(&new_kit),
    );
    pass.offer_kit(29, KIT, 1, vec![kit_mesh(180, &[3, 5])]);
    frame("reuse kit ID and bank", 2, true);
    assert_eq!(first.decode(old_hit).unwrap().0[..2], [KIT, 100]);
    pass.remove_model(q, MODEL);
    frame("retire model", 2, false);
    pass.remove_kit(q, 29);
    frame("all banks retired", 0, false);

    let mut moving = object(
        ObjectKind::Kit,
        door_first,
        door_count,
        door_base as i32,
        180,
    );
    moving.max = hi;
    q.write_buffer(
        &ob,
        u64::from(KIT) * size_of::<GpuObject>() as u64,
        bytemuck::bytes_of(&moving),
    );
    let cooked = kit::prepare_pack(&arrival, pass.kit_config.as_ref().unwrap(), None, 180);
    assert_eq!(cooked.len(), 1);
    assert!(cooked[0].mesh.extra_vertices.is_empty());
    pass.offer_kit(30, KIT, 1, cooked);
    for pixel in [65, 66, 65] {
        let mut live = Vec::new();
        face(&mut live, pixel, 5, 0);
        door_pixel.set(pixel);
        q.write_buffer(
            &vb,
            u64::from(door_base + 3) * size_of::<Vertex>() as u64,
            bytemuck::cast_slice(&live),
        );
        frame("swing with live source positions", 4, false);
    }
    pass.remove_kit(q, 30);
    frame("retire moving kit", 0, false);

    let mut wide_object = object(ObjectKind::Kit, wide_first, WIDE_WORDS, wide_base as i32, 180);
    wide_object.lod_role = crate::scene::LOD_KIT_NEAR;
    wide_object.lod_group = 0;
    q.write_buffer(
        &ob,
        u64::from(KIT) * size_of::<GpuObject>() as u64,
        bytemuck::bytes_of(&wide_object),
    );
    let mut group = crate::authored::GpuLodGroup::zeroed();
    group.kind = crate::kit::GROUP_KIND_KIT;
    let set = crate::kit::KitSet {
        tiles: vec![],
        tile_of_key: Default::default(),
        building_group: vec![0],
        group_base: 0,
        groups: vec![group],
        base_y: vec![0.],
        palette_base: 180,
        palette: vec![String::new(); 8],
        palette_index: Default::default(),
        palette_glass: vec![false; 8],
        buildings: 1,
        excluded: 0,
        streets: None,
    };
    let upload = kit::Upload::build(&mut wide_arrival, pass.kit_config.as_ref(), None, &set);
    assert_eq!(wide_arrival.nv, WIDE_WORDS);
    pass.offer_upload(31, KIT, 1, upload);
    door_pixel.set(WIDE_LEAF);
    frame("wide kit at rest", WIDE_SLOTS, false);
    let (_, banks) = pass.coverage_roster();
    assert_eq!(banks.len(), 1);
    assert_eq!(banks[0].object, KIT);
    assert!(!banks[0].exact_replay, "worker cook fell back to source replay");

    pass.queue_model(MODEL, &[model], &vertices[model_base as usize..], &indices, 0);
    pass.model_resident(MODEL);
    for pixel in [WIDE_LEAF + 1, WIDE_LEAF] {
        let mut live = Vec::new();
        face(&mut live, pixel, 1 + ((WIDE_FACES - 1) / 256) % 7, 0);
        door_pixel.set(pixel);
        q.write_buffer(
            &vb,
            u64::from(wide_base + WIDE_WORDS - 3) * size_of::<Vertex>() as u64,
            bytemuck::cast_slice(&live),
        );
        frame("wide moving tail with adjacent model", WIDE_SLOTS, true);
    }
    pass.remove_kit_range(q, KIT, 1);
    frame("retire wide kit without losing neighbor", 0, true);
    pass.remove_model(q, MODEL);
    frame("retire neighbor", 0, false);

    let mut landmark = object(
        ObjectKind::Landmark,
        landmark_first,
        WIDE_WORDS,
        landmark_base as i32,
        LANDMARK_MATERIAL,
    );
    landmark.lod_role = crate::scene::LOD_ALWAYS;
    landmark.lod_group = crate::scene::NO_GROUP;
    let publish_landmark = |row: GpuObject| {
        landmark_row.set(Some(row));
        q.write_buffer(
            &ob,
            u64::from(KIT) * size_of::<GpuObject>() as u64,
            bytemuck::bytes_of(&row),
        );
    };
    publish_landmark(landmark);
    frame("landmark without rigid validation uses stock draw", 0, false);
    landmark_registered.set(true);
    frame("validated wide landmark replay", WIDE_SLOTS, false);
    pass.queue_model(MODEL, &[model], &vertices[model_base as usize..], &indices, 0);
    pass.model_resident(MODEL);
    frame("wide landmark with adjacent model", WIDE_SLOTS, true);

    // Withdraw the scene row after retiring its bank. The neighbor remains live.
    pass.remove_kit_range(q, KIT, 1);
    landmark_row.set(None);
    q.write_buffer(
        &ob,
        u64::from(KIT) * size_of::<GpuObject>() as u64,
        bytemuck::bytes_of(&GpuObject::zeroed()),
    );
    frame("retire wide landmark without losing neighbor", 0, true);

    // A validated row one triangle over the camera bank must remain in
    // the ordinary material pass; the neighbor must still use visibility.
    landmark.index_count += 3;
    publish_landmark(landmark);
    frame("over-limit landmark stock fallback with neighbor", 0, true);
    pass.remove_model(q, MODEL);
    frame("over-limit fallback without neighbor", 0, false);
}
