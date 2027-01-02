//! Exercise the material command rewrite independently of hardware raster.
//! Inject the exact packed pixel and indirect draw buffers it consumes.
use super::{shading::Shading, *};
use crate::{COUNTER_WORDS, scene::GpuObject};

const MODEL: u32 = 7;
const KIT: u32 = MODEL + 129 * 3;
const HIDDEN: u32 = KIT + 3 * 3;
const DELTA: u32 = 432;
const WORD: usize = 29;
const ROW_COUNTS: usize = WORD + 29;
const LATE: usize = 2 * 4; // List 2, four objects per list.
const UNLIMITED: [u32; 16] = [u32::MAX; 16];
const SLOTS: [[u32; 4]; 6] = [
    [3, 71, 0, 0],
    [3, 71, 0, 128],
    [1, 9, 1, 0],
    [2, 17, 2, 0],
    [2, 17, 3, 0],
    [2, 17, 4, 0],
];

#[derive(Clone)]
struct Output {
    camera: [[u32; 5]; 15 * 4],
    indices: [u32; 864],
    feedback: [u32; ROW_COUNTS + 3],
    counters: [u32; COUNTER_WORDS],
}

impl Output {
    fn assembled() -> Self {
        let mut frame = Self {
            camera: [[0; 5]; 15 * 4],
            indices: [0xdead_beef; 864],
            feedback: [0xbaad_f00d; ROW_COUNTS + 3],
            counters: [0; COUNTER_WORDS],
        };
        frame.camera[0] = [387, 1, MODEL, (-3i32) as u32, 3];
        frame.camera[1] = [6, 1, HIDDEN, 5, 2];
        for i in MODEL..HIDDEN + 6 {
            frame.indices[i as usize] = i + 1000;
        }
        frame.feedback[WORD..WORD + 2].fill(0);
        frame.feedback[WORD + 7..].fill(0);
        frame.counters[0] = 2;
        frame.counters[2] = 131;
        frame.counters[4] = 129;
        frame
    }

    fn words(&self) -> [&[u32]; 4] {
        [
            self.camera.as_flattened(),
            &self.indices,
            &self.feedback,
            &self.counters,
        ]
    }

    fn expect_early(&mut self, visible: &[u32]) {
        let n = visible.len() as u32;
        self.camera[0][0] = n * 3;
        self.camera[0][2] += DELTA;
        self.camera[1][0] = 0;
        self.camera[1][2] += DELTA;
        for (i, &triangle) in visible.iter().enumerate() {
            let start = (MODEL + 3 * triangle) as usize;
            self.indices
                .copy_within(start..start + 3, (MODEL + DELTA) as usize + 3 * i);
        }
        self.feedback[WORD..WORD + 2].copy_from_slice(&[131, n]);
        self.counters[2] = n;
        self.counters[4] = n;
    }
}

#[test]
fn nanite_shading_preserves_early_draws_and_rejects_stale_hits_on_gpu() {
    let opts = crate::GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite material submission GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    if d.limits().max_storage_buffers_per_shader_stage < 9 {
        eprintln!("SKIP Nanite material submission: insufficient storage bindings");
        return;
    }
    let buffer = |words: &[u32]| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(words),
            usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        })
    };
    let mut commands = vec![0, 2, 3, 4, 5]; // Cluster to first slot.
    let first = commands.len() as u64 * 4;
    for args in [
        [384, 1, MODEL, (-3i32) as u32, 0],
        [3, 1, MODEL + 384, (-3i32) as u32, 1],
        [9, 1, KIT, 0, 2],
        [6, 1, HIDDEN, 5, 3],
        [3, 0, HIDDEN, 5, 4], // Disabled slot with a stale hit.
        [3, 1, HIDDEN, 5, 3], // Wrong first instance.
    ] {
        commands.extend(args);
    }
    let words = material_table(&SLOTS, |cluster| match cluster {
        0 => [64, 129],
        1 => [3, 0],
        2 => [2, 0],
        _ => [1, 0],
    })
    .unwrap();
    let objects = [
        ObjectKind::Building,
        ObjectKind::Kit,
        ObjectKind::Building,
        ObjectKind::Model,
    ]
    .map(|kind| GpuObject::new(kind, [0.; 3], [1.; 3], 0, 0, 0));
    let mut materials = [crate::authored::GpuMaterial::vertex_colour(); 72];
    for slot in SLOTS {
        materials[slot[1] as usize].flags = crate::authored::F_UV0_MAPS | crate::authored::F_ALPHA_MASK;
    }
    // Real streamed publication clears unused lanes of a full workgroup.
    let mut records = [[0u32; 4]; 64];
    records[..SLOTS.len()].copy_from_slice(&SLOTS);
    // Mark the two model chunks, the inactive route, disabled draw and
    // bad first instance as UV0 cutouts. The CPU offsets remain intact.
    for slot in [0, 1, 2, 4, 5] {
        records[slot][3] |= cutout::HARDWARE_ONLY;
    }
    let mut raster = Raster {
        commands: buffer(&commands),
        first,
        records: buffer(records.as_flattened()),
        material_words: buffer(&words),
        streamed: Some(Streamed::from_slots(&SLOTS, words.len(), &objects, &materials)),
        slots: Arc::from(SLOTS),
        atomic64: false,
        gpu: OnceLock::new(),
        frame: Mutex::new(None),
    };
    assert_eq!(raster.reserve_cutout_bytes(12), 12);
    assert_eq!(raster.dynamic().unwrap().cutout_rows, [1, 2, 3]);
    let texture = |format| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 7,
                height: 3,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
    };
    let view = VisibilityView {
        width: 7,
        height: 3,
        pixels: buffer(&[0; 7 * 3 * 2]),
        ids: texture(crate::IDS_FORMAT),
        depth: texture(crate::DEPTH_FORMAT),
        slots: raster.slots.clone(),
        commands: raster.commands.clone(),
        command_offset: first,
        atomic64: false,
    };
    let routes = buffer(&[0, 1, 3, 2, 0, KIT, HIDDEN, MODEL]);
    let initial = Output::assembled();
    let outputs = initial.words().map(buffer);
    let [camera, indices, feedback, counters] = &outputs;
    let shading = Shading::new(
        d,
        &raster,
        &objects,
        &routes,
        camera,
        indices,
        feedback,
        counters,
        DELTA,
        WORD as u32,
    )
    .unwrap();
    let staging = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: outputs.iter().map(Buffer::size).sum(),
        usage: Usage::MAP_READ | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    let write =
        |buf: &Buffer, data: &[u32]| ctx.queue.write_buffer(buf, 0, bytemuck::cast_slice(data));
    let check_gpu = |phase: &str,
                     hits: &[[u32; 2]],
                     bounds,
                     expected: &Output,
                     diagnostics,
                     hardware: Option<&Buffer>| {
        let mut pixels = [visibility::CLEAR; 7 * 3];
        pixels[..hits.len()].copy_from_slice(hits);
        write(&view.pixels, pixels.as_flattened());
        let mut enc = d.create_command_encoder(&Default::default());
        shading.encode_materials(d, &mut enc, &view, bounds, None, diagnostics, hardware);
        let mut offset = 0;
        for src in &outputs {
            enc.copy_buffer_to_buffer(src, 0, &staging, offset, src.size());
            offset += src.size();
        }
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(&ctx, &staging).unwrap();
        let actual: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
        let mut words = actual.into_iter();
        for (name, want) in ["camera", "indices", "feedback", "counters"]
            .into_iter()
            .zip(expected.words())
        {
            for (i, &value) in want.iter().enumerate() {
                assert_eq!(words.next(), Some(value), "{phase} {name}[{i}]");
            }
        }
        assert!(words.next().is_none());
    };

    let check = |phase: &str, hits: &[[u32; 2]], bounds, expected: &Output, diagnostics| {
        check_gpu(phase, hits, bounds, expected, diagnostics, None);
    };
    let hit = |slot, tri| visibility::pack(slot, tri, 0.5).unwrap();
    let early = [
        visibility::pack(0, 0, 0.).unwrap(), // Far depth is a hit.
        hit(0, 96),
        hit(0, 32),
        hit(0, 127),
        hit(0, 31),
        hit(0, 63),
        hit(0, 64),
        hit(0, 95),
        hit(0, 96), // Duplicate pixel coverage.
        hit(0, 128),
        hit(1, 1),
        hit(3, 2), // Outside these commands.
        hit(4, 0),
        hit(5, 0),
        hit(64, 0), // Disabled, wrong owner, no slot.
        hit(2, 0), // Inactive route. This bit must not survive into late.
    ];
    let mut bound = UNLIMITED;
    bound[0] = 0;
    check("opaque overflow", &early, bound, &initial, true);
    let mut expected = initial.clone();
    expected.expect_early(&[0, 31, 32, 63, 64, 95, 96, 127]);
    bound[0] = 2; // Equality is safe. The previous overflow must clear.
    // Eight faces win nine pixels. The invalid, stale and inactive
    // records all have the mask bit but must not increase the count.
    expected.feedback[WORD + 12..WORD + 14].copy_from_slice(&[1, 9]);
    expected.feedback[ROW_COUNTS..].copy_from_slice(&[0, 0, 9]);
    check("early", &early, bound, &expected, true);

    // Returning a streamed bank republishes the eligibility keys for
    // every resident slot. The late winner must keep its own scene row.
    raster.publish(&ctx.queue, &shading, 5, 0, std::iter::empty());

    // Simulate only the late cull's new writes. No reseeding of the
    // previous commands, feedback or index ranges between the two passes.
    write(&routes, &[0, 2 + LATE as u32, 1, 1]);
    expected.camera[LATE] = [9, 1, KIT, 0, 1];
    ctx.queue.write_buffer(
        camera,
        LATE as u64 * 20,
        bytemuck::cast_slice(&expected.camera[LATE]),
    );
    expected.counters[2] += 3;
    expected.counters[7] = 3;
    expected.counters[10] = 1;
    expected.counters[31] = 1;
    write(counters, &expected.counters);
    let late = [hit(1, 0), hit(2, 2), hit(2, 2), hit(2, 3)];
    for (name, list) in [
        ("early replay overflow", 0),
        ("late overflow", 2),
        ("class overflow", 14),
    ] {
        let mut limits = UNLIMITED;
        limits[list] = 0;
        check(name, &late, limits, &expected, true);
    }
    expected.camera[LATE] = [3, 1, KIT + DELTA, 0, 1];
    let src = (KIT + 6) as usize;
    expected
        .indices
        .copy_within(src..src + 3, (KIT + DELTA) as usize);
    expected.feedback[WORD..WORD + 2].copy_from_slice(&[134, 9]);
    expected.counters[2] = 9;
    expected.counters[7] = 1;
    // Late replay sees an early hit, but only the two newly routed
    // pixels count. The real kit counter is independent of the mask.
    expected.feedback[WORD + 8] = 2;
    expected.feedback[WORD + 13] += 2;
    expected.feedback[ROW_COUNTS..].copy_from_slice(&[2, 0, 9]);
    check("late", &late, UNLIMITED, &expected, true);

    // A new frame can show just the second slot or no triangles at all.
    write(&routes, &[0, 1, 3, 2]);
    for visible in [true, false] {
        for (dst, words) in outputs.iter().zip(initial.words()) {
            write(dst, words);
        }
        let mut expected = initial.clone();
        if visible {
            expected.expect_early(&[128]);
            check("continuation", &[hit(1, 0)], UNLIMITED, &expected, false);
        } else {
            expected.expect_early(&[]);
            expected.feedback[WORD + 12] = 1;
            check("clear", &[], UNLIMITED, &expected, true);
        }
    }

    // Reuse the earlier winning IDs as opaque hits. Primitive 95 is
    // hardware. Primitive 96 wins twice and 127 wins once through compute.
    // A stale range or missing diagnostics must never receive credit.
    write(&raster.records, SLOTS.as_flattened());
    for (first, diagnostics, marker, hits) in [
        (MODEL, true, 1, 3),
        (MODEL + 3, true, 1, 0),
        (MODEL, false, 0, 0),
    ] {
        for (dst, words) in outputs.iter().zip(initial.words()) {
            write(dst, words);
        }
        let mut retained = commands[5..].to_vec();
        retained[0] = 96 * 3;
        retained[2] = first;
        let hardware = buffer(&retained);
        let mut expected = initial.clone();
        expected.expect_early(&[0, 31, 32, 63, 64, 95, 96, 127]);
        expected.feedback[WORD + 12] = marker;
        expected.feedback[WORD + 14..WORD + 16].copy_from_slice(&[marker, hits]);
        check_gpu("tiny winners", &early, UNLIMITED, &expected, diagnostics, Some(&hardware));
    }

    // Reuse the 128-face slot as 32 adaptive patches. Report winning pixels,
    // including two hits on one face. Reject a stale ID at the cut boundary
    // and the entire draw below the minimum of one triangle per patch.
    let mut tagged = words.clone();
    tagged[1] = materials::single(words[1] & 63, 128).unwrap();
    tagged[2] = u32::MAX;
    tagged[3] = 0x8000_0080;
    write(&raster.material_words, &tagged);
    // An old mask owner cannot receive the adaptive pixels. Rebind
    // the first slot to a patch ahead of two retained mask rows.
    let mut stream = Streamed::from_slots(&SLOTS, words.len(), &objects, &materials);
    stream.cutout_rows = vec![1, 2];
    stream.patch_rows = vec![[3, 71]];
    let first_face = objects.len() as u32 + 2 + 128 * SLOTS.iter().filter(|s| s[0] < 3).count() as u32;
    for (count, diagnostics, total, shortened) in [
        (31, true, 0, 0),
        (32, true, 3, 3),
        (67, true, 3, 3),
        (67, false, 0, 0),
        (128, true, 3, 0),
    ] {
        for (dst, words) in outputs.iter().zip(initial.words()) {
            write(dst, words);
        }
        commands[5] = count * 3;
        write(&raster.commands, &commands);
        let hits = [hit(0, 0), hit(0, count - 1), hit(0, count - 1), hit(0, count)];
        let mut expected = initial.clone();
        if count < 32 {
            expected.expect_early(&[]);
        } else {
            expected.expect_early(&[0, count - 1]);
        }
        expected.feedback[WORD + 12] = u32::from(diagnostics);
        expected.feedback[WORD + 27..ROW_COUNTS].copy_from_slice(&[total, shortened]);
        if count == 32 {
            check("stale mask", &hits, UNLIMITED, &expected, diagnostics);
            shading.publish(&ctx.queue, &[[3, 4 | 256, first_face, stream.material_offset(3, 71)]]);
            for (dst, words) in outputs.iter().zip(initial.words()) {
                write(dst, words);
            }
        }
        expected.feedback[ROW_COUNTS] = total;
        check("adaptive winners", &hits, UNLIMITED, &expected, diagnostics);
    }
}

// The guard must compare the original face ID, not just the object or
// the primitive's position in the compacted draw. Each face has a distinct
// color, including when the two faces share one material.
const OWNERSHIP_SHADER: &str = r#"
struct VOut {
    @builtin(position) clip: vec4f,
    @location(4) @interpolate(flat) object: u32,
    @location(5) @interpolate(flat) color: u32,
    @location(6) @interpolate(flat) material: u32,
}
const objects = array<u32, 4>(1009u, 65539u, 999983u, 39989u);
@vertex
fn vs(@location(0) pos: vec3f, @builtin(vertex_index) vidx: u32,
      @builtin(instance_index) inst: u32,) -> VOut {
    let o = objects[inst];
    var out: VOut;
    out.clip = vec4f(pos, 1.);
    out.object = inst;
    out.color = vidx / 3u + 1u;
    out.material = o;
    return out;
}
@fragment
fn fs_ids(in: VOut) -> @location(0) vec2u {
    return vec2u(256u * in.object + in.color, in.material);
}
"#;

mod camera_paint;
mod one_shade;

// Two paint runs permute the same bytes. Both must reach compute when
// flat, even in one slot. A gradient must miss even when all its channels
// have been decoded for the other winner. Check exact bits and IDs.
fn paint_probe() -> String {
    OWNERSHIP_SHADER
        .replace("color", "face")
        .replace(
            "face: u32,",
            "face: u32, @location(7) @interpolate(flat) color: vec3f,",
        )
        .replace(
            "out.material = o;",
            r#"
    out.color = unpack4x8unorm(select(0x00844072u, 0x00407284u, vidx >= 3u)).rgb;
    out.material = o;"#,
        )
        .replace(
            "return vec2u(256u * in.object + in.face, in.material);",
            r#"
    var vcol = vec3f(0.);
    vcol = pow(in.color, vec3<f32>(2.2));
    // Reuse the return value from the actual city substitution. Count
    // routed visits even on the row later covered by an ordinary draw.
    let result = resolved_kit_paint;
    if (nanite_paint_key != 0u) {
        let pixel = u32(in.clip.y) * nanite_owners[1] + u32(in.clip.x);
        let start = nanite_owners[arrayLength(&nanite_owners) - 1u];
        atomicAdd(&nanite_feedback[start + 7u + pixel], 1u);
    }
    let reference = pow(in.color, vec3f(2.2));
    if (any(vcol != reference) || any(result.rgb != reference)) { return vec2u(0u); }
    return vec2u(256u * in.object + in.face, in.material | (u32(result.a) << 31u));"#,
        )
}

// Exercise the actual camera entry/return wrapper. The second row
// deliberately evaluates twice. Other rows and the overlay still need
// the original IDs and colors.
fn duplicate_row() -> String {
    OWNERSHIP_SHADER.replace("@fragment", r#"
fn shade(in: VOut) -> vec4<f32> {
    return vec4f(f32(256u * in.object + in.color), 0., 0., 1.);
}
@fragment"#).replace(
        "return vec2u(256u * in.object + in.color, in.material);",
        r#"var value = shade(in).r;
    if (u32(in.clip.y) == 1u) { value = shade(in).r; }
    return vec2u(u32(value), in.material);"#,
    )
}

#[derive(Clone, Copy, PartialEq)]
enum MaterialCheck {
    Ids,
    Compare,
    Paint,
    Entries,
}

fn ownership_pipeline(
    d: &wgpu::Device,
    empty: &wgpu::BindGroupLayout,
    shading: &Shading,
    check: MaterialCheck,
) -> wgpu::RenderPipeline {
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Nanite coplanar material probe"),
        source: wgpu::ShaderSource::Wgsl(
            ownership::camera_source(match check {
                MaterialCheck::Compare => one_shade::fragment(),
                MaterialCheck::Entries => duplicate_row(),
                MaterialCheck::Paint => paint_probe(),
                MaterialCheck::Ids => OWNERSHIP_SHADER.to_owned(),
            })
            .into(),
        ),
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(empty), Some(empty), Some(&shading.ownership.layout)],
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
                array_stride: size_of::<crate::scene::Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3],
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
fn nanite_shading_coplanar_ownership_matches_visibility_on_gpu() {
    compare_ownership(MaterialCheck::Ids, false)
}

#[test]
fn nanite_compute_shades_each_winning_opaque_sample_once_gpu() {
    compare_ownership(MaterialCheck::Compare, false)
}

#[test]
fn nanite_shading_compute_kit_paint_matches_fragment_and_rejects_stale_colors_gpu() {
    compare_ownership(MaterialCheck::Paint, false)
}

#[test]
fn nanite_shading_counts_original_tiny_and_retained_calls_and_duplicates_gpu() {
    compare_ownership(MaterialCheck::Entries, false)
}

#[test]
fn nanite_shading_early_and_late_retain_kit_paint_gpu() {
    compare_ownership(MaterialCheck::Paint, true)
}

#[test]
fn nanite_shading_early_and_late_retain_original_and_tiny_stamps_gpu() {
    compare_ownership(MaterialCheck::Entries, true)
}

fn compare_ownership(check: MaterialCheck, phased: bool) {
    let evaluate = check == MaterialCheck::Compare;
    let paint = check == MaterialCheck::Paint;
    let stamp = check == MaterialCheck::Entries;
    let opts = crate::GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite ownership GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    if d.limits().max_storage_buffers_per_shader_stage < 11
        || !d.features().contains(wgpu::Features::PRIMITIVE_INDEX)
        || !ctx
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
    {
        eprintln!("SKIP Nanite ownership: hardware visibility unavailable");
        return;
    }
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let empty = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[],
    });
    const W: u32 = 17;
    const H: u32 = 9;
    // Coplanar faces cover x < 12 and x >= 5. Their diagonal edges are
    // outside the viewport. A separate ordinary triangle overlays row 8.
    let left = 2. * 5. / W as f32 - 1.;
    let right = 2. * 12. / W as f32 - 1.;
    let vertices = [
        [right, -1., 0.5],
        [-5., -1., 0.5],
        [right, 5., 0.5],
        [left, -1., 0.5],
        [5., -1., 0.5],
        [left, 5., 0.5],
        [-1., -1., 0.75],
        [3., -1., 0.75],
        [-1., 3., 0.75],
    ]
    .map(|pos| crate::scene::Vertex {
        pos,
        normal: 0,
        color: 0,
    });
    let buffer = |contents: &[u8], usage: Usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let mut vertices = vertices;
    if paint {
        for (i, vertex) in vertices.iter_mut().enumerate() {
            vertex.color = if i < 3 { 0x00844072 } else { 0x00407284 };
        }
    }
    let vb = buffer(
        bytemuck::cast_slice(&vertices),
        Usage::VERTEX | Usage::STORAGE | Usage::COPY_DST,
    );
    let storage = |words: &[u32], extra: Usage| {
        buffer(
            bytemuck::cast_slice(words),
            Usage::STORAGE | Usage::COPY_DST | extra,
        )
    };
    // Degenerates separate the two coplanar winners. In the paint probe,
    // use primitive 127 to exercise the last eligibility bit. The shader
    // must use each source primitive, independent of compacted draw rank.
    let faces = if paint { 128u32 } else { 4 };
    let full = 3 * faces;
    let half = full / 2;
    let mut source = vec![0; 2 * full as usize];
    source[3..6].copy_from_slice(&[0, 1, 2]);
    source[full as usize - 6..full as usize].copy_from_slice(&[3, 3, 3, 3, 4, 5]);
    let indices = storage(&source, Usage::INDEX);
    let pitch = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let plane = u64::from(pitch * H);
    let staging = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 3 * plane,
        usage: Usage::MAP_READ | Usage::COPY_DST,
        mapped_at_creation: false,
    });

    for split in [false, true] {
        if phased && !split {
            // A single object cannot be in both camera lists.
            continue;
        }
        let (slots, commands, draws, routes) = if split {
            (
                vec![[1, 65539, 0, 0], [2, 999983, 1, 0]],
                vec![0, 1, half, 1, 0, 0, 0, half, 1, half, 0, 1],
                vec![half, 1, 0, 0, 1, half, 1, half, 0, 2],
                [0, 2, 3, 0],
            )
        } else {
            (
                vec![[1, 65539, 0, 0]],
                vec![0, full, 1, 0, 0, 0],
                vec![full, 1, 0, 0, 1],
                [0, 2, 0, 0],
            )
        };
        let count = slots.len() as u32;
        let materials = material_table(&slots, |_| [faces / count, 0]).unwrap();
        let raster = Raster {
            commands: storage(&commands, Usage::INDIRECT),
            first: u64::from(count) * 4,
            records: storage(slots.as_flattened(), Usage::VERTEX),
            material_words: storage(&materials, Usage::empty()),
            streamed: None,
            slots: Arc::from(slots),
            atomic64: false,
            gpu: OnceLock::new(),
            frame: Mutex::new(None),
        };
        raster.install(
            d,
            &layout,
            &layout,
            OWNERSHIP_SHADER,
            &wgpu::vertex_attr_array![0 => Float32x3],
        );
        let camera = storage(&draws, Usage::INDIRECT);
        let mut totals = [0; COUNTER_WORDS];
        totals[0] = count;
        totals[2] = faces;
        totals[if paint { 7 } else { 4 }] = faces;
        let counters = storage(&totals, Usage::empty());
        let kind = if paint {
            ObjectKind::Kit
        } else {
            ObjectKind::Model
        };
        let objects = [GpuObject::new(kind, [0.; 3], [1.; 3], 0, 0, 0); 4];
        let feedback = storage(&[0; WORD + 14 + (W * H) as usize], Usage::COPY_SRC);
        let routes = storage(&routes, Usage::empty());
        // Replay the two culls' disjoint object routes in command order.
        // Binned materials see both compacted draws only after the late cull.
        let phases = phased.then(|| storage(&[0, 2, 1, 0, 0, 1, 3, 0], Usage::COPY_SRC));
        let shading = Shading::new(
            d,
            &raster,
            &objects,
            &routes,
            &camera,
            &indices,
            &feedback,
            &counters,
            full,
            WORD as u32,
        )
        .unwrap();
        let pipe = ownership_pipeline(d, &layout, &shading, check);

        let modes: &[&str] = if stamp {
            &["active", "overflow", "active"]
        } else if paint {
            &[
                "active",
                "first gradient",
                "mixed letter code",
                "second gradient",
                "stale",
                "no vertices",
                "bypass",
                "active",
                "overflow",
            ]
        } else {
            &["active", "bypass", "active", "overflow"]
        };
        for &mode in modes {
            if evaluate && mode != "active" {
                continue;
            }
            let routed = !matches!(mode, "bypass" | "overflow");
            let first_hit = matches!(mode, "active" | "second gradient");
            let second_hit = matches!(mode, "active" | "first gradient" | "mixed letter code");
            if paint {
                // The probe emits the same exact two paint values regardless
                // of the bytes compute sees. A stale channel table would
                // falsely report hits for the all-black replacement.
                let mut input = vertices;
                match mode {
                    "first gradient" => input[1].color = 0,
                    // The RGB bytes still match. One lettered corner
                    // makes them unsafe to interpret as ordinary paint.
                    "mixed letter code" => input[1].normal = 0xff7f8100,
                    "second gradient" => input[4].color = 0,
                    "stale" => input.iter_mut().for_each(|v| v.color = 0),
                    _ => {}
                }
                ctx.queue.write_buffer(&vb, 0, bytemuck::cast_slice(&input));
            }
            ctx.queue
                .write_buffer(&camera, 0, bytemuck::cast_slice(&draws));
            ctx.queue
                .write_buffer(&counters, 0, bytemuck::cast_slice(&totals));
            let mut enc = d.create_command_encoder(&Default::default());
            shading.clear_frame(&mut enc, stamp);
            raster.encode_with(
                d,
                &mut enc,
                &empty,
                |p| p.set_bind_group(1, &empty, &[]),
                &vb,
                &indices,
                (W, H),
            );
            let view = raster.view().unwrap();
            enc.clear_buffer(&feedback, 0, None);
            if mode == "bypass" {
                shading.bypass();
            } else {
                let mut bounds = UNLIMITED;
                if mode == "overflow" {
                    bounds[0] = 0;
                }
                let input = (paint && mode != "no vertices").then_some(&vb);
                // Use the same visibility IDs but retain only the first
                // half of the original commands in the hardware list.
                let hardware = stamp.then(|| {
                    let mut retained = commands[count as usize..].to_vec();
                    if split {
                        retained[5] = 0;
                    } else {
                        retained[0] = half;
                    }
                    shading.prepare_audit(d, &view, true);
                    storage(&retained, Usage::empty())
                });
                for phase in 0..=u64::from(phased) {
                    if let Some(src) = &phases {
                        let size = routes.size();
                        enc.copy_buffer_to_buffer(src, phase * size, &routes, 0, size);
                    }
                    shading.encode_materials(
                        d, &mut enc, &view, bounds, input, paint || stamp, hardware.as_ref(),
                    );
                }
            }
            let ids = view.ids.create_view(&Default::default());
            let depth = view.depth.create_view(&Default::default());
            let camera_bg = shading.camera();
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Nanite coplanar opaque materials"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &ids,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.),
                            store: if evaluate {
                                wgpu::StoreOp::Store
                            } else {
                                wgpu::StoreOp::Discard
                            },
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &empty, &[]);
                pass.set_bind_group(1, &empty, &[]);
                pass.set_bind_group(2, &camera_bg, &[]);
                pass.set_vertex_buffer(0, vb.slice(..));
                pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.multi_draw_indexed_indirect(&camera, 0, count);
                // An ordinary object below the highest owned ID and one
                // above it must both ignore the Nanite pixel at that point.
                pass.set_scissor_rect(0, H - 1, 8, 1);
                pass.draw(6..9, 0..1);
                pass.set_scissor_rect(8, H - 1, W - 8, 1);
                pass.draw(6..9, 3..4);
            }
            if evaluate {
                one_shade::evaluate(d, &mut enc, &view, &raster, &indices, &staging, 2 * plane);
            }
            if stamp {
                let audit = shading.audit_buffer();
                assert_eq!(audit.size(), 4 * (32 + u64::from(W * H)));
                enc.copy_buffer_to_buffer(&audit, 0, &staging, 2 * plane, audit.size());
            }
            if paint {
                enc.copy_buffer_to_buffer(
                    &feedback,
                    (WORD as u64 + 6) * 4,
                    &staging,
                    2 * plane,
                    4 * u64::from(8 + W * H),
                );
            }
            enc.copy_buffer_to_buffer(&view.pixels, 0, &staging, 0, u64::from(W * H * 8));
            enc.copy_texture_to_buffer(
                view.ids.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: plane,
                        bytes_per_row: Some(pitch),
                        rows_per_image: Some(H),
                    },
                },
                wgpu::Extent3d {
                    width: W,
                    height: H,
                    depth_or_array_layers: 1,
                },
            );
            ctx.queue.submit([enc.finish()]);
            let bytes = crate::read_mapped(&ctx, &staging).unwrap();
            let actual: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
            if stamp {
                let first = (2 * plane / 4) as usize;
                assert_eq!(&actual[first..first + 16], &[0; 16], "unexpected kit calls");
                let base = first + 16 + (W * H) as usize;
                for (index, columns) in [(base, 5), (base + 8, W - 5)] {
                    let n = columns * H;
                    let expected = if routed { [n, n, n, columns, columns, 0, 0, 0] } else { [0; 8] };
                    assert_eq!(&actual[index..index + 8], &expected, "{mode} split={split}");
                }
            }
            if paint {
                let base = (2 * plane / 4) as usize;
                let decoded = actual[base];
                let expected = if routed {
                    let cached = (5 * u32::from(first_hit) + (W - 5) * u32::from(second_hit)) * H;
                    [1, W * H, cached, W * H - cached, W]
                } else {
                    [0; 5]
                };
                assert_eq!(actual[base + 1..base + 6], expected, "{mode} split={split}");
                assert_eq!(&actual[base + 6..base + 8], &[u32::from(routed), 0]);
                for i in 0..(W * H) as usize {
                    assert_eq!(
                        actual[base + 8 + i],
                        u32::from(routed),
                        "paint visits at pixel {i} in {mode} split={split}"
                    );
                }
                assert_eq!(
                    decoded,
                    match mode {
                        "active" | "stale" => count,
                        "first gradient" | "second gradient" | "mixed letter code" => 1,
                        _ => 0,
                    },
                    "{mode} split={split}"
                );
            }
            for y in 0..H {
                for x in 0..W {
                    let raw = (2 * (y * W + x)) as usize;
                    let at = ((H + y) * (pitch / 4) + 2 * x) as usize;
                    // UE takes the larger face key at equal depth. The
                    // unguarded city draw instead keeps the first fragment.
                    let slot = u32::from(split && x >= 5);
                    let tri = if x >= 5 { faces / count - 1 } else { 1 };
                    let pixel = visibility::pack(slot, tri, 0.5).unwrap();
                    let mut ids: [u32; 2] = if y == H - 1 {
                        if x < 8 { [3, 1009] } else { [771, 39989] }
                    } else if x < (if routed { 5 } else { 12 }) {
                        [257, 65539]
                    } else if split {
                        [514, 999983]
                    } else {
                        [258, 65539]
                    };
                    let hit = if x < 5 { first_hit } else { second_hit };
                    if paint && y != H - 1 && hit {
                        ids[1] |= 1 << 31;
                    }
                    assert_eq!(
                        &actual[raw..raw + 2],
                        &pixel,
                        "visibility split={split} {mode} at {x},{y}"
                    );
                    if evaluate {
                        let result = (2 * plane / 4) as usize + raw;
                        let owned = y != H - 1;
                        assert_eq!(actual[result + 1], u32::from(owned), "shade count {x},{y}");
                        if owned {
                            assert_ne!(actual[at] & 0x00ff_ffff, 0);
                            assert_eq!(
                                actual[result], actual[at],
                                "opaque shading split={split} at {x},{y}"
                            );
                        }
                        assert_eq!(actual[at + 1], ids[1]);
                        continue;
                    }
                    assert_eq!(
                        &actual[at..at + 2],
                        &ids,
                        "materials split={split} {mode} at {x},{y}"
                    );
                }
            }
        }
    }
}
