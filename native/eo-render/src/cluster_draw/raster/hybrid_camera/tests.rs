use super::super::{ATOMIC64, material_table};
use super::*;
use crate::{
    GpuContext, GpuOptions,
    scene::{GpuObject, ObjectKind, Vertex},
};
use bytemuck::Zeroable;
use std::sync::{Arc, Mutex, OnceLock};

#[test]
fn nanite_camera_hybrid_shaders_validate() {
    for (wide, first) in [(false, true), (false, false), (true, true)] {
        for stabilized in [false, true] {
            let src = source(wide, first, stabilized);
            let module = wgpu::naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
            Validator::new(ValidationFlags::all(), Capabilities::all())
                .validate(&module)
                .unwrap();
        }
    }
}

#[test]
fn nanite_camera_hybrid_matches_hardware_with_motion_and_mixed_slots() {
    verify_camera(false);
}

#[test]
fn nanite_camera_hybrid_perspective_tails_preserve_depth_ties_and_primitive_ids() {
    verify_camera(true);
}

fn verify_camera(perspective: bool) {
    let options = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&options), None, options) {
        Ok(c) => c,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite camera hybrid: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    if !ctx
        .device
        .features()
        .contains(wgpu::Features::PRIMITIVE_INDEX)
        || !ctx
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
    {
        eprintln!("SKIP Nanite camera hybrid: visibility unavailable");
        return;
    }
    compare(&ctx, false, perspective);
    if ctx.device.features().contains(ATOMIC64) {
        compare(&ctx, true, perspective);
    }
}

fn compare(ctx: &GpuContext, wide: bool, perspective: bool) {
    let d = &ctx.device;
    let upload = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    // A projected small triangle over clipped hardware geometry, followed
    // by a sample-center edge and a varying-depth triangle. Only the first
    // slot may leave the hardware command list.
    let triangles = [
        [[4., 4., 0.75], [10.25, 4., 0.75], [4., 10.25, 0.75]],
        [[-1., -1., 0.25], [34., -1., 0.25], [-1., 34., 0.25]],
        [[16., 16., 0.5], [22., 16., 0.5], [16., 22., 0.5]],
        [[24., 4., 0.6], [27., 4., 0.7], [24., 7., 0.6]],
    ];
    let groups: Vec<Vec<[[f32; 3]; 3]>> = if perspective {
        // The third coordinate here is clip W. The two small sloped
        // triangles each straddle a centre in their bounding box, but
        // provably miss it in opposite windings. The first slot's flat
        // suffix overlaps a hardware-only triangle at exactly equal depth.
        vec![
            vec![
                [[4., 4., 1.], [10.25, 4., 2.], [4., 10.25, 1.]],
                [[12., 4., 1.], [18.25, 4., 1.], [12., 10.25, 1.]],
                [[20.0625, 4.0625, 1.], [20.6875, 4.0625, 2.], [20.0625, 4.6875, 1.]],
            ],
            vec![[[-1., -1., 4.], [34., -1., 4.], [-1., 34., 4.]]],
            vec![[[14., 4., 1.], [20., 4., 1.], [14., 10., 1.]]],
            vec![
                [[24., 12., 1.], [27., 12., 2.], [24., 15., 1.]],
                [[24.0625, 4.0625, 1.], [24.0625, 4.6875, 1.], [24.6875, 4.0625, 2.]],
            ],
        ]
    } else {
        triangles.into_iter().map(|tri| vec![tri]).collect()
    };
    let indices: Vec<u32> = (0..groups.iter().map(|g| g.len() as u32 * 3).max().unwrap()).collect();
    let mut vertices = Vec::new();
    let mut objects = Vec::new();
    let mut slots = Vec::new();
    let mut commands = vec![0u32, 1, 2, 3];
    for (i, group) in groups.into_iter().enumerate() {
        let slot = i as u32;
        let count = group.len() as u32 * 3;
        let mut o = GpuObject::new(ObjectKind::Model, [-5.; 3], [5.; 3], 0, count, vertices.len() as i32);
        o.material = 70000 + slot;
        for [x, y, z] in group.into_iter().flatten() {
            let w = if perspective { z } else { 1. };
            vertices.push(Vertex {
                pos: [(x / 16. - 1.) * w, (1. - y / 16.) * w, z],
                normal: 0,
                color: u32::MAX,
            });
        }
        commands.extend([count, 1, 0, o.base_vertex as u32, slot]);
        slots.push([slot, o.material, slot, 0]);
        objects.push(o);
    }
    let raster = Raster {
        commands: upload(
            bytemuck::cast_slice(&commands),
            Usage::STORAGE | Usage::INDIRECT | Usage::COPY_SRC | Usage::COPY_DST,
        ),
        first: 16,
        records: upload(
            bytemuck::cast_slice(&slots),
            Usage::STORAGE | Usage::VERTEX | Usage::COPY_DST,
        ),
        material_words: upload(
            bytemuck::cast_slice(&material_table(&slots, |id| {
                [objects[id as usize].index_count / 3, 0]
            }).unwrap()),
            Usage::STORAGE,
        ),
        slots: Arc::from(slots),
        streamed: None,
        atomic64: wide,
        gpu: OnceLock::new(),
        frame: Mutex::new(None),
    };
    let vb = upload(
        bytemuck::cast_slice(&vertices),
        Usage::VERTEX | Usage::STORAGE | Usage::COPY_DST,
    );
    let ib = upload(
        bytemuck::cast_slice(&indices),
        Usage::INDEX | Usage::STORAGE | Usage::COPY_DST,
    );
    let ob = upload(bytemuck::cast_slice(&objects), Usage::STORAGE | Usage::COPY_DST);
    let mut frame = crate::FrameUniform::zeroed();
    let uniform = upload(bytemuck::bytes_of(&frame), Usage::UNIFORM | Usage::COPY_DST);
    let look = upload(&[0u8; crate::look::LOOK_UNIFORM_BYTES], Usage::UNIFORM);
    let feedback = upload(
        &[0u8; 24],
        Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
    );
    let input = Inputs {
        frame: &uniform,
        look: &look,
        objects: &ob,
        feedback: &feedback,
        counter: 2,
        stabilized: false,
    };
    let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        }],
    });
    let lighting = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let empty = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &lighting,
        entries: &[],
    });
    raster.install(
        d,
        &bgl,
        &lighting,
        r#"
struct VOut {
    @builtin(position) clip: vec4f,
    @location(4) @interpolate(flat) object: u32,
}
const objects = array<f32,4>(0.,0.,0.,0.);
@group(0) @binding(0) var<uniform> camera: mat4x4f;
@vertex
fn vs(@location(0) pos: vec3f, @builtin(instance_index) inst: u32,) -> VOut {
    let o = objects[inst];
    var out: VOut;
    out.clip = camera * vec4f(pos, 1.);
    out.object = inst;
    return out;
}
"#,
        &wgpu::vertex_attr_array![0 => Float32x3],
    );
    const PLANE: u64 = 32 * 32 * 8;
    let stage = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 2 * PLANE + 24 + raster.commands.size(),
        usage: Usage::COPY_DST | Usage::MAP_READ,
        mapped_at_creation: false,
    });
    let render = |hybrid| {
        let mut enc = d.create_command_encoder(&Default::default());
        enc.clear_buffer(&feedback, 0, None);
        raster.encode_visibility(
            d,
            &mut enc,
            &bg,
            |p| p.set_bind_group(1, &empty, &[]),
            &vb,
            &ib,
            (32, 32),
            if hybrid { Some(input) } else { None },
        );
        let view = raster.view().unwrap();
        enc.copy_buffer_to_buffer(&view.pixels, 0, &stage, 0, PLANE);
        enc.copy_texture_to_buffer(
            view.ids.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &stage,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: PLANE,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(32),
                },
            },
            wgpu::Extent3d {
                width: 32,
                height: 32,
                depth_or_array_layers: 1,
            },
        );
        enc.copy_buffer_to_buffer(&feedback, 0, &stage, 2 * PLANE, 24);
        enc.copy_buffer_to_buffer(
            &raster.commands,
            0,
            &stage,
            2 * PLANE + 24,
            raster.commands.size(),
        );
        ctx.queue.submit([enc.finish()]);
        bytemuck::pod_collect_to_vec::<u8, u32>(&crate::read_mapped(ctx, &stage).unwrap())
    };
    for shift in [0., 0.125] {
        let camera = if perspective {
            // Reversed-Z infinite projection, near = 0.5 and positive forward.
            use glam::Vec4;
            glam::Mat4::from_cols(Vec4::X, Vec4::Y, Vec4::W, Vec4::Z * 0.5)
        } else {
            glam::Mat4::IDENTITY
        };
        frame.view_proj = (glam::Mat4::from_translation(glam::Vec3::X * shift) * camera).to_cols_array_2d();
        ctx.queue
            .write_buffer(&uniform, 0, bytemuck::bytes_of(&frame));
        let reference = render(false);
        let got = render(true);
        let words = (2 * PLANE / 4) as usize;
        assert_eq!(
            &got[..words],
            &reference[..words],
            "hit, depth and material, shift={shift}"
        );
        let ids = (PLANE / 4) as usize + 2 * (32 * 5 + 5 + (shift * 16.) as usize);
        assert_eq!(&got[ids..ids + 2], &[0, 70000]);
        if perspective {
            let hit = |x: usize, y: usize| 2 * (32 * y + x + (shift * 16.) as usize);
            let slope = f32::from_bits(got[hit(5, 5) + 1]);
            assert!(slope > 0.25 && slope < 0.5);
            assert_eq!(got[hit(13, 5)], (1 << 8) | 1); // slot zero, primitive one
            assert_eq!(got[hit(15, 5)], 3 << 8); // equal-depth hardware winner
            assert_eq!(got[hit(20, 4)], 2 << 8); // background through both misses
            assert_eq!(got[hit(24, 4)], 2 << 8);
            assert_eq!(&got[words..words + 4], &[0, 0, 3, 4]);
        } else {
            assert_eq!(&got[words..words + 4], &[0, 0, 1, 3]);
        }
        assert!(got[words + 4] > 0);
        assert_eq!(got[words + 5], 1);
        assert_eq!(&got[words + 6..], commands);
    }
    // Reuse the exact same camera, backing buffers and slot after changing
    // its source. A rigid landmark may emit samples. One animated vertex
    // forces the triangle back onto hardware, as does the no-shadow variant.
    let words = (2 * PLANE / 4) as usize;
    let corner = if perspective { 5 } else { 2 };
    let step = crate::escalators::ESC_TAG_BYTE as u8;
    for (kind, tag, admitted) in [
        (ObjectKind::Landmark, 0, true),
        (ObjectKind::Landmark, step, false),
        (ObjectKind::LandmarkNoShadow, 0, false),
        (ObjectKind::Model, 26, false),
        (ObjectKind::Model, 0, true),
    ] {
        objects[0].kind = kind as u32;
        vertices[corner].normal = u32::from(tag) << 24;
        ctx.queue.write_buffer(&ob, 0, bytemuck::bytes_of(&objects[0]));
        ctx.queue.write_buffer(&vb, 0, bytemuck::cast_slice(&vertices));
        let reference = render(false);
        let got = render(true);
        assert_eq!(&got[..words], &reference[..words], "kind {}, tag {tag}", objects[0].kind);
        assert_eq!(&got[words + 6..], commands);
        let expected: [u32; 2] = match (perspective, admitted) {
            (false, true) => [1, 3],
            (false, false) => [0, 4],
            (true, true) => [3, 4],
            (true, false) if tag != 0 => [2, 5], // both sloped misses still qualify
            (true, false) => [1, 6], // no-shadow keeps the entire first slot
        };
        assert_eq!(&got[words + 2..words + 4], &expected);
        assert_eq!(got[words + 4] > 0, admitted);
        assert_eq!(got[words + 5], 1);
    }
    if perspective { return; }

    // Only run the admission stage on malformed records. The ordinary draw
    // must remain intact, and no invalid command is submitted for drawing.
    let current = raster.frame.lock().unwrap();
    let hybrid = current.as_ref().unwrap().hybrid.get().unwrap().as_ref().unwrap();
    for (owner, first, base, raw, retained) in [
        (u32::MAX, 0, 0, [0u32, 1, 2], 3),
        (0, u32::MAX, 0, [0, 1, 2], 3),
        (0, 0, 1, [u32::MAX, 0, 1], 3), // wrapping addition would admit this
        (0, 0, -1, [0, 2, 3], 3),
        (0, 0, -1, [1, 2, 3], 0), // valid relocation back to vertex zero
        (0, 0, 0, [0, 1, 2], 0),
    ] {
        objects[0].base_vertex = base;
        let command = [3, 1, first, base as u32, 0];
        ctx.queue.write_buffer(&ob, 0, bytemuck::bytes_of(&objects[0]));
        ctx.queue.write_buffer(&raster.records, 0, bytemuck::bytes_of(&owner));
        ctx.queue.write_buffer(&raster.commands, raster.first, bytemuck::cast_slice(&command));
        ctx.queue.write_buffer(&ib, 0, bytemuck::cast_slice(&raw));
        let mut enc = d.create_command_encoder(&Default::default());
        hybrid.encode(&mut enc, 0, 1);
        enc.copy_buffer_to_buffer(&hybrid.indirect, 0, &stage, 0, 20);
        ctx.queue.submit([enc.finish()]);
        let got = bytemuck::pod_collect_to_vec::<u8, u32>(&crate::read_mapped(ctx, &stage).unwrap());
        assert_eq!(&got[..5], &[retained, 1, first, base as u32, 0]);
    }
}
