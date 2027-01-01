//! Isolate the real indirect raster and export pipelines from the city
//! material compiler. The input geometry has analytical pixel coverage.
use super::*;
use crate::scene::Vertex;

const W: u32 = 19;
const H: u32 = 13;
const SLOTS: [[u32; 4]; 6] = [
    [3, 31, 0, 0],
    [1, 17, 1, 0],
    [1, 17, 1, 128],
    [0, 9, 2, 0],
    [2, 29, 3, 0],
    [4, 11, 4, 0],
];

// The production vertex adapter replaces the object lookup with the
// instance stream but leaves the visibility slot in out.object. Choosing
// a different depth per original object tests both identities.
const VS: &str = r#"
struct VOut {
    @builtin(position) clip: vec4f,
    @location(4) @interpolate(flat) object: u32,
}
const objects = array<f32, 5>(0., 0.5, 0.25, 0.75, 1.);
@vertex
fn vs(@location(0) pos: vec3f, @builtin(instance_index) inst: u32,) -> VOut {
    let o = objects[inst];
    var out: VOut;
    out.clip = vec4f(pos.xy, o, 1.);
    out.object = inst;
    return out;
}
"#;

fn fixture(d: &wgpu::Device, atomic64: bool, cut: Option<u32>) -> (Raster, Buffer, Buffer) {
    let mut commands = vec![0u32, 1, 3, 4, 5]; // cluster to first slot
    let first = (commands.len() * 4) as u64;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (slot, left) in [12, 5, 10, 1, 3, 0].into_iter().enumerate() {
        let start = indices.len() as u32;
        let base = vertices.len() as u32;
        // The diagonal lies outside the viewport. Coverage is x >= left
        // and y < H-2. The last command is hidden despite its near depth.
        let mut triangle = |x: u32| {
            let l = 2. * x as f32 / W as f32 - 1.;
            let b = 1. - 2. * (H - 2) as f32 / H as f32;
            for pos in [[l, b, 0.], [5., b, 0.], [l, 5., 0.]] {
                vertices.push(Vertex {
                    pos,
                    normal: 0,
                    color: 0,
                });
            }
        };
        triangle(left);
        indices.extend([0u32, 1, 2]);
        if slot == 0
            && let Some(count) = cut
        {
            // All four possible cuts share the same visible primitive.
            // Degenerate triangles supply the remainder of the draw.
            indices.extend(vec![0; 3 * (count as usize - 1)]);
        }
        if slot == 1 {
            // Keep the last valid primitive at index 127. Its first
            // overlapping neighbour in slot 2 starts at triangle 128.
            indices.extend([0; 126 * 3]);
            triangle(7);
            indices.extend([3, 4, 5]);
        }
        let count = indices.len() as u32 - start;
        commands.extend([count, u32::from(slot != 5), start, base, slot as u32]);
    }
    let buffer = |contents, usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let mut words = material_table(&SLOTS, |c| match c {
        0 if cut.is_some() => [4, 0],
        1 => [64, 129],
        _ => [1, 0],
    })
    .unwrap();
    if cut.is_some() {
        use crate::cluster_geometry::{MISSING, submission::displacement::tag_patch_materials};
        use bytemuck::Zeroable;
        let mut clusters = [Cluster::zeroed(); 5];
        clusters[0] = Cluster {
            object_id: SLOTS[0][0],
            page: MISSING,
            fine_first: MISSING,
            coarse_count: 12,
            ..Cluster::zeroed()
        };
        tag_patch_materials(&SLOTS, &clusters, &mut words).unwrap();
    }
    let raster = Raster {
        commands: buffer(
            bytemuck::cast_slice(&commands),
            Usage::INDIRECT | Usage::STORAGE | Usage::COPY_DST,
        ),
        first,
        records: buffer(bytemuck::cast_slice(&SLOTS), Usage::VERTEX | Usage::STORAGE),
        material_words: buffer(bytemuck::cast_slice(&words), Usage::STORAGE),
        streamed: None,
        slots: Arc::from(SLOTS),
        atomic64,
        gpu: OnceLock::new(),
        frame: Mutex::new(None),
    };
    (
        raster,
        buffer(bytemuck::cast_slice(&vertices), Usage::VERTEX),
        buffer(bytemuck::cast_slice(&indices), Usage::INDEX),
    )
}

#[test]
fn nanite_displacement_patch_material_tags_only_checked_source_ranges() {
    use crate::cluster_geometry::{MISSING, submission::displacement::tag_patch_materials};
    use bytemuck::Zeroable;
    let slots: Vec<_> = (0..70).map(|i| [i, 800 + i, i, 0]).collect();
    let mut clusters = [Cluster::zeroed(); 70];
    let mut words = material_table(&slots, |_| [128, 0]).unwrap();
    let ordinary = words.clone();
    let mut patch = Cluster {
        object_id: 69,
        coarse_count: 384,
        page: MISSING,
        fine_first: MISSING,
        ..Cluster::zeroed()
    };
    clusters[69] = patch;
    tag_patch_materials(&slots, &clusters, &mut words).unwrap();
    let at = 4 * 69;
    assert_eq!(words[at + 3], 0x8000_0080);
    words[at + 3] = 0;
    assert_eq!(words, ordinary);
    let mut malformed = words.clone();
    malformed[at + 1] ^= 1;
    assert!(tag_patch_materials(&slots, &clusters, &mut malformed).is_none());
    for count in [0, 13, 372, 396] {
        patch.coarse_count = count;
        clusters[69] = patch;
        assert!(tag_patch_materials(&slots, &clusters, &mut words).is_none());
    }
}

#[test]
fn packed_ranges_resolve_global_material_ids_across_palettes() {
    let slots: Vec<_> = (0..140).map(|i| [i, 800 + 19 * i, i, 0]).collect();
    let words = material_table(&slots, |_| [17, 128]).unwrap();
    for (i, slot) in slots.iter().enumerate() {
        for (field, n) in [(1, 17), (2, 128)] {
            let local = materials::decode(words[i * 4 + field], n, n - 1, &words).unwrap();
            assert!(local < 64);
            assert_eq!(words[(words[i * 4] + local) as usize], slot[1]);
        }
    }
    assert!(material_table(&[[0, 1, 0, 128]], |_| [1, 128]).is_none());
}

fn expected(x: u32, y: u32, hidden: bool) -> [u32; 2] {
    let mut hit = visibility::CLEAR;
    if !hidden && y < H - 2 {
        for (left, slot, primitive, z) in [
            (12, 0, 0, 0.75),
            (5, 1, 0, 0.5),
            (7, 1, 127, 0.5),
            (10, 2, 0, 0.5),
            (1, 3, 0, 0.),
            (3, 4, 0, 0.25),
        ] {
            let candidate = visibility::pack(slot, primitive, z).unwrap();
            if x >= left && visibility::wins(candidate, hit) {
                hit = candidate;
            }
        }
    }
    hit
}

fn check(ctx: &GpuContext, wide: bool, cut: Option<u32>) {
    let d = &ctx.device;
    let (raster, vb, ib) = fixture(d, wide, cut);
    let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[],
    });
    let empty = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[],
    });
    raster.install(
        d,
        &layout,
        &layout,
        VS,
        &wgpu::vertex_attr_array![0 => Float32x3],
    );
    let pitch = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let plane = u64::from(pitch * H);
    let staging = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 3 * plane,
        usage: Usage::MAP_READ | Usage::COPY_DST,
        mapped_at_creation: false,
    });
    // Reusing the frame with empty commands must clear all three outputs.
    for hidden in [false, true] {
        let mut enc = d.create_command_encoder(&Default::default());
        if hidden {
            raster.clear(&mut enc);
        }
        raster.encode_with(
            d,
            &mut enc,
            &empty,
            |p| p.set_bind_group(1, &empty, &[]),
            &vb,
            &ib,
            (W, H),
        );
        let view = raster.view().unwrap();
        assert_eq!(view.atomic64, wide);
        enc.copy_buffer_to_buffer(&view.pixels, 0, &staging, 0, u64::from(W * H * 8));
        for (texture, aspect, offset) in [
            (&view.ids, wgpu::TextureAspect::All, plane),
            (&view.depth, wgpu::TextureAspect::DepthOnly, 2 * plane),
        ] {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset,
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
        }
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(ctx, &staging).unwrap();
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
        for y in 0..H {
            for x in 0..W {
                let raw = (2 * (y * W + x)) as usize;
                let ids = ((H + y) * (pitch / 4) + 2 * x) as usize;
                let depth = ((2 * H + y) * (pitch / 4) + x) as usize;
                let pixel = [words[raw], words[raw + 1]];
                let want = expected(x, y, hidden);
                let decoded =
                    visibility::unpack(want).map(|(slot, prim, z)| (SLOTS[slot as usize], prim, z));
                let want_ids =
                    decoded.map_or([u32::MAX; 2], |(record, _, _)| [record[0], record[1]]);
                assert_eq!(pixel, want, "pixel ({x},{y}) wide={wide} hidden={hidden}");
                assert_eq!(view.decode(pixel), decoded);
                assert_eq!(&words[ids..ids + 2], &want_ids, "ids ({x},{y}) wide={wide}");
                assert_eq!(words[depth], want[1], "depth ({x},{y}) wide={wide}");
            }
        }
    }
}

#[test]
fn nanite_hardware_visibility_resolves_odd_viewport_on_gpu() {
    let opts = crate::GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite visibility GPU readback: {e}");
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
        eprintln!("SKIP Nanite visibility: fragment storage or primitive index unavailable");
        return;
    }
    check(&ctx, false, None);
    for n in 1..=4 {
        check(&ctx, false, Some(n));
    }
    if ctx.device.features().contains(ATOMIC64) {
        check(&ctx, true, None);
        check(&ctx, true, Some(2));
    } else {
        eprintln!("SKIP 64-bit Nanite visibility: buffer atomic max unavailable");
    }
}

mod streamed_camera;
