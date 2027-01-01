use super::*;
use crate::{
    GpuContext, GpuOptions,
    cluster_draw::Projection,
    cluster_geometry::{Cluster, MISSING},
    scene::GpuObject,
};
use bytemuck::Zeroable;
use wgpu::util::DeviceExt;

#[test]
fn nanite_unculled_clip_shaders_validate() {
    use wgpu::naga;
    for packed in [false, true] {
        for src in sources(28, 32, 21, packed) {
            let m = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&m)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        }
    }
}

#[test]
fn nanite_unculled_clip_recovers_spatial_rejections_preserves_lod_and_names_missing_owners_gpu() {
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP Nanite clip reference: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let d = &ctx.device;
    if d.limits().max_storage_buffers_per_shader_stage < 12 {
        eprintln!("SKIP Nanite clip reference bindings");
        return;
    }
    let [owners, select, measure] = sources(28, 32, 21, false);
    let mut enc = d.create_command_encoder(&Default::default());
    let make = |bytes: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytes,
            usage,
        })
    };
    let data = |w: &[u32]| make(bytemuck::cast_slice(w), Usage::STORAGE | Usage::COPY_SRC);
    let mut camera = crate::CullParams::zeroed();
    camera.object_count = 7;
    camera.group_count = 1;
    camera.planes[0] = [1., 0., 0., -100.]; // all candidates behind an object and leaf plane
    let clip = make(bytemuck::bytes_of(&camera), Usage::UNIFORM);
    let mut objects = [GpuObject::zeroed(); 7];
    let mut clusters = [Cluster::zeroed(); 7];
    let mut records = [[0u32; 4]; 7];
    for i in 0..7 {
        objects[i].first_index = 3 * i as u32;
        objects[i].index_count = 3;
        objects[i].kind = 4;
        clusters[i].object_id = i as u32;
        clusters[i].min = [-0.5, -0.5, -10.];
        clusters[i].max = [0.5, 0.5, -9.];
        clusters[i].coarse_first = i as u32;
        clusters[i].coarse_count = 3;
        clusters[i].page = MISSING;
        records[i] = [i as u32, 77, i as u32, 0];
    }
    objects[1].lod_role = crate::scene::LOD_NEAR; // no resident detailed group
    records[3][0] = 0; // stale bank mapping
    records[4][3] = 1 << 31; // valid hardware-only marker
    let owners_buf = make(bytemuck::cast_slice(&objects), Usage::STORAGE);
    let meta = make(bytemuck::cast_slice(&clusters), Usage::STORAGE);
    let slots = make(bytemuck::cast_slice(&records), Usage::STORAGE);
    let counters = data(&vec![
        0;
        crate::city_counts::words(crate::city_counts::on())
    ]);
    let output = data(&[0; 21]);
    let draws = data(&[0; 35]);
    let result = data(&[0; WORDS]);
    let checks = data(&[0; 19]);
    // Object 2 is ordinary. A stale list slot (99) must become owner 4.
    // The final registered object has an invalid output address.
    let routes = data(&[1, 3, 0, 1, 99, 1, 1, 32, 35, 38, 41, 44, 47, 53]);
    let groups = data(&[0; 8]);
    let hlod = data(&[0]);
    let ml = data(&[0; 64]);
    let mut inputs = vec![
        (0, &clip),
        (1, &owners_buf),
        (2, &draws),
        (3, &counters),
        (4, &groups),
        (7, &hlod),
        (12, &routes),
        (13, &result),
    ];
    if crate::model_lods::on() {
        inputs.push((crate::model_lods::CULL_BINDING, &ml));
    }
    dispatch(
        d,
        &mut enc,
        &pipeline(d, &module(d, owners), "reference_owners"),
        &inputs,
        None,
        None,
        [1, 1],
    );
    let projection = make(
        bytemuck::bytes_of(&Projection {
            forward: [0., 0., -1.],
            focal_px: 128.,
            near_m: 0.1,
            tolerance_px: 1.,
            pool_first: 7,
            page_and_cull: 4096,
            sample_info: [0, 64, 7, 32],
        }),
        Usage::UNIFORM,
    );
    let mut table = vec![0, 1, 2, 3, 4, u32::MAX, 6]; // 5 retains ordinary material
    table.resize(42, 0);
    let requested = data(&table);
    let prefix = (100..132).collect::<Vec<_>>();
    dispatch(
        d,
        &mut enc,
        &pipeline(d, &module(d, select), "assemble_shared"),
        &[
            (0, &clip),
            (1, &projection),
            (2, &meta),
            (3, &owners_buf),
            (4, &routes),
            (5, &data(&[MISSING])),
            (6, &draws),
            (7, &data(&[0; 80])),
            (8, &checks),
            (9, &data(&[0; 7])),
            (10, &output),
            (11, &data(&prefix)),
            (12, &slots),
            (17, &requested),
        ],
        None,
        Some((12, 5)),
        [7, 1],
    );

    // Live draw 4 is retained. Draw 0 is absent in the live camera.
    // Compare a real replay command table at known ordinary opaque depth.
    table[27..32].copy_from_slice(&[3, 1, 12, 0, 4]);
    // Slot 6 has stale but otherwise coherent records past this frame's
    // published five slots. Its previous owner must not enter either set.
    table[37..42].copy_from_slice(&[3, 1, 18, 0, 6]);
    let live = data(&table);
    let z = 0.5f32.to_bits();
    let clear = [0, 0];
    let a = [5 << 8, z];
    let b = [1 << 8, z];
    let actual = [a, clear, clear, clear, a, a, [2 << 8, z], [7 << 8, z]];
    let expected = [
        a,
        [b[0], 0.75f32.to_bits()],
        [a[0], 0.25f32.to_bits()],
        b,
        b,
        clear,
        clear,
        clear,
    ];
    let depth = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 8,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: crate::DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = depth.create_view(&Default::default());
    drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.5),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    }));
    let decisions = module(d, measure);
    let flags = data(&[0; 7]);
    dispatch(
        d,
        &mut enc,
        &pipeline(d, &decisions, "reference_pixels"),
        &[
            (0, &data(actual.as_flattened())),
            (1, &data(expected.as_flattened())),
            (2, &slots),
            (3, &live),
            (4, &requested),
            (5, &flags),
            (6, &result),
            (8, &checks),
        ],
        Some(&view),
        Some((2, 5)),
        [1, 1],
    );
    dispatch(
        d,
        &mut enc,
        &pipeline(d, &decisions, "reference_sets"),
        &[(5, &flags), (6, &result)],
        None,
        None,
        [1, 1],
    );

    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: BYTES + output.size() + requested.size(),
        usage: Usage::COPY_DST | Usage::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_buffer_to_buffer(&result, 0, &read, 0, BYTES);
    enc.copy_buffer_to_buffer(&output, 0, &read, BYTES, output.size());
    enc.copy_buffer_to_buffer(
        &requested,
        0,
        &read,
        BYTES + output.size(),
        requested.size(),
    );
    ctx.queue.submit([enc.finish()]);
    let bytes = crate::read_mapped(&ctx, &read).unwrap();
    let all: &[u32] = bytemuck::cast_slice(&bytes);
    let (w, rest) = all.split_at(WORDS);
    let (indices, cmd) = rest.split_at(21);
    assert_eq!(&indices[0..3], &prefix[0..3]);
    assert_eq!(&indices[12..15], &prefix[12..15]);
    for slot in 0..7 {
        let draw = &cmd[7 + 5 * slot..12 + 5 * slot];
        match slot {
            0 => assert_eq!(draw, &[3, 1, 0, 0, 0]),
            4 => assert_eq!(draw, &[3, 1, 12, 0, 4]),
            _ => assert_eq!(draw, &[0; 5]),
        }
    }
    // Invalid output address, stale bank owner, unissued hit, retired slot.
    assert_eq!(&w[..7], &[8, 1, 6, 4, 2, 1, 4]);
    assert_eq!(&w[7..19], &[3, 5, 1, 0, 1, 0, 1, 1, 1, 3, 1, 5]);
    assert_eq!(&w[19..25], &[1, 2, 0, 1, 0, 1]);
    assert!([2, 4, 5, 6].contains(&w[25]));
    assert_eq!(&w[31..39], &[1, 1, 1, 1, 2, 0, 1, 4]);
}
