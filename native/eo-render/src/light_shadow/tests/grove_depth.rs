//! The selected lamp tile after rasterization. The only dynamic caster is
//! one cooked understory. Compare a whole draw with its two disjoint parts.
//! The test binds the packed grove directly. Live descriptor publication
//! and the ordinary props attachment are separate play checks.
use super::super::*;
use crate::{
    GpuContext, GpuOptions, Renderer,
    authored::GpuLodGroup,
    camera::Camera,
    look::{LookOptions, ShaderFeatures, with_shader_features},
    props::{GpuPropInstance, wind_probe_params},
    scene::{GpuObject, LOD_LANDMARK_NEAR, ObjectKind, Vertex},
    sky::SkyOptions,
};
use eo_landmarks::grove::{LowSource, Tree, UNDERSTORY};
use eo_sky::lights::{LampKind, LampLight};
use glam::Vec3;
use std::ops::Range;
use wgpu::{BufferUsages as U, util::DeviceExt};

struct Plant {
    list: wgpu::BindGroup,
    data: wgpu::BindGroup,
    wind: wgpu::Buffer,
    pipe: wgpu::RenderPipeline,
    split: u32,
    count: u32,
}

impl Plant {
    fn new(d: &wgpu::Device, gpu: &Gpu) -> Self {
        let tree = Tree { at: [0., 0., -20.], height: 4.5, radius: 2.6, species: UNDERSTORY, seed: 11 };
        let mut materials = vec![];
        let ids = grove::Materials::register(&mut materials, false);
        let source = LowSource { site: "test", ordinal: 0, tree, crowns: 0..3, trunks: 0..3 };
        let mut stream = grove::Stream::new(vec![source], ids, 3, 1).unwrap();
        let mut cook = eo_props::survey_models::GroveCook::default();
        let (mut vertices, mut indices) = (Vec::<u8>::new(), Vec::<u8>::new());
        let pair = (1..=8).find_map(|serial| {
            let mut bytes = 2 << 20;
            let mut writes = 32;
            let frame = stream.advance(serial, serial - 1, &[grove::Demand { camera: 1, c0: 0 }],
                &mut bytes, &mut writes, |span| {
                    let (dst, offset, bytes) = match span {
                        grove::CopySpan::Vertices { offset, bytes } => (&mut vertices, offset, bytes),
                        grove::CopySpan::Indices { offset, bytes } => (&mut indices, offset, bytes),
                    };
                    assert_eq!(dst.len(), offset);
                    dst.extend_from_slice(bytes);
                    true
                });
            let ready = stream.replacement(&frame, 0, true, true).map(|(_, pair)| pair);
            if let Some(job) = frame.job {
                assert!(stream.accept(job.cook(&mut cook)));
            }
            ready
        }).expect("understory did not publish");
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&indices);
        let split = words.partition_point(|&i| i < pair.wood_vertices);
        assert_eq!(words.len(), pair.indices as usize);
        assert!(split > 0 && split < words.len() && split % 3 == 0);
        assert!(words[..split].iter().all(|&i| i < pair.wood_vertices));
        assert!(words[split..].iter().all(|&i| (pair.wood_vertices..pair.vertices).contains(&i)));

        let upload = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents, usage,
        });
        // A zeroed prefix keeps slot and source addressing observable.
        let indexed = |bytes: &[u8], prefix: usize| {
            let mut data = vec![0; prefix];
            data.extend_from_slice(bytes);
            upload(&data, U::STORAGE)
        };
        let list = gpu.list_bg(d, LISTS, &indexed(&vertices, 32), &indexed(&indices, 12));
        let wind = upload(&wind_probe_params(0., 2), U::UNIFORM | U::COPY_DST);
        let instance = GpuPropInstance {
            pos: tree.at.map(|x| x as f32), scale: [1.; 3], model: eo_props::Model::Tree as u32,
            variant: tree.seed & 255, ..Default::default()
        };
        let positions = upload(bytemuck::cast_slice(&[GpuPropInstance::default(), instance]), U::STORAGE);
        let rows = upload(bytemuck::cast_slice(&materials), U::STORAGE);
        // The production prop shader declares two arrays even when the
        // grove record has flags=0 and its open triangles use no alpha test.
        let view = d.create_texture(&wgpu::TextureDescriptor {
            label: None, size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }).create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default()
        });
        let sampler = d.create_sampler(&Default::default());
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ty, count: None,
        };
        let buf = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let ro = buf(wgpu::BufferBindingType::Storage { read_only: true });
        let tex = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false,
        };
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None, entries: &[
                entry(0, buf(wgpu::BufferBindingType::Uniform)), entry(1, ro), entry(6, tex),
                entry(7, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(8, ro), entry(9, tex),
            ],
        });
        let bind = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let data = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &layout, entries: &[
                bind(0, wind.as_entire_binding()), bind(1, positions.as_entire_binding()),
                bind(6, wgpu::BindingResource::TextureView(&view)),
                bind(7, wgpu::BindingResource::Sampler(&sampler)),
                bind(8, rows.as_entire_binding()), bind(9, wgpu::BindingResource::TextureView(&view)),
            ],
        });
        let clip = d.features().contains(wgpu::Features::CLIP_DISTANCES);
        let pipe = depth_pipeline(d, "grove lamp", &draw_source("props", clip), "ls_prop_vs", "ls_prop_fs",
            &[Some(&gpu.draw_bgl), None, Some(&layout)], wgpu::CompareFunction::Less);
        Self { list, data, wind, pipe, split: split as u32, count: pair.indices }
    }

    // A bare Renderer has no street-prop library. Its normal encode already
    // ran gather, select, cull, clear and static draws. Finish the two extra
    // lists with the same scan and indirect prop draw into its live atlas.
    fn draw(&self, enc: &mut wgpu::CommandEncoder, gpu: &Gpu) {
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&gpu.pipes[6]);
            pass.set_bind_group(0, &gpu.compute_bg.as_ref().unwrap().0, &[]);
            pass.dispatch_workgroups(ALL_LISTS, 1, 1);
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &gpu.atlas_draw,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &self.list, &[]);
        pass.set_bind_group(2, &self.data, &[]);
        pass.draw_indirect(&gpu.lists, (LISTS * LIST_WORDS) as u64 * 4 + 16);
    }
}

fn tile(width: u32, atlas: &[u16], id: u32) -> Vec<u16> {
    let cols = width / TILE_PX;
    let x = id % cols * TILE_PX;
    let y = id / cols * TILE_PX;
    (y..y + TILE_PX).flat_map(|row| {
        let i = (row * width + x) as usize;
        atlas[i..i + TILE_PX as usize].iter().copied()
    }).collect()
}

#[test]
fn moving_lamp_resolves_swaying_grove_blades() {
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP grove lamp depth readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let lighting = LightingOptions { light_shadows: 1, light_shadow_moving: true, ..LightingOptions::OFF };
    let draw = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        with_shader_features(ShaderFeatures { lx_bits: lighting.mask(), ..ShaderFeatures::NONE }, || {
            measure(&ctx, lighting);
        });
    }));
    let err = pollster::block_on(scope.pop());
    assert!(err.is_none(), "validation error: {err:?}");
    if let Err(cause) = draw { std::panic::resume_unwind(cause); }
}

fn measure(ctx: &GpuContext, lighting: LightingOptions) {
    let (d, q) = (&ctx.device, &ctx.queue);
    // Two triangles are the old near crown and trunk. Only the cached
    // lamp sees them while the moving lamp has the physical plant.
    let vertices = [[-1., 2., -21.], [1., 2., -21.], [1., 2., -19.], [-1., 2., -19.]]
        .map(|pos| Vertex { pos, normal: 0, color: 0xff80_8080 });
    let owners = |active| [0, 3].map(|first| {
        let mut o = GpuObject::new(ObjectKind::Landmark, [-3., 0., -23.], [3., 5., -17.], first, 3, 0);
        o.lod_role = LOD_LANDMARK_NEAR;
        o.lod_group = 0;
        o.far_first_index = if active { 2 } else { 1 };
        o
    });
    let mut r = Renderer::from_parts(ctx, &vertices, &[0, 1, 2, 2, 3, 0], &owners(false),
        wgpu::TextureFormat::Rgba8UnormSrgb, 1).unwrap();
    let group = GpuLodGroup { ready: 1, detailed: 1, ..GpuLodGroup::zeroed() };
    q.write_buffer(&r.group_buf, 0, bytemuck::bytes_of(&group));
    let sky = SkyOptions { lights: true, clouds: false, fog: false, taa: false, ..SkyOptions::default() };
    let options = LookOptions { sky, lighting, ..r.look.options };
    r.look.set_options(d, options);
    r.look.set_time_of_day(21.);
    let lamp = LampLight {
        pos: [0., 6., -20.], color: [1.; 3], candela: 1080., range: 15.6,
        dir: [0., -1., 0.], cos_outer: 75f64.to_radians().cos(), cos_inner: 60f64.to_radians().cos(),
        kind: LampKind::Street,
    };
    assert_eq!(r.look.sky.set_lamps(q, &[lamp]), 1);
    let cam = Camera::new(Vec3::new(0., 14., -2.), 0., -14f32.atan2(18.), 16. / 9.);
    r.update(q, &cam);
    let ls = &r.light_shadow;
    let plant = Plant::new(d, ls.gpu.lock().unwrap().as_ref().unwrap());
    let moving = Layout::of(&lighting).unwrap().lamps;
    let capture = |time: f32, span: Range<u32>| {
        r.update(q, &cam);
        let active = !span.is_empty();
        q.write_buffer(&r.object_buf, 0, bytemuck::cast_slice(&owners(active)));
        q.write_buffer(&plant.wind, 0, &wind_probe_params(time, 2));
        let tris = (span.end - span.start) / 3;
        if active {
            let guard = ls.gpu.lock().unwrap();
            let gpu = guard.as_ref().unwrap();
            // One pair, owner rows 0/1, source 1, then the subrange in the padded arena.
            let descriptor = [1, 0, 0, 0, 0, 1, 1, 0, 3 + span.start, 1, tris, 0];
            q.write_buffer(&gpu.params, std::mem::offset_of!(LsHeader, grove) as u64,
                bytemuck::cast_slice(&descriptor));
        }
        let mut enc = d.create_command_encoder(&Default::default());
        r.look.encode_sky_lights(&mut enc, None, None, None);
        ls.encode(&mut enc, &r, None);
        if active {
            plant.draw(&mut enc, ls.gpu.lock().unwrap().as_ref().unwrap());
        }
        q.submit([enc.finish()]);
        let sel = ls.readback(ctx).unwrap();
        assert_eq!((sel.selected, sel.new_total), (1, 1));
        assert_eq!(sel.lamps[0], ([0., 6., -20.].map(f32::to_bits), moving));
        assert!(sel.lamps_shadowed > 0);
        assert_eq!(sel.lamp_redraws, 1 + sel.new_maps);
        assert_eq!(sel.grove_lists, [(u32::from(active), tris), (0, 0)]);
        if active {
            assert!(sel.lists.iter().all(|&counts| counts == (0, 0)));
        }
        let (w, _, atlas) = ls.atlas_readback(ctx).unwrap();
        [0, moving].map(|id| tile(w, &atlas, id))
    };
    let [cached, original] = capture(0., 0..0);
    assert!(cached.iter().any(|&z| z < u16::MAX));
    assert!(cached == original, "moving tile started without the original owners");
    let read = |t, span| {
        let [stable, dynamic] = capture(t, span);
        assert!(stable == cached, "wind or owner handoff altered the cached lamp");
        dynamic
    };
    let pose = |t| {
        let wood = read(t, 0..plant.split);
        let blades = read(t, plant.split..plant.count);
        let whole = read(t, 0..plant.count);
        let mut wins = 0usize;
        let mut x = 0usize;
        for (i, ((&w, &b), &z)) in wood.iter().zip(&blades).zip(&whole).enumerate() {
            assert_eq!(z, w.min(b), "time {t}, moving tile texel {i}");
            if b < w {
                wins += 1;
                x += i % TILE_PX as usize;
            }
        }
        assert!(wood.iter().any(|&z| z < u16::MAX));
        assert!(wins >= 64, "only {wins} texels see a blade ahead of the wood");
        let center = x as f64 / wins as f64;
        let rows = blades.iter().enumerate().filter(|(_, z)| **z < u16::MAX);
        let (sum, count) = rows.fold((0usize, 0usize), |(sum, n), (i, _)| {
            (sum + i % TILE_PX as usize, n + 1)
        });
        assert!(count >= wins);
        let blade_x = sum as f64 / count as f64;
        eprintln!("grove lamp time {t}s, blade wins {wins}, mean {center:.2}, blade-only {count} at {blade_x:.2}");
        (whole, center, blades, blade_x)
    };
    // Seed 11 at z=-20 drives opposite gusts along +X and -X. Require
    // visible motion in the expected direction and exact recovery.
    let (a, right, blades_a, x0) = pose(0.);
    let (b, left, blades_b, x4) = pose(4.);
    assert!(blades_a != blades_b, "blade-only depth did not move");
    assert!(x0 > x4 + 1., "blade-only columns {x0} and {x4}");
    assert!(right > left + 1., "blade centers {right} and {left}");
    assert!(a != b, "gusts did not move the full shadow");
    assert!(a == read(0., 0..plant.count), "wind pose did not repeat");
    assert!(read(4., 0..0) == original, "rollback retained dynamic geometry");
}
