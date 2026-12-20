//! Compare the actual shared page lookup with the ordinary BC sampler on
//! installed material data. This checks the sampling contract, not frame cost.
use super::*;
use crate::{GpuContext, GpuOptions, cc0};
use eo_assets::cc0 as ac;
use wgpu::BufferUsages as U;

/// Exercise the normal pipeline layout twice, before and after the array
/// replaces the placeholder. Keep this opt-in like the BC comparison.
#[test]
fn virtual_texture_gpu_attach_city_and_queue() -> anyhow::Result<()> {
    run_attachment(crate::pbr_pipeline::BIT_VIRTUAL_TEXTURES)
}

#[test]
fn virtual_texture_gpu_city_pins_under_bulk_pressure() -> anyhow::Result<()> {
    use crate::pbr_pipeline as p;
    run_attachment(p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY)
}

fn run_attachment(mask: u32) -> anyhow::Result<()> {
    use crate::{
        Renderer, RendererInit,
        authored::GpuMaterial,
        scene::{GpuObject, ObjectKind, Vertex},
    };
    let Some(cache) = std::env::var_os("EO_VT_TEST_CACHE").map(std::path::PathBuf::from) else {
        eprintln!("SKIP EO_VT_TEST_CACHE not set");
        return Ok(());
    };
    let root = ac::root().ok_or_else(|| anyhow::anyhow!("missing CC0 pack"))?;
    let options = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options)?;
    crate::pbr_pipeline::with_mask(mask, || {
        assert!(enabled());
        let r = Renderer::from_init(
            &ctx,
            &RendererInit {
                vertices: &[Vertex {
                    pos: [0.; 3],
                    normal: 0,
                    color: 0,
                }; 3],
                indices: &[0, 1, 2],
                objects: &[GpuObject::new(
                    ObjectKind::Building,
                    [0.; 3],
                    [1.; 3],
                    0,
                    3,
                    0,
                )],
                materials: &[GpuMaterial::vertex_colour()],
                extra_vertices: 0,
                extra_indices: if crate::pbr_pipeline::vt_city() { BULK_WORDS } else { 0 },
                groups: &[],
                hlod_enter_m: 0.,
                hlod_exit_m: 0.,
                kit_layers: 0,
                kit_res: 1,
                color_format: wgpu::TextureFormat::Rgba8UnormSrgb,
                sample_count: 1,
                multiplier: 1,
                debug_ids: false,
                blend_first_object: 1,
            },
        )?;
        r.cc0.set_options(cc0::RUN_WALLS);
        assert!(r.attach_cc0(&ctx) > 0);
        assert!(!r.cc0.virtual_ready());
        assert_eq!(r.cc0.run_bits(), 0);
        if crate::pbr_pipeline::vt_city() {
            assert_eq!(layout().sets(), CITY.len());
            for (case, ring) in [false, true].into_iter().enumerate() {
                // First four verified packs arrive while other scans are
                // still loading. Each path gets two fresh tails.
                for i in case * 2..case * 2 + 2 {
                    let def = ac::MATERIAL_SETS.iter().find(|s| s.id == CITY[i]).unwrap();
                    r.cc0.install_virtual(i, vt::load_city_scan(&root, def, Some(&cache), false)?);
                }
                exercise_city_queue(&r, &ctx, ring)?;
            }
            return Ok(());
        }
        for (i, name) in PILOT.iter().enumerate() {
            let def = ac::MATERIAL_SETS.iter().find(|s| s.id == *name).unwrap();
            r.cc0
                .install_virtual(i, vt::load_scan(&root, def, Some(&cache), false)?);
        }
        let mut uploads = crate::upload::UploadQueue::new(MAX_UPLOAD);
        for _ in 0..LOCKED {
            if r.cc0.virtual_ready() {
                break;
            }
            let (stats, _) = uploads.pump(&r, &ctx.queue);
            assert!(stats.bytes > 0 && stats.bytes <= MAX_UPLOAD);
            ctx.queue.submit([]);
        }
        assert!(r.cc0.virtual_ready());
        r.cc0_finish(
            &ctx.queue,
            &[[0.; 4]; cc0::MAT_VEC4],
            &[[0.; 4]; cc0::LAYER_VEC4],
        );
        assert_eq!(r.cc0.run_bits(), cc0::RUN_ON | cc0::RUN_WALLS);
        let stats = r.cc0.virtual_report();
        eprintln!("VT attachment {stats}");
        assert_eq!(stats["cache"]["uploaded_pages"], LOCKED);
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::PollType::wait_indefinitely())?;
        Ok(())
    })
}

const BULK_WORDS: u32 = 1 << 19;

fn exercise_city_queue(r: &crate::Renderer, ctx: &GpuContext, ring: bool) -> anyhow::Result<()> {
    use crate::upload::{Data, Job, Target, UploadQueue, Write};
    let one = CITY_LAYOUT.table() + vt::PAGE_BYTES as u64;
    assert_eq!(r.cc0.cold_pin_reserve(one - 1), 0);
    let mut uploads = UploadQueue::new(2 * one).with_ring(ring);
    // An indivisible finish exceeds the half share by one word. It
    // must not underflow the direct pump or delay pins a third turn.
    let finish_bytes = one + 4;
    let finish = Write {
        target: Target::Index,
        offset: 3 * 4,
        data: Data::Words(vec![0; (finish_bytes / 4) as usize]),
    };
    uploads.push(Job::new(41, vec![], vec![finish]));
    let bulk = Write {
        target: Target::Index,
        offset: 3 * 4,
        data: Data::Words(vec![0; BULK_WORDS as usize]),
    };
    uploads.push(Job::new(42, vec![bulk], vec![]));
    let cache = |key: &str| r.cc0.virtual_report()["cache"][key].as_u64().unwrap();
    let start = cache("upload_bytes");
    let pins = cache("pinned_pages");
    let (stats, done) = uploads.pump(r, &ctx.queue);
    assert_eq!(done, [41]);
    assert_eq!(stats.bytes, finish_bytes);
    ctx.queue.submit([]);
    let (stats, done) = uploads.pump(r, &ctx.queue);
    assert!(stats.bytes <= uploads.budget && done.is_empty());
    assert!(cache("pinned_pages") > pins);
    ctx.queue.submit([]);
    for budget in [one, 262_144, 2 * one - 1, 2 * one] {
        uploads.budget = budget;
        let pins = cache("pinned_pages");
        let before = cache("upload_bytes");
        let total = uploads.total_bytes;
        for _ in 0..2 {
            let (stats, done) = uploads.pump(r, &ctx.queue);
            assert!(stats.bytes <= budget && done.is_empty());
            ctx.queue.submit([]);
        }
        assert!(uploads.pending_tag(42));
        assert!(cache("pinned_pages") > pins, "pin starved at {budget}, ring={ring}");
        assert!(uploads.total_bytes - total > cache("upload_bytes") - before,
            "bulk starved at {budget}, ring={ring}");
    }
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let (stats, done) = uploads.pump(r, &ctx.queue);
        assert!(stats.bytes <= uploads.budget);
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::PollType::wait_indefinitely())?;
        if !done.is_empty() {
            assert_eq!(done, [42]);
            break;
        }
        assert!(Instant::now() < deadline, "bulk did not retire, ring={ring}");
    }
    assert_eq!(uploads.total_bytes, finish_bytes + BULK_WORDS as u64 * 4 + cache("upload_bytes") - start);
    Ok(())
}

#[test]
fn virtual_texture_gpu_bc_edges_fallback_eviction_and_reentry() -> anyhow::Result<()> {
    let Some(root) = ac::root().filter(|p| ac::available(p).is_ok()) else {
        eprintln!("SKIP optional CC0 pack unavailable");
        return Ok(());
    };
    let Some(cache) = std::env::var_os("EO_VT_TEST_CACHE").map(std::path::PathBuf::from) else {
        eprintln!("SKIP EO_VT_TEST_CACHE not set");
        return Ok(());
    };
    let options = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options)?;
    let (d, q) = (&ctx.device, &ctx.queue);
    if !ctx.bc {
        eprintln!("SKIP no BC textures");
        return Ok(());
    }
    let mask = crate::pbr_pipeline::BIT_VIRTUAL_TEXTURES;
    let (src, sampler) =
        crate::pbr_pipeline::with_mask(mask, || (shader(), cc0::Cc0Gpu::new(d).sampler));
    assert!(!src.is_empty());
    let buffer = |size, usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let state = Gpu::new(
        d,
        0,
        buffer(BYTES + 16, U::COPY_SRC | U::COPY_DST | U::STORAGE),
    );
    // Restrict the physical cache to two slots, preserving all tail pages.
    state.stream.lock().unwrap().cache.owners.truncate(2);
    let textures = cc0::FORMATS.map(|format| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 4096,
                height: 4096,
                depth_or_array_layers: 2,
            },
            mip_level_count: vt::LEVELS as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    });
    for (i, name) in PILOT.iter().enumerate() {
        let def = ac::MATERIAL_SETS.iter().find(|s| s.id == *name).unwrap();
        state.install(i, vt::load_scan(&root, def, Some(&cache), false)?);
        if i == 0 {
            let ordinary = ac::load_cached(&root, def, Some(&cache))?;
            for (texture, map) in textures.iter().zip(ordinary.maps) {
                for (mip, data) in map.into_iter().enumerate() {
                    let side = 4096 >> mip;
                    q.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture,
                            mip_level: mip as u32,
                            origin: wgpu::Origin3d { x: 0, y: 0, z: 1 },
                            aspect: wgpu::TextureAspect::All,
                        },
                        &data,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(side * 4),
                            rows_per_image: None,
                        },
                        wgpu::Extent3d {
                            width: side,
                            height: side,
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }
        }
    }
    assert_eq!(state.pump(q, &textures, 4096, 0), (0, 0));
    assert_eq!(state.cold_reserve(4096), 0);
    let reserve = state.cold_reserve(MAX_UPLOAD);
    assert!(reserve > 0 && reserve <= MAX_UPLOAD / 2);
    let (bytes, _) = state.pump(q, &textures, reserve, 0);
    assert!(bytes > 0 && bytes <= reserve);
    for _ in 0..LOCKED {
        if state.ready() {
            break;
        }
        assert!(state.pump(q, &textures, MAX_UPLOAD, 0).0 <= MAX_UPLOAD);
    }
    assert!(state.ready());
    assert_eq!(state.cold_reserve(MAX_UPLOAD), 0);
    let common = include_str!("../cc0.wgsl");
    let tap = common
        .split_once("struct Cc0Tap")
        .unwrap()
        .1
        .split_once("};")
        .unwrap()
        .0;
    let probe = format!("struct Cc0Tap {tap}}};\n{src}")
        + r#"
const CC0_MAT_LAYERS = 4u;
@group(0) @binding(17) var cc0_albedo: texture_2d_array<f32>;
@group(0) @binding(18) var cc0_normal: texture_2d_array<f32>;
@group(0) @binding(19) var cc0_rhm: texture_2d_array<f32>;
@group(0) @binding(20) var cc0_samp: sampler;
@group(0) @binding(0) var<uniform> params: vec4f;
@group(0) @binding(1) var<storage,read_write> errors: array<vec4f>;
@compute @workgroup_size(1)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    let uv = vec2f((params.x + (f32(id.x) - 3.5) * .25) / 4096., .51);
    let dx = exp2(params.y) / 4096.;
    let t = vt_tap(uv, vec2f(dx,0.), vec2f(0.,dx), 0);
    let a = textureSampleLevel(cc0_albedo,cc0_samp,uv,1,params.z);
    let n = textureSampleLevel(cc0_normal,cc0_samp,uv,1,params.z).xy*2.-1.;
    let r = textureSampleLevel(cc0_rhm,cc0_samp,uv,1,params.z);
    errors[id.x] = abs(a-t.alb) + abs(r-vec4f(t.rough,t.ao,t.h,t.metal)) + vec4f(abs(n-t.n),0.,0.);
}
"#;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(probe.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let params = buffer(16, U::COPY_DST | U::UNIFORM);
    let out = buffer(128, U::STORAGE | U::COPY_SRC);
    let views = textures
        .each_ref()
        .map(|t| t.create_view(&Default::default()));
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 17,
                resource: wgpu::BindingResource::TextureView(&views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 18,
                resource: wgpu::BindingResource::TextureView(&views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 19,
                resource: wgpu::BindingResource::TextureView(&views[2]),
            },
            wgpu::BindGroupEntry {
                binding: 20,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 21,
                resource: state.buffer.as_entire_binding(),
            },
        ],
    });
    let draw = |x: f32, lod: f32, reference: f32| {
        state.stamp(q);
        q.write_buffer(&params, 0, bytemuck::cast_slice(&[x, lod, reference, 0.]));
        let read = buffer(128, U::COPY_DST | U::MAP_READ);
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(8, 1, 1);
        }
        state.record(&mut enc);
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, 128);
        q.submit([enc.finish()]);
        let values: Vec<f32> =
            bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        assert!(
            values.iter().all(|&v| v.is_finite() && v <= 0.012),
            "x {x} lod {lod} reference {reference}: {values:?}"
        );
    };
    draw(0., 7.5, 7.5);
    for x in [0., 1280., 0.] {
        state.retire();
        draw(x, 0., 5.);
        let t = Instant::now();
        let mut bytes = 0;
        while bytes == 0 || state.stream.lock().unwrap().outstanding > 0 {
            let (b, _) = state.pump(q, &textures, MAX_UPLOAD, 0);
            assert!(b <= MAX_UPLOAD);
            bytes += b;
            assert!(
                t.elapsed().as_secs() < 5,
                "texture requests failed: {}",
                state.report()
            );
            std::thread::yield_now();
        }
        draw(x, 0., 0.);
        state.pump(q, &textures, MAX_UPLOAD, 0);
    }
    let stats = state.report();
    eprintln!("VT GPU {stats}");
    assert_eq!(stats["evictions"], 4);
    assert!(stats["hits"].as_u64().unwrap() > 0 && stats["misses"].as_u64().unwrap() > 0);
    Ok(())
}


/// Exercise both sides of each physical slice boundary using deliberately
/// distinct BC roughness values. The production POM channel and read
/// functions come from the city's composed shader, not a separate sampler.
#[test]
fn virtual_texture_gpu_city_slice_ends_and_pave_height() -> anyhow::Result<()> {
    if std::env::var_os("EO_VT_TEST_CACHE").is_none() {
        eprintln!("SKIP EO_VT_TEST_CACHE not set");
        return Ok(());
    }
    let options = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options)?;
    let (d, q) = (&ctx.device, &ctx.queue);
    if !ctx.bc {
        eprintln!("SKIP no BC textures");
        return Ok(());
    }
    use crate::{look, pbr_pipeline as p};
    let mask = p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY | p::BIT_MATERIAL_PARALLAX;
    let (city, src) = p::with_mask(mask, || {
        (look::city_shader_source(), shader())
    });
    assert!(!src.is_empty());
    let function = |name: &str| {
        let (_, start) = city.split_once(&format!("fn {name}(")).unwrap();
        let (body, _) = start.split_once("\n}").unwrap();
        format!("fn {name}({body}\n}}\n")
    };
    let common = include_str!("../cc0.wgsl");
    let tap = common.split_once("struct Cc0Tap").unwrap().1.split_once("};").unwrap().0;
    let layout = CITY_LAYOUT;
    let names = ["cobblestone_floor_08", "patterned_concrete_pavers"];
    let layers = names.map(|name| layout.sources.iter().position(|&n| n == name).unwrap());
    let probe = format!(
        "struct Cc0Tap {tap}}};\n{src}{}{}{}{}\nconst CC0_MAT_LAYERS = {}u;\nconst PAVERS = array<i32,2>({}i,{}i);",
        function("cc0_pom_slot"), function("cc0_pom_channel"), function("cc0_sample_rhm"),
        function("pom_read"), layout.sets(), layers[0], layers[1],
    ) + r#"
@group(0) @binding(17) var cc0_albedo: texture_2d_array<f32>;
@group(0) @binding(18) var cc0_normal: texture_2d_array<f32>;
@group(0) @binding(19) var cc0_rhm: texture_2d_array<f32>;
@group(0) @binding(20) var cc0_samp: sampler;
@group(0) @binding(1) var<storage,read_write> output: array<vec4f>;
@compute @workgroup_size(1)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    let layer = PAVERS[id.x & 1u];
    let uv = (vec2f(f32(id.x) * 128. + 64., 64.)) / VT_SIDE;
    let dx = vec2f(1. / VT_SIDE, 0.);
    let dy = vec2f(0., 1. / VT_SIDE);
    let address = vt_lookup(layer, uv, 0u);
    let tap = vt_tap(uv, dx, dy, layer);
    let channel = cc0_pom_channel(layer);
    let h = pom_read(cc0_rhm, cc0_samp, cc0_pom_slot(layer), uv, dx, dy, channel);
    output[id.x] = vec4f(f32(address.slice), tap.rough, h, f32(channel));
}
"#;
    let textures = cc0::FORMATS.map(|format| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: Some("city VT fixture atlas"),
            size: wgpu::Extent3d {
                width: vt::SIDE as u32,
                height: vt::SIDE as u32,
                depth_or_array_layers: layout.slices as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    });
    let slots = [SLOTS - 1, SLOTS, 2 * SLOTS - 1, 2 * SLOTS, 3 * SLOTS - 1];
    let rough = [0.2, 0.35, 0.5, 0.65, 0.8];
    let mut table = vec![0u32; layout.count()];
    let fallback = |i: usize, rough_default| {
        let mut def = *ac::MATERIAL_SETS.iter().find(|s| s.id == names[i & 1]).unwrap();
        def.rough_default = rough_default;
        vt::unavailable_scan(&def)
    };
    for (i, (&slot, &r)) in slots.iter().zip(rough.iter()).enumerate() {
        let pack = fallback(i, r);
        assert!(!pack.pageable());
        upload(q, &textures, 0, slot, &pack.tail[0]);
        let id = layers[i & 1] * vt::PAGES + vt::page_id(0, i, 0).unwrap();
        table[id] = (slot + 1) as u32;
    }
    let coarse = fallback(0, 0.95);
    let coarse_id = layers[0] * vt::PAGES + vt::FINE;
    let coarse_slot = layers[0] * vt::PINNED;
    upload(q, &textures, 0, coarse_slot, &coarse.tail[0]);
    table[coarse_id] = (coarse_slot + 1) as u32;
    let fine_id = layers[0] * vt::PAGES + vt::page_id(0, 0, 0).unwrap();
    let buffer = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage, mapped_at_creation: false,
    });
    let prefix = buffer(layout.bytes() + 16, U::COPY_DST | U::STORAGE);
    let bytes = (slots.len() * 16) as u64;
    let output = buffer(bytes, U::STORAGE | U::COPY_SRC);
    let views = textures.each_ref().map(|t| t.create_view(&Default::default()));
    let sampler = cc0::Cc0Gpu::new(d).sampler;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(probe.into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &module, entry_point: Some("probe"),
        compilation_options: Default::default(), cache: None,
    });
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::TextureView(&views[0]) },
            wgpu::BindGroupEntry { binding: 18, resource: wgpu::BindingResource::TextureView(&views[1]) },
            wgpu::BindGroupEntry { binding: 19, resource: wgpu::BindingResource::TextureView(&views[2]) },
            wgpu::BindGroupEntry { binding: 20, resource: wgpu::BindingResource::Sampler(&sampler) },
            wgpu::BindGroupEntry { binding: 21, resource: prefix.as_entire_binding() },
        ],
    });
    let draw = |table: &[u32], expected: [f32; 5], first_slice: usize| {
        q.write_buffer(&prefix, layout.feedback(), bytemuck::cast_slice(table));
        let read = buffer(bytes, U::COPY_DST | U::MAP_READ);
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(slots.len() as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&output, 0, &read, 0, bytes);
        q.submit([enc.finish()]);
        let values: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
        for (i, [slice, roughness, height, channel]) in values.into_iter().enumerate() {
            let expected_slice = if i == 0 { first_slice } else { slots[i] / SLOTS };
            assert_eq!(slice, expected_slice as f32, "physical slice {i}");
            assert!((roughness - expected[i]).abs() < 0.02, "roughness {i}: {roughness}");
            assert!((height - 0.5).abs() < 0.02, "POM height {i}: {height}");
            assert_eq!(channel, 4.0, "virtual POM channel {i}");
        }
    };
    draw(&table, rough, slots[0] / SLOTS);
    table[fine_id] = 0;
    let mut degraded = rough;
    degraded[0] = 0.95;
    draw(&table, degraded, coarse_slot / SLOTS);
    table[fine_id] = (slots[0] + 1) as u32;
    draw(&table, rough, slots[0] / SLOTS);
    Ok(())
}
