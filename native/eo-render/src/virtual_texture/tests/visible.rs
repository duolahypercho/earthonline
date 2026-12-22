//! `--vt-visible-feedback`: the shaders of the G-buffer pass, the pass that
//! adds their requests up, and the frames the streaming sees together.
use super::{p, production_city_features, production_city_source, runtime};
use crate::{agents, look, props};
use runtime::visible::{self, Requests, Window, check, source};

const CITY: u32 = p::BIT_VIRTUAL_TEXTURES | p::BIT_VT_CITY;

#[test]
fn visible_feedback_follows_the_last_switch() {
    let [on, off] = visible::SWITCHES;
    assert!(visible::accepts(on) && visible::accepts(off) && !visible::accepts("--vt-split-feedback"));
    assert!(!visible::requested(["--virtual-texturing", "--vt-split-feedback"].iter()));
    assert!(visible::requested([off, on].iter()));
    assert!(!visible::requested([on, "--virtual-texturing", off].iter()));
    // Without virtual textures there is nothing to ask for.
    p::with_mask(0, || visible::with(true, || assert!(!visible::on())));
    p::with_mask(CITY, || visible::with(true, || assert!(visible::on())));
}

#[test]
fn visible_requests_need_room_beside_the_gbuffer() {
    use wgpu::TextureFormat::{Rgb10a2Unorm, Rgba8Unorm, Rgba16Float};
    let full = [Rgba16Float, Rgba16Float, Rgb10a2Unorm, Rgba16Float, Rgba8Unorm, Rgba16Float];
    let limits = wgpu::Limits {
        max_color_attachments: 8,
        max_color_attachment_bytes_per_sample: 64,
        ..Default::default()
    };
    assert!(visible::fits(&limits, &full), "every traced pass at once, on Apple's tile memory");
    assert!(!visible::fits(&wgpu::Limits { max_color_attachments: 7, ..limits.clone() }, &full));
    assert!(!visible::fits(&wgpu::Limits { max_color_attachment_bytes_per_sample: 56, ..limits }, &full));
}

#[test]
fn visible_requests_replace_every_buffer_write_of_the_city() {
    let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    p::with_mask(p::PLAY_DEFAULT_MASK | CITY | p::BIT_MATERIAL_PARALLAX, || {
        look::with_shader_features(production_city_features(), || visible::with(true, || {
            for (class, free) in [
                (look::CITY_GENERAL, true),
                (look::CITY_GENERAL, false),
                (look::CITY_STREET, true),
                (look::CITY_STREET, false),
                (look::CITY_LANDMARK, false),
                (look::CITY_SPECIAL, false),
                (look::CITY_GLASS, false),
            ] {
                let routed = matches!(class, look::CITY_GENERAL | look::CITY_LANDMARK);
                let src = production_city_source(class, free, routed);
                assert_eq!(src.matches("atomicAdd(&vt_materials").count(), 2, "class {class}");
                let src = source(src);
                assert!(!src.contains("atomicAdd(&vt_materials"), "class {class}");
                check(&src, &["fs_rtg"], true);
                // (`--city-depth-first`) The depth draw may only cover what the colour draw
                // keeps: these are all the ways the city's shaders drop a fragment.
                let drops: std::collections::BTreeSet<_> = src.lines().map(str::trim).filter(|l| l.contains("discard;")).collect();
                let known = [
                    "discard;", // `park_aaa_discard`, F_ALPHA_MASK only
                    "if (pbr_record != 0u && !pbr_core(pbr_record, &s, &m)) { discard; }",
                    "if (!nanite_owns_fragment(in.object, triangle, in.clip.xy)) { discard; }",
                ];
                assert!(drops.iter().all(|l| known.contains(l)), "class {class}: {drops:?}");
                assert_eq!(src.matches("                discard;").count(), src.matches("if (park_aaa_discard) {").count(), "class {class}");
                assert_eq!(src.lines().filter(|l| l.trim() == "discard;").count(), src.matches("if (park_aaa_discard) {").count(), "class {class}");
                let both = crate::city_solid::source(src, routed);
                check(&both, &["fs_rtg"], true);
            }
        }));
    });
}

#[test]
fn visible_requests_replace_the_writes_of_props_and_agents() {
    let features = look::ShaderFeatures {
        car_finish: true,
        car_materials: true,
        physical_materials: true,
        rt_gi: true,
        rt_reflect: true,
        rt_shadows: true,
        virtual_shadow_maps: true,
        vsm_compact_receivers: true,
        supermarket: false,
        interior_pbr: false,
        ..look::ShaderFeatures::ALL
    };
    let run = |samples: bool| {
        assert_eq!(runtime::shared_city(), samples);
        for restir_di in [false, true] {
            look::with_shader_features(look::ShaderFeatures { restir_di, pt_restir_di: false, ..features }, || {
                let opaque = props::prop_draw_source_split(&props::pr_types_src(), true);
                check(&props::prop_receiver_source(&opaque), &["fs_rtg", "prop_fade_rtg"], samples);
                let cars = agents::physical_materials_test_source();
                let receiver = agents::opaque_receiver_source(&cars, "AgOut", "ag_shade(in)");
                check(&receiver, &["fs_rtg"], samples);
                // The draws after the G-buffer pass still count in their shaders.
                assert_eq!(opaque.contains("atomicAdd(&vt_materials"), samples);
                assert_eq!(cars.contains("atomicAdd(&vt_materials"), samples);
            });
        }
    };
    p::with_mask(CITY | p::BIT_TAG_MATERIALS, || {
        visible::with(true, || {
            run(false);
            runtime::with_shared_city_test(|| run(true));
        });
    });
}

#[test]
fn an_unknown_page_lookup_is_refused() {
    p::with_mask(CITY, || {
        let changed = runtime::shader().replacen("atomicAdd(&vt_materials.counts[id], 1u);", "atomicAdd(&vt_materials.counts[id], 2u);", 1)
            + "struct RtgOut {\n    @location(0) color: vec4<f32>,\n};\n";
        assert!(std::panic::catch_unwind(|| source(changed)).is_err());
    });
}

/// Small deterministic numbers for the window's frames.
fn next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state >> 16
}

#[test]
fn window_adds_the_last_frames_and_ranks_a_new_page_at_once() {
    const PAGES: usize = 40;
    let mut window = Window::new(PAGES);
    let mut state = 7;
    for round in 0..2 {
        let mut frames: Vec<Vec<u32>> = vec![];
        for _ in 0..30 {
            let frame: Vec<u32> = (0..PAGES).map(|_| if next(&mut state) % 3 == 0 { next(&mut state) } else { 0 }).collect();
            frames.push(frame.clone());
            let last = &frames[frames.len().saturating_sub(visible::FRAMES)..];
            let demand = window.push(&frame);
            for page in 0..PAGES {
                let sum: u32 = last.iter().map(|f| f[page]).sum();
                assert_eq!(demand[page], sum.max(frame[page] * visible::FRAMES as u32), "round {round}, page {page}");
            }
        }
        // A camera cut forgets the old view.
        window.clear();
    }
    let huge = vec![u32::MAX; PAGES];
    for _ in 0..12 {
        assert!(window.push(&huge).iter().all(|&n| n == u32::MAX));
    }
}

#[test]
fn a_page_missing_from_some_frames_stays_resident_under_pressure() {
    // Two slots. Page 3 is a few pixels wide: its request reaches one frame in
    // six. Page 9 always asks, and page 20 wants a slot from frame 40 on.
    let layout = runtime::PILOT_LAYOUT;
    let words = |frame: usize| {
        let mut w = vec![0u32; layout.count() + 2];
        if frame % 6 == 0 { w[3] = 6; }
        w[9] = 40;
        if frame >= 40 { w[20] = 1; }
        w
    };
    let run = |windowed: bool| {
        let mut cache = runtime::Residency::for_layout(layout, 2);
        let mut window = Window::new(layout.count() + 2);
        let mut lost = 0;
        for frame in 0..80 {
            let seen = words(frame);
            if windowed {
                cache.observe_demand(&seen, window.push(&seen));
            } else {
                cache.observe(&seen);
            }
            for id in cache.wanted.clone().into_iter().rev() {
                cache.admit(id);
            }
            lost += usize::from(cache.table[3] == 0);
        }
        // The report still counts each request once.
        let total: u64 = (0..80).flat_map(|f| words(f)).map(u64::from).sum();
        assert_eq!(cache.metrics.samples, total);
        lost
    };
    assert_eq!(run(true), 0);
    assert!(run(false) > 0, "one frame's sample alone drops the page");
}

fn context() -> Option<crate::GpuContext> {
    let options = crate::GpuOptions::default();
    crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options)
        .map_err(|e| eprintln!("SKIP no GPU adapter: {e:#}"))
        .ok()
}

/// Draws `draws` in order with `source`, then returns the counters. With
/// `requests` the shader has the attachment, else it counts by itself.
fn count(ctx: &crate::GpuContext, source: &str, requests: Option<&Requests>, storage: &[u32], draws: &[u32], size: (u32, u32)) -> Vec<u32> {
    use wgpu::util::DeviceExt;
    let d = &ctx.device;
    let words = runtime::layout().feedback() / 4;
    let buffer = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("requests fixture"),
        contents: bytemuck::cast_slice(storage),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let texture = |format| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        }).create_view(&Default::default())
    };
    let (color, depth) = (texture(look::HDR_FORMAT), texture(crate::DEPTH_FORMAT));
    let request = requests.map(|r| r.view(size));
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) });
    let target = |format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL });
    let targets = [target(look::HDR_FORMAT), target(visible::FORMAT)];
    let views: Vec<_> = std::iter::once(&color).chain(&request).collect();
    let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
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
            module: &module,
            entry_point: Some("fs_rtg"),
            compilation_options: Default::default(),
            targets: &targets[..views.len()],
        }),
        multiview_mask: None,
        cache: None,
    });
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 21, resource: buffer.as_entire_binding() }],
    });
    let staging = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: words * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let attachments: Vec<_> = views.iter().map(|view| Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
        })).collect();
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        for &surface in draws { pass.draw(0..3, surface..surface + 1); }
    }
    if let Some(r) = requests { r.tally(&mut enc, &buffer); }
    enc.copy_buffer_to_buffer(&buffer, 0, &staging, 0, words * 4);
    ctx.queue.submit([enc.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    d.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let mapped = staging.slice(..).get_mapped_range().expect("mapped counts");
    bytemuck::cast_slice(&mapped).to_vec()
}

/// Two full-screen surfaces, 0 in front of 1, that ask for different scans.
/// A pixel makes one to `most` lookups.
fn surfaces(most: u32) -> String {
    format!(
        r#"
const CC0_MAT_LAYERS: u32 = VT_SET_COUNT;
@group(0) @binding(0) var cc0_albedo: texture_2d_array<f32>;
@group(0) @binding(1) var cc0_normal: texture_2d_array<f32>;
@group(0) @binding(2) var cc0_rhm: texture_2d_array<f32>;
@group(0) @binding(3) var cc0_samp: sampler;
struct Cc0Tap {{ alb: vec4f, n: vec2f, rough: f32, ao: f32, h: f32, metal: f32 }}
{}
struct RtgOut {{
    @location(0) color: vec4<f32>,
}};
fn rtg_pack(color: vec4f) -> RtgOut {{
    var out: RtgOut;
    out.color = color;
    return out;
}}
struct Raster {{
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(flat) surface: u32,
}}
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) surface: u32) -> Raster {{
    let xy = array<vec2f, 3>(vec2f(-1., -1.), vec2f(3., -1.), vec2f(-1., 3.));
    return Raster(vec4f(xy[v], select(.75, .25, surface == 1u), 1.), surface);
}}
@fragment fn fs_rtg(in: Raster) -> RtgOut {{
    let pixel = vec2u(in.clip.xy);
    var sum = 0.;
    for (var i = 0u; i <= pixel.x % {most}u; i++) {{
        let layer = VT_BASE + i32(i + 4u * in.surface);
        sum += vt_lookup(layer, in.clip.xy / 256. - vec2f(f32(i)), 3u).scale;
    }}
    return rtg_pack(vec4f(sum));
}}
"#,
        runtime::shader()
    )
}

#[test]
fn gpu_requests_of_the_front_surface_match_its_shader_counts() {
    let Some(ctx) = context() else { return };
    p::with_mask(CITY, || {
        let layout = runtime::layout();
        let pages = layout.count();
        let requests = Requests::new(&ctx.device);
        // Every third page is resident, the others count as missing.
        let mut storage = vec![0u32; (layout.bytes() / 4) as usize + 4];
        for page in (0..pages).step_by(3) { storage[pages + 2 + page] = 1; }
        // Not a whole number of 8x8 tiles.
        let size = (253, 251);
        for most in [1, 3] {
            let shader = surfaces(most);
            let front = count(&ctx, &shader, None, &storage, &[0], size);
            let lookups: u32 = (0..size.0).map(|x| 1 + x % most).sum::<u32>() * size.1;
            assert_eq!(front[..pages].iter().sum::<u32>(), lookups);
            let shader = source(shader);
            for draws in [[1, 0], [0, 1]] {
                let seen = count(&ctx, &shader, Some(&requests), &storage, &draws, size);
                assert_eq!(seen[..pages].iter().sum::<u32>(), lookups, "{most} lookups, order {draws:?}");
                assert_eq!(seen[pages + 1], 0);
                for (page, (&seen, &front)) in seen.iter().zip(&front).enumerate().take(pages + 1) {
                    if most == 1 {
                        assert_eq!(seen, front, "page {page}, order {draws:?}");
                    } else {
                        // A pixel with n lookups adds n with a chance of 1 in n: variance n - 1.
                        let spread = 6. * (f64::from(front) * f64::from(most - 1)).sqrt();
                        assert!((f64::from(seen) - f64::from(front)).abs() <= spread,
                            "page {page}, order {draws:?}: {seen} for {front} lookups");
                    }
                }
            }
        }
    });
}
