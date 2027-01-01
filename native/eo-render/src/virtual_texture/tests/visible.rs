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
    let every_class = || {
        for (class, free) in [
            (look::CITY_GENERAL, true),
            (look::CITY_GENERAL, false),
            (look::CITY_STREET, true),
            (look::CITY_STREET, false),
            (look::CITY_LANDMARK, false),
            (look::CITY_SPECIAL, false),
            (look::CITY_GLASS, false),
        ] {
            let routed = crate::live_game::owns_camera_faces(class, look::shader_features().park_aaa);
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
    };
    p::with_mask(p::PLAY_DEFAULT_MASK | CITY | p::BIT_MATERIAL_PARALLAX, || {
        look::with_shader_features(production_city_features(), || visible::with(true, || {
            for resolved in [false, true] {
                runtime::resolved::with(resolved, every_class);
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
            for resolved in [false, true] {
                runtime::resolved::with(resolved, || runtime::with_shared_city_test(|| run(true)));
            }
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
    count_in_frame(ctx, source, requests, storage, draws, size, 0)
}

fn count_in_frame(
    ctx: &crate::GpuContext, source: &str, requests: Option<&Requests>, storage: &[u32], draws: &[u32], size: (u32, u32), frame: u32,
) -> Vec<u32> {
    use wgpu::util::DeviceExt;
    let d = &ctx.device;
    let sky = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sky fixture"),
        contents: bytemuck::cast_slice(&[0, frame, 0, 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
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
    // (only a shader with requests reads the frame's number)
    let entries = [
        wgpu::BindGroupEntry { binding: 21, resource: buffer.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 4, resource: sky.as_entire_binding() },
    ];
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries[..views.len()],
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
struct Sky {{ flags: vec4<u32> }}
@group(0) @binding(4) var<uniform> skyu: Sky;
{}
struct RtgOut {{
    @location(0) color: vec4<f32>,
}};
fn rtg_init() {{}}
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
    rtg_init();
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

/// Every pixel makes `lookups` lookups, each of its own page: lookup i takes
/// scan `i % scans` at mip `2 + i / scans`. `flat_uv`: all pixels sample one UV
/// (a face with no UV gradient).
fn probe_shader(flat_uv: bool, lookups: usize) -> String {
    let uv = if flat_uv { "vec2f(0.375, 0.625)" } else { "vec2f(0.25 + in.clip.x / 4096., 0.5 + in.clip.y / 4096.)" };
    let body = format!(
        "var sum = 0.; for (var i = 0u; i < {lookups}u; i++) {{ sum += vt_lookup(VT_BASE + i32(i % VT_SET_COUNT), {uv}, 2u + i / VT_SET_COUNT).scale; }}"
    );
    let base = surfaces(1);
    let start = base.find("    let pixel = vec2u").unwrap();
    let end = base.find("    return rtg_pack(vec4f(sum));").unwrap();
    format!("{}    {body}\n{}", &base[..start], &base[end..])
}

/// Flat UVs and UVs equal over small pixel groups: every page is asked for
/// within `PERIOD` still frames, and over the frames each lookup is picked
/// about equally often.
#[test]
fn every_page_behind_a_still_view_is_asked_for() {
    let Some(ctx) = context() else { return };
    p::with_mask(CITY, || {
        let layout = runtime::layout();
        let pages = layout.count();
        let requests = Requests::new(&ctx.device);
        let storage = vec![0u32; (layout.bytes() / 4) as usize + 4];
        let few = 12.min(layout.sets());
        let many = 4 * layout.sets();
        let period = visible::PERIOD;
        // (name, flat UV, pixels, lookups, frames run, frames allowed)
        for (name, flat, size, lookups, frames, within) in [
            ("flat uv, 64x64", true, (64, 64), few, period, 2),
            ("1x1 pixel", false, (1, 1), few, 8 * period, period),
            ("2x2 pixels", false, (2, 2), few, 2 * period, period),
            ("4x4 pixels", false, (4, 4), few, 2 * period, period),
            ("8x8 pixels", false, (8, 8), few, period, period),
            ("flat uv, 1x1, all scans", true, (1, 1), layout.sets(), 2 * period, period),
            ("more lookups than the period", true, (32, 32), many, period, period),
        ] {
            let shader = source(probe_shader(flat, lookups));
            let mut picks = vec![0u64; pages];
            let mut all = None;
            for frame in 1..=frames {
                let words = count_in_frame(&ctx, &shader, Some(&requests), &storage, &[0], size, frame);
                for (sum, &n) in picks.iter_mut().zip(&words[..pages]) {
                    assert_eq!(n as usize % lookups, 0, "{name}: a pick counts all the pixel's lookups");
                    *sum += u64::from(n) / lookups as u64;
                }
                if all.is_none() && picks.iter().filter(|&&n| n != 0).count() == lookups {
                    all = Some(frame);
                }
            }
            let asked: Vec<u64> = picks.iter().copied().filter(|&n| n != 0).collect();
            let total = u64::from(size.0 * size.1 * frames);
            assert_eq!(asked.iter().sum::<u64>(), total, "{name}");
            assert_eq!(asked.len(), lookups, "{name}");
            let expect = total as f64 / lookups as f64;
            let chi2: f64 = asked.iter().map(|&n| (n as f64 - expect).powi(2) / expect).sum();
            let (low, high) = (asked.iter().min().unwrap(), asked.iter().max().unwrap());
            eprintln!(
                "VT picks {name}: {lookups} pages, all by frame {all:?}; {total} picks over {frames} frames, share {:.3}..{:.3} % (uniform {:.3} %), chi2 {chi2:.1} on {} degrees",
                100. * *low as f64 / total as f64, 100. * *high as f64 / total as f64, 100. / lookups as f64, lookups - 1
            );
            assert!(all.is_some_and(|f| f <= within), "{name}: {all:?} frames");
            // About the 1-in-10,000 point of chi2.
            let degrees = (lookups - 1) as f64;
            assert!(chi2 < degrees + 4. * (2. * degrees).sqrt() + 12., "{name}: chi2 {chi2}");
        }
    });
}

/// One page of a still view: `pixels` pixels show it and each makes `lookups`
/// lookups, one of them of this page (number `index`), so a frame counts
/// `lookups` for every pixel that picked it. Few pixels are followed one by one,
/// each with its own turn as in the shader.
#[derive(Clone)]
struct Seen {
    id: usize,
    pixels: u32,
    lookups: u32,
    /// (turn's phase, this page's number among the pixel's lookups)
    each: Vec<(u32, u32)>,
}

fn uniform(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn frame_words(view: &[Seen], frame: usize, words: &mut [u32], state: &mut u64) {
    words.fill(0);
    let period = visible::PERIOD;
    for seen in view {
        let p = 1. / f64::from(seen.lookups);
        let picks = if !seen.each.is_empty() {
            seen.each
                .iter()
                .filter(|&&(phase, index)| {
                    let turn = (phase + frame as u32) % period + 1;
                    if turn == index {
                        // Past the period a later lookup may still replace it.
                        uniform(state) < (f64::from(period) / f64::from(seen.lookups)).min(1.)
                    } else {
                        (turn > seen.lookups || index > period) && uniform(state) < p
                    }
                })
                .count() as u32
        } else {
            let mean = f64::from(seen.pixels) * p;
            let normal = (-2. * uniform(state).max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * uniform(state)).cos();
            (mean + normal * (mean * (1. - p)).sqrt()).round().max(0.) as u32
        };
        words[seen.id] = picks * seen.lookups;
    }
}

/// `n` mip-0 pages from `from` on, spread over the city's scans: 30 % large on
/// screen, 40 % of 4 to 64 pixels, 30 % of 1 to 3 pixels.
fn still_view(from: usize, n: usize, state: &mut u64) -> Vec<Seen> {
    let sets = runtime::CITY_LAYOUT.sets();
    (from..from + n)
        .map(|i| {
            let id = (i % sets) * eo_assets::virtual_texture::PAGES + (i / sets * 7) % 1024;
            let mut pick = |low: u32, high: u32| low + (uniform(state) * f64::from(high - low + 1)) as u32;
            let (pixels, lookups) = match i % 10 {
                0..3 => (pick(200, 2000), pick(12, 48)),
                3..7 => (pick(4, 64), pick(8, 48)),
                _ => (pick(1, 3), pick(12, 64)),
            };
            let each = if pixels <= 64 {
                (0..pixels).map(|_| (pick(0, 63), pick(1, lookups))).collect()
            } else {
                Vec::new()
            };
            Seen { id, pixels, lookups, each }
        })
        .collect()
}

#[derive(Debug)]
struct Run {
    /// Evictions and pages still wanted over the last frames.
    late_evictions: u64,
    late_visible_evictions: u64,
    resident: usize,
    /// Frames from the view change to 95 % of its large pages resident.
    large_in: Option<usize>,
}

/// An old view fills the pool, then a still view of `visible` pages follows.
/// Eight pages a frame are loaded, as the pump's most.
fn stream(visible_rule: bool, slots: usize, visible: usize) -> Run {
    stream_pan(visible_rule, slots, visible, 0, 1)
}

/// As `stream`, but the new view first slides `pan` pages, one every `every`
/// frames, and only then stands still.
fn stream_pan(visible_rule: bool, slots: usize, visible: usize, pan: usize, every: usize) -> Run {
    let layout = runtime::CITY_LAYOUT;
    let count = layout.count();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let old = still_view(20_000, slots, &mut state);
    let path = still_view(0, visible + pan, &mut state);
    let new = &path[pan..];
    let large: Vec<usize> = new.iter().filter(|s| s.pixels >= 200).map(|s| s.id).collect();
    let mut cache = runtime::Residency::for_layout(layout, slots);
    cache.memory = visible_rule.then(|| visible::Memory::new(count));
    let mut window = Window::new(count + 2);
    let mut words = vec![0u32; count + 2];
    const CHANGE: usize = 600;
    const FRAMES: usize = 6600;
    const LATE: usize = 2600;
    let mut run = Run { late_evictions: 0, late_visible_evictions: 0, resident: 0, large_in: None };
    for frame in 0..FRAMES {
        let at = (frame.saturating_sub(CHANGE) / every).min(pan);
        frame_words(if frame < CHANGE { &old } else { &path[at..at + visible] }, frame, &mut words, &mut state);
        cache.observe_demand(&words, window.push(&words));
        let held: Vec<bool> = if frame >= LATE { new.iter().map(|s| cache.table[s.id] != 0).collect() } else { vec![] };
        let evictions = cache.metrics.evictions;
        let mut loads = 0;
        for id in cache.wanted.clone().into_iter().rev() {
            if loads == 8 {
                break;
            }
            loads += usize::from(cache.admit(id).is_some());
        }
        if frame >= LATE {
            run.late_evictions += cache.metrics.evictions - evictions;
            run.late_visible_evictions +=
                new.iter().zip(held).filter(|&(s, was)| was && cache.table[s.id] == 0).count() as u64;
        }
        if frame >= CHANGE && run.large_in.is_none()
            && large.iter().filter(|&&id| cache.table[id] != 0).count() * 100 >= large.len() * 95
        {
            run.large_in = Some(frame - CHANGE);
        }
    }
    run.resident = new.iter().filter(|s| cache.table[s.id] != 0).count();
    run
}

#[test]
fn a_still_view_stops_evicting_with_visible_requests() {
    // A page seen for the first time, or twice at once, outlasts the gap the
    // shader guarantees.
    let mut memory = visible::Memory::new(1);
    memory.ask(0, 1, 40, true);
    assert!(memory.hold(0) >= u64::from(visible::PERIOD) + 8);
    memory.ask(0, 2, 40, true);
    assert!(memory.hold(0) >= u64::from(visible::PERIOD) + 8);
    // Room: the pool holds the view and its parents. No room: half of it.
    for (name, slots, visible) in [("room", 1600, 1000), ("no room", 500, 1000), ("city pool, no room", 2776, 4000)] {
        let old = stream(false, slots, visible);
        let new = stream(true, slots, visible);
        eprintln!("VT still view, {name} ({slots} slots, {visible} pages): old rule {old:?}");
        eprintln!("VT still view, {name} ({slots} slots, {visible} pages): new rule {new:?}");
        if name == "room" {
            assert_eq!(new.resident, visible, "{name}");
            assert_eq!(new.late_evictions, 0, "{name}");
        } else {
            // 4,000 late frames: nothing like a steady churn.
            assert!(new.late_visible_evictions <= slots as u64 / 100, "{name}: {new:?}");
        }
        assert!(new.large_in <= old.large_in, "{name}: a view change loads no slower: {new:?}, {old:?}");
    }
}

/// Other ratios of slots to pages, and a slow pan that stops: every one comes to
/// rest, parents' slots included.
#[test]
fn a_view_stops_evicting_at_other_ratios_and_after_a_pan() {
    // (slots, visible pages, pages panned, frames a page); a pan is over long
    // before the frames that count evictions.
    for (slots, visible, pan, every) in
        [(1000, 1400, 0, 1), (2776, 2800, 0, 1), (500, 1000, 200, 4), (1000, 1400, 300, 4), (2776, 4000, 1200, 1)]
    {
        let name = format!("{slots} slots, {visible} pages, pan {pan}");
        let new = stream_pan(true, slots, visible, pan, every);
        eprintln!("VT still view, {name}: new rule {new:?}");
        assert!(new.late_evictions <= slots as u64 / 100, "{name}: {new:?}");
        assert!(new.late_visible_evictions <= slots as u64 / 100, "{name}: {new:?}");
        assert!(new.resident * 100 >= slots.min(visible) * 98, "{name}: {new:?}");
    }
}
