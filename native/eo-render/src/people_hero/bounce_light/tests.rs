use super::*;
use crate::look::{LookGpu, LookInit, ShaderFeatures, with_shader_features};
use crate::people_hero::{HeroPeopleFeatures, draw_layout_entries, hero_shader_sources};
use wgpu::naga;
use wgpu::util::DeviceExt;

/// Buffers a stage that wgpu-hal's Metal backend offers.
const METAL_BUFFERS: u32 = 29;

fn features() -> ShaderFeatures {
    ShaderFeatures {
        rt_gi: true, radiance_cache: true, light_field: true, dynamic_lighting: true,
        interior_volumes: true, interior_pbr: true, ..ShaderFeatures::NONE
    }
}

/// Builds in this thread carry the light, or not, whatever the launch.
fn built_with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_BUILT.set(self.0);
        }
    }
    let _reset = Reset(TEST_BUILT.replace(Some(on)));
    body()
}

fn with_cache<R>(body: impl FnOnce() -> R) -> R {
    with_shader_features(features(), || crate::radiance_cache::with_lumen_radiance_cache(true, body))
}

fn module(name: &str, source: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    module
}

/// Every hero shader that takes indirect light, with every feature and none, both ways.
fn hero_modules() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for bits in [0, u32::MAX] {
        let features = HeroPeopleFeatures::from_bits(bits);
        for ids in [false, true] {
            let s = hero_shader_sources(features, ids);
            for (name, text) in [("skin", s.skin), ("eye", s.eye), ("hair", s.hair), ("fur", s.fur)] {
                out.push((format!("{name} {bits:x} {ids}"), text));
            }
            out.push((format!("strands {bits:x} {ids}"), crate::people_strands::draw_shader_source(features, ids)));
        }
    }
    out
}

#[test]
fn hero_bounce_light_shaders_validate_and_leave_the_off_source_alone() {
    with_cache(|| {
        let off = built_with(false, hero_modules);
        let new = built_with(true, hero_modules);
        for ((name, off), (_, new)) in off.iter().zip(&new) {
            assert!(!off.contains("h_bounce") && !off.contains("hb_slot"), "{name}");
            assert!(new.contains("fn hero_rig_irradiance_iv("), "{name}");
            if name.starts_with("skin ") || name.starts_with("eye ") {
                assert!(off.contains("fn hskin_rig_share() -> f32 { return 1.0; }"), "{name}");
                assert!(new.contains("fn hskin_rig_share() -> f32 { return 1.0 - hb_share; }"), "{name}");
                assert!(new.contains("open_sky * hskin_rig_share()"), "{name}");
            }
            module(name, new);
        }
    });
}

#[test]
fn hero_bounce_light_stacked_strand_variants_validate() {
    with_cache(|| {
        for enabled in [false, true] {
            let source = built_with(enabled, || {
                crate::people_strands::stacks_draw_source(HeroPeopleFeatures::ALL, 64)
            });
            module("stacked strands", &source);
            module("stacked strands with lamp taps",
                &crate::light_samples::lamp_receivers::hero(source, true, true));
        }
    });
}

#[test]
fn hero_bounce_light_stacked_strand_uses_the_measured_owner() {
    use crate::wgsl_cpu::{Shader, V};

    let source = with_cache(|| built_with(true, || {
        crate::people_strands::stacks_draw_source(HeroPeopleFeatures::ALL, 64)
    }));
    let mut shader = Shader::new(module("stacked bounce", &source));
    // Stop at shading, then read the actual bounce term separately so
    // neither sky nor direct lamps can hide selection of the wrong actor.
    shader.stub("strand_measured_radiance", V::vec(&[0.; 3]));
    let field = |ty: &str, name: &str, value: V| {
        let mut fields = shader.zeros(ty).list().to_vec();
        fields[shader.member(ty, name)] = value;
        V::L(fields)
    };
    let first = V::vec(&[0.25, 0., 0., 1.]);
    let next = V::vec(&[0., 0., 0.75, 1.]);
    let samples = (HEIGHTS * DIRECTIONS) as usize;
    let probes = [vec![first.clone(); samples], vec![next.clone(); samples]].concat();
    shader.store(&shader.global("h_bounce"), V::L(probes));
    shader.store(&shader.global("h_instances"), V::L(vec![shader.zeros("HeroInstance"); 2]));
    shader.store(&shader.global("hframe"), field("HeroFrame", "cam_pos", V::vec(&[0., 0., 1., 1.])));
    let normal = V::vec(&[1., 0., 0.]);
    let record = field("StrandRecord", "tan", normal.clone());
    let empty = V::vec(&[0.; 4]);
    let initial = shader.load(&shader.global("hb_slot"));
    for (dom, expected) in [(2., first), (3., next), (1., empty.clone()), (4., empty)] {
        // Each invocation starts with its own private variables.
        shader.store(&shader.global("hb_slot"), initial.clone());
        let uniform = field("HeroStrandDomUniform", "params", V::vec(&[0., 0., dom, 0.]));
        shader.store(&shader.global("h_strand_dom_u"), uniform);
        shader.call("strand_record_radiance", vec![record.clone()]).unwrap();
        let bounce = shader.call("hb_light", vec![V::vec(&[0.; 3]), normal.clone()]).unwrap();
        assert_eq!(bounce, expected, "DOM code {dom}");
    }
}

/// A game launched without the switch keeps its shaders and layout whatever a job toggles: the
/// layout has no binding for the buffer.
#[test]
fn hero_bounce_light_toggle_without_the_switch_builds_nothing() {
    let _toggles = crate::lab::test_toggles();
    crate::lab::set_toggles(Some([("hero_bounce_light".to_string(), "1".to_string())].into()));
    let carries = built();
    let skin = with_cache(|| hero_shader_sources(HeroPeopleFeatures::from_bits(u32::MAX), false).skin);
    crate::lab::set_toggles(None);
    assert!(!carries && !skin.contains("h_bounce"));
}

#[test]
fn hero_bounce_light_compute_validates() {
    with_cache(|| {
        module("bounce light", &compute_source());
    });
}

fn no_card() -> crate::GpuContext {
    let limits = wgpu::Limits {
        max_storage_buffers_per_shader_stage: METAL_BUFFERS,
        max_buffers_and_acceleration_structures_per_shader_stage: METAL_BUFFERS,
        ..wgpu::Limits::unlimited()
    };
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions { enable: true, limits: Some(limits), ..Default::default() },
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    crate::rt_scene::with_test_ray_queries(|| crate::GpuContext::new(instance, None, crate::GpuOptions::default())).expect("a device without a card")
}

/// The hero draws' layout with the buffer in it, and the compute pass's, under Metal's buffers a
/// stage; and no hero shader names a group 0 binding the layout lacks.
#[test]
fn hero_bounce_light_layouts_hold_under_metal_limits() {
    with_cache(|| {
        let ctx = no_card();
        let d = &ctx.device;
        let empty = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &[0; 256], usage: wgpu::BufferUsages::STORAGE });
        let look = LookGpu::new(d, LookInit {
            object_buf: &empty, group_buf: &empty, object_count: 1, compact: false, counts: None, bounded: false,
            output_format: wgpu::TextureFormat::Rgba8UnormSrgb, sample_count: 1, debug_ids: false, vertex_stride: 20,
        });
        for inset in [false, true] {
            let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
            let entries = draw_layout_entries(inset, true);
            let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
            d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None, bind_group_layouts: &[Some(&bgl), Some(look.main_bind_group_layout())], immediate_size: 0,
            });
            assert!(pollster::block_on(scope.pop()).is_none(), "inset {inset}");
        }
        let modules = built_with(true, hero_modules);
        let numbers: Vec<u32> = draw_layout_entries(true, true).iter().map(|e| e.binding).collect();
        for (name, text) in &modules {
            for (_, global) in module(name, text).global_variables.iter() {
                if let Some(at) = &global.binding && at.group == 0 {
                    assert!(numbers.contains(&at.binding), "{name}: binding {}", at.binding);
                }
            }
        }
        let vp = crate::camera::Camera::new(glam::Vec3::ZERO, 0., 0., 1.6).view_proj_rel();
        let mut uniform = vec![0f32; crate::look::LOOK_UNIFORM_BYTES / 4];
        uniform[0..16].copy_from_slice(&vp.to_cols_array());
        let scene = crate::rt_scene::exact_tests::visibility::scene_of(ctx, &[[0.; 16]], &uniform, true, false, 0.);
        let d = &scene.ctx.device;
        let scope = d.push_error_scope(wgpu::ErrorFilter::Validation);
        let cache = crate::radiance_cache::create_sample_bind_group_layout(d);
        BounceLight::pipeline(d, scene.scene.bind_group_layout(), &cache, false);
        crate::one_light_cache::with_launched(|| {
            for even in [false, true] {
                BounceLight::pipeline(d, scene.scene.bind_group_layout(), &cache, even);
            }
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            panic!("{error}");
        }
    });
}

#[test]
fn hero_bounce_light_counts_the_floors_share() {
    // two people: the first answered in full, the second half; a third slot is not theirs
    let person = |share: f32| [0., 0., 0., share].repeat((HEIGHTS * DIRECTIONS) as usize);
    let values = [person(1.), person(0.5), person(0.)].concat();
    assert_eq!(floor_share(&values, 2), 0.25);
    assert_eq!(floor_share(&values, 0), 0.);
}

/// A half float of a value that is zero or a normal one with no rounding to do.
fn half_float(v: f32) -> u16 {
    let b = v.to_bits();
    if v == 0. { 0 } else { ((((b >> 23) - 112) << 10) | ((b >> 13) & 0x3ff)) as u16 }
}

/// The furnace: every probe holds the same irradiance on every side, as in a uniformly lit closed
/// box, where the crowd's gather gives that same value. So must the person's six directions at
/// every height, in full (no floor left).
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn hero_bounce_light_furnace_gives_the_crowds_irradiance_gpu() {
    const E: f32 = 0.25;
    const DIMS: u32 = 4;
    const SPACING: f32 = 2.;
    let Some(ctx) = crate::rt_scene::test_context() else {
        eprintln!("SKIP: no ray-query adapter");
        return;
    };
    with_cache(|| {
        let uniform = vec![0f32; crate::look::LOOK_UNIFORM_BYTES / 4];
        let scene = crate::rt_scene::exact_tests::visibility::scene_of(ctx, &[[0.; 16]], &uniform, true, false, 0.);
        let (d, q) = (&scene.ctx.device, &scene.ctx.queue);
        let init = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
        // far above the scene's geometry, so every segment to a probe is clear
        let feet = [0f32, 100., 0.];
        // the cache's uniform: three cascades' origin and spacing, grids, scroll, eye, two more
        let mut rc = [0u32; 48];
        for (at, v) in [feet[0] - 3., feet[1] - 2., feet[2] - 3., SPACING].into_iter().enumerate() {
            rc[at] = v.to_bits();
        }
        rc[12..15].copy_from_slice(&[DIMS; 3]);
        for (at, v) in [0f32, 101., -5., 1000.].into_iter().enumerate() {
            rc[36 + at] = v.to_bits();
        }
        let rc = init(bytemuck::cast_slice(&rc), wgpu::BufferUsages::UNIFORM);
        let states = [[0f32, 0., 0., 1.]; 2].concat().repeat((DIMS * DIMS * DIMS) as usize);
        let states = init(bytemuck::cast_slice(&states), wgpu::BufferUsages::STORAGE);
        let atlas = |width: u32, height: u32, texel: [f32; 4]| {
            let half: Vec<u8> = texel.iter().flat_map(|&v| half_float(v).to_le_bytes()).collect();
            let size = wgpu::Extent3d { width, height, depth_or_array_layers: 3 };
            let tex = d.create_texture_with_data(q, &wgpu::TextureDescriptor {
                label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
            }, wgpu::util::TextureDataOrder::LayerMajor, &half.repeat((width * height * 3) as usize));
            tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
        };
        let irradiance = atlas(2400, 240, [E, E, E, 1.]);
        // mean distance beyond every point: each probe sees it
        let visibility = atlas(3360, 336, [100., 10_000., 0., 1.]);
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default()
        });
        let cache_layout = crate::radiance_cache::create_sample_bind_group_layout(d);
        let cache = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &cache_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: rc.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&irradiance) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&visibility) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: states.as_entire_binding() },
            ],
        });
        let mut instance = [0f32; 32];
        instance[..4].copy_from_slice(&[feet[0], feet[1], feet[2], 1.]);
        let instances = init(bytemuck::cast_slice(&instance), wgpu::BufferUsages::STORAGE);
        let mut counts = [0u32; 12];
        counts[0] = 1;
        let counts = init(bytemuck::cast_slice(&counts), wgpu::BufferUsages::UNIFORM);
        let light = BounceLight::new(d);
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: BYTES, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        // (the test scene's own group: the traced scene's holds a structure that no frame has built)
        light.encode(d, &mut enc, (scene.scene.bind_group_layout(), &scene.bg), &cache_layout, &cache, &counts, &instances, 1, None);
        enc.copy_buffer_to_buffer(&light.buffer, 0, &read, 0, BYTES);
        q.submit([enc.finish()]);
        let values: Vec<f32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(&scene.ctx, &read).unwrap());
        for (i, v) in values[..(HEIGHTS * DIRECTIONS) as usize * 4].chunks(4).enumerate() {
            assert!(v[..3].iter().all(|&c| (c - E).abs() < 1e-3), "height {} direction {}: {v:?}", i / 6, i % 6);
            assert_eq!(v[3], 1., "height {} direction {}", i / 6, i % 6);
        }
    });
}

/// (`--one-light-cache` bit 8) the pass with the cells' reading validates.
#[test]
fn one_light_cache_hero_floor_reads_the_cells() {
    with_cache(|| crate::one_light_cache::with_launched(|| {
        let s = compute_source();
        assert!(s.contains("hb_lane[lane] = hb_cells_ray(p, lane);") && s.contains("            hb_cells((slot"));
        assert_eq!(s.matches("if ((br_bits() & 8u) != 0u)").count(), 2, "the rays and their sum choose alike");
        module("hero-bounce-light with cells", &s);
    }));
}

/// Each thread traces its own ray: what adds the rays up traces none, both ways of reading.
#[test]
fn hero_bounce_light_sums_trace_no_rays() {
    let body = |text: &str, name: &str| {
        let from = text.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("{name}"));
        text[from..].split_once("\n}\n").unwrap().0.to_string()
    };
    let cells = crate::wgsl!("../../people_hero_bounce_light_cells.wgsl");
    let probes = crate::wgsl!("../../people_hero_bounce_light.wgsl");
    for sum in [body(cells, "hb_cells"), body(probes, "hb_point")] {
        for trace in ["rt_hit_ex", "hb_connected", "hb_sun", "br_hit", "_ray("] {
            assert!(!sum.contains(trace), "{trace} in {sum}");
        }
    }
    let entry = body(probes, "hero_bounce_cs");
    assert_eq!(entry.matches("hb_point_ray(").count(), 1);
    assert!(probes.contains("@workgroup_size(64)") && probes.contains("const HB_LANES: u32 = 64u;"));
}

/// (`--hero-bounce-even`) the even pass validates and Metal writes it, with rooms and without;
/// the pass without it holds none of its words.
#[test]
fn hero_bounce_even_validates_writes_metal_and_leaves_the_plain_pass_alone() {
    with_cache(|| crate::one_light_cache::with_launched(|| {
        for enclosed in [false, true] {
            let mut f = features();
            f.interior_volumes = enclosed;
            f.interior_pbr = enclosed;
            with_shader_features(f, || {
                let plain = compute_source();
                for word in ["hb_was", "hb_turn", "HB_TURNS", "hb_cells_ray_whole"] {
                    assert!(!plain.contains(word), "{word}");
                }
                let even = even_source();
                assert_eq!(even.matches("hb_keep(slot, height,").count(), 1);
                let naga = module("even", &even);
                let _info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&naga)
                    .unwrap();
                #[cfg(target_os = "macos")]
                {
                    let options = naga::back::msl::Options { lang_version: (2, 4), fake_missing_bindings: true, ..Default::default() };
                    naga::back::msl::write_string(&naga, &_info, &options, &Default::default()).expect("Metal text");
                }
            });
        }
    }));
}
