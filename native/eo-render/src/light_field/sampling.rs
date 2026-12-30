//! Sample the forward consumer of a completed AO target, not the LF producer.
//! The two cameras and viewport sizes deliberately disagree, as on a DRS change.
use crate::ambient_bake::f16_bits;
use crate::camera::Camera;
use crate::look::{AO_FORMAT, AO_Z_FORMAT, ShaderFeatures, with_shader_features};
use glam::Vec3;
use wgpu::util::{DeviceExt, TextureDataOrder};

fn probe(drs: bool, phase: bool) -> (String, wgpu::naga::Module) {
    let features = ShaderFeatures {
        rt_gi: true, radiance_cache: true, light_field: true, screen_gi: true,
        gi_visibility: true, lf_phase_correct: phase, drs, ..ShaderFeatures::NONE
    };
    // Keep the actual selected code and Look layout. Only the bindings and
    // entry point are local to the probe, as in gi_visibility_tests.rs.
    let city = with_shader_features(features, crate::look::city_shader_source);
    let look = &city[city.find("struct Look {").unwrap()..];
    let mut src = String::from(&look[..look.find("\n};").unwrap() + 3]);
    src += r#"
const SF_REF_LOOKDEV = false;
@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var lk_ao: texture_2d<f32>;
@group(0) @binding(2) var lk_ao_z: texture_2d<f32>;
@group(0) @binding(3) var lk_ao_samp: sampler;
@group(0) @binding(4) var<storage,read_write> pixels: array<vec4f>;
"#;
    let mut add = |name: &str| {
        let body = &city[city.find(&format!("fn {name}(")).unwrap()..];
        src += &body[..body.find("\n}").unwrap() + 2];
        src += "\n";
    };
    if drs {
        add("drs_ao_dims");
        add("drs_clamp_uv");
    }
    if phase {
        add("lf_phase_extent");
        add("lf_phase_uv");
    }
    add("gi_visible_bilinear");
    add("ao_fetch");
    src += "var<private> ao_travel: vec3<f32>;\n";
    src += r#"
@compute @workgroup_size(1)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    let world = pixels[id.x].xyz;
    pixels[id.x] = ao_fetch(world);
}
"#;
    use wgpu::naga::{front::wgsl, valid::*};
    let module = wgsl::parse_str(&src).unwrap_or_else(|err| panic!("{}", err.emit_to_string(&src)));
    Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module)
        .unwrap_or_else(|err| panic!("{}", err.emit_to_string(&src)));
    (src, module)
}

fn sample(ctx: &crate::GpuContext, src: &str, module: &wgpu::naga::Module,
          full: [u32; 2], current: [u32; 2], phase: bool,
          legacy_ao: Option<[u32; 2]>, invalid_stamp: bool) {
    let d = &ctx.device;
    let drs = full != current;
    let [width, height] = if drs { [1920, 1080] } else { full };
    let size = wgpu::Extent3d { width: width / 2, height: height / 2, depth_or_array_layers: 1 };
    let [w, h] = full.map(|x| x as f32);
    let [aw, ah] = full.map(|x| x / 2);
    let mut previous = Camera::new(Vec3::new(1.5, 2., -3.), 0., 0., w / h);
    previous.jitter = [0.5 / w, -0.75 / h];
    let camera = Camera::new(Vec3::new(1.9, 2., -3.), 0.05, 0., w / h);

    // Use the production WGSL offsets, including both previous-AO DRS lanes.
    let (_, ty) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("Look")).unwrap();
    let wgpu::naga::TypeInner::Struct { members, span } = &ty.inner else { unreachable!() };
    let mut data = vec![0f32; *span as usize / 4];
    let mut write = |name: &str, values: &[f32]| {
        let member = members.iter().find(|m| m.name.as_deref() == Some(name)).unwrap();
        let i = member.offset as usize / 4;
        data[i..i + values.len()].copy_from_slice(values);
    };
    write("ao_params", &[1.]);
    write("ao_vp", &previous.view_proj().to_cols_array());
    let stamp = if invalid_stamp { [0., h] } else { [w, h] };
    write("ao_cam", &previous.eye.extend(if phase { stamp[0] } else { 1. }).to_array());
    write("ao_fwd", &previous.forward().extend(if phase { stamp[1] } else { 0. }).to_array());
    write("cam_pos", &camera.eye.to_array());
    write("cam_fwd", &camera.forward().to_array());
    write("inv_view_proj", &camera.view_proj_rel().inverse().to_cols_array());
    write("view_proj_rel", &camera.view_proj_rel().to_cols_array());
    if drs {
        let legacy = legacy_ao.unwrap_or([aw, ah]);
        // On the first non-DRS frame the previous-AO lanes were cleared
        // together with the current DRS lanes. The AO stamp is still old.
        let active = if legacy == [0, 0] { [0, 0] } else { current };
        write("wb", &[1.,0.,0.,active[0] as f32, 0.,1.,0.,active[1] as f32, 0.,0.,1.,legacy[0] as f32]);
        write("dome_zenith", &[0.,0.,0.,legacy[1] as f32]);
    }

    // Seed the post-contact target using the reference fold. This is a
    // receiver fixture, so no RT scene, contact rays or history copies run.
    let (a, gain) = eo_look::contact::fold(0.75, 0.375);
    let spot: [f32; 4] = [gain, gain * 0.5, gain * 0.25, a];
    let background: [f32; 4] = [0.125, 0.25, 0.5, 0.875];
    let none = [0.,0.,0.,1.];
    let poison: [f32; 4] = [32., 8., 16., 0.];
    let index = |x: u32, y: u32| (x + y * size.width) as usize;
    let mut colors = vec![poison.map(f16_bits); (size.width * size.height) as usize];
    // Poison outside the active rectangle has plausible depth: rejection
    // must not accidentally conceal a read of the inactive allocation.
    let mut depth = vec![8f32; colors.len()];
    for y in 0..ah {
        colors[index(0,y)..index(aw,y)].fill(background.map(f16_bits));
    }
    colors[index(320,180)] = spot.map(f16_bits);
    for y in 140..=141 {
        colors[index(192,y)] = spot.map(f16_bits);
        colors[index(193,y)] = poison.map(f16_bits);
        depth[index(193,y)] = 24.;
    }
    depth[index(80,60)] = -1.;

    // An isolated producer centre, the bottom-right full pixel, sky,
    // offscreen, then a mixed footprint on each side of the depth edge.
    let probes = [[640.5,360.5], [w-0.5,h-0.5], [160.5,120.5], [-2.,8.],
                  [385.25,280.75], [385.75,280.75]];
    let inv = previous.view_proj_rel().inverse();
    let points = probes.map(|[x,y]| {
        let ray = inv.project_point3(Vec3::new(2. * x / w - 1., 1. - 2. * y / h, 0.5));
        (previous.eye + ray * (8. / previous.forward().dot(ray))).extend(1.).to_array()
    });
    let buffer = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents, usage,
    });
    use wgpu::BufferUsages as U;
    let uniform = buffer(bytemuck::cast_slice(&data), U::UNIFORM);
    let pixels = buffer(bytemuck::cast_slice(&points), U::STORAGE | U::COPY_SRC);
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: pixels.size(), usage: U::MAP_READ | U::COPY_DST, mapped_at_creation: false,
    });
    let upload = |format, bytes: &[u8]| {
        d.create_texture_with_data(&ctx.queue, &wgpu::TextureDescriptor {
            label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        }, TextureDataOrder::LayerMajor, bytes).create_view(&Default::default())
    };
    let color = upload(AO_FORMAT, bytemuck::cast_slice(&colors));
    let z = upload(AO_Z_FORMAT, bytemuck::cast_slice(&depth));
    let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default()
    });

    // R32Float is unfilterable on the portable path.
    let texture = |filterable| wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable },
        view_dimension: wgpu::TextureViewDimension::D2, multisampled: false,
    };
    let block = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
    let types = [
        block(wgpu::BufferBindingType::Uniform), texture(true), texture(false),
        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        block(wgpu::BufferBindingType::Storage { read_only: false }),
    ];
    let entries = types.into_iter().enumerate().map(|(i,ty)| wgpu::BindGroupLayoutEntry {
        binding: i as u32, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None,
    }).collect::<Vec<_>>();
    let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None, bind_group_layouts: &[Some(&group)], immediate_size: 0,
    });
    use wgpu::BindingResource::{TextureView, Sampler};
    let entries = [uniform.as_entire_binding(), TextureView(&color), TextureView(&z),
        Sampler(&sampler), pixels.as_entire_binding()].into_iter().enumerate()
        .map(|(i,resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect::<Vec<_>>();
    let bindings = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &group, entries: &entries });
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("LF previous AO receiver"), source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: Some(&layout), module: &shader, entry_point: Some("probe"),
        compilation_options: Default::default(), cache: None,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(points.len() as u32, 1, 1);
    }
    enc.copy_buffer_to_buffer(&pixels, 0, &read, 0, pixels.size());
    ctx.queue.submit([enc.finish()]);
    let got: Vec<[f32;4]> = bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &read).unwrap());
    // Legacy interpolation is shifted by a quarter texel at even extents,
    // with additional drift at odd extents because the half plane is floored.
    let weight = (640.5 * aw as f32 / w - 319.5) * (360.5 * ah as f32 / h - 179.5);
    let legacy: [f32; 4] = std::array::from_fn(|i| background[i] + (spot[i] - background[i]) * weight);
    let expected = if invalid_stamp { [none; 6] } else {
        [if phase { spot } else { legacy }, background, none, none, spot, none]
    };
    let checked = if phase { 6 } else { 4 };
    for i in 0..checked {
        assert!(got[i].iter().zip(expected[i]).all(|(&x, y)| (x - y).abs() < 0.007),
            "old={full:?} current={current:?} phase={phase} probe={i} got={:?} want={:?}",
            got[i], expected[i]);
    }
}

#[test]
fn light_field_phase_gpu_fetches_previous_active_ao_with_visibility() {
    let programs = [false,true].map(|drs| [false,true].map(|phase| probe(drs,phase)));
    let opts = crate::GpuOptions::default();
    let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP LF phase GPU readback: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    for (full,current) in [
        ([1920,1080],[1920,1080]), ([1919,1079],[1919,1079]),
        ([1280,720],[1600,900]), ([1600,900],[1280,720]),
    ] {
        for phase in [false,true] {
            let (src,module) = &programs[usize::from(full != current)][usize::from(phase)];
            sample(&ctx,src,module,full,current,phase,None,false);
        }
    }
    // Real selected DRS consumer: previous active extent is 1280x720 in
    // a 1920x1080 allocation, while the next frame has DRS off. Both
    // legacy size lanes are zero. The second case has stale positive
    // lanes (as after a resize). Unwritten texels have plausible depth
    // and poisoned radiance, so a current-size lookup cannot pass.
    let (src,module) = &programs[1][1];
    sample(&ctx,src,module,[1280,720],[1920,1080],true,Some([0,0]),false);
    sample(&ctx,src,module,[1280,720],[1600,900],true,Some([800,450]),false);
    sample(&ctx,src,module,[1280,720],[1600,900],true,Some([800,450]),true);
}
