//! Run alone with --ignored --nocapture --test-threads=1. Exercise only
//! the native backends of this OS, without changing device eligibility.
use super::{query_fallback, resolve_ray_features};
use eo_render::{
    GpuContext, GpuOptions, ambient,
    look::{self, ShaderFeatures},
    rt_gi,
    rt_scene::{self, RtGeom, RtKey, RtScene, RtSceneInit},
    scene::{ObjectKind, Vertex},
    wgpu::{self, BufferUsages as B, util::DeviceExt},
};
use serde_json::json;

#[test]
#[ignore = "native device selection and software GPU fallback"]
fn lumen_software_only_denies_queries_but_keeps_the_gi_request() {
    let [force, normal] = rt_scene::query_device::SOFTWARE;
    if !std::env::args().any(|a| a == force) {
        // Device options are process arguments. Exercise the same parser as play.
        let full = concat!(module_path!(), "::lumen_software_only_denies_queries_but_keeps_the_gi_request");
        let name = full.split_once("::").unwrap().1;
        let run = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--ignored", "--nocapture", "--test-threads=1", "--",
                   "--play", "--rt-gi", "--ambient-volume", normal, force])
            .output().unwrap();
        let out = String::from_utf8_lossy(&run.stdout);
        let err = String::from_utf8_lossy(&run.stderr);
        assert!(run.status.success() && out.contains("1 passed; 0 failed") && err.contains("forced software readback"),
            "{out} {err}");
        eprintln!("{err}");
        return;
    }
    assert!(rt_scene::query_device::software_only());
    let raw = std::env::args().skip_while(|s| s != "--play").collect::<Vec<_>>();
    let args = crate::play::parse_args(&raw).unwrap();
    assert!(args.look.lighting.rt_gi);
    rt_scene::set_wanted(args.look.lighting.rt_gi);
    let options = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options).unwrap();
    let status = super::query_device(&ctx);
    assert_eq!(status["requested"], true);
    assert_eq!(status["software_only"], true);
    assert_eq!(status["enabled"], false);
    assert!(status["fallback_reason"].as_str().unwrap().contains(force));
    assert!(!ctx.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY));
    let mut f = ShaderFeatures::of(&args.look, false, false, false);
    resolve_ray_features(&args, &mut f, ctx.ray_query);
    assert!(!f.rt_gi && !f.rt_reflect && args.look.lighting.rt_gi);
    let sample = look::with_shader_features(f, || submit(&ctx));
    eprintln!("forced software readback {sample} {status}");
}

#[test]
#[ignore = "native GPU inventory and dispatch, one backend at a time"]
fn lumen_native_adapter_receipt() {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            rt_scene::set_wanted(self.0);
        }
    }
    let _restore = Restore(rt_scene::wanted());
    let mut args = crate::parse_args_from(&["--bench".into(), "--rt-gi".into()]).unwrap();
    args.look.lighting.rt_gi = true;
    args.look.lighting.rt_reflect = true;
    args.look.lighting.path_trace = false;
    args.look.radiance_cache = true;
    args.look.light_field = true;
    let mut exercised = 0;
    for (mask, backend) in [
        #[cfg(target_os = "macos")]
        (wgpu::Backends::METAL, wgpu::Backend::Metal),
        #[cfg(target_os = "windows")]
        (wgpu::Backends::DX12, wgpu::Backend::Dx12),
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        (wgpu::Backends::VULKAN, wgpu::Backend::Vulkan),
    ] {
        let opts = GpuOptions {
            backends: mask,
            ..Default::default()
        };
        let instance = GpuContext::create_instance(&opts);
        let adapters = pollster::block_on(instance.enumerate_adapters(mask));
        let query = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        let inventory: Vec<_> = adapters.iter().map(|adapter| {
            let info = adapter.get_info();
            assert_eq!(info.backend,backend);
            json!({"name":info.name,"device_type":format!("{:?}",info.device_type),
                   "vendor":info.vendor,"device":info.device,"driver":info.driver,
                   "driver_info":info.driver_info,"advertises_query":adapter.features().contains(query)})
        }).collect();
        eprintln!(
            "{}",
            json!({"probe":"lumen_inventory","backend":format!("{backend:?}"),"adapters":inventory})
        );
        if adapters.is_empty() {
            continue;
        }
        // Open both devices through production selection. Always prove the
        // fallback independently, including on query-capable Metal hardware.
        for request in [false, true] {
            rt_scene::set_wanted(request);
            let options = GpuOptions {
                backends: mask,
                ..Default::default()
            };
            let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options)
                .unwrap_or_else(|e| {
                    panic!("opening {backend:?}, query requested {request}: {e:#}")
                });
            assert_eq!(ctx.info.backend, backend);
            assert_ne!(
                ctx.info.device_type,
                wgpu::DeviceType::Cpu,
                "software adapter cannot certify hardware"
            );
            let advertised = ctx.adapter_features.contains(query);
            let enabled = ctx.device.features().contains(query);
            assert_eq!(
                enabled,
                request && backend == wgpu::Backend::Metal && advertised
            );
            assert_eq!(ctx.ray_query, enabled);
            let reason = query_fallback(backend, ctx.adapter_features, enabled);
            assert_eq!(reason.is_none(), enabled);
            let mut f = ShaderFeatures::NONE;
            resolve_ray_features(&args, &mut f, enabled);
            assert_eq!(
                [f.rt_gi, f.rt_reflect, f.radiance_cache, f.light_field],
                [enabled; 4]
            );
            // Exercise one native GI pipeline family, independently of the
            // other optional passes whose request flags were checked above.
            let tested = ShaderFeatures {
                rt_gi: f.rt_gi,
                ..ShaderFeatures::NONE
            };
            let sample = look::with_shader_features(tested, || {
                rt_gi::with_lumen_screen_probes(enabled, || submit(&ctx))
            });
            eprintln!(
                "{}",
                json!({"probe":"lumen_submission","backend":format!("{backend:?}"),
                "selected":ctx.info.name,"driver":ctx.info.driver,"ray_requested":request,
                "feature_available":advertised,"feature_enabled":enabled,
                "fallback":reason.map(|why|why.reason()), "rt_gi":f.rt_gi,
                "reflection":f.rt_reflect,"radiance_cache":f.radiance_cache,"light_field":f.light_field,
                "screen_probe_pipelines_built":enabled,
                "submitted":if enabled {"scene_hit"} else {"ambient_visibility"},
                "readback":sample})
            );
            exercised += 1;
        }
    }
    assert!(exercised >= 2, "no native hardware backend submitted work");
}

/// A software fallback cannot certify hardware. Exercise one backend at
/// a time so unavailability of one driver cannot hide another device.
#[cfg(target_os = "windows")]
#[test]
#[ignore = "requires native DX12 and an explicit --ray-query-preview after --"]
fn lumen_preview_dx12_submission() {
    submit_preview(wgpu::Backends::DX12, wgpu::Backend::Dx12);
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[test]
#[ignore = "requires native Vulkan and an explicit --ray-query-preview after --"]
fn lumen_preview_vulkan_submission() {
    submit_preview(wgpu::Backends::VULKAN, wgpu::Backend::Vulkan);
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn submit_preview(mask: wgpu::Backends, backend: wgpu::Backend) {
    assert!(rt_scene::query_device::preview(), "supply -- --ray-query-preview after the test flags");
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { rt_scene::set_wanted(self.0); }
    }
    let _restore = Restore(rt_scene::wanted());
    for request in [false, true] {
        rt_scene::set_wanted(request);
        let options = GpuOptions { backends: mask, ..Default::default() };
        let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options)
            .unwrap_or_else(|e| panic!("opening {backend:?}, requested {request}: {e:#}"));
        assert_eq!(ctx.info.backend, backend);
        assert!(matches!(ctx.info.device_type, wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu));
        let enabled = ctx.device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        assert_eq!(enabled, ctx.ray_query);
        let tested = ShaderFeatures { rt_gi: enabled, ..ShaderFeatures::NONE };
        let sample = look::with_shader_features(tested, || {
            rt_gi::with_lumen_screen_probes(enabled, || submit(&ctx))
        });
        eprintln!("{}", json!({
            "probe":"lumen_native_preview", "backend":format!("{backend:?}"), "adapter":ctx.info.name,
            "driver":ctx.info.driver_info, "requested":request, "enabled":enabled,
            "preview_fallback":ctx.query_preview_fallback, "readback":sample,
        }));
        assert_eq!(enabled, request, "native query submission was not verified on {backend:?}");
    }
}

fn submit(ctx: &GpuContext) -> f32 {
    let (d, q) = (&ctx.device, &ctx.queue);
    let mut enc = d.create_command_encoder(&Default::default());
    let mut layouts = vec![];
    let mut scene = None;
    let source = if ctx.ray_query {
        let upload = |contents: &[u8], usage| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let vertices = [[-2., -2., -2.], [2., -2., -2.], [0., 2., -2.]].map(|pos| Vertex {
            pos,
            normal: 0x7f0000,
            color: 0x808080,
        });
        let vb = upload(bytemuck::cast_slice(&vertices), B::STORAGE | B::BLAS_INPUT);
        let ib = upload(
            bytemuck::cast_slice(&[0u32, 1, 2]),
            B::STORAGE | B::BLAS_INPUT,
        );
        let mat = upload(bytemuck::cast_slice(&[0f32; 64]), B::STORAGE);
        let uniform = upload(&vec![0; look::LOOK_UNIFORM_BYTES], B::UNIFORM);
        let rt = RtScene::new(
            d,
            q,
            RtSceneInit {
                vertex_buf: &vb,
                index_buf: &ib,
                material_buf: &mat,
                look_buf: &uniform,
                kit_albedo_view: None,
                kit_orm_view: None,
                kit_normal_view: None,
                kit_layers: 1,
            },
        );
        rt.add(
            RtKey::Cell(0, 0),
            vec![RtGeom {
                base_vertex: 0,
                vertex_count: 3,
                first_index: 0,
                index_count: 3,
                material: 0,
                kind: ObjectKind::Terrain as u32,
            }],
            glam::Vec3::new(-2., -2., -2.1),
            glam::Vec3::new(2., 2., -1.9),
        );
        rt.update(&mut enc, glam::Vec3::ZERO);
        let gi = rt_gi::RtGi::new(d, q, &rt);
        assert!(gi.lumen_screen_probes_active());
        scene = Some(rt);
        layouts.push(Some(scene.as_ref().unwrap().bind_group_layout()));
        rt_scene::module_source(
            r#"
@group(1) @binding(0) var<storage,read_write> probe_result: array<f32>;
@compute @workgroup_size(1)
fn adapter_probe() {
    let h = rt_hit(vec3f(0.),vec3f(0.,0.,-1.),0.,8.);
    probe_result[0] = select(-1.,h.t,h.hit);
}"#,
        )
    } else {
        let shader = ambient::wgsl(ambient::ShaderLevels::Full);
        let vis = &shader[shader.find("fn amb_vis(").unwrap()..];
        let mut kernel = vis[..vis.find("\n}").unwrap() + 2].to_string();
        kernel += r#"
@group(0) @binding(0) var<storage,read_write> probe_result: array<f32>;
@compute @workgroup_size(1)
fn adapter_probe() {
    probe_result[0] = amb_vis(vec4f(.5,0.,.25,0.),vec3f(0.,1.,0.));
}"#;
        kernel
    };
    let output = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    layouts.push(Some(&output));
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &layouts,
        immediate_size: 0,
    });
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&layout),
        module: &module,
        entry_point: Some("adapter_probe"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |usage| {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage,
            mapped_at_creation: false,
        })
    };
    let result = buffer(B::STORAGE | B::COPY_SRC);
    let read = buffer(B::MAP_READ | B::COPY_DST);
    let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &output,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: result.as_entire_binding(),
        }],
    });
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        if let Some(rt) = &scene {
            pass.set_bind_group(0, rt.bind_group(), &[]);
        }
        pass.set_bind_group(u32::from(ctx.ray_query), &bind, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&result, 0, &read, 0, 4);
    q.submit([enc.finish()]);
    let bytes = eo_render::read_mapped(ctx, &read).unwrap();
    let value = f32::from_le_bytes(bytes.try_into().unwrap());
    assert!(
        (value - if ctx.ray_query { 2. } else { 0.75 }).abs() < 1e-5,
        "GPU returned {value}"
    );
    value
}
