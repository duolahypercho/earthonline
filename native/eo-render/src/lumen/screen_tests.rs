use super::*;
use crate::GpuContext;

#[test]
fn lumen_screen_trace_non_square_odd_extent_and_tail() {
    for (w, h) in [
        (1, 1),
        (3, 1),
        (65, 33),
        (1920, 1080),
        (7, 4097),
        (16384, 16384),
    ] {
        let ((a, b), levels) = pyramid((w, h));
        assert!(2 * a >= w && 2 * b >= h);
        assert_eq!(mip((a, b), levels - 1), (1, 1));
        let mut last = (w - 1, h - 1);
        for i in 0..levels {
            last = (last.0 / 2, last.1 / 2);
            let extent = mip((a, b), i);
            assert!(last.0 < extent.0 && last.1 < extent.1);
        }
        assert_eq!(last, (0, 0));
    }
}

fn test_shader() -> String {
    // Camera looking along -Z. Device Z is 1 / view depth, so an
    // independently constructed four-metre plane is exactly 0.25.
    let head = r#"
struct TestLook { view_proj_rel:mat4x4f, inv_view_proj:mat4x4f }
const project = mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,0,-1),vec4f(0,0,1,0));
const unproject = mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,0,1),vec4f(0,0,-1,0));
const look = TestLook(project,unproject);
struct TestFrame { size:vec4u, cam:vec4f, fwd:vec4f, prev_cam:vec4f, prev_vp:mat4x4f }
var<private> rt:TestFrame;
@group(0) @binding(0) var<storage,read_write> result:array<vec4f>;
@group(0) @binding(1) var rt_depth:texture_depth_2d;
@group(0) @binding(2) var rt_gb_n:texture_2d<f32>;
@group(0) @binding(3) var rt_prev_hdr:texture_2d<f32>;
@compute @workgroup_size(1)
fn trial(@builtin(global_invocation_id) id:vec3u) {
    rt=TestFrame(vec4u(0,0,65,33),vec4f(0.),vec4f(0,0,-1,0),vec4f(0,0,0,1),project);
    let scale = select(1.,100.,id.x==3u);
    let start = select(vec3f(0.,0.,-2.), vec3f(-8.,0.,-2.), id.x==1u) * scale;
    let direction = select(normalize(vec3f(.6,.1,-2.)),vec3f(1.,0.,0.), id.x==2u);
    let h = lumen_trace_screen(start,direction,8.*scale,.2);
    result[select(id.x,4u,id.x==3u)]=vec4f(f32(h.reason),h.distance,h.radiance.r,h.radiance.g);
    if (id.x==0u) {
        // Exercise the history test directly too. At 400m Metal can
        // conservatively reject an otherwise planar trace one stage
        // earlier when the post-hit certainty test straddles an ULP.
        let far = ls_validate(vec3f(.5,.5,.0025),vec3f(0.,0.,-200.),.2);
        result[5]=vec4f(f32(far.reason),far.distance,far.radiance.r,far.radiance.g);
        // A power-of-two depth also exercises all hierarchical steps
        // before the history check at a long distance without that tie.
        let stable = lumen_trace_screen(start*64.,direction,512.,.2);
        result[6]=vec4f(f32(stable.reason),stable.distance,stable.radiance.r,stable.radiance.g);
        let end = i32(textureNumLevels(ls_closest))-1;
        result[3]=vec4f(textureLoad(ls_closest,vec2u(0),end).x,
            textureLoad(ls_closest,vec2u(32,16),0).x,
            textureLoad(ls_closest,vec2u(33,16),0).x,
            textureLoad(ls_closest,vec2u(0,0),0).x);
    }
}
"#;
    head.to_owned() + &shader(false)
}

fn validate_shader(s: &str) {
    let code =
        wgpu::naga::front::wgsl::parse_str(s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(s)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&code)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(s)));
}

#[test]
fn lumen_screen_trace_fixture_validates() {
    validate_shader(&test_shader());
}

#[test]
fn lumen_hzb_shader_validates() {
    validate_shader(crate::wgsl!("closest.wgsl"));
}

#[test]
fn lumen_hzb_gpu_keeps_full_depth_and_nearest_samples() {
    use crate::rt_gi::lumen::speed::gpu::{draw_depth, read_texture};
    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let depths = Depths::new(&ctx.device);
    let read =
        |view: &TextureView| bytemuck::pod_collect_to_vec::<u8, f32>(&read_texture(&ctx, view));
    for (w, h, active) in [
        (1, 1, (1, 1)),
        (7, 5, (7, 5)),
        (7, 5, (5, 3)),
        (1, 17, (1, 13)),
    ] {
        let plane =
            crate::Targets::new(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Unorm, 1).depth;
        let capture = |data: &[f32]| {
            draw_depth(&ctx, &plane, data);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            let frame = depths.encode(&mut enc, &plane, active, None, None, None);
            ctx.queue.submit([enc.finish()]);
            frame
        };

        // Scatter each source pixel into a CPU reference. Inactive pixels
        // are closer than any surface so leakage into either output fails.
        let ((a, b), _) = pyramid((w, h));
        let mut expected = vec![0.0_f32; (a * b) as usize];
        let mut history = vec![0.0; (w * h) as usize];
        let mut input = vec![1.0; history.len()];
        for y in 0..active.1 {
            for x in 0..active.0 {
                let i = (y * w + x) as usize;
                let z = ((i * 17) % 31 + 1) as f32 / 32.0;
                input[i] = z;
                history[i] = z;
                let tile = ((y / 2) * a + x / 2) as usize;
                expected[tile] = expected[tile].max(z);
            }
        }
        let current = capture(&input);
        assert_eq!(read(&current.0[0]), expected, "nearest for {active:?}");
        let next = capture(&vec![0.0; input.len()]);
        assert_eq!(read(&next.0[1]), history, "history for {active:?}");
        assert_eq!(read(&next.0[0]), vec![0.0; expected.len()]);
    }
}

struct Trial<'a> {
    ctx: &'a GpuContext,
    depths: Depths,
    plane: TextureView,
    normal: TextureView,
    hdr: TextureView,
    result: wgpu::Buffer,
    stage: wgpu::Buffer,
    pipe: wgpu::ComputePipeline,
}

impl<'a> Trial<'a> {
    fn new(ctx: &'a GpuContext) -> Self {
        let d = &ctx.device;
        let plane = crate::Targets::new(d, 65, 33, wgpu::TextureFormat::Rgba8Unorm, 1).depth;
        let color = || {
            d.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: plane.texture().size(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let normal = color();
        let hdr = color();
        let depths = Depths::new(d);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Lumen screen hit oracle"),
            source: wgpu::ShaderSource::Wgsl(test_shader().into()),
        });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("trial"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 112,
                usage,
                mapped_at_creation: false,
            })
        };
        let stage = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let result = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        Self {
            ctx,
            depths,
            plane,
            normal,
            hdr,
            result,
            stage,
            pipe,
        }
    }
    fn run(
        &self,
        z: f32,
        active: (u32, u32),
        moving: bool,
        black: bool,
        glass: bool,
    ) -> [[f32; 4]; 7] {
        let d = &self.ctx.device;
        let mut enc = d.create_command_encoder(&Default::default());
        let attachment = |view, value| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(value),
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        {
            let surface = wgpu::Color {
                a: if glass { 1. } else { 2. / 3. },
                ..wgpu::Color::BLACK
            };
            let radiance = if black {
                wgpu::Color::BLACK
            } else {
                wgpu::Color {
                    r: 1.,
                    ..wgpu::Color::BLACK
                }
            };
            let _clear = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[
                    attachment(&self.normal, surface),
                    attachment(&self.hdr, radiance),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.plane,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(z),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        let frame = self.depths.encode(
            &mut enc,
            &self.plane,
            active,
            moving.then_some(&self.normal),
            None,
            None,
        );
        self.dispatch(enc, frame, &self.hdr)
    }

    fn dispatch(
        &self,
        mut enc: wgpu::CommandEncoder,
        frame: Frame,
        hdr: &TextureView,
    ) -> [[f32; 4]; 7] {
        let d = &self.ctx.device;
        let input = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipe.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.result.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.plane),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.normal),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(hdr),
                },
            ],
        });
        let bindings = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipe.get_bind_group_layout(1),
            entries: &frame.entries(5),
        });
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &input, &[]);
            pass.set_bind_group(1, &bindings, &[]);
            pass.dispatch_workgroups(4, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.result, 0, &self.stage, 0, 112);
        self.ctx.queue.submit([enc.finish()]);
        bytemuck::pod_read_unaligned(&crate::read_mapped(self.ctx, &self.stage).unwrap())
    }
}

#[test]
fn lumen_hzb_gpu_skips_unused_frames_and_invalidates_history() {
    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let t = Trial::new(&ctx);
    let submit = |gi, reflections| {
        t.depths
            .for_receivers(gi, reflections)
            .map(|_| t.run(0.25, (65, 33), false, false, false)[0][0])
    };
    let frames = || t.depths.frames.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(submit(false, false), None);
    assert_eq!(frames(), 0);
    assert_eq!(submit(true, false), Some(0.0));
    assert_eq!(submit(true, true), Some(1.0));
    assert_eq!(submit(false, true), Some(1.0));
    assert_eq!(frames(), 3, "the two receivers share one hierarchy");
    assert_eq!(submit(false, false), None);
    assert_eq!(frames(), 3);
    assert_eq!(
        submit(false, true),
        Some(0.0),
        "gap must reject stale depth"
    );
    assert_eq!(submit(false, true), Some(1.0));
    assert_eq!(frames(), 5);
}

#[test]
fn lumen_hzb_gpu_depth_disocclusion_edge_and_history() {
    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let t = Trial::new(&ctx);
    let all = (65, 33);
    let plane = |z| t.run(z, all, false, false, false);
    let a = plane(0.25);
    assert_eq!(a[0][0], 0., "missing history");
    assert_eq!(
        a[3],
        [0.25, 0.25, 0., 0.25],
        "partial row/column and padded sky"
    );
    let b = plane(0.25);
    eprintln!("Lumen HZB hit, edge, miss and reductions {b:?}");
    assert_eq!(b[0][0], 1.);
    assert_eq!(&b[0][2..], &[1., 0.]);
    assert!((b[0][1] - 4.37f32.sqrt()).abs() < 1e-3);
    assert_eq!(b[1][0], 2.);
    assert_ne!(b[2][0], 1.);
    let dark = t.run(0.25, all, false, true, false);
    assert_eq!(dark[0][0], 1.);
    assert_eq!(&dark[0][2..], &[0., 0.]);
    assert_eq!(t.run(0.25, all, true, false, false)[0][0], 8.);
    assert_eq!(t.run(0.25, all, false, false, true)[0][0], 8.);
    let _ = plane(0.125);
    assert_eq!(plane(0.25)[0][0], 6., "wrong previous plane must reject");
    let small = t.run(0.25, (61, 29), false, false, false);
    assert_eq!(
        small[3],
        [0.25, 0., 0., 0.25],
        "previous active region must not enter the hierarchy"
    );
    assert_eq!(small[0][0], 0.);
    assert_eq!(
        plane(0.25)[0][0],
        0.,
        "changed viewport invalidates previous depth"
    );
    assert_eq!(plane(0.25)[0][0], 1.);
    let _ = plane(0.00125);
    let wrong = plane(0.0025);
    let correct = plane(0.0025);
    eprintln!(
        "Lumen 400 m trace and history gate, old 800/400m: {:?} vs {:?}",
        &wrong[4..6],
        &correct[4..6]
    );
    assert_ne!(
        wrong[4][0], 1.,
        "800 m history over 400 m plane must reject"
    );
    assert_eq!(
        wrong[5][0], 6.,
        "metric history test must catch the difference"
    );
    assert_eq!(correct[5][0], 1., "matched far history");
    let _ = plane(1. / 512.);
    assert_eq!(plane(1. / 256.)[6][0], 6., "512 m history over 256 m plane");
    assert_eq!(plane(1. / 256.)[6][0], 1., "matched full far trace");
    t.depths.invalidate();
    assert_eq!(plane(0.25)[0][0], 0.);
}

/// The depth hierarchy can be valid while its matching pre-resolve color
/// is unavailable. Test both switches through the real screen trace shader.
#[cfg(target_os = "macos")]
#[test]
fn lumen_hzb_gpu_prior_opaque_validity() {
    let Some(ctx) = crate::rt_scene::test_context() else {
        return;
    };
    let t = Trial::new(&ctx);
    let all = (65, 33);
    let base = t.run(0.25, all, false, false, false);
    assert_eq!(base[0][0], 0.);
    let bytes_without_color = t.depths.bytes();
    let image = |width, height| {
        ctx.device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Lumen prior color control"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::look::HDR_FORMAT,
                usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default())
    };
    // Both resources read as black; only a captured image may be consumed.
    let black = image(all.0, all.1);
    let dummy = image(1, 1);
    let advance = |capture: Option<&TextureView>, active, valid| {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        if let Some(source) = capture {
            t.depths.capture_opaque(&mut enc, source);
        }
        let frame = t
            .depths
            .encode(&mut enc, &t.plane, active, None, None, None);
        let prior = frame.prior_opaque();
        assert_eq!(prior.is_some(), valid);
        let sample = t.dispatch(enc, frame, prior.as_ref().unwrap_or(&dummy));
        assert_eq!(sample[0][0], if valid { 1. } else { 0. });
        assert_eq!(&sample[0][2..], &[0., 0.]);
    };
    advance(None, all, false);
    advance(Some(&black), all, true);
    assert_eq!(t.depths.bytes(), bytes_without_color + 65 * 33 * 8);
    advance(None, all, false);
    advance(Some(&black), all, true);
    advance(Some(&t.hdr), all, false); // wrong format and copy usage
    advance(Some(&black), all, true);
    advance(Some(&dummy), all, false); // too small
    advance(Some(&black), (61, 29), false);
    advance(Some(&black), all, false);
    advance(Some(&black), all, true);

    // A region swap can happen after capture and before the next gather.
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    t.depths.capture_opaque(&mut enc, &black);
    ctx.queue.submit([enc.finish()]);
    t.depths.invalidate();
    advance(None, all, false);
    advance(None, all, false);
    advance(Some(&black), all, true);
}
