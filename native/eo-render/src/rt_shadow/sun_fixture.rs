//! Real rs_trace and its leaf TLAS, with a two-pixel orthographic fixture.
//! The two rays cross opposite halves of the same moving card.
use super::*;
use crate::rt_scene::wind::sun;

pub(crate) fn check(scene: &RtScene, d: &wgpu::Device, q: &wgpu::Queue, look: &wgpu::Buffer) {
    if d.limits().max_storage_buffers_per_shader_stage < 16 {
        eprintln!("insufficient primary sun witness storage bindings: skipped");
        return;
    }
    let plain = RtShadow::new_inner(d, q, scene, false);
    assert!(plain.sun.is_none());
    let fallback = RtShadow::new_inner_with_observer_shader(d, q, scene, true, |mut source| {
        // The normal source stays valid. Fail after specializing the
        // optional source, inside real device validation.
        source.push_str("\ninvalid_primary_sun_fixture;");
        source
    });
    assert!(fallback.sun.is_none());
    assert!(sun::fixture_initialization_error(scene).is_some(), "optional validation failure was not recorded");
    let pass = RtShadow::new_inner(d, q, scene, true);
    let sensor = pass.sun.as_ref().unwrap_or_else(|| {
        panic!("forced primary sun witness unavailable: {:?}", sun::fixture_initialization_error(scene))
    });
    assert!(sun::fixture_initialization_error(scene).is_none(), "valid replacement retained the failed tracker");
    let extent = wgpu::Extent3d { width: 4, height: 2, depth_or_array_layers: 1 };
    let view = |format| d.create_texture(&wgpu::TextureDescriptor {
        label: None, size: extent, dimension: wgpu::TextureDimension::D2,
        mip_level_count: 1, sample_count: 1, format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    }).create_view(&Default::default());
    let normal = view(wgpu::TextureFormat::Rgba16Float);
    let depth = view(crate::DEPTH_FORMAT);
    // Look.key_dir, Look.inv_view_proj, Look.sun (vec4 offsets).
    let up = [0f32, 1., 0., 1.];
    q.write_buffer(look, 0, bytemuck::cast_slice(&up));
    q.write_buffer(look, 41 * 16, bytemuck::cast_slice(&up));
    // x ndc = -0.75, 0.25 -> world x = -0.8, 0.18. y relative to eye is -1.
    let inverse = [[0.98f32,0.,0.,0.],[0.,0.,1.,0.],[0.,1.,0.,0.],[-0.065,-1.5,-0.5,1.]];
    q.write_buffer(look, 21 * 16, bytemuck::cast_slice(&inverse));
    let u = RtShad {
        cam:[0.,1.,0.,1.], fwd:[0.,-1.,0.,50.], prev_vp:[[0.;4];4], prev_cam:[0.;4],
        prev_fwd:[0.;4], params:[0.01,0.,0.,1.], limits:[40.,50.,1.,0.], size:[2,1,4,2], rule:[0.;4],
    };
    let frame = |p: &RtShadow| {
        q.write_buffer(&p.uni_buf, 0, bytemuck::bytes_of(&u));
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &p.bgl_frame, entries: &[
                wgpu::BindGroupEntry { binding:0, resource:p.uni_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding:1, resource:wgpu::BindingResource::TextureView(&depth) },
                wgpu::BindGroupEntry { binding:2, resource:wgpu::BindingResource::TextureView(&normal) },
            ]
        })
    };
    let frame_plain = frame(&plain);
    let frame_fallback = frame(&fallback);
    let frame_observed = frame(&pass);
    let half = wgpu::Extent3d { width: 2, height: 1, depth_or_array_layers: 1 };
    let trace_target = |format| d.create_texture(&wgpu::TextureDescriptor {
        label: None, size: half, dimension: wgpu::TextureDimension::D2,
        mip_level_count: 1, sample_count: 1, format,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let targets = |p: &RtShadow| {
        let a = trace_target(RESULT_FORMAT);
        let b = trace_target(G_FORMAT);
        let av = a.create_view(&Default::default());
        let bv = b.create_view(&Default::default());
        let mut entries = vec![
            wgpu::BindGroupEntry { binding:4, resource:wgpu::BindingResource::TextureView(&av) },
            wgpu::BindGroupEntry { binding:5, resource:wgpu::BindingResource::TextureView(&bv) },
        ];
        if let Some(sun) = &p.sun {
            entries.push(wgpu::BindGroupEntry { binding:10, resource:sun.buffer.as_entire_binding() });
        }
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor { label:None, layout:&p.bgl_trace, entries:&entries });
        (a, b, group)
    };
    let target_plain = targets(&plain);
    let target_fallback = targets(&fallback);
    let target_observed = targets(&pass);
    let target_wrong = targets(&pass);
    const ROW: u64 = 256;
    let numerical = d.create_buffer(&wgpu::BufferDescriptor {
        label:None, size:8*ROW, mapped_at_creation:false,
        usage:wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    });
    let mut h = sun::fixture_header(scene);
    let bytes = sensor.buffer.size();
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label:None, size:bytes*2, mapped_at_creation:false,
        usage:wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let _clear = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments:&[Some(wgpu::RenderPassColorAttachment {
                view:&normal, depth_slice:None, resolve_target:None,
                ops:wgpu::Operations {load:wgpu::LoadOp::Clear(wgpu::Color {r:0.5,g:1.,b:0.5,a:1.}), store:wgpu::StoreOp::Store}
            })],
            depth_stencil_attachment:Some(wgpu::RenderPassDepthStencilAttachment {
                view:&depth, stencil_ops:None,
                depth_ops:Some(wgpu::Operations {load:wgpu::LoadOp::Clear(0.5),store:wgpu::StoreOp::Store}),
            }),
            ..Default::default()
        });
    }
    for (i, (p, frame, out)) in [
        (&plain, &frame_plain, &target_plain),
        (&fallback, &frame_fallback, &target_fallback),
        (&pass, &frame_observed, &target_observed),
        (&pass, &frame_observed, &target_wrong),
    ].into_iter().enumerate() {
        if i >= 2 {
            h[0] = 3 - i as u32;
            let job = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label:None, contents:bytemuck::cast_slice(&h), usage:wgpu::BufferUsages::COPY_SRC,
            });
            enc.clear_buffer(&sensor.buffer,0,None);
            enc.copy_buffer_to_buffer(&job,0,&sensor.buffer,0,32);
        }
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&p.trace);
            cp.set_bind_group(0,scene.bind_group(),&[]);
            cp.set_bind_group(1,frame,&[]);
            cp.set_bind_group(2,&out.2,&[]);
            cp.dispatch_workgroups(1,1,1);
        }
        if i >= 2 {
            enc.copy_buffer_to_buffer(&sensor.buffer,0,&read,(i as u64-2)*bytes,bytes);
        }
        let offset = i as u64*2*ROW;
        for (texture, offset) in [(&out.0, offset), (&out.1, offset+ROW)] {
            enc.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo {
                buffer:&numerical,
                layout:wgpu::TexelCopyBufferLayout {offset, bytes_per_row:Some(ROW as u32), rows_per_image:Some(1)},
            }, half);
        }
    }
    q.submit([enc.finish()]);
    let slice = read.slice(..);
    let (tx,rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
    let outputs = numerical.slice(..);
    let (out_tx,out_rx) = std::sync::mpsc::channel();
    outputs.map_async(wgpu::MapMode::Read, move |r| { let _ = out_tx.send(r); });
    d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    out_rx.recv().unwrap().unwrap();
    let samples = outputs.get_mapped_range().unwrap();
    let row = ROW as usize;
    // Two RGBA16F samples and two RGBA32F receiver records. Ignore row
    // padding and compare all actual output channels directly with the
    // uninstrumented pass for the fallback and both observed owner cases.
    let raw_a = &samples[..16];
    let raw_b = &samples[row..row+32];
    for i in 1..4 {
        let offset = i*2*row;
        assert_eq!(raw_a, &samples[offset..offset+16], "trace result changed with observer {i}");
        assert_eq!(raw_b, &samples[offset+row..offset+row+32], "trace receiver changed with observer {i}");
    }
    // The comparison itself must contain one visible and one blocked
    // receiver. R16F visibility is channel 0 of each 8-byte texel.
    assert_eq!(u16::from_le_bytes(raw_a[..2].try_into().unwrap()), 0x3c00);
    assert_eq!(u16::from_le_bytes(raw_a[8..10].try_into().unwrap()), 0);
    for receiver in raw_b.chunks_exact(16) {
        assert!(f32::from_le_bytes(receiver[12..16].try_into().unwrap()) > 0.);
    }
    drop(samples);
    numerical.unmap();
    let view = slice.get_mapped_range().unwrap();
    for (i, data) in view.chunks_exact(bytes as usize).enumerate() {
        h[0] = 1 - i as u32;
        let proof = sun::fixture_read(data,&h);
        assert_eq!(proof["rays"],2);
        assert_eq!(proof["visible"],1);
        assert_eq!(proof["owner_blocked"],h[0]);
        if i == 0 {
            assert_eq!(proof["examples"][0]["pixel"],serde_json::json!([2,0]));
            assert!((proof["examples"][0]["blocker_m"].as_f64().unwrap()-4.).abs()<0.1);
        }
    }
}
