use wgpu::util::DeviceExt;

/// Return tightly packed attachment bytes in albedo, normal/R/AO, height/metal, D32 order,
/// followed separately by the complete writable VT storage contents.
pub(super) fn draw(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    views: &[wgpu::TextureView; 3],
    sampler: &wgpu::Sampler,
    contents: &[u8],
    source: &str,
    split: bool,
    width: u32,
    height: u32,
) -> (Vec<u8>, Vec<u8>) {
    draw_writer(device, queue, views, sampler, contents, source, split.then_some(source), width, height)
}

pub(super) fn draw_writer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    views: &[wgpu::TextureView; 3],
    sampler: &wgpu::Sampler,
    contents: &[u8],
    source: &str,
    writer_source: Option<&str>,
    width: u32,
    height: u32,
) -> (Vec<u8>, Vec<u8>) {
    let split = writer_source.is_some();
    assert!(width != 0 && width % 32 == 0 && height != 0);
    assert!(!contents.is_empty() && contents.len() % wgpu::COPY_BUFFER_ALIGNMENT as usize == 0);

    let storage = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("VT fixture materials and counters"),
        contents,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    });

    let mut entries: Vec<_> = (0..3)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        })
        .collect();
    entries.extend([
        wgpu::BindGroupLayoutEntry {
            binding: 3,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 21,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ]);
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("VT fixture bindings"),
        entries: &entries,
    });
    let mut bindings: Vec<_> = views
        .iter()
        .enumerate()
        .map(|(binding, view)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: wgpu::BindingResource::TextureView(view),
        })
        .collect();
    bindings.extend([
        wgpu::BindGroupEntry {
            binding: 3,
            resource: wgpu::BindingResource::Sampler(sampler),
        },
        wgpu::BindGroupEntry {
            binding: 21,
            resource: storage.as_entire_binding(),
        },
    ]);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("VT fixture materials"),
        layout: &layout,
        entries: &bindings,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("VT fixture pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("VT fixture shader"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });

    let alternate = writer_source.filter(|s| *s != source).map(|s| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("VT fixture alternate writer"),
            source: wgpu::ShaderSource::Wgsl(s.into()),
        })
    });
    let read_module = split.then(|| {
        device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("VT fixture read-only material"),
            source: wgpu::ShaderSource::Wgsl(
                crate::city_probe::variant::no_feedback(source.to_owned()).into(),
            ),
        })
    });
    let make_pipeline = |entry: &str, writer: bool| {
        let targets = [0; 3].map(|_| {
            Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: if writer {
                    wgpu::ColorWrites::empty()
                } else {
                    wgpu::ColorWrites::ALL
                },
            })
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(!writer),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: if writer {
                    alternate.as_ref().unwrap_or(&module)
                } else {
                    read_module.as_ref().unwrap_or(&module)
                },
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let reader = make_pipeline(if split { "fs_read" } else { "fs_rtg" }, false);
    let writer = split.then(|| make_pipeline("fs_feedback", true));

    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let make_texture = |label, format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let colors = [
        make_texture("VT fixture HDR0", wgpu::TextureFormat::Rgba16Float),
        make_texture("VT fixture HDR1", wgpu::TextureFormat::Rgba16Float),
        make_texture("VT fixture HDR2", wgpu::TextureFormat::Rgba16Float),
    ];
    let color_views = colors
        .each_ref()
        .map(|texture| texture.create_view(&Default::default()));
    let depth = make_texture("VT fixture D32", wgpu::TextureFormat::Depth32Float);
    let depth_view = depth.create_view(&Default::default());

    let row_color = width.checked_mul(8).expect("color row overflow");
    let row_depth = width.checked_mul(4).expect("depth row overflow");
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    assert_eq!(row_color % alignment, 0);
    let pitch_depth = row_depth
        .checked_add(alignment - 1)
        .expect("depth pitch overflow")
        / alignment
        * alignment;
    let color_plane = u64::from(row_color) * u64::from(height);
    let depth_plane = u64::from(pitch_depth) * u64::from(height);
    let depth_offset = color_plane.checked_mul(3).expect("color size overflow");
    let storage_offset = depth_offset
        .checked_add(depth_plane)
        .expect("depth size overflow");
    let staging_size = storage_offset
        .checked_add(contents.len() as u64)
        .expect("readback size overflow");
    assert!(staging_size <= device.limits().max_buffer_size);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("VT fixture readback"),
        size: staging_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("VT fixture pass and readback"),
    });
    {
        let attachments = color_views.each_ref().map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("VT fixture opaque"),
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &bind_group, &[]);
        if let Some(writer) = &writer {
            pass.set_pipeline(writer);
            pass.draw(0..3, 0..2);
        }
        pass.set_pipeline(&reader);
        pass.draw(0..3, 0..2);
    }
    for (texture, aspect, offset, pitch) in [
        (&colors[0], wgpu::TextureAspect::All, 0, row_color),
        (&colors[1], wgpu::TextureAspect::All, color_plane, row_color),
        (
            &colors[2],
            wgpu::TextureAspect::All,
            color_plane * 2,
            row_color,
        ),
        (
            &depth,
            wgpu::TextureAspect::DepthOnly,
            depth_offset,
            pitch_depth,
        ),
    ] {
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(pitch),
                    rows_per_image: Some(height),
                },
            },
            size,
        );
    }
    enc.copy_buffer_to_buffer(&storage, 0, &staging, storage_offset, contents.len() as u64);
    queue.submit([enc.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("VT fixture poll");
    rx.recv()
        .expect("VT fixture callback")
        .expect("VT fixture map");
    let mapped = slice.get_mapped_range().expect("VT fixture mapped bytes");
    let mut attachments = mapped[..depth_offset as usize].to_vec();
    for row in
        mapped[depth_offset as usize..storage_offset as usize].chunks_exact(pitch_depth as usize)
    {
        attachments.extend_from_slice(&row[..row_depth as usize]);
    }
    let feedback = mapped[storage_offset as usize..].to_vec();
    drop(mapped);
    staging.unmap();
    (attachments, feedback)
}
