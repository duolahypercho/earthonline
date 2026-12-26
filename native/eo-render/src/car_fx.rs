//! Draws the car effects' quads (eo-player `car_fx`: `--skid-marks`,
//! `--tyre-smoke`, `--road-dust`, `--impact-sparks`, `--glass-pieces`) in the
//! sky's effects pass, after the lit scene and against its depth. Nothing is
//! built until the first quads are set, so a run without the switches is as before.

use glam::Mat4;
use wgpu::util::DeviceExt;

struct Frame {
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    vertices: u32,
}

struct Built {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    frame: Option<Frame>,
}

pub struct CarFxPass {
    hdr: wgpu::TextureFormat,
    depth: wgpu::TextureFormat,
    built: std::sync::Mutex<Option<Built>>,
}

fn pipeline(device: &wgpu::Device, hdr: wgpu::TextureFormat, depth: wgpu::TextureFormat) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("car fx"), source: wgpu::ShaderSource::Wgsl(include_str!("car_fx.wgsl").into()) });
    let over = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("car fx"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 36, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Float32x4] })],
        },
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState { format: depth, depth_write_enabled: Some(false), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: hdr, blend: Some(wgpu::BlendState { color: over, alpha: over }), write_mask: wgpu::ColorWrites::ALL })] }),
        multiview_mask: None,
        cache: None,
    })
}

impl CarFxPass {
    pub(crate) fn new(hdr: wgpu::TextureFormat, depth: wgpu::TextureFormat) -> Self {
        Self { hdr, depth, built: Default::default() }
    }

    /// The next frame's quads, nine floats a corner (position less the camera
    /// eye, falloff, premultiplied colour); `view_proj` is `view_proj_rel`.
    /// Empty: nothing is drawn.
    pub fn set(&self, device: &wgpu::Device, view_proj: Mat4, vertices: &[[f32; 9]]) {
        let mut built = self.built.lock().unwrap();
        if vertices.is_empty() {
            if let Some(b) = built.as_mut() {
                b.frame = None;
            }
            return;
        }
        let b = built.get_or_insert_with(|| Built {
            pipeline: pipeline(device, self.hdr, self.depth),
            uniform: device.create_buffer(&wgpu::BufferDescriptor { label: Some("car fx"), size: 64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }),
            frame: None,
        });
        // a buffer a frame: the counts change and the queue is not passed here
        b.uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("car fx view"), contents: bytemuck::cast_slice(&view_proj.to_cols_array()), usage: wgpu::BufferUsages::UNIFORM });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("car fx"), layout: &b.pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: b.uniform.as_entire_binding() }] });
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("car fx"), contents: bytemuck::cast_slice(vertices), usage: wgpu::BufferUsages::VERTEX });
        b.frame = Some(Frame { buffer, group, vertices: vertices.len() as u32 });
    }

    pub(crate) fn live(&self) -> bool {
        self.built.lock().unwrap().as_ref().is_some_and(|b| b.frame.is_some())
    }

    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let built = self.built.lock().unwrap();
        let Some(Built { pipeline, frame: Some(f), .. }) = built.as_ref() else { return };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &f.group, &[]);
        pass.set_vertex_buffer(0, f.buffer.slice(..));
        pass.draw(0..f.vertices, 0..1);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_shader_validates() {
        use wgpu::naga;
        let m = naga::front::wgsl::parse_str(include_str!("car_fx.wgsl")).unwrap();
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap();
    }
}
