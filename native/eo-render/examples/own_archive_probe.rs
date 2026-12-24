//! `--own-shader-archives` without a drawing: two pipelines are made through wgpu with the
//! archives in FOLDER, and the counts printed. Run it twice to see the files serve them; a
//! different TAG is a changed shader text.
//!
//!   own_archive_probe FOLDER TAG
fn main() {
    let mut args = std::env::args().skip(1);
    let (folder, tag) = (args.next().expect("FOLDER"), args.next().expect("TAG"));
    let tag: u32 = tag.parse().expect("TAG is a number");
    #[cfg(target_vendor = "apple")]
    run(folder.into(), tag);
    #[cfg(not(target_vendor = "apple"))]
    let _ = (folder, tag);
}

#[cfg(target_vendor = "apple")]
fn run(folder: std::path::PathBuf, tag: u32) {
    use wgpu_hal::metal::{own_archives, set_own_archives};
    set_own_archives(folder);
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).expect("adapter");
    let (device, _queue) = pollster::block_on(adapter.request_device(&Default::default())).expect("device");
    let source = format!(
        "struct V {{ @builtin(position) p: vec4<f32>, @location(0) c: vec3<f32> }}
        @vertex fn vs(@location(0) at: vec3<f32>) -> V {{ return V(vec4(at, 1.0), at); }}
        @fragment fn fs(v: V) -> @location(0) vec4<f32> {{
            var c = v.c;
            for (var i = 0u; i < 64u; i++) {{ c = fract(sin(c * {tag}.5 + vec3(f32(i))) * 43758.5); }}
            return vec4(c, 1.0);
        }}
        @group(0) @binding(0) var<storage, read_write> out: array<f32>;
        @compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) id: vec3<u32>) {{
            out[id.x] = sin(f32(id.x) * {tag}.5);
        }}"
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("own-archive-probe"), source: wgpu::ShaderSource::Wgsl(source.into()) });
    let start = std::time::Instant::now();
    let _render = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("own-archive-probe-draw"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3] })],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba16Float.into())] }),
        multiview_mask: None,
        cache: None,
    });
    let _compute = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("own-archive-probe-fill"),
        layout: None,
        module: &module,
        entry_point: Some("cs"),
        compilation_options: Default::default(),
        cache: None,
    });
    let made = start.elapsed();
    // (the files are written behind the caller)
    let wait = std::time::Instant::now();
    while own_archives().stored + own_archives().failed < own_archives().misses && wait.elapsed().as_secs() < 60 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let a = own_archives();
    println!("made in {:.3} s: hits {} misses {} stored {} failed {} saved {} ms, {} bytes", made.as_secs_f64(), a.hits, a.misses, a.stored, a.failed, a.saved_ms, a.bytes);
}
