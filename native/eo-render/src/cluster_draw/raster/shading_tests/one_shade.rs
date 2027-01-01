//! Evaluate a controlled opaque material from actual camera winners. The
//! existing indirect material pass provides the per-fragment reference.
//! These test-only paths never shade the same frame in the game.
use super::*;

fn surface() -> String {
    crate::brdf::wgsl()
        + r#"
const SF_ONE_BRDF = true;
const SF_MS_GGX = true;
fn surface(material:u32, face:u32, p:vec2f) -> u32 {
    let base=select(vec3f(.13,.55,.24),vec3f(.78,.12,.09),material==65539u);
    let rough=select(.35,.7,face==2u);
    let h=normalize(vec3f(p * .025,1.));
    let l=reflect(vec3f(0.,0.,-1.),h);
    let spec=brdf_d_ggx(h.z,rough)*brdf_v_smith_ggx(1.,l.z,rough)
        * brdf_f_schlick(h.z,vec3f(.04))*lk_ms_comp(vec3f(.04),1.,rough);
    return pack4x8unorm(vec4f((base/BRDF_PI+spec)*l.z,1.));
}
"#
}

pub(super) fn fragment() -> String {
    OWNERSHIP_SHADER.replace(
        "256u * in.object + in.color",
        "surface(in.material, in.color, in.clip.xy)",
    ) + &surface()
}

pub(super) fn evaluate(
    d: &wgpu::Device,
    enc: &mut wgpu::CommandEncoder,
    view: &VisibilityView,
    raster: &Raster,
    indices: &Buffer,
    stage: &Buffer,
    offset: u64,
) {
    let src = surface()
        + crate::wgsl!("../../../cluster_geometry/nanite_pages/visibility.wgsl")
        + &material_source()
        + r#"
struct ResultPixel { value:u32, visits:atomic<u32> }
@group(0) @binding(0) var<storage,read> winners:array<vec2u>;
@group(0) @binding(1) var<storage,read> material_words:array<u32>;
@group(0) @binding(2) var<storage,read> args:array<u32>;
@group(0) @binding(3) var<storage,read> indices:array<u32>;
@group(0) @binding(4) var<storage,read_write> out_rgb:array<ResultPixel>;
@group(0) @binding(5) var depth:texture_depth_2d;
@compute @workgroup_size(8,8)
fn shade(@builtin(global_invocation_id) id:vec3u) {
    let size=textureDimensions(depth);
    if(any(id.xy>=size)) { return; }
    let i=id.x+size.x*id.y;
    let hit=nanite_unpack_visibility(winners[i]);
    if (hit.x==0xffffffffu || bitcast<f32>(hit.z)!=textureLoad(depth,vec2i(id.xy),0)) {return;}
    let count=arrayLength(&args)/6u;
    if(hit.x>=count) {return;}
    let command=count+hit.x*5u;
    let material=draw_material(hit.x,hit.y,args[command]/3u);
    if(material==0xffffffffu){return;}
    let face=indices[args[command+2u]+hit.y*3u]/3u+1u;
    atomicAdd(&out_rgb[i].visits,1u);
    out_rgb[i].value=surface(material,face,vec2f(id.xy)+.5);
}
"#;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("shade"),
        compilation_options: Default::default(),
        cache: None,
    });
    let output = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(view.width * view.height) * 8,
        usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        mapped_at_creation: false,
    });
    let texture = view.depth.create_view(&Default::default());
    let mut entries = [
        &view.pixels,
        &raster.material_words,
        &raster.commands,
        indices,
        &output,
    ]
    .into_iter()
    .enumerate()
    .map(|(binding, b)| wgpu::BindGroupEntry {
        binding: binding as u32,
        resource: b.as_entire_binding(),
    })
    .collect::<Vec<_>>();
    entries.push(wgpu::BindGroupEntry {
        binding: 5,
        resource: wgpu::BindingResource::TextureView(&texture),
    });
    let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &entries,
    });
    enc.clear_buffer(&output, 0, None);
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(view.width.div_ceil(8), view.height.div_ceil(8), 1);
    }
    enc.copy_buffer_to_buffer(&output, 0, stage, offset, output.size());
}
