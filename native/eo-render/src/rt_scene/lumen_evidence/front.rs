//! Saved-frame coverage of transparent, profiled sheets. The normal G-buffer
//! stops at opaque geometry. Reuse the inline glass shader, which has
//! already rejected fragments behind the read-only opaque depth. The write
//! must be independent of pane order, including within one indirect draw.
use crate::look::ShaderFeatures;
use wgpu::{Features, TextureFormat, TextureUsages};

pub(crate) fn supported(features: Features, f: ShaderFeatures) -> bool {
    // The device requests texture atomics only for Lumen diagnostics.
    features.contains(Features::TEXTURE_ATOMIC) && f.glass_reproject
        && crate::rt_gi::lumen::scene::requested(f)
        && crate::rt_reflect::thin_sheet_unavailable(f, true, 1, false).is_none()
}

pub(crate) fn entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, count: None,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::Atomic, format: TextureFormat::R32Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
    }
}

pub(crate) fn target(d: &wgpu::Device, size: wgpu::Extent3d) -> wgpu::TextureView {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some("nearest thin glass receiver"), size, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format: TextureFormat::R32Uint,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::STORAGE_BINDING
            | TextureUsages::STORAGE_ATOMIC | TextureUsages::COPY_SRC,
        view_formats: &[],
    }).create_view(&Default::default())
}

// Positive f32 depth has the same ordering as its unsigned bit pattern.
// Greater depth is nearer. Zero is the clear value at the far plane.
const WRITE: &str = r#"
@group(3) @binding(2) var lr_front_depth: texture_storage_2d<r32uint, atomic>;
fn lr_record_front(p: vec4f) {
    if (p.z > 0. && p.z <= 1.) {
        textureAtomicMax(lr_front_depth, vec2i(p.xy), bitcast<u32>(p.z));
    }
}
"#;

pub(crate) fn instrument(source: String, features: Features, f: ShaderFeatures) -> String {
    if !supported(features, f) { return source; }
    let marker = "if (lr_sheet) { alpha =";
    assert!(source.contains(marker), "thin sheet transmission hook missing");
    let mut src = source.replacen(marker, "if (lr_sheet) { lr_record_front(lk_glass_frag); alpha =", 1);
    src.push_str(WRITE);
    src
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::{live_game::CityRecipe, look, rt_gi, rt_reflect};
    use wgpu::naga;

    fn with_camera(run: impl FnOnce(ShaderFeatures)) {
        let f = ShaderFeatures { rt_gi: true, rt_reflect: true, glass_rt: true, glass_reproject: true,
            ..ShaderFeatures::NONE };
        look::with_shader_features(f, || rt_gi::with_lumen_surface_cache(true, || {
            rt_reflect::with_lumen_reflections(true, || run(f))
        }));
    }

    #[test]
    fn lumen_front_receiver_unsupported_and_binned_panes() {
        with_camera(|f| {
            let source = CityRecipe::blend_rt_source(f, true);
            assert_eq!(instrument(source.clone(), Features::empty(), f), source);
            let disabled = ShaderFeatures { glass_reproject: false, ..f };
            assert_eq!(instrument(source.clone(), Features::TEXTURE_ATOMIC, disabled), source);
            let capture = instrument(source, Features::TEXTURE_ATOMIC, f);
            let plain = crate::glass_runs::source(&capture);
            for src in [&capture, &plain] {
                let module = naga::front::wgsl::parse_str(src)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
                let info = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all(),
                ).validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
                let entry = module.entry_points.iter().position(|e| e.name == "fs").unwrap();
                let (depth, _) = module.global_variables.iter().find(|(_, v)|
                    v.binding.as_ref().is_some_and(|b| b.group == 3 && b.binding == 2)).unwrap();
                assert!(!info.get_entry_point(entry)[depth].is_empty());
            }
        });
    }

    #[test]
    #[ignore = "requires native Metal ray queries and R32Uint texture atomics"]
    fn lumen_front_receiver_nearest_visible_sheet_gpu() {
        use super::super::TEST_OBSERVE;
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) { TEST_OBSERVE.set(self.0); }
        }
        let _reset = Reset(TEST_OBSERVE.replace(true));
        with_camera(|f| {
            let ctx = crate::rt_scene::test_context().expect("ray queries required");
            let d = &ctx.device;
            assert!(supported(d.features(), f));
            // Replay the actual entry and opaque depth guard. At four pixels
            // two sheets overlap, only the far sheet is eligible, a sheet is
            // hidden by the opaque backing, and the material is unsupported.
            let city = CityRecipe::blend_rt_source_on(d, f, true);
            let start = city.find("@fragment\nfn fs(in: VOut)").unwrap();
            let end = city[start..].find("return shade(in);").unwrap();
            let fs = &city[start..start + end + "return shade(in);".len()];
            let probe = r#"
struct VOut { @builtin(position) clip: vec4f }
@group(0) @binding(1) var lk_glass_depth: texture_depth_2d;
var<private> lk_glass_frag: vec4f;
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) id: u32) -> VOut {
    let p = array<vec2f,3>(vec2f(-1,-1), vec2f(3,-1), vec2f(-1,3))[i];
    let z = array<f32,6>(.25, .625, .875, .875, .625, .25)[id];
    return VOut(vec4f(p, z, 1.));
}
fn shade(i: VOut) -> vec4f {
    let lane = u32(i.clip.x);
    let lr_sheet = lane == 0u || (lane == 1u && i.clip.z < .8) || (lane == 2u && i.clip.z < .5);
    var alpha = .4;
    if (lr_sheet) { alpha = .2; }
    return vec4f(alpha);
}
"#;
            let source = instrument(format!("{probe}\n{fs} }}"), d.features(), f).replace("@group(3)", "@group(0)");
            let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None, source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None, layout: None,
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(), multisample: Default::default(), multiview_mask: None, cache: None,
                depth_stencil: None,
                fragment: Some(wgpu::FragmentState {
                    module: &shader, entry_point: Some("fs"), compilation_options: Default::default(),
                    targets: &[Some(TextureFormat::Rgba8Unorm.into())],
                }),
            });
            let size = wgpu::Extent3d { width: 4, height: 1, depth_or_array_layers: 1 };
            let view = |format| d.create_texture(&wgpu::TextureDescriptor {
                label: None, size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format, usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING, view_formats: &[],
            }).create_view(&Default::default());
            let depth = view(TextureFormat::Depth32Float);
            let color = view(TextureFormat::Rgba8Unorm);
            let front = target(d, size);
            let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&front) },
                ],
            });
            let clear = |view| wgpu::RenderPassColorAttachment {
                view, depth_slice: None, resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            };
            for order in [0..3, 3..6] {
                let mut enc = d.create_command_encoder(&Default::default());
                enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(clear(&front))],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth, stencil_ops: None, depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.5), store: wgpu::StoreOp::Store,
                        }),
                    }), ..Default::default()
                });
                {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        color_attachments: &[Some(clear(&color))], ..Default::default()
                    });
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.draw(0..3, order);
                }
                ctx.queue.submit([enc.finish()]);
                let map = super::super::coverage::read(&ctx, front.texture(), None).unwrap();
                assert_eq!(map["rows"][0], "##..");
                assert_eq!(map["nearest_reversed_depth"], 0.875);
                eprintln!("nearest transparent sheet {map}");
            }
        });
    }
}
