//! The ray-traced passes' thin G-buffer and their deferred composite (stage
//! R2, shared by `--rt-gi`, `--rt-reflect`, `--glass-rt`, and `--rt-shadows`).
//!
//! With any option the city's opaque pass writes, beside its colour, what
//! the rig's terms contributed and what they were multiplied by
//! (rt_gi_use.wgsl; the hook in look_light.wgsl records it, the colour is
//! the frame without the options): the indirect diffuse (`GSlot::A`, `B`),
//! the vertex/bowed normal and coverage (`N`), the environment reflection
//! (`C`, `D`), and the unshadowed direct sun + raster shadow visibility (`K`).
//! The traces read the normal and the specular lobe; this pass adds the
//! difference between the traced and the rig's terms in the same frame
//! (rt_composite.wgsl), then the rest of the city pass (the far layer,
//! trees, props, agents, the far shore, the sky, the glass) draws over it
//! (lib.rs).
//!
//! The G-buffer holds only what the options use (`gbuffer_layout`); without
//! any, the shader text, the layouts and every pass are as before.

use crate::lighting;

/// A G-buffer value (rt_gi_use.wgsl): `A` the indirect diffuse added and the
/// environment's class; `B` what multiplies an irradiance, the screen-space
/// visibility; `N` the vertex/bowed normal, coverage; `C` the environment
/// reflection added, the roughness; `D` what multiplies a reflected radiance,
/// the environment's class; `K` (`--rt-shadows`) the unshadowed direct sun
/// diffuse + specular contribution and the applied raster shadow visibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GSlot {
    A,
    B,
    N,
    C,
    D,
    K,
}

impl GSlot {
    fn name(self) -> &'static str {
        match self {
            GSlot::A => "a",
            GSlot::B => "b",
            GSlot::N => "n",
            GSlot::C => "c",
            GSlot::D => "d",
            GSlot::K => "k",
        }
    }
}

/// The G-buffer's targets in attachment order (after the colour): the
/// diffuse light's A, B; the normal N with any RT pass; the reflection's C, D;
/// the primary sun shadow's K (`Rgba16Float`, omitted when `shadows == false`).
/// With all three enabled, total MRT cost is HDR (8) + A (8) + B (8) + N (4) +
/// C (8) + D (8) + K (8) = 52 B/px <= 64 B/px Apple TBDR tile-memory budget
/// across 7 <= 8 color attachments.
pub fn gbuffer_layout(gi: bool, refl: bool, shadows: bool) -> Vec<(GSlot, wgpu::TextureFormat)> {
    let f16 = wgpu::TextureFormat::Rgba16Float;
    let mut v = vec![];
    if gi {
        v.push((GSlot::A, f16));
        v.push((GSlot::B, f16));
    }
    if gi || refl || shadows {
        v.push((GSlot::N, wgpu::TextureFormat::Rgb10a2Unorm));
    }
    if refl {
        v.push((GSlot::C, f16));
        // `D` carries Fresnel weight `[0..1]` in RGB and `env_i * 0.25` `[0..1]` in A;
        // `Rgba8Unorm` (4 B/px) keeps `--play-look` (`color + N + C + D + K`) at 32 B/px,
        // fitting inside Apple Silicon TBDR's 32 B/px fast tile color cache without spilling.
        v.push((GSlot::D, wgpu::TextureFormat::Rgba8Unorm));
    }
    if shadows {
        v.push((GSlot::K, f16));
    }
    v
}

/// The comment in look_light.wgsl the hook replaces.
pub const HOOK_MARKER: &str = "    // RT_GI_HOOK";

/// The hook look_light.wgsl gets with an option (before its return): the
/// G-buffer's values (rt_gi_use.wgsl) as they reach the colour: after the
/// glass's and the car paint's coats (their base attenuation, as their
/// blocks above apply it) and the fog; a thin pane's colour has no diffuse
/// and its reflection is not under its coat. The colour is not touched.
const HOOK: &str = r#"    // (`--rt-gi`, `--rt-reflect`, `--rt-shadows`; rt_composite.rs) the thin G-buffer
    // (rt_gi_use.wgsl): the indirect diffuse, environment reflection, and direct sun
    // contribution as they reach the colour, what multiplies them on their way there,
    // the environment's class, the screen-space visibility, the roughness, the normal.
    // Never in the probe pass, nor under the radiance probe (`EO_LOOK_DEBUG` >= 10:
    // the composite then discards the zeroed texels and leaves the probe's term alone).
    if (frame.copy_step.z < 0.5 && look.ao_params.z < 9.5) {
        let rg_fv = 0.04 + 0.96 * pow(1.0 - max(dot(ng, v), 1e-4), 5.0);
        var rg_keep = 1.0 - fog;
        if (glass && m.emissive.w > 0.0) {
            rg_keep = rg_keep * (1.0 - m.emissive.w * rg_fv);
        }
        if (coat_on) {
            rg_keep = rg_keep * (1.0 - sky_coat * rg_fv);
        }
        var rg_keep_s = rg_keep;
        let rg_thin = glass && (m.flags & F_THIN_GLASS) != 0u;
        if (rg_thin) {
            rg_keep = 0.0;
            rg_keep_s = 1.0 - fog;
        }
        let rg_cc_ind = select(lk_cc_ind * (1.0 - fog), vec3<f32>(0.0), rg_thin);
        let rg_cc_w = select(lk_cc_w * (1.0 - fog), vec3<f32>(0.0), rg_thin);
        let rg_rough = select(min(lk_rt_rough, lk_cc_r), lk_rt_rough, rg_thin || !(glass && m.emissive.w > 0.0));
// sf:GARAGE_LIGHTS-
        rtg_a = vec4<f32>((indirect_d + bounce) * rg_keep, env_i);
        rtg_b = vec4<f32>(diffuse / LK_PI * (vec3<f32>(1.0) - fss) * s.ao * rg_keep, ao4.a);
        rtg_n = vec4<f32>(normalize(lk_rt_n) * 0.5 + 0.5, select(0.67, 1.0, lk_rt_is_glass));
        rtg_c = vec4<f32>(indirect_s * rg_keep_s + rg_cc_ind, rg_rough);
        rtg_d = vec4<f32>(lk_rt_fss * rg_keep_s + rg_cc_w, clamp(env_i * 0.25, 0.0, 1.0));
// sf:GARAGE_LIGHTS+
        // (`--garage-enclosure`) covered garage interiors are not sealed in the simplified far RT
        // BVH (`kit_near: false`): skip RT reflection/GI replacement inside covered decks (`gl_e < 0.99`)
        // so pipes, conduits, bollards and lift doors never receive unoccluded `hit_sky` noon sky.
        let rg_gl_skip = GL_ENCLOSURE && gl_e < 0.99;
        rtg_a = vec4<f32>(select((indirect_d + bounce) * rg_keep, vec3<f32>(0.0), rg_gl_skip), env_i);
        rtg_b = vec4<f32>(select(diffuse / LK_PI * (vec3<f32>(1.0) - fss) * s.ao * rg_keep, vec3<f32>(0.0), rg_gl_skip), ao4.a);
        rtg_n = vec4<f32>(normalize(lk_rt_n) * 0.5 + 0.5, select(0.67, 1.0, lk_rt_is_glass));
        rtg_c = vec4<f32>(select(indirect_s * rg_keep_s + rg_cc_ind, vec3<f32>(0.0), rg_gl_skip), select(rg_rough, 1.0, rg_gl_skip));
        rtg_d = vec4<f32>(select(lk_rt_fss * rg_keep_s + rg_cc_w, vec3<f32>(0.0), rg_gl_skip), clamp(env_i * 0.25, 0.0, 1.0));
// sf:end
// sf:RT_SHADOWS+
        rtg_k = lk_rt_k;
// sf:end
    }"#;

/// look_light.wgsl with the hook spliced in (an option on) or as it is.
pub fn splice_look_light(src: &str, on: bool) -> String {
    if !on {
        return src.to_string();
    }
    assert!(src.contains(HOOK_MARKER), "look_light.wgsl lost its RT_GI_HOOK marker");
    src.replace(HOOK_MARKER, HOOK)
}

/// The city shader's G-buffer values and `fs_rtg` writing those the options
/// use (appended with an option).
pub fn use_wgsl(gi: bool, refl: bool, shadows: bool) -> String {
    let layout = gbuffer_layout(gi, refl, shadows);
    let mut s = String::from(include_str!("rt_gi_use.wgsl"));
    s += "\n// generated by rt_composite.rs `use_wgsl`: the city's opaque pipeline with the\n// option (lib.rs `opaque_rt_pipeline`), `fs` and the G-buffer (zero where\n// `look_light` is not reached: a tunnel bore's own light; the composite leaves those).\nstruct RtgOut {\n    @location(0) color: vec4<f32>,\n";
    for (k, (slot, _)) in layout.iter().enumerate() {
        s += &format!("    @location({}) {}: vec4<f32>,\n", k + 1, slot.name());
    }
    s += "};\n\n@fragment\nfn fs_rtg(in: VOut) -> RtgOut {\n    rtg_a = vec4<f32>(0.0);\n    rtg_b = vec4<f32>(0.0);\n    rtg_n = vec4<f32>(0.0);\n    rtg_c = vec4<f32>(0.0);\n    rtg_d = vec4<f32>(0.0);\n    rtg_k = vec4<f32>(0.0);\n    var out: RtgOut;\n    out.color = shade(in);\n";
    for (slot, _) in &layout {
        s += &format!("    out.{0} = rtg_{0};\n", slot.name());
    }
    s += "    return out;\n}\n";
    s
}

/// The composite's uniform (rt_composite.wgsl `RtCompositeView`).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RtCompositeView {
    pub gi: [f32; 4],
    pub refl: [f32; 4],
    pub size: [f32; 4],
    pub misc: [f32; 4],
    /// (`--rt-shadows`) x 1 when active, y weight, z fade start (m), w fade end (m).
    pub shadow: [f32; 4],
    /// (`--rt-shadows`) x EO_RT_SHADOW_DEBUG (0 off, 1 vis_rt, 2 vis_csm, 3 diff, 4 blocker dist), yzw spare.
    pub shadow_dbg: [f32; 4],
    /// (`--interior-pbr`) the market's enclosure (rt_scene.rs `pack_interior_box`'s rows: xy origin,
    /// zw extent; the inverse basis; floor, ceiling, 1 when set), zero without it. Written only
    /// with its code compiled in (`RtComposite::view_len`): the uniform as before without it.
    pub int_origin_extent: [f32; 4],
    pub int_inv_basis: [f32; 4],
    pub int_y_active: [f32; 4],
}

/// A traced result the composite adds: its half-resolution view and view
/// depth, its weight, fade (m) and debug view; `keep` the diffuse light's
/// kept screen-space occlusion (unused by reflections and shadows).
pub struct RtResult<'a> {
    pub result: &'a wgpu::TextureView,
    pub z: &'a wgpu::TextureView,
    pub weight: f32,
    pub fade: (f32, f32),
    pub keep: f32,
    pub debug: u32,
}

type BgKey = (wgpu::Texture, Option<wgpu::Texture>, Option<wgpu::Texture>, Option<wgpu::Texture>, Option<wgpu::Texture>);

struct State {
    gbuf: Option<((u32, u32), Vec<wgpu::TextureView>)>,
    /// The bind group and what it was made over (depth, GI, half-res reflection, full-res glass reflection, shadow).
    bg: Option<(BgKey, wgpu::BindGroup)>,
}

/// The G-buffer and the composite (made with an option on a device with ray queries).
pub struct RtComposite {
    pub gi: bool,
    pub refl: bool,
    pub shadows: bool,
    layout: Vec<(GSlot, wgpu::TextureFormat)>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    look_buf: wgpu::Buffer,
    view_buf: wgpu::Buffer,
    /// The bytes of `RtCompositeView` written: all with the market's interior code compiled in,
    /// else all but its enclosure rows (the write as before).
    view_len: usize,
    bgl: wgpu::BindGroupLayout,
    add: wgpu::RenderPipeline,
    replace: wgpu::RenderPipeline,
    /// 1 x 1 stand-ins for what an option does not make (rgba16float, r32float).
    stand_in: (wgpu::TextureView, wgpu::TextureView),
    state: std::sync::Mutex<State>,
}

/// The composite's shader source.
pub fn shader_source() -> String {
    // (`--interior-pbr`, `--rt-refine`) their blocks (`// sf:`) with their code compiled in.
    format!("{}\n{}", crate::look::look_common_source(), crate::look::sf_select(include_str!("rt_composite.wgsl")))
}

impl RtComposite {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, look_buf: &wgpu::Buffer, gi: bool, refl: bool, shadows: bool) -> Self {
        // (`--interior-pbr`) the enclosure's rows only with its code compiled in: the uniform as before without it.
        let view_len = {
            let f = crate::look::shader_features();
            if f.interior_pbr && f.supermarket { std::mem::size_of::<RtCompositeView>() } else { std::mem::offset_of!(RtCompositeView, int_origin_extent) }
        };
        let view_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("rt-composite-view"), size: view_len as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let f = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::FRAGMENT, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let depth_tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-composite-bgl"),
            entries: &[
                f(0, ubuf),
                f(1, ubuf),
                f(2, tex),
                f(3, tex),
                f(4, tex),
                f(5, depth_tex),
                f(6, tex),
                f(7, tex),
                f(8, tex),
                f(9, tex),
                f(10, tex),
                f(11, tex),
                f(12, tex),
                f(13, tex),
                f(14, tex),
                f(15, tex),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("rt_composite.wgsl"), source: wgpu::ShaderSource::Wgsl(shader_source().into()) });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("rt-composite"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipe = |label: &str, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("rc_vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("rc_fs"), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend, write_mask: wgpu::ColorWrites::ALL })] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let add = pipe(
            "rt-composite-add",
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            }),
        );
        let replace = pipe("rt-composite-debug", None);
        let one = |label: &str, format| {
            device
                .create_texture(&wgpu::TextureDescriptor { label: Some(label), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] })
                .create_view(&Default::default())
        };
        let stand_in = (one("rt-stand-in", wgpu::TextureFormat::Rgba16Float), one("rt-stand-in-z", wgpu::TextureFormat::R32Float));
        Self {
            gi,
            refl,
            shadows,
            layout: gbuffer_layout(gi, refl, shadows),
            device: device.clone(),
            queue: queue.clone(),
            look_buf: look_buf.clone(),
            view_buf,
            view_len,
            bgl,
            add,
            replace,
            stand_in,
            state: std::sync::Mutex::new(State { gbuf: None, bg: None }),
        }
    }

    /// The G-buffer's formats in attachment order (the city's `opaque_rt_pipeline`).
    pub fn formats(&self) -> Vec<wgpu::TextureFormat> {
        self.layout.iter().map(|(_, f)| *f).collect()
    }

    /// The G-buffer's views for an output of `size` (made or remade here), in
    /// attachment order.
    pub fn gbuffer_views(&self, size: (u32, u32)) -> Vec<wgpu::TextureView> {
        let mut st = self.state.lock().unwrap();
        if st.gbuf.as_ref().map(|g| g.0) != Some(size) {
            let views = self
                .layout
                .iter()
                .map(|(slot, format)| {
                    self.device
                        .create_texture(&wgpu::TextureDescriptor {
                            label: Some(&format!("rt-gbuffer-{}", slot.name())),
                            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: *format,
                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                            view_formats: &[],
                        })
                        .create_view(&Default::default())
                })
                .collect();
            st.gbuf = Some((size, views));
            st.bg = None;
        }
        st.gbuf.as_ref().unwrap().1.clone()
    }

    /// A G-buffer value's view (once made).
    pub fn view(&self, slot: GSlot) -> Option<wgpu::TextureView> {
        let st = self.state.lock().unwrap();
        let k = self.layout.iter().position(|(s, _)| *s == slot)?;
        st.gbuf.as_ref().map(|g| g.1[k].clone())
    }

    /// Bytes of the G-buffer (once made).
    pub fn bytes(&self) -> u64 {
        let st = self.state.lock().unwrap();
        let per: u64 = self.layout.iter().map(|(_, f)| if *f == wgpu::TextureFormat::Rgba16Float { 8 } else { 4 }).sum();
        st.gbuf.as_ref().map(|g| g.0 .0 as u64 * g.0 .1 as u64 * per).unwrap_or(0)
    }

    /// The composite into `hdr` of what was traced this frame (nothing when
    /// neither result is given). Its timestamps are `lighting::Q_RT_COMPOSITE`.
    /// `interior`: (`--interior-pbr`) the market's enclosure rows (rt_scene.rs `RtScene::interior_box_gpu`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView, hdr: &wgpu::TextureView, gi: Option<RtResult>, refl: Option<RtResult>, interior: Option<[[f32; 4]; 3]>, ts: lighting::Ts<'_>) {
        self.encode_all(enc, depth, hdr, gi, refl, None, None, interior, ts);
    }

    /// The composite into `hdr`, with an optional full-resolution architectural
    /// glass reflection target (`glass_refl`, `--glass-rt`) read 1:1 on glass
    /// pixels (`GSlot::N.a >= 0.85`) instead of the half-resolution upsample.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_glass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        gi: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        self.encode_all(enc, depth, hdr, gi, refl, glass_refl, None, interior, ts);
    }

    /// The composite into `hdr` of all active traced passes: diffuse GI (`--rt-gi`),
    /// reflections (`--rt-reflect`), full-resolution glass (`--glass-rt`), and
    /// primary sun shadows (`--rt-shadows`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_all(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        hdr: &wgpu::TextureView,
        gi: Option<RtResult>,
        refl: Option<RtResult>,
        glass_refl: Option<&wgpu::TextureView>,
        shadow: Option<RtResult>,
        interior: Option<[[f32; 4]; 3]>,
        ts: lighting::Ts<'_>,
    ) {
        if gi.is_none() && refl.is_none() && shadow.is_none() {
            lighting::empty_span(enc, ts, lighting::Q_RT_COMPOSITE, "rt-composite (idle)");
            return;
        }
        let dt = depth.texture();
        let mut st = self.state.lock().unwrap();
        let Some((size, gb)) = st.gbuf.clone() else {
            lighting::empty_span(enc, ts, lighting::Q_RT_COMPOSITE, "rt-composite (no G-buffer)");
            return;
        };
        let glass_bound = glass_refl.filter(|_| refl.is_some());
        let shadow_bound = shadow.filter(|_| self.shadows);
        let key: BgKey = (
            dt.clone(),
            gi.as_ref().map(|r| r.result.texture().clone()),
            refl.as_ref().map(|r| r.result.texture().clone()),
            glass_bound.map(|v| v.texture().clone()),
            shadow_bound.as_ref().map(|r| r.result.texture().clone()),
        );
        if st.bg.as_ref().is_none_or(|(k, _)| *k != key) {
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
            let at = |slot: GSlot| self.layout.iter().position(|(s, _)| *s == slot).map(|k| &gb[k]).unwrap_or(&self.stand_in.0);
            let tv = |v| wgpu::BindingResource::TextureView(v);
            let (gi_r, gi_z) = gi.as_ref().map(|r| (r.result, r.z)).unwrap_or((&self.stand_in.0, &self.stand_in.1));
            let (rf_r, rf_z) = refl.as_ref().map(|r| (r.result, r.z)).unwrap_or((&self.stand_in.0, &self.stand_in.1));
            let gl_r = glass_bound.unwrap_or(&self.stand_in.0);
            let (sh_r, sh_z) = shadow_bound.as_ref().map(|r| (r.result, r.z)).unwrap_or((&self.stand_in.0, &self.stand_in.1));
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt-composite-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.look_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.view_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: tv(at(GSlot::A)) },
                    wgpu::BindGroupEntry { binding: 3, resource: tv(at(GSlot::B)) },
                    wgpu::BindGroupEntry { binding: 4, resource: tv(at(GSlot::N)) },
                    wgpu::BindGroupEntry { binding: 5, resource: tv(depth) },
                    wgpu::BindGroupEntry { binding: 6, resource: tv(gi_r) },
                    wgpu::BindGroupEntry { binding: 7, resource: tv(gi_z) },
                    wgpu::BindGroupEntry { binding: 8, resource: tv(at(GSlot::C)) },
                    wgpu::BindGroupEntry { binding: 9, resource: tv(at(GSlot::D)) },
                    wgpu::BindGroupEntry { binding: 10, resource: tv(rf_r) },
                    wgpu::BindGroupEntry { binding: 11, resource: tv(rf_z) },
                    wgpu::BindGroupEntry { binding: 12, resource: tv(gl_r) },
                    wgpu::BindGroupEntry { binding: 13, resource: tv(at(GSlot::K)) },
                    wgpu::BindGroupEntry { binding: 14, resource: tv(sh_r) },
                    wgpu::BindGroupEntry { binding: 15, resource: tv(sh_z) },
                ],
            });
            st.bg = Some((key, bg));
        }
        let half = ((size.0 / 2).max(1) as f32, (size.1 / 2).max(1) as f32);
        let debug = (
            gi.as_ref().map(|r| r.debug).unwrap_or(0),
            refl.as_ref().map(|r| r.debug).unwrap_or(0),
            shadow_bound.as_ref().map(|r| r.debug).unwrap_or(0),
        );
        let glass_on = if glass_bound.is_some() { 1.0 } else { 0.0 };
        let v = RtCompositeView {
            gi: gi.as_ref().map(|r| [r.keep, r.weight, r.fade.0, r.fade.1]).unwrap_or([0.0; 4]),
            refl: refl.as_ref().map(|r| [glass_on, r.weight, r.fade.0, r.fade.1]).unwrap_or([0.0; 4]),
            size: [half.0, half.1, size.0 as f32, size.1 as f32],
            misc: [gi.is_some() as u32 as f32, refl.is_some() as u32 as f32, debug.0 as f32, debug.1 as f32],
            shadow: shadow_bound.as_ref().map(|r| [1.0, r.weight, r.fade.0, r.fade.1]).unwrap_or([0.0; 4]),
            shadow_dbg: [debug.2 as f32, shadow_bound.as_ref().map(|r| if r.keep > 0.0 { r.keep } else { 380.0 }).unwrap_or(380.0), 0.0, 0.0],
            int_origin_extent: interior.map_or([0.0; 4], |b| b[0]),
            int_inv_basis: interior.map_or([0.0; 4], |b| b[1]),
            int_y_active: interior.map_or([0.0; 4], |b| b[2]),
        };
        self.queue.write_buffer(&self.view_buf, 0, &bytemuck::bytes_of(&v)[..self.view_len]);
        let tw = ts.map(|(q, b)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(b + lighting::Q_RT_COMPOSITE), end_of_pass_write_index: Some(b + lighting::Q_RT_COMPOSITE + 1) });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("rt-composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: hdr, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None,
            timestamp_writes: tw,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(if debug.0 > 0 || debug.1 > 0 || debug.2 > 0 { &self.replace } else { &self.add });
        pass.set_bind_group(0, &st.bg.as_ref().unwrap().1, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hook_is_spliced_only_with_an_option() {
        let src = include_str!("look_light.wgsl");
        assert_eq!(splice_look_light(src, false), src, "off: look_light.wgsl as it is");
        let on = splice_look_light(src, true);
        assert!(!on.contains(HOOK_MARKER) && on.contains("rtg_a =") && on.contains("rtg_c =") && on.contains("rtg_k ="), "on: the hook in the marker's place");
        assert!(on.contains("// sf:RT_SHADOWS+"), "rtg_k write must stay gated behind RT_SHADOWS");
        assert_eq!(src.matches(HOOK_MARKER).count(), 1, "one marker");
        // the hook sits after the last change to the colour, before the return.
        let at = src.find(HOOK_MARKER).unwrap();
        assert!(src[at + HOOK_MARKER.len()..].trim_start().starts_with("return vec4<f32>(lit, alpha);"));
    }

    #[test]
    fn the_gbuffer_holds_what_the_options_use() {
        assert!(gbuffer_layout(false, false, false).is_empty());
        let slots = |gi, refl, shadows| gbuffer_layout(gi, refl, shadows).into_iter().map(|(s, _)| s).collect::<Vec<_>>();
        assert_eq!(slots(true, false, false), [GSlot::A, GSlot::B, GSlot::N]);
        assert_eq!(slots(false, true, false), [GSlot::N, GSlot::C, GSlot::D]);
        assert_eq!(slots(false, false, true), [GSlot::N, GSlot::K]);
        assert_eq!(slots(true, true, false), [GSlot::A, GSlot::B, GSlot::N, GSlot::C, GSlot::D]);
        assert_eq!(slots(true, false, true), [GSlot::A, GSlot::B, GSlot::N, GSlot::K]);
        assert_eq!(slots(false, true, true), [GSlot::N, GSlot::C, GSlot::D, GSlot::K]);
        assert_eq!(slots(true, true, true), [GSlot::A, GSlot::B, GSlot::N, GSlot::C, GSlot::D, GSlot::K]);
        // colour (8B) + six targets = 48 B/px physical storage (`GSlot::D` is Rgba8Unorm 4B)
        // across 7 attachments: safely within Apple TBDR's 8 attachments and 64 B/px budget,
        // and `--play-look` (`gi=false, refl=true, shadows=true`) fits strictly inside 32 B/px!
        let all = gbuffer_layout(true, true, true);
        assert!(1 + all.len() <= 8, "attachments: {}", 1 + all.len());
        let storage_bytes: u32 = 8 + all.iter().map(|(_, f)| if *f == wgpu::TextureFormat::Rgba16Float { 8 } else { 4 }).sum::<u32>();
        assert_eq!(storage_bytes, 48, "expected 48 B/px physical MRT storage with gi + refl + shadows");
        assert!(storage_bytes <= 64, "{storage_bytes}");
        let play_look = gbuffer_layout(false, true, true);
        let play_look_bytes: u32 = 8 + play_look.iter().map(|(_, f)| if *f == wgpu::TextureFormat::Rgba16Float { 8 } else { 4 }).sum::<u32>();
        assert_eq!(play_look_bytes, 32, "expected --play-look MRT storage to fit Apple TBDR 32 B/px tile wall");
        let wgpu_cost: u32 = 8 + all.iter().map(|(_, f)| f.target_pixel_byte_cost().unwrap()).sum::<u32>();
        assert!(wgpu_cost <= 64, "wgpu target_pixel_byte_cost {wgpu_cost} exceeds 64 B/px");
        // Non-rt_shadows layouts must omit GSlot::K completely.
        let u = use_wgsl(false, true, false);
        assert!(u.contains("@location(1) n:") && u.contains("@location(3) d:") && !u.contains(" a: vec4") && !u.contains(" k: vec4"));
        let uk = use_wgsl(false, false, true);
        assert!(uk.contains("@location(1) n:") && uk.contains("@location(2) k:") && !uk.contains(" a: vec4") && !uk.contains(" c: vec4"));
        let uall = use_wgsl(true, true, true);
        assert!(uall.contains("@location(6) k:"));
    }

    #[test]
    fn the_view_matches_its_wgsl_struct() {
        let src = shader_source();
        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtCompositeView")).expect("RtCompositeView");
        let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
        // (without `--interior-pbr` compiled in: the view up to the enclosure's rows, the bytes written)
        assert_eq!(span as usize, std::mem::offset_of!(RtCompositeView, int_origin_extent));
    }

    /// Every lit pipeline's shader as composed with the options off is, after
    /// translation to Metal, the shader of the frame before the options
    /// existed: the composition differs from the old one only by the hook's
    /// marker comment, which the front end drops (`--no-rt-gi --no-rt-reflect`
    /// is today's frame byte for byte at the shader level; the layouts and the
    /// device features are unchanged without them, see `GpuContext::ray_query`).
    #[cfg(target_os = "macos")]
    #[test]
    fn the_shaders_without_the_options_translate_as_before() {
        use wgpu::naga;
        let msl = |label: &str, src: &str| -> String {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{label}: {e:?}"));
            let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default()).unwrap_or_else(|e| panic!("{label}: {e:?}")).0
        };
        for (name, f) in [("none", crate::look::ShaderFeatures::NONE), ("all", crate::look::ShaderFeatures::ALL)] {
            crate::look::with_shader_features(f, || {
                let variants = [
                    ("city", crate::look::city_shader_source()),
                    ("far layer", crate::look::city_shader_source_far()),
                    ("props", crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, crate::look::ShadowLevels::Near, false)),
                ];
                for (label, src) in variants {
                    assert!(src.contains(HOOK_MARKER) && !src.contains("rtg_a") && !src.contains("fs_rtg"), "{name} {label}: no trace of the options");
                    let old = src.replacen(&format!("{HOOK_MARKER}\n"), "", 1);
                    assert_ne!(old, src);
                    assert_eq!(msl(label, &src), msl(label, &old), "{name} {label}: the Metal shader is the old one");
                }
            });
        }
        // with an option, the hook, the G-buffer's values and their entry point are in.
        for f in [crate::look::ShaderFeatures::NONE, crate::look::ShaderFeatures::ALL] {
            for (gi, refl, shad) in [(true, false, false), (false, true, false), (false, false, true), (true, true, false), (true, true, true)] {
                crate::look::with_shader_features(crate::look::ShaderFeatures { rt_gi: gi, rt_reflect: refl, rt_shadows: shad, ..f }, || {
                    for (label, src) in [("city", crate::look::city_shader_source()), ("far layer", crate::look::city_shader_source_far())] {
                        assert!(src.contains("rtg_a = vec4") && src.contains("fn fs_rtg"), "{label}");
                        if label == "city" {
                            assert_eq!(src.contains("rtg_k = lk_rt_k;"), shad, "{label} shad={shad}");
                        } else {
                            assert!(!src.contains("rtg_k = lk_rt_k;"), "far layer must strip RT_SHADOWS");
                        }
                        msl(label, &src);
                    }
                });
            }
        }
    }

    #[test]
    fn glass_and_shadow_composite_contract_and_variants_validate() {
        assert!(HOOK.contains("normalize(lk_rt_n) * 0.5 + 0.5, select(0.67, 1.0, lk_rt_is_glass)"), "HOOK must encode bowed glass normal + 0.67/1.0 glass flag");
        for rt_refine in [false, true] {
            for interior_pbr in [false, true] {
                for rt_shadows in [false, true] {
                    let f = crate::look::ShaderFeatures {
                        rt_reflect: true,
                        rt_shadows,
                        rt_refine,
                        supermarket: interior_pbr,
                        interior_pbr,
                        ..crate::look::ShaderFeatures::NONE
                    };
                    let src = crate::look::with_shader_features(f, shader_source);
                    assert!(src.contains("rc_glass_refl") && src.contains("RC_GLASS_ALPHA"), "missing 1:1 full-res glass composite path");
                    assert!(src.contains("rc_gb_k") && src.contains("rc_shadow") && src.contains("rc_shadow_z") && src.contains("rc_upsample_shadow"), "missing primary RT shadow composite path");
                    assert!(src.contains("min(vis_rt_opaque, vis_csm)"), "missing CSM lacy foliage preservation in shadow composite");
                    assert!(src.contains("smoothstep(85.0, 130.0, s.v.g)"), "missing all-tier distant-blocker coherence guard in shadow composite");
                    let m = wgpu::naga::front::wgsl::parse_str(&src)
                        .unwrap_or_else(|e| panic!("rt_refine={rt_refine} interior_pbr={interior_pbr} rt_shadows={rt_shadows}: {}", e.emit_to_string(&src)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("rt_refine={rt_refine} interior_pbr={interior_pbr} rt_shadows={rt_shadows}: {e:?}"));
                }
            }
        }
    }
}

#[cfg(test)]
mod market_view_tests {
    /// (`--interior-pbr`) The composite's view with the enclosure's rows is the shader's; the rows last.
    #[test]
    fn the_view_is_the_shaders() {
        let f = crate::look::ShaderFeatures { supermarket: true, interior_pbr: true, ..crate::look::ShaderFeatures::ALL };
        let src = crate::look::with_shader_features(f, super::shader_source);
        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtCompositeView")).expect("RtCompositeView");
        let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
        assert_eq!(span as usize, std::mem::size_of::<super::RtCompositeView>());
        assert_eq!(std::mem::offset_of!(super::RtCompositeView, int_origin_extent) + 48, std::mem::size_of::<super::RtCompositeView>());
    }
}
