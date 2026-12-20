//! The light field's forward feed (`--light-field`; off by default in every tier and the play
//! look). The light field is one runtime indirect-light path with nothing baked per place: the
//! world radiance cache (radiance_cache.rs, its escaping rays taking the sky's radiance along
//! them), the per-pixel gather (rt_gi.rs, cache at the hit, sky on a miss) and the composite's
//! full replacement of the city's indirect light (rt_composite.wgsl `// sf:LIGHT_FIELD+`), with
//! the ambient volume off. The composite reaches only the city's opaque pixels inside the
//! traced fade; everything else is lit by the forward rig, which reads the occlusion target
//! (`ao_fetch`, surfaces_ao_use.wgsl).
//!
//! This pass (light_field.wgsl) is that rig's feed: after `LookGpu::encode_ao` (and before
//! `--rt-contact`'s fold) it rewrites the half-resolution occlusion target from the cache: the
//! sky visibility scaled by the cache's share of the open sky's light, and the cache's surplus
//! over it as the bounce, so the props, people, leaves and water under a deck or down an alley
//! take the same light as the walls around them, the next frame.
//!
//! Without the switch the pass is not made: the frame and its cost are today's.

mod evidence;

use crate::rt_scene::RtScene;
use std::sync::Mutex;

/// The occlusion target's format (look.rs `AO_FORMAT`).
const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Uniform matching `light_field.wgsl::LfFeed`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct LfFeed {
    cam: [f32; 4],
    params: [f32; 4],
    size: [u32; 4],
}

/// The feed's share of the cache's answer (1: all of it where the cache is sure; 0: the
/// occlusion target as `encode_ao` left it). `EO_LIGHT_FIELD_FEED` overrides it, for A/B.
fn feed_share() -> f32 {
    std::env::var("EO_LIGHT_FIELD_FEED").ok().and_then(|s| s.parse::<f32>().ok()).map_or(1.0, |v| v.clamp(0.0, 1.0))
}

// Match the AO pass: half-rate receiver pixels, reconstructed in the
// current full-rate viewport. Textures keep their allocation across DRS changes.
fn feed_extent(alloc: (u32, u32), active: Option<(u32, u32)>) -> [u32; 4] {
    let (w, h) = active.unwrap_or(alloc);
    let (w, h) = (w.clamp(1, alloc.0), h.clamp(1, alloc.1));
    [(w / 2).max(1), (h / 2).max(1), w, h]
}

/// Full shader source (ray-query extension + look common + rt_scene + the cache's sampler at
/// group 2 + light_field).
pub fn shader_source() -> String {
    let pass = format!("{}\n{}", crate::radiance_cache::sample_wgsl_at(2), crate::wgsl!("light_field.wgsl"));
    crate::rt_scene::module_source(&pass)
}

struct State {
    /// The copy of the target `encode_ao` wrote, read while the pass writes the target.
    src: Option<((u32, u32), wgpu::TextureView)>,
    /// The frame group and what it was made over (depth, occlusion target, copy).
    frame_bg: Option<((wgpu::Texture, wgpu::Texture, wgpu::Texture), wgpu::BindGroup)>,
    frames: u64,
    evidence: Option<evidence::Targets>,
    candidate_contact: Option<bool>,
    skipped: Option<&'static str>,
}

/// The forward feed (made only with `--light-field` on a traced scene with the radiance cache).
pub struct LightField {
    device: wgpu::Device,
    queue: wgpu::Queue,
    uni_buf: wgpu::Buffer,
    bgl_frame: wgpu::BindGroupLayout,
    feed: wgpu::ComputePipeline,
    share: f32,
    record: bool,
    state: Mutex<State>,
}

impl LightField {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, scene: &RtScene, rc_bgl: &wgpu::BindGroupLayout) -> Self {
        let uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light-field"),
            size: std::mem::size_of::<LfFeed>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let record = evidence::enabled();
        let layout_entries = [
            e(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
            e(1, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
            e(2, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
            e(3, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: AO_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 }),
            e(4, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: evidence::FORMAT, view_dimension: wgpu::TextureViewDimension::D2 }),
        ];
        let bgl_frame = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light-field-bgl-frame"),
            entries: &layout_entries[..if record { 5 } else { 4 }],
        });
        let source = if record { evidence::shader_source() } else { shader_source() };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light_field.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("light-field"),
            bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl_frame), Some(rc_bgl)],
            immediate_size: 0,
        });
        let feed = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lf_feed"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("lf_feed"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            device: device.clone(),
            queue: queue.clone(),
            uni_buf,
            bgl_frame,
            feed,
            share: feed_share(),
            record,
            state: Mutex::new(State { src: None, frame_bg: None, frames: 0, evidence: None, candidate_contact: None, skipped: Some("no_frame") }),
        }
    }

    pub(crate) fn skip_evidence(&self) {
        if self.record {
            let mut state = self.state.lock().unwrap();
            state.candidate_contact = None;
            state.skipped = Some("no_rt_frame_or_cache");
        }
    }

    /// Frames the feed ran.
    pub fn frames(&self) -> u64 {
        self.state.lock().unwrap().frames
    }

    /// Rewrite the occlusion target `encode_ao` wrote this frame from the radiance cache (call
    /// right after it, before `--rt-contact`'s fold). Does nothing when the target or the
    /// scene is not there.
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, scene: &RtScene, rc_bg: &wgpu::BindGroup, look: &crate::look::LookGpu, depth: &wgpu::TextureView, lts: crate::lighting::Ts<'_>) {
        let active = look.drs_active().then(|| look.drs_active_size());
        self.encode_active(enc, scene, rc_bg, look, depth, active, lts);
    }

    pub(crate) fn encode_active(&self, enc: &mut wgpu::CommandEncoder, scene: &RtScene, rc_bg: &wgpu::BindGroup, look: &crate::look::LookGpu, depth: &wgpu::TextureView, active: Option<(u32, u32)>, lts: crate::lighting::Ts<'_>) {
        let mut guard = self.state.lock().unwrap();
        let st: &mut State = &mut guard;
        let candidate = st.candidate_contact.take();
        let dt = depth.texture();
        let usable = dt.sample_count() == 1 && dt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) && dt.format() == crate::DEPTH_FORMAT;
        let views = look.ao_target_views().filter(|_| usable && scene.live() && self.share > 0.0);
        let (Some((ao_view, _)), Some((_, eye, _, _))) = (views, look.current_camera()) else {
            if self.record {
                st.skipped = Some(if !(self.share > 0.0) { "disabled" }
                    else if !usable { "unusable_depth" }
                    else if !scene.live() { "no_live_scene" }
                    else if look.current_camera().is_none() { "no_camera" }
                    else { "no_ao" });
            }
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_LIGHT_FIELD, "light-field-feed (idle)");
            return;
        };
        let at = ao_view.texture();
        let size = (at.width(), at.height());
        if at.format() != AO_FORMAT || !at.usage().contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::STORAGE_BINDING) {
            if self.record {
                st.skipped = Some("unusable_ao");
            }
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_LIGHT_FIELD, "light-field-feed (no target)");
            return;
        }
        if st.src.as_ref().map(|(s, _)| *s) != Some(size) {
            st.evidence = self.record.then(|| evidence::Targets::new(&self.device, size));
            let src = self
                .device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("light-field-src"),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: AO_FORMAT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST
                        | if self.record { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() },
                    view_formats: &[],
                })
                .create_view(&Default::default());
            st.src = Some((size, src));
            st.frame_bg = None;
        }
        let src = &st.src.as_ref().unwrap().1;
        let key = (dt.clone(), at.clone(), src.texture().clone());
        if st.frame_bg.as_ref().is_none_or(|(k, _)| *k != key) {
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
            let entries = [
                wgpu::BindGroupEntry { binding: 0, resource: self.uni_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(src) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&ao_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(st.evidence.as_ref().map_or(src, |t| &t.view)) },
            ];
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light-field-bg-frame"),
                layout: &self.bgl_frame,
                entries: &entries[..if self.record { 5 } else { 4 }],
            });
            st.frame_bg = Some((key, bg));
        }
        let u = LfFeed { cam: [eye.x, eye.y, eye.z, 0.0], params: [self.share, if candidate.is_some() { 1.0 } else { 0.0 }, 0.0, 0.0], size: feed_extent((dt.width(), dt.height()), active) };
        self.queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&u));
        enc.copy_texture_to_texture(at.as_image_copy(), src.texture().as_image_copy(), wgpu::Extent3d { width: u.size[0], height: u.size[1], depth_or_array_layers: 1 });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light-field-feed"), timestamp_writes: crate::lighting::compute_writes(lts, crate::lighting::Q_LIGHT_FIELD) });
            pass.set_pipeline(&self.feed);
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &st.frame_bg.as_ref().unwrap().1, &[]);
            pass.set_bind_group(2, rc_bg, &[]);
            pass.dispatch_workgroups(u.size[0].div_ceil(8), u.size[1].div_ceil(8), 1);
        }
        if let Some(t) = &mut st.evidence {
            if let Some(contact) = candidate {
                t.candidate(&self.device, enc, at, u.size, contact);
                st.skipped = None;
            } else {
                st.skipped = Some("not_requested");
            }
        }
        st.frames += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{with_shader_features, ShaderFeatures};

    fn validate(src: &str, label: &str) -> wgpu::naga::Module {
        let m = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        m
    }

    /// The light field's features: what eo-app models.rs turns on with `--light-field`.
    fn on(dynamic_lighting: bool, rt_refine: bool) -> ShaderFeatures {
        ShaderFeatures { rt_shadows: true, rt_gi: true, radiance_cache: true, light_field: true, dynamic_lighting, rt_refine, ..ShaderFeatures::NONE }
    }

    #[test]
    fn light_field_matches_active_ao_and_depth_across_scale_changes() {
        let alloc = (1920, 1080);
        for (active, size) in [
            (Some((1440, 810)), [720, 405, 1440, 810]),
            (Some((960, 540)), [480, 270, 960, 540]),
            (None, [960, 540, 1920, 1080]),
            (Some((2000, 1001)), [960, 500, 1920, 1001]),
        ] {
            assert_eq!(feed_extent(alloc, active), size);
        }
        assert_eq!(feed_extent((1, 1), None), [1; 4]);
    }

    #[test]
    fn the_feed_validates_and_its_uniform_matches() {
        for dl in [false, true] {
            let src = with_shader_features(on(dl, false), shader_source);
            let m = validate(&src, &format!("light_field dynamic_lighting={dl}"));
            assert!(m.entry_points.iter().any(|e| e.name == "lf_feed"));
            let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("LfFeed")).expect("LfFeed");
            let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
            assert_eq!(span as usize, std::mem::size_of::<LfFeed>());
        }
    }

    #[test]
    fn light_field_evidence_validates_with_both_cache_samplers() {
        for native in [false, true] {
            crate::radiance_cache::with_lumen_radiance_cache(native, || {
                with_shader_features(on(true, true), || {
                    let proof = validate(&evidence::shader_source(), "light field evidence");
                    let plain = validate(&shader_source(), "light field");
                    let outputs = |m: &wgpu::naga::Module| m.global_variables.iter()
                        .filter(|(_, var)| var.binding.as_ref().is_some_and(|b| b.group == 1)).count();
                    assert_eq!((outputs(&plain), outputs(&proof)), (4, 5));
                });
            });
        }
    }

    /// The gather, the cache's update and the composite each validate with the switch, and
    /// take the sky from the rays (no second sky in the composite, no cap on an escaping ray).
    #[test]
    fn the_traced_passes_validate_with_the_switch() {
        for dl in [false, true] {
            for refine in [false, true] {
                let f = on(dl, refine);
                let gi = with_shader_features(f, crate::rt_gi::shader_source);
                validate(&gi, &format!("rt_gi dl={dl} refine={refine}"));
                assert!(gi.contains("l = rt_sky_radiance(d);") && !gi.contains("l = rt_hemi_radiance(d);"));
                assert!(gi.contains("if (lf_hit && gi_lum > gi_cap)"));
                let rc = with_shader_features(f, crate::radiance_cache::shader_source);
                validate(&rc, &format!("radiance_cache dl={dl} refine={refine}"));
                assert!(rc.contains("var sky_rad = rt_sky_radiance(d);") && !rc.contains("var sky_rad = rt_open_radiance(d);"));
                let comp = with_shader_features(f, crate::rt_composite::shader_source);
                validate(&comp, &format!("rt_composite dl={dl} refine={refine}"));
                assert!(comp.contains("let e = s.v.rgb;") && comp.contains("let ao = 1.0;"));
                assert!(!comp.contains("let e = s.v.rgb + rc_sh(n) * ga.a * sky_vis;"));
            }
        }
    }

    /// Off (as in `NONE`, `ALL` without the cache's companions, and the default options), the
    /// traced passes are the text they were: no light-field line in them.
    #[test]
    fn without_the_switch_the_passes_are_as_they_were() {
        assert!(!ShaderFeatures::NONE.light_field && !ShaderFeatures::ALL.light_field);
        let o = crate::look::LookOptions::default();
        assert!(!o.light_field);
        assert!(!ShaderFeatures::of(&o, false, false, false).light_field);
        let off = ShaderFeatures { rt_shadows: true, rt_gi: true, radiance_cache: true, dynamic_lighting: true, ..ShaderFeatures::NONE };
        let gi = with_shader_features(off, crate::rt_gi::shader_source);
        assert!(gi.contains("l = rt_hemi_radiance(d);") && !gi.contains("rt_sky_radiance"));
        let rc = with_shader_features(off, crate::radiance_cache::shader_source);
        assert!(rc.contains("var sky_rad = rt_open_radiance(d);") && !rc.contains("rt_sky_radiance"));
        let comp = with_shader_features(off, crate::rt_composite::shader_source);
        assert!(comp.contains("let e = s.v.rgb + rc_sh(n) * ga.a * sky_vis;") && !comp.contains("let ao = 1.0;"));
    }
}
