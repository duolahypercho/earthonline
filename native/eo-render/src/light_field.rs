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
mod history;
#[cfg(test)]
pub(crate) use history::with_requested as with_link_history;
#[cfg(test)]
mod sampling;
mod support;
mod posed;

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

const RECEIVERS_ON: &str = "--light-field-receivers";
const RECEIVERS_OFF: &str = "--no-light-field-receivers";
pub const RECEIVER_SWITCHES: [&str; 2] = [RECEIVERS_ON, RECEIVERS_OFF];
const POSED_ON: &str = "--light-field-posed-receivers";
const POSED_OFF: &str = "--no-light-field-posed-receivers";
pub const POSED_SWITCHES: [&str; 2] = [POSED_ON, POSED_OFF];
const POSE_COVERAGE_ON: &str = "--light-field-pose-coverage";
const POSE_COVERAGE_OFF: &str = "--no-light-field-pose-coverage";
pub const COVERAGE_SWITCHES: [&str; 2] = [POSE_COVERAGE_ON, POSE_COVERAGE_OFF];
const RAW_BLEND: &str = "let w = clamp(e.a, 0.0, 1.0) * lf.params.x;";
const POSED_BLEND: &str =
    "let w = clamp(select(e.a, max(e.a, lf_pose_confidence), lf.params.z > 0.5 && lf_pose_used && e.a > 0.), 0., 1.) * lf.params.x;";
pub const HISTORY_SWITCHES: [&str; 2] = history::SWITCHES;

pub fn accepts_history(arg: &str) -> bool {
    HISTORY_SWITCHES.contains(&arg)
}

pub const PHASE_SWITCHES: [&str; 2] = ["--lf-phase-correct", "--no-lf-phase-correct"];

fn receiver_requested(raw: &[String]) -> bool {
    raw.iter().rev().find_map(|arg| match arg.as_str() {
        RECEIVERS_ON => Some(true),
        RECEIVERS_OFF => Some(false),
        _ => None,
    }).unwrap_or(false)
}

fn receiver_active() -> bool {
    crate::radiance_cache::native::active() && receiver_requested(crate::rt_gi::process_args())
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
    let guard = receiver_active();
    let base = compose(guard);
    let args = crate::rt_gi::process_args();
    if !posed::active(guard, args) { return base; }
    let src = posed::specialize(base);
    if posed::coverage_active(true, args) { posed::with_coverage(src) } else { src }
}

/// (`--one-light-cache` bit 128) the feed without the world probes: the same pixels, helpers
/// and sum (`lf_feed`), the irradiance from the grids filled from the hit cells and the sky
/// (sky_visibility.wgsl).
pub(crate) fn sky_source() -> String {
    let text = crate::wgsl!("light_field.wgsl");
    let from = text.find("struct LfFeed").expect("light field bindings");
    let to = text.find("@compute @workgroup_size(8, 8, 1)\nfn lf_feed(").expect("the feed");
    let pass = format!("{}\n{}\n@compute @workgroup_size(8, 8, 1)
fn lf_feed_sky(@builtin(global_invocation_id) gid: vec3<u32>) {{
    if (gid.x >= lf.size.x || gid.y >= lf.size.y) {{ return; }}
    let hp = vec2<i32>(gid.xy);
    let src = textureLoad(lf_ao_in, hp, 0);
    let px = min(hp * 2, vec2<i32>(lf.size.zw) - 1);
    let c = lf_pos(px);
    if (c.w <= 0.0 || lf.params.x <= 0.0) {{
        textureStore(lf_ao_out, hp, src);
        return;
    }}
    let n = lf_normal(px, c.xyz);
    let e = sv_room(c.xyz + lf.cam.xyz, n);
    let w = clamp(e.a, 0.0, 1.0) * lf.params.x;
    if (w <= 0.0) {{
        textureStore(lf_ao_out, hp, src);
        return;
    }}
    let eo = lf_open_irradiance(n);
    let lo = lk_luma(eo);
    let vis = select(1.0, clamp(lk_luma(e.rgb) / max(lo, 1e-6), 0.0, 1.0), lo > 1e-6);
    let bounce = max(e.rgb - eo * vis, vec3<f32>(0.0)) * (src.a / LK_PI);
    textureStore(lf_ao_out, hp, vec4<f32>(mix(src.rgb, bounce, w), mix(src.a, src.a * vis, w)));
}}
", &text[from..to], crate::sky_visibility::read_source());
    // the helpers' record lines belong to the probe feed alone
    let pass: String = pass.lines().filter(|l| !l.trim_start().starts_with("// lf-proof:")).map(|l| format!("{l}\n")).collect();
    crate::rt_scene::module_source_for(&pass, false)
}

// In the sealed native field an empty moment sample or exactly zero
// interpolation weight already rules out that corner. Reject it before
// a visibility ray. Keep the ray veto for every contributing corner and
// avoid fetching any irradiance through a blocked link.
fn field_gather(mut source: String) -> String {
    const GUARD: &str = "if(!lrc_connected(world+normal*lf_receiver_start(),pos)){continue;}";
    const PLAIN: &str = "if(!lrc_connected(world,pos)){continue;}";
    const SAMPLE: &str = "let sample=lrc_light(c,slot,normal,false);
        if(!(sample.w>0.)){continue;}";
    const WEIGHT: &str = "let weight=tri*lrc_weighted_visibility(pos-world,normal,dist/os.w,moments);";
    const GATE: &str = "if(!(weight>0.)){continue;}";
    let link = if source.contains(GUARD) { GUARD } else { PLAIN };
    if [link, SAMPLE, WEIGHT, GATE].iter().any(|part| source.matches(*part).count() != 1) {
        return source;
    }
    source = source.replacen(link, "", 1).replacen(SAMPLE, "", 1).replacen(GATE, "", 1);
    source.replacen(WEIGHT, &format!("{WEIGHT}\n        {GATE}\n        {link}\n        {SAMPLE}"), 1)
}

fn compose(guard: bool) -> String {
    let mut cache = crate::radiance_cache::sample_wgsl_at(2);
    if guard {
        // Only the forward receiver's visibility segment leaves the
        // reconstructed surface. Interpolation, moments, and other
        // consumers (including water) keep their original coordinates.
        let call = "lrc_connected(world,pos)";
        assert_eq!(cache.matches(call).count(), 1, "forward cache visibility");
        cache = cache.replace(call, "lrc_connected(world+normal*lf_receiver_start(),pos)");
    }
    let pass = format!("{cache}\n{}", crate::wgsl!("light_field.wgsl"));
    crate::rt_scene::module_source_for(&pass, false)
}

struct State {
    /// The copy of the target `encode_ao` wrote, read while the pass writes the target.
    src: Option<((u32, u32), wgpu::TextureView)>,
    /// The frame group and what it was made over (depth, occlusion target, copy).
    /// With `--one-lawn` over the scene colour too.
    frame_bg: Option<((wgpu::Texture, wgpu::Texture, wgpu::Texture, Option<wgpu::Texture>), wgpu::BindGroup)>,
    frames: u64,
    evidence: Option<evidence::Targets>,
    candidate_contact: Option<bool>,
    support_uv: Option<Vec<[f32; 2]>>,
    support_winner: Option<support::Samples>,
    posed_visibility_used: bool,
    pose_coverage_used: bool,
    skipped: Option<&'static str>,
    /// (`--light-field-link-history`)
    links: history::Kept,
}

/// The forward feed (made only with `--light-field` on a traced scene with the radiance cache).
pub struct LightField {
    device: wgpu::Device,
    queue: wgpu::Queue,
    uni_buf: wgpu::Buffer,
    bgl_frame: wgpu::BindGroupLayout,
    feed: wgpu::ComputePipeline,
    share: f32,
    receiver_guard: bool,
    posed_receivers: bool,
    pose_coverage: bool,
    record: bool,
    /// (`--one-lawn`) the frame group also holds the scene colour
    lawn: bool,
    support: Option<support::Buffers>,
    support_unavailable: Option<&'static str>,
    /// (`--light-field-link-history`) the feed that keeps its link answers
    history: Option<history::Pipeline>,
    /// (`--one-light-cache` bit 128) the sky visibility grids and the feed that reads them.
    sky: Option<(crate::sky_visibility::SkyVisibility, wgpu::ComputePipeline)>,
    state: Mutex<State>,
}

impl crate::Renderer {
    /// True when the forward field pipeline that keeps its link answers was built.
    pub fn light_field_link_history(&self) -> bool {
        self.light_field.as_ref().is_some_and(|field| field.history.is_some())
    }

    /// True when the forward field pipeline was built with receiver bias.
    pub fn light_field_receiver_guard(&self) -> bool {
        self.light_field.as_ref().is_some_and(|field| field.receiver_guard)
    }

    pub fn light_field_posed_receivers(&self) -> bool {
        self.light_field.as_ref().is_some_and(|field| field.posed_receivers)
    }

    pub fn light_field_pose_coverage(&self) -> bool {
        self.light_field.as_ref().is_some_and(|field| field.pose_coverage)
    }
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
        let requested = support::enabled(record);
        let support_unavailable = if requested {
            support::unsupported(crate::radiance_cache::native::active(), &device.limits())
        } else { None };
        let support = (requested && support_unavailable.is_none()).then(|| support::Buffers::new(device));
        let layout_entries = [
            e(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
            e(1, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
            e(2, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
            e(3, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: AO_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 }),
            e(4, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: evidence::FORMAT, view_dimension: wgpu::TextureViewDimension::D2 }),
        ];
        let support_layout = support.as_ref().map(|_| {
            let mut entries = layout_entries.to_vec();
            entries.push(e(5, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }));
            entries.push(e(6, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }));
            entries
        });
        // (`--one-lawn`) the scene colour, whose alpha marks the blades
        let lawn = crate::one_lawn::on() && !record && support.is_none();
        let mut plain = layout_entries[..4].to_vec();
        if lawn {
            plain.push(e(crate::one_lawn::FIELD_BINDING, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }));
        }
        let bgl_frame = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light-field-bgl-frame"),
            entries: support_layout.as_deref().unwrap_or(if record { &layout_entries[..5] } else { &plain }),
        });
        let source = if record { evidence::shader_source() } else { shader_source() };
        let source = if support.is_some() { support::shader_source(source, receiver_active()) } else { source };
        let source = if lawn { crate::one_lawn::field(&source) } else { source };
        let history = if history::requested(crate::rt_gi::process_args()) {
            match history::unavailable(crate::radiance_cache::native::active(), record, &device.limits()) {
                None => Some(history::Pipeline::new(device, &plain, source.clone(), scene.bind_group_layout(), rc_bgl)),
                Some(why) => {
                    eprintln!("{}: {why}", history::SWITCHES[0]);
                    None
                }
            }
        } else { None };
        // Evidence, posed coverage and link history use visibility side
        // effects, even for corners that supply no final irradiance.
        let source = if history.is_none() && support.is_none() && !record
            && !posed::active(receiver_active(), crate::rt_gi::process_args())
            && crate::radiance_cache::native::active() && crate::true_sources::on()
        { field_gather(source) } else { source };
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
        let sky = crate::one_light_cache::launched().then(|| {
            let volume = crate::sky_visibility::SkyVisibility::new(device, scene.bind_group_layout());
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("light_field.wgsl, sky visibility"), source: wgpu::ShaderSource::Wgsl(sky_source().into()) });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("light-field-sky"),
                bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl_frame), Some(&volume.read_layout)],
                immediate_size: 0,
            });
            let feed = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("lf_feed_sky"), layout: Some(&layout), module: &module, entry_point: Some("lf_feed_sky"), compilation_options: Default::default(), cache: None,
            });
            (volume, feed)
        });
        Self {
            sky,
            device: device.clone(),
            queue: queue.clone(),
            uni_buf,
            bgl_frame,
            feed,
            share: feed_share(),
            receiver_guard: receiver_active(),
            posed_receivers: posed::active(receiver_active(), crate::rt_gi::process_args()),
            pose_coverage: posed::coverage_active(
                posed::active(receiver_active(), crate::rt_gi::process_args()), crate::rt_gi::process_args(),
            ),
            record,
            lawn,
            support, support_unavailable,
            history,
            state: Mutex::new(State { src: None, frame_bg: None, frames: 0, evidence: None, candidate_contact: None, support_uv: None, support_winner: None, posed_visibility_used: false, pose_coverage_used: false, skipped: Some("no_frame"), links: Default::default() }),
        }
    }

    /// (`--one-light-cache`) the grids of light round the eye.
    pub(crate) fn grids(&self) -> Option<&crate::sky_visibility::SkyVisibility> {
        self.sky.as_ref().map(|(volume, _)| volume)
    }

    pub(crate) fn skip_evidence(&self) {
        if self.history.is_some() {
            self.state.lock().unwrap().links.forget(); // a frame without the feed
        }
        if self.record {
            let mut state = self.state.lock().unwrap();
            state.candidate_contact = None;
            state.support_uv = None;
            state.support_winner = None;
            state.skipped = Some("no_rt_frame_or_cache");
        }
    }

    /// The feed keeps evidence of the target before and after it (no `--ao-chain` then).
    pub(crate) fn records(&self) -> bool {
        self.record
    }

    /// Frames the feed ran.
    pub fn frames(&self) -> u64 {
        self.state.lock().unwrap().frames
    }

    /// Rewrite the occlusion target `encode_ao` wrote this frame from the radiance cache (call
    /// right after it, before `--rt-contact`'s fold). Does nothing when the target or the
    /// scene is not there.
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, scene: &RtScene, rc_bg: &wgpu::BindGroup, look: &crate::look::LookGpu, depth: &wgpu::TextureView, hdr: &wgpu::TextureView, lts: crate::lighting::Ts<'_>) {
        let active = look.drs_active().then(|| look.drs_active_size());
        self.encode_active(enc, scene, rc_bg, look, depth, hdr, active, lts, None);
    }

    pub(crate) fn encode_active(&self, enc: &mut wgpu::CommandEncoder, scene: &RtScene, rc_bg: &wgpu::BindGroup, look: &crate::look::LookGpu, depth: &wgpu::TextureView, hdr: &wgpu::TextureView, active: Option<(u32, u32)>, lts: crate::lighting::Ts<'_>, cells: Option<(&wgpu::Buffer, &wgpu::Buffer)>) {
        let mut guard = self.state.lock().unwrap();
        let st: &mut State = &mut guard;
        let candidate = st.candidate_contact.take();
        let support_uv = if self.support.is_some() {
            st.support_winner = None;
            st.support_uv.take()
        } else { None };
        let dt = depth.texture();
        let usable = dt.sample_count() == 1 && dt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) && dt.format() == crate::DEPTH_FORMAT;
        let views = look.ao_target_views().filter(|_| usable && scene.live() && self.share > 0.0);
        let (Some((ao_view, _)), Some((vp, eye, _, _))) = (views, look.current_camera()) else {
            if self.record {
                st.skipped = Some(if !(self.share > 0.0) { "disabled" }
                    else if !usable { "unusable_depth" }
                    else if !scene.live() { "no_live_scene" }
                    else if look.current_camera().is_none() { "no_camera" }
                    else { "no_ao" });
            }
            st.links.forget();
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_LIGHT_FIELD, "light-field-feed (idle)");
            return;
        };
        let at = ao_view.texture();
        let size = (at.width(), at.height());
        if at.format() != AO_FORMAT || !at.usage().contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::STORAGE_BINDING) {
            if self.record {
                st.skipped = Some("unusable_ao");
            }
            st.links.forget();
            crate::lighting::empty_span(enc, lts, crate::lighting::Q_LIGHT_FIELD, "light-field-feed (no target)");
            return;
        }
        // (`--ao-chain`) `src` can also be written, to hand the contact pass the feed's result
        let writable = crate::ao_chain::wanted();
        let stale = |(s, v): &((u32, u32), wgpu::TextureView)| *s != size || (writable && !v.texture().usage().contains(wgpu::TextureUsages::STORAGE_BINDING));
        if st.src.as_ref().is_none_or(stale) {
            st.evidence = self.record.then(|| evidence::Targets::new(&self.device, size, self.support.is_some()));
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
                        | if self.record { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() }
                        | if writable { wgpu::TextureUsages::STORAGE_BINDING } else { wgpu::TextureUsages::empty() },
                    view_formats: &[],
                })
                .create_view(&Default::default());
            st.src = Some((size, src));
            st.frame_bg = None;
        }
        let src = &st.src.as_ref().unwrap().1;
        // (`--ao-chain`) read the filter's result where it is, and write the target, or
        // `src` for the contact pass. Else read a copy of the target while writing it.
        let (chained, contact_follows) = look.take_ao_chain();
        let to_src = chained.is_some() && contact_follows && src.texture().usage().contains(wgpu::TextureUsages::STORAGE_BINDING);
        let input = chained.as_ref().unwrap_or(src);
        let output = if to_src { src } else { &ao_view };
        let key = (dt.clone(), output.texture().clone(), input.texture().clone(), self.lawn.then(|| hdr.texture().clone()));
        let blades = self.lawn.then_some(wgpu::BindGroupEntry { binding: crate::one_lawn::FIELD_BINDING, resource: wgpu::BindingResource::TextureView(hdr) });
        if st.frame_bg.as_ref().is_none_or(|(k, _)| *k != key) {
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
            let entries = [
                wgpu::BindGroupEntry { binding: 0, resource: self.uni_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(input) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(output) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(st.evidence.as_ref().map_or(src, |t| &t.view)) },
            ];
            let support_entries = self.support.as_ref().map(|support| {
                let mut extended = entries.to_vec();
                extended.push(wgpu::BindGroupEntry { binding: 5, resource: support.control.as_entire_binding() });
                extended.push(wgpu::BindGroupEntry { binding: 6, resource: support.output.as_entire_binding() });
                extended
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light-field-bg-frame"),
                layout: &self.bgl_frame,
                entries: &support_entries.unwrap_or_else(|| entries[..if self.record { 5 } else { 4 }].iter().cloned().chain(blades.clone()).collect()),
            });
            st.frame_bg = Some((key, bg));
            st.links.rebind();
        }
        // A lab pair can roll back either contribution in the same process.
        // A toggle can never enable a path absent from the launch.
        let posed = self.posed_receivers && (!self.record || crate::lab::toggle_bool("lf_pose_receivers", true));
        let coverage = posed && self.pose_coverage && (!self.record || crate::lab::toggle_bool("lf_pose_coverage", true));
        st.posed_visibility_used = posed;
        st.pose_coverage_used = coverage;
        let u = LfFeed {
            cam: [eye.x, eye.y, eye.z, (self.lawn && crate::lab::toggle_bool("lawn_open_feed", true)) as u8 as f32],
            params: [self.share, candidate.is_some() as u8 as f32, coverage as u8 as f32, posed as u8 as f32],
            size: feed_extent((dt.width(), dt.height()), active),
        };
        if let (Some(support), Some(uv)) = (&self.support, support_uv) {
            assert!(candidate.is_some(), "LF support without candidate frame");
            st.support_winner = Some(support.prepare(&self.queue, enc, uv, u.size, scene));
        }
        self.queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&u));
        if chained.is_none() {
            enc.copy_texture_to_texture(at.as_image_copy(), src.texture().as_image_copy(), wgpu::Extent3d { width: u.size[0], height: u.size[1], depth_or_array_layers: 1 });
        }
        // (`--one-light-cache` bit 128) the grids in place of the probes, filled first
        // (without the hit cache's cells the probes' feed runs)
        // (`--lumen-haze`) and for the haze that takes its light from them
        let filled = self.sky.as_ref().filter(|_| crate::sky_visibility::active() || crate::lumen_haze::wanted()).zip(cells);
        if let Some(((volume, _), cells)) = filled {
            let forward = vp.row(3).truncate().normalize_or_zero();
            volume.encode(&self.device, &self.queue, enc, scene.bind_group(), cells, eye, forward);
            crate::lumen_haze::grids_filled();
        }
        let sky = filled.map(|(s, _)| s).filter(|_| crate::sky_visibility::active());
        // The lab can time the two feeds in one process; neither appears without the switch.
        let history = self.history.as_ref().filter(|_| sky.is_none() && crate::lab::toggle_bool("lf_link_history", true));
        let kept = match history {
            Some(pipeline) => {
                let mut base = vec![
                    wgpu::BindGroupEntry { binding: 0, resource: self.uni_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(input) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(output) },
                ];
                base.extend(blades);
                Some((pipeline, st.links.prepare(&self.device, &self.queue, pipeline, size, &base, vp, eye, u.size)))
            }
            None => {
                st.links.forget();
                None
            }
        };
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light-field-feed"), timestamp_writes: crate::lighting::compute_writes(lts, crate::lighting::Q_LIGHT_FIELD) });
            pass.set_pipeline(sky.map_or_else(|| kept.as_ref().map_or(&self.feed, |(p, _)| &p.feed), |(_, feed)| feed));
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, kept.as_ref().map_or(&st.frame_bg.as_ref().unwrap().1, |(_, bg)| bg), &[]);
            pass.set_bind_group(2, sky.map_or(rc_bg, |(volume, _)| &volume.read_bind), &[]);
            pass.dispatch_workgroups(u.size[0].div_ceil(8), u.size[1].div_ceil(8), 1);
        }
        if to_src {
            look.put_ao_chain(src.clone());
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

    #[test]
    fn light_field_support_validates_with_each_receiver_origin() {
        use wgpu::naga;
        crate::radiance_cache::with_lumen_radiance_cache(true, || {
            for guard in [false, true] {
                let market = ShaderFeatures {
                    source_lighting: true, interior_pbr: true, physical_materials: true,
                    rt_reflect: true, rt_interior_emitters: true, ..on(true, true)
                };
                for features in [on(false, true), on(true, true), market] {
                    with_shader_features(features, || {
                        let plain = compose(guard).replace("// lf-proof: ", "");
                        let src = support::shader_source(plain, guard);
                        let m = validate(&src, "light field probe collection");
                        let entry = m.entry_points.iter().position(|e| e.name == "lf_feed").unwrap();
                        let info = naga::valid::Validator::new(
                            naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()
                        ).validate(&m).unwrap();
                        let f = info.get_entry_point(entry);
                        for slot in [5, 6] {
                            assert!(m.global_variables.iter().any(|(h, v)|
                                v.binding.as_ref().is_some_and(|b| b.group == 1 && b.binding == slot)
                                    && !f[h].is_empty()));
                        }
                        #[cfg(target_os = "macos")]
                        {
                            let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                            let (_, translation) = naga::back::msl::write_string(&m, &info, &opts, &Default::default()).unwrap();
                            assert!(translation.entry_point_names[entry].is_ok());
                        }
                    });
                }
            }
        });
    }

    #[test]
    fn light_field_pose_validates_with_probes_and_without_recorders() {
        crate::radiance_cache::with_lumen_radiance_cache(true, || {
            for f in [on(false, false), ShaderFeatures {
                source_lighting: true, interior_pbr: true, physical_materials: true,
                rt_reflect: true, rt_interior_emitters: true, ..on(true, true)
            }] {
                with_shader_features(f, || {
                    let base = posed::specialize(compose(true));
                    for base in [base.clone(), posed::with_coverage(base)] {
                        let timed = base.replace("// lf-proof: ", "");
                        for source in [base, support::compose_support(timed.clone(), true, false),
                            support::compose_support(timed, true, true)] {
                            let m = validate(&source, "posed light field");
                            #[cfg(target_os = "macos")]
                            {
                                use wgpu::naga;
                                let info = naga::valid::Validator::new(
                                    naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()
                                ).validate(&m).unwrap();
                                let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                                let (_, translation) = naga::back::msl::write_string(&m, &info, &opts, &Default::default()).unwrap();
                                let entry = m.entry_points.iter().position(|e| e.name == "lf_feed").unwrap();
                                assert!(translation.entry_point_names[entry].is_ok());
                            }
                            #[cfg(not(target_os = "macos"))]
                            let _ = m;
                        }
                    }
                });
            }
        });
    }

    /// (`--true-sources`) The sealed probe reads take every later patch: posed receivers,
    /// their coverage and the link history.
    #[test]
    fn light_field_sealed_reads_take_the_posed_and_history_patches() {
        crate::radiance_cache::with_lumen_radiance_cache(true, || {
            with_shader_features(ShaderFeatures {
                source_lighting: true, interior_pbr: true, physical_materials: true,
                rt_reflect: true, rt_interior_emitters: true, ..on(true, true)
            }, || {
                let plain = compose(true);
                let sealed = crate::probe_seal::seal(plain.clone());
                assert_ne!(plain, sealed);
                let posed = posed::specialize(sealed.clone());
                let covered = posed::with_coverage(posed.clone());
                for base in [sealed, posed, covered] {
                    validate(&base, "sealed light field");
                    validate(&history::specialize(base.clone()), "sealed light field with history");
                }
            });
        });
    }

    #[test]
    fn light_field_receiver_guard_requires_explicit_request() {
        let [a,b] = RECEIVER_SWITCHES;
        assert!(!receiver_requested(&["--light-field".into()]));
        assert!(!receiver_requested(&[a.into(),b.into()]));
        assert!(receiver_requested(&[b.into(),a.into()]));
    }


    #[test]
    fn light_field_phase_alignment_requires_the_explicit_compiled_route() {
        assert!(!ShaderFeatures::NONE.lf_phase_correct_active());
        assert!(!ShaderFeatures::ALL.lf_phase_correct_active());
        let mut active = on(false, true);
        assert!(!active.lf_phase_correct_active());
        active.lf_phase_correct = true;
        assert!(active.lf_phase_correct_active());
        let raw = crate::wgsl!("surfaces_ao_use.wgsl");
        for drs in [false, true] {
            active.drs = drs;
            with_shader_features(active, || {
                let source = crate::look::sf_select(raw);
                assert!(source.contains("uv = lf_phase_uv("));
            });
        }
        active.path_trace = true;
        assert!(!active.lf_phase_correct_active());
        with_shader_features(active, || {
            let source = crate::look::sf_select(raw);
            assert!(!source.contains("fn lf_phase_uv("));
            assert!(!source.contains("uv = lf_phase_uv("));
        });
    }

    #[test]
    fn light_field_phase_gpu_matches_even_odd_previous_receiver_centres() {
        let features = ShaderFeatures { lf_phase_correct: true, ..on(false, true) };
        let source = with_shader_features(features, || {
            crate::look::sf_select(crate::wgsl!("surfaces_ao_use.wgsl"))
        });
        // Compile the exact helper used by every forward AO consumer.
        let at = source.find("fn lf_phase_uv(").unwrap();
        let end = source[at..].find("\n}\n").unwrap() + at + 3;
        let src = format!("{}\n{}", &source[at..end], r#"
@group(0) @binding(0) var<storage, read_write> result: array<vec4f>;
@compute @workgroup_size(1) fn furnace(@builtin(global_invocation_id) id: vec3u) {
    var full_size = vec2f(1920., 1080.);
    var half_size = vec2f(960., 540.);
    var pixel_center = vec2f(640.5, 360.5);
    switch(id.x) {
        case 1u: {
            full_size = vec2f(1919., 1079.);
            half_size = vec2f(959., 539.);
        }
        case 2u: {
            full_size = vec2f(1919., 1079.);
            half_size = vec2f(959., 539.);
            pixel_center = vec2f(1918.5, 1078.5);
        }
        case 3u: {
            // Previous dynamic sub-rect, fractional projected pixel after a
            // camera move. Current viewport dimensions are deliberately absent.
            full_size = vec2f(1279., 719.);
            half_size = vec2f(639., 359.);
            pixel_center = vec2f(501., 320.25);
        }
        case 4u: {
            // Different allocation than the producer metadata: legacy fallback.
            half_size = vec2f(959., 539.);
        }
        case 5u: {
            full_size = vec2f(1.);
            half_size = vec2f(1.);
            pixel_center = vec2f(0.5);
        }
        default: {}
    }
    let raw = pixel_center / full_size;
    let corrected = lf_phase_uv(raw, full_size, half_size);
    let p = corrected * half_size - 0.5;
    let legacy = raw * half_size - 0.5;
    let f = fract(p);
    result[2u * id.x] = vec4f(p, legacy);
    result[2u * id.x + 1u] = vec4f((1. - f.x) * (1. - f.y), f.x * (1. - f.y), (1. - f.x) * f.y, f.x * f.y);
}
"#);
        // No adapter skips only the readback; source must validate everywhere.
        validate(&src, "LF receiver phase arithmetic");
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 6, 1) else { return; };
        let close = |a: f32, b: f32| (a - b).abs() < 1e-4;
        for (index, expected) in [
            (0usize, [320., 180.]), (1, [320., 180.]), (2, [958.5, 538.5]),
            (3, [250.25, 159.875]), (5, [0., 0.]),
        ] {
            assert!(rows[index][..2].iter().zip(expected).all(|(&a, b)| close(a, b)), "{:?}", rows[index]);
        }
        assert!(close(rows[0][2], 319.75) && close(rows[0][3], 179.75));
        // At an exact receiver centre floating-point rounding can place
        // floor(p) on either adjacent texel. In both cases one weight is one.
        for row in &rows[..2] {
            assert!(close(row[4..].iter().copied().fold(0., f32::max), 1.));
        }
        assert!(close(rows[4][0], rows[4][2]) && close(rows[4][1], rows[4][3]));
        assert!(rows.iter().all(|row| close(row[4..].iter().sum(), 1.)));
    }

    fn matched_field_program() -> String {
        let reference = crate::radiance_cache::with_lumen_radiance_cache(true, || {
            with_shader_features(on(true, true), || crate::probe_seal::seal(compose(false)))
        });
        let gather = field_gather(reference.clone());
        validate(&gather, "sealed field gather");
        let guarded = crate::radiance_cache::with_lumen_radiance_cache(true, || {
            with_shader_features(on(true, true), || field_gather(crate::probe_seal::seal(compose(true))))
        });
        validate(&guarded, "sealed guarded field gather");
        let mut src = String::new();
        for (text, name, new) in [
            (&reference,"lrc_edge","lrc_edge"), (&reference,"lrc_corner","lrc_corner"),
            (&reference,"lrc_weight","lrc_weight"), (&reference,"lrc_weighted_visibility","lrc_weighted_visibility"),
            (&reference,"rc_eval_cascade","original"), (&gather,"rc_eval_cascade","gather"),
        ] {
            let body = &text[text.find(&format!("fn {name}(")).unwrap()..];
            src.push_str(&body[..body.find("\n}").unwrap()+2].replacen(name,new,1));
            src.push('\n');
        }
        src += r#"
struct Grid {
    origin_spacing: array<vec4f,1>, dims_pad: array<vec4u,1>,
    scroll_offset: array<vec4i,1>, frame_rot: vec4f,
}
struct Probe { published: vec4f }
var<private> rc: Grid;
var<private> rc_probe_state: array<Probe,1>;
var<private> rays: u32;
var<private> mode: u32;
fn rc_toroidal_coord(q:vec3i,dims:vec3u)->vec3u {return vec3u(q);}
fn rc_probe_flat_idx(c:u32,slot:vec3u)->u32 {return 0u;}
fn lrc_moments(c:u32,slot:vec3u,d:vec3f)->vec4f {
    if (mode == 1u && slot.y == 3u) {return vec4f(0.);}
    if (mode == 2u && slot.x == 3u) {return vec4f(.01,.0001,0.,1.);}
    return vec4f(10.,100.,0.,1.);
}
fn lrc_light(c:u32,slot:vec3u,d:vec3f,directional:bool)->vec4f {
    let intensity = select(1.,10.,slot.z == 3u);
    return vec4f(intensity,f32(slot.y),f32(slot.x),1.);
}
fn lrc_connected(origin:vec3f,probe:vec3f)->bool {
    rays++;
    return probe.z > 3.5 && mode != 3u;
}
@group(0) @binding(0) var<storage,read_write> results:array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id:vec3u) {
    mode = id.x;
    rc.dims_pad[0] = vec4u(8u);
    rc.origin_spacing[0].w = 1.;
    rc_probe_state[0].published.w = 1.;
    let world = vec3f(3.5);
    rc.frame_rot = vec4f(world,0.);
    let n = vec3f(0.,1.,0.);
    let before = original(0u,world,n,n);
    let cost = rays;
    rays = 0u;
    let after = gather(0u,world,n,n);
    results[2u*mode] = after;
    results[2u*mode+1u] = vec4f(f32(cost),f32(rays),length(before-after),0.);
}
"#;
        src
    }

    #[test]
    fn lumen_light_field_skips_empty_corners_before_tracing_gpu() {
        let src = matched_field_program();
        let Some(rows) = crate::metal_energy_tests::read_grid(src,4,1) else {return;};
        for (i,row) in rows.iter().enumerate() {
            let [light,_,_,confidence,old,new,error,_] = *row;
            eprintln!("field receiver {i}, visibility links {old} -> {new}, difference {error}");
            assert!(error < 1e-5);
            assert_eq!(old,8.);
            assert_eq!(new,if i == 1 || i == 2 {4.} else {8.});
            if i == 3 {
                assert_eq!((light,confidence),(0.,0.));
            } else {
                assert!((light-1.).abs() < 1e-5 && confidence > 0.);
            }
        }
    }

    /// Lower-cost configuration at half of 1280 x 720. Keep the moments
    /// and light fixtures above, but use the actual native visibility path
    /// against a wall between the bright probes and the receivers. Timestamp
    /// only gather passes, alternating their order after one warm pair.
    #[test]
    #[ignore = "requires ray queries and GPU pass timestamps"]
    fn lumen_light_field_matched_half_rate_gpu_time() {
        let ctx = crate::rt_scene::test_context().expect("ray query adapter");
        assert!(ctx.timestamps);
        with_shader_features(on(false,false), || timed_field(&ctx));
    }

    fn timed_field(ctx: &crate::GpuContext) {
        use crate::rt_gi::lumen::speed::gpu::waves::read_buffer;
        use crate::rt_scene::{RtScene, RtSceneInit, RtGeom, RtKey};
        use crate::scene::{ObjectKind, Vertex};
        use glam::Vec3;
        use wgpu::{BufferUsages as B, util::DeviceExt};
        let [width,height,_,_] = feed_extent((1280,720), None);
        assert_eq!([width,height], [640,360]);
        let (d,q) = (&ctx.device, &ctx.queue);
        let upload = |contents:&[u8],usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label:None, contents, usage,
        });
        let triangle = [[1.,1.,3.25],[6.,1.,3.25],[3.5,6.,3.25]].map(|pos| Vertex {
            pos, normal:0x7f0000, color:0x808080,
        });
        let vb = upload(bytemuck::cast_slice(&triangle), B::STORAGE|B::BLAS_INPUT);
        let ib = upload(bytemuck::cast_slice(&[0u32,1,2]), B::STORAGE|B::BLAS_INPUT);
        let mat = upload(bytemuck::cast_slice(&[0f32;64]), B::STORAGE);
        let look = upload(&vec![0;crate::look::LOOK_UNIFORM_BYTES], B::UNIFORM);
        let mut scene = RtScene::new(d,q,RtSceneInit {
            vertex_buf:&vb, index_buf:&ib, material_buf:&mat, look_buf:&look,
            kit_albedo_view:None, kit_orm_view:None, kit_normal_view:None, kit_layers:1,
        });
        scene.add(RtKey::Cell(0,0), vec![RtGeom {
            base_vertex:0, vertex_count:3, first_index:0, index_count:3, material:0,
            kind:ObjectKind::Terrain as u32,
        }],Vec3::new(1.,1.,3.24),Vec3::new(6.,6.,3.26));
        let mut enc = d.create_command_encoder(&Default::default());
        scene.update(&mut enc,Vec3::splat(3.5));
        let mut kernel = matched_field_program();
        kernel.truncate(kernel.find("fn lrc_connected(").unwrap());
        kernel += r#"
fn lrc_connected(origin:vec3f,probe:vec3f)->bool {
    /* lrc:visibility */ return false;
}
@group(1) @binding(0) var<storage,read_write> samples:array<vec4f>;
fn receiver(id:vec2u)->vec3f {
    mode = id.x / 160u;
    rc.dims_pad[0] = vec4u(8u);
    rc.origin_spacing[0].w = 1.;
    rc_probe_state[0].published.w = 1.;
    let pos = vec3f(3.32 + .36*f32(id.x)/640.,3.34 + .12*f32(id.y)/360.,3.5);
    rc.frame_rot = vec4f(pos,0.);
    return pos;
}
@compute @workgroup_size(8,8)
fn before(@builtin(global_invocation_id) id:vec3u) {
    let world = receiver(id.xy);
    let n = vec3f(0.,1.,0.);
    samples[640u*id.y+id.x] = original(0u,world,n,n);
}
@compute @workgroup_size(8,8)
fn after(@builtin(global_invocation_id) id:vec3u) {
    let world = receiver(id.xy);
    let n = vec3f(0.,1.,0.);
    samples[640u*id.y+id.x] = gather(0u,world,n,n);
}
"#;
        let source = crate::rt_scene::module_source_for(&kernel,false);
        validate(&source,"matched half-rate field receivers");
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label:None, source:wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label:None, entries:&[wgpu::BindGroupLayoutEntry {
                binding:0,visibility:wgpu::ShaderStages::COMPUTE,
                ty:wgpu::BindingType::Buffer {
                    ty:wgpu::BufferBindingType::Storage{read_only:false},
                    has_dynamic_offset:false,min_binding_size:None,
                },count:None,
            }],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label:None,bind_group_layouts:&[Some(scene.bind_group_layout()),Some(&layout)], immediate_size:0,
        });
        let pipes = ["before","after"].map(|name| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label:Some(name),layout:Some(&pl),module:&module,entry_point:Some(name),
            compilation_options:Default::default(),cache:None,
        }));
        let buffer = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
            label:None, size, usage, mapped_at_creation:false,
        });
        let values = [0,1].map(|_| buffer(u64::from(width*height*16), B::STORAGE|B::COPY_SRC));
        let groups = values.each_ref().map(|buf| d.create_bind_group(&wgpu::BindGroupDescriptor {
            label:None,layout:&layout, entries:&[wgpu::BindGroupEntry {
                binding:0,resource:buf.as_entire_binding(),
            }],
        }));
        const PAIRS: u32 = 9;
        let times = d.create_query_set(&wgpu::QuerySetDescriptor {
            label:None,ty:wgpu::QueryType::Timestamp,count:4*PAIRS,
        });
        let stamps = buffer(u64::from(4*PAIRS*8), B::QUERY_RESOLVE|B::COPY_SRC);
        let mut order = Vec::new();
        for pair in 0..PAIRS {
            for n in 0..2 {
                let side = ((pair+n)%2) as usize;
                order.push(side);
                let index = pair*4+n*2;
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label:None,timestamp_writes:Some(wgpu::ComputePassTimestampWrites {
                        query_set:&times,beginning_of_pass_write_index:Some(index),end_of_pass_write_index:Some(index+1),
                    }),
                });
                pass.set_pipeline(&pipes[side]);
                pass.set_bind_group(0,scene.bind_group(),&[]);
                pass.set_bind_group(1,&groups[side],&[]);
                pass.dispatch_workgroups(width/8,height/8,1);
            }
        }
        enc.resolve_query_set(&times,0..4*PAIRS,&stamps,0);
        q.submit([enc.finish()]);
        let ticks = bytemuck::pod_collect_to_vec::<u8,u64>(&read_buffer(ctx,&stamps));
        let mut ms = [Vec::new(),Vec::new()];
        for (side,t) in order.into_iter().zip(ticks.chunks_exact(2)).skip(2) {
            assert!(t[1]>t[0], "nonpositive GPU timestamps {t:?}");
            ms[side].push((t[1]-t[0]) as f64 * f64::from(q.get_timestamp_period()) * 1e-6);
        }
        let median = ms.clone().map(|mut samples| {
            samples.sort_by(f64::total_cmp);
            (samples[3]+samples[4]) * 0.5
        });
        let [old,new] = values.each_ref().map(|b| bytemuck::pod_collect_to_vec::<u8,[f32;4]>(&read_buffer(ctx,b)));
        assert_eq!(old.len(),(width*height) as usize);
        assert_eq!(old.len(),new.len());
        for (a,b) in old.iter().zip(&new) {
            assert!((a[0]-1.).abs()<1e-5 && a[3]>0., "blocked light leaked or lost receiver {a:?}");
            assert!((0..4).all(|k| (a[k]-b[k]).abs()<1e-5), "differing receiver {a:?} vs {b:?}");
        }
        eprintln!("matched {width}x{height} light field GPU ms on {}, original vs early rejection medians {median:?}, samples {ms:?}",ctx.info.name);
    }

    // Run the production forward cache interpolation against analytical
    // planes. The raster point differs from the receiver by 0.49 mm
    // at 1411 m and ±6000 m. A second plane 2 mm away must still block every corner.
    #[test]
    fn light_field_gpu_rejects_close_blockers_but_not_its_own_receiver() {
        let source = crate::radiance_cache::with_lumen_radiance_cache(true, || {
            with_shader_features(on(true, true), || compose(true))
        });
        validate(&source, "guarded forward field");
        let mut src = String::new();
        for name in ["lrc_edge", "lrc_corner", "lrc_weight", "lrc_weighted_visibility", "lf_receiver_start", "rc_eval_cascade"] {
            let body = &source[source.find(&format!("fn {name}(")).unwrap()..];
            src.push_str(&body[..body.find("\n}").unwrap() + 2]);
            src.push('\n');
        }
        src += r#"
struct Grid {
    origin_spacing: array<vec4f, 1>, dims_pad: array<vec4u, 1>,
    scroll_offset: array<vec4i, 1>, frame_rot: vec4f,
}
struct Probe { published: vec4f }
var<private> rc: Grid;
var<private> rc_probe_state: array<Probe, 1>;
var<private> surface_x: f32;
var<private> side: f32;
var<private> shutter: bool;
fn rc_toroidal_coord(q: vec3i, dims: vec3u) -> vec3u { return vec3u(q); }
fn rc_probe_flat_idx(c: u32, slot: vec3u) -> u32 { return 0u; }
fn lrc_moments(c: u32, slot: vec3u, d: vec3f) -> vec4f { return vec4f(10., 100., 0., 1.); }
fn lrc_light(c: u32, slot: vec3u, d: vec3f, directional: bool) -> vec4f { return vec4f(.25, .5, 1., 1.); }
fn lrc_connected(origin: vec3f, probe: vec3f) -> bool {
    let a = (origin.x - surface_x) * side;
    let b = (probe.x - surface_x) * side;
    return a*b > 0. && (!shutter || (a - .002)*(b - .002) > 0.);
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    surface_x = select(select(-6000.,6000.,id.y >= 4u), 1411., id.y < 2u);
    side = select(-1., 1., (id.y & 1u) == 1u);
    let n = vec3f(side, 0., 0.);
    let world = vec3f(surface_x, 13., -1017.) + n * select(-.00048828125, .00048828125, id.x == 1u);
    rc.origin_spacing[0] = vec4f(surface_x - 7., 6., -1024., 2.);
    rc.dims_pad[0] = vec4u(8u);
    rc.frame_rot = vec4f(world + n * 3., 0.);
    rc_probe_state[0].published.w = 1.;
    let i = 2u * (id.y * 2u + id.x);
    shutter = false;
    results[i] = rc_eval_cascade(0u, world, n, n);
    shutter = true;
    results[i + 1u] = rc_eval_cascade(0u, world, n, n);
}
"#;
        let Some(samples) = crate::metal_energy_tests::read_grid(src, 2, 6) else { return; };
        for sample in samples {
            for (got, want) in sample.into_iter().zip([0.25, 0.5, 1., 1., 0., 0., 0., 0.]) {
                assert!((got - want).abs() < 1e-4, "forward visibility {sample:?}");
            }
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
                // (`--true-sources` lifts the cap: a constant, so the line is the same in every variant)
                assert!(gi.contains("if (!TRUE_SOURCES && lf_hit && gi_lum > gi_cap)"));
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
