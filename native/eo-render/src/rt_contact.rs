//! Ray-traced contact grounding (`--rt-contact`; off by default in every tier and the play
//! look). Two parts, both on the traced scene (`rt_scene.rs`) the RT passes share:
//!
//! * the near-field occlusion (this file, `rt_contact.wgsl`): a half-resolution compute pass
//!   after `LookGpu::encode_ao` that traces a few cosine-distributed rays over the near field
//!   (2 m) of every opaque pixel within the traced scene's dynamic ranges, accumulates them
//!   over time, filters them edge-aware and folds them into the occlusion target (sky
//!   visibility and bounce), so the next frame's lit passes (`ao_fetch`: the city, props,
//!   leaves, agents, landmarks, rooms) see the dark under a car, a tyre's patch, a shoe, a
//!   bollard's or a pole's foot, a roof unit's gap and a reveal's inner corner that the
//!   screen-space search cannot (what is off screen, behind, or thinner than its steps);
//! * the contact-true primary sun shadow (`rt_shadow.wgsl`'s `// sf:RT_CONTACT+` blocks, with
//!   `ShaderFeatures::rt_contact`).
//!
//! Without the switch the pass is not made, the occlusion target has its usages as before and
//! `rt_shadow.wgsl` compiles as before: the frame and its cost are today's.
//!
//! `--contact-visibility` (off by default; `ShaderFeatures::contact_visibility`; this pass is
//! made with it too, the sun shadow's part is not) runs the near-field occlusion as a
//! visibility: each ray is hidden or open inside the reach, with no exponent and no floor
//! (`RtContactConfig::visibility`), over the reach two street photographs give (eo-look
//! `contact::VISIBILITY_REACH_M`), and the fold keeps the lesser of the gather's and the
//! trace's visibility in place of their product (`// sf:CONTACT_VISIBILITY+` in
//! rt_contact.wgsl; eo-look contact.rs holds the same sums). Without it rt_contact.wgsl is the
//! text it was.

use crate::rt_scene::RtScene;
use glam::{Mat4, Vec3};
use std::sync::Mutex;
use wgpu::util::DeviceExt;

const VIS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const G_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
/// The occlusion target's format (look.rs `AO_FORMAT`).
const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Near-field occlusion tunables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtContactConfig {
    /// The near field (m): a hit at t occludes by (1 - t / reach)^2. INFERRED: the contact
    /// scale the screen-space term misses (a car's clearance 0.15-0.3 m, a kerb 0.15 m, a
    /// reveal 0.1-0.6 m, a roof unit's curb), with the 4 m screen-space term and the 30 m sky
    /// visibility kept for what is larger.
    pub reach_m: f32,
    /// Rays a texel a frame.
    pub rays: u32,
    /// Maximum frames averaged in the history.
    pub max_frames: f32,
    /// View depth where the pass starts fading out (m) and where it is gone: inside the traced
    /// scene's dynamic ranges (people 120 m, vehicles 140 m, props 160 m).
    pub fade_start_m: f32,
    pub fade_end_m: f32,
    /// Exponent on the traced visibility (1: as traced). INFERRED 1.25: the lit passes lift the
    /// occlusion with a multi-bounce fit (surfaces_ao_use.wgsl) that takes a half-open corner
    /// (0.5) to about 0.6-0.77, which leaves a tyre's or a shoe's contact unreadable at shot
    /// distance; 1.25 takes 0.5 to 0.42 and leaves an open surface (1.0) as it is.
    pub strength: f32,
    /// The traced visibility's floor (a crevice keeps some of its sky).
    pub floor: f32,
    /// Ray origin offset off the surface per metre of view depth (+ 4 mm).
    pub origin_per_m: f32,
    /// Debug (`EO_RT_CONTACT_DEBUG`): 0 off, 1 the traced visibility alone in the occlusion
    /// target's alpha (see it with `EO_AO_DEBUG=1`), 2 the target untouched (the pass runs).
    pub debug: u32,
}

impl Default for RtContactConfig {
    fn default() -> Self {
        Self { reach_m: 2.0, rays: 2, max_frames: 12.0, fade_start_m: 110.0, fade_end_m: 150.0, strength: 1.25, floor: 0.1, origin_per_m: 0.0012, debug: 0 }
    }
}

impl RtContactConfig {
    /// (`--contact-visibility`) The traced term as the share of the cosine-weighted sky the
    /// near field leaves: as traced (exponent 1), no floor, over the reach measured beside two
    /// parked cars in open shade (eo-look `contact::VISIBILITY_REACH_M`). The rays, the history
    /// and the fade are the pass's own.
    pub fn visibility() -> Self {
        Self { reach_m: eo_look::contact::VISIBILITY_REACH_M, strength: 1.0, floor: 0.0, ..Self::default() }
    }

    pub fn from_env() -> Self {
        let mut c = if crate::look::shader_features().contact_visibility { Self::visibility() } else { Self::default() };
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
        if let Some(d) = num("EO_RT_CONTACT_DEBUG") {
            c.debug = d as u32;
        }
        if let Some(r) = num("EO_RT_CONTACT_RAYS") {
            c.rays = (r as u32).clamp(1, 8);
        }
        if let Some(s) = num("EO_RT_CONTACT_STRENGTH") {
            c.strength = s.clamp(0.25, 4.0);
        }
        if let Some(r) = num("EO_RT_CONTACT_REACH") {
            c.reach_m = r.clamp(0.25, 6.0);
        }
        c
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "reach_m": self.reach_m,
            "rays": self.rays,
            "max_frames": self.max_frames,
            "fade_start_m": self.fade_start_m,
            "fade_end_m": self.fade_end_m,
            "strength": self.strength,
            "floor": self.floor,
            "origin_per_m": self.origin_per_m,
            "debug": self.debug,
        })
    }
}

/// Uniform matching `rt_contact.wgsl::RtCon`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct RtCon {
    cam: [f32; 4],
    fwd: [f32; 4],
    prev_vp: [[f32; 4]; 4],
    prev_cam: [f32; 4],
    prev_fwd: [f32; 4],
    params: [f32; 4],
    params2: [f32; 4],
    size: [u32; 4],
}

/// Pass stats for the bench JSON.
#[derive(Clone, Copy, Debug, Default)]
pub struct RtContactStats {
    pub frames: u64,
    pub traced_frames: u64,
}

impl RtContactStats {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({ "frames": self.frames, "traced_frames": self.traced_frames })
    }
}

#[derive(Clone, Copy)]
struct Cam {
    vp: Mat4,
    eye: Vec3,
    fwd: Vec3,
}

struct Targets {
    size: (u32, u32),
    gtao: wgpu::TextureView,
    trace: [wgpu::BindGroup; 2],
    temporal: [wgpu::BindGroup; 2],
    atrous: [Vec<wgpu::BindGroup>; 2],
    /// (`--room-contact-shade`) what the next composite reads, and the spread's groups.
    room: Option<(wgpu::TextureView, [[wgpu::BindGroup; 3]; 2])>,
    bytes: u64,
}

struct State {
    frame: u32,
    made: Option<Cam>,
    targets: Option<Targets>,
    /// The frame group and what it was made over (depth, occlusion target).
    frame_bg: Option<((wgpu::Texture, wgpu::Texture, wgpu::Texture), wgpu::BindGroup)>,
    stats: RtContactStats,
    /// (`--room-contact-shade`) the last frame left its factor.
    room_made: bool,
}

/// The near-field occlusion pass (made only with `--rt-contact` on a traced scene).
pub struct RtContact {
    pub config: RtContactConfig,
    device: wgpu::Device,
    queue: wgpu::Queue,
    uni_buf: wgpu::Buffer,
    step_bufs: [wgpu::Buffer; 2],
    bgl_frame: wgpu::BindGroupLayout,
    bgl_trace: wgpu::BindGroupLayout,
    bgl_temporal: wgpu::BindGroupLayout,
    bgl_atrous: wgpu::BindGroupLayout,
    trace: wgpu::ComputePipeline,
    temporal: wgpu::ComputePipeline,
    atrous: wgpu::ComputePipeline,
    /// (`--room-contact-shade`) the spread and its steps (room_contact_shade.rs).
    room: Option<(wgpu::ComputePipeline, [wgpu::Buffer; 3])>,
    state: Mutex<State>,
}

/// Full shader source (ray-query extension + look common + rt_scene + rt_contact).
pub fn shader_source() -> String {
    crate::room_contact_shade::contact(crate::rt_scene::module_source(crate::wgsl!("rt_contact.wgsl")))
}

fn target(device: &wgpu::Device, label: &str, size: (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

impl RtContact {
    /// The ray seeds from frame 0 and no history, as a new pass starts (the lab's matched pictures).
    pub fn restart(&self) {
        let mut st = self.state.lock().unwrap();
        st.frame = 0;
        st.made = None;
        st.room_made = false;
    }

    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, scene: &RtScene) -> Self {
        let config = RtContactConfig::from_env();
        let uni_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-contact"),
            size: std::mem::size_of::<RtCon>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let step_bufs = [(1u32, 0u32), (2, 1)].map(|(step, last)| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rt-contact-step"),
                contents: bytemuck::cast_slice(&[step, last, 0u32, 0u32]),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let depth_tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let store = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 };
        let bgl_frame = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-contact-bgl-frame"),
            entries: &[e(0, ubuf), e(1, depth_tex), e(3, tex), e(4, store(AO_FORMAT))],
        });
        let bgl_trace = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-contact-bgl-trace"),
            entries: &[e(4, store(VIS_FORMAT)), e(5, store(G_FORMAT))],
        });
        let bgl_temporal = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-contact-bgl-temporal"),
            entries: &[e(0, tex), e(1, tex), e(2, tex), e(3, tex), e(4, store(VIS_FORMAT))],
        });
        let bgl_atrous = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-contact-bgl-atrous"),
            entries: &[e(0, tex), e(1, tex), e(4, store(VIS_FORMAT)), e(7, ubuf)],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt_contact.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let pipe = |label: &str, bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl_frame), Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(label),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let trace = pipe("ct_trace", &bgl_trace);
        let temporal = pipe("ct_temporal", &bgl_temporal);
        let atrous = pipe("ct_atrous", &bgl_atrous);
        let room = crate::room_contact_shade::built().then(|| {
            (pipe(crate::room_contact_shade::ENTRY, &bgl_atrous), [0, 1, 2].map(|k| {
                let step = crate::room_contact_shade::STEPS[k];
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("rt-contact-room-step"),
                    contents: bytemuck::cast_slice(&[step, (k == 2) as u32, 1f32.to_bits(), 0]),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                })
            }))
        });
        Self {
            config,
            device: device.clone(),
            queue: queue.clone(),
            uni_buf,
            step_bufs,
            bgl_frame,
            bgl_trace,
            bgl_temporal,
            bgl_atrous,
            trace,
            temporal,
            atrous,
            room,
            state: Mutex::new(State { frame: 0, made: None, targets: None, frame_bg: None, stats: RtContactStats::default(), room_made: false }),
        }
    }

    pub fn stats(&self) -> RtContactStats {
        self.state.lock().unwrap().stats
    }

    /// (`--room-contact-shade`) The last frame's factor for rooms, if that frame made it.
    pub(crate) fn room_shade(&self) -> Option<wgpu::TextureView> {
        let st = self.state.lock().unwrap();
        st.targets.as_ref().filter(|_| st.room_made)?.room.as_ref().map(|(view, _)| view.clone())
    }

    /// Bytes of the half-resolution intermediate targets (once allocated).
    pub fn target_bytes(&self) -> u64 {
        self.state.lock().unwrap().targets.as_ref().map(|t| t.bytes).unwrap_or(0)
    }

    fn make_targets(&self, size: (u32, u32)) -> Targets {
        let d = &self.device;
        let rw = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let cur = target(d, "rt-contact-sample", size, VIS_FORMAT, rw);
        let g = [target(d, "rt-contact-g0", size, G_FORMAT, rw), target(d, "rt-contact-g1", size, G_FORMAT, rw)];
        let hist = [target(d, "rt-contact-hist0", size, VIS_FORMAT, rw), target(d, "rt-contact-hist1", size, VIS_FORMAT, rw)];
        let ping = target(d, "rt-contact-ping", size, VIS_FORMAT, rw);
        let gtao = target(d, "rt-contact-gtao", size, AO_FORMAT, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let room_out = self.room.as_ref().map(|_| target(d, "rt-contact-room", size, VIS_FORMAT, rw));
        use wgpu::BindingResource::TextureView as T;
        let bg = |layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("rt-contact-bg"), layout, entries })
        };
        let be = |binding: u32, resource| wgpu::BindGroupEntry { binding, resource };
        let trace = [0, 1].map(|p| bg(&self.bgl_trace, &[be(4, T(&cur)), be(5, T(&g[p]))]));
        let temporal = [0, 1].map(|p| bg(&self.bgl_temporal, &[be(0, T(&cur)), be(1, T(&g[p])), be(2, T(&g[1 - p])), be(3, T(&hist[1 - p])), be(4, T(&hist[p]))]));
        // step 1: history -> ping; step 2 (last): ping -> the occlusion target (group 1); its own
        // output binding a scratch it does not write (the history of the other parity is not read).
        let atrous = [0, 1].map(|p| {
            vec![
                bg(&self.bgl_atrous, &[be(0, T(&hist[p])), be(1, T(&g[p])), be(4, T(&ping)), be(7, self.step_bufs[0].as_entire_binding())]),
                bg(&self.bgl_atrous, &[be(0, T(&ping)), be(1, T(&g[p])), be(4, T(&cur)), be(7, self.step_bufs[1].as_entire_binding())]),
            ]
        });
        // the spread: ping (after step 1) -> the sample -> the history not read again -> its own
        let room = self.room.as_ref().zip(room_out.as_ref()).map(|((_, steps), out)| {
            let groups = [0, 1].map(|p| {
                let chain = [(&ping, &cur), (&cur, &hist[1 - p]), (&hist[1 - p], out)];
                [0, 1, 2].map(|k| bg(&self.bgl_atrous, &[be(0, T(chain[k].0)), be(1, T(&g[p])), be(4, T(chain[k].1)), be(7, steps[k].as_entire_binding())]))
            });
            (out.clone(), groups)
        });
        let px = size.0 as u64 * size.1 as u64;
        // cur(8) + g[2](32) + hist[2](16) + ping(8) + gtao(8) = 72 B a half-res texel
        let bytes = px * (8 + 2 * 16 + 2 * 8 + 8 + 8 + if room.is_some() { 8 } else { 0 });
        Targets { size, gtao, trace, temporal, atrous, room, bytes }
    }

    /// Fold the traced near-field occlusion into the occlusion target `encode_ao` wrote this
    /// frame (call right after it, with the scene updated for this frame). Does nothing (and
    /// drops the history) when the target or the scene is not there.
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, scene: &RtScene, look: &crate::look::LookGpu, depth: &wgpu::TextureView) {
        let mut guard = self.state.lock().unwrap();
        let st: &mut State = &mut guard;
        st.stats.frames += 1;
        st.room_made = false;
        let dt = depth.texture();
        let usable = dt.sample_count() == 1 && dt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) && dt.format() == crate::DEPTH_FORMAT;
        let views = look.ao_target_views().filter(|_| usable && scene.live());
        let (Some((ao_view, _)), Some((vp, eye, fwd, _))) = (views, look.current_camera()) else {
            st.made = None;
            return;
        };
        let at = ao_view.texture();
        let size = (at.width(), at.height());
        if at.format() != AO_FORMAT || !at.usage().contains(wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::STORAGE_BINDING) {
            st.made = None;
            return;
        }
        let cfg = self.config;
        if st.targets.as_ref().map(|t| t.size) != Some(size) {
            st.targets = Some(self.make_targets(size));
            st.made = None;
            st.frame_bg = None;
        }
        let t = st.targets.as_ref().unwrap();
        // (`--ao-chain`) the occlusion where the pass before left it; else a copy of the target
        let chained = look.take_ao_chain().0;
        let input = chained.as_ref().unwrap_or(&t.gtao);
        let key = (dt.clone(), at.clone(), input.texture().clone());
        if st.frame_bg.as_ref().is_none_or(|(k, _)| *k != key) {
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt-contact-bg-frame"),
                layout: &self.bgl_frame,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uni_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(input) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&ao_view) },
                ],
            });
            st.frame_bg = Some((key, bg));
        }
        st.frame = st.frame.wrapping_add(1);
        // A cut (a pose switch, a teleport) drops the history: nothing of it reprojects honestly.
        let prev = st.made.filter(|p| crate::camera::history_continues(p.vp, p.eye, vp, eye));
        if prev.is_none() {
            crate::cache_log::history("contact_history", st.made.is_some(), u64::from(size.0) * u64::from(size.1));
        }
        let u = RtCon {
            cam: [eye.x, eye.y, eye.z, (st.frame % (1 << 23)) as f32],
            fwd: [fwd.x, fwd.y, fwd.z, cfg.reach_m],
            prev_vp: prev.map(|p| p.vp.to_cols_array_2d()).unwrap_or([[0.0; 4]; 4]),
            prev_cam: prev.map(|p| p.eye.extend(1.0).to_array()).unwrap_or([0.0; 4]),
            prev_fwd: prev.map(|p| p.fwd.extend(0.0).to_array()).unwrap_or([0.0; 4]),
            params: [cfg.strength, cfg.fade_start_m, cfg.fade_end_m, cfg.max_frames],
            params2: [cfg.rays as f32, cfg.floor, cfg.origin_per_m, cfg.debug as f32],
            size: [size.0, size.1, dt.width(), dt.height()],
        };
        self.queue.write_buffer(&self.uni_buf, 0, bytemuck::bytes_of(&u));
        // the occlusion as `encode_ao` left it, read by the fold while it writes the target
        if chained.is_none() {
            enc.copy_texture_to_texture(at.as_image_copy(), t.gtao.texture().as_image_copy(), wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 });
        }
        let p = (st.frame % 2) as usize;
        {
            let groups = (size.0.div_ceil(8), size.1.div_ceil(8));
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("rt-contact"), timestamp_writes: None });
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &st.frame_bg.as_ref().unwrap().1, &[]);
            pass.set_pipeline(&self.trace);
            pass.set_bind_group(2, &t.trace[p], &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
            pass.set_pipeline(&self.temporal);
            pass.set_bind_group(2, &t.temporal[p], &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
            pass.set_pipeline(&self.atrous);
            for b in &t.atrous[p] {
                pass.set_bind_group(2, b, &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
            // (`--room-contact-shade`) the same near field spread as far as the probes' light
            let share = crate::room_contact_shade::percent();
            if let (Some((spread, steps)), Some((_, room)), true) = (&self.room, &t.room, share > 0) {
                self.queue.write_buffer(&steps[2], 8, &(share as f32 / 100.0).to_le_bytes());
                pass.set_pipeline(spread);
                for b in &room[p] {
                    pass.set_bind_group(2, b, &[]);
                    pass.dispatch_workgroups(groups.0, groups.1, 1);
                }
                st.room_made = true;
            }
        }
        st.made = Some(Cam { vp, eye, fwd });
        st.stats.traced_frames += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(src: &str, label: &str) -> wgpu::naga::Module {
        let m = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        m
    }

    #[test]
    fn the_uniform_matches_its_wgsl_struct() {
        let src = shader_source();
        let m = validate(&src, "rt_contact");
        let (_, ty) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtCon")).expect("RtCon");
        let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else { panic!() };
        assert_eq!(span as usize, std::mem::size_of::<RtCon>());
    }

    #[test]
    fn the_pass_validates_across_feature_variants() {
        for interior_pbr in [false, true] {
            for glass_rt in [false, true] {
                for rt_refine in [false, true] {
                    let f = crate::look::ShaderFeatures {
                        rt_shadows: true,
                        rt_contact: true,
                        rt_reflect: glass_rt,
                        glass_rt,
                        rt_refine,
                        supermarket: interior_pbr,
                        interior_pbr,
                        unified_reflect: glass_rt,
                        ..crate::look::ShaderFeatures::NONE
                    };
                    let src = crate::look::with_shader_features(f, shader_source);
                    let m = validate(&src, &format!("interior_pbr={interior_pbr} glass_rt={glass_rt} rt_refine={rt_refine}"));
                    for ep in ["ct_trace", "ct_temporal", "ct_atrous"] {
                        assert!(m.entry_points.iter().any(|e| e.name == ep), "missing entry point {ep}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_config_stays_inside_the_traced_ranges() {
        let c = RtContactConfig::default();
        assert!(c.fade_start_m < c.fade_end_m);
        assert!(c.fade_end_m <= crate::rt_scene::RT_PROP_RADIUS_M.min(crate::rt_scene::RT_AGENT_RADIUS_M) + 10.0);
        assert!(c.reach_m > 0.5 && c.reach_m <= 4.0, "near field only: the screen-space term keeps the larger scale");
        assert!(c.rays >= 1 && c.rays <= 4);
        assert!(c.floor > 0.0 && c.floor < 0.5);
        assert_eq!(c.debug, 0);
    }

    #[test]
    fn without_the_switch_nothing_is_compiled_in() {
        assert!(!crate::look::ShaderFeatures::NONE.rt_contact && !crate::look::ShaderFeatures::ALL.rt_contact);
        let o = crate::look::LookOptions::default();
        assert!(!o.rt_contact);
        assert!(!crate::look::ShaderFeatures::of(&o, false, false, false).rt_contact);
    }

    /// `--contact-visibility` is off in `NONE`, `ALL` and the default options, and with it off
    /// the pass's source is the file with the switch's blocks cut out by hand: the lines the
    /// pass had before the switch, byte for byte.
    #[test]
    fn contact_visibility_off_is_the_pass_as_it_was() {
        assert!(!crate::look::ShaderFeatures::NONE.contact_visibility && !crate::look::ShaderFeatures::ALL.contact_visibility);
        assert!(!crate::look::ShaderFeatures::of(&crate::look::LookOptions::default(), false, false, false).contact_visibility);
        // 0: outside the switch's blocks, 1: in its on-form (dropped), 2: in its off-form (kept, to its `sf:end`)
        let (mut before, mut state, mut blocks) = (String::new(), 0, 0);
        for line in crate::wgsl!("rt_contact.wgsl").split_inclusive('\n') {
            match (state, line.trim()) {
                (0, "// sf:CONTACT_VISIBILITY+") => state = 1,
                (1, "// sf:CONTACT_VISIBILITY-") => state = 2,
                (2, "// sf:end") => {
                    state = 0;
                    blocks += 1;
                }
                (1, _) => {}
                _ => before.push_str(line),
            }
        }
        assert_eq!((state, blocks), (0, 2), "the ray's weight and the fold, each with both forms");
        assert!(!before.contains("CONTACT_VISIBILITY") && before.contains("occ = occ + x * x;") && before.contains("vec4<f32>(gt.rgb * v, gt.a * v)"));
        let base = crate::look::ShaderFeatures { rt_shadows: true, rt_contact: true, ..crate::look::ShaderFeatures::NONE };
        let off = crate::look::with_shader_features(base, shader_source);
        let was = crate::look::with_shader_features(base, || crate::rt_scene::module_source(&before));
        assert!(off == was, "with the switch off the pass's source changed");
        assert!(!off.contains("contact-visibility") && !off.contains("min(gt.a, v)") && !off.contains("select(0.0, 1.0, t < reach)"));
    }

    /// `--contact-visibility`: each ray hidden or open and the lesser visibility kept, in
    /// place of the weight by distance and the product; the pass validates with it.
    #[test]
    fn contact_visibility_swaps_the_ray_weight_and_the_fold_alone() {
        for glass_rt in [false, true] {
            // (without `rt_contact`: the switch makes the pass on its own)
            let f = crate::look::ShaderFeatures { rt_shadows: true, contact_visibility: true, rt_reflect: glass_rt, glass_rt, unified_reflect: glass_rt, ..crate::look::ShaderFeatures::NONE };
            let on = crate::look::with_shader_features(f, shader_source);
            let m = validate(&on, &format!("contact_visibility glass_rt={glass_rt}"));
            for ep in ["ct_trace", "ct_temporal", "ct_atrous"] {
                assert!(m.entry_points.iter().any(|e| e.name == ep), "missing entry point {ep}");
            }
            assert!(on.contains("occ = occ + select(0.0, 1.0, t < reach);") && !on.contains("occ = occ + x * x;"));
            assert!(on.contains("let a = min(gt.a, v);") && on.contains("vec4<f32>(gt.rgb * (a / max(gt.a, 1e-4)), a)") && !on.contains("vec4<f32>(gt.rgb * v, gt.a * v)"));
        }
    }

    /// The switch's config: the trace as traced over the photographs' reach, the rest the
    /// pass's own; the `--rt-contact` default is untouched.
    #[test]
    fn the_visibility_config_is_the_trace_as_traced() {
        let (c, d) = (RtContactConfig::visibility(), RtContactConfig::default());
        assert_eq!((c.strength, c.floor), (1.0, 0.0), "no exponent, no floor: the share of the sky left");
        assert_eq!(c.reach_m, eo_look::contact::VISIBILITY_REACH_M);
        assert!(c.reach_m > 0.5 && c.reach_m < d.reach_m, "inside the pass's own near field");
        assert_eq!((c.rays, c.max_frames, c.fade_start_m, c.fade_end_m, c.origin_per_m, c.debug), (d.rays, d.max_frames, d.fade_start_m, d.fade_end_m, d.origin_per_m, d.debug));
        assert_eq!((d.reach_m, d.strength, d.floor), (2.0, 1.25, 0.1));
        let on = crate::look::ShaderFeatures { contact_visibility: true, ..crate::look::ShaderFeatures::NONE };
        if ["EO_RT_CONTACT_DEBUG", "EO_RT_CONTACT_RAYS", "EO_RT_CONTACT_STRENGTH", "EO_RT_CONTACT_REACH"].iter().all(|k| std::env::var(k).is_err()) {
            assert_eq!(crate::look::with_shader_features(on, RtContactConfig::from_env), c);
            assert_eq!(crate::look::with_shader_features(crate::look::ShaderFeatures::NONE, RtContactConfig::from_env), d);
        }
    }
}
