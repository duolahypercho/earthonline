//! Per-pixel camera & object motion blur (`--motion-blur` / `--no-motion-blur`).
//!
//! Runs strictly on the non-history post-resolve HDR target, after DoF and
//! before bloom, tone mapping, and `eo-ui` HUD:
//! - Pass 1 (`mb_vel_tile`, 16x16 tiles): reconstruct per-pixel screen velocity
//!   (`mb_vel` for moving agents, unjittered `skyu.vp`/`skyu.prev_vp` camera
//!   motion for static geometry; 180 deg cinema shutter `0.25` each side, clamped to
//!   `MB_MAX_PX = 20 px` at 1080p, zeroed on camera cuts `skyu.taa.y < 0.5`).
//! - Pass 2 (`mb_neighbor_max`): 3x3 tile neighborhood dominant velocity max.
//! - Pass 3 (`mb_blur`): full-res HDR McGuire/Guertin depth-aware symmetric
//!   reconstruction (9-tap `high` / 13-tap `hyper`, IGN-jittered, lossless
//!   `< 0.5 px` static tile early-out, exact `.a` preservation).

use crate::camera::Camera;
use crate::lighting;
use crate::wheel_blur;
use bytemuck::{Pod, Zeroable};
use std::sync::Mutex;

/// Default 180-degree shutter: open for half the frame interval (exposure = angle / 360 / fps).
/// The blur gathers from -v to +v, so v is half the way moved while open, a quarter of the
/// frame's way (McGuire et al. 2012, "A reconstruction filter for plausible motion blur",
/// eq. 1). It was 0.5 here, which smeared over the whole frame: a 360 degree shutter.
pub const DEFAULT_SHUTTER_SCALE: f32 = 0.5 * SHUTTER_OPEN_SHARE;
/// The camera's shutter itself, the share of a frame it is open (180 degrees): what a sensor's
/// light and noise go by (the night grain's ISO), which the blur's half reach above is not.
pub const SHUTTER_OPEN_SHARE: f32 = 0.5;

/// `--film-shutter` (on; `--no-film-shutter`): a clip that keeps only every nth drawn frame opens its shutter for
/// half of a *kept* frame (180 degrees at the written rate), not half of a drawn one (at 60 Hz
/// written at 30 that is 1/60 s in place of 1/120 s). Play keeps every frame, so nothing moves.
///
/// `--true-shutter` (on; `--no-true-shutter`; lab toggle `true_shutter`): the gather (motion_blur.wgsl) samples from -v to +v, and v is already
/// the frame's motion times the shutter, so the drawn blur spans twice the stated shutter: the
/// paving under a moving camera smears into one stretched grain. With it, v is halved and the
/// span is the shutter's own: in play at 60 frames a second a streak half as long as before.
///
/// `--blur-even` (on; `--no-blur-even`; lab toggle `blur_even`): the gather takes about one sample a pixel of blur (at most
/// `MB_EVEN_SIDE` a side), stratified, in place of 9 or 13 in all. With so few, a long blur is
/// a stipple, a thin bright thing a column of dots and a lamp post two lamp posts, and nothing
/// after the pass averages the noise (it runs after the temporal resolve).
pub const SWITCHES: [&str; 6] = ["--film-shutter", "--no-film-shutter", "--true-shutter", "--no-true-shutter", "--blur-even", "--no-blur-even"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// Drawn frames per written frame while a clip records; 1 otherwise.
static DRAWN_PER_WRITTEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

/// (eo-app bench/clip.rs) Called at a clip's start with its step, and with 1 at its end.
pub fn set_drawn_per_written(frames: u32) {
    DRAWN_PER_WRITTEN.store(frames.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// The switch `SWITCHES[i]` / `[i + 1]` as launched: on unless its `--no-` form came last.
fn launched(i: usize) -> bool {
    selected(crate::rt_gi::process_args(), &SWITCHES[i..])
}

fn selected(args: &[String], pair: &[&str]) -> bool {
    crate::facade::last_switch_default(args, pair[0], pair[1], true)
}

pub fn launch_options(args: &[String]) -> impl Iterator<Item = (&'static str, bool)> + '_ {
    SWITCHES.chunks_exact(2).map(|pair| (&pair[0][2..], selected(args, pair)))
}

fn blur_even() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| launched(4));
    crate::lab::toggle_u32("blur_even", u32::from(*ON)) != 0
}

/// (`--blur-even`) The longest half-streak, px at 1080 lines: a 180 degree shutter's own on a fast
/// pan (the 20 px cap cut such a streak short, and the rest showed as a doubled edge).
pub const EVEN_MAX_BLUR_PX: f32 = 64.0;

/// The cap on a pixel's velocity, px at `scale_y` = height / 1080.
pub(crate) fn max_blur(asked: f32, scale_y: f32, even: bool) -> f32 {
    let at_1080 = if even { EVEN_MAX_BLUR_PX } else { asked.clamp(2.0, 48.0) };
    (at_1080 * scale_y).max(2.0)
}

/// The shutter as a share of the drawn frame's interval.
pub fn shutter_scale() -> f32 {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| launched(0));
    static TRUE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| launched(2));
    let half = crate::lab::toggle_u32("true_shutter", u32::from(*TRUE)) != 0;
    scale_for(*ON, DRAWN_PER_WRITTEN.load(std::sync::atomic::Ordering::Relaxed)) * gather_share(half)
}

/// What the shutter scale is times for the gather's half-spread: a half under `--true-shutter`.
fn gather_share(true_shutter: bool) -> f32 {
    if true_shutter { 0.5 } else { 1.0 }
}

fn scale_for(on: bool, drawn_per_written: u32) -> f32 {
    SHUTTER_OPEN_SHARE * if on { drawn_per_written as f32 } else { 1.0 }
}

/// Default maximum blur radius in pixels at 1080p.
pub const DEFAULT_MAX_BLUR_PX: f32 = 20.0;
/// Tap count for `high` quality tier.
pub const TAPS_HIGH: u32 = 9;
/// Tap count for `hyper` quality tier.
pub const TAPS_HYPER: u32 = 13;

/// Runtime parameters for the per-pixel motion blur pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionBlurParams {
    pub enabled: bool,
    /// The blur's half length as a share of the frame's way (`0.25` = 180 deg shutter).
    pub shutter_scale: f32,
    /// Maximum blur radius in full-resolution pixels at 1080p (default `20.0`).
    pub max_blur_px: f32,
    /// Total symmetric sample count (`9` for high, `13` for hyper; odd, clamped `5..=17`).
    pub taps: u32,
}

impl Default for MotionBlurParams {
    fn default() -> Self {
        Self {
            enabled: true,
            shutter_scale: DEFAULT_SHUTTER_SCALE,
            max_blur_px: DEFAULT_MAX_BLUR_PX,
            taps: TAPS_HIGH,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct MotionBlurUniform {
    size: [f32; 4],
    tiles: [f32; 4],
    cfg: [f32; 4],
}

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const TILE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;
const VEL_PACK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;

/// Complete WGSL source for `motion_blur.wgsl` composed after `look_common_source()`.
pub fn shader_source() -> String {
    wheel_blur::source(format!("{}\n{}", crate::look::look_common_source(), crate::look::sf_select(crate::wgsl!("motion_blur.wgsl"))))
}

struct CachedBinds {
    src: wgpu::Texture,
    depth: wgpu::Texture,
    vel: wgpu::Texture,
    look: wgpu::Buffer,
    sky: wgpu::Buffer,
    vel_tile: wgpu::BindGroup,
    blur: wgpu::BindGroup,
}

struct Targets {
    size: (u32, u32),
    tiles: (u32, u32),
    vel_px: wgpu::TextureView,
    _tile_max: wgpu::TextureView,
    neighbor_max: wgpu::TextureView,
    out: wgpu::TextureView,
    neighbor_bg: wgpu::BindGroup,
    binds: Vec<CachedBinds>,
    bytes: u64,
}

/// Self-contained 3-pass compute camera & per-object motion blur pass.
pub struct MotionBlurPass {
    device: wgpu::Device,
    uniform: wgpu::Buffer,
    /// (`--wheel-blur`) the turning wheels in view.
    wheels: Option<wgpu::Buffer>,
    bgl: [wgpu::BindGroupLayout; 3],
    pipes: [wgpu::ComputePipeline; 3],
    targets: Mutex<Option<Targets>>,
    enabled: std::sync::atomic::AtomicBool,
    written: Mutex<Option<(u32, u32)>>,
}

fn tv(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) }
}

/// (`--wheel-blur`) `list` with the wheels' buffer, as the layouts have it.
fn with_wheels<'a>(wheels: &'a Option<wgpu::Buffer>, mut list: Vec<wgpu::BindGroupEntry<'a>>) -> Vec<wgpu::BindGroupEntry<'a>> {
    list.extend(wheels.as_ref().map(|b| wgpu::BindGroupEntry { binding: 11, resource: b.as_entire_binding() }));
    list
}

impl MotionBlurPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let cs = wgpu::ShaderStages::COMPUTE;
        let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let t2f = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let t2u = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Uint, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let depth2 = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let store = |format| wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 };
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };

        // (`--wheel-blur`) binding 11 of the first and the last pass
        let wheeled = |mut list: Vec<wgpu::BindGroupLayoutEntry>| {
            if wheel_blur::enabled() { list.push(e(11, ubuf)); }
            list
        };
        let bgl = [
            // 0: mb_vel_tile
            layout("mb-vel-tile-bgl", &wheeled(vec![e(0, ubuf), e(1, ubuf), e(2, ubuf), e(3, depth2), e(4, t2f), e(5, store(VEL_PACK_FORMAT)), e(6, store(TILE_FORMAT))])),
            // 1: mb_neighbor_max
            layout("mb-neighbor-bgl", &[e(0, ubuf), e(7, t2f), e(6, store(TILE_FORMAT))]),
            // 2: mb_blur
            layout("mb-blur-bgl", &wheeled(vec![e(0, ubuf), e(2, ubuf), e(3, depth2), e(7, t2f), e(8, t2f), e(9, t2u), e(10, store(HDR_FORMAT))])),
        ];

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("motion_blur.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let names = ["mb_vel_tile", "mb_neighbor_max", "mb_blur"];
        let pipes = std::array::from_fn(|i| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(names[i]),
                bind_group_layouts: &[Some(&bgl[i])],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(names[i]),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(names[i]),
                compilation_options: Default::default(),
                cache: None,
            })
        });

        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mb-uniform"),
            size: std::mem::size_of::<MotionBlurUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let wheels = wheel_blur::enabled().then(|| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mb-wheels"),
            size: std::mem::size_of::<wheel_blur::Wheels>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));

        Self {
            device: device.clone(),
            uniform,
            wheels,
            bgl,
            pipes,
            targets: Mutex::new(None),
            enabled: std::sync::atomic::AtomicBool::new(false),
            written: Mutex::new(None),
        }
    }

    /// Bytes of size-dependent GPU textures plus uniform buffer.
    pub fn bytes(&self) -> u64 {
        let tb = self.targets.lock().unwrap().as_ref().map_or(0, |t| t.bytes);
        tb + self.uniform.size() + self.wheels.as_ref().map_or(0, |b| b.size())
    }

    /// (`--wheel-blur`) The wheels the next frame turns; the buffer starts with none.
    pub fn set_wheels(&self, queue: &wgpu::Queue, wheels: &wheel_blur::Wheels) {
        if let Some(b) = &self.wheels {
            queue.write_buffer(b, 0, bytemuck::bytes_of(wheels));
        }
    }

    /// Upload per-frame motion blur parameters before encoding.
    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, out_size: (u32, u32), params: MotionBlurParams) {
        self.enabled.store(params.enabled, std::sync::atomic::Ordering::Relaxed);
        let (w, h) = (out_size.0.max(2), out_size.1.max(2));
        if !params.enabled {
            *self.written.lock().unwrap() = None;
            return;
        }
        let tw = w.div_ceil(16).max(1);
        let th = h.div_ceil(16).max(1);
        let scale_y = h as f32 / 1080.0;
        let max_px = max_blur(params.max_blur_px, scale_y, blur_even());
        let taps = (params.taps.clamp(5, 17) | 1) as f32;
        let u = MotionBlurUniform {
            size: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
            tiles: [tw as f32, th as f32, params.shutter_scale.clamp(0.0, 1.0), max_px],
            cfg: [taps, cam.near.max(0.05), cam.far.max(cam.near + 1.0), if blur_even() { 2.0 } else { 1.0 }],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        *self.written.lock().unwrap() = Some((w, h));
    }

    fn ensure(&self, size: (u32, u32)) {
        let mut g = self.targets.lock().unwrap();
        if g.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let d = &self.device;
        let tiles = (size.0.div_ceil(16).max(1), size.1.div_ceil(16).max(1));
        let tex = |label: &str, s: (u32, u32), format, extra: wgpu::TextureUsages| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: s.0, height: s.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | extra,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let none = wgpu::TextureUsages::empty();
        let vel_px = tex("mb-vel-px", size, VEL_PACK_FORMAT, none);
        let tile_max = tex("mb-tile-max", tiles, TILE_FORMAT, none);
        let neighbor_max = tex("mb-neighbor-max", tiles, TILE_FORMAT, none);
        let out = tex("mb-out", size, HDR_FORMAT, wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT);

        let u0 = wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() };
        let neighbor_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mb-neighbor-bg"),
            layout: &self.bgl[1],
            entries: &[u0, tv(7, &tile_max), tv(6, &neighbor_max)],
        });
        let px = |s: (u32, u32)| s.0 as u64 * s.1 as u64;
        let bytes = px(size) * (4 + 8) + px(tiles) * 8 * 2;
        *g = Some(Targets {
            size,
            tiles,
            vel_px,
            _tile_max: tile_max,
            neighbor_max,
            out,
            neighbor_bg,
            binds: Vec::new(),
            bytes,
        });
    }

    /// Encode the 3-pass motion blur chain onto `src` -> `Some(mb_out)` when active,
    /// or write an empty `Q_MOTION_BLUR` timestamp span and return `None` when disabled.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        vel: &wgpu::TextureView,
        look_buf: &wgpu::Buffer,
        sky_buf: &wgpu::Buffer,
        out_size: (u32, u32),
        lts: lighting::Ts<'_>,
    ) -> Option<wgpu::TextureView> {
        let on = self.enabled.load(std::sync::atomic::Ordering::Relaxed);
        let dt = depth.texture();
        let size = (out_size.0.max(2), out_size.1.max(2));
        if !on || *self.written.lock().unwrap() != Some(size) || dt.sample_count() != 1 || !dt.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING) {
            lighting::empty_span(enc, lts, lighting::Q_MOTION_BLUR, "motion-blur (off)");
            return None;
        }
        self.ensure(size);
        let mut g = self.targets.lock().unwrap();
        let t = g.as_mut().unwrap();
        let st = src.texture();
        let vt = vel.texture();
        let idx = match t.binds.iter().position(|b| &b.src == st && &b.depth == dt && &b.vel == vt && &b.look == look_buf && &b.sky == sky_buf) {
            Some(i) => i,
            None => {
                let d = &self.device;
                let u0 = wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() };
                let vel_tile = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mb-vel-tile-bg"),
                    layout: &self.bgl[0],
                    entries: &with_wheels(&self.wheels, vec![
                        u0.clone(),
                        wgpu::BindGroupEntry { binding: 1, resource: look_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: sky_buf.as_entire_binding() },
                        tv(3, depth),
                        tv(4, vel),
                        tv(5, &t.vel_px),
                        tv(6, &t._tile_max),
                    ]),
                });
                let blur = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mb-blur-bg"),
                    layout: &self.bgl[2],
                    entries: &with_wheels(&self.wheels, vec![
                        u0,
                        wgpu::BindGroupEntry { binding: 2, resource: sky_buf.as_entire_binding() },
                        tv(3, depth),
                        tv(7, &t.neighbor_max),
                        tv(8, src),
                        tv(9, &t.vel_px),
                        tv(10, &t.out),
                    ]),
                });
                if t.binds.len() >= 8 {
                    t.binds.remove(0);
                }
                t.binds.push(CachedBinds {
                    src: st.clone(),
                    depth: dt.clone(),
                    vel: vt.clone(),
                    look: look_buf.clone(),
                    sky: sky_buf.clone(),
                    vel_tile,
                    blur,
                });
                t.binds.len() - 1
            }
        };

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("motion-blur"),
                timestamp_writes: lighting::compute_writes(lts, lighting::Q_MOTION_BLUR),
            });
            pass.set_pipeline(&self.pipes[0]);
            pass.set_bind_group(0, &t.binds[idx].vel_tile, &[]);
            pass.dispatch_workgroups(t.tiles.0, t.tiles.1, 1);

            pass.set_pipeline(&self.pipes[1]);
            pass.set_bind_group(0, &t.neighbor_bg, &[]);
            pass.dispatch_workgroups(t.tiles.0.div_ceil(8), t.tiles.1.div_ceil(8), 1);

            pass.set_pipeline(&self.pipes[2]);
            pass.set_bind_group(0, &t.binds[idx].blur, &[]);
            pass.dispatch_workgroups(t.size.0.div_ceil(8), t.size.1.div_ceil(8), 1);
        }

        Some(t.out.clone())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn motion_blur_shader_validates_and_uniform_matches() {
        let src = shader_source();
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("motion_blur.wgsl: {}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("motion_blur.wgsl validate: {e:?}"));
        let (_, ty) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("MotionBlurUniform")).expect("MotionBlurUniform");
        let naga::TypeInner::Struct { span, .. } = &ty.inner else { panic!("MotionBlurUniform struct") };
        assert_eq!(*span as usize, std::mem::size_of::<MotionBlurUniform>());
        for entry in ["mb_vel_tile", "mb_neighbor_max", "mb_blur"] {
            assert!(module.entry_points.iter().any(|e| e.name == entry), "missing entry {entry}");
        }
    }

    /// The blur's picture of a painted scene: each pixel's speed (`cur_uv - prev_uv`; past 1000 none),
    /// depth (m) and colour, seen by a camera that stands still.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn picture(
        ctx: &crate::GpuContext,
        mb: &MotionBlurPass,
        cam: &Camera,
        size: (u32, u32),
        dt: f32,
        params: MotionBlurParams,
        vel_fn: &dyn Fn(u32, u32) -> (f32, f32),
        depth_fn: &dyn Fn(u32, u32) -> f32,
        col_fn: &dyn Fn(u32, u32) -> [f32; 4],
    ) -> Vec<[f32; 4]> {
        let d = &ctx.device;
        let q = &ctx.queue;
        let (w, h) = size;
        let rev_z = |z_m: f32| -> f32 { cam.near / (cam.far - cam.near) * (cam.far / z_m - 1.0) };

        let look_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mb-test-look"),
            size: crate::look::LOOK_UNIFORM_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Write identity inv_view_proj into look_buf (Look.inv_view_proj offset is not needed for static vp == prev_vp,
        // wait: write valid vp == prev_vp + taa.y = 10.0 into SkyUniform buffer).
        let sky_bytes_len = std::mem::size_of::<crate::sky::SkyUniform>();
        let mut sky_words = vec![0f32; sky_bytes_len / 4];
        let vp = cam.view_proj().to_cols_array();
        // SkyUniform: vp at [0..16], prev_vp at [16..32], eye at [32..36], prev_eye [36..40], jitter [40..44], taa [44..48]
        sky_words[0..16].copy_from_slice(&vp);
        sky_words[16..32].copy_from_slice(&vp);
        sky_words[44..48].copy_from_slice(&[1.0, 10.0, 0.1, dt]);
        let sky_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mb-test-sky"),
            size: sky_bytes_len as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        q.write_buffer(&sky_buf, 0, bytemuck::cast_slice(&sky_words));

        let depth_copy_shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mb-test-depth-blit"),
            source: wgpu::ShaderSource::Wgsl(
                "@group(0) @binding(0) var src_d: texture_2d<f32>;\n\
                 @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {\n\
                   let x = f32(i32(i & 1u) * 4 - 1); let y = f32(i32(i >> 1u) * 4 - 1);\n\
                   return vec4<f32>(x, y, 0.0, 1.0);\n\
                 }\n\
                 @fragment fn fs(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {\n\
                   return textureLoad(src_d, vec2<i32>(p.xy), 0).r;\n\
                 }\n"
                    .into(),
            ),
        });
        let depth_copy_pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mb-test-depth-pipe"),
            layout: None,
            vertex: wgpu::VertexState { module: &depth_copy_shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &depth_copy_shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[] }),
            multiview_mask: None,
            cache: None,
        });
        let f16 = crate::ambient_bake::f16_bits;
        let src_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("mb-test-src"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let depth_stage = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("mb-test-depth-stage"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let depth_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("mb-test-depth"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let vel_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("mb-test-vel"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut src_b = Vec::with_capacity((w * h * 8) as usize);
        let mut depth_b = Vec::with_capacity((w * h * 4) as usize);
        let mut vel_b = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                for c in col_fn(x, y) {
                    src_b.extend_from_slice(&f16(c).to_le_bytes());
                }
                depth_b.extend_from_slice(&rev_z(depth_fn(x, y)).to_le_bytes());
                let (vx, vy) = vel_fn(x, y);
                vel_b.extend_from_slice(&f16(vx).to_le_bytes());
                vel_b.extend_from_slice(&f16(vy).to_le_bytes());
            }
        }
        q.write_texture(src_tex.as_image_copy(), &src_b, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 8), rows_per_image: Some(h) }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
        q.write_texture(depth_stage.as_image_copy(), &depth_b, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
        q.write_texture(vel_tex.as_image_copy(), &vel_b, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });

        mb.update(q, cam, (w, h), params);
        let depth_stage_v = depth_stage.create_view(&Default::default());
        let depth_v = depth_tex.create_view(&Default::default());
        let depth_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mb-test-depth-bg"),
            layout: &depth_copy_pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&depth_stage_v) }],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mb-test-depth-blit"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_v,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&depth_copy_pipe);
            rp.set_bind_group(0, &depth_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        let out_v = mb.encode(&mut enc, &src_tex.create_view(&Default::default()), &depth_v, &vel_tex.create_view(&Default::default()), &look_buf, &sky_buf, (w, h), None).expect("mb output");
        assert!(out_v.texture().usage().contains(wgpu::TextureUsages::RENDER_ATTACHMENT), "mb-out must support RENDER_ATTACHMENT for downstream overlays");
        let row = (w * 8).div_ceil(256) * 256;
        let read = d.create_buffer(&wgpu::BufferDescriptor { label: Some("mb-test-read"), size: (row * h) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        enc.copy_texture_to_buffer(out_v.texture().as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &read, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
        q.submit([enc.finish()]);
        let raw = crate::read_mapped(ctx, &read).unwrap();
        let f16_to_f32 = |bits: u16| -> f32 {
            let s = ((bits >> 15) & 1) as u32;
            let e = ((bits >> 10) & 0x1f) as i32;
            let m = (bits & 0x3ff) as u32;
            let val = if e == 0 { (m as f32) * 2f32.powi(-24) } else { (1.0 + m as f32 / 1024.0) * 2f32.powi(e - 15) };
            if s != 0 { -val } else { val }
        };
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            let slice = &raw[y * row as usize..y * row as usize + (w * 8) as usize];
            for chunk in slice.chunks_exact(8) {
                let u = |o| u16::from_le_bytes([chunk[o], chunk[o + 1]]);
                out.push([f16_to_f32(u(0)), f16_to_f32(u(2)), f16_to_f32(u(4)), f16_to_f32(u(6))]);
            }
        }
        out
    }

    /// GPU test:
    /// 1. Static camera + static scene (`VEL_NONE`) produces exact 0-delta output and preserves `.a`.
    /// 2. Moving object (`vel > 0`) blurs cleanly over static pavement behind it, while a static
    ///    foreground pole in front of the moving object stays sharp with zero background bleed.
    #[test]
    fn the_film_shutter_spans_half_a_written_frame() {
        assert!(accepts("--film-shutter") && accepts("--no-film-shutter") && !accepts("--shutter"));
        assert_eq!(scale_for(false, 2), SHUTTER_OPEN_SHARE);
        assert_eq!(scale_for(true, 1), SHUTTER_OPEN_SHARE);
        // 60 Hz drawn, 30 written: open for one whole drawn frame, 1/60 s
        assert_eq!(scale_for(true, 2), 1.0);
        // the gather spans 2 x shutter x motion: halved, the span is the shutter's own
        assert_eq!(scale_for(false, 2) * gather_share(true), DEFAULT_SHUTTER_SCALE);
        assert_eq!(2.0 * DEFAULT_SHUTTER_SCALE, SHUTTER_OPEN_SHARE);
        assert_eq!(gather_share(false), 1.0);
        assert!(accepts("--true-shutter") && accepts("--no-true-shutter"));
        assert!(accepts("--blur-even") && accepts("--no-blur-even"));
    }

    /// `--blur-even`'s gather on a synthetic velocity field, as motion_blur.wgsl's `mb_even` weighs
    /// it (the CPU's twin; one depth throughout): ground moving along x keeps a bright pixel above
    /// it out, a patch moving another way does not smear it, a still pixel stays as it is, and the
    /// cap lets a fast pan's streak through.
    #[test]
    fn the_even_gather_streaks_one_way() {
        type V = (f32, f32);
        let along = |v: V, o: V| {
            let n = (v.0.hypot(v.1)) * (o.0.hypot(o.1));
            if n < 1e-6 {
                return 0.0;
            }
            let t = (((v.0 * o.0 + v.1 * o.1).abs() / n - 0.707) / (0.95 - 0.707)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let cone = |d: f32, s: f32| if s < 0.5 { 0.0 } else { (1.0 - d / s).clamp(0.0, 1.0) };
        let cyl = |d: f32, s: f32| {
            if s < 0.5 {
                return 0.0;
            }
            let t = ((d - 0.95 * s) / (0.1 * s)).clamp(0.0, 1.0);
            1.0 - t * t * (3.0 - 2.0 * t)
        };
        let soft = |a: f32, b: f32| (1.0 - (a - b) / (0.06 * a.min(b)).max(0.15)).clamp(0.0, 1.0);
        let gather = |p: (i32, i32), vel: &dyn Fn(i32, i32) -> V, col: &dyn Fn(i32, i32) -> f32, tile: V, z: &dyn Fn(i32, i32) -> f32| {
            let c = vel(p.0, p.1);
            let (cs, ts) = (c.0.hypot(c.1), tile.0.hypot(tile.1));
            let n = (ts.max(cs).ceil() as i32).clamp(4, 48);
            let apart = cs >= 0.5 && ((c.0 * tile.0 + c.1 * tile.1).abs() < 0.97 * cs * ts || cs < 0.7 * ts);
            let dirs: &[(V, bool)] = if apart { &[(tile, false), (c, true)] } else { &[(tile, true)] };
            let mut w = (n * dirs.len() as i32) as f32 * 0.5 / cs.max(1.0);
            let mut acc = col(p.0, p.1) * w;
            for i in 0..n {
                let frac = (i as f32 + 0.5) / n as f32;
                for &(v, own) in dirs {
                    for side in [-1.0, 1.0] {
                        let q = (p.0 + (v.0 * frac * side).round() as i32, p.1 + (v.1 * frac * side).round() as i32);
                        let o = ((q.0 - p.0) as f32, (q.1 - p.1) as f32);
                        let d = o.0.hypot(o.1);
                        if d < 0.5 {
                            continue;
                        }
                        let y = vel(q.0, q.1);
                        let ys = y.0.hypot(y.1);
                        let (zx, zy) = (z(p.0, p.1), z(q.0, q.1));
                        let a = soft(zy, zx) * cone(d, ys) * along(y, o) + if own { soft(zx, zy) * cone(d, cs) + 2.0 * cyl(d, ys) * cyl(d, cs) * along(y, o) } else { 0.0 };
                        acc += col(q.0, q.1) * a;
                        w += a;
                    }
                }
            }
            acc / w
        };
        let ground = |_: i32, y: i32| if y < -2 { (6.0, 6.0) } else { (10.0, 0.0) };
        // bright above the ground pixel, where only a patch moving diagonally (the tile's largest) lies
        let above = |_: i32, y: i32| if y < -2 { 1.0 } else { 0.0 };
        let flat = |_: i32, _: i32| 8.0;
        assert!(gather((0, 0), &ground, &above, (12.0, 12.0), &flat) < 0.02, "no sideways smear");
        // the ground's own streak: a bright column 6 px along x comes in
        let column = |x: i32, _: i32| if x == 6 { 1.0 } else { 0.0 };
        assert!(gather((0, 0), &ground, &column, (10.0, 0.0), &flat) > 0.02, "streaks along its motion");
        // what the lens follows is still: nothing of the streaking ground behind it comes over it
        let followed = |x: i32, _: i32| if x.abs() < 3 { (0.0, 0.0) } else { (10.0, 0.0) };
        let lit = |x: i32, _: i32| if x.abs() < 3 { 0.0 } else { 1.0 };
        // (it stands 1 m before that ground)
        let near = |x: i32, _: i32| if x.abs() < 3 { 4.0 } else { 5.0 };
        let kept = gather((0, 0), &followed, &lit, (10.0, 0.0), &near);
        assert!(kept < 0.01, "the followed thing keeps its own light: {kept}");
        // a fast pan at 1280x536: 29 px of half-streak goes through, where 20 px at 1080 cut it at 10
        assert!(max_blur(20.0, 536.0 / 1080.0, true) > 29.0 && max_blur(20.0, 536.0 / 1080.0, false) < 10.0);
    }

    /// The pass with `--blur-even`'s gather is valid WGSL (no device needed).
    #[test]
    fn the_motion_blur_source_is_valid() {
        let src = shader_source();
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap();
    }

    #[test]
    fn motion_blur_static_zero_delta_and_foreground_depth_protection() {
        let opts = crate::GpuOptions::default();
        let Ok(ctx) = crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) else {
            return;
        };
        let (w, h) = (128u32, 270u32);
        let cam = Camera::new(glam::Vec3::ZERO, 0.0, 0.0, w as f32 / h as f32);
        let mb = MotionBlurPass::new(&ctx.device);
        let params = MotionBlurParams { enabled: true, shutter_scale: 0.5, max_blur_px: 48.0, taps: TAPS_HIGH };
        let run_pass = |vel_fn: &dyn Fn(u32, u32) -> (f32, f32), depth_fn: &dyn Fn(u32, u32) -> f32, col_fn: &dyn Fn(u32, u32) -> [f32; 4]| {
            picture(&ctx, &mb, &cam, (w, h), 1.0 / 60.0, params, vel_fn, depth_fn, col_fn)
        };

        // 1. Static camera + static scene (`VEL_NONE`): exact 0-delta!
        let checkerboard = |x: u32, y: u32| if (x + y) & 1 == 0 { [1.0, 0.25, 0.5, 17.5] } else { [0.125, 0.75, 0.25, 31.0] };
        let still = run_pass(&|_, _| (65000.0, 65000.0), &|_, _| 15.0, &checkerboard);
        for y in 0..h {
            for x in 0..w {
                let want = checkerboard(x, y);
                let got = still[(y * w + x) as usize];
                for c in 0..4 {
                    assert!((got[c] - want[c]).abs() < 1e-3, "static pixel ({x},{y}) ch {c}: {got:?} vs {want:?}");
                }
            }
        }

        // 2. Moving red bus at z = 10 m (x in 32..64, moving right at +16 px -> vel_uv.x = 32/128 = 0.25, shutter 0.5 -> +16 px),
        //    static green pavement behind at z = 15 m (x >= 64), and a static blue foreground pole at z = 2.5 m (x in 44..52).
        let dyn_out = run_pass(
            &|x, _| if (32..64).contains(&x) && !(44..52).contains(&x) { (0.25, 0.0) } else { (65000.0, 65000.0) },
            &|x, _| if (44..52).contains(&x) { 2.5 } else if (32..64).contains(&x) { 10.0 } else { 15.0 },
            &|x, _| if (44..52).contains(&x) { [0.0, 0.0, 1.0, 4.5] } else if (32..64).contains(&x) { [1.0, 0.0, 0.0, 12.0] } else { [0.0, 1.0, 0.0, 17.0] },
        );
        let mid_y = (h / 2) as usize;
        // Pavement right of the moving bus (x = 65) receives red blur from the moving bus!
        let pave_next = dyn_out[mid_y * w as usize + 65];
        assert!(pave_next[0] > 0.05 && pave_next[1] > 0.1, "moving bus must blur over static pavement: {pave_next:?}");
        assert!((pave_next[3] - 17.0).abs() < 0.2, "pavement alpha preserved: {pave_next:?}");
        // Static foreground blue pole (x = 48) stays 100% crisp blue with ZERO red bus bleed!
        let pole_mid = dyn_out[mid_y * w as usize + 48];
        assert!(pole_mid[2] > 0.99 && pole_mid[0] < 0.01, "static foreground pole must have zero moving-bg bleed: {pole_mid:?}");
        assert!((pole_mid[3] - 4.5).abs() < 0.2, "pole alpha preserved: {pole_mid:?}");
    }
}
