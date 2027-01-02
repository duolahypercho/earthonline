//! Fog lit by the local lights (`LightingOptions::lit_fog`: 1 coarse, 2
//! fine): a froxel volume filled between the sky's volume and its resolve
//! (the `mid` hook of `SkyGpu::encode_after`), composited by the resolve
//! (sky_resolve.wgsl `rs_lit_fog`, bindings 10 and 11).
//!
//! The volume is aligned with the light clusters' view frustum: the screen
//! split into `dims[0]` x `dims[1]` columns and the clusters' 0.5-300 m of
//! view depth into `dims[2]` log-spaced slices (`slice_depth`), so each
//! froxel lies in one light cluster and reads its list. Two compute passes
//! in one timed pass (`lighting::Q_LIT_FOG`), lit_fog.wgsl:
//!
//! 1. `lf_inject`: per froxel, the fog's extinction from the volume's own fog
//!    (the marine layer, the weather's veil, a continuous low deck, the haze,
//!    rain: `vol_main`'s densities at the froxel), the light each clustered
//!    lamp and headlamp sends toward the eye from it through the droplets'
//!    forward lobe (eo-sky `lit_fog`: Henyey-Greenstein g 0.9, Narasimhan and
//!    Nayar 2003, its spread with the optical depth), at a depth jittered
//!    through the slice; blended with the last frame's froxel at the same
//!    world point with a weight of `NEW_WEIGHT` for the new frame (the
//!    volume's is 0.12), more as the eye moves and the point's direction to it
//!    turns (`TURN_HALF_RAD`), and the history held within `CLAMP` of the new
//!    value, so a moving headlamp's beam does not smear.
//! 2. `lf_integrate`: per column, front to back, the in-scatter and the
//!    transmittance to each slice's far face.
//!
//! The sun is not here: the volume carries it (its shafts, the marine
//! layer's key). The resolve adds the integrated light at each pixel's view
//! depth on top of the volume's result, which already applies this fog's
//! extinction to the scene. Transparent glass is drawn before the volume, so
//! the lit fog is added in front of it as the volume is.
//!
//! Light shadows (lighting, `--light-shadows`, `--headlight-shadows`;
//! light_shadow.rs): `lf_light_visibility` in lit_fog.wgsl multiplies a light
//! with a shadow map (its record's spare word, the tile + 1) by its
//! visibility from the froxel's point, read from the look's light shadow atlas
//! and table (group 1 bindings 17 and 18, bound here at 14 and 15 with the
//! look's comparison sampler at 16; their stand-ins while the option is off,
//! when no record names a tile). A lamp behind a building lights no fog in
//! front of it; shafts of lit fog stand between a tree's shadows.
//!
//! By day (no local light lit), with the sky chain off, or with the option
//! off, nothing is drawn and the slot is an empty span; the resolve reads its
//! stand-ins and adds nothing. Resources are made on first use at a level.

use crate::lighting::{self, Ts};
use crate::look::LookGpu;
use std::sync::Mutex;

/// Froxels (columns across, rows down, slices) at levels 1 (coarse) and 2 (fine).
pub const LEVELS: [[u32; 3]; 2] = [[160, 90, 64], [240, 135, 96]];
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The new frame's weight in the temporal blend (the volume's is 0.12): a
/// headlamp's beam moving across the froxels lags by (1 - w) / w ~ 2 frames.
pub const NEW_WEIGHT: f32 = 0.35;
/// The history is held within this factor of the new frame's light (a froxel
/// a beam has left keeps nothing of it; the depth jitter's spread averages).
pub const CLAMP: f32 = 2.0;
/// The turn (rad) of a froxel's direction to the eye since the last frame at
/// which the new frame takes half the blend: the droplets' forward lobe is
/// about (1 - g) = 0.1 rad wide and falls by tens of percent over a few
/// hundredths of it, so a history kept over frames of a moving eye leaves the
/// glow leaning toward where the eye was (measured: an eye walking past a lamp
/// at 6 m/s, the glow's side toward its old place 25 % too bright). INFERRED,
/// tuned with the test `a_moving_camera_keeps_the_glow_where_it_stands`.
pub const TURN_HALF_RAD: f32 = 0.0025;
/// The history's floor over a dark froxel (radiance units): below the
/// display's least step at night exposure.
pub const CLAMP_FLOOR: f32 = 1e-6;
/// The nearest a light is held to (m): a luminaire's head is not a point
/// (the sprites' lens is 0.16 m across; sky_fx.wgsl `FX_LENS_M`).
pub const MIN_DIST_M: f32 = 0.25;
/// Rain's cells at their mean: sky_volume.wgsl (E)'s 0.1 + 2.1 cell^2 over
/// the sheet's cells (cell^2 ~ 0.24 on average).
pub const RAIN_MEAN: f32 = 0.6;
/// sky_clouds.wgsl's `CL_DENSITY` and `CL_BASE_TILE` (the deck's density
/// scale and its base noise's tile, m), sky_lights.wgsl's
/// `LT_JS_SOURCE_LIFT_MH`, and sky_volume.wgsl's cinematic haze constants;
/// checked equal by a unit test.
const CL_DENSITY: f32 = 2.6;
const CL_BASE_TILE: f32 = 1600.0;
const JS_SOURCE_LIFT_MH: f32 = 0.57;
const CINE_HAZE_H_M: f32 = 600.0;
const CINE_HAZE_DEAD_M: f32 = 20.0;
const CINE_GOLDEN_GAIN: f32 = 0.4;
/// The state word before the first integration: no frame matches it.
const STATE_UNSET: u32 = 0xffff_fff0;

/// Froxels at a level (1 or 2), None for 0.
pub fn dims(level: u8) -> Option<[u32; 3]> {
    match level {
        0 => None,
        1 => Some(LEVELS[0]),
        _ => Some(LEVELS[1]),
    }
}

/// GPU bytes at a level: two froxel volumes (this frame's and the history)
/// and the integrated one, Rgba16Float, and the state word.
pub fn bytes_for(level: u8) -> u64 {
    dims(level).map(|d| d[0] as u64 * d[1] as u64 * d[2] as u64 * 8 * 3 + 16).unwrap_or(0)
}

/// The view depth (m) of slice coordinate `s` of `slices`: log-spaced from
/// the clusters' near to their far (lit_fog.wgsl `lf_depth`).
pub fn slice_depth(s: f32, slices: u32) -> f32 {
    let (n, f) = (crate::sky::CLUSTER_NEAR_M, crate::sky::CLUSTER_FAR_M);
    n * (f / n).powf(s / slices as f32)
}

/// The slice coordinate (0..1 of the volume) of a view depth (the resolve's lookup).
pub fn depth_slice(vz: f32) -> f32 {
    let (n, f) = (crate::sky::CLUSTER_NEAR_M, crate::sky::CLUSTER_FAR_M);
    ((vz.max(n) / n).ln() / (f / n).ln()).clamp(0.0, 1.0)
}

/// The constants lit_fog.wgsl is compiled with.
pub fn wgsl() -> String {
    format!(
        "{}\n// generated by lit_fog.rs\nconst LF_NEW_WEIGHT: f32 = {:.6};\nconst LF_CLAMP: f32 = {:.6};\nconst LF_CLAMP_FLOOR: f32 = {:e};\nconst LF_TURN_HALF_RAD: f32 = {:.6};\nconst LF_MIN_DIST_M: f32 = {:.6};\nconst LF_RAIN_MEAN: f32 = {:.6};\nconst LF_CL_DENSITY: f32 = {:.6};\nconst LF_CL_BASE_TILE: f32 = {:.6};\nconst LF_JS_SOURCE_LIFT_MH: f32 = {:.6};\nconst LF_CINE_HAZE_H_M: f32 = {:.6};\nconst LF_CINE_HAZE_DEAD_M: f32 = {:.6};\nconst LF_CINE_GOLDEN_GAIN: f32 = {:.6};\nconst LF_CLUSTER_CAP: u32 = {}u;\nconst LF_STREAK_CAP: u32 = {}u;\nconst LF_BOUNCE_KIND: u32 = {}u;\nconst LF_SHOP_KIND: u32 = {}u;\nconst LF_NEON_KIND: u32 = {}u;\n",
        eo_sky::lit_fog::wgsl(),
        NEW_WEIGHT,
        CLAMP,
        CLAMP_FLOOR,
        TURN_HALF_RAD,
        MIN_DIST_M,
        RAIN_MEAN,
        CL_DENSITY,
        CL_BASE_TILE,
        JS_SOURCE_LIFT_MH,
        CINE_HAZE_H_M,
        CINE_HAZE_DEAD_M,
        CINE_GOLDEN_GAIN,
        crate::sky::CLUSTER_CAP,
        crate::sky::STREAK_CAP,
        crate::sky::BOUNCE_LIGHT_KIND,
        crate::shop_lights::SHOP_LIGHT_KIND,
        crate::shop_lights::NEON_LIGHT_KIND,
    )
}

/// The passes' WGSL (look_common, the constants, lit_fog.wgsl, and the
/// light shadows' lookup with the names it reads on this group).
pub fn shader_source() -> String {
    format!(
        "{}\n{}\n{}\n{}\n// (lighting) the light shadow atlas, its table and the comparison sampler (light_shadow_use.wgsl)\n@group(0) @binding(14) var lx_light_shadow_atlas: texture_depth_2d_array;\n@group(0) @binding(15) var<storage, read> lx_light_shadow_table: array<vec4<f32>>;\n@group(0) @binding(16) var lk_shadow_cmp: sampler_comparison;\n{}",
        crate::look::look_common_source(),
        crate::interior_volumes::WGSL,
        wgsl(),
        // (`--true-lamp-air`, lamp_air.rs) only with the switch or in the lab
        crate::lumen_haze::fog(crate::lamp_beams::splice(crate::lamp_air::patch(crate::wgsl!("lit_fog.wgsl"), crate::lamp_air::compiled()).into_owned())),
        crate::light_shadow::use_wgsl(true)
    )
}

/// What the lit fog did, for the logs and the bench.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LitFogStats {
    /// The level the volume is made at (0: none).
    pub level: u8,
    pub dims: [u32; 3],
    pub bytes: u64,
    /// Frames the passes ran, and frames they were skipped with the option on
    /// (no local light lit, or the sky chain off).
    pub frames: u64,
    pub skipped: u64,
    /// Submission of the clustered local-light input, independent of sun or traced haze.
    pub(crate) local_lights: Option<Result<(), &'static str>>,
    pub(crate) haze: crate::lumen_haze::Activity,
}

struct Fog {
    level: u8,
    dims: [u32; 3],
    inject_pipe: wgpu::ComputePipeline,
    integrate_pipe: wgpu::ComputePipeline,
    /// [p]: inject writes froxels p and reads p ^ 1 (the history); integrate reads p.
    inject_bg: [wgpu::BindGroup; 2],
    integrate_bg: [wgpu::BindGroup; 2],
    integ_view: wgpu::TextureView,
    state: wgpu::Buffer,
    parity: usize,
    integ: wgpu::Texture,
    _textures: Vec<wgpu::Texture>,
    /// (lighting) what the inject groups were made with: the froxels, the
    /// layout, and the light/sun/far shadow bindings (rebuilt when any changes).
    froxel_views: [wgpu::TextureView; 2],
    inject_bgl: wgpu::BindGroupLayout,
    shadows: (wgpu::TextureView, wgpu::Buffer, wgpu::TextureView, wgpu::TextureView),
    /// (`--lumen-haze`) the traced light the haze takes, None without the switch.
    haze: Option<crate::lumen_haze::Haze>,
    /// (`--lumen-haze`) the march of the sun's near light, its image in `state`.
    beams: Option<crate::lumen_haze::beams::Beams>,
}

impl Fog {
    fn new(device: &wgpu::Device, look: &LookGpu, level: u8, half: [u32; 2]) -> Self {
        let d = device;
        let dims = dims(level).expect("a level");
        let sky = &look.sky;
        let tex3 = |label: &str, copy: bool| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: dims[0], height: dims[1], depth_or_array_layers: dims[2] },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | if copy { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() },
                view_formats: &[],
            })
        };
        let froxels = [tex3("lit-fog-froxels-0", false), tex3("lit-fog-froxels-1", false)];
        // (copied out by `integrated_bytes`, tests and diagnostics)
        let integ = tex3("lit-fog-integrated", true);
        let fv: [wgpu::TextureView; 2] = std::array::from_fn(|i| froxels[i].create_view(&Default::default()));
        let integ_view = integ.create_view(&Default::default());
        let beams_on = crate::lumen_haze::launched();
        let size = if beams_on { crate::lumen_haze::beams::state_bytes(half) } else { 16 };
        let state = d.create_buffer(&wgpu::BufferDescriptor { label: Some("lit-fog-state"), size, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: true });
        if let Ok(mut m) = state.slice(..16).get_mapped_range_mut() {
            m.copy_from_slice(bytemuck::cast_slice(&[STATE_UNSET, if beams_on { STATE_UNSET } else { 0 }, 0, 0]));
        }
        state.unmap();
        let cs = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let sbuf = |read_only| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let tex = |dim, filterable| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: dim, multisampled: false };
        let samp = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let store = wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: FORMAT, view_dimension: wgpu::TextureViewDimension::D3 };
        let (d2, d3) = (wgpu::TextureViewDimension::D2, wgpu::TextureViewDimension::D3);
        let haze = crate::lumen_haze::launched().then(|| crate::lumen_haze::Haze::new(d, &sky.uniform, dims));
        let mut inject_entries = vec![
            entry(0, ubuf),
            entry(1, ubuf),
            entry(2, sbuf(true)),
            entry(3, sbuf(true)),
            entry(4, tex(d2, true)),
            entry(5, tex(d3, true)),
            entry(6, tex(d3, true)),
            entry(7, samp),
            entry(8, tex(d3, true)),
            entry(9, samp),
            entry(10, store),
            entry(11, sbuf(false)),
            // (lighting) the light shadow atlas, its table, the comparison sampler
            entry(14, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }),
            entry(15, sbuf(true)),
            entry(16, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
            // (`--god-rays`) cascaded sun shadows, far sun shadow rings, and cloud shadow map
            entry(17, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }),
            entry(18, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }),
            entry(19, tex(d2, true)),
            entry(27, sbuf(true)),
        ];
        let mut integrate_entries = vec![entry(1, ubuf), entry(11, sbuf(false)), entry(12, tex(d3, false)), entry(13, store)];
        if haze.is_some() {
            inject_entries.extend([entry(20, ubuf), entry(21, tex(d3, true))]);
            integrate_entries.push(entry(20, ubuf));
        }
        if look.lamp_receivers.is_some() {
            inject_entries.push(entry(crate::light_samples::lamp_receivers::FOG_BINDING, sbuf(false)));
        }
        let inject_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("lit-fog-inject-bgl"), entries: &inject_entries });
        let integrate_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("lit-fog-integrate-bgl"), entries: &integrate_entries });
        let source = crate::light_samples::lamp_receivers::fog(shader_source(), look.lamp_receivers.is_some());
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("lit_fog.wgsl"), source: wgpu::ShaderSource::Wgsl(source.into()) });
        let pipe = |label: &str, bgl: &wgpu::BindGroupLayout, entry_point: &str| {
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(bgl)], immediate_size: 0 });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(&layout), module: &module, entry_point: Some(entry_point), compilation_options: Default::default(), cache: None })
        };
        let inject_pipe = pipe("lit-fog-inject", &inject_bgl, "lf_inject");
        let integrate_pipe = pipe("lit-fog-integrate", &integrate_bgl, "lf_integrate");
        let beams = beams_on.then(|| crate::lumen_haze::beams::Beams::new(d, &module, half));
        let res = |binding, r| wgpu::BindGroupEntry { binding, resource: r };
        let lb = look.lighting_bindings();
        let shadows = (lb.light_shadow_atlas.clone(), lb.light_shadow_table.clone(), lb.far_shadow_map.clone(), look.shadow_array.clone());
        let inject_bg = inject_groups(d, look, &inject_bgl, &fv, &state, &shadows, haze.as_ref());
        let integrate_bg = std::array::from_fn(|p: usize| {
            let mut entries = vec![
            res(1, sky.uniform.as_entire_binding()),
            res(11, state.as_entire_binding()),
            res(12, wgpu::BindingResource::TextureView(&fv[p])),
            res(13, wgpu::BindingResource::TextureView(&integ_view)),
            ];
            entries.extend(haze.as_ref().map(|h| res(20, h.params.as_entire_binding())));
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("lit-fog-integrate-bg"), layout: &integrate_bgl, entries: &entries })
        });
        crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 4);
        let [a, b] = froxels;
        Self { level, dims, inject_pipe, integrate_pipe, inject_bg, integrate_bg, integ_view, state, parity: 0, integ, _textures: vec![a, b], froxel_views: fv, inject_bgl, shadows, haze, beams }
    }
}

/// The inject pass's groups by parity: [p] writes froxels p and reads p ^ 1
/// (the history); `shadows` holds the light shadow atlas, light shadow table,
/// far sun shadow rings, and cascaded sun shadow array.
fn inject_groups(
    d: &wgpu::Device,
    look: &LookGpu,
    layout: &wgpu::BindGroupLayout,
    fv: &[wgpu::TextureView; 2],
    state: &wgpu::Buffer,
    shadows: &(wgpu::TextureView, wgpu::Buffer, wgpu::TextureView, wgpu::TextureView),
    haze: Option<&crate::lumen_haze::Haze>,
) -> [wgpu::BindGroup; 2] {
    let sky = &look.sky;
    let res = |binding, r| wgpu::BindGroupEntry { binding, resource: r };
    std::array::from_fn(|p: usize| {
        let mut entries = vec![
            res(0, look.look_buffer().as_entire_binding()),
            res(1, sky.uniform.as_entire_binding()),
            res(2, sky.frame_lights.as_entire_binding()),
            res(3, sky.clusters.as_entire_binding()),
            res(4, wgpu::BindingResource::TextureView(&sky.sheet_view)),
            res(5, wgpu::BindingResource::TextureView(&sky.noise_view)),
            res(6, wgpu::BindingResource::TextureView(&sky.clouds.base_view)),
            res(7, wgpu::BindingResource::Sampler(&sky.rep)),
            res(8, wgpu::BindingResource::TextureView(&fv[p ^ 1])),
            res(9, wgpu::BindingResource::Sampler(sky.linear_sampler())),
            res(10, wgpu::BindingResource::TextureView(&fv[p])),
            res(11, state.as_entire_binding()),
            res(14, wgpu::BindingResource::TextureView(&shadows.0)),
            res(15, shadows.1.as_entire_binding()),
            res(16, wgpu::BindingResource::Sampler(&look.cmp_sampler)),
            res(17, wgpu::BindingResource::TextureView(&shadows.3)),
            res(18, wgpu::BindingResource::TextureView(&shadows.2)),
            res(19, wgpu::BindingResource::TextureView(&sky.clouds.shadow_view)),
            res(27, look.interior_volumes_buffer().as_entire_binding()),
        ];
        if let Some(buffer) = &look.lamp_receivers {
            entries.push(res(crate::light_samples::lamp_receivers::FOG_BINDING, buffer.as_entire_binding()));
        }
        if let Some(h) = haze {
            entries.extend([res(20, h.params.as_entire_binding()), res(21, wgpu::BindingResource::TextureView(&h.view))]);
        }
        d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("lit-fog-inject-bg"), layout, entries: &entries })
    })
}

pub struct LitFogGpu {
    device: wgpu::Device,
    fog: Mutex<Option<Fog>>,
    stats: Mutex<LitFogStats>,
}

impl LitFogGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        Self { device: device.clone(), fog: Mutex::new(None), stats: Mutex::new(LitFogStats::default()) }
    }

    /// GPU bytes held (0 until the option is first used at night).
    pub fn bytes(&self) -> u64 {
        self.stats.lock().unwrap().bytes
    }

    pub fn stats(&self) -> LitFogStats {
        *self.stats.lock().unwrap()
    }

    /// The integrated volume as last drawn (Rgba16Float texels, x fastest, then
    /// y, then the slices), None before it exists. Waits for the GPU (tests and
    /// diagnostics only).
    pub fn integrated_bytes(&self, ctx: &crate::GpuContext) -> Option<Vec<u8>> {
        let g = self.fog.lock().unwrap();
        let f = g.as_ref()?;
        let [w, h, n] = f.dims;
        let row = (w * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("lit-fog-read"), size: row as u64 * h as u64 * n as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            f.integ.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: n },
        );
        ctx.queue.submit([enc.finish()]);
        let raw = crate::read_mapped(ctx, &buf).ok()?;
        Some(raw.chunks(row as usize).flat_map(|r| r[..(w * 8) as usize].to_vec()).collect())
    }

    /// Between the sky-volume and sky-resolve passes (called through
    /// `LookGpu::encode_sky_after_with`; see `SkyGpu::encode_after` for what
    /// it must not call). `chain`: whether the volume and the resolve run
    /// this frame (false: the sky chain is off or the depth is not usable,
    /// nothing would composite it). Timed in `lighting::Q_LIT_FOG`.
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu, depth: &wgpu::TextureView, chain: bool, ts: Ts<'_>) {
        self.encode_with(enc, look, depth, chain, ts, None);
    }

    /// `encode` with (`--lumen-haze`) the traced light the haze takes this frame.
    pub(crate) fn encode_with(&self, enc: &mut wgpu::CommandEncoder, look: &LookGpu, depth: &wgpu::TextureView, chain: bool, ts: Ts<'_>, haze: Option<(&wgpu::Queue, Result<crate::lumen_haze::Source<'_>, &'static str>)>) {
        let level = look.options.lighting.lit_fog;
        let sky = &look.sky;
        if level == 0 {
            // the option turned off: the volume is let go and the resolve takes its stand-ins again.
            if self.fog.lock().unwrap().take().is_some() {
                sky.set_lit_fog_volume(None);
                *self.stats.lock().unwrap() = LitFogStats::default();
            }
            if haze.is_some() {
                self.stats.lock().unwrap().haze.record(crate::lumen_haze::wanted(), false, false);
            }
            lighting::empty_span(enc, ts, lighting::Q_LIT_FOG, "lit fog (off)");
            return;
        }
        // (measuring only; lab toggle `air_lamps` 0) no light added in the near air, lamps' or
        // haze's: what a picture loses is what the air gave it
        if crate::lab::toggle_u32("air_lamps", 1) == 0 {
            let mut stats = self.stats.lock().unwrap();
            stats.skipped += 1;
            stats.local_lights = Some(Err("air_lamps_omitted"));
            if haze.is_some() {
                stats.haze.record(crate::lumen_haze::wanted(), false, false);
            }
            lighting::empty_span(enc, ts, lighting::Q_LIT_FOG, "lit fog (lab: left out)");
            return;
        }
        let god_rays = sky.god_rays_on();
        let traced = haze.and_then(|(_, source)| source.ok());
        let local = chain && sky.local_lights_on();
        if !chain || (!local && !god_rays && traced.is_none()) {
            // nothing to scatter (day with no local lights and `--god-rays` off) or nothing to
            // composite it into: the resolve's state check fails this frame, and the next frame
            // that runs starts without history.
            let mut stats = self.stats.lock().unwrap();
            stats.skipped += 1;
            stats.local_lights = Some(Err(if chain { "no_local_lights" } else { "sky_chain_off" }));
            if haze.is_some() {
                stats.haze.record(crate::lumen_haze::wanted(), false, false);
            }
            lighting::empty_span(enc, ts, lighting::Q_LIT_FOG, "lit fog (no lights)");
            return;
        }
        let mut g = self.fog.lock().unwrap();
        let size = depth.texture().size();
        let half = crate::lumen_haze::beams::image_size([size.width, size.height]);
        if g.as_ref().is_none_or(|f| f.level != level.min(2) || f.beams.as_ref().is_some_and(|b| b.half != half)) {
            let f = Fog::new(&self.device, look, level.min(2), half);
            sky.set_lit_fog_volume(Some((&f.integ_view, &f.state)));
            let bytes = bytes_for(f.level) + f.haze.as_ref().map_or(0, |_| crate::lumen_haze::bytes(f.dims)) + f.beams.as_ref().map_or(0, |b| crate::lumen_haze::beams::bytes(b.half));
            eprintln!("lit fog: level {}, {} x {} x {} froxels over {:.1}-{:.0} m, {:.1} MB", f.level, f.dims[0], f.dims[1], f.dims[2], crate::sky::CLUSTER_NEAR_M, crate::sky::CLUSTER_FAR_M, bytes as f64 / 1e6);
            let mut s = self.stats.lock().unwrap();
            (s.level, s.dims, s.bytes) = (f.level, f.dims, bytes);
            *g = Some(f);
        }
        let f = g.as_mut().unwrap();
        // (lighting) shadow textures the look binds now (made, replaced, resized, or let go since).
        let lb = look.lighting_bindings();
        if f.shadows.0 != lb.light_shadow_atlas || f.shadows.1 != lb.light_shadow_table || f.shadows.2 != lb.far_shadow_map || f.shadows.3 != look.shadow_array {
            f.shadows = (lb.light_shadow_atlas.clone(), lb.light_shadow_table.clone(), lb.far_shadow_map.clone(), look.shadow_array.clone());
            f.inject_bg = inject_groups(&self.device, look, &f.inject_bgl, &f.froxel_views, &f.state, &f.shadows, f.haze.as_ref());
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 2);
        }
        let march = traced.is_some() && crate::lumen_haze::beams::wanted();
        if let (Some(h), Some((queue, source))) = (&mut f.haze, haze) {
            h.prepare(&self.device, queue, source.ok(), march);
        }
        if let (true, Some(b), Some(h)) = (march, &mut f.beams, &f.haze) {
            b.bind(&self.device, crate::lumen_haze::beams::Inputs { look, state: &f.state, params: &h.params, depth, far_shadow: &f.shadows.2 });
        }
        // (`--frame-order`) with the traced light the pass reads grids filled late in the frame: it stays here
        if traced.is_none() {
            crate::frame_order::before(enc, crate::frame_order::LIT_FOG);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("lit fog"), timestamp_writes: lighting::compute_writes(ts, lighting::Q_LIT_FOG) });
            if let (Some(h), Some(source)) = (&f.haze, traced) {
                h.draw(&mut pass, source);
            }
            pass.set_pipeline(&f.inject_pipe);
            pass.set_bind_group(0, &f.inject_bg[f.parity], &[]);
            pass.dispatch_workgroups(f.dims[0].div_ceil(8), f.dims[1].div_ceil(8), f.dims[2]);
            pass.set_pipeline(&f.integrate_pipe);
            pass.set_bind_group(0, &f.integrate_bg[f.parity], &[]);
            pass.dispatch_workgroups(f.dims[0].div_ceil(8), f.dims[1].div_ceil(8), 1);
            if let (true, Some(b)) = (march, &f.beams) {
                b.draw(&mut pass, f.parity);
            }
        }
        if traced.is_none() {
            crate::frame_order::after(enc, crate::frame_order::LIT_FOG);
        }
        f.parity ^= 1;
        let mut stats = self.stats.lock().unwrap();
        stats.frames += 1;
        stats.local_lights = Some(if local { Ok(()) } else { Err("no_local_lights") });
        if let Some((_, source)) = haze {
            let feed = source.and_then(|_| f.haze.as_ref().map(|_| ()).ok_or("fog volume unavailable"));
            stats.haze.record_feed(crate::lumen_haze::wanted(), feed, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn fog_retains_lamps_in_the_same_air_and_rejects_them_across_seals_gpu() {
        use crate::interior_volumes::{InteriorVolume, IV_SEAL_SKY};
        // Front opening covers the middle half of the wall at all heights.
        let mut room = InteriorVolume::from_basis(
            [0., 0.], [1., 0.], [0., 1.], [8., 8.], 0., 4., IV_SEAL_SKY,
        ).unwrap();
        room.y_bounds_flags[2] += 64.;
        room.portal_rect[2] = 1.;
        room.haze_params[0] = ((1024 << 12) | 3071) as f32;
        room.probe_box_max[3] = 4095.;
        let volumes = [room, InteriorVolume::default()];
        for sources in [true, false] {
            let src = crate::true_sources::enforced(shader_source(), sources)
                .replace("@group(0) @binding(0) var<uniform> look: Look;", "var<private> look: Look;");
            let src = src + r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    look.lx[20].w = select(0., 1., id.x != 2u);
    look.lx[21].w = select(0., 1., id.x != 1u);
    let inside = vec3f(4., 2., 3.);
    let air = lf_room(inside);
    var lamp: LfLight;
    lamp.kind = 4u;
    lamp.cos_outer = -1.;
    lamp.pos = vec3f(1., 2., 1.);
    let same = lf_shares_air(air, lamp);
    lamp.pos = vec3f(4., 2., -2.);
    let opening = lf_shares_air(air, lamp);
    let outside = vec3f(10., 2., 4.);
    lamp.pos = outside;
    let wall = lf_shares_air(air, lamp);
    lamp.pos = inside;
    let escape = lf_shares_air(lf_room(outside), lamp);
    results[id.x * 2u] = vec4f(vec4<bool>(same, opening, wall, escape));
}"#;
            let input = Some((27, bytemuck::cast_slice(&volumes)));
            let Some(rows) = crate::metal_energy_tests::read_grid_with_input(src, 3, 1, input) else { return };
            let wall = if sources { 0. } else { 1. };
            assert_eq!(rows[0][..4], [1., 1., wall, wall]);
            assert_eq!(rows[1][..4], [1.; 4], "disabled interior volumes");
            assert_eq!(rows[2][..4], [1.; 4], "no registered rooms");
        }
    }

    #[test]
    fn fog_scatter_respects_packed_lamp_cones_and_street_heads() {
        use crate::wgsl_cpu::{Shader, V};

        // Evaluate the complete local-light contribution in clear, open air.
        // Hold scattering phase fixed so changing direction measures only the lamp.
        let module = naga::front::wgsl::parse_str(&shader_source()).unwrap();
        let haze = module.functions.iter().any(|(_, f)| f.name.as_deref() == Some("lhz_lobe"));
        let mut shader = Shader::new(module);
        shader.stub("lf_phase", V::F(1.));
        if haze {
            shader.stub("lhz_lobe", V::F(1.));
        }
        shader.stub("lf_shares_air", V::B(true));
        shader.stub("ls_light_visibility", V::F(0.25));
        let scatter = |kind: u32, size: f32, [outer, inner]: [f32; 2], dir: [f32; 3], p: [f32; 3], pad: f32| {
            let lift = if kind == 3 { size } else { 0. };
            let gain = if lift > 0. { (1. + JS_SOURCE_LIFT_MH).powi(2) } else { 1. };
            let lamp = V::L(vec![
                V::vec(&[0., lift, 0.]), V::F(4. * gain), V::vec(&[1., 0.5, 0.25]), V::F(4.),
                V::vec(&dir), V::F(outer), V::F(inner), V::U(kind), V::F(size), V::F(pad),
            ]);
            let args = vec![
                V::U(0), lamp, shader.zeros("IvLightReceiver"), V::vec(&p),
                V::vec(&[0., 0., 1.]), V::F(4.), V::F(0.), V::F(0.1),
            ];
            let rgb = shader.call("lf_light", args).unwrap().floats();
            assert_eq!(rgb, [rgb[0], rgb[0] * 0.5, rgb[0] * 0.25]);
            // At 2 m, 4 cd gives unit illumination before the 4 m range window.
            rgb[0] / (1.0_f32 - 0.5_f32.powi(4)).powi(2)
        };
        let check = |actual: f32, expected: f32| {
            assert!((actual - expected).abs() < 2e-5, "got {actual}, expected {expected}");
        };
        let front = [2., 0., 0.];
        for (kind, size, cone) in [(2, 0.015, [0., 0.6]), (3, 0., [0.17, 0.87]), (3, 0., [0.7, 0.9])] {
            let [outer, inner] = cone;
            for (ca, expected) in [(-1., 0.), (0., 0.), (outer, 0.), ((outer + inner) * 0.5, 0.5), (inner, 1.), (1., 1.)] {
                let axis = [ca, (1.0_f32 - ca * ca).sqrt(), 0.];
                check(scatter(kind, size, cone, axis, front, 0.), expected);
            }
        }
        let axis = [1., 0., 0.];
        let down = [0., -1., 0.];
        for p in [front, [-2., 0., 0.], [0., 2., 0.], [0., -2., 0.], [1.6, -1.2, 0.]] {
            for cone in [[-2., -1.], [-2., -1.5], [0., 0.]] {
                check(scatter(2, 0.04, cone, down, p, 0.), 1.);
            }
            let street = eo_sky::lit_fog::luminaire_shape(f64::from(-p[1] / 2.)) as f32;
            check(scatter(0, 5., [0.7, 0.9], down, p, 0.), street);
            check(scatter(3, 2., [0.7, 0.9], down, p, 0.), street);
        }
        check(scatter(3, 0., [0.8, 0.8], axis, [1.6, -1.2, 0.], 0.), 1.);
        check(scatter(3, 0., [0.8, 0.8], axis, [0., -2., 0.], 0.), 0.);
        check(scatter(3, 0., [0.17, 0.87], axis, front, 1.), 0.25);
        check(scatter(3, 0., [0.17, 0.87], axis, front, -999.), 0.);
        check(scatter(2, 0.015, [0., 0.6], axis, [4., 0., 0.], 0.), 0.);

        // The shadow slot scales the same softened tube, including the fallback
        // when a shadow-eligible fixture has no slot this frame.
        let tube = [-0.33, 0.45];
        let mapped = crate::shop_lights::INTERIOR_SHADOW_LIGHT_KIND;
        for (kind, pad, visibility) in [(crate::shop_lights::SHOP_LIGHT_KIND, 0., 1.), (mapped, -1., 1.), (mapped, 1., 0.25)] {
            check(scatter(kind, 1., tube, down, [0., 2., 0.], pad), 0.);
            check(scatter(kind, 1., tube, down, [0., -2., 0.], pad), 0.35 * visibility * 4. / 4.25);
        }
    }

    #[test]
    fn the_levels_and_their_bytes() {
        assert_eq!(dims(0), None);
        assert_eq!(dims(1), Some([160, 90, 64]));
        assert_eq!(dims(2), Some([240, 135, 96]));
        assert_eq!(bytes_for(0), 0);
        // three Rgba16Float volumes and the state word: 22.1 MB coarse, 74.6 MB fine.
        assert_eq!(bytes_for(1), 160 * 90 * 64 * 24 + 16);
        assert_eq!(bytes_for(2), 240 * 135 * 96 * 24 + 16);
        // the froxel columns split the light clusters' 16 x 9 tiles evenly.
        for l in LEVELS {
            assert_eq!(l[0] % crate::sky::CLUSTERS[0], 0);
            assert_eq!(l[1] % crate::sky::CLUSTERS[1], 0);
        }
    }

    #[test]
    fn the_slices_span_the_clusters_depth() {
        for l in LEVELS {
            let n = l[2];
            assert!((slice_depth(0.0, n) - crate::sky::CLUSTER_NEAR_M).abs() < 1e-5);
            assert!((slice_depth(n as f32, n) - crate::sky::CLUSTER_FAR_M).abs() < 1e-2);
            // log-spaced: every slice the same ratio deep (10 % at the coarse level).
            let r = slice_depth(1.0, n) / slice_depth(0.0, n);
            for k in 1..n {
                let rk = slice_depth(k as f32 + 1.0, n) / slice_depth(k as f32, n);
                assert!((rk - r).abs() < 1e-4, "slice {k}: {rk} vs {r}");
            }
            // the resolve's lookup inverts it.
            for k in 0..=n {
                let z = slice_depth(k as f32, n);
                assert!((depth_slice(z) - k as f32 / n as f32).abs() < 1e-5);
            }
        }
        assert!((slice_depth(1.0, 64) / slice_depth(0.0, 64) - 1.105).abs() < 0.002);
    }

    #[test]
    fn the_copied_constants_match_their_sources() {
        let clouds = crate::wgsl!("sky_clouds.wgsl");
        assert!(clouds.contains(&format!("const CL_DENSITY: f32 = {CL_DENSITY:?};")), "sky_clouds.wgsl CL_DENSITY moved");
        assert!(clouds.contains(&format!("const CL_BASE_TILE: f32 = {CL_BASE_TILE:?};")), "sky_clouds.wgsl CL_BASE_TILE moved");
        assert!(crate::wgsl!("sky_lights.wgsl").contains(&format!("const LT_JS_SOURCE_LIFT_MH: f32 = {JS_SOURCE_LIFT_MH:?};")));
        assert!(crate::wgsl!("sky_fx.wgsl").contains(&format!("const FX_LENS_M: f32 = {:?};", 0.16f32)));
        // (`--night-photometry`) the luminaires' toward-eye shape is the fog's tail, and the sky flag's bit.
        let lt = crate::wgsl!("sky_lights.wgsl");
        assert!(lt.contains(&format!("const LT_EYE_FULL_DEG: f32 = {:?};", eo_sky::lit_fog::LUMINAIRE_FULL_DEG as f32)));
        assert!(lt.contains(&format!("const LT_EYE_TAIL_POWER: f32 = {:?};", eo_sky::lit_fog::LUMINAIRE_TAIL_POWER as f32)));
        assert!(crate::sky::night_photometry_wgsl().contains(&format!("const LT_NIGHT_PHOTOMETRY_BIT: u32 = {}u;", crate::sky::SKY_NIGHT_PHOTOMETRY_BIT)));
        let vol = crate::wgsl!("sky_volume.wgsl");
        assert!(vol.contains(&format!("const VOL_CINE_HAZE_H_M: f32 = {CINE_HAZE_H_M:?};")), "sky_volume.wgsl VOL_CINE_HAZE_H_M moved");
        assert!(vol.contains(&format!("const VOL_CINE_HAZE_DEAD_M: f32 = {CINE_HAZE_DEAD_M:?};")), "sky_volume.wgsl VOL_CINE_HAZE_DEAD_M moved");
        assert!(vol.contains(&format!("const VOL_CINE_GOLDEN_GAIN: f32 = {CINE_GOLDEN_GAIN:?};")), "sky_volume.wgsl VOL_CINE_GOLDEN_GAIN moved");
        assert!(lt.contains("LT_NIGHT_PHOTOMETRY &&"), "the gather's toward-eye share is compiled out without the switch");
    }

    #[test]
    fn the_passes_parse_and_validate() {
        let src = shader_source();
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("lit_fog.wgsl: {}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("lit_fog.wgsl validates");
        for e in ["lf_inject", "lf_integrate"] {
            assert!(module.entry_points.iter().any(|p| p.name == e), "{e}");
        }
    }
}
