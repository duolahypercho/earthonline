//! Unified camera-local Dual-Cascade 2D GPU Shallow-Water Equations (SWE) fluid
//! solver and 4-channel liquid phase memory (`wet, film, foam, strand`), shared
//! across ocean/beaches, wet sand, park/citywide lakes, Conservatory pools, and
//! street/sidewalk rain puddles.
//!
//! - **Cascade 0** (`256×256` `Rgba16Float`, `0.75 m` cells, `192 m × 192 m`):
//!   2nd-order MUSCL (minmod) + Audusse (2004) hydrostatic SWE in coastal zones,
//!   2nd-order MUSCL linear-Riemann wave solver with solid-wall reflection inland,
//!   plus 4-channel phase memory (`B_LIQUID_STATE = 26`, `B_LIQUID_PHASE = 27`).
//!   Uses a toroidal ring-buffer `bed_tex` so camera moves upload only the newly
//!   exposed 1–N cell strips (`~2–4 KB`) instead of the full 512 KB bed texture.
//! - **Cascade 1** (`256×256` `Rgba16Float`, `0.125 m` cells, `32 m × 32 m`):
//!   Symplectic 9-point isotropic micro-ripple solver (`B_LIQUID_MICRO = 29`,
//!   gated by `LookOptions::liquid_micro` / `--no-liquid-micro`) for cm-scale
//!   raindrop rings, shoe/duck/tire ripples, and precomputed `(dh/dx, dh/dz)`
//!   gradients read in 1 bilinear tap by `look_light.wgsl::lq_grad_h`.

use crate::camera::Camera;
use bytemuck::{Pod, Zeroable};
use std::sync::{Arc, Mutex};

/// Cascade 0 grid dimension along X and Z (cells).
pub const GRID: u32 = 256;
/// Cascade 0 cell spacing in world metres (`GRID * CELL_M = 192.0 m` sliding window).
pub const CELL_M: f32 = 0.75;
/// Total world span of the Cascade 0 sliding window (metres).
pub const SPAN_M: f32 = GRID as f32 * CELL_M;
/// Cascade 1 micro-ripple grid dimension along X and Z (cells).
pub const MICRO_GRID: u32 = 256;
/// Cascade 1 cell spacing in world metres (`0.125 m` = exact 1/6 of `CELL_M`).
pub const MICRO_CELL_M: f32 = 0.125;
/// Total world span of the Cascade 1 micro-ripple window (`32.0 m`).
pub const MICRO_SPAN_M: f32 = MICRO_GRID as f32 * MICRO_CELL_M;
/// Maximum interactive impulses per frame (player shoes/feet, boats, tires, waterfowl).
pub const MAX_IMPULSES: usize = 32;
/// Maximum dynamic-offset substep slots (normal 60 Hz frames run 2; deep/30 Hz runs 4; warmup runs 6).
const MAX_SUBSTEPS: usize = 8;
/// The final 128 bytes of each aligned slot carry the nearest four gutter openings.
const STEP_STRIDE: u64 = 1280;
/// Maximum camera altitude (metres) where the camera-local liquid solver runs.
const MAX_ALT_M: f32 = 360.0;
/// 1:1 surveyed San Francisco X coordinates separating sheltered Bay (`>= -4500 m`, east of
/// Golden Gate / including Crissy Field at `-3924 m`) from open Pacific surf (`<= -5600 m`,
/// Baker Beach `-5684 m` and Ocean Beach `-8059 m`). Scaled by `eo_data::groundscale::scale()`.
const OCEAN_X_BAY_1TO1: f64 = -4500.0;
const OCEAN_X_PACIFIC_1TO1: f64 = -5600.0;

/// One dynamic fluid impulse (wading shoe/foot, boat hull, vehicle tire, duck, splash).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct LiquidImpulse {
    /// World position `(x, y, z)` and Gaussian interaction radius `w` (metres).
    pub pos_r: [f32; 4],
    /// World velocity `(vx, vy, vz)` (m/s) and impulse strength `w` (0 = inactive).
    pub vel_s: [f32; 4],
}

impl LiquidImpulse {
    pub fn new(pos: [f32; 3], radius: f32, vel: [f32; 3], strength: f32) -> Self {
        Self { pos_r: [pos[0], pos[1], pos[2], radius], vel_s: [vel[0], vel[1], vel[2], strength] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LiquidStepU {
    grid: [f32; 4],
    time: [f32; 4],
    env: [f32; 4],
    shift: [i32; 4],
    bed_mod: [i32; 4],
    ocean: [f32; 4],
    micro_grid: [f32; 4],
    micro_shift: [i32; 4],
    impulses: [LiquidImpulse; MAX_IMPULSES],
    inlets: [[[f32; 4]; 2]; 4],
}

const _: () = assert!(std::mem::size_of::<LiquidStepU>() <= STEP_STRIDE as usize);
const _: () = assert!(STEP_STRIDE % 256 == 0);
const _: () = assert!(GRID == 256 && MICRO_GRID == 256);

/// Optional secondary inland bank SDF sampler (e.g. Golden Gate Park's 29 lakes when
/// `InlandWater` excludes GGP to avoid double-meshing). Returns `Some((water_y, signed_bank_m))`
/// where `>= 0` is inside water and `< 0` is on a dry bank/island within `max_dist_m`.
pub type InlandBankSdfFn = Arc<dyn Fn(f64, f64, f64) -> Option<(f32, f32)> + Send + Sync>;

/// CPU-side terrain/bathymetry/shoreline provider for the toroidal 256×256 bed map.
#[derive(Clone)]
pub struct LiquidBedSource {
    pub elevation: Arc<eo_data::ElevationGrid>,
    pub shore: Option<Arc<eo_water::field::ShoreField>>,
    pub sea_level_y: f32,
    /// Optional citywide inland water index (43 non-GGP or all 72 SF lakes/lagoons/reservoirs)
    /// supplying bank/island obstacle SDFs (`obs_sdf <= 0` on banks, `> 0` inside water) and
    /// near-lake keepalive so ripples & wakes simulate and reflect cleanly even in dry weather.
    pub inland_water: Option<Arc<eo_landmarks::InlandWater>>,
    /// Optional secondary inland bank SDF sampler (e.g. GGP's 29 lakes when `--golden-gate-park`
    /// owns GGP lake geometry) so all 72 SF lakes receive bank reflections & near-lake keepalive.
    pub extra_bank_sdf: Option<InlandBankSdfFn>,
}

impl LiquidBedSource {
    fn inland_bank_at(&self, wx: f64, wz: f64, max_dist_m: f64) -> Option<(f32, f32)> {
        let a = self.inland_water.as_ref().and_then(|iw| iw.inland_bank_sdf_at(wx, wz, max_dist_m));
        let b = self.extra_bank_sdf.as_ref().and_then(|f| f(wx, wz, max_dist_m));
        match (a, b) {
            (Some(x), Some(y)) => Some(if x.1 >= y.1 { x } else { y }),
            (Some(x), None) => Some(x),
            (None, Some(y)) => Some(y),
            (None, None) => None,
        }
    }

    fn sample_cell(&self, wx: f64, wz: f64, local_obs: &[eo_water::obstacles::Obstacle], inland_fast: bool) -> ([u16; 4], f32) {
        let raw_y = self.elevation.sample(wx, wz).unwrap_or(eo_water::shoreline::SEABED_Y);
        let (mut bed_y, shore_s, beach, mut obs_sdf) = if inland_fast {
            (raw_y, -400.0, 0.0, 20.0)
        } else if let Some(sf) = &self.shore {
            let s = sf.signed_exact(wx, wz);
            let b = sf.beach_at(wx, wz);
            let y = if s > -95.0 { sf.press_ground(wx, wz, raw_y) } else { raw_y };
            let mut sdf = 20.0_f64;
            if !local_obs.is_empty() && s > -16.0 {
                for o in local_obs {
                    let d = (wx - o.x).hypot(wz - o.z) - o.radius;
                    if d < sdf {
                        sdf = d;
                    }
                }
            }
            (y, s, b, sdf.clamp(-8.0, 20.0))
        } else {
            (raw_y, -400.0, 0.0, 20.0)
        };
        // Inland lakes/ponds/lagoons: supply exact bank/island wall SDF (6 m band around
        // shoreline so dry banks & islands reflect waves while distant rainy streets stay open
        // at `obs_sdf = 20.0`) and use water surface level as `bed_y` inside lakes so impulse
        // height gating (`|imp.y - gnd_y| <= 2.2 m`) matches surface swimmers/ducks/boats.
        if shore_s <= -48.0
            && let Some((water_y, bank_sdf)) = self.inland_bank_at(wx, wz, 6.0)
        {
            if bank_sdf >= 0.0 {
                bed_y = f64::from(water_y);
                obs_sdf = f64::from(bank_sdf).clamp(0.05, 20.0);
            } else {
                obs_sdf = f64::from(bank_sdf).clamp(-6.0, -0.01);
            }
        }
        let depth = if shore_s > -48.0 && obs_sdf > 0.0 {
            (self.sea_level_y - bed_y as f32).max(0.0)
        } else {
            0.0
        };
        (
            [
                eo_water::field::to_half_three(bed_y),
                eo_water::field::to_half_three(shore_s),
                eo_water::field::to_half_three(beach),
                eo_water::field::to_half_three(obs_sdf),
            ],
            depth,
        )
    }
}

/// Custom analytical bed sampler callback returning `[bed_y, shore_signed, beach_01, obs_sdf]`.
pub type CustomBedFn = Arc<dyn Fn(f64, f64) -> [f32; 4] + Send + Sync>;

#[derive(Clone)]
enum BedProvider {
    Source(LiquidBedSource),
    Custom {
        sea_level_y: f32,
        has_coastal: bool,
        sampler: CustomBedFn,
    },
}

impl BedProvider {
    fn sea_level_y(&self) -> f32 {
        match self {
            Self::Source(s) => s.sea_level_y,
            Self::Custom { sea_level_y, .. } => *sea_level_y,
        }
    }

    fn is_inland_fast(&self, origin_x: f32, origin_z: f32) -> bool {
        match self {
            Self::Source(src) => src.shore.as_ref().is_none_or(|sf| {
                let pts = [
                    (origin_x as f64, origin_z as f64),
                    ((origin_x + SPAN_M) as f64, origin_z as f64),
                    (origin_x as f64, (origin_z + SPAN_M) as f64),
                    ((origin_x + SPAN_M) as f64, (origin_z + SPAN_M) as f64),
                    ((origin_x + SPAN_M * 0.5) as f64, (origin_z + SPAN_M * 0.5) as f64),
                ];
                pts.iter().all(|&(x, z)| sf.signed_exact(x, z) < -110.0)
            }),
            Self::Custom { has_coastal, .. } => !*has_coastal,
        }
    }

    /// True when any mapped inland lake/pond/lagoon overlaps or borders the Cascade 0 window,
    /// keeping inland wave & ripple simulation active near lakes even when dry & `rain == 0`.
    fn near_inland_water(&self, origin_x: f32, origin_z: f32) -> bool {
        match self {
            Self::Source(src) => {
                let cx = origin_x as f64 + SPAN_M as f64 * 0.5;
                let cz = origin_z as f64 + SPAN_M as f64 * 0.5;
                let r = SPAN_M as f64 * 0.5 + 12.0;
                src.inland_water.as_ref().is_some_and(|iw| iw.near_water(cx, cz, r))
                    || src.extra_bank_sdf.as_ref().is_some_and(|f| f(cx, cz, r).is_some())
            }
            Self::Custom { .. } => false,
        }
    }

    fn sample_cell(&self, wx: f64, wz: f64, local_obs: &[eo_water::obstacles::Obstacle], inland_fast: bool) -> ([u16; 4], f32) {
        match self {
            Self::Source(src) => src.sample_cell(wx, wz, local_obs, inland_fast),
            Self::Custom { sea_level_y, sampler, .. } => {
                let v = sampler(wx, wz);
                let depth = if v[1] > -48.0 && v[3] > 0.0 {
                    (*sea_level_y - v[0]).max(0.0)
                } else {
                    0.0
                };
                (
                    [
                        eo_water::field::to_half_three(v[0] as f64),
                        eo_water::field::to_half_three(v[1] as f64),
                        eo_water::field::to_half_three(v[2] as f64),
                        eo_water::field::to_half_three(v[3] as f64),
                    ],
                    depth,
                )
            }
        }
    }
}

#[derive(Default)]
struct InletWindow {
    streets: Option<Arc<eo_street::StreetWorld>>,
    key: Option<(i32, i32)>,
    candidates: Vec<eo_street::inlets::Inlet>,
}

impl InletWindow {
    fn near(&mut self, x: f64, z: f64) -> (i32, [[[f32; 4]; 2]; 4]) {
        let mut data = [[[0.0; 4]; 2]; 4];
        let Some(streets) = self.streets.as_ref() else { return (0, data) };
        let key = eo_street::tile_key(x, z);
        if self.key != Some(key) {
            self.candidates = streets.inlets_near(key);
            self.key = Some(key);
        }
        let mut distances = [(MICRO_SPAN_M as f64 * 0.5).powi(2); 4];
        let mut count = 0;
        for d in &self.candidates {
            let [cx, cz] = d.opening;
            let r2 = (x - cx).powi(2) + (z - cz).powi(2);
            if r2 >= distances[3] { continue }
            let j = distances.partition_point(|v| *v <= r2);
            data[j..].rotate_right(1);
            distances[j..].rotate_right(1);
            distances[j] = r2;
            data[j] = [
                [cx as f32, cz as f32, d.axis[0] as f32, d.axis[1] as f32],
                [d.half[0] as f32, d.half[1] as f32, d.grade as f32, crate::street_pbr::GUTTER_DIP_M.min(streets.o.gutter_depth) as f32],
            ];
            count = (count + 1).min(4);
        }
        (count, data)
    }
}

struct State {
    inlets: InletWindow,
    bed_provider: Option<BedProvider>,
    /// Toroidal ring-buffer CPU shadow of `bed_tex` (indexed by `(gx.rem_euclid(256), gz.rem_euclid(256))`).
    bed_cpu: Vec<[u16; 4]>,
    /// Pre-allocated scratch buffer for dirty column strip uploads (zero per-frame heap alloc).
    strip_buf: Vec<[u16; 4]>,
    origin_cell: Option<[i32; 2]>,
    micro_origin_cell: Option<[i32; 2]>,
    obs_rev: u64,
    last_clock: Option<f64>,
    sim_time: f64,
    impulses: Vec<LiquidImpulse>,
    /// Number of Cascade 0 compute substeps queued for the upcoming `encode_compute` call (even).
    pending_substeps: usize,
    /// Number of Cascade 1 micro-ripple compute substeps queued (0 or 2).
    pending_micro_substeps: usize,
    /// Maximum still water depth (m) observed in the active coastal window (for CFL-safe substeps).
    max_depth_m: f32,
    /// Whether the current window contains any coastal cells (`shore_signed > -48 m`).
    has_coastal: bool,
    /// Whether Cascade 0 simulation is active this frame.
    active: bool,
    /// Whether Cascade 1 micro-ripple solver is enabled (`LookOptions::liquid_micro`).
    micro_enabled: bool,
    inlet_supply_m: Option<f32>,
    /// Ring-down cooldown frames after inland impulses/rain stop so wakes dissipate smoothly.
    cooldown_frames: u32,
    /// Bytes uploaded to `bed_tex` on the most recent `update()` call (diagnostics & tests).
    last_bed_upload_bytes: usize,
}

/// Unified GPU Dual-Cascade liquid solver owned by `Renderer`.
/// The step and the micro step, from the WGSL in force (`LiquidGpu::new`, and again in the
/// resident lab: `lab_pipes_build`).
fn sim_pipelines(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout, micro_bgl: &wgpu::BindGroupLayout) -> [wgpu::ComputePipeline; 2] {
    let module = crate::pipeline_threads::module(device, Some("liquid_sim.wgsl"), crate::wgsl!("liquid_sim.wgsl"));
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("liquid-sim-layout"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("liquid_step"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("liquid_step"),
        compilation_options: Default::default(),
        cache: None,
    });
    let micro_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("liquid-micro-layout"),
        bind_group_layouts: &[Some(micro_bgl)],
        immediate_size: 0,
    });
    let micro_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("liquid_micro_step"),
        layout: Some(&micro_layout),
        module: &module,
        entry_point: Some("liquid_micro_step"),
        compilation_options: Default::default(),
        cache: None,
    });
    [pipeline, micro_pipeline]
}

pub struct LiquidGpu {
    /// (the resident lab) the step's and micro step's layouts, to build them again.
    lab_bgls: Option<(wgpu::BindGroupLayout, wgpu::BindGroupLayout)>,
    pipeline: wgpu::ComputePipeline,
    micro_pipeline: wgpu::ComputePipeline,
    step_buf: wgpu::Buffer,
    bed_tex: wgpu::Texture,
    /// Final ping-pong Cascade 0 state texture (`COPY_SRC` enabled for GPU readback tests).
    state_tex: wgpu::Texture,
    /// Final ping-pong Cascade 0 phase texture (`COPY_SRC` enabled for GPU readback tests).
    phase_tex: wgpu::Texture,
    /// Final ping-pong Cascade 1 micro-ripple texture (`COPY_SRC` enabled for GPU readback tests).
    micro_tex: wgpu::Texture,
    /// Final ping-pong state texture view bound into `LookGpu` (`B_LIQUID_STATE = 26`).
    pub state_view: wgpu::TextureView,
    /// Final ping-pong phase texture view bound into `LookGpu` (`B_LIQUID_PHASE = 27`).
    pub phase_view: wgpu::TextureView,
    /// Final ping-pong Cascade 1 micro-ripple view bound into `LookGpu` (`B_LIQUID_MICRO = 29`).
    pub micro_view: wgpu::TextureView,
    /// Cascade 0 bind groups for `A -> B` (`bg_ab`) and `B -> A` (`bg_ba`).
    bg_ab: wgpu::BindGroup,
    bg_ba: wgpu::BindGroup,
    /// Cascade 1 bind groups for `A -> B` (`micro_bg_ab`) and `B -> A` (`micro_bg_ba`).
    micro_bg_ab: wgpu::BindGroup,
    micro_bg_ba: wgpu::BindGroup,
    state: Mutex<State>,
    pub bytes: u64,
}

impl LiquidGpu {
    /// (the resident lab) The step and micro step built again from the WGSL in force (None outside the lab).
    pub(crate) fn lab_pipes_build(&self, device: &wgpu::Device) -> Option<[wgpu::ComputePipeline; 2]> {
        self.lab_bgls.as_ref().map(|(b, m)| sim_pipelines(device, b, m))
    }

    /// (the resident lab) Step with `p` from now on; returns the pipelines used until now.
    pub(crate) fn lab_pipes_swap(&mut self, [a, b]: [wgpu::ComputePipeline; 2]) -> [wgpu::ComputePipeline; 2] {
        [std::mem::replace(&mut self.pipeline, a), std::mem::replace(&mut self.micro_pipeline, b)]
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let fmt = wgpu::TextureFormat::Rgba16Float;
        let size = wgpu::Extent3d { width: GRID, height: GRID, depth_or_array_layers: 1 };
        let sim_usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING;
        let out_usage = sim_usage | wgpu::TextureUsages::COPY_SRC;
        let mk_tex = |label: &str, usage: wgpu::TextureUsages| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage,
                view_formats: &[],
            })
        };
        let bed_tex = mk_tex("liquid-bed", wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let state_a = mk_tex("liquid-state-a", out_usage);
        let state_b = mk_tex("liquid-state-b", sim_usage);
        let phase_a = mk_tex("liquid-phase-a", out_usage);
        let phase_b = mk_tex("liquid-phase-b", sim_usage);
        let micro_a = mk_tex("liquid-micro-a", out_usage);
        let micro_b = mk_tex("liquid-micro-b", sim_usage);

        let bed_view = bed_tex.create_view(&Default::default());
        let state_a_view = state_a.create_view(&Default::default());
        let state_b_view = state_b.create_view(&Default::default());
        let phase_a_view = phase_a.create_view(&Default::default());
        let phase_b_view = phase_b.create_view(&Default::default());
        let micro_a_view = micro_a.create_view(&Default::default());
        let micro_b_view = micro_b.create_view(&Default::default());

        let step_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("liquid-step-u"),
            size: STEP_STRIDE * MAX_SUBSTEPS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cs = wgpu::ShaderStages::COMPUTE;
        let ubuf_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: cs,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<LiquidStepU>() as u64),
            },
            count: None,
        };
        let tex_ro = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let tex_wo = wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: fmt,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("liquid-sim-bgl"),
            entries: &[
                ubuf_entry,
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: cs, ty: tex_ro, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: cs, ty: tex_ro, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: cs, ty: tex_ro, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: cs, ty: tex_wo, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: cs, ty: tex_wo, count: None },
            ],
        });
        let micro_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("liquid-micro-bgl"),
            entries: &[
                ubuf_entry,
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: cs, ty: tex_ro, count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: cs, ty: tex_ro, count: None },
                wgpu::BindGroupLayoutEntry { binding: 7, visibility: cs, ty: tex_wo, count: None },
            ],
        });

        let step_binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &step_buf,
            offset: 0,
            size: wgpu::BufferSize::new(std::mem::size_of::<LiquidStepU>() as u64),
        });
        let mk_bg = |label: &str, sin: &wgpu::TextureView, pin: &wgpu::TextureView, sout: &wgpu::TextureView, pout: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: step_binding.clone() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bed_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(sin) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(pin) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(sout) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(pout) },
                ],
            })
        };
        let bg_ab = mk_bg("liquid-bg-ab", &state_a_view, &phase_a_view, &state_b_view, &phase_b_view);
        let bg_ba = mk_bg("liquid-bg-ba", &state_b_view, &phase_b_view, &state_a_view, &phase_a_view);

        let mk_micro_bg = |label: &str, min: &wgpu::TextureView, mout: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &micro_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: step_binding.clone() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bed_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(min) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(mout) },
                ],
            })
        };
        let micro_bg_ab = mk_micro_bg("liquid-micro-bg-ab", &micro_a_view, &micro_b_view);
        let micro_bg_ba = mk_micro_bg("liquid-micro-bg-ba", &micro_b_view, &micro_a_view);

        let [pipeline, micro_pipeline] = sim_pipelines(device, &bgl, &micro_bgl);
        let lab_bgls = crate::lab::enabled().then(|| (bgl.clone(), micro_bgl.clone()));

        let tex_bytes = 7 * (GRID as u64 * GRID as u64 * 8);
        let bytes = tex_bytes + STEP_STRIDE * MAX_SUBSTEPS as u64;
        Self {
            lab_bgls,
            pipeline,
            micro_pipeline,
            step_buf,
            bed_tex,
            state_tex: state_a,
            phase_tex: phase_a,
            micro_tex: micro_a,
            state_view: state_a_view,
            phase_view: phase_a_view,
            micro_view: micro_a_view,
            bg_ab,
            bg_ba,
            micro_bg_ab,
            micro_bg_ba,
            state: Mutex::new(State {
                inlets: InletWindow::default(),
                bed_provider: None,
                bed_cpu: vec![[0; 4]; (GRID * GRID) as usize],
                strip_buf: vec![[0; 4]; (GRID * 64) as usize],
                origin_cell: None,
                micro_origin_cell: None,
                obs_rev: u64::MAX,
                last_clock: None,
                sim_time: 0.0,
                impulses: Vec::with_capacity(MAX_IMPULSES),
                pending_substeps: 0,
                pending_micro_substeps: 0,
                max_depth_m: 2.5,
                has_coastal: false,
                active: false,
                micro_enabled: true,
                inlet_supply_m: None,
                cooldown_frames: 0,
                last_bed_upload_bytes: 0,
            }),
            bytes,
        }
    }

    /// Cascade 0 final output state texture (`Rgba16Float`, `COPY_SRC` enabled).
    pub fn state_texture(&self) -> &wgpu::Texture {
        &self.state_tex
    }

    /// Cascade 0 final output phase-memory texture (`Rgba16Float`, `COPY_SRC` enabled).
    pub fn phase_texture(&self) -> &wgpu::Texture {
        &self.phase_tex
    }

    /// Cascade 1 micro-ripple final output texture (`Rgba16Float`, `COPY_SRC` enabled).
    pub fn micro_texture(&self) -> &wgpu::Texture {
        &self.micro_tex
    }

    /// Bytes uploaded to `bed_tex` during the most recent `update()` call.
    pub fn last_bed_upload_bytes(&self) -> usize {
        self.state.lock().unwrap().last_bed_upload_bytes
    }

    /// Enable or disable the Cascade 1 micro-ripple solver (`--no-liquid-micro` restores Cascade 0 alone).
    pub fn set_micro_enabled(&self, enabled: bool) {
        self.configure_micro(enabled, None);
    }

    /// Limit inlet drawdown to the accumulated basin fill (0..1), or use steady rain when absent.
    pub fn configure_micro(&self, enabled: bool, fill: Option<f32>) {
        let mut st = self.state.lock().unwrap();
        st.micro_enabled = enabled;
        st.inlet_supply_m = fill.map(|f| f.clamp(0., 1.) * crate::street_pbr::POND_DRAIN_M as f32);
    }

    /// The surface material and fluid solver use the same fitted openings.
    pub fn set_inlet_source(&self, streets: Arc<eo_street::StreetWorld>) {
        self.state.lock().unwrap().inlets = InletWindow { streets: Some(streets), ..Default::default() };
    }

    /// Install the terrain/bathymetry/shoreline source (called once at world load).
    pub fn set_bed_source(&self, src: LiquidBedSource) {
        let mut st = self.state.lock().unwrap();
        st.bed_provider = Some(BedProvider::Source(src));
        st.origin_cell = None;
        st.micro_origin_cell = None;
    }

    /// Install a custom analytical bed sampler `(wx, wz) -> [bed_y, shore_signed, beach_01, obs_sdf]`
    /// (for GPU verification tests and custom water bodies).
    pub fn set_bed_sampler(&self, sea_level_y: f32, has_coastal: bool, sampler: CustomBedFn) {
        let mut st = self.state.lock().unwrap();
        st.bed_provider = Some(BedProvider::Custom { sea_level_y, has_coastal, sampler });
        st.origin_cell = None;
        st.micro_origin_cell = None;
    }

    /// Replace dynamic per-frame impulses (player shoes/feet, boats, tires, waterfowl).
    pub fn set_impulses(&self, impulses: &[LiquidImpulse]) {
        let mut st = self.state.lock().unwrap();
        st.impulses.clear();
        let n = impulses.len().min(MAX_IMPULSES);
        st.impulses.extend_from_slice(&impulses[..n]);
    }

    /// Update sliding windows, toroidal dirty-strip bed map, and compute uniforms for this frame.
    /// Returns the two `Look.lx` rows `[LX_LIQUID_0, LX_LIQUID_1]`.
    pub fn update(
        &self,
        queue: &wgpu::Queue,
        cam: &Camera,
        enabled: bool,
        world_clock: f64,
        storm: f32,
        rain: f32,
        wind_xz: [f32; 2],
        swell_hs: f32,
        extra_impulses: &[LiquidImpulse],
    ) -> [[f32; 4]; 2] {
        let mut st = self.state.lock().unwrap();
        st.last_bed_upload_bytes = 0;
        if !enabled || cam.eye.y > MAX_ALT_M {
            st.pending_substeps = 0;
            st.pending_micro_substeps = 0;
            st.active = false;
            st.cooldown_frames = 0;
            return [[0.0; 4]; 2];
        }
        let Some(provider) = st.bed_provider.clone() else {
            st.pending_substeps = 0;
            st.pending_micro_substeps = 0;
            st.active = false;
            return [[0.0; 4]; 2];
        };

        let half_cells = (GRID / 2) as i32;
        let cx = (cam.eye.x / CELL_M).floor() as i32 - half_cells;
        let cz = (cam.eye.z / CELL_M).floor() as i32 - half_cells;
        let origin_x = cx as f32 * CELL_M;
        let origin_z = cz as f32 * CELL_M;

        // Combine stored impulses (player/boats/actors) with caller extra impulses.
        let mut imp_arr = [LiquidImpulse::default(); MAX_IMPULSES];
        let mut count = 0usize;
        for &imp in st.impulses.iter().chain(extra_impulses.iter()) {
            if count >= MAX_IMPULSES {
                break;
            }
            if imp.vel_s[3] > 0.0 {
                imp_arr[count] = imp;
                count += 1;
            }
        }

        let inland_fast = provider.is_inland_fast(origin_x, origin_z);
        let near_lake = inland_fast && provider.near_inland_water(origin_x, origin_z);
        if !inland_fast || rain >= 0.01 || count > 0 || near_lake {
            st.cooldown_frames = 240;
        }
        // Zero-cost fast-skip on dry inland city streets when no rain, no lakes in window,
        // no active dynamic impulses, and any prior ripple ring-down has settled.
        if inland_fast && rain < 0.01 && count == 0 && !near_lake {
            if st.cooldown_frames == 0 {
                st.pending_substeps = 0;
                st.pending_micro_substeps = 0;
                st.has_coastal = false;
                st.active = false;
                return [[0.0; 4]; 2];
            }
            st.cooldown_frames -= 1;
        }

        let obs_rev = eo_water::obstacles::revision();
        let (shift_x, shift_z, reset_init) = match st.origin_cell {
            Some([ox, oz]) => {
                let dx = cx - ox;
                let dz = cz - oz;
                if dx.abs() >= 64 || dz.abs() >= 64 || !st.active {
                    (0, 0, true)
                } else {
                    (dx, dz, false)
                }
            }
            None => (0, 0, true),
        };

        // Update toroidal `bed_tex` ONLY for newly exposed dirty strips (typically 2-4 KB vs 512 KB).
        let need_bed = reset_init || shift_x != 0 || shift_z != 0 || st.obs_rev != obs_rev;
        if need_bed {
            let n = GRID as usize;
            st.has_coastal = !inland_fast;

            let local_obs: Vec<eo_water::obstacles::Obstacle> = if inland_fast || matches!(provider, BedProvider::Custom { .. }) {
                Vec::new()
            } else {
                let all = eo_water::obstacles::get();
                let min_x = origin_x as f64 - 16.0;
                let max_x = (origin_x + SPAN_M) as f64 + 16.0;
                let min_z = origin_z as f64 - 16.0;
                let max_z = (origin_z + SPAN_M) as f64 + 16.0;
                all.iter()
                    .copied()
                    .filter(|o| o.x + o.radius >= min_x && o.x - o.radius <= max_x && o.z + o.radius >= min_z && o.z - o.radius <= max_z)
                    .collect()
            };

            let full_rebuild = reset_init || st.obs_rev != obs_rev || st.origin_cell.is_none();
            if full_rebuild {
                let mut max_d = 0.0_f32;
                for iz in 0..n {
                    let gz = cz + iz as i32;
                    let tz = gz.rem_euclid(GRID as i32) as usize;
                    let wz = (gz as f64 + 0.5) * CELL_M as f64;
                    let row = tz * n;
                    for ix in 0..n {
                        let gx = cx + ix as i32;
                        let tx = gx.rem_euclid(GRID as i32) as usize;
                        let wx = (gx as f64 + 0.5) * CELL_M as f64;
                        let (cell, depth) = provider.sample_cell(wx, wz, &local_obs, inland_fast);
                        st.bed_cpu[row + tx] = cell;
                        if depth > max_d {
                            max_d = depth;
                        }
                    }
                }
                st.max_depth_m = max_d.clamp(2.0, 16.0);
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.bed_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(&st.bed_cpu),
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(GRID * 8), rows_per_image: Some(GRID) },
                    wgpu::Extent3d { width: GRID, height: GRID, depth_or_array_layers: 1 },
                );
                st.last_bed_upload_bytes = n * n * 8;
            } else {
                let [ox, oz] = st.origin_cell.unwrap();
                let mut uploaded = 0usize;
                let mut strip_max_d = st.max_depth_m;

                // 1) Newly exposed Z rows (full 256-wide toroidal rows -> 1 or 2 contiguous row-strip uploads)
                if shift_z != 0 {
                    let (gz0, count_z) = if shift_z > 0 {
                        (oz + GRID as i32, shift_z as usize)
                    } else {
                        (cz, (-shift_z) as usize)
                    };
                    for k in 0..count_z {
                        let gz = gz0 + k as i32;
                        let tz = gz.rem_euclid(GRID as i32) as usize;
                        let wz = (gz as f64 + 0.5) * CELL_M as f64;
                        let row = tz * n;
                        for ix in 0..n {
                            let gx = cx + ix as i32;
                            let tx = gx.rem_euclid(GRID as i32) as usize;
                            let wx = (gx as f64 + 0.5) * CELL_M as f64;
                            let (cell, depth) = provider.sample_cell(wx, wz, &local_obs, inland_fast);
                            st.bed_cpu[row + tx] = cell;
                            if depth > strip_max_d {
                                strip_max_d = depth;
                            }
                        }
                    }
                    let tz0 = gz0.rem_euclid(GRID as i32) as usize;
                    let first_h = count_z.min(n - tz0);
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &self.bed_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d { x: 0, y: tz0 as u32, z: 0 },
                            aspect: wgpu::TextureAspect::All,
                        },
                        bytemuck::cast_slice(&st.bed_cpu[tz0 * n..(tz0 + first_h) * n]),
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(GRID * 8), rows_per_image: Some(first_h as u32) },
                        wgpu::Extent3d { width: GRID, height: first_h as u32, depth_or_array_layers: 1 },
                    );
                    uploaded += n * first_h * 8;
                    if first_h < count_z {
                        let rem_h = count_z - first_h;
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &self.bed_tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            bytemuck::cast_slice(&st.bed_cpu[0..rem_h * n]),
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(GRID * 8), rows_per_image: Some(rem_h as u32) },
                            wgpu::Extent3d { width: GRID, height: rem_h as u32, depth_or_array_layers: 1 },
                        );
                        uploaded += n * rem_h * 8;
                    }
                }

                // 2) Newly exposed X columns (skipping Z rows already sampled above)
                if shift_x != 0 {
                    let (gx0, count_x) = if shift_x > 0 {
                        (ox + GRID as i32, shift_x as usize)
                    } else {
                        (cx, (-shift_x) as usize)
                    };
                    let gz_lo = cz.max(oz);
                    let gz_hi = (cz + GRID as i32).min(oz + GRID as i32);
                    for gz in gz_lo..gz_hi {
                        let tz = gz.rem_euclid(GRID as i32) as usize;
                        let wz = (gz as f64 + 0.5) * CELL_M as f64;
                        let row = tz * n;
                        for k in 0..count_x {
                            let gx = gx0 + k as i32;
                            let tx = gx.rem_euclid(GRID as i32) as usize;
                            let wx = (gx as f64 + 0.5) * CELL_M as f64;
                            let (cell, depth) = provider.sample_cell(wx, wz, &local_obs, inland_fast);
                            st.bed_cpu[row + tx] = cell;
                            if depth > strip_max_d {
                                strip_max_d = depth;
                            }
                        }
                    }
                    let tx0 = gx0.rem_euclid(GRID as i32) as usize;
                    let first_w = count_x.min(n - tx0);
                    let spans = if first_w < count_x {
                        [(tx0, first_w), (0, count_x - first_w)]
                    } else {
                        [(tx0, first_w), (0, 0)]
                    };
                    let State { bed_cpu, strip_buf, .. } = &mut *st;
                    for (x_start, w) in spans {
                        if w == 0 {
                            continue;
                        }
                        let need = w * n;
                        if strip_buf.len() < need {
                            strip_buf.resize(need, [0; 4]);
                        }
                        for tz in 0..n {
                            let src_off = tz * n + x_start;
                            let dst_off = tz * w;
                            strip_buf[dst_off..dst_off + w].copy_from_slice(&bed_cpu[src_off..src_off + w]);
                        }
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &self.bed_tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d { x: x_start as u32, y: 0, z: 0 },
                                aspect: wgpu::TextureAspect::All,
                            },
                            bytemuck::cast_slice(&strip_buf[..need]),
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some((w * 8) as u32), rows_per_image: Some(GRID) },
                            wgpu::Extent3d { width: w as u32, height: GRID, depth_or_array_layers: 1 },
                        );
                        uploaded += need * 8;
                    }
                }

                st.max_depth_m = strip_max_d.clamp(2.0, 16.0);
                st.last_bed_upload_bytes = uploaded;
            }

            st.origin_cell = Some([cx, cz]);
            st.obs_rev = obs_rev;
        }

        // Cascade 1 micro-ripple sliding window (0.125 m cells = exact 1/6 of Cascade 0)
        let micro_half = (MICRO_GRID / 2) as i32;
        let micro_cx = (cam.eye.x / MICRO_CELL_M).floor() as i32 - micro_half;
        let micro_cz = (cam.eye.z / MICRO_CELL_M).floor() as i32 - micro_half;
        let micro_origin_x = micro_cx as f32 * MICRO_CELL_M;
        let micro_origin_z = micro_cz as f32 * MICRO_CELL_M;
        let rx = ((micro_cx + micro_half) - 6 * (cx + half_cells)).clamp(0, 5);
        let rz = ((micro_cz + micro_half) - 6 * (cz + half_cells)).clamp(0, 5);
        let micro_pack = (rx + rz * 8) as f32;

        let run_micro = st.micro_enabled;
        let (micro_shift_x, micro_shift_z, micro_reset) = if !run_micro {
            st.micro_origin_cell = None;
            (0, 0, true)
        } else {
            let res = match st.micro_origin_cell {
                Some([mox, moz]) if !reset_init => {
                    let mdx = micro_cx - mox;
                    let mdz = micro_cz - moz;
                    if mdx.abs() >= 128 || mdz.abs() >= 128 {
                        (0, 0, true)
                    } else {
                        (mdx, mdz, false)
                    }
                }
                _ => (0, 0, true),
            };
            st.micro_origin_cell = Some([micro_cx, micro_cz]);
            res
        };

        // Advance simulation clock cleanly (supports both live frames and deterministic clip/test clocks).
        let frame_dt = match st.last_clock {
            Some(prev) if world_clock > prev => ((world_clock - prev) as f32).clamp(1.0 / 240.0, 1.0 / 30.0),
            _ => 1.0 / 60.0,
        };
        st.last_clock = Some(world_clock);
        if world_clock > 0.0 && (reset_init || (world_clock - st.sim_time).abs() > 2.0) {
            st.sim_time = world_clock;
        }

        // CFL-safe even substep count for true `sqrt(g * h)` wave speed up to 16 m depth.
        // Cap `reset_init` at 4 substeps (down from 6) to trim initial-frame spikes cleanly.
        let substeps = if reset_init {
            4
        } else if st.has_coastal {
            let c_max = (9.81_f32 * st.max_depth_m.clamp(2.0, 16.0)).sqrt() + 4.5;
            let dt_cfl = 0.42 * CELL_M / (2.0 * c_max);
            let needed = (frame_dt / dt_cfl).ceil().max(2.0) as usize;
            ((needed + 1) & !1).clamp(2, MAX_SUBSTEPS)
        } else {
            2
        };
        let sub_dt = if reset_init {
            let c_max = (9.81_f32 * st.max_depth_m.clamp(2.0, 16.0)).sqrt() + 4.5;
            (0.40 * CELL_M / (2.0 * c_max)).min(0.011)
        } else {
            frame_dt / substeps as f32
        };
        let micro_substeps = if run_micro { 2 } else { 0 };
        let micro_dt = frame_dt * 0.5;

        let gs = eo_data::groundscale::scale();
        let ocean_bay = (OCEAN_X_BAY_1TO1 * gs) as f32;
        let ocean_pac = (OCEAN_X_PACIFIC_1TO1 * gs) as f32;
        let (inlet_count, inlets) = if run_micro && rain > 0.0 && st.inlet_supply_m != Some(0.0) {
            st.inlets.near(cam.eye.x as f64, cam.eye.z as f64)
        } else {
            (0, [[[0.0; 4]; 2]; 4])
        };
        let bed_mod = [cx.rem_euclid(GRID as i32), cz.rem_euclid(GRID as i32), i32::from(run_micro), inlet_count];
        let sea_y = provider.sea_level_y() + eo_water::tide::offset_m() as f32; // (`--real-tide`, WA2) the still water at the tide's level

        for s in 0..substeps {
            let t_now = (st.sim_time + s as f64 * sub_dt as f64) as f32;
            let u = LiquidStepU {
                grid: [origin_x, origin_z, CELL_M, sea_y],
                time: [sub_dt, t_now, storm.clamp(0.0, 1.0), rain.clamp(0.0, 1.0)],
                env: [wind_xz[0], wind_xz[1], swell_hs.max(0.0), count as f32],
                shift: if s == 0 { [shift_x, shift_z, i32::from(reset_init), 0] } else { [0, 0, 0, s as i32] },
                bed_mod,
                ocean: [ocean_bay, ocean_pac, gs as f32, st.inlet_supply_m.unwrap_or(-1.0)],
                micro_grid: [micro_origin_x, micro_origin_z, MICRO_CELL_M, micro_dt],
                micro_shift: if s == 0 { [micro_shift_x, micro_shift_z, i32::from(micro_reset), 0] } else { [0, 0, 0, s as i32] },
                impulses: imp_arr,
                inlets,
            };
            queue.write_buffer(&self.step_buf, s as u64 * STEP_STRIDE, bytemuck::bytes_of(&u));
        }
        st.sim_time += substeps as f64 * sub_dt as f64;
        st.pending_substeps = substeps;
        st.pending_micro_substeps = micro_substeps;
        st.active = true;

        [
            [origin_x, origin_z, 1.0 / SPAN_M, sea_y],
            [micro_pack, CELL_M, if st.has_coastal { 1.0 } else { 0.0 }, if run_micro { 2.0 } else { 1.0 }],
        ]
    }

    /// Encode the queued ping-pong compute substeps (`A -> B -> A`) for Cascade 0 and
    /// optional Cascade 1 into `enc`, writing GPU timestamps (`Q_LIQUID_SIM`) when provided.
    /// Must be recorded BEFORE the opaque city pass so beach sand, lakes, puddles,
    /// and ocean water all sample the updated current-frame fluid state.
    pub fn encode_compute(&self, enc: &mut wgpu::CommandEncoder, ts: Option<(&wgpu::QuerySet, u32)>) {
        let (substeps, micro_substeps) = {
            let mut st = self.state.lock().unwrap();
            let n = st.pending_substeps;
            let m = st.pending_micro_substeps;
            st.pending_substeps = 0;
            st.pending_micro_substeps = 0;
            (n, m)
        };
        let total = substeps + micro_substeps;
        if total == 0 {
            if let Some((q, b)) = ts {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("liquid-sim (idle)"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: q,
                        beginning_of_pass_write_index: Some(b),
                        end_of_pass_write_index: Some(b + 1),
                    }),
                });
            }
            return;
        }
        debug_assert_eq!(substeps % 2, 0, "substeps must be even so state_a/phase_a hold final output");
        debug_assert_eq!(micro_substeps % 2, 0, "micro_substeps must be even so micro_a holds final output");
        let wg = GRID / 8;
        let tw = ts.map(|(q, b)| wgpu::ComputePassTimestampWrites {
            query_set: q,
            beginning_of_pass_write_index: Some(b),
            end_of_pass_write_index: Some(b + 1),
        });
        // Encode all Cascade 0 and Cascade 1 ping-pong dispatches in one compute pass
        // (WebGPU tracks compute resource barriers per-dispatch; keeps Metal encoder
        // overhead minimal and ensures begin+end GPU timestamps always resolve together).
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("liquid-sim"),
            timestamp_writes: tw,
        });
        if substeps > 0 {
            pass.set_pipeline(&self.pipeline);
            for s in 0..substeps {
                let bg = if s % 2 == 0 { &self.bg_ab } else { &self.bg_ba };
                let offset = (s as u64 * STEP_STRIDE) as u32;
                pass.set_bind_group(0, bg, &[offset]);
                pass.dispatch_workgroups(wg, wg, 1);
            }
        }
        if micro_substeps > 0 {
            pass.set_pipeline(&self.micro_pipeline);
            for s in 0..micro_substeps {
                let bg = if s % 2 == 0 { &self.micro_bg_ab } else { &self.micro_bg_ba };
                let offset = (s as u64 * STEP_STRIDE) as u32;
                pass.set_bind_group(0, bg, &[offset]);
                pass.dispatch_workgroups(wg, wg, 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use wgpu::naga;

    #[test]
    fn liquid_sim_wgsl_validates() {
        let src = crate::wgsl!("liquid_sim.wgsl");
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("liquid_sim.wgsl: {}", e.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).expect("liquid_sim.wgsl must validate");
    }

    /// CPU mirror of the 2nd-order MUSCL + Audusse (2004) hydrostatic flux + centered bed source
    /// verifying exact lake-at-rest preservation on a sloped beach & dry land transition.
    #[test]
    fn audusse_hydrostatic_preserves_lake_at_rest() {
        let g = 9.81_f32;
        let eta = -0.55_f32;
        let b_l2 = -1.40_f32;
        let b_l = -1.10_f32;
        let b_c = -0.80_f32;
        let b_r = -0.40_f32; // dry land on right!
        let minmod = |a: f32, b: f32| if a * b <= 0.0 { 0.0 } else if a.abs() < b.abs() { a } else { b };

        // Case 1: Wet-to-dry shoreline cell (1st-order Audusse fallback)
        let h_l = (eta - b_l).max(0.0);
        let h_c = (eta - b_c).max(0.0);
        let h_r = (eta - b_r).max(0.0);
        let face = |hc: f32, bc: f32, hn: f32, bn: f32| {
            let bstar = bc.max(bn);
            let hcs = (bc + hc - bstar).max(0.0);
            let hns = (bn + hn - bstar).max(0.0);
            let smax = (g * hcs).sqrt().max((g * hns).sqrt());
            let fh = -0.5 * smax * (hns - hcs);
            let fhu = 0.25 * g * (hcs * hcs + hns * hns);
            (fh, fhu, hcs)
        };
        let (fh_r, fhu_r, hc_r) = face(h_c, b_c, h_r, b_r);
        let (fh_l, fhu_l, _) = face(h_l, b_l, h_c, b_c);
        let hc_l = (b_c + h_c - b_c.max(b_l)).max(0.0);
        let sx_src = 0.5 * g * (hc_r * hc_r - hc_l * hc_l);
        assert!(fh_r.abs() < 1e-6 && fh_l.abs() < 1e-6, "mass flux must vanish at rest: {fh_r}, {fh_l}");
        let momentum_rhs = (fhu_r - fhu_l) - sx_src;
        assert!(momentum_rhs.abs() < 1e-5, "hydrostatic momentum balance must vanish at rest: {momentum_rhs}");

        // Case 2: Fully wet 2nd-order MUSCL sloped interior cell (non-uniform slope)
        let sb = minmod(b_c - b_l, b_l - b_l2);
        let bm = b_l - 0.5 * sb;
        let bp = b_l + 0.5 * sb;
        let hm = eta - bm;
        let hp = eta - bp;
        let bstar_r = bp.max(b_c);
        let bstar_l = bm.max(b_l2);
        let h_r_star = (eta - bstar_r).max(0.0);
        let h_l_star = (eta - bstar_l).max(0.0);
        let sx2 = 0.5 * g * (h_r_star * h_r_star - hp * hp + hm * hm - h_l_star * h_l_star) - 0.5 * g * (hp + hm) * (bp - bm);
        let f_diff = 0.5 * g * (h_r_star * h_r_star - h_l_star * h_l_star);
        assert!((f_diff - sx2).abs() < 1e-5, "2nd-order MUSCL Audusse source must cancel flux at rest: {}", f_diff - sx2);
    }

    #[test]
    fn liquid_physics_shaders_validate_and_stay_out_of_far_and_props() {
        let validate = |label: &str, src: &str| {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        };
        // Cover both the live and static beach film, including the far pass
        // where shore optics must work without access to the local simulation.
        for (on, micro, wave_optics) in [(true, true, false), (true, false, false), (false, false, false), (true, true, true), (false, false, true)] {
            let f = crate::look::ShaderFeatures { liquid_physics: on, liquid_micro: micro, wave_optics, park_materials: true, ..crate::look::ShaderFeatures::NONE };
            crate::look::with_shader_features(f, || {
                let city = crate::look::city_shader_source();
                assert_eq!(city.contains("lx_liquid_state, lk_ao_samp"), on, "city near shader liquid_physics={on}");
                assert_eq!(city.contains("lx_liquid_micro, lk_ao_samp"), on && micro, "city near shader liquid_micro={micro}");
                validate(&format!("city (liquid_physics={on}, micro={micro}, wave_optics={wave_optics})"), &city);

                let far = crate::look::city_shader_source_far();
                assert!(!far.contains("lx_liquid_state, lk_ao_samp"), "far shader must never pull in liquid sampling");
                assert!(!far.contains("lx_liquid_micro"), "far shader must never pull in liquid micro sampling");
                validate(&format!("city_far (liquid_physics={on}, micro={micro}, wave_optics={wave_optics})"), &far);

                let bits = crate::water::ShaderBits { features: crate::water::FEAT_ALL, parts: eo_water::switches::ALL, debug: 0.0, optics: false };
                let common = crate::water::common_source(false, bits);
                let ppr = format!("{common}\n{}", crate::wgsl!("water_ppr.wgsl"));
                validate(&format!("water_ppr (liquid_physics={on})"), &ppr);

                let o = crate::look::LookOptions { liquid_physics: on, liquid_micro: micro, wave_optics, ..Default::default() };
                let wsrc = crate::water::draw_source(&common, &o);
                assert_eq!(wsrc.contains("lx_liquid_phase, w_clamp"), on, "water shader liquid_physics={on}");
                validate(&format!("water (liquid_physics={on}, wave_optics={wave_optics})"), &wsrc);
            });
        }
    }
}
