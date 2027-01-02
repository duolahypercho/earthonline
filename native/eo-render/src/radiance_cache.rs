//! Cascaded world-space multi-bounce DDGI radiance cache (`--radiance-cache`,
//! Phase 3 of the unified global lighting architecture).
//!
//! Camera-centered 3-cascade toroidal clipmap of diffuse irradiance & Chebyshev
//! visibility probes updated via hardware ray queries (`RtScene`, `@group(0)`):
//!
//! * **Cascade 0 (Near / Interior):** `24 x 10 x 24` (`5,760` probes), `2.5 m`
//!   spacing (`60 x 25 x 60 m`) — rooms, corridors, storefronts, alleys, stairs.
//! * **Cascade 1 (Block / Street):** `24 x 10 x 24` (`5,760` probes), `8.0 m`
//!   spacing (`192 x 80 x 192 m`) — intersections, plazas, avenues, concourses.
//! * **Cascade 2 (District / Skyline):** `24 x 8 x 24` (`4,608` probes), `28.0 m`
//!   spacing (`672 x 224 x 672 m`) — downtown canyons, hills, waterfront, bridges.
//!
//! Total = `16,128` probes across 3 `D2Array` layers in Metal-safe filterable +
//! storage `Rgba16Float` atlases (`2400 x 240 x 3` irradiance + `3360 x 336 x 3`
//! visibility moments). Zero GPU reallocation occurs on camera motion: scrolling
//! advances integer toroidal coordinates and resets only the freshly exposed
//! boundary slices.
//!
//! Consumers (`rt_gi.wgsl`, `rt_reflect.wgsl`, `rt_composite.wgsl`, and
//! `radiance_cache.wgsl`'s own recursive multi-bounce trace) sample via
//! `radiance_cache_sample.wgsl` — never bound to city/prop/agent fragment
//! pipelines so Apple Metal fragment buffer limits remain untouched.

use crate::rt_gi::lumen::hit_cache::{self, LocalSources};
use crate::rt_scene::RtScene;
use glam::{Quat, Vec3};
use std::collections::VecDeque;
use std::sync::Mutex;
use wgpu::util::DeviceExt;

/// Number of nested toroidal clipmap cascades.
pub const CASCADES: usize = 3;

/// `--local-light-updates` (lab toggle `local_light_updates`): with the native cache, a changed
/// static set keeps every probe's result; the motion guard revokes the probes whose rays now hit
/// something else, and those near the change are traced first.
pub const LOCAL_LIGHT_SWITCHES: [&str; 2] = ["--local-light-updates", "--no-local-light-updates"];

pub fn accepts_local_light(arg: &str) -> bool {
    LOCAL_LIGHT_SWITCHES.contains(&arg)
}

pub(crate) fn local_light_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        std::env::args().filter(|a| accepts_local_light(a)).last().is_some_and(|a| a == LOCAL_LIGHT_SWITCHES[0])
    });
    crate::lab::toggle_bool("local_light_updates", on)
}

pub const MOTION_REFRESH_SWITCHES: [&str; 2] =
    ["--lumen-motion-refresh", "--no-lumen-motion-refresh"];

// Compile the pinned placement module and the Earth scheduling hook in
// one scope. This lets the hook give a slot priority without exposing
// mutable slot or bucket storage to the rest of the renderer.
#[path = "lumen/radiance_holes.rs"]
mod holes;

macro_rules! placement_with_refresh {
    (#[path = $port:literal] mod $module:ident; $($extension:item)*) => {
        mod $module {
            include!($port);
            $($extension)*
        }
    };
}

placement_with_refresh! {
    #[path = "lumen/radiance_placement.rs"]
    mod placement;

    impl Clipmaps {
        // Promote only the CPU scheduling dates. None of these entries
        // can suppress a reset on a ring wrap or bypass the GPU motion veto.
        pub(super) fn prioritize_near(&mut self, eye: Vec3) -> Option<u64> {
            if self.restart {
                return None;
            }
            let dims = CASCADE_DIMS[0];
            let first = origin(eye, 0);
            let mut age = 0;
            for z in -1..=2 {
                for y in -1..=2 {
                    for x in -1..=2 {
                        let world = std::array::from_fn(|a| {
                            first[a] + (dims[a] / 2) as i32 + [x, y, z][a]
                        });
                        let t = std::array::from_fn(|a| toroidal_wrap(world[a], dims[a]));
                        let cell = &mut self.slots[probe_flat_index(0, t)];
                        if cell.world == world && cell.traced != 0 {
                            age = age.max(self.frames + 1 - cell.traced);
                            cell.traced = 0;
                        }
                    }
                }
            }
            Some(age)
        }

        #[cfg(test)]
        pub(super) fn owner(&self, slot: usize) -> ([i32; 3], u64) {
            let cell = self.slots[slot];
            (cell.world, cell.traced)
        }
    }
}

#[derive(Default)]
struct MotionRefresh {
    enabled: bool,
    cells: usize,
}

impl MotionRefresh {
    fn for_launch(args: &[String]) -> Self {
        let pair = MOTION_REFRESH_SWITCHES;
        let enabled = args.iter().rev().find(|arg| pair.contains(&arg.as_str()))
            .is_some_and(|arg| arg == pair[0]);
        Self { enabled, cells: 0 }
    }

    fn schedule(
        &mut self, grid: &mut placement::Clipmaps, eye: Vec3, budget: usize,
        reset: &mut Vec<u32>, updates: &mut Vec<[u32; 4]>,
    ) -> (usize, usize) {
        // All 64 C0 cells lie within squared scheduling distance 12.
        // Even a full scroll has at most 7³ + 3³ + 1 candidates that
        // close across C0/C1/C2. They fit without evicting any issued
        // ticket, and the normal sweep retains the rest of the budget.
        const { assert!(MAX_ACTIVE_PROBES >= 343 + 27 + 1); }
        let promoted = if self.enabled && grid.source.current_revalidation && budget >= MAX_ACTIVE_PROBES {
            grid.prioritize_near(eye)
        } else {
            None
        };
        let counts = grid.step(eye, budget, reset, updates);
        grid.max_age = grid.max_age.max(promoted.unwrap_or(0));
        self.cells = if promoted.is_some() { 64 } else { 0 };
        counts
    }
}

#[cfg(test)]
mod motion_tests {
    use super::*;

    fn runtime() -> RcRuntimeState {
        RcRuntimeState {
            native: Some(Box::default()),
            room_revision: None,
            far_bounds: [0.; 2],
            motion: MotionRefresh::for_launch(&[MOTION_REFRESH_SWITCHES[0].into()]),
            scheduler: ProbeScheduler::new(),
            adaptive: AdaptiveConvergence::new(),
            scratch_resets: vec![],
            scratch_updates: vec![],
            changed: vec![],
            stats: RadianceCacheStats::default(),
            converge_frames: 0,
        }
    }

    fn update(state: &mut RcRuntimeState, scene: (u64, u64, u64), power: bool) -> bool {
        update_editor(state, scene, power, None)
    }

    fn update_editor(state: &mut RcRuntimeState, scene: (u64, u64, u64), power: bool, editor: hit_cache::EditorSources) -> bool {
        update_sources(state, scene, power, LocalSources { editor, room: 0 })
    }

    fn update_sources(state: &mut RcRuntimeState, scene: (u64, u64, u64), power: bool, sources: LocalSources) -> bool {
        let revalidate = state.observe_source(scene, Some(power), None, sources);
        let grid = state.native.as_mut().unwrap();
        state.motion.schedule(grid, Vec3::ZERO, MAX_ACTIVE_PROBES,
            &mut state.scratch_resets, &mut state.scratch_updates);
        assert_eq!(grid.source.current_revalidation, revalidate);
        revalidate
    }

    #[test]
    fn lumen_far_field_changes_reset_the_probe_basis_before_motion() {
        let mut state = runtime();
        assert!(!update(&mut state, (1, 1, 0), true));
        for bounds in [[404., 1500.], [480., 1500.], [0.; 2]] {
            state.observe_far_bounds(bounds);
            assert!(!update(&mut state, (1, 2, 0), true));
            assert_eq!(state.scratch_resets.len(), TOTAL_PROBES);
            assert_eq!(state.native.as_ref().unwrap().source.reset_reason, Some("distant environment changed"));
            state.observe_far_bounds(bounds);
            assert!(update(&mut state, (1, 3, 0), true));
            assert!(state.scratch_resets.is_empty());
        }
    }

    #[test]
    fn lumen_radiance_cache_external_reset_skips_previous_world_motion() {
        let mut state = runtime();
        assert!(!update(&mut state, (1, 1, 0), true));
        assert!(update(&mut state, (1, 2, 0), true));
        state.invalidate("world reset");
        assert!(!update(&mut state, (1, 3, 1), true));
        let grid = state.native.as_ref().unwrap();
        assert_eq!(grid.source.last_reset, grid.frames);
        assert_eq!(grid.source.stable_frames, 0);
        assert_eq!(grid.source.revalidated, 1);
        assert_eq!((state.scratch_resets.len(), state.motion.cells), (TOTAL_PROBES, 0));
        assert!(update(&mut state, (1, 4, 1), true));
        let grid = state.native.as_ref().unwrap();
        assert_eq!(grid.source.revalidated, 2);
        assert_eq!(grid.source.stable_frames, 1);
        assert_eq!((state.scratch_resets.len(), state.motion.cells), (0, 64));
    }

    #[test]
    fn lumen_radiance_cache_unavailable_frames_coalesce_and_keep_latest_reason() {
        let mut state = runtime();
        assert!(!update(&mut state, (1, 1, 0), true));
        state.invalidate("world reset");
        state.invalidate("scene unavailable");
        state.invalidate("scene unavailable");
        let grid = state.native.as_ref().unwrap();
        assert_eq!((grid.frames, grid.resets, grid.source.last_reset), (1, 1, 2));
        assert!(grid.source.report()["static_epoch"].is_null());
        assert!(!update(&mut state, (2, 1, 0), false));
        let grid = state.native.as_ref().unwrap();
        assert_eq!(grid.source.reset_reason, Some("scene unavailable"));
        assert_eq!((grid.frames, grid.resets, grid.source.stable_frames), (2, 1, 0));
        assert_eq!(state.scratch_resets.len(), TOTAL_PROBES);
        assert!(!update(&mut state, (2, 1, 0), false));
        assert!(state.scratch_resets.is_empty());
        assert_eq!(state.native.as_ref().unwrap().source.stable_frames, 1);
    }

    #[test]
    fn lumen_radiance_cache_editor_lamp_and_undo_clear_before_the_next_gather() {
        use crate::sky::GpuLight;
        let lamp = GpuLight {
            pos: [2., 4., 1.], intensity: 200., color: [1., 0.6, 0.25], range: 8.,
            ..Default::default()
        };
        let off = GpuLight { intensity: 0., ..lamp };
        let moved = GpuLight { pos: [2., 4., 6.], ..lamp };
        let tinted = GpuLight { color: [0.5, 0.9, 1.], ..moved };
        let mut state = runtime();
        state.native.as_mut().unwrap().source.local = true;
        assert!(!update(&mut state, (1, 1, 0), true));
        assert!(update_editor(&mut state, (1, 2, 0), true, GpuLight::editor_sources(vec![off])));
        assert!(state.scratch_resets.is_empty());

        // Same camera, power, sky and geometry. A retained depth cannot
        // distinguish these edits. The cold frame must clear all old slots.
        let mut build = 2;
        let changes = [vec![lamp], vec![moved], vec![tinted], vec![lamp], vec![]];
        for (i, lights) in changes.into_iter().enumerate() {
            let sources = GpuLight::editor_sources(lights.clone());
            assert!(!update_editor(&mut state, (1, build, 0), true, sources.clone()));
            let grid = state.native.as_ref().unwrap();
            assert_eq!(grid.source.reset_reason, Some("editor lights changed"));
            assert_eq!(grid.source.last_reset, grid.frames);
            assert_eq!((grid.resets, grid.source.stable_frames), (i as u64 + 1, 0));
            assert_eq!((state.scratch_resets.len(), state.motion.cells), (TOTAL_PROBES, 0));

            // Reusing the upload, then publishing equal values under another
            // revision while traffic moves, must not starve convergence.
            assert!(!update_editor(&mut state, (1, build, 0), true, sources));
            assert!(state.scratch_resets.is_empty());
            build += 1;
            let same = GpuLight::editor_sources(lights);
            assert!(update_editor(&mut state, (1, build, 0), true, same));
            assert!(state.scratch_resets.is_empty());
            assert_eq!(state.native.as_ref().unwrap().source.stable_frames, 2);
        }

        // The first upload after an external reset establishes a baseline.
        state.invalidate("world reset");
        let initial = GpuLight::editor_sources(vec![lamp]);
        assert!(!update_editor(&mut state, (2, 1, 0), true, initial.clone()));
        assert_eq!(state.native.as_ref().unwrap().source.reset_reason, Some("world reset"));
        assert!(!update_editor(&mut state, (2, 1, 0), true, initial));
        assert!(state.scratch_resets.is_empty());
    }

    #[test]
    fn lumen_radiance_cache_room_switch_clears_after_idle_then_retains() {
        let mut state = runtime();
        state.native.as_mut().unwrap().source.local = true;
        let room = |revision| LocalSources { room: revision, editor: None };
        assert!(!update_sources(&mut state, (1, 1, 0), true, room(3)));
        assert!(update_sources(&mut state, (1, 2, 0), true, room(3)));
        assert!(state.scratch_resets.is_empty());
        // Two switches while idle. A new build on the same static scene
        // would usually request motion revalidation and retain old light.
        assert!(!update_sources(&mut state, (1, 3, 0), true, room(5)));
        let grid = state.native.as_ref().unwrap();
        assert_eq!(grid.source.reset_reason, Some("room lights changed"));
        assert_eq!((state.scratch_resets.len(), state.motion.cells), (TOTAL_PROBES, 0));
        assert!(update_sources(&mut state, (1, 4, 0), true, room(5)));
        assert!(state.scratch_resets.is_empty());
        assert_eq!(state.native.as_ref().unwrap().resets, 1);
        state.invalidate("world reset");
        assert!(!update_sources(&mut state, (2, 1, 0), true, room(6)));
        assert_eq!(state.native.as_ref().unwrap().source.reset_reason, Some("world reset"));
    }

    #[test]
    fn lumen_radiance_cache_editor_lamps_leave_the_ordinary_cache_alone() {
        use crate::sky::GpuLight;
        let mut state = runtime();
        state.native = None;
        let lamp = GpuLight { intensity: 200., ..Default::default() };
        for sources in [None, GpuLight::editor_sources(vec![lamp]), None] {
            let next = LocalSources { editor: sources, room: 1 };
            assert!(!state.observe_source((1, 1, 0), Some(true), None, next));
            assert_eq!(state.converge_frames, 0);
            assert!(state.native.is_none());
        }
    }

    #[test]
    fn lumen_radiance_cache_lamp_reset_retains_new_key_for_immediate_motion() {
        let mut state = runtime();
        assert!(!update(&mut state, (1, 1, 0), true));
        assert!(!update(&mut state, (1, 2, 0), false));
        assert_eq!(state.scratch_resets.len(), TOTAL_PROBES);
        assert!(update(&mut state, (1, 2, 1), false));
        let grid = state.native.as_ref().unwrap();
        assert!(state.scratch_resets.is_empty());
        assert_eq!(grid.source.reset_reason, Some("lamp switch"));
        assert_eq!((grid.source.last_reset, grid.source.stable_frames, grid.source.revalidated), (2, 1, 1));
    }

    #[test]
    fn lumen_radiance_cache_motion_receipt_expires_before_another_schedule() {
        let mut state = runtime();
        for reason in ["scene unavailable", "world reset"] {
            state.native.as_mut().unwrap().source.current_revalidation = true;
            state.motion.cells = 64;
            state.invalidate(reason);
            assert!(state.motion.enabled);
            assert_eq!(state.motion.cells, 0);
            assert!(!state.native.as_ref().unwrap().source.current_revalidation);
        }
    }

    #[test]
    fn lumen_radiance_cache_motion_refresh_keeps_sweep_and_current_owners() {
        use super::*;
        use std::collections::BTreeSet;
        let [on, off] = MOTION_REFRESH_SWITCHES;
        assert!(!MotionRefresh::for_launch(&[]).enabled);
        assert!(!MotionRefresh::for_launch(&[on.into(), off.into()]).enabled);
        let mut grid = placement::Clipmaps::default();
        let mut motion = MotionRefresh::for_launch(&[off.into(), on.into()]);
        let (mut reset, mut work) = (vec![], vec![]);
        let eye = Vec3::new(-0.005, 0., 104.8);
        let mut seen = BTreeSet::new();
        for frame in 0..17 {
            grid.source.current_revalidation = true;
            motion.schedule(&mut grid, eye, MAX_ACTIVE_PROBES, &mut reset, &mut work);
            assert_eq!(reset.len(), if frame == 0 { TOTAL_PROBES } else { 0 });
            assert_eq!(motion.cells, if frame == 0 { 0 } else { 64 });
            assert_eq!(work.len(), MAX_ACTIVE_PROBES);
            assert_eq!(work.iter().collect::<BTreeSet<_>>().len(), MAX_ACTIVE_PROBES);
            seen.extend(work.iter().copied());
            assert_eq!(grid.pending, TOTAL_PROBES - seen.len());
        }
        assert_eq!(grid.pending, 0);
        for shifted in [eye + Vec3::X, eye - 8. * Vec3::Z, Vec3::splat(-5000.)] {
            motion.schedule(&mut grid, shifted, MAX_ACTIVE_PROBES, &mut reset, &mut work);
            assert!(!reset.is_empty());
            assert_eq!(motion.cells, 64);
            let mut expected = BTreeSet::new();
            let cell: [i32; 3] = std::array::from_fn(|a| {
                (shifted[a] as f64 / placement::spacing(0) as f64).floor() as i32
                    - (CASCADE_DIMS[0][a] / 2) as i32
            });
            for z in -1..=2 {
                for y in -1..=2 {
                    for x in -1..=2 {
                        let dims = CASCADE_DIMS[0];
                        let world: [i32; 3] = std::array::from_fn(|a|
                            cell[a] + (dims[a] / 2) as i32 + [x,y,z][a]);
                        let t = std::array::from_fn(|a| toroidal_wrap(world[a], dims[a]));
                        let slot = grid.owner(probe_flat_index(0, t));
                        assert_eq!(slot.0, world);
                        assert_eq!(slot.1, grid.frames);
                        expected.insert([0, t[0], t[1], t[2]]);
                    }
                }
            }
            assert_eq!(expected.len(), 64);
            assert!(expected.iter().all(|ticket| work.contains(ticket)));
            assert_eq!(work.iter().collect::<BTreeSet<_>>().len(), MAX_ACTIVE_PROBES);
        }
        motion.schedule(&mut grid, eye, 8, &mut reset, &mut work);
        assert_eq!((work.len(), motion.cells), (8, 0));
        grid.source.current_revalidation = false;
        motion.schedule(&mut grid, eye, MAX_ACTIVE_PROBES, &mut reset, &mut work);
        assert_eq!(motion.cells, 0);
        grid.invalidate();
        grid.source.current_revalidation = true;
        motion.schedule(&mut grid, eye, MAX_ACTIVE_PROBES, &mut reset, &mut work);
        assert_eq!((reset.len(), motion.cells), (TOTAL_PROBES, 0));
    }
}

#[path = "lumen/radiance_host.rs"]
pub(crate) mod native;
pub use native::{
    LUMEN_RADIANCE_CACHE_SWITCHES, lumen_radiance_cache_enabled, set_lumen_radiance_cache,
    with_lumen_radiance_cache,
};

/// Grid dimensions `(nx, ny, nz)` per cascade:
/// C0 = `24x10x24`, C1 = `24x10x24`, C2 = `24x8x24`.
pub const CASCADE_DIMS: [[u32; 3]; CASCADES] = [
    [24, 10, 24],
    [24, 10, 24],
    [24, 8, 24],
];

/// Probe spacing in metres per cascade (`2.5 m`, `8.0 m`, `28.0 m`).
pub const CASCADE_SPACING: [f32; CASCADES] = [2.5, 8.0, 28.0];

/// Probe counts per cascade (`5,760`, `5,760`, `4,608`).
pub const CASCADE_COUNTS: [usize; CASCADES] = [
    (CASCADE_DIMS[0][0] * CASCADE_DIMS[0][1] * CASCADE_DIMS[0][2]) as usize,
    (CASCADE_DIMS[1][0] * CASCADE_DIMS[1][1] * CASCADE_DIMS[1][2]) as usize,
    (CASCADE_DIMS[2][0] * CASCADE_DIMS[2][1] * CASCADE_DIMS[2][2]) as usize,
];

/// Base flat offsets into the `16,128`-entry `probe_state` storage buffer.
pub const CASCADE_OFFSETS: [u32; CASCADES] = [
    0,
    CASCADE_COUNTS[0] as u32,
    (CASCADE_COUNTS[0] + CASCADE_COUNTS[1]) as u32,
];

/// Total probe count across all 3 cascades (`16,128`).
pub const TOTAL_PROBES: usize = CASCADE_COUNTS[0] + CASCADE_COUNTS[1] + CASCADE_COUNTS[2];

/// Maximum number of probes updated per frame (`1,024`).
pub const MAX_ACTIVE_PROBES: usize = 1024;

/// Default and maximum rays traced per updated probe.
pub const DEFAULT_RAYS_PER_PROBE: u32 = 32;
pub const MAX_RAYS_PER_PROBE: u32 = 64;

/// Octahedral interior and padded tile resolutions (1 px mirrored gutter per side).
pub const IRR_OCT: u32 = 8;
pub const IRR_TILE: u32 = IRR_OCT + 2; // 10
pub const VIS_OCT: u32 = 12;
pub const VIS_TILE: u32 = VIS_OCT + 2; // 14

/// Atlas column/row grid per cascade layer (`cols = max(ny) * nx = 240`, `rows = nz = 24`).
pub const ATLAS_COLS: u32 = 24 * 10; // 240
pub const ATLAS_ROWS: u32 = 24;

/// Irradiance atlas dimensions per layer (`2400 x 240 x 3`, `Rgba16Float`).
pub const IRR_ATLAS_W: u32 = ATLAS_COLS * IRR_TILE; // 2400
pub const IRR_ATLAS_H: u32 = ATLAS_ROWS * IRR_TILE; // 240

/// Visibility moments atlas dimensions per layer (`3360 x 336 x 3`, `Rgba16Float`).
pub const VIS_ATLAS_W: u32 = ATLAS_COLS * VIS_TILE; // 3360
pub const VIS_ATLAS_H: u32 = ATLAS_ROWS * VIS_TILE; // 336

/// Filterable + storage texture format used for both atlases (Metal/DX12/Vulkan safe).
pub const ATLAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Hysteresis deadband (in probe cells) before scrolling a cascade origin, preventing
/// back-and-forth slice thrashing when the camera hovers on a half-cell boundary.
const SCROLL_DEADBAND_CELLS: f32 = 0.25;

/// Reusable DDGI sampling WGSL library (`@group(3)` bindings by default).
pub const SAMPLE_WGSL: &str = include_str!("radiance_cache_sample.wgsl");


// RcProbe carries a second vec4 only for the queued relocation.
fn probe_state_bytes() -> u64 {
    let f = crate::look::shader_features();
    let stride = if f.dynamic_lighting && f.radiance_cache { 32 } else { 16 };
    TOTAL_PROBES as u64 * stride
}

/// Return [`SAMPLE_WGSL`] with its `@group(3)` bindings remapped to `@group(group)`.
/// Use `group = 3` for `rt_gi.wgsl` / `rt_reflect.wgsl` and `group = 1` for
/// `radiance_cache.wgsl` / `rt_composite.wgsl`.
pub fn sample_wgsl_at(group: u32) -> String {
    // read through `wgsl!` so a disk-shaders build takes the file from EO_SHADER_DIR
    let source = crate::look::sf_select(crate::wgsl!("radiance_cache_sample.wgsl"));
    let mut source = native::sample(source);
    if crate::true_sources::on() {
        source = crate::probe_seal::seal(source);
    }
    if group == 3 { source } else { source.replace("@group(3)", &format!("@group({group})")) }
}

/// Full compute shader source for `radiance_cache.wgsl`, composed through
/// `rt_scene::module_source(...)` (ray-query extension, `Look`, `RtScene`, `sf_select`).
pub fn shader_source() -> String {
    shader_source_for(crate::reflected_city::at_start())
}

pub(crate) fn shader_source_for(far: bool) -> String {
    let mut update = native::updater(crate::wgsl!("radiance_cache.wgsl"));
    if native::active() && far {
        update = crate::reflected_city::probe_source(update);
    }
    let body = format!("{}\n{}", sample_wgsl_at(1), update);
    crate::rt_scene::module_source(&body)
}

/// Runtime tunables for [`RadianceCache`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadianceCacheConfig {
    /// Maximum probes updated per frame (clamped to `1..=MAX_ACTIVE_PROBES`).
    pub active_probes_per_frame: u32,
    /// Spherical Fibonacci rays traced per updated probe (`32` default, max `64`).
    pub rays_per_probe: u32,
    /// Steady-state temporal hysteresis for converged probes (`age >= 4`).
    pub hysteresis: f32,
    /// Normal surface bias as a fraction of cascade probe spacing.
    pub normal_bias: f32,
    /// View-vector surface bias as a fraction of cascade probe spacing.
    pub view_bias: f32,
    /// Recursive multi-bounce feedback gain (`< 1.0` for energy stability).
    pub bounce_gain: f32,
    /// Debug visualization mode (`EO_RADIANCE_CACHE_DEBUG`: 0 off, 1 irradiance, 2 cascade, 3 confidence).
    pub debug_mode: u32,
    /// Adaptively lower temporal hysteresis and boost Cascade-0 share during rapid lighting,
    /// weather, camera-warp, or underground transitions (`EO_RC_ADAPTIVE=0` disables).
    pub adaptive_convergence: bool,
}

impl Default for RadianceCacheConfig {
    fn default() -> Self {
        Self {
            active_probes_per_frame: MAX_ACTIVE_PROBES as u32,
            rays_per_probe: DEFAULT_RAYS_PER_PROBE,
            hysteresis: 0.93,
            normal_bias: 0.08,
            view_bias: 0.16,
            bounce_gain: 0.85,
            debug_mode: 0,
            adaptive_convergence: true,
        }
    }
}

impl RadianceCacheConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("EO_RC_DEBUG").or_else(|_| std::env::var("EO_RADIANCE_CACHE_DEBUG")) {
            if let Ok(d) = v.parse::<u32>() {
                cfg.debug_mode = d;
            }
        }
        if let Ok(v) = std::env::var("EO_RC_ADAPTIVE") {
            if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") {
                cfg.adaptive_convergence = false;
            }
        }
        cfg
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "active_probes_per_frame": self.active_probes_per_frame,
            "rays_per_probe": self.rays_per_probe,
            "hysteresis": self.hysteresis,
            "normal_bias": self.normal_bias,
            "view_bias": self.view_bias,
            "bounce_gain": self.bounce_gain,
            "debug_mode": self.debug_mode,
            "adaptive_convergence": self.adaptive_convergence,
            "cascades": CASCADES,
            "total_probes": TOTAL_PROBES,
        })
    }
}

/// Uniform buffer matching `radiance_cache_sample.wgsl::RcUniform` (192 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RcUniform {
    /// Per cascade: `[origin_x, origin_y, origin_z, spacing_m]`.
    pub origin_spacing: [[f32; 4]; CASCADES],
    /// Per cascade: `[nx, ny, nz, base_probe_offset]`.
    pub dims_pad: [[u32; 4]; CASCADES],
    /// Per cascade: `[scroll_x, scroll_y, scroll_z, flags]`.
    pub scroll_offset: [[i32; 4]; CASCADES],
    /// Unit quaternion `[x, y, z, w]` rotating the spherical Fibonacci ray bundle each frame.
    pub frame_rot: [f32; 4],
    /// `[hysteresis, normal_bias, view_bias, bounce_gain]`.
    pub params: [f32; 4],
    /// `[active_probes, rays_per_probe, frame_idx, debug_mode]`.
    pub update_counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<RcUniform>() == 192);
const _: () = assert!(std::mem::align_of::<RcUniform>() <= 16);

/// Telemetry reported for bench / `lighting_json` diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub struct RadianceCacheStats {
    pub frames: u64,
    pub traced_frames: u64,
    pub probes_updated: u64,
    pub probes_scrolled: u64,
    pub dirty_backlog: usize,
    pub effective_hysteresis: f32,
    pub adaptive_stress: f32,
    pub encode_ms_sum: f64,
    pub encode_ms_max: f64,
}

impl RadianceCacheStats {
    pub fn json(&self, target_bytes: u64) -> serde_json::Value {
        serde_json::json!({
            "frames": self.frames,
            "traced_frames": self.traced_frames,
            "probes_updated": self.probes_updated,
            "probes_scrolled": self.probes_scrolled,
            "dirty_backlog": self.dirty_backlog,
            "effective_hysteresis": self.effective_hysteresis,
            "adaptive_stress": self.adaptive_stress,
            "target_bytes": target_bytes,
            "encode_cpu_ms_mean": if self.frames > 0 { self.encode_ms_sum / self.frames as f64 } else { 0.0 },
            "encode_cpu_ms_max": self.encode_ms_max,
        })
    }
}

// ---------------------------------------------------------------------------
// Adaptive real-time temporal convergence for lighting, weather, and warp shifts
// ---------------------------------------------------------------------------

/// Minimum effective temporal hysteresis during a maximum lighting or environment shift.
pub const ADAPTIVE_MIN_HYSTERESIS: f32 = 0.45;
/// Sun direction angular deadband (radians, ~0.86 deg) below which slow drift keeps steady state.
const ADAPTIVE_SUN_ANGLE_DEADBAND_RAD: f32 = 0.015;
/// Sun direction angular jump (radians, ~11.5 deg) producing full adaptive response.
const ADAPTIVE_SUN_ANGLE_FULL_RAD: f32 = 0.20;
/// Relative luminance change deadband (3%) below which steady-state frames keep base hysteresis.
const ADAPTIVE_LUMA_REL_DEADBAND: f32 = 0.03;
/// Relative luminance change (45%) producing full adaptive response.
const ADAPTIVE_LUMA_REL_FULL: f32 = 0.45;
/// Minimum linear luminance floor used as relative-change denominator to avoid dark noise spikes.
const ADAPTIVE_LUMA_FLOOR: f32 = 0.05;
/// Camera jump distance deadband (m) below which normal movement does not trigger lighting stress.
const ADAPTIVE_CAM_JUMP_DEADBAND_M: f32 = 12.0;
/// Camera jump distance (m) producing full adaptive response.
const ADAPTIVE_CAM_JUMP_FULL_M: f32 = 40.0;
/// Per-frame exponential recovery factor (`0.78^16 ≈ 0.019 < 0.02`, recovering in ~12-16 calm frames).
const ADAPTIVE_RECOVERY_DECAY: f32 = 0.78;
/// Stress snap-to-zero threshold so steady-state frames return cleanly to exact `base_hysteresis`.
const ADAPTIVE_STRESS_EPS: f32 = 0.02;

#[inline]
fn rgb_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0].max(0.0) + 0.7152 * rgb[1].max(0.0) + 0.0722 * rgb[2].max(0.0)
}

/// Per-frame lighting and camera snapshot driving [`AdaptiveConvergence`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightingSnapshot {
    /// Unit vector toward the key light (sun while up, moon at night).
    pub sun_dir: Vec3,
    /// Linear key light (sun/moon) radiance luminance.
    pub sun_luma: f32,
    /// Linear sky + ambient irradiance luminance.
    pub sky_luma: f32,
    /// Current camera world position (metres).
    pub camera_pos: Vec3,
    /// True when the camera is below street level (e.g. tunnel or underground station).
    pub underground: bool,
}

impl LightingSnapshot {
    /// Construct from explicit RGB sun radiance and sky ambient irradiance.
    pub fn new(
        sun_dir: Vec3,
        sun_radiance: [f32; 3],
        sky_ambient: [f32; 3],
        camera_pos: Vec3,
        underground: bool,
    ) -> Self {
        Self {
            sun_dir: sun_dir.normalize_or_zero(),
            sun_luma: rgb_luma(sun_radiance),
            sky_luma: rgb_luma(sky_ambient),
            camera_pos,
            underground,
        }
    }

    /// Extract a lighting snapshot from a [`eo_look::LookFrame`].
    pub fn from_look_frame(frame: &eo_look::LookFrame, camera_pos: Vec3, underground: bool) -> Self {
        let sun_dir = Vec3::new(
            frame.key_dir[0] as f32,
            frame.key_dir[1] as f32,
            frame.key_dir[2] as f32,
        )
        .normalize_or_zero();
        let sun_rgb = [frame.key[0] as f32, frame.key[1] as f32, frame.key[2] as f32];
        let sky_rig_rgb = [
            (frame.hemi_sky[0] + frame.ambient[0]) as f32,
            (frame.hemi_sky[1] + frame.ambient[1]) as f32,
            (frame.hemi_sky[2] + frame.ambient[2]) as f32,
        ];
        // Include DC spherical-harmonic sky irradiance so physical-sky weather shifts are captured
        // even when legacy rig terms are muted.
        const Y00: f32 = 0.282_094_8;
        let sh0_rgb = [
            frame.env_sh[0][0] as f32 * Y00,
            frame.env_sh[0][1] as f32 * Y00,
            frame.env_sh[0][2] as f32 * Y00,
        ];
        Self {
            sun_dir,
            sun_luma: rgb_luma(sun_rgb),
            sky_luma: rgb_luma(sky_rig_rgb).max(rgb_luma(sh0_rgb)),
            camera_pos,
            underground,
        }
    }

    /// Extract a lighting snapshot from [`crate::look::LookGpu`].
    pub fn from_look(look: &crate::look::LookGpu, camera_pos: Vec3, underground: bool) -> Self {
        Self::from_look_frame(&look.frame(), camera_pos, underground)
    }
}

/// Per-frame output of [`AdaptiveConvergence::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveStep {
    /// Effective temporal hysteresis written to `RcUniform::params[0]`.
    pub hysteresis: f32,
    /// Normalized Cascade-0 (near-camera) probe-share boost in `[0.0, 1.0]`.
    pub c0_boost: f32,
    /// Instantaneous lighting/environment shift magnitude detected on this frame `[0.0, 1.0]`.
    pub instant_delta: f32,
    /// Smoothed active convergence stress in `[0.0, 1.0]`.
    pub stress: f32,
}

/// Adaptive temporal convergence tracker for [`RadianceCache`].
///
/// Tracks the previous frame's sun direction, sun luminance, sky ambient luminance,
/// camera position, and underground state. Rapid transitions (time-of-day steps,
/// weather toggles, camera warps, or tunnel/subway entry/exit) lower effective
/// temporal hysteresis from `base_hysteresis` (0.93) down to `0.45` and boost
/// Cascade-0 probe update share, then exponentially recover back to `base_hysteresis`
/// over ~12-16 calm frames with zero steady-state flicker.
#[derive(Clone, Copy, Debug, Default)]
pub struct AdaptiveConvergence {
    prev_sun_dir: Option<Vec3>,
    prev_sun_luma: Option<f32>,
    prev_sky_luma: Option<f32>,
    prev_camera_pos: Option<Vec3>,
    prev_underground: Option<bool>,
    stress: f32,
}

impl AdaptiveConvergence {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn stress(&self) -> f32 {
        self.stress
    }

    pub fn is_adapting(&self) -> bool {
        self.stress > 0.0
    }

    /// Advance one frame using a full [`LightingSnapshot`].
    pub fn step(&mut self, snap: LightingSnapshot, base_hysteresis: f32, enabled: bool) -> AdaptiveStep {
        let base_h = base_hysteresis.clamp(0.0, 0.99);
        if !enabled {
            self.prev_sun_dir = Some(snap.sun_dir);
            self.prev_sun_luma = Some(snap.sun_luma);
            self.prev_sky_luma = Some(snap.sky_luma);
            self.prev_camera_pos = Some(snap.camera_pos);
            self.prev_underground = Some(snap.underground);
            self.stress = 0.0;
            return AdaptiveStep {
                hysteresis: base_h,
                c0_boost: 0.0,
                instant_delta: 0.0,
                stress: 0.0,
            };
        }

        let sun_dir_delta = match (self.prev_sun_dir, self.prev_sun_luma) {
            (Some(prev_dir), Some(prev_sl))
                if prev_dir.length_squared() > 0.25
                    && snap.sun_dir.length_squared() > 0.25
                    && prev_sl.max(snap.sun_luma) > 0.01 =>
            {
                let angle = prev_dir.dot(snap.sun_dir).clamp(-1.0, 1.0).acos();
                ((angle - ADAPTIVE_SUN_ANGLE_DEADBAND_RAD)
                    / (ADAPTIVE_SUN_ANGLE_FULL_RAD - ADAPTIVE_SUN_ANGLE_DEADBAND_RAD))
                    .clamp(0.0, 1.0)
            }
            _ => 0.0,
        };

        let sun_luma_delta = match self.prev_sun_luma {
            Some(prev_sl) => {
                let denom = prev_sl.max(snap.sun_luma).max(ADAPTIVE_LUMA_FLOOR);
                let rel = (snap.sun_luma - prev_sl).abs() / denom;
                ((rel - ADAPTIVE_LUMA_REL_DEADBAND)
                    / (ADAPTIVE_LUMA_REL_FULL - ADAPTIVE_LUMA_REL_DEADBAND))
                    .clamp(0.0, 1.0)
            }
            None => 0.0,
        };

        let sky_luma_delta = match self.prev_sky_luma {
            Some(prev_sky) => {
                let denom = prev_sky.max(snap.sky_luma).max(ADAPTIVE_LUMA_FLOOR);
                let rel = (snap.sky_luma - prev_sky).abs() / denom;
                ((rel - ADAPTIVE_LUMA_REL_DEADBAND)
                    / (ADAPTIVE_LUMA_REL_FULL - ADAPTIVE_LUMA_REL_DEADBAND))
                    .clamp(0.0, 1.0)
            }
            None => 0.0,
        };

        let cam_jump_delta = match self.prev_camera_pos {
            Some(prev_cam) if prev_cam.is_finite() && snap.camera_pos.is_finite() => {
                let dist = prev_cam.distance(snap.camera_pos);
                ((dist - ADAPTIVE_CAM_JUMP_DEADBAND_M)
                    / (ADAPTIVE_CAM_JUMP_FULL_M - ADAPTIVE_CAM_JUMP_DEADBAND_M))
                    .clamp(0.0, 1.0)
            }
            _ => 0.0,
        };

        let underground_delta = match self.prev_underground {
            Some(prev_ug) if prev_ug != snap.underground => 1.0,
            _ => 0.0,
        };

        self.prev_sun_dir = Some(snap.sun_dir);
        self.prev_sun_luma = Some(snap.sun_luma);
        self.prev_sky_luma = Some(snap.sky_luma);
        self.prev_camera_pos = Some(snap.camera_pos);
        self.prev_underground = Some(snap.underground);

        let instant_delta = sun_dir_delta
            .max(sun_luma_delta)
            .max(sky_luma_delta)
            .max(cam_jump_delta)
            .max(underground_delta);

        self.finish_step(instant_delta, base_h)
    }

    /// Advance one frame when only camera position is available (legacy `encode` path).
    pub fn step_camera_only(&mut self, camera_pos: Vec3, base_hysteresis: f32, enabled: bool) -> AdaptiveStep {
        let base_h = base_hysteresis.clamp(0.0, 0.99);
        if !enabled {
            self.prev_camera_pos = Some(camera_pos);
            self.stress = 0.0;
            return AdaptiveStep {
                hysteresis: base_h,
                c0_boost: 0.0,
                instant_delta: 0.0,
                stress: 0.0,
            };
        }

        let cam_jump_delta = match self.prev_camera_pos {
            Some(prev_cam) if prev_cam.is_finite() && camera_pos.is_finite() => {
                let dist = prev_cam.distance(camera_pos);
                ((dist - ADAPTIVE_CAM_JUMP_DEADBAND_M)
                    / (ADAPTIVE_CAM_JUMP_FULL_M - ADAPTIVE_CAM_JUMP_DEADBAND_M))
                    .clamp(0.0, 1.0)
            }
            _ => 0.0,
        };
        self.prev_camera_pos = Some(camera_pos);
        self.finish_step(cam_jump_delta, base_h)
    }

    fn finish_step(&mut self, instant_delta: f32, base_h: f32) -> AdaptiveStep {
        let decayed = self.stress * ADAPTIVE_RECOVERY_DECAY;
        let next = decayed.max(instant_delta).clamp(0.0, 1.0);
        self.stress = if next < ADAPTIVE_STRESS_EPS { 0.0 } else { next };

        let min_h = ADAPTIVE_MIN_HYSTERESIS.min(base_h);
        let hysteresis = if self.stress > 0.0 {
            base_h - (base_h - min_h) * self.stress
        } else {
            base_h
        };
        AdaptiveStep {
            hysteresis,
            c0_boost: self.stress,
            instant_delta,
            stress: self.stress,
        }
    }
}

// ---------------------------------------------------------------------------
// Pure CPU coordinate, toroidal wrap, octahedral, and cascade math helpers
// (mirrored verbatim in WGSL and covered by CPU unit tests).
// ---------------------------------------------------------------------------

/// Positive Euclidean modulo `coord mod dim` in `0..dim` (handles negative coordinates).
#[inline]
pub const fn toroidal_wrap(coord: i32, dim: u32) -> u32 {
    coord.rem_euclid(dim as i32) as u32
}

/// Toroidal storage coordinate `(tx, ty, tz)` for an integer world-grid coordinate.
#[inline]
pub const fn toroidal_coord(world_grid: [i32; 3], dims: [u32; 3]) -> [u32; 3] {
    [
        toroidal_wrap(world_grid[0], dims[0]),
        toroidal_wrap(world_grid[1], dims[1]),
        toroidal_wrap(world_grid[2], dims[2]),
    ]
}

/// Inverse of toroidal storage mapping: recover logical cell `(lx, ly, lz)` in `0..dims`
/// from toroidal storage coordinate `tcoord` and integer world-grid origin `scroll_origin`.
#[inline]
pub const fn toroidal_to_logical(tcoord: [u32; 3], scroll_origin: [i32; 3], dims: [u32; 3]) -> [u32; 3] {
    [
        toroidal_wrap(tcoord[0] as i32 - scroll_origin[0], dims[0]),
        toroidal_wrap(tcoord[1] as i32 - scroll_origin[1], dims[1]),
        toroidal_wrap(tcoord[2] as i32 - scroll_origin[2], dims[2]),
    ]
}

/// Flat probe index in `probe_state` (`0..TOTAL_PROBES`).
#[inline]
pub const fn probe_flat_index(cascade: usize, tcoord: [u32; 3]) -> usize {
    let d = CASCADE_DIMS[cascade];
    CASCADE_OFFSETS[cascade] as usize + ((tcoord[2] * d[1] + tcoord[1]) * d[0] + tcoord[0]) as usize
}

/// Centered integer world-grid origin for a cascade around `camera_pos`.
/// Reference anchor is `origin + dims / 2`, so `camera_pos = 0` starts with zero
/// fractional offset and a `±1 * spacing` step scrolls by exactly 1 slice.
pub fn cascade_origin_grid(camera_pos: Vec3, dims: [u32; 3], spacing: f32) -> [i32; 3] {
    let inv = 1.0 / spacing.max(1e-4);
    [
        (camera_pos.x * inv).round() as i32 - (dims[0] as i32 / 2),
        (camera_pos.y * inv).round() as i32 - (dims[1] as i32 / 2),
        (camera_pos.z * inv).round() as i32 - (dims[2] as i32 / 2),
    ]
}

/// Scroll-hysteresis integer world-grid origin: holds `prev` while the camera stays within
/// `0.5 + SCROLL_DEADBAND_CELLS` of the current cascade anchor `old + dims / 2`, eliminating
/// back-and-forth slice thrashing when hovering near a half-cell boundary.
pub fn cascade_scroll_origin(prev: Option<[i32; 3]>, camera_pos: Vec3, dims: [u32; 3], spacing: f32) -> [i32; 3] {
    let Some(old) = prev else {
        return cascade_origin_grid(camera_pos, dims, spacing);
    };
    let inv = 1.0 / spacing.max(1e-4);
    let cam_g = [camera_pos.x * inv, camera_pos.y * inv, camera_pos.z * inv];
    let mut out = old;
    for a in 0..3 {
        let anchor = (old[a] + dims[a] as i32 / 2) as f32;
        let diff = cam_g[a] - anchor;
        if diff.abs() > 0.5 + SCROLL_DEADBAND_CELLS {
            out[a] = old[a] + diff.round() as i32;
        }
    }
    out
}

/// Collect toroidal coordinates of every probe in `cascade` invalidated when scrolling from
/// `prev` to `next` (returns the number of newly exposed probes).
pub fn collect_scrolled_probes(
    cascade: usize,
    prev: Option<[i32; 3]>,
    next: [i32; 3],
    out_tcoords: &mut Vec<[u32; 3]>,
) -> usize {
    let dims = CASCADE_DIMS[cascade];
    let before = out_tcoords.len();
    match prev {
        None => {
            for lz in 0..dims[2] {
                for ly in 0..dims[1] {
                    for lx in 0..dims[0] {
                        let wg = [next[0] + lx as i32, next[1] + ly as i32, next[2] + lz as i32];
                        out_tcoords.push(toroidal_coord(wg, dims));
                    }
                }
            }
        }
        Some(old) if old == next => return 0,
        Some(old) => {
            let old_max = [old[0] + dims[0] as i32, old[1] + dims[1] as i32, old[2] + dims[2] as i32];
            for lz in 0..dims[2] {
                let wz = next[2] + lz as i32;
                let z_new = wz < old[2] || wz >= old_max[2];
                for ly in 0..dims[1] {
                    let wy = next[1] + ly as i32;
                    let yz_new = z_new || wy < old[1] || wy >= old_max[1];
                    for lx in 0..dims[0] {
                        let wx = next[0] + lx as i32;
                        if yz_new || wx < old[0] || wx >= old_max[0] {
                            out_tcoords.push(toroidal_coord([wx, wy, wz], dims));
                        }
                    }
                }
            }
        }
    }
    out_tcoords.len() - before
}

/// CPU mirror of `rc_oct_encode`: maps a unit 3D direction into `[0, 1]^2`.
pub fn oct_encode_cpu(dir: Vec3) -> [f32; 2] {
    let l1 = (dir.x.abs() + dir.y.abs() + dir.z.abs()).max(1e-8);
    let mut px = dir.x / l1;
    let mut py = dir.y / l1;
    if dir.z < 0.0 {
        let ox = px;
        let oy = py;
        px = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        py = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
    }
    [(px * 0.5 + 0.5).clamp(0.0, 1.0), (py * 0.5 + 0.5).clamp(0.0, 1.0)]
}

/// CPU mirror of `rc_oct_decode`: maps UV in `[0, 1]^2` back to a unit 3D direction.
pub fn oct_decode_cpu(uv: [f32; 2]) -> Vec3 {
    let fx = uv[0] * 2.0 - 1.0;
    let fy = uv[1] * 2.0 - 1.0;
    let mut n = Vec3::new(fx, fy, 1.0 - fx.abs() - fy.abs());
    let t = (-n.z).max(0.0);
    n.x += if n.x >= 0.0 { -t } else { t };
    n.y += if n.y >= 0.0 { -t } else { t };
    n.normalize_or_zero()
}

/// CPU mirror of `rc_gutter_src`: maps a padded tile coordinate `(lx, ly)` in `0..(oct_res + 2)`
/// to its interior octahedral texel `(sx, sy)` in `0..oct_res`.
pub const fn gutter_src_cpu(lx: u32, ly: u32, oct_res: u32) -> (u32, u32) {
    let last = oct_res + 1;
    let x_lo = lx == 0;
    let x_hi = lx == last;
    let y_lo = ly == 0;
    let y_hi = ly == last;
    let x_edge = x_lo || x_hi;
    let y_edge = y_lo || y_hi;
    if !x_edge && !y_edge {
        return (lx - 1, ly - 1);
    }
    if x_edge && y_edge {
        let sx = if x_lo { oct_res - 1 } else { 0 };
        let sy = if y_lo { oct_res - 1 } else { 0 };
        return (sx, sy);
    }
    if x_edge {
        let sx = if x_lo { 0 } else { oct_res - 1 };
        let sy = (oct_res - 1) - (ly - 1);
        return (sx, sy);
    }
    let sx = (oct_res - 1) - (lx - 1);
    let sy = if y_lo { 0 } else { oct_res - 1 };
    (sx, sy)
}

/// Beer-Lambert RGB depth extinction coefficients (1/m) for underwater GI medium attenuation:
/// red absorbs fastest, green second, blue penetrates deepest (mirrored in `radiance_cache.wgsl`
/// and `rt_composite.wgsl`).
pub const UW_SIGMA_RGB: [f32; 3] = [0.45, 0.15, 0.09];
pub const UW_SCATTER_TINT: [f32; 3] = [0.04, 0.16, 0.24];
pub const UW_SCATTER_SIGMA: [f32; 3] = [0.32, 0.13, 0.08];

fn smoothstep_cpu(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// CPU mirror of `rt_composite.wgsl::rc_underwater_gi_atten`: attenuates dry-air indirect
/// irradiance below `sea_level_y` via Beer-Lambert RGB extinction and blends smoothly across the
/// waterline with depth-attenuated underwater scattering. Sealed interiors (`in_box`) are excluded.
pub fn underwater_gi_atten_cpu(
    world_y: f32,
    sea_level_y: f32,
    normal_y: f32,
    dry_irr: [f32; 3],
    in_box: f32,
    wl_half: f32,
    scatter_gain: f32,
) -> [f32; 3] {
    let uw_mask = 1.0 - smoothstep_cpu(0.05, 0.35, in_box);
    if uw_mask <= 0.001 {
        return dry_irr;
    }
    let wl = wl_half.max(0.05);
    let raw_depth = sea_level_y - world_y;
    if raw_depth <= -wl {
        return dry_irr;
    }
    let submerge_w = smoothstep_cpu(-wl, wl, raw_depth) * uw_mask;
    let depth = raw_depth.max(0.0);
    let dry_luma = 0.2126 * dry_irr[0].max(0.0) + 0.7152 * dry_irr[1].max(0.0) + 0.0722 * dry_irr[2].max(0.0);
    let up_w = 0.28 + (1.0 - 0.28) * (normal_y * 0.5 + 0.5).clamp(0.0, 1.0);
    let scatter_ramp = smoothstep_cpu(0.0, 1.5, depth);
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let trans = (-UW_SIGMA_RGB[c] * depth).exp();
        let scatter = UW_SCATTER_TINT[c] * (dry_luma * scatter_gain * up_w)
            * (-UW_SCATTER_SIGMA[c] * depth).exp()
            * scatter_ramp;
        let uw = dry_irr[c] * trans + scatter;
        out[c] = dry_irr[c] + (uw - dry_irr[c]) * submerge_w;
    }
    out
}

/// Select the tightest cascade covering `world` and its smooth 1-cell border fade `[0..1]`,
/// mirroring `rc_eval_cascade` / `rc_sample_irradiance`'s cascade coverage logic.
pub fn select_cascade_cpu(origin_spacing: [[f32; 4]; CASCADES], world: Vec3) -> Option<(usize, f32)> {
    for c in 0..CASCADES {
        let os = origin_spacing[c];
        let spacing = os[3];
        if spacing <= 0.0 {
            continue;
        }
        let dims = CASCADE_DIMS[c];
        let gx = (world.x - os[0]) / spacing;
        let gy = (world.y - os[1]) / spacing;
        let gz = (world.z - os[2]) / spacing;
        let mx = (dims[0] - 1) as f32;
        let my = (dims[1] - 1) as f32;
        let mz = (dims[2] - 1) as f32;
        if gx >= 0.0 && gy >= 0.0 && gz >= 0.0 && gx <= mx && gy <= my && gz <= mz {
            let edge_lo = gx.min(gy).min(gz);
            let edge_hi = (mx - gx).min(my - gy).min(mz - gz);
            let t = edge_lo.min(edge_hi).clamp(0.0, 1.0);
            let border = t * t * (3.0 - 2.0 * t);
            return Some((c, border));
        }
    }
    None
}

/// Low-discrepancy uniform unit quaternion `[x, y, z, w]` (Shoemake 1992 + 3D R3 plastic
/// sequence) so consecutive frames rotate the 32-ray Fibonacci bundle evenly over SO(3).
pub fn frame_rotation_quat(frame_idx: u32) -> [f32; 4] {
    // Generalized golden ratio in 3D (Martin Roberts R3 sequence): g ≈ 1.2207440846
    const A1: f64 = 0.8191725133961644; // 1 / g
    const A2: f64 = 0.6710436067037893; // 1 / g^2
    const A3: f64 = 0.5497004779019703; // 1 / g^3
    let f = (frame_idx as f64) + 1.0;
    let u1 = (0.5 + f * A1).fract() as f32;
    let u2 = (0.5 + f * A2).fract() as f32;
    let u3 = (0.5 + f * A3).fract() as f32;
    let s1 = (1.0 - u1).max(0.0).sqrt();
    let s2 = u1.max(0.0).sqrt();
    let t1 = std::f32::consts::TAU * u2;
    let t2 = std::f32::consts::TAU * u3;
    let q = Quat::from_xyzw(s1 * t1.sin(), s1 * t1.cos(), s2 * t2.sin(), s2 * t2.cos()).normalize();
    [q.x, q.y, q.z, q.w]
}

/// Total GPU memory footprint (bytes) of [`RadianceCache`]'s atlases and buffers.
pub fn compute_target_bytes() -> u64 {
    let irr_bytes = (IRR_ATLAS_W as u64) * (IRR_ATLAS_H as u64) * (CASCADES as u64) * 8;
    let vis_bytes = (VIS_ATLAS_W as u64) * (VIS_ATLAS_H as u64) * (CASCADES as u64) * 8;
    let state_bytes = probe_state_bytes();
    let update_list_bytes = (MAX_ACTIVE_PROBES as u64) * 16;
    let reset_list_bytes = (TOTAL_PROBES as u64) * 4;
    let ray_scratch_bytes = (MAX_ACTIVE_PROBES as u64) * (MAX_RAYS_PER_PROBE as u64) * 16;
    let irr_scratch_bytes = (MAX_ACTIVE_PROBES as u64) * ((IRR_OCT * IRR_OCT) as u64) * 16;
    let vis_scratch_bytes = (MAX_ACTIVE_PROBES as u64) * ((VIS_OCT * VIS_OCT) as u64) * 16;
    let uni_bytes = std::mem::size_of::<RcUniform>() as u64 + 16;
    irr_bytes
        + vis_bytes
        + state_bytes
        + update_list_bytes
        + reset_list_bytes
        + ray_scratch_bytes
        + irr_scratch_bytes
        + vis_scratch_bytes
        + uni_bytes
}

/// CPU-only toroidal scroll + prioritized probe scheduling state (separated so it can be
/// exhaustively unit-tested without requiring a GPU device).
pub struct ProbeScheduler {
    origins: [Option<[i32; 3]>; CASCADES],
    dirty_queues: [VecDeque<[u32; 3]>; CASCADES],
    dirty_flag: Vec<u8>,
    rr_cursor: [usize; CASCADES],
    select_gen: u32,
    select_mark: Vec<u32>,
    scratch_scrolled: Vec<[u32; 3]>,
}

impl Default for ProbeScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl ProbeScheduler {
    pub fn new() -> Self {
        Self {
            origins: [None; CASCADES],
            dirty_queues: [
                VecDeque::with_capacity(CASCADE_COUNTS[0]),
                VecDeque::with_capacity(CASCADE_COUNTS[1]),
                VecDeque::with_capacity(CASCADE_COUNTS[2]),
            ],
            dirty_flag: vec![0u8; TOTAL_PROBES],
            rr_cursor: [0; CASCADES],
            select_gen: 0,
            select_mark: vec![0u32; TOTAL_PROBES],
            scratch_scrolled: Vec::with_capacity(CASCADE_COUNTS[0]),
        }
    }

    /// Force all cascades to re-seed on the next `step` (e.g. after a TOD jump or teleport).
    pub fn reset(&mut self) {
        self.origins = [None; CASCADES];
        for q in &mut self.dirty_queues {
            q.clear();
        }
        self.dirty_flag.fill(0);
        self.rr_cursor = [0; CASCADES];
    }

    pub fn origins(&self) -> [Option<[i32; 3]>; CASCADES] {
        self.origins
    }

    pub fn dirty_backlog(&self) -> usize {
        self.dirty_queues.iter().map(VecDeque::len).sum()
    }

    /// True if any cascade origin will scroll at `camera_pos` (used to burst back to full
    /// probe budget on camera scroll/teleport while keeping fully converged steady-state lean).
    pub fn will_scroll(&self, camera_pos: Vec3) -> bool {
        for c in 0..CASCADES {
            let Some(prev) = self.origins[c] else {
                return true;
            };
            if cascade_scroll_origin(Some(prev), camera_pos, CASCADE_DIMS[c], CASCADE_SPACING[c]) != prev {
                return true;
            }
        }
        false
    }

    /// Compute per-cascade rolling-refresh probe shares for `rem` slots given `c0_boost` in `[0, 1]`.
    /// Steady state (`c0_boost == 0`): `50% C0, 30% C1, 20% C2`.
    /// Full transition boost (`c0_boost == 1`): `80% C0, 12% C1, 8% C2`.
    pub fn rolling_shares(rem: usize, c0_boost: f32) -> [usize; CASCADES] {
        let b = c0_boost.clamp(0.0, 1.0);
        let c0_pct = (50.0 + 30.0 * b).round() as usize;
        let c1_pct = (30.0 - 18.0 * b).round() as usize;
        let c0 = (rem * c0_pct) / 100;
        let c1 = (rem * c1_pct) / 100;
        let c2 = rem.saturating_sub(c0 + c1);
        [c0, c1, c2]
    }

    /// Advance the 3 toroidal cascades for `camera_pos`, appending any invalidated probe flat
    /// indices to `out_resets` and populating up to `budget` entries `[cascade, tx, ty, tz]`
    /// into `out_updates`. Returns `(scrolled_count, active_count)`.
    pub fn step(
        &mut self,
        camera_pos: Vec3,
        budget: usize,
        out_resets: &mut Vec<u32>,
        out_updates: &mut Vec<[u32; 4]>,
    ) -> (usize, usize) {
        self.step_with_c0_boost(camera_pos, budget, 0.0, out_resets, out_updates)
    }

    /// Like [`Self::step`], with an optional Cascade-0 (near-camera) update-share boost
    /// `c0_boost` in `[0.0, 1.0]` used during rapid lighting, weather, or underground shifts.
    pub fn step_with_c0_boost(
        &mut self,
        camera_pos: Vec3,
        budget: usize,
        c0_boost: f32,
        out_resets: &mut Vec<u32>,
        out_updates: &mut Vec<[u32; 4]>,
    ) -> (usize, usize) {
        out_resets.clear();
        out_updates.clear();
        let budget = budget.min(MAX_ACTIVE_PROBES);
        let mut total_scrolled = 0usize;

        for c in 0..CASCADES {
            let dims = CASCADE_DIMS[c];
            let spacing = CASCADE_SPACING[c];
            let prev = self.origins[c];
            let next = cascade_scroll_origin(prev, camera_pos, dims, spacing);
            self.scratch_scrolled.clear();
            let newly_exposed = collect_scrolled_probes(c, prev, next, &mut self.scratch_scrolled);
            self.origins[c] = Some(next);
            if newly_exposed == 0 {
                continue;
            }
            total_scrolled += newly_exposed;

            // On large scrolls or teleports (> 1 slice), sort newly exposed probes nearest-camera
            // first so the player's immediate room/street converges on Frame 1.
            if newly_exposed > (dims[0] * dims[1]) as usize {
                let origin_w = Vec3::new(next[0] as f32, next[1] as f32, next[2] as f32) * spacing;
                self.scratch_scrolled.sort_unstable_by(|a, b| {
                    let la = toroidal_to_logical(*a, next, dims);
                    let lb = toroidal_to_logical(*b, next, dims);
                    let pa = origin_w + Vec3::new(la[0] as f32, la[1] as f32, la[2] as f32) * spacing;
                    let pb = origin_w + Vec3::new(lb[0] as f32, lb[1] as f32, lb[2] as f32) * spacing;
                    pa.distance_squared(camera_pos).total_cmp(&pb.distance_squared(camera_pos))
                });
            }

            // If every probe in the cascade scrolled (teleport/init), clear stale queue order
            // so the camera-sorted order starts at the front.
            if newly_exposed == CASCADE_COUNTS[c] {
                self.dirty_queues[c].clear();
                let base = CASCADE_OFFSETS[c] as usize;
                self.dirty_flag[base..base + CASCADE_COUNTS[c]].fill(0);
            }

            for &tc in &self.scratch_scrolled {
                let pidx = probe_flat_index(c, tc);
                out_resets.push(pidx as u32);
                if self.dirty_flag[pidx] == 0 {
                    self.dirty_flag[pidx] = 1;
                    self.dirty_queues[c].push_back(tc);
                }
            }
        }

        if budget == 0 {
            return (total_scrolled, 0);
        }

        // Generation counter provides O(1) per-frame deduplication without clearing 16 KB.
        self.select_gen = self.select_gen.wrapping_add(1);
        if self.select_gen == 0 {
            self.select_mark.fill(0);
            self.select_gen = 1;
        }
        let gen_tag = self.select_gen;

        // Priority 1: Drain freshly scrolled dirty probes with balanced per-cascade shares
        // (60% C0, 25% C1, 15% C2 at steady state; up to 80% C0 during fast lighting transitions),
        // spilling unused shares to remaining dirty cascades.
        let b = c0_boost.clamp(0.0, 1.0);
        let d0_pct = (60.0 + 20.0 * b).round() as usize;
        let d1_pct = (25.0 - 12.0 * b).round() as usize;
        let d0 = (budget * d0_pct) / 100;
        let d1 = (budget * d1_pct) / 100;
        let dirty_shares = [d0, d1, budget.saturating_sub(d0 + d1)];
        for c in 0..CASCADES {
            let mut take = dirty_shares[c].min(budget - out_updates.len());
            while take > 0 {
                let Some(tc) = self.dirty_queues[c].pop_front() else {
                    break;
                };
                let pidx = probe_flat_index(c, tc);
                self.dirty_flag[pidx] = 0;
                if self.select_mark[pidx] != gen_tag {
                    self.select_mark[pidx] = gen_tag;
                    out_updates.push([c as u32, tc[0], tc[1], tc[2]]);
                    take -= 1;
                }
            }
        }
        // Spill remaining dirty budget C0 -> C1 -> C2.
        for c in 0..CASCADES {
            while out_updates.len() < budget {
                let Some(tc) = self.dirty_queues[c].pop_front() else {
                    break;
                };
                let pidx = probe_flat_index(c, tc);
                self.dirty_flag[pidx] = 0;
                if self.select_mark[pidx] != gen_tag {
                    self.select_mark[pidx] = gen_tag;
                    out_updates.push([c as u32, tc[0], tc[1], tc[2]]);
                }
            }
        }

        // Priority 2: Rolling refresh across all 3 cascades (50% C0, 30% C1, 20% C2 at steady
        // state; smoothly boosted up to 80% C0 during fast lighting/environment transitions).
        let rem = budget.saturating_sub(out_updates.len());
        if rem > 0 {
            let rr_shares = Self::rolling_shares(rem, b);
            for c in 0..CASCADES {
                let dims = CASCADE_DIMS[c];
                let count = CASCADE_COUNTS[c];
                let want = rr_shares[c];
                let mut added = 0usize;
                let mut checked = 0usize;
                while added < want && checked < count && out_updates.len() < budget {
                    let local = self.rr_cursor[c];
                    self.rr_cursor[c] = (local + 1) % count;
                    checked += 1;
                    let tx = (local as u32) % dims[0];
                    let ty = ((local as u32) / dims[0]) % dims[1];
                    let tz = (local as u32) / (dims[0] * dims[1]);
                    let pidx = probe_flat_index(c, [tx, ty, tz]);
                    if self.select_mark[pidx] != gen_tag {
                        self.select_mark[pidx] = gen_tag;
                        out_updates.push([c as u32, tx, ty, tz]);
                        added += 1;
                    }
                }
            }
        }

        (total_scrolled, out_updates.len())
    }
}

/// Shared read-only bind group layout for sampling the DDGI cache from compute passes
/// (`radiance_cache.wgsl`, `rt_gi.wgsl`, `rt_reflect.wgsl`) and deferred `rt_composite.wgsl`.
pub fn create_sample_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let vis = wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT;
    let e = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: vis, ty, count: None };
    let ubuf = wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let sbuf_ro = wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let tex_arr = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: true },
        view_dimension: wgpu::TextureViewDimension::D2Array,
        multisampled: false,
    };
    let samp = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("radiance-cache-bgl-sample"),
        entries: &[
            e(0, ubuf),
            e(1, tex_arr),
            e(2, tex_arr),
            e(3, samp),
            e(4, sbuf_ro),
        ],
    })
}

fn create_atlas(device: &wgpu::Device, label: &str, width: u32, height: u32, layers: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: ATLAS_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (tex, view)
}

struct RcRuntimeState {
    motion: MotionRefresh,
    native: Option<Box<placement::Clipmaps>>,
    room_revision: Option<u64>,
    far_bounds: [f32; 2],
    scheduler: ProbeScheduler,
    adaptive: AdaptiveConvergence,
    scratch_resets: Vec<u32>,
    scratch_updates: Vec<[u32; 4]>,
    /// (`--local-light-updates`) changed boxes not yet used to order the probes.
    changed: Vec<(Vec3, Vec3)>,
    stats: RadianceCacheStats,
    /// Full-budget convergence countdown (96 frames on cold start / teleport = 6 full passes over
    /// all 16,128 probes; 8 frames on small walking slice scrolls) before cruising at 512 probes/frame.
    converge_frames: u32,
}

impl RcRuntimeState {
    // This also switches the spherical frame. A held texel from the
    // previous orientation is invalid even if both rays missed detail.
    fn observe_far_bounds(&mut self, bounds: [f32; 2]) {
        if self.far_bounds != bounds {
            self.far_bounds = bounds;
            self.invalidate("distant environment changed");
        }
    }

    fn invalidate(&mut self, reason: &'static str) {
        self.room_revision = None;
        if let Some(grid) = &mut self.native {
            grid.source.forget_source();
        }
        self.restart(reason);
    }

    fn observe_source(
        &mut self, generation: (u64, u64, u64), lights: Option<bool>,
        lighting: Option<LightingSnapshot>, sources: LocalSources,
    ) -> bool {
        if self.native.is_none() { return false; }
        // Idle probe frames do not consume the switch. A geometry-only
        // motion check cannot reject light held on an unchanged wall.
        if self.room_revision.is_some_and(|old| old != sources.room) {
            self.invalidate("room lights changed");
        }
        self.room_revision = Some(sources.room);
        let grid = self.native.as_mut().unwrap();
        match grid.source.change(generation, lights, lighting, sources.editor) {
            native::Action::CheckMotion => true,
            native::Action::Reuse => false,
            native::Action::Reset(reason) => {
                // The new key already belongs to the frame about to be scheduled.
                self.restart(reason);
                false
            }
        }
    }

    // Multiple causes before a scheduled update share one clipmap restart.
    // Report the latest explicit cause, even when a restart is already pending.
    fn restart(&mut self, reason: &'static str) {
        self.motion.cells = 0;
        // causes before the next update share one restart: count it once, under the first
        let mut fresh = true;
        if let Some(grid) = &mut self.native {
            fresh = grid.invalidate();
            grid.source.reset(reason, grid.frames + 1);
        }
        if fresh {
            crate::cache_log::note("radiance_cache", reason, TOTAL_PROBES as u64);
        }
        self.scheduler.reset();
        self.adaptive.reset();
        self.converge_frames = 96;
    }
}

/// GPU 3-cascade toroidal world-space multi-bounce DDGI radiance cache.
pub struct RadianceCache {
    pub config: RadianceCacheConfig,
    _irr_tex: wgpu::Texture,
    irr_view: wgpu::TextureView,
    _vis_tex: wgpu::Texture,
    vis_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    reset_uni_buf: wgpu::Buffer,
    probe_state_buf: wgpu::Buffer,
    update_list_buf: wgpu::Buffer,
    reset_list_buf: wgpu::Buffer,
    _ray_scratch_buf: wgpu::Buffer,
    _irr_scratch_buf: wgpu::Buffer,
    _vis_scratch_buf: wgpu::Buffer,
    bgl_sample: wgpu::BindGroupLayout,
    sample_bg: wgpu::BindGroup,
    empty_bg: wgpu::BindGroup,
    bg_reset: wgpu::BindGroup,
    bg_trace: wgpu::BindGroup,
    bg_blend_irr: wgpu::BindGroup,
    bg_blend_vis: wgpu::BindGroup,
    bg_commit_irr: wgpu::BindGroup,
    bg_commit_vis: wgpu::BindGroup,
    pipe_reset: wgpu::ComputePipeline,
    relocate: Option<wgpu::ComputePipeline>,
    revalidate: Option<(wgpu::ComputePipeline, wgpu::BindGroup)>,
    /// (`--radiance-motion-moving-only`) the guard over the moving instances.
    /// (`--local-light-updates`) revoked probes first (`radiance_holes.rs`).
    holes: Option<holes::Gpu>,
    revalidate_moving: Option<(crate::rt_gi::lumen::speed::Experiment, wgpu::ComputePipeline)>,
    /// (`--traced-near-hits`) relocation and motion check on the near query.
    near: Option<[wgpu::ComputePipeline; 2]>,
    /// (`--traced-cache-any-hit`) the probe trace with the cache's yes-or-no visibility.
    any_hit: Option<wgpu::ComputePipeline>,
    pipe_trace: wgpu::ComputePipeline,
    pipe_blend_irr: wgpu::ComputePipeline,
    pipe_blend_vis: wgpu::ComputePipeline,
    pipe_commit_irr: wgpu::ComputePipeline,
    pipe_commit_vis: wgpu::ComputePipeline,
    state: Mutex<RcRuntimeState>,
    target_bytes: u64,
}

impl RadianceCache {
    /// Allocate the 3-cascade DDGI atlases, storage buffers, and compute pipelines
    /// using `RadianceCacheConfig::from_env()`.
    pub fn new(device: &wgpu::Device, rt_scene: &RtScene) -> Self {
        Self::with_config(device, rt_scene, RadianceCacheConfig::from_env())
    }

    /// Allocate the 3-cascade DDGI atlases, storage buffers, and compute pipelines
    /// with an explicit [`RadianceCacheConfig`].
    pub fn with_config(device: &wgpu::Device, rt_scene: &RtScene, config: RadianceCacheConfig) -> Self {
        let native = native::active();
        let banks = if native { 2 } else { 1 };
        let (_irr_tex, irr_view) = create_atlas(device, "rc-irr-atlas", IRR_ATLAS_W, IRR_ATLAS_H, banks * CASCADES as u32);
        let (_vis_tex, vis_view) = create_atlas(device, "rc-vis-atlas", VIS_ATLAS_W, VIS_ATLAS_H, CASCADES as u32);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rc-atlas-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let uni_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let zero_u = RcUniform::default();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rc-uniform"),
            contents: bytemuck::bytes_of(&zero_u),
            usage: uni_usage,
        });
        let reset_uni_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rc-reset-uniform"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: uni_usage,
        });

        let rw_storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let probe_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rc-probe-state"),
            size: probe_state_bytes(),
            usage: rw_storage,
            mapped_at_creation: false,
        });
        let update_list_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rc-update-list"),
            size: (MAX_ACTIVE_PROBES * 16) as u64,
            usage: rw_storage,
            mapped_at_creation: false,
        });
        let reset_list_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rc-reset-list"),
            size: (TOTAL_PROBES * 4) as u64,
            usage: rw_storage,
            mapped_at_creation: false,
        });
        let ray_scratch_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rc-ray-scratch"),
            size: (MAX_ACTIVE_PROBES * MAX_RAYS_PER_PROBE as usize * 16) as u64 + if native { native::MOTION_BYTES } else { 0 },
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let irr_scratch_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rc-irr-scratch"),
            size: (MAX_ACTIVE_PROBES * (IRR_OCT * IRR_OCT) as usize * 16) as u64 * u64::from(banks),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let vis_scratch_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rc-vis-scratch"),
            size: (MAX_ACTIVE_PROBES * (VIS_OCT * VIS_OCT) as usize * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let bgl_sample = create_sample_bind_group_layout(device);
        let bgl_empty = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rc-bgl-empty"),
            entries: &[],
        });

        let cs = wgpu::ShaderStages::COMPUTE;
        let ce = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty, count: None };
        let ubuf = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let sbuf_ro = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let sbuf_rw = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let tex_arr = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        };
        let store_arr = wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: ATLAS_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2Array,
        };

        let bgl_reset = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rc-bgl-reset"),
            entries: &[ce(1, sbuf_ro), ce(2, sbuf_rw), ce(13, ubuf)],
        });
        let bgl_trace = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rc-bgl-trace"),
            entries: &[ce(3, sbuf_ro), ce(4, sbuf_rw)],
        });
        let bgl_blend_irr = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rc-bgl-blend-irr"),
            entries: &[ce(3, sbuf_ro), ce(5, sbuf_ro), ce(6, sbuf_rw)],
        });
        let bgl_blend_vis = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rc-bgl-blend-vis"),
            entries: &[
                ce(0, ubuf),
                ce(2, sbuf_rw),
                ce(3, sbuf_ro),
                ce(5, sbuf_ro),
                ce(7, sbuf_rw),
                ce(8, tex_arr),
            ],
        });
        let bgl_commit_irr = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rc-bgl-commit-irr"),
            entries: &[ce(0, ubuf), ce(2, sbuf_rw), ce(3, sbuf_ro), ce(9, sbuf_ro), ce(11, store_arr)],
        });
        let bgl_commit_vis = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rc-bgl-commit-vis"),
            entries: &[ce(0, ubuf), ce(2, sbuf_rw), ce(3, sbuf_ro), ce(10, sbuf_ro), ce(12, store_arr)],
        });

        let be = |binding: u32, resource| wgpu::BindGroupEntry { binding, resource };
        let sample_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rc-bg-sample"),
            layout: &bgl_sample,
            entries: &[
                be(0, uniform_buf.as_entire_binding()),
                be(1, wgpu::BindingResource::TextureView(&irr_view)),
                be(2, wgpu::BindingResource::TextureView(&vis_view)),
                be(3, wgpu::BindingResource::Sampler(&sampler)),
                be(4, probe_state_buf.as_entire_binding()),
            ],
        });
        let empty_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rc-bg-empty"),
            layout: &bgl_empty,
            entries: &[],
        });
        let bg_reset = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rc-bg-reset"),
            layout: &bgl_reset,
            entries: &[
                be(1, reset_list_buf.as_entire_binding()),
                be(2, probe_state_buf.as_entire_binding()),
                be(13, reset_uni_buf.as_entire_binding()),
            ],
        });
        let bg_trace = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rc-bg-trace"),
            layout: &bgl_trace,
            entries: &[
                be(3, update_list_buf.as_entire_binding()),
                be(4, ray_scratch_buf.as_entire_binding()),
            ],
        });
        let bg_blend_irr = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rc-bg-blend-irr"),
            layout: &bgl_blend_irr,
            entries: &[
                be(3, update_list_buf.as_entire_binding()),
                be(5, ray_scratch_buf.as_entire_binding()),
                be(6, irr_scratch_buf.as_entire_binding()),
            ],
        });
        let bg_blend_vis = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rc-bg-blend-vis"),
            layout: &bgl_blend_vis,
            entries: &[
                be(0, uniform_buf.as_entire_binding()),
                be(2, probe_state_buf.as_entire_binding()),
                be(3, update_list_buf.as_entire_binding()),
                be(5, ray_scratch_buf.as_entire_binding()),
                be(7, vis_scratch_buf.as_entire_binding()),
                be(8, wgpu::BindingResource::TextureView(&vis_view)),
            ],
        });
        let bg_commit_irr = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rc-bg-commit-irr"),
            layout: &bgl_commit_irr,
            entries: &[
                be(0, uniform_buf.as_entire_binding()),
                be(2, probe_state_buf.as_entire_binding()),
                be(3, update_list_buf.as_entire_binding()),
                be(9, irr_scratch_buf.as_entire_binding()),
                be(11, wgpu::BindingResource::TextureView(&irr_view)),
            ],
        });
        let bg_commit_vis = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rc-bg-commit-vis"),
            layout: &bgl_commit_vis,
            entries: &[
                be(0, uniform_buf.as_entire_binding()),
                be(2, probe_state_buf.as_entire_binding()),
                be(3, update_list_buf.as_entire_binding()),
                be(10, vis_scratch_buf.as_entire_binding()),
                be(12, wgpu::BindingResource::TextureView(&vis_view)),
            ],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("radiance_cache.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let make_pipe = |label: &str, g1: &wgpu::BindGroupLayout, g2: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(rt_scene.bind_group_layout()), Some(g1), Some(g2)],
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

        let revalidate = native.then(|| {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lumen prior directional visibility"),
                layout: &bgl_blend_vis,
                entries: &[
                    be(0, uniform_buf.as_entire_binding()),
                    be(2, probe_state_buf.as_entire_binding()),
                    be(3, update_list_buf.as_entire_binding()),
                    be(5, ray_scratch_buf.as_entire_binding()),
                    be(7, vis_scratch_buf.as_entire_binding()),
                    be(8, wgpu::BindingResource::TextureView(&irr_view)),
                ],
            });
            (make_pipe("lrc_revalidate", &bgl_empty, &bgl_blend_vis), group)
        });
        let guard = crate::rt_gi::lumen::speed::Experiment::motion_guard();
        let revalidate_moving = (native && guard.build()).then(|| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("radiance_cache.wgsl, motion guard over moving instances"),
                source: wgpu::ShaderSource::Wgsl(crate::rt_gi::lumen::motion_guard::source(&shader_source()).into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("lrc_revalidate"),
                bind_group_layouts: &[Some(rt_scene.bind_group_layout()), Some(&bgl_empty), Some(&bgl_blend_vis)],
                immediate_size: 0,
            });
            (guard, device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("lrc_revalidate"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("lrc_revalidate"),
                compilation_options: Default::default(),
                cache: None,
            }))
        });
        let relocate = native.then(|| make_pipe("lrc_relocate", &bgl_empty, &bgl_blend_vis));
        let holes = native.then(|| holes::Gpu::new(device, &probe_state_buf, &update_list_buf));
        let near = (native && crate::rt_near::build()).then(|| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("radiance_cache.wgsl, near hits"),
                source: wgpu::ShaderSource::Wgsl(crate::rt_near::radiance(shader_source()).into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("lrc near"),
                bind_group_layouts: &[Some(rt_scene.bind_group_layout()), Some(&bgl_empty), Some(&bgl_blend_vis)],
                immediate_size: 0,
            });
            ["lrc_relocate", "lrc_revalidate"].map(|label| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label), layout: Some(&layout), module: &module,
                    entry_point: Some(label), compilation_options: Default::default(), cache: None,
                })
            })
        });
        let any_hit = crate::rt_near::build_cache().then(|| crate::rt_near::cache_any_hit(&shader_source())).flatten().map(|code| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("radiance_cache.wgsl, cache any hit"),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rc_trace"),
                bind_group_layouts: &[Some(rt_scene.bind_group_layout()), Some(&bgl_sample), Some(&bgl_trace)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("rc_trace"), layout: Some(&layout), module: &module,
                entry_point: Some("rc_trace"), compilation_options: Default::default(), cache: None,
            })
        });
        let pipe_reset = make_pipe("rc_reset_probes", &bgl_empty, &bgl_reset);
        let pipe_trace = make_pipe("rc_trace", &bgl_sample, &bgl_trace);
        let pipe_blend_irr = make_pipe("rc_blend_irr", &bgl_sample, &bgl_blend_irr);
        let pipe_blend_vis = make_pipe("rc_blend_vis", &bgl_empty, &bgl_blend_vis);
        let pipe_commit_irr = make_pipe("rc_commit_irr", &bgl_empty, &bgl_commit_irr);
        let pipe_commit_vis = make_pipe("rc_commit_vis", &bgl_empty, &bgl_commit_vis);

        Self {
            config,
            _irr_tex,
            irr_view,
            _vis_tex,
            vis_view,
            sampler,
            uniform_buf,
            reset_uni_buf,
            probe_state_buf,
            update_list_buf,
            reset_list_buf,
            _ray_scratch_buf: ray_scratch_buf,
            _irr_scratch_buf: irr_scratch_buf,
            _vis_scratch_buf: vis_scratch_buf,
            bgl_sample,
            sample_bg,
            empty_bg,
            bg_reset,
            bg_trace,
            bg_blend_irr,
            bg_blend_vis,
            bg_commit_irr,
            bg_commit_vis,
            pipe_reset,
            relocate,
            revalidate,
            revalidate_moving,
            holes,
            near,
            any_hit,
            pipe_trace,
            pipe_blend_irr,
            pipe_blend_vis,
            pipe_commit_irr,
            pipe_commit_vis,
            state: Mutex::new(RcRuntimeState {
                native: native.then(|| Box::new(placement::Clipmaps::default())),
                room_revision: None,
                far_bounds: [0.; 2],
                motion: MotionRefresh::for_launch(crate::rt_gi::process_args()),
                scheduler: ProbeScheduler::new(),
                adaptive: AdaptiveConvergence::new(),
                scratch_resets: Vec::with_capacity(TOTAL_PROBES),
                scratch_updates: Vec::with_capacity(MAX_ACTIVE_PROBES),
                changed: Vec::new(),
                stats: RadianceCacheStats::default(),
                converge_frames: 96,
            }),
            target_bytes: compute_target_bytes() + if native { native::EXTRA_BYTES } else { 0 },
        }
    }

    /// Scroll the 3 toroidal cascades around `camera_pos`, invalidate freshly exposed slices,
    /// prioritize up to `1,024` probes/frame, and dispatch trace + irradiance/visibility blend
    /// + 1 px octahedral gutter commit passes.
    pub fn update(
        &mut self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        camera_pos: Vec3,
        rt_scene: &RtScene,
        frame_idx: u32,
    ) {
        self.encode_with_ts(queue, enc, camera_pos, rt_scene, frame_idx, None);
    }

    /// Interior-mutable entry point for `Renderer::encode_with_ids(&self, ...)`.
    pub fn encode(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        camera_pos: Vec3,
        rt_scene: &RtScene,
        frame_idx: u32,
    ) {
        self.encode_with_ts(queue, enc, camera_pos, rt_scene, frame_idx, None);
    }

    /// Same as [`Self::update`], with optional compute-pass GPU timestamp writes.
    pub fn update_with_ts(
        &mut self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        camera_pos: Vec3,
        rt_scene: &RtScene,
        frame_idx: u32,
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) {
        self.encode_with_ts(queue, enc, camera_pos, rt_scene, frame_idx, ts);
    }

    /// Interior-mutable entry point for `Renderer::encode_with_ids(&self, ...)` that feeds
    /// current sun/sky lighting and underground state into adaptive temporal convergence.
    pub fn encode_with_look(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        camera_pos: Vec3,
        rt_scene: &RtScene,
        look: &crate::look::LookGpu,
        underground: bool,
        frame_idx: u32,
    ) {
        let sources = if self.lumen_radiance_cache_active() {
            hit_cache::local_sources(look, rt_scene.regional)
        } else { LocalSources::default() };
        self.encode_observed_with_look(queue, enc, camera_pos, rt_scene, look, underground, frame_idx, sources, None);
    }

    pub(crate) fn encode_observed_with_look(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        camera_pos: Vec3,
        rt_scene: &RtScene,
        look: &crate::look::LookGpu,
        underground: bool,
        frame_idx: u32,
        sources: LocalSources,
        probe_ts: crate::lighting::Ts<'_>,
    ) {
        let snap = LightingSnapshot::from_look(look, camera_pos, underground);
        native::FRAME_S.store((look.sky.frame_dt() as f32).to_bits(), std::sync::atomic::Ordering::Relaxed);
        let lights = self.lumen_radiance_cache_active().then(|| look.sky.options().lights);
        self.encode_observed(queue, enc, camera_pos, rt_scene, frame_idx, Some(snap), None, lights, sources, probe_ts);
    }

    /// Interior-mutable entry point accepting an explicit [`LightingSnapshot`].
    pub fn encode_with_lighting(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        camera_pos: Vec3,
        rt_scene: &RtScene,
        frame_idx: u32,
        lighting: Option<LightingSnapshot>,
    ) {
        self.encode_with_lighting_ts(queue, enc, camera_pos, rt_scene, frame_idx, lighting, None);
    }

    /// Interior-mutable version of [`Self::update_with_ts`].
    pub fn encode_with_ts(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        camera_pos: Vec3,
        rt_scene: &RtScene,
        frame_idx: u32,
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) {
        self.encode_with_lighting_ts(queue, enc, camera_pos, rt_scene, frame_idx, None, ts);
    }

    /// Full interior-mutable update entry point with optional [`LightingSnapshot`] and GPU timestamps.
    pub fn encode_with_lighting_ts(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        camera_pos: Vec3,
        rt_scene: &RtScene,
        frame_idx: u32,
        lighting: Option<LightingSnapshot>,
        ts: Option<(&wgpu::QuerySet, u32)>,
    ) {
        self.encode_observed(queue, enc, camera_pos, rt_scene, frame_idx, lighting, ts, None, LocalSources::default(), None);
    }

    fn encode_observed(
        &self,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        camera_pos: Vec3,
        rt_scene: &RtScene,
        frame_idx: u32,
        lighting: Option<LightingSnapshot>,
        ts: Option<(&wgpu::QuerySet, u32)>,
        lights: Option<bool>,
        sources: LocalSources,
        probe_ts: crate::lighting::Ts<'_>,
    ) {
        let t0 = std::time::Instant::now();
        let (live, generation) = if self.lumen_radiance_cache_active() {
            rt_scene.lumen_generation()
        } else { (rt_scene.live(), (0, 0, 0)) };
        let local = local_light_wanted();
        let mut changed = if local { rt_scene.take_probe_changes() } else { Vec::new() };
        let mut st = self.state.lock().unwrap();
        st.stats.frames += 1;

        if !camera_pos.is_finite() || !live {
            if st.native.is_some() { st.invalidate("scene unavailable"); }
            if let Some((q, slot)) = ts {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("radiance-cache (idle)"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: q,
                        beginning_of_pass_write_index: Some(slot),
                        end_of_pass_write_index: Some(slot + 1),
                    }),
                });
            }
            return;
        }

        // Far walls replace the environment only. A near-depth comparison
        // cannot validate them after a static edit or a live switch change.
        if st.native.is_some() {
            let [_, near, far, _] = crate::reflected_city::uniform(
                rt_scene.regional, rt_scene.config.scene_radius_m,
            );
            st.observe_far_bounds([near, far]);
        }
        let far_bounds = st.far_bounds;
        if let Some(grid) = &mut st.native {
            grid.source.local = local && far_bounds[1] == 0.;
        }
        // (kept until a change takes them: a box is noted before the frame whose TLAS has it)
        st.changed.append(&mut changed);
        st.changed.truncate(64);
        let before = st.native.as_ref().map_or(0, |g| g.source.local_changes);
        let revalidate = st.observe_source(generation, lights, lighting, sources);
        let changed_now = st.native.as_ref().is_some_and(|g| g.source.local_changes > before);
        let mut boxes = if changed_now { std::mem::take(&mut st.changed) } else { Vec::new() };
        if let Some(grid) = &mut st.native
            && changed_now
        {
            grid.holes.changed();
            let (kept, first) = grid.refresh_first(camera_pos, &mut boxes);
            crate::cache_log::note("radiance_cache", "kept over a static change", kept as u64);
            crate::cache_log::note("radiance_cache", "traced first after a static change", first as u64);
        }
        let rays_per_probe = if st.native.is_some() {
            MAX_RAYS_PER_PROBE
        } else { self.config.rays_per_probe.clamp(8, MAX_RAYS_PER_PROBE) };
        let RcRuntimeState { scheduler, adaptive, scratch_resets, scratch_updates, stats, converge_frames, native, motion, changed: _, far_bounds: _, room_revision: _ } = &mut *st;
        let adaptive_step = match lighting {
            Some(snap) => adaptive.step(snap, self.config.hysteresis, self.config.adaptive_convergence),
            None => adaptive.step_camera_only(camera_pos, self.config.hysteresis, self.config.adaptive_convergence),
        };
        // Once all 16,128 probes have finished >= 6 full convergence passes (`converge_frames == 0`),
        // no dirty probes remain, no adaptive lighting transition is active, and the camera is not
        // scrolling a cascade slice, cruise at 512 probes x full 32 rays/probe (zero angular
        // variance loss), bursting back to 1,024 immediately on scroll/warp/lighting shift.
        let steady_state = native.is_none() && *converge_frames == 0
            && scheduler.dirty_backlog() == 0
            && !scheduler.will_scroll(camera_pos)
            && adaptive_step.c0_boost <= 0.0
            && self.config.active_probes_per_frame == MAX_ACTIVE_PROBES as u32
            && self.config.rays_per_probe == DEFAULT_RAYS_PER_PROBE;
        let budget = if steady_state {
            512
        } else {
            (self.config.active_probes_per_frame as usize).clamp(1, MAX_ACTIVE_PROBES)
        };
        let (scrolled, active) = if let Some(grid) = native {
            motion.schedule(grid, camera_pos, budget, scratch_resets, scratch_updates)
        } else {
            scheduler.step_with_c0_boost(camera_pos, budget, adaptive_step.c0_boost, scratch_resets, scratch_updates)
        };
        // (a restart drops every cell and is counted as that; here the grid's moves alone)
        let moved = native.as_ref().map_or(scrolled, |grid| grid.scrolled);
        if moved > 0 {
            crate::cache_log::note("radiance_cache", "scrolled", moved as u64);
        }
        if scrolled > MAX_ACTIVE_PROBES {
            *converge_frames = 96;
        } else if scrolled > 0 {
            *converge_frames = (*converge_frames).max(8);
        } else if scheduler.dirty_backlog() == 0 && *converge_frames > 0 {
            *converge_frames -= 1;
        }

        let origins = native.as_ref().map_or_else(|| scheduler.origins(), |m| m.origins.map(Some));
        let mut origin_spacing = [[0.0f32; 4]; CASCADES];
        let mut dims_pad = [[0u32; 4]; CASCADES];
        let mut scroll_offset = [[0i32; 4]; CASCADES];
        for c in 0..CASCADES {
            let o = origins[c].unwrap_or([0, 0, 0]);
            let s = if native.is_some() { placement::spacing(c) } else { CASCADE_SPACING[c] };
            origin_spacing[c] = [o[0] as f32 * s, o[1] as f32 * s, o[2] as f32 * s, s];
            dims_pad[c] = [CASCADE_DIMS[c][0], CASCADE_DIMS[c][1], CASCADE_DIMS[c][2], CASCADE_OFFSETS[c]];
            scroll_offset[c] = [o[0], o[1], o[2], 0];
        }

        // Only .xyz is needed for the ring. The two spare flag words
        // carry the same radii as the reflection pass, zero for regions.
        scroll_offset[0][3] = far_bounds[0].to_bits() as i32;
        scroll_offset[1][3] = far_bounds[1].to_bits() as i32;
        let uniform = RcUniform {
            origin_spacing,
            dims_pad,
            scroll_offset,
            frame_rot: if native.is_some() {
                camera_pos.extend(2. * crate::rt_gi::RtGiConfig::default().reach_m).to_array()
            } else { frame_rotation_quat(frame_idx) },
            params: [
                // (the native cache has no per-frame hysteresis: this is its ease-in)
                if native.is_some() { native::ease(f32::from_bits(native::FRAME_S.load(std::sync::atomic::Ordering::Relaxed))) } else { adaptive_step.hysteresis },
                self.config.normal_bias.max(0.0),
                self.config.view_bias.max(0.0),
                self.config.bounce_gain.clamp(0.0, 0.95),
            ],
            update_counts: [active as u32, rays_per_probe, frame_idx, self.config.debug_mode],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));

        let reset_count = scratch_resets.len() as u32;
        if reset_count > 0 {
            queue.write_buffer(&self.reset_list_buf, 0, bytemuck::cast_slice(scratch_resets));
            queue.write_buffer(&self.reset_uni_buf, 0, bytemuck::cast_slice(&[reset_count, 0, 0, 0]));
        }
        if active > 0 {
            queue.write_buffer(&self.update_list_buf, 0, bytemuck::cast_slice(scratch_updates));
        }

        let holes = self.holes.as_ref().filter(|_| local && active > 0);
        if let (Some(holes), Some(grid)) = (holes, native.as_mut()) {
            let (number, room) = grid.room;
            holes.begin(queue, &mut grid.holes, number, room, active);
        }

        let native_ts = probe_ts.filter(|_| self.lumen_radiance_cache_active());
        let ts = ts.or_else(|| native_ts.map(|(q, base)| (q, base + crate::lighting::Q_LUMEN_RADIANCE)));
        let timed_motion = revalidate && native_ts.is_some();
        let near = self.near.as_ref().filter(|_| crate::rt_near::active());
        let prepare = |pass: &mut wgpu::ComputePass<'_>| {
            if reset_count > 0 {
                pass.set_pipeline(&self.pipe_reset);
                pass.set_bind_group(1, &self.empty_bg, &[]);
                pass.set_bind_group(2, &self.bg_reset, &[]);
                pass.dispatch_workgroups(reset_count.div_ceil(64), 1, 1);
            }
            if revalidate && let Some((pipeline, group)) = &self.revalidate {
                // (`--radiance-motion-moving-only`) the whole guard runs once after a
                // static change that keeps the instance set, and on the near query.
                let moving = self.revalidate_moving.as_ref()
                    .filter(|(e, _)| near.is_none() && e.active() && rt_scene.statics_checked());
                if moving.is_none() { rt_scene.mark_statics_checked(); }
                let pipeline = moving.map_or(pipeline, |(_, moving)| moving);
                pass.set_pipeline(near.map_or(pipeline, |n| &n[1]));
                pass.set_bind_group(1, &self.empty_bg, &[]);
                pass.set_bind_group(2, group, &[]);
                pass.dispatch_workgroups(TOTAL_PROBES as u32, 1, 1);
            }
        };
        // Revalidate the remaining cells after clearing newly scrolled slots. Split
        // this work only for requested timing. Neither interval includes the other.
        if timed_motion {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radiance-cache-motion-and-scroll"),
                timestamp_writes: crate::lighting::compute_writes(native_ts, crate::lighting::Q_LUMEN_REVALIDATE),
            });
            pass.set_bind_group(0, rt_scene.bind_group(), &[]);
            prepare(&mut pass);
        }
        // Pass 1: read-only atlas. Trace the scheduled probes and accumulate
        // irradiance and visibility into per-frame scratch buffers.
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radiance-cache-trace-blend"),
                timestamp_writes: ts.map(|(q, slot)| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: Some(slot),
                    end_of_pass_write_index: None,
                }),
            });
            pass.set_bind_group(0, rt_scene.bind_group(), &[]);
            if !timed_motion { prepare(&mut pass); }
            if let Some(holes) = holes {
                holes.encode(&mut pass);
                pass.set_bind_group(0, rt_scene.bind_group(), &[]);
            }
            if active > 0 {
                if let Some(relocate) = &self.relocate {
                    pass.set_pipeline(near.map_or(relocate, |n| &n[0]));
                    pass.set_bind_group(1, &self.empty_bg, &[]);
                    pass.set_bind_group(2, &self.bg_blend_vis, &[]);
                    pass.dispatch_workgroups(active as u32, 1, 1);
                }
                pass.set_pipeline(self.any_hit.as_ref().filter(|_| crate::rt_near::cache_active()).unwrap_or(&self.pipe_trace));
                pass.set_bind_group(1, &self.sample_bg, &[]);
                pass.set_bind_group(2, &self.bg_trace, &[]);
                pass.dispatch_workgroups(active as u32, rays_per_probe.div_ceil(32), 1);

                pass.set_pipeline(&self.pipe_blend_irr);
                pass.set_bind_group(2, &self.bg_blend_irr, &[]);
                pass.dispatch_workgroups(active as u32, 1, 1);

                pass.set_pipeline(&self.pipe_blend_vis);
                pass.set_bind_group(1, &self.empty_bg, &[]);
                pass.set_bind_group(2, &self.bg_blend_vis, &[]);
                pass.dispatch_workgroups(active as u32, 1, 1);
            }
        }

        // Pass 2: Atlases bound strictly `STORAGE_BINDING` (`WriteOnly`).
        // Commits 10x10 irradiance and 14x14 visibility tiles with exact 1 px octahedral gutters.
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("radiance-cache-commit"),
                timestamp_writes: ts.map(|(q, slot)| wgpu::ComputePassTimestampWrites {
                    query_set: q,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(slot + 1),
                }),
            });
            if active > 0 {
                pass.set_bind_group(0, rt_scene.bind_group(), &[]);
                pass.set_bind_group(1, &self.empty_bg, &[]);

                pass.set_pipeline(&self.pipe_commit_irr);
                pass.set_bind_group(2, &self.bg_commit_irr, &[]);
                pass.dispatch_workgroups(active as u32, 1, 1);

                pass.set_pipeline(&self.pipe_commit_vis);
                pass.set_bind_group(2, &self.bg_commit_vis, &[]);
                pass.dispatch_workgroups(active as u32, 1, 1);
            }
        }

        if let Some(holes) = holes {
            holes.read_back(enc);
        }

        stats.traced_frames += 1;
        stats.probes_updated += active as u64;
        stats.probes_scrolled += scrolled as u64;
        stats.dirty_backlog = native.as_ref().map_or_else(|| scheduler.dirty_backlog(), |m| m.pending as _);
        stats.effective_hysteresis = adaptive_step.hysteresis;
        stats.adaptive_stress = adaptive_step.stress;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        stats.encode_ms_sum += ms;
        stats.encode_ms_max = stats.encode_ms_max.max(ms);
    }

    /// Force full cascade invalidation on the next update (e.g. TOD jump or instant warp).
    pub fn reset(&self) {
        self.state.lock().unwrap().invalidate("world reset");
    }

    pub fn irr_view(&self) -> &wgpu::TextureView {
        &self.irr_view
    }

    pub fn vis_view(&self) -> &wgpu::TextureView {
        &self.vis_view
    }

    pub fn uniform_buf(&self) -> &wgpu::Buffer {
        &self.uniform_buf
    }

    pub fn probe_state_buf(&self) -> &wgpu::Buffer {
        &self.probe_state_buf
    }

    pub fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    pub fn sample_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bgl_sample
    }

    pub fn sample_bind_group(&self) -> &wgpu::BindGroup {
        &self.sample_bg
    }

    pub fn target_bytes(&self) -> u64 {
        self.target_bytes
    }

    pub fn stats(&self) -> RadianceCacheStats {
        self.state.lock().unwrap().stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{self, ShaderFeatures};

    fn validate_wgsl(label: &str, src: &str) -> wgpu::naga::Module {
        let module = wgpu::naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{label}: WGSL parse error:\n{}", e.emit_to_string(src)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: WGSL validation error:\n{}", e.emit_to_string(src)));
        module
    }

    #[test]
    fn dynamic_probe_relocation_and_support_gpu() {
        let opts = crate::GpuOptions::default();
        let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP radiance cache GPU: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        // Exercise the two update helpers and the sampler's weighting on a
        // single block-cascade probe. No scene, ray extension or atlas needed.
        let d = &ctx.device;
        let run = |dynamic_lighting| {
            let features = ShaderFeatures { dynamic_lighting, radiance_cache: true, ..ShaderFeatures::NONE };
            let src = look::with_shader_features(features, || {
                let update = look::sf_select(crate::wgsl!("radiance_cache.wgsl"));
                let begin = update.find("fn rc_trace_state(").unwrap();
                let end = update[begin..].find("@compute").unwrap() + begin;
                sample_wgsl_at(1) + "\n" + &update[begin..end] + r#"
@group(0) @binding(0) var<storage, read_write> result: array<vec4f, 6>;
@compute @workgroup_size(1)
fn check_probe() {
    // A half-metre relocation, then a centimetre of settling in an 8 m cell.
    let a = rc_publish_probe(vec4f(0., 0., 0., 11.), vec3f(.5, 0., 0.), 8.);
    let b = rc_publish_probe(rc_trace_state(a), vec3f(.51, 0., 0.), 8.);
    result[0] = a.published;
    result[1] = rc_trace_state(a);
    result[2] = b.published;
    result[3] = rc_trace_state(b);
    // Eight equal open taps vs one tap facing away from the receiver.
    result[4] = vec4f(8. * rc_tap_weights(.125, 1., 1., 1., 1., 1.),
                     rc_tap_weights(1., .02, 1., 1., 1., 1.));
    // Occluded or largely backfacing: both cases must lose confidence.
    result[5] = vec4f(rc_tap_weights(1., 1., .01, 1., 1., 1.),
                     rc_tap_weights(1., 1., 1., .05, 1., 1.));
}
"#
            });
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("probe relocation"), source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: None, module: &module, entry_point: Some("check_probe"),
                compilation_options: Default::default(), cache: None,
            });
            let size = 6 * 16;
            let buffer = |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
            let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
            let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
            let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }],
            });
            let mut enc = d.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
            ctx.queue.submit([enc.finish()]);
            bytemuck::pod_collect_to_vec::<u8, [f32; 4]>(&crate::read_mapped(&ctx, &read).unwrap())
        };
        let legacy = run(false);
        assert_eq!(legacy[0], [0.5, 0., 0., 12.]);
        assert_eq!(legacy[0], legacy[1]);
        assert!(legacy[4][0] < 0.4 && legacy[4][1] == 1. && legacy[4][3] == 1.);
        assert_eq!(legacy[5][1], 1.);
        let revised = run(true);
        assert_eq!(revised[0], [0., 0., 0., 12.]);
        assert_eq!(revised[1], [0.5, 0., 0., 0.]);
        assert_eq!(revised[2], [0.5, 0., 0., 1.]);
        assert_eq!(revised[3], [0.51, 0., 0., 1.]);
        assert_eq!(revised[4][..2], [1., 1.]);
        for pair in [&revised[4][2..], &revised[5][..2], &revised[5][2..]] {
            assert!(pair[0] < 0.02 && pair[0] == pair[1], "untrusted support: {pair:?}");
        }
    }

    #[test]
    fn rc_uniform_layout_and_wgsl_validation() {
        assert_eq!(std::mem::size_of::<RcUniform>(), 192);
        assert_eq!(std::mem::size_of::<RcUniform>() % 16, 0);

        let variants: [(&str, ShaderFeatures); 6] = [
            ("NONE", ShaderFeatures::NONE),
            ("DYNAMIC", ShaderFeatures { dynamic_lighting: true, radiance_cache: true, ..ShaderFeatures::NONE }),
            ("ALL", ShaderFeatures::ALL),
            ("RT_REFINE", ShaderFeatures { rt_refine: true, ..ShaderFeatures::NONE }),
            ("INTERIOR_PBR", ShaderFeatures { interior_pbr: true, rt_refine: true, ..ShaderFeatures::NONE }),
            (
                "INTERIOR_VOLUMES",
                ShaderFeatures { interior_volumes: true, rt_refine: true, uv0_maps: true, ..ShaderFeatures::ALL },
            ),
        ];

        for (name, sf) in variants {
            let src = look::with_shader_features(sf, shader_source);
            let module = validate_wgsl(name, &src);
            let (_, probe) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("RcProbe")).unwrap();
            let wgpu::naga::TypeInner::Struct { span: stride, .. } = probe.inner else { panic!("RcProbe is not a struct") };
            assert_eq!(u64::from(stride) * TOTAL_PROBES as u64, look::with_shader_features(sf, probe_state_bytes));
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some("RcUniform"))
                .expect("RcUniform struct present");
            let wgpu::naga::TypeInner::Struct { span, .. } = ty.inner else {
                panic!("RcUniform is not a struct");
            };
            assert_eq!(span as usize, std::mem::size_of::<RcUniform>(), "{name}: RcUniform span mismatch");

            let entries: Vec<&str> = module.entry_points.iter().map(|ep| ep.name.as_str()).collect();
            for req in ["rc_reset_probes", "rc_trace", "rc_blend_irr", "rc_blend_vis", "rc_commit_irr", "rc_commit_vis"] {
                assert!(entries.contains(&req), "{name}: missing entry point {req}");
            }
        }
    }

    #[test]
    fn sample_wgsl_validates_standalone_and_remapped() {
        let probe_ep = r#"
@compute @workgroup_size(1)
fn test_sample() {
    let s = rc_sample_irradiance(vec3<f32>(1.0, 2.0, 3.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    _ = s.x;
}
"#;
        validate_wgsl("sample_group3", &format!("{}\n{}", SAMPLE_WGSL, probe_ep));
        validate_wgsl("sample_group1", &format!("{}\n{}", sample_wgsl_at(1), probe_ep));
    }

    #[test]
    fn dynamic_lighting_composes_cache_reflections_and_fallback() {
        for cached in [false, true] {
            for rt_refine in [false, true] {
                let f = ShaderFeatures {
                    dynamic_lighting: true,
                    radiance_cache: cached,
                    hybrid_reflect: true,
                    rt_reflect: true,
                    rt_refine,
                    photoreal: rt_refine,
                    ..ShaderFeatures::ALL
                };
                look::with_shader_features(f, || {
                    let refl = crate::rt_reflect::shader_source();
                    assert_eq!(refl.contains("fn rr_bounced_hit("), cached);
                    assert_eq!(refl.contains("fn rc_sample_irradiance("), cached);
                    validate_wgsl("reflected radiance", &refl);
                    validate_wgsl("probe cache", &shader_source());
                    let composite = crate::rt_composite::shader_source();
                    assert_eq!(composite.contains("let ddgi_e = ddgi.rgb;"), cached);
                    assert!(!composite.contains("ddgi.rgb + look.ambient"));
                    validate_wgsl("composite", &composite);
                    validate_wgsl("GI", &crate::rt_gi::shader_source());
                });
            }
        }
    }

    #[test]
    fn sample_wgsl_composes_cleanly_with_rt_consumers() {
        look::with_shader_features(ShaderFeatures::NONE, || {
            let gi_src = format!("{}\n{}", crate::rt_gi::shader_source(), SAMPLE_WGSL);
            validate_wgsl("rt_gi+sample_g3", &gi_src);

            let refl_src = format!("{}\n{}", crate::rt_reflect::shader_source(), SAMPLE_WGSL);
            validate_wgsl("rt_reflect+sample_g3", &refl_src);

            let comp_src = format!(
                "{}\n{}\n{}",
                look::look_common_source(),
                sample_wgsl_at(1),
                look::sf_select(crate::wgsl!("rt_composite.wgsl")),
            );
            validate_wgsl("rt_composite+sample_g1", &comp_src);
        });
    }

    #[test]
    fn toroidal_wrap_handles_positive_zero_and_negative_coords() {
        for dim in [8u32, 10, 24] {
            for coord in -500..=500 {
                let t = toroidal_wrap(coord, dim);
                assert!(t < dim, "wrapped coord {t} >= dim {dim}");
                let next = toroidal_wrap(coord + dim as i32, dim);
                assert_eq!(t, next, "periodicity failed at {coord} mod {dim}");
            }
        }

        // Verify logical -> toroidal -> logical exact round-trip across signed origins.
        for c in 0..CASCADES {
            let dims = CASCADE_DIMS[c];
            for &origin in &[[-37, -15, -41], [0, 0, 0], [123, -4, 999]] {
                for lz in 0..dims[2] {
                    for ly in 0..dims[1] {
                        for lx in 0..dims[0] {
                            let wg = [origin[0] + lx as i32, origin[1] + ly as i32, origin[2] + lz as i32];
                            let tc = toroidal_coord(wg, dims);
                            let recovered = toroidal_to_logical(tc, origin, dims);
                            assert_eq!(recovered, [lx, ly, lz]);
                            assert!(probe_flat_index(c, tc) < TOTAL_PROBES);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn scroll_invalidation_slice_counts() {
        let mut out = Vec::new();

        // Cold start invalidates every probe in the cascade.
        let n_init = collect_scrolled_probes(0, None, [-12, -5, -12], &mut out);
        assert_eq!(n_init, 24 * 10 * 24);
        assert_eq!(n_init, 5760);

        // No movement invalidates 0 probes.
        out.clear();
        assert_eq!(collect_scrolled_probes(0, Some([-12, -5, -12]), [-12, -5, -12], &mut out), 0);

        // Single-step X scroll (+1) invalidates exactly one YZ slice: 10 * 24 = 240 probes.
        out.clear();
        assert_eq!(collect_scrolled_probes(0, Some([-12, -5, -12]), [-11, -5, -12], &mut out), 240);

        // Single-step negative Z scroll (-1) invalidates exactly one XY slice: 24 * 10 = 240 probes.
        out.clear();
        assert_eq!(collect_scrolled_probes(0, Some([0, 0, 0]), [0, 0, -1], &mut out), 240);

        // Diagonal XZ scroll (+1, 0, +1) invalidates 240 + 240 - 10 = 470 probes.
        out.clear();
        assert_eq!(collect_scrolled_probes(0, Some([0, 0, 0]), [1, 0, 1], &mut out), 470);

        // Y scroll (+1) on C2 (24x8x24) invalidates 24 * 24 = 576 probes.
        out.clear();
        assert_eq!(collect_scrolled_probes(2, Some([0, 0, 0]), [0, 1, 0], &mut out), 576);

        // Full 3-axis step (+1, +1, +1) on C0: 5760 - 23*9*23 = 5760 - 4761 = 999 probes.
        out.clear();
        assert_eq!(collect_scrolled_probes(0, Some([0, 0, 0]), [1, 1, 1], &mut out), 999);

        // Teleport (>= grid dim) invalidates the entire cascade.
        out.clear();
        assert_eq!(collect_scrolled_probes(2, Some([0, 0, 0]), [100, 0, 0], &mut out), 4608);

        // Deadband hysteresis prevents thrashing across a half-cell boundary.
        let o0 = cascade_scroll_origin(None, Vec3::ZERO, CASCADE_DIMS[0], CASCADE_SPACING[0]);
        let anchor_x = (o0[0] + CASCADE_DIMS[0][0] as i32 / 2) as f32 * CASCADE_SPACING[0];
        let slight_shift = Vec3::new(anchor_x + 0.60 * CASCADE_SPACING[0], 0.0, 0.0);
        assert_eq!(
            cascade_scroll_origin(Some(o0), slight_shift, CASCADE_DIMS[0], CASCADE_SPACING[0]),
            o0,
            "motion inside deadband should not scroll"
        );
        let real_shift = Vec3::new(anchor_x + 0.85 * CASCADE_SPACING[0], 0.0, 0.0);
        assert_eq!(
            cascade_scroll_origin(Some(o0), real_shift, CASCADE_DIMS[0], CASCADE_SPACING[0])[0],
            o0[0] + 1,
            "motion past deadband should scroll by +1"
        );
    }

    #[test]
    fn octahedral_encode_decode_roundtrip_accuracy() {
        let mut max_err = 0.0f32;

        // Cardinal axes, diagonals, and hemisphere seam directions.
        let specials = [
            Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z,
            Vec3::new(1.0, 1.0, 1.0).normalize(),
            Vec3::new(-1.0, 1.0, -1.0).normalize(),
            Vec3::new(1.0, -1.0, -1.0).normalize(),
            Vec3::new(-1.0, -1.0, -1.0).normalize(),
            Vec3::new(1.0, 0.0, -1e-4).normalize(),
            Vec3::new(-1.0, 0.0, -1e-4).normalize(),
            Vec3::new(0.0, 1.0, -1e-4).normalize(),
            Vec3::new(0.0, -1.0, -1e-4).normalize(),
        ];
        for d in specials {
            let uv = oct_encode_cpu(d);
            assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
            let back = oct_decode_cpu(uv);
            max_err = max_err.max((d - back).length());
        }

        // 10,000 spherical Fibonacci directions covering the entire sphere uniformly.
        let n = 10_000u32;
        for i in 0..n {
            let f = i as f32;
            let cos_t = 1.0 - (2.0 * f + 1.0) / n as f32;
            let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
            let az = std::f32::consts::TAU * (f * 0.618_034_f32).fract();
            let d = Vec3::new(az.cos() * sin_t, cos_t, az.sin() * sin_t).normalize();
            let uv = oct_encode_cpu(d);
            let back = oct_decode_cpu(uv);
            max_err = max_err.max((d - back).length());
        }

        assert!(max_err < 1e-4, "octahedral round-trip max error {max_err} >= 1e-4");
    }

    #[test]
    fn octahedral_gutter_border_continuity() {
        for oct in [IRR_OCT, VIS_OCT] {
            let tile = oct + 2;
            let n = oct as f32;
            // Every gutter texel should match the direction just outside the interior boundary.
            for ly in 0..tile {
                for lx in 0..tile {
                    let (sx, sy) = gutter_src_cpu(lx, ly, oct);
                    assert!(sx < oct && sy < oct);
                    if lx >= 1 && lx <= oct && ly >= 1 && ly <= oct {
                        assert_eq!((sx, sy), (lx - 1, ly - 1));
                        continue;
                    }
                    // Compare octahedral direction of source texel vs clamped adjacent boundary direction.
                    let src_uv = [(sx as f32 + 0.5) / n, (sy as f32 + 0.5) / n];
                    let src_dir = oct_decode_cpu(src_uv);
                    // Unwrapped extrapolated UV for gutter pixel center sits 0.5/n outside [0, 1].
                    let ext_x = (lx as f32 - 0.5) / n;
                    let ext_y = (ly as f32 - 0.5) / n;
                    // Adjacent interior point right across the seam:
                    let near_uv = [ext_x.clamp(0.5 / n, 1.0 - 0.5 / n), ext_y.clamp(0.5 / n, 1.0 - 0.5 / n)];
                    let near_dir = oct_decode_cpu(near_uv);
                    // Across any octahedral seam, mirrored neighbor direction is within 1 texel angular step.
                    assert!(
                        src_dir.dot(near_dir) > 0.85,
                        "gutter ({lx},{ly}) -> ({sx},{sy}) discontinuity on oct={oct}: dot={}",
                        src_dir.dot(near_dir)
                    );
                }
            }
        }
    }

    #[test]
    fn cascade_selection_and_border_fade() {
        let cam = Vec3::new(100.0, 12.0, -250.0);
        let mut os = [[0.0f32; 4]; CASCADES];
        for c in 0..CASCADES {
            let o = cascade_origin_grid(cam, CASCADE_DIMS[c], CASCADE_SPACING[c]);
            let s = CASCADE_SPACING[c];
            os[c] = [o[0] as f32 * s, o[1] as f32 * s, o[2] as f32 * s, s];
        }

        // Camera center sits deep inside C0 with full border weight 1.0.
        let (c0, w0) = select_cascade_cpu(os, cam).expect("camera covered by C0");
        assert_eq!(c0, 0);
        assert!((w0 - 1.0).abs() < 1e-5);

        // Half a cell inside C0's outer edge should select C0 with smooth fade in (0, 1).
        let c0_edge = Vec3::new(os[0][0] + 0.5 * CASCADE_SPACING[0], cam.y, cam.z);
        let (ce, we) = select_cascade_cpu(os, c0_edge).expect("C0 border covered");
        assert_eq!(ce, 0);
        assert!(we > 0.1 && we < 0.9, "expected smooth border fade, got {we}");

        // 50 m away from camera lies outside C0 (half-span 30 m) and deep inside C1 (half-span 96 m).
        let (c1, w1) = select_cascade_cpu(os, cam + Vec3::new(50.0, 0.0, 0.0)).expect("C1 covered");
        assert_eq!(c1, 1);
        assert!((w1 - 1.0).abs() < 1e-5);

        // 200 m away from camera lies outside C1 and inside C2 (half-span 336 m).
        let (c2, w2) = select_cascade_cpu(os, cam + Vec3::new(200.0, 0.0, 0.0)).expect("C2 covered");
        assert_eq!(c2, 2);
        assert!((w2 - 1.0).abs() < 1e-5);

        // 500 m away lies outside all 3 cascades.
        assert!(select_cascade_cpu(os, cam + Vec3::new(500.0, 0.0, 0.0)).is_none());
    }

    #[test]
    fn probe_scheduler_prioritizes_dirty_and_converges() {
        let mut sched = ProbeScheduler::new();
        let mut resets = Vec::new();
        let mut updates = Vec::new();

        // Frame 0: cold start invalidates all 16,128 probes and fills all 1,024 update slots.
        let (scrolled0, active0) = sched.step(Vec3::ZERO, MAX_ACTIVE_PROBES, &mut resets, &mut updates);
        assert_eq!(scrolled0, TOTAL_PROBES);
        assert_eq!(resets.len(), TOTAL_PROBES);
        assert_eq!(active0, MAX_ACTIVE_PROBES);
        assert_eq!(sched.dirty_backlog(), TOTAL_PROBES - MAX_ACTIVE_PROBES);

        // Confirm all 3 cascades get initial coverage on Frame 0.
        let c0_cnt = updates.iter().filter(|u| u[0] == 0).count();
        let c1_cnt = updates.iter().filter(|u| u[0] == 1).count();
        let c2_cnt = updates.iter().filter(|u| u[0] == 2).count();
        assert!(c0_cnt > 500 && c1_cnt > 200 && c2_cnt > 100, "got ({c0_cnt}, {c1_cnt}, {c2_cnt})");

        // Stationary camera drains the entire dirty backlog in ceil(16128 / 1024) = 16 frames total.
        for _ in 1..16 {
            let (sc, act) = sched.step(Vec3::ZERO, MAX_ACTIVE_PROBES, &mut resets, &mut updates);
            assert_eq!(sc, 0);
            assert!(resets.is_empty());
            assert_eq!(act, MAX_ACTIVE_PROBES);
        }
        assert_eq!(sched.dirty_backlog(), 0);

        // Walking +2.5 m invalidates one C0 slice (240 probes), immediately drained on the same frame.
        let (sc_walk, act_walk) = sched.step(Vec3::new(2.5, 0.0, 0.0), MAX_ACTIVE_PROBES, &mut resets, &mut updates);
        assert_eq!(sc_walk, 240);
        assert_eq!(resets.len(), 240);
        assert_eq!(act_walk, MAX_ACTIVE_PROBES);
        assert_eq!(sched.dirty_backlog(), 0);
    }

    #[test]
    fn frame_rotation_quaternions_and_memory_footprint() {
        for f in 0..256u32 {
            let q = frame_rotation_quat(f);
            let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            assert!((len - 1.0).abs() < 1e-5, "frame {f} quat norm = {len}");
            if f > 0 {
                assert_ne!(q, frame_rotation_quat(f - 1));
            }
        }
        assert_eq!(TOTAL_PROBES, 16_128);
        let bytes = compute_target_bytes();
        // ~13.8 MB irr + ~27.1 MB vis + ~4.2 MB scratch/state ≈ 45.1 MB
        assert!(bytes > 40_000_000 && bytes < 50_000_000, "unexpected target_bytes = {bytes}");
    }

    #[test]
    fn underwater_gi_atten_physics_waterline_and_interior_exclusion() {
        let sea = eo_data::SEA_LEVEL_Y as f32;
        let dry = [1.0, 1.0, 1.0];

        // Strictly above waterline: untouched.
        assert_eq!(underwater_gi_atten_cpu(sea + 0.5, sea, 1.0, dry, 0.0, 0.25, 0.45), dry);

        // Sealed underground station well below sea level (e.g. Embarcadero at y=-12.4): untouched.
        assert_eq!(underwater_gi_atten_cpu(-12.4, sea, 1.0, dry, 1.0, 0.25, 0.45), dry);

        // Night / zero dry irradiance underwater: stays zero (no artificial glow).
        assert_eq!(underwater_gi_atten_cpu(sea - 4.0, sea, 1.0, [0.0; 3], 0.0, 0.25, 0.45), [0.0; 3]);

        // Beer-Lambert RGB ordering: at depth 3 m, red absorbs fastest, then green, then blue.
        let d3 = underwater_gi_atten_cpu(sea - 3.0, sea, 1.0, dry, 0.0, 0.25, 0.45);
        assert!(d3[0] > 0.0 && d3[0] < d3[1] && d3[1] < d3[2] && d3[2] < 1.0, "expected 0 < R < G < B < 1 at 3 m, got {d3:?}");

        // Monotonic decay with depth (3 m -> 10 m).
        let d10 = underwater_gi_atten_cpu(sea - 10.0, sea, 1.0, dry, 0.0, 0.25, 0.45);
        for c in 0..3 {
            assert!(d10[c] < d3[c], "channel {c} must decay from 3 m ({}) to 10 m ({})", d3[c], d10[c]);
        }

        // Smooth transition across waterline (no sudden jump at sea_level_y).
        let just_above = underwater_gi_atten_cpu(sea + 0.01, sea, 1.0, dry, 0.0, 0.25, 0.45);
        let just_below = underwater_gi_atten_cpu(sea - 0.01, sea, 1.0, dry, 0.0, 0.25, 0.45);
        for c in 0..3 {
            assert!((just_above[c] - just_below[c]).abs() < 0.02, "waterline seam on ch {c}: {just_above:?} vs {just_below:?}");
        }
    }

    #[test]
    fn radiance_cache_shader_validates_with_and_without_underwater_gi_atten() {
        for uw in [false, true] {
            let f = crate::look::ShaderFeatures {
                radiance_cache: true,
                underwater_gi_atten: uw,
                ..crate::look::ShaderFeatures::NONE
            };
            crate::look::with_shader_features(f, || {
                let src = shader_source();
                assert_eq!(src.contains("RC_UW_SIGMA"), uw, "uw={uw}: RC_UW_SIGMA presence mismatch");
                let m = wgpu::naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("uw={uw} parse:\n{}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    wgpu::naga::valid::Capabilities::all(),
                )
                .validate(&m)
                .unwrap_or_else(|e| panic!("uw={uw} validate: {e:?}"));
            });
        }
    }

    #[test]
    fn radiance_cache_shader_samples_interior_practicals_without_source_lighting_and_validates() {
        for source_lighting in [false, true] {
            for interior_pbr in [false, true] {
                for rt_refine in [false, true] {
                    let f = crate::look::ShaderFeatures {
                        radiance_cache: true,
                        underwater_gi_atten: true,
                        hybrid_reflect: true,
                        interior_volumes: true,
                        supermarket: interior_pbr,
                        interior_pbr,
                        rt_refine,
                        source_lighting,
                        ..crate::look::ShaderFeatures::NONE
                    };
                    crate::look::with_shader_features(f, || {
                        let src = shader_source();
                        assert_eq!(
                            src.contains("fn rc_eval_interior_practicals("),
                            !source_lighting,
                            "source_lighting={source_lighting}, interior_pbr={interior_pbr}, rt_refine={rt_refine}"
                        );
                        assert_eq!(
                            src.contains("rt_in_interior_lights(p) > 0.001"),
                            interior_pbr && !source_lighting,
                            "Bay Market double-count guard mismatch"
                        );
                        let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| {
                            panic!(
                                "sl={source_lighting} ipbr={interior_pbr} ref={rt_refine} parse:\n{}",
                                e.emit_to_string(&src)
                            )
                        });
                        wgpu::naga::valid::Validator::new(
                            wgpu::naga::valid::ValidationFlags::all(),
                            wgpu::naga::valid::Capabilities::all(),
                        )
                        .validate(&m)
                        .unwrap_or_else(|e| {
                            panic!("sl={source_lighting} ipbr={interior_pbr} ref={rt_refine} validate: {e:?}")
                        });
                    });
                }
            }
        }
    }

    #[test]
    fn adaptive_convergence_preserves_steady_state_hysteresis() {
        let base_h = RadianceCacheConfig::default().hysteresis;
        assert!((base_h - 0.93).abs() < 1e-6);

        let mut ac = AdaptiveConvergence::new();
        let sun = Vec3::new(0.4, 0.75, 0.52).normalize();
        let mut cam = Vec3::new(10.0, 2.0, -5.0);

        // Cold frame + 30 calm walking frames with slight sub-deadband sun drift & camera motion.
        for i in 0..31 {
            let drift = (i as f32) * 0.002; // < 0.015 rad/frame deadband
            let dir = Vec3::new(sun.x + drift.sin() * 0.005, sun.y, sun.z).normalize();
            cam.x += 0.35; // normal walking speed (~21 m/s at 60 fps << 12 m/frame deadband)
            let snap = LightingSnapshot::new(dir, [2.8, 2.6, 2.3], [0.65, 0.78, 1.0], cam, false);
            let step = ac.step(snap, base_h, true);
            assert_eq!(step.hysteresis, base_h, "steady-state frame {i} altered hysteresis");
            assert_eq!(step.c0_boost, 0.0, "steady-state frame {i} triggered c0_boost");
            assert_eq!(step.stress, 0.0);
        }
        assert!(!ac.is_adapting());
    }

    #[test]
    fn adaptive_convergence_responds_to_sun_weather_and_underground_jumps_then_recovers() {
        let base_h = RadianceCacheConfig::default().hysteresis;
        let mut ac = AdaptiveConvergence::new();
        let mut sched = ProbeScheduler::new();
        let mut resets = Vec::new();
        let mut updates = Vec::new();

        // Warm up scheduler past initial dirty backlog so rolling-refresh shares are measured cleanly.
        for _ in 0..16 {
            sched.step(Vec3::ZERO, MAX_ACTIVE_PROBES, &mut resets, &mut updates);
        }
        assert_eq!(sched.dirty_backlog(), 0);

        let noon_dir = Vec3::new(0.15, 0.92, 0.36).normalize();
        let calm_noon = LightingSnapshot::new(noon_dir, [3.2, 3.0, 2.7], [0.7, 0.85, 1.1], Vec3::ZERO, false);
        let s0 = ac.step(calm_noon, base_h, true);
        assert_eq!(s0.hysteresis, base_h);

        // 1) Sun angle jump (e.g. stepping time-of-day `[` / `]`): ~30 deg sun shift.
        let late_dir = Vec3::new(0.75, 0.45, 0.48).normalize();
        let tod_jump = LightingSnapshot::new(late_dir, [2.4, 1.6, 0.9], [0.55, 0.5, 0.6], Vec3::ZERO, false);
        let sj = ac.step(tod_jump, base_h, true);
        assert!(
            sj.hysteresis <= 0.50 && sj.hysteresis >= ADAPTIVE_MIN_HYSTERESIS,
            "expected sharp hysteresis drop on TOD jump, got {}",
            sj.hysteresis
        );
        assert!(sj.c0_boost > 0.9, "expected strong C0 boost on TOD jump, got {}", sj.c0_boost);

        // Verify Cascade-0 probe update share is boosted well above steady-state 50%.
        let (_, act_steady) = sched.step_with_c0_boost(Vec3::ZERO, 512, 0.0, &mut resets, &mut updates);
        let c0_steady = updates.iter().filter(|u| u[0] == 0).count();
        assert_eq!(act_steady, 512);
        assert_eq!(c0_steady, 256);

        let (_, act_boost) = sched.step_with_c0_boost(Vec3::ZERO, MAX_ACTIVE_PROBES, sj.c0_boost, &mut resets, &mut updates);
        let c0_boosted = updates.iter().filter(|u| u[0] == 0).count();
        assert_eq!(act_boost, MAX_ACTIVE_PROBES);
        assert!(c0_boosted >= 780, "expected >=780 C0 probes/frame during transition, got {c0_boosted}");

        // Smooth monotonic exponential recovery back to exact 0.93 over ~12-16 calm frames.
        let mut prev_h = sj.hysteresis;
        let mut recovered_at = None;
        for f in 1..=24 {
            let st = ac.step(tod_jump, base_h, true);
            assert!(st.hysteresis >= prev_h, "hysteresis must recover monotonically on frame {f}");
            prev_h = st.hysteresis;
            if st.hysteresis == base_h && st.c0_boost == 0.0 && recovered_at.is_none() {
                recovered_at = Some(f);
            }
        }
        let rec = recovered_at.expect("must recover back to exact steady-state 0.93");
        assert!((12..=18).contains(&rec), "expected recovery in ~12-16 frames, recovered at frame {rec}");

        // 2) Weather / sky ambient luminance jump (e.g. toggling `K` clear -> dense fog/overcast).
        let overcast = LightingSnapshot::new(late_dir, [0.4, 0.4, 0.42], [0.22, 0.24, 0.27], Vec3::ZERO, false);
        let sw = ac.step(overcast, base_h, true);
        assert!(sw.hysteresis < 0.65, "weather jump must lower hysteresis, got {}", sw.hysteresis);
        assert!(sw.c0_boost > 0.5, "weather jump must boost C0 share, got {}", sw.c0_boost);
        for _ in 0..20 {
            ac.step(overcast, base_h, true);
        }
        assert_eq!(ac.stress(), 0.0);

        // 3) Underground / tunnel transition (`underground: false -> true`) immediately spikes convergence.
        let tunnel = LightingSnapshot::new(late_dir, [0.4, 0.4, 0.42], [0.22, 0.24, 0.27], Vec3::ZERO, true);
        let su = ac.step(tunnel, base_h, true);
        assert!((su.hysteresis - ADAPTIVE_MIN_HYSTERESIS).abs() < 1e-6, "underground entry got {}", su.hysteresis);
        assert!((su.c0_boost - 1.0).abs() < 1e-6);

        // 4) Moderate proportional shift lands strictly between ADAPTIVE_MIN_HYSTERESIS and base_h.
        for _ in 0..20 {
            ac.step(tunnel, base_h, true);
        }
        let mild_sky = LightingSnapshot::new(late_dir, [0.4, 0.4, 0.42], [0.30, 0.32, 0.36], Vec3::ZERO, true);
        let sm = ac.step(mild_sky, base_h, true);
        assert!(
            sm.hysteresis > ADAPTIVE_MIN_HYSTERESIS + 0.05 && sm.hysteresis < base_h - 0.05,
            "moderate sky shift should produce proportional hysteresis, got {}",
            sm.hysteresis
        );
    }

    #[test]
    fn adaptive_convergence_off_state_is_untouched() {
        let base_h = RadianceCacheConfig::default().hysteresis;
        let mut ac = AdaptiveConvergence::new();

        let noon = LightingSnapshot::new(Vec3::new(0.1, 0.95, 0.2).normalize(), [3.5; 3], [1.0; 3], Vec3::ZERO, false);
        let night_tunnel = LightingSnapshot::new(Vec3::new(-0.8, 0.2, -0.5).normalize(), [0.02; 3], [0.03; 3], Vec3::new(500.0, -15.0, 300.0), true);

        let s0 = ac.step(noon, base_h, false);
        let s1 = ac.step(night_tunnel, base_h, false);
        assert_eq!(s0.hysteresis, base_h);
        assert_eq!(s1.hysteresis, base_h);
        assert_eq!(s1.c0_boost, 0.0);
        assert_eq!(s1.stress, 0.0);
        assert!(!ac.is_adapting());

        // Rolling shares at c0_boost == 0.0 remain exact 50% / 30% / 20%.
        assert_eq!(ProbeScheduler::rolling_shares(512, 0.0), [256, 153, 103]);
        assert_eq!(ProbeScheduler::rolling_shares(1024, 0.0), [512, 307, 205]);

        // Off-state `ShaderFeatures::NONE` keeps `radiance_cache` disabled.
        assert!(!ShaderFeatures::NONE.radiance_cache);
    }

    #[test]
    fn lighting_snapshot_extracts_look_frame_sun_and_sky_changes() {
        let noon_f = eo_look::LookFrame::new(12.5);
        let sunset_f = eo_look::LookFrame::new(18.5);
        let noon = LightingSnapshot::from_look_frame(&noon_f, Vec3::ZERO, false);
        let sunset = LightingSnapshot::from_look_frame(&sunset_f, Vec3::ZERO, false);
        assert!(noon.sun_dir.length() > 0.99 && sunset.sun_dir.length() > 0.99);
        assert!(noon.sun_luma > sunset.sun_luma, "noon sun ({}) should exceed sunset ({})", noon.sun_luma, sunset.sun_luma);
        assert!(noon.sky_luma > 0.0 && sunset.sky_luma > 0.0);

        let mut ac = AdaptiveConvergence::new();
        let s0 = ac.step(noon, 0.93, true);
        let s1 = ac.step(sunset, 0.93, true);
        assert_eq!(s0.hysteresis, 0.93);
        assert!(s1.hysteresis < 0.60, "noon -> sunset LookFrame jump got hyst {}", s1.hysteresis);
    }

    #[test]
    fn radiance_cache_shader_validates_with_and_without_rt_emissive_bounce() {
        let variants = [
            ("NONE", ShaderFeatures::NONE),
            ("RC_ONLY", ShaderFeatures { radiance_cache: true, ..ShaderFeatures::NONE }),
            ("RC_REFINE", ShaderFeatures { radiance_cache: true, rt_refine: true, uv0_maps: true, ..ShaderFeatures::NONE }),
            ("RC_DYN_SRC", ShaderFeatures { radiance_cache: true, dynamic_lighting: true, source_lighting: true, ..ShaderFeatures::NONE }),
            ("ALL", ShaderFeatures::ALL),
        ];
        for eb in [false, true] {
            crate::rt_scene::with_rt_emissive_bounce(eb, || {
                let expected = format!("const RT_EMISSIVE_BOUNCE: bool = {eb};");
                for (name, sf) in variants {
                    let src = look::with_shader_features(sf, shader_source);
                    assert!(src.contains(&expected), "{name} (eb={eb}): missing `{expected}`");
                    assert!(src.contains("fn rt_hit_emissive("), "{name} (eb={eb}): missing rt_hit_emissive");
                    let module = validate_wgsl(&format!("{name}_eb_{eb}"), &src);
                    let entries: Vec<&str> = module.entry_points.iter().map(|ep| ep.name.as_str()).collect();
                    for req in ["rc_reset_probes", "rc_trace", "rc_blend_irr", "rc_blend_vis", "rc_commit_irr", "rc_commit_vis"] {
                        assert!(entries.contains(&req), "{name} (eb={eb}): missing entry point {req}");
                    }
                }
            });
        }
    }
}
