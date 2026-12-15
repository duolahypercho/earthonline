//! Ground vegetation and hill rock drawn near the camera (grass, coastal
//! scrub, wildflowers, rock outcrops). The renderer holds one `GroundCover`
//! (`Renderer::groundcover`) and calls its hooks where the street props are
//! updated, culled and drawn (and in each shadow cascade's depth pass); with
//! nothing attached every hook does nothing and records no GPU command. The
//! renderer builds it with `Default::default()` and reaches it through
//! `&self` only, so what is attached goes behind interior mutability.
//!
//! Attached so far: the scanned rock (`rock`): once the landmark build has
//! placed the survey set's rock scans (eo-landmarks `rocks::scan::placed`),
//! the first `update` after it starts a worker thread that builds their GPU
//! state (the library's meshes, its texture arrays and their mips, the
//! pieces, the pipelines) on the look's device, and the hooks draw them
//! from the first frame after it is done: the build (about a second) never
//! runs on the render thread. A capture waits for it (`settled`). Without
//! the survey root, or with `--no-scan-rocks` (`--no-gg3-rock`, `--no-gg3`),
//! nothing is placed and nothing is attached.

mod rock;

use crate::camera::Camera;
use crate::look::LookGpu;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub use rock::{CAST_DISTANCE_M, MAX_DISTANCE_M, MIN_PX, drawn_rocks};

/// The ground cover's renderer state.
#[derive(Default)]
pub struct GroundCover {
    /// The scanned rock, once built (None: placed, but nothing to draw).
    rock: Arc<OnceLock<Option<rock::RockGpu>>>,
    /// Near-field 3D manicured lawn blades (`lawn_blades.rs`; None when off or no lawn tiles).
    lawn: OnceLock<Option<crate::lawn_blades::LawnBladesGpu>>,
    /// (`--turf-sward`) the mown sward in place of the tufts (lawn_blades_sward.rs; None when off).
    sward: OnceLock<Option<crate::lawn_blades::sward::SwardGpu>>,
    /// Whether the worker that builds it has been started.
    started: AtomicBool,
    /// Whether the city pass writes the debug ids target (0 not told: read
    /// from the command line; 1 no; 2 yes), `set_debug_ids`.
    debug_ids: AtomicU8,
    /// Dynamic entity bend impulses (player feet, NPCs, vehicles) forwarded from
    /// `Renderer::set_liquid_impulses` for live radial grass parting under `--clump-sward`.
    bend_impulses: Mutex<Vec<crate::liquid::LiquidImpulse>>,
}

/// Whether this run's renderer writes the debug ids (the only eo-app path
/// that makes one is `--bench --occlusion-check`): the stand-in until the
/// renderer calls `set_debug_ids`.
fn debug_ids_from_args() -> bool {
    std::env::args().any(|a| a == "--occlusion-check")
}

/// Whether this run captures frames that must not depend on how fast the
/// worker is (`--shots`, `--occlusion-check`): the first update after the
/// placement then waits for the build. The stand-in until the captures'
/// settle reads `GroundCover::settled`.
fn waits_for_build() -> bool {
    std::env::args().any(|a| a == "--shots" || a == "--occlusion-check")
}

impl GroundCover {
    fn rock(&self) -> Option<&rock::RockGpu> {
        self.rock.get().and_then(|r| r.as_ref())
    }

    fn lawn(&self) -> Option<&crate::lawn_blades::LawnBladesGpu> {
        self.lawn.get().and_then(|l| l.as_ref())
    }

    fn sward(&self) -> Option<&crate::lawn_blades::sward::SwardGpu> {
        self.sward.get().and_then(|l| l.as_ref())
    }

    /// Initialize the GPU near-field 3D manicured lawn blades from the static scene
    /// (`--turf-sward`: the sward in their place, reading the aerial survey `aerial` as a wear mask;
    /// unless `--no-sward-park-map`, the tufts still on the grass the sward leaves,
    /// `lawn_blades::tufts_beside_sward`).
    #[allow(clippy::too_many_arguments)]
    pub fn init_lawn(
        &self,
        device: &wgpu::Device,
        main_bgl: &wgpu::BindGroupLayout,
        sample_count: u32,
        debug_ids: bool,
        objects: &[crate::scene::GpuObject],
        vertices: &[crate::scene::Vertex],
        indices: &[u32],
        aerial: &wgpu::TextureView,
    ) {
        if crate::lawn_blades::sward::on() {
            let _ = self.sward.set(crate::lawn_blades::sward::SwardGpu::new(device, main_bgl, sample_count, debug_ids, aerial, objects, vertices, indices));
            let tufts = if crate::lawn_blades::tufts_beside_sward() {
                crate::lawn_blades::LawnBladesGpu::new(device, main_bgl, sample_count, debug_ids, objects, vertices, indices)
            } else {
                None
            };
            let _ = self.lawn.set(tufts);
            return;
        }
        let _ = self.lawn.set(crate::lawn_blades::LawnBladesGpu::new(
            device,
            main_bgl,
            sample_count,
            debug_ids,
            objects,
            vertices,
            indices,
        ));
    }

    /// (`--clump-sward`) Share the resident 4K CC0 arrays with the lawn cull pass once ready.
    pub fn bind_lawn_cc0(&self, device: &wgpu::Device, mat: &[wgpu::TextureView; 3], sampler: &wgpu::Sampler) {
        if let Some(l) = self.lawn() {
            l.bind_cc0(device, mat, sampler);
        }
    }

    /// The optional mapped sward shares its mutable store with live lawn
    /// patches. Keep those writes together on the synchronous path.
    pub(crate) fn street_lawn(&self) -> Option<&crate::lawn_blades::LawnBladesGpu> {
        if self.sward().is_some() { None } else { self.lawn() }
    }

    /// Sync newly streamed street `ground_overlay` heights and street paving masks
    /// into overlapping lawn blade chunks (no-op when off or outside park lawns).
    pub(crate) fn apply_street_pack(
        &self,
        queue: &wgpu::Queue,
        min: [f32; 3],
        max: [f32; 3],
        verts: &[crate::scene::Vertex],
        ground_indices: &[u32],
        street_indices: &[u32],
    ) {
        if let Some(l) = self.lawn() {
            l.apply_street_pack(queue, min, max, verts, ground_indices, street_indices);
        }
        if let Some(s) = self.sward() {
            s.apply_street_pack(min, max, verts, ground_indices, street_indices);
        }
    }

    /// (`--turf-sward`) Draw flat lawn pieces (lawn_blades_sward.rs `LawnPatch`) under `key`,
    /// replacing what `key` drew before: blades only inside each outline, from its own plane.
    /// A no-op without the sward.
    pub fn upsert_lawn_patches(&self, key: u64, patches: &[crate::lawn_blades::sward::LawnPatch]) {
        if let Some(s) = self.sward() {
            s.upsert_lawn_patches(key, patches);
        }
    }

    /// (`--turf-sward`) Take `key`'s lawn pieces out. A no-op without the sward.
    pub fn remove_lawn_patches(&self, key: u64) {
        if let Some(s) = self.sward() {
            s.remove_lawn_patches(key);
        }
    }

    /// Store per-frame dynamic entity impulses (player shoes, NPCs, vehicles) for radial grass parting.
    pub fn set_bend_impulses(&self, impulses: &[crate::liquid::LiquidImpulse]) {
        if let Ok(mut guard) = self.bend_impulses.lock() {
            guard.clear();
            guard.extend_from_slice(impulses);
        }
    }

    /// Tell the ground cover whether the renderer's city pass writes the
    /// debug ids target (its pipelines must match the pass). Call before
    /// the first `update`.
    pub fn set_debug_ids(&self, on: bool) {
        self.debug_ids.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    }

    fn debug_ids(&self) -> bool {
        match self.debug_ids.load(Ordering::Relaxed) {
            0 => debug_ids_from_args(),
            v => v == 2,
        }
    }

    /// The ground cover's GPU bytes (scanned rock + near-field lawn blades; 0 when none attached).
    pub fn bytes(&self) -> u64 {
        self.rock().map(|r| r.bytes).unwrap_or(0) + self.lawn().map(|l| l.bytes).unwrap_or(0) + self.sward().map(|l| l.bytes).unwrap_or(0)
    }

    /// Whether everything placed so far is attached: no placement yet, or
    /// its GPU state built (false while the worker runs).
    pub fn settled(&self) -> bool {
        // (`--no-hill-outcrops`) not while the hills' pieces wait for the drawn ground
        if eo_landmarks::rocks::scan::hills_pending() {
            return false;
        }
        !self.started.load(Ordering::Acquire) || self.rock.get().is_some()
    }

    /// Per frame, before the passes: the camera and the look (beside the props' `update`).
    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, look: &LookGpu, occlusion: bool, roads: Option<&Arc<eo_structures::StructureWorld>>) {
        if !self.started.load(Ordering::Acquire) {
            // start the build once the landmark build has placed the scans (polled: a cheap read until then)
            // (`--no-hill-outcrops`) not while the hills' pieces wait for the drawn ground (rocks/hills.rs `late_pass`)
            if let Some(placed) = eo_landmarks::rocks::scan::placed().filter(|_| !eo_landmarks::rocks::scan::hills_pending()) {
                self.started.store(true, Ordering::Release);
                let setup = rock::RockSetup::new(&look.device, queue, look, self.debug_ids());
                let mut clearance = false;
                let mut disabled = false;
                for arg in std::env::args() {
                    match arg.as_str() {
                        "--tunnel-rock-clearance" => clearance = true,
                        "--no-tunnel-rock-clearance" => disabled = true,
                        _ => {}
                    }
                }
                let traffic = roads.filter(|w| clearance && !disabled && !w.road_openings().is_empty()).cloned();
                let slot = self.rock.clone();
                let h = std::thread::Builder::new()
                    .name("gc-rock-build".into())
                    .spawn(move || {
                        // its pipelines built side by side (`--no-pipeline-threads`: one at a time)
                        let gpu = crate::pipeline_threads::defer(|| eo_landmarks::rocks::scan::library().filter(|_| !placed.pieces.is_empty()).and_then(|lib| rock::RockGpu::new(&setup, &lib, &placed, traffic.as_ref().map(|w| w.road_openings()))));
                        let _ = slot.set(gpu);
                    })
                    .ok();
                match h {
                    Some(h) if waits_for_build() => {
                        if h.join().is_err() {
                            let _ = self.rock.set(None);
                        }
                    }
                    Some(_) => {} // it sets the slot when done
                    None => {
                        let _ = self.rock.set(None);
                    }
                }
            }
        }
        if let Some(r) = self.rock() {
            r.update(queue, cam, occlusion);
            r.report_stats(&look.device, queue);
        }
        if let Some(l) = self.lawn() {
            let impulses = self.bend_impulses.lock().map(|g| g.clone()).unwrap_or_default();
            l.update(queue, cam, occlusion, &impulses);
        }
        if let Some(s) = self.sward() {
            s.update(queue, cam, look, occlusion);
        }
    }

    /// Before the shadow and city passes: cascade cull and casters (beside the props' `encode_pre`).
    pub fn encode_pre(&self, enc: &mut wgpu::CommandEncoder, _look: &LookGpu) {
        if let Some(r) = self.rock() {
            r.encode_pre(enc);
        }
        if let Some(l) = self.lawn() {
            l.encode_pre(enc);
        }
        if let Some(s) = self.sward() {
            s.encode_pre(enc);
        }
    }

    /// Inside cascade `cascade`'s shadow-depth pass, after the city's casters
    /// (`LookGpu::encode_shadows_with`), beside the props' caster passes: the
    /// near LODs' shadow casters (the lists the previous frame's `encode_pre` made).
    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>, cascade: usize, look: &LookGpu) {
        if let Some(r) = self.rock() {
            r.draw_shadow(pass, cascade, look.options.z_stabilize);
        }
    }

    /// Inside the late cull pass, against this frame's depth pyramid (beside the props' `cull_camera`).
    pub fn cull_camera(&self, pass: &mut wgpu::ComputePass<'_>, hzb_bg: &wgpu::BindGroup) {
        if let Some(r) = self.rock() {
            r.cull_camera(pass, hzb_bg);
        }
        if let Some(l) = self.lawn() {
            l.cull_camera(pass, hzb_bg);
        }
        if let Some(s) = self.sward() {
            s.cull_camera(pass, hzb_bg);
        }
    }

    /// In the city pass after the street props. Returns true when it bound
    /// buffers of its own, so the caller rebinds the city's.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) -> bool {
        let mut drew = false;
        if let Some(r) = self.rock() {
            r.draw(pass, look);
            drew = true;
        }
        if let Some(l) = self.lawn() {
            drew |= l.draw(pass, look);
        }
        if let Some(s) = self.sward() {
            drew |= s.draw(pass, look);
        }
        drew
    }

    /// (`--motion-vectors`) Write wind-swaying lawn blade & turf sward motion vectors into `sky-velocity`.
    pub fn draw_velocity(&self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu) {
        if let Some(l) = self.lawn() {
            l.draw_velocity(pass, look);
        }
        if let Some(s) = self.sward() {
            s.draw_velocity(pass, look);
        }
    }
}
