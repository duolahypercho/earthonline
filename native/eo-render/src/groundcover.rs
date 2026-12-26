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

/// Local to one sampled encode. Each family gets one binary visibility result
/// from its normal colour draw after depth testing and alpha discard. A later
/// draw may still cover those samples. Sward can include a thatch floor.
/// No final pixel count, blade motion or shadow visibility is inferred.
pub(crate) struct GrassSample {
    pub(crate) queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    issued: std::cell::Cell<u8>,
}

impl GrassSample {
    const LAWN: u32 = 0;
    const SWARD: u32 = 1;

    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let label = Some("grass visibility");
        Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label, ty: wgpu::QueryType::Occlusion, count: 2,
            }),
            resolved: device.create_buffer(&wgpu::BufferDescriptor {
                label, size: 8, mapped_at_creation: false,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            }),
            issued: std::cell::Cell::new(0),
        }
    }

    fn draw(
        &self, slot: u32, pass: &mut wgpu::RenderPass<'_>,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>) -> bool,
    ) -> bool {
        pass.begin_occlusion_query(slot);
        let active = draw(pass);
        pass.end_occlusion_query();
        if active {
            self.issued.set(self.issued.get() | (1 << slot));
        }
        active
    }

    // Resolve immediately before each family's copy. Reusing offset zero
    // keeps both resolves aligned and ordered in the same command encoder.
    fn resolve(&self, enc: &mut wgpu::CommandEncoder, slot: u32) -> Option<&wgpu::Buffer> {
        if self.issued.get() & (1 << slot) == 0 {
            return None;
        }
        enc.resolve_query_set(&self.queries, slot..slot + 1, &self.resolved, 0);
        Some(&self.resolved)
    }
}

#[test]
fn nanite_grass_visibility_gpu_keeps_the_two_depth_results_separate() {
    use crate::{GpuContext, GpuOptions};
    use wgpu::BufferUsages as U;
    let opts = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("grass visibility GPU test skipped: {e}");
            return;
        }
        Err(e) => panic!("{e:#}"),
    };
    let d = &ctx.device;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(r#"
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                let p = array(vec2f(-1.,-1.), vec2f(3.,-1.), vec2f(-1.,3.));
                return vec4f(p[i], 0.5, 1.);
            }
            @fragment fn discard_all_fs() { discard; }
        "#.into()),
    });
    let make = |discarded: bool| d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None, layout: None,
        vertex: wgpu::VertexState {
            module: &module, entry_point: Some("vs"),
            compilation_options: Default::default(), buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT, depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(), bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: discarded.then_some(wgpu::FragmentState {
            module: &module, entry_point: Some("discard_all_fs"),
            compilation_options: Default::default(), targets: &[],
        }),
        multiview_mask: None, cache: None,
    });
    let pipeline = make(false);
    let rejected = make(true);
    let depth = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: 8, height: 8, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: crate::DEPTH_FORMAT, usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    }).create_view(&Default::default());
    // Equal Z occludes the second draw unless the first discards every
    // fragment. In that case the first must produce neither a hit nor depth.
    for (order, discard_first) in [
        ([GrassSample::LAWN, GrassSample::SWARD], false),
        ([GrassSample::SWARD, GrassSample::LAWN], false),
        ([GrassSample::LAWN, GrassSample::SWARD], true),
    ] {
        let sample = GrassSample::new(d);
        let mut enc = d.create_command_encoder(&Default::default());
        assert!(sample.resolve(&mut enc, order[0]).is_none());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None, color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth, stencil_ops: None,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.), store: wgpu::StoreOp::Store,
                    }),
                }),
                occlusion_query_set: Some(&sample.queries),
                timestamp_writes: None, multiview_mask: None,
            });
            for slot in order {
                pass.set_pipeline(if discard_first && slot == order[0] { &rejected } else { &pipeline });
                sample.draw(slot, &mut pass, |p| {
                    p.draw(0..3, 0..1);
                    true
                });
            }
        }
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 16, usage: U::COPY_DST | U::MAP_READ, mapped_at_creation: false,
        });
        for slot in [GrassSample::LAWN, GrassSample::SWARD] {
            let value = sample.resolve(&mut enc, slot).unwrap();
            enc.copy_buffer_to_buffer(value, 0, &read, 8 * u64::from(slot), 8);
        }
        ctx.queue.submit([enc.finish()]);
        let words = crate::read_mapped(&ctx, &read).unwrap();
        assert_eq!(words.len(), 16);
        let winner = if discard_first { order[1] } else { order[0] };
        for (slot, bytes) in words.chunks_exact(8).enumerate() {
            assert_eq!(u64::from_ne_bytes(bytes.try_into().unwrap()) != 0, slot as u32 == winner);
        }
    }
}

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

/// (the resident lab) The ground cover's pipelines: the lawn blades' and the sward's (draw,
/// culls) and the rocks'.
pub(crate) struct LabGround {
    lawn: Option<(wgpu::RenderPipeline, [wgpu::ComputePipeline; 2])>,
    sward: Option<(wgpu::RenderPipeline, [wgpu::ComputePipeline; 2])>,
    rocks: Option<rock::LabRocks>,
    /// the lawn blades' and the sward's velocity passes, once made.
    vel: [Option<wgpu::RenderPipeline>; 2],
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

    /// (the resident lab) The lawn blades' and the sward's draws and culls, and the rocks'
    /// pipelines, built again (those the ground cover has).
    pub(crate) fn lab_draw_build(&self) -> LabGround {
        LabGround {
            lawn: self.lawn().and_then(|l| Some((l.lab_draw_build()?, l.lab_cull_build()))),
            sward: self.sward().and_then(|l| Some((l.lab_draw_build()?, l.lab_cull_build()))),
            rocks: self.rock().and_then(|r| r.lab_pipes_build()),
            vel: [self.lawn().and_then(|l| l.lab_vel_build()), self.sward().and_then(|l| l.lab_vel_build())],
        }
    }

    /// (the resident lab) Draw with `p` (those given) from now on; returns those drawn with
    /// until now. The rocks are swapped only once no worker holds them.
    pub(crate) fn lab_draw_swap(&mut self, p: LabGround) -> LabGround {
        let LabGround { lawn, sward, rocks, vel: [lawn_vel, sward_vel] } = p;
        LabGround {
            lawn: lawn.and_then(|(d, c)| {
                let l = self.lawn.get_mut()?.as_mut()?;
                Some((l.lab_draw_swap(d), l.lab_cull_swap(c)))
            }),
            sward: sward.and_then(|(d, c)| {
                let l = self.sward.get_mut()?.as_mut()?;
                Some((l.lab_draw_swap(d), l.lab_cull_swap(c)))
            }),
            rocks: rocks.and_then(|p| Some(Arc::get_mut(&mut self.rock)?.get_mut()?.as_mut()?.lab_pipes_swap(p))),
            vel: [
                lawn_vel.and_then(|p| Some(self.lawn.get_mut()?.as_mut()?.lab_vel_swap(p))),
                sward_vel.and_then(|p| Some(self.sward.get_mut()?.as_mut()?.lab_vel_swap(p))),
            ],
        }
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
            l.update(queue, cam, look, occlusion, &impulses);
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

    /// Whether a city still can submit grass feedback during convergence.
    pub fn has_grass_feedback(&self) -> bool {
        self.lawn().is_some_and(|l| l.has_grass_feedback())
            || self.sward().is_some_and(|s| s.has_grass_feedback())
    }

    pub fn foliage_diagnostics(&self, look: &LookGpu) -> serde_json::Value {
        if look.sky.city_visibility().0.no_sky_portal { return serde_json::json!({"hidden": true}); }
        serde_json::json!({
            "lawn": self.lawn().and_then(|l| l.foliage_diagnostics()),
            "sward": self.sward().and_then(|s| s.foliage_diagnostics())
        })
    }

    /// Observes only mapped depth-tested grass feedback from this presented frame.
    /// No waits, extra draws or old camera results.
    pub fn observe_grass(&self, frame: crate::cluster_draw::PresentedFrame) -> Option<serde_json::Value> {
        let lawn = self.lawn().and_then(|l| l.observe_grass(frame));
        let sward = self.sward().and_then(|s| s.observe_grass(frame));
        (lawn.is_some() || sward.is_some()).then(|| serde_json::json!({
            "observed_frame":frame.frame,
            "observed_revision":frame.revision.map(|(launch, version)| format!("{launch:x}-{version}")),
            "lawn":lawn, "sward":sward,
        }))
    }

    pub(crate) fn encode_grass_feedback(
        &self, enc: &mut wgpu::CommandEncoder, sample: Option<&GrassSample>,
        origin: Option<crate::cluster_draw::PresentedFrame>,
    ) {
        if let Some(l) = self.lawn() {
            let visibility = sample.and_then(|g| g.resolve(enc, GrassSample::LAWN));
            l.encode_grass_feedback(enc, visibility, origin);
        }
        if let Some(s) = self.sward() {
            let visibility = sample.and_then(|g| g.resolve(enc, GrassSample::SWARD));
            s.encode_grass_feedback(enc, visibility, origin);
        }
    }

    pub(crate) fn encode_grass_pre(&self, enc: &mut wgpu::CommandEncoder) {
        if let Some(l) = self.lawn() {
            l.encode_grass_pre(enc);
        }
        if let Some(s) = self.sward() {
            s.encode_grass_pre(enc);
        }
    }

    /// Inside cascade `cascade`'s shadow-depth pass, after the city's casters
    /// (`LookGpu::encode_shadows_with`), beside the props' caster passes: the
    /// near LODs' shadow casters (the lists the previous frame's `encode_pre` made).
    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>, cascade: usize, look: &LookGpu) {
        self.draw_shadow_view(pass, cascade, cascade, look);
    }

    pub(crate) fn draw_shadow_view(&self, pass: &mut wgpu::RenderPass<'_>, cascade: usize, view: usize, look: &LookGpu) {
        self.draw_shadow_casters(pass, cascade, view, look, None);
    }

    /// (`--posed-page-cull`) As `draw_shadow_view` of cascade 0, the grass from
    /// page `slot`'s own list when `encode_page_cull` made one.
    pub(crate) fn draw_page_shadow(&self, pass: &mut wgpu::RenderPass<'_>, slot: Option<usize>, view: usize, look: &LookGpu) {
        self.draw_shadow_casters(pass, 0, view, look, slot);
    }

    /// Before the sun pages are drawn; true when the grass made each page's list.
    pub(crate) fn encode_page_cull(&self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, look: &LookGpu, pages: u32) -> bool {
        crate::rigid_vegetation::foliage_enabled() && self.lawn().is_some_and(|l| l.encode_page_cull(device, queue, enc, look, pages))
    }

    pub(crate) fn grass_page_counts(&self) -> Option<Vec<serde_json::Value>> {
        self.lawn().and_then(crate::lawn_blades::LawnBladesGpu::page_cull_counts)
    }

    fn draw_shadow_casters(&self, pass: &mut wgpu::RenderPass<'_>, cascade: usize, view: usize, look: &LookGpu, page: Option<usize>) {
        if let Some(r) = self.rock() {
            r.draw_shadow(pass, cascade, view, look.options.z_stabilize);
        }
        if crate::rigid_vegetation::foliage_enabled() && crate::lab::toggle_u32("rest_meas", 0) & 4 == 0 {
            if let Some(l) = self.lawn() {
                l.draw_shadow(pass, cascade, view, look, page);
            }
            if let Some(s) = self.sward() {
                s.draw_shadow(pass, cascade, view, look);
            }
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
        self.draw_sampled(pass, look, None)
    }

    pub(crate) fn draw_sampled(
        &self, pass: &mut wgpu::RenderPass<'_>, look: &LookGpu, sample: Option<&GrassSample>,
    ) -> bool {
        let mut drew = false;
        if let Some(r) = self.rock() {
            r.draw(pass, look);
            drew = true;
        }
        if let Some(l) = self.lawn() {
            // (`--lawn-depth-first`) outside the sample: its count stays the colour draw's
            l.draw_depth_first(pass, look);
            drew |= match sample {
                Some(g) => g.draw(GrassSample::LAWN, pass, |p| l.draw(p, look)),
                None => l.draw(pass, look),
            };
        }
        if let Some(s) = self.sward() {
            drew |= match sample {
                Some(g) => g.draw(GrassSample::SWARD, pass, |p| s.draw(p, look)),
                None => s.draw(pass, look),
            };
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
