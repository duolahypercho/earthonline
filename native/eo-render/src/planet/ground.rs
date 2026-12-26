//! A detail cut borrows the same CC0 arrays and look as the city draw.
//! Only the surface heights and the chart follow the cut.
mod paths;
pub use paths::{PathFinish, SurveyedPath, SurveyedTurf};
pub(crate) use paths::trace_query_shader;
pub(super) use paths::TraceFinishTail;

use super::Scene;
use crate::{Renderer, cc0};
use eo_data::planet::{DETAIL_LEVEL, INTERVALS, LocalFrame, Patch, Stream};
use glam::DVec3;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use wgpu::util::DeviceExt;

const SCANS: [&str; 2] = ["park_dirt", "gravel_floor_03"];
// Regional-only copy_step.w bit, below f32's integer precision limit.
// Never publish it to the city or to a missing/neutral scan pair.
const MEASURED: u32 = 1 << 10;
const TURF: u32 = 1 << 11;
const SWARD: [&str; 2] = ["clump-sward/lush", "clump-sward/worn"];

fn sward_layers() -> Option<[u32; 2]> {
    let [a, b] = SWARD.map(cc0::uv4k_layer_of);
    Some([a?, b?])
}

// A full upload alone can represent flat normals, scalar ORM or an
// upsampled plate. Match both ordered source attestations to this table.
fn verified_sward(
    ids: [u32; 2], surveyed: [Option<u32>; 2],
    mats: &[cc0::LayerInfo], receipts: &[cc0::LayerStatus],
) -> Option<[f32; 4]> {
    if ids.map(Some) != surveyed { return None; }
    sward_mean(ids, mats, receipts)
}

// The small ray tail has one mean per finish. Use equal area from the
// two real 4K plates. Raster resolves wear, tint and normals per fragment.
fn sward_mean(
    ids: [u32; 2], mats: &[cc0::LayerInfo], receipts: &[cc0::LayerStatus],
) -> Option<[f32; 4]> {
    if ids[0] == ids[1] { return None; }
    let colors = real_means(ids, mats, receipts)?;
    let mut mean = [0.; 4];
    for (i, rgb) in ids.into_iter().zip(colors) {
        let i = i as usize;
        let row = receipts.get(i)?;
        if matches!(row.source, cc0::LayerSource::VirtualPinnedOnly) { return None; }
        let rough = mats.get(i)?.mean_rough;
        if !(0. ..=1.).contains(&rough) { return None; }
        for k in 0..3 { mean[k] += rgb[k] * 0.5; }
        mean[3] += (0.78 + (rough - 0.78) * 1.45).clamp(0.44, 0.97) * 0.5;
    }
    Some(mean)
}
pub(super) type Means = [[f32; 3]; 2];

fn real_means(pair: [u32; 2], mats: &[cc0::LayerInfo], receipts: &[cc0::LayerStatus]) -> Option<Means> {
    let mut means = [[0.; 3]; 2];
    for (mean, id) in means.iter_mut().zip(pair) {
        let id = id as usize;
        let rgb = mats.get(id)?.mean_rgb;
        let receipt = receipts.get(id)?;
        if !receipt.ready() || matches!(receipt.source, cc0::LayerSource::Neutral | cc0::LayerSource::Unavailable)
            || !rgb.iter().all(|c| (0.001..=1.).contains(c))
        {
            return None;
        }
        *mean = rgb;
    }
    Some(means)
}

// A multiple of both measured repeats (3 m and 2.5 m). Reduce only the
// origin in double precision. Local offsets remain continuous through
// chart boundaries, patch boundaries and the longitude seam.
const PERIOD_M: f64 = 15.;
type Chart = [[f32; 4]; 3];

fn chart(frame: LocalFrame) -> Chart {
    let origin = DVec3::from_array(frame.world([0.; 3]).0);
    let axes = [DVec3::X, DVec3::Y, DVec3::Z]
        .map(|v| DVec3::from_array(frame.world(v.to_array()).0) - origin);
    std::array::from_fn(|i| {
        axes[i]
            .extend(origin[i].rem_euclid(PERIOD_M))
            .as_vec4()
            .to_array()
    })
}

// WalkIsland::dry rejects contact through the first centimetre above the
// still sea. The active terrain uses zero geoid separation. Interpolating
// height differs from the ellipsoid height of a chord by its small sag.
pub(super) const DRY_M: f32 = 0.01;

// Match Terrain::with_sea_surface before stitching. On a T-junction,
// Patch::point replaces the fine sample with the coarse chord midpoint.
// Interpolating the two clamped heights keeps its waterline continuous.
fn surface_height_m(patch: &Patch, x: usize, y: usize) -> f32 {
    let height = |i, j| patch.tile.height_msl(i, j).max(0.);
    let [left, right, bottom, top] = patch.coarse_edges;
    if y % 2 == 1 && (x == 0 && left || x == INTERVALS && right) {
        (height(x, y - 1) + height(x, y + 1)) * 0.5
    } else if x % 2 == 1 && (y == 0 && bottom || y == INTERVALS && top) {
        (height(x - 1, y) + height(x + 1, y)) * 0.5
    } else {
        height(x, y)
    }
}

pub(super) struct Surface {
    paths: Option<paths::Paths>,
    paths_requested: usize,
    pub(super) mask: Box<[f32]>,
    chart: Chart,
    terrain: usize,
    ocean: usize,
}

impl Scene {
    /// Stream-pool slices can be evicted before the final table arrives.
    pub fn direct_ground_layers(&self) -> Option<[u32; 2]> {
        self.surface.as_ref()?;
        if crate::pbr_pipeline::texture_stream() { return None; }
        direct_layers()
    }

    /// Call on the worker with the same cut as Scene::new. Orbital views
    /// and legacy exterior triangles keep the far-shore colour path.
    pub fn with_surface_detail(mut self, stream: &Stream) -> Self {
        self.surface = None;
        if stream.focus().is_none_or(|id| id.level() != DETAIL_LEVEL) {
            return self;
        }
        let terrain = stream.patches().len() * (INTERVALS + 1).pow(2);
        if terrain == 0 || terrain > self.vertices.len() {
            return self;
        }
        let mut mask = Vec::with_capacity(self.vertices.len());
        for patch in stream.patches().values() {
            if self.vertices[mask.len()].pos != patch.local_vertex(0, 0, self.frame) {
                return self;
            }
            for y in 0..=INTERVALS {
                for x in 0..=INTERVALS {
                    mask.push(surface_height_m(patch, x, y));
                }
            }
        }
        let ocean = mask.iter().filter(|&&m| m == 0.).count();
        mask.resize(self.vertices.len(), -1.);
        self.surface = Some(Surface {
            paths: None,
            paths_requested: 0,
            mask: mask.into_boxed_slice(),
            chart: chart(self.frame),
            terrain,
            ocean,
        });
        self
    }
}

pub(super) const MASK_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: size_of::<f32>() as u64,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &wgpu::vertex_attr_array![3=>Float32],
};
pub(super) const CHART_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
    array_stride: size_of::<Chart>() as u64,
    step_mode: wgpu::VertexStepMode::Instance,
    attributes: &wgpu::vertex_attr_array![4=>Float32x4,5=>Float32x4,6=>Float32x4],
};

pub(super) struct Draw {
    pub(super) paths: Option<paths::Bindings>,
    mask: wgpu::Buffer,
    chart: wgpu::Buffer,
    submissions: AtomicU64,
    // The scan table can be published between draws. Track the uniform
    // written for this cut separately from the state its last draw bound.
    pending_scans: AtomicBool,
    bound_scans: AtomicBool,
    pub(super) sward_layers: Option<[u32; 2]>,
    blades: OnceLock<Option<Box<crate::lawn_blades::regional::Blades>>>,
    blade_pipes: Option<crate::lawn_blades::regional::Pipelines>,
    // One snapshot of the same finish and octave bits sent to the ground shader.
    pending_turf: AtomicU32,
    bound_turf: AtomicU32,
    // Bound to this draw, never to the shared worker Scene or a reusable pipeline.
    pub(super) trace_ground: OnceLock<(wgpu::Queue, wgpu::Buffer)>,
    pub(super) trace_finishes: Mutex<Option<paths::TraceFinishUpload>>,
    measured: AtomicBool,
    trace_repaints: AtomicU64,
    repaint_blocked: AtomicBool,
}

impl Surface {
    pub(super) fn trace_finish_tail(
        &self, indices: usize, heights: &[&[f32]], max_extra: usize, max_binding: u64,
    ) -> Option<TraceFinishTail> {
        TraceFinishTail::new(self.paths.as_ref()?, indices, heights, max_extra, max_binding)
    }

    pub(super) fn bytes(&self) -> usize {
        size_of_val(&*self.mask) + size_of::<Chart>() + self.paths.as_ref().map_or(0, paths::Paths::bytes)
    }

    pub(super) fn upload(&self, device: &wgpu::Device) -> Draw {
        let buffer = |label, contents| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::VERTEX,
            })
        };
        let paths = self.paths.as_ref().and_then(|grid| grid.upload(device));
        let sward_layers = self.paths.as_ref()
            .filter(|grid| paths.is_some() && grid.has_turf())
            .and_then(|_| sward_layers());
        Draw {
            paths,
            sward_layers,
            blades: OnceLock::new(),
            blade_pipes: None,
            pending_turf: AtomicU32::new(0),
            bound_turf: AtomicU32::new(0),
            mask: buffer(
                "regional surface MSL heights",
                bytemuck::cast_slice(&self.mask),
            ),
            chart: buffer("regional ECEF chart", bytemuck::bytes_of(&self.chart)),
            submissions: AtomicU64::new(0),
            pending_scans: AtomicBool::new(false),
            bound_scans: AtomicBool::new(false),
            trace_ground: OnceLock::new(),
            trace_finishes: Default::default(),
            measured: AtomicBool::new(false),
            trace_repaints: AtomicU64::new(0),
            repaint_blocked: AtomicBool::new(false),
        }
    }
}

impl Draw {
    pub(super) fn reuse_blade_pipelines(&mut self, old: &Self) {
        // Only immutable pipelines survive cut replacement. No old tables,
        // arguments, chart coordinates, wind bindings or counters carry over.
        self.blade_pipes = old.blades().map(|b| b.pipes.clone())
            .or_else(|| old.blade_pipes.clone());
    }

    pub(super) fn blades(&self) -> Option<&crate::lawn_blades::regional::Blades> {
        self.blades.get()?.as_deref()
    }

    pub(super) fn encode_blades(&self, scene: &Scene, r: &Renderer, enc: &mut wgpu::CommandEncoder, traced: bool) {
        use crate::lawn_blades::regional::Blades;
        if let Some(b) = self.blades() { b.retire(); }
        let Some(ids) = self.sward_layers else { return };
        let turf = self.pending_turf.load(Ordering::Relaxed);
        if !traced || turf & TURF == 0
            || !Blades::available(r, ids) { return; }
        let Some(paths) = self.paths.as_ref() else { return };
        let Some((vp, eye, _, _)) = r.look.current_camera() else { return };
        let Some((axes, bounds)) = scene.surface.as_ref()
            .and_then(|s| s.paths.as_ref()).and_then(paths::Paths::blade_region) else { return };
        if !Blades::near(eye, axes, bounds) { return; }
        let blades = self.blades.get_or_init(|| {
            crate::look::with_shader_features(r.look.compiled_features(), || {
                if !Blades::supported() { return None; }
                let support = paths::terrain_support(scene)?;
                Blades::new(r, self.blade_pipes.as_ref(), ids, paths.query_buffer(),
                    &support.bytes, support.axes, support.bounds, support.height, paths::blade_shader).map(Box::new)
            })
        });
        if let Some(b) = blades {
            b.update(r, &r.queue, vp, eye, true, turf & cc0::RUN_TILING != 0);
            b.encode(enc);
        }
    }

    // Return the effective raster mode. A failed stage leaves the previous
    // bytes installed. Suppress stale measured trace data on rollback and
    // avoid retrying the same failed request each frame.
    pub(super) fn sync_trace_paint(
        &self, means: Option<Means>, has_trace: bool,
        stage: impl FnOnce(Option<Means>) -> bool,
        invalidate: impl FnOnce(),
    ) -> bool {
        let enabled = means.is_some();
        let last = self.measured.load(Ordering::Relaxed);
        let blocked = self.repaint_blocked.load(Ordering::Relaxed);
        if enabled == last {
            if blocked {
                self.repaint_blocked.store(false, Ordering::Relaxed);
                if last { invalidate(); }
            }
            return enabled;
        }
        if blocked { return false; }
        if has_trace {
            if !stage(means) {
                self.repaint_blocked.store(true, Ordering::Relaxed);
                if last { invalidate(); }
                return false;
            }
            self.trace_repaints.fetch_add(1, Ordering::Relaxed);
        }
        self.measured.store(enabled, Ordering::Relaxed);
        // A replacement cut already invalidated history on attachment.
        if self.submissions.load(Ordering::Relaxed) != 0 { invalidate(); }
        enabled
    }

    pub(super) fn stale_trace_paint(&self) -> bool {
        self.repaint_blocked.load(Ordering::Relaxed) && self.measured.load(Ordering::Relaxed)
    }

    pub(super) fn bind(&self, pass: &mut wgpu::RenderPass<'_>, renderer: &Renderer) {
        // Fetch the current binding after any CC0 upload or table refresh.
        // No parked-city objects, probes or shadow maps are read here.
        let bindings = renderer.draw_bg.lock().unwrap();
        pass.set_bind_group(0, &bindings[renderer.probe.front().0], &[]);
        if let Some(grid) = &self.paths {
            grid.bind(pass, renderer);
        }
        pass.set_vertex_buffer(1, self.mask.slice(..));
        pass.set_vertex_buffer(2, self.chart.slice(..));
        self.bound_scans.store(self.pending_scans.load(Ordering::Relaxed), Ordering::Relaxed);
        self.bound_turf.store(self.pending_turf.load(Ordering::Relaxed), Ordering::Relaxed);
        self.submissions.fetch_add(1, Ordering::Relaxed);
    }
}

fn layers() -> Option<[u32; 2]> {
    let [soil, gravel] = SCANS.map(cc0::layer_of);
    Some([soil?, gravel?])
}

// The startup view exposes two adjacent physical slices. Virtual layers
// must wait for the complete page table and all three maps of every pin.
fn direct_layers() -> Option<[u32; 2]> {
    layers().filter(|pair| {
        pair[1] == pair[0] + 1 && pair.iter().all(|&l| crate::virtual_texture::index(l).is_none())
    })
}

impl Renderer {
    /// The city still sees RUN_ON clear until every material and pin is ready.
    fn base_cc0_bits(&self) -> u32 {
        if self.planet.as_ref().is_some_and(|p| p.surface.is_some())
            && self.cc0.early_ground.load(Ordering::Relaxed) != 0
        {
            self.cc0.options() & cc0::RUN_GROUND
        } else {
            self.cc0.run_bits()
        }
    }

    // Called by the frame update before its uniforms are queued. A cut can
    // arrive before the direct slices or the complete VT table. Switch primary
    // receivers and the resident trace prefix together, including on rollback.
    pub(crate) fn frame_cc0_bits(&self) -> u32 {
        let mut bits = self.base_cc0_bits() & !(MEASURED | TURF);
        let Some(draw) = self.planet.as_ref() else { return bits };
        let Some(surface) = &draw.surface else { return bits };
        let full = cc0::RUN_ON | cc0::RUN_GROUND;
        surface.pending_scans.store(bits & full == full, Ordering::Relaxed);
        let flags = self.look.compiled_features();
        let turf = surface.sward_layers
            .filter(|_| flags.clump_sward && bits & full == full && layers().is_some())
            .and_then(|pair| self.cc0.turf_finish.get().filter(|(ids, _)| *ids == pair))
            .map(|(_, mean)| *mean);
        let mut paired = draw.trace.is_none();
        if flags.planet_trace_finishes {
            let published = self.cc0.trace_finish_means.get().filter(|_| {
                bits & full == full && layers().is_some()
            });
            let frames = draw.trace_frames.load(Ordering::Relaxed);
            let secondary = || super::lighting::Submissions::snapshot(self).material_frames();
            let changed = surface.trace_finishes.lock().unwrap().as_mut().is_some_and(|upload| {
                // When tracing, V1 fallback must remove grass from both paths.
                paired |= upload.has_turf();
                upload.stage_with_turf(published, turf, frames, secondary)
            });
            if changed && surface.submissions.load(Ordering::Relaxed) != 0 {
                self.invalidate_lumen_region();
            }
        }
        let apply_turf = paired && turf.is_some();
        if apply_turf { bits |= TURF; }
        surface.pending_turf.store(if apply_turf { bits & (TURF | cc0::RUN_TILING) } else { 0 }, Ordering::Relaxed);
        if !self.look.compiled_features().planet_ground_albedo { return bits; }
        let means = self.cc0.ground_means.get().copied().filter(|_| bits & cc0::RUN_GROUND != 0);
        let enabled = surface.sync_trace_paint(means, draw.trace.is_some(), |paint| {
            let scene = &draw._scene;
            surface.trace_ground.get().zip(scene.lighting.as_ref())
                .is_some_and(|((q, buffer), input)| input.write_terrain(q, buffer, scene, paint))
        }, || self.invalidate_lumen_region());
        if enabled { bits | MEASURED } else { bits }
    }

    pub fn cancel_early_ground(&self) {
        if self.cc0.early_ground.swap(0, Ordering::Relaxed) != 0 {
            self.rebuild_draw_bgs(&self.look.device);
        }
    }

    /// Prefetch needs both verified means under the current material IDs,
    /// even if the first view is in the city and no survey cut is attached.
    pub fn surveyed_sward_published(&self) -> bool {
        self.cc0.is_on() && self.cc0.turf_finish.get()
            .is_some_and(|(ids, _)| Some(*ids) == sward_layers())
    }

    /// The application calls this only with the final material table and
    /// exact published backing receipts. The same means follow later cuts.
    pub fn publish_trace_finish_means(
        &self, mats: &[cc0::LayerInfo], receipts: &[cc0::LayerStatus], surveyed: [Option<u32>; 2],
    ) {
        if self.cc0.is_on() && self.look.compiled_features().clump_sward
            && let Some(ids) = sward_layers()
            && let Some(mean) = verified_sward(ids, surveyed, mats, receipts)
        {
            let _ = self.cc0.turf_finish.set((ids, mean));
        }
        if self.look.compiled_features().planet_trace_finishes && self.cc0.is_on() {
            let _ = self.cc0.trace_finish_means.set(paths::published_means(mats, receipts));
        }
    }

    pub fn publish_early_ground(&self, queue: &wgpu::Queue, mats: &[cc0::LayerInfo], receipts: &[cc0::LayerStatus]) {
        // This upload callback also runs for VT and city-first startup,
        // before early-ground selection or the final publication of RUN_ON.
        if self.look.compiled_features().planet_ground_albedo && self.cc0.ground_means.get().is_none()
            && let Some(means) = layers().and_then(|ids| real_means(ids, mats, receipts))
        {
            let _ = self.cc0.ground_means.set(means);
        }
        if self.cc0.early_ground.load(Ordering::Relaxed) != 0 || self.cc0.is_on()
            || self.cc0.options() & cc0::RUN_GROUND == 0 { return; }
        let Some(draw) = self.planet.as_ref().filter(|d| d.surface.is_some()) else { return };
        let Some(pair) = draw._scene.direct_ground_layers() else { return };
        let full = cc0::LayerStatus::full(eo_assets::cc0::material_res());
        if !pair.iter().all(|&l| receipts.get(l as usize) == Some(&full)) { return; }
        let Some((_, table)) = self.cc0.table_buffers() else { return };
        let base = pair[0] as usize;
        let rows = cc0::layer_table(&mats[base..base+2], &[]);
        queue.write_buffer(table, (base * cc0::LAYER_VEC4 * 16) as u64, bytemuck::cast_slice(&rows));
        self.cc0.early_ground.store(pair[0] + 1, Ordering::Relaxed);
        self.rebuild_draw_bgs(&self.look.device);
    }

    /// Counts describe the submitted cut, not pixel visibility.
    pub fn planet_surface_status(&self) -> Option<serde_json::Value> {
        let draw = self.planet.as_ref()?;
        let surface = draw._scene.surface.as_ref();
        let active = draw.surface.is_some();
        let scans = layers();
        let early = !self.cc0.is_on() && self.cc0.early_ground.load(Ordering::Relaxed) != 0;
        let backing = scans.map(|pair| if early {
            [cc0::LayerStatus::full(eo_assets::cc0::material_res()); 2]
        } else {
            pair.map(|l| self.cc0.material_layer_status(l))
        });
        // Array width includes the stream pool and tail atlas. A real
        // material can have only its tail, or no uploaded source at all.
        let res = backing.and_then(|[a, b]| Some(a.resolution?.min(b.resolution?)));
        let ready = active && res.is_some() && self.base_cc0_bits() & cc0::RUN_GROUND != 0;
        Some(serde_json::json!({
            "requested": surface.is_some(),
            "active": active,
            "ground_ready": ready,
            "last_bound_scans": draw.surface.as_ref().is_some_and(|s| s.bound_scans.load(Ordering::Relaxed)),
            "ground_albedo": {
                "requested":self.look.compiled_features().planet_ground_albedo,
                "scan_means_linear":self.cc0.ground_means.get(),
                "last_update_measured":draw.surface.as_ref().is_some_and(|s| s.measured.load(Ordering::Relaxed)
                    && !s.repaint_blocked.load(Ordering::Relaxed)),
                "transfer_blocked":draw.surface.as_ref().is_some_and(|s| s.repaint_blocked.load(Ordering::Relaxed)),
                "trace_repaints":draw.surface.as_ref().map_or(0, |s| s.trace_repaints.load(Ordering::Relaxed)),
                "secondary":"Per-vertex base mean in the cut frame; surveyed hit finishes have a separate lighting receipt."
            },
            "early_ground": active && early,
            "scan_resolution": res,
            "scan_backing": backing.map(|pair| pair.map(cc0::LayerStatus::json)),
            "source": SCANS,
            "layers": scans,
            "virtual_scans": scans.map(|pair| pair.map(|l| crate::virtual_texture::index(l).is_some())),
            "early_direct_eligible": draw._scene.direct_ground_layers().is_some(),
            "streamed_pool": crate::pbr_pipeline::texture_stream(),
            "surface_bytes": surface.map_or(0, Surface::bytes),
            "surface_gpu_bytes": draw.surface.as_ref().map_or(0, |s| s.mask.size() + s.chart.size()
                + s.paths.as_ref().map_or(0, paths::Bindings::gpu_bytes)
                + s.blades().map_or(0,|b| b.bytes)),
            "path_candidates": surface.map_or(0, |s| s.paths_requested),
            "turf": draw.surface.as_ref().and_then(|s| s.sward_layers.map(|ids| {
                let bound = s.bound_turf.load(Ordering::Relaxed);
                serde_json::json!({
                    "blades": s.blades().map(|b| b.status()),
                    "layers": ids, "source": SWARD,
                    "backing": ids.map(|id| self.cc0.material_layer_status(id).json()),
                    "clump_sward": self.look.compiled_features().clump_sward,
                    "last_bound": bound & TURF != 0,
                    "last_tiling": bound & cc0::RUN_TILING != 0,
                    "verified_sources": self.cc0.turf_finish.get().is_some_and(|(pair,_)| *pair == ids),
                    "mean": self.cc0.turf_finish.get().filter(|(pair,_)| *pair == ids).map(|(_,m)| m),
                    "scope": "Published plate pair on the last draw. Pixel and secondary-hit coverage require separate evidence."
                })
            })),
            "paths_bound": draw.surface.as_ref().is_some_and(|s| s.paths.is_some()),
            // Like ground.wgsl, require both logical ground IDs and the full
            // table. A missing soil texture doesn't disable a real path scan.
            "survey_enabled": !early && scans.is_some()
                && self.base_cc0_bits() & (cc0::RUN_ON | cc0::RUN_GROUND) == (cc0::RUN_ON | cc0::RUN_GROUND),
            "surveyed_paths": surface.and_then(|s| s.paths.as_ref()).map(|grid| {
                let bound = draw.surface.as_ref().and_then(|s| s.paths.as_ref())
                    .map_or([-1; 4], paths::Bindings::last_bound_ids);
                grid.status(self, bound)
            }),
            "terrain_vertices": surface.map_or(0, |s| s.terrain),
            "ocean_vertices": surface.map_or(0, |s| s.ocean),
            "sea_mask": "Same sea-level approximation as navigation. Includes inland depressions.",
            "scope": "Active indicates an attached draw. Detail fades from 512 to 1536 metres. Counters do not measure visible pixels.",
            "submissions": draw.surface.as_ref().map_or(0, |s| s.submissions.load(Ordering::Relaxed)),
            "traced_submissions": if active { draw.trace_frames.load(Ordering::Relaxed) } else { 0 },
        }))
    }
}
// Retain the city's Frame layout, mip bias and direct/pool/tail taps.
// Only include the functions needed by this pass.
fn section<'a>(src: &'a str, first: &str, next: &str) -> &'a str {
    let start = src.find(first).expect("shared WGSL declaration");
    src[start..]
        .split_once(next)
        .expect("shared WGSL boundary")
        .0
}

pub(super) fn shader_source(traced: bool, with_paths: bool, sward: Option<[u32; 2]>) -> String {
    let mut shader = crate::farshore::shader_source();
    let cc = crate::wgsl!("../cc0.wgsl");
    let [soil, gravel] = layers()
        .map(|pair| pair.map(|l| l as i32))
        .unwrap_or([-1; 2]);
    let measured = if crate::look::shader_features().planet_ground_albedo { MEASURED } else { 0 };
    let f0 = eo_water::optics::fresnel_dielectric(1., eo_water::optics::IOR);
    shader.push_str(&format!(
        "\nconst GROUND_SOIL: i32 = {soil};\nconst GROUND_GRAVEL: i32 = {gravel};
        const GROUND_DRY_M: f32 = {DRY_M};\nconst GROUND_MEASURED: u32 = {measured}u;
        const WO_F0: f32 = {f0};
        const CC0_RUN_ON: u32 = {}u;
        const CC0_RUN_GROUND: u32 = {}u;\n",
        cc0::RUN_ON,
        cc0::RUN_GROUND,
    ));
    for src in [
        section(
            crate::wgsl!("../draw.wgsl"),
            "struct Frame {",
            "struct Object {",
        ),
        section(cc, "@group(0) @binding(17)", "// sf:!VIRTUAL_TEXTURES+"),
        section(cc, "@group(0) @binding(22)", "@group(0) @binding(23)"),
        section(cc, "fn cc0_run(", "struct Cc0View"),
        section(cc, "fn cc0_tap_raw(", "fn cc0_sample_albedo("),
        section(cc, "fn cc0_lmean(", "fn cc0_dmean("),
        section(
            crate::wgsl!("../rt_reflect.wgsl"),
            "const RR_SEA_RADIUS",
            "fn rr_miss_sky(",
        ),
        section(
            crate::wgsl!("../water.wgsl"),
            "fn wo_mean_fresnel(",
            "fn wo_beckmann_lambda(",
        ),
    ] {
        shader.push_str(&crate::look::sf_select(src));
        shader.push('\n');
    }
    // Paths and soil share the same sampler. A cut without any surveyed
    // paths can still consume virtual layers in the shared city layout.
    let virtual_scans = crate::virtual_texture::enabled()
        && (with_paths || layers().is_some_and(|pair| {
            pair.iter().any(|&l| crate::virtual_texture::index(l).is_some())
        }));
    if virtual_scans {
        shader.push_str(&format!("const CC0_MAT_LAYERS = {}u;\n", cc0::material_layers()));
        shader.push_str(&crate::virtual_texture::shader());
    }
    shader.push_str("\nfn ground_tap(uv: vec2f, dx: vec2f, dy: vec2f, layer: i32) -> Cc0Tap {\n");
    if virtual_scans {
        shader.push_str("if (vt_layer(layer)) { return vt_tap(uv, dx * cc0_grad_scale(), dy * cc0_grad_scale(), layer); }\n");
    }
    shader.push_str("return cc0_tap_raw(uv, dx, dy, layer);\n}\n");
    let surface = crate::wgsl!("ground.wgsl");
    if with_paths {
        let (before, after) = surface.split_once("// SURVEYED_PATH_FINISH")
            .expect("ground shader lost path material hook");
        let sward = sward.filter(|_| crate::look::shader_features().clump_sward);
        if let Some([lush, worn]) = sward {
            shader.push_str(&format!(
                "\nconst CC0_RUN_TILING: u32 = {}u;\nconst GROUND_TURF: u32 = {TURF}u;\n\
                 const GROUND_LUSH: i32 = {lush};\nconst GROUND_WORN: i32 = {worn};\n",
                cc0::RUN_TILING,
            ));
            shader.push_str(crate::wgsl!("../clump_sward.wgsl"));
            shader.push_str("\nfn cc0_sward_scan(uv: vec2f, gx: vec2f, gy: vec2f, layer: i32) -> Cc0Tap {\n    return ground_tap(uv, gx, gy, layer);\n}\n");
            shader.push_str(section(cc, "// SHARED_SWARD_PBR_BEGIN", "// SHARED_SWARD_PBR_END"));
        }
        shader.push_str(&paths::shader(sward.is_some()));
        shader.push_str(before);
        shader.push_str(paths::FINISH);
        shader.push_str(after);
    } else {
        shader.push_str(surface);
    }
    if traced {
        shader.push_str(&crate::look::sf_select(
            &crate::rt_composite::receiver_wgsl("GroundV", "ground_receiver(in)"),
        ));
        shader.push_str(crate::wgsl!("ground_receiver.wgsl"));
        shader = crate::rt_composite::finish_receiver(shader);
    }
    shader
}
#[cfg(test)]
mod water_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{look, pbr_pipeline as pbr};
    use eo_assets::cc0 as assets;
    use eo_data::planet::{CellId, Ecef, GeoPos, Relief, Terrain, TileStore};
    use glam::{Mat3, Vec3};
    use wgpu::naga;

    #[test]
    fn regional_albedo_requires_both_real_layers() {
        let mut mats = [cc0::LayerInfo::default(); 3];
        mats[1].mean_rgb = [0.2, 0.15, 0.12];
        mats[2].mean_rgb = [0.4, 0.4, 0.4];
        let mut ready = [cc0::LayerStatus::full(4096); 3];
        let means = Some([mats[1].mean_rgb, mats[2].mean_rgb]);
        assert_eq!(real_means([1, 2], &mats, &ready), means);
        ready[1] = cc0::LayerStatus::stream_tail(4096);
        ready[2] = cc0::LayerStatus { source: cc0::LayerSource::Virtual, resolution: Some(128) };
        assert_eq!(real_means([1, 2], &mats, &ready), means);
        assert!(real_means([1, 2], &mats[..2], &ready).is_none());
        assert!(real_means([1, 2], &mats, &ready[..2]).is_none());
        ready[2] = cc0::LayerStatus { source: cc0::LayerSource::Neutral, resolution: None };
        assert!(real_means([1, 2], &mats, &ready).is_none());
        ready[2] = ready[1];
        mats[2].mean_rgb[0] = f32::NAN;
        assert!(real_means([1, 2], &mats, &ready).is_none());
    }

    #[test]
    fn surveyed_turf_needs_distinct_published_non_neutral_scans() {
        let mut mats = [cc0::LayerInfo::default(); 2];
        mats[0].mean_rgb = [0.15, 0.3, 0.1];
        mats[1].mean_rgb = [0.25, 0.2, 0.1];
        mats[0].mean_rough = 0.8;
        mats[1].mean_rough = 0.76;
        let mut ready = [cc0::LayerStatus::full(4096); 2];
        let ids = [0, 1];
        let row = sward_mean(ids, &mats, &ready).unwrap();
        assert_eq!(verified_sward(ids, ids.map(Some), &mats, &ready), Some(row));
        for unverified in [[None, None], [Some(0), None], [None, Some(1)],
            [Some(1), Some(0)], [Some(0), Some(0)], [Some(0), Some(2)]] {
            assert!(verified_sward(ids, unverified, &mats, &ready).is_none());
        }
        assert!(verified_sward(ids, ids.map(Some), &mats, &ready[..1]).is_none());
        assert!(Vec3::from_slice(&row[..3]).abs_diff_eq(Vec3::new(0.2, 0.25, 0.1), 1e-6));
        assert!((row[3] - 0.78).abs() < 1e-5);
        assert!(sward_mean([1, 1], &mats, &ready).is_none());
        assert!(sward_mean(ids, &mats, &ready[..1]).is_none());
        assert!(sward_mean(ids, &mats[..1], &ready).is_none());
        for source in [cc0::LayerSource::Unavailable, cc0::LayerSource::Neutral,
            cc0::LayerSource::VirtualPinnedOnly] {
            ready[0] = cc0::LayerStatus { source, resolution: Some(128) };
            assert!(sward_mean(ids, &mats, &ready).is_none());
        }
        ready[0] = cc0::LayerStatus::stream_tail(4096);
        assert!(sward_mean(ids, &mats, &ready).is_some());
        mats[1].mean_rough = f32::NAN;
        assert!(sward_mean(ids, &mats, &ready).is_none());
    }

    #[test]
    fn regional_albedo_gpu_linear_response_and_rollback() {
        let src = [
            section(crate::wgsl!("ground.wgsl"), "fn ground_land_texture(", "fn ground_scan("),
            r#"
struct Sample { measured: vec4f, legacy: vec4f }
@group(0) @binding(0) var<storage, read_write> samples: array<Sample>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let weight = f32(id.x) * 0.5;
    let mean = vec3f(0.2, 0.12, 0.6);
    let texel = mean * vec3f(1., 0.5, 1.8);
    let coarse = vec3f(0.1, 0.2, 0.08);
    let a = ground_land_texture(texel, mean, true);
    let b = ground_land_texture(texel, mean, false);
    samples[id.x] = Sample(vec4f(ground_land_albedo(coarse, a, weight, true), 0.),
                           vec4f(ground_land_albedo(coarse, b, weight, false), 0.));
}
"#,
        ].join("\n");
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 3, 1) else { return };
        for (i, row) in rows.iter().enumerate() {
            let base = Vec3::new(0.1, 0.2, 0.08);
            let t = i as f32 * 0.5;
            for (offset, expected) in [(0, Vec3::new(0.2, 0.06, 0.85)), (4, Vec3::new(0.1, 0.1, 0.144))] {
                let actual = Vec3::from_slice(&row[offset..offset + 3]);
                assert!(actual.abs_diff_eq(base.lerp(expected, t), 1e-5), "{i}: {row:?}");
            }
        }
    }

    #[test]
    fn regional_scans_have_complete_maps_and_fit_the_chart_period() {
        for name in SCANS {
            let scan = assets::Cc0Manifest::get().asset(name).unwrap();
            assert_eq!(scan.licence, "CC0-1.0");
            assert_eq!(scan.size_m.len(), 2);
            for &size in &scan.size_m {
                assert!(size > 0. && PERIOD_M % size < 1e-9);
            }
            for role in ["albedo", "normal", "arm"] {
                let file = scan.file(role).unwrap();
                assert!(assets::is_4k_resolution(&file.resolution));
                assert_eq!(file.sha256.len(), 64);
            }
        }
    }

    fn chart_position(frame: LocalFrame, point: Ecef) -> Vec3 {
        let c = chart(frame);
        let axes = Mat3::from_cols_array_2d(&c.map(|a| [a[0], a[1], a[2]]));
        let p = Vec3::from_array(frame.local(point).map(|x| x as f32));
        axes * p + Vec3::from_array(c.map(|a| a[3]))
    }

    #[test]
    fn regional_chart_rebases_without_wrapping_inside_a_triangle() {
        for ((lat, lon), (lat2, lon2)) in [
            ((-35.278, 149.1186), (-35.27795, 149.1196)),
            ((0., -179.9999), (0., 179.9999)),
            ((89.9999, 0.), (89.9999, 180.)),
        ] {
            let before = LocalFrame::at(GeoPos::new(lat, lon, 0.).unwrap());
            let after = LocalFrame::at(GeoPos::new(lat2, lon2, 0.).unwrap());
            let a = before.world([-65., 550., 100.]);
            let b = before.world([28., 560., 101.]);
            let mid = Ecef(std::array::from_fn(|i| (a.0[i] + b.0[i]) * 0.5));
            for p in [a, b, mid] {
                let d = chart_position(before, p) - chart_position(after, p);
                let period = PERIOD_M as f32;
                assert!((d - (d / period).round() * period).length() < 0.00025);
            }
            let coarse = (chart_position(after, a) + chart_position(after, b)) * 0.5;
            assert!((chart_position(after, mid) - coarse).length() < 0.00015);
        }
    }

    #[test]
    fn regional_mask_accounts_for_the_cut_and_stitched_edges() -> anyhow::Result<()> {
        let terrain =
            Terrain::new(Relief::load(&eo_data::DataPaths::discover()?)?, 0.)?.with_sea_surface();
        let mut stream = Stream::globe(TileStore::new(terrain, None))?;
        let eye = GeoPos::new(0., -179.9999, 0.).unwrap();
        let frame = LocalFrame::at(eye);
        let focus = CellId::at(eye, DETAIL_LEVEL).unwrap();
        assert!(stream.pump(eye, focus, 1280)?.settled);
        let mut scene = Scene::new(&stream, frame, None, &[], None)?;
        assert!(scene.surface.is_none());
        // A same-colour legacy vertex appended after the terrain is still
        // preview geometry, even if it looks like a sea vertex.
        scene.vertices.push(scene.vertices[0]);
        let bytes = scene.bytes();
        let scene = scene.with_surface_detail(&stream);
        let s = scene.surface.as_ref().unwrap();
        assert_eq!(
            scene.bytes() - bytes,
            scene.vertices.len() * 4 + size_of::<Chart>()
        );
        assert!(s.ocean > 0 && s.terrain > s.ocean);
        assert_eq!(s.mask[s.terrain], -1.);
        let mut cursor = 0;
        let mut stitched = 0;
        for patch in stream.patches().values() {
            for y in 0..=INTERVALS {
                for x in 0..=INTERVALS {
                    let m = s.mask[cursor];
                    if patch.point(x, y) != patch.tile.point(x, y) {
                        let step = if x == 0 || x == INTERVALS {
                            INTERVALS + 1
                        } else {
                            1
                        };
                        assert_eq!(m, (s.mask[cursor - step] + s.mask[cursor + step]) * 0.5);
                        stitched += 1;
                    } else {
                        assert_eq!(m, patch.tile.height_msl(x, y).max(0.));
                    }
                    cursor += 1;
                }
            }
        }
        assert!(stitched > 0);
        let far = CellId::at(eye, 3).unwrap();
        assert!(stream.pump(eye, far, 1280)?.settled);
        assert!(scene.with_surface_detail(&stream).surface.is_none());
        Ok(())
    }

    #[test]
    fn regional_shore_follows_contact_on_a_steep_stitched_edge() -> anyhow::Result<()> {
        use eo_data::planet::{Overlay, Region};
        // At a wet/dry boundary the middle sample would be under water
        // until the stitch replaces it with a point one metre above it.
        struct Shore(Ecef);
        impl Region for Shore {
            fn name(&self) -> &str {
                "steep shoreline fixture"
            }
            fn revision(&self, _: CellId) -> Option<[u8; 32]> {
                Some([1; 32])
            }
            fn sample(&self, p: GeoPos) -> Option<Overlay> {
                let land = p.ecef().distance(self.0) < 0.1;
                Some(Overlay {
                    height_msl: if land { 2. } else { -8. },
                    weight: 1.,
                })
            }
        }

        let eye = GeoPos::new(0., 0., 0.).unwrap();
        let id = CellId::at(eye, DETAIL_LEVEL).unwrap();
        let mut terrain =
            Terrain::new(Relief::load(&eo_data::DataPaths::discover()?)?, 0.)?.with_sea_surface();
        terrain.mount(Shore(id.point([2. / INTERVALS as f64, 0.]).ecef()))?;
        let patch = Patch {
            tile: TileStore::new(terrain, None).load(id)?,
            coarse_edges: [false, false, true, false],
        };
        assert!(patch.tile.height_msl(1, 0) < 0.);
        let [a, mid, b] = [0, 1, 2].map(|x| surface_height_m(&patch, x, 0));
        assert_eq!([a, mid, b], [0., 1., 2.]);

        // Compare the two fine edges against the coarse edge at the same
        // positions. Check contact on the 3D chord as WalkIsland::dry does.
        let p = patch.point(0, 0);
        let q = patch.point(2, 0);
        for h in [0., 0.005, 0.009, 0.011, 0.4, 1.6] {
            let t = h / 2.;
            let coarse = a + t * (b - a);
            let fine = if t <= 0.5 {
                a + 2. * t * (mid - a)
            } else {
                mid + (2. * t - 1.) * (b - mid)
            };
            assert!((coarse - fine).abs() < 1e-6);
            let chord = Ecef(std::array::from_fn(|i| {
                p.0[i] + t as f64 * (q.0[i] - p.0[i])
            }));
            let height = chord.geodetic().unwrap().height();
            assert!((height - fine as f64).abs() < 0.0001);
            assert_eq!(fine > DRY_M, height > 0.01);
            // Same one-sided smooth transition as the fragment shader.
            let x = (fine / DRY_M).clamp(0., 1.);
            let wet = 1. - x * x * (3. - 2. * x);
            if h == 0. {
                assert_eq!(wet, 1.);
            } else if height > 0.01 {
                assert_eq!(wet, 0.);
            } else {
                assert!(wet > 0. && wet < 1.);
            }
        }
        Ok(())
    }

    #[test]
    fn surveyed_paths_use_the_registered_arrays_and_lookup_table() {
        for mask in [0, pbr::BIT_TEXTURE_STREAM, pbr::BIT_VIRTUAL_TEXTURES | pbr::BIT_VT_CITY] {
            pbr::with_mask(mask, || {
                for traced in [false, true] {
                    let features = look::ShaderFeatures {
                        rt_gi: traced, rt_reflect: traced, rt_shadows: traced,
                        ..look::ShaderFeatures::NONE
                    };
                    look::with_shader_features(features, || {
                        let src = shader_source(traced, true, None);
                        let m = naga::front::wgsl::parse_str(&src)
                            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                        let info = naga::valid::Validator::new(
                            naga::valid::ValidationFlags::all(),
                            naga::valid::Capabilities::all(),
                        ).validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                        let entry = if traced { "fs_rtg" } else { "ground_fs" };
                        let index = m.entry_points.iter().position(|e| e.name == entry).unwrap();
                        let used = info.get_entry_point(index);
                        let bound = |group, binding| m.global_variables.iter().any(|(h, v)| {
                            v.binding.as_ref().is_some_and(|b| b.group == group && b.binding == binding)
                                && !used[h].is_empty()
                        });
                        assert!(bound(2, 0) && bound(2, 1));
                        assert!(bound(0, 17) && bound(0, 18) && bound(0, 19));
                        assert_eq!(bound(0, 21), crate::virtual_texture::enabled());
                        #[cfg(target_os = "macos")]
                        {
                            let options = naga::back::msl::Options {
                                lang_version: (2, 4),
                                ..Default::default()
                            };
                            naga::back::msl::write_string(&m, &info, &options, &Default::default()).unwrap();
                        }
                    });
                }
            });
        }
    }

    #[test]
    fn surveyed_turf_shader_uses_the_shared_ground_bindings() {
        for mask in [0, pbr::BIT_TEXTURE_STREAM, pbr::BIT_VIRTUAL_TEXTURES | pbr::BIT_VT_CITY] {
            pbr::with_mask(mask, || {
                for traced in [false, true] {
                    let features = look::ShaderFeatures {
                        clump_sward: true, planet_ground_albedo: true, planet_trace_finishes: true,
                        rt_gi: traced, rt_reflect: traced, rt_shadows: traced,
                        ..look::ShaderFeatures::NONE
                    };
                    look::with_shader_features(features, || {
                        let bindings = |ids| {
                            let src = shader_source(traced, true, ids);
                            let m = naga::front::wgsl::parse_str(&src)
                                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                            let info = naga::valid::Validator::new(
                                naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all(),
                            ).validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                            let entry = if traced { "fs_rtg" } else { "ground_fs" };
                            let index = m.entry_points.iter().position(|e| e.name == entry).unwrap();
                            let used = info.get_entry_point(index);
                            #[cfg(target_os = "macos")]
                            {
                                let options = naga::back::msl::Options {
                                    lang_version: (2, 4), ..Default::default()
                                };
                                naga::back::msl::write_string(&m, &info, &options, &Default::default()).unwrap();
                            }
                            let mut result: Vec<_> = m.global_variables.iter().filter_map(|(key, var)| {
                                let b = var.binding.as_ref()?;
                                (!used[key].is_empty()).then_some((b.group, b.binding, used[key].bits()))
                            }).collect();
                            result.sort_unstable();
                            result
                        };
                        let prior = bindings(None);
                        assert!(prior.iter().any(|&(g, b, _)| g == 2 && b == 0));
                        assert_eq!(bindings(Some([31, 32])), prior);
                    });
                }
            });
        }
    }

    #[test]
    fn shared_city_vt_ground_and_paths_use_the_same_table() {
        use crate::virtual_texture as vt;
        pbr::with_mask(pbr::BIT_VIRTUAL_TEXTURES | pbr::BIT_VT_CITY, || {
            vt::with_shared_city_test(|| {
                let pair = layers().expect("logical soil and gravel");
                assert!(direct_layers().is_none());
                for (layer, name) in pair.into_iter().zip(SCANS) {
                    let i = vt::index(layer).expect("page-backed ground");
                    assert_eq!(vt::layout().sources[i], name);
                }
                for with_paths in [false, true] {
                    for (traced, planet_ground_albedo) in [(false, false), (true, false), (false, true), (true, true)] {
                        let features = look::ShaderFeatures {
                            rt_gi: traced, rt_reflect: traced, rt_shadows: traced, planet_ground_albedo,
                            ..look::ShaderFeatures::NONE
                        };
                        let src = look::with_shader_features(features, || shader_source(traced, with_paths, None));
                        crate::cache_visibility_test::validate(&src);
                        let m = naga::front::wgsl::parse_str(&src).unwrap();
                        let info = naga::valid::Validator::new(
                            naga::valid::ValidationFlags::all(),
                            naga::valid::Capabilities::all(),
                        ).validate(&m).unwrap();
                        let entry = if traced { "fs_rtg" } else { "ground_fs" };
                        let index = m.entry_points.iter().position(|ep| ep.name == entry).unwrap();
                        let used = info.get_entry_point(index);
                        let (table, _) = m.global_variables.iter().find(|(_, var)| {
                            var.binding.is_some_and(|b| b.group == 0 && b.binding == 21)
                        }).unwrap();
                        use naga::valid::GlobalUse;
                        assert!(used[table].contains(GlobalUse::READ | GlobalUse::WRITE));
                        if traced {
                            use crate::virtual_texture::visible;
                            look::with_shader_features(features, || visible::with(true, || {
                                visible::check(&shader_source(true, with_paths, None), &["fs_rtg"], true);
                            }));
                        }
                    }
                }
            });
        });
    }

    #[test]
    fn regional_surface_material_bindings_and_targets() {
        for (traced, mask) in [
            (false, 0),
            (true, pbr::BIT_TEXTURE_STREAM),
            (
                true,
                pbr::BIT_ONE_BRDF | pbr::BIT_VIRTUAL_TEXTURES | pbr::BIT_VT_CITY,
            ),
        ] {
            let features = look::ShaderFeatures {
                rt_gi: traced,
                rt_reflect: traced,
                rt_shadows: traced,
                radiance_cache: traced,
                physical_materials: traced,
                tsr: traced,
                ..look::ShaderFeatures::NONE
            };
            pbr::with_mask(mask, || {
                look::with_shader_features(features, || {
                    let [soil, gravel] = layers().expect("two ordinary material layers");
                    assert_ne!(soil, gravel);
                    let src = shader_source(traced, false, None);
                    let m = naga::front::wgsl::parse_str(&src)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    let info = naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    let entry = if traced { "fs_rtg" } else { "ground_fs" };
                    let index = m
                        .entry_points
                        .iter()
                        .position(|ep| ep.name == entry)
                        .unwrap();
                    let used = info.get_entry_point(index);
                    let mut bindings = m
                        .global_variables
                        .iter()
                        .filter_map(|(h, v)| {
                            let b = v.binding.as_ref()?;
                            (b.group == 0 && !used[h].is_empty()).then_some(b.binding)
                        })
                        .collect::<Vec<_>>();
                    bindings.sort_unstable();
                    assert_eq!(bindings, [0, 17, 18, 19, 20, 22]);
                    if traced {
                        let output = m.entry_points[index].function.result.as_ref().unwrap();
                        let naga::TypeInner::Struct { members, .. } = &m.types[output.ty].inner
                        else {
                            panic!("missing ground G-buffer")
                        };
                        assert_eq!(members.len(), crate::rt_composite::receiver_targets().len());
                    }
                    #[cfg(target_os = "macos")]
                    {
                        let options = naga::back::msl::Options {
                            lang_version: (2, 4),
                            ..Default::default()
                        };
                        naga::back::msl::write_string(&m, &info, &options, &Default::default())
                            .unwrap();
                    }
                })
            });
        }
    }
}
