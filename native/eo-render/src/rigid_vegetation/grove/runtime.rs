//! The two tails extend the existing prop vertex and index arenas. A complete
//! slot draws through the same color, receiver, velocity and caster pipelines.
//! Scalar owner edits and all tail fills are ordered ahead of both culls.
use super::owners::{Sources, View};
use super::voxels;
use super::{
    Completion, CopySpan, Demand, INDICES, Job, Materials, Pair, SLOT_BYTES, Stream, VERTEX_BYTES,
    VERTICES,
};
use crate::{
    camera::{Camera, GAME_FOV_Y_DEG, frustum_planes},
    look::LookGpu,
    props::{GpuPropInstance, INSTANCE_CAPACITY, cascade_planes_from_vp},
    props_lib::{PropLibrary, PropMaterial},
    scene::GpuObject,
};
use crate::rt_scene::grove as traced;
use eo_props::survey_models::GroveCook;
use std::{
    collections::BTreeMap,
    mem::size_of,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc::{Receiver, SyncSender, sync_channel},
    },
};
use wgpu::{Buffer, Device, Queue, util::DeviceExt};

// Peak of 34 overlapping camera and C0 requests in the two park sweeps
// plus a filling and a retiring slot. Shrink to device limits before upload.
pub(crate) const MAX_SLOTS: usize = 36;
static EPOCH: AtomicU64 = AtomicU64::new(1);

fn slots(vertices: usize, indices: usize, limit: usize) -> Option<usize> {
    let v = limit.checked_sub(vertices.checked_mul(32)?)? / VERTEX_BYTES;
    let i = limit.checked_sub(indices.checked_mul(4)?)? / (INDICES * 4);
    let n = MAX_SLOTS.min(v).min(i);
    (n >= 3).then_some(n)
}

#[test]
fn tails_obey_both_bindings_and_reserve_in_flight_space() {
    let limit = 64 * 1024 * 1024;
    let spare = (limit - 3 * VERTEX_BYTES) / 32;
    assert_eq!(slots(spare, 0, limit), Some(3));
    assert!(slots(spare + 1, 0, limit).is_none());
    let words = (limit - 3 * INDICES * 4) / 4;
    assert_eq!(slots(0, words, limit), Some(3));
    assert!(slots(0, words + 1, limit).is_none());
    assert_eq!(slots(0, 0, limit), Some(MAX_SLOTS));
    assert!(slots(usize::MAX, 0, limit).is_none());
}

pub(crate) struct Arena {
    sources: Sources,
    stream: Stream,
    pub materials: Vec<PropMaterial>,
    voxel_tail: Option<usize>,
    vertices: usize,
    indices: usize,
}

impl Arena {
    pub(crate) fn prepare(
        sources: &Sources,
        lib: &PropLibrary,
        indices: usize,
        big_ok: bool,
        limits: &wgpu::Limits,
    ) -> Option<Self> {
        let limit = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size)) as usize;
        let vertices = lib.vertices.len();
        let capacity = slots(vertices, indices, limit)?;
        let plants: Vec<_> = sources
            .sites
            .iter()
            .flat_map(|s| s.plants.iter().cloned())
            .collect();
        if plants.len() > INSTANCE_CAPACITY as usize {
            return None;
        }
        // Both warm and cold libraries record the verified atlas. The 4 px
        // stand-in and a flat white image fail admission even if layer 0 exists.
        let atlas = big_ok
            && lib
                .sources
                .iter()
                .any(|s| s.starts_with("vegetation atlas: "))
            && lib.big_layers.first()?.chunks_exact(4).any(|p| p[3] != 255);
        let mut materials = lib.materials.clone();
        let ids = Materials::register(&mut materials, atlas);
        if std::mem::size_of_val(materials.as_slice()) > limit {
            return None;
        }
        let stream = Stream::new(plants, ids, capacity, EPOCH.fetch_add(1, Ordering::Relaxed))?;
        eprintln!(
            "startup: grove pairs {} sources, {} slots, {} bytes, tea atlas {atlas}",
            stream.sources.len(),
            stream.slots.len(),
            stream.slots.len() * SLOT_BYTES
        );
        Some(Self {
            sources: sources.clone(),
            // The six procedural invocations reuse the existing vertex binding.
            // Never let a reserved figure or point marker in the prefix consume
            // a grove instance, even in a minimal or reordered prop library.
            voxel_tail: super::voxels_requested().then(|| {
                let prefix = lib.vertices.get(..6)?;
                if prefix.iter().any(|v| matches!(v.pad >> 24, 0x5c..=0x5e)) {
                    return None;
                }
                voxels::tail_words(stream.sources.len(), stream.slots.len(), limit)
            }).flatten(),
            stream,
            vertices,
            indices,
            materials,
        })
    }

    /// Reserve the grove's producer IDs before subsequent prop assemblies
    /// bind. Reservation failure leaves the original paired arena available.
    pub(crate) fn reserve_assemblies(&mut self, first: u32) -> u32 {
        if self.voxel_tail.is_none() {
            return first;
        }
        self.stream.prepare_assemblies(first, self.materials.len()).unwrap_or(first)
    }

    pub(crate) fn blade_rows(&self) -> [u32; 2] {
        self.stream.materials.blade_rows()
    }

    pub(crate) fn tails(&self) -> (usize, usize) {
        let n = self.stream.slots.len();
        (n * VERTEX_BYTES, n * INDICES * 4)
    }

    /// One mapped prefix copy. No staging allocation or CPU mirror of the tails.
    pub(crate) fn buffer(
        d: &Device,
        label: &str,
        data: &[u8],
        tail: usize,
        usage: wgpu::BufferUsages,
    ) -> Option<Buffer> {
        let buffer = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (data.len() + tail) as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        if !data.is_empty() {
            let mut target = buffer.slice(..).get_mapped_range_mut().ok()?;
            target.slice(..data.len()).copy_from_slice(data);
        }
        buffer.unmap();
        Some(buffer)
    }

    pub(crate) fn voxels(&self) -> bool {
        self.stream.library.is_some()
    }

    pub(crate) fn bind(
        mut self,
        d: &Device,
        bind: impl FnOnce(&Buffer, &Buffer) -> wgpu::BindGroup,
        types: &str,
        params: &Buffer,
        vertices: &Buffer,
        indices: &Buffer,
        materials: &Buffer,
        atlas: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> Runtime {
        // Stable per-source IDs in their own group-2 view. The prop cull
        // already uses every bit of its 17-bit placement address space.
        let instances: Vec<_> = self
            .stream
            .sources
            .iter()
            .map(|s| GpuPropInstance {
                model: eo_props::Model::Tree as u32,
                pos: s.tree.at.map(|x| x as f32),
                scale: [1.; 3],
                variant: s.tree.seed & 255,
                ..GpuPropInstance::default()
            })
            .collect();
        let ids: Vec<_> = (0..instances.len() as u32).collect();
        let storage = |label, contents: &[u8]| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        let positions = storage("grove placements", bytemuck::cast_slice(&instances));
        let visible = self.voxel_tail.filter(|_| self.voxels()).and_then(|tail| {
            Self::buffer(d, "grove source ids and voxel packets", bytemuck::cast_slice(&ids),
                tail * 4, wgpu::BufferUsages::STORAGE)
        }).unwrap_or_else(|| {
            self.stream.library = None;
            storage("grove source ids", bytemuck::cast_slice(&ids))
        });
        let trace = self.sources.trace.as_ref().map(|bank| {
            traced::Gpu::new(d, types, bank.clone(), self.stream.epoch,
                [params, &positions, vertices, indices], materials, atlas, sampler)
        });
        let bytes = positions.size() + visible.size() + trace.as_ref().map_or(0, traced::Gpu::bytes);
        let (submit, jobs) = sync_channel(1);
        let (results, receive) = sync_channel(1);
        let n = self.stream.sources.len();
        let trace_bounds = if trace.is_some() {
            self.sources.sites.iter().map(super::owners::Site::bounds).collect()
        } else {
            Vec::new()
        };
        Runtime {
            trace_bounds,
            trace,
            data: bind(&positions, &visible),
            visible,
            bytes,
            completed: Arc::default(),
            worker: Mutex::new(Some(Worker {
                jobs,
                results,
                cook: GroveCook::with_ovate_blades(self.sources.ovate_blades),
            })),
            inner: Mutex::new(State {
                stream: self.stream,
                sources: self.sources,
                vertices: self.vertices,
                indices: self.indices,
                serial: 0,
                before: None,
                offered: 0,
                submit,
                receive,
                previous: vec![None; n],
                selected: vec![false; n],
                demand: vec![Demand::default(); n],
                draws: Vec::with_capacity(MAX_SLOTS),
                copies: 0,
                traffic: Traffic::default(),
                changes: 0,
                issued: [0; 4],
                worker_lost: false,
                blocker: Some("awaiting first view"),
                parked: false,
            }),
        }
    }
}

/// Owned by one existing prop tile worker. No device references, no blocking
/// receive, and at most one request between two ordinary tile decisions.
pub struct Worker {
    jobs: Receiver<Job>,
    results: SyncSender<Completion>,
    cook: GroveCook,
}

impl Worker {
    pub fn try_cook(&mut self) {
        if let Ok(job) = self.jobs.try_recv() {
            let _ = self.results.try_send(job.cook(&mut self.cook));
        }
    }
}

pub(crate) struct Runtime {
    pub(crate) trace: Option<traced::Gpu>,
    trace_bounds: Vec<super::owners::Bounds>,
    data: wgpu::BindGroup,
    visible: Buffer,
    pub bytes: u64,
    completed: Arc<AtomicU64>,
    worker: Mutex<Option<Worker>>,
    inner: Mutex<State>,
}

#[derive(Default)]
struct Traffic {
    payload_bytes: usize,
    payload_writes: usize,
    owner_bytes: usize,
    owner_writes: usize,
}

struct State {
    stream: Stream,
    sources: Sources,
    vertices: usize,
    indices: usize,
    serial: u64,
    // Only advance can recycle a slot. Its completion watermark may be lower
    // than the one visible to an observer after the submission has retired.
    before: Option<u64>,
    offered: usize,
    submit: SyncSender<Job>,
    receive: Receiver<Completion>,
    previous: Vec<Option<(Pair, bool, bool)>>,
    selected: Vec<bool>,
    demand: Vec<Demand>,
    draws: Vec<Draw>,
    copies: u64,
    traffic: Traffic,
    changes: u64,
    issued: [usize; 4],
    worker_lost: bool,
    blocker: Option<&'static str>,
    parked: bool,
}

struct Draw {
    pair: Pair,
    source: u32,
    first: u32,
    base: i32,
    count: u32,
    camera: bool,
    c0: bool,
    history: bool,
    voxel: Result<voxels::Span, &'static str>,
    /// An owner can be submitted many times across virtual pages. Remember
    /// each consumer once, only after its page test and actual draw.
    submitted: u8,
}

impl Draw {
    fn record(&mut self, consumer: Consumer) {
        self.submitted |= 1 << consumer as u8;
    }

    fn issued(&self, consumer: Consumer) -> bool {
        self.submitted & (1 << consumer as u8) != 0
    }
}

#[derive(Default)]
struct Coverage {
    requested: usize,
    owners: Vec<serde_json::Value>,
    camera: Vec<u32>,
    sun: Vec<u32>,
    pages: Vec<u32>,
    velocity: Vec<u32>,
    voxels: VoxelCoverage,
}

#[derive(Default)]
struct VoxelCoverage {
    pairs: Vec<serde_json::Value>,
    camera_sources: Vec<u32>,
    c0_sources: Vec<u32>,
    virtual_page_sources: Vec<u32>,
    velocity_sources: Vec<u32>,
    original_fallback_sources: Vec<u32>,
    triangle_fallback_sources: Vec<u32>,
    stale_rejections: Vec<u32>,
    reasons: BTreeMap<&'static str, usize>,
}

impl VoxelCoverage {
    fn report(&self) -> serde_json::Value {
        serde_json::json!({
            "pairs": self.pairs, "camera_sources": self.camera_sources, "c0_sources": self.c0_sources,
            "virtual_page_sources": self.virtual_page_sources, "velocity_sources": self.velocity_sources,
            "original_fallback_sources": self.original_fallback_sources,
            "triangle_fallback_sources": self.triangle_fallback_sources,
            "stale_rejections": self.stale_rejections, "reasons": self.reasons,
        })
    }

    fn record(&mut self, d: &Draw) {
        match d.voxel {
            Ok(v) => {
                self.pairs.push(serde_json::json!({
                    "source": d.source, "slot": d.pair.slot, "generation": d.pair.generation,
                    "camera": d.camera, "c0": d.c0, "history": d.history,
                    "pages": v.pages, "samples": v.samples,
                }));
                if d.issued(Consumer::Camera) { self.camera_sources.push(d.source); }
                if d.issued(Consumer::Sun) { self.c0_sources.push(d.source); }
                if d.issued(Consumer::Page) { self.virtual_page_sources.push(d.source); }
                if d.issued(Consumer::Velocity) { self.velocity_sources.push(d.source); }
            }
            Err(reason) => {
                self.triangle_fallback_sources.push(d.source);
                *self.reasons.entry(reason).or_default() += 1;
                if reason == voxels::STALE { self.stale_rejections.push(d.source); }
            }
        }
    }
}

impl Coverage {
    fn report(&self) -> serde_json::Value {
        serde_json::json!({
            "requested": self.requested, "original_fallback": self.requested - self.owners.len(),
            "pairs": self.owners, "camera_sources": self.camera, "c0_sources": self.sun,
            "virtual_page_sources": self.pages, "velocity_sources": self.velocity,
        })
    }
}

// Called only on inspection. The draw list is already ordered by source,
// and all per-owner lists together cover at most MAX_SLOTS distinct pairs.
fn coverage<'a>(
    sources: impl Iterator<Item = (&'static str, &'a Demand)>,
    draws: &[Draw],
    parked: bool,
) -> BTreeMap<&'static str, Coverage> {
    let mut by_species = BTreeMap::new();
    if parked {
        return by_species;
    }
    let mut active = draws.iter().peekable();
    for (id, (species, demand)) in sources.enumerate() {
        if demand.camera == 0 && demand.c0 == 0 {
            continue;
        }
        let group = by_species.entry(species).or_insert_with(Coverage::default);
        group.requested += 1;
        let Some(d) = active.next_if(|d| d.source as usize == id) else {
            group.voxels.original_fallback_sources.push(id as u32);
            continue;
        };
        group.voxels.record(d);
        group.owners.push(serde_json::json!({
            "source": d.source, "slot": d.pair.slot, "generation": d.pair.generation,
            "camera": d.camera, "c0": d.c0, "history": d.history,
        }));
        if d.issued(Consumer::Camera) { group.camera.push(d.source); }
        if d.issued(Consumer::Sun) { group.sun.push(d.source); }
        if d.issued(Consumer::Page) { group.pages.push(d.source); }
        if d.issued(Consumer::Velocity) { group.velocity.push(d.source); }
    }
    by_species
}

impl Runtime {
    pub(crate) fn take_worker(&self) -> Option<Worker> {
        self.worker.lock().unwrap().take()
    }

    pub(crate) fn update(
        &self,
        queue: &Queue,
        vertices: &Buffer,
        indices: &Buffer,
        camera: &Camera,
        look: &LookGpu,
        allowed: bool,
        (mut bytes, mut writes): (usize, usize),
        view: Option<(traced::View<'_>, traced::Pose)>,
    ) -> (bool, bool) {
        // Scene -> runtime -> trace. Never try the reverse order or make a
        // handoff depend on which thread happens to acquire a mutex first.
        let compatible = self.trace.is_some() == view.is_some();
        let snapshot = self.trace.as_ref().zip(view)
            .filter(|_| allowed && self.trace_bounds.iter().any(|b| b.contains(camera.eye)))
            .and_then(|(gpu, (view, pose))| gpu.snapshot(view, pose));
        let mut state = self.inner.lock().unwrap();
        state.parked = false;
        state.serial += 1;
        let observe = traced::observation::requested();
        if observe {
            state.before = None;
            state.offered = 0;
        }
        state.issued.fill(0);
        state.traffic = Traffic::default();
        match state.receive.try_recv() {
            Ok(done) => {
                state.stream.accept(done);
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => state.worker_lost = true,
            _ => {}
        }

        // A staggered or frozen C0 cannot own a new pair. Do not start any
        // handoff in that mode. Night without a sun pass needs only the eye.
        let c0 = look.shadows_on();
        let paired = !c0
            || (look.options.stable_car_shadows
                && crate::look::one_cascade().is_none()
                && look.encoded_shadow_mask() & 1 != 0);
        state.blocker = if !allowed {
            Some("props disabled or empty")
        } else if !compatible {
            Some("ray scene and grove owners differ")
        } else if self.trace.is_some() && snapshot.is_none() {
            Some("outside the grove trace bounds or missing a current ray snapshot")
        } else if state.worker_lost {
            Some("grove worker unavailable")
        } else if !paired {
            Some("near shadow cascade is unpaired")
        } else if !super::enabled() {
            Some("grove handoff disabled")
        } else if crate::lab::toggle_u32("rest_meas", 0) & 2 != 0 {
            Some("measurement excludes grove handoff")
        } else {
            None
        };
        let ready = state.blocker.is_none();
        state.demand.fill(Demand::default());
        if ready {
            let rules = &eo_landmarks::LandmarksJs::get().rules;
            let view = View {
                camera,
                enter: (rules.near_m - rules.hysteresis_m) as f32 - 0.01,
                planes: frustum_planes(camera.view_proj()).map(|p| p.to_array()),
                c0: c0.then(|| cascade_planes_from_vp(&look.shadow_cascade_vps()[0])),
                focal: (GAME_FOV_Y_DEG * 0.5).to_radians().tan() * look.drs_active_size().1 as f32
                    / (1080. * (camera.fov_y_deg * 0.5).to_radians().tan()),
            };
            let State {
                sources, demand, ..
            } = &mut *state;
            let mut start = 0;
            for site in &sources.sites {
                site.demand(&view, &mut demand[start..]);
                start += site.plants.len();
            }
        }

        if state.draws.is_empty()
            && state.stream.pending.is_none()
            && !state.demand.iter().any(|d| d.camera != 0 || d.c0 != 0)
        {
            if let Some(trace) = &self.trace {
                trace.idle(state.serial);
            }
            return (false, false);
        }
        // Use only the remaining population geometry budget. Owner rows
        // have a separate fixed reservation so rollback can never stall.
        let serial = state.serial;
        let done = self.completed.load(Ordering::Acquire);
        if observe { state.before = Some(done); }
        let vbase = state.vertices * 32;
        let ibase = state.indices * 4;
        let (available_bytes, available_writes) = (bytes, writes);
        let State { stream, demand, .. } = &mut *state;
        let mut frame = stream.advance(serial, done, demand, &mut bytes, &mut writes, |span| {
            let (destination, start, data) = match span {
                CopySpan::Vertices { offset, bytes } => (vertices, vbase + offset, bytes),
                CopySpan::Indices { offset, bytes } => (indices, ibase + offset, bytes),
            };
            if (start + data.len()) as u64 > destination.size() {
                return false;
            }
            queue.write_buffer(destination, start as u64, data);
            true
        });
        let offered = observe.then(|| frame.pairs.iter().flatten().count());
        if let Some(trace) = &self.trace {
            trace.admit(snapshot, demand, &mut frame.pairs, serial);
        }
        if let Some(n) = offered { state.offered = n; }
        if let Some(job) = frame.job.take() {
            match state.submit.try_send(job) {
                Err(std::sync::mpsc::TrySendError::Full(j)) => {
                    state.stream.accept(j.decline());
                }
                Err(std::sync::mpsc::TrySendError::Disconnected(j)) => {
                    state.worker_lost = true;
                    state.stream.accept(j.decline());
                }
                Ok(()) => {}
            }
        }
        let State {
            stream,
            sources,
            selected,
            traffic,
            previous,
            draws,
            demand,
            ..
        } = &mut *state;
        draws.clear();
        selected.fill(false);
        let mut camera_on = false;
        let mut c0_on = false;
        let mut changed = false;
        for (i, d) in demand.iter().enumerate() {
            let Some((_, pair)) = stream.replacement(&frame, i, ready, paired) else {
                previous[i] = None;
                continue;
            };
            let camera = d.camera != 0;
            let sun = d.c0 != 0;
            let voxel = stream.upload_voxels(i, pair, &mut bytes, &mut writes, |offset, data| {
                if (offset + data.len()) as u64 > self.visible.size() { return false; }
                queue.write_buffer(&self.visible, offset as u64, data);
                true
            });
            let owner = (pair, voxel.is_ok(), camera);
            // Refresh cached virtual pages when a complete packet replaces a
            // paired triangle owner, even if both landmark masks stay down.
            changed |= previous[i].is_some_and(|(p, was_voxel, _)|
                (p, was_voxel) != (pair, voxel.is_ok()));
            selected[i] = true;
            camera_on |= camera;
            c0_on |= sun;
            draws.push(Draw {
                pair,
                source: i as u32,
                first: (ibase / 4 + pair.slot * INDICES) as u32,
                base: (vbase / 32 + pair.slot * VERTICES) as i32,
                count: pair.indices,
                camera,
                c0: sun,
                history: previous[i] == Some((pair, voxel.is_ok(), true)),
                voxel,
                submitted: 0,
            });
            previous[i] = Some(owner);
        }
        traffic.payload_bytes = available_bytes - bytes;
        traffic.payload_writes = available_writes - writes;
        let mut start = 0;
        let masks = &sources.objects;
        for site in &mut sources.sites {
            changed |= site.publish(&selected[start..], |index, rows| {
                let offset = index * size_of::<GpuObject>();
                traffic.owner_bytes += std::mem::size_of_val(rows);
                traffic.owner_writes += 1;
                queue.write_buffer(masks, offset as u64, bytemuck::cast_slice(rows));
            });
            start += site.plants.len();
        }
        debug_assert!(traffic.owner_bytes <= 2 * selected.len() * size_of::<GpuObject>());
        debug_assert!(traffic.owner_writes <= 2 * sources.sites.len());
        state.copies += (available_bytes - bytes) as u64;
        if changed {
            state.changes += 1;
            if let Some(maps) = &look.virtual_maps {
                maps.source_changed();
            }
        }
        (camera_on, c0_on)
    }

    pub(crate) fn park(&self) {
        let mut state = self.inner.lock().unwrap();
        if state.parked { return; }
        state.parked = true;
        // A regional view breaks camera continuity even if the same slots
        // survive our return. Keep residency but seed new motion history.
        state.previous.fill(None);
        state.issued.fill(0);
        if let Some(trace) = &self.trace { trace.park(); }
    }

    pub(crate) fn local_data(&self) -> &wgpu::BindGroup {
        &self.data
    }

    // Same publication and retirement as camera and C0. A cold or parked
    // frame cannot offer the previous frame's arena addresses.
    pub(crate) fn local_draws(&self, mut add: impl FnMut([u32; 2], u32, u32, i32, u32)) {
        let state = self.inner.lock().unwrap();
        if state.parked || state.draws.is_empty() {
            return;
        }
        let mut sites = state.sources.sites.iter();
        let mut site = sites.next().unwrap();
        let mut start = 0;
        // Draws are emitted in increasing source order, independent of slot.
        for d in &state.draws {
            let i = d.source as usize;
            while i >= start + site.plants.len() {
                start += site.plants.len();
                site = sites.next().unwrap();
            }
            add(site.owner_rows(i - start), d.source, d.first, d.base, d.count);
        }
    }

    pub(crate) fn trace_frame(&self, pool: &Buffer) -> Option<traced::Plan<'_>> {
        let trace = self.trace.as_ref()?;
        let state = self.inner.lock().unwrap();
        trace.plan(pool, state.serial, state.draws.iter().map(|d| {
            (d.source, d.pair, d.base as u32, d.first)
        }))
    }

    // The callback belongs to the encoder that actually reads these pages,
    // even when the queue held several uploads before the first draw.
    pub(crate) fn retire(&self, enc: &mut wgpu::CommandEncoder) {
        let state = self.inner.lock().unwrap();
        if state.draws.is_empty()
            && !state
                .stream
                .slots
                .iter()
                .any(|s| s.last > self.completed.load(Ordering::Relaxed))
        {
            return;
        }
        let serial = state.serial;
        let done = self.completed.clone();
        enc.on_submitted_work_done(move || {
            done.fetch_max(serial, Ordering::Release);
        });
    }

    pub(crate) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        consumer: Consumer,
        ordinary: &wgpu::BindGroup,
        page: Option<&crate::props_page_cull::PageTest>,
    ) -> (u32, u32) {
        let mut state = self.inner.lock().unwrap();
        if state.parked { return (0, 0); }
        let (mut issued, mut left_out) = (0, 0);
        let State { stream, draws, .. } = &mut *state;
        for draw in draws {
            let active = match consumer {
                Consumer::Camera => draw.camera,
                Consumer::Velocity => draw.camera && draw.history,
                Consumer::Sun | Consumer::Page => draw.c0,
            };
            if !active {
                continue;
            }
            // (`--posed-page-cull`) no vertex of this plant can lie on the page
            if let Some(test) = page
                && !test.meets(draw.voxel.map_or(draw.pair.reach, |v| v.reach), stream.sources[draw.source as usize].tree.at.map(|x| x as f32))
            {
                left_out += 1;
                continue;
            }
            if issued == 0 {
                pass.set_bind_group(2, &self.data, &[]);
            }
            if let Ok(voxel) = draw.voxel {
                pass.draw(0..6, voxel.first..voxel.first + voxel.samples);
            } else {
                pass.draw_indexed(
                    draw.first..draw.first + draw.count,
                    draw.base,
                    draw.source..draw.source + 1,
                );
            }
            draw.record(consumer);
            issued += 1;
        }
        if issued != 0 {
            pass.set_bind_group(2, ordinary, &[]);
        }
        state.issued[consumer as usize] += issued;
        (issued as u32, left_out)
    }

    // Called only by the offscreen presentation observer, under the scene lock.
    // Inspect the CPU mirror of the two descriptor words actually queued, not
    // just the requested handoff. Keep cold demand and retiring residents too.
    pub(crate) fn observe_owners(&self) -> Option<traced::observation::Raster> {
        use traced::observation::{Plant, Raster};
        let state = self.inner.lock().unwrap();
        let stream = &state.stream;
        // Fail closed on a future larger pack. No unbounded scene traversal,
        // or truncation that could silently lose a requested fallback.
        if state.parked || state.serial == 0 || stream.sources.len() > 512
            || state.draws.len() > MAX_SLOTS || stream.slots.len() > MAX_SLOTS
        {
            return None;
        }
        let mut plants = Vec::new();
        let mut draws = state.draws.iter().peekable();
        let mut i = 0;
        for site in &state.sources.sites {
            for j in 0..site.plants.len() {
                let source = stream.sources.get(i)?;
                let slot = stream.table.slots()[i];
                let d = state.demand[i];
                let demand = [d.camera != 0, d.c0 != 0];
                let replaced = site.replaced(j)?;
                let draw = draws.next_if(|draw| draw.source as usize == i);
                if draw.is_some() || demand != [false; 2] || replaced != [false; 2]
                    || slot != super::MISSING || state.selected[i]
                {
                    if plants.len() >= MAX_SLOTS * 3 { return None; }
                    let resident = (slot != super::MISSING).then_some(slot as usize);
                    let pair = draw.map(|v| v.pair);
                    let selected = pair.is_some();
                    let matches = selected == state.selected[i] && replaced == [selected; 2]
                        && draw.is_none_or(|v| {
                            let p = v.pair;
                            demand != [false; 2] && [v.camera, v.c0] == demand
                                && resident == Some(p.slot) && stream.slots.get(p.slot)
                                    .is_some_and(|s| s.ready == Some(p) && s.last == state.serial)
                                && v.first as usize == state.indices + p.slot * INDICES
                                && v.base as usize == state.vertices + p.slot * VERTICES
                                && v.count == p.indices
                        });
                    plants.push(Plant {
                        source: i, site: source.site, ordinal: source.ordinal, seed: source.tree.seed,
                        rows: site.owner_rows(j), demand, replaced, resident, pair, matches,
                        range: draw.map(|v| [v.base as u32, v.first]),
                        history: draw.is_some_and(|v| v.history),
                    });
                }
                i += 1;
            }
        }
        if i != stream.sources.len() || draws.next().is_some() { return None; }
        Some(Raster {
            epoch: stream.epoch, serial: state.serial, issued: state.issued,
            completed: self.completed.load(Ordering::Acquire),
            before: state.before, offered: state.offered, plants,
            slots: stream.slots.iter().map(|s| (s.ready.map(|p| p.generation), s.last)).collect(),
        })
    }

    pub(crate) fn diagnostics(&self) -> serde_json::Value {
        let state = self.inner.lock().unwrap();
        let stream = &state.stream;
        let [camera, sun, pages, velocity] = state.issued;
        let species = coverage(
            stream.sources.iter().map(|s| s.tree.species.name).zip(&state.demand),
            &state.draws,
            state.parked,
        );
        let requested: usize = species.values().map(|c| c.requested).sum();
        let empty = Coverage::default();
        let blades = species.get(eo_landmarks::grove::UNDERSTORY.name)
            .filter(|_| state.sources.ovate_blades)
            .unwrap_or(&empty);
        let reports: BTreeMap<_, _> = species.iter().map(|(&name, c)| (name, c.report())).collect();
        let voxel_species: BTreeMap<_, _> = species.iter().map(|(&name, c)| (name, c.voxels.report())).collect();
        let count = |list: fn(&VoxelCoverage) -> &Vec<u32>| species.values()
            .map(|v| list(&v.voxels).len()).sum::<usize>();
        let mut prepared = 0usize;
        let mut samples = 0usize;
        let mut rejection = None;
        if !state.parked && stream.library.is_some() {
            for d in &state.draws {
                match stream.assembly(d.source as usize, d.pair) {
                    Ok(source) => {
                        prepared += 1;
                        samples += source.samples;
                        if let Err(reason) = d.voxel { rejection = Some(reason); }
                    }
                    Err(reason) => rejection = Some(reason),
                }
            }
        }
        let fallback = if !super::voxels_requested() {
            Some("grove voxels disabled")
        } else if state.parked {
            Some("city parked")
        } else if stream.library.is_none() {
            Some("grove identity range unavailable")
        } else {
            state.blocker.or(rejection).or_else(|| {
                if prepared == 0 { Some("no complete grove assembly in this view") }
                else if requested > state.draws.len() { Some("original grove ranges still active") }
                else { None }
            })
        };
        serde_json::json!({
            "species": reports,
            "voxels": {
                "requested": super::voxels_requested(), "prepared": prepared, "samples": samples,
                "camera_draws": count(|v| &v.camera_sources),
                "c0_draws": count(|v| &v.c0_sources),
                "virtual_page_draws": count(|v| &v.virtual_page_sources),
                "velocity_draws": count(|v| &v.velocity_sources),
                "triangle_fallback": count(|v| &v.triangle_fallback_sources),
                "original_fallback": count(|v| &v.original_fallback_sources),
                "stale_rejections": count(|v| &v.stale_rejections),
                "species": voxel_species, "fallback": fallback,
            },
            "handoff_blocker": if state.parked { Some("city parked") } else { state.blocker },
            "ovate_blades": state.sources.ovate_blades,
            "ovate_camera_sources": blades.camera,
            "ovate_c0_sources": blades.sun,
            "ovate_page_sources": blades.pages,
            "sources": stream.sources.len(), "serial": state.serial,
            "completed_serial": self.completed.load(Ordering::Acquire),
            "slots": stream.slots.len(), "geometry_bytes": stream.slots.len() * SLOT_BYTES,
            "camera_draws": camera, "c0_draws": sun, "virtual_page_draws": pages, "velocity_draws": velocity,
            "requested": if state.parked { 0 } else { requested },
            "original_fallback": if state.parked { 0 } else { requested - state.draws.len() },
            "resident": stream.slots.iter().filter(|s| s.ready.is_some()).count(),
            "parked": state.parked,
            "active_pairs": if state.parked { 0 } else { state.draws.len() },
            "rays": self.trace.as_ref().map(|g| g.report(state.serial)),
            "pending": stream.pending.is_some(), "worker_lost": state.worker_lost,
            "failed_cooks": stream.failed.iter().filter(|f| **f).count(),
            "handoff_frames": state.changes, "uploaded_bytes": state.copies,
            "uploads": {
                "geometry_bytes": state.traffic.payload_bytes,
                "geometry_writes": state.traffic.payload_writes,
                "descriptor_bytes": state.traffic.owner_bytes,
                "descriptor_writes": state.traffic.owner_writes,
                "descriptor_budget_bytes": 2 * state.selected.len() * size_of::<GpuObject>(),
                "descriptor_budget_writes": 2 * state.sources.sites.len(),
            },
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Consumer {
    Camera,
    Sun,
    Page,
    Velocity,
}

#[test]
fn nanite_foliage_grove_species_track_actual_replays_and_generation() {
    use eo_landmarks::grove::{TEA_TREE, UNDERSTORY};
    let mut draws = [1, 2].map(|source| Draw {
        pair: Pair {
            slot: source as usize,
            generation: 7,
            indices: 3,
            vertices: 3,
            wood_vertices: 1,
            reach: None,
        },
        source,
        first: 0,
        base: 0,
        count: 3,
        camera: true,
        c0: true,
        history: source == 2,
        voxel: Err("fixture triangles"),
        submitted: 0,
    });
    let names = [TEA_TREE.name, TEA_TREE.name, UNDERSTORY.name];
    let demand = [Demand { camera: 1, c0: 2 }; 3];
    let read = |draws: &[Draw], parked| coverage(names.into_iter().zip(&demand), draws, parked);
    for draw in &mut draws {
        draw.record(Consumer::Camera);
        draw.record(Consumer::Sun);
    }
    draws[0].record(Consumer::Page);
    draws[0].record(Consumer::Page);
    draws[1].record(Consumer::Velocity);
    let current = read(&draws, false);
    let tea = current[TEA_TREE.name].report();
    assert_eq!(tea["requested"], 2);
    assert_eq!(tea["original_fallback"], 1);
    assert_eq!(tea["pairs"][0]["generation"], 7);
    assert_eq!(tea["virtual_page_sources"], serde_json::json!([1]));
    assert!(current[TEA_TREE.name].velocity.is_empty());
    assert_eq!(current[UNDERSTORY.name].sun, [2]);
    assert!(current[UNDERSTORY.name].pages.is_empty());
    assert_eq!(current[UNDERSTORY.name].velocity, [2]);
    assert!(read(&draws, true).is_empty());
    let cold = read(&[], false);
    assert_eq!(cold[TEA_TREE.name].report()["original_fallback"], 2);
    assert!(cold[UNDERSTORY.name].camera.is_empty());

    draws[0].voxel = Err(voxels::STALE);
    draws[1].voxel = Ok(voxels::Span { first: voxels::TAG, samples: 124, pages: 1, reach: None });
    let mixed = read(&draws, false);
    let tea = &mixed[TEA_TREE.name].voxels;
    assert_eq!(tea.stale_rejections, [1]);
    assert_eq!(tea.original_fallback_sources, [0]);
    assert_eq!(tea.triangle_fallback_sources, [1]);
    assert!(tea.camera_sources.is_empty() && tea.virtual_page_sources.is_empty());
    let shrub = &mixed[UNDERSTORY.name].voxels;
    assert_eq!(shrub.camera_sources, [2]);
    assert_eq!(shrub.c0_sources, [2]);
    assert_eq!(shrub.velocity_sources, [2]);
    assert_eq!(shrub.report()["pairs"][0]["samples"], 124);
    assert!(shrub.triangle_fallback_sources.is_empty());
}
