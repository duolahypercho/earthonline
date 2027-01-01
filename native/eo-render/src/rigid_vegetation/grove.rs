//! CPU side of the optional grove handoff. The owning scene supplies the
//! current near-group decision and the union of camera and C0 requests.
//! There is no geometry store here. Each physical slot addresses two
//! reserved tails in the existing prop buffers. Only one cook can be pending.
//! An empty result always leaves the complete landmark batch in charge.
use crate::cluster_geometry::{MISSING, Residency, nanite_pages::streaming::Streaming};
use eo_landmarks::grove::LowSource;
use eo_props::survey_models::GroveCook;
pub use pack::Materials;
use pack::Packed;
mod assembly;
mod owners;
mod pack;
mod runtime;
mod voxels;
pub(crate) use assembly::PITCH_M as VOXEL_PITCH_M;
pub(crate) use voxels::TAG as VOXEL_TAG;
pub(crate) use owners::{Site, Sources};
pub use runtime::Worker;
pub(crate) use runtime::{Arena, Consumer, MAX_SLOTS, Runtime};
#[cfg(test)]
mod tests;

static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Launch-only. Original object splits and prop buffer capacities must agree.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, std::sync::atomic::Ordering::Relaxed);
}

static VOXELS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Opt-in at launch. A grove must already have its ordinary paired arena.
pub fn set_voxels(on: bool) {
    VOXELS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn voxels_requested() -> bool {
    VOXELS.load(std::sync::atomic::Ordering::Relaxed)
}

static TRANSMISSION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Launch only. The opaque shader specializes on the admitted material IDs.
pub fn set_transmission(on: bool) {
    TRANSMISSION.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn transmission_requested() -> bool {
    TRANSMISSION.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn enabled() -> bool {
    ENABLED.load(std::sync::atomic::Ordering::Relaxed)
        && super::foliage_enabled()
        && eo_landmarks::grove::grove_trees_on()
}

// A near landmark has no far range. Its separate far draw stays untouched.
// The unused first-index word stores the ownership of these two near parts.
const ORIGINAL: u32 = 1;
const REPLACED: u32 = 2;

/// These near owners already have a page stream. Static cluster cooks must
/// leave them in the ordinary landmark cull so a pair can stand down together.
pub fn is_source(o: &crate::scene::GpuObject) -> bool {
    o.lod_role == crate::scene::LOD_LANDMARK_NEAR
        && o.object_kind() == crate::scene::ObjectKind::Landmark as u32
        && matches!(o.far_first_index, ORIGINAL | REPLACED)
        && o.far_index_count == 0
}

const UNIT: usize = 16384;
// The largest measured attached tea fit is 27,325 vertices and 85,584 indices.
const VERTICES: usize = 54 * UNIT / 32;
const INDICES: usize = 21 * UNIT / 4;
const MAX_COPY: usize = 24 * UNIT;
pub const SLOT_BYTES: usize = VERTICES * 32 + INDICES * 4;
pub const VERTEX_BYTES: usize = VERTICES * 32;

#[derive(Clone, Copy, Default)]
pub struct Demand {
    /// Zero for far, rollback or failed view/material/pose admission.
    /// Nonzero priorities are for the same source in the same frame.
    pub camera: u16,
    pub c0: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    pub slot: usize,
    pub generation: u64,
    pub indices: u32,
    pub vertices: u32,
    pub wood_vertices: u32,
    /// (`--posed-page-cull`) what a sun page tests; None: drawn into every page.
    pub(crate) reach: Option<crate::props_page_cull::DrawBox>,
}

#[derive(Default)]
struct Slot {
    /// Last submission reading or writing this slot, including partial writes.
    last: u64,
    ready: Option<Pair>,
    assembly: Option<Result<assembly::Source, String>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ticket {
    source: usize,
    slot: usize,
    generation: u64,
    epoch: u64,
}

/// Submit every issued job exactly once, even if the source leaves the view.
#[must_use]
pub struct Job {
    ticket: Ticket,
    source: LowSource,
    materials: Materials,
    library: Option<std::sync::Arc<assembly::Library>>,
}
pub struct Completion {
    ticket: Ticket,
    source: LowSource,
    mesh: Option<Packed>,
    retry: bool,
}

impl Job {
    /// Release a worker reservation if the queue cannot accept it.
    pub fn decline(self) -> Completion {
        Completion {
            ticket: self.ticket,
            source: self.source,
            mesh: None,
            retry: true,
        }
    }

    /// Run on the existing cook worker. The render thread never loads assets.
    pub fn cook(self, worker: &mut GroveCook) -> Completion {
        let mut mesh = worker
            .cook(&self.source.tree)
            .ok()
            .and_then(|fit| Packed::new(fit, self.materials));
        if let (Some(library), Some(packed)) = (self.library, mesh.as_mut()) {
            // Sampling failure affects only the coarse cut, never its parent.
            packed.assembly = Some(
                library
                    .cook(self.ticket.source, &self.source, packed)
                    .map(|mut source| {
                        source.packet = Some(voxels::Packet::pack(self.ticket, &source, packed));
                        source
                    })
                    .map_err(|e| format!("{e:#}")),
            );
        }
        Completion {
            ticket: self.ticket,
            source: self.source,
            mesh,
            retry: false,
        }
    }
}

struct Pending {
    ticket: Ticket,
    mesh: Option<Packed>,
    written: usize,
}

/// One queue-ordered copy, in bytes relative to the matching reserved tail.
pub enum CopySpan<'a> {
    Vertices { offset: usize, bytes: &'a [u8] },
    Indices { offset: usize, bytes: &'a [u8] },
}

pub struct Frame {
    /// Apply each Some as a single edit to both original spans and both
    /// consumers. None retains the original trunk, crown, and their caster.
    /// No previous frame's selection may be reused.
    pairs: Vec<Option<Pair>>,
    serial: u64,
    epoch: u64,
    pub job: Option<Job>,
}

pub struct Stream {
    sources: Vec<LowSource>,
    materials: Materials,
    table: Residency,
    plan: Streaming,
    library: Option<std::sync::Arc<assembly::Library>>,
    slots: Vec<Slot>,
    failed: Vec<bool>,
    pending: Option<Pending>,
    worker: Option<Ticket>,
    serial: u64,
    epoch: u64,
}

impl Stream {
    /// A new scene or material table must use a fresh epoch. The previous
    /// tails must have retired before reuse. Charge one fill and one retirement
    /// against the physical slot count. The caller checks both binding limits.
    pub fn new(
        sources: Vec<LowSource>,
        materials: Materials,
        slots: usize,
        epoch: u64,
    ) -> Option<Self> {
        let n = sources.len();
        if n == 0 || slots < 3 || slots.checked_mul(SLOT_BYTES)? > isize::MAX as usize {
            return None;
        }
        let mut keys = std::collections::HashSet::new();
        if !sources.iter().all(|s| keys.insert((s.site, s.ordinal))) {
            return None;
        }
        let plan = Streaming::new(n, [])?;
        Some(Self {
            sources,
            materials,
            table: Residency::new(n, slots),
            library: None,
            plan,
            slots: (0..slots.min(n + 2)).map(|_| Slot::default()).collect(),
            failed: vec![false; n],
            worker: None,
            pending: None,
            serial: 0,
            epoch,
        })
    }

    fn prepare_assemblies(&mut self, first: u32, material_count: usize) -> Option<u32> {
        let library = assembly::Library::new(&self.sources, self.materials, first, material_count)?;
        let next = library.next;
        self.library = Some(std::sync::Arc::new(library));
        Some(next)
    }

    fn assembly(&self, index: usize, pair: Pair) -> Result<&assembly::Source, &str> {
        let slot = self.slots.get(pair.slot).ok_or("invalid grove slot")?;
        if self.table.slots().get(index).copied() != Some(pair.slot as u32)
            || slot.ready != Some(pair)
        {
            return Err("retired grove assembly");
        }
        slot.assembly
            .as_ref()
            .ok_or("no grove voxel source")?
            .as_ref()
            .map_err(String::as_str)
    }

    /// Resolve both near index spans together, immediately before submission.
    /// The consumer supplies independent current camera and sun acceptance
    /// (including a valid physical cull), after pose and page validation.
    /// On None the unchanged original ranges remain authoritative.
    pub fn replacement(
        &self,
        frame: &Frame,
        index: usize,
        camera_ready: bool,
        c0_ready: bool,
    ) -> Option<(&LowSource, Pair)> {
        if !camera_ready || !c0_ready || frame.epoch != self.epoch || frame.serial != self.serial {
            return None;
        }
        let pair = (*frame.pairs.get(index)?)?;
        if self.table.slots()[index] as usize != pair.slot
            || self.slots[pair.slot].ready != Some(pair)
        {
            return None;
        }
        Some((&self.sources[index], pair))
    }

    pub fn sources(&self) -> &[LowSource] {
        &self.sources
    }

    /// Ignore a cancelled worker result, including a completion from a
    /// prior scene with matching ordinals. Failed cooks stay on the parent.
    pub fn accept(&mut self, result: Completion) -> bool {
        if self.worker != Some(result.ticket) {
            return false;
        }
        self.worker = None;
        let Some(p) = self.pending.as_mut() else {
            return false;
        };
        if result.ticket != p.ticket || p.mesh.is_some() {
            return false;
        }
        let i = p.ticket.source;
        let s = &self.sources[i];
        let r = result.source;
        if (
            s.site,
            s.ordinal,
            s.tree.seed,
            s.tree.at,
            s.tree.height,
            s.tree.radius,
            s.tree.species.name,
        ) != (
            r.site,
            r.ordinal,
            r.tree.seed,
            r.tree.at,
            r.tree.height,
            r.tree.radius,
            r.tree.species.name,
        ) {
            self.cancel();
            return false;
        }
        if result.mesh.is_none() {
            self.failed[i] = !result.retry;
            self.cancel();
        } else {
            p.mesh = result.mesh;
        }
        true
    }

    fn cancel(&mut self) {
        if let Some(p) = self.pending.take() {
            let i = p.ticket.source;
            self.table.invalidate(i..i + 1);
        }
    }

    /// Residual bytes and writes come from the population upload budget
    /// after descriptor reservations. A true callback means ordered on the
    /// same queue before this serial's consumers. Return false to roll back.
    pub fn advance(
        &mut self,
        serial: u64,
        completed: u64,
        demand: &[Demand],
        bytes: &mut usize,
        writes: &mut usize,
        mut copy: impl FnMut(CopySpan<'_>) -> bool,
    ) -> Frame {
        let n = self.sources.len();
        let mut frame = Frame {
            pairs: vec![None; n],
            serial,
            epoch: self.epoch,
            job: None,
        };
        if serial <= self.serial || completed >= serial || demand.len() != n {
            return frame;
        }
        self.serial = serial;
        let mut priority: Vec<_> = demand
            .iter()
            .enumerate()
            .map(|(i, d)| {
                if self.failed[i] {
                    0
                } else {
                    u32::from(d.camera.max(d.c0))
                }
            })
            .collect();
        let mut selected: Vec<_> = (0..n).filter(|&i| priority[i] > 0).collect();
        selected.sort_unstable_by_key(|&i| {
            (
                std::cmp::Reverse(priority[i]),
                self.table.slots()[i] == MISSING,
                i,
            )
        });
        selected.truncate(self.slots.len() - 2);
        if self
            .pending
            .as_ref()
            .is_some_and(|p| !selected.contains(&p.ticket.source))
        {
            self.cancel();
        }
        let mut requests: Vec<u32> = selected.iter().map(|&i| i as u32).collect();
        // In-flight sources must stay pinned even after leaving both views.
        for (i, &slot) in self.table.slots().iter().enumerate() {
            if slot != MISSING && self.slots[slot as usize].last > completed {
                priority[i] = priority[i].max(1);
                requests.push(i as u32);
            }
        }
        // A cancelled partial upload is no longer in the table. Do not
        // schedule another fill until that unowned range has retired.
        let waiting = self
            .slots
            .iter()
            .any(|s| s.ready.is_none() && s.last > completed);
        let budget = usize::from(
            !waiting
                && self.pending.is_none()
                && self.worker.is_none()
                && *writes > 0
                && *bytes >= 4,
        );
        for upload in self
            .plan
            .update(&mut self.table, &requests, &priority, budget)
        {
            let source = upload.page as usize;
            let slot = upload.slot as usize;
            let ticket = Ticket {
                source,
                slot,
                generation: serial,
                epoch: self.epoch,
            };
            self.slots[slot].ready = None;
            self.slots[slot].assembly = None;
            self.pending = Some(Pending {
                ticket,
                mesh: None,
                written: 0,
            });
            self.worker = Some(ticket);
            frame.job = Some(Job {
                ticket,
                source: self.sources[source].clone(),
                materials: self.materials,
                library: self.library.clone(),
            });
        }
        self.transfer(serial, bytes, writes, &mut copy);
        for i in selected {
            let slot = self.table.slots()[i];
            if slot == MISSING {
                continue;
            }
            let physical = &mut self.slots[slot as usize];
            if let Some(pair) = physical.ready {
                physical.last = serial;
                frame.pairs[i] = Some(pair);
            }
        }
        frame
    }
    fn transfer(
        &mut self,
        serial: u64,
        bytes: &mut usize,
        writes: &mut usize,
        copy: &mut impl FnMut(CopySpan<'_>) -> bool,
    ) {
        if let Some(p) = self.pending.as_mut()
            && let Some(m) = &mut p.mesh
        {
            let slot = p.ticket.slot;
            let v = bytemuck::cast_slice::<_, u8>(&m.vertices);
            let ix = bytemuck::cast_slice::<_, u8>(&m.indices);
            let mut left = MAX_COPY.min(*bytes) / 4 * 4;
            while p.written < v.len() + ix.len() && left > 0 && *writes > 0 {
                let (buf, at, is_v) = if p.written < v.len() {
                    (v, p.written, true)
                } else {
                    (ix, p.written - v.len(), false)
                };
                let len = left.min(buf.len() - at);
                let data = &buf[at..at + len];
                let span = if is_v {
                    CopySpan::Vertices {
                        offset: slot * VERTEX_BYTES + at,
                        bytes: data,
                    }
                } else {
                    CopySpan::Indices {
                        offset: slot * INDICES * 4 + at,
                        bytes: data,
                    }
                };
                if !copy(span) {
                    self.cancel();
                    return;
                }
                self.slots[slot].last = serial;
                p.written += len;
                left -= len;
                *bytes -= len;
                *writes -= 1;
            }
            if p.written == v.len() + ix.len() {
                self.slots[slot].assembly = m.assembly.take();
                self.slots[slot].ready = Some(Pair {
                    slot,
                    generation: p.ticket.generation,
                    indices: m.indices.len() as u32,
                    vertices: m.vertices.len() as u32,
                    wood_vertices: m.wood_vertices,
                    reach: crate::props_page_cull::asked()
                        .then(|| crate::props_page_cull::DrawBox::of(&m.vertices))
                        .flatten(),
                });
                self.pending = None;
            }
        }
    }
}
