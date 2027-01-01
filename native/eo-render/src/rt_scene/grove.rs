//! Ray ownership for paired grove ranges. Real open blade triangles already
//! have gaps. Keep them opaque in the BLAS and carry the exact blade
//! vertex tag, leaving the lacy proxy path and shadow-only card twins alone.
pub(crate) mod observation;
#[cfg(test)]
mod tests;

use super::{
    DYN_GEO_BASE_W, DYN_GEO_WORDS, DYN_IDX_BASE_W, DYN_INST_WORDS, DYN_VERT_BASE_W, RT_DYN_BIT,
    RT_DYN_KIND_PROP, RT_DYN_PART_OPAQUE, RT_DYN_VTAG_BLADE, RT_DYN_VTAG_GROVE_WOOD, RT_LEAF_BIT,
    RT_MASK_SCENE, RtKey, RtScene,
};
use crate::{
    props::{F_WEATHER_WIND, F_WIND},
    rigid_vegetation::grove::{Demand, MAX_SLOTS, Pair},
    scene::GpuObject,
};
use std::{cmp::Reverse, collections::HashSet, sync::Mutex};
use wgpu::{Blas, Buffer, Device};

pub(crate) type View<'a> = (&'a RtScene, Option<&'a crate::agents::AgentsGpu>, glam::Vec3);
const LIVE: usize = MAX_SLOTS - 2;
const VERTEX: usize = 5;
const RECORD: usize = DYN_INST_WORDS + DYN_GEO_WORDS;
const _: () = assert!(RECORD == 16 && DYN_INST_WORDS == 12 && DYN_GEO_WORDS == 4);
const JOB_BYTES: usize = 48;
type Job = [u32; JOB_BYTES / 4];
pub(crate) type Pose = [u32; 6];

#[derive(Clone, Copy)]
pub(super) struct Layout {
    prefix: usize,
    metadata: usize,
    data: usize,
    end: usize,
    triangles: u64,
}

impl Layout {
    // Only the selected set is expanded for tracing. Metadata words at
    // either end of the prefix stay reserved, including every skin and fig.
    pub(super) fn new(bytes: u64, limit: u64, budget: u64) -> Option<Self> {
        let prefix = usize::try_from(bytes / 4).ok()?;
        let metadata = prefix.checked_next_multiple_of(DYN_INST_WORDS)?;
        let data = metadata.checked_add(RECORD * MAX_SLOTS)?;
        if metadata < super::DYN_TOTAL_WORDS || data / DYN_INST_WORDS >= RT_LEAF_BIT as usize {
            return None;
        }
        let triangles = (budget - budget.div_ceil(4)).min(300_000);
        // Worst case: three unique 5-word vertices and three indices per
        // triangle. The exact words are checked again on each admission.
        let end = (data + triangles as usize * 18 + LIVE * (VERTEX - 1))
            .min(usize::try_from(limit / 4).ok()?);
        (triangles > 0 && end > data).then_some(Self { prefix, metadata, data, end, triangles })
    }

    pub(super) fn bytes(self) -> u64 { self.end as u64 * 4 }

    fn instance(self, i: usize) -> usize { self.metadata + i * DYN_INST_WORDS }
    fn geometry(self, i: usize) -> usize { self.metadata + MAX_SLOTS * DYN_INST_WORDS + i * DYN_GEO_WORDS }

    // Only an affordable request with no contiguous fit reaches this path.
    // Try vacating one previously admitted range. Keep the cheapest move,
    // resolving ties by address, without a scratch layout or recursive search.
    fn relocate(self, used: &mut [(usize, usize, usize)], earlier: &[(usize, Pair, Option<usize>)],
        admission: &mut Admission, count: usize, spare: u64,
    ) -> Option<(usize, u64)> {
        let head = self.data.next_multiple_of(VERTEX);
        if head + count + used.iter().map(|r| r.1 - r.0).sum::<usize>() > self.end {
            return None;
        }
        let start = |k: usize| if k == 0 { head } else { used[k - 1].1.next_multiple_of(VERTEX) };
        let end = |k: usize| used.get(k).map_or(self.end, |r| r.0);
        let (charge, j, slot, to, at) = used.iter().enumerate().filter_map(|(j, &(lo, hi, owner))| {
            // Removing j coalesces the gaps on either side of it.
            let (first, limit) = (start(j), end(j + 1));
            if first + count > limit { return None; }
            let &(_, p, old) = earlier.iter().find(|r| r.0 == owner)?;
            let charge = if old == Some(lo) { u64::from(p.indices / 3) } else { 0 };
            if charge > spare { return None; }
            let size = hi - lo;
            let after_old = (first + size).next_multiple_of(VERTEX);
            let after_new = (first + count).next_multiple_of(VERTEX);
            let (to, at) = if after_old + count <= limit {
                (first, after_old)
            } else if after_new + size <= limit {
                (after_new, first)
            } else {
                // The incumbent needs a separate hole outside the merged span.
                let k = (0..=used.len()).find(|&k| k != j && k != j + 1 && start(k) + size <= end(k))?;
                (start(k), first)
            };
            Some((charge, j, p.slot, to, at))
        }).min()?;
        let (lo, hi, owner) = used[j];
        used[j] = (to, to + (hi - lo), owner);
        used.sort_unstable();
        admission.vertices[slot] = Some(to);
        Some((at, charge))
    }

    // Preserve clean addresses where possible. A sun-only allocation
    // must not permanently exclude a higher-priority camera request.
    fn admit(self, snapshot: &Snapshot, demand: &[Demand], pairs: &mut [Option<Pair>],
        clean: impl Fn(usize, Pair) -> Option<usize>,
    ) -> Admission {
        let mut unavailable = 0;
        let mut requests = Vec::new();
        let allowance = snapshot.allowance.min(self.triangles);
        for (i, entry) in pairs.iter_mut().enumerate() {
            let Some(p) = *entry else { continue };
            if !snapshot.ready.get(i).copied().unwrap_or(false) {
                *entry = None;
                unavailable += 1;
            } else {
                let at = clean(i, p);
                requests.push((i, p, at));
            }
        }
        let priority = |i: usize| demand[i].camera.max(demand[i].c0);
        requests.sort_unstable_by_key(|&(i, _, at)| (Reverse(priority(i)), at.is_none(), i));
        // Compare in demand order. Fitting a later request must never
        // displace an earlier camera owner merely to save a clean caster.
        let wins = |candidate: &Admission, current: &Admission| {
            for &(_, p, _) in &requests {
                let a = candidate.vertices[p.slot].is_some();
                let b = current.vertices[p.slot].is_some();
                if a != b { return a; }
            }
            false
        };
        // Each slot has one owner. Higher bits encode earlier requests,
        // so minimizing the overlap mask preserves the best clean suffix.
        const _: () = assert!(MAX_SLOTS <= u64::BITS as usize);
        let mut loss = [0u64; MAX_SLOTS];
        for (rank, &(_, p, _)) in requests.iter().enumerate() {
            loss[p.slot] = 1u64 << (MAX_SLOTS - 1 - rank);
        }
        let place = |relocate: bool| {
            let mut a = Admission { deferred: unavailable, ..Default::default() };
            let mut used: Vec<_> = requests.iter().filter_map(|&(i, p, at)| {
                at.map(|start| (start, start + words(p), i))
            }).collect();
            used.sort_unstable();
            let mut left = allowance;
            let mut changed = false;
            let mut fragmented = false;
            for (rank, &(i, pair, at)) in requests.iter().enumerate() {
                if at.is_some() && used.iter().any(|&(_, _, owner)| owner == i) {
                    a.vertices[pair.slot] = at;
                    continue;
                }
                let cost = u64::from(pair.indices / 3);
                if cost > left {
                    a.deferred += 1;
                    continue;
                }
                let count = words(pair);
                let head = self.data.next_multiple_of(VERTEX);
                let starts = |k: usize, spans: &[(usize, usize, usize)]| {
                    if k == 0 { head } else { spans[k - 1].1.next_multiple_of(VERTEX) }
                };
                let direct = (0..=used.len()).map(|k| (k, starts(k, &used)))
                    .find(|&(k, v)| v + count <= used.get(k).map_or(self.end, |s| s.0));
                // Moving an affordable earlier owner can preserve a clean sun
                // caster whose own rebuild would exceed the remaining allowance.
                // Displace overlapping lower-priority reservations only as a last
                // resort. They still get a chance to rebuild later in this pass.
                let placement = direct.map(|(_, at)| (at, 0)).or_else(|| {
                    if !relocate { return None; }
                    let moved = self.relocate(&mut used, &requests[..rank], &mut a, count, left - cost);
                    changed |= moved.is_some();
                    moved
                }).or_else(|| {
                    // A fit can always slide left to an aligned interval
                    // boundary without touching an extra owner.
                    (0..=used.len()).filter_map(|k| {
                        let at = starts(k, &used);
                        if at + count > self.end { return None; }
                        let mut mask = 0;
                        for &(lo, _, owner) in &used[k..] {
                            if lo >= at + count { break; }
                            if priority(owner) >= priority(i) { return None; }
                            mask |= loss[pairs[owner]?.slot];
                        }
                        Some((mask, at))
                    }).min().map(|(_, at)| (at, 0))
                });
                if let Some((start, relocation)) = placement {
                    used.retain(|&(lo, hi, _)| hi <= start || lo >= start + count);
                    used.insert(used.partition_point(|&(v, _, _)| v < start), (start, start + count, i));
                    a.vertices[pair.slot] = Some(start);
                    left -= cost + relocation;
                } else {
                    fragmented |= used.iter().any(|&(lo, _, _)| lo > self.data);
                    a.deferred += 1;
                }
            }
            (a, changed, fragmented)
        };
        let (mut best, moved, mut fragmented) = place(true);
        if moved && best.deferred != unavailable {
            // Rebuilding a retained mesh can spend the final triangles
            // needed by another new owner. Compare the displacement path
            // only when a relocation coincides with a denied request.
            let (other, _, split) = place(false);
            if wins(&other, &best) { best = other; }
            fragmented |= split;
        }
        if fragmented && requests.iter().any(|r| r.2.is_some()) {
            // Compaction must also pay for every address that changes.
            let mut packed = Admission { deferred: unavailable, ..Default::default() };
            let mut remaining = allowance;
            let mut next = self.data.next_multiple_of(VERTEX);
            for &(_, pair, old) in &requests {
                let end = next + words(pair);
                let rebuild = if old == Some(next) { 0 } else { u64::from(pair.indices / 3) };
                let fits = rebuild <= remaining && end <= self.end;
                if fits {
                    packed.vertices[pair.slot] = Some(next);
                    next = end.next_multiple_of(VERTEX);
                    remaining -= rebuild;
                } else {
                    packed.deferred += 1;
                }
            }
            if wins(&packed, &best) { best = packed; }
        }
        for (i, pair, _) in requests {
            if best.vertices[pair.slot].is_none() { pairs[i] = None; }
        }
        best
    }
}

fn words(p: Pair) -> usize {
    p.vertices as usize * VERTEX + p.indices as usize
}

struct Admission {
    vertices: [Option<usize>; MAX_SLOTS],
    deferred: usize,
}
impl Default for Admission {
    fn default() -> Self { Self { vertices: [None; MAX_SLOTS], deferred: 0 } }
}

#[derive(Default)]
pub(crate) struct Snapshot {
    ready: Vec<bool>,
    pose: Pose,
    allowance: u64,
}

/// Remember the largest recent ordinary job, including successful retries.
/// A sustained load then keeps a stable affordable subset of moving pairs.
#[derive(Default)]
pub(super) struct Pressure([u64; 4]);

impl Pressure {
    pub(super) fn observe(&mut self, blocked: u64) {
        self.0.rotate_right(1);
        self.0[0] = blocked;
    }
    fn allowance(&self, budget: u64, skin: u64, posed: u64, wind: u64) -> u64 {
        let regular = self.0.iter().copied().max().unwrap_or(0);
        budget.saturating_sub(skin).saturating_sub(posed).saturating_sub(wind).saturating_sub(regular)
    }
}

/// A pair in range can enter the static TLAS together or defer together.
/// Do not leave half an original at the build or the instance limit.
pub(super) fn static_owners(
    candidates: impl Iterator<Item = RtKey>, capacity: usize,
    partners: &std::collections::HashMap<RtKey, RtKey>,
) -> Vec<RtKey> {
    if partners.is_empty() { return candidates.take(capacity).collect(); }
    let mut keys: Vec<_> = candidates.collect();
    if !keys.iter().any(|k| matches!(k, RtKey::Grove(_))) {
        keys.truncate(capacity);
        return keys;
    }
    let mut available: HashSet<_> = keys.iter().copied().filter(|k| matches!(k, RtKey::Grove(_))).collect();
    let mut out = Vec::with_capacity(keys.len().min(capacity));
    for key in keys {
        if out.len() == capacity { break; }
        if let RtKey::Grove(_) = key && let Some(&partner) = partners.get(&key) {
            if out.len() + 2 > capacity || !available.remove(&key) || !available.remove(&partner) {
                continue;
            }
            out.push(key);
            out.push(partner);
            continue;
        }
        out.push(key);
    }
    out
}

#[derive(Clone)]
pub(crate) struct Bank {
    layout: Layout,
    pool: Buffer,
    rows: Vec<[u32; 2]>,
    centers: Vec<glam::Vec3>,
}

impl RtScene {
    pub(crate) fn grove_bank(&self, rows: Vec<[u32; 2]>, objects: &[GpuObject]) -> Option<Bank> {
        let layout = self.grove_layout?;
        let mut state = self.state.lock().unwrap();
        let mut seen = HashSet::new();
        for &row in rows.iter().flatten() {
            let object = objects.get(row as usize)?;
            let entry = state.entries.get(&RtKey::Grove(row))?;
            let [g] = entry.geoms.as_slice() else { return None };
            if !seen.insert(row) || object.base_vertex < 0 || object.base_vertex as u32 != g.base_vertex
                || object.first_index != g.first_index || object.index_count != g.index_count
                || object.material != g.material || !crate::rigid_vegetation::grove::is_source(object)
            {
                return None;
            }
        }
        let center = |row| state.entries[&RtKey::Grove(row)].center();
        let centers = rows.iter().map(|&[a, b]| (center(a) + center(b)) * 0.5).collect();
        for &[a, b] in &rows {
            state.grove_pairs.insert(RtKey::Grove(a), RtKey::Grove(b));
            state.grove_pairs.insert(RtKey::Grove(b), RtKey::Grove(a));
        }
        Some(Bank { layout, pool: self.dyn_buf.clone(), rows, centers })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Owner {
    epoch: u64,
    rows: [u32; 2],
    pair: Pair,
}

#[derive(Clone)]
struct Item {
    owner: Owner,
    pose: Pose,
    job: Job,
    blas: Blas,
    size: wgpu::BlasTriangleGeometrySizeDescriptor,
    origin: glam::Vec3,
    dirty: bool,
}

impl Item {
    fn custom(&self) -> u32 {
        RT_DYN_BIT | (self.job[6] / DYN_INST_WORDS as u32)
    }

    /// The raster pair's generation covers what its index range holds.
    fn mesh(&self) -> super::refit::Mesh {
        let p = self.owner.pair;
        [p.generation as u32, (p.generation >> 32) as u32, self.job[1], self.job[2], p.wood_vertices, p.vertices, p.indices, self.job[9]]
    }
}

#[derive(Default)]
struct State {
    serial: u64,
    admission: Admission,
    allowance: u64,
    parked: bool,
    pose: Pose,
    cache: Vec<Item>,
    encoded: Option<(u64, u64, bool)>,
}

pub(crate) struct Gpu {
    epoch: u64,
    bank: Bank,
    device: Device,
    jobs: Buffer,
    bindings: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
    // Slot capacity survives ownership changes and scene retirement.
    // The active cache below is the sole source of reusable contents.
    slots: [std::sync::OnceLock<super::refit::Moving>; MAX_SLOTS],
    state: Mutex<State>,
}

fn shader(types: &str) -> String {
    let atlas = crate::props_lib::P_BIG | crate::props_lib::P_TEX;
    format!("{types}\nconst GR_ATLAS:u32={atlas}u;\nconst GR_PROP:u32={RT_DYN_KIND_PROP}u;\nconst GR_WOOD:u32={RT_DYN_VTAG_GROVE_WOOD}u;
        const GR_BLADE:u32={RT_DYN_VTAG_BLADE}u;\nconst GR_PART:u32={RT_DYN_PART_OPAQUE}u;
        const GR_GEOMETRY:u32={DYN_GEO_BASE_W}u;\nconst GR_VERTEX:u32={DYN_VERT_BASE_W}u;
        const GR_INDEX:u32={DYN_IDX_BASE_W}u;\n{}", crate::wgsl!("grove.wgsl"))
}

impl Gpu {
    pub(crate) fn new(d: &Device, types: &str, bank: Bank, epoch: u64, inputs: [&Buffer; 4],
        materials: &Buffer, atlas: &wgpu::TextureView, sampler: &wgpu::Sampler,
    ) -> Self {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grove trace"), source: wgpu::ShaderSource::Wgsl(shader(types).into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("grove trace"), layout: None, module: &module, entry_point: Some("grove_trace"),
            compilation_options: Default::default(), cache: None,
        });
        let jobs = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grove trace jobs"), size: (JOB_BYTES * LIVE) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let mut entries: Vec<_> = inputs.into_iter().chain([&jobs, &bank.pool, materials]).enumerate().map(|(i, b)| {
            wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }
        }).collect();
        entries.push(wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(atlas) });
        entries.push(wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(sampler) });
        let bindings = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grove trace"), layout: &pipeline.get_bind_group_layout(0), entries: &entries,
        });
        Self { epoch, bank, device: d.clone(), jobs, bindings, pipeline, slots: std::array::from_fn(|_| Default::default()), state: Default::default() }
    }

    pub(crate) fn bytes(&self) -> u64 { self.jobs.size() }

    pub(crate) fn snapshot(&self, (scene, agents, eye): View<'_>, pose: Pose) -> Option<Snapshot> {
        if scene.dyn_buf != self.bank.pool { return None; }
        let limit = scene.config.scene_radius_m.min(scene.config.drop_radius_m);
        let (ready, posed, wind, pressure, settled_skin) = {
            let st = scene.state.lock().unwrap();
            let ready: Vec<bool> = self.bank.rows.iter().map(|rows| rows.iter().all(|&row| {
                st.entries.get(&RtKey::Grove(row)).is_some_and(|entry| entry.ready() && entry.distance(eye) <= limit)
            })).collect();
            let posed = st.posed.as_ref().map_or(0, super::posed::State::next_build_triangles);
            let settled_skin: u64 = st.skin_active.iter().map(|p| u64::from(p.key.index_count / 3)).sum();
            // The optional player upgrade only consumes surplus after grove admission.
            (ready, posed, st.stats.wind.triangles, Pressure(st.grove_pressure.0), settled_skin.saturating_sub(st.player_extra))
        };
        // No actor snapshot on an ordinary street outside the grove region.
        let skin = if ready.iter().any(|&r| r) {
            agents.map_or(0, |a| scene.skin_selection(a, eye).iter()
                .map(|p| u64::from(p.key.index_count / 3)).sum::<u64>())
        } else { 0 };
        let allowance = pressure.allowance(scene.config.build_triangles, skin.max(settled_skin), posed, wind);
        Some(Snapshot { ready, allowance, pose })
    }

    pub(crate) fn admit(&self, snapshot: Option<Snapshot>, demand: &[Demand], pairs: &mut [Option<Pair>], serial: u64) {
        let snapshot = snapshot.unwrap_or_default();
        let mut st = self.state.lock().unwrap();
        let admission = self.bank.layout.admit(&snapshot, demand, pairs, |source, p| {
            st.cache.iter().find(|item| item.job[0] as usize == source
                && item.owner.pair == p && item.pose == snapshot.pose).map(|v| v.job[8] as usize)
        });
        st.parked = false;
        st.serial = serial;
        st.pose = snapshot.pose;
        st.allowance = snapshot.allowance;
        st.admission = admission;
    }

    pub(crate) fn idle(&self, serial: u64) {
        let mut st = self.state.lock().unwrap();
        st.parked = false;
        st.serial = serial;
        st.allowance = 0;
        st.admission = Admission::default();
    }

    pub(crate) fn park(&self) {
        let mut st = self.state.lock().unwrap();
        st.parked = true;
        st.encoded = None;
    }

    pub(crate) fn report(&self, current: u64) -> serde_json::Value {
        let st = self.state.lock().unwrap();
        let l = self.bank.layout;
        let (serial, builds, published) = st.encoded.unwrap_or_default();
        let valid = !st.parked && st.encoded.is_some() && current == st.serial && current == serial;
        let active = if valid { st.cache.as_slice() } else { &[] };
        let triangles: u64 = active.iter().map(|i| u64::from(i.owner.pair.indices / 3)).sum();
        serde_json::json!({
            "allocated_blas_slots": self.slots.iter().filter(|s| s.get().is_some()).count(),
            "blas_slot_limit": MAX_SLOTS,
            "epoch": self.epoch, "capacity_bytes": (l.end - l.prefix) * 4, "job_bytes": self.bytes(),
            "build_triangle_cap": l.triangles, "allowance": st.allowance.min(l.triangles),
            "geometry_capacity_bytes": (l.end - l.data) * 4,
            "active_geometry_bytes": active.iter().map(|item| 4 * words(item.owner.pair)).sum::<usize>(),
            "deferred": st.admission.deferred, "admission": st.serial, "parked": st.parked,
            "encoded": valid.then_some(serial), "rebuilt_tlas": valid && published, "instances": active.len(),
            "triangles": triangles, "built_triangles": if valid { builds } else { 0 }, "mask": RT_MASK_SCENE,
            "owners": active.iter().map(|item| {
                let p = item.owner.pair;
                [u64::from(item.job[0]), p.slot as u64, p.generation,
                    u64::from(item.owner.rows[0]), u64::from(item.owner.rows[1])]
            }).collect::<Vec<_>>(),
        })
    }

    pub(crate) fn plan(&self, pool: &Buffer, serial: u64,
        draws: impl Iterator<Item = (u32, Pair, u32, u32)>,
    ) -> Option<Plan<'_>> {
        if pool != &self.bank.pool { return None; }
        let st = self.state.lock().unwrap();
        let mut plan = Plan { gpu: Some(self), serial, ..Default::default() };
        let l = self.bank.layout;
        if st.parked || serial != st.serial { return Some(plan); }
        plan.deferred = st.admission.deferred != 0;
        for (source, pair, base, first) in draws {
            let i = pair.slot;
            let owner = Owner { epoch: self.epoch, rows: self.bank.rows[source as usize], pair };
            let vertex = st.admission.vertices[i].expect("admitted raster pair has reserved ray storage");
            let index = vertex + pair.vertices as usize * VERTEX;
            debug_assert!(i < MAX_SLOTS && index + pair.indices as usize <= l.end);
            let job = [
                source, base, first, pair.wood_vertices,
                pair.vertices, pair.indices, l.instance(i) as u32, l.geometry(i) as u32,
                vertex as u32, index as u32, 0, 0,
            ];
            // Metal's indirect instances need a stable acceleration structure
            // across retire/re-admit cycles. Allocate each slot on first use,
            // sized for its *bounded* raster range. Only the live prefix is
            // built. Reusing a handle does not confer content ownership.
            let origin = super::local::origin(self.bank.centers[source as usize]);
            let dirty = !st.cache.iter().any(|v| {
                v.owner == owner && v.job == job && v.pose == st.pose && v.origin == origin
            });
            let slot = self.slots[i].get_or_init(|| {
                use crate::rigid_vegetation::grove::{SLOT_BYTES, VERTEX_BYTES};
                let capacity = wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_count: (VERTEX_BYTES / 32) as u32,
                    index_count: Some(((SLOT_BYTES - VERTEX_BYTES) / 4) as u32),
                    ..size(pair)
                };
                super::refit::Moving::new(&self.device, "grove triangles", i, capacity)
            });
            let blas = Blas::clone(slot);
            plan.owners.push(owner);
            plan.items.push(Item { owner, pose: st.pose, job, blas, size: size(pair), origin, dirty });
        }
        Some(plan)
    }
}

pub(crate) fn pose(flags: u32, t: f32, dir: [f32; 2], amp: f32, speed: f32) -> Pose {
    if flags & F_WIND == 0 { return [0; 6]; }
    [flags & (F_WIND | F_WEATHER_WIND), t.to_bits(), dir[0].to_bits(), dir[1].to_bits(),
        amp.to_bits(), speed.to_bits()]
}

fn size(p: Pair) -> wgpu::BlasTriangleGeometrySizeDescriptor {
    wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: p.vertices,
        index_format: Some(wgpu::IndexFormat::Uint32), index_count: Some(p.indices),
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    }
}

#[derive(Default)]
pub(crate) struct Plan<'a> {
    gpu: Option<&'a Gpu>,
    serial: u64,
    pub(super) owners: Vec<Owner>,
    pub(super) deferred: bool,
    items: Vec<Item>,
}

impl Plan<'_> {
    pub(super) fn origin(&self, frame: crate::cluster_draw::PresentedFrame)
        -> Option<(crate::cluster_draw::PresentedFrame, u64, u64)>
    {
        frame.revision?;
        Some((frame, self.gpu?.epoch, self.serial))
    }

    pub(super) fn replaces(&self, key: RtKey) -> bool {
        matches!(key, RtKey::Grove(row) if self.owners.iter().any(|o| o.rows.contains(&row)))
    }
    pub(super) fn len(&self) -> usize { self.owners.len() }
    pub(super) fn triangles(&self) -> u64 {
        self.owners.iter().map(|o| u64::from(o.pair.indices / 3)).sum()
    }
    pub(super) fn builds(&self) -> u64 { self.items.iter().filter(|i| i.dirty).count() as u64 }
    pub(super) fn build_triangles(&self) -> u64 {
        self.items.iter().filter(|i| i.dirty).map(|i| u64::from(i.owner.pair.indices / 3)).sum()
    }

    pub(super) fn encode<'a>(&'a self, q: &wgpu::Queue, enc: &mut wgpu::CommandEncoder,
        entries: &mut Vec<wgpu::BlasBuildEntry<'a>>, local: &mut super::local::Batch<'a>, turn: u64,
    ) {
        let Some(gpu) = self.gpu else { return };
        let jobs: Vec<Job> = self.items.iter().filter(|i| i.dirty).map(|i| i.job).collect();
        if !jobs.is_empty() {
            let work = jobs.iter().map(|j| j[4].max(j[5])).max().unwrap();
            q.write_buffer(&gpu.jobs, 0, bytemuck::cast_slice(&jobs));
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("grove trace poses"), timestamp_writes: crate::pass_stamps::stamp("grove trace poses").compute(),
                });
                pass.set_pipeline(&gpu.pipeline);
                pass.set_bind_group(0, &gpu.bindings, &[]);
                pass.dispatch_workgroups(work.div_ceil(64), jobs.len() as u32, 1);
            }
            let pool = &gpu.bank.pool;
            // Keep the pose, BLAS writes and all referring TLAS instances
            // in one ordered build so the backend can declare dependencies.
            entries.extend(self.items.iter().filter(|i| i.dirty).map(|i| (i, local.add(i.origin))).map(|(i, (transform_buffer, transform_buffer_offset))| wgpu::BlasBuildEntry {
                blas: gpu.slots[i.owner.pair.slot].get().expect("planned slot").next(i.mesh(), turn),
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                    size: &i.size, vertex_buffer: pool, first_vertex: i.job[8] / 5, vertex_stride: 20,
                    index_buffer: Some(pool), first_index: Some(i.job[9]),
                    transform_buffer, transform_buffer_offset,
                }]),
            }));
        }
    }

    pub(super) fn publish(&self, publish: bool) {
        let Some(gpu) = self.gpu else { return };
        let mut st = gpu.state.lock().unwrap();
        if publish { st.cache.clone_from(&self.items); }
        st.encoded = Some((self.serial, self.build_triangles(), publish));
    }

    /// Only the scene BLASes published by place() can own a moving card.
    /// The original pair supplies projection bounds, never hit geometry.
    /// Outlying wind poses use ordinary hit lighting outside this envelope.
    pub(super) fn card_instances<'a>(
        &'a self,
        first: usize,
        entries: &'a std::collections::HashMap<RtKey, super::Entry>,
    ) -> impl Iterator<Item = crate::rt_gi::lumen::scene::Instance> + 'a {
        use crate::rt_gi::lumen::scene::{Instance, Owner as CardOwner};
        self.items.iter().enumerate().filter_map(move |(i, item)| {
            let Owner { rows, pair, .. } = item.owner;
            let [a, b] = rows;
            let source = |row| entries.get(&RtKey::Grove(row)).filter(|e| {
                e.ready() && e.min.is_finite() && e.max.is_finite() && e.min.cmple(e.max).all()
            });
            if pair.wood_vertices >= pair.vertices || a == b {
                return None;
            }
            let (a, b) = (source(a)?, source(b)?);
            Some(Instance {
                slot: (first + i) as u32,
                custom: item.custom(),
                min: a.min.min(b.min),
                max: a.max.max(b.max),
                owner: CardOwner::Blades { rows, generation: pair.generation },
            })
        })
    }

    pub(super) fn place(&self, tlas: &mut wgpu::Tlas, first: usize) {
        for (i, item) in self.items.iter().enumerate() {
            let custom = item.custom();
            debug_assert_eq!(custom & RT_LEAF_BIT, 0);
            tlas[first + i] = Some(wgpu::TlasInstance::new(
                &item.blas, super::local::moved(item.origin), custom, crate::reflected_city::detailed(RT_MASK_SCENE as u8),
            ));
        }
    }
}
