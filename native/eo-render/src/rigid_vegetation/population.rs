//! The prop draw ABI has one indexed command per section of a visible mesh.
//! Stream sibling pages together so no view can select a partial crown. The
//! original vertex buffer, per-instance visibility, materials and motion stay
//! with PropsGpu. Only the index addresses of complete levels change.
use super::models::{self, Class};
use crate::cluster_draw::brick::{COMMAND_BYTES, Raster};
use crate::cluster_geometry::{MISSING, Residency, nanite_pages::streaming::Streaming};
use crate::props_lib::{GpuPropMesh as Mesh, GpuPropModel as Model, PropLibrary};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::mem::size_of;
use std::sync::Mutex;
use wgpu::{Buffer, CommandEncoder, Device, Queue};

#[cfg(test)]
mod tests;

// Slots are rounded in index words. Oversized models and solitary size
// classes stay pinned. Limit both bandwidth and command count per frame.
const MAX_WORDS: usize = 512 * 1024;
const MAX_TRANSFERS: usize = 32;
// The last four selection counters followed by the indirect command trailer.
const BRICK_BYTES: u64 = 16 + COMMAND_BYTES;
const POPULATION: u32 = 0x8000_0000;

struct Detail {
    id: usize,
    source: Mesh,
    parent: Mesh,
    indices: Vec<u32>,
    pages: u32,
}

struct Pool {
    first: usize,
    stride: usize,
    groups: Vec<Detail>,
    plan: Streaming,
    table: Residency,
    owners: Vec<Option<usize>>,
}

impl Pool {
    fn schedule(&mut self, demand: &[u32], budget: usize) -> Vec<crate::cluster_geometry::Upload> {
        let mut requests = demand
            .iter()
            .enumerate()
            .filter_map(|(i, &n)| (n != 0).then_some(i as u32))
            .collect::<Vec<_>>();
        // The shared streamer protects every requested resident. Admit the
        // highest-priority working set first, or a busy shadow map could
        // permanently lock out a newly visible camera mesh.
        if requests.len() > self.owners.len() {
            requests.sort_unstable_by_key(|&id| {
                let i = id as usize;
                (
                    std::cmp::Reverse(demand[i]),
                    self.table.slots()[i] == MISSING,
                    id,
                )
            });
            requests.truncate(self.owners.len());
        }
        self.plan.update(&mut self.table, &requests, demand, budget)
    }
}

pub(crate) struct Prepared {
    pub indices: Vec<u32>,
    pub meshes: Vec<Mesh>,
    pub models: Vec<Model>,
    pub stream: State,
}

pub(crate) struct State {
    pools: Vec<Pool>,
    class: Vec<Option<Class>>,
    stats: Value,
    uploads: u64,
    evictions: u64,
    misses: u64,
    frames: u64,
}

// Only a unique, same-pipeline parent can stand in for a missing fine mesh.
// Shared meshes also used by a non-plant or as a terminal level stay pinned.
fn parents(lib: &PropLibrary, classes: &[Option<Class>]) -> Vec<Option<usize>> {
    let split = lib
        .arbor
        .as_ref()
        .filter(|_| lib.leaf_pbr)
        .map_or(u32::MAX, |a| a.first_mesh);
    let mut result = vec![None; lib.meshes.len()];
    let mut pinned = vec![false; lib.meshes.len()];
    for (id, m) in lib.models.iter().enumerate() {
        let [near, mid, far, close] = m.meshes;
        let root = [mid, far, near].into_iter().find(|&j| j != MISSING);
        for j in [near, mid, far, close] {
            let i = j as usize;
            if j == MISSING {
                continue;
            }
            let Some(&Some(_)) = classes.get(i) else {
                continue;
            };
            let Some(k) = root else {
                pinned[i] = true;
                continue;
            };
            if models::class(id as u32).is_none()
                || j == k
                || j == far
                || j == mid
                || (j < split) != (k < split)
                || classes.get(k as usize) != classes.get(i)
                || result[i].is_some_and(|prev| prev != k as usize)
            {
                pinned[i] = true;
            } else {
                result[i] = Some(k as usize);
            }
        }
    }
    for (i, pin) in pinned.into_iter().enumerate() {
        if pin {
            result[i] = None;
        }
    }
    result
}

fn at(mut mesh: Mesh, first: usize) -> Mesh {
    mesh.first = first as u32;
    mesh.cut_first = mesh.first + mesh.count;
    mesh
}

impl Prepared {
    pub(crate) fn cook(lib: &PropLibrary, limits: &wgpu::Limits) -> Result<Self> {
        let start = std::time::Instant::now();
        let mut classes = vec![None; lib.meshes.len()];
        let mut models = lib.models.clone();
        for (id, m) in models.iter_mut().enumerate() {
            let Some(class) = models::class(id as u32) else {
                continue;
            };
            if m.meshes[0] == MISSING || m.cast[1] & 0x4000_0000 != 0 {
                continue;
            }
            ensure!(
                m.cast[1] & POPULATION == 0,
                "reserved prop class bit in use"
            );
            m.cast[1] |= POPULATION;
            for j in m.meshes {
                if j == MISSING {
                    continue;
                }
                ensure!((j as usize) < classes.len(), "missing plant mesh {j}");
                classes[j as usize] = Some(class);
            }
        }
        let parent = parents(lib, &classes);
        let mut meshes = lib.meshes.clone();
        let mut indices = Vec::with_capacity(lib.indices.len());
        let mut buckets: BTreeMap<usize, Vec<Detail>> = BTreeMap::new();
        let mut pages = 0u64;
        let mut clusters = 0u64;
        let mut packed = 0;
        for (id, &m) in lib.meshes.iter().enumerate() {
            let first = indices.len();
            meshes[id] = at(m, first);
            if classes[id].is_none() {
                for (offset, count) in [
                    (m.first, m.count),
                    (m.cut_first, m.cut_count.max(m.glass_count)),
                ] {
                    if count == 0 {
                        continue;
                    }
                    indices.extend_from_slice(&lib.indices[offset as usize..][..count as usize]);
                }
                continue;
            }
            let packet = models::cook_mesh(lib, id as u32).with_context(|| {
                let owners = models
                    .iter()
                    .enumerate()
                    .filter_map(|(i, model)| {
                        model
                            .meshes
                            .contains(&(id as u32))
                            .then_some((i, model.meshes))
                    })
                    .collect::<Vec<_>>();
                format!("plant mesh {id} owned by {owners:?}")
            })?;
            let mut words = Vec::with_capacity((m.count + m.cut_count) as usize);
            for (p, page) in packet.page_words.iter().enumerate() {
                if p == packet.cut_page {
                    ensure!(words.len() == m.count as usize, "plant section split");
                }
                for &k in page {
                    words.extend_from_slice(&lib.indices[k as usize..][..3]);
                }
            }
            ensure!(
                words.len() == (m.count + m.cut_count) as usize,
                "incomplete plant mesh {id}"
            );
            pages += u64::from(packet.pages);
            clusters += u64::from(packet.clusters);
            packed += 1;
            if parent[id].is_some() && (4096..=MAX_WORDS).contains(&words.len()) {
                let stride = words.len().next_multiple_of(4096);
                buckets.entry(stride).or_default().push(Detail {
                    id,
                    source: m,
                    parent: Mesh::default(),
                    indices: words,
                    pages: packet.pages,
                });
            } else {
                indices.extend_from_slice(&words);
            }
        }
        let mut pools = Vec::new();
        let mut streamed = 0;
        let mut slot_count = 0;
        let mut backing = 0;
        for (stride, mut groups) in buckets {
            let n = groups.len();
            let words: usize = groups.iter().map(|g| g.indices.len()).sum();
            let slots = (words / stride).min(n.div_ceil(2));
            if n < 3 || slots == 0 {
                for g in groups {
                    meshes[g.id] = at(g.source, indices.len());
                    indices.extend(g.indices);
                }
                continue;
            }
            for g in &mut groups {
                g.parent = meshes[parent[g.id].unwrap()];
                meshes[g.id] = g.parent;
            }
            let first = indices.len();
            indices.resize(first + slots * stride, 0);
            slot_count += slots;
            backing += words;
            streamed += n;
            pools.push(Pool {
                first,
                stride,
                groups,
                plan: Streaming::new(n, []).unwrap(),
                table: Residency::new(n, slots),
                owners: vec![None; slots],
            });
        }
        let bytes = indices.len() as u64 * 4;
        ensure!(
            bytes
                <= limits
                    .max_buffer_size
                    .min(u64::from(limits.max_storage_buffer_binding_size)),
            "plant index arena exceeds device limits"
        );
        let stats = json!({
            "inventory":models::Inventory::from_library(lib).diagnostics(),
            "missing":lib.missing, "page_meshes":packed,"clusters":clusters,"pages":pages,
            "streamed_meshes":streamed,"slots":slot_count,"index_bytes":bytes,
            "source_index_bytes":lib.indices.len()*4,"stream_cpu_bytes":backing*4
        });
        eprintln!(
            "startup: nanite foliage {packed} meshes {pages} pages {streamed} streamed groups {slot_count} slots {bytes} index bytes {:.1} ms",
            start.elapsed().as_secs_f64() * 1e3
        );
        Ok(Self {
            indices,
            meshes,
            models,
            stream: State {
                pools,
                class: classes,
                stats,
                uploads: 0,
                evictions: 0,
                misses: 0,
                frames: 0,
            },
        })
    }
}

pub(crate) struct Population {
    inner: Mutex<Feedback>,
    count_bytes: u64,
}

struct Sample {
    serial: u64,
    eye: [f32; 3],
    refreshed: u32,
    camera: bool,
    brick: Option<[u64; 2]>,
    resident: Vec<bool>,
}

/// Geometry and descriptors have separate hard limits. A full transfer can
/// replace one old mesh and install its successor. Neither descriptor may be
/// deferred, even if the new index span consumes the entire geometry budget.
#[derive(Clone, Copy, Default)]
struct Transfers {
    bytes: usize,
    writes: usize,
    descriptors: usize,
}

impl Transfers {
    fn remaining(self) -> (usize, usize) {
        debug_assert!(self.descriptors <= 2 * self.writes);
        (MAX_WORDS * 4 - self.bytes, MAX_TRANSFERS - self.writes)
    }
}

struct Feedback {
    state: State,
    transfers: Transfers,
    read: crate::bounds::Feedback<Sample>,
    serial: u64,
    eye: [f32; 3],
    refreshed: u32,
    culled: Option<(bool, u32)>,
    last: u64,
}

impl Population {
    pub(crate) fn new(device: &Device, state: State) -> Self {
        let count_bytes = state.class.len() as u64 * 4 * crate::props::VIEWS;
        Self {
            inner: Mutex::new(Feedback {
                state,
                transfers: Transfers::default(),
                read: crate::bounds::Feedback::new(device, count_bytes + BRICK_BYTES),
                serial: 0,
                eye: [0.; 3],
                refreshed: 0,
                culled: None,
                last: 0,
            }),
            count_bytes,
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        (self.count_bytes + BRICK_BYTES + 16) * crate::bounds::FEEDBACK_SLOTS as u64 + 16
    }

    pub(crate) fn diagnostics(&self) -> Value {
        let data = self.inner.lock().unwrap();
        let mut out = data.state.stats.clone();
        out["update_serial"] = json!(data.serial);
        let t = data.transfers;
        out["uploads"] = json!({
            "shared_geometry_budget_bytes": MAX_WORDS * 4,
            "shared_geometry_budget_writes": MAX_TRANSFERS,
            "population_index_bytes": t.bytes, "population_index_writes": t.writes,
            "descriptor_bytes": t.descriptors * size_of::<Mesh>(),
            "descriptor_writes": t.descriptors,
            "descriptor_budget_bytes": 2 * MAX_TRANSFERS * size_of::<Mesh>(),
            "descriptor_budget_writes": 2 * MAX_TRANSFERS
        });
        out
    }

    /// Keep the resident pages when leaving the city but retire its view.
    /// A late callback must not evict pages on behalf of a departed camera.
    pub(crate) fn park(&self) {
        let mut data = self.inner.lock().unwrap();
        let serial = data.serial;
        data.read.discard_through(serial);
        data.last = serial;
        data.culled = None;
        data.transfers = Transfers::default();
        data.state.stats["feedback"] = Value::Null;
    }

    /// The prepass can run for only the sun. The camera's draw flag alone
    /// cannot tell which streams produced this frame's demand.
    pub(crate) fn culled(&self, camera: bool, mask: u32) {
        let mut data = self.inner.lock().unwrap();
        let refreshed = mask & data.refreshed & 7;
        data.culled = (camera || refreshed != 0).then_some((camera, refreshed));
    }

    pub(crate) fn feedback(
        &self,
        enc: &mut CommandEncoder,
        counts: &Buffer,
        bricks: Option<(&Raster, &Buffer, &Buffer)>,
    ) {
        let mut data = self.inner.lock().unwrap();
        let Some((camera, refreshed)) = data.culled.take() else {
            return;
        };
        let mut resident = vec![true; data.state.class.len()];
        for pool in &data.state.pools {
            for (group, slot) in pool.groups.iter().zip(pool.table.slots()) {
                resident[group.id] = *slot != MISSING;
            }
        }
        let sample = Sample {
            serial: data.serial,
            eye: data.eye,
            camera,
            refreshed,
            brick: bricks.and_then(|(r, _, _)| r.submitted_source()),
            resident,
        };
        if let Some((_, stats, commands)) = bricks.filter(|_| sample.brick.is_some()) {
            let Some(first) = commands.size().checked_sub(COMMAND_BYTES) else {
                return;
            };
            data.read.record_ranges(
                enc,
                sample.serial,
                &[
                    (counts, 0, self.count_bytes, 0),
                    (stats, 12 * 4, 16, self.count_bytes),
                    (commands, first, COMMAND_BYTES, self.count_bytes + 16),
                ],
                sample,
            );
        } else {
            data.read.record(enc, sample.serial, &[(counts, self.count_bytes, 0)], sample);
        }
    }

    pub(crate) fn update(
        &self,
        queue: &Queue,
        ibuf: &Buffer,
        meshes: &Buffer,
        eye: [f32; 3],
        refreshed: u32,
    ) -> (usize, usize) {
        let mut data = self.inner.lock().unwrap();
        data.transfers = Transfers::default();
        data.serial += 1;
        data.eye = eye;
        data.refreshed = refreshed;
        data.culled = None;
        data.read.stamp(queue, data.serial);
        let mut latest = None;
        let last = data.last;
        data.read.collect(
            |s| s.serial,
            |sample, counts| {
                if sample.serial > last {
                    latest = Some((sample, counts.to_vec()));
                }
            },
        );
        let Some((sample, counts)) = latest else {
            return data.transfers.remaining();
        };
        data.last = sample.serial;
        let (counts, brick_words) = counts.split_at((self.count_bytes / 4) as usize);
        data.transfers = data
            .state
            .advance_sample(counts, &sample.resident, |id, mesh, words| {
                if let Some(indices) = words {
                    queue.write_buffer(
                        ibuf,
                        u64::from(mesh.first) * 4,
                        bytemuck::cast_slice(indices),
                    );
                }
                queue.write_buffer(
                    meshes,
                    (id * std::mem::size_of::<Mesh>()) as u64,
                    bytemuck::bytes_of(&mesh),
                );
            });
        let report = &mut data.state.stats["feedback"];
        report["submitted_serial"] = json!(sample.serial);
        report["eye"] = json!(sample.eye);
        report["refreshed_cascades"] = json!(sample.refreshed);
        report["camera_cull_ran"] = json!(sample.camera);
        if !sample.camera {
            report["camera_instances"] = Value::Null;
            report["camera_parent_fallback"] = Value::Null;
        }
        report["brick"] = sample.brick.map_or(Value::Null, |source| {
            Raster::issued_views(source, brick_words, sample.camera, sample.refreshed)
        });
        if sample.refreshed & 1 == 0 {
            report["c0_casters"] = Value::Null;
        }
        data.transfers.remaining()
    }
}

impl State {
    #[cfg(test)]
    pub(crate) fn diagnostics(&self) -> &Value {
        &self.stats
    }

    #[cfg(test)]
    fn advance(
        &mut self,
        counts: &[u32],
        publish: impl FnMut(usize, Mesh, Option<&[u32]>),
    ) -> Transfers {
        let mut resident = vec![true; self.class.len()];
        for pool in &self.pools {
            for (g, slot) in pool.groups.iter().zip(pool.table.slots()) {
                resident[g.id] = *slot != MISSING;
            }
        }
        self.advance_sample(counts, &resident, publish)
    }
    fn advance_sample(
        &mut self,
        counts: &[u32],
        resident: &[bool],
        mut publish: impl FnMut(usize, Mesh, Option<&[u32]>),
    ) -> Transfers {
        let mut issued = Transfers::default();
        let mut emit = |id, mesh, words: Option<&[u32]>| {
            issued.descriptors += 1;
            if let Some(indices) = words {
                issued.writes += 1;
                issued.bytes += std::mem::size_of_val(indices);
            }
            publish(id, mesh, words);
        };
        let n = self.class.len();
        let mut camera = [0u32; 3];
        let mut c0 = [0u32; 3];
        let mut cold = [0u32; 3];
        let lane = |class| match class {
            Class::Tree => 0,
            Class::Shrub => 1,
            Class::Groundcover => 2,
        };
        // The arriving fade list is a second draw, not another placement.
        for (id, &class) in self.class.iter().enumerate() {
            if let Some(class) = class {
                camera[lane(class)] += counts[id] + counts[4 * n + id];
                c0[lane(class)] += counts[n + id];
            }
        }
        let mut words = MAX_WORDS;
        let mut transfers = MAX_TRANSFERS;
        for pool in &mut self.pools {
            let mut demand = Vec::with_capacity(pool.groups.len());
            for g in &pool.groups {
                let id = g.id;
                let visible = counts[id] + counts[4 * n + id];
                let camera_draws = visible + counts[5 * n + id];
                let weight = ((camera_draws != 0) as u32) << 24;
                let weight = weight
                    + camera_draws * 4
                    + counts[n + id]
                    + counts[2 * n + id]
                    + counts[3 * n + id];
                if weight > 0 && !resident[id] {
                    self.misses += u64::from(g.pages);
                    cold[lane(self.class[id].unwrap())] += visible;
                }
                demand.push(weight);
            }
            for upload in pool.schedule(&demand, transfers.min(words / pool.stride)) {
                let slot = upload.slot as usize;
                let current = upload.page as usize;
                if let Some(old) = pool.owners[slot].replace(current) {
                    let prev = &pool.groups[old];
                    emit(prev.id, prev.parent, None);
                    self.evictions += 1;
                }
                let g = &pool.groups[current];
                emit(
                    g.id,
                    at(g.source, pool.first + slot * pool.stride),
                    Some(&g.indices),
                );
                self.uploads += g.indices.len() as u64 * 4;
                words -= pool.stride;
                transfers -= 1;
            }
        }
        self.frames += 1;
        self.stats["feedback"] = json!({
            "sample":self.frames,"classes":["tree","shrub","groundcover"],
            "camera_instances":camera,"camera_parent_fallback":cold,"c0_casters":c0,
            "requested_page_misses_total":self.misses,"evicted_groups_total":self.evictions,
            "upload_bytes_total":self.uploads
        });
        issued
    }
}
