//! Give submitted camera-visible sources first claim on the existing card
//! budget. Only complete, unshared plans outside the selection can retire.
use super::super::{COUNTER_BYTES, Instance, Owner, Resident, SurfaceCache};
use super::{
    Budget, MAX_PROJECTED_CELLS, MAX_SOURCES, MAX_TRIANGLES, RESIDENT_CELLS, RESIDENT_TRIANGLES,
    RtGeom, RtKey, Source, Vertex, eligible,
};
use std::mem::size_of;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

fn protected(selected: &[Instance], key: RtKey) -> bool {
    selected.iter().any(|i| i.owner == Owner::Static(key))
}

// Planning is read-only. If pending uploads hold too much of the budget,
// keep every current plan and issue no GPU read for this request. A later
// selection or upload retirement may make exactly this source admissible.
fn evictions(state: &Resident, budget: &Budget, triangles: usize) -> Option<Vec<RtKey>> {
    let selected = &state.candidates[..state.meshes as usize];
    let used = budget.0.lock().unwrap();
    let (mut count, mut tris, mut cells) = (used.count, used.triangles, used.cells);
    let fits = |n: usize, t: usize, c: u64| {
        n < MAX_SOURCES
            && t + triangles <= RESIDENT_TRIANGLES
            && c + MAX_PROJECTED_CELLS <= RESIDENT_CELLS
    };
    let mut retire = Vec::new();
    if fits(count, tris, cells) {
        return Some(retire);
    }
    let mut candidates: Vec<_> = state
        .plans
        .iter()
        .filter(|(key, p)| {
            !p.cards.is_empty() && Arc::strong_count(p) == 1 && !protected(selected, **key)
        })
        .collect();
    candidates.sort_by_key(|(_, p)| std::cmp::Reverse(p.reservation.cells));
    for (&key, plan) in candidates {
        count -= 1;
        tris -= plan.reservation.triangles;
        cells -= plan.reservation.cells;
        retire.push(key);
        if fits(count, tris, cells) {
            return Some(retire);
        }
    }
    None
}

fn room(state: &mut Resident, budget: &Budget, triangles: usize) -> bool {
    let Some(retire) = evictions(state, budget, triangles) else {
        return false;
    };
    // Never drop a reservation while holding the budget lock.
    for key in retire {
        state.plans.remove(&key);
        state.focus.evicted += 1;
    }
    true
}

fn selected_source(key: RtKey, geoms: &[RtGeom]) -> bool {
    // Cells are selected-only. Ready, nonregional static ownership and
    // the registered LOD are checked by RtScene. Reject the whole cell
    // if any geometry is foreign, cut out or otherwise unsupported.
    eligible(key)
        || (matches!(key, RtKey::Cell(..))
            && !geoms.is_empty()
            && geoms
                .iter()
                .all(|g| crate::rt_scene::static_cell_kind(g.kind, crate::scene::LOD_ALWAYS)))
}

#[derive(Default)]
pub(in super::super) struct Focus {
    pending: Option<Pending>,
    requested: u64,
    replaced: u64,
    last_rejection: Option<&'static str>,
    evicted: u64,
    restored: u64,
    cells_restored: u64,
    deferred_capacity: u64,
    rejected: u64,
    stale: u64,
}

const MAX_ELEMENTS: u32 = (3 * MAX_TRIANGLES) as u32;
const MAX_BYTES: u64 = MAX_ELEMENTS as u64 * (size_of::<Vertex>() + size_of::<u32>()) as u64;
const WAIT: u8 = 0;
const READY: u8 = 1;
const FAILED: u8 = 2;

// Pack disjoint arena spans without reading the gaps. Shared bases in the
// same kit or model refer to one copy. Geometry order, indices, materials
// and object-local vertex addressing remain unchanged.
#[derive(PartialEq, Eq)]
struct Batch {
    copies: Vec<(usize, u64, u64)>,
    geoms: Vec<RtGeom>,
    vertex_bytes: u64,
    bytes: u64,
    triangles: usize,
}

impl Batch {
    fn matches(&self, key: RtKey, geoms: &[RtGeom], sizes: [u64; 2]) -> bool {
        // Revalidate both original addresses and the remapped draw order,
        // vertex/index spans, kind and material against this registration.
        selected_source(key, geoms) && Self::new(geoms, sizes).as_ref() == Some(self)
    }

    fn new(geoms: &[RtGeom], sizes: [u64; 2]) -> Option<Self> {
        if geoms.is_empty() || geoms.len() > crate::rt_scene::STATIC_MODEL_MAX_GEOMS {
            return None;
        }
        let indices = geoms
            .iter()
            .try_fold(0u32, |n, g| n.checked_add(g.index_count))?;
        if indices > MAX_ELEMENTS || geoms.iter().any(|g| g.index_count % 3 != 0) {
            return None;
        }
        let mut out = Self {
            copies: Vec::new(),
            geoms: geoms.to_vec(),
            vertex_bytes: 0,
            bytes: 0,
            triangles: indices as usize / 3,
        };
        for (stream, stride) in [size_of::<Vertex>() as u64, 4].into_iter().enumerate() {
            let mut ranges = Vec::with_capacity(geoms.len());
            for (i, g) in geoms.iter().enumerate() {
                let (at, count) = if stream == 0 {
                    (g.base_vertex, g.vertex_count)
                } else {
                    (g.first_index, g.index_count)
                };
                let end = at.checked_add(count)?;
                if count == 0 || u64::from(end) * stride > sizes[stream] {
                    return None;
                }
                ranges.push((at, end, i));
            }
            ranges.sort_unstable();
            let mut packed = 0u32;
            let mut until = 0u32;
            for (at, end, i) in ranges {
                let offset = packed.checked_sub(until.saturating_sub(at))?;
                if stream == 0 {
                    out.geoms[i].base_vertex = offset;
                } else {
                    out.geoms[i].first_index = offset;
                }
                if end > until {
                    let first = at.max(until);
                    packed = packed.checked_add(end - first)?;
                    if packed > MAX_ELEMENTS {
                        return None;
                    }
                    let n = u64::from(end - first) * stride;
                    out.copies.push((stream, u64::from(first) * stride, n));
                    out.bytes += n;
                    until = end;
                }
            }
            if stream == 0 {
                out.vertex_bytes = out.bytes;
            }
        }
        Some(out)
    }
}

struct Pending {
    key: RtKey,
    identity: Instance,
    revoked: bool,
    batch: Batch,
    storage: wgpu::Buffer,
    complete: Arc<AtomicU8>,
}

impl Pending {
    fn request(
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        buffers: [&wgpu::Buffer; 2],
        key: RtKey,
        identity: Instance,
        batch: Batch,
    ) -> Self {
        let storage = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("selected Lumen card source"),
            size: batch.bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut dest = 0;
        for &(stream, offset, size) in &batch.copies {
            enc.copy_buffer_to_buffer(buffers[stream], offset, &storage, dest, size);
            dest += size;
        }
        let complete = Arc::new(AtomicU8::new(WAIT));
        let signal = complete.clone();
        enc.map_buffer_on_submit(&storage, wgpu::MapMode::Read, .., move |result| {
            signal.store(
                if result.is_ok() { READY } else { FAILED },
                Ordering::Release,
            )
        });
        Self {
            key,
            identity,
            revoked: false,
            batch,
            storage,
            complete,
        }
    }
}

impl Focus {
    pub(in super::super) fn invalidate(&mut self) {
        if let Some(job) = self.pending.as_mut() {
            job.revoked = true;
        }
    }

    pub(in super::super) fn revoke(&mut self, key: RtKey) {
        if let Some(job) = self
            .pending
            .as_mut()
            .filter(|job| job.key == key && !job.revoked)
        {
            // The callback still owns this request. Keep its buffer until
            // completion even if a replacement reuses all the same ranges.
            job.revoked = true;
            self.replaced += 1;
        }
    }

    fn reject(&mut self, key: RtKey, reason: &'static str) -> Option<RtKey> {
        self.rejected += 1;
        self.last_rejection = Some(reason);
        Some(key)
    }

    pub(in super::super) fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "pending_bytes":self.pending.as_ref().map_or(0, |j|j.batch.bytes),
            "max_bytes":MAX_BYTES,"requested":self.requested,"evicted":self.evicted,
            "restored":self.restored,"rejected":self.rejected,"last_rejection":self.last_rejection,
            "stale":self.stale,"replaced_in_flight":self.replaced,
            "cells_restored":self.cells_restored,"deferred_capacity":self.deferred_capacity,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Admission {
    Installed,
    Deferred,
}

fn promote(
    state: &mut Resident,
    budget: &Arc<Budget>,
    key: RtKey,
    owner: Instance,
    batch: &Batch,
    bytes: &[u8],
) -> Result<Admission, &'static str> {
    if owner.owner != Owner::Static(key)
        || !owner.supported()
        || !selected_source(key, &batch.geoms)
        || !state.candidates[..state.meshes as usize].contains(&owner)
    {
        return Err("unverified selected geometry");
    }
    if bytes.len() as u64 != batch.bytes {
        return Err("incomplete read");
    }
    let (v, i) = bytes.split_at(batch.vertex_bytes as usize);
    let source = Source {
        vertices: bytemuck::try_cast_slice(v).map_err(|_| "bad vertex read")?,
        indices: bytemuck::try_cast_slice(i).map_err(|_| "bad index read")?,
        vertex_at: 0,
        index_at: 0,
    };
    let cell = matches!(key, RtKey::Cell(..));
    let materials = source
        .inspect(&batch.geoms, cell.then_some((owner.min, owner.max)))
        .ok_or("incomplete or out-of-bounds source")?;
    if !room(state, budget, batch.triangles) {
        return Ok(Admission::Deferred);
    }
    // A background upload may have taken the released space in between.
    // A capacity race is not a malformed registration or failed geometry.
    let Some(lease) = super::Reservation::take(budget, batch.triangles)
        .filter(|r| r.cells == MAX_PROJECTED_CELLS)
    else {
        return Ok(Admission::Deferred);
    };
    let plan = source
        .project(
            lease,
            &batch.geoms,
            owner.min,
            owner.max,
            batch.triangles,
            Some(materials),
        )
        .ok_or("registration refused")?;
    if plan.cards.is_empty() {
        return Err(plan.reason);
    }
    state.plans.insert(key, plan.into());
    state.focus.restored += 1;
    state.focus.cells_restored += u64::from(cell);
    Ok(Admission::Installed)
}

impl SurfaceCache {
    /// Called with the published scene locked. A returned key has failed
    /// for this exact source registration and must not be requested again.
    pub(crate) fn focus_cards<'a>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        buffers: [&wgpu::Buffer; 2],
        source: impl Fn(RtKey) -> Option<&'a [RtGeom]>,
    ) -> Option<RtKey> {
        if self.regional {
            return None;
        }
        let mut state = self.state.lock().unwrap();
        let n = state.meshes as usize;
        if let Some(job) = state.focus.pending.as_ref() {
            let status = job.complete.load(Ordering::Acquire);
            if status == WAIT {
                return None;
            }
            let job = state.focus.pending.take().unwrap();
            let key = job.key;
            if job.revoked
                || state.pending
                || !state.candidates[..n].contains(&job.identity)
                || source(key).is_none_or(|g| !job.batch.matches(key, g, buffers.map(|b| b.size())))
            {
                state.focus.stale += 1;
                if status == READY {
                    job.storage.unmap();
                }
                return None;
            }
            if status == FAILED {
                return state.focus.reject(key, "mapping failed");
            }
            let result = {
                let mapped = job.storage.slice(..).get_mapped_range();
                match mapped {
                    Ok(view) => promote(
                        &mut state,
                        &self.budget,
                        key,
                        job.identity,
                        &job.batch,
                        &view,
                    ),
                    Err(_) => Err("mapped source unavailable"),
                }
            };
            job.storage.unmap();
            match result {
                Err(reason) => return state.focus.reject(key, reason),
                Ok(Admission::Deferred) => {
                    state.focus.deferred_capacity += 1;
                    return None;
                }
                Ok(Admission::Installed) => {}
            }
            // Rebuild links before any capture uses the newly registered
            // projection. Unchanged projections retain their physical IDs.
            let eye = state.eye;
            queue.write_buffer(
                &self.buffer,
                COUNTER_BYTES,
                bytemuck::cast_slice(&state.directory(eye)),
            );
            return None;
        }
        if state.pending || n == 0 {
            return None;
        }
        let eye = state.eye;
        let mut requests: Vec<_> = state.candidates[..n]
            .iter()
            .filter_map(|owner| {
                let Owner::Static(key) = owner.owner else {
                    return None;
                };
                if !(eligible(key) || matches!(key, RtKey::Cell(..)))
                    || state.plans.get(&key).is_some_and(|p| !p.cards.is_empty())
                {
                    return None;
                }
                Some((*owner, key, source(key)?))
            })
            .collect();
        requests.sort_by(|a, b| {
            let distance = |i: Instance| eye.distance_squared(eye.clamp(i.min, i.max));
            distance(a.0).total_cmp(&distance(b.0))
        });
        for (identity, key, geoms) in requests {
            if !selected_source(key, geoms) {
                return state.focus.reject(key, "unsupported static cell geometry");
            }
            if buffers
                .iter()
                .any(|b| !b.usage().contains(wgpu::BufferUsages::COPY_SRC))
            {
                return state.focus.reject(key, "arena is not readable");
            }
            let Some(batch) = Batch::new(geoms, buffers.map(|b| b.size())) else {
                return state.focus.reject(key, "invalid or oversized source range");
            };
            if evictions(&state, &self.budget, batch.triangles).is_none() {
                state.focus.deferred_capacity += 1;
                continue;
            }
            state.focus.pending =
                Some(Pending::request(device, enc, buffers, key, identity, batch));
            state.focus.requested += 1;
            break;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Card, Plan, Reservation};
    use super::*;
    use crate::rt_gi::lumen::scene as atlas;
    use glam::Vec3;

    fn geometry() -> RtGeom {
        RtGeom {
            base_vertex: 0,
            first_index: 0,
            vertex_count: 4,
            index_count: 6,
            kind: crate::scene::ObjectKind::Model as u32,
            material: 0,
        }
    }

    fn plane(x: f32) -> ([Vertex; 4], [u32; 6]) {
        let vertices =
            [[x, 0., 0.], [x + 2., 0., 0.], [x + 2., 2., 0.], [x, 2., 0.]].map(|pos| Vertex {
                pos,
                normal: 0x7f0000,
                color: 0xffffff,
            });
        (vertices, [0, 1, 2, 0, 2, 3])
    }

    #[test]
    fn lumen_surface_cache_focus_preserves_geometry_order_and_rejects_unbounded_spans() {
        let geoms = [
            RtGeom {
                base_vertex: 12,
                first_index: 50,
                ..geometry()
            },
            RtGeom {
                base_vertex: 1,
                first_index: 2,
                ..geometry()
            },
            RtGeom {
                base_vertex: 14,
                first_index: 56,
                ..geometry()
            },
        ];
        let batch = Batch::new(&geoms, [360, 248]).unwrap();
        assert_eq!(batch.vertex_bytes, 10 * 20);
        assert_eq!(batch.bytes, 10 * 20 + 18 * 4);
        assert_eq!(batch.geoms[0].base_vertex, 4);
        assert_eq!(batch.geoms[1].base_vertex, 0);
        assert_eq!(batch.geoms[2].base_vertex, 6);
        assert_eq!(batch.geoms[0].first_index, 6);
        assert_eq!(batch.geoms[1].first_index, 0);
        assert_eq!(batch.geoms[2].first_index, 12);
        assert!(Batch::new(&geoms, [359, 248]).is_none());
        assert!(Batch::new(&geoms, [360, 247]).is_none());
        for geometry in [
            RtGeom {
                base_vertex: u32::MAX,
                ..geometry()
            },
            RtGeom {
                vertex_count: MAX_ELEMENTS + 1,
                ..geometry()
            },
            RtGeom {
                index_count: MAX_ELEMENTS + 3,
                ..geometry()
            },
        ] {
            assert!(Batch::new(&[geometry], [u64::MAX; 2]).is_none());
        }
    }

    #[test]
    fn lumen_surface_cache_focus_cell_requires_exact_opaque_registered_spans_and_bounds() {
        use crate::scene::ObjectKind;
        let key = RtKey::Cell(-4, 3);
        let g = RtGeom {
            kind: ObjectKind::Building as u32,
            ..geometry()
        };
        let (vertices, indices) = plane(0.);
        let src = Source {
            vertices: &vertices,
            indices: &indices,
            vertex_at: 0,
            index_at: 0,
        };
        let budget = Arc::new(Budget::default());
        let max = Vec3::new(2., 2., 0.);
        assert!(
            src.plan(Some(&budget), key, &[g], Vec3::ZERO, max)
                .is_none(),
            "unselected cells cannot reserve startup space"
        );
        assert_eq!(budget.describe()["sources_including_pending"], 0);
        let batch = Batch::new(&[g], [160, 48]).unwrap();
        assert!(batch.matches(key, &[g], [160, 48]));
        for foreign in [
            RtGeom { material: 9, ..g },
            RtGeom {
                kind: ObjectKind::Terrain as u32,
                ..g
            },
            RtGeom {
                base_vertex: 4,
                ..g
            },
            RtGeom {
                first_index: 6,
                ..g
            },
            RtGeom {
                vertex_count: 3,
                ..g
            },
            RtGeom {
                index_count: 3,
                ..g
            },
        ] {
            assert!(!batch.matches(key, &[foreign], [160, 48]));
        }
        for kind in [
            ObjectKind::Terrain,
            ObjectKind::Street,
            ObjectKind::StreetPaint,
            ObjectKind::Landmark,
            ObjectKind::LandmarkNoShadow,
            ObjectKind::Structure,
            ObjectKind::StructureDeck,
        ] {
            assert!(selected_source(
                key,
                &[
                    g,
                    RtGeom {
                        kind: kind as u32,
                        ..g
                    }
                ]
            ));
        }
        for kind in [ObjectKind::Model as u32, ObjectKind::Sea as u32, 1 << 31] {
            assert!(
                !selected_source(key, &[g, RtGeom { kind, ..g }]),
                "unsupported ranges cannot produce a partial cell"
            );
        }
        assert!(!selected_source(RtKey::StreetFar(4), &[g]));

        let owner = Instance {
            slot: 0,
            custom: 7,
            min: Vec3::ZERO,
            max,
            owner: Owner::Static(key),
        };
        let mut state = Resident::default();
        state.candidates.push(owner);
        state.directory(Vec3::Z);
        let mut bytes = bytemuck::cast_slice(&vertices).to_vec();
        bytes.extend_from_slice(bytemuck::cast_slice(&indices));
        for stale in [
            Instance { slot: 1, ..owner },
            Instance { custom: 8, ..owner },
            Instance {
                owner: Owner::Static(RtKey::Cell(-4, 4)),
                ..owner
            },
        ] {
            assert!(promote(&mut state, &budget, key, stale, &batch, &bytes).is_err());
        }
        let mut bad = bytes.clone();
        bad[..4].copy_from_slice(&(-1f32).to_ne_bytes());
        assert!(promote(&mut state, &budget, key, owner, &batch, &bad).is_err());
        bad.clone_from(&bytes);
        bad[batch.vertex_bytes as usize..][..4].copy_from_slice(&4u32.to_ne_bytes());
        assert!(promote(&mut state, &budget, key, owner, &batch, &bad).is_err());
        assert!(state.plans.is_empty());
        assert_eq!(
            promote(&mut state, &budget, key, owner, &batch, &bytes).unwrap(),
            Admission::Installed
        );
        state.directory(Vec3::Z);
        assert_eq!(state.clustered, 1);
        assert_eq!(state.focus.cells_restored, 1);
    }

    #[test]
    fn lumen_surface_cache_focus_camera_admits_near_source_and_keeps_selected_and_pending_plans() {
        let budget = Arc::new(Budget::default());
        let mut state = Resident::default();
        let mesh = |i: u32| {
            let min = Vec3::X * (4. * i as f32);
            Instance {
                slot: i,
                custom: i,
                min,
                max: min + Vec3::new(2., 2., 0.),
                owner: Owner::Static(RtKey::Model(i)),
            }
        };
        let far = atlas::MESHES;
        state.candidates.extend((0..=far).map(mesh));
        // Two full reservations belong to the ends of this line of
        // meshes. They alternate as the camera moves along it.
        for i in [0, far] {
            let owner = mesh(i);
            let reservation = Reservation::take(&budget, 2).unwrap();
            state.plans.insert(
                RtKey::Model(i),
                Arc::new(Plan {
                    cards: vec![Card {
                        center: owner.min + Vec3::ONE,
                        extent: Vec3::ONE,
                        score: 1.,
                        face: 5,
                        near: 0,
                    }],
                    reservation,
                    reason: "registered",
                    limited_projection: false,
                    triangles: 2,
                    dropped: 0,
                    model: 1,
                    kit: 0,
                    material_range: None,
                }),
            );
        }
        let mut pending = Vec::new();
        while let Some(r) = Reservation::take(&budget, 2) {
            pending.push(r);
        }
        assert_eq!(budget.describe()["projected_cells"], RESIDENT_CELLS);
        let batch = Batch::new(&[geometry()], [80, 24]).unwrap();
        let admit = |state: &mut Resident, i| {
            let identity = mesh(i);
            let (vertices, indices) = plane(identity.min.x);
            let mut bytes = bytemuck::cast_slice(&vertices).to_vec();
            bytes.extend_from_slice(bytemuck::cast_slice(&indices));
            promote(state, &budget, RtKey::Model(i), identity, &batch, &bytes).unwrap();
        };
        state.directory(Vec3::ZERO);
        let guard = state.plans[&RtKey::Model(far)].clone();
        assert!(
            !room(&mut state, &budget, 2),
            "shared plan must not be evicted"
        );
        drop(guard);
        admit(&mut state, 1);
        state.directory(Vec3::ZERO);
        assert_eq!(state.clustered, 2);
        assert!(!state.plans.contains_key(&RtKey::Model(far)));
        assert_eq!(state.focus.evicted, 1);
        let right = mesh(far).min;
        state.directory(right);
        admit(&mut state, far);
        state.directory(right);
        assert_eq!(state.clustered, 2);
        assert!(!state.plans.contains_key(&RtKey::Model(0)));
        assert!(state.plans[&RtKey::Model(far)].cards[0].center.x >= right.x);
        assert_eq!(state.focus.evicted, 2);
        assert_eq!(state.focus.restored, 2);
        assert_eq!(
            budget.describe()["sources_including_pending"],
            pending.len() + 2
        );
        assert!(budget.0.lock().unwrap().cells <= RESIDENT_CELLS);
    }

    #[test]
    fn lumen_surface_cache_focus_gpu_drops_replaced_source_and_restores_selected_once() {
        use crate::look::{self, ShaderFeatures};
        use crate::rt_scene::{RtScene, RtSceneInit};
        use wgpu::{BufferUsages as B, util::DeviceExt};
        let Some(ctx) = crate::rt_scene::test_context() else {
            return;
        };
        look::with_shader_features(
            ShaderFeatures {
                rt_gi: true,
                surface_lighting: true,
                ..ShaderFeatures::NONE
            },
            || {
                atlas::with_lumen_surface_cache(true, || {
                    let (d, q) = (&ctx.device, &ctx.queue);
                    let upload = |contents: &[u8], usage| {
                        d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: None,
                            contents,
                            usage,
                        })
                    };
                    let (vertices, indices) = plane(0.);
                    let usage = B::STORAGE | B::BLAS_INPUT | B::COPY_SRC;
                    let vb = upload(bytemuck::cast_slice(&vertices), usage);
                    let ib = upload(bytemuck::cast_slice(&indices), usage);
                    let mat = upload(&[0; 256], B::STORAGE);
                    let look = upload(&[0; look::LOOK_UNIFORM_BYTES as usize], B::UNIFORM);
                    let create = |vb: &wgpu::Buffer| {
                        RtScene::new(
                            d,
                            q,
                            RtSceneInit {
                                vertex_buf: vb,
                                index_buf: &ib,
                                material_buf: &mat,
                                look_buf: &look,
                                kit_albedo_view: None,
                                kit_orm_view: None,
                                kit_normal_view: None,
                                kit_layers: 1,
                            },
                        )
                    };
                    let publish = |scene: &RtScene| {
                        scene.add(
                            RtKey::StaticModel(1),
                            vec![geometry()],
                            Vec3::ZERO,
                            Vec3::new(2., 2., 0.),
                        )
                    };
                    let draw = |scene: &RtScene| {
                        let mut enc = d.create_command_encoder(&Default::default());
                        scene.update(&mut enc, Vec3::Z);
                        scene.refresh_lumen_surface_cache(&mut enc, None);
                        q.submit([enc.finish()]);
                        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                        scene.lumen_surface_cache_stats()["page_budget"].clone()
                    };
                    let scene = create(&vb);
                    let frame = || draw(&scene);
                    publish(&scene);
                    let cold = frame();
                    assert_eq!(cold["clustered"], 0);
                    assert_eq!(cold["selected_sources"]["pending_bytes"], 104);
                    publish(&scene); // equal slots, ranges and bounds. Different registration.
                    let stale = frame();
                    assert_eq!(stale["clustered"], 0);
                    assert_eq!(stale["selected_sources"]["stale"], 1);
                    assert_eq!(stale["selected_sources"]["replaced_in_flight"], 1);
                    assert_eq!(frame()["selected_sources"]["requested"], 2);
                    for _ in 0..2 {
                        let warm = frame();
                        assert_eq!(warm["clustered"], 1);
                        assert_eq!(warm["selected_sources"]["pending_bytes"], 0);
                        assert_eq!(warm["selected_sources"]["restored"], 1);
                        assert_eq!(warm["selected_sources"]["requested"], 2);
                    }
                    drop(scene);

                    // A pending upload can pin the whole card budget, or
                    // claim the last slot after a GPU copy was scheduled.
                    // Neither case permanently rejects this registration.
                    let city = create(&vb);
                    let cell = RtKey::Cell(0, 0);
                    let wall = RtGeom {
                        kind: crate::scene::ObjectKind::Building as u32,
                        ..geometry()
                    };
                    let max = Vec3::new(2., 2., 0.);
                    let src = Source {
                        vertices: &vertices,
                        indices: &indices,
                        vertex_at: 0,
                        index_at: 0,
                    };
                    assert!(
                        city.prepare_cards(cell, &[wall], Vec3::ZERO, max, src)
                            .is_none()
                    );
                    let plan = city
                        .prepare_cards(RtKey::Model(9), &[geometry()], Vec3::ZERO, max, src)
                        .unwrap();
                    let budget = plan.reservation.budget.clone();
                    drop(plan);
                    let mut pinned = Vec::new();
                    while let Some(r) = Reservation::take(&budget, 2) {
                        pinned.push(r);
                    }
                    city.add(cell, vec![wall], Vec3::ZERO, max);
                    for _ in 0..2 {
                        let waiting = draw(&city);
                        assert_eq!(waiting["outer_fallback"], 6);
                        assert_eq!(waiting["selected_sources"]["requested"], 0);
                        assert_eq!(waiting["selected_sources"]["rejected"], 0);
                    }
                    drop(pinned.remove(0));
                    assert_eq!(draw(&city)["selected_sources"]["requested"], 1);
                    let racing = Reservation::take(&budget, 2).unwrap();
                    let held = draw(&city);
                    assert_eq!(held["outer_fallback"], 6);
                    assert_eq!(held["selected_sources"]["pending_bytes"], 0);
                    assert_eq!(held["selected_sources"]["deferred_capacity"], 3);
                    assert_eq!(draw(&city)["selected_sources"]["requested"], 1);
                    drop(racing);
                    assert_eq!(draw(&city)["selected_sources"]["requested"], 2);
                    let ready = draw(&city);
                    assert_eq!(ready["clustered"], 1);
                    assert_eq!(ready["selected_sources"]["cells_restored"], 1);
                    assert_eq!(ready["selected_sources"]["rejected"], 0);
                    assert_eq!(draw(&city)["selected_sources"]["requested"], 2);
                    drop(city);
                    drop(pinned);

                    // A legacy arena remains usable. One refusal per registration
                    // leaves the existing outer projection in place indefinitely.
                    let unreadable =
                        upload(bytemuck::cast_slice(&vertices), B::STORAGE | B::BLAS_INPUT);
                    let scene = create(&unreadable);
                    publish(&scene);
                    for _ in 0..2 {
                        let fallback = draw(&scene);
                        assert_eq!(fallback["clustered"], 0);
                        assert_eq!(fallback["outer_fallback"], 6);
                        assert_eq!(fallback["selected_sources"]["requested"], 0);
                        assert_eq!(fallback["selected_sources"]["rejected"], 1);
                        assert_eq!(
                            fallback["selected_sources"]["last_rejection"],
                            "arena is not readable"
                        );
                    }
                })
            },
        );
    }
}
