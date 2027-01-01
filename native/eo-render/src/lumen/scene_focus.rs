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

fn room(state: &mut Resident, budget: &Budget, triangles: usize) -> bool {
    let selected = &state.candidates[..state.meshes as usize];
    loop {
        // Never drop reservations under the budget lock. Pending uploads
        // and region-owned plans are charged even if not in this directory.
        let fits = {
            let used = budget.0.lock().unwrap();
            used.count < MAX_SOURCES
                && used.triangles + triangles <= RESIDENT_TRIANGLES
                && used.cells + MAX_PROJECTED_CELLS <= RESIDENT_CELLS
        };
        if fits {
            return true;
        }
        let drop_key = state
            .plans
            .iter()
            .filter(|(key, p)| {
                !p.cards.is_empty() && Arc::strong_count(p) == 1 && !protected(selected, **key)
            })
            .max_by_key(|(_, p)| p.reservation.cells)
            .map(|(&k, _)| k);
        let Some(key) = drop_key else { return false };
        state.plans.remove(&key);
        state.focus.evicted += 1;
    }
}

#[derive(Default)]
pub(in super::super) struct Focus {
    pending: Option<Pending>,
    requested: u64,
    replaced: u64,
    last_rejection: Option<&'static str>,
    evicted: u64,
    restored: u64,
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
struct Batch {
    copies: Vec<(usize, u64, u64)>,
    geoms: Vec<RtGeom>,
    vertex_bytes: u64,
    bytes: u64,
    triangles: usize,
}

impl Batch {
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
        })
    }
}

fn promote(
    state: &mut Resident,
    budget: &Arc<Budget>,
    key: RtKey,
    owner: Instance,
    batch: &Batch,
    bytes: &[u8],
) -> Result<(), &'static str> {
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
    if !room(state, budget, batch.triangles) {
        return Err("no evictable card plan");
    }
    let plan = source
        .plan(Some(budget), key, &batch.geoms, owner.min, owner.max)
        .ok_or("registration refused")?;
    if plan.cards.is_empty() {
        return Err(plan.reason);
    }
    state.plans.insert(key, plan.into());
    state.focus.restored += 1;
    Ok(())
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
                || source(key).is_none()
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
            if let Err(reason) = result {
                return state.focus.reject(key, reason);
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
        let (identity, key, geoms) = state.candidates[..n]
            .iter()
            .filter_map(|owner| {
                let Owner::Static(key) = owner.owner else {
                    return None;
                };
                if !eligible(key) || state.plans.get(&key).is_some_and(|p| !p.cards.is_empty()) {
                    return None;
                }
                Some((*owner, key, source(key)?))
            })
            .min_by(|a, b| {
                let distance = |i: Instance| eye.distance_squared(eye.clamp(i.min, i.max));
                distance(a.0).total_cmp(&distance(b.0))
            })?;
        if buffers
            .iter()
            .any(|b| !b.usage().contains(wgpu::BufferUsages::COPY_SRC))
        {
            return state.focus.reject(key, "arena is not readable");
        }
        let Some(batch) = Batch::new(geoms, buffers.map(|b| b.size())) else {
            return state.focus.reject(key, "invalid or oversized source range");
        };
        state.focus.pending = Some(Pending::request(device, enc, buffers, key, identity, batch));
        state.focus.requested += 1;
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
