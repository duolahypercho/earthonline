//! Rail infrastructure shares the city's traced scene. A station bay's taper and
//! the mitres at a bend cannot be expressed by the rigid train's instance matrix.
//! Refit the affected static cells from the very poses sent to ag_pose instead.
use crate::{
    Renderer,
    kit::RangeAlloc,
    landmarks::pack_colour,
    rt_scene::{RtGeom, RtKey},
    scene::{ObjectKind, Vertex},
};
use eo_agents::{GpuAgent, GpuMesh, library::Library, rail};
use eo_assets::glb::{pack_normal, unpack_normal};
use glam::Vec3;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

const VERTEX: u64 = size_of::<Vertex>() as u64;
const INDEX: u64 = size_of::<u32>() as u64;
// <8 MiB total at full capacity. The existing BLAS and TLAS budgets still apply.
const VERTICES: u32 = 256 * 1024;
const INDICES: u32 = 768 * 1024;
const EMBEDDED: u32 = 0xff00_0000;
const PAIRED: u32 = 0xff80_0000;
type Cell = [i32; 3];

fn cell(p: Vec3) -> Cell {
    (p / 16.).floor().as_ivec3().to_array()
}

fn key([x, y, z]: Cell) -> RtKey {
    RtKey::Rail(x, y, z)
}

// Keep only data that changes the fitted mesh. In particular, the wear bit,
// legend address, clock and animated door state do not move the infrastructure.
fn canonical(a: &GpuAgent) -> Option<GpuAgent> {
    let kind = a.clip & 255;
    if !matches!(
        kind,
        rail::MODULE | rail::ENTRANCE | rail::GANTRY | rail::SIGN
    ) || a.scale <= 0.
        || !a.scale.is_finite()
        || !a.rot.iter().chain(&a.pos).all(|v| v.is_finite())
    {
        return None;
    }
    let mut p = GpuAgent {
        pos: a.pos,
        model: a.model,
        rot: a.rot,
        scale: a.scale,
        clip: if a.clip >> 21 != 0 {
            a.clip & !256
        } else {
            kind
        },
        ..Default::default()
    };
    if kind != rail::SIGN {
        p.steer = a.steer;
    }
    if kind == rail::MODULE {
        if a.color == EMBEDDED || (a.clip >> 21 != 0 && a.color & 0xffc0_0000 == PAIRED) {
            p.color = a.color;
        }
        p.speed = a.speed;
        p.clip_phase = a.clip_phase;
    }
    (p.steer.is_finite() && p.speed.is_finite() && p.clip_phase.is_finite()).then_some(p)
}

// Mirrors the rail branch of agents_common.wgsl::ag_pose. The longitudinal
// coordinate used for end fitting is always the authored one, before scaling.
fn fit(a: &GpuAgent, v: &Vertex, embedded: bool) -> Vertex {
    let mut p = Vec3::from(v.pos);
    let mut n = unpack_normal(v.normal);
    let z = p.z;
    let kind = a.clip & 255;
    if a.clip >> 21 != 0 {
        let hinge = ((a.clip >> 9) & 4095) as f32 * 0.001;
        let ratio = if kind == rail::MODULE && a.color & 0xffc0_0000 == PAIRED {
            let near = (a.color & 2047) as f32;
            let far = ((a.color >> 11) & 2047) as f32;
            (near + (far - near) * (z * 0.125 + 0.5).clamp(0., 1.)) / 2047.
        } else {
            (a.clip >> 21) as f32 / 2047.
        };
        p.x = p.x.min(hinge) + (p.x - hinge).max(0.) * ratio;
    }
    match kind {
        rail::MODULE => {
            if a.color == EMBEDDED && embedded {
                p = Vec3::ZERO;
            }
            p.z *= a.steer;
            if z.abs() >= 3.999 {
                p.z += p.x * if z > 0. { a.clip_phase } else { a.speed };
            }
        }
        rail::ENTRANCE => {
            p.z *= a.steer;
            n.z /= a.steer.max(0.01);
        }
        rail::GANTRY => {
            p.x *= a.steer;
            n.x /= a.steer.max(0.01);
        }
        _ => {}
    }
    let q = Vec3::new(a.rot[0], a.rot[1], a.rot[2]);
    let rotate = |v: Vec3| {
        let t = 2. * q.cross(v);
        v + a.rot[3] * t + q.cross(t)
    };
    Vertex {
        pos: (Vec3::from(a.pos) + rotate(p * a.scale)).to_array(),
        normal: pack_normal(rotate(n)),
        color: v.color,
    }
}

struct Mesh {
    vertices: Vec<(Vertex, bool)>,
    indices: Vec<u32>,
}

impl Mesh {
    fn read(lib: &Library, mesh: &GpuMesh, remaining: &mut usize) -> Option<Self> {
        // glass_first/glass_count are a separate draw. Never register glazing as
        // opaque. Reject stale offsets and pathological spans before allocating.
        if mesh.index_count < 3 || mesh.index_count > INDICES || mesh.index_count % 3 != 0 {
            return None;
        }
        let indices = lib.indices.get(
            mesh.first_index as usize..mesh.first_index.checked_add(mesh.index_count)? as usize,
        )?;
        let count = indices.iter().max()?.checked_add(1)?;
        if count > VERTICES {
            return None;
        }
        let src = lib
            .vertices
            .get(usize::try_from(mesh.base_vertex).ok()?..)?
            .get(..count as usize)?;
        let bytes = size_of_val(indices) + src.len() * size_of::<(Vertex, bool)>();
        let left = remaining.checked_sub(bytes)?;
        let mut vertices = Vec::with_capacity(src.len());
        for v in src {
            let m = lib.materials.get((v.tag & 0xffff) as usize)?;
            if !Vec3::from(v.pos).is_finite() || !m.base.iter().all(|x| x.is_finite()) {
                return None;
            }
            vertices.push((
                Vertex {
                    pos: v.pos,
                    normal: u32::from_le_bytes(v.normal.map(|c| c as u8)),
                    color: pack_colour(&m.base),
                },
                v.tag & (1 << 20) != 0,
            ));
        }
        *remaining = left;
        Some(Self {
            vertices,
            indices: indices.to_vec(),
        })
    }
}

#[derive(Default)]
struct Feed {
    suspended: bool,
    revision: u64,
    poses: Vec<GpuAgent>,
    scratch: Vec<GpuAgent>,
}

pub(crate) struct RailSources {
    // A replacement library may reuse every numeric model and pose ID.
    generation: Arc<()>,
    models: Vec<Option<Mesh>>,
    feed: Mutex<Feed>,
}

impl RailSources {
    pub(crate) fn new(lib: &Library, enabled: bool) -> Option<Self> {
        if !enabled {
            return None;
        }
        let mut remaining = 32 * 1024 * 1024;
        let models: Vec<_> = lib
            .models
            .iter()
            .map(|model| {
                if model.class != eo_agents::CLASS_VEHICLE
                    || model.skeleton != rail::RAIL
                    || rail::is_rolling_stock(model)
                {
                    return None;
                }
                Mesh::read(
                    lib,
                    lib.meshes.get(model.meshes[0] as usize)?,
                    &mut remaining,
                )
            })
            .collect();
        models.iter().any(Option::is_some).then(|| Self {
            generation: Arc::new(()),
            models,
            feed: Mutex::default(),
        })
    }

    /// A frozen still can switch effects after the camera's only upload.
    /// If tracing was suspended for that upload, the motion buffer retains
    /// the exact submitted pose. Recover it once, without advancing time.
    pub(crate) fn needs_current_pose(&self) -> bool {
        let f = self.feed.lock().unwrap();
        f.suspended && f.poses.is_empty()
    }

    pub(crate) fn resume(&self, submitted: &[GpuAgent]) {
        self.feed.lock().unwrap().suspended = false;
        self.observe(submitted);
    }

    pub(crate) fn observe(&self, agents: &[GpuAgent]) {
        let mut feed = self.feed.lock().unwrap();
        // A live A/B can switch back on without any intervening upload.
        // Retain that snapshot, but invalidate it if the game advances while
        // tracing is off. Resume from the next fresh upload in that case.
        if feed.suspended {
            if !feed.poses.is_empty() {
                feed.poses.clear();
                feed.revision = feed.revision.wrapping_add(1);
            }
            return;
        }
        let Feed {
            revision,
            poses,
            scratch,
            ..
        } = &mut *feed;
        scratch.clear();
        scratch.extend(agents.iter().filter_map(|a| {
            self.models.get(a.model as usize)?.as_ref()?;
            canonical(a)
        }));
        if scratch != poses {
            std::mem::swap(poses, scratch);
            *revision = revision.wrapping_add(1);
        }
    }
}

#[derive(Clone, Copy)]
struct Plan {
    first_v: u32,
    first_i: u32,
    vertices: u32,
    indices: u32,
}

impl Plan {
    fn new(vb: u64, ib: u64, limit: u64) -> Option<Self> {
        // These offsets follow the public streamer capacities AND the optional
        // cluster draw reservations. Neither allocator ever sees the extra space.
        if vb % VERTEX != 0 || ib % INDEX != 0 {
            return None;
        }
        let first_v = u32::try_from(vb / VERTEX).ok()?;
        let first_i = u32::try_from(ib / INDEX).ok()?;
        let vertices = (limit.checked_sub(vb)? / VERTEX).min(u64::from(VERTICES)) as u32;
        let indices = (limit.checked_sub(ib)? / INDEX).min(u64::from(INDICES)) as u32;
        if vertices < 4096 || indices < 6144 || first_v.checked_add(vertices)? > i32::MAX as u32 {
            return None;
        }
        first_i.checked_add(indices)?;
        Some(Self {
            first_v,
            first_i,
            vertices,
            indices,
        })
    }

    fn bytes(self) -> (u64, u64) {
        (
            u64::from(self.first_v + self.vertices) * VERTEX,
            u64::from(self.first_i + self.indices) * INDEX,
        )
    }

    fn valid(self, vb: u64, ib: u64, public_v: u32, public_i: u32) -> bool {
        self.bytes() == (vb, ib) && public_v <= self.first_v && public_i <= self.first_i
    }
}

struct Batch {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    min: Vec3,
    max: Vec3,
}

impl Batch {
    fn fit(models: &[Option<Mesh>], poses: &[GpuAgent]) -> Option<Self> {
        let mut out = Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        };
        for a in poses {
            let mesh = models.get(a.model as usize)?.as_ref()?;
            let base = u32::try_from(out.vertices.len()).ok()?;
            if out.vertices.len() + mesh.vertices.len() > VERTICES as usize
                || out.indices.len() + mesh.indices.len() > INDICES as usize
            {
                return None;
            }
            for (v, embedded) in &mesh.vertices {
                let fitted = fit(a, v, *embedded);
                let p = Vec3::from(fitted.pos);
                if !p.is_finite() {
                    return None;
                }
                out.min = out.min.min(p);
                out.max = out.max.max(p);
                out.vertices.push(fitted);
            }
            for tri in mesh.indices.chunks_exact(3) {
                if a.color == EMBEDDED && tri.iter().all(|&i| mesh.vertices[i as usize].1) {
                    continue;
                }
                out.indices.extend(tri.iter().map(|i| base + i));
            }
        }
        (!out.indices.is_empty()).then_some(out)
    }
}

struct Resident {
    poses: Vec<GpuAgent>,
    geom: RtGeom,
}

struct Cache {
    generation: Option<Arc<()>>,
    last: Option<(Cell, u64)>,
    cells: BTreeMap<Cell, Resident>,
    vertices: RangeAlloc,
    indices: RangeAlloc,
}

impl Cache {
    fn new(plan: Plan) -> Self {
        Self {
            generation: None,
            last: None,
            cells: BTreeMap::new(),
            vertices: RangeAlloc::new(plan.vertices),
            indices: RangeAlloc::new(plan.indices),
        }
    }

    fn allocate(&mut self, plan: Plan, vertices: u32, indices: u32) -> Option<RtGeom> {
        let v = self.vertices.alloc(vertices)?;
        let Some(i) = self.indices.alloc(indices) else {
            self.vertices.free(v, vertices);
            return None;
        };
        // StructureDeck uses the shared sRGB vertex-colour hit path.
        Some(RtGeom {
            base_vertex: plan.first_v + v,
            vertex_count: vertices,
            first_index: plan.first_i + i,
            index_count: indices,
            material: 0,
            kind: ObjectKind::StructureDeck as u32,
        })
    }

    fn sync(
        &mut self,
        plan: Plan,
        active: Option<(&RailSources, Cell)>,
        mut remove: impl FnMut(RtKey),
        mut upload: impl FnMut(RtKey, RtGeom, Batch),
    ) {
        let Some((src, eye)) = active else {
            if self.generation.is_some() {
                for &c in self.cells.keys() {
                    remove(key(c));
                }
                *self = Self::new(plan);
            }
            return;
        };
        let replaced = self
            .generation
            .as_ref()
            .is_none_or(|old| !Arc::ptr_eq(old, &src.generation));
        let mut feed = src.feed.lock().unwrap();
        feed.suspended = false;
        let stamp = (eye, feed.revision);
        if !replaced && self.last == Some(stamp) {
            return;
        }
        let mut desired: BTreeMap<Cell, Vec<GpuAgent>> = BTreeMap::new();
        for a in &feed.poses {
            let c = cell(Vec3::from(a.pos));
            if c.iter().zip(eye).all(|(x, y)| x.abs_diff(y) <= 2) {
                desired.entry(c).or_default().push(*a);
            }
        }
        drop(feed);
        self.generation = Some(src.generation.clone());
        self.last = Some(stamp);
        // Preserve stable BLAS keys as the train moves and the feed reorders.
        // Select complete cells nearest first before freeing/filling any slots.
        let mut order: Vec<_> = desired.keys().copied().collect();
        order.sort_by_key(|c| {
            c.iter()
                .zip(eye)
                .map(|(x, y)| x.abs_diff(y).pow(2))
                .sum::<u32>()
        });
        let (mut nv, mut ni) = (plan.vertices as usize, plan.indices as usize);
        for c in &order {
            let poses = desired.get_mut(c).unwrap();
            poses.sort_unstable_by(|a, b| bytemuck::bytes_of(a).cmp(bytemuck::bytes_of(b)));
            poses.dedup();
            let (mut v, mut i) = (0, 0);
            for a in poses.iter() {
                let m = src.models[a.model as usize].as_ref().unwrap();
                v += m.vertices.len();
                i += m.indices.len();
            }
            if v > nv || i > ni {
                desired.remove(c);
            } else {
                nv -= v;
                ni -= i;
            }
        }
        self.cells.retain(|c, old| {
            if !replaced && desired.get(c) == Some(&old.poses) {
                desired.remove(c);
                return true;
            }
            remove(key(*c));
            let g = &old.geom;
            self.vertices
                .free(g.base_vertex - plan.first_v, g.vertex_count);
            self.indices
                .free(g.first_index - plan.first_i, g.index_count);
            false
        });
        for (rank, &c) in order.iter().enumerate() {
            let Some(poses) = desired.remove(&c) else {
                continue;
            };
            let Some(batch) = Batch::fit(&src.models, &poses) else {
                continue;
            };
            let (v, i) = (batch.vertices.len() as u32, batch.indices.len() as u32);
            let geom = if let Some(g) = self.allocate(plan, v, i) {
                g
            } else {
                // Two free spans can have room in total and still strand a
                // nearer platform. Trial releasing farther cells first. Leave
                // their BLAS untouched if even that would not free enough.
                let saved = (self.vertices.clone(), self.indices.clone());
                let mut displaced = Vec::new();
                let mut slot = None;
                for far in order[rank + 1..].iter().rev() {
                    let Some(old) = self.cells.get(far) else {
                        continue;
                    };
                    let g = old.geom;
                    self.vertices
                        .free(g.base_vertex - plan.first_v, g.vertex_count);
                    self.indices
                        .free(g.first_index - plan.first_i, g.index_count);
                    displaced.push(*far);
                    slot = self.allocate(plan, v, i);
                    if slot.is_some() {
                        break;
                    }
                }
                let Some(g) = slot else {
                    (self.vertices, self.indices) = saved;
                    continue;
                };
                for far in displaced {
                    remove(key(far));
                    desired.insert(far, self.cells.remove(&far).unwrap().poses);
                }
                g
            };
            upload(key(c), geom, batch);
            self.cells.insert(c, Resident { poses, geom });
        }
    }
}

pub(crate) struct RailTrace {
    plan: Plan,
    cache: Mutex<Cache>,
}

impl RailTrace {
    pub(crate) fn reserve(enabled: bool, limits: &wgpu::Limits, vb: u64, ib: u64) -> Option<Self> {
        if !enabled {
            return None;
        }
        let limit = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let plan = Plan::new(vb, ib, limit)?;
        Some(Self {
            plan,
            cache: Mutex::new(Cache::new(plan)),
        })
    }

    pub(crate) fn buffer_bytes(&self) -> (u64, u64) {
        self.plan.bytes()
    }
}

pub(crate) fn sync(r: &Renderer) {
    let (Some(trace), Some(scene)) = (&r.rail_traced, &r.rt_scene) else {
        return;
    };
    let active = (|| {
        let agents = r.agents.get()?;
        let src = agents.rail_traced.as_ref()?;
        if !r.look.rail_active()
            || !crate::lab::toggle_bool("rail_rt", r.look.options.rail_rt)
            || !trace.plan.valid(
                r.vertex_buf.size(),
                r.index_buf.size(),
                r.vertex_capacity,
                r.index_capacity,
            )
        {
            src.feed.lock().unwrap().suspended = true;
            return None;
        }
        let (_, eye, _, _) = r.look.current_camera()?;
        if !eye.is_finite() || eye.y > 420. {
            return None;
        }
        if src.needs_current_pose() {
            agents.resume_rail_tracing(src);
        }
        Some((src, cell(eye)))
    })();
    trace.cache.lock().unwrap().sync(
        trace.plan,
        active,
        |k| scene.remove(k),
        |k, geom, batch| {
            let vertices = bytemuck::cast_slice(&batch.vertices);
            let indices = bytemuck::cast_slice(&batch.indices);
            r.queue.write_buffer(
                &r.vertex_buf,
                u64::from(geom.base_vertex) * VERTEX,
                vertices,
            );
            r.queue
                .write_buffer(&r.index_buf, u64::from(geom.first_index) * INDEX, indices);
            r.note_streamed_bytes((vertices.len() + indices.len()) as u64);
            scene.add(k, vec![geom], batch.min, batch.max);
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::{AgentMaterial, AgentVertex, GpuModel};
    use glam::Quat;

    fn pose(kind: u32) -> GpuAgent {
        GpuAgent {
            clip: kind,
            steer: 1.,
            scale: 1.,
            rot: Quat::IDENTITY.to_array(),
            ..Default::default()
        }
    }

    fn vertex(x: f32, z: f32) -> Vertex {
        Vertex {
            pos: [x, 1., z],
            normal: pack_normal(Vec3::ONE),
            color: 0xff12_3456,
        }
    }

    fn close(v: Vertex, expected: Vec3) {
        assert!(
            Vec3::from(v.pos).abs_diff_eq(expected, 1e-5),
            "{v:?} vs {expected:?}"
        );
    }

    #[test]
    fn platform_tapers_before_scaling_and_mitres_only_at_full_length_ends() {
        let mut a = pose(rail::MODULE);
        a.clip |= (2000 << 9) | (2047 << 21);
        a.color = PAIRED | 1023 | (2047 << 11);
        a.steer = 0.75;
        a.speed = -0.125;
        a.clip_phase = 0.25;
        let near = 2. + 2. * 1023. / 2047.;
        close(
            fit(&a, &vertex(4., -4.), false),
            Vec3::new(near, 1., -3. - near * 0.125),
        );
        close(fit(&a, &vertex(4., 4.), false), Vec3::new(4., 1., 4.));
        close(
            fit(&a, &vertex(4., 0.), false),
            Vec3::new((4. + near) * 0.5, 1., 0.),
        );
        close(fit(&a, &vertex(1., 3.), false), Vec3::new(1., 1., 2.25));
        // A sign shares the platform hinge, not the track's end mitres.
        a.clip = rail::SIGN | (2000 << 9) | (1023 << 21);
        close(fit(&a, &vertex(4., 4.), false), Vec3::new(near, 1., 4.));
    }

    #[test]
    fn canopy_and_gantry_stretch_one_axis_then_rotate_into_the_same_world_frame() {
        let rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let p = Vec3::new(5., -18., 12.);
        for (kind, local, normal) in [
            (
                rail::ENTRANCE,
                Vec3::new(3., 1., 8.),
                Vec3::new(1., 1., 0.5),
            ),
            (rail::GANTRY, Vec3::new(6., 1., 4.), Vec3::new(0.5, 1., 1.)),
        ] {
            let a = GpuAgent {
                pos: p.to_array(),
                rot: rot.to_array(),
                scale: 1.25,
                steer: 2.,
                ..pose(kind)
            };
            let v = fit(&a, &vertex(3., 4.), false);
            close(v, p + rot * (local * 1.25));
            assert!(
                unpack_normal(v.normal)
                    .normalize()
                    .dot(rot * normal.normalize())
                    > 0.999
            );
            assert_eq!(v.color, 0xff12_3456);
        }
    }

    fn library() -> Library {
        let mut lib = Library::default();
        lib.materials.push(AgentMaterial {
            base: [0.75, 0.35, 0.04, 1.],
            ..Default::default()
        });
        for y in [0., 4., 8.] {
            for pos in [[-1., y, -4.], [1., y, -4.], [1., y, 4.]] {
                lib.vertices.push(AgentVertex {
                    pos,
                    normal: [0, 127, 0, 0],
                    tag: if y == 0. { 1 << 20 } else { 0 },
                    ..Default::default()
                });
            }
        }
        lib.indices = (0..9).collect();
        lib.meshes.push(GpuMesh {
            index_count: 6,
            glass_first: 6,
            glass_count: 3,
            ..Default::default()
        });
        let m = GpuModel {
            skeleton: rail::RAIL,
            class: eo_agents::CLASS_VEHICLE,
            ..Default::default()
        };
        lib.models.push(m);
        lib.models.push(GpuModel {
            pad: [rail::CAR, 0, 0, 0],
            ..m
        });
        lib
    }

    #[test]
    fn embedded_track_omits_the_city_rails_keeps_the_wires_and_excludes_glass_and_cars() {
        let lib = library();
        assert!(RailSources::new(&lib, false).is_none());
        let src = RailSources::new(&lib, true).unwrap();
        let mut a = pose(rail::MODULE);
        a.color = EMBEDDED;
        src.observe(&[a, GpuAgent { model: 1, ..a }, pose(rail::CAR)]);
        let feed = src.feed.lock().unwrap();
        assert_eq!(feed.poses.len(), 1);
        let b = Batch::fit(&src.models, &feed.poses).unwrap();
        assert_eq!(b.indices, [3, 4, 5]);
        assert!(
            b.indices
                .iter()
                .all(|&i| b.vertices[i as usize].pos[1] == 4.)
        );
        let normal = Batch::fit(&src.models, &[pose(rail::MODULE)]).unwrap();
        assert_eq!(normal.indices, [0, 1, 2, 3, 4, 5]);
        assert_eq!(normal.max.y, 4.);
    }

    fn update(
        cache: &mut Cache,
        plan: Plan,
        active: Option<(&RailSources, Cell)>,
    ) -> (Vec<RtKey>, Vec<RtKey>) {
        let (mut removed, mut added) = (Vec::new(), Vec::new());
        cache.sync(
            plan,
            active,
            |k| removed.push(k),
            |k, g, b| {
                assert_eq!(g.vertex_count as usize, b.vertices.len());
                assert_eq!(g.index_count as usize, b.indices.len());
                assert!(
                    g.base_vertex >= plan.first_v
                        && g.base_vertex + g.vertex_count <= plan.first_v + plan.vertices
                );
                assert!(
                    g.first_index >= plan.first_i
                        && g.first_index + g.index_count <= plan.first_i + plan.indices
                );
                assert!(b.indices.iter().all(|i| *i < g.vertex_count));
                added.push(k);
            },
        );
        (removed, added)
    }

    #[test]
    fn cache_refits_only_changed_cells_and_invalidates_on_reload_range_and_disable() {
        let plan = Plan::new(20_000, 4_000, 16 << 20).unwrap();
        let mut cache = Cache::new(plan);
        let src = RailSources::new(&library(), true).unwrap();
        let mut a = pose(rail::MODULE);
        let b = GpuAgent {
            pos: [-0.1, -1., 0.],
            ..a
        };
        let active = Some((&src, [0; 3]));
        src.observe(&[a, b]);
        assert_eq!(update(&mut cache, plan, active).1.len(), 2);
        a.anim = 100.;
        a.clip |= 256;
        src.observe(&[b, a]);
        assert_eq!(update(&mut cache, plan, active), (vec![], vec![]));
        a.steer = 1.1;
        src.observe(&[b, a]);
        assert_eq!(
            update(&mut cache, plan, active),
            (vec![key([0; 3])], vec![key([0; 3])])
        );
        let next = RailSources::new(&library(), true).unwrap();
        next.observe(&[b, a]);
        let (del, add) = update(&mut cache, plan, Some((&next, [0; 3])));
        assert_eq!((del.len(), add.len()), (2, 2));
        assert_eq!(
            update(&mut cache, plan, Some((&next, [2, 0, 0]))).0,
            [key([-1, -1, 0])]
        );
        assert_eq!(update(&mut cache, plan, None), (vec![key([0; 3])], vec![]));
        assert_eq!((cache.vertices.used, cache.indices.used), (0, 0));
        next.observe(&[]);
        assert_eq!(
            update(&mut cache, plan, Some((&next, [0; 3]))),
            (vec![], vec![])
        );
    }

    #[test]
    fn disabled_uploads_do_not_scan_or_replay_stale_poses() {
        let plan = Plan::new(20_000, 4_000, 16 << 20).unwrap();
        let mut cache = Cache::new(plan);
        let src = RailSources::new(&library(), true).unwrap();
        let active = Some((&src, [0; 3]));
        let a = pose(rail::MODULE);
        src.observe(&[a]);
        assert_eq!(update(&mut cache, plan, active).1.len(), 1);
        src.feed.lock().unwrap().suspended = true;
        update(&mut cache, plan, None);
        // A frozen A/B image has no new frame of agent poses.
        assert_eq!(update(&mut cache, plan, active).1.len(), 1);
        src.feed.lock().unwrap().suspended = true;
        update(&mut cache, plan, None);
        let moved = GpuAgent {
            pos: [24., 0., 0.],
            ..a
        };
        src.observe(&[moved]);
        assert!(update(&mut cache, plan, active).1.is_empty());
        src.observe(&[moved]);
        assert_eq!(update(&mut cache, plan, active).1, [key([1, 0, 0])]);
    }

    #[test]
    fn rail_resume_recovers_the_latest_frozen_submission_without_another_tick() {
        let src = RailSources::new(&library(), true).unwrap();
        let plan = Plan::new(20_000, 4_000, 16 << 20).unwrap();
        let mut cache = Cache::new(plan);
        let first = pose(rail::MODULE);
        let current = GpuAgent { pos: [24., 0., 0.], ..first };
        src.observe(&[first]);
        src.feed.lock().unwrap().suspended = true;
        assert!(!src.needs_current_pose());
        src.observe(&[current]);
        assert!(src.needs_current_pose());
        src.resume(&[current]);
        assert!(!src.needs_current_pose());
        let updates = update(&mut cache, plan, Some((&src, [0; 3])));
        assert_eq!(updates.1, [key([1, 0, 0])]);
    }

    #[test]
    fn fragmented_slots_cannot_hide_a_nearer_bay() {
        let plan = Plan {
            first_v: 10,
            first_i: 30,
            vertices: 18,
            indices: 18,
        };
        let mut cache = Cache::new(plan);
        let src = RailSources::new(&library(), true).unwrap();
        let active = Some((&src, [0; 3]));
        let at = |x| GpuAgent {
            pos: [x, 0., 0.],
            ..pose(rail::MODULE)
        };
        src.observe(&[at(0.), at(16.), at(32.)]);
        assert_eq!(update(&mut cache, plan, active).1.len(), 3);
        // The incoming bay needs the combined size of the first and last
        // slots. Move the middle one only when that lets the bay fit.
        src.observe(&[at(0.), at(8.), at(16.)]);
        let (_, added) = update(&mut cache, plan, active);
        assert_eq!(added, [key([0; 3]), key([1, 0, 0])]);
        assert_eq!(cache.cells[&[0; 3]].geom.index_count, 12);
        assert_eq!(cache.cells[&[1, 0, 0]].geom.index_count, 6);
        assert_eq!(update(&mut cache, plan, active), (vec![], vec![]));
    }

    #[test]
    fn arena_never_overlaps_the_cluster_ranges_or_outgrows_a_reloaded_binding() {
        let (vb, ib) = (61_440 * VERTEX, 9_216 * INDEX);
        let plan = Plan::new(vb, ib, 16 << 20).unwrap();
        let (v, i) = plan.bytes();
        assert!(v - vb + i - ib <= 8 << 20);
        assert!(plan.valid(v, i, 61_440, 9_216));
        assert!(!plan.valid(v - VERTEX, i, 61_440, 9_216));
        assert!(!plan.valid(v, i, 61_440, 9_217));
        assert!(Plan::new(vb, ib, vb - 1).is_none());
        assert!(Plan::new(u64::MAX, ib, u64::MAX).is_none());
        let narrow = Plan::new(vb, ib, vb + 4096 * VERTEX).unwrap();
        assert_eq!(narrow.vertices, 4096);
        let mut cache = Cache::new(narrow);
        assert!(cache.allocate(narrow, 4096, narrow.indices + 1).is_none());
        let first = cache.allocate(narrow, 4096, narrow.indices).unwrap();
        assert_eq!(u64::from(first.base_vertex) * VERTEX, vb);
        assert_eq!(u64::from(first.first_index) * INDEX, ib);
        assert!(cache.allocate(narrow, 1, 1).is_none());

        let mut bad = library();
        bad.meshes[0].first_index = u32::MAX;
        assert!(RailSources::new(&bad, true).is_none());
        bad.meshes[0].first_index = 0;
        bad.indices[1] = u32::MAX;
        assert!(RailSources::new(&bad, true).is_none());
    }

    #[test]
    fn shipped_bays_tracks_and_platforms_fit_while_rolling_stock_stays_dynamic() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut lib = Library::default();
        let fleets = rail::install(&mut lib, &root, None, false).unwrap();
        let src = RailSources::new(&lib, true).unwrap();
        for fleet in fleets {
            for model in [fleet.cab, fleet.coach] {
                assert!(src.models[model as usize].is_none());
            }
            for model in [
                fleet.track,
                fleet.bore,
                fleet.hall,
                fleet.board,
                fleet.surface,
                fleet.entrance,
                fleet.gantry,
            ] {
                let mesh = src.models[model as usize]
                    .as_ref()
                    .unwrap_or_else(|| panic!("missing fitted model {model}"));
                let m = lib.meshes[lib.models[model as usize].meshes[0] as usize];
                assert_eq!(mesh.indices.len(), m.index_count as usize);
                let a = GpuAgent {
                    model,
                    ..pose(rail::MODULE)
                };
                let b = Batch::fit(&src.models, &[a]).unwrap();
                assert!(b.min.is_finite() && b.max.is_finite());
                assert!((b.max - b.min).length() > 0.1);
            }
        }
    }
}
