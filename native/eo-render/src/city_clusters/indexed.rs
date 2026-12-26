//! `--cluster-models` (with `--city-clusters`; lab toggle `cluster_models`): the
//! scene's still model objects drawn by clusters that have their own vertex list
//! and 8-bit triangle corners.
//!
//! A **block** is a mesh cut in its draw's own order into clusters of at most
//! `CHUNK` triangles and `VERTICES` distinct vertices; every object with the same
//! index list shares it. A **record** is one object's cluster: its box, its
//! places in the block pools and the object's base vertex. The cull is the pulled
//! clusters' own. One kernel then writes `slot << 8 | local vertex` for each
//! drawn cluster's corners and an indexed indirect draw follows, so a cluster's
//! vertex runs once, not once a corner.
use super::{CHUNK, CityClusters, GROUPS, buffer_entry};
use crate::{GpuObject, Vertex};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use wgpu::util::DeviceExt as _;
use wgpu::{BufferUsages as Usage, ShaderStages};

/// Distinct vertices a cluster at most: a corner is a byte.
pub(crate) const VERTICES: usize = 255;
/// Indices a drawn cluster.
const CORNERS: u32 = CHUNK * 3;

/// A record of a cluster with a vertex list of its own (`Record` of
/// city_clusters.wgsl with the four words after `span`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Record {
    pub lo: [f32; 3],
    pub moves: u32,
    pub hi: [f32; 3],
    /// the first triangle in the draw, times 128, plus the triangles less one
    pub span: u32,
    /// its first entry of the vertex lists
    pub vertex_at: u32,
    /// its first triangle of the corner pool
    pub triangle_at: u32,
    /// the object's base vertex
    pub vertex_base: u32,
    /// mean normal and the least cosine to it, 4 x snorm8. Not used yet: the
    /// faces pass draws both sides.
    pub cone: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cluster {
    pub first_triangle: u32,
    pub triangles: u32,
    pub vertex_at: u32,
    pub vertices: u32,
    pub triangle_at: u32,
}

/// The blocks of every distinct index list, in two pools.
#[derive(Default)]
pub(crate) struct Blocks {
    /// per cluster vertex: the mesh's index (added to the object's base vertex)
    pub refs: Vec<u32>,
    /// per triangle: three places in its cluster's vertex list
    pub corners: Vec<u8>,
    pub clusters: Vec<Cluster>,
    of: HashMap<Vec<u32>, Range<usize>>,
}

impl Blocks {
    /// The clusters of the draw with these indices, cut if no draw before had them.
    pub(crate) fn of(&mut self, indices: &[u32]) -> Range<usize> {
        if let Some(r) = self.of.get(indices) {
            return r.clone();
        }
        let first = self.clusters.len();
        let mut list: Vec<u32> = Vec::with_capacity(VERTICES);
        let mut place: HashMap<u32, u8> = HashMap::with_capacity(VERTICES);
        let mut open = Cluster { first_triangle: 0, triangles: 0, vertex_at: self.refs.len() as u32, vertices: 0, triangle_at: self.corners.len() as u32 / 3 };
        for (t, tri) in indices.chunks_exact(3).enumerate() {
            let new = (0..3).filter(|&k| !place.contains_key(&tri[k]) && !tri[..k].contains(&tri[k])).count();
            if open.triangles == CHUNK || list.len() + new > VERTICES {
                self.close(&mut open, &mut list);
                place.clear();
                open.first_triangle = t as u32;
            }
            for &v in tri {
                let at = *place.entry(v).or_insert_with(|| {
                    list.push(v);
                    (list.len() - 1) as u8
                });
                self.corners.push(at);
            }
            open.triangles += 1;
        }
        if open.triangles > 0 {
            self.close(&mut open, &mut list);
        }
        let range = first..self.clusters.len();
        self.of.insert(indices.to_vec(), range.clone());
        range
    }

    fn close(&mut self, open: &mut Cluster, list: &mut Vec<u32>) {
        open.vertices = list.len() as u32;
        self.refs.append(list);
        self.clusters.push(*open);
        *open = Cluster { first_triangle: 0, triangles: 0, vertex_at: self.refs.len() as u32, vertices: 0, triangle_at: self.corners.len() as u32 / 3 };
    }

    /// One object's records over `block`, its vertices from `base` on; `None` if
    /// a vertex is outside `vertices`. Also the span of vertices they cover.
    pub(crate) fn records(&self, block: Range<usize>, kind: u32, base: u32, vertices: &[Vertex]) -> Option<(Vec<Record>, Range<u32>)> {
        let mut span = u32::MAX..0;
        let records = self.clusters[block]
            .iter()
            .map(|c| {
                let mut r = Record {
                    lo: [f32::INFINITY; 3],
                    hi: [f32::NEG_INFINITY; 3],
                    span: c.first_triangle * CHUNK + (c.triangles - 1),
                    vertex_at: c.vertex_at,
                    triangle_at: c.triangle_at,
                    vertex_base: base,
                    ..Default::default()
                };
                let list = &self.refs[c.vertex_at as usize..(c.vertex_at + c.vertices) as usize];
                for &local in list {
                    let at = base.checked_add(local)?;
                    let v = vertices.get(at as usize)?;
                    for k in 0..3 {
                        r.lo[k] = r.lo[k].min(v.pos[k]);
                        r.hi[k] = r.hi[k].max(v.pos[k]);
                    }
                    r.moves |= u32::from(crate::cluster_geometry::submission::moves_in_shader(kind, v));
                    span = span.start.min(at)..span.end.max(at + 1);
                }
                let corners = &self.corners[c.triangle_at as usize * 3..(c.triangle_at + c.triangles) as usize * 3];
                r.cone = cone(corners.chunks_exact(3).map(|t| [0, 1, 2].map(|k| vertices[(base + list[t[k] as usize]) as usize].pos)));
                Some(r)
            })
            .collect::<Option<Vec<_>>>()?;
        Some((records, span))
    }
}

/// The mean normal of the triangles and the least cosine of one to it.
fn cone(triangles: impl Iterator<Item = [[f32; 3]; 3]>) -> u32 {
    let normals: Vec<glam::Vec3> = triangles
        .filter_map(|[a, b, c]| {
            let [a, b, c] = [a, b, c].map(glam::Vec3::from);
            (b - a).cross(c - a).try_normalize()
        })
        .collect();
    let axis = normals.iter().sum::<glam::Vec3>().try_normalize().unwrap_or(glam::Vec3::Y);
    let least = normals.iter().map(|n| n.dot(axis)).fold(1.0f32, f32::min);
    let down = |x: f32| u32::from((x.clamp(-1.0, 1.0) * 127.0).floor() as i8 as u8);
    // (the least cosine rounds down: the cone only widens)
    let near = |x: f32| u32::from((x.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8);
    near(axis.x) | near(axis.y) << 8 | near(axis.z) << 16 | down(least) << 24
}

/// Slots the index buffer starts with: `FIRST`, or what a test set.
static FIRST_SLOTS: AtomicU32 = AtomicU32::new(FIRST);
pub(super) const FIRST: u32 = 1 << 12;

#[cfg(test)]
pub(super) fn set_first_slots(n: u32) {
    FIRST_SLOTS.store(n, Ordering::Relaxed);
}

/// The buffers that grow with the drawn clusters, and the groups that hold them.
pub(super) struct Sized {
    pub(super) slots: u32,
    pub(super) indices: wgpu::Buffer,
    drawn: wgpu::Buffer,
    /// per phase: the kernels' two groups
    groups: [(wgpu::BindGroup, wgpu::BindGroup); 2],
    pub(super) pull: wgpu::BindGroup,
}

/// The part of the second table's `CityClusters` that writes the indices and draws.
pub(super) struct Indexed {
    plan: wgpu::ComputePipeline,
    write: wgpu::ComputePipeline,
    plan_layout: wgpu::BindGroupLayout,
    write_layout: wgpu::BindGroupLayout,
    pub(super) pull_layout: wgpu::BindGroupLayout,
    visible: wgpu::Buffer,
    records: wgpu::Buffer,
    args: [wgpu::Buffer; 2],
    vertices: wgpu::Buffer,
    refs: wgpu::Buffer,
    corners: wgpu::Buffer,
    /// per phase the draws of the groups
    draws: [wgpu::Buffer; 2],
    dispatch: wgpu::Buffer,
    pub(super) sized: Mutex<Sized>,
    /// the most slots: one a record, at most a candidate each
    most: u32,
    pub(super) grown: AtomicU32,
}

pub(super) fn kernels_source() -> &'static str {
    crate::wgsl!("indexed.wgsl")
}

/// The faces shader `faces` with the indexed clusters' entry points.
pub(crate) fn faces_source(faces: &str) -> String {
    format!("enable primitive_index;\n{faces}\n{}", crate::wgsl!("indexed_faces.wgsl"))
}

fn buffer(d: &wgpu::Device, label: &str, size: u64, usage: Usage) -> wgpu::Buffer {
    d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage, mapped_at_creation: false })
}

/// The buffer's size for `slots` drawn clusters.
pub(crate) fn index_bytes(slots: u32) -> u64 {
    u64::from(slots) * u64::from(CORNERS) * 4
}

/// The slots to hold `wanted` candidates, from `now`, never past `most`.
pub(crate) fn grown_to(now: u32, wanted: u32, most: u32) -> u32 {
    if wanted <= now { now } else { wanted.checked_next_power_of_two().unwrap_or(most).min(most).max(now) }
}

impl Indexed {
    /// `visible`, `records` and `args` are the cull's; `most` clusters at most.
    pub(super) fn new(d: &wgpu::Device, most: u32, visible: &wgpu::Buffer, records: &wgpu::Buffer, args: [&wgpu::Buffer; 2], vertices: &wgpu::Buffer, blocks: &Blocks) -> Self {
        let pool = |label: &str, bytes: &[u8]| {
            let mut bytes = bytes.to_vec();
            bytes.resize(bytes.len().next_multiple_of(4).max(16), 0);
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &bytes, usage: Usage::STORAGE })
        };
        let refs = pool("city-clusters-refs", bytemuck::cast_slice(&blocks.refs));
        let corners = pool("city-clusters-corners", &blocks.corners);
        let dispatch = buffer(d, "city-clusters-indices-dispatch", 12, Usage::STORAGE | Usage::INDIRECT);
        let draws: [wgpu::Buffer; 2] = std::array::from_fn(|_| buffer(d, "city-clusters-indexed-draws", GROUPS as u64 * 20, Usage::STORAGE | Usage::INDIRECT | Usage::COPY_SRC));

        let module = crate::pipeline_threads::module(d, Some("city_clusters/indexed.wgsl"), kernels_source());
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = |visibility, entries: &[(u32, wgpu::BufferBindingType)]| {
            let entries: Vec<_> = entries.iter().map(|&(k, ty)| buffer_entry(k, visibility, ty)).collect();
            d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("city-clusters-indexed"), entries: &entries })
        };
        let compute = ShaderStages::COMPUTE;
        let plan_layout = layout(compute, &[(3, ro), (6, rw), (7, rw)]);
        let write_layout = layout(compute, &[(0, ro), (1, ro), (2, ro), (3, ro), (4, rw), (5, rw)]);
        let pull_layout = layout(ShaderStages::VERTEX, &[(20, ro), (22, ro), (24, ro)]);
        let kernel = |entry: &str, group: &wgpu::BindGroupLayout| {
            let l = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("city-clusters-indexed"), bind_group_layouts: &[Some(group)], immediate_size: 0 });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("city-clusters-{entry}")),
                layout: Some(&l),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (plan, write) = (kernel("plan", &plan_layout), kernel("write_indices", &write_layout));
        let args = args.map(Clone::clone);
        let parts = Parts { plan: &plan_layout, write: &write_layout, pull: &pull_layout, visible, records, args: &args, vertices, refs: &refs, corners: &corners, draws: &draws, dispatch: &dispatch };
        let sized = Mutex::new(parts.sized(d, FIRST_SLOTS.load(Ordering::Relaxed).min(most).max(1)));
        Self {
            plan, write, plan_layout, write_layout, pull_layout, visible: visible.clone(), records: records.clone(), args,
            vertices: vertices.clone(), refs, corners, draws, dispatch, sized, most: most.max(1), grown: AtomicU32::new(0),
        }
    }

    /// The last frames read back wanted `wanted` candidates: more slots, if that
    /// is more than there are. Meanwhile the commands that did not fit were
    /// drawn by their lists.
    pub(super) fn grow(&self, d: &wgpu::Device, wanted: u32) {
        let mut sized = self.sized.lock().unwrap();
        let to = grown_to(sized.slots, wanted, self.most);
        if to != sized.slots {
            let parts = Parts {
                plan: &self.plan_layout, write: &self.write_layout, pull: &self.pull_layout, visible: &self.visible, records: &self.records,
                args: &self.args, vertices: &self.vertices, refs: &self.refs, corners: &self.corners, draws: &self.draws, dispatch: &self.dispatch,
            };
            *sized = parts.sized(d, to);
            self.grown.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// GPU bytes now: the grown buffers and the pools.
    pub(super) fn bytes(&self) -> u64 {
        let sized = self.sized.lock().unwrap();
        sized.indices.size() + sized.drawn.size() + self.refs.size() + self.corners.size()
    }

    /// After the cull's `group_args`, in its pass: the drawn clusters' indices.
    pub(super) fn encode(&self, pass: &mut wgpu::ComputePass<'_>, late: bool) {
        let sized = self.sized.lock().unwrap();
        let (plan, write) = &sized.groups[usize::from(late)];
        pass.set_pipeline(&self.plan);
        pass.set_bind_group(0, plan, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.write);
        pass.set_bind_group(0, write, &[]);
        pass.dispatch_workgroups_indirect(&self.dispatch, 0);
    }

    pub(super) fn draws(&self, late: bool) -> &wgpu::Buffer {
        &self.draws[usize::from(late)]
    }
}

/// What the grown buffers' groups hold besides them.
struct Parts<'a> {
    plan: &'a wgpu::BindGroupLayout,
    write: &'a wgpu::BindGroupLayout,
    pull: &'a wgpu::BindGroupLayout,
    visible: &'a wgpu::Buffer,
    records: &'a wgpu::Buffer,
    args: &'a [wgpu::Buffer; 2],
    vertices: &'a wgpu::Buffer,
    refs: &'a wgpu::Buffer,
    corners: &'a wgpu::Buffer,
    draws: &'a [wgpu::Buffer; 2],
    dispatch: &'a wgpu::Buffer,
}

impl Parts<'_> {
    fn sized(&self, d: &wgpu::Device, slots: u32) -> Sized {
        let indices = buffer(d, "city-clusters-indices", index_bytes(slots), Usage::STORAGE | Usage::INDEX | Usage::COPY_SRC);
        let drawn = buffer(d, "city-clusters-slots", u64::from(slots) * 16, Usage::STORAGE | Usage::COPY_SRC);
        let groups = std::array::from_fn(|k| {
            let plan = super::bind(d, self.plan, &[(3, &self.args[k]), (6, &self.draws[k]), (7, self.dispatch)]);
            let write = super::bind(d, self.write, &[(0, self.visible), (1, self.records), (2, self.corners), (3, &self.args[k]), (4, &indices), (5, &drawn)]);
            (plan, write)
        });
        let pull = super::bind(d, self.pull, &[(20, &drawn), (22, self.vertices), (24, self.refs)]);
        Sized { slots, indices, drawn, groups, pull }
    }
}

/// The still model objects of the scene: their blocks, and for each object that
/// can be drawn by cluster its records and the vertices they cover.
pub(super) struct Models {
    pub blocks: Blocks,
    pub objects: Vec<(u32, u32, u32, Vec<Record>, Range<u32>)>,
    pub records: u32,
    /// objects left to the lists for want of room in the table, and their records
    pub full: Vec<(u32, u32)>,
}

pub(super) fn models(objects: &[GpuObject], vertices: &[Vertex], indices: &[u32], holes: &[bool]) -> Models {
    let mut out = Models { blocks: Blocks::default(), objects: vec![], records: 0, full: vec![] };
    let kind = crate::scene::ObjectKind::Model as u32;
    for (id, o) in (0u32..).zip(objects) {
        // (no other bit of the kind: glass and the special vertex encodings keep their lists)
        if o.kind != kind || o.index_count < 3 || o.index_count % 3 != 0 || holes.get(o.material as usize).copied().unwrap_or(true) {
            continue;
        }
        let Some(range) = indices.get(o.first_index as usize..(o.first_index + o.index_count) as usize) else { continue };
        let Ok(base) = u32::try_from(o.base_vertex) else { continue };
        let block = out.blocks.of(range);
        let Some((records, span)) = out.blocks.records(block, kind, base, vertices) else { continue };
        if out.records + records.len() as u32 > super::TABLE {
            // (no room: the list draws it, and the status says so)
            out.full.push((id, records.len() as u32));
            continue;
        }
        out.records += records.len() as u32;
        out.objects.push((id, o.first_index, o.index_count, records, span));
    }
    out
}

impl CityClusters {
    /// Fills a table made for `models` with them (`Renderer::from_init`, once).
    pub(super) fn fill(&self, queue: &wgpu::Queue, models: &Models) {
        let mut t = self.table.lock().unwrap();
        t.full.extend(models.full.iter().copied());
        for (object, first_index, index_count, records, span) in &models.objects {
            let n = records.len() as u32;
            let Some(at) = t.alloc.alloc(n) else { continue };
            t.of.insert(*object, (at, n, 1));
            t.held[0] += n;
            t.spans.insert(*object, span.clone());
            queue.write_buffer(&self.records, u64::from(at) * self.stride, bytemuck::cast_slice(records));
            queue.write_buffer(&self.hidden, u64::from(at) * 4, &vec![0; n as usize * 4]);
            let entry = super::Entry { first_record: at, records: n, first_index: *first_index, index_count: *index_count };
            queue.write_buffer(&self.entries, u64::from(*object) * 16, bytemuck::bytes_of(&entry));
        }
    }
}
