//! (`--posed-page-cull`) Each virtual sun page draws only the people that can
//! reach it (agents_page_cull.wgsl). The picture is the same: the vertex stage
//! skins a person's vertex by a weighted sum of its joints' rows, each a blend
//! of baked frames with weights that sum to one, so no vertex can leave the ball
//! made here over every joint and every frame. A registered live rig refits
//! those bounds at each palette upload. Other live poses stay unbounded.
//!
//! The pages' lists lie past the cull's own in `agent-visible`, so the draws
//! keep their bind group and shader; only the commands differ. Without the
//! switch the buffer has its old size. A clustered camera also consumes the
//! same swept bounds without requiring the page list or allocating it.

#[path = "agents_page_cull/residency.rs"]
pub(crate) mod residency;

use std::sync::Mutex;
use crate::cluster_geometry::nanite_pages::streaming::Streaming;
use crate::cluster_geometry::submission::skinned::Sweep;

use eo_agents::{AgentVertex, GpuMesh, GpuModel, NO_MESH};
use wgpu::util::DeviceExt;

/// Virtual page slots.
const PAGES: u64 = crate::virtual_shadow::VIEW_COUNT;
/// The height of the balls' centres in a model's frame (about a person's middle).
const MIDDLE: f32 = 0.9;
/// eo-agents `CLASS_PERSON` (agents_types.wgsl `AG_PERSON`).
const PERSON: u32 = 1;

/// What the balls are read from: the arrays the vertex stage skins with.
pub(crate) struct Skins<'a> {
    pub models: &'a [GpuModel],
    pub meshes: &'a [GpuMesh],
    pub indices: &'a [u32],
    pub vertices: &'a [AgentVertex],
    pub bones: &'a [[f32; 4]],
    pub clip_base: [u32; 4],
    pub clip_frames: [u32; 4],
}

impl Skins<'_> {
    /// Per model the ball (centre's height, radius) that holds every skinned
    /// vertex, at scale 1. Radius 0: not bounded.
    #[cfg(test)]
    pub fn balls(&self) -> Vec<[f32; 2]> {
        self.table(0).0.into_iter().map(|b| b.map(f32::from_bits)).collect()
    }

    // The model balls stay in front. Enabled meshes append a header and
    // swept leaves to the same storage binding, once per distinct mesh.
    fn table(&self, limit: usize) -> (Vec<[u32; 2]>, u32) {
        let end = self.models.len() + 3 * self.meshes.len();
        let enabled = end <= limit;
        let mut table = vec![[0; 2]; if enabled { end } else { self.models.len() }];
        let mut made = std::collections::HashMap::new();
        for (id, model) in self.models.iter().enumerate() {
            let mut radius = (model.class == PERSON).then_some(0.0f32);
            if radius.is_some() {
                for &k in model.meshes.iter().filter(|&&k| k != NO_MESH) {
                    let of = *made.entry(k).or_insert_with(|| {
                        let mesh = self.meshes.get(k as usize)?;
                        let mut sweep = if enabled { Sweep::new(mesh) } else { None };
                        let r = self.mesh(mesh, &mut sweep)?;
                        if let Some(sweep) = sweep {
                            sweep.append(mesh, &mut table, self.models.len() + k as usize * 3, limit);
                        }
                        Some(r)
                    });
                    radius = radius.zip(of).map(|(a, b)| a.max(b));
                }
            }
            table[id] = [MIDDLE, radius.unwrap_or(0.)].map(f32::to_bits);
        }
        if table.len() <= end {
            table.truncate(self.models.len());
            return (table, 0);
        }
        (table, self.models.len() as u32)
    }

    /// The radius about (0, `MIDDLE`, 0) of one mesh over every frame, or None.
    fn mesh(&self, mesh: &GpuMesh, sweep: &mut Option<Sweep>) -> Option<f32> {
        let [skeleton, joints, live] = mesh.pad;
        if live != 0 || joints == 0 || joints > 256 {
            return None;
        }
        let mut frames = 0;
        for i in 0..4 {
            frames = frames.max(self.clip_base[i].checked_add(self.clip_frames[i].max(1))?);
        }
        let start = skeleton as usize * 3;
        let len = frames as usize * joints as usize * 3;
        let bind = self.bind(mesh, sweep)?;
        bind.radius(self.bones.get(start..start.checked_add(len)?)?, sweep)
    }

    fn bind(&self, mesh: &GpuMesh, sweep: &mut Option<Sweep>) -> Option<Bind> {
        let joints = mesh.pad[1];
        if !(1..=256).contains(&joints) { return None; }
        // each joint's vertices: a box in the bind pose
        let mut boxes = vec![([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]); joints as usize];
        let (mut most, mut off) = (0.0f32, 0.0f32);
        for (opaque, first, count) in [(true, mesh.first_index, mesh.index_count), (false, mesh.glass_first, mesh.glass_count)] {
            for (index, &i) in self.indices.get(first as usize..first.checked_add(count)? as usize)?.iter().enumerate() {
                let v = self.vertices.get(usize::try_from(i64::from(i) + i64::from(mesh.base_vertex)).ok()?)?;
                if !v.pos.iter().all(|x| x.is_finite()) {
                    return None;
                }
                let mut sum = 0.0;
                for (&j, &w) in v.joints.iter().zip(&v.weights) {
                    if w == 0 {
                        continue;
                    }
                    let (lo, hi) = boxes.get_mut(j as usize)?;
                    for k in 0..3 {
                        lo[k] = lo[k].min(v.pos[k]);
                        hi[k] = hi[k].max(v.pos[k]);
                    }
                    if opaque && let Some(sweep) = sweep.as_mut() {
                        sweep.observe(index, j);
                    }
                    sum += f32::from(w) / 255.0;
                }
                if opaque && (1.0 - sum).abs() > 4. * f32::EPSILON {
                    *sweep = None;
                }
                most = most.max(sum);
                off = off.max((1.0 - sum).abs());
            }
        }
        Some(Bind { boxes, most, off })
    }
}

struct Bind {
    boxes: Vec<([f32; 3], [f32; 3])>,
    most: f32,
    off: f32,
}

impl Bind {
    fn radius(&self, palette: &[[f32; 4]], sweep: &mut Option<Sweep>) -> Option<f32> {
        let boxes = &self.boxes;
        if palette.is_empty() || !palette.len().is_multiple_of(boxes.len() * 3) { return None; }
        let mut reach = 0.0f32;
        for (j, (lo, hi)) in boxes.iter().enumerate().filter(|(_, b)| b.0[0] <= b.1[0]) {
            let center: [f32; 3] = std::array::from_fn(|k| (lo[k] + hi[k]) * 0.5);
            let size: [f32; 3] = std::array::from_fn(|k| (hi[k] - lo[k]) * 0.5);
            let half = size.iter().map(|v| v * v).sum::<f32>().sqrt();
            for frame in palette.chunks_exact(boxes.len() * 3) {
                let rows = &frame[j * 3..j * 3 + 3];
                let point: [f32; 3] = std::array::from_fn(|k| {
                    let r = rows[k];
                    r[0] * center[0] + r[1] * center[1] + r[2] * center[2] + r[3]
                });
                if !point.iter().all(|x| x.is_finite()) {
                    return None;
                }
                if let Some(sweep) = sweep.as_mut() {
                    sweep.frame(j, point, std::array::from_fn(|k| {
                        let r = rows[k];
                        r[0].abs() * size[0] + r[1].abs() * size[1] + r[2].abs() * size[2]
                    }));
                }
                let gap = (point[0].powi(2) + (point[1] - MIDDLE).powi(2) + point[2].powi(2)).sqrt();
                // the most the rows can stretch a vector: the root of the largest
                // absolute row sum of (rows' 3x3)^T (rows' 3x3), one for a rotation
                let stretch = (0..3)
                    .map(|a| (0..3).map(|b| (0..3).map(|k| rows[k][a] * rows[k][b]).sum::<f32>().abs()).sum::<f32>())
                    .fold(0.0f32, f32::max)
                    .sqrt();
                reach = reach.max(gap + stretch * half);
            }
        }
        // weights that do not sum to one scale the point, the centre with it
        let radius = reach * self.most + self.off * MIDDLE;
        radius.is_finite().then(|| radius.max(MIDDLE))
    }
}

// A registered live mesh has its own command, but shares the baked
// geometry. Its header is stable. Only the model ball and contiguous
// leaf records change when the matching skin palette is replaced.
const LIVE: u32 = 1 << 31;

struct LivePages {
    model: usize,
    first: usize,
    joints: usize,
    lods: Vec<(Bind, Option<Sweep>)>,
    leaves: Vec<[u32; 2]>,
    valid: bool,
    updates: u64,
    fallbacks: u64,
    // Current cull and the last four. Once a delayed GPU copy outlives
    // this history, leave its pose unknown instead of using a newer one.
    camera_poses: [Option<(u64, bool)>; 5],
}

impl LivePages {
    fn install(
        skins: &Skins<'_>, table: &mut Vec<[u32; 2]>, limit: usize, [id, palette, joints]: [u32; 3],
    ) -> Option<Self> {
        let model = skins.models.get(id as usize)?;
        if model.class != PERSON || !(1..=256).contains(&joints) { return None; }
        let start = palette as usize * 3;
        let rows = skins.bones.get(start..start + joints as usize * 3)?;
        let first = table.len().max(skins.models.len() + 3 * skins.meshes.len());
        if first >= limit { return None; }
        let mut headers = Vec::new();
        let mut lods = Vec::new();
        let mut size = 0;
        for (level, &index) in model.meshes.iter().enumerate() {
            if index == NO_MESH || model.meshes[..level].contains(&index) { continue; }
            let mesh = skins.meshes.get(index as usize)?;
            // Foreign palettes, partial rigs and mutable geometry without a
            // matching upload must never inherit a previous model's bounds.
            if mesh.pad != [palette, joints, 1] { return None; }
            let mut sweep = Sweep::new(mesh);
            let bind = skins.bind(mesh, &mut sweep)?;
            if let Some(sweep) = &sweep {
                let mut header = sweep.header(mesh, first + size);
                header[2][0] |= LIVE;
                headers.push((skins.models.len() + index as usize * 3, header));
                size += sweep.records();
            }
            lods.push((bind, sweep));
        }
        if size == 0 || first + size > limit { return None; }
        let mut live = Self {
            model: id as usize, first, joints: joints as usize, lods, leaves: vec![[0; 2]; size],
            valid: false, updates: 0, fallbacks: 0, camera_poses: [None; 5],
        };
        let radius = live.refit(rows)?;
        live.valid = true;
        table.resize(first, [0; 2]);
        table[live.model] = [MIDDLE, radius].map(f32::to_bits);
        for (at, header) in headers {
            table[at..at + 3].copy_from_slice(&header);
        }
        table.extend_from_slice(&live.leaves);
        Some(live)
    }

    fn refit(&mut self, rows: &[[f32; 4]]) -> Option<f32> {
        if rows.len() != self.joints * 3 || !rows.iter().flatten().all(|x| x.is_finite()) {
            return None;
        }
        let mut radius = 0.0f32;
        let mut at = 0;
        for (bind, sweep) in &mut self.lods {
            if let Some(s) = sweep.as_mut() { s.reset_pose(); }
            radius = radius.max(bind.radius(rows, sweep)?);
            if let Some(s) = sweep {
                s.write(&mut self.leaves[at..at + s.records()])?;
                at += s.records();
            }
        }
        Some(radius)
    }

    fn upload(&mut self, queue: &wgpu::Queue, balls: &wgpu::Buffer, rows: &[[f32; 4]]) {
        let radius = self.refit(rows);
        self.valid = radius.is_some();
        self.updates += 1;
        if self.valid {
            queue.write_buffer(balls, self.first as u64 * 8, bytemuck::cast_slice(&self.leaves));
        } else {
            self.fallbacks += 1;
        }
        // A zero radius disables both page consumers even if a failed
        // update left earlier leaf records in the buffer.
        let ball = [MIDDLE, radius.unwrap_or(0.)];
        queue.write_buffer(balls, self.model as u64 * 8, bytemuck::bytes_of(&ball));
    }
}

/// One shared table for both the camera and the virtual sun pages.
pub(crate) struct SkinTable {
    module: wgpu::ShaderModule,
    balls: wgpu::Buffer,
    headers: u32,
    meshes: u32,
    leaves: u32,
    live: Option<LivePages>,
    counts: wgpu::Buffer,
    pool: Option<residency::Pool>,
}

impl SkinTable {
    pub(crate) fn new(
        device: &wgpu::Device, skins: &Skins<'_>, clusters: bool, rig: Option<[u32; 3]>,
    ) -> Self {
        Self::build(device, skins, clusters, rig, crate::cluster_draw::ClusterDraw::skin_page_slots)
    }

    fn build(
        device: &wgpu::Device, skins: &Skins<'_>, clusters: bool, rig: Option<[u32; 3]>,
        slots: fn(usize, &Streaming) -> usize,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("agents_page_cull.wgsl"), source: wgpu::ShaderSource::Wgsl(source().into()),
        });
        let limit = if clusters { device.limits().max_storage_buffer_binding_size as usize / 8 } else { 0 };
        let (mut table, mut headers) = skins.table(limit);
        let live = rig.filter(|_| clusters).and_then(|rig| LivePages::install(skins, &mut table, limit, rig));
        if live.is_some() {
            headers = skins.models.len() as u32;
        }
        let mut meshes = 0;
        let mut leaves = 0;
        if headers > 0 {
            for k in 0..skins.meshes.len() {
                let count = table[headers as usize + k * 3 + 2][0] & !LIVE;
                meshes += u32::from(count > 0);
                leaves += count;
            }
        }
        let balls = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("people swept bounds"), contents: bytemuck::cast_slice(&table),
            usage: wgpu::BufferUsages::STORAGE | if live.is_some() {
                wgpu::BufferUsages::COPY_DST
            } else { wgpu::BufferUsages::empty() },
        });
        let pool = if headers > 0 && leaves > 0 {
            let cap = device.limits().max_buffer_size.min(u64::from(device.limits().max_storage_buffer_binding_size));
            let start = headers as usize;
            residency::Pool::new(skins, &table[start..start + skins.meshes.len() * 3], cap, slots)
        } else { None };
        let words = pool.as_ref().map_or_else(|| vec![0u32; residency::COUNTERS], residency::Pool::initial_words);
        use wgpu::BufferUsages as U;
        let counts = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("people camera and sun requests"), contents: bytemuck::cast_slice(&words),
            usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
        });
        Self { module, balls, headers, meshes, leaves, live, counts, pool }
    }

    pub(crate) fn index_buffer(
        &self, device: &wgpu::Device, source: &[u32], usage: wgpu::BufferUsages,
    ) -> Option<wgpu::Buffer> {
        let size = self.pool.as_ref()?.index_bytes();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("agent-indices"), size, usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        let data: &[u8] = bytemuck::cast_slice(source);
        buffer.slice(..data.len() as u64).get_mapped_range_mut().ok()?.copy_from_slice(data);
        buffer.unmap();
        Some(buffer)
    }
}

pub(crate) struct CameraCull {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    counts: wgpu::Buffer,
    feedback: crate::city_counts::Ring,
    frames: std::sync::atomic::AtomicU64,
    live: Option<(wgpu::Buffer, Mutex<LivePages>)>,
    pool: Option<Mutex<residency::Pool>>,
    request_bytes: u64,
    meshes: u32,
    leaves: u32,
}

impl CameraCull {
    pub(crate) fn new(
        device: &wgpu::Device, table: SkinTable, agents: &wgpu::Buffer, commands: &wgpu::Buffer,
        visible: &wgpu::Buffer, camera: &wgpu::Buffer, stats: &wgpu::Buffer,
    ) -> Option<Self> {
        if table.headers == 0 || table.leaves == 0 { return None; }
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("people camera spans"), layout: None, module: &table.module,
            entry_point: Some("pa_camera_cull"), compilation_options: Default::default(), cache: None,
        });
        let counts = table.counts;
        let requests = table.pool.as_ref().map_or(0, residency::Pool::request_words);
        let buffers = [(1, agents), (2, &table.balls), (4, visible), (6, commands), (7, &counts), (8, camera), (9, stats)];
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("people camera spans"), layout: &pipeline.get_bind_group_layout(0),
            entries: &buffers.map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }),
        });
        let live = table.live.map(|pages| (table.balls, Mutex::new(pages)));
        Some(Self { pipeline, group, counts, feedback: crate::city_counts::Ring::new(device, 10 + requests),
            pool: table.pool.map(Mutex::new), request_bytes: requests as u64 * 4,
            frames: Default::default(), live, meshes: table.meshes, leaves: table.leaves })
    }

    pub(crate) fn upload_pose(&self, queue: &wgpu::Queue, rows: &[[f32; 4]]) {
        if let Some((balls, pages)) = &self.live {
            pages.lock().unwrap().upload(queue, balls, rows);
        }
    }

    pub(crate) fn page_map(&self) -> Option<residency::PageMap> {
        self.pool.as_ref().map(|pool| pool.lock().unwrap().page_map())
    }

    // The readback is captured before clearing both views at the next
    // camera begin. A busy ring can report the same serial repeatedly.
    pub(crate) fn upload_pages(&self, queue: &wgpu::Queue, indices: &wgpu::Buffer) {
        let Some(pool) = &self.pool else { return };
        let Some((age, words)) = self.feedback.latest() else { return };
        let serial = self.frames.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(age + 1);
        pool.lock().unwrap().update(queue, indices, &self.counts, serial, &words[10..]);
    }

    // Before the next early cull, both previous camera paths have submitted.
    pub(crate) fn begin(&self, enc: &mut wgpu::CommandEncoder) {
        let mut palette = self.live.as_ref().map(|(_, p)| p.lock().unwrap());
        if self.frames.load(std::sync::atomic::Ordering::Relaxed) != 0 {
            let parts = [(&self.counts, 0, 40), (&self.counts, COUNT_BYTES * 2, self.request_bytes)];
            self.feedback.record(enc, &parts[..if self.request_bytes > 0 { 2 } else { 1 }]);
        }
        // Ring serials advance even when every map is busy. Keep the pose
        // history on that same clock, independent of palette upload cadence.
        if let Some(rig) = palette.as_mut() {
            rig.camera_poses.rotate_right(1);
            rig.camera_poses[0] = Some((rig.updates, rig.valid));
        }
        enc.clear_buffer(&self.counts, 0, Some(COUNT_BYTES * 2 + self.request_bytes));
    }

    pub(crate) fn encode(&self, pass: &mut wgpu::ComputePass<'_>, mesh_count: u32) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(mesh_count.div_ceil(64), 1, 1);
        self.frames.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn status(&self) -> serde_json::Value {
        let palette = self.live.as_ref().map(|(_, p)| p.lock().unwrap());
        let sample = self.feedback.latest().map(|(age, words)| {
            let age = age + 1; // Counts are copied at the next camera begin.
            let pose = palette.as_ref().and_then(|rig| {
                let (uploads, valid) = rig.camera_poses.get(usize::try_from(age).ok()?)?.as_ref()?;
                Some(serde_json::json!({"model":rig.model, "uploads":uploads, "valid":valid}))
            });
            serde_json::json!({
                "age":age, "commands":words[0], "instances":words[1],
                "trimmed_commands":words[2], "omitted_triangles":words[3],
                "live_source_commands":words[4], "live_omitted_triangles":words[5],
                "live_bounds_commands":words[4].checked_sub(words[6]),
                "live_fallback_commands":words[6], "palette_at_cull":pose,
                "index_pages":self.pool.as_ref().map(|pool| pool.lock().unwrap().sample(&words)),
            })
        });
        let live = palette.as_ref().map(|rig| {
            serde_json::json!({
                "model":rig.model, "valid":rig.valid, "uploads":rig.updates, "fallbacks":rig.fallbacks,
            })
        });
        serde_json::json!({
            "frames":self.frames.load(std::sync::atomic::Ordering::Relaxed),
            "meshes":self.meshes, "leaves":self.leaves, "sample":sample, "live_palette":live,
            "index_pages":self.pool.as_ref().map(|pool| pool.lock().unwrap().status()),
        })
    }
}

pub(crate) struct PeopleCull {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    params: wgpu::Buffer,
    cmds: wgpu::Buffer,
    counts: wgpu::Buffer,
    meshes: u32,
    words: u32,
    headers: u32,
    status: Mutex<Status>,
}

/// The read-back of a past frame: per page (kept, left out).
struct Status {
    feedback: crate::bounds::Feedback<u64>,
    frame: u64,
    last: [u32; 16],
}

const COUNT_BYTES: u64 = 64;
// The last unused word before the per-slot kept and omitted counts.
const CASTER_CLASSES: u64 = COUNT_BYTES - 4;

impl super::AgentsGpu {
    pub(crate) fn page_cull(&self) -> Option<&PeopleCull> {
        self.page_cull.as_ref()
    }
}

/// The size of `agent-visible` in words: the cull's lists, and with the switch
/// the pages' after them.
pub(crate) fn visible_words(words: u64, per_page: bool) -> u64 {
    if per_page { words * (1 + PAGES) } else { words }
}

/// Exact page resolution is independent of pose or vertex format. Both
/// consumers supply the same header pairs and per-view request layout.
pub(crate) fn index_page_source() -> &'static str {
    let (_, shared) = source().split_once("// BEGIN INDEX PAGES").expect("index page lookup");
    shared.split_once("// END INDEX PAGES").expect("index page lookup").0
}

pub(crate) fn source() -> &'static str {
    crate::wgsl!("agents_page_cull.wgsl")
}

impl PeopleCull {
    #[allow(clippy::too_many_arguments)]
    pub fn new(device: &wgpu::Device, table: &SkinTable, agents: &wgpu::Buffer, cull_cmds: &wgpu::Buffer, visible: &wgpu::Buffer, views: &wgpu::Buffer, meshes: u32, words: u32) -> Self {
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("people page cull"), layout: None, module: &table.module, entry_point: Some("pa_cull"), compilation_options: Default::default(), cache: None });
        let buffer = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        use wgpu::BufferUsages as U;
        let params = buffer("people page cull params", 16, U::UNIFORM | U::COPY_DST);
        let headers = table.headers;
        let cmds = buffer("people page commands", PAGES * u64::from(meshes) * crate::DRAW_ARGS_BYTES, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        let counts = table.counts.clone();
        let resources = [&params, agents, &table.balls, cull_cmds, visible, views, &cmds, &counts];
        let entries: Vec<_> = resources.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("people page cull"), layout: &pipeline.get_bind_group_layout(0), entries: &entries });
        let status = Mutex::new(Status { feedback: crate::bounds::Feedback::new(device, COUNT_BYTES), frame: 0, last: [0; 16] });
        Self { pipeline, group, params, cmds, counts, meshes, words, headers, status }
    }

    /// Make the lists of the pages in `pages` (bits by slot) from cascade 0's.
    pub fn encode(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, pages: u32) {
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&[pages, self.meshes, self.words, self.headers]));
        enc.clear_buffer(&self.cmds, 0, None);
        enc.clear_buffer(&self.counts, CASTER_CLASSES, Some(2 * COUNT_BYTES - CASTER_CLASSES));
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("people page cull"), timestamp_writes: crate::pass_stamps::stamp("people page cull").compute() });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups((self.meshes * PAGES as u32).div_ceil(64), 1, 1);
        }
        let mut s = self.status.lock().unwrap();
        let Status { feedback, frame, last } = &mut *s;
        feedback.collect(|f| *f, |_, words| {
            if let Some(Ok(words)) = words.get(..16).map(TryInto::try_into) {
                *last = words;
            }
        });
        *frame += 1;
        feedback.stamp(queue, *frame);
        feedback.record_ranges(enc, *frame, &[(&self.counts, COUNT_BYTES, COUNT_BYTES, 0)], *frame);
    }

    /// Join this submission's VSM receipt before a later cull can replace
    /// the counts. The separate list readback may refer to different slots.
    pub(crate) fn copy_caster_classes(&self, enc: &mut wgpu::CommandEncoder, dst: &wgpu::Buffer, at: u64) {
        enc.copy_buffer_to_buffer(&self.counts, CASTER_CLASSES, dst, at, 4);
    }

    /// The page's draws of its own lists; the caster's pipeline, groups and
    /// buffers are set.
    pub fn issue(&self, pass: &mut wgpu::RenderPass<'_>, slot: usize) {
        pass.multi_draw_indexed_indirect(&self.cmds, slot as u64 * u64::from(self.meshes) * crate::DRAW_ARGS_BYTES, self.meshes);
    }

    /// The last read-back's counts: per page slot, instances kept and left out.
    pub fn pages(&self) -> Vec<serde_json::Value> {
        self.status.lock().unwrap().last.chunks(2).map(|p| serde_json::json!({"kept": p[0], "left_out": p[1]})).collect()
    }
}

#[cfg(test)]
#[path = "agents_page_cull_tests.rs"]
mod tests;
