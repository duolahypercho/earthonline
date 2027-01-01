//! (`--posed-page-cull`) Each virtual sun page draws only the people that can
//! reach it (agents_page_cull.wgsl). The picture is the same: the vertex stage
//! skins a person's vertex by a weighted sum of its joints' rows, each a blend
//! of baked frames with weights that sum to one, so no vertex can leave the ball
//! made here over every joint and every frame. Vehicles, trains, creatures and
//! any model with a live palette are not bounded.
//!
//! The pages' lists lie past the cull's own in `agent-visible`, so the draws
//! keep their bind group and shader; only the commands differ. Without the
//! switch the buffer has its old size. A clustered camera also consumes the
//! same swept bounds without requiring the page list or allocating it.

use std::sync::Mutex;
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
        let mut reach = 0.0f32;
        for (j, (lo, hi)) in boxes.iter().enumerate().filter(|(_, b)| b.0[0] <= b.1[0]) {
            let center: [f32; 3] = std::array::from_fn(|k| (lo[k] + hi[k]) * 0.5);
            let size: [f32; 3] = std::array::from_fn(|k| (hi[k] - lo[k]) * 0.5);
            let half = size.iter().map(|v| v * v).sum::<f32>().sqrt();
            for frame in 0..frames {
                let at = (skeleton as usize + frame as usize * joints as usize + j) * 3;
                let rows = self.bones.get(at..at + 3)?;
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
        let radius = reach * most + off * MIDDLE;
        radius.is_finite().then(|| radius.max(MIDDLE))
    }
}

/// One immutable upload for both the camera and the virtual sun pages.
pub(crate) struct SkinTable {
    module: wgpu::ShaderModule,
    balls: wgpu::Buffer,
    headers: u32,
    meshes: u32,
    leaves: u32,
}

impl SkinTable {
    pub(crate) fn new(device: &wgpu::Device, skins: &Skins<'_>, clusters: bool) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("agents_page_cull.wgsl"), source: wgpu::ShaderSource::Wgsl(source().into()),
        });
        let limit = if clusters { device.limits().max_storage_buffer_binding_size as usize / 8 } else { 0 };
        let (table, headers) = skins.table(limit);
        let mut meshes = 0;
        let mut leaves = 0;
        if headers > 0 {
            for k in 0..skins.meshes.len() {
                let count = table[headers as usize + k * 3 + 2][0];
                meshes += u32::from(count > 0);
                leaves += count;
            }
        }
        let balls = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("people swept bounds"), contents: bytemuck::cast_slice(&table),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Self { module, balls, headers, meshes, leaves }
    }
}

pub(crate) struct CameraCull {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    counts: wgpu::Buffer,
    feedback: crate::city_counts::Ring,
    frames: std::sync::atomic::AtomicU64,
    meshes: u32,
    leaves: u32,
}

impl CameraCull {
    pub(crate) fn new(
        device: &wgpu::Device, table: &SkinTable, agents: &wgpu::Buffer, commands: &wgpu::Buffer,
        visible: &wgpu::Buffer, camera: &wgpu::Buffer, stats: &wgpu::Buffer,
    ) -> Option<Self> {
        if table.headers == 0 || table.leaves == 0 { return None; }
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("people camera spans"), layout: None, module: &table.module,
            entry_point: Some("pa_camera_cull"), compilation_options: Default::default(), cache: None,
        });
        use wgpu::BufferUsages as U;
        let counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("people camera counts"), size: COUNT_BYTES, mapped_at_creation: false,
            usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
        });
        let buffers = [(1, agents), (2, &table.balls), (4, visible), (6, commands), (7, &counts), (8, camera), (9, stats)];
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("people camera spans"), layout: &pipeline.get_bind_group_layout(0),
            entries: &buffers.map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }),
        });
        Some(Self { pipeline, group, counts, feedback: crate::city_counts::Ring::new(device, 4),
            frames: Default::default(), meshes: table.meshes, leaves: table.leaves })
    }

    // Before the next early cull, both previous camera paths have submitted.
    pub(crate) fn begin(&self, enc: &mut wgpu::CommandEncoder) {
        if self.frames.load(std::sync::atomic::Ordering::Relaxed) != 0 {
            self.feedback.record(enc, &[(&self.counts, 0, 16)]);
        }
        enc.clear_buffer(&self.counts, 0, None);
    }

    pub(crate) fn encode(&self, pass: &mut wgpu::ComputePass<'_>, mesh_count: u32) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(mesh_count.div_ceil(64), 1, 1);
        self.frames.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn status(&self) -> serde_json::Value {
        let sample = self.feedback.latest().map(|(age, words)| serde_json::json!({
            "age":age + 1, "commands":words[0], "instances":words[1],
            "trimmed_commands":words[2], "omitted_triangles":words[3],
        }));
        serde_json::json!({
            "frames":self.frames.load(std::sync::atomic::Ordering::Relaxed),
            "meshes":self.meshes, "leaves":self.leaves, "sample":sample,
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

/// The size of `agent-visible` in words: the cull's lists, and with the switch
/// the pages' after them.
pub(crate) fn visible_words(words: u64, per_page: bool) -> u64 {
    if per_page { words * (1 + PAGES) } else { words }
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
        let counts = buffer("people page cull counts", COUNT_BYTES, U::STORAGE | U::COPY_SRC | U::COPY_DST);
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
        enc.clear_buffer(&self.counts, 0, None);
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
        feedback.record(enc, *frame, &[(&self.counts, COUNT_BYTES, 0)], *frame);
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
