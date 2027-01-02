//! Detached prop sections use the same index-page pool as posed people.
//! Original indirect commands own both the ordinary and resident draws.
//! Only complete immutable opaque LODs enter the catalogue.
use crate::{
    agents::page_cull::{
        index_page_source,
        residency::{COUNTERS, Pool},
    },
    cluster_geometry::CLUSTER_TRIANGLES,
    props_lib::{GpuPropMesh, GpuPropModel, PropVertex},
};
use glam::Vec3;
use serde_json::{Value, json};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use wgpu::{Buffer, BufferUsages as U, Device, Queue, util::DeviceExt};

#[cfg(test)]
mod tests;

pub(super) struct Catalogue {
    bounds: Vec<[u32; 2]>,
    ranges: Vec<Option<(u32, u32, i32)>>,
}

// Excludes dynamic plant, wire, pad, grade, hull and impostor geometry.
// Include the independently registered inventory plate variants carried by posts.
fn rigid(id: usize) -> bool {
    use crate::props_lib2::{SIGN_MODEL_BASE, SIGNAL_POLE_BASE};
    use eo_props::Model;
    (SIGN_MODEL_BASE as usize..SIGNAL_POLE_BASE as usize).contains(&id)
        || id == Model::SignPost as usize
        || id == Model::SignPlate as usize
        || (Model::Hydrant as usize..=Model::SignalCabinet as usize).contains(&id)
}

fn leaves(
    vertices: &[PropVertex],
    indices: &[u32],
    mesh: &GpuPropMesh,
) -> Option<(u32, Vec<[u32; 2]>)> {
    if mesh.count == 0
        || mesh.count % 3 != 0
        || mesh.pad != 0
        || mesh.cut_count != 0
        || mesh.glass_count != 0
        || mesh.glass_slot != 0
    {
        return None;
    }
    let input = indices.get(mesh.first as usize..mesh.first.checked_add(mesh.count)? as usize)?;
    // As for a skinned section, coalesce complete clusters on large meshes.
    let leaf = CLUSTER_TRIANGLES * 3;
    let stride = input.len().div_ceil(leaf * CLUSTER_TRIANGLES) * leaf;
    let mut pairs = Vec::new();
    for chunk in input.chunks(stride) {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for &i in chunk {
            let k = usize::try_from(i64::from(mesh.base_vertex) + i64::from(i)).ok()?;
            let v = vertices.get(k)?;
            let p = Vec3::from(v.pos);
            if !p.is_finite() || v.pad != 0 {
                return None;
            }
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let c = (lo + hi) * 0.5;
        let radius = c.distance(lo).max(c.distance(hi));
        if !radius.is_finite() {
            return None;
        }
        pairs.push([c.x.to_bits(), c.y.to_bits()]);
        pairs.push([c.z.to_bits(), radius.to_bits()]);
    }
    Some((stride as u32, pairs))
}

impl Catalogue {
    pub(super) fn new(
        models: &[GpuPropModel],
        meshes: &[GpuPropMesh],
        vertices: &[PropVertex],
        indices: &[u32],
        limit: usize,
    ) -> Option<Self> {
        let reserved = models.len().checked_add(meshes.len().checked_mul(3)?)?;
        if reserved > limit {
            return None;
        }
        let mut bounds = vec![[0; 2]; reserved];
        let mut ranges = vec![None; meshes.len()];
        for (id, model) in models.iter().enumerate().filter(|(i, _)| rigid(*i)) {
            bounds[id][0] = 1;
            for &mesh in &model.meshes {
                let k = mesh as usize;
                let Some(m) = meshes.get(k) else { continue };
                if ranges[k].is_some() {
                    continue;
                }
                let Some((stride, leaves)) = leaves(vertices, indices, m) else {
                    continue;
                };
                if bounds.len() + leaves.len() > limit {
                    continue;
                }
                let h = models.len() + k * 3;
                bounds[h] = [m.first, m.count];
                bounds[h + 1] = [m.base_vertex as u32, bounds.len() as u32];
                bounds[h + 2] = [(leaves.len() / 2) as u32, stride];
                bounds.extend(leaves);
                ranges[k] = Some((m.first, m.count, m.base_vertex));
            }
        }
        ranges
            .iter()
            .any(Option::is_some)
            .then_some(Self { bounds, ranges })
    }

    pub(super) fn pool(&self, d: &Device, indices: &[u32], preceding_tail: usize) -> Option<Pool> {
        let limit = d
            .limits()
            .max_buffer_size
            .min(d.limits().max_storage_buffer_binding_size);
        Pool::rigid(
            indices,
            indices.len().checked_add(preceding_tail / 4)?,
            &self.ranges,
            limit,
            crate::cluster_draw::ClusterDraw::skin_page_slots,
        )
    }
}

pub(super) struct Inputs<'a> {
    pub instances: &'a Buffer,
    pub models: &'a Buffer,
    pub records: &'a Buffer,
    pub visible: &'a Buffer,
    pub commands: &'a Buffer,
    pub stats: &'a Buffer,
    pub cascades: &'a Buffer,
    pub params: [&'a Buffer; 2],
}

fn shader(types: &str) -> String {
    // Use the same frusta, packed transform and command ABI as classify.
    let cull = crate::wgsl!("../props_cull.wgsl");
    let (bindings, _) = cull.split_once("fn pr_sphere(").unwrap();
    let (_, tests) = cull.split_once("fn pr_in_camera(").unwrap();
    let (tests, _) = tests.split_once("fn pr_mesh_at(").unwrap();
    format!(
        "{types}\n{bindings}\nfn pr_in_camera({tests}\n{}\nconst PIECE_TILE_M: f32 = {:?};\n{}",
        index_page_source(),
        eo_street::STREET_TILE_M,
        crate::wgsl!("loose_pages.wgsl")
    )
}

fn instance_tile(word: u32) -> Option<[i32; 2]> {
    let halves = [word & 0xffff, word >> 16];
    (!halves.contains(&0)).then(|| halves.map(|n| n as i32 - 32768))
}

pub(super) struct Pages {
    pipeline: wgpu::ComputePipeline,
    groups: [wgpu::BindGroup; 2],
    counts: Buffer,
    pool: Mutex<Pool>,
    feedback: crate::city_counts::Ring,
    requests: u64,
    meshes: u32,
    roster: Mutex<Vec<(u32, u32)>>,
    active: AtomicBool,
    since: AtomicU64,
    frames: AtomicU64,
}

impl Pages {
    pub(super) fn new(
        d: &Device,
        catalogue: Catalogue,
        pool: Pool,
        types: &str,
        input: Inputs<'_>,
    ) -> Self {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Nanite detached prop spans"),
            source: wgpu::ShaderSource::Wgsl(shader(types).into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Nanite detached prop spans"),
            layout: None,
            module: &module,
            entry_point: Some("piece_commands"),
            compilation_options: Default::default(),
            cache: None,
        });
        let make = |label, bytes: &[u8], usage| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: U::STORAGE | usage,
            })
        };
        let bounds = make(
            "Rigid section bounds",
            bytemuck::cast_slice(&catalogue.bounds),
            U::empty(),
        );
        let counts = make(
            "Rigid page map",
            bytemuck::cast_slice(&pool.initial_words()),
            U::COPY_SRC | U::COPY_DST,
        );
        let groups = input.params.map(|params| {
            let buffers = [
                (0, params),
                (1, input.instances),
                (2, input.models),
                (4, input.records),
                (5, input.visible),
                (7, input.commands),
                (8, input.stats),
                (9, input.cascades),
                (11, &bounds),
                (12, &counts),
            ];
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Rigid prop spans"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &buffers.map(|(binding, b)| wgpu::BindGroupEntry {
                    binding,
                    resource: if binding == 9 {
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: b,
                            offset: 0,
                            size: std::num::NonZeroU64::new(768),
                        })
                    } else {
                        b.as_entire_binding()
                    },
                }),
            })
        });
        let requests = pool.request_words();
        Self {
            pipeline,
            groups,
            counts,
            pool: Mutex::new(pool),
            requests: requests as u64 * 4,
            feedback: crate::city_counts::Ring::new(d, COUNTERS + requests),
            meshes: catalogue.ranges.len() as u32,
            roster: Default::default(),
            active: Default::default(),
            since: Default::default(),
            frames: Default::default(),
        }
    }

    pub(super) fn set_parts(&self, parts: impl Iterator<Item = (u32, u32)>) {
        let mut roster = self.roster.lock().unwrap();
        let incoming = parts.collect::<Vec<_>>();
        self.active.store(!incoming.is_empty(), Ordering::Relaxed);
        if incoming != *roster {
            self.since
                .store(self.frames.load(Ordering::Relaxed), Ordering::Relaxed);
            *roster = incoming;
        }
    }

    fn latest(&self) -> Option<(u64, u64, Vec<u32>)> {
        if !self.active.load(Ordering::Relaxed) {
            return None;
        }
        let (age, words) = self.feedback.latest()?;
        let serial = self.frames.load(Ordering::Relaxed).saturating_sub(age + 1);
        (serial > self.since.load(Ordering::Relaxed)).then_some((serial, age + 1, words))
    }

    pub(super) fn upload(&self, queue: &Queue, indices: &Buffer) {
        if let Some((serial, _, words)) = self.latest() {
            self.pool.lock().unwrap().update(
                queue,
                indices,
                &self.counts,
                serial,
                &words[COUNTERS..],
            );
        }
    }

    // Capture the preceding frame after both early and late paths completed.
    // Never request geometry or issue a dispatch just because the switch is on.
    pub(super) fn begin(&self, enc: &mut wgpu::CommandEncoder, enabled: bool) {
        if !enabled {
            self.since
                .store(self.frames.load(Ordering::Relaxed), Ordering::Relaxed);
            self.active.store(false, Ordering::Relaxed);
            return;
        }
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        let size = COUNTERS as u64 * 4 + self.requests;
        if self.frames.fetch_add(1, Ordering::Relaxed) > 0 {
            self.feedback.record(enc, &[(&self.counts, 0, size)]);
        }
        enc.clear_buffer(&self.counts, 0, Some(size));
    }

    pub(super) fn encode(&self, pass: &mut wgpu::ComputePass<'_>, late: bool) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.groups[usize::from(late)], &[]);
        pass.dispatch_workgroups(self.meshes.div_ceil(64), if late { 1 } else { 2 }, 1);
    }

    pub(super) fn status(&self) -> Value {
        let sample = self.latest();
        let pool = self.pool.lock().unwrap();
        let mut state = pool.status();
        state["scope"] = json!(
            "Rigid opaque camera and cascade 0 commands. Each tile is the submitted GPU instance origin in XZ, with no pixel or ray visibility implied."
        );
        let parts = self.roster.lock().unwrap().len();
        let sample = sample.map(|(serial, age, w)| {
            let view = |v: usize| {
                let first = 10 + v * 10;
                let witness = (w[v] != 0).then(|| {
                    json!({
                        "instance": w[first], "model": w[first+1], "mesh": w[first+2],
                        "instance_tile": instance_tile(w[30+v]),
                        "packed_pose": w[first+3], "source_first": w[first+4],
                        "source_count": w[first+5], "page_first": w[first+6],
                        "draw_count": w[first+7], "instances": w[first+8], "loose": w[first+9],
                    })
                });
                json!({
                    "resident_commands": w[v], "trimmed_commands": w[2+v],
                    "missing_commands": w[4+v], "unsupported_commands": w[8+v],
                    "witness": witness,
                })
            };
            json!({
                "serial": serial, "age": age, "generation": w[7], "active": w[0]+w[1]>0,
                "camera": view(0), "sun": view(1),
            })
        });
        let fallback = match sample.as_ref() {
            _ if parts == 0 => "no detached parts",
            _ if !self.active.load(Ordering::Relaxed) => "prop views suppressed",
            None => "awaiting current camera and sun feedback",
            Some(s) if s["active"] == true => "",
            Some(s)
                if ["camera", "sun"]
                    .iter()
                    .any(|v| s[*v]["missing_commands"].as_u64().unwrap_or(0) > 0) =>
            {
                "index pages missing or over budget"
            }
            Some(_) => "no eligible visible opaque command",
        };
        json!({"bound_parts": parts, "pool": state, "sample": sample, "fallback": fallback})
    }
}
