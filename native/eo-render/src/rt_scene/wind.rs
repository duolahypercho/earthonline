//! Dynamic primary sun geometry. Only the BLAS positions change. The immutable
//! index order and the leaf table still identify each triangle and UV mask.
use super::{LeafState, RtPropInstance};
use crate::{props_lib::{P_CUT, P_LEAF, P_PARK_BOTANICAL, PropLibrary}, rt_leaf::{MASK_OPAQUE, RtLeafPart}};
use glam::Vec3;
use std::collections::HashMap;
use wgpu::util::DeviceExt;

mod witness;
pub(crate) use witness::sun;
pub(super) use witness::{Witness, publish_witness, report_witness, witness_requested};

pub(super) const SLOTS: usize = 8;
const VERTICES: u32 = 8192;
const TRIANGLES: u32 = 4096;
const DISTANCE_M: f32 = 16.;
const LEAF: u32 = 1 << 31;
const POSE_BYTES: u64 = SLOTS as u64 * VERTICES as u64 * 16;

#[derive(Default)]
pub(crate) struct Catalog {
    remap: Vec<u32>,
    meshes: HashMap<u32, (u32, u32)>,
}

impl Catalog {
    pub(crate) fn register(&mut self, lib: &PropLibrary, mesh: u32, map: &HashMap<u32, u32>, parts: &[RtLeafPart]) {
        // Each slot has exactly one nonopaque geometry. Never split a
        // multi-material crown or replace its hardware-opaque wood.
        let [part] = parts else { return };
        if part.mask == MASK_OPAQUE || map.is_empty() || map.len() > VERTICES as usize
            || part.indices.len() > 3 * TRIANGLES as usize
            || self.remap.len() + map.len() > super::LEAF_VERT_CAP
        {
            return;
        }
        let base = self.remap.len();
        self.remap.resize(base + map.len(), 0);
        for (&src, &index) in map {
            let v = &lib.vertices[src as usize];
            let Some(material) = lib.materials.get(v.material as usize) else {
                self.remap.truncate(base);
                return;
            };
            let flags = material.flags;
            let botanical = P_CUT | P_PARK_BOTANICAL;
            let leaf = flags & P_LEAF != 0 || flags & botanical == botanical;
            self.remap[base + index as usize] = src | if leaf { LEAF } else { 0 };
        }
        self.meshes.insert(mesh, (base as u32, map.len() as u32));
    }

    pub(crate) fn upload(self, d: &wgpu::Device, types: &str, params: &wgpu::Buffer, instances: &wgpu::Buffer, vertices: &wgpu::Buffer) -> Option<Gpu> {
        let limit = u64::from(d.limits().max_storage_buffer_binding_size).min(d.limits().max_buffer_size);
        if self.meshes.is_empty() || [instances.size(), vertices.size(), POSE_BYTES, self.remap.len() as u64 * 4]
            .into_iter().any(|size| size > limit) {
            return None;
        }
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wind leaf positions"), source: wgpu::ShaderSource::Wgsl(source(types).into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wind leaf positions"), layout: None, module: &module, entry_point: Some("pose_cards"),
            compilation_options: Default::default(), cache: None,
        });
        let remap = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wind leaf source vertices"), contents: bytemuck::cast_slice(&self.remap),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let buffer = |label, size, extra| d.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | extra, mapped_at_creation: false,
        });
        let jobs = buffer("wind leaf jobs", (SLOTS * 48) as u64, wgpu::BufferUsages::COPY_DST);
        let positions = buffer("wind leaf positions", POSE_BYTES, wgpu::BufferUsages::BLAS_INPUT);
        let inputs = [params, instances, vertices, &remap, &jobs, &positions];
        let entries: Vec<_> = inputs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32, resource: b.as_entire_binding(),
        }).collect();
        let bindings = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wind leaf poses"), layout: &pipeline.get_bind_group_layout(0), entries: &entries,
        });
        let blas = std::array::from_fn(|_| d.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("wind leaf BLAS"), flags: super::local::flags(wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD),
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size(VERTICES, TRIANGLES * 3)] },
        ));
        let bytes = positions.size() + jobs.size() + remap.size();
        Some(Gpu { meshes: self.meshes, pipeline, bindings, jobs, positions, blas, bytes, view: Default::default() })
    }
}

fn size(vertex_count: u32, index_count: u32) -> wgpu::BlasTriangleGeometrySizeDescriptor {
    wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3, vertex_count, index_format: Some(wgpu::IndexFormat::Uint32),
        index_count: Some(index_count), flags: wgpu::AccelerationStructureGeometryFlags::empty(),
    }
}

fn source(types: &str) -> String {
    let code = format!("{types}\nconst WIND_SLOT_VERTICES: u32 = {VERTICES}u;\n{}", crate::wgsl!("wind.wgsl"));
    // The fourth component is padding for the only production consumer:
    // Float32x3 BLAS vertices at stride 16. With the explicit witness only,
    // use it to carry the actual accepted owner's shader clock bits.
    if witness::enabled() { witness::pose_source(code) } else { code }
}

// A preference only. A rest sphere may cross the frustum itself or throw a
// shadow into it. This makes no claim about occlusion, alpha or actual hits.
#[derive(Clone, Copy)]
struct View {
    eye: Vec3,
    planes: [glam::Vec4; 6],
    away: Vec3,
}

impl View {
    fn new(eye: Vec3, planes: [[f32; 4]; 6], key: [f64; 3]) -> Option<Self> {
        let planes = planes.map(glam::Vec4::from_array);
        let away = -Vec3::from_array(key.map(|x| x as f32)).try_normalize()?;
        (eye.is_finite() && planes.iter().all(|p| p.is_finite())).then_some(Self { eye, planes, away })
    }

    fn for_frame(cameras: &crate::FrameCameras<'_>, key: [f64; 3]) -> Option<Self> {
        let lens = cameras.source;
        let planes = crate::camera::frustum_planes(lens.view_proj()).map(|p| p.to_array());
        Self::new(lens.eye, planes, key)
    }

    fn may_cast(&self, center: Vec3, radius: f32) -> bool {
        // Clip the sphere's sweep against the normalized planes. Require an
        // overlapping interval on all six, including the camera near plane.
        let mut first = 0.0f32;
        let mut last = crate::rt_shadow::RtShadowConfig::default().reach_m;
        for plane in self.planes {
            let offset = plane.dot(center.extend(1.)) + radius;
            let slope = plane.truncate().dot(self.away);
            if slope > 0. {
                first = first.max(-offset / slope);
            } else if slope < 0. {
                last = last.min(-offset / slope);
            } else if offset < 0. {
                return false;
            }
            if first > last { return false; }
        }
        true
    }
}

pub(crate) struct Gpu {
    view: std::sync::Mutex<Option<View>>,
    meshes: HashMap<u32, (u32, u32)>,
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    jobs: wgpu::Buffer,
    pub(super) positions: wgpu::Buffer,
    pub(super) blas: [wgpu::Blas; SLOTS],
    pub(crate) bytes: u64,
}

pub(super) struct Pick {
    pub twin: usize,
    pub size: wgpu::BlasTriangleGeometrySizeDescriptor,
    pub first_index: u32,
    pub first_vertex: u32,
    pub origin: Vec3,
}

#[derive(Default)]
pub(super) struct Plan {
    pub picks: Vec<Pick>,
    pub triangles: u64,
    pub candidates: u32,
    pub preferred: Option<usize>,
    pub projected: Option<u32>,
    pub over_slots: u32,
    pub over_triangles: u32,
    jobs: [[u32; 12]; SLOTS],
}

impl Plan {
    // Priority order can differ from the TLAS order. A moving twin keeps
    // its own compute output, index range and BLAS slot in either order.
    pub(super) fn slot_of(&self, twin: usize) -> Option<usize> {
        self.picks.iter().position(|pick| pick.twin == twin)
    }

    fn admit(&mut self, twin: usize, slot: u32, p: &RtPropInstance, base: u32, n: u32, index: u32, count: u32, budget: u64) {
        self.candidates += 1;
        let i = self.picks.len();
        if i == SLOTS {
            self.over_slots += 1;
            return;
        }
        if self.triangles + u64::from(count / 3) > budget {
            self.over_triangles += 1;
            return;
        }
        let first_vertex = (i as u32) * VERTICES;
        let job = &mut self.jobs[i];
        job[..4].copy_from_slice(&[slot, base, n, p.variant]);
        job[4..7].copy_from_slice(&p.pos.map(f32::to_bits));
        job[7] = p.yaw.to_bits();
        job[8..11].copy_from_slice(&p.scale.map(f32::to_bits));
        job[11] = p.model;
        self.picks.push(Pick { twin, first_index: index, first_vertex, size: size(n, count), origin: super::local::origin(Vec3::from_array(p.pos)) });
        self.triangles += u64::from(count / 3);
    }
}

pub(super) fn addressed_motion(prev: &[RtPropInstance], next: &[RtPropInstance], slots: &[u32]) -> bool {
    prev.iter().zip(next).zip(slots).any(|((a, b), &slot)| slot < crate::props::INSTANCE_CAPACITY && a != b)
}

pub(super) fn record_twins(leaf: &mut LeafState, twins: &[(u32, usize, Option<usize>)]) {
    leaf.wind_twins.clear();
    for &(id, src, _) in twins {
        if leaf.wind_slots.get(src).is_some_and(|&i| i < crate::props::INSTANCE_CAPACITY) {
            leaf.wind_twins.push((id, src));
        }
    }
}

fn geometry(leaf: &LeafState, id: u32, n: u32) -> Option<(u32, u32)> {
    let [(_, nv, first, count, false)] = leaf.models.get(&id)?.parts.as_slice() else { return None };
    (n == *nv && *count <= TRIANGLES * 3).then_some((*first, *count))
}

impl Gpu {
    // Rank against the authored lens, independent of temporal sampling.
    pub(crate) fn set_view(&self, cameras: &crate::FrameCameras<'_>, key: [f64; 3], active: bool) {
        let view = if active { View::for_frame(cameras, key) } else { None };
        *self.view.lock().unwrap() = view;
    }

    pub(super) fn in_range(&self, leaf: &LeafState, props: &[RtPropInstance], eye: Vec3, budget: u64) -> bool {
        // Only an admitted twin can wake an idle TLAS. A model dropped
        // for missing masks or a full arena stays on its normal fallback.
        leaf.wind_twins.iter().any(|&(id, src)| {
            props.get(src).is_some_and(|p| Vec3::from_array(p.pos).distance_squared(eye) <= DISTANCE_M * DISTANCE_M)
                && self.meshes.get(&id).and_then(|&(_, n)| geometry(leaf, id, n))
                    .is_some_and(|(_, count)| u64::from(count / 3) <= budget)
        })
    }

    pub(super) fn plan(&self, leaf: &LeafState, props: &[RtPropInstance], twins: &[(u32, usize, Option<usize>)], eye: Vec3, budget: u64) -> Plan {
        let view = *self.view.lock().unwrap();
        choose(&self.meshes, leaf, props, twins, eye, budget, view)
    }

    pub(super) fn dispatch(&self, enc: &mut wgpu::CommandEncoder, queue: &wgpu::Queue, plan: &Plan) {
        if plan.picks.is_empty() { return; }
        let work = &plan.jobs[..plan.picks.len()];
        queue.write_buffer(&self.jobs, 0, bytemuck::cast_slice(work));
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("wind leaf poses"), timestamp_writes: None });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.dispatch_workgroups(work.iter().map(|j| j[2]).max().unwrap().div_ceil(64), work.len() as u32, 1);
    }
}

fn choose(
    meshes: &HashMap<u32, (u32, u32)>, leaf: &LeafState, props: &[RtPropInstance],
    twins: &[(u32, usize, Option<usize>)], eye: Vec3, budget: u64, view: Option<View>,
) -> Plan {
    let mut plan = Plan::default();
    let view = view.filter(|v| v.eye == eye);
    // At most one twin per ranked prop. Keep distance order within each
    // group and let all other casters use any remaining triangle budget.
    let mut deferred = [false; super::MAX_RT_PROPS];
    for fallback in [false, true] {
        for (twin, &(id, src, _)) in twins.iter().enumerate() {
            if fallback && !deferred[twin] { continue; }
            let Some(&slot) = leaf.wind_slots.get(src).filter(|&&i| i < crate::props::INSTANCE_CAPACITY) else { continue };
            let p = &props[src];
            if Vec3::from_array(p.pos).distance_squared(eye) > DISTANCE_M * DISTANCE_M { continue; }
            let Some(&(base, n)) = meshes.get(&id) else { continue };
            let Some((first, count)) = geometry(leaf, id, n) else { continue };
            if !fallback && let Some(v) = &view && let Some((_, center, radius)) = leaf.sphere(p)
                && !v.may_cast(center, radius) {
                deferred[twin] = true;
                continue;
            }
            plan.admit(twin, slot, p, base, n, first, count, budget);
        }
        if view.is_none() { break; }
        if !fallback {
            plan.projected = Some(plan.candidates);
            plan.preferred = Some(plan.picks.len());
        }
    }
    plan
}

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Stats {
    pub preferred: Option<usize>,
    pub projected: Option<u32>,
    pub over_slots: u32,
    pub over_triangles: u32,
    pub bytes: u64,
    pub candidates: u32,
    pub placed: usize,
    pub triangles: u64,
}

impl Stats {
    pub(super) fn json(self) -> Option<serde_json::Value> {
        (self.bytes != 0).then(|| serde_json::json!({
            "eligible":self.candidates, "scheduled":self.placed, "triangles":self.triangles,
            "eligible_swept_frustum_estimate": self.projected,
            "scheduled_swept_frustum_estimate": self.preferred,
            "rest_slot_limit": self.over_slots, "rest_triangle_limit": self.over_triangles,
            "buffer_bytes":self.bytes, "blas_slots":SLOTS, "blas_capacity_triangles":SLOTS * TRIANGLES as usize,
            "driver_blas_and_scratch_bytes":serde_json::Value::Null,
        }))
    }
}

#[cfg(test)]
pub(crate) enum Probe {
    Moving,
    NextGust,
    OtherArena,
    Retired,
    Reused,
}

#[cfg(test)]
pub(crate) fn pose_probe(scene: &super::RtScene, points: [[f32; 3]; 4], probe: Probe) {
    use crate::{props::GpuPropInstance, props_lib::PropVertex};
    let d = &scene.device;
    let upload = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("wind leaf probe"), contents, usage,
    });
    let p = scene.state.lock().unwrap().props[0];
    let mut raw = GpuPropInstance { pos: p.pos, yaw: p.yaw, scale: p.scale, model: p.model, variant: p.variant, ..Default::default() };
    if matches!(probe, Probe::Reused) {
        raw.variant ^= 1;
    }
    let vertices = points.map(|pos| PropVertex { pos, pad: 1f32.to_bits(), ..Default::default() });
    // Slot zero is empty. An accidental use of the twin index misses the tree.
    let arena = [crate::props::EMPTY, raw];
    let uniforms = |seconds| crate::props::wind_probe_params(seconds, arena.len() as u32);
    let params = upload(&uniforms(1.), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let vi = upload(bytemuck::cast_slice(&arena), wgpu::BufferUsages::STORAGE);
    let vv = upload(bytemuck::cast_slice(&vertices), wgpu::BufferUsages::STORAGE);
    let catalog = Catalog { remap: (0..4).map(|i| i | LEAF).collect(), meshes: HashMap::from([(0, (0, 4))]) };
    let gpu = catalog.upload(d, &crate::props::pr_types_src(), &params, &vi, &vv).unwrap();
    scene.bind_wind_source(&vi, gpu.bytes);
    scene.sync_props_with_leaf_slots(Vec3::ZERO, &[p], None, &[1]);
    let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut st = scene.state.lock().unwrap();
        scene.update_scene(&mut st, &mut enc, Vec3::ZERO, 2, true, Some((&vi, &gpu)), Default::default());
        assert_eq!(st.stats.wind.placed, 1);
        assert_eq!(st.stats.wind.triangles, 2);
        let leaf = st.leaf.as_mut().unwrap();
        assert!(gpu.in_range(leaf, &[p], Vec3::ZERO, 2));
        assert!(!gpu.in_range(leaf, &[p], Vec3::ZERO, 1));
        assert!(!gpu.in_range(leaf, &[p], Vec3::X * 32., 2));
        // A full TLAS can omit a selected mesh despite a valid mask and slot.
        let admitted = leaf.wind_twins.clone();
        record_twins(leaf, &[]);
        assert!(!gpu.in_range(leaf, &[p], Vec3::ZERO, 2));
        leaf.wind_twins = admitted;
    }
    scene.queue.submit([enc.finish()]);
    // Same snapshot and model throughout. Neither resync nor forced settling
    // may hide a missing BLAS refresh, retirement or camera-only wakeup.
    let advance = |eye, expected| {
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut st = scene.state.lock().unwrap();
            st.frame_seq += 1;
            assert!(!st.dyn_dirty);
            scene.update_scene(&mut st, &mut enc, eye, 2, false, Some((&vi, &gpu)), Default::default());
            assert_eq!(st.stats.wind.placed, expected);
        }
        scene.queue.submit([enc.finish()]);
    };
    if matches!(probe, Probe::Moving) {
        advance(Vec3::X * (DISTANCE_M + 1.), 0);
        advance(Vec3::ZERO, 1);
    }
    if matches!(probe, Probe::NextGust) {
        scene.queue.write_buffer(&params, 0, &uniforms(5.));
        advance(Vec3::ZERO, 1);
    }
    if matches!(probe, Probe::OtherArena) {
        // Identical bytes at the same slot of a different arena confer no ownership.
        let other = upload(bytemuck::cast_slice(&arena), wgpu::BufferUsages::STORAGE);
        scene.bind_wind_source(&other, gpu.bytes);
        advance(Vec3::ZERO, 0);
    }
    if matches!(probe, Probe::Retired) {
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        scene.update(&mut enc, Vec3::ZERO);
        scene.queue.submit([enc.finish()]);
        assert_eq!(scene.stats().wind.placed, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_wind_leaf_shadows_hold_capacity_and_preserve_sparse_twin_indices() {
        let p = RtPropInstance { pos: [1., 0., 0.], yaw: 0.1, scale: [1.; 3], model: 6, variant: 4, color: [1.; 3] };
        let mut plan = Plan::default();
        plan.admit(0, 2, &p, 0, 4, 0, 6, 1);
        assert!(plan.picks.is_empty(), "no partial allocations");
        for i in 0..SLOTS + 2 {
            plan.admit(2 * i + 1, 21 + i as u32, &p, 0, 4, 15, 6, 1000);
        }
        assert_eq!(plan.picks.len(), SLOTS);
        for (i, pick) in plan.picks.iter().enumerate() {
            assert_eq!(pick.twin, 2 * i + 1);
            assert_eq!(plan.jobs[i][0], 21 + i as u32);
            assert_eq!(plan.jobs[i][3], p.variant);
            assert_eq!(pick.first_vertex, i as u32 * VERTICES);
        }
        assert_eq!(plan.triangles, SLOTS as u64 * 2);
    }

    #[test]
    fn rt_wind_leaf_shadows_keep_the_authored_lens_across_temporal_samples() {
        use crate::{FrameCameras, camera::Camera};
        let mut cam = Camera::new(Vec3::ZERO, 0., 0., 1.);
        cam.fov_y_deg = 90.;
        cam.jitter = [0.25, 0.];
        let tree = RtPropInstance { pos: [0.; 3], yaw: 0., scale: [1.; 3], model: 6, variant: 2, color: [1.; 3] };
        let mut props = vec![tree; SLOTS + 1];
        for (i, p) in props[..SLOTS - 1].iter_mut().enumerate() {
            p.pos[2] = -(i as f32 + 1.);
        }
        // At z = -8 the shifted right plane is x = 6. A 20 cm sphere
        // grazes it at x = 6.25. A half-pixel sample can bridge the gap.
        let edge = SLOTS - 1;
        let central = SLOTS;
        props[edge].pos = [6.251, 0., -8.];
        props[central].pos = [0., 0., -12.];
        let twins: Vec<_> = (0..props.len()).map(|i| (4, i, Some(i))).collect();
        let meshes = HashMap::from([(4, (0, 4))]);
        let mut leaf = LeafState { wind_slots: (20..20 + props.len() as u32).collect(), ..Default::default() };
        leaf.picks.insert(tree.model, crate::rt_leaf::RtLeafPick {
            model_id: tree.model, near: 4, far: 4, close: u32::MAX,
            close_m: 0., level1_m: 68., center: [0.; 3], radius: 0.2,
        });
        leaf.models.insert(4, super::super::LeafModelEntry {
            geo_base: 0, parts: vec![(0, 4, 15, 6, false)], triangles: 2, blas: None,
        });
        // A vertical sun cannot project an excluded sphere back through a side plane.
        let winner = |frame: &FrameCameras<'_>| {
            let view = View::for_frame(frame, [0., 1., 0.]).unwrap();
            let plan = choose(&meshes, &leaf, &props, &twins, cam.eye, u64::MAX, Some(view));
            assert_eq!(plan.preferred, Some(SLOTS));
            plan.jobs[SLOTS - 1][0]
        };
        let centered = Camera { jitter: [0.; 2], ..cam };
        assert_eq!(winner(&FrameCameras::new(&centered, [0.; 2])), leaf.wind_slots[edge]);
        for dx in [-1. / 1920., 1. / 1920.] {
            let frame = FrameCameras::new(&cam, [dx, 0.]);
            assert_eq!(winner(&frame), leaf.wind_slots[central]);
            // Counterfactual: if this sample were an authored lens shift,
            // the negative offset would promote the nearer edge tree.
            let shifted = FrameCameras::new(&frame.sampled, [0.; 2]);
            assert_eq!(winner(&shifted), leaf.wind_slots[if dx < 0. { edge } else { central }]);
        }
    }

    #[test]
    fn rt_wind_leaf_shadows_favour_visible_and_offscreen_sun_casters_without_losing_slots() {
        let cam = crate::camera::Camera::new(Vec3::ZERO, 0., 0., 1.);
        let planes = crate::camera::frustum_planes(cam.view_proj()).map(|p| p.to_array());
        let view = View::new(cam.eye, planes, [-1., 0.2, 0.]).unwrap();
        let tree = RtPropInstance { pos: [0.; 3], yaw: 0., scale: [1.; 3], model: 6, variant: 2, color: [1.; 3] };
        let mut props = vec![tree; SLOTS + 2];
        for (i, p) in props[..SLOTS].iter_mut().enumerate() {
            p.pos[2] = 1. + i as f32 * 0.5;
        }
        props[SLOTS].pos = [0., 0., -7.];
        props[SLOTS + 1].pos = [-9., 1., -5.];
        props[SLOTS].model = 7;
        let twins: Vec<_> = (0..props.len()).map(|i| (if i == SLOTS { 5 } else { 4 }, i, Some(i))).collect();
        let mut leaf = LeafState { wind_slots: (20..20 + props.len() as u32).collect(), ..Default::default() };
        leaf.picks.insert(tree.model, crate::rt_leaf::RtLeafPick {
            model_id: tree.model, near: 4, far: 4, close: u32::MAX,
            close_m: 0., level1_m: 68., center: [0.; 3], radius: 0.2,
        });
        leaf.models.insert(4, super::super::LeafModelEntry {
            geo_base: 0, parts: vec![(0, 4, 15, 6, false)], triangles: 2, blas: None,
        });
        leaf.picks.insert(7, crate::rt_leaf::RtLeafPick {
            model_id: 7, near: 5, far: 5, close: u32::MAX,
            close_m: 0., level1_m: 68., center: [0.; 3], radius: 0.2,
        });
        leaf.models.insert(5, super::super::LeafModelEntry {
            geo_base: 1, parts: vec![(4, 4, 21, 6, false)], triangles: 2, blas: None,
        });
        let meshes = HashMap::from([(4, (0, 4)), (5, (4, 4))]);
        let rank = |view, budget| choose(&meshes, &leaf, &props, &twins, cam.eye, budget, view);
        let plan = rank(Some(view), 16);
        assert_eq!(plan.projected, Some(2));
        assert_eq!(plan.preferred, Some(2));
        assert_eq!(plan.over_slots, 2);
        assert_eq!(plan.over_triangles, 0);
        assert_eq!(rank(Some(view), 2).over_triangles as usize, props.len() - 1);
        assert_eq!(plan.picks.len(), SLOTS);
        assert_eq!(plan.candidates as usize, props.len());
        for (slot, twin) in [SLOTS, SLOTS + 1, 0].into_iter().enumerate() {
            assert_eq!(plan.slot_of(twin), Some(slot));
            assert_eq!(plan.jobs[slot][0], 20 + twin as u32);
            assert_eq!(plan.picks[slot].first_vertex, slot as u32 * VERTICES);
        }
        assert_eq!(plan.picks[0].first_index, 21);
        assert_eq!(plan.jobs[0][1], 4);
        assert_eq!(plan.jobs[0][11], 7);
        let turned = crate::camera::Camera { yaw: std::f32::consts::PI, ..cam };
        let opposite = crate::camera::frustum_planes(turned.view_proj()).map(|p| p.to_array());
        let back = rank(View::new(turned.eye, opposite, [-1., 0.2, 0.]), 16);
        assert_eq!(back.preferred, Some(SLOTS));
        assert_eq!(back.slot_of(SLOTS), None);
        for i in 0..SLOTS {
            assert_eq!(back.slot_of(i), Some(i));
            assert_eq!(back.picks[i].first_index, 15);
            assert_eq!(back.jobs[i][1], 0);
            assert_eq!(back.jobs[i][11], tree.model);
        }
        let reversed = View::new(cam.eye, planes, [1., 0.2, 0.]);
        assert_eq!(rank(reversed, 16).preferred, Some(1));
        assert_eq!(rank(Some(view), 2).slot_of(SLOTS), Some(0));
        for missing in [None, View::new(cam.eye, planes, [0.; 3]), Some(View { eye: Vec3::Y, ..view })] {
            let plan = rank(missing, 16);
            assert_eq!(plan.preferred, None);
            assert_eq!(plan.slot_of(0), Some(0));
            assert_eq!(plan.slot_of(SLOTS), None);
        }
    }

    #[test]
    fn rt_wind_leaf_shadows_only_require_exact_motion_for_owned_cards() {
        let tree = RtPropInstance { pos: [0.; 3], yaw: 0., scale: [1.; 3], model: 6, variant: 2, color: [1.; 3] };
        let next = RtPropInstance { pos: [0.0001, 0., 0.], ..tree };
        let slots = [8, u32::MAX];
        assert!(!addressed_motion(&[tree, tree], &[tree, next], &slots));
        assert!(addressed_motion(&[tree, tree], &[next, tree], &slots));
        let mut leaf = LeafState { wind_slots: slots.to_vec(), ..Default::default() };
        record_twins(&mut leaf, &[(4, 0, None), (3, 1, None)]);
        assert_eq!(leaf.wind_twins, [(4, 0)]);
        assert!(geometry(&leaf, 4, 8).is_none(), "unavailable mask cannot wake the TLAS");
        record_twins(&mut leaf, &[]);
        assert!(leaf.wind_twins.is_empty());
    }

    #[test]
    fn rt_wind_leaf_shadows_share_the_prop_instance_shader() {
        let code = source(&crate::props::pr_types_src());
        let m = wgpu::naga::front::wgsl::parse_str(&code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&m).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
        let (_, job) = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("WindJob")).unwrap();
        let wgpu::naga::TypeInner::Struct { span, .. } = job.inner else { panic!() };
        assert_eq!(span, 48);
    }
}
