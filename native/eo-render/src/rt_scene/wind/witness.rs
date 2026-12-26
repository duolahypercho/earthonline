//! Requested only for a verified local-space owner. Capture a few actual
//! posed leaf triangles and their committed TLAS intersections after the
//! same encoder's acceleration structure build. No waiting or sweep.
use super::{Gpu, Plan};
use super::super::{LeafState, RtPropInstance, RtScene, SceneState, RT_DYN_BIT, RT_LEAF_BIT, prop_transform_3x4};
use glam::Vec3;
use serde_json::{Value, json};
use std::sync::{Arc, OnceLock, atomic::{AtomicU8, Ordering}};
use wgpu::util::DeviceExt;

pub(crate) mod sun;

const SAMPLES: u32 = 8;
const WORDS_PER_SAMPLE: usize = 40;
const PENDING_LIMIT: usize = 3;

#[derive(Clone, Copy, Debug)]
struct Selector {
    x: f32,
    z: f32,
    tolerance: f32,
    model_variant: Option<(u32, u32)>,
}

impl Selector {
    fn parse(s: &str) -> Result<Self, String> {
        let args = s.split(',').map(str::trim).collect::<Vec<_>>();
        if !matches!(args.len(), 2 | 3 | 5) {
            return Err("expected x,z[,tolerance[,model,variant]]".into());
        }
        let float = |i: usize| args[i].parse::<f32>().map_err(|_| "invalid coordinate or tolerance".to_owned());
        let x = float(0)?;
        let z = float(1)?;
        let tolerance = if args.len() > 2 { float(2)? } else { 0.02 };
        if !x.is_finite() || !z.is_finite() || !(0.001..=0.25).contains(&tolerance) {
            return Err("finite cut-local XZ and tolerance 0.001..=0.25 m required".into());
        }
        let model_variant = if args.len() == 5 {
            let id = |i: usize| args[i].parse::<u32>().map_err(|_| "invalid model or variant".to_owned());
            Some((id(3)?, id(4)?))
        } else { None };
        Ok(Self { x, z, tolerance, model_variant })
    }
}

fn request() -> &'static Result<Option<Selector>, String> {
    static REQUEST: OnceLock<Result<Option<Selector>, String>> = OnceLock::new();
    REQUEST.get_or_init(|| match std::env::var("EO_RT_WIND_WITNESS") {
        Ok(s) => Selector::parse(&s).map(Some),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => Err("non-UTF8 wind witness selector".into()),
    })
}

pub(in crate::rt_scene) fn witness_requested() -> bool { !matches!(request(), Ok(None)) }

pub(super) fn enabled() -> bool { matches!(request(), Ok(Some(_))) }

// Float32x3 with a stride of 16 is the sole BLAS consumer of the pose
// buffer. Only this diagnostic variant tags its unused fourth word. The
// sign bit certifies that the exact production instance check succeeded;
// remaining bits carry the identical nonnegative GPU clock. Old or
// uninstrumented vec4(world, 1.) values fail this witness.
pub(super) fn pose_source(mut code: String) -> String {
    let edits = [
        ("    var world = j.pos_yaw.xyz + pr_rot(j.pos_yaw.w, p * j.scale);",
         "    var witness_stamp = 0.;\n    var world = j.pos_yaw.xyz + pr_rot(j.pos_yaw.w, p * j.scale);"),
        ("            world = pr_world_leaf(i, pos, uv, sway, (word & 0x80000000u) != 0u);",
         "            world = pr_world_leaf(i, pos, uv, sway, (word & 0x80000000u) != 0u);\n            if (pr.lens.z >= 0. && pr.lens.z <= 3.4e38) { witness_stamp = bitcast<f32>(bitcast<u32>(pr.lens.z) | 0x80000000u); }"),
        ("vec4f(world, 1.);", "vec4f(world, witness_stamp);"),
    ];
    if edits.iter().all(|(marker, _)| code.matches(*marker).count() == 1) {
        for (marker, replacement) in edits { code = code.replace(marker, replacement); }
    }
    code
}

struct Target {
    job: [u32; 20],
    posed: bool,
    metadata: Value,
}

fn target(
    scene: &RtScene, leaf: Option<&LeafState>, props: &[RtPropInstance], frame: u64, builds: u64,
    selector: Selector, twins: &[(u32, usize, Option<usize>)],
    plan: &Plan, wind: Option<&Gpu>, leaf_base: usize, eye: Vec3, force_dyn: bool,
) -> Result<Target, Value> {
    let mut record = json!({
        "tlas_frame":frame, "tlas_build":builds,
        "tlas_source": if force_dyn { "prepare" } else { "presentation" },
        "selector":{"x":selector.x, "z":selector.z, "tolerance_m":selector.tolerance,
                    "expected_model_variant":selector.model_variant},
        "coordinate_space": if scene.regional { "regional" } else { "sf" },
        "wind_compiled": scene.compiled_features.rt_wind_leaf_shadows,
        "wind_source_bound": wind.is_some(),
    });
    if scene.regional {
        record["reason"] = json!("SF owner selector is not valid in a regional cut"); return Err(record);
    }
    // This is the existing ranked RT snapshot, already bounded by
    // MAX_RT_PROPS. Reject ambiguity rather than picking the nearest alias.
    let mut matches = props.iter().enumerate().filter(|(_, p)| {
        (p.pos[0] - selector.x).hypot(p.pos[2] - selector.z) <= selector.tolerance
    });
    let Some((source, prop)) = matches.next() else {
        record["reason"] = json!("owner absent from ranked RT props"); return Err(record);
    };
    if matches.next().is_some() {
        record["reason"] = json!("ambiguous XZ owner in ranked RT props"); return Err(record);
    }
    record["source"] = json!({
        "ranked_index":source, "position":prop.pos, "yaw":prop.yaw, "scale":prop.scale,
        "model":prop.model, "variant":prop.variant,
        "eye_distance_m":Vec3::from_array(prop.pos).distance(eye),
    });
    if selector.model_variant.is_some_and(|ids| ids != (prop.model, prop.variant)) {
        record["reason"] = json!("owner model/variant mismatch"); return Err(record);
    }
    let Some(leaf) = leaf else {
        record["reason"] = json!("leaf cards unavailable"); return Err(record);
    };
    let arena = leaf.wind_slots.get(source).copied().filter(|&i| i < crate::props::INSTANCE_CAPACITY);
    record["source"]["arena_slot"] = json!(arena);
    record["selected_leaf_mesh"] = json!(leaf.select_mesh(prop, eye));
    let mut candidates = twins.iter().enumerate().filter(|(_, (_, src, _))| *src == source);
    let Some((ti, &(mesh, _, _))) = candidates.next() else {
        record["reason"] = json!("no admitted leaf twin in this TLAS"); return Err(record);
    };
    if candidates.next().is_some() {
        record["reason"] = json!("ambiguous leaf twins for one owner"); return Err(record);
    }
    let Some(model) = leaf.models.get(&mesh) else {
        record["reason"] = json!("leaf geometry not registered"); return Err(record);
    };
    let Some((geometry, &(first_vertex, vertex_count, first_index, index_count, _))) =
        model.parts.iter().enumerate().find(|(_, part)| !part.4 && part.3 >= 3)
    else {
        record["reason"] = json!("no alpha-tested geometry in owner twin"); return Err(record);
    };
    let pose = plan.slot_of(ti);
    let posed = pose.is_some();
    if let Some(slot) = pose {
        let pick = &plan.picks[slot];
        if wind.is_none() || arena.is_none() || model.parts.len() != 1
            || pick.first_index != first_index || pick.size.vertex_count != vertex_count
            || pick.size.index_count != Some(index_count) || pick.first_vertex != slot as u32 * super::VERTICES {
            record["reason"] = json!("inconsistent posed BLAS binding"); return Err(record);
        }
    }
    let instance = (leaf_base + ti) as u32;
    let custom = RT_DYN_BIT | RT_LEAF_BIT | model.geo_base;
    let triangles = index_count / 3;
    let mut job = [0u32; 20];
    job[..4].copy_from_slice(&[instance, custom, geometry as u32, triangles.min(SAMPLES)]);
    job[4..8].copy_from_slice(&[first_vertex, first_index, triangles, pose.map_or(u32::MAX, |i| plan.picks[i].first_vertex)]);
    job[8..].copy_from_slice(&prop_transform_3x4(prop.pos, prop.yaw, prop.scale).map(f32::to_bits));
    record["twin"] = json!({
        "mesh":mesh, "geo_base":model.geo_base, "instance_index":instance, "instance_custom_data":custom,
        "geometry_index":geometry, "first_vertex":first_vertex, "vertices":vertex_count,
        "first_index":first_index, "indices":index_count, "wind_blas_slot":pose,
        "posed":posed, "sample_count":job[3], "rest_transform":prop_transform_3x4(prop.pos, prop.yaw, prop.scale),
        "wind_plan_eligible":plan.candidates, "wind_plan_over_slots":plan.over_slots,
        "wind_plan_over_triangles":plan.over_triangles,
    });
    Ok(Target { job, posed, metadata: record })
}

struct Probe {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    dummy: wgpu::Buffer,
}

impl Probe {
    fn new(scene: &RtScene) -> Result<Self, String> {
        let d = &scene.device;
        // The existing scene BGL remains unchanged. Reserve headroom for
        // three small additional storage bindings only on this opt-in.
        if d.limits().max_bind_groups < 2 || d.limits().max_storage_buffers_per_shader_stage < 16 {
            return Err("device has insufficient witness binding headroom".into());
        }
        let entries: [_; 3] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32, visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: i < 2 },
                has_dynamic_offset: false, min_binding_size: None,
            },
            count: None,
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wind leaf witness"), entries: &entries,
        });
        let pipe_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&layout)], immediate_size: 0,
        });
        let src = crate::look::with_shader_features(scene.compiled_features, || {
            super::super::module_source(crate::wgsl!("witness.wgsl"))
        });
        let module = wgpu::naga::front::wgsl::parse_str(&src).map_err(|e| e.emit_to_string(&src))?;
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module).map_err(|e| e.to_string())?;
        let module = crate::pipeline_threads::module(d, Some("wind leaf witness"), &src);
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wind leaf witness"), layout: Some(&pipe_layout), module: &module,
            entry_point: Some("witness_cards"), compilation_options: Default::default(), cache: None,
        });
        let dummy = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: &[0; 16], usage: wgpu::BufferUsages::STORAGE,
        });
        Ok(Self { layout, pipeline, dummy })
    }

    fn encode(&self, scene: &RtScene, enc: &mut wgpu::CommandEncoder, target: Target, poses: Option<&wgpu::Buffer>) -> Pending {
        let d = &scene.device;
        let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::bytes_of(&target.job), usage: wgpu::BufferUsages::STORAGE,
        });
        let size = (target.job[3] as usize * WORDS_PER_SAMPLE * 4) as u64;
        let alloc = |usage| d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size, usage, mapped_at_creation: false,
        });
        let out = alloc(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let read = alloc(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wind leaf witness current card"), layout: &self.layout, entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: poses.unwrap_or(&self.dummy).as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out.as_entire_binding() },
            ],
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wind leaf witness"),
                timestamp_writes: crate::pass_stamps::stamp("wind leaf witness").compute(),
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
        let state = Arc::new(AtomicU8::new(0));
        let done = state.clone();
        enc.map_buffer_on_submit(&read, wgpu::MapMode::Read, .., move |r| {
            done.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
        Pending { frame: target.metadata["tlas_frame"].as_u64().unwrap(), target, read, state }
    }
}

struct Pending {
    frame: u64,
    target: Target,
    read: wgpu::Buffer,
    state: Arc<AtomicU8>,
}

fn phase(bits: u32) -> Option<f32> {
    let time = f32::from_bits(bits & 0x7fff_ffff);
    ((bits & 0x8000_0000) != 0 && time.is_finite()).then_some(time)
}

fn decode(words: &[u32], target: &Target) -> Option<Value> {
    if words.len() != target.job[3] as usize * WORDS_PER_SAMPLE { return None; }
    let mut samples = Vec::new();
    let mut exact = 0;
    let mut alpha = 0;
    let mut phase_valid = target.posed;
    let mut time = None;
    for w in words.chunks_exact(WORDS_PER_SAMPLE) {
        let xyz = |at: usize| -> [f32; 3] { std::array::from_fn(|i| f32::from_bits(w[at + i])) };
        let rest = [xyz(8), xyz(12), xyz(16)];
        let posed = [xyz(20), xyz(24), xyz(28)];
        let finite = rest.iter().chain(&posed).flatten().all(|v| v.is_finite());
        let stamped = (w[23] == w[27] && w[23] == w[31]).then(|| phase(w[23])).flatten();
        if target.posed {
            phase_valid &= finite && w[2] == 1 && stamped.is_some() && time.is_none_or(|v| Some(v) == stamped);
            if time.is_none() { time = stamped; }
        }
        // Require the exact GPU TLAS instance, geometry, primitive and
        // distance, independently checking the shader's match result.
        let ray_distance = f32::from_bits(w[32]);
        let matched = finite && w[1] == 1 && w[36] == 1 && w[37] == 1
            && w[4..8] == [target.job[0], target.job[1], target.job[2], w[0]]
            && (ray_distance - 0.02).abs() < 0.001;
        exact += usize::from(matched);
        alpha += usize::from(matched && w[38] == 1);
        let displacement = rest.iter().zip(&posed).map(|(a, b)| {
            Vec3::from_array(*a).distance(Vec3::from_array(*b))
        }).fold(0., f32::max);
        samples.push(json!({
            "primitive":w[0], "finite_vertices":finite, "rest":rest, "selected":posed,
            "pose_shader_clock":if target.posed { stamped } else { None },
            "pose_source_match":target.posed.then_some(stamped.is_some()),
            "max_vertex_displacement_m":displacement,
            "raw_hit":(w[36] != 0).then(|| json!({
                "instance_index":w[4], "instance_custom_data":w[5], "geometry_index":w[6], "primitive_index":w[7],
                "distance_m":ray_distance, "barycentrics":[f32::from_bits(w[33]), f32::from_bits(w[34])],
            })),
            "exact_card_hit":matched, "alpha_blocks_at_hit":matched.then_some(w[38] == 1),
        }));
    }
    Some(json!({
        "state":"ready", "exact_card_hits":exact, "alpha_blocking_exact_hits":alpha,
        "pose_source_verified":target.posed.then_some(phase_valid),
        "pose_shader_clock":time.filter(|_| phase_valid),
        "geometry_verified":exact != 0,
        "alpha_verified":alpha != 0,
        "verified":exact != 0 && (!target.posed || phase_valid),
        "samples":samples,
    }))
}

#[derive(Default)]
pub(in crate::rt_scene) struct Witness {
    pub(in crate::rt_scene) sun: Option<Box<sun::Tracker>>,
    probe: Option<Probe>,
    probe_error: Option<String>,
    pending: Vec<Pending>,
    completed: Option<(u64, Value)>,
    submission: Option<Value>,
    skipped: u64,
}

impl Witness {
    fn collect(&mut self) {
        for pending in std::mem::take(&mut self.pending) {
            let state = pending.state.load(Ordering::Acquire);
            if state == 0 {
                self.pending.push(pending);
                continue;
            }
            let mut receipt = pending.target.metadata.clone();
            let result = if state == 1 {
                let decoded = pending.read.slice(..).get_mapped_range().ok().and_then(|bytes| {
                    let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
                    decode(&words, &pending.target)
                });
                pending.read.unmap();
                decoded.unwrap_or_else(|| json!({"state":"invalid_readback", "verified":false}))
            } else {
                json!({"state":"map_failed", "verified":false})
            };
            receipt["gpu"] = result;
            let builds = receipt["tlas_build"].as_u64().unwrap_or(0);
            if self.completed.as_ref().is_none_or(|(frame, prior)| {
                (pending.frame, builds) >= (*frame, prior["tlas_build"].as_u64().unwrap_or(0))
            }) {
                self.completed = Some((pending.frame, receipt));
            }
        }
    }
}

pub(in crate::rt_scene) fn publish_witness(
    scene: &RtScene, witness: &mut Witness, leaf: Option<&LeafState>, props: &[RtPropInstance],
    frame: u64, builds: u64, enc: &mut wgpu::CommandEncoder, twins: &[(u32, usize, Option<usize>)],
    plan: &Plan, wind: Option<&Gpu>, leaf_base: usize, eye: Vec3, force_dyn: bool,
) {
    let Ok(Some(selector)) = request() else { return };
    let target = target(scene, leaf, props, frame, builds, *selector, twins, plan, wind, leaf_base, eye, force_dyn);
    witness.collect();
    let target = match target {
        Ok(t) => t,
        Err(reason) => { witness.submission = Some(reason); return; }
    };
    witness.submission = Some(target.metadata.clone());
    if witness.pending.len() >= PENDING_LIMIT {
        witness.skipped += 1;
        return;
    }
    if witness.probe.is_none() && witness.probe_error.is_none() {
        match Probe::new(scene) {
            Ok(probe) => witness.probe = Some(probe),
            Err(e) => witness.probe_error = Some(e),
        }
    }
    if let Some(probe) = &witness.probe {
        let poses = wind.filter(|_| target.posed).map(|gpu| &gpu.positions);
        witness.pending.push(probe.encode(scene, enc, target, poses));
    }
}

pub(in crate::rt_scene) fn report_witness(st: &mut SceneState) -> Option<Value> {
    let base = st.stats.wind.json();
    if !witness_requested() { return base; }
    let witness = &mut st.wind_witness;
    witness.collect();
    let mut value = base.unwrap_or_else(|| json!({}));
    let current = witness.completed.as_ref().is_some_and(|(frame, result)| {
        *frame == st.last_tlas_frame && result["tlas_build"] == st.stats.tlas_builds
            && st.tlas_live && result["gpu"]["verified"] == true
    });
    value["witness"] = json!({
        "selector_error": request().as_ref().err(), "pipeline_error":witness.probe_error,
        "renderer_frame":st.frame_seq, "current_tlas_frame":st.last_tlas_frame,
        "current_tlas_build":st.stats.tlas_builds,
        "last_submission":witness.submission, "completed":witness.completed.as_ref().map(|(_, result)| result),
        "verified_current_tlas":current,
        "verified_current_alpha_hit":current && witness.completed.as_ref().is_some_and(|(_, r)| r["gpu"]["alpha_verified"] == true),
        "pending":witness.pending.len(), "skipped_readback_cap":witness.skipped,
        "scope":"Short hardware TLAS rays through sampled owner card triangles; alpha acceptance at the actual hit, not screen shadow visibility.",
    });
    if let Some(tracker) = &mut witness.sun {
        let owner = witness.submission.as_ref();
        let valid = current && witness.completed.as_ref().is_some_and(|(_, r)| {
            r["gpu"]["alpha_verified"] == true && owner.and_then(Value::as_object).is_some_and(|fields| {
                fields.iter().all(|(key, value)| r.get(key) == Some(value))
            })
        });
        let mut observed = tracker.report(st.frame_seq, st.last_tlas_frame, st.stats.tlas_builds, st.tlas_live, owner, valid);
        let moved = observed["verified_current_owner_block"] == true && witness.completed.as_ref().is_some_and(|(_, r)| {
            r["twin"]["posed"] == true && r["gpu"]["pose_source_verified"] == true
                && r["gpu"]["pose_shader_clock"].is_number()
                && r["twin"] == observed["submission"]["owner"]["twin"]
                && r["source"] == observed["submission"]["owner"]["source"]
        });
        observed["verified_current_posed_block"] = json!(moved);
        value["witness"]["primary_sun"] = observed;
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wind_witness_selector_and_pose_stamp_are_fail_closed() {
        assert!(Selector::parse("12,-44,.02,17,3").is_ok());
        for bad in ["NaN,1", "1,2,1", "1,2,0.02,4", "1,2,0.02,x,4"] {
            assert!(Selector::parse(bad).is_err(), "{bad}");
        }
        assert_eq!(phase(1f32.to_bits()), None);
        assert_eq!(phase(0), None);
        assert_eq!(phase(17.25f32.to_bits() | 0x8000_0000), Some(17.25));
        assert_eq!(phase(0x8000_0000), Some(0.));
        let unchanged = String::from("old shader without known hooks");
        assert_eq!(pose_source(unchanged.clone()), unchanged);
        let modified = pose_source(crate::wgsl!("../wind.wgsl").to_owned());
        assert!(modified.contains("vec4f(world, witness_stamp)"));
        assert!(modified.contains("bitcast<u32>(pr.lens.z) | 0x80000000u"));
    }

    #[test]
    fn wind_witness_requires_exact_tlas_identity_and_pose_clock() {
        let mut target = Target { job: [0; 20], posed: true, metadata: json!({}) };
        target.job[..4].copy_from_slice(&[4, 18, 0, 1]);
        let mut words = [0u32; WORDS_PER_SAMPLE];
        words[..4].copy_from_slice(&[5, 1, 1, 0]);
        words[4..8].copy_from_slice(&[4, 18, 0, 5]);
        for i in [23, 27, 31] { words[i] = 20f32.to_bits() | 0x8000_0000; }
        words[32] = 0.02f32.to_bits();
        words[36..39].copy_from_slice(&[1, 1, 1]);
        let valid = decode(&words, &target).unwrap();
        assert_eq!(valid["verified"], true);
        assert_eq!(valid["pose_shader_clock"], 20.);
        words[4] = 7;
        assert_eq!(decode(&words, &target).unwrap()["verified"], false);
        words[4] = 4;
        words[23] = 1f32.to_bits();
        assert_eq!(decode(&words, &target).unwrap()["verified"], false);
        assert!(decode(&words[..39], &target).is_none());
    }

    #[test]
    fn wind_witness_gpu_probe_source_validates() {
        let features = crate::look::ShaderFeatures {
            rt_shadows: true, rt_leaf_shadows: true, ..crate::look::ShaderFeatures::NONE
        };
        let src = crate::look::with_shader_features(features, || {
            super::super::super::module_source(crate::wgsl!("witness.wgsl"))
        });
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module).unwrap();
    }
}
