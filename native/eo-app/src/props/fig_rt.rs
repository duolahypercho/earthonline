//! Test-only committed-hit readback. The ordinary renderer builds the TLAS and
//! draws the surveyed tree. This probe never builds or substitutes geometry.
use super::{Camera, GpuContext, Renderer, SourceTarget, Vec3, json, wgpu};
use crate::props::{Key, TAG_PROPS, queue_prop_instances, tag_of, tile_rt_instances};
use anyhow::{Context, Result, ensure};
use eo_render::{
    props::{EMPTY, F_WIND, GpuPropInstance, PropsGpu},
    rigid_vegetation::{
        assembly::voxel::for_each_triangle, skeleton::Transform, source::VerifiedFig,
    },
    rt_scene::{PosedFigStats, RtScene},
    upload::{Job, Target, UploadQueue},
};
use std::path::Path;
use wgpu::util::DeviceExt;

#[path = "fig_rt/pool.rs"]
mod pool;

const RAYS: usize = 32;
const FACES: usize = 640_436;

// An ordinary scene-mask query through a 6 mm section of the chosen surface.
// Retain raw intersection IDs as well as resolved IDs. Even a proxy hit for
// which rt_fig_identity fails must be observable after retirement.
const PROBE: &str = r#"
@group(1) @binding(0) var<storage, read> fig_rays: array<vec4u>;
@group(1) @binding(1) var<storage, read_write> fig_hits: array<vec4u>;

// Read the declared geometry range, independent of which TLAS nodes hit.
@compute @workgroup_size(64)
fn inspect_pool(@builtin(global_invocation_id) gid: vec3u) {
    let base = fig_rays[0].x;
    let count = fig_rays[0].y;
    let i = gid.x * 4u;
    if i >= count { return; }
    var result = vec4u(0u);
    for (var j = 0u; j < 4u && i + j < count; j++) {
        result[j] = rt_dyn[base + i + j];
    }
    fig_hits[gid.x] = result;
}

@compute @workgroup_size(32)
fn fig_probe(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= fig_rays[0].z { return; }
    let i = gid.x * 2u;
    let out = gid.x * 7u;
    let o = bitcast<vec3f>(fig_rays[i + 1u].xyz);
    let d = bitcast<vec3f>(fig_rays[i + 2u].xyz);
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, 0.017, 0.023, o, d));
    while (rayQueryProceed(&rq)) {}
    let h = rayQueryGetCommittedIntersection(&rq);
    fig_hits[out] = vec4u(0xffffffffu);
    for (var k = 1u; k < 7u; k++) { fig_hits[out + k] = vec4u(0u); }
    if h.kind != RAY_QUERY_INTERSECTION_TRIANGLE { return; }
    let ids = rt_fig_identity(h.instance_custom_data, h.geometry_index, h.primitive_index, fig_rays[0].xy);
    fig_hits[out] = vec4u(ids, h.instance_custom_data, h.geometry_index);
    fig_hits[out+1u] = vec4u(h.primitive_index, bitcast<u32>(h.t), bitcast<vec2u>(h.barycentrics));
    if ids.x == 0xffffffffu { return; }

    // Use the shipping hit and contact functions on the same ray. Configure
    // the DDGI back-face stop on the actual registered blade material only.
    let s = rt_hit_ex(o,d,0.017,0.023,ids.x == fig_rays[0].w,0.);
    if !s.hit { return; }
    let contact = ct_hit(o,d,0.017,0.023,o,-d);
    var finish = vec2f(-1.);
// sf:SURFACE_LIGHTING+
    finish = vec2f(s.rough,s.metal);
// sf:end
    fig_hits[out+2u] = bitcast<vec4u>(vec4f(s.n,s.t));
    fig_hits[out+3u] = bitcast<vec4u>(vec4f(s.albedo,finish.x));
    fig_hits[out+4u] = vec4u(s.flags,bitcast<u32>(finish.y),bitcast<u32>(contact),select(0u,1u,h.front_face));

    // Expose the original packed attributes separately for CPU interpolation.
    let ib = (h.instance_custom_data & 0x7fffffu) * RT_DYN_INST_WORDS;
    let g = RT_DYN_GEO_BASE_W + (rt_dyn[ib+4u]+h.geometry_index)*RT_DYN_GEO_WORDS;
    let start = RT_DYN_IDX_BASE_W + rt_dyn[g+1u] + 3u*h.primitive_index;
    var colors = vec4u(0u);
    var normals = vec4u(0u);
    for (var k = 0u; k < 3u; k++) {
        let v = RT_DYN_VERT_BASE_W + (rt_dyn[g]+rt_dyn[start+k])*5u;
        colors[k] = rt_dyn[v+4u];
        normals[k] = rt_dyn[v+3u];
    }
    fig_hits[out+5u] = colors;
    fig_hits[out+6u] = normals;
}
"#;

type Hit = [u32; 28];

fn probe_source() -> Result<String> {
    // Select exactly the production contact intersection functions. The
    // contact pass's textures and filtering are outside this fixture.
    let contact = eo_render::rt_contact::shader_source();
    let first = contact
        .find("fn ct_coincident(")
        .context("contact helpers missing")?;
    let hit = contact[first..]
        .find("fn ct_hit(")
        .context("contact intersection missing")?
        + first;
    let end = contact[hit..]
        .find("\n}")
        .context("incomplete contact helper")?
        + hit
        + 2;
    let pass = format!("{}\n{PROBE}", &contact[first..end]);
    Ok(eo_render::rt_scene::module_source(&pass))
}

#[test]
fn rt_fig_probe_shader_validates() -> Result<()> {
    use wgpu::naga;
    let src = probe_source()?;
    let module = naga::front::wgsl::parse_str(&src)
        .map_err(|e| anyhow::anyhow!("{}", e.emit_to_string(&src)))?;
    let _info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| anyhow::anyhow!("{}", e.emit_to_string(&src)))?;
    #[cfg(target_os = "macos")]
    {
        let opts = naga::back::msl::Options {
            lang_version: (2, 4),
            ..Default::default()
        };
        let (_, metal) =
            naga::back::msl::write_string(&module, &_info, &opts, &Default::default()).unwrap();
        let i = module
            .entry_points
            .iter()
            .position(|e| e.name == "fig_probe" && e.stage == naga::ShaderStage::Compute)
            .expect("missing fig_probe entry");
        metal.entry_point_names[i]
            .as_ref()
            .expect("Metal translation");
    }
    Ok(())
}

fn verify_shading(h: &Hit, dir: Vec3, blade: bool) -> Result<()> {
    let f = |n: usize| f32::from_bits(h[n]);
    let normal = Vec3::new(f(8), f(9), f(10));
    let color = Vec3::new(f(12), f(13), f(14));
    let delta = (f(11) - f(5)).abs();
    ensure!(
        delta < 1e-5 && h[16] == 0 && normal.is_normalized() && normal.dot(dir) <= 1e-5,
        "wrong two-sided surface or shaded hit: {h:?}"
    );
    if blade {
        ensure!(
            f(18) < 0.023 && (f(18) - f(5)).abs() < 1e-5,
            "contact skipped a true blade: {h:?}"
        );
    }
    let mut expected = Vec3::ZERO;
    let mut rough = 0.;
    for (i, w) in [1. - f(6) - f(7), f(6), f(7)].into_iter().enumerate() {
        let packed = h[20 + i].to_le_bytes();
        let linear = |c: u8| {
            let x = c as f32 / 255.;
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        };
        expected += w * Vec3::new(linear(packed[0]), linear(packed[1]), linear(packed[2]));
        rough += w * ((h[24 + i] >> 24) as i8 as f32 / 127.);
    }
    ensure!(
        color.abs_diff_eq(expected, 3e-4),
        "hit albedo {color:?}, expected {expected:?}"
    );
    if eo_render::look::shader_features().surface_lighting {
        ensure!(
            (f(15) - rough.clamp(0.04, 1.)).abs() < 2e-5 && f(17) == 0.,
            "wrong dielectric finish {h:?}"
        );
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Sample {
    Empty,
    Bind,
    WindFixed,
    WindTracked,
}

#[derive(Clone, Copy)]
struct SourceFace {
    corners: [Vec3; 3],
    joints: [u16; 3],
    role: u32,
}

impl SourceFace {
    fn placed(&self, transform: GpuPropInstance, palette: Option<&[Transform]>) -> [Vec3; 3] {
        let scale = Vec3::from_array(transform.scale);
        let yaw = glam::Quat::from_rotation_y(transform.yaw);
        std::array::from_fn(|i| {
            let q = self.corners[i];
            let posed = match palette {
                None => q,
                Some(bank) => {
                    // Source corners and the actual raster pose are independent
                    // of the ray instance partition and world matrices.
                    let rows = bank[self.joints[i] as usize];
                    Vec3::from_array(rows.map(|row| glam::Vec4::from_array(row).dot(q.extend(1.))))
                }
            };
            yaw * (posed * scale)
        })
    }
}

fn ray(base: Vec3, [a, b, c]: [Vec3; 3], reverse: bool) -> (Vec3, Vec3) {
    let dir = (b - a).cross(c - a).normalize() * if reverse { -1. } else { 1. };
    let origin = base + ((a + b + c) / 3. - dir * 0.02);
    (origin, dir)
}

struct Probe {
    input: wgpu::Buffer,
    site: GpuPropInstance,
    receipts: Vec<serde_json::Value>,
    pipeline: wgpu::ComputePipeline,
    inspect: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    output: wgpu::Buffer,
    read: wgpu::Buffer,
    // Coordinates relative to placement, independent of the renderer's BLAS
    // ordering, joint partition, vertex remapping and source face table.
    source: Vec<SourceFace>,
    rays: Vec<(Vec3, Vec3, u32, bool)>,
}

impl Probe {
    fn new(
        ctx: &GpuContext,
        scene: &RtScene,
        inst: GpuPropInstance,
        faces: [u32; 2],
    ) -> Result<Self> {
        let fig = VerifiedFig::load()?.context("missing ray reference")?;
        let base = Vec3::from(inst.pos);
        let mut source = Vec::with_capacity(FACES);
        // In each source-order bin take the broadest face away from the ground.
        // Sample all roles, including narrow petioles and repeated leaf blades.
        let mut pick = [[(0f32, 0u32); RAYS]; 6];
        for_each_triangle(&fig, |t| {
            ensure!(t.source_triangle as usize == source.len() && t.material < 6);
            let face = SourceFace {
                corners: t.positions.map(Vec3::from_array),
                joints: t.joints,
                role: t.material,
            };
            let [a, b, c] = face.placed(inst, None);
            source.push(face);
            if a.y.min(b.y).min(c.y) > 0.15 {
                let width =
                    (b - a).cross(c - a).length() / (a.distance(b) + b.distance(c) + c.distance(a));
                let best = &mut pick[t.material as usize][source.len() % RAYS];
                if width > best.0 {
                    *best = (width, t.source_triangle);
                }
            }
            Ok(())
        })?;
        ensure!(source.len() == FACES && faces[1].checked_sub(faces[0]) == Some(FACES as u32));
        let mut rays = Vec::new();
        let mut words = vec![[faces[0], faces[1], 0, 0]];
        for (width, id) in pick.into_iter().flatten() {
            if width == 0. {
                continue;
            }
            let face = &source[id as usize];
            for reverse in [false, true] {
                // Keep the original rays and sample the reverse direction
                // too. The opposite side of a thin stalk can sit inside
                // the same 6 mm section and legitimately win the first ray.
                let (origin, dir) = ray(base, face.placed(inst, None), reverse);
                rays.push((origin - base, dir, id, reverse));
                words.push(origin.extend(0.).to_array().map(f32::to_bits));
                words.push(dir.extend(0.).to_array().map(f32::to_bits));
            }
        }
        words[0][2] = rays.len() as u32;
        let d = &ctx.device;
        let input = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("surveyed source rays"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let size = (rays.len() * size_of::<Hit>()) as u64;
        let buffer = |usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("posed ray hits"),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        let output = buffer(U::STORAGE | U::COPY_SRC);
        let read = buffer(U::MAP_READ | U::COPY_DST);
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[storage(0, true), storage(1, false)],
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(scene.bind_group_layout()), Some(&bgl)],
            immediate_size: 0,
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("posed fig ray queries"),
            source: wgpu::ShaderSource::Wgsl(probe_source()?.into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module: &module,
            entry_point: Some("fig_probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let inspect = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("read actual posed geometry"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("inspect_pool"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            site: inst,
            inspect,
            input,
            receipts: Vec::new(),
            pipeline,
            group,
            output,
            read,
            source,
            rays,
        })
    }

    fn trace(
        &mut self,
        ctx: &GpuContext,
        scene: &RtScene,
        props: &PropsGpu,
        s: PosedFigStats,
        sample: Sample,
    ) -> Result<Vec<Hit>> {
        ensure!(scene.live(), "refusing to trace an unbuilt TLAS");
        ensure!(
            s.active == (sample != Sample::Empty),
            "unexpected trace state {s:?}"
        );
        let palette = if s.active {
            let (key, bank) = props
                .fig_palette_snapshot()
                .context("missing current raster pose")?;
            ensure!(
                key == s.deformation_key,
                "mismatched raster and ray generations"
            );
            Some(bank)
        } else {
            None
        };
        let mut rays = self.rays.clone();
        let base = Vec3::from_array(self.site.pos);
        let mut words = vec![[s.faces[0], s.faces[1], rays.len() as u32, s.materials[5]]];
        for (o, d, id, reverse) in &mut rays {
            let bank = if sample == Sample::WindTracked {
                Some(palette.as_ref().context("missing tracked pose")?.current())
            } else {
                None
            };
            let (origin, dir) = ray(
                base,
                self.source[*id as usize].placed(self.site, bank),
                *reverse,
            );
            *o = origin - base;
            *d = dir;
            words.push(origin.extend(0.).to_array().map(f32::to_bits));
            words.push(dir.extend(0.).to_array().map(f32::to_bits));
        }
        ctx.queue
            .write_buffer(&self.input, 0, bytemuck::cast_slice(&words));
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &self.group, &[]);
            pass.dispatch_workgroups((self.rays.len() as u32).div_ceil(32), 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.output, 0, &self.read, 0, self.read.size());
        ctx.queue.submit([enc.finish()]);
        let bytes = eo_render::read_mapped(ctx, &self.read)?;
        let hits: Vec<Hit> = bytemuck::cast_slice(&bytes).to_vec();
        ensure!(hits.len() == self.rays.len());
        let mut matched = [0u32; 6];
        let mut moved = [0u32; 6];
        let mut worst = 0f32;
        let mut blade_sides = [0u32; 2];
        let mut misses = [[0u32; 6]; 2];
        let mut targets = [[0u32; 6]; 2];
        let mut occupied = [[0u32; 6]; 2];
        let mut touched = std::collections::BTreeSet::new();
        let dir = std::path::PathBuf::from(
            std::env::var_os("EO_FIG_PROBE_OUT").context("missing evidence path")?,
        );
        std::fs::write(
            dir.join(format!("ray-{sample:?}-{}.json", s.generation)),
            serde_json::to_vec(
                &json!({"rays":rays.iter().map(|(o,d,i,b)|(o.to_array(),d.to_array(),*i,*b)).collect::<Vec<_>>(),"words":hits}),
            )?,
        )?;
        for (&(o, d, target, reverse), h) in rays.iter().zip(&hits) {
            let aimed = self.source[target as usize].role as usize;
            if h[2] == u32::MAX {
                misses[reverse as usize][aimed] += 1;
            } else if h[1] == target {
                targets[reverse as usize][aimed] += 1;
            } else {
                occupied[reverse as usize][aimed] += 1;
            }
            if h[2] == u32::MAX {
                continue;
            }
            ensure!(s.active, "stale committed intersection {h:?}");
            let face = self
                .source
                .get(h[1] as usize)
                .with_context(|| format!("unresolved ray {h:?}"))?;
            let role = face.role;
            ensure!(
                h[0] == s.materials[role as usize],
                "wrong role {role}: {h:?}"
            );
            touched.insert(face.joints[0]);
            verify_shading(h, d, role == 5)?;
            let [t, u, v] = [h[5], h[6], h[7]].map(f32::from_bits);
            let point = o + d * t;
            let interpolate = |p: [Vec3; 3]| p[0] * (1. - u - v) + p[1] * u + p[2] * v;
            let rest = interpolate(face.placed(self.site, None));
            let delta = point.distance(rest);
            ensure!(delta.is_finite() && (0.017..=0.023).contains(&t));
            let bank = palette.as_ref().context("hit without a raster palette")?;
            let placed = interpolate(face.placed(self.site, Some(bank.current())));
            let error = point.distance(placed);
            let old = interpolate(face.placed(self.site, Some(bank.previous())));
            ensure!(old.is_finite());
            // The installed tree is 2.2 km from the local origin. Allow for
            // float rounding of the ray origin and the TLAS inverse matrix.
            ensure!(
                error < 0.0015,
                "posed hit {h:?} differs by {error} m from the source"
            );
            worst = worst.max(error);
            if sample == Sample::Bind {
                ensure!(
                    delta < 0.0015,
                    "wrong source hit {h:?}, {delta} m from bind"
                );
            }
            if delta > 0.0015 {
                moved[role as usize] += 1;
            }
            if h[1] == target {
                matched[role as usize] += 1;
                if role == 5 {
                    ensure!(h[19] < 2);
                    blade_sides[h[19] as usize] += 1;
                }
            }
        }
        eprintln!(
            "fig RT {sample:?} exact face hits by role {matched:?}, displaced {moved:?}, max current error {worst} m"
        );
        eprintln!(
            "fig RT {sample:?} per side matches {targets:?}, other first hits {occupied:?}, misses {misses:?}, joints {:?}..{:?}",
            touched.first(),
            touched.last()
        );
        if matches!(sample, Sample::Bind | Sample::WindTracked) {
            ensure!(
                touched.iter().any(|&joint| joint < 97)
                    && touched.range(97..436).next().is_some()
                    && touched.range(436..).next().is_some(),
                "missing root, early or late shoot geometry: {touched:?}"
            );
            ensure!(
                blade_sides.into_iter().all(|n| n > 0),
                "missing leaf face orientation {blade_sides:?}"
            );
            ensure!(
                matched.iter().all(|&n| n > 0),
                "source face coverage {matched:?}"
            );
        }
        if matches!(sample, Sample::WindFixed | Sample::WindTracked) {
            ensure!(
                moved.iter().sum::<u32>() > 0,
                "no committed ray moved with the posed surface"
            );
        }
        if sample == Sample::WindTracked {
            ensure!(
                moved[5] > 0 && moved[0] == 0,
                "expected moving blades and a fixed stem {moved:?}"
            );
        }
        self.receipts.push(
            json!({"sample":format!("{sample:?}"), "generation":s.generation, "matched":matched,
            "moved":moved, "blade_sides":blade_sides, "max_error_m":worst, "rays_relative_origin_direction_face":rays.iter()
                .map(|(o,d,i,_)|(o.to_array(),d.to_array(),*i)).collect::<Vec<_>>()}),
        );
        Ok(hits)
    }
}

pub(super) fn run(
    ctx: &GpuContext,
    r: &Renderer,
    target: &SourceTarget,
    args: &crate::Args,
    inst: GpuPropInstance,
    key: Key,
    first_material: u32,
    dir: &Path,
) -> Result<()> {
    let p = r.props.get().context("props absent")?;
    let scene = r.rt_scene().context("no hardware traced scene")?;
    let model = scene.posed_fig_model();
    ensure!(model == Some(inst.model), "posed model registration failed");
    let initial = scene.posed_fig_stats().context("no posed trace layout")?;
    let materials = std::array::from_fn(|i| first_material + i as u32);
    ensure!(initial.materials == materials && !initial.active && initial.owner.is_none());
    let mut probe = Probe::new(ctx, scene, inst, initial.faces)?;
    let eye = Vec3::from(inst.pos) + Vec3::new(0., 1.7, 9.);
    let mut cam = Camera::new(
        eye,
        0.,
        ((5.2 * inst.scale[1] - 1.7) / 9.).atan(),
        target.width as f32 / target.height as f32,
    );
    cam.fov_y_deg = 62.;
    // This slot is in the first slice. The incomplete tile must not
    // publish its actual tree to the raster before it can own a ray entry.
    const SLOT: u32 = 3;
    let tag = TAG_PROPS | tag_of(key);
    p.set_high_water(SLOT + 1);
    p.set_features(args.props2.features & !F_WIND);
    let enqueue = |uploads: &mut UploadQueue| -> Result<_> {
        let mut slots = vec![EMPTY; 97];
        slots[SLOT as usize] = inst;
        let (other, selected) = tile_rt_instances(&[inst], key, 0, SLOT, model);
        let mut writes = Vec::new();
        let mut finish = Vec::new();
        queue_prop_instances(&slots, 0, selected.as_deref(), &mut writes, &mut finish);
        ensure!(finish.len() == 1);
        uploads.push(Job::new(tag, writes, finish));
        ensure!(other.is_empty());
        let mut fig = selected.context("missing owner candidate")?;
        let (_, done) = uploads.pump(r, &ctx.queue);
        ensure!(done.is_empty() && uploads.pending_tag(tag) && fig.live(uploads, eye).is_none());
        Ok(fig)
    };
    let mut history = Vec::new();
    let mut draw = |label: &str, time: f64, installed: bool| -> Result<PosedFigStats> {
        let before = scene.stats().updates;
        p.set_time(time);
        r.update(&ctx.queue, &cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &target.view, None, &target.targets.depth, None);
        ctx.queue.submit([enc.finish()]);
        let draws = p.stats_readback(ctx)?;
        let pose = p.fig_diagnostics();
        let state = scene.posed_fig_stats().context("lost trace layout")?;
        let rt = scene.stats();
        history.push(json!({
            "case":label, "seconds":time, "draws":draws, "rt":rt.json(),
            "pose":pose, "active":state.active,"pending":state.pending,
            "owner":state.owner,"generation":state.generation,"groups":state.groups,
            "triangles":state.triangles,"materials":state.materials,"scene_ids":state.scene_ids,
            "faces":state.faces,"frame":state.frame_serial,"key":state.deformation_key,
        }));
        ensure!(
            rt.updates == before + 1 && scene.live(),
            "{label}: RT pass did not execute"
        );
        ensure!(
            draws.len() >= 16 && draws[15] == 0 && state.owner == installed.then_some(SLOT),
            "{label} {state:?} {draws:?}"
        );
        if state.active {
            ensure!(
                installed
                    && state.pending == 0
                    && state.groups == 541
                    && state.triangles == FACES as u64
            );
            ensure!(
                state.materials == materials
                    && state.faces == initial.faces
                    && rt.leaf_instances == 0
            );
            ensure!(rt.instances >= 541 && rt.instance_triangles >= state.triangles);
            ensure!(
                draws[..2] == [1, FACES as u32] && draws[14] == (0x8000_0000 | (SLOT + 1)),
                "wrong camera cut {draws:?}"
            );
            let raster = &pose["nanite"];
            ensure!(
                state.frame_serial != 0
                    && state.deformation_key != 0
                    && raster["frame"] == state.frame_serial
                    && raster["pose"] == state.deformation_key,
                "{label}: pose mismatch {state:?} {raster}"
            );
            for (i, id) in state.scene_ids.iter().enumerate() {
                let object = &raster["objects"][i];
                ensure!(
                    *id != u32::MAX
                        && !state.scene_ids[..i].contains(id)
                        && object[1] == *id
                        && object[2] == materials[i],
                    "wrong brick producer {i}: {object}"
                );
            }
        } else {
            ensure!(state.groups == 0 && state.triangles == 0);
            if !installed {
                ensure!(
                    draws[0] == 0 && draws[14] == 0 && rt.leaf_instances == 0,
                    "retired draws {draws:?}"
                );
            }
        }
        Ok(state)
    };

    // The scene builds its ordinary dynamic library before the two terrain
    // triangles. Ensure every negative probe sees a real, live terrain TLAS.
    scene.sync_props_with_fig(eye, &[], None);
    p.set_time(0.7);
    r.update(&ctx.queue, &cam);
    ensure!(
        (0..32).any(|_| r.rt_prepare()) && scene.live(),
        "baseline TLAS never settled"
    );
    ensure!(
        !scene
            .posed_fig_stats()
            .context("missing posed library")?
            .active
    );
    let mut uploads = UploadQueue::new(4096).with_ring(false);
    let cancelled = enqueue(&mut uploads)?;
    scene.sync_props_with_fig(eye, &[], None);
    probe.trace(
        ctx,
        scene,
        p,
        draw("upload pending", 0.7, false)?,
        Sample::Empty,
    )?;
    ensure!(uploads.cancel(|t| t != tag) == [tag]);
    drop(cancelled);
    probe.trace(ctx, scene, p, draw("cancelled", 0.7, false)?, Sample::Empty)?;

    let install = |upload: &mut UploadQueue| -> Result<()> {
        let mut fig = enqueue(upload)?;
        let (_, done) = upload.pump(r, &ctx.queue);
        ensure!(done == [tag] && !upload.pending_tag(tag));
        let owner = fig.live(upload, eye).context("completed owner missing")?;
        ensure!(owner.0 == SLOT && owner.1.pos == inst.pos && owner.1.model == inst.model);
        scene.sync_props_with_fig(eye, &[owner.1], Some(owner));
        Ok(())
    };
    install(&mut uploads)?;
    let mut calm = draw("submitted", 0.7, true)?;
    for _ in 0..24 {
        if calm.active {
            break;
        }
        calm = draw("build", 0.7, true)?;
    }
    ensure!(calm.active, "tree never entered TLAS: {calm:?}");
    let calm = draw("settled", 0.7, true)?;
    let held = draw("held", 0.7, true)?;
    ensure!(
        held.active
            && held.generation == calm.generation
            && held.deformation_key == calm.deformation_key
    );
    probe.verify_pool(ctx, scene, &held)?;
    let rest = probe.trace(ctx, scene, p, held, Sample::Bind)?;
    target.read_frame(ctx, &dir.join("rt-bind.png"))?;

    // Do not resync the owner during motion. The renderer must publish fresh
    // transforms from the real weather-driven palette, even for a still eye.
    p.set_features(args.props2.features);
    let mut moving = held;
    let mut prior = p.fig_palette_snapshot().context("missing held palette")?.1;
    for i in 1..=12 {
        let last = moving;
        moving = draw("wind", 0.7 + f64::from(i) / 60., true)?;
        let (key, now) = p.fig_palette_snapshot().context("missing wind palette")?;
        ensure!(moving.active && key == moving.deformation_key);
        if i > 1 {
            ensure!(
                now.previous() == prior.current(),
                "frame {i} replaced the prior raster pose"
            );
        }
        if now.current() != prior.current() {
            ensure!(
                moving.generation > last.generation,
                "frame {i} retained a stale ray generation"
            );
        }
        prior = now;
    }
    ensure!(moving.generation > held.generation && moving.deformation_key != held.deformation_key);
    ensure!(p.fig_diagnostics()["moving_joints"].as_u64().unwrap_or(0) > 0);
    let wind = probe.trace(ctx, scene, p, moving, Sample::WindFixed)?;
    let tracked = probe.trace(ctx, scene, p, moving, Sample::WindTracked)?;
    ensure!(wind != rest);
    target.read_frame(ctx, &dir.join("rt-wind.png"))?;

    r.write(
        &ctx.queue,
        Target::PropInstances,
        u64::from(SLOT) * size_of::<GpuPropInstance>() as u64,
        bytemuck::bytes_of(&EMPTY),
    );
    scene.sync_props_with_fig(eye, &[], None);
    let gone = draw("evicted", 0.92, false)?;
    ensure!(!gone.active && gone.generation > moving.generation);
    probe.trace(ctx, scene, p, gone, Sample::Empty)?;
    p.set_features(args.props2.features & !F_WIND);
    install(&mut uploads)?;
    p.set_time(0.95);
    r.update(&ctx.queue, &cam);
    ensure!((0..32).any(|_| r.rt_prepare()));
    let ready = scene.posed_fig_stats().context("lost reinstalled tree")?;
    let (key, _) = p
        .fig_palette_snapshot()
        .context("missing reinstalled pose")?;
    ensure!(
        ready.active && ready.pending == 0 && key == ready.deformation_key,
        "warmup did not pair the submitted pose and ray tree"
    );
    let recovered = draw("same-slot reinstall", 0.95, true)?;
    ensure!(recovered.active && recovered.generation > gone.generation);
    let replay = probe.trace(ctx, scene, p, recovered, Sample::Bind)?;
    ensure!(
        replay == rest,
        "same-slot bind pose did not reproduce committed hits"
    );
    target.read_frame(ctx, &dir.join("rt-recovered.png"))?;
    let rays: Vec<_> = probe
        .rays
        .iter()
        .map(|(o, d, id, _)| (o.to_array(), d.to_array(), *id))
        .collect();
    std::fs::write(
        dir.join("posed-rt.json"),
        serde_json::to_vec_pretty(&json!({
            "history":history,"rays_relative_origin_direction_face":rays,
            "hit_words":["material","source_face","custom","geometry","primitive","t_bits","u_bits","v_bits","nx","ny","nz","shaded_t","linear_r","linear_g","linear_b","roughness","flags","metalness","contact_t","front","packed_c0","packed_c1","packed_c2","reserved","packed_n0","packed_n1","packed_n2","reserved"],
            "bind":rest,"wind":wind,"tracked":tracked,"recovered":replay,"receipts":probe.receipts
        }))?,
    )?;
    Ok(())
}
