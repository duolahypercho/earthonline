// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in ../LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See ../UPSTREAM.json for upstream files, changes and licence details.

//! Compare the shared traversal and fig material helpers on the same hits.
//! The probe passes continuous positions directly to the material stage, as
//! reconstructed by the camera. There is no second visibility or lighting pass.
use crate::rigid_vegetation::{
    assembly::voxel::{
        Brick, ClusterBricks,
        deformation::Pose,
        for_each_triangle,
        material::{FigVoxMapped, FigVoxSample, bake},
        motion_groups,
        sampling::{Sampling, SurfaceVoxel},
    },
    skeleton::{Palette, Skeleton, Transform, Wind},
    source::VerifiedFig,
};
use crate::{GpuContext, GpuOptions, cluster_geometry::brick::Ray, read_mapped, wgpu};
use anyhow::{Context, Result, ensure};
use glam::{Mat3, Vec3, Vec4};
use wgpu::{BufferUsages as U, util::DeviceExt};

const SHADER: &str = concat!(
    include_str!("../../../cluster_geometry/nanite_pages/brick_raster.wgsl"),
    "\n",
    include_str!("../../../cluster_geometry/brick/ray.wgsl"),
    "\n",
    include_str!("hit.wgsl"),
    "\n",
    r#"
struct Poses { now: FigVoxPose, old: FigVoxPose, world: FigVoxPose }
struct Probe {
    origin: vec4f, direction: vec4f, base: vec4f, point: vec4f,
    eye: vec4f, ids: vec4u,
}
struct ResultRow {
    ids: vec4u, routing: vec4u, local: vec4f, previous: vec4f,
    hit_normal: vec4f, distribution: vec4f, normal: vec4f,
    tangent: vec4f, uv_pair: vec4f, dy: vec4f, tint: vec4f,
}
@group(0) @binding(0) var<storage,read> words: array<u32>;
@group(0) @binding(1) var<storage,read> samples: array<FigVoxSample>;
@group(0) @binding(2) var<storage,read> mapped: array<FigVoxMapped>;
@group(0) @binding(3) var<storage,read> poses: array<Poses>;
@group(0) @binding(4) var<storage,read> probes: array<Probe>;
@group(0) @binding(5) var<storage,read_write> results: array<ResultRow>;

@compute @workgroup_size(64)
fn check_surface(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&probes) { return; }
    let q = probes[i];
    let start = 5u*q.ids.x;
    let w = vec4u(words[start],words[start+1u],words[start+2u],words[start+3u]);
    let b = fig_vox_block(w,words[start+4u]);
    let hit = checked_brick_hit(q.origin.xyz, q.direction.xyz, q.base.xyz,
        vec2f(q.origin.w, q.direction.w), b.maximum+vec3u(1u), w.xy);
    results[i].ids = vec4u(hit.voxel,0u,0u,0u);
    if hit.voxel == 0xffffffffu { return; }
    let pose = poses[select(0u, 1u+b.bone, q.ids.z!=0u)];
    let a = fig_vox_address_traced(b, q.point.xyz, 0.125, pose.now, pose.old, hit.voxel);
    if a.valid==0u { return; }
    let v = q.ids.y+a.vertex_id;
    let s = fig_vox_surface(samples[v], pose.world, q.eye.xyz);
    let pixel = fig_vox_pixel_m(q.base.w,q.point.w,1080u,false);
    let m = fig_vox_mapped(mapped[v], pose.world, pixel, fig_vox_density_scale(poses[0].world));
    if !m.valid || s.valid==0u || s.local_material!=q.ids.w || b.bone!=s.source_joint { return; }
    results[i] = ResultRow(
        vec4u(hit.voxel,a.vertex_id,s.source_triangle,s.local_material),
        vec4u(s.source_joint,s.rank_one,1u,v),
        vec4f(a.local,hit.time),vec4f(a.previous,s.coverage),
        vec4f(s.normal,0.),vec4f(s.analytic,0.),vec4f(m.normal,0.),
        m.tangent,vec4f(m.uv,m.dx),vec4f(m.dy,0.,0.),m.tint);
}
"#
);

#[test]
fn selected_hit_shader_validates() {
    use wgpu::naga;
    let module = naga::front::wgsl::parse_str(SHADER)
        .unwrap_or_else(|err| panic!("{}", err.emit_to_string(SHADER)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|err| panic!("{}", err.emit_to_string(SHADER)));
}

const YAW: f32 = -0.92530555;
const PITCH: f32 = 0.125;
const IDENTITY: Transform = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];
fn site() -> Mat3 {
    Mat3::from_rotation_y(YAW) * Mat3::from_diagonal(Vec3::new(0.9618993, 0.682069, 0.6201719))
}
fn linear(t: Transform) -> Mat3 {
    Mat3::from_cols_array_2d(&t.map(|r| [r[0], r[1], r[2]])).transpose()
}
fn point(t: Transform, p: Vec3) -> Vec3 {
    linear(t) * p + Vec3::from(t.map(|r| r[3]))
}
fn moving(fig: &VerifiedFig) -> Result<Palette> {
    let sk = Skeleton::from_fig(fig)?.prepare_exposure(fig)?;
    let mut p = sk.bind_pose();
    let mut prev = None;
    for frame in 0..=48 {
        let w = Wind {
            direction_xz: [0.4, -0.9],
            amplitude_m: 0.59,
            speed: 0.73,
            speed_m_s: 9.8,
            seconds: 0.93 + frame as f32 / 60.,
        };
        sk.update(&mut p, YAW, w, prev)?;
        prev = Some(w);
    }
    ensure!(p.current().iter().zip(p.previous()).any(|(a, b)| a != b));
    Ok(p)
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Probe {
    origin: [f32; 4],
    direction: [f32; 4],
    base: [f32; 4],
    point: [f32; 4],
    eye: [f32; 4],
    ids: [u32; 4],
}

type Row = [[u32; 4]; 11];
#[derive(Default)]
struct Inputs {
    blocks: Vec<[u32; 5]>,
    samples: Vec<FigVoxSample>,
    maps: Vec<FigVoxMapped>,
    poses: Vec<[Transform; 3]>,
    probes: Vec<Probe>,
    expected: Vec<Row>,
}

struct Cluster<'a> {
    group: &'a ClusterBricks,
    samples: &'a [SurfaceVoxel],
    palette: &'a Palette,
    first: usize,
    block: usize,
    k: usize,
    brick: Brick,
}

// Reversed-Z camera probes from the 1080p surveyed fig at 75 m and 180 m.
// Rounded depth moved two hits into an adjacent cell and two into empty
// space. The checked winner, never floor(point), owns the material address.
struct Edge {
    block: usize,
    animated: bool,
    origin: [f32; 3],
    dir: [f32; 3],
    base: [f32; 3],
    point: [f32; 3],
    voxel: u32,
    triangle: u32,
    fov: f32,
}
const EDGES: [Edge; 4] = [
    Edge {
        block: 372,
        animated: true,
        origin: [-749.60596, 11.298199, -1997.6151],
        dir: [4.1927156, -0.060767427, 11.148962],
        base: [4.170494, 0.123799406, 11.159777],
        point: [-0.26122865, 5.535433, -1.1577781],
        voxel: 17,
        triangle: 539,
        fov: 14.,
    },
    Edge {
        block: 406,
        animated: true,
        origin: [741.8225, -191.93146, 2007.6617],
        dir: [-4.112654, 1.066402, -11.134579],
        base: [-4.1704936, 0.123799406, -11.159777],
        point: [0.0753593, 8.01208, -0.25928736],
        voxel: 17,
        triangle: 450198,
        fov: 14.,
    },
    Edge {
        block: 992,
        animated: false,
        origin: [-319.80444, -44.06067, -847.0299],
        dir: [4.2084074, 0.59697306, 11.11208],
        base: [4.169389, 0.29703978, 11.156818],
        point: [1.0000063, 8.180779, 1.2546955],
        voxel: 4,
        triangle: 473563,
        fov: 14.,
    },
    Edge {
        block: 1555,
        animated: true,
        origin: [705.8702, -156.14996, 2007.1155],
        dir: [-3.939345, 0.8726542, -11.196012],
        base: [-4.1704936, 0.123799406, -11.159777],
        point: [-0.18914068, 7.457533, 1.7376668],
        voxel: 0,
        triangle: 637298,
        fov: 62.,
    },
];

fn vec4(v: Vec3, w: f32) -> [u32; 4] {
    v.extend(w).to_array().map(f32::to_bits)
}

// Separate CPU matrix and footprint calculation, using the inverse transpose
// rather than the shader's cofactors. The hit normal and map normal differ.
fn material_oracle(
    row: &mut Row,
    q: &Probe,
    world: Mat3,
    hit: &SurfaceVoxel,
    mapped: FigVoxMapped,
) {
    let normal_matrix = world.inverse().transpose();
    let normal = |n: [f32; 3]| (normal_matrix * Vec3::from(n)).normalize();
    let axis = normal(hit.axis);
    let eye = Vec4::from(q.eye).truncate();
    let eps = 4. * f32::EPSILON * axis.abs().dot(eye.abs());
    let sign = if axis.dot(eye) < -eps { -1. } else { 1. };
    let analytic = axis * (sign * (1. - 2. * hit.axis_ratio));
    let n = (normal_matrix * Vec4::from(mapped.normal).truncate()).normalize();
    let t = world * Vec4::from(mapped.tangent).truncate();
    let tangent = (t - n * n.dot(t)).normalize();
    let [u, v, density, handedness] = mapped.uv_meta;
    let scale = site()
        .x_axis
        .length()
        .max(site().y_axis.length())
        .max(site().z_axis.length());
    let pixel_m = 2. * q.base[3] / (1080. * q.point[3].abs());
    let d = (pixel_m / (density * scale * std::f32::consts::SQRT_2)).min(0.125);
    row[4] = vec4(normal(hit.hit_normal), 0.);
    row[5] = vec4(analytic, 0.);
    row[6] = vec4(n, 0.);
    row[7] = vec4(tangent, handedness * world.determinant().signum());
    row[8] = [u, v, d, d].map(f32::to_bits);
    row[9] = [-d, d, 0., 0.].map(f32::to_bits);
    row[10] = mapped.tint.map(f32::to_bits);
}

impl Cluster<'_> {
    fn push(&self, input: &mut Inputs, ray: Ray, edge: Option<&Edge>) -> Result<()> {
        let words = input.blocks[self.block];
        let upper = std::array::from_fn(|j| 1 + ((words[2] >> (2 * j)) & 3));
        let traced = ray.trace(upper, [words[0], words[1]]);
        let animated = edge.is_none_or(|e| e.animated);
        let joint = usize::from(self.brick.bone);
        let [now, _, world] = input.poses[if animated { joint + 1 } else { 0 }];
        let eye = -(linear(world) * Vec3::from(ray.direction)).normalize();
        let fov = edge.map_or(if self.block % 2 == 0 { 14. } else { 62. }, |e| e.fov);
        let pyy = (0.5 * fov.to_radians()).tan().recip();
        let depth = edge.map_or(if self.block % 4 < 2 { 75. } else { 180. }, |e| {
            let dir = (site() * Vec3::from(e.dir)).normalize();
            let forward = (site() * Vec3::from(e.base)).normalize();
            traced.map_or(0., |h| h.time * dir.dot(forward))
        });
        let mut q = Probe {
            origin: Vec3::from(ray.origin).extend(ray.t_min).into(),
            direction: Vec3::from(ray.direction).extend(ray.t_max).into(),
            base: Vec3::from(ray.base_direction).extend(depth).into(),
            point: [0., 0., 0., pyy],
            eye: eye.extend(0.).into(),
            ids: [
                self.block as u32,
                self.first as u32,
                animated as u32,
                self.group.materials[self.k],
            ],
        };
        let mut row = Row::default();
        row[0][0] = u32::MAX;
        if let Some(h) = traced {
            let pose = if animated {
                Pose::Bones {
                    current: self.palette.current(),
                    previous: self.palette.previous(),
                }
            } else {
                Pose::Bind
            };
            let origin = Vec3::from(self.brick.origin.map(|i| i as f32));
            let crossing = Vec3::from(ray.origin) + Vec3::from(ray.direction) * h.time;
            let posed = edge.map_or_else(
                || point(now, (origin + crossing) * PITCH).to_array(),
                |e| e.point,
            );
            q.point[..3].copy_from_slice(&posed);
            let resolved = self
                .group
                .reconstruct_voxel(self.k, self.samples, PITCH, posed, pose, h.voxel)?
                .context("lost traced hit")?;
            let v = resolved.surface;
            if let Some(e) = edge {
                ensure!(
                    e.voxel == h.voxel && v.source_triangle == e.triangle,
                    "camera edge changed"
                );
                let floor = self
                    .group
                    .reconstruct(self.k, self.samples, PITCH, posed, pose)?;
                ensure!(floor.is_none_or(|f| f.attribute != resolved.attribute));
            }
            let address = self.first + resolved.attribute;
            row[0] = [
                h.voxel,
                resolved.attribute as u32,
                v.source_triangle,
                v.cell.material,
            ];
            row[1] = [u32::from(v.cell.bone), v.rank_one as u32, 1, address as u32];
            row[2] = vec4(resolved.local.into(), h.time);
            row[3] = vec4(resolved.previous.into(), v.coverage);
            material_oracle(&mut row, &q, linear(world), v, input.maps[address]);
        } else {
            ensure!(edge.is_none(), "missing camera edge");
        }
        input.probes.push(q);
        input.expected.push(row);
        Ok(())
    }
}

fn inputs() -> Result<Inputs> {
    let fig = VerifiedFig::load()?.context("missing verified vegetation set")?;
    let palette = moving(&fig)?;
    let mut triangles = Vec::new();
    for_each_triangle(&fig, |t| {
        triangles.push(t);
        Ok(())
    })?;
    let baked = bake(
        &fig,
        &triangles,
        Sampling {
            pitch_m: PITCH,
            rays: 16,
            backup_cells: 0.,
            entry_budget: 8_000_000,
        },
    )?;
    drop(triangles);
    let mut data = Inputs::default();
    for (now, old) in std::iter::once((&IDENTITY, &IDENTITY))
        .chain(palette.current().iter().zip(palette.previous()))
    {
        let w = (site() * linear(*now)).transpose().to_cols_array_2d();
        data.poses
            .push([*now, *old, w.map(|[x, y, z]| [x, y, z, 0.])]);
    }
    let mut edge_count = 0;
    for (i, chunk) in baked.surfaces.chunks(128).enumerate() {
        let first = i * 128;
        let group = motion_groups(&chunk.iter().map(|s| s.cell).collect::<Vec<_>>())?;
        for &source in &group.sources {
            let id = first + source as usize;
            data.samples.push(baked.samples[id]);
            data.maps.push(baked.mapped[id]);
        }
        for (k, &words) in group.blocks.iter().enumerate() {
            let block = data.blocks.len();
            data.blocks.push(words);
            let brick = Brick::unpack(words)?;
            let c = Cluster {
                group: &group,
                samples: chunk,
                palette: &palette,
                first,
                block,
                k,
                brick,
            };
            for e in EDGES.iter().filter(|e| e.block == block) {
                c.push(
                    &mut data,
                    Ray {
                        origin: e.origin,
                        direction: e.dir,
                        base_direction: e.base,
                        t_min: 0.5,
                        t_max: 4200.,
                    },
                    Some(e),
                )?;
                edge_count += 1;
            }
            let mut mask = brick.occupied;
            let mut yz = 0u16;
            while mask != 0 {
                let b = mask.trailing_zeros();
                mask &= mask - 1;
                yz |= 1 << (b >> 2);
                let y = ((b >> 2) & 3) as f32 + if b % 2 == 0 { 0.001 } else { 0.999 };
                let z = (b >> 4) as f32 + 0.5;
                for (x, dx) in [(-2., 8.), (6., -8.)] {
                    let direction = [dx, 1e-10, 0.];
                    c.push(
                        &mut data,
                        Ray {
                            origin: [x, y, z],
                            direction,
                            base_direction: direction,
                            t_min: 0.,
                            t_max: 4200.,
                        },
                        None,
                    )?;
                }
            }
            if yz != u16::MAX {
                let hole = yz.trailing_ones();
                let origin = [-2., (hole & 3) as f32 + 0.5, (hole >> 2) as f32 + 0.5];
                let direction = [8., 0., 0.];
                c.push(
                    &mut data,
                    Ray {
                        origin,
                        direction,
                        base_direction: direction,
                        t_min: 0.,
                        t_max: 4200.,
                    },
                    None,
                )?;
                ensure!(data.expected.last().unwrap()[0][0] == u32::MAX);
            }
        }
    }
    ensure!(data.blocks.len() == 5167 && data.samples.len() == 11935 && edge_count == EDGES.len());
    let mut roles = [0u32; 6];
    let mut misses = 0;
    let mut planar = 0;
    let mut thin = 0;
    for row in &data.expected {
        if row[0][0] == u32::MAX {
            misses += 1;
            continue;
        }
        roles[row[0][3] as usize] += 1;
        planar += row[1][1];
        thin += usize::from(f32::from_bits(row[3][3]) <= 0.125);
    }
    ensure!(roles.iter().all(|&v| v > 0) && planar > 0 && thin > 0 && misses > 0);
    println!(
        "fig checked hits {} roles {roles:?} planar {planar} thin {thin} camera edges {edge_count} holes {misses}",
        data.probes.len() - misses
    );
    Ok(data)
}

#[test]
#[ignore = "requires a GPU adapter and the verified optional fig set"]
fn shared_walker_and_mapped_hits_agree() -> Result<()> {
    let data = inputs()?;
    let count = data.expected.len();
    let bytes = (count * std::mem::size_of::<Row>()) as u64;
    let opts = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
    let device = &ctx.device;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("checked fig hits"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("verify selected fig voxel"),
        layout: None,
        module: &module,
        entry_point: Some("check_surface"),
        compilation_options: Default::default(),
        cache: None,
    });
    let upload = |label, contents: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: U::STORAGE,
        })
    };
    let blocks = upload("five consecutive words", bytemuck::cast_slice(&data.blocks));
    let attrs = upload("sample channels", bytemuck::cast_slice(&data.samples));
    let mapped = upload("mapped attributes", bytemuck::cast_slice(&data.maps));
    let poses = upload(
        "current previous and placed",
        bytemuck::cast_slice(&data.poses),
    );
    let probes = upload("test rays", bytemuck::cast_slice(&data.probes));
    let make = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    };
    let dst = make(U::STORAGE | U::COPY_SRC);
    let read = make(U::MAP_READ | U::COPY_DST);
    let entries = [
        (0, &blocks),
        (1, &attrs),
        (2, &mapped),
        (3, &poses),
        (4, &probes),
        (5, &dst),
    ]
    .map(|(binding, b)| wgpu::BindGroupEntry {
        binding,
        resource: b.as_entire_binding(),
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut cmd = device.create_command_encoder(&Default::default());
    {
        let mut pass = cmd.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
    }
    cmd.copy_buffer_to_buffer(&dst, 0, &read, 0, bytes);
    ctx.queue.submit([cmd.finish()]);
    let results = read_mapped(&ctx, &read)?;
    ensure!(results.len() == bytes as usize);
    let mut maxima = [0f32; 9];
    let mut wrong = [0usize; 3];
    for (n, (record, expected)) in results
        .chunks_exact(std::mem::size_of::<Row>())
        .zip(&data.expected)
        .enumerate()
    {
        let actual: Row = bytemuck::pod_read_unaligned(record);
        if actual[..2] != expected[..2] {
            let kind = if actual[0][0] != expected[0][0] { 0 } else { 1 };
            wrong[kind] += 1;
            if wrong[kind] <= 4 {
                eprintln!(
                    "probe {n} block {} expected {:?} got {:?}",
                    data.probes[n].ids[0],
                    &expected[..2],
                    &actual[..2]
                );
            }
            continue;
        }
        for i in 2..11 {
            for j in 0..4 {
                let v = f32::from_bits(actual[i][j]);
                let target = f32::from_bits(expected[i][j]);
                let d = (v - target).abs();
                maxima[i - 2] = maxima[i - 2].max(d);
                let tol = match (i, j) {
                    (2, 3) => 4. * f32::EPSILON * target.abs().max(4.),
                    (7, 3) | (8, 0..=1) | (10, _) => 0.,
                    (2, _) | (3, 0..=2) => 1e-5,
                    (3, 3) | (8..=9, _) => 1e-6,
                    _ => 3e-6,
                };
                if !d.is_finite() || d > tol {
                    wrong[2] += 1;
                    if wrong[2] <= 4 {
                        eprintln!("probe {n} field {i}.{j}: {target} vs {v}");
                    }
                }
            }
        }
    }
    println!(
        "device {:?}, cases={count} traversal/address/value errors={wrong:?} max absolute per field={maxima:?}",
        ctx.adapter.get_info().name
    );
    ensure!(wrong == [0; 3], "selected surface mismatch");
    Ok(())
}
