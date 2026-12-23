//! `--local-ray-structures`: each traced body, grove, moving leaf, street tile,
//! building and room is built round its own origin.
//!
//! They keep world positions in their vertex buffers. Built as they are, a
//! dense body a kilometre from the map origin makes some single rays take
//! milliseconds: the same body built round its own origin takes microseconds
//! and returns the same hits. Here the build subtracts a whole-metre origin
//! and the instance puts it back, so the vertex buffers, and every shader
//! that reads them, stay in world space.
//!
//! Rooms full of small goods gain most: the recorded market frame's ray passes
//! took 47 ms with its shelves built in world coordinates and 11 ms round their
//! own origins. In the street scene the static meshes gain nothing measurable.
//! The lab's `rt_local` picks the groups, to compare: 1 moving, 2 static.
//!
//! Whole metres subtract from these positions without rounding when the
//! result is no larger than the position. Large pieces that reach across the
//! map origin can round, by less than the spacing of their own positions far
//! from it.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use glam::Vec3;
use wgpu::{AccelerationStructureFlags, Buffer};

pub const SWITCHES: [&str; 2] = ["--local-ray-structures", "--no-local-ray-structures"];
/// An origin nearer than this gains nothing and could round.
const NEAR_M: f32 = 8.;
const ROW: u64 = 48;
/// Static builds in one update. The rest wait for the next one.
pub(super) const STATIC_BUILDS: usize = super::MAX_INSTANCES as usize;
/// The bodies, groves and moving leaves on top of those.
const OTHERS: usize = 256;
const _: () = assert!(crate::rt_match::SKIN_SLOTS + crate::rigid_vegetation::grove::MAX_SLOTS + super::wind::SLOTS <= OTHERS);
const PER_UPDATE: u32 = (STATIC_BUILDS + OTHERS) as u32;
const ROWS: u32 = 2 * PER_UPDATE;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--local-ray-structures" => true,
        "--no-local-ray-structures" => false,
        _ => on,
    })
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }
    let _restore = Restore(FORCED.with(|f| f.replace(Some(on))));
    body()
}

/// Fixed for the process: a structure made for a transform always needs one.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(|f| f.get()) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// The bodies, groves and moving leaves, built most frames.
const MOVING: u32 = 1;
/// Streets and buildings, built once.
const STATIC: u32 = 2;

/// The groups built round their own origins. The lab can change them, to compare in one game.
fn live(group: u32) -> bool {
    on() && crate::lab::toggle_u32("rt_local", MOVING | STATIC) & group != 0
}

/// The flags of a structure whose build takes a transform.
pub(crate) fn flags(base: AccelerationStructureFlags) -> AccelerationStructureFlags {
    if on() { base | AccelerationStructureFlags::USE_TRANSFORM } else { base }
}

fn whole(center: Vec3) -> Vec3 {
    if !center.is_finite() {
        return Vec3::ZERO;
    }
    Vec3::from_array(center.to_array().map(|c| if c.abs() < NEAR_M { 0. } else { c.round() }))
}

pub(super) fn origin(center: Vec3) -> Vec3 {
    if live(MOVING) { whole(center) } else { Vec3::ZERO }
}

pub(super) fn static_origin(center: Vec3) -> Vec3 {
    if live(STATIC) { whole(center) } else { Vec3::ZERO }
}

/// The 3x4 rows that move by `by`: an instance's transform.
pub(super) fn moved(by: Vec3) -> [f32; 12] {
    [1., 0., 0., by.x, 0., 1., 0., by.y, 0., 0., 1., by.z]
}

/// The build transforms. One submission can hold several updates, and a
/// queue write lands before all of them, so each update takes new rows.
pub(super) struct Rows {
    buffer: Option<Buffer>,
    next: AtomicU32,
    built: AtomicU64,
}

impl Rows {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let buffer = on().then(|| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-local-origins"), size: u64::from(ROWS) * ROW,
            usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        }));
        Self { buffer, next: AtomicU32::new(0), built: AtomicU64::new(0) }
    }

    pub(super) fn bytes(&self) -> u64 {
        self.buffer.as_ref().map_or(0, Buffer::size)
    }

    pub(super) fn begin(&self) -> Batch<'_> {
        let next = self.next.load(Ordering::Relaxed);
        let first = if next + PER_UPDATE > ROWS { 0 } else { next };
        Batch { rows: self, first, moves: Vec::new() }
    }

    pub(super) fn status(&self) -> serde_json::Value {
        serde_json::json!({
            "requested": on(), "moving": live(MOVING), "static": live(STATIC),
            "builds": self.built.load(Ordering::Relaxed),
        })
    }
}

/// One update's transforms.
pub(super) struct Batch<'a> {
    rows: &'a Rows,
    first: u32,
    moves: Vec<[f32; 12]>,
}

impl<'a> Batch<'a> {
    /// The build's transform buffer and offset for a mesh round `origin`.
    pub(super) fn add(&mut self, origin: Vec3) -> (Option<&'a Buffer>, Option<u64>) {
        let Some(buffer) = &self.rows.buffer else { return (None, None) };
        let at = self.moves.len();
        assert!(at < PER_UPDATE as usize, "more ray structures than one update may build");
        self.moves.push(moved(-origin));
        (Some(buffer), Some((u64::from(self.first) + at as u64) * ROW))
    }

    /// Call before the update's builds are recorded.
    pub(super) fn upload(self, queue: &wgpu::Queue) {
        let Some(buffer) = self.rows.buffer.as_ref().filter(|_| !self.moves.is_empty()) else { return };
        queue.write_buffer(buffer, u64::from(self.first) * ROW, bytemuck::cast_slice(&self.moves));
        self.rows.next.store(self.first + self.moves.len() as u32, Ordering::Relaxed);
        self.rows.built.fetch_add(self.moves.len() as u64, Ordering::Relaxed);
    }
}

impl super::RtScene {
    pub fn local_status(&self) -> serde_json::Value {
        self.local.status()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::BufferUsages as U;
    use wgpu::util::DeviceExt;

    #[test]
    fn the_last_switch_wins_and_off_is_the_default() {
        let on = |args: &[&str]| requested(args.iter());
        assert!(!on(&[]) && on(&["--local-ray-structures"]));
        assert!(!on(&["--local-ray-structures", "--no-local-ray-structures"]));
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--local-ray"));
    }

    #[test]
    fn origins_are_whole_metres_and_subtract_without_rounding() {
        assert_eq!(whole(Vec3::new(1410.4, 7.9, -1017.6)), Vec3::new(1410., 0., -1018.));
        assert_eq!(whole(Vec3::new(f32::NAN, 0., 0.)), Vec3::ZERO);
        with(false, || {
            assert_eq!(origin(Vec3::splat(900.)), Vec3::ZERO);
            assert_eq!(flags(AccelerationStructureFlags::PREFER_FAST_BUILD), AccelerationStructureFlags::PREFER_FAST_BUILD);
        });
        // a body's points within 3 m of its centre, at and far from the map origin
        for center in [8.3f32, 13.7, 129.2, 1410.4, 5321.9, -1017.6, -8191.5] {
            let o = whole(Vec3::splat(center)).x;
            for i in 0..4000 {
                let v = center + (i as f32 * 0.7713).sin() * 3.;
                assert_eq!(f64::from(v - o), f64::from(v) - f64::from(o), "{v} - {o}");
            }
        }
    }

    /// A street tile or a building: 160 m across, anywhere on the map.
    #[test]
    fn a_static_mesh_moves_by_less_than_its_positions_are_apart() {
        for center in [40.3f32, 129.2, 1816.9, 5321.9, -978.2, -8191.5] {
            let o = whole(Vec3::splat(center)).x;
            for i in 0..4000 {
                let v = center + (i as f32 * 0.7713).sin() * 80.;
                let off = (f64::from(v - o) - (f64::from(v) - f64::from(o))).abs();
                assert!(off <= 4e-6, "{v} - {o} is off by {off} m");
            }
        }
    }

    const PROBE: &str = r#"
enable wgpu_ray_query;
struct Ray { o: vec4f, d: vec4f }
@group(0) @binding(0) var tlas: acceleration_structure;
@group(0) @binding(1) var<storage, read> rays: array<Ray>;
@group(0) @binding(2) var<storage, read_write> hits: array<vec4u>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&rays) { return; }
    let r = rays[id.x];
    var q: ray_query;
    rayQueryInitialize(&q, tlas, RayDesc(0u, 0xffu, 0.001, 100.0, r.o.xyz, r.d.xyz));
    while rayQueryProceed(&q) {}
    let h = rayQueryGetCommittedIntersection(&q);
    if h.kind == RAY_QUERY_INTERSECTION_NONE { hits[id.x] = vec4u(0xffffffffu, 0u, 0u, 0u); return; }
    hits[id.x] = vec4u(h.primitive_index, bitcast<u32>(h.t), bitcast<vec2u>(h.barycentrics));
}
"#;

    /// Build one world-space body through the production rows and trace it.
    fn trace(ctx: &crate::GpuContext, points: &[[f32; 3]], index: &[u32], origin: Vec3, rays: &[[f32; 8]]) -> Vec<[u32; 4]> {
        let (d, q) = (&ctx.device, &ctx.queue);
        let upload = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
        let vb = upload(bytemuck::cast_slice(points), U::BLAS_INPUT);
        let ib = upload(bytemuck::cast_slice(index), U::BLAS_INPUT);
        let rb = upload(bytemuck::cast_slice(rays), U::STORAGE);
        let size = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: points.len() as u32,
            index_format: Some(wgpu::IndexFormat::Uint32), index_count: Some(index.len() as u32),
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let build = wgpu::AccelerationStructureUpdateMode::Build;
        let fast = AccelerationStructureFlags::PREFER_FAST_BUILD;
        let blas = d.create_blas(&wgpu::CreateBlasDescriptor { label: None, flags: flags(fast), update_mode: build },
            wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] });
        let mut tlas = d.create_tlas(&wgpu::CreateTlasDescriptor { label: None, max_instances: 1, flags: fast, update_mode: build });
        tlas[0] = Some(wgpu::TlasInstance::new(&blas, moved(origin), 0, 0xff));
        let rows = Rows::new(d);
        let mut batch = rows.begin();
        // Not the first row: an offset that Metal ignored would show.
        batch.add(Vec3::splat(777.));
        let (transform_buffer, transform_buffer_offset) = batch.add(origin);
        let entry = wgpu::BlasBuildEntry { blas: &blas, geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
            size: &size, vertex_buffer: &vb, first_vertex: 0, vertex_stride: 12, index_buffer: Some(&ib), first_index: Some(0),
            transform_buffer, transform_buffer_offset,
        }]) };
        batch.upload(q);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(PROBE.into()) });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: None, compilation_options: Default::default(), cache: None,
        });
        let bytes = rays.len() as u64 * 16;
        let out = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: U::STORAGE | U::COPY_SRC, mapped_at_creation: false });
        let read = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: U::MAP_READ | U::COPY_DST, mapped_at_creation: false });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: tlas.as_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: rb.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: out.as_entire_binding() },
        ] });
        let mut enc = d.create_command_encoder(&Default::default());
        enc.build_acceleration_structures(std::iter::once(&entry), std::iter::once(&tlas));
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((rays.len() as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, bytes);
        q.submit([enc.finish()]);
        bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &read).unwrap())
    }

    /// Same primitive, distance and barycentrics to the last bit, whichever
    /// origin the body was built round.
    #[test]
    fn a_body_built_round_its_own_origin_returns_the_same_hits() {
        let Some(ctx) = super::super::test_context() else { return };
        let center = Vec3::new(1412.3, 13.4, -1017.2);
        let (rings, turns) = (64u32, 96u32);
        let mut points = vec![];
        for r in 0..=rings {
            for t in 0..turns {
                let (a, b) = (r as f32 / rings as f32 * std::f32::consts::PI, t as f32 / turns as f32 * std::f32::consts::TAU);
                let bump = 1. + 0.05 * (9. * a).sin() * (7. * b).cos();
                points.push((center + Vec3::new(a.sin() * b.cos() * 0.4, a.cos() * 0.9, a.sin() * b.sin() * 0.3) * bump).to_array());
            }
        }
        let mut index = vec![];
        for r in 0..rings {
            for t in 0..turns {
                let (a, b) = (r * turns + t, r * turns + (t + 1) % turns);
                index.extend([a, b, a + turns, b, b + turns, a + turns]);
            }
        }
        let rays: Vec<[f32; 8]> = (0..8192).map(|i| {
            let k = i as f32;
            let from = center + Vec3::new((k * 0.317).sin() * 4., (k * 0.091).cos() * 2., (k * 0.713).cos() * 4.);
            let to = center + Vec3::new((k * 1.31).sin() * 0.5, (k * 0.77).cos(), (k * 2.17).sin() * 0.4);
            let v = (to - from).normalize();
            [from.x, from.y, from.z, 0., v.x, v.y, v.z, 0.]
        }).collect();
        let world = with(false, || trace(&ctx, &points, &index, Vec3::ZERO, &rays));
        let local = with(true, || trace(&ctx, &points, &index, whole(center), &rays));
        let hits = world.iter().filter(|h| h[0] != u32::MAX).count();
        assert!(hits > 2000 && hits < rays.len(), "{hits} hits");
        let differ = world.iter().zip(&local).filter(|(a, b)| a != b).count();
        assert_eq!(differ, 0, "of {hits} hits; first {:?}", world.iter().zip(&local).find(|(a, b)| a != b));
    }

    /// Several updates in one submission never share a row.
    #[test]
    fn updates_take_new_rows_and_wrap_whole() {
        let rows = Rows { buffer: None, next: AtomicU32::new(0), built: AtomicU64::new(0) };
        assert_eq!(rows.begin().first, 0);
        rows.next.store(PER_UPDATE, Ordering::Relaxed);
        assert_eq!(rows.begin().first, PER_UPDATE);
        rows.next.store(PER_UPDATE + 1, Ordering::Relaxed);
        assert_eq!(rows.begin().first, 0);
        assert_eq!(rows.begin().add(Vec3::ONE), (None, None));
    }
}
