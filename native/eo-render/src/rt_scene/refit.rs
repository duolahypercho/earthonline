//! `--refit-ray-bodies`: the ray structure of a moving body that keeps its
//! mesh is refitted to the new pose instead of built again.
//!
//! People, moving leaves and groves are posed into world space, so their
//! structures change every frame. A build sorts all their triangles into a
//! new tree of boxes. A refit keeps the tree and moves its boxes, in about a
//! tenth of the time. The triangles are the same, so a ray meets the same
//! surface, to the rounding of its distance.
//!
//! A structure is built in full when its slot gets another mesh and once
//! every `FULL_EVERY` updates, each slot in its own turn, so no tree stays on
//! a pose it no longer fits.
//!
//! wgpu only ever builds. The vendored `wgpu-hal` turns the next build of a
//! structure into a refit on request (vendor/wgpu-hal/EARTH-ONLINE.md). It also
//! puts builds and ray passes in order, which Metal does not do by itself for
//! structures reached through the scene's. Without that order
//! (`--no-order-ray-structures`) nothing is refitted: rays that enter a
//! structure during a refit can hang the GPU. With `--rays-in-turn` no two
//! passes that trace run at a time: side by side they are far slower.
//!
//! `--parallel-ray-builds`: the bodies' structures of a frame are built or
//! refitted side by side, each with scratch memory of its own.
//!
//! `--refit-ray-scene`: the structure of all instances is refitted too while
//! the static set and the number of instances stay the same, and built in full
//! every `SCENE_FULL_EVERY` updates. A ray meets the same triangles either way.
use std::ops::Deref;
use std::sync::{Mutex, OnceLock};

use wgpu::{AccelerationStructureFlags as Flags, Blas, BlasTriangleGeometrySizeDescriptor as Size, Tlas};

pub const SWITCHES: [&str; 10] = [
    "--refit-ray-bodies",
    "--no-refit-ray-bodies",
    "--order-ray-structures",
    "--no-order-ray-structures",
    "--rays-in-turn",
    "--no-rays-in-turn",
    "--parallel-ray-builds",
    "--no-parallel-ray-builds",
    "--refit-ray-scene",
    "--no-refit-ray-scene",
];
const FULL_EVERY: u64 = 64;
/// Cars cross several metres in this many frames; their boxes grow by that much at most.
const SCENE_FULL_EVERY: u64 = 8;
/// Scratch buffers the builds of a frame take in turn.
const WAYS: u32 = 16;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--refit-ray-bodies" => true,
        "--no-refit-ray-bodies" => false,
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

/// Fixed for the process: a structure is made to be refitted, or not.
fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(|f| f.get()) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

fn order_requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(true, |on, arg| match arg.as_ref() {
        "--order-ray-structures" => true,
        "--no-order-ray-structures" => false,
        _ => on,
    })
}

/// Builds and ray passes run in order. The lab's `rt_order` changes it between frames.
pub(super) fn ordered() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::lab::toggle_bool("rt_order", *ON.get_or_init(|| order_requested(std::env::args())))
}

fn turns_requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--rays-in-turn" => true,
        "--no-rays-in-turn" => false,
        _ => on,
    })
}

/// Passes that trace run one after the other. The lab's `rays_in_turn` changes it between frames.
fn in_turn() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::lab::toggle_bool("rays_in_turn", *ON.get_or_init(|| turns_requested(std::env::args())))
}

fn parallel_requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--parallel-ray-builds" => true,
        "--no-parallel-ray-builds" => false,
        _ => on,
    })
}

/// How many structures may be built side by side, 0 for one after the other. The lab's `ray_builds`
/// changes it between frames.
fn side_by_side() -> u32 {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| parallel_requested(std::env::args()));
    crate::lab::toggle_u32("ray_builds", if on { WAYS } else { 0 })
}

fn scene_requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--refit-ray-scene" => true,
        "--no-refit-ray-scene" => false,
        _ => on,
    })
}

/// The structure of the instances: how many it was last built or refitted from.
#[derive(Default)]
pub(crate) struct Whole(Mutex<Option<(usize, u64)>>);

impl Whole {
    fn wanted() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| scene_requested(std::env::args()))
    }

    /// The flags the structure is made with: it can be refitted only if it was made for it.
    pub(crate) fn flags(flags: Flags) -> Flags {
        if Self::wanted() || crate::lab::enabled() { flags | Flags::ALLOW_UPDATE } else { flags }
    }

    /// Before `tlas` is recorded with `count` instances. `same`: the static ones are those of the last time.
    pub(crate) fn next(&self, tlas: &mut Tlas, count: usize, same: bool) {
        let refit = self.refits(count, same) && ordered() && crate::lab::toggle_bool("rt_refit_scene", Self::wanted());
        if !refit { self.restart(); }
        // (a mark still unread: the hal builds both in full, and the turns count from here)
        if scene_refit_next(tlas, refit) { self.restart(); }
    }

    /// The last build was, or will be, a full one.
    fn restart(&self) {
        if let Some((_, turn)) = self.0.lock().unwrap().as_mut() {
            *turn = 0;
        }
    }

    /// Whether the structure can take `count` instances by a refit; counts the refits since the last build.
    fn refits(&self, count: usize, same: bool) -> bool {
        let mut last = self.0.lock().unwrap();
        let turn = match *last {
            Some((n, turn)) if same && n == count && turn + 1 < SCENE_FULL_EVERY => turn + 1,
            _ => 0,
        };
        *last = Some((count, turn));
        turn != 0
    }
}

fn scene_refit_next(tlas: &mut Tlas, refit: bool) -> bool {
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: only sets the mark. The structure outlives the guard.
        if let Some(metal) = unsafe { tlas.as_hal::<wgpu_hal::api::Metal>() } {
            return metal.refit_next_build(refit);
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = (tlas, refit);
    false
}

/// Before a frame's first structure build.
pub(crate) fn begin() {
    #[cfg(target_vendor = "apple")]
    {
        wgpu_hal::metal::order_acceleration_structures(ordered());
        wgpu_hal::metal::trace_in_turn(in_turn());
        wgpu_hal::metal::build_side_by_side(side_by_side());
    }
}

/// Everything that decides a body's triangles: which vertices they join and
/// in what order. Two builds from equal values may differ only in positions.
pub(crate) type Mesh = [u32; 8];

/// One slot's structure, built or refitted in place as its body moves.
pub(crate) struct Moving {
    blas: Blas,
    phase: u64,
    built: Mutex<Option<Mesh>>,
}

impl Moving {
    /// `slot` spreads the full builds over the frames. `size` is the most it may hold.
    pub(crate) fn new(device: &wgpu::Device, label: &str, slot: usize, size: Size) -> Self {
        let mut flags = super::local::flags(Flags::PREFER_FAST_BUILD);
        flags.set(Flags::ALLOW_UPDATE, on());
        let update_mode = wgpu::AccelerationStructureUpdateMode::Build;
        let blas = device.create_blas(
            &wgpu::CreateBlasDescriptor { label: Some(label), flags, update_mode },
            wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size] },
        );
        // 29 and 64 share no factor, so 64 slots take 64 different turns
        Self { blas, phase: slot as u64 * 29, built: Mutex::new(None) }
    }

    /// The structure for one build from `mesh`, which the caller must record in
    /// the encoder it is filling. `turn` counts the updates.
    pub(crate) fn next(&self, mesh: Mesh, turn: u64) -> &Blas {
        if on() {
            let kept = self.built.lock().unwrap().replace(mesh) == Some(mesh);
            let due = turn.wrapping_add(self.phase) % FULL_EVERY == 0;
            refit_next(&self.blas, kept && !due && ordered() && crate::lab::toggle_bool("rt_refit", true));
        }
        &self.blas
    }
}

impl Deref for Moving {
    type Target = Blas;
    fn deref(&self) -> &Blas {
        &self.blas
    }
}

pub(super) fn refit_next(blas: &Blas, refit: bool) {
    #[cfg(target_vendor = "apple")]
    {
        let mut blas = blas.clone();
        // SAFETY: only sets the mark. The structure outlives the guard.
        if let Some(metal) = unsafe { blas.as_hal::<wgpu_hal::api::Metal>() } {
            metal.refit_next_build(refit);
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = (blas, refit);
}

/// Structures refitted since the start.
pub(crate) fn refits() -> u64 {
    #[cfg(target_vendor = "apple")]
    return wgpu_hal::metal::acceleration_structure_refits();
    #[cfg(not(target_vendor = "apple"))]
    0
}

pub fn status() -> serde_json::Value {
    serde_json::json!({ "requested": on(), "scene": Whole::wanted(), "refits": refits(), "ordered": ordered(), "in_turn": ordered() && in_turn(), "side_by_side": if ordered() { side_by_side() } else { 0 } })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use glam::Vec3;
    use wgpu::BufferUsages as U;
    use wgpu::util::DeviceExt;

    #[test]
    fn the_last_switch_wins_and_off_is_the_default() {
        let on = |args: &[&str]| requested(args.iter());
        assert!(!on(&[]) && on(&["--refit-ray-bodies"]));
        assert!(!on(&["--refit-ray-bodies", "--no-refit-ray-bodies"]));
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--refit-ray"));
        let order = |args: &[&str]| order_requested(args.iter());
        assert!(order(&[]) && !order(&["--no-order-ray-structures"]));
        assert!(order(&["--no-order-ray-structures", "--order-ray-structures"]));
        let turns = |args: &[&str]| turns_requested(args.iter());
        assert!(!turns(&[]) && turns(&["--rays-in-turn"]) && !turns(&["--rays-in-turn", "--no-rays-in-turn"]));
        let parallel = |args: &[&str]| parallel_requested(args.iter());
        assert!(!parallel(&[]) && parallel(&["--parallel-ray-builds"]));
        assert!(!parallel(&["--parallel-ray-builds", "--no-parallel-ray-builds"]));
        let scene = |args: &[&str]| scene_requested(args.iter());
        assert!(!scene(&[]) && scene(&["--refit-ray-scene"]) && !scene(&["--refit-ray-scene", "--no-refit-ray-scene"]));
    }

    #[test]
    fn the_scene_is_built_in_full_when_its_set_changes_and_every_eighth_time() {
        let whole = Whole::default();
        let turns: Vec<bool> = (0..17).map(|_| whole.refits(5, true)).collect();
        assert_eq!(turns.iter().positions(|r| !r), [0, 8, 16]);
        assert!(whole.refits(5, true) && !whole.refits(6, true) && whole.refits(6, true));
        assert!(!whole.refits(6, false) && whole.refits(6, true));
    }

    /// Two updates in one encoder, or a dropped encoder: the mark is still unread
    /// when the next is set.
    #[cfg(target_vendor = "apple")]
    #[test]
    fn a_mark_over_an_unread_one_builds_in_full_and_starts_the_turns_over() {
        use wgpu_hal::metal::RefitMark;
        let mark = RefitMark::default();
        assert!(!mark.set(true));
        assert!(mark.take() && !mark.take());
        // two marks, then wgpu encodes both builds
        assert!(!mark.set(true));
        assert!(mark.set(true));
        assert!(!mark.take() && !mark.take());
        // a dropped encoder leaves its mark, whatever it was
        for left in [false, true] {
            assert!(!mark.set(left));
            assert!(mark.set(true));
            assert!(!mark.take());
        }
        let whole = Whole::default();
        assert!(!whole.refits(5, true) && whole.refits(5, true) && whole.refits(5, true));
        whole.restart();
        let turns: Vec<bool> = (0..8).map(|_| whole.refits(5, true)).collect();
        assert_eq!(turns.iter().positions(|r| !r), [7]);
    }

    trait Positions { fn positions(self, f: impl Fn(&bool) -> bool) -> Vec<usize>; }
    impl<'a, I: Iterator<Item = &'a bool>> Positions for I {
        fn positions(self, f: impl Fn(&bool) -> bool) -> Vec<usize> {
            self.enumerate().filter(|(_, r)| f(r)).map(|(i, _)| i).collect()
        }
    }

    /// Six hundred copies of two bodies move for thirty steps, some take the other body's shape. The rays
    /// through the structure refitted all along are those through one built from the last step alone.
    #[test]
    fn a_refitted_scene_returns_the_hits_of_a_new_build() {
        let Some(ctx) = super::super::test_context() else { return };
        let _turn = COUNTED.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(target_vendor = "apple")]
        wgpu_hal::metal::order_acceleration_structures(true);
        const N: usize = 600;
        let (d, q) = (&ctx.device, &ctx.queue);
        let index = index();
        let ib = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&index), usage: U::BLAS_INPUT });
        let size = Size {
            vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: (RINGS + 1) * TURNS,
            index_format: Some(wgpu::IndexFormat::Uint32), index_count: Some(index.len() as u32),
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let shapes: Vec<Blas> = (0..2).map(|_| d.create_blas(
            &wgpu::CreateBlasDescriptor { label: None, flags: Flags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build },
            wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
        )).collect();
        let points = [0.0, 0.7].map(|swing| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&body(Vec3::ZERO, swing)), usage: U::BLAS_INPUT,
        }));
        let entries: Vec<_> = (0..2).map(|i| wgpu::BlasBuildEntry {
            blas: &shapes[i],
            geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                size: &size, vertex_buffer: &points[i], first_vertex: 0, vertex_stride: 12, index_buffer: Some(&ib), first_index: Some(0),
                transform_buffer: None, transform_buffer_offset: None,
            }]),
        }).collect();
        let at = |i: usize, step: usize| Vec3::new((i % 30) as f32 * 1.5 + 0.2 * step as f32 * (i % 3) as f32, (i % 7) as f32 * 0.1, (i / 30) as f32 * 1.7);
        let run = |steps: std::ops::Range<usize>, refit: bool| {
            let mut tlas = d.create_tlas(&wgpu::CreateTlasDescriptor {
                label: None, max_instances: N as u32 + 50, flags: Flags::PREFER_FAST_TRACE | Flags::ALLOW_UPDATE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            });
            for step in steps.clone() {
                for i in 0..N {
                    let (p, turn) = (at(i, step), (i + step) as f32 * 0.3);
                    let (s, c) = turn.sin_cos();
                    let place = [c, 0., s, p.x, 0., 1., 0., p.y, -s, 0., c, p.z];
                    tlas[i] = Some(wgpu::TlasInstance::new(&shapes[(i + step / 9) % 2], place, i as u32, 0xff));
                }
                scene_refit_next(&mut tlas, refit && step != steps.start);
                let mut enc = d.create_command_encoder(&Default::default());
                let first = if step == steps.start { &entries[..] } else { &[] };
                enc.build_acceleration_structures(first.iter(), std::iter::once(&tlas));
                q.submit([enc.finish()]);
            }
            let rays: Vec<_> = (0..N).step_by(37).flat_map(|i| rays(at(i, 29))).collect();
            shoot(&ctx, &tlas, &rays)
        };
        let built = run(29..30, false);
        let before = refits();
        let moved = run(0..30, true);
        assert_eq!(refits(), before + 29);
        let hits = built.iter().filter(|h| h[0] != u32::MAX).count();
        let other = built.iter().zip(&moved).filter(|(a, b)| a != b).count();
        println!("{other} of {} rays differ, {hits} hits", built.len());
        assert!(hits > built.len() / 2 && other <= 2, "{other} of {} differ, {hits} hits", built.len());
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

    /// The refit count is the whole process's, so the tests that read it take turns.
    static COUNTED: Mutex<()> = Mutex::new(());

    const RINGS: u32 = 64;
    const TURNS: u32 = 96;

    /// A body with two legs that swing by `swing`, its feet at `at`.
    fn body(at: Vec3, swing: f32) -> Vec<[f32; 3]> {
        let mut points = vec![];
        for r in 0..=RINGS {
            for t in 0..TURNS {
                let (a, b) = (r as f32 / RINGS as f32 * std::f32::consts::PI, t as f32 / TURNS as f32 * std::f32::consts::TAU);
                let bump = 1. + 0.05 * (9. * a).sin() * (7. * b).cos();
                let mut p = Vec3::new(a.sin() * b.cos() * 0.4, a.cos() * 0.9, a.sin() * b.sin() * 0.3) * bump;
                if p.y < 0. {
                    let (s, c) = (swing * p.x.signum() * (-p.y / 0.2).min(1.)).sin_cos();
                    p = Vec3::new(p.x, p.y * c - p.z * s, p.y * s + p.z * c);
                }
                points.push((at + Vec3::Y * 0.9 + p).to_array());
            }
        }
        points
    }

    fn index() -> Vec<u32> {
        let mut index = vec![];
        for r in 0..RINGS {
            for t in 0..TURNS {
                let (a, b) = (r * TURNS + t, r * TURNS + (t + 1) % TURNS);
                index.extend([a, b, a + TURNS, b, b + TURNS, a + TURNS]);
            }
        }
        index
    }

    fn rays(at: Vec3) -> Vec<[f32; 8]> {
        (0..8192).map(|i| {
            let k = i as f32;
            let center = at + Vec3::Y * 0.9;
            let from = center + Vec3::new((k * 0.317).sin() * 4., (k * 0.091).cos() * 2., (k * 0.713).cos() * 4.);
            let to = center + Vec3::new((k * 1.31).sin() * 0.5, (k * 0.77).cos(), (k * 2.17).sin() * 0.6);
            let v = (to - from).normalize();
            [from.x, from.y, from.z, 0., v.x, v.y, v.z, 0.]
        }).collect()
    }

    /// Build the poses one after the other in one slot, a submission each, and
    /// trace the last one.
    fn trace(ctx: &crate::GpuContext, poses: &[(Vec3, f32)], turn: u64) -> Vec<[u32; 4]> {
        let (d, q) = (&ctx.device, &ctx.queue);
        let upload = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
        let index = index();
        let ib = upload(bytemuck::cast_slice(&index), U::BLAS_INPUT);
        let size = Size {
            vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: (RINGS + 1) * TURNS,
            index_format: Some(wgpu::IndexFormat::Uint32), index_count: Some(index.len() as u32),
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        // a slot holds more than its body, as the game's do
        let room = Size { vertex_count: size.vertex_count + 500, index_count: Some(index.len() as u32 + 900), ..size.clone() };
        let slot = Moving::new(d, "test body", 0, room);
        let mut tlas = d.create_tlas(&wgpu::CreateTlasDescriptor {
            label: None, max_instances: 1, flags: Flags::PREFER_FAST_BUILD, update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let rows = super::super::local::Rows::new(d);
        for (i, &(at, swing)) in poses.iter().enumerate() {
            let vb = upload(bytemuck::cast_slice(&body(at, swing)), U::BLAS_INPUT);
            let origin = super::super::local::origin(at);
            tlas[0] = Some(wgpu::TlasInstance::new(&slot, super::super::local::moved(origin), 0, 0xff));
            let mut batch = rows.begin();
            let (transform_buffer, transform_buffer_offset) = batch.add(origin);
            batch.upload(q);
            let entry = wgpu::BlasBuildEntry {
                blas: slot.next([size.vertex_count, index.len() as u32, 0, 0, 0, 0, 0, 0], turn + i as u64),
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                    size: &size, vertex_buffer: &vb, first_vertex: 0, vertex_stride: 12, index_buffer: Some(&ib), first_index: Some(0),
                    transform_buffer, transform_buffer_offset,
                }]),
            };
            let mut enc = d.create_command_encoder(&Default::default());
            enc.build_acceleration_structures(std::iter::once(&entry), std::iter::once(&tlas));
            q.submit([enc.finish()]);
        }
        shoot(ctx, &tlas, &rays(poses.last().unwrap().0))
    }

    /// What each ray meets.
    pub(in super::super) fn shoot(ctx: &crate::GpuContext, tlas: &wgpu::Tlas, rays: &[[f32; 8]]) -> Vec<[u32; 4]> {
        let (d, q) = (&ctx.device, &ctx.queue);
        let upload = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
        let rb = upload(bytemuck::cast_slice(rays), U::STORAGE);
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

    /// A walk of forty steps, then the same rays through the refitted
    /// structure and through one built from the last pose alone.
    #[test]
    fn a_refitted_body_returns_the_hits_of_a_new_build() {
        let Some(ctx) = super::super::test_context() else { return };
        let _turn = COUNTED.lock().unwrap_or_else(|e| e.into_inner());
        let walk: Vec<(Vec3, f32)> = (0..40).map(|i| {
            let k = i as f32;
            (Vec3::new(1412.3 + 0.07 * k, 13.4 + 0.002 * k, -1017.2 - 0.11 * k), 0.6 * (k * 0.35).sin())
        }).collect();
        for around in [false, true] {
            super::super::local::with(around, || {
                let built = with(false, || trace(&ctx, &walk[39..], 1));
                let before = refits();
                let whole = with(true, || trace(&ctx, &walk[39..], 1));
                assert_eq!(refits(), before, "a new slot is built in full");
                let moved = with(true, || trace(&ctx, &walk, 1));
                assert!(refits() >= before + 39, "{} refits", refits() - before);
                let hits = built.iter().filter(|h| h[0] != u32::MAX).count();
                assert!(hits > 2000 && hits < built.len(), "{hits} hits");
                for (name, got) in [("refit allowed", &whole), ("refitted", &moved)] {
                    let (mut other, mut worst) = (0, 0f32);
                    for (a, b) in built.iter().zip(got) {
                        if a[0] != b[0] {
                            other += 1;
                        } else {
                            worst = worst.max((f32::from_bits(a[1]) - f32::from_bits(b[1])).abs());
                        }
                    }
                    let equal = built.iter().zip(got).filter(|(a, b)| a == b).count();
                    println!("local {around}, {name}: {equal} of {} rays bit-equal, {other} on another triangle, distance off by at most {worst:e}", built.len());
                    // a ray through a shared edge may name either triangle
                    assert!(other <= 2 && worst < 2e-5, "{name}: {other} on another triangle, {worst} m");
                }
            });
        }
    }

    const CROWD: usize = 24;

    /// `CROWD` bodies walk `steps` poses, all of a step in one call and submission. The hits on
    /// every body after the last one, and the milliseconds from the first submission to the last's end.
    fn crowd(ctx: &crate::GpuContext, ways: u32, steps: usize) -> (Vec<[u32; 4]>, f64) {
        #[cfg(target_vendor = "apple")]
        wgpu_hal::metal::build_side_by_side(ways);
        let (d, q) = (&ctx.device, &ctx.queue);
        let upload = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage });
        let index = index();
        let ib = upload(bytemuck::cast_slice(&index), U::BLAS_INPUT);
        let size = Size {
            vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: (RINGS + 1) * TURNS,
            index_format: Some(wgpu::IndexFormat::Uint32), index_count: Some(index.len() as u32),
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        // slot 0 is due for a full build when the turn is a multiple of 64
        let slots: Vec<Moving> = (0..CROWD).map(|slot| Moving::new(d, "test body", slot, size.clone())).collect();
        let mut tlas = d.create_tlas(&wgpu::CreateTlasDescriptor {
            label: None, max_instances: CROWD as u32, flags: Flags::PREFER_FAST_BUILD, update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let at = |slot: usize, step: usize| Vec3::new((slot % 6) as f32 * 1.7 + 0.03 * step as f32, 0., (slot / 6) as f32 * 1.9 - 0.02 * step as f32);
        let swing = |slot: usize, step: usize| 0.6 * (step as f32 * 0.35 + slot as f32).sin();
        let rows = super::super::local::Rows::new(d);
        let poses: Vec<Vec<wgpu::Buffer>> = (0..steps).map(|step| {
            (0..CROWD).map(|slot| upload(bytemuck::cast_slice(&body(at(slot, step), swing(slot, step))), U::BLAS_INPUT)).collect()
        }).collect();
        q.submit([]);
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let start = std::time::Instant::now();
        for (step, pose) in poses.iter().enumerate() {
            let mut batch = rows.begin();
            let places: Vec<_> = (0..CROWD).map(|slot| {
                let origin = super::super::local::origin(at(slot, step));
                tlas[slot] = Some(wgpu::TlasInstance::new(&slots[slot], super::super::local::moved(origin), slot as u32, 0xff));
                batch.add(origin)
            }).collect();
            batch.upload(q);
            let entries: Vec<_> = (0..CROWD).map(|slot| wgpu::BlasBuildEntry {
                blas: slots[slot].next([size.vertex_count, index.len() as u32, 0, 0, 0, 0, 0, 0], 1 + step as u64),
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                    size: &size, vertex_buffer: &pose[slot], first_vertex: 0, vertex_stride: 12, index_buffer: Some(&ib), first_index: Some(0),
                    transform_buffer: places[slot].0, transform_buffer_offset: places[slot].1,
                }]),
            }).collect();
            let mut enc = d.create_command_encoder(&Default::default());
            enc.build_acceleration_structures(entries.iter(), std::iter::once(&tlas));
            q.submit([enc.finish()]);
        }
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let took = start.elapsed().as_secs_f64() * 1e3;
        let rays: Vec<_> = (0..CROWD).flat_map(|slot| rays(at(slot, steps - 1))).collect();
        (shoot(ctx, &tlas, &rays), took)
    }

    /// Bodies built side by side give the hits of bodies built one after the other, bit for bit.
    #[test]
    #[cfg(target_vendor = "apple")]
    fn bodies_built_side_by_side_return_the_same_hits() {
        let Some(ctx) = super::super::test_context() else { return };
        let _turn = COUNTED.lock().unwrap_or_else(|e| e.into_inner());
        with(true, || {
            wgpu_hal::metal::order_acceleration_structures(true);
            let (serial, _) = crowd(&ctx, 0, 30);
            let hits = serial.iter().filter(|h| h[0] != u32::MAX).count();
            assert!(hits > 2000 * CROWD && hits < serial.len(), "{hits} hits");
            for ways in [2, 16, 32, 0] {
                let (got, took) = crowd(&ctx, ways, 30);
                let other = serial.iter().zip(&got).filter(|(a, b)| a != b).count();
                println!("{ways} at a time: {other} of {} rays differ, {:.3} ms a step of {CROWD} bodies", serial.len(), took / 30.);
                assert_eq!(other, 0, "{ways} at a time");
            }
            wgpu_hal::metal::build_side_by_side(0);
        });
    }

    /// The first build, another mesh and the slot's own turn are full builds.
    #[test]
    fn a_new_mesh_and_the_slots_turn_are_built_in_full() {
        let Some(ctx) = super::super::test_context() else { return };
        let _turn = COUNTED.lock().unwrap_or_else(|e| e.into_inner());
        with(true, || {
            let before = refits();
            // slot 0 is due when the turn is a multiple of 64
            let poses = vec![(Vec3::ZERO, 0.1); 3];
            trace(&ctx, &poses, FULL_EVERY - 1);
            assert_eq!(refits() - before, 1, "only the third is a refit");
        });
        let turns: std::collections::HashSet<u64> = (0..FULL_EVERY).map(|slot| slot * 29 % FULL_EVERY).collect();
        assert_eq!(turns.len(), FULL_EVERY as usize);
    }
}
