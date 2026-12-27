//! (`--far-car-lights`, opt-in) Moving cars in the far city by dusk and night:
//! past the range where the simulated cars draw their own lamps, every road's
//! lanes carry headlamps and tail lamps along their real line (two sprites a
//! car, moved by the world clock in the vertex shader, no per-frame CPU work
//! past one small uniform). How many cars a lane holds follows its class and
//! the hour: flow / speed cars a metre. `--car-light-trails` draws each lamp
//! drawn out over an open shutter (`TRAIL_S`), as a long exposure records it.

use bytemuck::{Pod, Zeroable};
use std::sync::OnceLock;
use wgpu::util::DeviceExt;

pub const SWITCHES: [&str; 4] = ["--far-car-lights", "--no-far-car-lights", "--car-light-trails", "--no-car-light-trails"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// The last of `--<name>` / `--no-<name>` on the command line (false: neither).
fn switched(name: &str) -> bool {
    let (on, off) = (format!("--{name}"), format!("--no-{name}"));
    std::env::args().rev().find(|a| *a == on || *a == off).is_some_and(|a| a == on)
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switched("far-car-lights"))
}

fn trails() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switched("car-light-trails"))
}

/// The shutter a trail stands for, s.
pub const TRAIL_S: f32 = 2.5;
/// Cars closer than this are the simulation's to draw; full from `FULL_M`.
pub const NEAR_M: f32 = 260.0;
pub const FULL_M: f32 = 420.0;
const RADIUS_PX: f32 = 1.3;
/// The road points of a lane lie no farther apart than this, metres.
const POINT_STEP_M: f64 = 10.0;

/// The traffic in an hour as a share of the peak hour's, by the hour of day.
/// A model curve of a city's weekday (two commute peaks, a night trough).
pub const HOUR_SHARE: [f32; 24] = [
    0.15, 0.08, 0.06, 0.06, 0.10, 0.28, 0.60, 0.95, 1.00, 0.80, 0.70, 0.70, 0.72, 0.72, 0.78, 0.90, 1.00, 1.00, 0.90, 0.70, 0.50, 0.40, 0.30, 0.22,
];

pub fn hour_share(hour: f64) -> f32 {
    let h = (hour - 0.5).rem_euclid(24.0);
    let (k, t) = (h as usize % 24, h.fract() as f32);
    HOUR_SHARE[k] + (HOUR_SHARE[(k + 1) % 24] - HOUR_SHARE[k]) * t
}

/// One lane of a road, its points in the direction of travel.
pub struct FarLane {
    pub points: Vec<[f64; 3]>,
    pub speed_mps: f32,
    /// Vehicles an hour past a point of this lane in the peak hour.
    pub peak_vph: f32,
    /// Whether it runs on a bridge, ramp or viaduct deck: its lamps are hidden from below.
    pub deck: bool,
}

/// Whether `p` lies within `reach_m` in plan of any of `lines`' segments: a mapped road
/// over a bridge that is drawn from its own deck (its lanes would run twice, at another height).
pub fn along_any(p: [f64; 2], lines: &[FarLane], reach_m: f64) -> bool {
    lines.iter().any(|l| {
        l.points.windows(2).any(|s| {
            let (a, b) = (s[0], s[1]);
            let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
            let t = (((p[0] - a[0]) * dx + (p[1] - a[2]) * dz) / (dx * dx + dz * dz).max(1e-9)).clamp(0.0, 1.0);
            (p[0] - a[0] - dx * t).hypot(p[1] - a[2] - dz * t) < reach_m
        })
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FarCar {
    /// First road point, points, metres along at clock 0, speed.
    pub a: [f32; 4],
    /// Lane length, hour share below which it is out, halogen, free.
    pub b: [f32; 4],
}

fn hash(a: u64, b: u64) -> f32 {
    let mut x = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((x ^ (x >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

/// How far the carried line may stand off the lane's own in height, metres.
const CHORD_M: f64 = 0.4;

/// Evenly spaced points along a polyline (ends kept), and its length. The shader carries a
/// car straight between them, so they close up (to a quarter of `POINT_STEP_M`) where the
/// lane bends over a crest or a ramp's foot and a longer chord would leave the road.
pub(crate) fn resample(p: &[[f64; 3]]) -> (Vec<[f64; 3]>, f64) {
    let mut cum = vec![0.0];
    for w in p.windows(2) {
        cum.push(cum.last().unwrap() + (w[1][0] - w[0][0]).hypot(w[1][2] - w[0][2]));
    }
    let len = *cum.last().unwrap();
    let even = |step: f64| -> Vec<[f64; 3]> {
        let n = (len / step).ceil().max(1.0) as usize + 1;
        (0..n)
            .map(|i| {
                let s = len * i as f64 / (n - 1) as f64;
                let k = cum.partition_point(|c| *c < s).clamp(1, p.len() - 1);
                let t = ((s - cum[k - 1]) / (cum[k] - cum[k - 1]).max(1e-9)).clamp(0.0, 1.0);
                std::array::from_fn(|c| p[k - 1][c] + (p[k][c] - p[k - 1][c]) * t)
            })
            .collect()
    };
    let close = |q: &[[f64; 3]]| {
        p.iter().zip(&cum).all(|(v, s)| {
            let u = s / len.max(1e-9) * (q.len() - 1) as f64;
            let k = (u as usize).min(q.len() - 2);
            (q[k][1] + (q[k + 1][1] - q[k][1]) * (u - k as f64) - v[1]).abs() <= CHORD_M
        })
    };
    let mut step = POINT_STEP_M;
    loop {
        let q = even(step);
        if step <= POINT_STEP_M / 4.0 || close(&q) {
            return (q, len);
        }
        step /= 2.0;
    }
}

/// The points and cars of `lanes`. A lane holds its peak's cars (length x
/// flow / speed, the fraction drawn), unevenly spaced; each car is out below a
/// share of the peak of its own, so an hour of share q shows q of them.
pub fn build(lanes: &[FarLane]) -> (Vec<[f32; 4]>, Vec<FarCar>) {
    let (mut points, mut cars) = (vec![], vec![]);
    for (l, lane) in lanes.iter().enumerate() {
        if lane.points.len() < 2 || !(lane.speed_mps > 0.1) {
            continue;
        }
        let (p, len) = resample(&lane.points);
        if len < 8.0 {
            continue;
        }
        let expect = len as f32 * lane.peak_vph / 3600.0 / lane.speed_mps;
        let n = expect as u32 + u32::from(hash(l as u64, 0) < expect.fract());
        if n == 0 {
            continue;
        }
        let first = points.len();
        points.extend(p.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32, 0.0]));
        let len = len as f32;
        for c in 0..n {
            let at = (c as f32 + 0.9 * hash(l as u64, u64::from(c) * 4 + 1)) / n as f32 * len;
            cars.push(FarCar {
                a: [first as f32, p.len() as f32, at, lane.speed_mps],
                b: [len, hash(l as u64, u64::from(c) * 4 + 2), f32::from(hash(l as u64, u64::from(c) * 4 + 3) < 0.35), f32::from(u8::from(lane.deck))],
            });
        }
    }
    (points, cars)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    range: [f32; 4],
    px: [f32; 4],
}

fn pipeline(d: &wgpu::Device, draw_bgl: &wgpu::BindGroupLayout, main_bgl: &wgpu::BindGroupLayout, bgl: &wgpu::BindGroupLayout, sample_count: u32, debug_ids: bool) -> wgpu::RenderPipeline {
    let source = format!("{}\n{}", crate::look::city_shader_source_far(), crate::wgsl!("far_cars.wgsl"));
    let module = crate::pipeline_threads::module(d, Some("far_cars.wgsl"), &source);
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("far-cars-layout"), bind_group_layouts: &[Some(draw_bgl), Some(main_bgl), Some(bgl)], immediate_size: 0 });
    let add = wgpu::BlendState {
        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
    };
    let color = wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: Some(add), write_mask: wgpu::ColorWrites::ALL };
    let ids = wgpu::ColorTargetState { format: crate::IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::empty() };
    let targets_ids = [Some(color.clone()), Some(ids)];
    let targets = [Some(color)];
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("far-cars"),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("far_car_vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("far_car_fs"), compilation_options: Default::default(), targets: if debug_ids { &targets_ids } else { &targets } }),
        multiview_mask: None,
        cache: None,
    })
}

pub struct FarCars {
    pipeline: wgpu::RenderPipeline,
    bg: wgpu::BindGroup,
    params: wgpu::Buffer,
    pub count: u32,
    pub bytes: u64,
}

impl FarCars {
    pub(crate) fn new(d: &wgpu::Device, draw_bgl: &wgpu::BindGroupLayout, main_bgl: &wgpu::BindGroupLayout, sample_count: u32, debug_ids: bool, lanes: &[FarLane]) -> Self {
        let (mut points, mut cars) = build(lanes);
        let count = cars.len() as u32;
        if points.is_empty() {
            points.push([0.0; 4]);
            cars.push(FarCar::zeroed());
        }
        let storage = |label, data: &[u8]| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage: wgpu::BufferUsages::STORAGE });
        let pb = storage("far-car-points", bytemuck::cast_slice(&points));
        let cb = storage("far-cars", bytemuck::cast_slice(&cars));
        let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("far-car-params"), size: std::mem::size_of::<Params>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::VERTEX, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("far-cars-bgl"), entries: &[entry(0, read), entry(1, read), entry(2, wgpu::BufferBindingType::Uniform)] });
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("far-cars-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cb.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
            ],
        });
        let pipeline = pipeline(d, draw_bgl, main_bgl, &bgl, sample_count, debug_ids);
        let bytes = (points.len() * 16 + cars.len() * std::mem::size_of::<FarCar>()) as u64;
        Self { pipeline, bg, params, count, bytes }
    }

    /// The frame's pixel scale, the world clock (s) and the hour of day.
    pub(crate) fn update(&self, queue: &wgpu::Queue, fov_y_deg: f32, height: u32, clock_s: f64, hour: f64) {
        let px = 2.0 * (fov_y_deg.to_radians() * 0.5).tan() / height.max(1) as f32;
        // (the resident lab) `far_car_gain`, per cent.
        let gain = crate::lab::toggle_u32("far_car_gain", 100) as f32 / 100.0;
        let trail = if trails() { TRAIL_S } else { 0.0 };
        // the clock kept small enough for f32 (a lane repeats anyway).
        let clock = clock_s.rem_euclid(3600.0) as f32;
        let p = Params { range: [NEAR_M, FULL_M, RADIUS_PX, clock], px: [px, hour_share(hour), trail, gain] };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
    }

    /// After the far lamps, in the same pass (groups 0 and 1 bound).
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(2, &self.bg, &[]);
        pass.draw(0..6, 0..self.count * 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deck's lanes mark their cars (hidden from below), and a mapped road along them is left out.
    #[test]
    fn far_cars_on_a_deck_are_marked_and_the_mapped_road_over_it_is_left_out() {
        let mut deck = lane(400.0, 3600.0, 10.0);
        deck.deck = true;
        let (_, cars) = build(std::slice::from_ref(&deck));
        assert!(!cars.is_empty() && cars.iter().all(|c| c.b[3] == 1.0));
        assert!(build(&[lane(400.0, 3600.0, 10.0)]).1.iter().all(|c| c.b[3] == 0.0));
        let decks = [deck];
        assert!(along_any([200.0, 12.0], &decks, 30.0), "on the bridge");
        assert!(!along_any([200.0, 80.0], &decks, 30.0) && !along_any([600.0, 0.0], &decks, 30.0));
    }

    fn lane(len: f64, vph: f32, speed: f32) -> FarLane {
        FarLane { points: vec![[0.0, 5.0, 0.0], [len, 5.0, 0.0]], speed_mps: speed, peak_vph: vph, deck: false }
    }

    /// A lane holds flow / speed cars a metre, more at the commute than at
    /// night, moving at the lane's speed, unevenly spaced.
    #[test]
    fn far_car_lanes_hold_the_flow_and_are_uneven() {
        let lanes: Vec<FarLane> = (0..200).map(|_| lane(1000.0, 900.0, 10.0)).collect();
        let (points, cars) = build(&lanes);
        let per_km = cars.len() as f32 / 200.0;
        assert!((per_km - 25.0).abs() < 0.2, "900 veh/h at 10 m/s is 25 a km: {per_km}");
        let out = |q: f32| cars.iter().filter(|c| c.b[1] < q).count() as f32 / cars.len() as f32;
        assert!((out(hour_share(3.5)) - 0.06).abs() < 0.02);
        assert!(hour_share(17.5) > 0.95 && hour_share(3.5) < 0.1);
        let one: Vec<f32> = cars.iter().take(25).map(|c| c.a[2]).collect();
        let gaps: Vec<f32> = one.windows(2).map(|w| w[1] - w[0]).collect();
        let mean = gaps.iter().sum::<f32>() / gaps.len() as f32;
        let spread = (gaps.iter().map(|g| (g - mean).powi(2)).sum::<f32>() / gaps.len() as f32).sqrt();
        assert!(spread > 0.25 * mean && gaps.iter().all(|g| *g > 0.0), "gaps {mean} +- {spread}");
        assert!(cars.iter().all(|c| c.a[3] == 10.0 && c.a[2] >= 0.0 && c.a[2] <= c.b[0]));
        assert!(points.windows(2).take(40).all(|w| (w[1][0] - w[0][0]).abs() <= POINT_STEP_M as f32 + 0.01));
    }

    /// The shader compiles with the city's far source.
    #[test]
    fn far_car_shader_is_valid() {
        let src = format!("{}\n{}", crate::look::city_shader_source_far(), crate::wgsl!("far_cars.wgsl"));
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
    }
}
