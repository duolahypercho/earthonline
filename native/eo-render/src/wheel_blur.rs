//! `--wheel-blur` (on in play; `--no-wheel-blur`): turning wheels smear along their own path in
//! the motion blur.
//!
//! The blur (motion_blur.rs) smears each pixel along one straight line, 20 pixels at most. A
//! wheel at 30 m/s turns some 86 degrees in a sixtieth of a second, so its spokes stayed sharp or
//! smeared sideways. With the switch the blur knows the turning wheels in view, each a disc with
//! its tyre's radius and width (measured on the car's mesh), and gathers along the arc its points
//! run while the shutter is open, with the car's own travel (wheel_blur.wgsl). The body in front
//! of a wheel, the road under it and the ground beside it keep the blur they had. The shutter is the blur's.
//!
//! It works on any vehicle model with wheel pivots, wherever it drives; it adds no pass and no
//! texture. Every change to motion_blur.wgsl is spliced in here, so without the switch the text
//! is unchanged. In the shared engine, launched with the switch, a job's side can set
//! `wheel_blur` (0: the picture without it).
//!
//! Not covered: bicycles, trains, and shadows or lamp light on a wheel, which smear with it.

use crate::camera::Camera;
use bytemuck::{Pod, Zeroable};
use eo_agents::library::Library;
use eo_agents::{CLASS_VEHICLE, GpuAgent, NO_MESH};
use glam::{Quat, Vec3};
use std::sync::Mutex;

pub const SWITCHES: [&str; 2] = ["--wheel-blur", "--no-wheel-blur"];
/// `--no-wheel-disc`: fast wheels smear over the camera's shutter alone, as before.
pub const DISC_SWITCHES: [&str; 2] = ["--wheel-disc", "--no-wheel-disc"];

fn disc() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| disc_in(crate::rt_gi::process_args()));
    crate::lab::toggle_bool("wheel_disc", *ON)
}

pub fn disc_in(args: &[String]) -> bool {
    crate::facade::given_switch(args, DISC_SWITCHES[0], DISC_SWITCHES[1]).unwrap_or(true)
}

/// The most wheels a frame; the largest in the picture win.
pub const MAX: usize = 48;
/// Slower than this (m/s) a wheel is left to the plain blur, as is one this small (pixels of radius).
const SLOWEST: f32 = 0.3;
const SMALLEST_PX: f32 = 3.0;

pub fn launched_in(args: &[String], play: bool) -> bool {
    crate::facade::given_switch(args, SWITCHES[0], SWITCHES[1]).unwrap_or(play)
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the switch is on: what the blur's shader is built for.
pub fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() { return on; }
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| launched_in(crate::rt_gi::process_args(), crate::facade::play_default()));
    *ON
}

/// (tests) `body` with the switch on or off.
#[cfg(test)]
pub(crate) fn with_enabled<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) { FORCED.set(self.0); }
    }
    let _restore = Restore(FORCED.replace(Some(on)));
    body()
}

const STORE: &str = "        textureStore(mb_vel_px_out, p, vec4<u32>(pack2x16float(v_px), 0u, 0u, 0u));\n";
const STORE_NEW: &str = "        var wb_bits = pack2x16float(v_px);
        if (wb.head.x > 0u && skyu.taa.y >= 0.5) {
            // the last bit of the speed's y says whether a turning wheel is here
            wb_bits = wb_bits & ~WB_FLAG;
            let hit = wb_find(vec2<f32>(p) + 0.5, mb_view_depth(p));
            if (hit.wheel >= 0 && !wb_road(p, hit.wheel)) {
                v_px = wb_hub_px(hit.wheel);
                wb_bits = pack2x16float(v_px) | WB_FLAG;
            }
        }
        textureStore(mb_vel_px_out, p, vec4<u32>(wb_bits, 0u, 0u, 0u));\n";
const EARLY_OUT: &str = "    // Fast lossless early-out when tile is static (< 0.5 px motion).\n";
const GATHER: &str = "    if (wb.head.x > 0u) {
        let wb_here = textureLoad(mb_vel_px_in, p, 0).r;
        if ((wb_here & WB_FLAG) != 0u) {
            textureStore(mb_out, p, vec4<f32>(wb_gather(p, max(src_px.rgb, vec3<f32>(0.0)), unpack2x16float(wb_here)), src_px.a));
            return;
        }
    }\n";

/// The blur's source with the wheels in it.
pub(crate) fn source(blur: String) -> String {
    if !enabled() { return blur; }
    assert_eq!(blur.matches(STORE).count(), 1, "the blur's speed store");
    assert_eq!(blur.matches(EARLY_OUT).count(), 1, "the blur's early out");
    let mut out = blur.replacen(STORE, STORE_NEW, 1).replacen(EARLY_OUT, &format!("{GATHER}{EARLY_OUT}"), 1);
    out.push_str(crate::wgsl!("wheel_blur.wgsl"));
    out
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Wheel {
    pub hub: [f32; 4],
    pub axle: [f32; 4],
    pub pace: [f32; 4],
    pub rect: [f32; 4],
    /// The still caliper behind the spokes: x the middle of its arc (rad from the car's
    /// forward toward up), y half the arc (0: none), z and w its inner and outer radius (m).
    pub cal: [f32; 4],
    /// x +1 or -1: the side of the car the wheel is on (+1 left); y how far out along that
    /// side from the hub the caliper reaches (m).
    pub cal_at: [f32; 4],
}

/// `WbWheels` of wheel_blur.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Wheels {
    pub head: [u32; 4],
    pub ahead: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub list: [Wheel; MAX],
}

impl Default for Wheels {
    fn default() -> Self { Self::zeroed() }
}

/// One wheel of a model: its hub in the body's space, and the tyre's radius and half its width.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Disc {
    hub: [f32; 3],
    radius: f32,
    half: f32,
    /// The caliper's arc, radii and outer face (`Wheel::cal`, `cal_at`); half 0: none.
    cal: [f32; 4],
    face: f32,
}

/// The arc the still parts named as calipers cover, from their corners about the hub:
/// `(y, z)` each. `None` with none.
fn arc(corners: &[[f32; 2]]) -> Option<[f32; 4]> {
    let first = corners.first()?;
    let (sy, sz) = corners.iter().fold((0.0, 0.0), |(a, b), c| (a + c[0], b + c[1]));
    let middle = if sy.hypot(sz) > 1e-6 { sy.atan2(sz) } else { first[0].atan2(first[1]) };
    let turn = std::f32::consts::TAU;
    let (mut r_in, mut r_out) = (f32::MAX, 0.0f32);
    let (mut low, mut high) = (0.0f32, 0.0f32);
    for c in corners {
        let off = (c[0].atan2(c[1]) - middle + 1.5 * turn) % turn - 0.5 * turn;
        (low, high) = (low.min(off), high.max(off));
        let r = c[0].hypot(c[1]);
        (r_in, r_out) = (r_in.min(r), r_out.max(r));
    }
    // the middle of the arc itself, not of where its corners crowd
    Some([(middle + 0.5 * (low + high) + 1.5 * turn) % turn - 0.5 * turn, 0.5 * (high - low), r_in, r_out])
}

/// The four wheels of each vehicle model, measured on the parts that turn (`Wheel_XX_Spin`,
/// parts 1 to 4) of its finest mesh; a body without them has none.
fn discs(lib: &Library) -> Vec<Option<[Disc; 4]>> {
    lib.models
        .iter()
        .map(|m| {
            if m.class != CLASS_VEHICLE || m.skeleton != 0 || m.wheel_radius <= 0.0 { return None; }
            let mesh = lib.meshes.get(*m.meshes.iter().find(|&&i| i != NO_MESH)? as usize)?;
            let mut out: [Disc; 4] = std::array::from_fn(|i| Disc { hub: [m.wheel[i][0], m.wheel[i][1], m.wheel[i][2]], ..Disc::default() });
            let mut still: [Vec<[f32; 2]>; 4] = Default::default();
            for &i in lib.indices.get(mesh.first_index as usize..(mesh.first_index + mesh.index_count) as usize)? {
                let v = lib.vertices.get((i as i64 + i64::from(mesh.base_vertex)) as usize)?;
                let part = (v.tag >> 16) & 255;
                if part == 0 && lib.materials.get((v.tag & 0xffff) as usize).and_then(eo_agents::automotive::slot_of).is_some_and(|s| eo_agents::automotive::SLOTS[s].0 == "VehicleCaliper") {
                    // the wheel it stands in: the nearest hub
                    let gap = |k: &usize| Vec3::from(v.pos).distance_squared(Vec3::from(out[*k].hub));
                    let k = (0..4).min_by(|a, b| gap(a).total_cmp(&gap(b))).unwrap_or(0);
                    let hub = out[k].hub;
                    still[k].push([v.pos[1] - hub[1], v.pos[2] - hub[2]]);
                    let outward = (v.pos[0] - hub[0]) * if hub[0] >= 0.0 { 1.0 } else { -1.0 };
                    out[k].face = if still[k].len() == 1 { outward } else { out[k].face.max(outward) };
                    continue;
                }
                if !(1..=4).contains(&part) { continue; }
                let d = &mut out[part as usize - 1];
                let q = [v.pos[0] - d.hub[0], v.pos[1] - d.hub[1], v.pos[2] - d.hub[2]];
                d.radius = d.radius.max(q[1].hypot(q[2]));
                d.half = d.half.max(q[0].abs());
            }
            for (d, c) in out.iter_mut().zip(&still) {
                d.cal = arc(c).unwrap_or_default();
            }
            out.iter().any(|d| d.radius > 0.1).then_some(out)
        })
        .collect()
}

/// The wheels that turn this frame: the models' discs, and the moving cars of the frame's list.
pub struct Turning {
    discs: Vec<Option<[Disc; 4]>>,
    moving: Mutex<Vec<GpuAgent>>,
}

impl Turning {
    pub fn new(lib: &Library) -> Self {
        let discs = discs(lib);
        eprintln!("wheel-blur: {} vehicle models with turning wheels", discs.iter().flatten().count());
        Self { discs, moving: Mutex::default() }
    }

    /// The frame's cars, as they are drawn.
    pub fn see(&self, agents: &[GpuAgent]) {
        let mut g = self.moving.lock().unwrap();
        g.clear();
        g.extend(agents.iter().filter(|a| a.speed.abs() > SLOWEST && self.discs.get(a.model as usize).is_some_and(Option::is_some)));
    }

    /// The wheels in view, the largest first; none while a job's side leaves them out.
    pub fn wheels(&self, cam: &Camera, size: (u32, u32)) -> Wheels {
        if !crate::lab::toggle_bool("wheel_blur", true) { return Wheels::default(); }
        let mut out = in_view(&self.discs, &self.moving.lock().unwrap(), cam, size);
        out.head[1] = u32::from(disc());
        out
    }
}

fn in_view(discs: &[Option<[Disc; 4]>], cars: &[GpuAgent], cam: &Camera, size: (u32, u32)) -> Wheels {
    let (w, h) = (size.0 as f32, size.1 as f32);
    let tan = (cam.fov_y_deg.to_radians() * 0.5).tan();
    let ahead = cam.forward().normalize();
    let (right, up) = (cam.right().normalize(), cam.right().cross(ahead).normalize());
    let (sx, sy) = (tan * cam.aspect, tan);
    let focal = 0.5 * h / tan;
    let mut found: Vec<(f32, Wheel)> = vec![];
    for a in cars {
        let Some(Some(discs)) = discs.get(a.model as usize) else { continue };
        let rot = Quat::from_array(a.rot);
        let pos = Vec3::from(a.pos) - cam.eye;
        let velocity = rot * Vec3::Z * a.speed;
        for (i, d) in discs.iter().enumerate() {
            let (radius, half) = (d.radius * a.scale, d.half * a.scale);
            if radius <= 0.1 { continue; }
            let hub = pos + rot * (Vec3::from(d.hub) * a.scale);
            let deep = hub.dot(ahead);
            let reach = radius.hypot(half) * 1.05;
            if deep + reach < cam.near.max(0.05) || radius * focal < SMALLEST_PX * deep { continue; }
            let rect = if deep < reach + 0.1 {
                [0.0, 0.0, w, h]
            } else {
                let x = (hub.dot(right) / (sx * deep) * 0.5 + 0.5) * w;
                let y = (0.5 - hub.dot(up) / (sy * deep) * 0.5) * h;
                // a ball seen off the axis is a little longer: its nearest depth covers that
                let r = reach * focal / (deep - reach) * (1.0 + (hub.dot(right).hypot(hub.dot(up)) / deep).powi(2)).sqrt();
                [(x - r).max(0.0), (y - r).max(0.0), (x + r).min(w), (y + r).min(h)]
            };
            if rect[0] >= rect[2] || rect[1] >= rect[3] { continue; }
            let steer = if i < 2 { a.steer } else { 0.0 };
            let axle = rot * (Quat::from_rotation_y(steer) * Vec3::X);
            found.push((radius / deep.max(0.05), Wheel {
                hub: hub.extend(radius).to_array(),
                axle: axle.extend(half).to_array(),
                // the feed turns a wheel by the way over the model's radius; the mesh's is the same tyre
                pace: [a.speed / radius, velocity.x, velocity.y, velocity.z],
                rect,
                cal: [d.cal[0], d.cal[1], d.cal[2] * a.scale, d.cal[3] * a.scale],
                cal_at: [if d.hub[0] >= 0.0 { 1.0 } else { -1.0 }, d.face * a.scale, 0.0, 0.0],
            }));
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    found.truncate(MAX);
    let mut out = Wheels {
        head: [found.len() as u32, 0, 0, 0],
        ahead: ahead.extend(0.0).to_array(),
        right: (right * sx).extend(1.0 / (sx * sx)).to_array(),
        up: (up * sy).extend(1.0 / (sy * sy)).to_array(),
        ..Wheels::default()
    };
    for (to, (_, w)) in out.list.iter_mut().zip(found) { *to = w; }
    out
}

#[cfg(test)]
#[path = "wheel_blur_tests.rs"]
mod tests;
