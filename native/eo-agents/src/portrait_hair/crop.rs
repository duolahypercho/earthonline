// SPDX-License-Identifier: Apache-2.0
//! A short sweep with a tapered nape. Dimensions are in the fitted scalp
//! frame. Each section has its own grain and turns before the loose ends.
use super::{Cut, noise};
use glam::{Vec3, vec3};
use std::f32::consts::{PI, TAU};

fn ease(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn radial(a: f32) -> Vec3 {
    vec3(a.sin(), 0., a.cos())
}

// Trace the recess above the temple, the point in front of the ear and
// the arch above it separately. Do not let the back edge cross the ear.
fn border(a: f32) -> f32 {
    let b = a.abs();
    0.55 + 0.014 * (7. * a + 1.4).sin() + 0.011 * (19. * a).cos()
        - 0.075 * ease((b - 0.25) / 0.48)
        - 0.37 * ease((b - 0.73) / 0.42)
        - 0.07 * ease((b - 1.15) / 0.12)
        + 0.18 * ease((b - 1.27) / 0.24)
        - 0.76 * ease((b - 1.93) / 0.34)
        - 0.22 * ease((b - 2.27) / 0.49)
}

fn root(a: f32, y: f32) -> Vec3 {
    let depth = 1.02 - 0.17 * y * y - 0.18 * (-y).max(0.).powi(2);
    radial(a) * depth + Vec3::Y * y
}

// The inner comb overlaps well past each visible edge. Give the crown a
// little more height on the long side and taper the back toward the neck.
fn lining(cut: &mut Cut, key: u32, grid: [usize; 2]) {
    let count = 26;
    let pitch = TAU / count as f32;
    for i in 0..count {
        let s = noise(key + i);
        let a = PI - pitch * (i as f32 + 0.5);
        cut.sheet(grid, (255. * s) as u8, 0.06, false, |u, t| {
            let near_ear = ease((a.abs() - 1.38) / 0.34) * ease((2.35 - a.abs()) / 0.31);
            let width = 2.42 + 0.28 * a.cos().max(0.) - 0.71 * near_ear * (1. - ease(t * 2.));
            let angle = a + (0.5 - u) * pitch * width;
            let y = border(angle) + 0.036 * (s - 0.5);
            let start = root(angle, y);
            let blend = ease(4. * t);
            let sweep = angle + (0.083 * angle.cos() - 0.028 * angle.sin()) * (PI * t).sin();
            let phi = (1. - t) * (PI * 0.5 - y.asin()) + 0.61 * t;
            let dir = radial(sweep) * phi.sin() + Vec3::Y * phi.cos();
            let lift = 0.157 + 0.040 * angle.sin() + 0.019 * angle.cos();
            let ridge = 0.035 * (1. - (u * 2. - 1.).powi(2)) + 0.024 * (s - 0.5);
            let p = dir * (1.085 + 0.14 * t + (lift + ridge) * (PI * t).sin());
            start.lerp(p, blend)
        });
    }
}

// Fill the crown across the sweep. Shorter strips reach the top without
// pinching to a point. Their ends overlap the upward guides at the sides.
fn crown(cut: &mut Cut, key: u32, grid: [usize; 2]) {
    for i in 0..12 {
        let s = noise(key + i);
        cut.sheet(grid, (255. * s) as u8, 0.06, false, |u, t| {
            let x = 1.92 * t - 0.96;
            let z = (i as f32 - 5.5) * 0.15 + (0.5 - u) * 0.44;
            let lift = 0.04 * (s - 0.5) + 0.014 * (1. - (2. * u - 1.).powi(2));
            let p = vec3(x, 1., z + 0.042 * (PI * t).sin());
            p.normalize() * (1.24 + lift + 0.026 * x)
        });
    }
}

// A curl advances along the scalp while rolling outward and back in.
// Stagger the radius and turn of neighbouring sections to break up the
// silhouette. The lateral axis follows the arc as it turns down the head.
struct Curl {
    root: Vec3,
    along: Vec3,
    across: Vec3,
    length: f32,
    radius: f32,
    turn: f32,
    drift: f32,
    width: f32,
}

impl Curl {
    fn new(p: Vec3, aim: Vec3, length: f32, radius: f32, key: u32) -> Self {
        let root = p.normalize();
        let across = root.cross(aim).normalize();
        Self {
            root,
            along: across.cross(root),
            across,
            length: length * (0.83 + 0.32 * noise(key)),
            radius: radius * (0.8 + 0.42 * noise(key + 1)),
            turn: TAU * (0.58 + 0.32 * noise(key + 2)),
            drift: 0.12 * (noise(key + 3) - 0.5),
            width: 0.056 + 0.49 * radius,
        }
    }

    fn frame(&self, t: f32) -> (Vec3, Vec3) {
        let (sin, cos) = (self.turn * t).sin_cos();
        let bend = (PI * t).sin();
        let distance = self.length * t + self.radius * sin;
        let dir = self.root * distance.cos() + self.along * distance.sin();
        let surface = (dir + self.across * (self.drift * t + 0.027 * bend)).normalize();
        let lift = 1.095 + 0.092 * bend + self.radius * (1. - cos);
        let width = self.width * (0.64 + 0.48 * bend) * (1. - 0.88 * t.powi(5));
        (surface * lift, self.across * width)
    }
}

fn section(cut: &mut Cut, curl: Curl, key: u32, grid: [usize; 2], dense: bool) {
    let lanes = if dense { 3 } else { 1 };
    for lane in 0..lanes {
        let seed = noise(key + 5 + lane as u32);
        let center = (2. * lane as f32 + 1.) / lanes as f32 - 1.;
        cut.sheet(grid, (255. * seed) as u8, 0.21, false, |u, t| {
            let s = u * 2. - 1.;
            let x = center + s * 1.37 / lanes as f32;
            let (p, side) = curl.frame(t * (0.91 + 0.09 * seed));
            let ridge = 0.29 * (1. - x * x) + 0.14 * (1. - s * s);
            p + side * x + p.normalize() * (ridge * side.length())
        });
    }
    if dense {
        for i in 0..3 {
            let k = key + 9 + i * 4;
            let phase = noise(k) * TAU;
            let offset = 2. * noise(k + 1) - 1.;
            let lift = 0.02 + 0.064 * noise(k + 2);
            let end = 0.75 + 0.25 * noise(k + 3);
            cut.sheet([1, 18], (noise(k) * 255.) as u8, 0.25, true, |u, t| {
                let (p, side) = curl.frame(end * t);
                let wave = (PI * t).sin();
                let x = offset + 0.49 * wave * (phase + 7. * t).sin();
                p + side * x
                    + p.normalize() * (side.length() * 0.31 * (1. - x * x) + wave * lift)
                    + curl.across * ((u - 0.5) * 0.006)
            });
        }
    }
}

fn curls(cut: &mut Cut, key: u32, grid: [usize; 2], dense: bool) {
    let mut k = key;
    let mut add = |p: Vec3, aim: Vec3, length: f32, radius: f32| {
        let curl = Curl::new(p, aim, length, radius, k);
        section(cut, curl, k, grid, dense);
        k += 32;
    };
    // Neighbouring sections rise out of the same part. Stagger the rows
    // behind the forehead so the sweep does not split into parallel ridges.
    for (n, z, y, length, radius) in [
        (9, 0.71, 0.65, 0.81, 0.112),
        (9, 0.48, 0.90, 0.85, 0.115),
        (8, 0.15, 1.00, 0.92, 0.110),
        (7, -0.23, 0.94, 0.81, 0.093),
    ] {
        for i in 0..n {
            let u = (i as f32 + 0.5) / n as f32;
            let x = -0.69 + 0.94 * u;
            let p = vec3(x, y, z + 0.06 * (5. * u + z).sin());
            let aim = vec3(1., -0.29 - 0.31 * u, 0.38 + 0.16 * z);
            add(p, aim, length * (1.05 - 0.15 * u), radius);
        }
    }
    // The foremost curls break away from the sweep. Keep their ends
    // staggered so a single heavy fringe cannot hide the eye.
    for i in 0..3 {
        let u = i as f32;
        let p = vec3(-0.24 + 0.15 * u, 0.73, 0.78);
        let aim = vec3(0.82, -0.48, 0.32);
        add(p, aim, 0.79 - 0.11 * u, 0.136);
    }
    // A few shorter sections above the ears comb back. At the nape the
    // turn opens out and the locks lie closer to the skin.
    for side in [-1., 1.] {
        for i in 0..6 {
            let a = side * (0.90 + i as f32 * 0.22);
            let p = radial(a) + Vec3::Y * (0.64 + 0.12 * (a * 4.).sin());
            let aim = vec3(side * 0.21, -0.32, -0.86);
            add(p, aim, 0.51, 0.055);
        }
    }
    for i in 0..9 {
        let a = 2.14 + i as f32 * 0.25;
        let p = radial(a) + Vec3::Y * (0.67 + 0.12 * (a * 5.).sin());
        add(p, vec3(0.16, -1., -0.32), 0.77, 0.069);
    }
}

// Taper the temple into a point in front of the ear. A few staggered
// locks overlap here so the lower edge breaks up as the hair turns back.
fn temples(cut: &mut Cut, key: u32, grid: [usize; 2]) {
    for side in [-1., 1.] {
        for i in 0..3 {
            let k = key + i + if side > 0. { 32 } else { 0 };
            let s = noise(k);
            let offset = i as f32 * 0.08;
            let length = 0.55 + 0.16 * s - 0.06 * i as f32;
            cut.sheet(grid, (s * 255.) as u8, 0.12, false, |u, t| {
                let x = 2. * u - 1.;
                let width = 0.091 * (1. - 0.88 * t * t);
                let arc = (PI * t).sin();
                let a = side * (0.94 + offset + (0.29 - offset * 0.69) * t)
                    + 0.027 * arc * (3. * t + 5. * s).sin()
                    + width * x;
                let y = 0.44 - t * length;
                let depth = 1.023 + 0.050 * arc + 0.021 * (1. - x * x);
                radial(a) * depth + Vec3::Y * y
            });
        }
    }
}

// Fine hairs start inside the structural layer. The bind code moves the
// whole fibre with its root, preserving the turn along the skin.
fn edge(cut: &mut Cut, key: u32) {
    let steps = 5;
    cut.edge = Some((cut.vertices.len(), steps));
    for i in 0..300 {
        let k = key + i * 5;
        let a = -1.29 + 2.58 * (i as f32 + noise(k)) / 300.;
        let y = border(a) - 0.20 * ease((a.abs() - 1.05) / 0.15);
        let start = root(a, y + 0.064);
        let outward = start.normalize();
        let across = vec3(a.cos(), 0., -a.sin());
        let down = across.cross(outward);
        let length = 0.095 + 0.10 * noise(k + 1).powi(2);
        let sweep = 0.06 * a + 0.054 * (noise(k + 2) - 0.5);
        let lift = 0.013 + 0.022 * noise(k + 3);
        cut.sheet(
            [1, steps],
            (255. * noise(k + 4)) as u8,
            0.04,
            true,
            |u, t| {
                let width = (u - 0.5) * 0.005 * (1. - 0.72 * t);
                start
                    + down * (length * t)
                    + across * (sweep * t * t + width)
                    + outward * (lift * (PI * t).sin() + 0.009)
            },
        );
    }
}

pub(super) fn build(cut: &mut Cut, key: u32, level: usize, dense: bool) {
    let dense = dense && level == 0;
    let (base, curl) = match level {
        0 if dense => ([3, 12], [3, 18]),
        0 => ([2, 8], [2, 10]),
        1 => ([1, 6], [1, 6]),
        2 => ([1, 4], [1, 4]),
        _ => ([1, 2], [1, 2]),
    };
    lining(cut, key, base);
    crown(cut, key + 32, base);
    curls(cut, key + 64, curl, dense);
    temples(cut, key + 1920, base);
    if dense {
        edge(cut, key + 2048);
    }
}
