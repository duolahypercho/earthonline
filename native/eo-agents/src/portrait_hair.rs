// SPDX-License-Identifier: Apache-2.0
//! Reusable cuts in scalp coordinates. One profile is lofted into broad locks
//! for a crowd cook, then split into overlapping sheets and loose strands for
//! close inspection. Local +Y is up and +Z points out of the face.
mod crop;
mod flow;
pub(crate) use flow::{Lead, shape as follow_roots};
mod lob;
mod ponytail;
mod primary;
pub(crate) use primary::Routes;
mod waves;
pub(crate) use waves::strand_guide;

use glam::{Vec2, Vec3, vec3};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PortraitHair {
    #[default]
    Source,
    Bun,
    SidePart,
    Varied,
    Crop,
    Ponytail,
    Waves,
    Lob,
    All,
}

impl std::str::FromStr for PortraitHair {
    type Err = anyhow::Error;

    fn from_str(name: &str) -> anyhow::Result<Self> {
        use PortraitHair::*;
        [Source, Bun, SidePart, Crop, Ponytail, Waves, Lob, Varied, All]
            .into_iter()
            .find(|cut| cut.as_str() == name)
            .ok_or_else(|| anyhow::anyhow!("unknown portrait hair style {name:?}"))
    }
}

impl PortraitHair {
    /// Style name used by scoped settings and the engine's asset inventory.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Bun => "bun",
            Self::SidePart => "side-part",
            Self::Varied => "varied",
            Self::All => "all",
            Self::Crop => "crop",
            Self::Ponytail => "ponytail",
            Self::Waves => "waves",
            Self::Lob => "lob",
        }
    }

    pub(crate) fn resolve(self, index: usize) -> Self {
        if self == Self::All {
            // Change two redundant slots per eight-person group. Keep
            // the original player's hair and the stable varied recipes.
            return match index % 16 {
                1 | 12 => Self::Waves,
                8 | 15 => Self::Lob,
                _ => Self::Varied.resolve(index),
            };
        }
        if self != Self::Varied {
            return self;
        }
        // Slot zero is the authored player. Explicit cuts may replace it.
        if index == 0 {
            return Self::Source;
        }
        // Distribute each style across both bind groups by head.
        // The tied cut takes one slot from each bind group, leaving
        // the other source slots and all explicit choices untouched.
        if matches!(index % 16, 5 | 10) {
            return Self::Ponytail;
        }
        match index % 8 {
            0 | 7 => Self::Crop,
            2 | 5 => Self::Source,
            1 | 4 => Self::Bun,
            _ => Self::SidePart,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Sample {
    pub p: Vec3,
    pub normal: Vec3,
    pub along: Vec3,
    pub uv: Vec2,
    /// Guide coordinate for fitting, independent of the texture feather.
    pub root_to_tip: f32,
    pub seed: u8,
    pub free: f32,
    pub wisp: bool,
}
#[derive(Default)]
pub(crate) struct Cut {
    pub vertices: Vec<Sample>,
    pub triangles: Vec<[u32; 3]>,
    // Start and two grid dimensions of each structural strip.
    pub sheets: Vec<(u32, [usize; 2])>,
    // Fringe fibres share the fitted edge but are omitted from reduced tiers.
    pub edge: Option<(usize, usize)>,
    pub tied: bool,
    pub fit_edge_rows: bool,
    pub crown_fit: bool,
    // Optional near-field sampling plan for curved cuts. Each entry
    // points to an original grid and gives the desired reduced grid.
    pub portrait: Vec<(u32, [usize; 2], [usize; 2])>,
}

// C1 through the comb line, temple, ear and tips, including both ends.
fn spline(p: &[Vec3], t: f32) -> Vec3 {
    let u = t.clamp(0., 1.) * (p.len() - 1) as f32;
    let i = (u as usize).min(p.len() - 2);
    let a = u - i as f32;
    let b = 1. - a;
    let m = (p[i + 1] - p[i.saturating_sub(1)]) * 0.5;
    let n = (p[(i + 2).min(p.len() - 1)] - p[i]) * 0.5;
    p[i].lerp(p[i + 1], a * a * (3. - 2. * a)) + a * b * (b * m - a * n)
}

fn noise(mut h: u32) -> f32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    ((h ^ (h >> 16)) >> 8) as f32 / 16777216.
}

struct Tessellation {
    across: usize,
    along: usize,
    count: usize,
    wisps: usize,
    wisp_bend: f32,
    tip_taper: f32,
}
impl Tessellation {
    fn new(level: usize, dense: bool) -> Self {
        let (across, along, count, wisps) = match level {
            0 if dense => (3, 23, 40, 2),
            0 => (3, 15, 21, 0),
            1 => (2, 9, 12, 0),
            2 => (1, 6, 6, 0),
            _ => (1, 4, 5, 0),
        };
        Self {
            across,
            along,
            count,
            wisps,
            wisp_bend: 1.,
            tip_taper: 1.,
        }
    }
}

impl Cut {
    fn sheet(&mut self, grid: [usize; 2], seed: u8, free: f32, wisp: bool, point: impl Fn(f32, f32) -> Vec3) {
        if !wisp {
            self.sheets.push((self.vertices.len() as u32, grid));
        }
        self.emit_strip(grid, seed, free, wisp, point);
    }

    // Fitted edge strips share a single row layout, including any short locks.
    // Only full sheets use the independent per-column binding above.
    fn emit_strip(&mut self, grid: [usize; 2], seed: u8, free: f32, wisp: bool, point: impl Fn(f32, f32) -> Vec3) {
        let [across, along] = grid;
        let base = self.vertices.len() as u32;
        for j in 0..=along {
            let t = j as f32 / along as f32;
            for i in 0..=across {
                let u = i as f32 / across as f32;
                let p = point(u, t);
                let tangent =
                    (point(u, (t + 0.003).min(1.)) - point(u, (t - 0.003).max(0.))).normalize_or(Vec3::Y);
                let side = point((u + 0.003).min(1.), t) - point((u - 0.003).max(0.), t);
                let normal = tangent.cross(side).normalize_or(Vec3::Z);
                self.vertices.push(Sample {
                    p,
                    normal,
                    along: tangent,
                    uv: Vec2::new(u, t),
                    root_to_tip: t,
                    seed,
                    free: t * free,
                    wisp,
                });
                if i > 0 && j > 0 {
                    let a = base + ((j - 1) * (across + 1) + i - 1) as u32;
                    let b = a + across as u32 + 1;
                    self.triangles.extend([[a, b, a + 1], [a + 1, b, b + 1]]);
                }
            }
        }
    }

    // Adjacent guide ribbons overlap. Fine escaping fibres are lifted off
    // their own sheet and have the same flow and bend weighting at the root.
    fn layer(&mut self, tess: &Tessellation, salt: u32, free: f32, surface: impl Fn(f32, f32, f32) -> Vec3) {
        self.layer_profile(tess, salt, free, false, surface);
    }

    fn layer_profile(
        &mut self,
        tess: &Tessellation,
        salt: u32,
        free: f32,
        taper_ridge: bool,
        surface: impl Fn(f32, f32, f32) -> Vec3,
    ) {
        let n = tess.count as f32;
        for i in 0..tess.count {
            let key = salt + i as u32 * 41;
            let phase = noise(key);
            let seed = (phase * 255.) as u8;
            let u0 = (i as f32 + 0.5 + 0.13 * (noise(key + 1) - 0.5)) / n;
            let width = (1.83 + 0.32 * noise(key + 2)) / n;
            let strip = |u: f32, t: f32| {
                let s = (t - 0.74).max(0.) / 0.26;
                // The long locks keep some width at the cut ends. Vary
                // the taper so neighbouring tips break up the outline.
                let taper = if free > 0.5 {
                    1. - tess.tip_taper * (0.72 + 0.13 * phase) * s * s
                } else {
                    1.
                };
                let frac = u0 + (u - 0.5) * width * taper;
                let p = surface(frac, t, phase);
                let lateral = surface(frac + 0.002, t, phase) - surface(frac - 0.002, t, phase);
                let along =
                    surface(frac, (t + 0.003).min(1.), phase) - surface(frac, (t - 0.003).max(0.), phase);
                let normal = along.cross(lateral).normalize_or(Vec3::ZERO);
                let ridge = (0.006 + phase * 0.010)
                    * (1. - (u * 2. - 1.).powi(2))
                    * (0.69 + 0.31 * (t * TAU * 2.1 + 8. * phase).cos());
                // A full-height ridge can fold over a narrower tip when
                // a reduced lock retains only two columns of its chart.
                p + normal * ridge * if taper_ridge { taper } else { 1. }
            };
            self.sheet([tess.across, tess.along], seed, free, false, strip);
            for k in 0..tess.wisps {
                let f = key + 4 + k as u32 * 5;
                let offset = noise(f);
                let lift = 0.018 + 0.094 * noise(f + 1).powi(2);
                // On the inside of the bend, a large lift can cross the
                // local radius of curvature and turn the offset curve back.
                let lift = if taper_ridge { lift.min(0.042) } else { lift };
                let reach = if taper_ridge && free < 0.1 {
                    0.32
                } else if free < 0.1 {
                    0.63
                } else {
                    0.86
                };
                let bend = (0.078 + reach * noise(f + 2)) * tess.wisp_bend;
                let phi = noise(f + 3) * TAU;
                let end = 0.66 + 0.34 * noise(f + 4);
                self.sheet([1, tess.along], (offset * 255.) as u8, free, true, |u, t| {
                    let s = t * end;
                    let a = offset + bend * ((TAU * s + phi).sin() - phi.sin());
                    let p = strip(a, s);
                    let lateral = (strip(a + 0.03, s) - strip(a - 0.03, s)).normalize_or(Vec3::X);
                    let tangent =
                        (strip(a, (s + 0.006).min(1.)) - strip(a, (s - 0.006).max(0.))).normalize_or(Vec3::Y);
                    let normal = tangent.cross(lateral).normalize_or(Vec3::Y);
                    p + normal * lift * (PI * t).sin() + lateral * (u - 0.5) * 0.0030
                });
            }
        }
    }
}

// Follow the skull from a single part. As it approaches the crown the part
// bends back towards the centre so both sides can comb over the occiput.
fn wave(side: f32, u: f32, t: f32, seed: f32) -> Vec3 {
    let heavy = 0.5 + 0.5 * side;
    let front = (1. - u * 2.36).max(0.).powi(2);
    let body = seed - 0.5;
    let edge = (TAU * u * 1.61 + 0.75 * side).sin();
    // Overlap at the part, but don't extrapolate the first row down
    // into the forehead when a ribbon extends past the start of the guide.
    let z = 0.805 - 1.464 * u.max(0.);
    let x = -0.236 + 0.203 * u + 0.006 * side
        + 0.026 * (TAU * u.max(0.) * 1.3).sin() + 0.032 * body * (3. * u).clamp(0., 1.);
    let root = vec3(x, (1. - x * x - z * z).max(0.20).sqrt(), z).normalize_or(Vec3::Y);
    let a = 0.763 + 2.416 * u;
    let outer = vec3(side * a.sin(), 0., a.cos());
    let curl = (u * TAU * 1.83 + side * 0.82 + body * 0.38).sin();
    let bend = (u * TAU * 1.14 + side * 0.35 + body * 0.42).sin();
    let fall = |r: f32, h: f32, z: f32| outer * (r + 0.045 * body) + vec3(0., h, z);
    // Follow the dome out to the ear in a circular arc. Offset the part
    // rather than mirroring the head, then comb the two sides independently.
    let dome = |s: f32| {
        let lift = (PI * s).sin();
        let side_dir = Vec3::X * side;
        let dir = root.lerp(outer, s)
            + side_dir * (lift * 0.134)
            + Vec3::Y * (lift * (0.083 + 0.167 * front + 0.037 * heavy) + 0.042 * s);
        let rise = (3.72 * s).min(1.);
        let r = 0.998 + 0.169 * rise * (2. - rise)
            + (0.039 + 0.08 * body + 0.025 * edge) * lift;
        let mut p = dir.normalize_or(Vec3::Y) * r;
        p.y *= 0.935 + 0.033 * body;
        p.z += 0.087 * (1. - s) + 0.038 * front;
        p
    };
    let p = [
        dome(0.),
        dome(0.105),
        dome(0.284),
        dome(0.486),
        dome(0.684),
        dome(0.858),
        dome(1.),
        fall(
            1.233 + 0.065 * front + 0.042 * bend,
            -0.222,
            0.018 * front + 0.048 * curl,
        ),
        fall(
            1.245 + 0.067 * front + 0.035 * bend,
            -0.581 + 0.052 * edge,
            0.047 * bend + 0.025 * curl,
        ),
        fall(
            1.218 + 0.102 * front + 0.042 * curl,
            -0.939 + 0.102 * body,
            0.047 * curl + 0.037 * bend,
        ),
        fall(
            1.182 + 0.139 * front + 0.041 * curl,
            -1.317 + 0.154 * front + 0.203 * body,
            0.063 * bend + 0.029 * curl,
        ),
        fall(
            1.107 + 0.144 * front + 0.042 * bend,
            -1.598 + 0.189 * front + 0.366 * body + 0.139 * edge,
            0.085 * curl,
        ),
    ];
    // A lock turns around the ear, then relaxes into a longer wave
    // under its own weight. Shift the crest along the comb line.
    let phase = 1.45 * bend + 0.75 * curl + 0.5 * side;
    let sway = (t * PI * 3.65 + phase).sin();
    let drift = (t * PI * 3.1 + phase + body).cos();
    let settle = (t * t) * (3. - 2. * t);
    spline(&p, t)
        + (outer * (0.061 * sway + 0.065 * body) + Vec3::Z * (0.048 * drift + 0.032 * body)) * settle
}

// The longer side sweeps across a wider section of the hairline.
fn fringe_angle(side: f32, u: f32) -> f32 {
    -0.252 + side * ((0.67 + 0.24 * side) * u)
}

// Sweep out of the part in a shallow arc before dropping in front of the
// ears. The inner locks lift and tuck back, the outer ones frame the face.
fn fringe(side: f32, u: f32, t: f32, seed: f32) -> Vec3 {
    let body = seed - 0.5;
    let heavy = 0.5 + 0.5 * side;
    let angle = fringe_angle(side, u);
    let root = hairline(angle, seed) - vec3(0.021, 0.010, 0.013) * (1. - u).max(0.);
    let arch = 0.08 * (1. - u) + 0.03 * heavy + 0.025 * body;
    let temple = vec3(
        side * (0.67 + 0.12 * u),
        0.28 + arch + 0.065 * (1. - u),
        0.99 - 0.12 * u,
    );
    let p = [
        root,
        // Follow the hairline until the lock can sweep past the temple.
        // The chord across the forehead would cut through the skin.
        hairline(angle + (side * 0.79 - angle) * 0.47, seed)
            + vec3(0., 0.041 + 0.068 * (1. - u), 0.033 + 0.048 * (1. - u)),
        temple,
        vec3(side * (0.86 + 0.085 * u), 0.115 + arch, 0.855 - 0.13 * u),
        vec3(side * (0.932 + 0.09 * u), -0.19 + arch, 0.82 - 0.16 * u),
        vec3(side * (0.914 + 0.132 * u), -0.49, 0.815 - 0.17 * u),
        vec3(side * (0.915 + 0.15 * u), -0.828, 0.789 - 0.15 * u),
        vec3(side * (0.94 + 0.158 * u), -1.19, 0.758 - 0.14 * u),
    ];
    let turn = (t * 2.67 * PI + 2.4 * u + side * 0.6).sin();
    let bend = vec3(
        side * (0.06 * turn + 0.08 * body),
        0.26 * body + 0.19 * (1. - u),
        0.086 * body,
    );
    spline(&p, t) + bend * t * t
}

// The first locks turn across the forehead much faster than the scalp
// curves. Keep a short underlayer close to the hairline until the locks
// meet the temple. Return the ends inside the bulk of the cut.
fn underpart(side: f32, u: f32, t: f32, seed: f32) -> Vec3 {
    let angle = fringe_angle(side, u);
    let root = hairline(angle, 0.42 + 0.16 * seed);
    let sweep = (0.94 + 0.12 * seed) * side;
    let p = [
        root,
        root + vec3(0.038 * sweep, 0.077, 0.067),
        root + vec3(0.15 * sweep, 0.17, 0.075),
        vec3(side * (0.42 + 0.44 * u), 0.71 - 0.10 * u, 0.964 - 0.29 * u),
        vec3(side * (0.70 + 0.24 * u), 0.55 - 0.12 * u, 0.84 - 0.29 * u),
        vec3(side * (0.89 + 0.15 * u), 0.31 - 0.11 * u, 0.66 - 0.25 * u),
        vec3(side * (0.97 + 0.08 * u), 0.08 - 0.08 * u, 0.52 - 0.22 * u),
    ];
    spline(&p, t) + Vec3::Z * (0.014 * (seed - 0.5) * (PI * t).sin())
}

// The side part stops behind the crown. Neighbouring locks sweep across
// its end and fall down the back, covering the change in direction there.
fn nape(u: f32, t: f32, seed: f32) -> Vec3 {
    let s = u - 0.5;
    let curl = (6.6 * u + 0.37 * seed).cos();
    let weight = seed - 0.5;
    let knots = [
        vec3(-0.134 + 0.38 * s, 0.883, -0.195 + 0.103 * s),
        vec3(-0.124 + 0.54 * s, 1.009 - 0.181 * s * s, -0.348 + 0.114 * s),
        vec3(-0.006 + 0.833 * s, 0.933 - 0.204 * s * s, -0.732 + 0.193 * s * s),
        vec3(0.059 + 1.06 * s, 0.663 - 0.332 * s * s, -1.005 + 0.318 * s * s),
        vec3(0.013 + 1.255 * s, 0.153, -1.197 + 0.422 * s * s),
        vec3(-0.063 + 1.486 * s, -0.336, -1.257 + 0.619 * s * s),
        vec3(-0.025 + 1.47 * s, -0.865, -1.226 + 0.609 * s * s),
        vec3(0.003 + 1.53 * s, -1.362, -1.183 + 0.728 * s * s),
        vec3(
            0.011 + 1.633 * s,
            -1.676 + 0.127 * curl + 0.279 * weight,
            -1.096 + 0.587 * s * s,
        ),
    ];
    let wind = 0.057 * weight + 0.046 * (t * PI * 3.93 + 4.5 * u).cos();
    spline(&knots, t) + vec3(wind * t, 0.022 * weight, wind - 0.048 * curl * t)
}

// Angular position on the frontal scalp. The sideburn turns back above the
// ear. Keep the steep temple turn out of the broad forehead's interpolation.
fn hairline(a: f32, seed: f32) -> Vec3 {
    let b = a.abs();
    let ease = |x: f32| {
        let v = x.clamp(0., 1.);
        v * v * (3. - 2. * v)
    };
    let edge = 0.552
        - 0.032 * (-(a * 7.).powi(2)).exp()
        - 0.047 * ease((b - 0.16) / 0.50)
        - 0.301 * ease((b - 0.66) / 0.25)
        - 0.469 * ease((b - 0.91) / 0.23)
        + 0.214 * ease((b - 1.16) / 0.39)
        - 0.74 * ease((b - 1.61) / 0.81)
        + 0.007 * (7. * a + 0.2).sin()
        + 0.006 * (23. * a).cos()
        + 0.048 * (seed - 0.5);
    let reach = (1. - edge * edge).sqrt();
    let radial = 1.026 - 0.071 * ease((b - 0.38) / 0.76);
    vec3(a.sin() * reach * radial, edge, a.cos() * reach * radial + 0.128)
}

fn gather(u: f32, t: f32, seed: f32) -> Vec3 {
    let (sin, cos) = ((0.5 - u) * TAU).sin_cos();
    let a = sin.atan2(cos);
    let b = a.abs();
    let ease = |x: f32| {
        let v = x.clamp(0., 1.);
        v * v * (3. - 2. * v)
    };
    // Lower the comb line to the top of the ear, then trace the hollow
    // behind it. A second rise here reverses the direction of the locks.
    let mut rim = hairline(a, 0.5 + 0.21 * (seed - 0.5));
    // The forehead rises in two shallow recesses. The guide roots
    // overlap at different depths, so no one row defines the outline.
    let hollow = (-((b - 0.52) * 4.4).powi(2)).exp();
    let rise = 0.022 * hollow + 0.024 * (seed - 0.5);
    rim.y += rise * (1. - ease((b - 0.66) / 0.22));
    let edge = 0.31 - 0.189 * ease((b - 0.75) / 0.65)
        - 0.206 * ease((b - 1.58) / 0.33)
        - 0.583 * ease((b - 1.75) / 0.46)
        - 0.12 * ease((b - 2.21) / 0.81);
    let depth = (1. - edge * edge).sqrt() *
        (0.971 - 0.108 * ease((b - 1.37) / 0.36) + 0.088 * ease((b - 1.91) / 0.45));
    let root = rim.lerp(vec3(sin * depth, edge, cos * depth), ease((b - 0.74) / 0.31));
    // Follow the scalp closely for the first few rows before lifting.
    let front = 1. - ease((b - 0.92) / 0.64);
    let t = t * (1. - 0.36 * (1. - t).powi(4));
    let lift = (PI * t).sin();
    let sweep = lift * (-0.081 + 0.031 * (a * 2. + 0.67).sin());
    let (sin, cos) = sweep.sin_cos();
    let arc_root = vec3(root.x * cos + root.z * sin, root.y, root.z * cos - root.x * sin);
    let aim = vec3(-0.04, 0.82, -0.61);
    let arc = arc_root.lerp(aim, 0.91 * t).normalize_or(aim);
    let fullness = 0.065 + 0.021 * front + 0.021 * (4. * a - 0.7).sin() + 0.026 * (seed - 0.5)
        + 0.013 * (7. * a + 5. * t + seed).sin();
    let band = (t * 4.3).min(1.);
    let shape = Vec3::splat(root.length()).lerp(vec3(1.092, 1.099, 1.134), band * band * (3. - 2. * band));
    arc * (shape + Vec3::splat(fullness * lift)) + Vec3::X * (0.031 * (seed - 0.5) * lift)
}

// Break up the leading row at portrait distance. Offset each lock's
// departure within the first guide interval, then rejoin the same comb.
fn gathered(cut: &mut Cut, tess: &Tessellation, salt: u32, recessed: bool) {
    if tess.wisps == 0 && !recessed {
        cut.layer(tess, salt, 0.08, gather);
        return;
    }
    // On the inside of a tight turn, an offset strand can double back.
    cut.layer_profile(tess, salt, 0.08, true, |u, t, seed| {
        let a = (0.5 - u) * TAU;
        let frontal = ((0.94 - a.abs()) / 0.31).clamp(0., 1.);
        let blend = (1. - 3.6 * t).max(0.);
        let advance = if recessed {
            // Follow the forehead's shallow peak, then cut back on
            // each side and stagger the overlapping leading rows.
            let center = (-(a * 5.).powi(2)).exp();
            let recess = (-((a.abs() - 0.49) * 4.1).powi(2)).exp();
            0.028 + 0.014 * center - 0.021 * recess - 0.018 * (seed - 0.5) - 0.007 * (9. * a).sin()
        } else {
            0.024 - 0.021 * seed - 0.007 * (13. * a).sin()
        };
        let advance = advance * blend * blend;
        // Spend more rows on the first bend. The coarsest actor mesh
        // retains just the middle row between the forehead and the tie.
        let front = ((1.42 - a.abs()) / 0.53).clamp(0., 1.);
        let rest = 1. - t;
        let t = t * (1. - 0.56 * front * rest * (1. - rest.powi(6)));
        let sweep = (0.096 * (4. * a + 0.5).sin() + 0.021 * (9. * a).cos()) * (PI * t).sin();
        gather(u + frontal * sweep / TAU, t - frontal * advance, seed)
    });
}

const TIE: Vec3 = vec3(-0.045, 0.782, -0.668);
fn knot_axes() -> (Vec3, Vec3, Vec3) {
    let axis = vec3(0.07, 0.85, -0.52).normalize();
    let back = axis.cross(Vec3::X).normalize();
    (axis, back.cross(axis), back)
}

// A compact inner roll fills the space between the folded outer sections.
fn knot(u: f32, t: f32, seed: f32) -> Vec3 {
    let (axis, right, back) = knot_axes();
    let a = TAU * (0.5 - u) - 1.20 * t;
    let dir = right * a.cos() + back * a.sin();
    let radius = (0.062 + 0.462 * (PI * t).sin()) * (0.96 + 0.08 * seed);
    TIE + axis * (0.329 - 0.404 * (PI * t).cos()) + dir * radius
}

// The guide returns its centre and half-width. Overlapping locks share
// the guide while the finer hairs break away and return to its surface.
fn lock(
    cut: &mut Cut,
    tess: &Tessellation,
    key: u32,
    lanes: usize,
    free: f32,
    guide: impl Fn(f32) -> (Vec3, Vec3),
) {
    let frame = |t: f32| {
        let (p, side) = guide(t);
        let along = guide((t + 0.005).min(1.)).0 - guide((t - 0.005).max(0.)).0;
        let normal = along.cross(side).normalize_or(Vec3::Y);
        (p, side, normal)
    };
    let n = lanes as f32;
    for i in 0..lanes {
        let seed = noise(key + i as u32);
        let center = (2. * i as f32 + 1.) / n - 1.;
        cut.sheet(
            [tess.across, tess.along],
            (seed * 255.) as u8,
            free,
            false,
            |u, t| {
                let (p, side, normal) = frame(t);
                let across = 2. * u - 1.;
                let s = center + across * (1.23 + 0.11 * seed) / n;
                let ridge = 0.21 * (1. - s * s) + 0.11 * (1. - across * across);
                p + side * s + normal * side.length() * ridge
            },
        );
    }
    for i in 0..tess.wisps {
        let k = key + 8 + 4 * i as u32;
        let seed = noise(k);
        let offset = 1.8 * noise(k + 1) - 0.9;
        let phase = TAU * noise(k + 2);
        let lift = 0.024 + 0.085 * noise(k + 3).powi(2);
        cut.sheet([1, tess.along], (seed * 255.) as u8, free, true, |u, t| {
            let (p, side, normal) = frame(t);
            let bend = (PI * t).sin();
            let s = offset + bend * (0.32 * (phase + TAU * t).sin() + 0.24 * phase.cos());
            // Keep a flyaway from doubling back at a narrow nape lock.
            let lift = lift.min(2.8 * side.length());
            p + side * s
                + normal * (side.length() * 0.24 * (1. - s * s) + lift * bend)
                + side.normalize_or(Vec3::X) * ((u - 0.5) * 0.007)
        });
    }
}

// Assign a different arc of the spiral to each lane for the actor's
// reduced mesh. Sampling the entire turn with two segments would run
// backwards across the knot. The full mesh still draws all the lanes.
fn roll(
    cut: &mut Cut,
    grid: &Tessellation,
    key: u32,
    lanes: usize,
    free: f32,
    guide: impl Fn(f32) -> (Vec3, Vec3),
) {
    let first = cut.sheets.len();
    lock(cut, grid, key, lanes, free, guide);
    for (i, (base, [across, along])) in cut.sheets[first..].iter_mut().enumerate() {
        let start = i * *along / lanes;
        let end = (i + 1) * *along / lanes;
        *base += (start * (*across + 1)) as u32;
        *along = end - start;
    }
}

// Four offset folds spiral out of the tie, cross over the crown and tuck
// into the centre. Alternating lift and turn keep the crests out of phase.
fn rolls(cut: &mut Cut, tess: &Tessellation, key: u32) {
    let (axis, right, back) = knot_axes();
    let grid = Tessellation {
        across: tess.across,
        along: if tess.wisps > 0 { 32 } else { (tess.along + 6).max(12) },
        count: tess.count,
        wisps: tess.wisps * 2,
        ..*tess
    };
    let lanes = if tess.across > 2 { 4 } else { tess.across };
    for (i, (start, turn, volume)) in [
        (0.17, 1.17, 1.02),
        (1.94, 1.04, 0.91),
        (3.62, 1.21, 1.11),
        (4.89, 1.10, 0.97),
    ]
    .into_iter()
    .enumerate()
    {
        roll(cut, &grid, key + i as u32 * 97, lanes, 0.12, |t| {
            let a = start - TAU * turn * t;
            let dir = right * a.cos() + back * a.sin();
            let v = spline(
                &[
                    vec3(0.13, 0.02, -0.62),
                    vec3(0.39, 0.15, -0.32),
                    vec3(0.49, 0.34, 0.03),
                    vec3(0.48, 0.51, 0.55),
                    vec3(0.36, 0.66, 0.98),
                    vec3(0.21, 0.70, 1.37),
                    vec3(0.12, 0.58, 1.64),
                    vec3(0.07, 0.34, 1.86),
                ],
                t,
            );
            let bend = (PI * t).sin();
            let wave = (3. * a + start + 0.8).sin() * bend;
            let radius = v.x * volume + 0.043 * wave;
            let height = v.y + 0.037 * (2. * a - start).sin() * bend;
            let width = (0.035 + 0.128 * bend) * volume * if lanes == 1 { 0.72 } else { 1. };
            let side = dir * v.z.sin() - axis * v.z.cos();
            (TIE + dir * radius + axis * height, side * width)
        });
    }
    // A section folded across the spiral covers the last turn at the crown.
    roll(cut, &grid, key + 450, lanes, 0.13, |t| {
        let p = spline(
            &[
                vec3(0.21, 0.13, 0.06),
                vec3(0.51, 0.32, 0.15),
                vec3(0.43, 0.56, 0.28),
                vec3(0.19, 0.72, 0.23),
                vec3(-0.12, 0.74, 0.09),
                vec3(-0.39, 0.59, -0.16),
                vec3(-0.44, 0.47, -0.21),
                vec3(-0.21, 0.36, -0.12),
            ],
            t,
        );
        let span = -back + axis * (0.3 * (TAU * t).sin());
        (
            TIE + right * p.x + axis * p.y + back * p.z,
            span * (0.033 + 0.108 * (PI * t).sin()),
        )
    });
}

fn loose_locks(cut: &mut Cut, tess: &Tessellation, key: u32) {
    let dense = tess.wisps > 0;
    let lanes = if dense { 2 } else { 1 };
    for (i, a) in [-1.82, -1.19, -0.23, 0.49, 1.53, 2.26]
        .into_iter()
        .enumerate()
    {
        lock(cut, tess, key + 97 * i as u32, lanes, 0.11, |t| {
            let lift = (PI * t).sin();
            let u = 0.5 - a / TAU + 0.013 * lift * (4. * t + a * 2.).sin();
            let p = gather(u, t, 0.69);
            let side = (gather(u + 0.005, t, 0.69) - gather(u - 0.005, t, 0.69)).normalize_or(Vec3::X);
            (
                p + p.normalize_or(Vec3::Y) * lift * (0.010 + 0.019 * a.sin()),
                side * (0.045 - 0.039 * t),
            )
        });
    }
    for side in [-1., 1.] {
        // Each temple lock breaks into independent lengths. A narrow
        // ribbon carries the body of the curve and the finer strands
        // part company as they fall forward of the ear.
        for j in 0..3 {
            let outer = j as f32;
            let k = key + 920 + 31 * j + if side > 0. { 210 } else { 0 };
            let angle = side * (0.73 + 0.086 * outer + 0.043 * (noise(k) - 0.5));
            let mirror = vec3(side, 1., 1.);
            let root = gather(0.5 - angle / TAU, 0., 0.5) * mirror;
            let temple = vec3(0.878 + 0.032 * outer, 0.11 - 0.059 * outer, 0.812 - 0.046 * outer);
            let p = [
                root,
                root.lerp(temple, 0.47) + vec3(0.044, 0., 0.055),
                temple,
                vec3(0.964, -0.155, 0.825 - 0.047 * outer),
                vec3(0.934, -0.402, 0.801 - 0.047 * outer),
                vec3(0.954, -0.657, 0.767 - 0.056 * outer),
                vec3(0.894, -0.91, 0.782 - 0.06 * outer),
            ];
            for i in 0..lanes + tess.wisps {
                let id = k + 5 * i as u32;
                let seed = noise(id);
                let wisp = i >= lanes;
                let length = 0.88 - 0.063 * side - 0.19 * outer - 0.22 * seed;
                let width = if wisp { 0.0042 } else { 0.009 - 0.0015 * outer };
                let phase = 0.53 * outer + 0.46 * side + 1.26 * noise(id + 1);
                let drift = (noise(id + 2) - 0.5) * 0.14;
                let span = vec3(0.73, 0., -side * 0.66);
                let grid = [if wisp { 1 } else { tess.across }, tess.along];
                cut.sheet(grid, (seed * 255.) as u8, 0.88 - 0.17 * outer, wisp, |u, t| {
                    let v = t * length;
                    let wave = (2.18 * PI * v + phase).sin() * v;
                    let point = spline(&p, v)
                        + vec3(0.053 * wave + 0.037 * outer * v + drift * t, 0., -0.032 * wave)
                        + vec3(0.082, 0., 0.074) * (PI * t).sin() * (1. - t).powi(2);
                    let taper = (1. - t * t * 0.91) * (0.75 + 0.5 * seed);
                    point * mirror + span * (u - 0.5) * width * taper
                });
            }
        }
        lock(
            cut,
            tess,
            key + 1400 + if side > 0. { 80 } else { 0 },
            1,
            0.33,
            |t| {
                let p = spline(
                    &[
                        vec3(0.44, -0.53, -0.58),
                        vec3(0.54, -0.69, -0.71),
                        vec3(0.48, -0.86, -0.64),
                        vec3(0.53, -1.04, -0.63),
                        vec3(0.43, -1.23, -0.59),
                    ],
                    t * (0.83 + 0.14 * side),
                );
                (
                    p * vec3(side, 1., 1.),
                    vec3(-1., 0., -0.37 * side) * 0.023 * (1. - 0.79 * t),
                )
            },
        );
    }
}

// Split the edge into short, staggered lengths. Each fine ribbon starts
// inside the combed section, follows the curvature and narrows at its tip.
fn baby_hairs(cut: &mut Cut, key: u32, count: u32, steps: usize) {
    cut.edge = Some((cut.vertices.len(), steps));
    for i in 0..count {
        let k = key + i * 5;
        // Stagger the roots along the arc before fanning out the tips.
        let a = -1.11 + 2.22 * (i as f32 + noise(k)) / count as f32;
        let rim = hairline(a, 0.5);
        let outward = rim.normalize_or(Vec3::Z);
        let across = (hairline(a + 0.005, 0.5) - hairline(a - 0.005, 0.5)).normalize_or(Vec3::X);
        let down = across.cross(outward).normalize_or(-Vec3::Y);
        let length = 0.076 + 0.118 * noise(k + 1).powi(2);
        let curl = 0.164 * (noise(k + 2) - 0.5) + 0.083 * a;
        let lift = 0.015 + 0.028 * noise(k + 3);
        let seed = noise(k + 4);
        let anchor = 0.016 + 0.054 * seed;
        cut.sheet([1, steps], (seed * 255.) as u8, 0.04, true, |s, t| {
            let spread = curl * t * (0.5 + 0.5 * t) + (s - 0.5) * 0.006 * (1. - 0.84 * t);
            rim + down * (length * t - anchor)
                + across * spread
                + outward * (lift * (PI * t).sin() + 0.009 - 0.006 * t)
        });
    }
}

// Most follicles in a tied hairstyle disappear into the comb. Plant
// them on both sides of its leading row, with shorter hairs near the
// temple turning down. A common sweep groups neighbouring hairs.
fn tied_edge(cut: &mut Cut, key: u32, count: u32, steps: usize, style: PortraitHair) {
    cut.edge = Some((cut.vertices.len(), steps));
    cut.tied = true;
    // A high ponytail pulls more follicles back from the forehead.
    // Allow the shorter hairs to fan out near the temple instead.
    let ponytail = style == PortraitHair::Ponytail;
    for i in 0..count {
        let k = key + i * 11;
        let a = 2.26 * ((i as f32 + noise(k)) / count as f32 - 0.5);
        let u = 0.5 - a / TAU;
        let rim = gather(u, 0., 0.5);
        let outward = rim.normalize_or(Vec3::Z);
        let along = (gather(u, 0.04, 0.5) - rim).reject_from_normalized(outward).normalize_or(Vec3::Y);
        let across = outward.cross(along);
        let temple = ((a.abs() - 0.56) / 0.49).clamp(0., 1.);
        let short_share = if ponytail {
            0.12 + 0.24 * temple
        } else {
            0.21 + 0.17 * temple
        };
        let short = noise(k + 1) < short_share;
        let reach = noise(k + 2);
        let entry = (0.028 + 0.115 * reach + 0.022 * (18. * a).sin()) * (1. - 0.2 * temple);
        let entry = if ponytail { entry * (0.46 + 0.43 * temple) } else { entry };
        let start = if short { 0.070 * noise(k + 3) - 0.007 } else { -entry };
        let length = if short { 0.063 + 0.112 * reach } else { 0.16 + 0.12 * noise(k + 3) + entry };
        let sign = if short { -1. } else { 1. };
        let sweep = 0.30 * (5. * a + 0.8).sin() + 0.25 * (noise(k + 4) - 0.5);
        let bend = 0.34 * (noise(k + 5) - 0.5) - 0.30 * sweep;
        let shaft = 0.0066 + 0.0038 * noise(k + 6);
        let lift = 0.058 + 0.073 * noise(k + 7);
        let seed = (noise(k + 8) * 255.) as u8;
        cut.sheet([1, steps], seed, 0.04, true, |s, t| {
            let span = length * t;
            let drift = span * (sweep + t * bend);
            let taper = shaft * (1. - 0.68 * t * t);
            let p = rim + along * (start + sign * span) + across * (drift + sign * (s - 0.5) * taper);
            let rise = if short { 0.19 * lift * (PI * t).sin() } else { lift * t * (2. - t) };
            p.normalize_or(outward) * (1. - 0.0015 + 0.0045 * t + rise)
        });
    }
}

fn style_salt(index: usize) -> u32 {
    ((index % 4096) as u32 + 1) * 17033
}

// A fitted resident has no authored strands. Sample the same
// follicles as the actor on the full mesh, outside the reduced lock grids.
pub(crate) fn build_resident(style: PortraitHair, index: usize) -> Cut {
    let mut cut = build(style, index, 0, false);
    if matches!(style, PortraitHair::Bun | PortraitHair::Ponytail) {
        tied_edge(&mut cut, style_salt(index) + 8000, 64, 3, style);
    }
    cut
}

pub(crate) fn build(style: PortraitHair, index: usize, level: usize, dense: bool) -> Cut {
    let mut cut = Cut::default();
    let salt = style_salt(index);
    let tess = Tessellation::new(level, dense);
    match style.resolve(index) {
        PortraitHair::Bun => {
            gathered(&mut cut, &tess, salt, level == 0 && !dense);
            let core = Tessellation { wisps: 0, ..tess };
            cut.layer(&core, salt + 4096, 0.09, knot);
            rolls(&mut cut, &tess, salt + 5120);
            loose_locks(&mut cut, &tess, salt + 6400);
            if tess.wisps > 0 {
                tied_edge(&mut cut, salt + 8000, 300, 5, PortraitHair::Bun);
            }
        }
        PortraitHair::SidePart => {
            let framing = Tessellation {
                count: if dense && level == 0 {
                    15
                } else {
                    (tess.count / 4).max(1)
                },
                wisps: tess.wisps.min(3),
                ..tess
            };
            // A continuous comb beneath the part covers gaps between lifted locks.
            // Stop just below the ears, clear of the ragged lower outline.
            let lining = Tessellation {
                count: (tess.count / 2).max(3),
                wisps: 0,
                across: tess.across.min(3),
                along: tess.along.min(if tess.wisps > 0 { 9 } else { 15 }),
                ..tess
            };
            // Share the lining budget between the forehead and the crown.
            let facing = Tessellation {
                count: (lining.count / 4).max(1),
                ..lining
            };
            let lining = Tessellation {
                count: lining.count - facing.count,
                ..lining
            };
            for side in [-1., 1.] {
                cut.layer(
                    &facing,
                    salt + 28672 + if side > 0. { 2048 } else { 0 },
                    0.24,
                    |u, t, s| underpart(side, if side > 0. { 1. - u } else { u }, t, s),
                );
                cut.layer(
                    &lining,
                    salt + 16384 + if side > 0. { 2048 } else { 0 },
                    0.42,
                    |u, t, s| {
                        let u = if side > 0. { u } else { 1. - u };
                        // With two wide sheets the first edge extends past
                        // the comb line. Compress that overlap to keep a
                        // lateral tangent without folding across the face.
                        let u = if level >= 2 && u < 0. { u * 0.1 } else { u };
                        let p = wave(side, u, t * 0.78, 0.47 + s * 0.04);
                        // Overlap at the part and tuck the short ends behind the cheek locks.
                        let part = (1. - u * 3.).clamp(0., 1.) * (1. - t * 1.6).max(0.);
                        let p = p + vec3(-0.13 * side, 0.035, 0.028) * part;
                        let tuck = (t * t).powi(2) * (1. - u * 2.1).max(0.);
                        p * (0.989 - 0.039 * t) + Vec3::Z * (0.019 * (1. - t))
                            + vec3(0.21 * side, 0., -0.47) * tuck
                    },
                );
            }
            cut.layer(&tess, salt, 0.95, |u, t, s| wave(1., u, t, s));
            cut.layer(&tess, salt + 4096, 0.95, |u, t, s| wave(-1., 1. - u, t, s));
            cut.layer(
                &Tessellation {
                    count: (tess.count * 2 / 5).max(3),
                    wisps: tess.wisps.min(1),
                    ..tess
                },
                salt + 20480,
                0.86,
                // Reverse the span so the descending nape locks face out.
                |u, t, s| nape(1. - u, t, s),
            );
            cut.layer(&framing, salt + 8192, 0.8, |u, t, s| fringe(1., u, t, s));
            cut.layer(&framing, salt + 12288, 0.8, |u, t, s| fringe(-1., 1. - u, t, s));
            if tess.wisps > 0 {
                baby_hairs(&mut cut, salt + 24576, 120, 3);
            }
        }
        PortraitHair::Crop => crop::build(&mut cut, salt, level, dense),
        PortraitHair::Ponytail => ponytail::build(&mut cut, salt, level, dense),
        PortraitHair::Waves => waves::build(&mut cut, salt, level, dense, false),
        PortraitHair::Lob => waves::build(&mut cut, salt, level, dense, true),
        _ => {}
    }
    cut
}

// The cuts share a fitting domain. Only the sampling density may change with
// the distance tier. No hair on a new identity depends on the order it spawns.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gathered_roots_follow_the_ear_and_nape_without_folding() {
        for style in [PortraitHair::Bun, PortraitHair::Ponytail] {
            for index in [0, 1, 4, 7, 13] {
                for (level, dense) in [(0, true), (0, false), (1, false), (2, false), (3, false)] {
                    let cut = build(style, index, level, dense);
                    let root_count = Tessellation::new(level, dense).count;
                    let end = cut.sheets[root_count].0 as usize;
                    for tri in &cut.triangles {
                        if tri[0] as usize >= end {
                            break;
                        }
                        let [a, b, c] = tri.map(|i| cut.vertices[i as usize]);
                        let face = (b.p - a.p).cross(c.p - a.p);
                        assert!(face.dot(a.normal + b.normal + c.normal) > 0.);
                    }
                }
            }
        }
        for side in [-1., 1.] {
            let edge = |angle: f32| gather(0.5 - side * angle / TAU, 0., 0.5);
            assert!((0.02..0.15).contains(&edge(1.55).y));
            assert!(edge(1.95).y < -0.25);
            assert!(edge(2.45).y < -0.65);
            assert!(edge(1.55).x.abs() < 1.);
        }
    }

    #[test]
    fn portrait_hair_keeps_the_part_close_to_the_forehead() {
        for side in [-1., 1.] {
            // The first sheet overlaps the part even at the coarsest tier.
            // Its extension must stay beside the other side of the part.
            for u in [-0.12, -0.04, 0.] {
                for seed in [0., 0.5, 1.] {
                    let p = wave(side, u, 0., seed);
                    assert!((0.46..0.58).contains(&p.y) && (0.90..0.98).contains(&p.z));
                    assert!(p.distance(fringe(side, 0., 0., seed)) < 0.08);
                }
            }
        }
    }

    #[test]
    fn portrait_hair_covers_the_forehead_under_the_arc() {
        // The longer side starts left of centre. Rays above the hairline
        // should hit a structural lock, clear of its translucent margins.
        for dense in [false, true] {
            for index in [0, 1, 5, 13] {
                let cut = build(PortraitHair::SidePart, index, 0, dense);
                for x in [0., 0.1, 0.2, 0.3, 0.4] {
                    for y in [0.61, 0.65, 0.69] {
                        let point = Vec2::new(x, y);
                        let hit = cut.triangles.iter().any(|tri| {
                            let [a, b, c] = tri.map(|i| cut.vertices[i as usize]);
                            let ab = (b.p - a.p).truncate();
                            let ac = (c.p - a.p).truncate();
                            let d = ab.perp_dot(ac);
                            if a.wisp || d.abs() < 1e-8 {
                                return false;
                            }
                            let p = point - a.p.truncate();
                            let u = p.perp_dot(ac) / d;
                            let v = ab.perp_dot(p) / d;
                            if u < 0. || v < 0. || u + v > 1. {
                                return false;
                            }
                            let uv = a.uv + (b.uv - a.uv) * u + (c.uv - a.uv) * v;
                            let z = a.p.z + (b.p.z - a.p.z) * u + (c.p.z - a.p.z) * v;
                            z > 0.90
                                && (0.16..=0.84).contains(&uv.x)
                                && (0.12..=0.9).contains(&uv.y)
                        });
                        assert!(hit, "dense={dense} index={index} projected point={point}");
                    }
                }
            }
        }
    }

    #[test]
    fn tied_styles_keep_the_comb_above_the_forehead_at_distance() {
        for style in [PortraitHair::Bun, PortraitHair::Ponytail] {
            for index in [0, 1, 4, 7, 13] {
                let cut = build_resident(style, index);
                assert!(cut.edge.is_some());
                // With only two segments left, the middle row has to
                // keep the leading chord clear of the forehead.
                for &(start, [width, length]) in &cut.sheets[..Tessellation::new(0, false).count] {
                    let first = start as usize;
                    let middle = first + (width + 1) * length.div_ceil(2);
                    for i in [0, width] {
                        let root = cut.vertices[first + i].p;
                        if root.z < 0.77 || root.x.abs() > 0.48 {
                            continue;
                        }
                        let crown = cut.vertices[middle + i].p;
                        let above = root.lerp(crown, (0.67 - root.y) / (crown.y - root.y));
                        assert!(above.length() > 1.02, "{style:?} index={index} {above:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn portrait_hair_wave_charts_keep_the_part_anchored_and_follow_the_comb() {
        for (level, dense) in [(0, true), (0, false), (1, false), (2, false), (3, false)] {
            let cut = build(PortraitHair::Waves, 3, level, dense);
            for &(first, [across, along]) in &cut.sheets {
                let width = across + 1;
                let rows = &cut.vertices[first as usize..][..width * (along + 1)];
                for i in width..rows.len() {
                    let (a, b) = (rows[i - width], rows[i]);
                    assert!(a.uv.y >= 0. && b.uv.y <= 1. && b.uv.y > a.uv.y);
                    if a.root_to_tip == 0. {
                        assert_eq!((a.uv.y, a.free), (0., 0.));
                    }
                    if b.root_to_tip >= 0.3 {
                        assert_eq!(b.uv.y, b.root_to_tip);
                    }
                }
            }
        }
    }

    #[test]
    fn portrait_hair_stays_within_the_original_mesh_budgets() {
        for (style, vertices, triangles) in [
            (PortraitHair::Bun, 22980, 28010),
            (PortraitHair::SidePart, 25984, 31844),
            (PortraitHair::Crop, 25984, 31844),
            (PortraitHair::Ponytail, 22980, 28010),
            (PortraitHair::Waves, 25984, 31844),
            (PortraitHair::Lob, 25984, 31844),
        ] {
            let hero = build(style, 0, 0, true);
            assert!(hero.vertices.len() <= vertices && hero.triangles.len() <= triangles);
            let crowd = build(style, 0, 0, false);
            assert!(crowd.sheets.len() <= 105);
        }
    }

    #[test]
    fn portrait_hair_has_finite_charts_and_a_stable_silhouette() {
        for style in [PortraitHair::Bun, PortraitHair::SidePart, PortraitHair::Crop, PortraitHair::Ponytail, PortraitHair::Waves, PortraitHair::Lob] {
            for index in [0, 3, 13] {
                let mut ends = Vec::new();
                for (dense, tier) in [(true, 0), (false, 0), (false, 1), (false, 2), (false, 3)] {
                    let cut = build(style, index, tier, dense);
                    assert!(!cut.vertices.is_empty());
                    let mut low = Vec3::splat(f32::MAX);
                    let mut high = -low;
                    for v in &cut.vertices {
                        assert!(v.p.is_finite() && v.p.abs().max_element() < 2.5);
                        assert!(v.along.is_normalized() && v.normal.is_normalized());
                        assert!(v.normal.dot(v.along).abs() < 0.005);
                        assert!((0.0..=1.0).contains(&v.free));
                        if !v.wisp {
                            low = low.min(v.p);
                            high = high.max(v.p);
                        }
                    }
                    for tri in &cut.triangles {
                        let [a, b, c] = tri.map(|i| cut.vertices[i as usize]);
                        let face = (b.p - a.p).cross(c.p - a.p);
                        assert!(face.length_squared() > 1e-20);
                        if matches!(style, PortraitHair::Bun | PortraitHair::Ponytail) {
                            assert!(face.dot(a.normal + b.normal + c.normal) > 0.);
                        }
                        assert!((b.uv - a.uv).perp_dot(c.uv - a.uv).abs() > 1e-7);
                    }
                    let crown = high.y.max(0.);
                    let ends_at = if matches!(style, PortraitHair::SidePart | PortraitHair::Ponytail | PortraitHair::Waves | PortraitHair::Lob) { -low.y } else { crown };
                    ends.push(ends_at);
                }
                let near = ends[0];
                assert!(near > 1.22, "{style:?} {ends:?}");
                assert!(
                    ends.iter().all(|&e| (near - e).abs() < 0.33),
                    "{style:?} {ends:?}"
                );
            }
        }
        let people = (0..24)
            .map(|i| PortraitHair::Varied.resolve(i))
            .collect::<Vec<_>>();
        for style in [PortraitHair::Bun, PortraitHair::SidePart, PortraitHair::Crop, PortraitHair::Ponytail, PortraitHair::Source] {
            assert!(people.iter().filter(|&&s| s == style).count() >= 2);
        }
    }
}
