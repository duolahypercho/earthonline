// SPDX-License-Identifier: Apache-2.0
//! Dense portrait cuts from Portrait's native portrait_hair module.
//! Local +Y is up and +Z faces forward.
mod flow;
mod lob;
mod ponytail;
mod primary;
mod waves;
use super::Style as PortraitHair;
pub(super) use waves::strand_guide as wave_guide;
pub(super) use flow::{Lead, shape as follow_roots};
use glam::{Vec2, Vec3, vec3};
pub(super) use primary::Routes;
use std::f32::consts::{PI, TAU};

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
    pub fit_edge_rows: bool,
    pub tied: bool,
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

#[derive(Clone, Copy)]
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
    fn sheet(
        &mut self,
        grid: [usize; 2],
        seed: u8,
        free: f32,
        wisp: bool,
        point: impl Fn(f32, f32) -> Vec3,
    ) {
        if !wisp {
            self.sheets.push((self.vertices.len() as u32, grid));
        }
        self.emit_strip(grid, seed, free, wisp, point);
    }

    // Fitted edge strips share a single row layout, including any short locks.
    // Only full sheets use the independent per-column binding above.
    fn emit_strip(
        &mut self,
        grid: [usize; 2],
        seed: u8,
        free: f32,
        wisp: bool,
        point: impl Fn(f32, f32) -> Vec3,
    ) {
        let [across, along] = grid;
        let base = self.vertices.len() as u32;
        for j in 0..=along {
            let t = j as f32 / along as f32;
            for i in 0..=across {
                let u = i as f32 / across as f32;
                let p = point(u, t);
                let tangent = (point(u, (t + 0.003).min(1.)) - point(u, (t - 0.003).max(0.)))
                    .normalize_or(Vec3::Y);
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
                let along = surface(frac, (t + 0.003).min(1.), phase)
                    - surface(frac, (t - 0.003).max(0.), phase);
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
                self.sheet(
                    [1, tess.along],
                    (offset * 255.) as u8,
                    free,
                    true,
                    |u, t| {
                        let s = t * end;
                        let a = offset + bend * ((TAU * s + phi).sin() - phi.sin());
                        let p = strip(a, s);
                        let lateral =
                            (strip(a + 0.03, s) - strip(a - 0.03, s)).normalize_or(Vec3::X);
                        let tangent = (strip(a, (s + 0.006).min(1.))
                            - strip(a, (s - 0.006).max(0.)))
                        .normalize_or(Vec3::Y);
                        let normal = tangent.cross(lateral).normalize_or(Vec3::Y);
                        p + normal * lift * (PI * t).sin() + lateral * (u - 0.5) * 0.0030
                    },
                );
            }
        }
    }
}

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
    vec3(
        a.sin() * reach * radial,
        edge,
        a.cos() * reach * radial + 0.128,
    )
}

// Shared gathering, tie and lock geometry from Portrait's portrait_hair.rs.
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

pub(super) fn styled(style: PortraitHair, index: usize) -> Cut {
    let mut cut = Cut::default();
    let salt = style_salt(index);
    match style {
        PortraitHair::Lob => return build(index),
        PortraitHair::Ponytail => ponytail::build(&mut cut, salt, 0, true),
        PortraitHair::Waves => waves::build(&mut cut, salt, 0, true, false),
    }
    cut
}

pub(super) fn build(index: usize) -> Cut {
    let mut cut = Cut::default();
    let salt = ((index % 4096) as u32 + 1) * 17033;
    let grid = Tessellation {
        across: 3,
        along: 23,
        count: 40,
        wisps: 2,
        wisp_bend: 0.48,
        tip_taper: 0.30,
    };
    let lining = Tessellation {
        count: 20,
        along: 12,
        wisps: 0,
        ..grid
    };
    let framing = Tessellation { count: 16, ..grid };
    let first_side = cut.vertices.len();
    for side in [-1., 1.] {
        let first = cut.sheets.len();
        let key = salt + if side < 0. { 4096 } else { 0 };
        let span = |u| if side < 0. { 1. - u } else { u };
        cut.layer_profile(&lining, key + 8192, 0.35, true, |u, t, s| {
            lob::lining(side, span(u), t * 0.89, s)
        });
        cut.layer_profile(&grid, key, 0.56, true, |u, t, s| {
            lob::fall(side, span(u), t, s, false)
        });
        lob::ends(&mut cut, first, true);
        lob::finish(&mut cut, first + lining.count, true);
        for (i, &(start, source)) in cut.sheets[first..].iter().enumerate() {
            let grid = if i < lining.count {
                [source[0], 6]
            } else {
                [1, 13]
            };
            cut.portrait.push((start, source, grid));
        }
        // A two-segment reduction needs a sample on the crown before
        // the locks turn down the back. Share this row between both arcs.
        let last = cut.sheets.len();
        for i in first..last {
            let (base, [across, along]) = cut.sheets[i];
            if cut.vertices[base as usize].p.z > 0.08 {
                continue;
            }
            let split = (along + 1) / 2;
            cut.sheets[i].1[1] = split;
            cut.sheets.push((
                base + (split * (across + 1)) as u32,
                [across, along - split],
            ));
        }
        cut.sheets[first..].sort_unstable_by_key(|sheet| sheet.0);
    }
    // A long lock covers considerably more scalp per step near the
    // part than a short one. Compress the feathered length at its root
    // while keeping the strand tips, motion weights and bind unchanged.
    let feather = |locks: &mut [Sample], gain: f32| {
        for v in locks.iter_mut().filter(|v| !v.wisp && v.root_to_tip < 0.30) {
            let t = v.root_to_tip;
            v.uv.y = t + gain * t * (1. - t / 0.30).powi(3);
        }
    };
    feather(&mut cut.vertices[first_side..], 1.75);
    let first_fringe = cut.vertices.len();
    let first_fringe_sheet = cut.sheets.len();

    cut.layer_profile(&framing, salt + 16384, 0.52, true, |u, t, s| {
        let p = lob::sweep(u, t, s);
        let edge = (1. - 3.4 * u.max(0.)).max(0.);
        let arc = (PI * (t * 3.35).min(1.)).sin();
        let fold = 0.019 * (8.7 * t + 5. * s).sin() + 0.011 * (16. * t + 1.6 * s).cos();
        let soften = edge * arc * fold;
        let lift = p.normalize_or(Vec3::Z) * (0.56 * (-soften).max(0.));
        p + Vec3::Y * soften + lift
    });
    lob::ends(&mut cut, first_fringe_sheet, false);
    lob::finish(&mut cut, first_fringe_sheet, false);
    feather(&mut cut.vertices[first_fringe..], 0.40);
    for &(start, grid) in &cut.sheets[first_fringe_sheet..] {
        cut.portrait.push((start, grid, [2, 12]));
    }
    loose_locks(&mut cut, salt + 24576, 16);
    lob::root_rows(&mut cut, salt + 20480, 180, 80);
    let start = cut.edge.unwrap().0;
    for i in 0..28 {
        let offset = start + i * 260 / 28 * 14;
        cut.portrait.push((offset as u32, [1, 6], [1, 6]));
    }
    cut
}

fn loose_locks(cut: &mut Cut, salt: u32, count: usize) {
    for i in 0..count {
        let key = salt + i as u32 * 11;
        let seed = noise(key);
        let side = if i % 2 == 0 { -1. } else { 1. };
        let fringe = i % 4 == 3;
        let start = if fringe {
            0.015 + 0.46 * noise(key + 1)
        } else {
            0.02 + 0.32 * noise(key + 1)
        };
        let length = 0.72 + 0.25 * noise(key + 2);
        let lift = 0.071 + 0.063 * noise(key + 3);
        let turn = noise(key + 4) - 0.5;
        let width = 0.005 + 0.003 * noise(key + 5);
        let offset = cut.vertices.len() as u32;
        cut.sheet([1, 14], (seed * 255.) as u8, 0.51, true, |u, t| {
            let s = t * length;
            let drift = 0.12 * turn * (PI * t).sin();
            let guide = |a| {
                if fringe {
                    lob::sweep(a, s, seed)
                } else {
                    lob::fall(side, a, s, seed, false)
                }
            };
            let a = start + drift;
            let p = guide(a);
            let across = (guide(a + 0.01) - guide(a - 0.01)).normalize_or(Vec3::Z);
            let n = if fringe {
                Vec3::Z
            } else {
                vec3(p.x, p.y.max(0.), p.z).normalize_or(Vec3::Y)
            };
            p + n * (lift * (PI * t).sin()) + across * (width * (u - 0.5))
        });
        cut.portrait.push((offset, [1, 14], [1, 14]));
    }
}

// Follow the same comb as the structural locks, allowing neighbouring
// fibres to cross and settle at different heights. Coordinates are in
// scalp radii; the caller retains the measured root and knot radii.
pub(crate) fn strand_guide(local: Vec3, seed: f32, turn: f32, t: f32) -> Vec3 {
    let part = -0.284;
    let side = (local.x - part - (0.82 - local.z) * 0.15).signum();
    let front = side > 0. && local.z > 0.67 && local.x < 0.52;
    let wander = (PI * t).sin();
    let drift = 0.093 * turn * wander;
    let reach = 0.77 + 0.17 * seed;
    let u = if front {
        (0.83 - local.z).clamp(0.02, 0.21) * 2.4
    } else {
        ((0.825 - local.z) / 1.495).clamp(0.01, 0.52)
    };
    let start = if front {
        ((local.x - part) * 0.26).clamp(0., 0.2)
    } else {
        ((local.x - part).abs() * 0.54).min(0.32)
    };
    let guide = |u, s| {
        if front {
            lob::sweep(u, s, seed)
        } else {
            lob::fall(side, u, s, seed, false)
        }
    };
    let progress = t * (1. - 0.44 * (1. - t).powi(2));
    let path = guide(u + drift, start + (reach - start) * progress);
    let normal = if front {
        Vec3::Z
    } else {
        vec3(path.x, path.y.max(0.), path.z).normalize_or(Vec3::Y)
    };
    // The root is on a measured face triangle. Carry the offset
    // from its nearest guide along the scalp before letting the
    // section settle, so the first knot does not cut across the arc.
    let release = (1. - t * 2.4).max(0.);
    let rise = (0.018 + 0.041 * seed) * wander + 0.018 * turn * t;
    let settled = path + normal * rise;
    if release == 0. {
        return settled;
    }
    let lead = settled + (local - guide(u, start)) * release.powi(2);
    // Retain the initial standoff over the measured forehead. Release
    // the correction before the guide turns down towards the jaw.
    let outward = local.normalize_or(Vec3::Y);
    let clearance = 0.031 * (1. - 5. * t).max(0.);
    let limit = (clearance - (lead - local).dot(outward)).max(0.);
    return lead + outward * (limit * (t * 13.).min(1.) * (1. - 3.8 * t).clamp(0., 1.));
}
