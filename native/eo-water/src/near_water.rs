//! A moving window of the marine water column. Distances in metres, time in
//! seconds. The FFT supplies incident waves. Only perturbations from bodies
//! propagate here, so the two solvers never integrate the same wave twice.
use crate::transport::{Band, COAST, DRIFT, SEDIMENT, WAKES};
pub const SIDE: usize = 16;
pub const COUNT: usize = SIDE * SIDE;
const DX: f64 = 2.;
const G: f64 = 9.81;

#[derive(Default, Clone, Copy)]
struct Cell {
    depth: f64,
    eta: f64,
    // Face velocities on the east and south faces.
    u: f64,
    v: f64,
    drift: [f64; 2],
    back: [f64; 2],
    tide: [f64; 2],
    stir: f64,
    mud: f64,
    turbulence: f64,
    gain: f64,
    phase: [f64; 2],
    fade: f64,
}
#[derive(Default, Clone, Copy)]
pub struct Local {
    pub height: f64,
    pub velocity: [f64; 2],
    pub phase: [f64; 2],
    pub gain_delta: f64,
    pub silt: f64,
    pub turbulence: f64,
}

/// Shared with water_common.wgsl. The GPU gets only the resolved surface.
pub struct Surface {
    pub origin: [f32; 2],
    pub cells: [[f32; 4]; COUNT],
}
pub struct Window {
    origin: [i32; 2],
    cells: [Cell; COUNT],
    pub surface: Surface,
    last: Option<(Band, f64, u8, i32)>,
}
impl Default for Window {
    fn default() -> Self {
        Self {
            origin: [0; 2],
            cells: [Cell::default(); COUNT],
            surface: Surface {
                origin: [0.; 2],
                cells: [[0.; 4]; COUNT],
            },
            last: None,
        }
    }
}
fn index(x: i32, z: i32) -> Option<usize> {
    (x >= 0 && x < SIDE as i32 && z >= 0 && z < SIDE as i32).then(|| z as usize * SIDE + x as usize)
}
fn coords(i: usize) -> (i32, i32) {
    ((i % SIDE) as i32, (i / SIDE) as i32)
}
// Solve omega² = g k tanh(k h), starting with the larger of the deep- and
// shallow-water limits. Return phase slowness ratio and wave-action shoaling.
fn dispersion(k0: f64, h: f64) -> (f64, f64) {
    let y = k0 * h;
    if y > 6. || y <= 0. {
        return (1., 1.);
    }
    let mut x = y.max(y.sqrt());
    for _ in 0..3 {
        let t = x.tanh();
        x -= (x * t - y) / (t + x * (1. - t * t));
    }
    let group_ratio = (1. + 2. * x / (2. * x).sinh()) * y / x;
    (x / y, 1. / group_ratio.sqrt())
}
impl Window {
    /// Retain overlap in world space, including the sediment and momentum.
    /// Sample terrain on entry, on a tide change or as new rows scroll in.
    pub fn prepare(
        &mut self,
        p: [f64; 2],
        band: Band,
        tide: f64,
        flags: u8,
        depth: impl Fn(f64, f64) -> f64,
    ) {
        let origin = p.map(|x| (x / DX).round() as i32 - SIDE as i32 / 2);
        // Re-query newly submerged or exposed cells when the tide moves
        // by a significant fraction of the 5 cm wet/dry threshold.
        let level = (crate::tide::offset_m() * 40.).round() as i32;
        let refresh = self.last.is_some_and(|last| level != last.3);
        let key = (band, (tide * 40.).round() / 40., flags, level);
        if self.origin == origin && self.last == Some(key) {
            return;
        }
        let old = self.origin;
        let point = |x: i32, z: i32| [(origin[0] + x) as f64 * DX, (origin[1] + z) as f64 * DX];
        if self.last.is_none() || self.origin != origin || refresh {
            self.cells = std::array::from_fn(|i| {
                let (x, z) = coords(i);
                if let Some(j) = index(x + origin[0] - old[0], z + origin[1] - old[1])
                    .filter(|_| self.last.is_some())
                {
                    let mut retained = self.cells[j];
                    if refresh {
                        let [px, pz] = point(x, z);
                        retained.depth = depth(px, pz).max(0.);
                    }
                    retained
                } else {
                    let [px, pz] = point(x, z);
                    Cell {
                        depth: depth(px, pz).max(0.),
                        ..Default::default()
                    }
                }
            });
            self.origin = origin;
            self.surface.origin = point(0, 0).map(|a| a as f32);
        }
        self.last = Some(key);
        let hs = 4. * band.variance.sqrt();
        let [ex, ez] = band.direction;
        let speed = ex.hypot(ez).max(1e-8);
        let (ex, ez) = (ex / speed, ez / speed);
        let slow: [(f64, f64); COUNT] =
            std::array::from_fn(|i| dispersion(band.k, self.cells[i].depth));
        for i in 0..COUNT {
            let (x, z) = coords(i);
            let [px, pz] = point(x, z);
            let mut c = self.cells[i];
            let h = c.depth;
            if h < 0.05 {
                self.cells[i] = Cell::default();
                continue;
            }
            let edge = x.min(z).min(SIDE as i32 - 1 - x.max(z));
            c.fade = (edge as f64 / 3.).min(1.);
            c.tide = crate::current::velocity(px, pz, tide, h, 0.5 * h);
            let (ratio, shoal) = slow[i];
            // Significant height limited by breaking. This is an envelope
            // approximation, not a hard clip on each individual crest.
            let limit = 0.78 * h;
            let breaking = ((shoal * hs / limit - 0.55) / 0.45).clamp(0., 1.);
            c.gain = 0.;
            c.phase = [0.; 2];
            if flags & COAST != 0 && hs > 0. {
                c.gain = shoal.min(limit / hs).min(1.8) - 1.;
                // Ray travel time across the up-wave cells. Lateral differences
                // in phase delay refract the wavefront towards shallow water.
                let mut lag = 0.;
                for n in 0..4 {
                    let sx = x - (ex * n as f64).round() as i32;
                    let sz = z - (ez * n as f64).round() as i32;
                    if let Some(j) = index(sx, sz) {
                        lag += DX * (slow[j].0 - 1.);
                    }
                }
                let scale = (0.65 / band.k.max(0.01)).min(4.);
                let lag = scale * (lag / scale).tanh();
                c.phase = [ex * lag, ez * lag];
            }
            let depth_at = |x, z| index(x, z).map_or(h, |j| self.cells[j].depth);
            let gx = depth_at(x - 1, z) - depth_at(x + 1, z);
            let gz = depth_at(x, z - 1) - depth_at(x, z + 1);
            let slope = gx.hypot(gz).max(0.05);
            let (nx, nz) = (gx / slope, gz / slope);
            let incidence = (nx * ex + nz * ez).max(0.);
            let along = nz * ex - nx * ez;
            // Simplified breaking-wave momentum transfer. The undertow
            // balances the depth-integrated onshore wave mass flux.
            let hrms = hs * (1. + c.gain) / 2f64.sqrt();
            let flux = hrms * hrms * (G * band.k).sqrt() * ratio / (8. * h);
            let return_speed = (flux * incidence).min(0.9);
            let along_speed = if flags & DRIFT != 0 {
                (0.45 * (G * h).sqrt() * breaking * incidence * along).clamp(-1.2, 1.2)
            } else {
                0.
            };
            c.drift = [nz * along_speed, -nx * along_speed];
            c.back = if flags & DRIFT != 0 {
                [-nx * return_speed, -nz * return_speed]
            } else {
                [0.; 2]
            };
            let bed_speed =
                0.5 * hrms * (G * band.k).sqrt() / ((band.k * ratio * h).min(20.).sinh().max(0.05));
            // Relative sediment concentration. Threshold and settling are
            // gameplay calibration, not sediment measurements for this cell.
            let shear = bed_speed.powi(2) + 0.12 * (c.tide[0].powi(2) + c.tide[1].powi(2));
            c.stir = ((shear - 0.05).max(0.) * 0.20 + 0.08 * breaking).min(0.35) / h.max(1.);
            self.cells[i] = c;
        }
    }

    fn stencil(&self, p: [f64; 2]) -> Option<[(usize, f64); 4]> {
        let x = p[0] / DX - self.origin[0] as f64;
        let z = p[1] / DX - self.origin[1] as f64;
        if !(0.0..(SIDE - 1) as f64).contains(&x) || !(0.0..(SIDE - 1) as f64).contains(&z) {
            return None;
        }
        let i = z as usize * SIDE + x as usize;
        let (a, b) = (x.fract(), z.fract());
        Some([
            (i, (1. - a) * (1. - b)),
            (i + 1, a * (1. - b)),
            (i + SIDE, (1. - a) * b),
            (i + SIDE + 1, a * b),
        ])
    }

    /// A displaced-volume dipole. Put equal and opposite volumes at the
    /// leading and trailing edges, including across cell boundaries.
    pub fn displace(&mut self, p: [f64; 2], v: [f64; 2], area: f64, dt: f64, flags: u8) {
        let speed = v[0].hypot(v[1]);
        if speed < 0.15 || area <= 0. {
            return;
        }
        let side =
            |sign: f64| self.stencil([p[0] + sign * v[0] / speed, p[1] + sign * v[1] / speed]);
        let (Some(a), Some(b)) = (side(1.), side(-1.)) else {
            return;
        };
        let dh = 0.35 * (area * speed).min(12.) * dt / (DX * DX);
        let wet = |cells: &[(usize, f64)]| {
            cells
                .iter()
                .filter(|(i, _)| self.cells[*i].depth > 0.)
                .map(|(_, w)| w)
                .sum::<f64>()
        };
        let (front, back) = (wet(&a), wet(&b));
        if front.min(back) < 0.001 {
            return;
        }
        for (cells, sign, sum) in [(a, 1., front), (b, -1., back)] {
            for (i, w) in cells {
                let c = &mut self.cells[i];
                if c.depth == 0. {
                    continue;
                }
                if flags & WAKES != 0 {
                    c.eta += sign * dh * w / sum;
                }
                if flags & SEDIMENT != 0 {
                    c.turbulence = (c.turbulence + dh * w * 3.).min(1.);
                }
            }
        }
    }

    /// Linear staggered shallow-water update. At 60 Hz with the 6 m effective
    /// depth cap, sqrt(g h) dt/dx <= 0.064. Outgoing waves die in a sponge.
    pub fn step(&mut self, dt: f64, flags: u8) {
        let r = dt / DX;
        let face = |a: Cell, b: Cell| a.depth.min(b.depth).min(6.);
        let mut change = [[0.; 3]; COUNT];
        for i in 0..COUNT {
            let a = self.cells[i];
            if a.depth == 0. {
                continue;
            }
            for (axis, j) in [(0, i + 1), (1, i + SIDE)] {
                let boundary = j >= COUNT || (axis == 0 && j % SIDE == 0);
                if boundary || self.cells[j].depth <= 0. {
                    if axis == 0 {
                        self.cells[i].u = 0.;
                    } else {
                        self.cells[i].v = 0.;
                    }
                    continue;
                }
                let b = self.cells[j];
                let h = face(a, b);
                let prev = if axis == 0 { a.u } else { a.v };
                let vel = (prev - G * r * (b.eta - a.eta)) * (1. - dt * (0.5 + 8. * (1. - a.fade)));
                if axis == 0 {
                    self.cells[i].u = vel;
                } else {
                    self.cells[i].v = vel;
                }
                let volume = r * h * vel;
                change[i][0] -= volume;
                change[j][0] += volume;
                if flags & SEDIMENT != 0 {
                    // Upwind transport with a small diffusive mixing term.
                    let adv = (vel + a.tide[axis] + a.drift[axis] + a.back[axis]).clamp(-5., 5.);
                    let flux =
                        |x: f64, y: f64| r * (adv * if adv > 0. { x } else { y } + 0.08 * (x - y));
                    let mud = flux(a.mud, b.mud);
                    let turb = flux(a.turbulence, b.turbulence);
                    change[i][1] -= mud;
                    change[j][1] += mud;
                    change[i][2] -= turb;
                    change[j][2] += turb;
                }
            }
        }
        for (i, c) in self.cells.iter_mut().enumerate() {
            let [dh, dm, dturb] = change[i];
            let limit = (0.39 * c.depth).min(0.45);
            c.eta = ((c.eta + dh) * (1. - dt * 8. * (1. - c.fade))).clamp(-limit, limit);
            if flags & SEDIMENT != 0 && c.depth > 0. {
                c.turbulence = ((c.turbulence + dturb) * (1. - dt / 2.5)).clamp(0., 1.);
                let lift = c.stir + 0.45 * c.turbulence / (1. + c.depth * c.depth);
                c.mud = (c.mud + dm + dt * (lift * (1. - c.mud) - c.mud * 0.025)).clamp(0., 1.);
            }
            self.surface.cells[i] =
                [c.eta, c.gain, c.phase[0], c.phase[1]].map(|x| (x * c.fade) as f32);
        }
    }

    pub fn read(&self, p: [f64; 2], submerged: f64) -> Local {
        let mut out = Local::default();
        let Some(stencil) = self.stencil(p) else {
            return out;
        };
        for (i, w) in stencil {
            let c = self.cells[i];
            if c.depth <= 0. || c.fade == 0. {
                continue;
            }
            let w = w * c.fade;
            out.height += w * c.eta;
            out.gain_delta += w * c.gain;
            out.silt += w * c.mud;
            out.turbulence += w * c.turbulence;
            let wave = (-0.5 * submerged.max(0.)).exp();
            let uv = [
                (c.u + self.cells[i - 1].u) * 0.5,
                (c.v + self.cells[i - SIDE].v) * 0.5,
            ];
            for j in 0..2 {
                out.velocity[j] += w
                    * (wave * uv[j]
                        + c.drift[j]
                        + c.back[j] * 2. * (submerged / c.depth).clamp(0., 1.));
                out.phase[j] += w * c.phase[j];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::ALL;
    const DT: f64 = 1. / 60.;
    const SWELL: Band = Band {
        k: 0.025,
        variance: 0.16,
        direction: [0.8, 0.6],
    };
    #[test]
    fn crests_refract_shoal_and_break_on_a_sloping_bed() {
        let mut w = Window::default();
        w.prepare([0.; 2], SWELL, 0., ALL, |x, _| 3. - x * 0.28);
        w.step(DT, ALL);
        let outer = w.read([-8., 0.], 0.);
        let inner = w.read([6., 0.], 0.);
        // In 5.24 m, short-period waves still have group speed above
        // their deep-water value, whereas the long swell has slowed down.
        assert!(dispersion(0.08, 5.24).1 < 1.);
        assert!(outer.gain_delta > 0.);
        assert!(inner.phase[0] > outer.phase[0] && inner.phase[1] > 0.);
        assert!((1. + inner.gain_delta) * 1.6 <= 0.78 * (3. - 6. * 0.28) + 1e-8);
        assert!(inner.velocity[1] > 0. && w.read([6., 0.], 1.3).velocity[0] < 0.);
        assert!(inner.silt > 0.);
    }
    #[test]
    fn displacement_conserves_volume_and_waves_never_cross_a_dry_strip() {
        let mut w = Window::default();
        w.prepare([0.; 2], Band::default(), 0., ALL, |x, _| {
            if x == 6. { 0. } else { 4. }
        });
        w.displace([0.5, 0.], [4., 0.], 2., DT, ALL);
        assert!(w.cells.iter().map(|c| c.eta).sum::<f64>().abs() < 1e-10);
        let mut peak = 0f64;
        for _ in 0..180 {
            w.step(DT, ALL);
            peak = peak.max(w.read([-6., 0.], 0.).velocity[0].abs());
            assert_eq!(w.read([8., 0.], 0.).height, 0.);
        }
        assert!(peak > 0.0001);
        let before = w.read([0., 0.], 0.);
        assert!(before.turbulence > 0. && before.silt > 0.);
        w.prepare([2., 0.], Band::default(), 0., ALL, |_, _| 4.);
        assert_eq!(w.read([0., 0.], 0.).height, before.height);
        w.prepare([100., 0.], Band::default(), 0., ALL, |_, _| 4.);
        w.step(DT, ALL);
        assert_eq!(w.read([100., 0.], 0.).silt, 0.);
        assert!(w.surface.cells.iter().all(|v| v[0] == 0.));
    }
    #[test]
    fn a_moving_window_stays_finite_with_continuous_sources() {
        use crate::transport::{ALL, Band};
        use std::{hint::black_box, time::Instant};
        let mut w = Window::default();
        let mut steady = Vec::new();
        let mut moving = Vec::new();
        let band = Band {
            k: 0.05,
            variance: 0.16,
            direction: [0.9, 0.42],
        };
        let mut last = 0.;
        let [x, z] = crate::current::JET_ORIGIN.map(|x| x / crate::current::chart_scale());
        for i in 0..12000 {
            let p = [x + (i as f64) * 0.1, z];
            let t = Instant::now();
            w.prepare(p, band, -1.1, ALL, |_, z0| (3. + (z0 - z) * 0.2).max(0.));
            for speed in [1.5, 4., 7.] {
                w.displace([p[0], p[1] + speed], [speed, 0.], 1.2, DT, ALL);
            }
            w.step(DT, ALL);
            for j in 0..11 {
                let s = black_box(w.read([p[0] + (j - 5) as f64, z], 1.));
                assert!(s.height.abs() <= 0.45 && s.velocity.iter().all(|v| v.is_finite()));
                assert!((0.0..=1.0).contains(&s.silt));
            }
            let us = t.elapsed().as_secs_f64() * 1e6;
            if last == w.surface.origin[0] {
                steady.push(us);
            } else {
                moving.push(us);
            }
            last = w.surface.origin[0];
        }
        for (name, mut ts) in [("steady", steady), ("scroll", moving)] {
            ts.sort_by(f64::total_cmp);
            eprintln!(
                "local water {name} ({} steps) microseconds median {:.2} p95 {:.2} peak {:.2}",
                ts.len(),
                ts[ts.len() / 2],
                ts[ts.len() * 95 / 100],
                ts.last().unwrap()
            );
        }
    }

    #[test]
    fn sediment_advects_with_the_current_then_settles() {
        let mut w = Window::default();
        let [x, z] = crate::current::JET_ORIGIN
            .map(|v| (v / crate::current::chart_scale() / DX).round() * DX);
        w.prepare([x, z], Band::default(), 0.6, ALL, |_, _| 12.);
        for _ in 0..60 {
            w.displace([x, z], [0., 5.], 2., DT, SEDIMENT);
            w.step(DT, SEDIMENT);
        }
        for _ in 0..360 {
            w.step(DT, SEDIMENT);
        }
        assert!(w.read([x + 2., z], 0.).silt > w.read([x - 2., z], 0.).silt);
        w.prepare([x, z], Band::default(), 0., ALL, |_, _| 12.);
        let mass = |w: &Window| w.cells.iter().map(|c| c.mud).sum::<f64>();
        let before = mass(&w);
        for _ in 0..3000 {
            w.step(DT, SEDIMENT);
        }
        assert!(mass(&w) < 0.5 * before);
    }
}
