//! Water particle motion and evolving sea state. Both use the game's water clock.
use crate::waves::SeaState;
use std::sync::OnceLock;

pub const DEPTH: u8 = 1;
pub const ACTION: u8 = 2;
pub const WIND: u8 = 4;
pub const COAST: u8 = 8;
pub const DRIFT: u8 = 16;
pub const WAKES: u8 = 32;
pub const SEDIMENT: u8 = 64;
pub const ALL: u8 = 127;
const FLAGS: [(&str, u8); 8] = [
    ("--no-water-transport", ALL),
    ("--no-wave-depth", DEPTH),
    ("--no-wave-action", ACTION),
    ("--no-wind-history", WIND),
    ("--no-coastal-waves", COAST),
    ("--no-coastal-flow", DRIFT),
    ("--no-wake-feedback", WAKES),
    ("--no-sediment", SEDIMENT),
];
pub fn is_switch(s: &str) -> bool {
    FLAGS.iter().any(|(name, _)| s == *name)
}
fn parse(args: impl IntoIterator<Item = String>) -> u8 {
    let mut flags = ALL;
    for arg in args {
        match arg.as_str() {
            "--no-water-physics" => flags = 0,
            "--water-physics" => flags = ALL,
            "--no-water-current" => flags &= !ACTION,
            _ => {
                for (name, bit) in FLAGS {
                    if arg == name {
                        flags &= !bit;
                    }
                }
            }
        }
    }
    flags
}
pub fn enabled() -> u8 {
    static FLAGS_ON: OnceLock<u8> = OnceLock::new();
    *FLAGS_ON.get_or_init(|| parse(std::env::args()))
}

/// Evaluate a candidate launch without initializing the process-wide mask.
/// The transport group stays available while any component is enabled.
pub fn launch_options(args: &[String]) -> impl Iterator<Item = (&'static str, bool)> + use<> {
    let mask = parse(args.iter().cloned());
    FLAGS.into_iter().map(move |(off, bits)| {
        (off.trim_start_matches("--no-"), mask & bits != 0)
    })
}

/// Linear finite-depth orbital transfer from the surface to a point d metres
/// below it. Evaluate cosh and sinh ratios in decaying exponentials even in
/// very deep water. The vertical velocity vanishes at the bed.
pub fn orbital(k: f64, h: f64, d: f64) -> [f64; 2] {
    let h = h.max(0.001);
    let d = d.clamp(0., h);
    let a = (-k * d).exp();
    if k * h > 16. && d < h * 0.9 {
        return [a, a];
    }
    let bottom = (-2. * k * h).exp();
    let reflected = (-k * (2. * h - d)).exp();
    [
        (a + reflected) / (1. + bottom),
        (a - reflected) / (1. - bottom).max(1e-12),
    ]
}

/// Spectral moments of one FFT cascade. Direction includes spreading, so
/// opposing wave trains cancel in the drift even when variance is large.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Band {
    pub k: f64,
    pub variance: f64,
    pub direction: [f64; 2],
}
impl Band {
    pub fn stokes(self, weight: f64, d: f64) -> [f64; 2] {
        let speed = 2.
            * self.variance
            * weight
            * weight
            * self.k
            * (9.81 * self.k).sqrt()
            * (-2. * self.k * d.max(0.)).exp();
        self.direction.map(|v| v * speed)
    }
}

/// Compressed adjustment times for playable weather transitions (seconds).
/// Smooth squared wind speed (stress proxy) and swell variance. Rebuild the
/// existing spectrum only at discrete intervals, never at frame rate.
#[derive(Default)]
pub struct WindHistory {
    previous: Option<(f64, SeaState)>,
    target: Option<SeaState>,
}
impl WindHistory {
    pub fn ready(&self, time: f64) -> bool {
        self.previous
            .is_none_or(|(t, _)| time < t || time - t >= 4.)
    }
    pub fn due(&self, time: f64) -> bool {
        self.previous
            .is_none_or(|(t, s)| time < t || (Some(s) != self.target && time - t >= 4.))
    }
    pub fn evolve(&mut self, time: f64, mut target: SeaState) -> SeaState {
        let goal = target;
        if let Some((t, old)) = self.previous
            && time >= t
        {
            let dt = time - t;
            let energy = |a: f64, b: f64, scale: f64, eps: f64| {
                let tau = scale * if b > a { 35.0 } else { 110.0 };
                let e = b * b + (a * a - b * b) * (-dt / tau).exp();
                let v = e.max(0.).sqrt();
                if (v - b).abs() < eps { b } else { v }
            };
            for (u, v) in [
                (&mut target.bay, old.bay),
                (&mut target.pacific, old.pacific),
            ] {
                u.u10 = energy(v.u10, u.u10, 1., 0.08);
                let a = u.dir - v.dir;
                let delta = a.sin().atan2(a.cos());
                if delta.abs() > 0.01 && dt < 180. {
                    u.dir = v.dir + delta * (1. - (-dt / 25.).exp());
                }
            }
            target.swell.hs = energy(old.swell.hs, target.swell.hs, 3., 0.02);
            target.swell.tp = energy(old.swell.tp, target.swell.tp, 3., 0.05);
            target.storm = energy(old.storm, target.storm, 1., 0.01);
        }
        self.target = Some(goal);
        self.previous = Some((time, target));
        target
    }
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// (iteration 2, current) the wind sea's amplitude gain per cascade on the
/// Golden Gate's tidal jet for a current (m/s, + flood): wave action conserved
/// on a current along the waves (Longuet-Higgins and Stewart 1961, J. Fluid
/// Mech. 10(4), 529: a/a0 = c0 / sqrt(c (c + 2U)), c = c0 (1 + sqrt(1 + 4U/c0)) / 2,
/// deep water), for each cascade's middle wavelength and the bay's wind sea
/// (`waves::BAY_DIR`) against the flood's axis (`climate::current_axis_deg`).
/// Against the ebb the short waves steepen toward blocking and break: the gain
/// is held to `DOPPLER_MAX` (INFERRED: past it the crests spill). Cascade 0
/// (the swell) and 3 (the ripples, which the wind remakes in seconds) keep 1.
pub fn doppler_gain(current: f64) -> [f64; 4] {
    wave_action(current, crate::waves::BAY_DIR)
}

/// Resolve the current against the evolving direction of the local wind sea.
pub fn wave_action(current: f64, direction: f64) -> [f64; 4] {
    use crate::waves::CUT_M;
    let a = crate::climate::current_axis_deg().to_radians();
    let flood = (a.sin(), -a.cos()); // compass to (x east, z south)
    let u = current * (flood.0 * direction.cos() + flood.1 * direction.sin());
    let mut g = [1.0; 4];
    for (c, gc) in g.iter_mut().enumerate().take(3).skip(1) {
        let lam = (CUT_M[c] * CUT_M[c + 1]).sqrt();
        let c0 = (9.81 * lam / std::f64::consts::TAU).sqrt();
        let q = 1.0 + 4.0 * u / c0;
        *gc = if q <= 0.0 {
            DOPPLER_MAX
        } else {
            let cc = 0.5 * c0 * (1.0 + q.sqrt());
            (c0 / (cc * (cc + 2.0 * u)).max(1e-6).sqrt()).clamp(0.5, DOPPLER_MAX)
        };
    }
    g
}

/// (current) the most the ebb steepens the wind sea (INFERRED: see `doppler_gain`).
pub const DOPPLER_MAX: f64 = 2.0;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_seven_on_and_individually_reversible() {
        assert_eq!(parse([]), ALL);
        for (flag, bit) in FLAGS {
            assert_eq!(parse([flag.to_owned()]), ALL & !bit);
        }
        assert_eq!(parse(["--no-water-physics".into()]), 0);
    }
    #[test]
    fn deep_swell_survives_short_chop_and_the_bed_is_impermeable() {
        let swell = orbital(0.04, 100., 8.);
        let chop = orbital(1.5, 100., 8.);
        assert!(swell[0] > 0.7 && chop[0] < 0.00001);
        assert_eq!(orbital(0.2, 5., 0.), [1., 1.]);
        assert_eq!(orbital(0.2, 5., 5.)[1], 0.);
        assert!(orbital(0.2, 5., 5.)[0] > 0.6);
        assert!(orbital(12., 4000., 3999.).iter().all(|v| v.is_finite()));
    }
    #[test]
    fn stokes_follows_energy_and_wave_action_reverses_with_the_tide() {
        let band = Band {
            k: 0.2,
            variance: 0.1,
            direction: [1., 0.],
        };
        let drift = band.stokes(1., 0.);
        assert!(drift[0] > 0. && drift[1] == 0.);
        assert_eq!(band.stokes(0.5, 0.)[0], drift[0] * 0.25);
        assert!(band.stokes(1., 10.)[0] < drift[0] * 0.02);
        assert!(doppler_gain(0.).iter().all(|g| (g - 1.).abs() < 1e-12));
        assert!(doppler_gain(-1.)[1] > 1. && doppler_gain(1.)[1] < 1.);
        assert!(doppler_gain(-4.)[2] <= DOPPLER_MAX);
        let reverse = crate::waves::BAY_DIR + std::f64::consts::PI;
        assert!((wave_action(1., reverse)[1] - doppler_gain(-1.)[1]).abs() < 1e-10);
    }
    #[test]
    fn sea_remembers_wind_and_resets_on_rewind() {
        let calm = crate::waves::sea_state(8., [0., 0.], 0.);
        let storm = crate::waves::sea_state(8., [20., 1.], 4.);
        let mut h = WindHistory::default();
        assert_eq!(h.evolve(0., calm), calm);
        let growing = h.evolve(15., storm);
        assert!(growing.bay.u10 > calm.bay.u10 && growing.bay.u10 < storm.bay.u10);
        assert!(!h.due(16.) && h.due(19.));
        let fading = h.evolve(30., calm);
        assert!(fading.bay.u10 < growing.bay.u10 && fading.bay.u10 > calm.bay.u10);
        assert_eq!(h.evolve(0., storm), storm);
        assert!(!h.due(200.));
    }
}
