//! A physical clear-sky atmosphere as pure functions: the medium, the
//! transmittance, single and multiple scattering, the sky's radiance, the
//! sun's colour through the air and the sky's irradiance, all on the same
//! model the GPU's atmosphere tables integrate (eo-render sky_atmo.wgsl and
//! sky_atmo_luts.wgsl; Hillaire 2020, "A Scalable and Production Ready Sky
//! and Atmosphere Rendering Technique", EGSR, after Bruneton and Neyret 2008).
//!
//! Units: kilometres for the medium, radiance and irradiance per unit of
//! solar illuminance at the top of the atmosphere (a white sun), three
//! channels at 680, 550 and 440 nm (Hillaire's and Bruneton's). (Evaluating
//! the channels at the dominant wavelengths of the sRGB primaries, 611 / 549 /
//! 464 nm, was tried: with one wavelength per channel the red primary's
//! negative lobe in the blue is missed and the clear sky came out lavender.)
//!
//! The medium (`Atmosphere::coastal_clear`):
//!
//! * Rayleigh scattering (5.802, 13.558, 33.1) e-3 / km at sea level, scale
//!   height 8 km (Hillaire 2020 table 1, after Bucholtz 1995, "Rayleigh-scattering
//!   calculations for the terrestrial atmosphere", Appl. Opt. 34).
//! * Aerosol: clean coastal marine air on a clear day. Aerosol optical depth
//!   0.04 at 550 nm (clean maritime AOD(500) about 0.03-0.1: Smirnov et al.
//!   2002, "Optical properties of atmospheric aerosol in maritime
//!   environments", J. Atmos. Sci. 59, 501-523), Angstrom exponent 1.0 (the
//!   coastal mix of sea salt, 0.3-0.7 in Smirnov et al., and urban fine mode,
//!   1.2-1.8), single-scattering albedo 0.95 (Dubovik et al. 2002,
//!   "Variability of absorption and optical properties of key aerosol types
//!   observed in worldwide locations", J. Atmos. Sci. 59, 590-608: oceanic
//!   0.97-0.98, urban 0.90-0.98), in a boundary layer of scale height 1.0 km
//!   (the marine layer's inversion over San Francisco is typically 0.4-1 km).
//!   Visibility at the ground (Koschmieder, 3.912 / extinction at 550 nm):
//!   3.912 / (0.040 + 0.0137) ~ 73 km, a clear day's (San Francisco's clear-day
//!   visibility is 30-80 km). The phase is the GPU's: 0.55
//!   Cornette-Shanks g 0.6 + 0.45 Henyey-Greenstein g 0.93 (an effective
//!   asymmetry of 0.78, within the maritime coarse mode's 0.75-0.8 in
//!   Dubovik et al.).
//! * Ozone: (1.881, 1.881, 0.085) e-3 / km at its peak in a 30 km tent about
//!   25 km (peak absorption = optical depth / 15 km): a column of about 300
//!   Dobson units (8.07e18 molecules / cm2) through the Chappuis band's
//!   cross-section of ~3.5e-21 cm2 at 550 nm (Serdyuchenko et al. 2014, "High
//!   spectral resolution ozone absorption cross-sections", Atmos. Meas. Tech.
//!   7, 625-636), optical depth 0.028; the red channel at the green's (the
//!   band's mean over the red primary, which peaks at 603 nm), as the GPU
//!   tables had it.
//!
//! The sun at the top of the atmosphere: the luminous solar constant 133.8
//! klx (Darula, Kittler and Gueymard 2005, "Reference luminous solar constant
//! and solar luminance for illuminance calculations", Solar Energy 79,
//! 559-565), in the colour of a 5772 K Planckian radiator (the Sun's
//! effective temperature, IAU 2015 resolution B3; chromaticity from Kim et
//! al. 2002's fit of the Planckian locus), in linear sRGB.

use crate::math::*;
use std::sync::{Mutex, OnceLock};

pub const R_GROUND_KM: f64 = 6360.0;
pub const R_TOP_KM: f64 = 6460.0;
/// The luminous solar constant (lx), Darula, Kittler and Gueymard 2005.
pub const LUMINOUS_SOLAR_CONSTANT_LX: f64 = 133_800.0;
/// The Sun's effective temperature (K), IAU 2015 resolution B3.
pub const SUN_EFFECTIVE_TEMPERATURE_K: f64 = 5772.0;
/// The channels' wavelengths (nm).
pub const CHANNEL_NM: [f64; 3] = [680.0, 550.0, 440.0];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atmosphere {
    /// Rayleigh scattering at sea level (1/km).
    pub rayleigh: Rgb,
    pub rayleigh_h_km: f64,
    /// Aerosol scattering and absorption at the ground at 550 nm (1/km).
    pub aerosol_scat: f64,
    pub aerosol_abs: f64,
    pub aerosol_h_km: f64,
    /// The aerosol's spectral factor per channel, (lambda / 550)^-alpha.
    pub aerosol_spectral: Rgb,
    /// Ozone absorption at its peak (1/km), in a tent of half width 15 km about 25 km.
    pub ozone: Rgb,
}

impl Atmosphere {
    /// Clean coastal marine air on a clear day (see the module notes).
    pub fn coastal_clear() -> Self {
        Self::coastal(COASTAL_AOD_550, COASTAL_ANGSTROM, COASTAL_SSA, COASTAL_AEROSOL_H_KM)
    }

    /// A coastal medium from an aerosol optical depth at 550 nm, an Angstrom
    /// exponent, a single-scattering albedo and the aerosol's scale height.
    pub fn coastal(aod_550: f64, angstrom: f64, ssa: f64, h_km: f64) -> Self {
        let ext = aod_550 / h_km;
        Self {
            rayleigh: RAYLEIGH_SEA_LEVEL,
            rayleigh_h_km: 8.0,
            aerosol_scat: ext * ssa,
            aerosol_abs: ext * (1.0 - ssa),
            aerosol_h_km: h_km,
            aerosol_spectral: CHANNEL_NM.map(|l| (l / 550.0).powf(-angstrom)),
            ozone: OZONE_PEAK,
        }
    }

    /// A medium between two (by `w`, 0 `a`, 1 `b`), channel by channel.
    pub fn lerp(a: &Self, b: &Self, w: f64) -> Self {
        let m3 = |x: Rgb, y: Rgb| [0, 1, 2].map(|i| mix(x[i], y[i], w));
        Self {
            rayleigh: m3(a.rayleigh, b.rayleigh),
            rayleigh_h_km: mix(a.rayleigh_h_km, b.rayleigh_h_km, w),
            aerosol_scat: mix(a.aerosol_scat, b.aerosol_scat, w),
            aerosol_abs: mix(a.aerosol_abs, b.aerosol_abs, w),
            aerosol_h_km: mix(a.aerosol_h_km, b.aerosol_h_km, w),
            aerosol_spectral: m3(a.aerosol_spectral, b.aerosol_spectral),
            ozone: m3(a.ozone, b.ozone),
        }
    }

    /// The medium the GPU tables used before this model (Hillaire's standard
    /// aerosol, 3.996e-3 / 4.4e-3 per km, scale height 1.2 km, Angstrom factors
    /// 0.76 / 1 / 1.34): `--no-phys-sky` keeps it.
    pub fn legacy() -> Self {
        Self {
            rayleigh: RAYLEIGH_SEA_LEVEL,
            rayleigh_h_km: 8.0,
            aerosol_scat: 3.996e-3,
            aerosol_abs: 4.40e-3,
            aerosol_h_km: 1.2,
            aerosol_spectral: [0.76, 1.0, 1.34],
            ozone: OZONE_PEAK,
        }
    }

    /// Scattering (Rayleigh, aerosol) and extinction at a height (km), the
    /// aerosol x `density` (the weather's haze).
    pub fn medium(&self, h_km: f64, density: f64) -> (Rgb, Rgb, Rgb) {
        let hh = h_km.max(0.0);
        let dr = (-hh / self.rayleigh_h_km).exp();
        let dm = (-hh / self.aerosol_h_km).exp() * density;
        let doz = (1.0 - (hh - 25.0).abs() / 15.0).max(0.0);
        let ray = self.rayleigh.map(|b| b * dr);
        let mie = [0, 1, 2].map(|i| self.aerosol_scat * dm * self.aerosol_spectral[i]);
        let ext = [0, 1, 2].map(|i| ray[i] + (self.aerosol_scat + self.aerosol_abs) * dm * self.aerosol_spectral[i] + self.ozone[i] * doz);
        (ray, mie, ext)
    }

    /// Extinction at 550 nm at the ground (1/km), and the visibility it gives (km, Koschmieder).
    pub fn ground_extinction_550(&self, density: f64) -> f64 {
        self.medium(0.0, density).2[1]
    }
}

pub const RAYLEIGH_SEA_LEVEL: Rgb = [5.802e-3, 13.558e-3, 33.1e-3];
pub const OZONE_PEAK: Rgb = [1.881e-3, 1.881e-3, 0.085e-3];
pub const COASTAL_AOD_550: f64 = 0.04;
pub const COASTAL_ANGSTROM: f64 = 1.0;
pub const COASTAL_SSA: f64 = 0.95;
pub const COASTAL_AEROSOL_H_KM: f64 = 1.0;

pub fn rayleigh_phase(c: f64) -> f64 {
    3.0 / (16.0 * std::f64::consts::PI) * (1.0 + c * c)
}

/// The aerosol phase the GPU uses (sky_atmo.wgsl `at_mie_phase`).
pub fn aerosol_phase(c: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let g: f64 = 0.6;
    let k = 3.0 / (8.0 * pi) * (1.0 - g * g) / (2.0 + g * g);
    let cs = k * (1.0 + c * c) / (1.0 + g * g - 2.0 * g * c).max(1e-4).powf(1.5);
    let h: f64 = 0.93;
    let hg = (1.0 - h * h) / (4.0 * pi * (1.0 + h * h - 2.0 * h * c).max(1e-5).powf(1.5));
    0.55 * cs + 0.45 * hg
}

/// Distance from radius r along cosine mu to the sphere of radius rs (the
/// nearer positive root), negative if it misses (sky_atmo.wgsl `at_sphere`).
pub fn sphere(r: f64, mu: f64, rs: f64) -> f64 {
    let b = r * mu;
    let c = r * r - rs * rs;
    let disc = b * b - c;
    if disc < 0.0 {
        return -1.0;
    }
    let s = disc.sqrt();
    let (t0, t1) = (-b - s, -b + s);
    if t0 > 0.0 { t0 } else { t1 }
}

pub fn ground_hit(r: f64, mu: f64) -> bool {
    mu < 0.0 && r * r * (mu * mu - 1.0) + R_GROUND_KM * R_GROUND_KM >= 0.0
}

/// The colour of a Planckian radiator in linear sRGB, luminance 1 (Kim et
/// al. 2002's cubic fit of the Planckian locus, 4000-25000 K, then CIE 1931
/// xyY to the sRGB primaries of IEC 61966-2-1).
pub fn planck_srgb(t: f64) -> Rgb {
    let t = t.clamp(4000.0, 25000.0);
    let x = -3.0258469e9 / (t * t * t) + 2.1070379e6 / (t * t) + 0.2226347e3 / t + 0.240390;
    let y = 3.0817580 * x * x * x - 5.87338670 * x * x + 3.75112997 * x - 0.37001483;
    xy_to_srgb(x, y)
}

/// CIE xy (luminance 1) to linear sRGB.
pub fn xy_to_srgb(x: f64, y: f64) -> Rgb {
    let (xx, yy, zz) = (x / y, 1.0, (1.0 - x - y) / y);
    [
        3.2406 * xx - 1.5372 * yy - 0.4986 * zz,
        -0.9689 * xx + 1.8758 * yy + 0.0415 * zz,
        0.0557 * xx - 0.2040 * yy + 1.0570 * zz,
    ]
}

/// The sun's colour above the atmosphere (linear sRGB, luminance 1).
pub fn sun_colour_toa() -> Rgb {
    planck_srgb(SUN_EFFECTIVE_TEMPERATURE_K)
}

const T_NH: usize = 32;
const T_NMU: usize = 128;
const T_HMAX: f64 = 100.0;
const MS_N: usize = 16;

/// The transmittance and multiple-scattering tables of one medium (and haze density).
pub struct Tables {
    pub atm: Atmosphere,
    pub density: f64,
    /// (`--sky-ground-light`) the albedo of the ground under the air, whose reflected
    /// sunlight the multiple scattering takes (`integrate_ms`); 0 leaves it out.
    pub ground: Rgb,
    /// (`--sky-fit`) the sky's luminance over its zenith's is held inside the
    /// CIE clear skies' span (`cie_clear_fit_gain`); false is the tables before.
    pub fit: bool,
    /// (`--sky-fit`) `fit_norm`'s last (sun xyz, eye m) and value.
    norm: Mutex<Option<([f64; 4], f64)>>,
    trans: Vec<Rgb>,
    ms: Vec<Rgb>,
}

fn h_of(u: f64) -> f64 {
    u * u * T_HMAX
}
fn u_of(h: f64) -> f64 {
    (h / T_HMAX).clamp(0.0, 1.0).sqrt()
}
fn mu_of(v: f64) -> f64 {
    let c = v * 2.0 - 1.0;
    c.signum() * c * c
}
fn v_of(mu: f64) -> f64 {
    0.5 + 0.5 * mu.signum() * mu.abs().sqrt()
}

impl Tables {
    pub fn new(atm: Atmosphere, density: f64) -> Self {
        Self::with_ground(atm, density, [0.0; 3])
    }

    /// The tables with the ground's reflected light in the multiple scattering
    /// (`ground`, a Lambertian albedo; `[0; 3]` is `new`).
    pub fn with_ground(atm: Atmosphere, density: f64, ground: Rgb) -> Self {
        Self::with_ground_fit(atm, density, ground, false)
    }

    /// `with_ground`, with the sky's distribution held inside the CIE clear
    /// skies' span when `fit` (`--sky-fit`, `cie_clear_fit_gain`).
    pub fn with_ground_fit(atm: Atmosphere, density: f64, ground: Rgb, fit: bool) -> Self {
        let mut t = Self { atm, density, ground, fit, norm: Mutex::new(None), trans: vec![[0.0; 3]; T_NH * T_NMU], ms: vec![[0.0; 3]; MS_N * MS_N] };
        for j in 0..T_NH {
            let h = h_of(j as f64 / (T_NH - 1) as f64);
            let r = R_GROUND_KM + h.max(0.001);
            for i in 0..T_NMU {
                let mu = mu_of(i as f64 / (T_NMU - 1) as f64);
                t.trans[j * T_NMU + i] = if ground_hit(r, mu) { [0.0; 3] } else { t.integrate_transmittance(r, mu) };
            }
        }
        for j in 0..MS_N {
            for i in 0..MS_N {
                let mu_s = (i as f64 + 0.5) / MS_N as f64 * 2.0 - 1.0;
                let v = ((j as f64 + 0.5) / MS_N as f64).max(0.002);
                let r = R_GROUND_KM + v * (R_TOP_KM - R_GROUND_KM);
                t.ms[j * MS_N + i] = t.integrate_ms(r, mu_s);
            }
        }
        t
    }

    fn integrate_transmittance(&self, r: f64, mu: f64) -> Rgb {
        let len = sphere(r, mu, R_TOP_KM).max(0.0);
        let steps = 40;
        let dt = len / steps as f64;
        let mut tau = [0.0; 3];
        for i in 0..steps {
            let t = (i as f64 + 0.5) * dt;
            let h = (r * r + t * t + 2.0 * r * mu * t).sqrt() - R_GROUND_KM;
            let e = self.atm.medium(h, self.density).2;
            for c in 0..3 {
                tau[c] += e[c] * dt;
            }
        }
        tau.map(|x| (-x).exp())
    }

    /// Transmittance from radius r along mu to the top of the atmosphere (0 into the ground).
    pub fn transmittance(&self, r: f64, mu: f64) -> Rgb {
        if ground_hit(r, mu) {
            return [0.0; 3];
        }
        let u = u_of(r - R_GROUND_KM) * (T_NH - 1) as f64;
        let v = v_of(mu.clamp(-1.0, 1.0)) * (T_NMU - 1) as f64;
        let (j0, i0) = ((u.floor() as usize).min(T_NH - 2), (v.floor() as usize).min(T_NMU - 2));
        let (fu, fv) = (u - j0 as f64, v - i0 as f64);
        let at = |j: usize, i: usize| self.trans[j * T_NMU + i];
        let (a, b, c, d) = (at(j0, i0), at(j0, i0 + 1), at(j0 + 1, i0), at(j0 + 1, i0 + 1));
        [0, 1, 2].map(|k| mix(mix(a[k], b[k], fv), mix(c[k], d[k], fv), fu))
    }

    /// Hillaire 2020 section 5.5 (sky_atmo_luts.wgsl `at_ms_main`): second order
    /// over 64 directions, isotropic, and its geometric series. With a ground albedo
    /// (`--sky-ground-light`) a direction that meets the ground also gathers the
    /// sunlight the ground reflects there (Lambertian: albedo x the sun's transmittance
    /// x its cosine / pi), the term Hillaire's table carries and Bruneton and Neyret
    /// 2008 integrate as the ground's irradiance.
    fn integrate_ms(&self, r: f64, mu_s: f64) -> Rgb {
        let sun = [(1.0 - mu_s * mu_s).max(0.0).sqrt(), mu_s, 0.0];
        let mut l2 = [0.0; 3];
        let mut fms = [0.0; 3];
        let nd = 64;
        for k in 0..nd {
            let z = 1.0 - (k as f64 + 0.5) * 2.0 / nd as f64;
            let rr = (1.0 - z * z).max(0.0).sqrt();
            let ph = k as f64 * 2.39996323;
            let dir = [rr * ph.cos(), z, rr * ph.sin()];
            let mu = dir[1];
            let mut len = sphere(r, mu, R_TOP_KM);
            let g = sphere(r, mu, R_GROUND_KM);
            if g > 0.0 {
                len = g;
            }
            let len = len.max(0.0);
            let steps = 16;
            let dt = len / steps as f64;
            let mut trans = [1.0; 3];
            for i in 0..steps {
                let t = (i as f64 + 0.5) * dt;
                let p = [dir[0] * t, r + dir[1] * t, dir[2] * t];
                let pr = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                let (ray, mie, ext) = self.atm.medium(pr - R_GROUND_KM, self.density);
                let up = [p[0] / pr, p[1] / pr, p[2] / pr];
                let ts = self.transmittance(pr, up[0] * sun[0] + up[1] * sun[1] + up[2] * sun[2]);
                for c in 0..3 {
                    let st = (-ext[c] * dt).exp();
                    let kint = (1.0 - st) / ext[c].max(1e-7);
                    let scat = ray[c] + mie[c];
                    l2[c] += trans[c] * scat * ts[c] / (4.0 * std::f64::consts::PI) * kint;
                    fms[c] += trans[c] * scat * kint;
                    trans[c] *= st;
                }
            }
            if g > 0.0 && self.ground.iter().any(|&a| a > 0.0) {
                let p = [dir[0] * len, r + dir[1] * len, dir[2] * len];
                let pr = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                let mu_g = (p[0] * sun[0] + p[1] * sun[1] + p[2] * sun[2]) / pr;
                let ts = self.transmittance(pr + 1e-3, mu_g);
                for c in 0..3 {
                    l2[c] += trans[c] * ts[c] * mu_g.max(0.0) * self.ground[c] / std::f64::consts::PI;
                }
            }
        }
        [0, 1, 2].map(|c| (l2[c] / nd as f64) / (1.0 - fms[c] / nd as f64).max(1e-3))
    }

    fn multi(&self, r: f64, mu_s: f64) -> Rgb {
        let u = ((mu_s * 0.5 + 0.5) * MS_N as f64 - 0.5).clamp(0.0, (MS_N - 1) as f64);
        let v = (((r - R_GROUND_KM) / (R_TOP_KM - R_GROUND_KM)) * MS_N as f64 - 0.5).clamp(0.0, (MS_N - 1) as f64);
        let (i0, j0) = ((u.floor() as usize).min(MS_N - 2), (v.floor() as usize).min(MS_N - 2));
        let (fu, fv) = (u - i0 as f64, v - j0 as f64);
        let at = |j: usize, i: usize| self.ms[j * MS_N + i];
        let (a, b, c, d) = (at(j0, i0), at(j0, i0 + 1), at(j0 + 1, i0), at(j0 + 1, i0 + 1));
        [0, 1, 2].map(|k| mix(mix(a[k], b[k], fu), mix(c[k], d[k], fu), fv))
    }

    /// The sky's radiance along `dir` from an eye `eye_m` metres up, per
    /// unit solar illuminance at the top of the atmosphere (a white sun), as
    /// the GPU's sky-view table integrates it (`at_view_main`, 32 steps);
    /// with `fit` (`--sky-fit`) held inside the CIE clear skies' span.
    pub fn sky_radiance(&self, dir: [f64; 3], sun: [f64; 3], eye_m: f64) -> Rgb {
        let raw = self.sky_radiance_raw(dir, sun, eye_m);
        if !self.fit {
            return raw;
        }
        let zen = luminance(self.sky_radiance_raw([0.0, 1.0, 0.0], sun, eye_m));
        let k = self.fit_norm(sun, eye_m);
        self.fitted(raw, dir, sun, eye_m, zen).map(|v| v * k)
    }

    /// (`--sky-fit`) The fit's level: the sky's horizontal illuminance before the
    /// CIE clear gain over the one after (`sky_light`'s grid, 24 rings x 48
    /// sectors), so the fit moves the light around the dome and keeps its sum.
    /// The standard fixes only the distribution (luminance over the zenith's);
    /// the model's diffuse total is inside the measured clear-sky diffuse share
    /// (`the_sky_fit_keeps_the_clear_diffuse_share`), the fit alone left it under.
    /// Remembered for the last sun and eye.
    pub fn fit_norm(&self, sun: [f64; 3], eye_m: f64) -> f64 {
        if !self.fit {
            return 1.0;
        }
        let key = [sun[0], sun[1], sun[2], eye_m];
        if let Some((k, v)) = *self.norm.lock().unwrap() {
            if k == key {
                return v;
            }
        }
        let (rings, sectors) = (24, 48);
        let pi = std::f64::consts::PI;
        let zen = luminance(self.sky_radiance_raw([0.0, 1.0, 0.0], sun, eye_m));
        let (mut raw_h, mut fit_h) = (0.0, 0.0);
        for i in 0..rings / 2 {
            let theta = (i as f64 + 0.5) / rings as f64 * pi;
            let (st, ct) = theta.sin_cos();
            for j in 0..sectors {
                let phi = (j as f64 + 0.5) / sectors as f64 * TAU;
                let d = [st * phi.cos(), ct, st * phi.sin()];
                let raw = self.sky_radiance_raw(d, sun, eye_m);
                raw_h += luminance(raw) * ct * st;
                fit_h += luminance(self.fitted(raw, d, sun, eye_m, zen)) * ct * st;
            }
        }
        let v = if fit_h > 0.0 { raw_h / fit_h } else { 1.0 };
        *self.norm.lock().unwrap() = Some((key, v));
        v
    }

    /// (`--sky-fit`) `raw` (the march along `dir`) x the CIE clear-sky gain for
    /// its luminance over the zenith's `zen`. Under the horizon the gain is the
    /// horizon's in the same azimuth (the standard stops at the horizon).
    pub fn fitted(&self, raw: Rgb, dir: [f64; 3], sun: [f64; 3], eye_m: f64, zen: f64) -> Rgb {
        let l = if dir[1] >= 0.0 {
            luminance(raw)
        } else {
            let h = (dir[0] * dir[0] + dir[2] * dir[2]).sqrt().max(1e-9);
            luminance(self.sky_radiance_raw([dir[0] / h, 0.0, dir[2] / h], sun, eye_m))
        };
        let g = cie_clear_fit_gain(l / zen.max(1e-30), dir, sun);
        raw.map(|v| v * g)
    }

    /// The march alone (`sky_radiance` without the fit).
    pub fn sky_radiance_raw(&self, dir: [f64; 3], sun: [f64; 3], eye_m: f64) -> Rgb {
        let r = R_GROUND_KM + eye_m.max(1.0) * 0.001;
        let mu = dir[1];
        let mut len = sphere(r, mu, R_TOP_KM);
        let g = sphere(r, mu, R_GROUND_KM);
        if g > 0.0 {
            len = g;
        }
        let len = len.clamp(0.0, 1200.0);
        let steps = 32;
        let cth = dir[0] * sun[0] + dir[1] * sun[1] + dir[2] * sun[2];
        let (pr_, pm_) = (rayleigh_phase(cth), aerosol_phase(cth));
        let mut lum = [0.0; 3];
        let mut trans = [1.0; 3];
        let mut t_prev = 0.0;
        for i in 0..steps {
            let f = (i as f64 + 0.5) / steps as f64;
            let t = len * f * f;
            let f1 = (i as f64 + 1.0) / steps as f64;
            let t_next = len * f1 * f1;
            let dt = t_next - t_prev;
            t_prev = t_next;
            let p = [dir[0] * t, r + dir[1] * t, dir[2] * t];
            let pr = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            let (ray, mie, ext) = self.atm.medium(pr - R_GROUND_KM, self.density);
            let up = [p[0] / pr, p[1] / pr, p[2] / pr];
            let mus = up[0] * sun[0] + up[1] * sun[1] + up[2] * sun[2];
            let ts = self.transmittance(pr, mus);
            let ms = self.multi(pr, mus);
            for c in 0..3 {
                let single = (ray[c] * pr_ + mie[c] * pm_) * ts[c];
                let multi = (ray[c] + mie[c]) * ms[c];
                let st = (-ext[c] * dt).exp();
                let kint = (1.0 - st) / ext[c].max(1e-7);
                lum[c] += trans[c] * (single + multi) * kint;
                trans[c] *= st;
            }
        }
        lum
    }

    /// The direct sun's transmittance to a height (m) for a sun at `sun_y`
    /// (sine of its altitude); zero where the planet hides it.
    pub fn sun_transmittance(&self, h_m: f64, sun_y: f64) -> Rgb {
        self.transmittance(R_GROUND_KM + h_m.max(1.0) * 0.001, sun_y)
    }
}

/// The tables for a medium and density, cached (the last few asked for).
pub fn tables(atm: &Atmosphere, density: f64) -> std::sync::Arc<Tables> {
    tables_with_ground(atm, density, [0.0; 3])
}

/// `tables` with the ground's reflected light in the multiple scattering
/// (`--sky-ground-light`, `Tables::with_ground`), cached by the albedo too.
pub fn tables_with_ground(atm: &Atmosphere, density: f64, ground: Rgb) -> std::sync::Arc<Tables> {
    tables_fit(atm, density, ground, false)
}

/// `tables_with_ground` with the CIE clear-sky fit when `fit` (`--sky-fit`), cached by it too.
pub fn tables_fit(atm: &Atmosphere, density: f64, ground: Rgb, fit: bool) -> std::sync::Arc<Tables> {
    static CACHE: OnceLock<Mutex<Vec<std::sync::Arc<Tables>>>> = OnceLock::new();
    let c = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut v = c.lock().unwrap();
    if let Some(t) = v.iter().find(|t| t.atm == *atm && t.density == density && t.ground == ground && t.fit == fit) {
        return t.clone();
    }
    let t = std::sync::Arc::new(Tables::with_ground_fit(*atm, density, ground, fit));
    v.push(t.clone());
    if v.len() > 6 {
        v.remove(0);
    }
    t
}

/// SH9 basis (real, l <= 2), the order of `LookFrame::env_sh`.
fn sh_basis(d: [f64; 3]) -> [f64; 9] {
    let [x, y, z] = d;
    [
        0.282095,
        0.488603 * y,
        0.488603 * z,
        0.488603 * x,
        1.092548 * x * y,
        1.092548 * y * z,
        0.315392 * (3.0 * z * z - 1.0),
        1.092548 * x * z,
        0.546274 * (x * x - y * y),
    ]
}

/// The clear sky's light at the ground for a sun direction, per unit solar
/// illuminance at the top of the atmosphere (a white sun):
#[derive(Clone, Copy, Debug)]
pub struct SkyLight {
    /// the direct beam's transmittance (irradiance on a normal to the sun).
    pub sun: Rgb,
    /// the sky's irradiance on a horizontal surface.
    pub sky_h: Rgb,
    /// the cosine-convolved SH9 of the sky (upper hemisphere) and of the
    /// ground below the horizon (a Lambertian ground of `ground_albedo` under
    /// the sun and the sky): E(n) = sum c_i Y_i(n).
    pub sh: [Rgb; 9],
    /// the ground's share of `sh` alone (the sky's is `sh` less it).
    pub sh_ground: [Rgb; 9],
}

/// Integrate the sky's light at the ground (24 x 48 directions, the upper half marched).
pub fn sky_light(t: &Tables, sun: [f64; 3], ground_albedo: Rgb) -> SkyLight {
    let rings = 24;
    let sectors = 48;
    let pi = std::f64::consts::PI;
    let ts = t.sun_transmittance(2.0, sun[1]);
    let mut sky_c = [[0.0; 3]; 9];
    let mut gnd_c = [0.0; 9];
    let mut sky_h = [0.0; 3];
    let dw = (pi / rings as f64) * (TAU / sectors as f64);
    let zen = luminance(t.sky_radiance_raw([0.0, 1.0, 0.0], sun, 2.0));
    let fit_k = t.fit_norm(sun, 2.0);
    for i in 0..rings {
        let theta = (i as f64 + 0.5) / rings as f64 * pi;
        let (st, ct) = theta.sin_cos();
        for j in 0..sectors {
            let phi = (j as f64 + 0.5) / sectors as f64 * TAU;
            let d = [st * phi.cos(), ct, st * phi.sin()];
            let y = sh_basis(d);
            let w = st * dw;
            if ct > 0.0 {
                let raw = t.sky_radiance_raw(d, sun, 2.0);
                let l = if t.fit { t.fitted(raw, d, sun, 2.0, zen).map(|v| v * fit_k) } else { raw };
                for c in 0..3 {
                    sky_h[c] += l[c] * ct * w;
                }
                for k in 0..9 {
                    for c in 0..3 {
                        sky_c[k][c] += l[c] * y[k] * w;
                    }
                }
            } else {
                for k in 0..9 {
                    gnd_c[k] += y[k] * w;
                }
            }
        }
    }
    // the ground below the horizon: Lambertian, lit by the sun and the sky.
    let e_h = [0, 1, 2].map(|c| ts[c] * sun[1].max(0.0) + sky_h[c]);
    let l_g = [0, 1, 2].map(|c| ground_albedo[c] * e_h[c] / pi);
    let band = [pi, 2.0 * pi / 3.0, pi / 4.0];
    let mut sh = [[0.0; 3]; 9];
    let mut sh_ground = [[0.0; 3]; 9];
    for k in 0..9 {
        let a = band[if k == 0 { 0 } else if k < 4 { 1 } else { 2 }];
        for c in 0..3 {
            sh[k][c] = (sky_c[k][c] + gnd_c[k] * l_g[c]) * a;
            sh_ground[k][c] = gnd_c[k] * l_g[c] * a;
        }
    }
    SkyLight { sun: spectral_chroma(ts), sky_h: spectral_chroma(sky_h), sh: sh.map(spectral_chroma), sh_ground: sh_ground.map(spectral_chroma) }
}

/// Evaluate a cosine-convolved SH9.
pub fn sh_eval(c: &[Rgb; 9], n: [f64; 3]) -> Rgb {
    let y = sh_basis(n);
    let mut out = [0.0; 3];
    for k in 0..9 {
        for ch in 0..3 {
            out[ch] += c[k][ch] * y[k];
        }
    }
    out
}

/// The three-channel model's chroma correction: one wavelength per channel
/// overstates the colour of a broad spectrum. For a lambda^-4 sky under a
/// 5800 K sun the channels give 0.175 : 0.41 : 1 (linear sRGB) where the
/// spectrum taken through the CIE 1931 observer gives 0.25 : 0.47 : 1; the
/// same holds for the reddened beam. Taking the result `RGB_CHROMA` of the way
/// from its luminance to itself reproduces the spectral colour of both
/// (0.8: 0.250 : 0.464 : 1 for the Rayleigh sky). Applied to the sky's
/// radiance, its irradiance and the sun's transmittance wherever the physical
/// daylight lights the frame (the GPU's sky tables too: sky_volume.wgsl, look_light.wgsl).
pub const RGB_CHROMA: f64 = 0.8;

/// `RGB_CHROMA` on one colour.
pub fn spectral_chroma(c: Rgb) -> Rgb {
    let l = luminance(c);
    c.map(|v| l + (v - l) * RGB_CHROMA)
}

/// The mean albedo of the ground about the city, for the ground's light on
/// walls and the underside of things: 0.15, the middle of the 0.10-0.20
/// measured for the urban surface of US cities (Taha 1997, "Modeling the
/// impacts of large-scale albedo changes on ozone air quality in the South
/// Coast Air Basin", Atmos. Environ. 31; Akbari et al. 2009), a warm grey
/// (asphalt, concrete and roofs).
pub const URBAN_GROUND_ALBEDO: Rgb = [0.165, 0.150, 0.130];

// ---- (`--spectral-sky`) 12-band broadband spectral physical atmosphere ----
// 12 uniformly spaced wavelengths across 380..710 nm (30 nm spacing), packed as 3 x vec4
// in GPU LUT passes (`sky_atmo_luts.wgsl`). Eliminates 3-band [680, 550, 440] nm ozone/Rayleigh
// hue bias (lavender twilight, green-yellow horizon) and resolves Chappuis ozone cobalt +
// anti-solar Belt of Venus / Earth's shadow directly from spherical atmospheric physics.

/// 12-band wavelengths (nm), 380..710 nm at 30 nm spacing.
pub const SPECTRAL_NM: [f64; 12] = [
    380.0, 410.0, 440.0, 470.0, 500.0, 530.0, 560.0, 590.0, 620.0, 650.0, 680.0, 710.0,
];

/// Sea-level dry-air Rayleigh scattering coefficients (km^-1), Bodhaine et al. (1999)
/// with Peck-Reeder refractive index dispersion and King depolarization factor.
pub const SPECTRAL_RAYLEIGH_KM: [f64; 12] = [
    0.052607, 0.038359, 0.028647, 0.021837, 0.016943, 0.013351,
    0.010665, 0.008624, 0.007050, 0.005820, 0.004848, 0.004070,
];

/// Peak Chappuis-band ozone absorption coefficients (km^-1 at 25 km tent peak, 300 DU column),
/// Serdyuchenko et al. (2014) / Brion-Daumont-Malicet 223 K cross-sections.
pub const SPECTRAL_OZONE_KM: [f64; 12] = [
    0.000000, 0.000002, 0.000078, 0.000244, 0.000709, 0.001392,
    0.002128, 0.002445, 0.002246, 0.001354, 0.000709, 0.000387,
];

/// CIE 1931 2-deg observer x 5772 K solar spectrum -> D65 linear sRGB channel weights,
/// normalized per channel so a unit-transmittance solar spectrum maps to `(1.0, 1.0, 1.0)`
/// (matching `Daylight::sun_toa`'s unit-solar-illuminance LUT convention without double-tinting).
pub const SPECTRAL_W_R: [f64; 12] = [
    0.000245, 0.008359, 0.055350, -0.038291, -0.160364, -0.209275,
    0.100007, 0.530167, 0.514363, 0.169546, 0.026758, 0.003135,
];
pub const SPECTRAL_W_G: [f64; 12] = [
    -0.000240, -0.008440, -0.063714, 0.010344, 0.183848, 0.434755,
    0.376818, 0.120353, -0.030823, -0.019201, -0.003307, -0.000393,
];
pub const SPECTRAL_W_B: [f64; 12] = [
    0.001782, 0.063369, 0.567189, 0.426374, 0.070660, -0.038603,
    -0.051349, -0.028860, -0.008644, -0.001666, -0.000226, -0.000026,
];

/// Curved planetary horizon dip angle (rad, <= 0) from radius `r_km >= R_GROUND_KM`.
pub fn spectral_horizon_dip(r_km: f64) -> f64 {
    -(R_GROUND_KM / r_km.max(R_GROUND_KM)).clamp(0.0, 1.0).acos()
}

/// Curved-horizon sky-view LUT UV mapping (Hillaire 2020, section 5.3): centers the
/// non-linear horizon density band at `el_h = spectral_horizon_dip(r_km)` (`v = 0.5`).
/// Reduces identically to the flat-horizon mapping when `el_h == 0.0`.
pub fn spectral_view_uv(d: [f64; 3], sun: [f64; 3], el_h: f64) -> [f64; 2] {
    let el = d[1].clamp(-1.0, 1.0).asin();
    let half_pi = std::f64::consts::FRAC_PI_2;
    let v = if el >= el_h {
        let span = (half_pi - el_h).max(1e-6);
        0.5 + 0.5 * ((el - el_h) / span).clamp(0.0, 1.0).sqrt()
    } else {
        let span = (half_pi + el_h).max(1e-6);
        0.5 - 0.5 * ((el_h - el) / span).clamp(0.0, 1.0).sqrt()
    };
    let a = d[2].atan2(d[0]) - sun[2].atan2(sun[0]);
    let mut u = a / (2.0 * std::f64::consts::PI) + 0.5;
    u -= u.floor();
    [u, v]
}

/// Exact inverse of `spectral_view_uv`.
pub fn spectral_view_dir(uv: [f64; 2], sun: [f64; 3], el_h: f64) -> [f64; 3] {
    let half_pi = std::f64::consts::FRAC_PI_2;
    let el = if uv[1] >= 0.5 {
        let s = (uv[1] - 0.5) * 2.0;
        el_h + s * s * (half_pi - el_h)
    } else {
        let s = (0.5 - uv[1]) * 2.0;
        el_h - s * s * (half_pi + el_h)
    };
    let a = (uv[0] - 0.5) * 2.0 * std::f64::consts::PI + sun[2].atan2(sun[0]);
    [el.cos() * a.cos(), el.sin(), el.cos() * a.sin()]
}

/// Smooth refracted solar-disc limb visibility (`0..1`) at planet radius `pr_km` and sun cosine `mu_s`.
/// Accounts for ~0.57 deg atmospheric limb refraction + ~0.27 deg solar semi-diameter penumbra.
pub fn spectral_limb_vis(pr_km: f64, mu_s: f64) -> f64 {
    let mu_h = -(1.0 - (R_GROUND_KM * R_GROUND_KM) / (pr_km * pr_km)).max(0.0).sqrt();
    smoothstep(mu_h - 0.014, mu_h + 0.005, mu_s)
}

/// Convert a 12-band spectrum to non-negative D65 linear sRGB.
pub fn spectral_to_rgb(spec: &[f64; 12]) -> Rgb {
    let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
    for i in 0..12 {
        r += spec[i] * SPECTRAL_W_R[i];
        g += spec[i] * SPECTRAL_W_G[i];
        b += spec[i] * SPECTRAL_W_B[i];
    }
    [r.max(0.0), g.max(0.0), b.max(0.0)]
}

/// Column optical airmasses `[M_rayleigh, M_mie, M_ozone, limb_vis]` (km) along a ray from `(r_km, mu)`
/// to the top of the atmosphere, with refracted horizon-limb visibility.
pub fn spectral_airmass(r_km: f64, mu: f64, h_r_km: f64, h_m_km: f64) -> [f64; 4] {
    let limb = spectral_limb_vis(r_km, mu);
    if limb <= 0.0 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let mu_h = -(1.0 - (R_GROUND_KM * R_GROUND_KM) / (r_km * r_km)).max(0.0).sqrt();
    let mu_c = mu.max(mu_h + 1e-4);
    let len = sphere(r_km, mu_c, R_TOP_KM).max(0.0);
    let steps = 64usize;
    let dt = len / steps as f64;
    let (mut mr, mut mm, mut mo) = (0.0, 0.0, 0.0);
    let hr = h_r_km.max(0.5);
    let hm = h_m_km.max(0.05);
    for i in 0..steps {
        let t = (i as f64 + 0.5) * dt;
        let h = ((r_km * r_km + t * t + 2.0 * r_km * mu_c * t).sqrt() - R_GROUND_KM).max(0.0);
        mr += (-h / hr).exp() * dt;
        mm += (-h / hm).exp() * dt;
        mo += (1.0 - (h - 25.0).abs() / 15.0).max(0.0) * dt;
    }
    [mr, mm, mo, limb]
}

/// 12-band spectrally integrated solar transmittance in D65 linear sRGB.
pub fn spectral_transmittance(
    r_km: f64,
    mu: f64,
    aerosol_ext_550: f64,
    angstrom: f64,
    h_r_km: f64,
    h_m_km: f64,
    ozone_scale: f64,
) -> Rgb {
    let am = spectral_airmass(r_km, mu, h_r_km, h_m_km);
    if am[3] <= 0.0 {
        return [0.0; 3];
    }
    let mut spec = [0.0; 12];
    for i in 0..12 {
        let ms = (SPECTRAL_NM[i] / 550.0).powf(-angstrom);
        let tau = SPECTRAL_RAYLEIGH_KM[i] * am[0]
            + aerosol_ext_550 * ms * am[1]
            + SPECTRAL_OZONE_KM[i] * ozone_scale * am[2];
        spec[i] = am[3] * (-tau).exp();
    }
    spectral_to_rgb(&spec)
}

/// Single + twilight-floor 12-band spectral sky radiance (unit solar illuminance) for pure-CPU
/// regression testing of midday blue, sunset reddening, Chappuis cobalt, and anti-solar Belt of Venus.
pub fn spectral_sky_radiance(
    dir: [f64; 3],
    sun: [f64; 3],
    eye_y_m: f64,
    aerosol_scat_550: f64,
    aerosol_abs_550: f64,
    angstrom: f64,
    h_r_km: f64,
    h_m_km: f64,
    ozone_scale: f64,
) -> Rgb {
    let r0 = R_GROUND_KM + eye_y_m.max(1.0) * 1e-3;
    let mut len = sphere(r0, dir[1], R_TOP_KM);
    let g = sphere(r0, dir[1], R_GROUND_KM);
    if g > 0.0 {
        len = g;
    }
    len = len.clamp(0.0, 1200.0);
    let steps = 48usize;
    let cth = (dir[0] * sun[0] + dir[1] * sun[1] + dir[2] * sun[2]).clamp(-1.0, 1.0);
    let p_ray = rayleigh_phase(cth);
    let p_mie = aerosol_phase(cth);
    let m_spec: [f64; 12] = std::array::from_fn(|i| (SPECTRAL_NM[i] / 550.0).powf(-angstrom));
    let mut lum = [0.0; 12];
    let mut tr = [1.0; 12];
    let mut t_prev = 0.0;
    let hr = h_r_km.max(0.5);
    let hm = h_m_km.max(0.05);
    for i in 0..steps {
        let s_next = (i as f64 + 1.0) / steps as f64;
        let t_next = len * s_next * s_next;
        let dt = t_next - t_prev;
        let t = t_prev + 0.5 * dt;
        t_prev = t_next;
        let p = [dir[0] * t, r0 + dir[1] * t, dir[2] * t];
        let pr = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let h = (pr - R_GROUND_KM).max(0.0);
        let mus = (p[0] * sun[0] + p[1] * sun[1] + p[2] * sun[2]) / pr;
        let am = spectral_airmass(pr, mus, hr, hm);
        let dr = (-h / hr).exp();
        let dm = (-h / hm).exp();
        let doz = (1.0 - (h - 25.0).abs() / 15.0).max(0.0);
        let ms_twi = 0.0008 * smoothstep(-0.18, 0.12, mus);
        for j in 0..12 {
            let sr = SPECTRAL_RAYLEIGH_KM[j] * dr;
            let sm = aerosol_scat_550 * m_spec[j] * dm;
            let se = sr + (aerosol_scat_550 + aerosol_abs_550) * m_spec[j] * dm
                + SPECTRAL_OZONE_KM[j] * ozone_scale * doz;
            let ts = if am[3] > 0.0 {
                am[3]
                    * (-(SPECTRAL_RAYLEIGH_KM[j] * am[0]
                        + (aerosol_scat_550 + aerosol_abs_550) * m_spec[j] * am[1]
                        + SPECTRAL_OZONE_KM[j] * ozone_scale * am[2]))
                        .exp()
            } else {
                0.0
            };
            let ms = ms_twi * (SPECTRAL_RAYLEIGH_KM[j] / SPECTRAL_RAYLEIGH_KM[5]) * (sr + sm);
            let sc = (sr * p_ray + sm * p_mie) * ts + ms;
            let st = (-se * dt).exp();
            let k_int = (1.0 - st) / se.max(1e-8);
            lum[j] += tr[j] * sc * k_int;
            tr[j] *= st;
        }
    }
    spectral_to_rgb(&lum)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sun_at(alt_deg: f64) -> [f64; 3] {
        let a = alt_deg * DEG;
        [a.cos(), a.sin(), 0.0]
    }

    #[test]
    fn the_chroma_correction_gives_the_spectral_rayleigh_sky() {
        let c = spectral_chroma([0.175, 0.41, 1.0]);
        assert!((c[0] / c[2] - 0.25).abs() < 0.01 && (c[1] / c[2] - 0.47).abs() < 0.01, "{c:?}");
    }

    #[test]
    fn the_coastal_air_sees_about_sixty_km() {
        let a = Atmosphere::coastal_clear();
        let vis = 3.912 / a.ground_extinction_550(1.0);
        assert!((55.0..90.0).contains(&vis), "visibility {vis} km");
    }

    #[test]
    fn the_sun_is_white_above_the_air_and_warm_near_the_horizon() {
        let c = sun_colour_toa();
        assert!((luminance(c) - 1.0).abs() < 1e-3);
        assert!(c[0] > c[1] && c[1] > c[2] && c[0] / c[2] < 1.3, "{c:?}");
        let t = tables(&Atmosphere::coastal_clear(), 1.0);
        let hi = t.sun_transmittance(2.0, (60.0 * DEG).sin());
        let lo = t.sun_transmittance(2.0, (5.0 * DEG).sin());
        assert!(hi[0] / hi[2] < 1.6 && lo[0] / lo[2] > 3.0, "{hi:?} {lo:?}");
        // a high sun's direct beam keeps 70-85 % of its light (Linke turbidity ~2.5-3)
        assert!((0.70..0.88).contains(&luminance(hi)), "{hi:?}");
    }

    #[test]
    fn the_clear_sky_gives_a_fifth_of_the_sun_on_the_ground() {
        // a clear sky's diffuse share of the global horizontal illuminance at a
        // sun 50-60 deg up: 0.10-0.20 (CIE 110-1994; Perez et al. 1990)
        let t = tables(&Atmosphere::coastal_clear(), 1.0);
        let s = sun_at(55.0);
        let l = sky_light(&t, s, URBAN_GROUND_ALBEDO);
        let direct = luminance(l.sun) * s[1];
        let diffuse = luminance(l.sky_h);
        let share = diffuse / (direct + diffuse);
        assert!((0.08..0.22).contains(&share), "diffuse share {share}");
        // the zenith is blue, and brighter than the sky's mean in the anti-sun
        let z = t.sky_radiance([0.0, 1.0, 0.0], s, 2.0);
        assert!(z[2] > 1.8 * z[0], "{z:?}");
        // the clear zenith's luminance against a sunlit 18 % card on the ground: ~0.5-2
        // (zenith 2-8 kcd/m2 at sun 50-60 deg, CIE 110-1994; card ~5 kcd/m2)
        let card = 0.18 * (direct + diffuse) / std::f64::consts::PI;
        let r = luminance(z) / card;
        assert!((0.3..2.5).contains(&r), "zenith / card {r}");
    }

    /// (`--sky-ground-light`) the ground's reflected sunlight lifts the low sky most
    /// and pales it; none with a black ground (the tables before).
    #[test]
    fn the_grounds_light_brightens_and_pales_the_low_sky() {
        let atm = Atmosphere::coastal_clear();
        let (a, b) = (tables(&atm, 2.0), tables_with_ground(&atm, 2.0, [0.12; 3]));
        let s = sun_at(70.0);
        let dir = |el: f64| [(el * DEG).cos() * -1.0, (el * DEG).sin(), 0.0];
        let gain = |el: f64| luminance(b.sky_radiance(dir(el), s, 2.0)) / luminance(a.sky_radiance(dir(el), s, 2.0));
        assert!(gain(3.0) > gain(45.0) && gain(45.0) > 1.0, "low {} high {}", gain(3.0), gain(45.0));
        assert!((1.05..1.6).contains(&gain(3.0)), "low sky x{}", gain(3.0));
        let blue = |t: &Tables| { let c = t.sky_radiance(dir(3.0), s, 2.0); c[2] / c[0] };
        assert!(blue(&b) < blue(&a), "paler with the ground's light");
        let z = tables_with_ground(&atm, 2.0, [0.0; 3]);
        assert_eq!(z.sky_radiance(dir(10.0), s, 2.0), a.sky_radiance(dir(10.0), s, 2.0), "a black ground is the tables before");
    }

    #[test]
    fn the_sky_irradiance_is_bluer_than_the_sun() {
        let t = tables(&Atmosphere::coastal_clear(), 1.0);
        let l = sky_light(&t, sun_at(50.0), URBAN_GROUND_ALBEDO);
        let up = sh_eval(&l.sh, [0.0, 1.0, 0.0]);
        let down = sh_eval(&l.sh, [0.0, -1.0, 0.0]);
        assert!(up[2] / up[0] > 1.6, "{up:?}");
        assert!(down[0] / down[2] > l.sun[0] / l.sun[2] * 0.7, "{down:?}");
        assert!((luminance(up) - luminance(l.sky_h)).abs() < 0.15 * luminance(l.sky_h), "{up:?} {:?}", l.sky_h);
    }
}

/// The CIE standard general sky's relative luminance (ISO 15469:2004 / CIE S
/// 011/E:2003, Darula and Kittler 2002): L / L_zenith for a direction at
/// zenith angle `z` and angle `chi` from the sun, the sun at zenith angle
/// `zs` (radians), for gradation (a, b) and indicatrix (c, d, e).
pub fn cie_sky_relative(z: f64, chi: f64, zs: f64, abcde: [f64; 5]) -> f64 {
    let [a, b, c, d, e] = abcde;
    let phi = |z: f64| 1.0 + a * (b / z.cos().max(1e-6)).exp();
    let f = |x: f64| 1.0 + c * ((d * x).exp() - (d * std::f64::consts::FRAC_PI_2).exp()) + e * x.cos() * x.cos();
    f(chi) * phi(z) / (f(zs) * phi(0.0))
}

/// The CIE standard general sky's cloudless types (ISO 15469:2004 / CIE S
/// 011/E:2003, table 1; gradation groups IV-VI, indicatrix groups 4-6), as
/// (type, [a, b, c, d, e]): 11 white-blue sky with distinct solar corona, 12
/// clear with low luminance turbidity, 13 clear in a polluted atmosphere,
/// 14 cloudless turbid with a broader corona, 15 white-blue turbid with a
/// wide corona.
pub const CIE_SKY_11: [f64; 5] = [-1.0, -0.55, 10.0, -3.0, 0.45];
pub const CIE_SKY_12: [f64; 5] = [-1.0, -0.32, 10.0, -3.0, 0.45];
pub const CIE_SKY_13: [f64; 5] = [-1.0, -0.32, 16.0, -3.0, 0.30];
pub const CIE_SKY_14: [f64; 5] = [-1.0, -0.15, 16.0, -3.0, 0.30];
pub const CIE_SKY_15: [f64; 5] = [-1.0, -0.15, 24.0, -2.8, 0.15];
pub const CIE_CLOUDLESS_SKIES: [(u32, [f64; 5]); 5] = [(11, CIE_SKY_11), (12, CIE_SKY_12), (13, CIE_SKY_13), (14, CIE_SKY_14), (15, CIE_SKY_15)];

/// (`--sky-fit`) The clear types the fit holds the sky between: 11, 12 and 13,
/// the standard's clear (not turbid) cloudless skies.
pub const CIE_CLEAR_FIT_TYPES: [[f64; 5]; 3] = [CIE_SKY_11, CIE_SKY_12, CIE_SKY_13];

/// (`--sky-fit`) The sky scanner's field of view (deg): the standard's types
/// were fitted to scans of 145 sky elements each seen through an 11 deg
/// aperture (Tregenza 1987, "Subdivision of the sky hemisphere for luminance
/// measurements", Lighting Res. Technol. 19, 13-14; CIE 108-1994), and the
/// elements next to the sun are masked by its direct light, so inside one
/// aperture of the sun the standard says nothing and the fit is off. It ramps
/// in to full over a second aperture (to 22 deg; the ramp's width is INFERRED,
/// not measured: it only keeps the aureole free of a seam).
pub const CIE_FIT_SUN_MASK_DEG: f64 = 11.0;

/// (`--sky-fit`) The sun's elevation (deg) by which the fit is whole; under the
/// horizon it is off (the standard is for a sun in the sky) and it ramps in
/// linearly over the first 5 deg (INFERRED: the ramp keeps sunrise free of a
/// step; the standard's own types are given for any sun above the horizon).
pub const CIE_FIT_SUN_RAMP_DEG: f64 = 5.0;

/// (`--sky-fit`) The gain that puts a sky luminance `m_rel` (over the zenith's)
/// along `dir` for a sun toward `sun` inside the span of the CIE clear skies
/// 11-13 (ISO 15469:2004 / CIE S 011/E:2003) at that direction, and leaves it
/// where it already lies inside. The physical model's distribution was 1.03-2x
/// outside that span, too bright away from the sun relative to its zenith, at
/// every aerosol load from 0.02 to 0.3 at 550 nm (the sweep in the sky track's
/// round-1 evidence): no medium in its family is inside, so the measured
/// standard sets the distribution and the model the colour and the dome's
/// horizontal illuminance (`Tables::fit_norm` scales the fitted dome back to it). A stand-in for a measured sky series of the place (the
/// light ledger's row), not physics. Under the horizon the horizon's gain.
pub fn cie_clear_fit_gain(m_rel: f64, dir: [f64; 3], sun: [f64; 3]) -> f64 {
    let sun_el = sun[1].clamp(-1.0, 1.0).asin() / DEG;
    let w_sun = (sun_el / CIE_FIT_SUN_RAMP_DEG).clamp(0.0, 1.0);
    if w_sun <= 0.0 || !(m_rel > 0.0) {
        return 1.0;
    }
    let hl = (dir[0] * dir[0] + dir[2] * dir[2]).sqrt();
    let d = if dir[1] >= 0.0 { dir } else { [dir[0] / hl.max(1e-9), 0.0, dir[2] / hl.max(1e-9)] };
    let chi = (d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2]).clamp(-1.0, 1.0).acos();
    let w_chi = smoothstep(CIE_FIT_SUN_MASK_DEG * DEG, 2.0 * CIE_FIT_SUN_MASK_DEG * DEG, chi);
    let w = w_sun * w_chi;
    if w <= 0.0 {
        return 1.0;
    }
    let z = d[1].clamp(-1.0, 1.0).acos();
    let zs = (90.0 - sun_el) * DEG;
    let cie = CIE_CLEAR_FIT_TYPES.map(|p| cie_sky_relative(z, chi, zs, p));
    let (lo, hi) = (cie[0].min(cie[1]).min(cie[2]), cie[0].max(cie[1]).max(cie[2]));
    // a part in a million inside the edge, so the fitted value is not over it by rounding
    // (at the zenith the types agree, lo = hi = 1: that value)
    let (l2, h2) = (lo * (1.0 + 1e-6), hi * (1.0 - 1e-6));
    let target = if l2 <= h2 { m_rel.clamp(l2, h2) } else { 0.5 * (lo + hi) };
    mix(1.0, target / m_rel, w)
}

#[cfg(test)]
mod cie_sky_tests {
    use super::*;

    /// The model's luminance over the zenith's, and each cloudless CIE type's,
    /// at one direction (azimuth from the sun, elevation) for a sun elevation.
    fn point(t: &Tables, sun_el: f64, az: f64, el: f64) -> (f64, [f64; 5]) {
        let s = [(sun_el * DEG).cos(), (sun_el * DEG).sin(), 0.0];
        let zen = luminance(spectral_chroma(t.sky_radiance([0.0, 1.0, 0.0], s, 2.0)));
        let d = [(el * DEG).cos() * (az * DEG).cos(), (el * DEG).sin(), (el * DEG).cos() * (az * DEG).sin()];
        let m = luminance(spectral_chroma(t.sky_radiance(d, s, 2.0))) / zen;
        let chi = (d[0] * s[0] + d[1] * s[1] + d[2] * s[2]).clamp(-1.0, 1.0).acos();
        let (z, zs) = ((90.0 - el) * DEG, (90.0 - sun_el) * DEG);
        (m, CIE_CLOUDLESS_SKIES.map(|(_, p)| cie_sky_relative(z, chi, zs, p)))
    }

    /// How far (a factor, 1 inside) the model's value lies outside the band
    /// spanned by the clear types 11, 12 and 13.
    fn outside_clear_band(m: f64, cie: &[f64; 5]) -> f64 {
        let (lo, hi) = (cie[0].min(cie[1]).min(cie[2]), cie[0].max(cie[1]).max(cie[2]));
        if m < lo { lo / m } else if m > hi { m / hi } else { 1.0 }
    }

    /// The clear sky's luminance distribution (each point over the zenith)
    /// against the CIE clear skies, away from the horizon (elevation 20 and 45
    /// deg, 90 and 180 deg from the sun) at the photographs' suns of 10 deg and
    /// more. The band is the span of types 11-13, the clear (not turbid)
    /// cloudless skies, with no tolerance added: the medium's aerosol optical
    /// depth (0.04, Smirnov 2002's clean maritime value) is a clean, unturbid
    /// air mass (INFERRED: the standard names 14 and 15 turbid). The nearest
    /// type over all points is printed for each sun.
    ///
    /// Known to fail (an open sky defect): away from the horizon too the
    /// model's sky is 1.03-1.58x brighter relative to its zenith than every
    /// clear type, most toward the antisolar side at a high sun; its nearest
    /// cloudless type is 14 (turbid) at suns of 10, 31 and 46 deg (12 at
    /// 3 deg). Either
    /// the zenith is too dark or the rest of the sky too bright for the
    /// medium; which is not yet known.
    #[test]
    fn the_sky_gradient_away_from_the_horizon_within_the_cie_clear_skies() {
        let t = tables(&Atmosphere::coastal_clear(), 1.0);
        let mut fails = Vec::new();
        for sun_el in [3.0f64, 10.0, 31.0, 46.0] {
            let mut err = [0.0f64; 5];
            for az in [90.0f64, 180.0] {
                for el in [5.0f64, 20.0, 45.0] {
                    let (m, cie) = point(&t, sun_el, az, el);
                    for k in 0..5 {
                        err[k] += (m / cie[k]).ln().powi(2);
                    }
                    eprintln!("sun {sun_el:4.1} az {az:5.1} el {el:4.1}: model {m:5.2}  CIE 11-15 {:5.2} {:5.2} {:5.2} {:5.2} {:5.2}", cie[0], cie[1], cie[2], cie[3], cie[4]);
                    let off = outside_clear_band(m, &cie);
                    if sun_el >= 10.0 && el >= 20.0 && off > 1.0 {
                        fails.push(format!("sun {sun_el} az {az} el {el}: model {m:.2} outside CIE 11-13 by x{off:.2}"));
                    }
                }
            }
            let k = (0..5).min_by(|&a, &b| err[a].total_cmp(&err[b])).unwrap();
            eprintln!("sun {sun_el:4.1}: nearest cloudless CIE type {} (rms log ratio {:.2})", CIE_CLOUDLESS_SKIES[k].0, (err[k] / 6.0).sqrt());
        }
        assert!(fails.is_empty(), "{fails:#?}");
    }

    /// The clear sky near the horizon (elevation 5 deg, 90 and 180 deg from
    /// the sun) against the same band, suns of 10 deg and more.
    ///
    /// Known to fail (an open sky defect): the model's low sky is 1.4-2.0x
    /// brighter, relative to its zenith, than every clear type (11-13), close
    /// to the turbid types 14 and 15: a hazier, whiter low sky than the
    /// medium's AOD 0.04 should give.
    #[test]
    fn the_sky_near_the_horizon_within_the_cie_clear_skies() {
        let t = tables(&Atmosphere::coastal_clear(), 1.0);
        let mut fails = Vec::new();
        for sun_el in [10.0f64, 31.0, 46.0] {
            for az in [90.0f64, 180.0] {
                let (m, cie) = point(&t, sun_el, az, 5.0);
                let off = outside_clear_band(m, &cie);
                eprintln!("horizon, sun {sun_el:4.1} az {az:5.1}: model {m:5.2}, CIE 11-13 {:.2}..{:.2}, 14 {:.2}, 15 {:.2}: x{off:.2}", cie[0].min(cie[1]).min(cie[2]), cie[0].max(cie[1]).max(cie[2]), cie[3], cie[4]);
                if off > 1.0 {
                    fails.push(format!("sun {sun_el} az {az} el 5: model {m:.2} outside CIE 11-13 by x{off:.2}"));
                }
            }
        }
        assert!(fails.is_empty(), "{fails:#?}");
    }

    /// (`--sky-fit`) The two tests above on the fitted tables, the same points
    /// and the same band with no tolerance: inside everywhere they check.
    #[test]
    fn the_fitted_sky_is_within_the_cie_clear_skies_away_from_and_near_the_horizon() {
        let t = tables_fit(&Atmosphere::coastal_clear(), 1.0, [0.0; 3], true);
        let mut fails = Vec::new();
        for sun_el in [3.0f64, 10.0, 31.0, 46.0] {
            for az in [90.0f64, 180.0] {
                for el in [5.0f64, 20.0, 45.0] {
                    let (m, cie) = point(&t, sun_el, az, el);
                    let off = outside_clear_band(m, &cie);
                    eprintln!("fitted: sun {sun_el:4.1} az {az:5.1} el {el:4.1}: model {m:5.2}  CIE 11-15 {:5.2} {:5.2} {:5.2} {:5.2} {:5.2}", cie[0], cie[1], cie[2], cie[3], cie[4]);
                    if sun_el >= 10.0 && off > 1.0 {
                        fails.push(format!("sun {sun_el} az {az} el {el}: model {m:.2} outside CIE 11-13 by x{off:.2}"));
                    }
                }
            }
        }
        assert!(fails.is_empty(), "{fails:#?}");
    }

    /// (`--sky-fit`) The step's proof (the plan's SK1): at every sun height from 5
    /// to 85 deg, every azimuth 15 deg apart and elevations 5, 30 and 60 deg, the
    /// fitted sky lies inside CIE 11-13 wherever it is 22 deg or more from the
    /// sun (where the fit is whole). The table for the anti-solar azimuth is
    /// printed: the model before, after, and the band.
    #[test]
    fn the_fitted_sky_is_in_range_at_every_sun_height() {
        let atm = Atmosphere::coastal_clear();
        let (a, b) = (tables(&atm, 1.0), tables_fit(&atm, 1.0, [0.0; 3], true));
        let mut fails = Vec::new();
        let (mut n, mut moved) = (0, 0);
        for sun_el in (1..=17).map(|k| k as f64 * 5.0) {
            for az in (0..24).map(|k| k as f64 * 15.0) {
                for el in [5.0f64, 30.0, 60.0] {
                    let s = [(sun_el * DEG).cos(), (sun_el * DEG).sin(), 0.0];
                    let d = [(el * DEG).cos() * (az * DEG).cos(), (el * DEG).sin(), (el * DEG).cos() * (az * DEG).sin()];
                    let chi = (d[0] * s[0] + d[1] * s[1]).clamp(-1.0, 1.0).acos();
                    if chi < 2.0 * CIE_FIT_SUN_MASK_DEG * DEG {
                        continue;
                    }
                    let (m0, cie) = point(&a, sun_el, az, el);
                    let (m1, _) = point(&b, sun_el, az, el);
                    n += 1;
                    if outside_clear_band(m0, &cie) > 1.0 {
                        moved += 1;
                    }
                    if az == 180.0 {
                        eprintln!("sun {sun_el:4.1} el {el:4.1} anti-solar: model {m0:5.2} -> fitted {m1:5.2}, CIE 11-13 {:.2}..{:.2}", cie[0].min(cie[1]).min(cie[2]), cie[0].max(cie[1]).max(cie[2]));
                    }
                    if outside_clear_band(m1, &cie) > 1.0 {
                        fails.push(format!("sun {sun_el} az {az} el {el}: fitted {m1:.3} outside CIE 11-13 by x{:.4}", outside_clear_band(m1, &cie)));
                    }
                }
            }
        }
        eprintln!("{moved} of {n} directions were outside CIE 11-13 before the fit; {} after", fails.len());
        assert!(fails.is_empty(), "{fails:#?}");
    }

    /// (`--sky-fit`) The fit keeps the zenith, the colour of every direction (a
    /// grey gain), the aureole inside one scanner aperture of the sun and the
    /// sky before sunrise; off, the tables are the tables before.
    #[test]
    fn the_sky_fit_keeps_the_zenith_colour_and_aureole() {
        let atm = Atmosphere::coastal_clear();
        let (a, b) = (tables(&atm, 1.0), tables_fit(&atm, 1.0, [0.0; 3], true));
        let s = [(31.0 * DEG).cos(), (31.0 * DEG).sin(), 0.0];
        // the zenith and the aureole take only the level that keeps the dome's sum (`fit_norm`)
        let k = b.fit_norm(s, 2.0);
        assert!((1.0..1.5).contains(&k), "level x{k}");
        let near = [((31.0f64 + 5.0) * DEG).cos(), ((31.0f64 + 5.0) * DEG).sin(), 0.0];
        for (name, d) in [("zenith", [0.0, 1.0, 0.0]), ("aureole", near)] {
            let (x, y) = (a.sky_radiance(d, s, 2.0), b.sky_radiance(d, s, 2.0));
            assert!((0..3).all(|c| (y[c] - x[c] * k).abs() <= 1e-12 * x[c].abs().max(1.0)), "{name}: {x:?} {y:?}");
        }
        let d = [(5.0 * DEG).cos() * -1.0, (5.0 * DEG).sin(), 0.0];
        let (x, y) = (a.sky_radiance(d, s, 2.0), b.sky_radiance(d, s, 2.0));
        let g = y[1] / x[1];
        assert!(g < 1.0 && (y[0] / x[0] - g).abs() < 1e-9 && (y[2] / x[2] - g).abs() < 1e-9, "{x:?} {y:?}");
        let night = [(1.0 * DEG).cos(), -(1.0 * DEG).sin(), 0.0];
        assert_eq!(a.sky_radiance(d, night, 2.0), b.sky_radiance(d, night, 2.0), "sun under the horizon");
        assert!(!tables(&atm, 1.0).fit, "off by default");
    }

    /// (`--sky-fit`) The fit keeps the ground's light: the diffuse share of the global
    /// horizontal illuminance before and after, printed per sun height, the same within
    /// 1 % (`fit_norm`), and at a sun 55 deg up inside the clear-sky 0.10-0.20 (CIE
    /// 110-1994; Perez et al. 1990). Without `fit_norm` it was 0.091 there, under it.
    #[test]
    fn the_sky_fit_keeps_the_clear_diffuse_share() {
        let atm = Atmosphere::coastal_clear();
        let (a, b) = (tables(&atm, 1.0), tables_fit(&atm, 1.0, [0.0; 3], true));
        let share = |t: &Tables, el: f64| {
            let s = [(el * DEG).cos(), (el * DEG).sin(), 0.0];
            let l = sky_light(t, s, URBAN_GROUND_ALBEDO);
            let (dir, dif) = (luminance(l.sun) * s[1], luminance(l.sky_h));
            (dif / (dir + dif), dif)
        };
        for el in [10.0, 20.0, 31.0, 46.0, 55.0, 70.0] {
            let ((s0, d0), (s1, d1)) = (share(&a, el), share(&b, el));
            eprintln!("sun {el:4.1}: diffuse share {s0:.3} -> {s1:.3}, sky illuminance x{:.3}", d1 / d0);
            assert!((d1 / d0 - 1.0).abs() < 0.01, "the fit keeps the sky's illuminance (x{})", d1 / d0);
        }
        let (s55, _) = share(&b, 55.0);
        assert!((0.10..0.20).contains(&s55), "fitted diffuse share at 55 deg {s55}");
    }

    /// The zenith's colour and luminance at suns of 31 and 46 deg, printed.
    /// The assertion is a sanity bound only (a clear zenith is far bluer than
    /// daylight, CCT over 10000 K), not a validation: no measured zenith
    /// series is compared here. The San Francisco series (Karayel, Navvab,
    /// Neeman and Selkowitz 1984, Energy and Buildings 6, 283-291: zenith
    /// luminance against solar altitude and turbidity, measured 1979-1982)
    /// is the one to compare once its text is at hand.
    #[test]
    fn the_clear_zenith_is_blue() {
        let t = tables(&Atmosphere::coastal_clear(), 1.0);
        for sun_el in [10.0f64, 31.0, 46.0] {
            let s = [(sun_el * DEG).cos(), (sun_el * DEG).sin(), 0.0];
            let z = spectral_chroma(t.sky_radiance([0.0, 1.0, 0.0], s, 2.0));
            let xy = crate::spectral::srgb_xy(z);
            let lz = luminance(z) * LUMINOUS_SOLAR_CONSTANT_LX;
            eprintln!("sun {sun_el}: zenith xy {:.3} {:.3}, {:.0} cd/m2", xy[0], xy[1], lz);
            if sun_el >= 31.0 {
                assert!(xy[0] < 0.28 && xy[1] < 0.29, "{xy:?}");
            }
        }
    }

    /// The clear sky's own colour, for comparing with photographs' clean sky
    /// (`cargo test -p eo-look --release dump_clear_sky_chroma -- --ignored --nocapture`):
    /// at the suns of the street photographs with a clean sky (street-colour-check/real
    /// A 2011-08-01 12:07 PDT, B 2026-04-30 10:36, C 2025-06-27 12:36, at 37.74-37.79 N:
    /// sun 65, 49.5 and 73.5 deg) and at 30 deg, the scene radiance with the three-channel
    /// correction (as drawn) at elevations 15/30/60 deg, 90 and 180 deg from the sun, and the
    /// zenith: CIE 1931 xy and Oklab chroma over lightness (C / L does not change with
    /// exposure, so it compares with a display frame's at any brightness). The coastal
    /// medium (AOD 0.04) and the runtime's measured clear day (eo-sky
    /// `frame::CLEAR_DAY_AOD_550`, 0.087; AERONET NASA_Ames 2016-2024 median 0.067).
    #[test]
    #[ignore]
    fn dump_clear_sky_chroma() {
        fn oklab(c: Rgb) -> [f64; 3] {
            let l = 0.4122214708 * c[0] + 0.5363325363 * c[1] + 0.0514459929 * c[2];
            let m = 0.2119034982 * c[0] + 0.6806995451 * c[1] + 0.1073969566 * c[2];
            let s = 0.0883024619 * c[0] + 0.2817188376 * c[1] + 0.6299787005 * c[2];
            let (l, m, s) = (l.cbrt(), m.cbrt(), s.cbrt());
            [
                0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
                1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
            ]
        }
        for (name, aod) in [("coastal AOD 0.040", COASTAL_AOD_550), ("clear day AOD 0.087", 0.087)] {
            let atm = Atmosphere::coastal(aod, COASTAL_ANGSTROM, COASTAL_SSA, COASTAL_AEROSOL_H_KM);
            let t = tables(&atm, 1.0);
            for sun_el in [30.0f64, 49.5, 65.0, 73.5] {
                let s = [(sun_el * DEG).cos(), (sun_el * DEG).sin(), 0.0];
                let mut row = format!("{name} sun {sun_el:4.1}:");
                for (az, el) in [(0.0, 90.0), (90.0, 60.0), (180.0, 60.0), (90.0, 30.0), (180.0, 30.0), (90.0, 15.0), (180.0, 15.0)] {
                    let d = [(el * DEG).cos() * (az * DEG).cos(), (el * DEG).sin(), (el * DEG).cos() * (az * DEG).sin()];
                    let c = spectral_chroma(t.sky_radiance(d, s, 2.0));
                    let xy = crate::spectral::srgb_xy(c);
                    let lab = oklab(c);
                    let cl = lab[1].hypot(lab[2]) / lab[0].max(1e-9);
                    row.push_str(&format!(" | az {az:3.0} el {el:2.0}: xy {:.3} {:.3} C/L {cl:.4} B/R {:.2}", xy[0], xy[1], c[2] / c[0].max(1e-12)));
                }
                eprintln!("{row}");
            }
        }
    }

    #[test]
    fn spectral_weights_preserve_unit_solar_white_point() {
        let white = spectral_to_rgb(&[1.0; 12]);
        for (c, v) in white.iter().enumerate() {
            assert!((v - 1.0).abs() < 1e-5, "channel {c} unit white = {v}");
        }
        // Top-of-atmosphere zenith transmittance must also stay near 1.0
        let tr_toa = spectral_transmittance(R_TOP_KM - 0.01, 1.0, 0.02, 1.15, 8.0, 1.2, 1.0);
        assert!(tr_toa[0] > 0.99 && tr_toa[1] > 0.99 && tr_toa[2] > 0.99, "{tr_toa:?}");
    }

    #[test]
    fn spectral_sky_produces_cerulean_day_crimson_sunset_and_belt_of_venus() {
        let sun_at = |alt_deg: f64| [(alt_deg * DEG).cos(), (alt_deg * DEG).sin(), 0.0];
        let midday = spectral_sky_radiance([0.0, 1.0, 0.0], sun_at(60.0), 50.0, 0.02, 0.002, 1.15, 8.0, 1.2, 1.0);
        assert!(midday[2] > midday[1] && midday[1] > midday[0], "midday zenith must be clean blue: {midday:?}");

        let sunset_h = spectral_sky_radiance([(3.0 * DEG).cos(), (3.0 * DEG).sin(), 0.0], sun_at(1.0), 50.0, 0.02, 0.002, 1.15, 8.0, 1.2, 1.0);
        assert!(sunset_h[0] > sunset_h[1] && sunset_h[1] > sunset_h[2], "sunset horizon must redden: {sunset_h:?}");

        // Civil twilight (-2.5 deg): zenith stays Chappuis cobalt (not lavender r > g),
        // and anti-solar Belt of Venus (el 8-12 deg) rises brighter and rosier than Earth's shadow (el 1-3 deg).
        let twi_sun = sun_at(-2.5);
        let twi_zen = spectral_sky_radiance([0.0, 0.996, 0.087], twi_sun, 50.0, 0.02, 0.002, 1.15, 8.0, 1.2, 1.0);
        assert!(twi_zen[2] > twi_zen[1] && twi_zen[1] > twi_zen[0], "twilight zenith must be Chappuis cobalt: {twi_zen:?}");

        let shadow = spectral_sky_radiance([-(2.0 * DEG).cos(), (2.0 * DEG).sin(), 0.0], twi_sun, 50.0, 0.02, 0.002, 1.15, 8.0, 1.2, 1.0);
        let belt = spectral_sky_radiance([-(10.0 * DEG).cos(), (10.0 * DEG).sin(), 0.0], twi_sun, 50.0, 0.02, 0.002, 1.15, 8.0, 1.2, 1.0);
        let y_sh = luminance(shadow);
        let y_bt = luminance(belt);
        assert!(y_bt > y_sh, "Belt of Venus ({y_bt}) must glow brighter than Earth's shadow ({y_sh})");
        assert!(belt[0] / y_bt > shadow[0] / y_sh * 1.4, "Belt of Venus must carry warm rose-pink chroma above Earth shadow: shadow={shadow:?} belt={belt:?}");
    }

    #[test]
    fn spectral_curved_horizon_uv_roundtrips_at_ground_and_stratosphere() {
        let sun = [(15.0 * DEG).cos(), (15.0 * DEG).sin(), 0.0];
        for alt_m in [10.0, 1_500.0, 15_000.0, 45_000.0] {
            let r_km = R_GROUND_KM + alt_m * 1e-3;
            let el_h = spectral_horizon_dip(r_km);
            assert!(el_h < 0.0, "dip angle at {alt_m} m must be negative: {el_h}");
            // Direction on the exact curved horizon must map to v == 0.5
            let d_h = [el_h.cos(), el_h.sin(), 0.0];
            let uv_h = spectral_view_uv(d_h, sun, el_h);
            assert!((uv_h[1] - 0.5).abs() < 1e-9, "horizon dip v != 0.5 at {alt_m} m: {}", uv_h[1]);
            for el_deg in [-25.0, -4.0, -0.5, 0.0, 2.0, 15.0, 60.0] {
                for az_deg in [0.0, 45.0, 135.0, -90.0] {
                    let el = el_deg * DEG;
                    let az = az_deg * DEG;
                    let d = [el.cos() * az.cos(), el.sin(), el.cos() * az.sin()];
                    let uv = spectral_view_uv(d, sun, el_h);
                    let d2 = spectral_view_dir(uv, sun, el_h);
                    for k in 0..3 {
                        assert!((d[k] - d2[k]).abs() < 1e-6, "roundtrip mismatch at alt={alt_m} el={el_deg} az={az_deg}: {d:?} vs {d2:?}");
                    }
                }
            }
        }
    }
}
