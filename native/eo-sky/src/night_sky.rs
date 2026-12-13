//! (`--night-sky`) The clear night sky from its sources, in cd/m2: the natural sky, the moon's
//! light scattered by the air, and the city's light scattered back by the air over it. The CPU
//! mirror of eo-render night_sky.wgsl; eo-render sky.rs writes `CityGlow` and the frame's
//! `Medium` into the sky uniform (`glow_c`, `glow_l`) with the switch, and nothing without it.
//!
//! | Value | Source |
//! | --- | --- |
//! | mag/arcsec2 to cd/m2: 10.8e4 x 10^(-0.4 m) | the V conversion of the sky-brightness literature (Falchi et al. 2016's own) |
//! | Natural zenith 174 ucd/m2 (22.0 mag/arcsec2) | Falchi et al. 2016, "The new world atlas of artificial night sky brightness", Sci. Adv. 2:e1600377 |
//! | The airglow's rise toward the horizon | van Rhijn for a layer at 87 km (eo-look sky.rs `airglow_layer_k2`), held under 4 x |
//! | Moonlit sky (V) | Krisciunas and Schaefer 1991, "A model of the brightness of moonlight", PASP 103:1033, eqs. 3, 15-21 |
//! | Glow falls as distance^-2.5 | Walker 1977, PASP 89:405 |
//! | City core zenith 18.0 mag/arcsec2 | `urban_sky::ZENITH_MAG_ARCSEC2` (Falchi et al. 2016): the check, not an input |
//! | Street lamps' share of a city's upward light, 0.32 | NO LOCAL REFERENCE (about a third: Kuechly et al. 2012, Berlin, quoted from memory) |
//! | A star of magnitude 0: 2.54e-6 lux | NOT VERIFIED HERE (Allen's Astrophysical Quantities, quoted from memory; the other common zero point gives 2.13e-6) |
//! | The aerosol's asymmetry 0.78 | eo-look atmosphere.rs (the GPU phase's effective g; Dubovik et al. 2002, maritime 0.75-0.8) |
//!
//! The joining form of the city's zenith over a ground point, `(1 + (r / r_rms)^2)^-1.25` (flat
//! at the lamps' centre, Walker's law far out), has no reference.

use crate::lights::{LampKind, LampLight};

const DEG: f64 = std::f64::consts::PI / 180.0;
const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// The natural moonless zenith (cd/m2).
pub const NATURAL_ZENITH_CD_M2: f64 = 1.74e-4;
/// (R / (R + 87 km))^2: the airglow layer's van Rhijn rise, and its cap.
pub const AIRGLOW_K2: f64 = 0.97324;
pub const AIRGLOW_MAX: f64 = 4.0;
/// Walker 1977: a city's sky glow falls as distance^-2.5.
pub const WALKER_EXPONENT: f64 = 2.5;
/// Street lamps over all of a city's upward light. NO LOCAL REFERENCE (see the table).
pub const STREET_SHARE_OF_UPWARD_LIGHT: f64 = 0.32;
/// The illuminance of a magnitude 0 star (lux). NOT VERIFIED HERE (see the table).
pub const STAR_MAG0_LUX: f64 = 2.54e-6;
/// The aerosol's Henyey-Greenstein asymmetry (eo-look atmosphere.rs).
pub const AEROSOL_G: f64 = 0.78;
/// The star field (look_sky.wgsl `sky_stars`, `sky_stars_urban`): cells a cube face's side, a
/// star's core `exp(-r^2 / STAR_CORE_CELLS2)` in cells, drawn at `STAR_CORE_GAIN` x the field's
/// level, and the frame's star level at a clear full night (eo-sky frame.rs `star_level`).
pub const STAR_CELLS: f64 = 160.0;
pub const STAR_CORE_CELLS2: f64 = 0.012;
pub const STAR_CORE_GAIN: f64 = 1.3;
pub const STAR_LEVEL_NIGHT: f64 = 0.95;
/// The star tint's mean luminance: look_sky.wgsl mixes (0.78, 0.86, 1.0) and (1.0, 0.96, 0.84)
/// by a uniform hash (Rec. 709 luminance 0.8531 and 0.9598).
pub const STAR_TINT_LUMA: f64 = 0.90647;

pub fn luma(c: [f64; 3]) -> f64 {
    c[0] * LUMA[0] + c[1] * LUMA[1] + c[2] * LUMA[2]
}

/// V surface brightness (mag/arcsec2) to cd/m2.
pub fn mag_to_cd_m2(mag_arcsec2: f64) -> f64 {
    10.8e4 * 10f64.powf(-0.4 * mag_arcsec2)
}

pub fn cd_m2_to_mag(cd_m2: f64) -> f64 {
    -2.5 * (cd_m2 / 10.8e4).log10()
}

/// The air the light crosses: vertical optical depths per channel and the layers' scale heights,
/// as the sky uniform carries them (`atmo_r`, `atmo_m`, `atmo_s`; night_sky.wgsl `ns_tau_r`,
/// `ns_tau_a`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Medium {
    pub tau_r: [f64; 3],
    /// The aerosol's scattering and absorption together.
    pub tau_a: [f64; 3],
    /// The aerosol's single-scattering albedo and Henyey-Greenstein asymmetry.
    pub ssa: f64,
    pub g: f64,
    pub h_r_m: f64,
    pub h_a_m: f64,
}

impl Medium {
    pub fn tau(&self) -> [f64; 3] {
        [0, 1, 2].map(|i| self.tau_r[i] + self.tau_a[i])
    }

    /// The medium of the frame's atmosphere (eo-render sky.rs writes the same numbers to
    /// `atmo_r`, `atmo_m` and `atmo_s`), with the aerosol's asymmetry `AEROSOL_G`.
    pub fn from_atmosphere(a: &eo_look::atmosphere::Atmosphere) -> Self {
        let ext = a.aerosol_scat + a.aerosol_abs;
        Self {
            tau_r: [0, 1, 2].map(|i| a.rayleigh[i] * a.rayleigh_h_km),
            tau_a: [0, 1, 2].map(|i| ext * a.aerosol_h_km * a.aerosol_spectral[i]),
            ssa: if ext > 0.0 { a.aerosol_scat / ext } else { 1.0 },
            g: AEROSOL_G,
            h_r_m: a.rayleigh_h_km * 1000.0,
            h_a_m: a.aerosol_h_km * 1000.0,
        }
    }
}

/// Kasten and Young 1989 relative air mass at an elevation's sine (eo-look rig.rs).
pub fn airmass(sin_el: f64) -> f64 {
    let s = sin_el.clamp(0.0, 1.0);
    1.0 / (s + 0.50572 * (s.asin() / DEG + 6.07995).powf(-1.6364))
}

/// The natural sky toward `d` (cd/m2, neutral: no reference for its colour in linear sRGB).
pub fn natural_sky(d: [f64; 3]) -> [f64; 3] {
    let s = d[1].max(0.0);
    let rise = (1.0 / (1.0 - AIRGLOW_K2 * (1.0 - s * s)).max(1e-6).sqrt()).min(AIRGLOW_MAX);
    [NATURAL_ZENITH_CD_M2 * rise; 3]
}

/// The moon's illuminance outside the atmosphere at a phase angle (foot-candles): Krisciunas and
/// Schaefer 1991 eq. 20.
pub fn moon_top_fc(phase_angle_deg: f64) -> f64 {
    let a = phase_angle_deg.abs();
    10f64.powf(-0.4 * (3.84 + 0.026 * a + 4e-9 * a.powi(4)))
}

/// The moonlit sky's V luminance (cd/m2) toward `d`: Krisciunas and Schaefer 1991 eqs. 3 and
/// 15-21 (nanolamberts, 1 nL = 3.1831e-6 cd/m2), extinction `k_v` (mag per air mass).
pub fn moonlit_luminance(d: [f64; 3], moon: [f64; 3], phase_angle_deg: f64, k_v: f64) -> f64 {
    if moon[1] <= 0.0 || d[1] <= 0.0 {
        return 0.0;
    }
    let c = (d[0] * moon[0] + d[1] * moon[1] + d[2] * moon[2]).clamp(-1.0, 1.0);
    let f = 10f64.powf(5.36) * (1.06 + c * c) + 10f64.powf(6.15 - c.acos() / DEG / 40.0);
    let x = |sin_el: f64| 1.0 / (1.0 - 0.96 * (1.0 - sin_el * sin_el)).sqrt();
    f * moon_top_fc(phase_angle_deg) * 10f64.powf(-0.4 * k_v * x(moon[1])) * (1.0 - 10f64.powf(-0.4 * k_v * x(d[1]))) * 3.1831e-6
}

/// The moonlit sky (cd/m2, rgb): its luminance in the colour the medium gives it (the Rayleigh
/// and aerosol lobes by their own spectra, the view path's saturation and the moon's beam per
/// channel).
pub fn moonlit_sky(d: [f64; 3], moon: [f64; 3], phase_angle_deg: f64, m: &Medium) -> [f64; 3] {
    let tau = m.tau();
    let l = moonlit_luminance(d, moon, phase_angle_deg, 1.086 * tau[1]);
    if l <= 0.0 {
        return [0.0; 3];
    }
    let c = (d[0] * moon[0] + d[1] * moon[1] + d[2] * moon[2]).clamp(-1.0, 1.0);
    let (f_r, f_m) = (10f64.powf(5.36) * (1.06 + c * c), 10f64.powf(6.15 - c.acos() / DEG / 40.0));
    let (x_d, x_m) = (airmass(d[1]), airmass(moon[1]));
    let col = [0, 1, 2].map(|i| {
        let lobes = (f_r * m.tau_r[i] / m.tau_r[1] + f_m * m.tau_a[i] / m.tau_a[1]) / (f_r + f_m);
        crate::moon::COLOR[i] * lobes * (1.0 - (-tau[i] * x_d).exp()) / tau[i] * (-tau[i] * x_m).exp()
    });
    col.map(|v| v * l / luma(col))
}

/// A street lamp's flux per candela of its nadir intensity (lm/cd) under the distribution the
/// shader draws (`lights::street_lamp_lux`: `1 + 1.5 sin^2` up to the peak, to 0 at the cutoff).
pub fn street_lamp_lumens_per_cd(cos_outer: f64, cos_inner: f64) -> f64 {
    const N: usize = 2000;
    let cut = cos_outer.clamp(-1.0, 1.0).acos();
    let mut lm = 0.0;
    for i in 0..N {
        let th = (i as f64 + 0.5) / N as f64 * cut;
        let shape = (1.0 + 1.5 * th.sin().powi(2)) * eo_look::math::smoothstep(cos_outer, cos_inner, th.cos());
        lm += shape * 2.0 * std::f64::consts::PI * th.sin() * cut / N as f64;
    }
    lm
}

/// A street lamp's flux (lm).
pub fn street_lamp_lumens(l: &LampLight) -> f64 {
    l.candela * street_lamp_lumens_per_cd(l.cos_outer, l.cos_inner)
}

/// The share of its back hemisphere in a Henyey-Greenstein phase function.
pub fn hg_back_fraction(g: f64) -> f64 {
    (1.0 - g * g) / (2.0 * g) * (1.0 / (1.0 + g * g).sqrt() - 1.0 / (1.0 + g))
}

/// Zenith luminance (cd/m2) per unit upward exitance (lm/m2) over a uniform Lambertian disc of
/// `radius_m`, single scattering: Rayleigh sends half of what it scatters back, the aerosol its
/// back hemisphere's share; each layer sees the disc from its scale height.
pub fn zenith_per_exitance(m: &Medium, radius_m: f64) -> [f64; 3] {
    let share = |h: f64| 1.0 - h / h.hypot(radius_m);
    [0, 1, 2].map(|i| (m.tau_r[i] * 0.5 * share(m.h_r_m) + m.tau_a[i] * m.ssa * hg_back_fraction(m.g) * share(m.h_a_m)) / std::f64::consts::PI)
}

/// The city's glow as the street lamp inventory gives it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CityGlow {
    /// The lamps' flux-weighted centre (world x, z) and RMS radius about it (m).
    pub centre: [f64; 2],
    pub rms_radius_m: f64,
    /// The street lamps' flux over the disc of the inventory's spread (a uniform disc of the same
    /// RMS radius, R^2 = 2 r^2), over their share of the city's light (lm/m2 on the ground).
    pub ground_lux: f64,
}

impl CityGlow {
    /// From the street lamps that light the streets (other kinds, and lamps switched off or
    /// broken, are left out).
    pub fn from_lamps(lamps: &[LampLight]) -> Option<Self> {
        let (mut lm, mut cx, mut cz, mut r2) = (0.0, 0.0, 0.0, 0.0);
        // every street lamp of the fallback placement has the same cone: its flux per candela once
        let mut per_cd: Option<(f64, f64, f64)> = None;
        let lit = |l: &&LampLight| l.kind == LampKind::Street && l.candela.is_finite() && l.candela > 0.0 && l.pos.iter().all(|v| v.is_finite()) && l.cos_outer < l.cos_inner;
        for l in lamps.iter().filter(lit) {
            let k = match per_cd {
                Some((o, i, k)) if o == l.cos_outer && i == l.cos_inner => k,
                _ => {
                    let k = street_lamp_lumens_per_cd(l.cos_outer, l.cos_inner);
                    per_cd = Some((l.cos_outer, l.cos_inner, k));
                    k
                }
            };
            let f = l.candela * k;
            lm += f;
            cx += f * l.pos[0];
            cz += f * l.pos[2];
            r2 += f * (l.pos[0] * l.pos[0] + l.pos[2] * l.pos[2]);
        }
        if !(lm > 0.0) {
            return None;
        }
        let centre = [cx / lm, cz / lm];
        let rms = (r2 / lm - centre[0] * centre[0] - centre[1] * centre[1]).max(0.0).sqrt().max(1.0);
        let ground_lux = lm / (2.0 * std::f64::consts::PI * rms * rms) / STREET_SHARE_OF_UPWARD_LIGHT;
        Some(Self { centre, rms_radius_m: rms, ground_lux })
    }

    /// The zenith glow over the centre (cd/m2, rgb) for lamps of `lamp_colour` (linear, unit
    /// luminance) on ground of `ground_albedo`, scattered back by `m`.
    pub fn zenith(&self, lamp_colour: [f64; 3], ground_albedo: [f64; 3], m: &Medium) -> [f64; 3] {
        let k = zenith_per_exitance(m, std::f64::consts::SQRT_2 * self.rms_radius_m);
        [0, 1, 2].map(|i| lamp_colour[i] * ground_albedo[i] * k[i] * self.ground_lux)
    }

    /// The zenith over a ground point over the zenith over the centre.
    pub fn zenith_at(&self, p: [f64; 2]) -> f64 {
        let q2 = ((p[0] - self.centre[0]).powi(2) + (p[1] - self.centre[1]).powi(2)) / (self.rms_radius_m * self.rms_radius_m);
        (1.0 + q2).powf(-0.5 * WALKER_EXPONENT)
    }

    /// The glow toward `d` from `eye`, up to `dist` (m; a sky ray 1e9), with `zenith` the glow over
    /// the centre (`zenith`): night_sky.wgsl `ns_city`. Single scattering along the ray, four taps
    /// at equal shares of its scattered light, each lit as the zenith over it is; the taps' heights
    /// by the aerosol's layer.
    pub fn radiance(&self, zenith: [f64; 3], d: [f64; 3], eye: [f64; 3], dist: f64, m: &Medium) -> [f64; 3] {
        let n = (d[0] * d[0] + d[1].max(1e-4).powi(2) + d[2] * d[2]).sqrt();
        let up = [d[0] / n, d[1].max(1e-4) / n, d[2] / n];
        let x = airmass(up[1]);
        let tau = m.tau();
        let depth = [0, 1, 2].map(|i| (m.tau_a[i] * (1.0 - (-dist / (m.h_a_m * x)).exp()) + m.tau_r[i] * (1.0 - (-dist / (m.h_r_m * x)).exp())) * x);
        let h = up[0].hypot(up[2]).max(1e-6);
        let slope = (x * x - 1.0).max(0.0).sqrt();
        let full = 1.0 - (-depth[1]).exp();
        let t_all = (tau[1] * x).max(1e-6);
        let mut acc = 0.0;
        for i in 0..4 {
            let t = -(1.0 - (i as f64 + 0.5) * 0.25 * full).ln();
            let s = -m.h_a_m * (1.0 - (t / t_all).min(0.999)).ln() * slope;
            acc += self.zenith_at([eye[0] + up[0] / h * s, eye[2] + up[2] / h * s]);
        }
        [0, 1, 2].map(|i| zenith[i] * acc * 0.25 * (1.0 - (-depth[i]).exp()) / (1.0 - (-tau[i]).exp()).max(1e-6))
    }
}

/// The mean solid angle of a star field cell (sr): a cube face's 4 pi / 6 over its cells.
pub fn star_cell_sr() -> f64 {
    4.0 * std::f64::consts::PI / (6.0 * STAR_CELLS * STAR_CELLS)
}

/// What the sky uniform's star level is scaled by so a star's core carries its own flux on the
/// lamps' scale (`units_per_lux` = look units per cd/m2, the uniform's `bloom_w2.z`):
/// look_sky.wgsl draws a star of `urban_sky::FULL_MAG` at `STAR_CORE_GAIN` x the level x its tint
/// over a core of pi x `STAR_CORE_CELLS2` cells, and the level is `STAR_LEVEL_NIGHT` at a clear
/// full night.
pub fn star_flux_scale(units_per_lux: f64) -> f64 {
    let core_sr = std::f64::consts::PI * STAR_CORE_CELLS2 * star_cell_sr();
    STAR_MAG0_LUX * 10f64.powf(-0.4 * crate::urban_sky::FULL_MAG) / core_sr * units_per_lux / (STAR_CORE_GAIN * STAR_LEVEL_NIGHT * STAR_TINT_LUMA)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The capture's clear medium: Rayleigh 8 km, AOD 0.087 at 550 nm (frame.rs `CLEAR_DAY_AOD_550`), Angstrom 1.
    fn clear() -> Medium {
        let tau_a = [680.0f64, 550.0, 440.0].map(|nm| 0.087 * 550.0 / nm);
        Medium { tau_r: [5.802e-3 * 8.0, 13.558e-3 * 8.0, 33.1e-3 * 8.0], tau_a, ssa: 0.95, g: AEROSOL_G, h_r_m: 8000.0, h_a_m: 1000.0 }
    }

    /// `lamps` heads `head_m` up on a sunflower spiral of RMS radius 4.4 km (San Francisco's
    /// 121 km2 as a disc), their nadir intensity as the fallback's (`photometry::nadir_candela_for_pool`: 30 lx x head^2).
    fn city(lamps: usize, head_m: f64) -> CityGlow {
        let all: Vec<LampLight> = (0..lamps)
            .map(|i| {
                let r = 4400.0 * std::f64::consts::SQRT_2 * ((i as f64 + 0.5) / lamps as f64).sqrt();
                let a = i as f64 * 2.399963;
                LampLight { pos: [r * a.cos(), head_m, r * a.sin()], candela: 30.0 * head_m * head_m, color: [1.0; 3], range: 20.0, dir: [0.0, -1.0, 0.0], cos_outer: (75.0 * DEG).cos(), cos_inner: (60.0 * DEG).cos(), kind: LampKind::Street }
            })
            .collect();
        CityGlow::from_lamps(&all).unwrap()
    }

    const WHITE: [f64; 3] = [1.0; 3];
    const PAVEMENT: [f64; 3] = [0.15; 3];

    #[test]
    fn the_magnitude_scale_gives_the_atlas_levels() {
        assert!((mag_to_cd_m2(22.0) / NATURAL_ZENITH_CD_M2 - 1.0).abs() < 0.03);
        assert!((mag_to_cd_m2(18.0) - 6.81e-3).abs() < 2e-5);
        assert!((cd_m2_to_mag(mag_to_cd_m2(17.3)) - 17.3).abs() < 1e-9);
    }

    /// A full moon 60 degrees from the zenith, k 0.172 (the paper's Mauna Kea value): the zenith
    /// takes 1090 nL (the equations by hand: f 344 772, I* 0.029107, 0.74128, 0.14651).
    #[test]
    fn the_moonlit_zenith_is_krisciunas_and_schaefers() {
        let moon = [(60.0 * DEG).sin(), (60.0 * DEG).cos(), 0.0];
        let l = moonlit_luminance([0.0, 1.0, 0.0], moon, 0.0, 0.172);
        assert!((l / 3.1831e-6 - 1090.0).abs() < 11.0, "{} nL", l / 3.1831e-6);
        assert_eq!(moonlit_luminance([0.0, 1.0, 0.0], [1.0, -0.1, 0.0], 0.0, 0.172), 0.0);
        // its colour: bluer than the moon (Rayleigh's lobe), the luminance kept
        let c = moonlit_sky([0.0, 1.0, 0.0], moon, 0.0, &clear());
        assert!(c[2] / c[0] > 1.5 && (luma(c) / moonlit_luminance([0.0, 1.0, 0.0], moon, 0.0, 1.086 * clear().tau()[1]) - 1.0).abs() < 1e-9);
    }

    /// The B37 captures' lamp count: all columns or all arterial heads, the zenith is within
    /// 0.75 mag of the atlas's 18.0 (by hand: 18.64 and 17.45).
    #[test]
    fn the_inventorys_glow_is_in_the_atlas_band() {
        for head in [5.12, 8.84] {
            let c = city(38_327, head);
            assert!(c.centre[0].abs() < 50.0 && c.centre[1].abs() < 50.0 && (c.rms_radius_m - 4400.0).abs() < 50.0, "{c:?}");
            let mag = cd_m2_to_mag(luma(c.zenith(WHITE, PAVEMENT, &clear())));
            assert!((mag - crate::urban_sky::ZENITH_MAG_ARCSEC2).abs() < 0.75, "head {head}: {mag}");
        }
        assert_eq!(CityGlow::from_lamps(&[]), None);
    }

    #[test]
    fn the_glow_brightens_and_reddens_toward_the_horizon() {
        let (c, m) = (city(38_327, 8.84), clear());
        let z = c.zenith(WHITE, PAVEMENT, &m);
        let zen = c.radiance(z, [0.0, 1.0, 0.0], [0.0; 3], 1e9, &m);
        let low = c.radiance(z, [(4.0 * DEG).cos(), (4.0 * DEG).sin(), 0.0], [-4000.0, 0.0, 0.0], 1e9, &m);
        // (by hand: 3.06 x the centre's zenith, blue/red 0.46 of it)
        assert!(luma(low) > 2.5 * luma(zen) && low[2] / low[0] < 0.7 * zen[2] / zen[0], "{zen:?} {low:?}");
        // and falls away from the lamps
        assert!(c.zenith_at([30_000.0, 0.0]) < 0.02);
    }

    /// A 30 lx pool on pavement of albedo 0.15 against the moonless sky 23 degrees up over the
    /// centre: between the photos' 5.3 (C1) and 7.5 stops (by hand: 6.16).
    #[test]
    fn the_sky_is_stops_under_a_lamp_pool() {
        let (c, m) = (city(38_327, 8.84), clear());
        let d = [(23.0 * DEG).cos(), (23.0 * DEG).sin(), 0.0];
        let sky = luma(c.radiance(c.zenith(WHITE, PAVEMENT, &m), d, [0.0; 3], 1e9, &m)) + luma(natural_sky(d));
        let stops = (0.15 * 30.0 / std::f64::consts::PI / sky).log2();
        assert!((5.3..7.5).contains(&stops), "{stops}");
    }

    /// At the B37 captures' lamp scale (0.107396 look units per cd/m2, their `bloom_w2.z`) the
    /// scale is 0.03145 (by hand: 2.54e-6 x 10^-0.4 lx over pi x 0.012 x 8.1812e-5 sr = 0.32784
    /// cd/m2, x 0.107396 / (1.3 x 0.95 x 0.90647)), and the drawn core of a full night's
    /// first-magnitude star integrates to its flux.
    #[test]
    fn a_star_carries_its_flux() {
        let upl = 0.107396;
        let k = star_flux_scale(upl);
        assert!((k - 0.03145).abs() < 2e-4, "{k}");
        let drawn_lux = STAR_LEVEL_NIGHT * k * STAR_CORE_GAIN * STAR_TINT_LUMA * std::f64::consts::PI * STAR_CORE_CELLS2 * star_cell_sr() / upl;
        assert!((drawn_lux / (STAR_MAG0_LUX * 10f64.powf(-0.4)) - 1.0).abs() < 1e-9);
        assert_eq!(crate::urban_sky::FULL_MAG, 1.0);
    }
}
