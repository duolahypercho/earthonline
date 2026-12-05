//! The light a swimmer sees under water (the water-look track): the water's
//! inherent optics per render channel, the in-water radiance by view
//! direction that follows from them, and the open Pacific's clarity by the
//! season and the sea state. eo-render's submerged camera (underwater.wgsl)
//! reads the numbers made here: the bay's as WGSL constants
//! (`wgsl_constants`), the Pacific's per frame (`Channels::pack`).
//!
//! - `--dive-radiance`: the volume's light by direction. A camera under water
//!   sees the radiance of the light field around it; that field is brightest
//!   looking up (Snell's window and the forward-scattered downwelling light),
//!   dim sideways and darkest looking down. The asymptotic field is modelled
//!   per wavelength as log-linear in the view's cosine between three nodes,
//!   nadir, horizon and zenith (`radiance_nodes`), normalised to the
//!   downwelling irradiance, with the nadir from Gordon et al. 1988 and the
//!   scalar irradiance from Gershun's law. The bay's water (`BAY`) is fitted to
//!   the measured diffuse attenuation (USGS station 20) and to the owner's
//!   ~3 / m beam extinction (eo-water `optics::BAY`).
//! - `--sea-clarity`: the open Pacific's water (`pacific`) by the day of the
//!   year (a seasonal chlorophyll climatology through Case-1 bio-optics) and
//!   the sea state (resuspended mineral silt), in place of one constant.

use crate::optics::{kd_lee2005, pure_water_a, spectral_rgb, cie_xyz, xyz_to_linear_srgb};
use std::f64::consts::TAU;

/// Gordon et al. 1988 (J. Geophys. Res. 93(D9), 10909) just below the
/// surface: rrs = Lu / Ed = 0.0949 u + 0.0794 u^2, u = bb / (a + bb) (sr^-1).
pub fn rrs_below(a: f64, bb: f64) -> f64 {
    let u = bb / (a + bb).max(1e-12);
    0.0949 * u + 0.0794 * u * u
}

/// Seawater's own scattering (1/m), Morel (1974) as optics.rs uses it:
/// 0.00288 / m at 500 nm times (l / 500)^-4.32; half of it is backscattered.
pub fn seawater_b(nm: f64) -> f64 {
    0.00288 * (nm / 500.0).powf(-4.32)
}

/// One population of suspended particles: its scattering at 550 nm (1/m),
/// the spectral exponent of b (b(l) = b(550) (550 / l)^gamma) and its
/// backscattering ratio bb / b.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particles {
    pub b_550: f64,
    pub gamma: f64,
    pub bb_ratio: f64,
}

/// A body of water by what it holds: the lumped non-water absorption (CDOM,
/// detritus and pigment, one exponential a_dg(440) exp(-S (l - 440)), as the
/// QAA lumps them; Lee, Carder and Arnone 2002) and two particle populations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Water {
    pub a_dg_440: f64,
    pub s_dg: f64,
    pub particles: [Particles; 2],
}

const NONE: Particles = Particles { b_550: 0.0, gamma: 0.0, bb_ratio: 0.0 };

impl Water {
    /// (a, b, bb) per metre at a wavelength.
    pub fn iop_at(&self, nm: f64) -> (f64, f64, f64) {
        let a = pure_water_a(nm) + self.a_dg_440 * (-self.s_dg * (nm - 440.0)).exp();
        let bw = seawater_b(nm);
        let (mut b, mut bb) = (bw, 0.5 * bw);
        for p in &self.particles {
            let bp = p.b_550 * (550.0 / nm).powf(p.gamma);
            b += bp;
            bb += p.bb_ratio * bp;
        }
        (a, b, bb)
    }

    /// The diffuse attenuation of downwelling irradiance (Lee, Du and Arnone 2005).
    pub fn kd_at(&self, nm: f64) -> f64 {
        let (a, _, bb) = self.iop_at(nm);
        kd_lee2005(a, bb)
    }

    /// The attenuation of photosynthetically available radiation (400-700 nm,
    /// counted in quanta of a 6504 K daylight) over the top `z` metres, as a
    /// profiling PAR sensor measures it.
    pub fn kd_par(&self, z: f64) -> f64 {
        let (mut top, mut down) = (0.0, 0.0);
        let mut nm = 400.0;
        while nm <= 700.0 + 1e-9 {
            let q = planck(nm) * nm; // energy to quanta
            top += q;
            down += q * (-self.kd_at(nm) * z).exp();
            nm += 5.0;
        }
        -(down / top).ln() / z
    }
}

/// Planck's spectral radiance at `nm` for 6504 K (relative), the daylight optics.rs integrates with.
fn planck(nm: f64) -> f64 {
    let l = nm * 1e-9;
    1.0 / (l.powi(5) * ((1.438_777e-2 / (l * 6504.0)).exp() - 1.0))
}

/// A channel's mean of a positive spectral quantity weighted by a positive
/// spectrum, through the sRGB primaries' sensitivities clipped at zero (a mean
/// stays inside the range of what it averages, which the colorimetric ratio
/// with the primaries' negative lobes does not promise).
fn channel_mean(f: impl Fn(f64) -> f64, w: impl Fn(f64) -> f64) -> [f64; 3] {
    let (mut num, mut den) = ([0.0; 3], [0.0; 3]);
    let mut nm = 380.0;
    while nm <= 700.0 + 1e-9 {
        let s = xyz_to_linear_srgb(cie_xyz(nm)).map(|v| v.max(0.0));
        let e = planck(nm) * w(nm);
        let v = f(nm);
        for i in 0..3 {
            num[i] += v * e * s[i];
            den[i] += e * s[i];
        }
        nm += 5.0;
    }
    std::array::from_fn(|i| num[i] / den[i].max(1e-30))
}

/// The asymptotic in-water radiance by view direction at one wavelength, per
/// unit downwelling irradiance (sr^-1): (nadir, horizon, zenith) for a view
/// down, level and up. Between them ln L is linear in the view's cosine mu
/// (mu = 1 looking up), so with kappa = ln(zenith / horizon) and
/// lambda = ln(horizon / nadir):
///
/// - Ed = 2 pi Lh M1(kappa) = 1, M1(k) = (e^k (k - 1) + 1) / k^2 (the light
///   seen looking up travels down);
/// - the nadir is Gordon et al.'s rrs (`rrs_below`);
/// - the scalar irradiance follows Gershun's law, a E0 = Kd (Ed - Eu)
///   (Gershun 1939; Mobley 1994, "Light and Water", eq. 5.21, with the net
///   irradiance falling at Kd), Eu = 2 pi Lh M1(-lambda).
///
/// INFERRED: the three-node shape. It meets the measured nadir and the field's
/// energy balance. It stands for the broad field outside the sun's forward
/// lobe, which the submerged camera adds as the sun's own single scatter
/// (underwater.wgsl `uw_phase_forward`): its mean cosine is held to 0.5-0.7.
/// The whole downwelling field's mean cosine reaches 0.8-0.9 near the surface
/// in clear water, most of the excess in the sun's direction; Kirk's Monte
/// Carlo fields (Kirk 1994, "Light and Photosynthesis in Aquatic Ecosystems",
/// 2nd ed., ch. 6) fall toward 0.6-0.7 at depth for the scattering-to-
/// absorption ratios of these waters (b/a 5 off the coast, 10 in the bay).
/// A log-linear field fitted to 0.82 put the horizon at 1/200 of the zenith
/// and drew a near-black level view under a glowing band; at 0.7 it is about
/// 1/20 (Tyler 1960, Bull. Scripps Inst. Oceanogr. 7, 363, measured clear lake
/// water's horizontal radiance at a few hundredths of the zenith's). Gershun's
/// balance holds within the cap.
pub fn radiance_nodes(a: f64, bb: f64, kd: f64) -> [f64; 3] {
    let m1 = |k: f64| if k.abs() < 1e-4 { 0.5 + k / 3.0 } else { (k.exp() * (k - 1.0) + 1.0) / (k * k) };
    let m0 = |k: f64| if k.abs() < 1e-4 { 1.0 + 0.5 * k } else { (k.exp() - 1.0) / k };
    let ln = rrs_below(a, bb).max(1e-6);
    let mut lh = 2.0 * ln;
    let mut kappa = 0.0;
    for _ in 0..80 {
        let lambda = (lh / ln).ln();
        let eu = TAU * lh * m1(-lambda);
        let e0u = TAU * lh * m0(-lambda);
        let e0 = kd / a * (1.0 - eu);
        // E0d / Ed = 1 / mean cosine of the downwelling light
        let target = (e0 - e0u).clamp(1.0 / 0.7, 1.0 / 0.5);
        let (mut lo, mut hi) = (0.0f64, 60.0f64);
        for _ in 0..60 {
            let k = 0.5 * (lo + hi);
            if m0(k) / m1(k) > target { lo = k } else { hi = k }
        }
        kappa = 0.5 * (lo + hi);
        lh = 0.5 * (lh + 1.0 / (TAU * m1(kappa)));
    }
    [ln, lh, lh * kappa.exp()]
}

/// A colour into the sRGB gamut: light under water that has lost its red is
/// bluer than sRGB's blue-green edge, its red channel negative. Desaturate it
/// toward its own luminance until every channel holds at least 2 % of it (a
/// camera's gamut clip; the luminance is kept).
pub fn into_gamut(c: [f64; 3]) -> [f64; 3] {
    let y = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(1e-9);
    let floor = 0.02 * y;
    let lo = c[0].min(c[1]).min(c[2]);
    if lo >= floor {
        return c;
    }
    let s = (y - floor) / (y - lo);
    c.map(|v| y + s * (v - y))
}

/// The water per render channel at a reference depth: each rate weighted by
/// the daylight that reached that depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channels {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub bb: [f64; 3],
    /// beam attenuation c = a + b (1/m): what veils an object along the sightline
    pub c: [f64; 3],
    /// the diffuse attenuation of the downwelling light (1/m), from the colour that reaches `z_ref`
    pub kd: [f64; 3],
    /// the radiance by view direction per unit downwelling irradiance (sr^-1):
    /// nadir, horizon, zenith, each the colour the eye sees at `z_ref`
    pub nodes: [[f64; 3]; 3],
}

impl Channels {
    pub fn of(w: &Water, z_ref: f64) -> Self {
        let light = |nm: f64| (-w.kd_at(nm) * z_ref).exp();
        // the downwelling light's colour at z_ref (the colorimetric ratio to daylight)
        let t = into_gamut(spectral_rgb(light));
        let kd = t.map(|v| -v.ln() / z_ref);
        let a = channel_mean(|nm| w.iop_at(nm).0, light);
        let b = channel_mean(|nm| w.iop_at(nm).1, light);
        let bb = channel_mean(|nm| w.iop_at(nm).2, light);
        let c = std::array::from_fn(|i| a[i] + b[i]);
        // the radiance each way at z_ref, colorimetrically, over the downwelling light there
        let node = |k: usize| {
            let l = into_gamut(spectral_rgb(|nm| {
                let (a, _, bb) = w.iop_at(nm);
                radiance_nodes(a, bb, kd_lee2005(a, bb))[k] * light(nm)
            }));
            std::array::from_fn::<f64, 3, _>(|i| l[i] / t[i])
        };
        Self { a, b, bb, c, kd, nodes: [node(0), node(1), node(2)] }
    }

    /// The horizontal sighting range of a black object (m), Zaneveld and Pegau
    /// 2003 (Opt. Express 11(23), 2997): y = 4.8 / c, in the green channel.
    pub fn visibility_m(&self) -> f64 {
        4.8 / self.c[1]
    }

    /// The submerged camera's rows (water.rs `WaterUniform::dive`, water_common.wgsl
    /// `WaterU.dive`): c with the visibility, b, Kd, then the nadir, horizon and zenith radiance.
    pub fn pack(&self) -> [[f32; 4]; 6] {
        let r = |v: [f64; 3], w: f64| [v[0] as f32, v[1] as f32, v[2] as f32, w as f32];
        [r(self.c, self.visibility_m()), r(self.b, 0.0), r(self.kd, 0.0), r(self.nodes[0], 0.0), r(self.nodes[1], 0.0), r(self.nodes[2], 0.0)]
    }
}

/// The reference depths the channels are taken at (m): the bay's swimmer near
/// the top of its murk, the reef's at its kelp's mid depth.
pub const BAY_REF_M: f64 = 1.5;
pub const PACIFIC_REF_M: f64 = 5.0;

/// San Francisco Bay at Aquatic Park, Black Point and the Ferry Building.
///
/// Fitted to two numbers:
/// - the diffuse attenuation of PAR, 0.80 / m: the median of 102 profiles at
///   USGS station 20 (Blossom Rock, between Aquatic Park and the Ferry
///   Building) in 2016-2021 (optics.rs `COVE_DAYLIGHT_KD`, already the cove's);
/// - the beam attenuation in the green, 3.0 / m: optics::BAY's extinction (the
///   owner's measured murk, ~1.3-1.6 m to a black target). It agrees with the
///   station's Kd through the Secchi relations: Holmes 1970 (Limnol. Oceanogr.
///   15, 688) Zsd Kd = 1.44 in turbid coastal water gives Zsd 1.8 m, and
///   Preisendorfer 1986 (Limnol. Oceanogr. 31, 909) Zsd (c + Kd) = 6-9 then
///   gives c = 2.5-4.2 / m.
///
/// The particles are mineral silt: bb / b 0.03, the top of the 0.015-0.03 of
/// mineral-dominated coastal particles (Twardowski et al. 2001, J. Geophys.
/// Res. 106(C7), 14129). INFERRED: the value within the range. With 0.025 the
/// fit asks for more absorption (a_dg(440) 1.12 / m) and the water seen level
/// 1.5 m down comes out 0.9 as red as green (a yellow olive); at 0.03 it is
/// 0.73, the dark olive green the owner describes for the bay. b's spectral
/// exponent 0.8 as `optics::BAY_TURBID_IOP`'s silt. b(550) 2.71 / m is about
/// 5.5 mg/L at 0.5 m^2/g (Babin et al. 2003, J. Geophys. Res. 108(C7), 3211:
/// coastal particles' mass-specific scattering), under USGS Alcatraz's
/// 10-30 mg/L at mid depth (optics.rs `BAY_TURBID_IOP`), as near the surface.
/// The lumped absorption a_dg(440) 0.87 / m (slope 0.015 / nm, the QAA's) is
/// what the fit asks for: CDOM, detritus and pigment of an estuary. The water
/// seen level 1.5 m down is 0.73 as red as green and 0.06 as blue: a dark
/// olive green (tests).
pub const BAY: Water = Water {
    a_dg_440: 0.87,
    s_dg: 0.015,
    particles: [Particles { b_550: 2.71, gamma: 0.8, bb_ratio: 0.03 }, NONE],
};

/// The open Pacific as the dive drew it before `--sea-clarity`: optics.rs
/// `COAST_IOP`'s absorption (a_dg(440) 0.08 / m) and `optics::COASTAL`'s
/// scattering (0.095 / m at 550 nm) with its backscatter (0.006 / m).
pub const PACIFIC_CONSTANT: Water = Water {
    a_dg_440: 0.08,
    s_dg: 0.015,
    particles: [Particles { b_550: 0.093, gamma: 1.0, bb_ratio: 0.065 }, NONE],
};

/// INFERRED: the surface chlorophyll (mg m^-3) of the nearshore Gulf of the
/// Farallones through the year, nodes at days 15, 75, 120, 165, 210, 255, 285,
/// 330. The timing follows the region's three oceanographic seasons (Garcia-
/// Reyes and Largier 2012, J. Geophys. Res. 117, C03010: upwelling from
/// spring into early summer, relaxation in late summer and autumn, storms in
/// winter): upwelled nutrients bloom in late spring (several mg m^-3); in the
/// autumn's relaxation the offshore oceanic water comes inshore and is the
/// clearest of the year (0.6-0.9); winter about 1. The magnitudes are set
/// within the 0.5-10 mg m^-3 range of nearshore California Current surface
/// water, not from a measured series.
pub const PACIFIC_CHL: [(f64, f64); 8] = [(15.0, 1.0), (75.0, 1.6), (120.0, 3.2), (165.0, 3.8), (210.0, 2.4), (255.0, 0.9), (285.0, 0.6), (330.0, 0.8)];

/// The chlorophyll on a day of the year (periodic, linear between the nodes).
pub fn pacific_chl(day: f64) -> f64 {
    let d = day.rem_euclid(365.0);
    let n = PACIFIC_CHL.len();
    for k in 0..n {
        let (d0, c0) = PACIFIC_CHL[k];
        let (d1, c1) = if k + 1 < n { PACIFIC_CHL[k + 1] } else { (PACIFIC_CHL[0].0 + 365.0, PACIFIC_CHL[0].1) };
        let dd = if d < PACIFIC_CHL[0].0 { d + 365.0 } else { d };
        if dd >= d0 && dd <= d1 {
            return c0 + (c1 - c0) * (dd - d0) / (d1 - d0);
        }
    }
    PACIFIC_CHL[0].1
}

/// INFERRED: the silt a stormy sea stirs into the reef's water (mg/L) at the
/// sea state's storm share (eo-water waves.rs `SeaState::storm`, 0 calm .. 1
/// a storm): winter swell over 5-15 m of water and the runoff the bay sends
/// out raise suspended mineral matter by a few mg/L.
pub const STORM_SILT_MG_L: f64 = 3.0;

/// The open Pacific outside the Gate (Mile Rocks, Lands End, Ocean Beach) on a
/// day of the year and at a storm share, as Case-1 water of that chlorophyll
/// plus the stirred silt:
/// - phytoplankton absorption at 440 nm 0.0654 Chl^0.728 (Bricaud et al. 1998,
///   J. Geophys. Res. 103(C13), 31033), with coloured dissolved matter and
///   detritus covarying at 0.3 of it (INFERRED: CDOM tracks the bloom in Case-1
///   water; at Chl 1 the lump is 0.085 / m, `optics::COAST_IOP`'s 0.08);
/// - particle scattering b(550) = 0.416 Chl^0.766 with spectral exponent
///   0.5 (log10 Chl - 0.3) under Chl 2 and 0 above, and backscattering ratio
///   0.002 + 0.01 (0.5 - 0.25 log10 Chl) (Morel and Maritorena 2001, J.
///   Geophys. Res. 106(C4), 7163, after Loisel and Morel 1998);
/// - the silt: 0.5 m^2/g of scattering (Babin et al. 2003), exponent 0.3,
///   bb / b 0.02 (Twardowski et al. 2001).
pub fn pacific(day: f64, storm: f64) -> Water {
    let chl = pacific_chl(day).max(0.05);
    let log = chl.log10();
    let a_ph = 0.0654 * chl.powf(0.728);
    Water {
        a_dg_440: 1.3 * a_ph,
        s_dg: 0.015,
        particles: [
            Particles { b_550: 0.416 * chl.powf(0.766), gamma: if chl < 2.0 { 0.5 * (log - 0.3) } else { 0.0 }, bb_ratio: 0.002 + 0.01 * (0.5 - 0.25 * log) },
            Particles { b_550: 0.5 * STORM_SILT_MG_L * storm.clamp(0.0, 1.0), gamma: 0.3, bb_ratio: 0.02 },
        ],
    }
}

/// The submerged camera's constants for the bay (water.rs adds them to underwater.wgsl).
pub fn wgsl_constants() -> String {
    let ch = Channels::of(&BAY, BAY_REF_M);
    let v3 = |v: [f64; 3]| format!("vec3<f32>({:.6}, {:.6}, {:.6})", v[0], v[1], v[2]);
    let mut s = String::from("// generated by eo-water dive::wgsl_constants (the bay's water as the diver sees it)\n");
    s.push_str(&format!("const UW_BAY_C: vec3<f32> = {};\n", v3(ch.c)));
    s.push_str(&format!("const UW_BAY_B: vec3<f32> = {};\n", v3(ch.b)));
    s.push_str(&format!("const UW_BAY_KD: vec3<f32> = {};\n", v3(ch.kd)));
    s.push_str(&format!("const UW_BAY_LN: vec3<f32> = {};\n", v3(ch.nodes[0])));
    s.push_str(&format!("const UW_BAY_LH: vec3<f32> = {};\n", v3(ch.nodes[1])));
    s.push_str(&format!("const UW_BAY_LZ: vec3<f32> = {};\n", v3(ch.nodes[2])));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];
    fn luma(v: [f64; 3]) -> f64 {
        (0..3).map(|i| v[i] * LUMA[i]).sum()
    }

    #[test]
    fn the_bay_meets_the_station_and_the_murk() {
        let ch = Channels::of(&BAY, BAY_REF_M);
        let par = BAY.kd_par(2.0);
        eprintln!("bay: Kd(PAR) {par:.3}; channels {ch:?}; visibility {:.2} m", ch.visibility_m());
        // USGS station 20's median Kd(PAR)
        assert!((par - 0.80).abs() < 0.03, "{par}");
        // optics::BAY's ~3 / m in the green, and a black target lost at 1.3-1.8 m
        assert!((ch.c[1] - 3.0).abs() < 0.2, "{:?}", ch.c);
        assert!((1.3..1.8).contains(&ch.visibility_m()), "{}", ch.visibility_m());
        // olive green: the water seen level 1.5 m down 0.6-0.85 as red as green, little blue
        let level: Vec<f64> = (0..3).map(|i| ch.nodes[1][i] * (-ch.kd[i] * 1.5).exp()).collect();
        eprintln!("level radiance at 1.5 m per unit Ed: {level:?}");
        assert!((0.6..0.85).contains(&(level[0] / level[1])) && level[2] / level[1] < 0.15, "{level:?}");
    }

    #[test]
    fn the_field_is_bright_overhead_and_dark_below() {
        for (w, z) in [(BAY, BAY_REF_M), (pacific(265.0, 0.0), PACIFIC_REF_M), (pacific(150.0, 1.0), PACIFIC_REF_M), (PACIFIC_CONSTANT, PACIFIC_REF_M)] {
            let ch = Channels::of(&w, z);
            let [n, h, zen] = ch.nodes;
            eprintln!("nodes nadir {n:?} horizon {h:?} zenith {zen:?}");
            for i in 0..3 {
                assert!(zen[i] > 3.0 * h[i] && h[i] > 0.5 * n[i], "{i}: {n:?} {h:?} {zen:?}");
            }
            // the nadir is Gordon's rrs: 0.001-0.05 sr^-1 from clear to turbid water
            assert!((0.0005..0.05).contains(&luma(n)), "{n:?}");
        }
    }

    #[test]
    fn the_nodes_meet_their_constraints() {
        for (a, bb, kd) in [(0.3, 0.06, 0.6), (0.07, 0.004, 0.09), (1.1, 0.08, 1.6)] {
            let [n, h, z] = radiance_nodes(a, bb, kd);
            let (k, l) = ((z / h).ln(), (h / n).ln());
            let m1 = |k: f64| if k.abs() < 1e-4 { 0.5 } else { (k.exp() * (k - 1.0) + 1.0) / (k * k) };
            let ed = TAU * h * m1(k);
            assert!((ed - 1.0).abs() < 1e-3, "Ed {ed}");
            assert!((n - rrs_below(a, bb)).abs() < 1e-9);
            assert!(l.is_finite() && k > 0.0, "{n} {h} {z}");
        }
    }

    #[test]
    fn the_pacific_is_clearest_in_autumn_and_calm() {
        let at = |day: f64, storm: f64| Channels::of(&pacific(day, storm), PACIFIC_REF_M).visibility_m();
        let (autumn, spring, storm) = (at(265.0, 0.0), at(150.0, 0.0), at(15.0, 1.0));
        eprintln!("Pacific visibility: day 265 calm {autumn:.1} m, day 150 calm {spring:.1} m, day 15 storm {storm:.1} m; constant {:.1} m", Channels::of(&PACIFIC_CONSTANT, PACIFIC_REF_M).visibility_m());
        // the game's default day (265) on a calm sea: the clear end of a 2-15 m range
        assert!((10.0..14.0).contains(&autumn), "{autumn}");
        assert!(spring < 0.6 * autumn && spring > 2.0, "{spring}");
        assert!(storm < 0.6 * autumn && storm > 1.5, "{storm}");
        // the chlorophyll's year wraps without a step
        assert!((pacific_chl(364.9) - pacific_chl(0.1)).abs() < 0.02);
        // Case-1 at Chl 1 meets optics.rs's coastal lump
        assert!((pacific(15.0, 0.0).a_dg_440 - 0.085).abs() < 0.01);
    }

    #[test]
    fn the_constant_pacific_is_the_dive_as_before() {
        // optics::COASTAL's scatter in the green and COAST_IOP's absorption: ~0.17 / m, 28 m
        let ch = Channels::of(&PACIFIC_CONSTANT, PACIFIC_REF_M);
        assert!((ch.c[1] - 0.17).abs() < 0.03, "{:?}", ch.c);
    }
}
