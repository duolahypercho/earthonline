//! Optical endmembers for mixing water masses. A body of water may sample
//! any mixture, or supply its own measured absorption, scattering and
//! backscattering. All rates are inverse metres, in [`optics::RGB_NM`] order.
//! The marine and inland shaders share the same generated coefficients.

use crate::dive::{self, Particles, Water};
use crate::optics::{self, SILT_IOP};
use std::fmt::Write;

// INFERRED fallback compositions, not measurements at individual sites.
// Use dive::Water's molecular scattering approximation in fresh water too.
// The exponential at 440 nm represents coloured matter, detritus and pigment.
// Particle concentration changes total scattering at 550 nm. Fine organic
// particles return a smaller fraction of this light than suspended minerals
// (see the optical models and sources in dive::pacific and dive::BAY).
const fn water(a_dg_440: f64, b_550: f64, gamma: f64, bb_ratio: f64) -> Water {
    Water {
        a_dg_440,
        s_dg: optics::A_DG_SLOPE,
        particles: [
            Particles {
                b_550,
                gamma,
                bb_ratio,
            },
            Particles {
                b_550: 0.0,
                gamma: 0.0,
                bb_ratio: 0.0,
            },
        ],
    }
}

/// Clear offshore water with little suspended matter.
pub const OCEAN: Water = water(0.018, 0.045, 0.75, 0.009);
/// Shelf water and a sediment-bearing estuary share the diver's calibration.
pub const COAST: Water = dive::PACIFIC_CONSTANT;
pub const ESTUARY: Water = dive::BAY;
/// Clear freshwater, an organic-rich pond, and a river carrying mineral sediment.
pub const LAKE: Water = water(0.065, 0.11, 1.2, 0.014);
// Moderate coloured matter with both organic particles and mineral fines.
// Keep beam extinction high without absorbing most of the diffuse return.
pub const POND: Water = Water {
    a_dg_440: 0.55,
    s_dg: optics::A_DG_SLOPE,
    particles: [
        Particles {
            b_550: 0.75,
            gamma: 0.9,
            bb_ratio: 0.013,
        },
        Particles {
            b_550: 0.60,
            gamma: 0.3,
            bb_ratio: 0.02,
        },
    ],
};
pub const RIVER: Water = water(3.5, 6.5, 0.3, 0.022);
/// Resuspended sand, with the mineral backscatter fraction of dive::pacific.
pub const SILT: Water = water(
    SILT_IOP.a_dg_440,
    SILT_IOP.bbp_550 / 0.02,
    SILT_IOP.eta,
    0.02,
);

const END_MEMBERS: [(&str, Water); 7] = [
    ("OCEAN", OCEAN),
    ("COAST", COAST),
    ("ESTUARY", ESTUARY),
    ("LAKE", LAKE),
    ("POND", POND),
    ("RIVER", RIVER),
    ("SILT", SILT),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    /// Deep remote-sensing reflectance (sr^-1), multiplied by incident irradiance.
    pub rrs: [f64; 3],
    /// Diffuse attenuation of downwelling light.
    pub kd: [f64; 3],
    /// Absorption.
    pub a: [f64; 3],
    /// Total scattering.
    pub b: [f64; 3],
    /// The part of scattering directed back.
    pub bb: [f64; 3],
}

impl Profile {
    /// Accept surveyed coefficients only when each band is physical. Backscatter
    /// counts toward total scattering. Beam extinction is a + b, never a + b + bb.
    pub fn measured(a: [f64; 3], b: [f64; 3], bb: [f64; 3]) -> Option<Self> {
        for i in 0..3 {
            if !(a[i] > 0.0 && bb[i] >= 0.0 && b[i] >= bb[i] && (a[i] + b[i]).is_finite()) {
                return None;
            }
        }
        let rrs = std::array::from_fn(|i| optics::rrs_of(a[i], bb[i]));
        let kd = std::array::from_fn(|i| optics::kd_lee2005(a[i], bb[i]));
        kd.into_iter()
            .all(f64::is_finite)
            .then_some(Self { rrs, kd, a, b, bb })
    }

    pub fn from_water(w: &Water) -> Option<Self> {
        let samples = optics::RGB_NM.map(|nm| w.iop_at(nm));
        Self::measured(
            samples.map(|s| s.0),
            samples.map(|s| s.1),
            samples.map(|s| s.2),
        )
    }

    /// Mix optical coefficients by volume fraction before solving for colour.
    pub fn mix(self, other: Self, fraction: f64) -> Option<Self> {
        if !fraction.is_finite() {
            return None;
        }
        let t = fraction.clamp(0.0, 1.0);
        let mix = |x: [f64; 3], y: [f64; 3]| std::array::from_fn(|i| x[i] * (1.0 - t) + y[i] * t);
        Self::measured(
            mix(self.a, other.a),
            mix(self.b, other.b),
            mix(self.bb, other.bb),
        )
    }

    /// Sun and sky light attenuate on the way down. The bed's image then loses
    /// contrast over its refracted path back to the surface. Both lengths in m.
    pub fn bottom_transmission(self, depth: f64, ray_length: f64) -> [f64; 3] {
        std::array::from_fn(|i| {
            (-self.kd[i] * depth.max(0.0) - (self.a[i] + self.b[i]) * ray_length.max(0.0)).exp()
        })
    }
}

/// WGSL equivalents of optics::rrs_of and optics::kd_lee2005. Recompute both
/// for a mixture so e.g. a little silt can strongly colour very clear water.
pub fn wgsl_constants() -> String {
    let mut src = String::from(
        r#"
struct WP_Profile {
    rrs: vec3f,
    kd: vec3f,
    a: vec3f,
    b: vec3f,
    bb: vec3f,
}

fn wp_resolve(a: vec3f, b: vec3f, bb: vec3f) -> WP_Profile {
    let u = bb / max(a + bb, vec3f(1e-12));
    let below = 0.0949 * u + 0.0794 * u * u;
    let rrs = 0.52 * below / (vec3f(1.0) - 1.7 * below);
    let kd = 1.15 * a + 4.18 * (vec3f(1.0) - 0.52 * exp(-10.8 * a)) * bb;
    return WP_Profile(rrs, kd, a, b, bb);
}

fn wp_mix(left: WP_Profile, right: WP_Profile, fraction: f32) -> WP_Profile {
    let t = clamp(fraction, 0.0, 1.0);
    return wp_resolve(mix(left.a, right.a, t), mix(left.b, right.b, t), mix(left.bb, right.bb, t));
}

fn wp_bottom_transmission(p: WP_Profile, depth: f32, ray_length: f32) -> vec3f {
    return exp(-p.kd * max(depth, 0.0) - (p.a + p.b) * max(ray_length, 0.0));
}
"#,
    );
    let rgb = |[r, g, b]: [f64; 3]| format!("vec3f({r:.10}, {g:.10}, {b:.10})");
    for (name, water) in END_MEMBERS {
        let p = Profile::from_water(&water).expect("valid fallback water");
        writeln!(
            src,
            "const WP_{name}: WP_Profile = WP_Profile({}, {}, {}, {}, {});",
            rgb(p.rrs),
            rgb(p.kd),
            rgb(p.a),
            rgb(p.b),
            rgb(p.bb)
        )
        .unwrap();
    }
    src
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_bands_override_the_whole_composition() {
        // a = 0.9 and bb = 0.1 give Gordon's u = 0.1 and below-surface rrs = 0.010284.
        let p = Profile::measured([0.9; 3], [0.4; 3], [0.1; 3]).unwrap();
        let expected = 0.52 * 0.010284 / (1.0 - 1.7 * 0.010284);
        assert!(p.rrs.into_iter().all(|r| (r - expected).abs() < 1e-12));
        assert_eq!(p.b, [0.4; 3]);
        for invalid in [-0.1, f64::NAN, f64::INFINITY] {
            assert!(Profile::measured([0.9, invalid, 0.9], p.b, p.bb).is_none());
            assert!(Profile::measured(p.a, [invalid; 3], p.bb).is_none());
            assert!(Profile::measured(p.a, p.b, [invalid; 3]).is_none());
        }
        assert!(Profile::measured(p.a, p.b, [0.1, 0.1, 0.41]).is_none());
    }

    #[test]
    fn two_way_bottom_visibility_and_hue_follow_water_composition() {
        let profile = |w: &Water| Profile::from_water(w).unwrap();
        let ocean = profile(&OCEAN);
        let lake = profile(&LAKE);
        let pond = profile(&POND);
        let river = profile(&RIVER);
        // Downwelling light reaches the bed, then travels back to a camera
        // looking straight down. Match the unscattered part of that return.
        let bottom = |p: Profile, z: f64| p.bottom_transmission(z, z)[1];
        assert!(bottom(ocean, 1.0) > bottom(lake, 1.0));
        assert!(bottom(lake, 1.0) > 0.7);
        assert!((0.05..0.25).contains(&bottom(pond, 1.0)));
        assert!(bottom(river, 1.0) < 0.001);
        assert!(ocean.rrs[2] > ocean.rrs[1] && ocean.rrs[1] > ocean.rrs[0]);
        assert!(pond.rrs[1] > pond.rrs[0] && pond.rrs[1] > pond.rrs[2]);
        assert!(river.rrs[0] > river.rrs[1] && river.rrs[1] > river.rrs[2]);
        for (_, water) in END_MEMBERS {
            let p = profile(&water);
            assert_eq!(bottom(p, 0.0), 1.0);
            assert_eq!(p.bottom_transmission(-0.1, -0.1), [1.0; 3]);
            assert!(bottom(p, 0.25) > bottom(p, 1.0));
            assert!(p.bottom_transmission(1.0, 1.3)[1] < bottom(p, 1.0));
            assert!(p.kd.into_iter().all(|v| v > 0.0));
        }
    }

    #[test]
    fn suspended_silt_mixes_as_matter_before_solving_the_light() {
        let clear = Profile::from_water(&LAKE).unwrap();
        let silt = Profile::from_water(&SILT).unwrap();
        assert_eq!(clear.mix(silt, -0.2), Some(clear));
        assert_eq!(clear.mix(silt, 1.1), Some(silt));
        assert!(clear.mix(silt, f64::NAN).is_none());
        let plume = clear.mix(silt, 0.125).unwrap();
        assert_eq!(plume, silt.mix(clear, 0.875).unwrap());
        for i in 0..3 {
            assert_eq!(plume.b[i], 0.875 * clear.b[i] + 0.125 * silt.b[i]);
            assert!(clear.kd[i] < plume.kd[i] && plume.kd[i] < silt.kd[i]);
        }
        // A small fraction of mineral grains disproportionately raises the
        // green return. Interpolating the final water colours would miss it.
        assert!(plume.rrs[1] > 0.875 * clear.rrs[1] + 0.125 * silt.rrs[1]);
    }
}
