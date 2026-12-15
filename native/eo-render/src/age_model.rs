//! (`--age-model` / `--no-age-model`, Priority 4 / SU4) Unified physical weathering,
//! curvature-driven edge wear, cavity grime, and height-based 3-layer material blending.
//!
//! Replaces ad-hoc city-locked heuristics with physical exposure inputs:
//! - Hemispheric sun dose (equator-facing bleach/chalking vs pole-facing damp/moss),
//! - Gravity-aligned rain run-off streaks and ground-splash damp band,
//! - Generic sky-facing accumulation mask (`up_mask`, ready for dust/moss now and snow later),
//! - Screen-space + height-map curvature (`age_curvature`) driving convex edge chipping and
//!   concave crevice grime,
//! - Sharp height-based 3-layer blending (`substrate <-> coating <-> grime/moss`).

/// The WGSL shader source for `--age-model` (appended to the city shader; stripped when off).
pub fn wgsl() -> &'static str {
    crate::wgsl!("age_model.wgsl")
}

/// CPU mirror of the C1-continuous 3-layer height blend (`age_height_blend3` in `age_model.wgsl`).
pub fn height_blend3(weights: [f32; 3], heights: [f32; 3], sharpness: f32) -> [f32; 3] {
    let gain = 1.45_f32;
    let soft = sharpness.clamp(0.05, 0.65);
    let a = [
        heights[0] + weights[0] * gain,
        heights[1] + weights[1] * gain,
        heights[2] + weights[2] * gain,
    ];
    let top = a[0].max(a[1]).max(a[2]) - soft;
    let b = [
        (a[0] - top).max(0.0) * weights[0].max(0.0),
        (a[1] - top).max(0.0) * weights[1].max(0.0),
        (a[2] - top).max(0.0) * weights[2].max(0.0),
    ];
    let sum = (b[0] + b[1] + b[2]).max(1e-6);
    [b[0] / sum, b[1] / sum, b[2] / sum]
}

/// CPU mirror of hemispheric sun-facing dose (equator-facing walls get higher UV bleach;
/// pole-facing walls retain more damp shade and moss). `lat_deg > 0` = northern hemisphere
/// (equator is south, `+Z` in Earth Online's right-handed ENU-derived world where `-Z` is north).
pub fn sun_dose_for_hemisphere(normal_xz: [f32; 2], lat_deg: f32) -> f32 {
    // In Earth Online: +X = East, -Z = North, +Z = South.
    let eq_z = if lat_deg >= 0.0 { 1.0_f32 } else { -1.0_f32 };
    let eq_dir = [0.18_f32, eq_z * 0.9836]; // slight WSW afternoon peak + equatorial bias
    let dot = normal_xz[0] * eq_dir[0] + normal_xz[1] * eq_dir[1];
    (dot * 0.5 + 0.5).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn height_blend3_normalizes_and_snaps_to_high_relief() {
        let w = height_blend3([0.45, 0.45, 0.10], [0.85, 0.20, 0.10], 0.12);
        let sum = w[0] + w[1] + w[2];
        assert!((sum - 1.0).abs() < 1e-5, "weights must sum to 1, got {sum}");
        assert!(w[0] > 0.95, "higher substrate relief should dominate cleanly, got {w:?}");
        let w_crevice = height_blend3([0.25, 0.25, 0.50], [0.20, 0.20, 0.85], 0.12);
        assert!(w_crevice[2] > 0.95, "crevice grime/moss height should win cleanly, got {w_crevice:?}");
        // Continuity near w = 0: must never jump discontinuously across w = 0.001 (prevents blotch cliffs).
        let w_lo = height_blend3([0.0, 0.9995, 0.0005], [0.5, 0.5, 0.5], 0.52);
        let w_hi = height_blend3([0.0, 0.9985, 0.0015], [0.5, 0.5, 0.5], 0.52);
        assert!((w_hi[2] - w_lo[2]).abs() < 0.01, "blend must be continuous near zero weight: {w_lo:?} -> {w_hi:?}");
    }

    #[test]
    fn hemisphere_sun_dose_flips_cleanly_north_vs_south() {
        // Facing South (+Z) in Northern Hemisphere (+37.7 deg SF) == facing North (-Z) in Southern Hemisphere (-35 deg).
        let sf_south = sun_dose_for_hemisphere([0.0, 1.0], 37.77);
        let sf_north = sun_dose_for_hemisphere([0.0, -1.0], 37.77);
        let syd_north = sun_dose_for_hemisphere([0.0, -1.0], -35.0);
        let syd_south = sun_dose_for_hemisphere([0.0, 1.0], -35.0);
        assert!(sf_south > 0.9 && sf_north < 0.1, "SF south={sf_south}, north={sf_north}");
        assert!((sf_south - syd_north).abs() < 1e-5, "southern hemisphere must mirror northern cleanly");
        assert!((sf_north - syd_south).abs() < 1e-5);
    }
}
