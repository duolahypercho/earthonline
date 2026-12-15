//! The Golden Gate's tidal current as it carries what is in the water (the
//! swimmer: eo-player `swim`, `--swim-current`): where the current runs, and
//! how fast at a place, a depth and a height over the bed.
//!
//! - Speed and direction: the tidal current at NOAA current station SFB1203
//!   bin 18 (9 m down, 0.46 nm east of the bridge), predicted from its
//!   harmonic constants on the game's clock ([`crate::climate::tidal_current`]),
//!   along its major axis ([`crate::climate::current_axis_deg`], 72.8 deg: the
//!   flood runs toward it, into the bay; the ebb the other way). On the game's
//!   default day (265) it peaks at +1.53 m/s (flood, 10:55) and -1.21 m/s
//!   (ebb, 16:40); over the prediction year the extremes are +1.68 and
//!   -1.74 m/s.
//! - Where: the jet the water draws (water.wgsl `w_tidal`): through the
//!   narrows on the strait's axis (seaward heading 255 deg from the bridge's
//!   mid-span), full within 450 m of the axis and gone 1000 m from it, from
//!   2.5-5 km inside the bay to 3-7 km out past the bridge. The drawn jet's
//!   edges wander by up to 260 m (shader noise); this mask is its mean
//!   (INFERRED: a swimmer feels the mean jet, not its drawn edge). Outside the
//!   jet the water is still (INFERRED: the game has no other current station;
//!   the bay's other currents are weaker and unmapped here).
//! - Over depth: the 1/7 power law of a tidal current's profile, u(z) =
//!   (z / 0.32 h)^(1/7) U for z < h / 2 and 1.07 U above (Soulsby 1997,
//!   "Dynamics of Marine Sands", Thomas Telford, section 3.5; U the
//!   depth-mean, z the height over the bed, h the depth). The station's bin
//!   (9 m down in the channel) lies in the upper half, where u = 1.07 U: the
//!   station's speed is the surface's, and the bed's is less.
//! - In the shallows: INFERRED, Manning's friction law (U proportional to
//!   h^(2/3) for one surface slope) under 10 m of water, so the jet's current
//!   eases onto the shore's shoals instead of running at full speed up to the
//!   waterline.

/// The jet was fitted on the former 1.25:1 plan. Transform plan coordinates,
/// never depths or velocities. The GPU uses the same chart conversion.
pub fn chart_scale() -> f64 {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let old_chart = *LEGACY.get_or_init(|| {
        std::env::args().fold(false, |old, arg| match arg.as_str() {
            "--no-water-physics" => true,
            "--water-physics" | "--water-forces" | "--swim-current" => false,
            _ => old,
        })
    });
    if old_chart { 1.0 } else { 1.25 / crate::ground_scale() }
}

/// Bridge mid-span in the original chart coordinates.
pub const JET_ORIGIN: [f64; 2] = [-6478.0, -5791.0];
/// The strait's seaward axis (x east, z south; heading 255 deg; `w_tidal` `ax`).
pub const JET_SEAWARD: [f64; 2] = [-0.966, 0.259];
/// Across the axis: full within the second, gone past the first (m; `w_tidal`).
pub const JET_ACROSS_M: [f64; 2] = [1000.0, 450.0];
/// Along the axis, inside the bay (negative) and out past the bridge (m; `w_tidal`).
pub const JET_INSIDE_M: [f64; 2] = [-5000.0, -2500.0];
pub const JET_OUTSIDE_M: [f64; 2] = [7000.0, 3000.0];
/// Under this depth the current eases with h^(2/3) (m). INFERRED: see the module notes.
pub const SHALLOW_M: f64 = 10.0;

fn smooth(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The jet's share at a world point (0 outside it, 1 on its axis).
pub fn jet(x: f64, z: f64) -> f64 {
    let k = chart_scale();
    chart_jet(x * k, z * k)
}

fn chart_jet(x: f64, z: f64) -> f64 {
    let (dx, dz) = (x - JET_ORIGIN[0], z - JET_ORIGIN[1]);
    let along = dx * JET_SEAWARD[0] + dz * JET_SEAWARD[1];
    let across = -dx * JET_SEAWARD[1] + dz * JET_SEAWARD[0];
    smooth(JET_ACROSS_M[0], JET_ACROSS_M[1], across.abs()) * smooth(JET_INSIDE_M[0], JET_INSIDE_M[1], along) * smooth(JET_OUTSIDE_M[0], JET_OUTSIDE_M[1], along)
}

/// The flood's direction (x east, z south): toward the station's major axis.
pub fn flood_dir() -> [f64; 2] {
    let a = crate::climate::current_axis_deg().to_radians();
    [a.sin(), -a.cos()]
}

/// The speed at `height` metres over the bed in `depth` metres of water, as a
/// share of the station's (the upper water column's): Soulsby's 1/7 power law.
pub fn profile(height: f64, depth: f64) -> f64 {
    if !(depth > 0.0) {
        return 0.0;
    }
    let z = height.clamp(0.0, depth);
    if z >= 0.5 * depth {
        return 1.0;
    }
    ((z / (0.32 * depth)).powf(1.0 / 7.0) / 1.07).min(1.0)
}

/// The shallows' share (1 in `SHALLOW_M` of water and deeper).
pub fn shallow(depth: f64) -> f64 {
    (depth.max(0.0) / SHALLOW_M).min(1.0).powf(2.0 / 3.0)
}

/// The water's velocity (m/s, x east and z south) at a point `height` metres
/// over the bed in `depth` metres of water, for the station's current
/// `flood_mps` (+ flood, the game's clock: [`crate::climate::tidal_current`]).
pub fn velocity(x: f64, z: f64, flood_mps: f64, depth: f64, height: f64) -> [f64; 2] {
    let u = flood_mps * jet(x, z) * profile(height, depth) * shallow(depth);
    let d = flood_dir();
    [u * d[0], u * d[1]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_channel_bookmark_and_the_old_map_sample_the_same_current() {
        let scale = crate::ground_scale();
        assert_eq!(jet(-5310.3664 * scale, -4556.6784 * scale), 1.0);
        assert_eq!(jet(-312.3512 * scale, -3311.1768 * scale), 0.0);
        assert_eq!(jet(-8513.0784 * scale, 866.3344 * scale), 0.0);
    }

    #[test]
    fn the_jet_is_full_under_the_bridge_and_gone_off_the_strait() {
        // These reference distances are expressed on the original 1.25:1 chart.
        use super::chart_jet as jet;
        assert!((jet(JET_ORIGIN[0], JET_ORIGIN[1]) - 1.0).abs() < 1e-12);
        // 2 km out along the axis: still full; 1.2 km across it: gone
        assert!((jet(JET_ORIGIN[0] + 2000.0 * JET_SEAWARD[0], JET_ORIGIN[1] + 2000.0 * JET_SEAWARD[1]) - 1.0).abs() < 1e-12);
        assert_eq!(jet(JET_ORIGIN[0] - 1200.0 * JET_SEAWARD[1], JET_ORIGIN[1] + 1200.0 * JET_SEAWARD[0]), 0.0);
        // Aquatic Park (the cove's swim) and Ocean Beach are outside it
        assert_eq!(jet(-390.0, -4139.0), 0.0);
        assert_eq!(jet(-10641.0, 1083.0), 0.0);
        // the channel's dive site, 160 m from the mid-span, is inside it
        assert!(jet(-6638.0, -5696.0) > 0.99);
    }

    #[test]
    fn the_flood_runs_into_the_bay() {
        let d = flood_dir();
        // 72.8 deg: east, a little north (z south is negative)
        assert!(d[0] > 0.9 && d[1] < -0.25 && d[1] > -0.35, "{d:?}");
        assert!(((d[0] * d[0] + d[1] * d[1]) - 1.0).abs() < 1e-12);
        // against the drawn jet's seaward axis
        assert!(d[0] * JET_SEAWARD[0] + d[1] * JET_SEAWARD[1] < -0.99);
    }

    #[test]
    fn the_profile_is_soulsbys_seventh_power_law() {
        // the upper half runs at the station's speed; the bed's is less, zero at it
        assert_eq!(profile(60.0, 100.0), 1.0);
        assert_eq!(profile(0.0, 100.0), 0.0);
        let near = profile(1.0, 100.0);
        assert!((near - (1.0f64 / 32.0).powf(1.0 / 7.0) / 1.07).abs() < 1e-12 && near < 0.6, "{near}");
        // continuous at mid-depth within the law's own rounding (1.066 vs 1.07)
        assert!((profile(49.999, 100.0) - 1.0).abs() < 0.01);
        // monotonic up the column
        let mut last = 0.0;
        for i in 0..=50 {
            let p = profile(i as f64, 50.0);
            assert!(p >= last);
            last = p;
        }
    }

    #[test]
    fn the_velocity_is_the_stations_on_the_axis_near_the_surface() {
        let v = velocity(JET_ORIGIN[0] / chart_scale(), JET_ORIGIN[1] / chart_scale(), 1.2, 90.0, 89.0);
        assert!(((v[0] * v[0] + v[1] * v[1]).sqrt() - 1.2).abs() < 1e-9);
        let ebb = velocity(JET_ORIGIN[0] / chart_scale(), JET_ORIGIN[1] / chart_scale(), -1.0, 90.0, 89.0);
        assert!(ebb[0] < -0.9);
        // in 2.5 m of water it eases to (0.25)^(2/3) of it
        let s = velocity(JET_ORIGIN[0] / chart_scale(), JET_ORIGIN[1] / chart_scale(), 1.0, 2.5, 2.0);
        assert!(((s[0] * s[0] + s[1] * s[1]).sqrt() - 0.25f64.powf(2.0 / 3.0)).abs() < 1e-9);
        // nothing at Aquatic Park
        assert_eq!(velocity(-390.0, -4139.0, 1.5, 4.0, 3.0), [0.0, 0.0]);
    }
}
