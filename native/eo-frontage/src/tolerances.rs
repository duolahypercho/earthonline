//! Measurement and numerical tolerances (design 8.4). These are not rows: each
//! is a property of the data or of the character controller, named here with
//! its reason. The literal test (gate G9, `frontage_no_literals`) exempts this
//! module by name and no other.

/// Station spacing along a front and along the property line, metres: the
/// footprint data's own simplification (Douglas-Peucker 0.25 m,
/// `public/data/sf/sf-footprints.NOTICE.txt`). Finer sampling would measure the
/// simplification, not the ground.
pub const STATION_M: f64 = 0.25;

/// The character controller's ground contact tolerance, metres
/// (`eo-player/src/tuning.rs`, `GROUND_CONTACT_TOLERANCE_M`): a collider top
/// within this of a drawn surface is the same surface to a walking body.
pub const T_COL: f64 = 0.02;

/// Vertical accuracy of the elevation data at 95 % confidence, metres: USGS
/// Lidar Base Specification, QL1/QL2 non-vegetated vertical accuracy (lidar
/// and the 1 m DEMs made from it; the 95 % figure is from the pre-2024 table,
/// now stated as RMSEv 0.10 m). A measured height difference smaller than this
/// is not a measured break: no wall, no terrace, no warp.
pub const T_MEAS: f64 = 0.196;

/// Root-mean-square vertical error of the same data, metres (same source).
pub const T_MEAS_RMSE: f64 = 0.10;

/// The fewest DEM cells a setback must span to measure a yard offset: one clean
/// 1 m cell on each side of the property line (geometry of the 1 m DEM).
pub const MIN_SETBACK_CELLS: usize = 2;

/// The DEM cell size the survey's yard offsets are measured on, metres (USGS
/// 3DEP 1 m DEM, `external/dem/1m`).
pub const DEM_CELL_M: f64 = 1.0;

/// The narrowest setback with a measured yard offset, metres.
pub fn min_measured_setback_m() -> f64 {
    MIN_SETBACK_CELLS as f64 * DEM_CELL_M
}

/// Numerical zero for lengths, metres: far below any measured or row value
/// (a tenth of a millimetre), used only to compare computed geometry.
pub const EPS_M: f64 = 1e-4;
