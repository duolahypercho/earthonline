//! Neutral collision output (design 3.4): what the collision track's
//! `SolidSource` adapter (hook K-C1, `eo-player/src/frontage_source.rs`) turns
//! into `TileSolids`.
//!
//! Owned by track W2-4 after the skeleton (C0); [`solids_of`] is a stub until
//! W2-4's commit F0.

use crate::{FrontagePlan, P2, P3};
use serde::{Deserialize, Serialize};

/// A box solid in world space, axis-aligned in its own basis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolidBox {
    /// Centre (x, y, z).
    pub centre: P3,
    /// Half extents along (u, y, n).
    pub half: P3,
    /// The box's u direction in plan (unit x/z); n is u turned left.
    pub u: P2,
    /// A tread or landing the body stands on (`SolidBox.support` in eo-player).
    pub support: bool,
}

/// The frontage's solids for one tile (design 3.4).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrontageSolids {
    /// Walkable record triangles exactly as drawn (one world trimesh).
    pub triangles: Vec<[P3; 3]>,
    /// Per triangle: a vertical face (walls, cheeks, sill steps).
    pub vertical: Vec<bool>,
    pub boxes: Vec<SolidBox>,
    /// Interface I2: (building, storey-0 ring outline minus recess polygons, storey-0 top).
    pub prism_rings: Vec<(u32, Vec<P2>, f64)>,
    /// Interface I2: polygons whose heightfield cells are removed.
    pub ground_cuts: Vec<Vec<P2>>,
}

/// The solids of one building's plan (stub until W2-4's F0: none).
pub fn solids_of(_plan: &FrontagePlan) -> FrontageSolids {
    FrontageSolids::default()
}
