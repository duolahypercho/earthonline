//! Neutral kit-pack geometry (design 3.5): the stairs, landings, walls, base
//! band and hard paving as triangles per kit material, near and mid rungs, for
//! the render track to merge into the kit tile packs (hook E1).
//!
//! Owned by track W2-3 after the skeleton (C0); [`pieces_of`] is a stub until
//! W2-3's commit E0.

use crate::{FrontagePlan, P3};
use serde::{Deserialize, Serialize};

/// Triangles in one existing kit material.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshPiece {
    /// A kit material name from `kit-material-specs.json` (shared materials only).
    pub material: String,
    /// The LOD rung (0 near, 1 mid).
    pub rung: u32,
    pub positions: Vec<P3>,
    pub indices: Vec<u32>,
}

/// The pieces of one building's plan (stub until W2-3's E0: none).
pub fn pieces_of(_plan: &FrontagePlan) -> Vec<MeshPiece> {
    vec![]
}
