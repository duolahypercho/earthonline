//! Neutral panel instance lists (design 10.2): railings, iron fences, guards,
//! planters and warp diverters as panel modules, one instance per module,
//! never one per picket, for the props track (hook E3).
//!
//! Owned by track W2-3 after the skeleton (C0); [`instances_of`] is a stub
//! until W2-3's commit E0.

use crate::{FrontagePlan, P3};
use serde::{Deserialize, Serialize};

/// A panel module type (at most six new prop types, design 10.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PanelKind {
    BalusterRun,
    Newel,
    IronFence,
    GuardRail,
    WarpRail,
    PlanterBox,
}

/// One placed panel module.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PanelInstance {
    pub kind: PanelKind,
    /// Foot of the panel's start and end, world (x, y, z).
    pub a: P3,
    pub b: P3,
    /// Height above the foot line, metres (from the guard or handrail rows).
    pub height: f64,
}

/// The panel instances of one building's plan (stub until W2-3's E0: none).
pub fn instances_of(_plan: &FrontagePlan) -> Vec<PanelInstance> {
    vec![]
}
