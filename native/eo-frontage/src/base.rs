//! The base band (design 7.9): from the ground in front of the wall minus the
//! slab embed up to the storey-0 floor plus the kit's base slot, written at
//! every station so no window is buried and no skirt shows above grade.

use crate::Source;
use serde::{Deserialize, Serialize};

/// The band at one station of a front.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BaseStation {
    pub s: f64,
    /// The ground in front of the wall here, g_f(s).
    pub ground: f64,
    /// Band bottom (g_f - embed) and top (y_f + c), world metres.
    pub bottom: f64,
    pub top: f64,
}

/// One front's base band.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BaseBand {
    pub edge: usize,
    pub stations: Vec<BaseStation>,
    pub sources: Vec<Source>,
}

use crate::held::{Element, Held};
use crate::input::{Rows, row};
use crate::yard::FrontFrame;

/// One front's base band (design 7.9): bottom g_f - embed, top y_f + c at
/// every station. `y_f` is the floor drawn (the plan's, or the kit's own
/// where R is held) and `slot` the kit's base slot.
pub fn plan_base(frame: &FrontFrame, y_f: f64, slot: f64, rows: &Rows) -> Result<BaseBand, Held> {
    let embed = rows.get(row::SLAB_EMBED).ok_or_else(|| Held::new(Element::BaseBand, row::SLAB_EMBED.missing()).on_edge(frame.edge.index))?;
    let stations = frame.stations.iter().map(|t| BaseStation { s: t.s, ground: t.g_f, bottom: t.g_f - embed, top: (y_f + slot).max(t.g_f) }).collect();
    Ok(BaseBand { edge: frame.edge.index, stations, sources: vec![row::SLAB_EMBED.source(), Source::geometry("g_f at every station; top the floor plus the kit's base slot")] })
}
