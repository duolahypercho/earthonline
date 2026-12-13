//! Storefront entries (design 7.8): a flush door, or by default a recessed
//! entry whose floor meets the walk at the property line. ABE-3 sawtooth
//! entrance zones are not built (decision 9: recessed entries only). A front
//! falling more than one riser per bay waits on the split storey (D5).

use crate::records::GroundRecord;
use crate::{P2, Source};
use serde::{Deserialize, Serialize};

/// How a shop door meets the walk.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum EntryKind {
    /// The door on the walk, threshold within the row.
    Flush,
    /// A recessed entry: its floor from the PL to the door, with `steps` whole
    /// steps inside the recess (at most the row's count).
    Recessed { steps: u32, riser: f64 },
}

/// One shop door's entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntryPlan {
    pub edge: usize,
    pub opening: String,
    pub kind: EntryKind,
    /// The door's sill, world metres.
    pub sill_y: f64,
    /// The recess polygon cut from the storey-0 ring (collision I2).
    pub recess_ring: Option<Vec<P2>>,
    pub surfaces: Vec<GroundRecord>,
    pub sources: Vec<Source>,
}

use crate::held::{Element, Held, Reason};
use crate::input::{OpeningIn, Rows, p3, row};
use crate::records::{FrontageClass, HeightFn, Owner};
use crate::stair::Occupancy;
use crate::tolerances::EPS_M;
use crate::yard::FrontFrame;

/// One shop door's entry (design 7.8): flush where the walk meets its sill,
/// else (by default) a recessed entry whose floor runs from the property line
/// to the door, sloped at most the ramp row or with at most the row's steps.
pub fn plan_entry(frame: &FrontFrame, door: &OpeningIn, sill_y: f64, rows: &Rows, owner: &Owner) -> Result<EntryPlan, Held> {
    let edge = frame.edge;
    let threshold = rows.get(row::THRESHOLD_MAX).ok_or_else(|| Held::new(Element::StorefrontEntry, row::THRESHOLD_MAX.missing()))?;
    let sm = 0.5 * (door.s0 + door.s1);
    let foot = frame.g_f(sm);
    let mut sources = vec![row::THRESHOLD_MAX.source(), Source::geometry("the door's sill (levels)")];
    let rise = sill_y - foot;
    if rise.abs() <= threshold && door.recess <= EPS_M {
        return Ok(EntryPlan { edge: edge.index, opening: door.id.clone(), kind: EntryKind::Flush, sill_y, recess_ring: None, surfaces: vec![], sources });
    }
    if rise < -threshold {
        // the floor below the walk at this door: never lowered or raised (P6)
        return Err(Held::new(Element::StorefrontEntry, Reason::RisersDoNotFit));
    }
    if door.recess <= EPS_M {
        // a step at a flush door needs a recess to stand in (none planned: ABE-3 is decision 9)
        return Err(Held::new(Element::StorefrontEntry, Reason::NoPlacement));
    }
    // the recess floor from the property line (wall line at zero setback) to the door
    let ramp = rows.get(row::RAMP_SLOPE_MAX).ok_or_else(|| Held::new(Element::StorefrontEntry, row::RAMP_SLOPE_MAX.missing()))?;
    let steps_max = rows.get(row::SHOP_ENTRY_STEPS_MAX).ok_or_else(|| Held::new(Element::StorefrontEntry, row::SHOP_ENTRY_STEPS_MAX.missing()))?;
    sources.push(row::RAMP_SLOPE_MAX.source());
    sources.push(row::SHOP_ENTRY_STEPS_MAX.source());
    let run = door.recess + frame.setback(sm);
    let (kind, floor_at_door) = if rise <= ramp * run + EPS_M {
        (EntryKind::Recessed { steps: 0, riser: 0.0 }, sill_y)
    } else {
        let (min, max) = crate::levels::riser_bounds(rows, Occupancy::Other).map_err(|h| Held::new(Element::StorefrontEntry, h.reason))?;
        // whole steps inside the recess, the rest as the ramp
        let k = ((rise - ramp * run) / max).ceil().max(1.0);
        if k > steps_max + EPS_M {
            return Err(Held::new(Element::StorefrontEntry, Reason::RisersDoNotFit));
        }
        let r = ((rise - ramp * run) / k).max(min);
        if r > max + EPS_M || k * r > rise + EPS_M {
            return Err(Held::new(Element::StorefrontEntry, Reason::RisersDoNotFit));
        }
        (EntryKind::Recessed { steps: k as u32, riser: r }, sill_y - k * r)
    };
    let recess_ring = vec![edge.at(door.s0, 0.0), edge.at(door.s1, 0.0), edge.at(door.s1, -door.recess), edge.at(door.s0, -door.recess)];
    let pl = |s: f64| p3(edge.at(s, frame.setback(s)), frame.g_w(s));
    let back = |s: f64| p3(edge.at(s, -door.recess), floor_at_door);
    let edge0 = vec![pl(door.s0), pl(door.s1)];
    let edge1 = vec![back(door.s0), back(door.s1)];
    let ring = vec![edge0[0], edge0[1], edge1[1], edge1[0]].iter().map(|p| [p[0], p[2]]).collect();
    sources.push(Source::geometry("recess floor ruled from the property line to the door (design 7.8)"));
    let surfaces = vec![crate::records::GroundRecord { owner: owner.clone(), class: FrontageClass::RecessFloor, ring, height: HeightFn::Ruled { edge0, edge1 }, sources: sources.clone(), public_side: false }];
    Ok(EntryPlan { edge: edge.index, opening: door.id.clone(), kind, sill_y, recess_ring: Some(recess_ring), surfaces, sources })
}
