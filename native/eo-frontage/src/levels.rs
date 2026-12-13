//! The floor rule and per-opening levels (design 6.2, P2-P4, P6).
//!
//! y_d is the ground at the primary door's foot, R the rise of the storey-0
//! floor above it, y_f = y_d + R. Data is fixed: no floor is lowered and no
//! door is moved to make an element fit; a door that cannot take whole risers
//! within its rows is held.

use serde::{Deserialize, Serialize};

/// Which level an opening is on (design 6.2, P4): the kit's own type, so the
/// fit hands it over unchanged.
pub use eo_kit::frontage_fit::OpeningLevel;

/// One opening's level as the plan fixed it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpeningPlan {
    pub id: String,
    pub edge: usize,
    pub level: OpeningLevel,
    /// The drawn ground at the opening's foot, outside the wall (g at the door).
    pub foot_y: f64,
    /// The opening's sill (door threshold or window sill), world metres, where fixed.
    pub sill_y: Option<f64>,
    /// Whole risers from the foot to the sill (main-level doors).
    pub risers: Option<u32>,
    /// The riser height those whole risers make, metres.
    pub riser: Option<f64>,
    /// A main-level window whose sill is below the ground plus the base: drawn
    /// as a blank base panel (burial rule, 6.2 step 6).
    pub buried: bool,
}

/// The building's levels.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Levels {
    /// Ground at the primary door's foot (the kit's base_y), world metres.
    pub y_d: f64,
    /// The storey-0 finished floor above y_d (None: HELD, the archetype keeps
    /// its own floor).
    pub floor_rise: Option<f64>,
    /// The main (entry) floor above y_d: the floor rise, or for a garage-under
    /// house the kit's garage storey above the sill (None: HELD).
    pub main_rise: Option<f64>,
    /// The primary door's opening id.
    pub primary: Option<String>,
    pub openings: Vec<OpeningPlan>,
    /// The kit's own storey-0 floor above its base (F0), drawn where R is held.
    pub kit_floor: f64,
}

impl Levels {
    /// y_f: the storey-0 finished floor, where known.
    pub fn y_f(&self) -> Option<f64> {
        self.floor_rise.map(|r| self.y_d + r)
    }
    /// The storey-0 floor the building is drawn with: y_f, or where R is held
    /// the kit's own floor on y_d.
    pub fn y_f_drawn(&self) -> f64 {
        self.y_d + self.floor_rise.unwrap_or(self.kit_floor)
    }
    pub fn opening(&self, id: &str) -> Option<&OpeningPlan> {
        self.openings.iter().find(|o| o.id == id)
    }
    /// The main floor, where known.
    pub fn y_main(&self) -> Option<f64> {
        self.main_rise.map(|r| self.y_d + r)
    }
}

use crate::held::{Element, Held, Reason};
use crate::input::{FrontageInput, OpeningIn, OpeningKind, Rows, row};
use crate::stair::Occupancy;
use crate::survey::FrontSurvey;
use crate::typology::Typology;
use crate::yard::FrontFrame;

/// The riser bounds of an occupancy: (min, max), or the missing row.
pub fn riser_bounds(rows: &Rows, occ: Occupancy) -> Result<(f64, f64), Held> {
    let min = rows.get(row::RISER_MIN).ok_or_else(|| Held::new(Element::Stair, row::RISER_MIN.missing()))?;
    let max_row = match occ {
        Occupancy::Dwelling => row::RISER_MAX_DWELLING,
        Occupancy::Other => row::RISER_MAX_OTHER,
    };
    let max = rows.get(max_row).ok_or_else(|| Held::new(Element::Stair, max_row.missing()))?;
    Ok((min, max))
}

/// Whole risers from `foot` up to `sill` within the occupancy's rows (design
/// 6.2 step 4): Ok(0) for a flush threshold, Ok(k) for k risers of
/// (sill - foot) / k, or the reason they do not fit.
pub fn whole_risers(rows: &Rows, occ: Occupancy, foot: f64, sill: f64) -> Result<(u32, f64), Held> {
    let threshold = rows.get(row::THRESHOLD_MAX).ok_or_else(|| Held::new(Element::MainDoor, row::THRESHOLD_MAX.missing()))?;
    let rise = sill - foot;
    if rise.abs() <= threshold {
        return Ok((0, 0.0));
    }
    if rise < 0.0 {
        // the floor below the ground at its door: never lowered or raised (P6)
        return Err(Held::new(Element::MainDoor, Reason::RisersDoNotFit));
    }
    let (min, max) = riser_bounds(rows, occ)?;
    let k = (rise / max).ceil().max(1.0);
    let r = rise / k;
    if r + crate::tolerances::EPS_M < min {
        return Err(Held::new(Element::MainDoor, Reason::RisersDoNotFit));
    }
    Ok((k as u32, r))
}

fn mid(o: &OpeningIn) -> f64 {
    0.5 * (o.s0 + o.s1)
}

/// A garage door's sill (design 7.5 step 3, 6.2 step 2): the survey's measured
/// sill; at zero setback the walk at the uphill jamb (the door flush with the
/// walk where it is highest, so no walk stands above the garage floor); with an
/// unmeasured setback the highest planned ground at either jamb.
pub fn garage_sill(frame: &FrontFrame, door: &OpeningIn, survey: Option<&FrontSurvey>) -> (f64, crate::Source) {
    let sm = mid(door);
    if let Some(v) = survey.and_then(|v| v.garage_sills.iter().find(|g| g.s0 < door.s1 && g.s1 > door.s0)) {
        return (frame.g_w(sm) + v.dy, crate::Source::survey("garage_sills"));
    }
    if frame.setback(sm) <= crate::tolerances::EPS_M {
        return (frame.g_w(door.s0).max(frame.g_w(door.s1)), crate::Source::geometry("zero setback: the walk at the uphill jamb"));
    }
    (frame.g_f(door.s0).max(frame.g_f(door.s1)), crate::Source::geometry("unmeasured setback: the highest planned ground at a jamb"))
}

/// The building's levels (design 6.2).
#[allow(clippy::too_many_arguments)]
pub fn plan_levels(input: &FrontageInput, typology: Typology, frames: &[FrontFrame], survey: Option<&FrontSurvey>, rows: &Rows, occ: Occupancy, held: &mut Vec<Held>) -> Option<Levels> {
    let frame_of = |edge: usize| frames.iter().find(|f| f.edge.index == edge);
    let on_front: Vec<&OpeningIn> = input.openings.iter().filter(|o| o.storey == 0 && frame_of(o.edge).is_some()).collect();
    let main_front = frames.first()?;
    let middle = 0.5 * main_front.edge.length();
    // 1. the primary door
    let primary = match typology {
        Typology::T2GarageUnder => on_front.iter().find(|o| o.kind == OpeningKind::Roller).copied(),
        _ => on_front
            .iter()
            .filter(|o| o.kind == OpeningKind::Entrance)
            .min_by(|a, b| {
                let da = if a.edge == main_front.edge.index { (mid(a) - middle).abs() } else { f64::INFINITY };
                let db = if b.edge == main_front.edge.index { (mid(b) - middle).abs() } else { f64::INFINITY };
                da.total_cmp(&db)
            })
            .or_else(|| on_front.iter().find(|o| o.kind == OpeningKind::Storefront))
            .copied(),
    };
    // 2. y_d
    let (y_d, primary_id) = match primary {
        Some(p) => {
            let f = frame_of(p.edge)?;
            let y = if typology == Typology::T2GarageUnder { garage_sill(f, p, survey).0 } else { f.g_f(mid(p)) };
            (y, Some(p.id.clone()))
        }
        // no door: the ground at the main front's middle (base band only)
        None => (main_front.g_f(middle), None),
    };
    let st = &input.storeys;
    let kit_floor = st.floor_level;
    // 3. R
    let (floor_rise, main_rise) = if !crate::switches::grade() {
        (Some(kit_floor), Some(kit_floor))
    } else if let Some(r) = survey.and_then(|v| v.floor_rise).filter(|_| typology != Typology::T2GarageUnder) {
        (Some(r), Some(r))
    } else {
        match typology {
            Typology::T2GarageUnder => {
                // the garage at the sill; the main floor is the kit's garage storey above it
                let main = st.bottoms.get(1).map(|b| b - st.bottoms[0]);
                if main.is_none() {
                    held.push(Held::new(Element::FloorRise, Reason::NoSource { what: "a garage-under house of one storey".into() }));
                }
                (Some(kit_floor), main.map(|m| kit_floor + m))
            }
            Typology::T4Storefront => (Some(0.0), Some(0.0)),
            Typology::Tg | Typology::TgHouse => {
                let level = input.typology.osm_entry_level.filter(|_| typology == Typology::TgHouse);
                let r = match level {
                    Some(l) if l >= 0.0 && (l as usize) < st.bottoms.len() => st.bottoms[l as usize] - st.bottoms[0] + kit_floor,
                    _ => 0.0,
                };
                (Some(r), Some(r))
            }
            Typology::T1Row { .. } | Typology::T3Apartment => {
                held.push(Held::unmeasured(Element::FloorRise, "floor_rise"));
                (None, None)
            }
            Typology::None => (None, None),
        }
    };
    let mut lv = Levels { y_d, floor_rise, main_rise, primary: primary_id, openings: vec![], kit_floor };
    let y_floor = lv.y_f_drawn();
    let base_slot = st.base_slot;
    // 4-6. every storey-0 opening on a front
    for o in &on_front {
        let f = frame_of(o.edge)?;
        let foot = f.g_f(mid(o));
        let mut op = OpeningPlan { id: o.id.clone(), edge: o.edge, level: OpeningLevel::Main, foot_y: foot, sill_y: None, risers: None, riser: None, buried: false };
        match o.kind {
            OpeningKind::Roller => {
                op.level = OpeningLevel::Grade;
                op.sill_y = Some(garage_sill(f, o, survey).0);
            }
            OpeningKind::Portal => {
                op.level = OpeningLevel::Grade;
                op.sill_y = Some(foot);
            }
            OpeningKind::Window if typology == Typology::T2GarageUnder => {
                // a garage storey's windows stand on grade with the garage (the burial rule is for main-level windows)
                op.level = OpeningLevel::Grade;
            }
            OpeningKind::Window => {
                let sill = y_floor + (o.y0 - st.bottoms.first().copied().unwrap_or(0.0));
                op.sill_y = Some(sill);
                op.buried = sill < foot + base_slot;
                if op.buried {
                    held.push(Held::new(Element::Window, Reason::NoSource { what: "a window below the ground in front of it: drawn as a blank base panel".into() }).on_edge(o.edge).at_opening(&o.id));
                }
            }
            OpeningKind::Storefront => {
                // shop glazing over its stall riser: the kit's own sill; the bulkhead's bottom follows g_f (7.8 step 4)
            }
            OpeningKind::Entrance => {
                let grade_entry = typology == Typology::T2GarageUnder && !kit_stair_to_main(o, lv.main_rise.map(|m| m - kit_floor));
                if grade_entry {
                    op.level = OpeningLevel::Grade;
                    match o.kit_rise {
                        Some(r) if r > crate::tolerances::EPS_M => {
                            // the kit's own steps beside the garage: no sourced riser count (HELD, today's door)
                            held.push(Held::new(Element::GradeOpening, Reason::NoSource { what: "entry steps beside a garage (riser count)".into() }).on_edge(o.edge).at_opening(&o.id));
                        }
                        _ => op.sill_y = Some(foot),
                    }
                } else if typology == Typology::T4Storefront {
                    // the shop's entry (7.8) decides flush, recessed or held at this sill
                    op.sill_y = lv.y_main();
                } else if let Some(y_main) = lv.y_main() {
                    match whole_risers(rows, occ, foot, y_main) {
                        Ok((k, r)) => {
                            op.sill_y = Some(y_main);
                            op.risers = Some(k);
                            op.riser = (k > 0).then_some(r);
                        }
                        Err(h) => held.push(h.on_edge(o.edge).at_opening(&o.id)),
                    }
                }
            }
        }
        lv.openings.push(op);
    }
    Some(lv)
}

/// The kit plans a stair porch from grade up to the main floor at this door
/// (the kit's stair porch rises exactly its garage storey, stucco_row `fit_stair_porch`).
fn kit_stair_to_main(o: &OpeningIn, main_above_kit_floor: Option<f64>) -> bool {
    match (o.kit_rise, main_above_kit_floor) {
        (Some(r), Some(m)) => r > crate::tolerances::EPS_M && (r - m).abs() <= crate::tolerances::EPS_M,
        _ => false,
    }
}
