//! The garage chain at a street-front roller door (design 7.5): the sill, the
//! private driveway, the step at the downhill jamb, a measured warp and its
//! rail. The curb cut itself is built by the global creator per tile from the
//! F0 doors (SFPW Standard Plan 87,171); the legacy core keeps its kerb
//! (decision 8).

use crate::records::GroundRecord;
use crate::{P3, Source};
use serde::{Deserialize, Serialize};

/// How the garage door meets the walk (design 7.5 step 3).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DoorMeet {
    /// The walk is warped as measured (public side, global creator only).
    Warp,
    /// A private driveway, the ruled surface from the PL to the measured sill.
    Driveway,
    /// Zero setback, no warp: the sill level at the walk's uphill jamb, a step
    /// of `step` metres at the downhill jamb (0: flush).
    SillStep { step: f64 },
}

/// A rail or diverter beside a warped driveway (SFPW minor encroachment).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rail {
    pub a: P3,
    pub b: P3,
    pub height: f64,
}

/// One roller door's plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DrivePlan {
    pub edge: usize,
    pub opening: String,
    /// The garage sill, world metres (the garage floor is level at the sill).
    pub sill_y: f64,
    pub meet: DoorMeet,
    pub surfaces: Vec<GroundRecord>,
    pub rail: Option<Rail>,
    /// The global creator builds an 87,171 cut at this door (a street-front
    /// roller door that is not held).
    pub cut: bool,
    pub sources: Vec<Source>,
}

use crate::held::{Element, Held, Reason};
use crate::input::{FrontageGround, OpeningIn, Rows, p3, row};
use crate::levels::garage_sill;
use crate::records::{FrontageClass, HeightFn, Owner};
use crate::stair::Occupancy;
use crate::survey::FrontSurvey;
use crate::tolerances::EPS_M;
use crate::yard::FrontFrame;

/// The warp's surface from the survey's samples, which the baker writes on a
/// regular (s, depth) grid; None when they are not one.
fn warp_surface(frame: &FrontFrame, ground: &dyn FrontageGround, samples: &[[f64; 3]]) -> Option<HeightFn> {
    let mut ss: Vec<f64> = samples.iter().map(|p| p[0]).collect();
    let mut ds: Vec<f64> = samples.iter().map(|p| p[1]).collect();
    let uniq = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.dedup_by(|a, b| (*a - *b).abs() <= EPS_M);
    };
    uniq(&mut ss);
    uniq(&mut ds);
    if ss.len() < 2 || ds.len() < 2 || ss.len() * ds.len() != samples.len() {
        return None;
    }
    let pt = |i: usize, j: usize| -> Option<P3> {
        let p = samples.iter().find(|p| (p[0] - ss[i]).abs() <= EPS_M && (p[1] - ds[j]).abs() <= EPS_M)?;
        let d = frame.setback(p[0]) + p[1];
        let xz = frame.edge.at(p[0], d);
        Some(p3(xz, ground.base_at(xz[0], xz[1])? + p[2]))
    };
    let mut tris = vec![];
    for i in 0..ss.len() - 1 {
        for j in 0..ds.len() - 1 {
            let (a, b, c, d) = (pt(i, j)?, pt(i + 1, j)?, pt(i + 1, j + 1)?, pt(i, j + 1)?);
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    Some(HeightFn::Tin(tris))
}

/// One street-front roller door's garage chain (design 7.5 step 3).
#[allow(clippy::too_many_arguments)]
pub fn plan_drive(frame: &FrontFrame, door: &OpeningIn, ground: &dyn FrontageGround, survey: Option<&FrontSurvey>, rows: &Rows, occ: Occupancy, owner: &Owner, public_owner: &Owner) -> Result<DrivePlan, Held> {
    let edge = frame.edge;
    let (sill_y, sill_src) = garage_sill(frame, door, survey);
    let mut sources = vec![sill_src];
    let sm = 0.5 * (door.s0 + door.s1);
    let setback = frame.setback(sm);
    let warp = survey.and_then(|v| v.warps.iter().find(|w| w.s0 < door.s1 && w.s1 > door.s0));
    if let Some(w) = warp {
        // measured warp: public side, the global creator builds it with a rail of the row's height
        let rail_h = rows.get(row::WARP_RAIL_MIN).ok_or_else(|| Held::new(Element::Warp, row::WARP_RAIL_MIN.missing()))?;
        let surface = warp_surface(frame, ground, &w.samples).ok_or_else(|| Held::new(Element::Warp, Reason::NoSource { what: "warp samples off the survey grid".into() }))?;
        sources.push(Source::survey("warps"));
        sources.push(row::WARP_RAIL_MIN.source());
        // the rail stands on the warp's downhill side, along its depth
        let downhill_s = if frame.g_w(w.s0) < frame.g_w(w.s1) { w.s0 } else { w.s1 };
        let d_far = frame.setback(downhill_s) + w.samples.iter().map(|p| p[1]).fold(0.0, f64::max);
        let a = frame.edge.at(downhill_s, frame.setback(downhill_s));
        let b = frame.edge.at(downhill_s, d_far);
        let (ya, yb) = (ground.base_at(a[0], a[1]).unwrap_or(sill_y), ground.base_at(b[0], b[1]).unwrap_or(sill_y));
        let ring = vec![frame.edge.at(w.s0, frame.setback(w.s0)), frame.edge.at(w.s1, frame.setback(w.s1)), frame.edge.at(w.s1, d_far), frame.edge.at(w.s0, d_far)];
        return Ok(DrivePlan {
            edge: edge.index,
            opening: door.id.clone(),
            sill_y,
            meet: DoorMeet::Warp,
            surfaces: vec![crate::records::GroundRecord { owner: public_owner.clone(), class: FrontageClass::Warp, ring, height: surface, sources: sources.clone(), public_side: true }],
            rail: Some(Rail { a: p3(a, ya), b: p3(b, yb), height: rail_h }),
            cut: true,
            sources,
        });
    }
    if setback > EPS_M {
        // the private driveway: ruled from the PL (g_w) to the sill along the wall line
        let pl = |s: f64| p3(frame.edge.at(s, frame.setback(s)), frame.g_w(s));
        let wall = |s: f64| p3(frame.edge.at(s, 0.0), sill_y);
        let n = ((door.s1 - door.s0) / crate::tolerances::STATION_M).ceil().max(1.0) as usize;
        let st: Vec<f64> = (0..=n).map(|i| door.s0 + (door.s1 - door.s0) * i as f64 / n as f64).collect();
        let edge0: Vec<P3> = st.iter().map(|&s| pl(s)).collect();
        let edge1: Vec<P3> = st.iter().map(|&s| wall(s)).collect();
        let ring = edge1.iter().map(|p| [p[0], p[2]]).chain(edge0.iter().rev().map(|p| [p[0], p[2]])).collect();
        sources.push(Source::geometry("driveway ruled from the property line to the sill (design 7.5 step 3)"));
        return Ok(DrivePlan {
            edge: edge.index,
            opening: door.id.clone(),
            sill_y,
            meet: DoorMeet::Driveway,
            surfaces: vec![crate::records::GroundRecord { owner: owner.clone(), class: FrontageClass::Driveway, ring, height: HeightFn::Ruled { edge0, edge1 }, sources: sources.clone(), public_side: false }],
            rail: None,
            cut: true,
            sources,
        });
    }
    // zero setback, no warp: the sill level at the uphill jamb, a step of Δj at the downhill jamb
    let dj = (frame.g_w(door.s0) - frame.g_w(door.s1)).abs();
    let threshold = rows.get(row::THRESHOLD_MAX).ok_or_else(|| Held::new(Element::SillStep, row::THRESHOLD_MAX.missing()))?;
    sources.push(row::THRESHOLD_MAX.source());
    let step = if dj <= threshold {
        // within the threshold row: flush (design 7.5 "plus the lip" read as the threshold, 0 here)
        0.0
    } else {
        let (_, riser_max) = crate::levels::riser_bounds(rows, occ).map_err(|h| Held::new(Element::SillStep, h.reason))?;
        if dj > riser_max + EPS_M {
            return Err(Held::new(Element::SillStep, Reason::RisersDoNotFit));
        }
        sources.push(Source::Decision { number: 5 });
        dj
    };
    Ok(DrivePlan { edge: edge.index, opening: door.id.clone(), sill_y, meet: DoorMeet::SillStep { step }, surfaces: vec![], rail: None, cut: true, sources })
}
