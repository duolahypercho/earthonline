//! `plan_building`: one building's frontage, element by element in the
//! design's order (typology 5, levels 6.2, yard 6.3/7.2, stairs 7.3/7.4,
//! garages 7.5, walls 7.6, storefront entries 7.8, base band 7.9), and the
//! kit's [`FrontageFit`] from the result (3.6).
//!
//! The planner is a pure function of its inputs: the building's F0 record, the
//! ground with no frontage record (`FrontageGround::base_at`), the rows, the
//! survey and the source areas. It never reads another building's plan.

use crate::areas::AreaSource;
use crate::held::{Element, Held, Reason};
use crate::input::{FrontageGround, FrontageInput, OpeningKind, Rows, row};
use crate::levels::{Levels, OpeningLevel};
use crate::records::Owner;
use crate::stair::{Occupancy, StairInput};
use crate::survey::{FrontSurvey, SurveySource};
use crate::tolerances::{EPS_M, STATION_M};
use crate::typology::{Rule, Typology, choose};
use crate::yard::{FrontFrame, front_frame, plan_yard};
use crate::{FrontagePlan, switches};
use eo_kit::frontage_fit::{FrontageFit, OpeningFit, Suppress};

/// The occupancy whose rows apply (design 7.3): a dwelling of one or two
/// units under the CRC; any other building, and any building whose unit count
/// is unknown, under the stricter CBC rows.
pub fn occupancy(input: &FrontageInput, typology: Typology) -> Occupancy {
    match typology {
        Typology::T4Storefront | Typology::T3Apartment => Occupancy::Other,
        _ => match input.typology.residential_units {
            Some(u) if (1..=crate::typology::GARAGE_UNDER_UNITS_MAX).contains(&u) => Occupancy::Dwelling,
            _ => Occupancy::Other,
        },
    }
}

/// The survey record measured along a front: the one whose ends lie within a
/// station of the front's ends.
fn survey_for<'a>(fronts: &'a [FrontSurvey], a: crate::P2, b: crate::P2) -> Option<&'a FrontSurvey> {
    let near = |p: crate::P2, q: crate::P2| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt() <= STATION_M;
    fronts.iter().find(|f| (near(f.a, a) && near(f.b, b)) || (near(f.a, b) && near(f.b, a)))
}

/// A storefront front that falls more than one riser per bay (design 6.4):
/// the split storey (D5) is required there.
fn hill_front(input: &FrontageInput, frame: &FrontFrame, rows: &Rows) -> Result<bool, Held> {
    let riser_max = rows.get(row::RISER_MAX_OTHER).ok_or_else(|| Held::new(Element::SplitStorey, row::RISER_MAX_OTHER.missing()))?;
    let mut spans: Vec<(f64, f64)> = input.bays.iter().filter(|b| b.0 == frame.edge.index).map(|b| (b.1, b.2)).collect();
    if spans.is_empty() {
        // no bays given: the storey-0 openings' spans
        spans = input.openings.iter().filter(|o| o.edge == frame.edge.index && o.storey == 0).map(|o| (o.s0, o.s1)).collect();
    }
    Ok(spans.iter().any(|&(s0, s1)| (frame.g_w(s1) - frame.g_w(s0)).abs() > riser_max + EPS_M))
}

/// Plan one building (design 3.2 stage F1).
pub fn plan_building(input: &FrontageInput, ground: &dyn FrontageGround, rows: &Rows, survey: &dyn SurveySource, areas: &dyn AreaSource) -> FrontagePlan {
    let mut plan = FrontagePlan::empty(input.building, &input.record_id);
    plan.blklot = input.lot.as_ref().map(|l| l.blklot.clone());
    let (typology, rule) = choose(&input.typology, &input.openings, !input.fronts.is_empty());
    plan.typology = typology;
    if rule == Rule::R0 {
        let reason = match input.typology.excluded {
            Some(e) => Reason::Excluded { why: format!("{e:?}") },
            None => Reason::NoFront,
        };
        plan.held.push(Held::new(Element::Building, reason));
        return plan;
    }
    let occ = occupancy(input, typology);
    let owner = match &input.lot {
        Some(l) => Owner::Lot(l.blklot.clone()),
        None => Owner::Building(input.building),
    };
    let public_owner = Owner::PublicWalk(input.building);
    // source-area priors: a trait applies only inside its polygon (4.3); the
    // areas file is track W2-1's A4, so a prior that would apply is held
    if let Some(f) = input.fronts.first() {
        let mid = f.at(0.5 * f.length(), 0.0);
        for a in areas.areas_at(mid) {
            for (t, _, _) in &a.traits {
                plan.held.push(Held::new(Element::AreaPrior, Reason::WaitsOn { commit: format!("area prior {t:?} of {} (A4 areas file)", a.id) }));
            }
            if a.approximate {
                plan.held.push(Held::new(Element::AreaPrior, Reason::Decision { number: 12 }));
            }
        }
    }
    // the fronts' stations (PL and facade foot curves)
    let all_fronts = survey.fronts(&input.record_id);
    let mut frames = vec![];
    let mut surveys = vec![];
    for e in &input.fronts {
        let sv = survey_for(all_fronts, e.a, e.b);
        match front_frame(e, ground, input.lot.as_ref(), sv) {
            Ok(f) => {
                frames.push(f);
                surveys.push(sv);
            }
            Err(h) => plan.held.push(h),
        }
    }
    if frames.is_empty() {
        return plan;
    }
    let sv_of = |edge: usize| frames.iter().position(|f| f.edge.index == edge).and_then(|i| surveys[i]);
    let frame_of = |edge: usize| frames.iter().find(|f| f.edge.index == edge);
    // T4 hill fronts wait on the split storey (6.4, decision 10)
    let mut held_fronts = vec![];
    if typology == Typology::T4Storefront {
        for f in &frames {
            match hill_front(input, f, rows) {
                Ok(true) if !switches::split_storey() => {
                    plan.held.push(Held::new(Element::SplitStorey, Reason::WaitsOn { commit: "D5".into() }).on_edge(f.edge.index));
                    held_fronts.push(f.edge.index);
                }
                // with D5 switched on the groups come from the kit change, which is not in this crate yet
                Ok(true) => {
                    plan.held.push(Held::new(Element::SplitStorey, Reason::WaitsOn { commit: "D5 kit change".into() }).on_edge(f.edge.index));
                    held_fronts.push(f.edge.index);
                }
                Ok(false) => {}
                Err(h) => {
                    plan.held.push(h.on_edge(f.edge.index));
                    held_fronts.push(f.edge.index);
                }
            }
        }
    }
    // levels (6.2), solved on the main front's survey
    let main_survey = surveys[0];
    let mut levels_held = vec![];
    let Some(mut levels) = crate::levels::plan_levels(input, typology, &frames, main_survey, rows, occ, &mut levels_held) else {
        plan.held.extend(levels_held);
        plan.held.push(Held::new(Element::Building, Reason::NoFront));
        return plan;
    };
    plan.held.extend(levels_held);
    if !held_fronts.is_empty() {
        // a held storefront front keeps the kit's floor and doors
        if frames.first().is_some_and(|f| held_fronts.contains(&f.edge.index)) {
            levels.floor_rise = None;
            levels.main_rise = None;
        }
        levels.openings.retain(|o| !held_fronts.contains(&o.edge));
    }
    let datum = switches::datum();
    let mut cut_ranges: Vec<Vec<(f64, f64)>> = frames.iter().map(|_| vec![]).collect();
    let frame_index = |edge: usize| frames.iter().position(|f| f.edge.index == edge);
    // garages (7.5)
    if datum && switches::drives() {
        for o in input.openings.iter().filter(|o| o.kind == OpeningKind::Roller && o.storey == 0) {
            let (Some(f), Some(fi)) = (frame_of(o.edge), frame_index(o.edge)) else { continue };
            match crate::drive::plan_drive(f, o, ground, sv_of(o.edge), rows, occ, &owner, &public_owner) {
                Ok(d) => {
                    cut_ranges[fi].push((o.s0, o.s1));
                    plan.drives.push(d);
                }
                Err(h) => plan.held.push(h.on_edge(o.edge).at_opening(&o.id)),
            }
        }
    }
    // stairs at main-level doors (7.3) and storefront entries (7.8)
    let mut stoop_doors = 0usize;
    let mut stairs_ok = 0usize;
    let mut stairs = vec![];
    let mut stair_guards = vec![];
    let mut stair_held = vec![];
    let main_planned = levels.floor_rise.is_some();
    if datum && main_planned {
        for op in levels.openings.iter().filter(|o| o.level == OpeningLevel::Main) {
            let Some(o) = input.openings.iter().find(|i| i.id == op.id) else { continue };
            if o.kind != OpeningKind::Entrance {
                continue;
            }
            let (Some(f), Some(fi)) = (frame_of(o.edge), frame_index(o.edge)) else { continue };
            if typology == Typology::T4Storefront {
                let Some(sill) = op.sill_y.or(levels.y_main()) else { continue };
                match crate::entry::plan_entry(f, o, sill, rows, &owner) {
                    Ok(e) => {
                        if e.recess_ring.is_some() {
                            cut_ranges[fi].push((o.s0, o.s1));
                        }
                        plan.entries.push(e);
                    }
                    Err(h) => plan.held.push(h.on_edge(o.edge).at_opening(&o.id)),
                }
                continue;
            }
            stoop_doors += 1;
            let Some(k) = op.risers else {
                // the door's risers did not fit: levels holds it
                continue;
            };
            if k == 0 {
                stairs_ok += 1;
                continue;
            }
            if !switches::stoops() {
                continue;
            }
            let keep_clear = input
                .openings
                .iter()
                .filter(|g| g.edge == o.edge && g.id != o.id && matches!(g.kind, OpeningKind::Roller | OpeningKind::Portal | OpeningKind::Entrance))
                .map(|g| (g.s0, g.s1))
                .chain(stairs.iter().filter(|s: &&crate::stair::StairPlan| s.edge == o.edge).map(|s| crate::stair::s_extent(s, f)))
                .collect();
            let si = StairInput {
                frame: f,
                door: o,
                y_main: op.sill_y.unwrap_or(levels.y_f_drawn()),
                occupancy: occ,
                survey: sv_of(o.edge),
                lot_width: input.lot.as_ref().map(|l| l.width),
                keep_clear,
            };
            match crate::stair::solve(&si, rows) {
                Ok((s, g, h)) => {
                    stairs_ok += 1;
                    stairs.push(s);
                    stair_guards.extend(g);
                    stair_held.extend(h);
                }
                Err(h) => stair_held.push(h.on_edge(o.edge).at_opening(&o.id)),
            }
        }
    }
    // the frontage draws the stoops only when it planned every main door's;
    // else the kit keeps its own and no door gets two stairs
    let suppress_stoop = switches::stoops() && datum && main_planned && stoop_doors > 0 && stairs_ok == stoop_doors;
    if suppress_stoop {
        plan.stairs = stairs;
        plan.guards.extend(stair_guards);
        plan.held.extend(stair_held);
    } else {
        plan.held.extend(stair_held);
        for s in stairs {
            plan.held.push(Held::new(Element::Stair, Reason::SiblingHeld).on_edge(s.edge).at_opening(&s.opening));
        }
    }
    // yards (6.3, 7.2), walls and guards (7.6), base band (7.9)
    for (i, f) in frames.iter().enumerate() {
        let sv = surveys[i];
        plan.yards.push(plan_yard(f, sv, rows, &owner, &cut_ranges[i], &mut plan.held));
        if switches::walls() {
            let (w, g) = crate::walls::plan_walls(f, sv, rows, occ, &mut plan.held);
            plan.walls.extend(w);
            plan.guards.extend(g);
        }
        if datum && switches::plinth() {
            match crate::base::plan_base(f, levels.y_f_drawn(), input.storeys.base_slot, rows) {
                Ok(b) => plan.base.push(b),
                Err(h) => plan.held.push(h),
            }
        }
    }
    plan.fit = datum.then(|| fit_of(input, &levels, suppress_stoop, !plan.base.is_empty()));
    plan.levels = Some(levels);
    plan
}

/// The kit's fit from a plan's levels (design 3.6).
pub fn fit_of(input: &FrontageInput, levels: &Levels, suppress_stoop: bool, base_planned: bool) -> FrontageFit {
    let openings = levels
        .openings
        .iter()
        .filter_map(|o| {
            let i = input.openings.iter().find(|i| i.id == o.id)?;
            // --no-frontage-grade: every opening at the kit's own level
            let grade = switches::grade();
            Some(OpeningFit { id: o.id.clone(), edge: o.edge, s0: i.s0, s1: i.s1, level: o.level, sill_y: o.sill_y.filter(|_| grade), blank: o.buried && grade })
        })
        .collect();
    FrontageFit {
        y_d: levels.y_d,
        floor_rise: levels.floor_rise,
        openings,
        storey0_ring: input.storey0_ring.clone(),
        suppress: Suppress { stoop: suppress_stoop, plinth: base_planned, skirt_above_grade: base_planned },
        groups: vec![],
    }
}
