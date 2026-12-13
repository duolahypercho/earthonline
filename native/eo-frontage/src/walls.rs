//! Walls, terraces and guards (design 7.6): walls only where the survey
//! measures a level break above T_MEAS; guards wherever a walkable edge drops
//! more than the guard trigger. Freestanding site walls and copings are held
//! (no thickness or coping source).

use crate::stair::Occupancy;
use crate::{P2, P3, Source};
use serde::{Deserialize, Serialize};

/// What a wall is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WallKind {
    /// A retaining wall on the property line.
    PropertyLine,
    /// A terrace edge inside the yard.
    Terrace,
    /// A retaining wall on a lot line (owned by the lower blklot).
    Side,
}

/// A retaining wall drawn as its face with the yard on top.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WallPlan {
    pub edge: usize,
    pub kind: WallKind,
    pub line: Vec<P2>,
    /// Foot (ground below minus the embed) and top at each line vertex, world metres.
    pub foot: Vec<f64>,
    pub top: Vec<f64>,
    pub sources: Vec<Source>,
}

/// A guard along a walkable edge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Guard {
    pub edge: usize,
    /// The walkable edge's line at its walking surface, world (x, y, z).
    pub line: Vec<P3>,
    pub height: f64,
    /// The largest sphere the infill may pass, metres (None: held).
    pub opening_sphere: Option<f64>,
    pub occupancy: Occupancy,
    pub sources: Vec<Source>,
}

use crate::held::{Element, Held, Reason};
use crate::input::{Rows, p3, row};
use crate::survey::FrontSurvey;
use crate::tolerances::{EPS_M, T_MEAS};
use crate::yard::FrontFrame;

/// The guard rows for an occupancy (design 7.3, 7.6; owner decision 3:
/// 36 in for one- and two-unit dwellings under the CRC, 42 in for three or
/// more units and every other occupancy under the CBC). The dwelling height
/// is read only from the approved deviation `dwelling-guard-height-36in`;
/// until the owner approves it in chat, a dwelling's guard is held
/// (decision 3) and never drawn at a guessed or contrary height.
#[derive(Clone, Debug)]
pub struct GuardRule {
    pub trigger: f64,
    pub zone: f64,
    pub height: f64,
    pub sphere: Option<f64>,
    pub sources: Vec<Source>,
}

pub fn guard_rule(rows: &Rows, occ: Occupancy) -> Result<GuardRule, Held> {
    let h = match occ {
        Occupancy::Dwelling => row::GUARD_HEIGHT_DWELLING,
        Occupancy::Other => row::GUARD_HEIGHT_OTHER,
    };
    let get = |r: crate::input::RowRef| rows.get(r).ok_or_else(|| Held::new(Element::Guard, r.missing()));
    let height_source = match occ {
        Occupancy::Dwelling => Source::Deviation { id: row::DWELLING_GUARD_DEVIATION.to_string() },
        Occupancy::Other => h.source(),
    };
    let mut sources = vec![row::GUARD_DROP.source(), row::GUARD_ZONE.source(), height_source, Source::Decision { number: 3 }];
    let sphere = rows.get(row::OPENING_SPHERE);
    if sphere.is_some() {
        sources.push(row::OPENING_SPHERE.source());
    }
    let (trigger, zone) = (get(row::GUARD_DROP)?, get(row::GUARD_ZONE)?);
    // a dwelling's 36 in is the owner's decision 3, read only once its deviation is approved
    let height = match occ {
        Occupancy::Dwelling => rows.get(h).ok_or_else(|| Held::new(Element::Guard, Reason::Decision { number: 3 }))?,
        Occupancy::Other => get(h)?,
    };
    Ok(GuardRule { trigger, zone, height, sphere, sources })
}

/// Walls, terraces and guards of one front from the measured offsets
/// (design 7.6). Nothing is built where nothing is measured.
pub fn plan_walls(frame: &FrontFrame, survey: Option<&FrontSurvey>, rows: &Rows, occ: Occupancy, held: &mut Vec<Held>) -> (Vec<WallPlan>, Vec<Guard>) {
    let mut walls = vec![];
    let mut guards = vec![];
    let edge = frame.edge;
    if !frame.measured {
        return (walls, guards);
    }
    let embed = rows.get(row::SLAB_EMBED);
    // runs of stations with a measured step at the PL
    let st = &frame.stations;
    let mut i = 0;
    while i < st.len() {
        if st[i].pl_step == 0.0 {
            i += 1;
            continue;
        }
        let up = st[i].pl_step > 0.0;
        let mut j = i;
        while j + 1 < st.len() && st[j + 1].pl_step != 0.0 && (st[j + 1].pl_step > 0.0) == up {
            j += 1;
        }
        let run = &st[i..=j];
        let Some(embed) = embed else {
            held.push(Held::new(Element::Wall, row::SLAB_EMBED.missing()).on_edge(edge.index));
            i = j + 1;
            continue;
        };
        // the wall's face on the lower side; top the higher ground
        let foot: Vec<f64> = run.iter().map(|t| t.g_w.min(t.g_w + t.pl_step) - embed).collect();
        let top: Vec<f64> = run.iter().map(|t| t.g_w.max(t.g_w + t.pl_step)).collect();
        walls.push(WallPlan {
            edge: edge.index,
            kind: WallKind::PropertyLine,
            line: run.iter().map(|t| t.pl).collect(),
            foot,
            top,
            sources: vec![Source::survey("yard_offset"), row::SLAB_EMBED.source(), Source::geometry("the property line")],
        });
        // a guard where the drop exceeds the trigger (on the high side's edge)
        match guard_rule(rows, occ) {
            Ok(g) => {
                let drops: Vec<bool> = run.iter().map(|t| t.pl_step.abs() > g.trigger + EPS_M).collect();
                let mut k = 0;
                while k < run.len() {
                    if !drops[k] {
                        k += 1;
                        continue;
                    }
                    let mut m = k;
                    while m + 1 < run.len() && drops[m + 1] {
                        m += 1;
                    }
                    if m > k {
                        let line = run[k..=m].iter().map(|t| p3(t.pl, t.g_w.max(t.g_w + t.pl_step))).collect();
                        guards.push(Guard { edge: edge.index, line, height: g.height, opening_sphere: g.sphere, occupancy: occ, sources: g.sources.clone() });
                    }
                    k = m + 1;
                }
            }
            Err(h) => {
                if run.iter().any(|t| t.pl_step.abs() > rows.get(row::GUARD_DROP).unwrap_or(T_MEAS)) {
                    held.push(h.on_edge(edge.index));
                }
            }
        }
        i = j + 1;
    }
    // measured level breaks inside the yard: terrace edges
    if let Some(v) = survey {
        for b in v.breaks.iter().filter(|b| b.d > EPS_M && (b.top_dy - b.foot_dy).abs() > T_MEAS) {
            let Some(embed) = embed else {
                held.push(Held::new(Element::Terrace, row::SLAB_EMBED.missing()).on_edge(edge.index));
                continue;
            };
            let at = |s: f64| edge.at(s, (frame.setback(s) - b.d).max(0.0));
            walls.push(WallPlan {
                edge: edge.index,
                kind: WallKind::Terrace,
                line: vec![at(b.s0), at(b.s1)],
                foot: vec![frame.g_w(b.s0) + b.foot_dy - embed, frame.g_w(b.s1) + b.foot_dy - embed],
                top: vec![frame.g_w(b.s0) + b.top_dy, frame.g_w(b.s1) + b.top_dy],
                sources: vec![Source::survey("breaks"), row::SLAB_EMBED.source()],
            });
        }
        // a wall or fence recorded on the line with no measured level break: a
        // freestanding site wall, held (no thickness or coping source)
        for bar in v.barriers.iter().filter(|b| b.kind == "wall") {
            let _ = bar;
            held.push(Held::new(Element::SiteWall, Reason::NoSource { what: "freestanding site wall thickness and coping".into() }).on_edge(edge.index));
        }
    }
    (walls, guards)
}
