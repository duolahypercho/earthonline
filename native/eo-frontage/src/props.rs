//! Neutral panel instance lists (design 10.2): railings, iron fences, guards,
//! planters and warp diverters as panel modules, one instance per module,
//! never one per picket, for the props track (hook E3).

use crate::tolerances::{EPS_M, T_COL};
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

fn seg_len(a: P3, b: P3) -> f64 {
    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt()
}

fn point_near_segment(p: P3, a: P3, b: P3, tol: f64) -> bool {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if l2 > 1e-12 {
        (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1] + (p[2] - a[2]) * ab[2]) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let q = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
    seg_len(p, q) <= tol
}

fn push_post(out: &mut Vec<PanelInstance>, p: P3, height: f64) {
    if out.iter().any(|x| x.kind == PanelKind::Newel && seg_len(x.a, p) <= T_COL) {
        return;
    }
    out.push(PanelInstance { kind: PanelKind::Newel, a: p, b: p, height });
}

/// The panel instances of one building's plan: wrought-iron baluster guards,
/// stair handrails on unguarded flight sides, warp diverter rails and newel
/// end posts.
pub fn instances_of(plan: &FrontagePlan) -> Vec<PanelInstance> {
    let mut out = vec![];
    // 1. Guards along stairs, landings and retaining walls.
    for g in &plan.guards {
        if g.line.len() < 2 || g.height <= EPS_M {
            continue;
        }
        let kind = if g.opening_sphere.is_some() { PanelKind::BalusterRun } else { PanelKind::GuardRail };
        let mut emitted = false;
        for seg in g.line.windows(2) {
            if seg_len(seg[0], seg[1]) <= EPS_M {
                continue;
            }
            out.push(PanelInstance { kind, a: seg[0], b: seg[1], height: g.height });
            emitted = true;
        }
        if emitted {
            push_post(&mut out, g.line[0], g.height);
            push_post(&mut out, g.line[g.line.len() - 1], g.height);
        }
    }
    // 2. Stair handrails along flight nosing lines not already covered by a guard.
    for st in &plan.stairs {
        let Some(hr) = st.handrail else {
            continue;
        };
        let height = 0.5 * (hr.height_min + hr.height_max);
        if height <= EPS_M {
            continue;
        }
        for f in &st.flights {
            if f.risers == 0 {
                continue;
            }
            let perp = [-f.dir[1], f.dir[0]];
            let hw = 0.5 * f.width;
            let run = f.run();
            let y0 = f.foot[1] + f.riser;
            let y1 = f.foot[1] + f.rise();
            for sgn in [-1.0, 1.0] {
                let a = [f.foot[0] + perp[0] * sgn * hw, y0, f.foot[2] + perp[1] * sgn * hw];
                let b = [
                    f.foot[0] + f.dir[0] * run + perp[0] * sgn * hw,
                    y1,
                    f.foot[2] + f.dir[1] * run + perp[1] * sgn * hw,
                ];
                if seg_len(a, b) <= EPS_M {
                    continue;
                }
                let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
                let covered = plan.guards.iter().any(|g| {
                    g.line.windows(2).any(|w| point_near_segment(mid, w[0], w[1], T_COL + EPS_M))
                });
                if !covered {
                    out.push(PanelInstance { kind: PanelKind::GuardRail, a, b, height });
                    push_post(&mut out, a, height);
                    push_post(&mut out, b, height);
                }
            }
        }
    }
    // 3. Warped-driveway downhill diverter rails.
    for d in &plan.drives {
        if let Some(r) = &d.rail {
            if seg_len(r.a, r.b) > EPS_M && r.height > EPS_M {
                out.push(PanelInstance { kind: PanelKind::WarpRail, a: r.a, b: r.b, height: r.height });
                push_post(&mut out, r.a, r.height);
                push_post(&mut out, r.b, r.height);
            }
        }
    }
    out
}
