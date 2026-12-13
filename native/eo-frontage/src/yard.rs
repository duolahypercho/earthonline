//! The setback surface (design 6.3, 7.1, 7.2): the ground between the property
//! line and the storey-0 wall line.
//!
//! Measured: y(s, d) = g_w(s) + Δ(s, d), Δ from the survey. Unmeasured (a
//! setback under two DEM cells with no lidar, or no data): Δ = 0, the walk's
//! running slope along the front and level across its depth, no wall.

use crate::records::GroundRecord;
use crate::{P3, Source};
use serde::{Deserialize, Serialize};

/// One front's setback.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct YardPlan {
    pub edge: usize,
    /// The property line's stations with the walk's height there, g_w(s), world (x, y, z).
    pub pl: Vec<P3>,
    /// The storey-0 wall line's stations with the ground in front of the wall, g_f(s).
    pub foot: Vec<P3>,
    /// Mean depth from the wall line to the PL, metres (0: zero setback).
    pub setback: f64,
    /// Δ came from the survey (else Δ = 0, the walk plane extended).
    pub measured: bool,
    pub surfaces: Vec<GroundRecord>,
    pub sources: Vec<Source>,
}

use crate::held::{Element, Held, Reason};
use crate::input::{FrontEdge, FrontageGround, LotIn, Rows};
use crate::records::{FrontageClass, HeightFn, Owner, SoftClass};
use crate::survey::FrontSurvey;
use crate::tolerances::{EPS_M, STATION_M, T_MEAS, min_measured_setback_m};
use crate::{P2, input::p3};

/// One station of a front: the wall-line point, the property line straight out
/// from it, and the ground at both.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Station {
    /// Distance along the front from its `a` end.
    pub s: f64,
    /// Depth from the wall line out to the property line (0: zero setback).
    pub setback: f64,
    pub foot: P2,
    pub pl: P2,
    /// g_w(s): the walk at the property line (ground_at_base).
    pub g_w: f64,
    /// g_f(s): the ground the plan lays in front of the wall.
    pub g_f: f64,
    /// The yard offset at the PL measured above T_MEAS (a PL wall's height), else 0.
    pub pl_step: f64,
}

/// A front with its stations (design 6.1: the PL curve and the facade foot curve).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrontFrame {
    pub edge: FrontEdge,
    pub stations: Vec<Station>,
    /// Δ came from the survey.
    pub measured: bool,
}

impl FrontFrame {
    /// The station nearest `s`.
    pub fn at(&self, s: f64) -> &Station {
        let i = self.stations.iter().enumerate().min_by(|a, b| (a.1.s - s).abs().total_cmp(&(b.1.s - s).abs())).map(|(i, _)| i).unwrap_or(0);
        &self.stations[i]
    }
    /// g_w linearly interpolated at `s`.
    pub fn g_w(&self, s: f64) -> f64 {
        self.lerp(s, |t| t.g_w)
    }
    /// g_f linearly interpolated at `s`.
    pub fn g_f(&self, s: f64) -> f64 {
        self.lerp(s, |t| t.g_f)
    }
    /// The setback linearly interpolated at `s`.
    pub fn setback(&self, s: f64) -> f64 {
        self.lerp(s, |t| t.setback)
    }
    fn lerp(&self, s: f64, f: impl Fn(&Station) -> f64) -> f64 {
        let st = &self.stations;
        if st.len() == 1 || s <= st[0].s {
            return f(&st[0]);
        }
        for w in st.windows(2) {
            if s <= w[1].s {
                let t = (s - w[0].s) / (w[1].s - w[0].s).max(1e-12);
                return f(&w[0]) * (1.0 - t) + f(&w[1]) * t;
            }
        }
        f(&st[st.len() - 1])
    }
    /// The yard's height at station `s`, depth `d` out from the wall line.
    pub fn yard_y(&self, s: f64, d: f64, survey: Option<&FrontSurvey>) -> f64 {
        let setback = self.setback(s);
        match survey.and_then(|v| v.yard_offset.as_ref()).filter(|_| self.measured) {
            // the grid's depth runs in from the PL
            Some(grid) => self.g_w(s) + grid.at(s, (setback - d).max(0.0)).unwrap_or(0.0),
            None => self.g_w(s),
        }
    }
}

/// Stations every `STATION_M` along a front, with both ends.
pub fn stations_along(length: f64) -> Vec<f64> {
    let n = (length / STATION_M).ceil().max(1.0) as usize;
    (0..=n).map(|i| (i as f64 * length / n as f64).min(length)).collect()
}

/// Where the property line lies straight out from a wall-line point: the lot's
/// front line where parcels give one, else the back of walk (design 4.1).
fn pl_depth(ground: &dyn FrontageGround, lot: Option<&LotIn>, p: P2, n: P2) -> Option<f64> {
    if let Some(lot) = lot {
        let mut best: Option<f64> = None;
        for w in lot.front_line.windows(2) {
            if let Some(t) = ray_segment(p, n, w[0], w[1]) {
                best = Some(best.map_or(t, |b: f64| b.min(t)));
            }
        }
        if best.is_some() {
            return best.map(|t| t.max(0.0));
        }
    }
    ground.walk_section(p, n).map(|w| w.back_of_walk.max(0.0))
}

/// Distance along the ray p + t n (t ≥ -EPS) to segment a-b, if it meets it.
fn ray_segment(p: P2, n: P2, a: P2, b: P2) -> Option<f64> {
    let e = [b[0] - a[0], b[1] - a[1]];
    let den = n[0] * e[1] - n[1] * e[0];
    if den.abs() < 1e-12 {
        return None;
    }
    let w = [a[0] - p[0], a[1] - p[1]];
    let t = (w[0] * e[1] - w[1] * e[0]) / den;
    let u = (w[0] * n[1] - w[1] * n[0]) / den;
    (t >= -EPS_M && (-EPS_M..=1.0 + EPS_M).contains(&u)).then_some(t)
}

/// The front's stations: PL depth, g_w and g_f (design 6.1, 6.3).
pub fn front_frame(edge: &FrontEdge, ground: &dyn FrontageGround, lot: Option<&LotIn>, survey: Option<&FrontSurvey>) -> Result<FrontFrame, Held> {
    let len = edge.length();
    let mut stations = vec![];
    for s in stations_along(len) {
        let foot = edge.at(s, 0.0);
        let Some(setback) = pl_depth(ground, lot, foot, edge.n) else {
            return Err(Held::new(Element::Building, Reason::NoGround).on_edge(edge.index));
        };
        let pl = edge.at(s, setback);
        let Some(g_w) = ground.base_at(pl[0], pl[1]) else {
            return Err(Held::new(Element::Building, Reason::NoGround).on_edge(edge.index));
        };
        stations.push(Station { s, setback, foot, pl, g_w, g_f: g_w, pl_step: 0.0 });
    }
    let min_setback = stations.iter().map(|t| t.setback).fold(f64::INFINITY, f64::min);
    let measured = survey.is_some_and(|v| v.yard_offset.is_some()) && min_setback >= min_measured_setback_m();
    let mut frame = FrontFrame { edge: *edge, stations, measured };
    if measured {
        let grid = survey.and_then(|v| v.yard_offset.as_ref()).expect("measured");
        let profile = survey.and_then(|v| v.pl_profile.as_ref());
        for i in 0..frame.stations.len() {
            let st = frame.stations[i];
            let at_pl = profile
                .and_then(|p| interp_profile(p, st.s))
                .or_else(|| grid.at(st.s, 0.0))
                .unwrap_or(0.0);
            let step = if at_pl.abs() > T_MEAS { at_pl } else { 0.0 };
            let foot = grid.at(st.s, st.setback).unwrap_or(0.0);
            frame.stations[i].pl_step = step;
            frame.stations[i].g_f = st.g_w + foot;
        }
    }
    Ok(frame)
}

fn interp_profile(p: &[[f64; 2]], s: f64) -> Option<f64> {
    if p.is_empty() {
        return None;
    }
    if s <= p[0][0] {
        return Some(p[0][1]);
    }
    for w in p.windows(2) {
        if s <= w[1][0] {
            let t = (s - w[0][0]) / (w[1][0] - w[0][0]).max(1e-12);
            return Some(w[0][1] * (1.0 - t) + w[1][1] * t);
        }
    }
    Some(p[p.len() - 1][1])
}

/// The setback's class at a station strip from the survey's 0.5 m class grid
/// (majority of the cells the strip crosses); None: unmeasured.
fn strip_class(frame: &FrontFrame, s0: f64, s1: f64, survey: Option<&FrontSurvey>) -> Option<FrontageClass> {
    let grid = survey?.classes.as_ref()?;
    let mut counts = [0usize; 5];
    let sm = 0.5 * (s0 + s1);
    let setback = frame.setback(sm);
    let steps = (setback / grid.cell).ceil().max(1.0) as usize;
    for k in 0..steps {
        let d = (k as f64 + 0.5) * setback / steps as f64;
        let p = frame.edge.at(sm, d);
        let col = ((p[0] - grid.origin[0]) / grid.cell).floor();
        let row = ((p[1] - grid.origin[1]) / grid.cell).floor();
        if col < 0.0 || row < 0.0 || col as usize >= grid.cols || row as usize >= grid.rows {
            continue;
        }
        let c = grid.classes[row as usize * grid.cols + col as usize] as usize;
        if c < counts.len() {
            counts[c] += 1;
        }
    }
    let (best, n) = counts.iter().enumerate().skip(1).max_by_key(|(_, n)| **n)?;
    if *n == 0 {
        return None;
    }
    // the yard survey's classes (eo-props yards.rs): 1 lawn, 2 planting, 3 paving, 4 deck
    Some(match best {
        1 => FrontageClass::Soft(SoftClass::Lawn),
        2 => FrontageClass::Soft(SoftClass::Planting),
        _ => FrontageClass::Paving,
    })
}

/// The setback surfaces of one front, skipping `cut` station ranges (driveways
/// and recessed entries have their own records). Unmeasured classes are laid
/// as private paving and held (design 7.2).
pub fn plan_yard(frame: &FrontFrame, survey: Option<&FrontSurvey>, rows: &Rows, owner: &Owner, cut: &[(f64, f64)], held: &mut Vec<Held>) -> YardPlan {
    let _ = rows;
    let edge = frame.edge;
    let mut plan = YardPlan {
        edge: edge.index,
        pl: frame.stations.iter().map(|t| p3(t.pl, t.g_w + t.pl_step)).collect(),
        foot: frame.stations.iter().map(|t| p3(t.foot, t.g_f)).collect(),
        setback: frame.stations.iter().map(|t| t.setback).sum::<f64>() / frame.stations.len() as f64,
        measured: frame.measured,
        surfaces: vec![],
        sources: vec![Source::geometry("property line from the lot or the back of walk"), Source::geometry("g_w: ground_at_base at the property line")],
    };
    if frame.measured {
        plan.sources.push(Source::survey("yard_offset"));
    } else {
        plan.sources.push(Source::geometry("unmeasured: the walk plane extended, level across the setback (design 6.3)"));
    }
    let max_setback = frame.stations.iter().map(|t| t.setback).fold(0.0, f64::max);
    if max_setback <= EPS_M {
        return plan;
    }
    let planting = crate::switches::planting();
    let mut classes_unmeasured = false;
    // station strips grouped by class, outside the cut ranges
    let mut strips: Vec<(usize, usize, FrontageClass)> = vec![];
    for i in 0..frame.stations.len() - 1 {
        let (s0, s1) = (frame.stations[i].s, frame.stations[i + 1].s);
        if cut.iter().any(|&(a, b)| s1 > a + EPS_M && s0 < b - EPS_M) {
            continue;
        }
        if frame.stations[i].setback <= EPS_M && frame.stations[i + 1].setback <= EPS_M {
            continue;
        }
        let class = match strip_class(frame, s0, s1, survey) {
            Some(FrontageClass::Soft(_)) if !planting => FrontageClass::Paving,
            Some(c) => c,
            None => {
                classes_unmeasured = true;
                FrontageClass::Paving
            }
        };
        match strips.last_mut() {
            Some((_, end, c)) if *end == i && *c == class => *end = i + 1,
            _ => strips.push((i, i + 1, class)),
        }
    }
    let depths = |setback: f64| -> Vec<f64> {
        if !frame.measured {
            return vec![0.0, setback];
        }
        let n = (setback / STATION_M).ceil().max(1.0) as usize;
        (0..=n).map(|k| k as f64 * setback / n as f64).collect()
    };
    for (i0, i1, class) in strips {
        let st = &frame.stations[i0..=i1];
        let ring: Vec<P2> = st.iter().map(|t| t.foot).chain(st.iter().rev().map(|t| t.pl)).collect();
        let height = if frame.measured {
            let mut tris = vec![];
            for w in st.windows(2) {
                let (a, b) = (w[0], w[1]);
                let (da, db) = (depths(a.setback), depths(b.setback));
                let m = da.len().min(db.len());
                let pa: Vec<_> = da.iter().take(m).map(|&d| p3(frame.edge.at(a.s, d), frame.yard_y(a.s, d, survey))).collect();
                let pb: Vec<_> = db.iter().take(m).map(|&d| p3(frame.edge.at(b.s, d), frame.yard_y(b.s, d, survey))).collect();
                for k in 0..m - 1 {
                    tris.push([pa[k], pb[k], pb[k + 1]]);
                    tris.push([pa[k], pb[k + 1], pa[k + 1]]);
                }
            }
            HeightFn::Tin(tris)
        } else {
            // level across the depth: g_w(s) from the PL to the wall
            HeightFn::Ruled { edge0: st.iter().map(|t| p3(t.pl, t.g_w)).collect(), edge1: st.iter().map(|t| p3(t.foot, t.g_w)).collect() }
        };
        let mut sources = plan.sources.clone();
        if class != FrontageClass::Paving || !classes_unmeasured {
            sources.push(Source::survey("classes"));
        }
        plan.surfaces.push(crate::records::GroundRecord { owner: owner.clone(), class, ring, height, sources, public_side: false });
    }
    if classes_unmeasured {
        held.push(Held::unmeasured(Element::YardClasses, "classes").on_edge(edge.index));
    }
    plan
}
