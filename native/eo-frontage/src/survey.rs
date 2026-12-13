//! The per-front survey (design 4.2): one record per building front, baked by
//! `eo-kit/examples/frontage_survey.rs` (track W2-1, commit A3) into
//! `public/data/sf/sf-frontage-survey-v1.bin.gz` with its NOTICE.
//!
//! Every height is a difference in the same survey (yard minus walk at the
//! property line, sill minus walk), so no absolute NAVD88 height enters the
//! game and the ground track's lifts cannot shift a front against its street.
//! A field the survey did not measure is None, with the reason in `held`; the
//! planner builds nothing that needs a missing field.

use crate::P2;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// The data a field was measured from (its accuracy class).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Method {
    /// USGS 3DEP 1 m DEM (bare earth).
    Dem1m,
    /// USGS 3DEP lidar ground or structure returns at full density.
    Lidar,
    /// NAIP imagery with lidar (the yard-survey classes).
    Naip,
    /// OpenStreetMap tags (ODbL).
    Osm,
    /// ESA WorldCover 10 m (coarse class fallback).
    WorldCover,
}

/// The yard offset grid Δ(s, d): yard height minus the walk at the property
/// line at station s, at depth d in from the PL, metres.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OffsetGrid {
    /// Stations along the front (from the front edge's `a`).
    pub s: Vec<f64>,
    /// Depths in from the property line toward the facade.
    pub d: Vec<f64>,
    /// Row-major by s then d: `dy[i * d.len() + j]` at (s[i], d[j]).
    pub dy: Vec<f64>,
    pub method: Method,
}

impl OffsetGrid {
    /// Bilinear Δ at (s, d), clamped to the grid.
    pub fn at(&self, s: f64, d: f64) -> Option<f64> {
        let (ns, nd) = (self.s.len(), self.d.len());
        if ns == 0 || nd == 0 || self.dy.len() != ns * nd {
            return None;
        }
        let find = |v: &[f64], x: f64| -> (usize, usize, f64) {
            if v.len() == 1 || x <= v[0] {
                return (0, 0, 0.0);
            }
            if x >= v[v.len() - 1] {
                return (v.len() - 1, v.len() - 1, 0.0);
            }
            let i = v.windows(2).position(|w| x >= w[0] && x <= w[1]).unwrap_or(0);
            let t = (x - v[i]) / (v[i + 1] - v[i]).max(1e-12);
            (i, i + 1, t)
        };
        let (i0, i1, ts) = find(&self.s, s);
        let (j0, j1, td) = find(&self.d, d);
        let g = |i: usize, j: usize| self.dy[i * nd + j];
        let a = g(i0, j0) * (1.0 - td) + g(i0, j1) * td;
        let b = g(i1, j0) * (1.0 - td) + g(i1, j1) * td;
        Some(a * (1.0 - ts) + b * ts)
    }
}

/// A garage door's measured sill: sill minus the walk at the PL at the door.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SillSample {
    pub s0: f64,
    pub s1: f64,
    pub dy: f64,
    pub method: Method,
}

/// A measured warp of the public walk at a driveway (lidar only): the walk's
/// height minus the street's own cross-slope plane, across the door's span.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WarpSample {
    pub s0: f64,
    pub s1: f64,
    /// (s, depth out from the PL, dy) samples.
    pub samples: Vec<[f64; 3]>,
}

/// Which side of the bay a measured stair stands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    Left,
    Right,
    Centre,
}

/// A stair fitted to lidar returns in the setback (design 4.2): a sloped plane
/// with periodic residuals, validated against hand-counted risers before use.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StairSample {
    /// Landing top minus the walk at the stair's foot, metres.
    pub rise: f64,
    /// Horizontal run of the flight, metres.
    pub run: f64,
    pub risers: u32,
    pub side: Side,
    /// Station of the stair's centre line along the front.
    pub s: f64,
    /// Passed the validation against hand-counted risers (else not used).
    pub validated: bool,
}

/// A measured level break in the yard (a wall or terrace edge).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BreakSample {
    pub s0: f64,
    pub s1: f64,
    /// Depth in from the PL (0: on the PL).
    pub d: f64,
    /// Top minus the walk at the PL, and foot minus the walk at the PL.
    pub top_dy: f64,
    pub foot_dy: f64,
    pub method: Method,
}

/// A fence, wall or gate recorded on or near the front.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BarrierSample {
    pub a: P2,
    pub b: P2,
    /// OSM `barrier=*` value or the survey's fence class.
    pub kind: String,
    pub method: Method,
}

/// Setback ground classes on a 0.5 m grid (the yard survey's classes 0-4,
/// `eo-render/src/yards.rs`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClassGrid {
    pub origin: P2,
    pub cell: f64,
    pub cols: usize,
    pub rows: usize,
    pub classes: Vec<u8>,
    pub method: Method,
}

/// One building front's survey record.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrontSurvey {
    pub record_id: String,
    /// The front segment the record was measured along (world x/z).
    pub a: P2,
    pub b: P2,
    /// Δ_PL(s): ground just inside the PL minus the walk just outside it.
    pub pl_profile: Option<Vec<[f64; 2]>>,
    pub yard_offset: Option<OffsetGrid>,
    pub garage_sills: Vec<SillSample>,
    /// Driveway profiles: (s0, s1, [(depth from PL, dy)]).
    pub driveways: Vec<(f64, f64, Vec<[f64; 2]>)>,
    pub warps: Vec<WarpSample>,
    pub stair: Option<StairSample>,
    /// Measured storey-0 floor minus the walk at the primary door's foot.
    pub floor_rise: Option<f64>,
    pub breaks: Vec<BreakSample>,
    pub barriers: Vec<BarrierSample>,
    pub classes: Option<ClassGrid>,
    /// Why a field is missing: (field, reason code).
    pub held: Vec<(String, String)>,
}

/// The survey as the planner reads it.
pub trait SurveySource: Send + Sync {
    /// The survey records of a building's fronts.
    fn fronts(&self, record_id: &str) -> &[FrontSurvey];
    /// The digest of the baked survey file (for cache keys; empty: none read).
    fn digest(&self) -> String;
}

/// An in-memory survey (the reader's output, and the test fixture).
#[derive(Clone, Debug, Default)]
pub struct SurveyTable {
    pub by_record: HashMap<String, Vec<FrontSurvey>>,
    pub digest: String,
}

impl SurveySource for SurveyTable {
    fn fronts(&self, record_id: &str) -> &[FrontSurvey] {
        self.by_record.get(record_id).map(|v| v.as_slice()).unwrap_or(&[])
    }
    fn digest(&self) -> String {
        self.digest.clone()
    }
}

/// No survey: every field unmeasured.
pub struct NoSurvey;

impl SurveySource for NoSurvey {
    fn fronts(&self, _record_id: &str) -> &[FrontSurvey] {
        &[]
    }
    fn digest(&self) -> String {
        String::new()
    }
}
