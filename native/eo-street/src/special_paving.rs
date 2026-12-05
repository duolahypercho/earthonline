//! (`--market-brick`) Surveyed special sidewalk paving: Market Street's red
//! clay brick pavers, laid in herringbone with a granite curb, between the two
//! cross streets the standards table names (`sidewalk-paving-sf-market-street`:
//! HALS CA-164, Circulation, p. 50, "between Embarcadero Plaza and Octavia
//! Boulevard"; Better Market Street Draft EIR, Vol. I p. 2-18).
//!
//! A run of the named street whose middle lies between where the two cross
//! streets meet it draws its footway (the walk and its frontage) in the brick
//! tint (`StreetMaterial::brick_tint`) and with no kerb distance, so the
//! renderer lays it as it lays a brick plaza in the footway layer (cc0.wgsl
//! `cc0_street_concrete`: the herringbone scan at the brick's tone) and none of
//! the poured-concrete terms that key on a run walk's kerb distance (the
//! scoring grid, the slabs and their joints). A junction's corner return
//! beside such a run takes the same tint. Kerbs, curb ramps and every other
//! street keep their concrete. Off (`--no-market-brick`; off outside the play
//! look): every walk exactly as before.
//!
//! The extent is resolved on the drawn plan, never from coordinates written
//! here: where each cross street meets the street is the mean of the cross
//! street's vertices lying nearest to the street's centre lines (the shared
//! junction vertices where they cross; the nearest vertex where the source's
//! end, Embarcadero Plaza, lies beyond the street's last junction).

use crate::StreetWorld;
use crate::city::StreetCity;
use crate::plan::P2;
use anyhow::{Result, anyhow};
use eo_data::CaStandards;

/// The standards-table entry giving the street, its two bounding cross streets and the paving.
pub const MARKET_BRICK_ID: &str = "sidewalk-paving-sf-market-street";

/// The cited extent: the street and the cross streets that bound its brick walks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Extent {
    pub street: String,
    pub from: String,
    pub to: String,
}

impl Extent {
    /// The extent as the standards table records it (an error when the entry is
    /// missing or unverified: never a silent default).
    pub fn load(ca: &CaStandards) -> Result<Self> {
        let v = ca.metric_value(MARKET_BRICK_ID)?;
        let text = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .ok_or_else(|| anyhow!("California street standard \"{MARKET_BRICK_ID}\" has no \"{k}\""))
        };
        Ok(Self { street: text("street")?, from: text("from")?, to: text("to")? })
    }
}

fn dist_to_segment(p: P2, a: P2, b: P2) -> f64 {
    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dz * dz;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
    ((p[0] - a[0] - dx * t).powi(2) + (p[1] - a[1] - dz * t).powi(2)).sqrt()
}

/// Where `cross` meets `street` on the plan: the mean of `cross`'s vertices
/// lying nearest to `street`'s centre lines. None when either is not mapped.
pub fn meets(city: &StreetCity, street: &str, cross: &str) -> Option<P2> {
    let lines: Vec<&[P2]> = city.segments.iter().filter(|s| s.street_name == street && s.points.len() >= 2).map(|s| s.points.as_slice()).collect();
    if lines.is_empty() {
        return None;
    }
    let near = |p: P2| lines.iter().flat_map(|l| l.windows(2)).map(|w| dist_to_segment(p, w[0], w[1])).fold(f64::INFINITY, f64::min);
    let found: Vec<(P2, f64)> = city.segments.iter().filter(|s| s.street_name == cross).flat_map(|s| s.points.iter().map(|&p| (p, near(p)))).collect();
    let best = found.iter().map(|f| f.1).fold(f64::INFINITY, f64::min);
    if !best.is_finite() {
        return None;
    }
    // (a vertex shared at the junction is at exactly 0; the tolerance is float noise, not a dimension)
    let at: Vec<P2> = found.iter().filter(|f| f.1 <= best + 1e-6).map(|f| f.0).collect();
    let n = at.len() as f64;
    Some([at.iter().map(|p| p[0]).sum::<f64>() / n, at.iter().map(|p| p[1]).sum::<f64>() / n])
}

impl StreetWorld {
    /// (`--market-brick`) Each run's footway laid in the cited brick (true) or as
    /// before (false). An error when the table entry or either cross street is missing.
    pub(crate) fn plan_brick_walks(&self) -> Result<Vec<bool>> {
        let extent = Extent::load(&CaStandards::bundled()?)?;
        let ends = (meets(&self.city, &extent.street, &extent.from), meets(&self.city, &extent.street, &extent.to));
        let (Some(a), Some(b)) = ends else {
            return Err(anyhow!("{MARKET_BRICK_ID}: {} does not meet {} or {} on the plan", extent.street, extent.from, extent.to));
        };
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dz * dz;
        if l2 <= 0.0 {
            return Err(anyhow!("{MARKET_BRICK_ID}: {} and {} meet {} at one point", extent.from, extent.to, extent.street));
        }
        Ok(self
            .plan
            .entries
            .iter()
            .map(|e| {
                if e.structure_leg.is_some() || self.city.segments[e.road].street_name != extent.street {
                    return false;
                }
                let mid = e.frame((e.s0() + e.s1()) / 2.0, false);
                let t = ((mid.x - a[0]) * dx + (mid.z - a[1]) * dz) / l2;
                (0.0..=1.0).contains(&t)
            })
            .collect())
    }

    /// (`--market-brick`) Whether run `ei`'s footway is laid in the surveyed brick.
    pub fn brick_walk(&self, ei: usize) -> bool {
        self.brick_walks.get(ei).copied().unwrap_or(false)
    }
}
