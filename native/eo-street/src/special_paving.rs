//! (`--market-brick` and generalized real-life special paving) Surveyed and
//! cited special street/sidewalk/curb paving resolved on the drawn city plan.
//!
//! Preserves `--market-brick` (`MARKET_BRICK_ID`, `Extent`, `meets`,
//! `StreetWorld::plan_brick_walks`, `StreetWorld::brick_walk`) 100% intact for
//! Market Street's red clay brick pavers laid in herringbone between The
//! Embarcadero and Octavia Boulevard (`sidewalk-paving-sf-market-street`:
//! HALS CA-164, Circulation, p. 50; Better Market Street Draft EIR Vol. I p. 2-18).
//!
//! Generalizes to any cited corridor/district table stored in a `Rulebook`'s
//! `special-paving-corridors` entry (San Francisco's Market Street, Lombard St
//! 1000-block brick roadway, Jackson Square brick/granite alleys, downtown
//! shared alleys, Chinatown & cable-car granite curb corridors, or any other
//! city's rulebook worldwide) and resolves every run through the planet-ready
//! 3-tier cascade (`eo_streetscape::paving_material::resolve`).
//!
//! Every extent is resolved on the drawn plan, never from hardcoded coordinates:
//! where each cross street meets the street is the mean of the cross street's
//! vertices lying nearest to the street's centre lines.

use crate::StreetWorld;
use crate::city::StreetCity;
use crate::plan::P2;
use anyhow::{Result, anyhow};
use eo_data::CaStandards;
use eo_data::standards::Rulebook;
use eo_streetscape::ingest::SourceWay;
use eo_streetscape::paving_material::{ResolveContext, StreetRole, resolve};
use eo_streetscape::stable_id;

pub use eo_streetscape::paving_material::{
    BlockSlabVariation, CurbMaterial, OverlayRule, PavingMaterial, PavingOverlay,
    REAL_PAVING_PACKED_BIT, ResolutionTier, ResolvedPaving, pack_material_id, unpack_material_id,
};

/// The standards-table entry giving Market Street's bounding cross streets and brick paving.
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

/// Build a pure-data Tier 2 `PavingOverlay` for `city` from any jurisdiction's
/// `Rulebook` (`special-paving-corridors`), resolving every bounding cross-street
/// pair directly on the city plan with zero hardcoded coordinates.
pub fn build_city_overlay(city: &StreetCity, rb: &Rulebook) -> Result<PavingOverlay> {
    PavingOverlay::from_rulebook(rb, |street, cross| meets(city, street, cross))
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

    /// Resolve per-run real-life carriageway, sidewalk, and curb paving across the
    /// whole street plan using the worldwide 3-tier cascade (`Tier 1 OSM -> Tier 2
    /// cited regional overlay -> Tier 3 Rulebook palette + per-block slab variation`).
    pub fn plan_special_paving(&self, rb: &Rulebook) -> Result<Vec<ResolvedPaving>> {
        let overlay = build_city_overlay(&self.city, rb)?;
        let mut out = Vec::with_capacity(self.plan.entries.len());
        for (ei, e) in self.plan.entries.iter().enumerate() {
            let seg = &self.city.segments[e.road];
            let mid = e.frame((e.s0() + e.s1()) / 2.0, false);
            let mut way = SourceWay::simple(&seg.id, &seg.street_name, &seg.highway, vec![[mid.x, mid.z]]);
            way.surface = crate::profiles::get(seg).and_then(|p| p.surface.clone());
            let role = if e.structure_leg.is_some() {
                Some(StreetRole::Highway)
            } else {
                None
            };
            let block_key = format!("{}:{ei}", seg.street_id.as_deref().unwrap_or(&seg.id));
            let resolved = resolve(&ResolveContext {
                way: &way,
                role_override: role,
                block_id: stable_id("street-block", &block_key),
                overlay: if e.structure_leg.is_some() { None } else { Some(&overlay) },
                rulebook: rb,
            })?;
            out.push(resolved);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sf_cited_corridor_overlay_resolves_real_districts_and_falls_back_cleanly() {
        let city = StreetCity::load().expect("bundled SF StreetCity");
        let rb = Rulebook::bundled("us-ca-sf").expect("bundled SF rulebook");
        let overlay = build_city_overlay(&city, &rb).expect("SF corridor overlay");
        assert!(overlay.rules.len() >= 10, "expected >= 10 resolved SF corridor rules, got {}", overlay.rules.len());

        let resolve_street = |name: &str, mid: P2, highway: &str| {
            let way = SourceWay::simple("t", name, highway, vec![mid]);
            resolve(&ResolveContext {
                way: &way,
                role_override: None,
                block_id: stable_id("block", name),
                overlay: Some(&overlay),
                rulebook: &rb,
            })
            .unwrap()
        };

        // Market Street between Embarcadero and Octavia -> brick herringbone + granite curb
        let emb = meets(&city, "Market Street", "The Embarcadero").unwrap();
        let oct = meets(&city, "Market Street", "Octavia Boulevard").unwrap();
        let mkt_mid = [0.5 * (emb[0] + oct[0]), 0.5 * (emb[1] + oct[1])];
        let mkt = resolve_street("Market Street", mkt_mid, "primary");
        assert_eq!(mkt.sidewalk, PavingMaterial::BrickHerringbone);
        assert_eq!(mkt.curb, CurbMaterial::GraniteCurb);
        assert_eq!(mkt.sidewalk_tier, ResolutionTier::RegionalOverlay);

        // Lombard Street 1000-block (between Hyde & Leavenworth) -> brick herringbone carriageway
        let hyde = meets(&city, "Lombard Street", "Hyde Street").unwrap();
        let leav = meets(&city, "Lombard Street", "Leavenworth Street").unwrap();
        let lomb_mid = [0.5 * (hyde[0] + leav[0]), 0.5 * (hyde[1] + leav[1])];
        let lomb = resolve_street("Lombard Street", lomb_mid, "residential");
        assert_eq!(lomb.carriageway, PavingMaterial::BrickHerringbone);
        assert_eq!(lomb.carriageway_tier, ResolutionTier::RegionalOverlay);
        assert_eq!(lomb.curb, CurbMaterial::GraniteCurb);

        // Lombard Street well west of Hyde -> regular asphalt carriageway + broom concrete walk
        let lomb_west = resolve_street("Lombard Street", [hyde[0] - 800.0, hyde[1]], "primary");
        assert_eq!(lomb_west.carriageway, PavingMaterial::AsphaltWorn);
        assert_eq!(lomb_west.carriageway_tier, ResolutionTier::RulebookDefault);

        // Jackson Square historic alleys (whole-street match)
        let hotaling = resolve_street("Hotaling Place", [0.0, 0.0], "service");
        assert_eq!(hotaling.carriageway, PavingMaterial::BrickRunningBond);
        assert_eq!(hotaling.curb, CurbMaterial::GraniteCurb);

        let gold = resolve_street("Gold Street", [0.0, 0.0], "service");
        assert_eq!(gold.carriageway, PavingMaterial::GraniteSett);
        assert_eq!(gold.curb, CurbMaterial::GraniteCurb);

        // Typical residential street outside cited corridors -> Tier 3 Rulebook defaults
        let res = resolve_street("42nd Avenue", [0.0, 0.0], "residential");
        assert_eq!(res.carriageway, PavingMaterial::AsphaltWorn);
        assert_eq!(res.sidewalk, PavingMaterial::ConcreteBroom);
        assert_eq!(res.curb, CurbMaterial::ConcreteCurb);
        assert_eq!(res.sidewalk_tier, ResolutionTier::RulebookDefault);
    }
}
