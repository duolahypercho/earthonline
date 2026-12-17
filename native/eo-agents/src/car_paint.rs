//! (`--car-paint-master`; CM4 of Docs/CAR-MATERIALS-PLAN.md) The paint's records,
//! `eo-agents/data/car-paint.json` in the material library's shape (eo-assets
//! `material_record`): the layered paint's shader constants (agents_draw.wgsl `AG_CP_*`,
//! set by eo-render car_records through `automotive::records::SHADER_SETS`) and the
//! civilian fleet's colours by their sourced on-street shares.
//!
//! With the switch the moving fleet's paint (`catalog::AgentsJs::pick_paint`) draws the
//! `civilian` set's colours by the record's family shares instead of agents-js.json's
//! weights: the same colours (the paint editor, eo-app agents/paint.rs, and every
//! colour name stay as they are), other odds. The parked cars' colours are cooked with
//! the street (eo-props parking.rs) and keep agents-js.json's weights.

use crate::catalog::Paint;
use anyhow::{Context, Result, ensure};
use eo_assets::material_record::RecordSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// The table, under `native/`.
pub const PATH: &str = "eo-agents/data/car-paint.json";

/// The table as this binary carries it (the shared engine's joins take it with this file).
pub fn text() -> &'static str {
    include_str!("../data/car-paint.json")
}

/// The record of the fleet's colour shares.
pub const SHARES_ID: &str = "car/fleet-colours/on-street";

/// The record's colour families and the civilian palette's colours (agents-js.json
/// `paintSets.civilian`, by name) in each.
pub const FAMILIES: &[(&str, &[&str])] = &[
    ("white", &["white", "pearl-white"]),
    ("black", &["black"]),
    ("grey", &["graphite", "mid-grey", "slate"]),
    ("silver", &["silver", "light-silver"]),
    ("blue", &["navy", "blue"]),
    ("red", &["dark-red", "red"]),
    ("maroon", &["burgundy"]),
    ("brown", &["beige", "brown"]),
    ("green", &["dark-green", "teal"]),
    ("gold", &["champagne"]),
    ("other", &["orange"]),
];

static SHARES_ON: AtomicBool = AtomicBool::new(false);

/// (`--car-paint-master`; off by default) Draw the civilian fleet's colours by the sourced shares.
pub fn set_colour_shares(on: bool) {
    SHARES_ON.store(on, Ordering::Relaxed);
}

pub fn colour_shares() -> bool {
    SHARES_ON.load(Ordering::Relaxed)
}

/// The records, checked.
pub fn records() -> &'static RecordSet {
    static SET: OnceLock<RecordSet> = OnceLock::new();
    SET.get_or_init(|| RecordSet::parse(text()).unwrap_or_else(|e| panic!("car paint records ({PATH}): {e:#}")))
}

/// Each family's share, %, as the record gives it.
pub fn family_shares(set: &RecordSet) -> Result<Vec<(&'static str, f64)>> {
    let r = set.get(SHARES_ID).with_context(|| format!("{PATH}: no {SHARES_ID}"))?;
    let mut out = vec![];
    for (family, _) in FAMILIES {
        out.push((*family, r.param(family)?.value.components()?[0]));
    }
    ensure!(r.params.len() == FAMILIES.len(), "{SHARES_ID}: a family the palette does not name");
    let total: f64 = out.iter().map(|f| f.1).sum();
    ensure!((total - 100.0).abs() < 0.05, "{SHARES_ID}: the shares sum to {total} %, not 100");
    Ok(out)
}

/// The weight of each colour of `list` (the civilian set) drawn by the shares: a family's
/// share split over its colours as their palette weights split it. A colour in no family,
/// or a family with no colour in `list`, is refused.
pub fn share_weights(list: &[Paint]) -> Result<Vec<f64>> {
    let shares = family_shares(records())?;
    let family_of = |name: &str| FAMILIES.iter().position(|(_, names)| names.contains(&name));
    let mut within = vec![0.0f64; FAMILIES.len()];
    for p in list {
        let f = family_of(&p.name).with_context(|| format!("the civilian colour {:?} is in no family ({PATH})", p.name))?;
        within[f] += p.weight.max(0.0);
    }
    for (i, (family, _)) in FAMILIES.iter().enumerate() {
        ensure!(within[i] > 0.0, "the family {family} has no civilian colour");
    }
    Ok(list.iter().map(|p| {
        let f = family_of(&p.name).expect("checked above");
        shares[f].1 * p.weight.max(0.0) / within[f]
    }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::AgentsJs;

    fn civilian() -> Vec<Paint> {
        let js = AgentsJs::load().expect("agents-js.json");
        js.paint_sets.get("civilian").expect("civilian").clone()
    }

    /// The records load, every number has a source, and the shares sum to 100 %.
    #[test]
    fn car_paint_records_load() {
        let set = records();
        set.check().expect("car-paint.json passes the record checks");
        assert_eq!(set.set, "car-paint");
        let shares = family_shares(set).unwrap();
        assert_eq!(shares.len(), FAMILIES.len());
    }

    /// Every civilian colour is in a family, every family has a colour, and the weights
    /// the shares give add up, family by family, to the record's shares.
    #[test]
    fn car_paint_shares_weigh_every_civilian_colour() {
        let list = civilian();
        let w = share_weights(&list).expect("every colour in a family");
        assert_eq!(w.len(), list.len());
        let shares = family_shares(records()).unwrap();
        for (i, (family, names)) in FAMILIES.iter().enumerate() {
            let sum: f64 = list.iter().zip(&w).filter(|(p, _)| names.contains(&p.name.as_str())).map(|(_, w)| w).sum();
            assert!((sum - shares[i].1).abs() < 1e-9, "{family}: {sum} against {}", shares[i].1);
        }
        let grey_scale: f64 = list.iter().zip(&w).filter(|(p, _)| ["white", "black", "grey", "silver"].iter().any(|f| FAMILIES.iter().find(|x| x.0 == *f).unwrap().1.contains(&p.name.as_str()))).map(|(_, w)| w).sum();
        eprintln!("car paint shares: white, black, grey and silver {grey_scale:.1} % (agents-js.json's weights: {:.1} %)", {
            let all: f64 = list.iter().map(|p| p.weight).sum();
            list.iter().filter(|p| ["white", "black", "grey", "silver"].iter().any(|f| FAMILIES.iter().find(|x| x.0 == *f).unwrap().1.contains(&p.name.as_str()))).map(|p| p.weight).sum::<f64>() / all * 100.0
        });
    }
}
