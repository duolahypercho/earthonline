//! PR1 of the Earth engine plan: the props inventory against the survey.
//!
//! For every prop model, two questions are answered from the code that places
//! and draws it, not from a description:
//!
//! - **Where its positions come from** ([`PositionSource`]): a city record (a
//!   survey the placing code reads), a rule from a standard (a sourced
//!   spacing or offset), a rule with no recorded source (the weighted walk of
//!   the lost JS exporter, or hand-authored stations), or a mix. For the
//!   furniture walk the split is counted per item from [`furniture::Phase`]
//!   and `Item::surveyed`, so a kind that is partly surveyed and partly
//!   rule-placed shows both numbers.
//! - **What draws it** ([`DrawnAs`]): a model file with a provenance row, a
//!   Blender model, geometry built in code from a standard's dimensions, or a
//!   stand-in built in code from boxes and primitives whose sizes and parts
//!   have no measured reference (`props_lib2.rs`, "buildCatalogueGeometry").
//!
//! A **stand-in** is either: an instance drawn by a [`DrawnAs::CodePrimitives`]
//! or [`DrawnAs::GreyProxy`] model, or an instance placed by a rule with no
//! source. Both counts are reported; the plan's proof is that they only fall.
//!
//! `examples/prop_inventory.rs` plans the whole city and writes the table;
//! eo-app `--prop-inventory` puts the resident counts of each capture into
//! its shot record.
//!
//! [`furniture::Phase`]: crate::furniture::Phase

use crate::Model;
use std::sync::atomic::{AtomicBool, Ordering};

static CAPTURE: AtomicBool = AtomicBool::new(false);

/// (eo-app `--prop-inventory`, off by default) each capture's shot record carries the resident
/// props by model with their rows and the stand-in counts. Reporting only: nothing drawn changes.
pub fn set_capture_inventory(on: bool) {
    CAPTURE.store(on, Ordering::Relaxed);
}

pub fn capture_inventory() -> bool {
    CAPTURE.load(Ordering::Relaxed)
}

/// The shot record's `prop_inventory`: per resident model its count, row and stand-in flag, and
/// the totals (`resident`: `PropsRuntime::resident_counts`, keyed by `{model:?}`; other keys,
/// the runtime's extras, are passed through as not inventoried).
pub fn resident_json<'a>(resident: impl IntoIterator<Item = (&'a String, &'a usize)>) -> serde_json::Value {
    let names: std::collections::HashMap<String, Model> = all_models().into_iter().map(|m| (format!("{m:?}"), m)).collect();
    let mut models = serde_json::Map::new();
    let mut other = serde_json::Map::new();
    let (mut total, mut stand, mut unsourced) = (0usize, 0usize, 0usize);
    let mut sorted: Vec<(&String, &usize)> = resident.into_iter().collect();
    sorted.sort();
    for (k, &n) in sorted {
        match names.get(k) {
            Some(&m) => {
                let r = row(m);
                total += n;
                if r.drawn.is_stand_in() {
                    stand += n;
                }
                if matches!(r.position, PositionSource::UnsourcedRule(_)) {
                    unsourced += n;
                }
                models.insert(k.clone(), serde_json::json!({ "resident": n, "drawn_as": r.drawn.label(), "positions_from": r.position.label(), "model_stand_in": r.drawn.is_stand_in() }));
            }
            None => {
                other.insert(k.clone(), serde_json::json!(n));
            }
        }
    }
    serde_json::json!({
        "resident_instances": total,
        "model_stand_in_instances": stand,
        "unsourced_position_model_instances": unsourced,
        "models": models,
        "not_inventoried": other,
        // (`--ped-posts-from-signals`) the walk's boxed pedestrian posts held back from drawing so far.
        "ped_posts_from_signals": crate::furniture::ped_posts_from_signals(),
        "walk_ped_posts_held": crate::furniture::ped_posts_held(),
        // (`--standpipes-from-facades`) the walk's free-standing connections held back so far.
        "standpipes_from_facades": crate::furniture::standpipes_from_facades(),
        "walk_standpipes_held": crate::furniture::standpipes_held(),
    })
}

/// Where a model's positions come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionSource {
    /// A city record the placing code reads (the dataset named).
    Record(&'static str),
    /// A rule whose numbers come from a named standard or record.
    SourcedRule(&'static str),
    /// A rule or authored stations with no recorded source (what it is).
    UnsourcedRule(&'static str),
    /// The furniture walk: per item, a surveyed phase or the unsourced weighted walk
    /// (counted per item from `Item::phase` and `Item::surveyed`).
    FurnitureWalk,
}

/// What draws a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawnAs {
    /// A street-prop GLB of the JS manifest, in its v2 Blender form where one exists
    /// (`public/assets/street-props/street-props-v2.provenance.json`), else v1.
    StreetPropGlb(&'static str),
    /// A hero GLB with its own provenance file (named).
    HeroGlb(&'static str),
    /// Blender models with their own loader (the module named).
    BlenderModels(&'static str),
    /// Generated in code from a species or a standard's dimensions (what it reads).
    CodeFromStandard(&'static str),
    /// A stand-in: boxes and primitives in code with no measured reference (`props_lib2.rs`).
    CodePrimitives,
    /// The 0.3 m grey box (a street-prop GLB missing and no stand-in drawn).
    GreyProxy,
}

impl DrawnAs {
    pub fn is_stand_in(self) -> bool {
        matches!(self, DrawnAs::CodePrimitives | DrawnAs::GreyProxy)
    }

    pub fn label(self) -> String {
        match self {
            DrawnAs::StreetPropGlb(k) => format!("street-prop GLB `{k}`"),
            DrawnAs::HeroGlb(p) => format!("hero GLB ({p})"),
            DrawnAs::BlenderModels(m) => format!("Blender models ({m})"),
            DrawnAs::CodeFromStandard(s) => format!("code from {s}"),
            DrawnAs::CodePrimitives => "STAND-IN: code primitives, no measured reference".into(),
            DrawnAs::GreyProxy => "STAND-IN: grey proxy box".into(),
        }
    }
}

impl PositionSource {
    pub fn label(self) -> String {
        match self {
            PositionSource::Record(r) => format!("record: {r}"),
            PositionSource::SourcedRule(r) => format!("rule from a source: {r}"),
            PositionSource::UnsourcedRule(r) => format!("UNSOURCED rule: {r}"),
            PositionSource::FurnitureWalk => "furniture walk (per item below)".into(),
        }
    }
}

/// One model's row.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub model: Model,
    pub position: PositionSource,
    pub drawn: DrawnAs,
}

const EMB: &str = "public/assets/street-props/embarcadero-props-v1.provenance.json";
const VLOG: &str = "public/assets/street-props/sf-vlog-props-v1.provenance.json";

/// The row of one model (every model has one: test `every_model_has_a_row`).
pub fn row(model: Model) -> Row {
    use DrawnAs as D;
    use PositionSource as P;
    let (position, drawn) = match model {
        Model::SignalPole | Model::MastArm => (
            P::SourcedRule("signalised junctions of the street plan (OSM) with the JS SIGNAL_HARDWARE pole search and CA MUTCD 4D view distance"),
            D::BlenderModels("signal_poles.rs, Caltrans RSP ES-7 dimensions"),
        ),
        Model::SignalHead => (P::SourcedRule("one per arriving lane at a signalised junction (signals.rs)"), D::StreetPropGlb("signalHead")),
        Model::PedHead => (P::SourcedRule("one per crossing end at a signalised junction (signals.rs)"), D::StreetPropGlb("pedHead")),
        Model::SignPost | Model::SignPlate => (P::Record("SFMTA sign inventory (sign-atlas-js posts and plates)"), D::BlenderModels("sign_models.rs, SFMTA plates")),
        Model::Tree => (P::FurnitureWalk, D::CodeFromStandard("the ez-tree street forms per species (eztree.rs)")),
        Model::Palm => (P::FurnitureWalk, D::StreetPropGlb("palm")),
        Model::TactilePad => (P::SourcedRule("every kerb ramp of the street plan"), D::CodeFromStandard("DETECTABLE_WARNING_PAD (caMetric)")),
        Model::Hydrant => (P::FurnitureWalk, D::StreetPropGlb("hydrant")),
        Model::ParkingMeter => (P::FurnitureWalk, D::StreetPropGlb("parkingMeter")),
        Model::PayStation => (P::FurnitureWalk, D::StreetPropGlb("payStation")),
        Model::SignPole => (P::FurnitureWalk, D::StreetPropGlb("signPole")),
        Model::Bollard => (P::FurnitureWalk, D::StreetPropGlb("bollard")),
        Model::WasteBin => (P::FurnitureWalk, D::StreetPropGlb("wasteBin")),
        Model::BikeRack => (P::FurnitureWalk, D::StreetPropGlb("bikeRack")),
        Model::NewsBox => (P::FurnitureWalk, D::StreetPropGlb("newsBox")),
        Model::Mailbox => (P::FurnitureWalk, D::StreetPropGlb("mailbox")),
        Model::LampHistoric => (P::FurnitureWalk, D::StreetPropGlb("lampHistoric")),
        Model::LampBanner => (P::FurnitureWalk, D::StreetPropGlb("lampBanner")),
        Model::LampCobra => (P::FurnitureWalk, D::StreetPropGlb("lampCobra")),
        Model::Planter => (P::FurnitureWalk, D::CodePrimitives),
        Model::Bench => (P::FurnitureWalk, D::StreetPropGlb("bench")),
        Model::TransitShelter => (P::FurnitureWalk, D::StreetPropGlb("transitShelter")),
        Model::BusStopFlag => (P::FurnitureWalk, D::StreetPropGlb("busStopFlag")),
        Model::Standpipe => (P::FurnitureWalk, D::CodePrimitives),
        Model::WallMeter => (
            P::UnsourcedRule("alley and residential side-wall seats (wall_meter.rs), no utility record"),
            D::BlenderModels("wall_meter.rs, wallMeter-v1.glb and wallMeterRecessed-v1.glb"),
        ),
        Model::CafeSet => (P::FurnitureWalk, D::StreetPropGlb("cafeSet")),
        Model::SandwichBoard => (P::FurnitureWalk, D::StreetPropGlb("sandwichBoard")),
        Model::UtilityBox => (P::FurnitureWalk, D::StreetPropGlb("utilityBox")),
        Model::Scaffold => (P::FurnitureWalk, D::CodePrimitives),
        Model::Barricade => (P::FurnitureWalk, D::CodePrimitives),
        Model::PosterHoarding => (P::FurnitureWalk, D::CodePrimitives),
        Model::PedSignalPost => (P::FurnitureWalk, D::CodePrimitives),
        Model::SignalCabinet => (P::FurnitureWalk, D::CodePrimitives),
        Model::TreeBasin => (P::SourcedRule("one per placed street tree (basins.rs), pit size from furniture-js options.pitSize"), D::CodeFromStandard("a flat basin panel (basins.rs)")),
        Model::LampEmbarcadero => (P::UnsourcedRule("hand-authored stations along the Ferry Building axis (embarcadero_props.rs PROMENADE_LAMP_U_SURVEYED), no survey record"), D::HeroGlb(EMB)),
        Model::FerryCafePatio => (P::UnsourcedRule("hand-authored bays (embarcadero_props.rs CAFE_BAY_U_SURVEYED), no survey record"), D::HeroGlb(EMB)),
        Model::EmbarcaderoTreeGrate => (P::UnsourcedRule("hand-authored stations (embarcadero_props.rs PROMENADE_TREE_U_SURVEYED), no DataSF tree record"), D::HeroGlb(EMB)),
        Model::RecologyCartCluster => (P::SourcedRule("citywide residential frontage/curb edges clear of garage cuts & CaStandards throughway (vlog_street_props.rs)"), D::HeroGlb(VLOG)),
        Model::SfGamewellBox => (P::SourcedRule("citywide SF street corners clear of kerb ramps & CaStandards throughway (vlog_street_props.rs)"), D::HeroGlb(VLOG)),
        Model::SfKioskJCDecaux => (P::SourcedRule("wide SF downtown/transit commercial corners clear of subway pits & CaStandards throughway (vlog_street_props.rs)"), D::HeroGlb(VLOG)),
        Model::SfCafeParklet => (P::SourcedRule("SF commercial retail corridors on wide sidewalks or non-bike-lane parking bays (vlog_street_props.rs)"), D::HeroGlb(VLOG)),
        Model::SfAwssHydrant => (P::SourcedRule("SF surveyed hydrants & corner spacing with CaStandards clearances (vlog_street_props.rs)"), D::HeroGlb(VLOG)),
        Model::SfBigbellyBin => (P::SourcedRule("SF commercial corners & Muni stop flanks clear of CaStandards throughway (vlog_street_props.rs)"), D::HeroGlb(VLOG)),
    };
    Row { model, position, drawn }
}

/// Every model, in discriminant order.
pub fn all_models() -> Vec<Model> {
    (0..crate::MODEL_COUNT as u32).filter_map(model_from_index).collect()
}

/// The model of a discriminant (None past the last).
pub fn model_from_index(i: u32) -> Option<Model> {
    use Model::*;
    const ALL: [Model; crate::MODEL_COUNT] = [
        SignalPole, MastArm, SignalHead, PedHead, SignPost, SignPlate, Tree, Palm, TactilePad, Hydrant, ParkingMeter, PayStation, SignPole, Bollard, WasteBin, BikeRack, NewsBox, Mailbox, LampHistoric, LampBanner, LampCobra, Planter, Bench, TransitShelter, BusStopFlag, Standpipe, WallMeter, CafeSet, SandwichBoard, UtilityBox, Scaffold, Barricade, PosterHoarding, PedSignalPost, SignalCabinet, TreeBasin, LampEmbarcadero, FerryCafePatio, EmbarcaderoTreeGrate, RecologyCartCluster, SfGamewellBox, SfKioskJCDecaux, SfCafeParklet, SfAwssHydrant, SfBigbellyBin,
    ];
    ALL.get(i as usize).copied()
}

/// Does a model's instance count as a model stand-in (drawn from primitives or a proxy)?
pub fn is_model_stand_in(model: Model) -> bool {
    row(model).drawn.is_stand_in()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_model_has_a_row() {
        let all = all_models();
        assert_eq!(all.len(), crate::MODEL_COUNT);
        for (i, m) in all.iter().enumerate() {
            assert_eq!(*m as usize, i, "{m:?} out of order");
            let r = row(*m);
            assert_eq!(r.model, *m);
        }
    }

    #[test]
    fn stand_in_kinds_are_listed() {
        let stand: Vec<Model> = all_models().into_iter().filter(|m| is_model_stand_in(*m)).collect();
        // the plan's proof: this list only shrinks (PR1). A model taken off it needs its real model.
        assert!(stand.len() <= 7, "{stand:?}");
    }
}
