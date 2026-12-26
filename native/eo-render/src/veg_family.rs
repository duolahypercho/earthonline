//! The vegetation families (VEGETATION-PLAN V0, step S1 of the bench lane): which
//! family every props render model belongs to, or that it is not a plant, and the
//! layers drawn outside the props library.
//!
//! The props library holds street furniture, signs, boats, birds and plants in one id
//! space (`props_lib2.rs`, `vegetation_models.rs`). Nothing in the frame tells them
//! apart: their material flags are not consistent (a palm has no `P_LEAF`, a planter's
//! shrub does). This table is the definition, so per-family counters (step S2) and a
//! forced plant level (step S6) read one answer. It covers every id from 0 to the last
//! arbor model, each in exactly one row, and each row says what it holds.
//!
//! The families follow what the plan costs and judges separately: street trees and
//! palms (the DataSF inventory), park trees and palms (the landscape's own planting),
//! yard trees, shrubs, the park's bank plants (fern and wetland edge), meadow
//! grassland and herbs, flowers, the street's planting, turf and lawn meshes, and the
//! forest floor. Four more families are drawn outside the props library: the lawn
//! blades, the mown sward, the far trees' cards and their impostors.
//!
//! Nothing here changes what is drawn. `tests/veg_family.rs` cooks the library as the
//! play look holds it and checks every cooked model against this table.

use crate::props_lib2::arbor_models::{ARBOR_BASE, ARBOR_MODELS};
use crate::props_lib2::ground_plant_models::GROUND_PLANT_BASE;
use crate::props_lib2::vegetation_models as vm;
use crate::props_lib2::{
    BEDDING_BASE, BOAT_BASE, CHAIN_LINK_BASE, CUT_TURF, EMBARCADERO_TREE_GRATE, FERRY_BAY_PATIO, FERRY_BISTRO_SET,
    FERRY_BRONZE_PLAQUE, FERRY_CAFE_PATIO, FERRY_DEPARTURES_SIGN, FERRY_GOURMET_COUNTER, FERRY_GREAT_SEAL,
    FERRY_MARKET_STALL, GRANT_LAMP, HUMMINGBIRD, LAMP_EMBARCADERO, MALLARD_BASE, MONKEYFLOWER_BASE, OH_BASE,
    RECOLOGY_CART_CLUSTER, SF_AWSS_HYDRANT, SF_BIGBELLY_BIN, SF_CAFE_PARKLET, SF_GAMEWELL_BOX, SF_KIOSK_JCDECAUX,
    SIGN_MODEL_BASE, SIGNAL_LAMP_BASE, SIGNAL_POLE_BASE, SWITCHBACK_PLANT_BASE, TEA_TREE_BASE, TREE_BASE,
    VERGE_LIFE_BASE, WALL_METER_RECESSED, WORN_TURF_BASE, YARD_BACK_BASE, YARD_FENCE, YARD_ITEM_BASE,
};
use eo_landmarks::flora;
use eo_landmarks::park_verge_life::Form;
use eo_landmarks::vegetation as veg;

/// Every plant of a cooked library by name and size, and the planters.
pub mod catalog;

/// A vegetation family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum VegFamily {
    /// The DataSF street trees: the ez species (`TREE_BASE + species`), the card tree
    /// (`Model::Tree`) and the arbor trees (`ARBOR_BASE + slot`, `--arbor`).
    StreetTree,
    /// The street palms (`Model::Palm`, `palm-v1.glb`).
    StreetPalm,
    /// Trees the landscape plants: the coastal species, the forked grove trees and the
    /// broadleaf park specimens (plum, weeping eucalyptus).
    ParkTree,
    /// The park specimens' palms (fan palms, the Canary Island date palm).
    ParkPalm,
    /// The rear yards' trees (`--yard-detail`).
    YardTree,
    /// Shrubs: coastal and garden shrubs, the meadow's scrub mounds, the specimen hedge
    /// and flax, the trackside tea-tree hedge and the switchback terraces' hedges and bushes.
    Shrub,
    /// Golden Gate Park's bank plants: cattail, willow, sword fern, rush.
    BankPlant,
    /// Grassland and herbs: wild grass bunches and tufts, the meadow passes' patches
    /// (sward, oats, fescue, clover, ice plant, thatch, bare ground, seed stalks,
    /// buckwheat, bluff herbs, mustard, blooms, the city's annual grass).
    Meadow,
    /// Wildflower clumps, the Conservatory's bedding annuals and the seep monkeyflower.
    Flowers,
    /// The street's ground plants (`eo_props::ground_plants`): tree-basin plants, kerb
    /// strips, crack weeds and wall ivy.
    StreetPlanting,
    /// Turf and lawn meshes: the yards' lawn patch, cut and worn turf, the verge's grass,
    /// daisies, plantains, clover and sward patches.
    Turf,
    /// The woods' floor: woodland ivy, fallen logs, leaf litter, mossy root flares.
    ForestFloor,
    /// (drawn outside the props library) the near lawn's blades, `lawn_blades.rs`.
    LawnBlades,
    /// (drawn outside the props library) the mown sward, `lawn_blades_sward.rs` (`--turf-sward`).
    TurfSward,
    /// (drawn outside the props library) the far trees' cards, `hlod_trees.rs`.
    FarTreeCard,
    /// (drawn outside the props library) the far trees' octahedral impostors,
    /// `tree_impostors.rs` (`--tree-impostors`).
    TreeImpostor,
}

impl VegFamily {
    pub const ALL: [VegFamily; 16] = [
        Self::StreetTree,
        Self::StreetPalm,
        Self::ParkTree,
        Self::ParkPalm,
        Self::YardTree,
        Self::Shrub,
        Self::BankPlant,
        Self::Meadow,
        Self::Flowers,
        Self::StreetPlanting,
        Self::Turf,
        Self::ForestFloor,
        Self::LawnBlades,
        Self::TurfSward,
        Self::FarTreeCard,
        Self::TreeImpostor,
    ];

    /// Its name in bench reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::StreetTree => "street_tree",
            Self::StreetPalm => "street_palm",
            Self::ParkTree => "park_tree",
            Self::ParkPalm => "park_palm",
            Self::YardTree => "yard_tree",
            Self::Shrub => "shrub",
            Self::BankPlant => "bank_plant",
            Self::Meadow => "meadow",
            Self::Flowers => "flowers",
            Self::StreetPlanting => "street_planting",
            Self::Turf => "turf",
            Self::ForestFloor => "forest_floor",
            Self::LawnBlades => "lawn_blades",
            Self::TurfSward => "turf_sward",
            Self::FarTreeCard => "far_tree_card",
            Self::TreeImpostor => "tree_impostor",
        }
    }

    /// Whether its plants are props render models (the table's rows); the others are
    /// drawn by their own passes (`OWN_PASS`).
    pub fn is_props(self) -> bool {
        !OWN_PASS.iter().any(|(f, _)| *f == self)
    }

    /// Whether it is a tree or a palm (it hands over to the far cards and impostors).
    pub fn is_tree(self) -> bool {
        matches!(self, Self::StreetTree | Self::StreetPalm | Self::ParkTree | Self::ParkPalm | Self::YardTree)
    }
}

/// The families drawn by their own passes, and the module that draws each.
pub const OWN_PASS: [(VegFamily, &str); 4] = [
    (VegFamily::LawnBlades, "eo_render::lawn_blades"),
    (VegFamily::TurfSward, "eo_render::lawn_blades_sward"),
    (VegFamily::FarTreeCard, "eo_render::hlod_trees"),
    (VegFamily::TreeImpostor, "eo_render::tree_impostors"),
];

/// A run of render models `first..end`: their family (None: not a plant) and what they are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    pub first: u32,
    pub end: u32,
    pub family: Option<VegFamily>,
    pub what: &'static str,
}

const fn row(first: u32, end: u32, family: Option<VegFamily>, what: &'static str) -> Row {
    Row { first, end, family, what }
}

const fn one(id: u32, family: Option<VegFamily>, what: &'static str) -> Row {
    Row { first: id, end: id + 1, family, what }
}

use VegFamily::*;

const fn mdw(k: u8) -> u32 {
    vm::V_MEADOW + k as u32
}

const fn spec(k: u8) -> u32 {
    vm::V_SPECIMEN + k as u32
}

const fn verge(f: Form) -> u32 {
    VERGE_LIFE_BASE + f as u32
}

const fn base(m: eo_props::Model) -> u32 {
    m as u32
}

/// The last render model the table covers (exclusive): past the arbor trees.
pub const MODEL_END: u32 = ARBOR_BASE + ARBOR_MODELS;

/// Every render model id `0..MODEL_END`, in order, each in exactly one row.
pub const ROWS: &[Row] = &[
    // the base models (`eo_props::Model`, render ids 0..TREE_BASE)
    row(0, base(eo_props::Model::Tree), None, "signal poles, mast arms, signal and pedestrian heads, sign posts and plates"),
    one(base(eo_props::Model::Tree), Some(StreetTree), "the card street tree (`Model::Tree`)"),
    one(base(eo_props::Model::Palm), Some(StreetPalm), "the street palm (`Model::Palm`, palm-v1.glb)"),
    row(base(eo_props::Model::TactilePad), base(eo_props::Model::Planter), None, "detectable-warning pads and street furniture"),
    one(base(eo_props::Model::Planter), None, "the street planter box (street furniture; its planting is part of the furniture's mesh)"),
    row(base(eo_props::Model::Bench), base(eo_props::Model::TreeBasin), None, "street furniture, scaffolds, hoardings, signal posts and cabinets"),
    one(base(eo_props::Model::TreeBasin), None, "a street tree's basin panel (`--tree-basins`)"),
    // the street trees by species, then the overhead
    row(TREE_BASE, OH_BASE, Some(StreetTree), "the ez street trees, one model per inventory species (`TREE_BASE + species`)"),
    row(OH_BASE, vm::VEG_BASE, None, "the overhead: poles, cobra arms, cabinets, corner signs, lanterns, sign variants"),
    // the Golden Gate's vegetation (`vegetation_models.rs`)
    row(vm::V_TREE, vm::V_SHRUB, Some(ParkTree), "the coastal trees (`eo_props::eztree::COASTAL_TREES`)"),
    row(vm::V_SHRUB, vm::V_GRASS, Some(Shrub), "the coastal shrubs (`COASTAL_SHRUBS`)"),
    one(vm::V_GRASS, Some(Meadow), "a tall bunch of wild grass"),
    one(vm::V_TUFT, Some(Meadow), "a short tuft of mown, grazed or dune grass"),
    row(vm::V_FLOWER, vm::V_ROCK, Some(Flowers), "wildflower clumps: yellow, violet"),
    row(vm::V_ROCK, vm::V_MEADOW, None, "rock outcrop blocks"),
    row(mdw(veg::MEADOW_SWARD), mdw(veg::MEADOW_COYOTE), Some(Meadow), "meadow patches: sward, wild oats, fescue, clover, ice plant, thatch"),
    row(mdw(veg::MEADOW_COYOTE), mdw(veg::MEADOW_BARE), Some(Shrub), "the meadow's scrub mounds: coyote brush, sagebrush, bush lupine"),
    one(mdw(veg::MEADOW_BARE), Some(Meadow), "bare eroded soil with sparse tufts of grass"),
    row(mdw(flora::MEADOW_POISON_OAK), mdw(flora::MEADOW_SEED_STALKS), Some(Shrub), "the flora pass's scrub: poison oak, sticky monkeyflower, coffeeberry, toyon"),
    row(mdw(flora::MEADOW_SEED_STALKS), vm::V_GARDEN, Some(Meadow), "the flora pass's grassland, bluff and flower types, and the city's annual grass"),
    row(vm::V_GARDEN, vm::V_GARDEN_TREE, Some(Shrub), "the rear yards' garden shrubs (`GARDEN_SHRUBS`)"),
    row(vm::V_GARDEN_TREE, vm::V_LAWN, Some(YardTree), "the rear yards' trees (`GARDEN_TREES`)"),
    one(vm::V_LAWN, Some(Turf), "the rear yards' mown lawn patch"),
    row(vm::V_BANK, vm::V_SPECIMEN, Some(BankPlant), "Golden Gate Park's bank plants: cattail, willow, sword fern, rush"),
    row(spec(veg::PARK_FAN_PALM_STOUT), spec(veg::PARK_BLOSSOM_TREE), Some(ParkPalm), "park specimens: fan palm A, the Dolores fan palm, the Canary Island date palm"),
    one(spec(veg::PARK_BLOSSOM_TREE), Some(ParkTree), "park specimen: the blossoming plum"),
    row(spec(veg::PARK_SHRUB_HEDGE), spec(veg::PARK_FAN_PALM_STOUT_B), Some(Shrub), "park specimens: the clipped hedge shrub, the flax and agave"),
    row(spec(veg::PARK_FAN_PALM_STOUT_B), spec(veg::PARK_EUCALYPTUS_WEEPING), Some(ParkPalm), "park specimens: fan palm B, the mid-park fan palm"),
    one(spec(veg::PARK_EUCALYPTUS_WEEPING), Some(ParkTree), "park specimen: the weeping eucalyptus"),
    one(spec(veg::PARK_FAN_PALM_STOUT_C), Some(ParkPalm), "park specimen: fan palm C"),
    row(vm::V_FORK, BOAT_BASE, Some(ParkTree), "the forked park grove trees"),
    // past the vegetation
    row(BOAT_BASE, SIGN_MODEL_BASE, None, "the moored boats"),
    row(SIGN_MODEL_BASE, SIGNAL_POLE_BASE, None, "the SFMTA sign plates' models"),
    row(SIGNAL_POLE_BASE, SIGNAL_LAMP_BASE, None, "the signal poles' models"),
    row(SIGNAL_LAMP_BASE, WALL_METER_RECESSED, None, "the street lights on the mast poles"),
    one(WALL_METER_RECESSED, None, "the recessed wall meter"),
    one(LAMP_EMBARCADERO, None, "the Embarcadero streetlamp"),
    one(FERRY_CAFE_PATIO, None, "the Ferry Building cafe patio"),
    one(EMBARCADERO_TREE_GRATE, None, "the Embarcadero tree grate"),
    one(RECOLOGY_CART_CLUSTER, None, "the SF residential Recology 3-bin wheeled cart cluster"),
    one(SF_GAMEWELL_BOX, None, "the SF red cast-iron Gamewell fire-alarm call box"),
    one(SF_KIOSK_JCDECAUX, None, "the SF hunter-green domed JCDecaux street kiosk"),
    one(SF_CAFE_PARKLET, None, "the SF Shared Spaces redwood cafe parklet"),
    one(SF_AWSS_HYDRANT, None, "the SF high-pressure white AWSS fire hydrant"),
    one(SF_BIGBELLY_BIN, None, "the SF Bigbelly solar compactor trash/recycling duo"),
    one(YARD_FENCE, None, "the rear-yard fence"),
    row(YARD_ITEM_BASE, YARD_BACK_BASE, None, "the rear yards' objects: carts, patio sets, grills, pots, raised beds, sheds"),
    row(YARD_BACK_BASE, GROUND_PLANT_BASE, None, "the backs of the yards' houses"),
    row(GROUND_PLANT_BASE, BEDDING_BASE, Some(StreetPlanting), "the street's ground plants (`ground_plant_models`)"),
    row(BEDDING_BASE, HUMMINGBIRD, Some(Flowers), "the Conservatory's bedding annuals"),
    one(HUMMINGBIRD, None, "Anna's hummingbird"),
    row(MALLARD_BASE, CUT_TURF, None, "mallards"),
    one(CUT_TURF, Some(Turf), "clipped turf at the bed and cycle-path edges"),
    row(MONKEYFLOWER_BASE, TEA_TREE_BASE, Some(Flowers), "the seep monkeyflower"),
    row(TEA_TREE_BASE, WORN_TURF_BASE, Some(Shrub), "the trackside tea-tree hedge"),
    row(WORN_TURF_BASE, VERGE_LIFE_BASE, Some(Turf), "worn turf"),
    // the park verge's life (`eo_landmarks::park_verge_life::FORMS` order)
    row(verge(Form::BentGrass), verge(Form::Paper), Some(Turf), "the verge's grass tussocks, daisies, plantains, clover"),
    row(verge(Form::Paper), verge(Form::LawnSward), None, "the verge's paper scraps and cups"),
    one(verge(Form::LawnSward), Some(Turf), "the verge's 3D lawn sward patches"),
    row(verge(Form::WoodlandIvy), verge(Form::Cock), Some(ForestFloor), "woodland ivy, fallen logs, leaf and bark litter, mossy root flares"),
    row(verge(Form::Cock), CHAIN_LINK_BASE, None, "Brewer's blackbirds, the park's benches, lampposts and bollards"),
    row(CHAIN_LINK_BASE, SWITCHBACK_PLANT_BASE, None, "the chain-link fence"),
    row(SWITCHBACK_PLANT_BASE, GRANT_LAMP, Some(Shrub), "the switchback terraces' hedges, hydrangeas and hillside shrubs"),
    one(GRANT_LAMP, None, "Grant Avenue historic column light"),
    one(FERRY_GREAT_SEAL, None, "the Ferry Building 2F Great Seal marble mosaic medallion"),
    one(FERRY_MARKET_STALL, None, "the Ferry Building 1F artisan marketplace stall"),
    one(FERRY_DEPARTURES_SIGN, None, "the Ferry Building Central Crossing overhead departures signboard"),
    one(FERRY_BAY_PATIO, None, "the Ferry Building bayfront East Pier waterfront dining pergola patio"),
    one(FERRY_BRONZE_PLAQUE, None, "the Ferry Building 1898 historic cast-bronze landmark plaque"),
    one(FERRY_GOURMET_COUNTER, None, "the Ferry Building 1F honey-oak and Carrara marble gourmet bakery and espresso counter"),
    one(FERRY_BISTRO_SET, None, "the Ferry Building 1F Parisian woven-rattan bistro dining set and A-frame chalkboard"),
    row(ARBOR_BASE, MODEL_END, Some(StreetTree), "the arbor street trees (`--arbor`)"),
];

/// The row holding render model `model`; None past `MODEL_END`.
pub fn row_of(model: u32) -> Option<&'static Row> {
    let i = ROWS.partition_point(|r| r.end <= model);
    ROWS.get(i).filter(|r| r.first <= model)
}

/// The family of render model `model`: None for a model that is not a plant (or past `MODEL_END`).
pub fn family_of(model: u32) -> Option<VegFamily> {
    row_of(model).and_then(|r| r.family)
}

/// Whether render model `model` is a plant.
pub fn is_vegetation(model: u32) -> bool {
    family_of(model).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::props_lib2::RENDER_MODEL_COUNT;

    #[test]
    fn rows_cover_every_model_once_in_order() {
        assert_eq!(ROWS[0].first, 0);
        for w in ROWS.windows(2) {
            assert_eq!(w[0].end, w[1].first, "a gap or an overlap between {:?} and {:?}", w[0].what, w[1].what);
        }
        for r in ROWS {
            assert!(r.first < r.end, "an empty row: {:?}", r.what);
            assert!(!r.what.is_empty());
            if let Some(f) = r.family {
                assert!(f.is_props(), "{:?} is drawn by its own pass, not as props models", f);
            }
        }
        assert_eq!(ROWS.last().unwrap().end, MODEL_END);
        assert_eq!(RENDER_MODEL_COUNT as u32, ARBOR_BASE, "the arbor trees follow the library's last static slot");
        for m in 0..MODEL_END {
            let n = ROWS.iter().filter(|r| (r.first..r.end).contains(&m)).count();
            assert_eq!(n, 1, "model {m} is in {n} rows");
            assert_eq!(row_of(m).map(|r| (r.first, r.end)), ROWS.iter().find(|r| (r.first..r.end).contains(&m)).map(|r| (r.first, r.end)));
        }
        assert_eq!(row_of(MODEL_END), None);
        assert_eq!(family_of(u32::MAX), None);
    }

    #[test]
    fn families_have_their_models() {
        assert_eq!(family_of(eo_props::Model::Tree as u32), Some(StreetTree));
        assert_eq!(family_of(eo_props::Model::Palm as u32), Some(StreetPalm));
        assert_eq!(family_of(TREE_BASE), Some(StreetTree));
        assert_eq!(family_of(OH_BASE - 1), Some(StreetTree));
        assert_eq!(family_of(ARBOR_BASE), Some(StreetTree));
        assert_eq!(family_of(MODEL_END - 1), Some(StreetTree));
        for m in [eo_props::Model::SignalPole, eo_props::Model::Hydrant, eo_props::Model::Bench, eo_props::Model::TreeBasin, eo_props::Model::SignalCabinet] {
            assert_eq!(family_of(m as u32), None, "{m:?}");
        }
        for m in [
            vm::V_ROCK, vm::V_ROCK + vm::V_ROCKS - 1, HUMMINGBIRD, MALLARD_BASE, MALLARD_BASE + 1, YARD_FENCE, YARD_ITEM_BASE, BOAT_BASE,
            CHAIN_LINK_BASE, GRANT_LAMP, FERRY_GREAT_SEAL, FERRY_MARKET_STALL, FERRY_DEPARTURES_SIGN, FERRY_BAY_PATIO,
            FERRY_BRONZE_PLAQUE, FERRY_GOURMET_COUNTER, FERRY_BISTRO_SET,
        ] {
            assert_eq!(family_of(m), None, "model {m}");
        }
        assert_eq!(family_of(vm::V_TREE), Some(ParkTree));
        assert_eq!(family_of(vm::V_FORK + vm::V_FORKS - 1), Some(ParkTree));
        assert_eq!(family_of(vm::V_LAWN), Some(Turf));
        assert_eq!(family_of(vm::V_BANK + 2), Some(BankPlant), "the sword fern");
        assert_eq!(family_of(GROUND_PLANT_BASE), Some(StreetPlanting));
        assert_eq!(family_of(CUT_TURF), Some(Turf));
        // every family drawn as props models has a model
        for f in VegFamily::ALL.iter().filter(|f| f.is_props()) {
            assert!((0..MODEL_END).any(|m| family_of(m) == Some(*f)), "{f:?} has no model");
        }
        let names: std::collections::HashSet<_> = VegFamily::ALL.iter().map(|f| f.name()).collect();
        assert_eq!(names.len(), VegFamily::ALL.len(), "the names are distinct");
    }

    #[test]
    fn the_meadow_types_follow_the_flora_shrub_rule() {
        assert_eq!(vm::V_MEADOWS, veg::MEADOW_TYPES as u32);
        for k in 0..veg::MEADOW_TYPES {
            let want = if flora::is_shrub(k) { Shrub } else { Meadow };
            assert_eq!(family_of(mdw(k)), Some(want), "meadow type {k}");
        }
    }

    #[test]
    fn the_specimens_palms_are_the_shade_fix_palms() {
        for k in 0..veg::PARK_SPECIMENS {
            let id = spec(k);
            let palm = family_of(id) == Some(ParkPalm);
            assert_eq!(palm, crate::shade_fix::is_specimen_palm(id), "specimen {k}");
        }
    }

    #[test]
    fn the_verge_forms_follow_their_plant_rule() {
        use eo_landmarks::park_verge_life::FORMS;
        for (i, f) in FORMS.iter().enumerate() {
            assert_eq!(*f as usize, i, "FORMS is in declaration order");
            assert_eq!(is_vegetation(verge(*f)), f.is_plant() || matches!(f, Form::FallenLog | Form::LeafLitter | Form::MossyRoots), "{f:?}");
        }
    }

    #[test]
    fn every_traced_tree_is_a_tree() {
        for m in 0..MODEL_END {
            if crate::props_lib::is_rt_tree_model(m) {
                assert!(family_of(m).is_some_and(|f| f.is_tree() || f == Shrub), "model {m} is traced as a tree but is {:?}", row_of(m).map(|r| r.what));
            }
        }
    }
}
