//! Earth Online native: what stands on and beside the street, placed by the
//! browser game's own rules (ported; no GPU here).
//!
//! * `signals`  traffic signal poles, mast arms, vehicle heads and pedestrian
//!              heads at signalised junctions (`planTrafficSignalHeads`,
//!              `planPedestrianCrossings`, `planPedestrianHeads`), with the
//!              junction and bearing each head shows, so the app can light it
//!              from eo-sim's live controllers.
//! * `signs`    the SFMTA sign inventory on its posts (`planStreetSigns` with
//!              `createStreetSignKerbSnap`).
//! * `trees`    the DataSF street tree list on the kerb (`placeSurveyedTrees`).
//! * `pads`     detectable-warning pads on the kerb ramps the street cuts.
//! * `parking`  parked cars along the kerb (`planParkedVehicles`).
//! * `roadway`  the shared roadway / ramp index those rules ask.
//! * `clearance` with the grade-separated roads (`--structures`): nothing
//!              placed pierces a deck, girder, bent or barrier, the columns
//!              keep cars and furniture off their footprint, and the built
//!              freeway decks get barrier-mounted luminaires.
//!
//! Every California number comes from `eo_data::CaStandards` (`caMetric`);
//! every JS design value from `data/props-js.json.gz`
//! (the earlier browser version's exporter). Placement is per 128 m street tile
//! (`PropsWorld::plan_tile`), pure and deterministic: nothing depends on the
//! camera or on which tiles were asked before.

pub mod arbor; // the in-repo street-tree generator (eo-app `--arbor`) and the SF species table (`--species-table`)
pub mod auto_lod; // Priority 7 (`--auto-lod`): automated meshopt LOD chain builder & cache
pub mod model_lods; // (`--model-lods`) coarser index ranges for Model meshes
// (V0) the attachment check: leaf stalks against the drawn wood. Declared here, not in arbor/mod.rs,
// so the arbor cook's key (which hashes mod.rs) does not change: the check only reads forms.
#[path = "arbor/attach.rs"]
pub mod arbor_attach;
pub mod basins; // street tree basins (`--tree-basins`)
pub mod boats; // moored boats at the floating docks' berths (eo-app `--no-boats`)
pub mod clearance;
pub mod crown_light; // (`--leaf-light`) the sky and ground a leaf in a crown still sees
pub mod data;
pub mod embarcadero_props; // Embarcadero teal double-globe lamps, Ferry café patios, circular grates & plaza exclusion
pub mod fillmore_geary_props; // Fillmore St Bridge & Geary Blvd native DataSF trees, grates, SFMTA meters, bike racks, L4 lamps & catenary
pub mod market_street_props; // Market Street Path of Gold lamps, cast-iron tree grates & furnishing line (`--no-market-street-detail`)
pub mod stockton_tunnel_props; // Stockton Tunnel South Portal clean curbside, bus bulb shelter & hardscape (`--no-stockton-tunnel`)
pub mod eztree;
pub mod furniture;
pub mod inventory; // PR1: per model, where positions come from and what draws it; stand-ins counted
pub mod ground_plants; // the street's ground plants: basins, kerb strips, joints, ivy (eo-app `--basin-plants` .. `--wall-ivy`)
pub mod inventory_trees; // (`--inventory-trees`) the DataSF inventory's trees the exported list lacks
pub mod lots; // (`--lot-cars`) parked cars in the open-air car parks' stalls (eo-street `--lot-surface`)
pub mod lidar_trees; // residential trees measured from the USGS lidar (eo-app `--yard-lidar-trees`)
pub mod overhead;
pub mod pads;
pub mod palm_kinds; // (`--grown-palms`) the palms' kinds, a record each, and which stands where
pub mod props_v2; // street props v2 (eo-app `--no-street-props-v2`)
pub mod parking;
pub mod parking_rules;
pub mod street_dress; // (`--street-dress`) what keeps off the garage kerb cuts
pub mod roadway;
pub mod sign_atlas;
pub mod shop_lettering; // the shop signs' words from the system's fonts (eo-kit `--facade-clutter`, stage S1)
pub mod signal_models; // the signal heads as photographed models (eo-app `--no-signal-models`)
pub mod signal_poles; // the signal poles, mast arms and head mounts as Blender models (eo-app `--no-signal-poles`)
pub mod signal_lamps; // street lights on the signal mast poles (eo-app `--no-signal-luminaires`)
pub mod signals;
pub mod sign_models; // the SFMTA sign plates as Blender models (eo-app `--no-sign-models`)
pub mod signs;
pub mod stencil; // (`--garage-bays`) floor words cut as a stencil from the sign art's face
pub mod bed_variety; // (`--bed-variety`) a planted bed as it is in life
pub mod switchback_plants; // (`--switchback-streets`) universal trimmed border hedges & flowering terrace bushes
pub mod survey_models;
pub mod tree_survey; // the list trees joined to the current DataSF records (`--tree-sizes`, `--tree-species`)
pub mod trees;
pub mod veg_instance; // the vegetation programme's instance words and region-grid record (layouts only)
pub mod veg_region; // the place layer: regional look for every plant (R1; empty in the base)
pub mod veg_stand_in; // which held model draws a plant, for any place (eo-app `--planet-trees`)
pub mod veg_traits; // the one trait database for every plant (T1; empty in the base)
pub mod veg_wind; // one wind for every plant: pivots and sway (W2; empty in the base)
pub mod vlog_street_props; // citywide SF street-vlog hero props & shipped prop reuse (`--vlog-street-assets`)
pub mod wall_meter; // Blender PG&E wall-mounted electric meter models & realistic SF placement (`--no-wall-meter-model`)
pub mod yards; // rear-yard fences and ground measured from parcels, lidar and aerial (eo-app `--yard-detail`)
pub mod underpass; // the 7th & Harrison underpass dressing (`--underpass-dressing`)

use anyhow::Result;
use eo_data::CaStandards;
use eo_street::StreetWorld;
use eo_street::plan::{Entry, Frame, frame_at};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub use data::JsProps;
pub use parking::LegalStall;
pub use roadway::RoadwayIndex;

pub type P2 = [f64; 2];

/// What a placed prop draws as (the renderer's model table follows this order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Model {
    /// A round signal pole, `scale.y` = height (mast or pedestal or pedestrian post).
    SignalPole = 0,
    /// A mast arm, local +x along the arm, `scale.x` = length.
    MastArm = 1,
    /// A vehicle signal head (the JS `signalHead-v1.glb` body + three lenses).
    SignalHead = 2,
    /// A pedestrian signal head (housing + hand / person faces).
    PedHead = 3,
    /// A sign post pipe, `scale.y` = height.
    SignPost = 4,
    /// A sign plate, `scale` = (width, height, 1); `variant` = the face index.
    SignPlate = 5,
    /// A street tree (the furniture walk's `tree` item); `scale` = (scale, heightScale, scale)
    /// of the JS item, `variant` = its street species index (`STREET_TREE_SPECIES`;
    /// `eztree::street::street_tree_species_id(variant, 0, mode)` names it). // props2
    Tree = 6,
    /// A palm (`palm-v1.glb`); `scale` = (scale, heightScale, scale) of the JS item. // props2
    Palm = 7,
    /// A detectable-warning pad, `scale` = (width along the kerb, 1, depth).
    TactilePad = 8,
    // the street-furniture kinds (furniture.rs), one each, in catalogue
    // order. `scale` = (scale, heightScale, scale) of the JS item, `variant` = its
    // variant (bollard: cast iron / steel; mailbox: collection / relay), yaw its rotation.
    Hydrant = 9,
    ParkingMeter = 10,
    PayStation = 11,
    /// The corner sign pole (the walk's `signPole`, which carries the street-name blades).
    SignPole = 12,
    Bollard = 13,
    WasteBin = 14,
    BikeRack = 15,
    NewsBox = 16,
    Mailbox = 17,
    /// The district street lights (`lampHistoric-v1`, `lampBanner-v1`, `lampCobra-v1` GLBs); see `TilePlacement::lights`.
    LampHistoric = 18,
    LampBanner = 19,
    LampCobra = 20,
    Planter = 21,
    Bench = 22,
    TransitShelter = 23,
    BusStopFlag = 24,
    Standpipe = 25,
    WallMeter = 26,
    CafeSet = 27,
    SandwichBoard = 28,
    UtilityBox = 29,
    Scaffold = 30,
    Barricade = 31,
    PosterHoarding = 32,
    PedSignalPost = 33,
    SignalCabinet = 34,
    /// A street tree's basin (`basins.rs`, `--tree-basins`): a flat panel, `scale` = (across
    /// the walk, 1, along the kerb), local +Z along the kerb; `variant` = the grade along
    /// the kerb as mm per m + 1000 (props_types.wgsl `PR_TREE_BASIN` tilts it, as the pad).
    TreeBasin = 35,
    /// Historic San Francisco teal-blue double-globe Embarcadero streetlamp (`lampEmbarcadero-v1.glb`).
    /// Dispatched to `eo_render::props_lib2::LAMP_EMBARCADERO` so `TREE_BASE` remains 36.
    LampEmbarcadero = 36,
    /// Modular Ferry Building south-arcade outdoor café patio (`ferryCafePatio-v1.glb`).
    /// Dispatched to `eo_render::props_lib2::FERRY_CAFE_PATIO`.
    FerryCafePatio = 37,
    /// Circular cast-iron Embarcadero tree grate (`embarcaderoTreeGrate-v1.glb`).
    /// Dispatched to `eo_render::props_lib2::EMBARCADERO_TREE_GRATE`.
    EmbarcaderoTreeGrate = 38,
    /// SF residential Recology 3-bin wheeled cart cluster (`recologyCartCluster-v1.glb`).
    /// Dispatched to `eo_render::props_lib2::RECOLOGY_CART_CLUSTER`.
    RecologyCartCluster = 39,
    /// Historic SF red cast-iron Gamewell fire-alarm call box (`sfGamewellBox-v1.glb`).
    /// Dispatched to `eo_render::props_lib2::SF_GAMEWELL_BOX`.
    SfGamewellBox = 40,
    /// SF hunter-green domed cylindrical JCDecaux street kiosk (`sfKioskJCDecaux-v1.glb`).
    /// Dispatched to `eo_render::props_lib2::SF_KIOSK_JCDECAUX`.
    SfKioskJCDecaux = 41,
    /// SF Shared Spaces redwood curbside cafe parklet (`sfCafeParklet-v1.glb`).
    /// Dispatched to `eo_render::props_lib2::SF_CAFE_PARKLET`.
    SfCafeParklet = 42,
    /// SF high-pressure white cast-iron AWSS fire hydrant (`sfAwssHydrant-v1.glb`).
    /// Dispatched to `eo_render::props_lib2::SF_AWSS_HYDRANT`.
    SfAwssHydrant = 43,
    /// SF Bigbelly solar compactor trash/recycling duo (`sfBigbellyBin-v1.glb`).
    /// Dispatched to `eo_render::props_lib2::SF_BIGBELLY_BIN`.
    SfBigbellyBin = 44,
}

/// Number of base `Model` variants mapped 1:1 into render indices `0..BASE_MODEL_COUNT`
/// (before `eo_render::props_lib2::TREE_BASE = 36`, matching `props_types.wgsl` `PR_TREE_BASE`).
pub const BASE_MODEL_COUNT: usize = 36;
pub const MODEL_COUNT: usize = 45;

impl Model {
    /// The model a street-furniture kind (`STREET_FURNITURE_KINDS` id) draws as; None for the
    /// fixture dressing kinds the walk never places (`lampPost`, `lampGlobe`, `signalHead`). // props2
    pub fn from_furniture_kind(id: &str) -> Option<Model> {
        Some(match id {
            "hydrant" => Model::Hydrant,
            "parkingMeter" => Model::ParkingMeter,
            "payStation" => Model::PayStation,
            "signPole" => Model::SignPole,
            "bollard" => Model::Bollard,
            "wasteBin" => Model::WasteBin,
            "bikeRack" => Model::BikeRack,
            "newsBox" => Model::NewsBox,
            "mailbox" => Model::Mailbox,
            "tree" => Model::Tree,
            "palm" => Model::Palm,
            "lampHistoric" => Model::LampHistoric,
            "lampBanner" => Model::LampBanner,
            "lampCobra" => Model::LampCobra,
            "planter" => Model::Planter,
            "bench" => Model::Bench,
            "transitShelter" => Model::TransitShelter,
            "busStopFlag" => Model::BusStopFlag,
            "standpipe" => Model::Standpipe,
            "wallMeter" => Model::WallMeter,
            "cafeSet" => Model::CafeSet,
            "sandwichBoard" => Model::SandwichBoard,
            "utilityBox" => Model::UtilityBox,
            "scaffold" => Model::Scaffold,
            "barricade" => Model::Barricade,
            "posterHoarding" => Model::PosterHoarding,
            "pedSignalPost" => Model::PedSignalPost,
            "signalCabinet" => Model::SignalCabinet,
            _ => return None,
        })
    }
}

/// Live state an instance shows (resolved by the app to a lamp channel).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Live {
    None,
    /// A vehicle head: the junction at `node` (its plan position) and the bearing of the traffic it holds.
    Vehicle { node: P2, bearing: f64 },
    /// A pedestrian head: the junction, the crossing's bearing and its length.
    Pedestrian { node: P2, bearing: f64, length_m: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct Prop {
    pub model: Model,
    /// World position of the model origin (its foot, or a head's centre).
    pub pos: [f64; 3],
    /// three.js `rotation.y`: local +Z faces (sin yaw, cos yaw).
    pub yaw: f64,
    pub scale: [f32; 3],
    pub variant: u16,
    pub live: Live,
}

/// Grant's decorative column, at the existing historic head height. The SFPUC
/// documents the extent, not each surviving lamp. Keep the furniture walk's
/// estimated seats, including its clearances and its shared-pole exclusions.
/// https://waterpowersewer.wordpress.com/2019/11/14/a-look-back-in-history-chinatown-decorative-streetlights/
pub const GRANT_LAMP_VARIANT: u16 = u16::MAX;

/// Ferry Building corridor & interior true-4K hero GLB variants dispatched through
/// `Model::FerryCafePatio` (`variant == 0` remains the south-arcade `ferryCafePatio-v1.glb`).
/// Mirrors `GRANT_LAMP_VARIANT` and `wall_meter::VARIANT_RECESSED` so `MODEL_COUNT` stays stable.
pub const FERRY_GREAT_SEAL_VARIANT: u16 = 1;
pub const FERRY_MARKET_STALL_VARIANT: u16 = 2;
pub const FERRY_DEPARTURES_SIGN_VARIANT: u16 = 3;
pub const FERRY_BAY_PATIO_VARIANT: u16 = 4;
pub const FERRY_BRONZE_PLAQUE_VARIANT: u16 = 5;
pub const FERRY_GOURMET_COUNTER_VARIANT: u16 = 6;
pub const FERRY_BISTRO_SET_VARIANT: u16 = 7;

fn grant_lamp_way(id: Option<&str>) -> bool {
    // sf-city.json.gz, Grant Avenue from Bush to Broadway, south to north.
    matches!(id, Some(
        "sf-street-1041351160" | "sf-street-1041351161" | "sf-street-29023741" |
        "sf-street-91181758" | "sf-street-425516616" | "sf-street-1041363480" |
        "sf-street-1041363478" | "sf-street-1041363477" | "sf-street-425516639" |
        "sf-street-425516632" | "sf-street-437946229"
    ))
}

#[test]
fn chinatown_decorative_lamps_stay_on_grant_between_bush_and_broadway() -> Result<()> {
    let city = eo_street::StreetCity::load_with(None)?;
    let mut ways = std::collections::HashSet::new();
    for seg in &city.segments {
        if grant_lamp_way(seg.street_id.as_deref()) {
            assert_eq!(seg.street_name, "Grant Avenue");
            ways.insert(seg.street_id.as_deref().unwrap());
        }
    }
    assert_eq!(ways.len(), 11);
    assert!(!grant_lamp_way(Some("sf-street-721174652"))); // south of Bush
    assert!(!grant_lamp_way(Some("sf-street-28808425"))); // north of Broadway
    Ok(())
}

/// A parked car (static; drawn with eo-agents' vehicle library).
#[derive(Clone, Debug)]
pub struct ParkedCar {
    /// Stable deterministic identifier of the legal curb stall this car occupies.
    pub stall_id: u64,
    /// The JS catalogue id (`VEHICLE_SPECS[].id`).
    pub spec: String,
    /// Body centre on the ground: x, ground y, z.
    pub pos: [f64; 3],
    /// three.js yaw of the body (+Z forward).
    pub yaw: f64,
    /// Paint 0xrrggbb.
    pub paint: u32,
    /// The street ribbon whose kerb it parks at (`lots::LOT_ENTRY` for a car in a lot).
    pub entry: u32,
    pub side: i8,
    pub station: f64,
}

#[derive(Clone, Debug, Default)]
pub struct TilePlacement {
    /// Feet of trees seated using the extra measured footway. Match against
    /// the final instances so a culled or replaced prop is never counted.
    pub walk_room_feet: Vec<[f64; 2]>,
    pub props: Vec<Prop>,
    pub parked: Vec<ParkedCar>,
    /// The district street lights' luminaires (one per lamp prop, owned by its foot). // props2
    pub lights: Vec<furniture::LampLight>,
    /// The signalised junctions' name signs and push buttons (`signals::Fitting`), drawn on the
    /// poles and arms in `props` they belong to.
    pub fittings: Vec<signals::Fitting>,
    /// (eo-render `--tree-impostors`) the list trees this tile settles: those the walk placed
    /// with their tree prop in `props` (its foot, x and z), and those it refused whose surveyed
    /// point is in the tile (None: no ribbon near it placed them).
    pub trees: Vec<(u32, Option<[f64; 2]>)>,
}

/// The California values the rules read (`caMetric`), named.
#[derive(Clone, Debug)]
pub struct Standards {
    pub sign_mount_min: f64,
    pub sign_mount_secondary_min: f64,
    pub sign_lateral_typical: f64,
    pub sign_lateral_limited: f64,
    pub throughway_min: f64,
    /// The clear path's default width (`sidewalk-throughway-zone-sf` `default`, 6 ft), m.
    pub sidewalk_throughway: f64,
    /// The frontage zone at the property line (`sidewalk-frontage-zone-sf` `allStreets`), m.
    pub sidewalk_frontage: f64,
    /// The furnishing zone's least width where it holds trees (`sidewalk-furnishing-zone-sf`
    /// `withTreesMin`, 3 ft), m: a kerb planting strip narrower than it is only the basin.
    pub furnishing_with_trees: f64,
    /// How near the kerb face a vertical element may stand (`sidewalk-edge-zone-sf`
    /// `verticalElementOffsetFromCurb`, 18 in): the controller cabinet's back, m.
    pub kerb_vertical_offset: f64,
    pub hydrant_clear: f64,
    pub signal_approach_near_side: f64,
    pub signal_view_min: f64,
    pub detectable_warning_depth: f64,
    pub no_parking_driveway: f64,
    pub no_parking_daylighting: f64,
    /// Street tree basins (`street-tree-basin-sf`, Director's Order 187,246): per sidewalk
    /// class (the surveyed width it starts at, the basin across the walk, along the kerb), m.
    pub tree_basin: [[f64; 3]; 4],
    /// Signal mast arms (`signal-mast-arm-caltrans`, Caltrans RSP ES-7E): one row per arm
    /// length class (`signals::ArmClass`).
    pub signal_arms: Vec<signals::ArmClass>,
    /// Pedestrian push buttons (`ped-push-button-location`, CA MUTCD 4I.05): mounting height
    /// above the sidewalk (m).
    pub ped_button_height: f64,
    /// Side setback and maximum distances to the crossing edge and kerb,
    /// from CA MUTCD 4D.10 and 4I.05, in metres.
    pub ped_signal_limits: [f64; 3],
    /// The push button's R10-3e(CA) sign over it (`ped-push-button-sign`): width, height (m).
    pub ped_button_sign: [f64; 2],
    /// Overhead Street Name signs' upper-case letter height (`street-name-sign-overhead-letter-height`), m.
    pub overhead_name_cap: f64,
    /// Signal faces over the roadway (`signal-mounting-height-over-roadway`): the lowest a
    /// housing's bottom may hang (the binding 15 ft) and the highest its top should (m).
    pub signal_bottom_min: f64,
    pub signal_top_max: f64,
    /// Overhead signs' least vertical clearance over the roadway (`sign-mounting-height-urban`
    /// `overheadMin`, CA MUTCD 2A.15, 17 ft): a Street Name sign under a mast arm, m.
    pub sign_overhead_min: f64,
    /// A signal standard without a luminaire ends this far over its arm's connection
    /// (`signal-mast-pole-top-caltrans`, Caltrans RSP ES-7C Types 16 and 18), m.
    pub mast_pole_top_over_arm: f64,
    /// A mast arm's rise on a San Francisco city street, every street that is not a State
    /// route (`signal-mast-arm-sf-city-street`: level; no SFMTA drawing was found, the
    /// reference photographs show level arms), m. Only level is modelled.
    pub signal_arm_city_rise: f64,
    /// How far a street light may move onto a signal mast pole and stay the same light
    /// (`streetlight-sf-like-for-like-move`, SFPUC Streetlight Guidelines: within 10 ft, the
    /// same fixture, mounting height and orientation), m.
    pub lamp_share_move_max: f64,
}

impl Standards {
    pub fn load(ca: &CaStandards) -> Result<Self> {
        Ok(Self {
            sign_mount_min: ca.metric_key("sign-mounting-height-urban", "min")?,
            sign_mount_secondary_min: ca.metric_key("sign-mounting-height-urban", "secondarySignMin")?,
            sign_lateral_typical: ca.metric_key("sign-lateral-offset-urban", "typicalFromCurbFace")?,
            sign_lateral_limited: ca.metric_key("sign-lateral-offset-urban", "minWhereLimited")?,
            throughway_min: ca.metric_key("sidewalk-throughway-zone-sf", "alleyOrAdaMin")?,
            sidewalk_throughway: ca.metric_key("sidewalk-throughway-zone-sf", "default")?,
            sidewalk_frontage: ca.metric_key("sidewalk-frontage-zone-sf", "allStreets")?,
            furnishing_with_trees: ca.metric_key("sidewalk-furnishing-zone-sf", "withTreesMin")?,
            kerb_vertical_offset: ca.metric_key("sidewalk-edge-zone-sf", "verticalElementOffsetFromCurb")?,
            hydrant_clear: ca.metric("no-parking-fire-hydrant")?,
            signal_approach_near_side: ca.metric_key("no-parking-signalized-approach", "nearSide")?,
            signal_view_min: ca.metric_key("signal-face-longitudinal-position", "min")?,
            detectable_warning_depth: ca.metric_key("detectable-warning-size", "depthMin")?,
            no_parking_driveway: ca.metric("no-parking-driveway")?,
            no_parking_daylighting: ca.metric_key("no-parking-crosswalk-daylighting", "approachSide")?,
            tree_basin: {
                let k = |key: &str| ca.metric_key("street-tree-basin-sf", key);
                [
                    [k("minSidewalkForTrees")?, k("basinAcrossWalk7ft6")?, k("basinAlongWalk7ft6")?],
                    [k("walk11ft")?, k("basinAcrossWalk11")?, k("basinAlongWalk11")?],
                    [k("walk12ft")?, k("basinAcrossWalk12")?, k("basinAlongWalk12")?],
                    [k("walk13ft")?, k("basinAcrossWalk13")?, k("basinAlongWalk13")?],
                ]
            },
            signal_arms: signals::ArmClass::table(ca)?,
            ped_button_height: ca.metric_key("ped-push-button-location", "heightApprox")?,
            ped_signal_limits: [
                ca.metric("signal-lateral-offset")?,
                ca.metric_key("ped-push-button-location", "fromCrosswalkEdgeMax")?,
                ca.metric_key("ped-push-button-location", "fromCurbFaceMax")?,
            ],
            ped_button_sign: [ca.metric_key("ped-push-button-sign", "r10_3eWidth")?, ca.metric_key("ped-push-button-sign", "r10_3eHeight")?],
            overhead_name_cap: ca.metric_key("street-name-sign-overhead-letter-height", "upper")?,
            signal_bottom_min: ca.metric_key("signal-mounting-height-over-roadway", "min")?,
            signal_top_max: ca.metric_key("signal-mounting-height-over-roadway", "maxTopGuidance")?,
            sign_overhead_min: ca.metric_key("sign-mounting-height-urban", "overheadMin")?,
            mast_pole_top_over_arm: ca.metric_key("signal-mast-pole-top-caltrans", "poleTopOverArmConnection")?,
            signal_arm_city_rise: {
                let r = ca.metric_key("signal-mast-arm-sf-city-street", "rise")?;
                if r != 0.0 {
                    anyhow::bail!("signal-mast-arm-sf-city-street: a rise of {r} m; only level city arms are modelled");
                }
                r
            },
            lamp_share_move_max: ca.metric_key("streetlight-sf-like-for-like-move", "moveMax")?,
        })
    }
}

/// `sidewalkBand`: the furnishable footway band of one side of a ribbon.
#[derive(Clone, Copy, Debug)]
pub struct Band {
    pub side: f64,
    pub walk: f64,
    pub inner: f64,
    pub outer: f64,
    pub usable: f64,
    pub clear: f64,
}

pub struct PropsWorld {
    pub street: Arc<StreetWorld>,
    /// The grade-separated roads over the street, when the world has them
    /// (`--structures`; `with_structures`): the props keep clear of them
    /// (`clearance`). None, or an empty world, places what it always did.
    pub structures: Option<Arc<eo_structures::StructureWorld>>,
    pub js: Arc<JsProps>,
    pub std: Standards,
    pub roadway: RoadwayIndex,
    pub seed: String,
    tree_cells: HashMap<(i32, i32), Vec<u32>>,
    sign_cells: HashMap<(i32, i32), Vec<u32>>,
    sign_plate_start: Vec<u32>,
    /// Signalised plan nodes by tile.
    signal_nodes: HashMap<(i32, i32), Vec<u32>>,
    entry_cache: Mutex<HashMap<u32, Arc<EntryProps>>>,
    /// (`overhead::Overhead::lamp_moves`) each ribbon's street lights moved onto support poles. Kept
    /// here, not in the overhead index: the index is shared by every world on one street, and a move
    /// names an item of this world's furniture, which differs between worlds (`with_structures`).
    pub(crate) lamp_moves: Mutex<HashMap<u32, Arc<Vec<overhead::LampMove>>>>,
    snap_cells: std::sync::OnceLock<HashMap<(i32, i32), Vec<u32>>>,
    mouths: std::sync::OnceLock<HashMap<(u32, i8), Vec<[f64; 2]>>>,
    pub(crate) kerb_rules: std::sync::OnceLock<parking_rules::KerbRules>,
    /// The ribbon each list tree belongs to (nearest centreline), computed once.
    tree_owner: Mutex<HashMap<u32, u32>>,
    /// (`ground_plants`) each ribbon's ground plants, planned on first use.
    ground_cache: Mutex<HashMap<u32, Arc<Vec<ground_plants::GroundPlant>>>>,
    /// Stair and lift wells opened in this world's street surface before planting.
    ground_openings: Vec<roadway::Ring>,
    /// `--tree-basins` (`basins::tree_basins()` when the world was built): a basin under each street tree.
    pub tree_basins: bool,
    /// The street-furniture walk's world (built on first use). // props2
    furniture: std::sync::OnceLock<Arc<furniture::Furniture>>,
    /// With structures: the clearance's sizes, each signalised junction
    /// kept clear, and the deck luminaires by tile (built on first use).
    clear_dims: std::sync::OnceLock<clearance::Dims>,
    clear_nodes: Mutex<HashMap<u32, Arc<signals::ClearedNode>>>,
    deck_lamps: std::sync::OnceLock<HashMap<(i32, i32), Vec<clearance::DeckLamp>>>,
    pub build_ms: f64,
}

/// What one ribbon places (cached: a ribbon crosses several tiles).
#[derive(Default)]
pub struct EntryProps {
    walk_room_feet: Vec<[f64; 2]>,
    pub props: Vec<Prop>,
    pub parked: Vec<ParkedCar>,
    pub lights: Vec<furniture::LampLight>,
    /// The list trees the walk offered this ribbon: where it placed each (x, z), or None.
    pub trees: Vec<(u32, Option<[f64; 2]>)>,
    /// (x, z) of walk items a switch held back from drawing (`EntryFurniture::held`).
    pub held: Vec<[f64; 2]>,
}

/// `SURVEYED_CELL` of street-furniture.js (the tree list's index cell).
pub const SURVEYED_CELL_M: f64 = 32.0;

impl PropsWorld {
    pub fn new(street: Arc<StreetWorld>, js: Arc<JsProps>, std: Standards) -> Self {
        let t0 = std::time::Instant::now();
        let roadway = RoadwayIndex::new(&street.plan, &street.o);
        let seed = js.consts["seedTag"].as_str().unwrap_or("city").to_string();
        let mut tree_cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let st = js.trees.stride;
        for i in 0..js.trees.data.len() / st {
            let (x, z) = (js.trees.data[i * st] as f64 / 10.0, js.trees.data[i * st + 1] as f64 / 10.0);
            tree_cells.entry(((x / SURVEYED_CELL_M).floor() as i32, (z / SURVEYED_CELL_M).floor() as i32)).or_default().push(i as u32);
        }
        let cell = signs::SIGN_CELL_M(&js);
        let mut sign_cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let mut sign_plate_start = vec![];
        let mut p = 0u32;
        for i in 0..js.signs.posts.len() / 4 {
            sign_plate_start.push(p);
            p += js.signs.posts[i * 4 + 3] as u32;
            let (x, z) = (js.signs.posts[i * 4] as f64 / 10.0, js.signs.posts[i * 4 + 1] as f64 / 10.0);
            sign_cells.entry(((x / cell).floor() as i32, (z / cell).floor() as i32)).or_default().push(i as u32);
        }
        let mut signal_nodes: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (ni, n) in street.plan.nodes.iter().enumerate() {
            if n.signalised() {
                signal_nodes.entry(eo_street::tile_key(n.position[0], n.position[1])).or_default().push(ni as u32);
            }
        }
        let mut w = Self {
            street,
            structures: None,
            js,
            std,
            roadway,
            seed,
            tree_cells,
            sign_cells,
            sign_plate_start,
            signal_nodes,
            entry_cache: Mutex::new(HashMap::new()),
            lamp_moves: Mutex::new(HashMap::new()),
            snap_cells: std::sync::OnceLock::new(),
            mouths: std::sync::OnceLock::new(),
            kerb_rules: std::sync::OnceLock::new(),
            tree_owner: Mutex::new(HashMap::new()),
            ground_cache: Mutex::new(HashMap::new()),
            ground_openings: ground_plants::placement::street_openings(),
            tree_basins: basins::tree_basins(),
            furniture: std::sync::OnceLock::new(),
            clear_dims: std::sync::OnceLock::new(),
            clear_nodes: Mutex::new(HashMap::new()),
            deck_lamps: std::sync::OnceLock::new(),
            build_ms: 0.0,
        };
        w.build_ms = t0.elapsed().as_secs_f64() * 1e3;
        w
    }

    /// The same world over the grade-separated roads `structures` (None
    /// without `--structures`). Set before anything is placed.
    pub fn with_structures(mut self, structures: Option<Arc<eo_structures::StructureWorld>>) -> Self {
        self.structures = structures;
        self
    }

    /// Every street tile key with anything to place.
    pub fn tile_keys(&self) -> Vec<(i32, i32)> {
        self.street.tile_keys()
    }

    /// The grade-separated roads the props keep clear of: Some only for a
    /// world with something built (`clearance`).
    pub fn clear_structures(&self) -> Option<&eo_structures::StructureWorld> {
        self.structures.as_deref().filter(|s| !s.is_empty())
    }

    /// The sizes the clearance reads (built on first use).
    pub fn clear_dims(&self) -> &clearance::Dims {
        self.clear_dims.get_or_init(|| clearance::Dims::new(self))
    }

    /// The luminaires on the built freeway decks (`--structures`), by the
    /// tile of their foot: the landmark deck rule (`eo_landmarks::lights`:
    /// both edges, every `DECK_PITCH_M` from half a pitch in, the head
    /// `DECK_HEAD_M` over the deck), each a district cobra head on a pole
    /// standing on the barrier top (`StructureWorld::barrier_at`), scaled so
    /// its head is there, with the district lights' own luminaire record
    /// (`Furniture::luminaire`), so it lights through the same lamp list;
    /// none where a barrier is left out (a merge) or another deck is in the
    /// way. Empty without structures.
    /// The lights of the tunnel bores in one tile (stage A7: only with a
    /// structure world built with `--tunnels`; none otherwise), as district
    /// luminaires (`Furniture::luminaire`, the cobra head's optics) hung
    /// under each bore's crown (`StructureWorld::tunnel_lights`), aimed down
    /// at its roadway: what `plan_tile` puts in `TilePlacement::lights` with
    /// the street's own. A host that lights them by day too (a tunnel is lit
    /// round the clock) finds them here.
    pub fn tunnel_lights(&self, key: (i32, i32)) -> Vec<furniture::LampLight> {
        let Some(s) = self.clear_structures() else { return vec![] };
        let f = self.furniture();
        s.tunnel_lights(key).into_iter().map(|l| f.luminaire(l.pos, [l.pos[0], l.floor, l.pos[2]], l.pos[1] - l.floor, Model::LampCobra)).collect()
    }

    pub fn deck_lamps(&self) -> &HashMap<(i32, i32), Vec<clearance::DeckLamp>> {
        self.deck_lamps.get_or_init(|| match self.clear_structures() {
            Some(s) => clearance::place_deck_lamps(self, s),
            None => HashMap::new(),
        })
    }

    /// A signalised junction's signal props as `plan_tile` draws them (kept clear of the
    /// structures where the world has them), before its street lights join its mast poles.
    pub fn signal_node_props(&self, ni: usize) -> Vec<Prop> {
        match self.clear_structures() {
            Some(s) => self.cleared_node(s, ni as u32).props.clone(),
            None => {
                let (mut v, mut f) = (vec![], vec![]);
                signals::plan_node_with(self, ni, &mut v, &mut f);
                v
            }
        }
    }

    /// One signalised junction kept clear of the structures (cached).
    fn cleared_node(&self, s: &eo_structures::StructureWorld, ni: u32) -> Arc<signals::ClearedNode> {
        if let Some(c) = self.clear_nodes.lock().unwrap().get(&ni) {
            return c.clone();
        }
        let c = Arc::new(signals::plan_node_clear(self, s, ni as usize));
        let mut m = self.clear_nodes.lock().unwrap();
        if m.len() > 8192 {
            m.clear();
        }
        m.entry(ni).or_insert(c).clone()
    }

    /// The signal poles the clearance dropped or cut down at the signalised
    /// junctions of a tile and its neighbours (what the overhead hung on
    /// them goes too). Empty without structures.
    pub fn signal_changes_near(&self, key: (i32, i32)) -> Vec<signals::PoleChange> {
        let Some(s) = self.clear_structures() else { return vec![] };
        let mut out = vec![];
        for dz in -1..=1 {
            for dx in -1..=1 {
                for &ni in self.signal_nodes.get(&(key.0 + dx, key.1 + dz)).map(|v| v.as_slice()).unwrap_or(&[]) {
                    out.extend(self.cleared_node(s, ni).changes.iter().copied());
                }
            }
        }
        out
    }

    /// One item kept clear of the structures (`clearance::clear_prop`): as
    /// it is, smaller (a tree), or None (dropped); as it is without
    /// structures. For items placed outside this crate (eo-app's park trees).
    pub fn clear_prop(&self, p: Prop) -> Option<Prop> {
        match self.clear_structures() {
            Some(s) => clearance::clear_prop(s, self.clear_dims(), &p, &mut clearance::ClearStats::default()),
            None => Some(p),
        }
    }

    /// Everything placed in one 128 m street tile (owned by position).
    pub fn plan_tile(&self, key: (i32, i32)) -> TilePlacement {
        self.plan_tile_stats(key).0
    }

    /// Like [`plan_tile`], skipping any static parked car whose curb `stall_id`
    /// is present in `occupied_stalls` (claimed by a live `eo-sim` resident vehicle).
    pub fn plan_tile_filtered(&self, key: (i32, i32), occupied_stalls: Option<&std::collections::HashSet<u64>>) -> TilePlacement {
        let mut out = self.plan_tile(key);
        if let Some(occ) = occupied_stalls {
            if !occ.is_empty() {
                out.parked.retain(|c| !occ.contains(&c.stall_id));
            }
        }
        out
    }

    /// All legal curb parking stalls (occupied and empty) whose centre falls in 128 m tile `key`.
    pub fn legal_stalls_in_tile(&self, key: (i32, i32)) -> Vec<parking::LegalStall> {
        parking::legal_stalls_in_tile(self, key)
    }

    /// All legal curb parking stalls (occupied and empty) within `radius_m` of `center` `[x, z]`.
    pub fn legal_stalls_near(&self, center: [f64; 2], radius_m: f64) -> Vec<parking::LegalStall> {
        parking::legal_stalls_near(self, center, radius_m)
    }

    /// `plan_tile`, with what keeping clear of the structures did there
    /// (`clearance::ClearStats`; nothing without structures).
    pub fn plan_tile_stats(&self, key: (i32, i32)) -> (TilePlacement, clearance::ClearStats) {
        let clear = self.clear_structures();
        let mut stats = clearance::ClearStats::default();
        let mut out = TilePlacement::default();
        let inside = |x: f64, z: f64| eo_street::tile_key(x, z) == key;
        // Ribbon props (trees, pads, parked cars) from every ribbon near the tile.
        let mut entries: Vec<u32> = vec![];
        for dz in -1..=1 {
            for dx in -1..=1 {
                if let Some(t) = self.street.tiles.get(&(key.0 + dx, key.1 + dz)) {
                    entries.extend(t.spans.iter().map(|s| s.0));
                }
            }
        }
        entries.sort_unstable();
        entries.dedup();
        let mut fates: HashMap<u32, Option<[f64; 2]>> = HashMap::new();
        for ei in entries {
            let ep = self.entry_props(ei);
            out.walk_room_feet.extend(ep.walk_room_feet.iter().copied().filter(|p| inside(p[0], p[1])));
            out.props.extend(ep.props.iter().filter(|p| inside(p.pos[0], p.pos[2])).copied());
            out.parked.extend(ep.parked.iter().filter(|c| inside(c.pos[0], c.pos[2])).cloned());
            out.lights.extend(ep.lights.iter().filter(|l| inside(l.base[0], l.base[2])).copied());
            for &(id, at) in &ep.trees {
                let f = fates.entry(id).or_insert(None);
                if at.is_some() {
                    *f = at;
                }
            }
        }
        // the list trees settled here: placed with their prop in the tile, refused at their surveyed point
        for (id, at) in fates {
            let keep = match at {
                Some(p) => inside(p[0], p[1]),
                None => {
                    let r = trees::record(self, id);
                    inside(r.x, r.z)
                }
            };
            if keep {
                out.trees.push((id, at));
            }
        }
        out.trees.sort_unstable_by_key(|t| t.0);
        // (`--lot-cars`) the cars in the car parks' stalls whose middle is in the tile
        out.parked.extend(lots::plan_tile(self, key));
        // Embarcadero Ferry Building south-arcade outdoor café patios (`ferryCafePatio-v1.glb`).
        embarcadero_props::plan_tile_cafes(self, key, &mut out);
        // Junction props: corner pads and signals owned by the node's tile.
        if let Some(t) = self.street.tiles.get(&key) {
            for &ni in &t.nodes {
                pads::node_pads(self, ni as usize, &mut out.props);
            }
        }
        if let Some(nodes) = self.signal_nodes.get(&key) {
            for &ni in nodes {
                let first = out.props.len();
                match clear {
                    Some(s) => {
                        let c = self.cleared_node(s, ni);
                        out.props.extend(c.props.iter().copied());
                        out.fittings.extend(c.fittings.iter().cloned());
                        stats.add(&c.stats);
                    }
                    None => signals::plan_node_with(self, ni as usize, &mut out.props, &mut out.fittings),
                }
                // (`--no-signal-luminaires` off) the street lights standing on its mast poles, owned
                // by the junction's tile with the poles: each pole reaches its light's post top.
                for l in signal_lamps::node_lamps(self, ni as usize).iter() {
                    let top = signal_lamps::LAMP_POST_TOP_M * l.prop.scale[1] as f64;
                    if let Some(p) = out.props[first..].iter_mut().find(|p| p.model == Model::SignalPole && p.variant == 1 && p.pos == l.pole) {
                        p.scale[1] = p.scale[1].max(top as f32);
                    }
                    out.props.push(l.prop);
                    out.lights.extend(l.light);
                    out.fittings.push(signals::Fitting::Luminaire { pole: l.pole });
                }
            }
        }
        if self.street.o.streetscape {
            // Keep SF surveyed sign inventory first, then fill missing procedural signs
            // (`--no-procedural-signs` disables) and regional uncovered signals.
            let surveyed_posts = signs::plan_posts_with(self, key, true, clear);
            let existing_posts: Vec<P2> = surveyed_posts.iter().map(|p| p.seat).collect();
            out.props.extend(surveyed_posts.into_iter().flat_map(|p| p.props));
            if self.street.o.procedural_signs {
                out.props.extend(signs::plan_streetscape_signs_clear(
                    self,
                    clear,
                    key,
                    &existing_posts,
                ));
            }
            signals::plan_streetscape_signals_uncovered_with(
                self,
                key,
                &mut out.props,
                &mut out.fittings,
            );
            self.plan_streetscape_corridor_hardware(key, clear, &mut out);
            if let Some(s) = clear {
                clearance::clear_tile(self, s, key, &mut out, &mut stats);
            }
        } else {
            match clear {
                Some(s) => {
                    out.props.extend(signs::plan_tile_clear(self, s, key));
                    clearance::clear_tile(self, s, key, &mut out, &mut stats);
                }
                None => out.props.extend(signs::plan_tile(self, key)),
            }
            // Emit Fillmore St Bridge / Geary Blvd underpass CA MUTCD `14'-0"` low-clearance
            // diamonds & expressway gore signs in standard `--play-look` too (honoring
            // `--no-fillmore-geary-detail` cleanly when `--streetscape` is off).
            if fillmore_geary_props::enabled() {
                self.plan_streetscape_corridor_hardware(key, clear, &mut out);
            }
        }
        // (`--vlog-street-assets`) citywide SF street-vlog hero props & maximized shipped prop reuse.
        vlog_street_props::plan_tile(self, key, clear, &mut out);
        // Fillmore St Bridge & Geary Blvd (Steiner to Webster) native DataSF trees, grates,
        // SFMTA color-capped meters, bike racks, 4K transit furniture & L4 streetlights.
        fillmore_geary_props::plan_tile(self, key, clear, &mut out);
        if self.street.switchbacks_active() && self.street.has_switchback_candidate_tile(key) {
            out.props.retain(|p| {
                let clear_r = match p.model {
                    Model::Tree | Model::Palm | Model::TreeBasin => 0.45,
                    _ => 0.20,
                };
                !self.street.streetscape_in_switchback_roadway_at(p.pos[0], p.pos[2], clear_r)
                    && !self.street.streetscape_in_stairway_at(p.pos[0], p.pos[2], 0.12)
                    && !self.street.streetscape_in_switchback_terrace_at(p.pos[0], p.pos[2], 0.25)
            });
            out.parked.retain(|c| {
                !self.street.streetscape_in_switchback_roadway_at(c.pos[0], c.pos[2], 0.85)
                    && !self.street.streetscape_in_switchback_envelope_at(c.pos[0], c.pos[2], 2.2)
                    && !self.street.streetscape_in_stairway_at(c.pos[0], c.pos[2], 1.5)
            });
            out.lights.retain(|l| {
                !self.street.streetscape_in_switchback_roadway_at(l.base[0], l.base[2], 0.25)
                    && !self.street.streetscape_in_switchback_terrace_at(l.base[0], l.base[2], 0.25)
            });
            for (_, at) in &mut out.trees {
                if let Some(p) = *at {
                    if self.street.streetscape_in_switchback_roadway_at(p[0], p[1], 0.45)
                        || self.street.streetscape_in_switchback_terrace_at(p[0], p[1], 0.35)
                    {
                        *at = None;
                    }
                }
            }
        }
        (out, stats)
    }

    /// (`--streetscape`, plus Fillmore/Geary underpass signage whenever `--streetscape` OR
    /// `eo_landmarks::fillmore_geary_detail::enabled()`) Corridor-specific median lamps, twin-arm
    /// highway poles, Octavia median twin-acorn lamps & bollards, US-101 / Cesar Chavez underpass
    /// guide & low-clearance signs, and Fillmore/Geary `CLR:14'-0"` / `HWY:GEARY EXPRESSWAY` signs.
    /// Zero hardcoded coordinates or street dimensions: every position and size derives from
    /// surveyed plan corridors, `CaStandards`, and `street-lights.json`.
    fn plan_streetscape_corridor_hardware(
        &self,
        key: (i32, i32),
        clear: Option<&eo_structures::StructureWorld>,
        out: &mut TilePlacement,
    ) {
        let streetscape = self.street.o.streetscape;
        let fillmore_geary_signs = streetscape || fillmore_geary_props::enabled();
        if !streetscape && !fillmore_geary_signs {
            return;
        }
        let x0 = key.0 as f64 * eo_street::STREET_TILE_M;
        let z0 = key.1 as f64 * eo_street::STREET_TILE_M;
        let (x1, z1) = (x0 + eo_street::STREET_TILE_M, z0 + eo_street::STREET_TILE_M);
        let fillmore_bridges: Vec<&eo_street::city::Segment> = if fillmore_geary_signs {
            self.street
                .city
                .segments
                .iter()
                .filter(|seg| {
                    seg.separated
                        && seg.street_name == "Fillmore Street"
                        && seg.points.len() >= 2
                        && seg.points.iter().any(|p| {
                            p[0] >= x0 - 160.0
                                && p[0] <= x1 + 160.0
                                && p[1] >= z0 - 160.0
                                && p[1] <= z1 + 160.0
                        })
                })
                .collect()
        } else {
            Vec::new()
        };
        if !streetscape && fillmore_bridges.is_empty() {
            return;
        }

        let mut entry_ids: Vec<u32> = Vec::new();
        for dz in -1..=1 {
            for dx in -1..=1 {
                if let Some(t) = self.street.tiles.get(&(key.0 + dx, key.1 + dz)) {
                    entry_ids.extend(t.spans.iter().map(|s| s.0));
                }
            }
        }
        entry_ids.sort_unstable();
        entry_ids.dedup();
        if entry_ids.is_empty() {
            return;
        }
        let f = self.furniture();
        let cobra_spec = f.js.consts.lamp_head["district"];
        let lamp_h_octavia = crate::embarcadero_props::LAMP_LIGHT_HEIGHT_M;
        let ramp_r = (self.std.detectable_warning_depth * 0.5).max(0.30);

        let mut placed_medians: Vec<[f64; 2]> = Vec::new();
        let mut hwy_guide_placed = false;
        let mut clr_diamond_placed = false;

        // Collect elevated motorway/ramp segments near this tile for US-101 underpass detection.
        let pad = 96.0;
        let elevated_hwy: Vec<&eo_street::city::Segment> = if streetscape {
            self.street
                .city
                .segments
                .iter()
                .filter(|seg| {
                    seg.separated
                        && matches!(seg.highway.as_str(), "motorway" | "motorway_link")
                        && seg.points.len() >= 2
                        && seg.points.iter().any(|p| {
                            p[0] >= x0 - pad && p[0] <= x1 + pad && p[1] >= z0 - pad && p[1] <= z1 + pad
                        })
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut geary_clr_portal_dirs: [bool; 2] = [false; 2];
        let mut geary_clr_advance_dirs: [bool; 2] = [false; 2];
        let mut geary_guide_dirs: [bool; 2] = [false; 2];
        let mut geary_gore_dirs: [bool; 2] = [false; 2];
        let mut geary_nostop_dirs: [bool; 2] = [false; 2];

        for &ei in &entry_ids {
            let e = &self.street.plan.entries[ei as usize];
            if e.structure_leg.is_some() || e.length < 12.0 {
                continue;
            }
            let seg = self.segment_of(e);
            let name = seg.street_name.as_str();
            let is_octavia = streetscape && name == "Octavia Boulevard";
            let is_hairball_hwy = streetscape && matches!(name, "Cesar Chavez Street" | "Bayshore Boulevard");
            let is_geary_underpass = fillmore_geary_signs && name == "Geary Boulevard" && !fillmore_bridges.is_empty();
            if !is_octavia && !is_hairball_hwy && !is_geary_underpass {
                continue;
            }

            // 1. Divided median twin-arm cobra-head poles (Cesar Chavez / Bayshore) and
            //    median double-globe twin-acorn lamp standards (Octavia Boulevard).
            //    (Geary Blvd / Fillmore underpass median fluted double-arm banner lamps are
            //    authored 1:1 in `eo_landmarks::fillmore_geary_detail`.)
            let spacing = f.lamp_spacing(self, ei as usize).unwrap_or(self.std.signal_view_min * 2.5);
            let step = if is_octavia { (spacing * 0.85).max(16.0) } else { spacing };
            let mut s = if is_octavia || is_hairball_hwy {
                e.s0() + step * 0.4
            } else {
                e.s1() + 1.0
            };
            while s <= e.s1() - step * 0.25 {
                let st = station_at(e, s, false);
                // Look for an opposing parallel carriageway of the same boulevard 4..20 m across.
                let mut opp_best: Option<(f64, [f64; 2])> = None;
                for &oj in &entry_ids {
                    if oj == ei {
                        continue;
                    }
                    let oe = &self.street.plan.entries[oj as usize];
                    if oe.structure_leg.is_some() || self.segment_of(oe).street_name != name {
                        continue;
                    }
                    let Some((os, _, olat)) = project(oe, st.x, st.z) else { continue };
                    let sep = olat.abs();
                    if !(4.0..=20.0).contains(&sep) {
                        continue;
                    }
                    let ost = station_at(oe, os, false);
                    let dot = st.tx * ost.tx + st.tz * ost.tz;
                    if dot > -0.65 {
                        continue;
                    }
                    // Use canonical ordering (`ei < oj` or midpoint check) so each divided pair
                    // emits median poles once cleanly.
                    let mx = 0.5 * (st.x + ost.x);
                    let mz = 0.5 * (st.z + ost.z);
                    if opp_best.is_none_or(|b| sep < b.0) {
                        opp_best = Some((sep, [mx, mz]));
                    }
                }
                if let Some((sep, mid)) = opp_best {
                    // On a divided arterial like Cesar Chavez (`bayshore_hairball` Pin ⑥), the
                    // concrete median island between opposing EB/WB carriageways is narrow (~1 m),
                    // so `mid` stands on the median centerline clear of both opposing lanes even
                    // if legacy ribbon half-widths approach `sep / 2`.
                    let clear_of_road = if is_hairball_hwy {
                        sep >= 5.5
                    } else {
                        self.roadway.hit(mid[0], mid[1], 0.25).is_none()
                    };
                    if eo_street::tile_key(mid[0], mid[1]) == key
                        && !placed_medians.iter().any(|p| (p[0] - mid[0]).hypot(p[1] - mid[1]) < step * 0.55)
                        && clear_of_road
                        && !self.roadway.ramp_hit(mid[0], mid[1], ramp_r)
                        && !self.street.buildings.contains(mid[0], mid[1])
                    {
                        let my = self.ground(mid[0], mid[1]);
                        let pole_h = if is_octavia { lamp_h_octavia + 0.5 } else { cobra_spec.height_m };
                        let blocked = clear.is_some_and(|sw| {
                            clearance::blocked(
                                sw,
                                &clearance::Extent { x: mid[0], z: mid[1], r: 0.45, y0: my, y1: my + pole_h },
                                None,
                            )
                        });
                        if !blocked {
                            if is_octavia {
                                // Double-globe (twin-acorn) cast-iron lamp standard along Octavia median.
                                let yaw = st.tx.atan2(st.tz);
                                let pos = [mid[0], my, mid[1]];
                                out.props.push(Prop {
                                    model: Model::LampEmbarcadero,
                                    pos,
                                    yaw,
                                    scale: [1.0, 1.0, 1.0],
                                    variant: 0,
                                    live: Live::None,
                                });
                                let (sy, cy) = yaw.sin_cos();
                                for arm_x in [-0.68_f64, 0.68_f64] {
                                    let head = [pos[0] + cy * arm_x, pos[1] + lamp_h_octavia, pos[2] - sy * arm_x];
                                    out.lights.push(f.luminaire(head, pos, lamp_h_octavia, Model::LampEmbarcadero));
                                }
                            } else {
                                // Galvanized twin-arm cobra-head pole along Cesar Chavez / Bayshore median
                                // (two back-to-back `Model::LampCobra` arms sharing one median shaft).
                                let yaw_a = st.nx.atan2(st.nz);
                                let yaw_b = yaw_a + std::f64::consts::PI;
                                let pos = [mid[0], my, mid[1]];
                                for yaw in [yaw_a, yaw_b] {
                                    out.props.push(Prop {
                                        model: Model::LampCobra,
                                        pos,
                                        yaw,
                                        scale: [1.0, 1.0, 1.0],
                                        variant: 0,
                                        live: Live::None,
                                    });
                                    let toward = [-yaw.sin(), -yaw.cos()];
                                    let head = [
                                        pos[0] + toward[0] * cobra_spec.reach_m,
                                        pos[1] + cobra_spec.height_m,
                                        pos[2] + toward[1] * cobra_spec.reach_m,
                                    ];
                                    out.lights.push(f.luminaire(head, pos, cobra_spec.height_m, Model::LampCobra));
                                }
                            }
                            placed_medians.push(mid);
                        }
                    }
                }
                s += step;
            }

            // 2. US-101 / Cesar Chavez underpass Caltrans green guide sign (`101 NORTH / RIGHT LANE`)
            //    and yellow CA MUTCD W12-2 clearance diamond (`15'-5"`), placed dynamically from the
            //    surveyed intersection of eastbound `Cesar Chavez Street` with US-101 ramps/bridges!
            if name == "Cesar Chavez Street" && !elevated_hwy.is_empty() && !(hwy_guide_placed && clr_diamond_placed) {
                let st_mid = station_at(e, e.length * 0.25, false);
                // Eastbound Cesar Chavez approaching US-101 (`tx > 0.5`).
                if st_mid.tx > 0.5 {
                    // Find the first elevated US-101 bridge/ramp crossing station along this entry.
                    let mut cross_s: Option<f64> = None;
                    let mut scan = 4.0;
                    while scan < e.length - 4.0 {
                        let p = station_at(e, scan, false);
                        let near_bridge = elevated_hwy.iter().any(|hseg| {
                            hseg.points.windows(2).any(|w| {
                                let (dx, dz) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
                                let l2 = dx * dx + dz * dz;
                                let t = if l2 > 1e-9 {
                                    (((p.x - w[0][0]) * dx + (p.z - w[0][1]) * dz) / l2).clamp(0.0, 1.0)
                                } else {
                                    0.0
                                };
                                (p.x - (w[0][0] + dx * t)).hypot(p.z - (w[0][1] + dz * t)) <= 12.0
                            })
                        });
                        if near_bridge {
                            cross_s = Some(scan);
                            break;
                        }
                        scan += 4.0;
                    }

                    if let Some(cs) = cross_s {
                        let facing_eb = |st: &eo_street::plan::Frame| (-st.tx).atan2(-st.tz);
                        let cap = self.std.overhead_name_cap;
                        let post_bottom = self.std.sign_mount_min;

                        // (a) Green Caltrans `"101 NORTH / RIGHT LANE"` guide sign on twin posts in
                        //     the median / gore upstream of the US-101 underpass.
                        if !hwy_guide_placed {
                            let gs = (cs - self.std.signal_approach_near_side * 4.5).max(e.s0() + 18.0);
                            if gs < e.s1() {
                                let st = station_at(e, gs, false);
                                let guide_w = cap * 7.2; // ~2.20 m (standard 84-in Caltrans guide panel)
                                let guide_h = cap * 5.0; // ~1.52 m (60-in panel)
                                let base_lat = e.half + self.std.sign_lateral_typical + guide_w * 0.50;
                                let mut candidates = Vec::new();
                                for extra in [0.0_f64, 1.8, 3.6] {
                                    let l = base_lat + extra;
                                    candidates.push((st.x + st.nx * l, st.z + st.nz * l));
                                    candidates.push((st.x - st.nx * l, st.z - st.nz * l));
                                }
                                for (gx, gz) in candidates {
                                    if eo_street::tile_key(gx, gz) != key {
                                        continue;
                                    }
                                    if self.roadway.hit(gx, gz, 0.15).is_some() || self.street.buildings.contains(gx, gz) {
                                        continue;
                                    }
                                    let gy = self.ground(gx, gz);
                                    let top = post_bottom + guide_h;
                                    if clear.is_some_and(|sw| {
                                        clearance::blocked(
                                            sw,
                                            &clearance::Extent { x: gx, z: gz, r: guide_w * 0.5, y0: gy, y1: gy + top },
                                            None,
                                        )
                                    }) {
                                        continue;
                                    }
                                    let yaw = facing_eb(&st);
                                    let (sy, cy) = yaw.sin_cos();
                                    // Twin galvanized posts supporting the guide sign panel.
                                    for leg_x in [-guide_w * 0.32, guide_w * 0.32] {
                                        let px = gx + cy * leg_x;
                                        let pz = gz - sy * leg_x;
                                        out.props.push(Prop {
                                            model: Model::SignPost,
                                            pos: [px, self.ground(px, pz), pz],
                                            yaw,
                                            scale: [1.3, (top - 0.15) as f32, 1.3],
                                            variant: 0,
                                            live: Live::None,
                                        });
                                    }
                                    out.fittings.push(signals::Fitting::NameSign {
                                        arm: [gx + sy * 0.05, gy + post_bottom + guide_h * 0.5, gz + cy * 0.05],
                                        yaw: 0.0,
                                        gap: [guide_w, guide_h],
                                        facing: yaw,
                                        legend: signals::HWY_101_NORTH_LEGEND.into(),
                                    });
                                    hwy_guide_placed = true;
                                    break;
                                }
                            }
                        }

                        // (b) Yellow CA MUTCD W12-2 `"15'-5\""` low-clearance diamond at the right
                        //     approach edge just upstream of the US-101 viaduct crossing.
                        if !clr_diamond_placed {
                            let ds = (cs - self.std.signal_approach_near_side * 1.6).max(e.s0() + 8.0);
                            if ds < e.s1() {
                                let st = station_at(e, ds, false);
                                let dia = cap * 3.0; // ~0.914 m (36-in standard W12-2 diamond)
                                let base_lat = e.half + self.std.sign_lateral_typical + dia * 0.35;
                                let mut candidates = Vec::new();
                                for extra in [0.0_f64, 1.5, 3.0] {
                                    let l = base_lat + extra;
                                    candidates.push((st.x + st.nx * l, st.z + st.nz * l));
                                    candidates.push((st.x - st.nx * l, st.z - st.nz * l));
                                }
                                for (dx, dz) in candidates {
                                    if eo_street::tile_key(dx, dz) != key {
                                        continue;
                                    }
                                    if self.roadway.hit(dx, dz, 0.15).is_some() || self.street.buildings.contains(dx, dz) {
                                        continue;
                                    }
                                    let dy = self.ground(dx, dz);
                                    let top = post_bottom + dia;
                                    if clear.is_some_and(|sw| {
                                        clearance::blocked(
                                            sw,
                                            &clearance::Extent { x: dx, z: dz, r: dia * 0.5, y0: dy, y1: dy + top },
                                            None,
                                        )
                                    }) {
                                        continue;
                                    }
                                    let yaw = facing_eb(&st);
                                    let (sy, cy) = yaw.sin_cos();
                                    out.props.push(Prop {
                                        model: Model::SignPost,
                                        pos: [dx, dy, dz],
                                        yaw,
                                        scale: [1.1, (top - 0.10) as f32, 1.1],
                                        variant: 0,
                                        live: Live::None,
                                    });
                                    out.fittings.push(signals::Fitting::NameSign {
                                        arm: [dx + sy * 0.05, dy + post_bottom + dia * 0.5, dz + cy * 0.05],
                                        yaw: 0.0,
                                        gap: [dia, dia],
                                        facing: yaw,
                                        legend: signals::CLR_15_5_LEGEND.into(),
                                    });
                                    clr_diamond_placed = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // 3. Geary Boulevard / Fillmore Street underpass signage (both EB & WB approaches):
            //    CA MUTCD W12-2 `CLR:14'-0"` yellow low-clearance diamonds (portal fascia + advance
            //    roadside post), `HWY:GEARY EXPRESSWAY` green guide signs, `NO LEFT TURN` (R3-2)
            //    gore nose regulatory plates, and `NO STOPPING ANY TIME` (`towAway`/`noParking`)
            //    frontage edge signs — derived dynamically from the surveyed Fillmore Bridge segment
            //    and `CaStandards`, automatically inheriting `--aged-signs` lean & weathering.
            if is_geary_underpass && seg.highway == "primary" {
                let dist_to_fillmore = |px: f64, pz: f64| -> f64 {
                    fillmore_bridges
                        .iter()
                        .flat_map(|b| b.points.windows(2))
                        .map(|w| roadway::seg_distance(px, pz, w[0], w[1]))
                        .fold(f64::INFINITY, f64::min)
                };
                let st_start = station_at(e, e.s0().min(e.length * 0.1), false);
                let st_end = station_at(e, e.length, false);
                let d_start = dist_to_fillmore(st_start.x, st_start.z);
                let d_end = dist_to_fillmore(st_end.x, st_end.z);

                // Approach entry whose terminal end meets the Fillmore Bridge portal (< 24 m away).
                if d_end < 24.0 && d_start > d_end + 15.0 {
                    let dir_idx = if st_end.tx >= 0.0 { 0usize } else { 1usize }; // 0 = EB, 1 = WB
                    let facing_oncoming = |st: &eo_street::plan::Frame| (-st.tx).atan2(-st.tz);
                    let cap = self.std.overhead_name_cap;
                    let post_bottom = self.std.sign_mount_min;
                    let post_r = self.js.consts["signPostRadiusM"].as_f64().unwrap_or(0.03);
                    let face_idx = |fname: &str| -> u16 {
                        self.js
                            .signs
                            .faces
                            .iter()
                            .position(|s| s == fname)
                            .or_else(|| self.js.signs.faces.iter().position(|s| s == "regulatory"))
                            .unwrap_or(0) as u16
                    };

                    // (a) Overhead portal-fascia CA MUTCD W12-2 `14'-0"` yellow low-clearance diamond
                    //     mounted cleanly above the approach lanes on the Fillmore Bridge fascia.
                    if !geary_clr_portal_dirs[dir_idx] {
                        let ps = (e.length - 0.6).max(e.s0());
                        let st = station_at(e, ps, false);
                        if eo_street::tile_key(st.x, st.z) == key {
                            let dia = cap * 3.0; // ~0.914 m (36-in W12-2 diamond)
                            let py = self.ground(st.x, st.z);
                            let yaw = facing_oncoming(&st);
                            let (sy, cy) = yaw.sin_cos();
                            // Centered cleanly over the approach portal at ~4.85 m above roadbed
                            // (sits directly on the Fillmore Bridge concrete fascia above the 14'-0" clearance).
                            out.fittings.push(signals::Fitting::NameSign {
                                arm: [st.x + sy * 0.12, py + 4.88, st.z + cy * 0.12],
                                yaw: 0.0,
                                gap: [dia, dia],
                                facing: yaw,
                                legend: signals::CLR_14_0_LEGEND.into(),
                            });
                            geary_clr_portal_dirs[dir_idx] = true;
                        }
                    }

                    // (b) Roadside advance CA MUTCD W12-2 `14'-0"` yellow low-clearance diamond
                    //     upstream of the portal on a galvanized sign post.
                    if !geary_clr_advance_dirs[dir_idx] {
                        let ds = (e.length - 20.0).max(e.s0() + 8.0);
                        if ds < e.length - 4.0 {
                            let st = station_at(e, ds, false);
                            let dia = cap * 3.0;
                            let base_lat = e.half + self.std.sign_lateral_typical + dia * 0.35;
                            let candidates = [
                                (st.x + st.nx * base_lat, st.z + st.nz * base_lat),
                                (st.x + st.nx * (base_lat + 1.2), st.z + st.nz * (base_lat + 1.2)),
                                (st.x - st.nx * base_lat, st.z - st.nz * base_lat),
                                (st.x - st.nx * (base_lat + 1.2), st.z - st.nz * (base_lat + 1.2)),
                            ];
                            for (dx, dz) in candidates {
                                if eo_street::tile_key(dx, dz) != key {
                                    continue;
                                }
                                if self.roadway.hit(dx, dz, 0.12).is_some()
                                    || self.street.buildings.contains(dx, dz)
                                {
                                    continue;
                                }
                                let dy = self.ground(dx, dz);
                                let top = post_bottom + dia;
                                if clear.is_some_and(|sw| {
                                    clearance::blocked(
                                        sw,
                                        &clearance::Extent {
                                            x: dx,
                                            z: dz,
                                            r: dia * 0.45,
                                            y0: dy,
                                            y1: dy + top,
                                        },
                                        None,
                                    )
                                }) {
                                    continue;
                                }
                                let yaw = facing_oncoming(&st);
                                let (sy, cy) = yaw.sin_cos();
                                let lean = signs::post_lean_xz(dx, dz);
                                let h_mid = post_bottom + dia * 0.5;
                                out.props.push(Prop {
                                    model: Model::SignPost,
                                    pos: [dx, dy, dz],
                                    yaw,
                                    scale: [1.05, (top - 0.10) as f32, 1.05],
                                    variant: signs::pack_post_lean_variant(lean),
                                    live: Live::None,
                                });
                                out.fittings.push(signals::Fitting::NameSign {
                                    arm: [
                                        dx + lean[0] * h_mid + sy * 0.05,
                                        dy + h_mid,
                                        dz + lean[1] * h_mid + cy * 0.05,
                                    ],
                                    yaw: 0.0,
                                    gap: [dia, dia],
                                    facing: yaw,
                                    legend: signals::CLR_14_0_LEGEND.into(),
                                });
                                geary_clr_advance_dirs[dir_idx] = true;
                                break;
                            }
                        }
                    }

                    // (c) Green `HWY:GEARY EXPRESSWAY` Caltrans guide panel on twin galvanized posts
                    //     upstream along the approach descent, centered cleanly on the raised
                    //     concrete center median when Fillmore-Geary detail is active (never in asphalt
                    //     and clear of the median cobra streetlamp poles at ±22 m / ±51.5 m).
                    if !geary_guide_dirs[dir_idx] {
                        let fg_on = eo_landmarks::fillmore_geary_detail::enabled();
                        let upstream_m = if fg_on {
                            if dir_idx == 0 { 24.0 } else { 82.0 }
                        } else {
                            44.0
                        };
                        let gs = (e.length - upstream_m).max(e.s0() + 14.0);
                        if gs < e.length - 12.0 {
                            let st = station_at(e, gs, false);
                            let guide_w = cap * 7.0; // ~2.13 m
                            let guide_h = cap * 4.8; // ~1.46 m
                            let road_y = self.street.surface_at(st.x, st.z, None);
                            let mut candidates = Vec::new();
                            if fg_on {
                                // Center squarely on the 1.90 m raised Geary concrete median (`lz = 0`):
                                // EB carriageway sits at `lz ≈ +7.05 m` (`st.nz > 0`), WB at `lz ≈ -5.95 m` (`st.nz < 0`).
                                // Both twin legs (`±0.68 m`) stay 100% inside the `[-0.95, +0.95]` concrete island.
                                let mid_lat = if st.nz > 0.0 { 7.05_f64 } else { 5.95_f64 };
                                for l in [mid_lat, mid_lat + 0.35, mid_lat - 0.35] {
                                    candidates.push((st.x - st.nx * l, st.z - st.nz * l));
                                }
                            } else {
                                let base_lat = e.half + self.std.sign_lateral_typical + guide_w * 0.52 + 0.95;
                                for extra in [0.0_f64, 1.4, 2.8] {
                                    let l = base_lat + extra;
                                    candidates.push((st.x + st.nx * l, st.z + st.nz * l));
                                    candidates.push((st.x - st.nx * l, st.z - st.nz * l));
                                }
                            }
                            for (gx, gz) in candidates {
                                if eo_street::tile_key(gx, gz) != key {
                                    continue;
                                }
                                if self.roadway.hit(gx, gz, 0.15).is_some()
                                    || self.street.buildings.contains(gx, gz)
                                {
                                    continue;
                                }
                                let gy = if fg_on {
                                    self.ground(gx, gz).max(road_y + 0.165)
                                } else {
                                    self.ground(gx, gz)
                                };
                                let guide_bottom = post_bottom + 0.45;
                                let top = guide_bottom + guide_h;
                                if clear.is_some_and(|sw| {
                                    clearance::blocked(
                                        sw,
                                        &clearance::Extent {
                                            x: gx,
                                            z: gz,
                                            r: guide_w * 0.5,
                                            y0: gy,
                                            y1: gy + top,
                                        },
                                        None,
                                    )
                                }) {
                                    continue;
                                }
                                let yaw = facing_oncoming(&st);
                                let (sy, cy) = yaw.sin_cos();
                                for leg_x in [-guide_w * 0.32, guide_w * 0.32] {
                                    let px = gx + cy * leg_x;
                                    let pz = gz - sy * leg_x;
                                    let py = if fg_on {
                                        self.ground(px, pz).max(road_y + 0.165)
                                    } else {
                                        self.ground(px, pz)
                                    };
                                    out.props.push(Prop {
                                        model: Model::SignPost,
                                        pos: [px, py, pz],
                                        yaw,
                                        scale: [1.25, (top - 0.15) as f32, 1.25],
                                        variant: 0,
                                        live: Live::None,
                                    });
                                }
                                out.fittings.push(signals::Fitting::NameSign {
                                    arm: [gx + sy * 0.05, gy + guide_bottom + guide_h * 0.5, gz + cy * 0.05],
                                    yaw: 0.0,
                                    gap: [guide_w, guide_h],
                                    facing: yaw,
                                    legend: signals::HWY_GEARY_EXPRESSWAY_LEGEND.into(),
                                });
                                geary_guide_dirs[dir_idx] = true;
                                break;
                            }
                        }
                    }

                    // (d) Gore nose `NO LEFT TURN` (R3-2) regulatory plate at the expressway/frontage
                    //     split (matching Photo 07 at Steiner/Geary & Photo 01 at Webster/Geary).
                    if !geary_gore_dirs[dir_idx] {
                        let ns = (e.length - 74.0).max(e.s0() + 10.0);
                        if ns < e.length - 24.0 {
                            let st = station_at(e, ns, false);
                            let pw = 0.61_f64; // CA MUTCD R3-2 24x24 in
                            let ph = 0.61_f64;
                            let fg_on = eo_landmarks::fillmore_geary_detail::enabled();
                            let road_y = self.street.surface_at(st.x, st.z, None);
                            let candidates = if fg_on {
                                // Plant cleanly on the raised concrete center median island (`lz = 0`),
                                // 100% clear of the flush inner asphalt lane.
                                let mid_lat = if st.nz > 0.0 { 7.05_f64 } else { 5.95_f64 };
                                [
                                    (st.x - st.nx * mid_lat, st.z - st.nz * mid_lat),
                                    (st.x - st.nx * (mid_lat + 0.35), st.z - st.nz * (mid_lat + 0.35)),
                                    (st.x - st.nx * (mid_lat - 0.35), st.z - st.nz * (mid_lat - 0.35)),
                                ]
                            } else {
                                let base_lat = e.half + self.std.sign_lateral_limited + 0.35;
                                [
                                    (st.x - st.nx * base_lat, st.z - st.nz * base_lat),
                                    (st.x - st.nx * (base_lat + 1.0), st.z - st.nz * (base_lat + 1.0)),
                                    (st.x + st.nx * base_lat, st.z + st.nz * base_lat),
                                ]
                            };
                            for (nx, nz) in candidates {
                                if eo_street::tile_key(nx, nz) != key {
                                    continue;
                                }
                                if self.roadway.hit(nx, nz, 0.12).is_some()
                                    || self.street.buildings.contains(nx, nz)
                                {
                                    continue;
                                }
                                let ny = if fg_on {
                                    self.ground(nx, nz).max(road_y + 0.165)
                                } else {
                                    self.ground(nx, nz)
                                };
                                let bottom = post_bottom;
                                let top = bottom + ph;
                                let yaw = facing_oncoming(&st);
                                let lean = signs::post_lean_xz(nx, nz);
                                let h_mid = bottom + ph * 0.5;
                                out.props.push(Prop {
                                    model: Model::SignPost,
                                    pos: [nx, ny, nz],
                                    yaw,
                                    scale: [1.0, top as f32, 1.0],
                                    variant: signs::pack_post_lean_variant(lean),
                                    live: Live::None,
                                });
                                out.props.push(Prop {
                                    model: Model::SignPlate,
                                    pos: [
                                        nx + lean[0] * h_mid + yaw.sin() * post_r,
                                        ny + h_mid,
                                        nz + lean[1] * h_mid + yaw.cos() * post_r,
                                    ],
                                    yaw,
                                    scale: [pw as f32, ph as f32, 1.0],
                                    variant: face_idx("noLeftTurn"),
                                    live: Live::None,
                                });
                                geary_gore_dirs[dir_idx] = true;
                                break;
                            }
                        }
                    }

                    // (e) `NO STOPPING ANY TIME` (`towAway`) curb regulation sign along the Geary
                    //     approach edge clear of the expressway travel lanes.
                    if !geary_nostop_dirs[dir_idx] {
                        let ts = (e.length - 30.0).max(e.s0() + 12.0);
                        if ts < e.length - 8.0 {
                            let st = station_at(e, ts, false);
                            let pw = 0.36_f64; // 12x18 in vertical regulatory plate (scaled slightly for legibility)
                            let ph = 0.54_f64;
                            let base_lat = e.half + self.std.sign_lateral_typical + 0.35;
                            let candidates = [
                                (st.x + st.nx * base_lat, st.z + st.nz * base_lat),
                                (st.x + st.nx * (base_lat + 1.2), st.z + st.nz * (base_lat + 1.2)),
                                (st.x - st.nx * base_lat, st.z - st.nz * base_lat),
                            ];
                            for (tx, tz) in candidates {
                                if eo_street::tile_key(tx, tz) != key {
                                    continue;
                                }
                                if self.roadway.hit(tx, tz, 0.12).is_some()
                                    || self.street.buildings.contains(tx, tz)
                                {
                                    continue;
                                }
                                let ty = self.ground(tx, tz);
                                let bottom = post_bottom;
                                let top = bottom + ph;
                                let yaw = facing_oncoming(&st);
                                let lean = signs::post_lean_xz(tx, tz);
                                let h_mid = bottom + ph * 0.5;
                                out.props.push(Prop {
                                    model: Model::SignPost,
                                    pos: [tx, ty, tz],
                                    yaw,
                                    scale: [1.0, top as f32, 1.0],
                                    variant: signs::pack_post_lean_variant(lean),
                                    live: Live::None,
                                });
                                out.props.push(Prop {
                                    model: Model::SignPlate,
                                    pos: [
                                        tx + lean[0] * h_mid + yaw.sin() * post_r,
                                        ty + h_mid,
                                        tz + lean[1] * h_mid + yaw.cos() * post_r,
                                    ],
                                    yaw,
                                    scale: [pw as f32, ph as f32, 1.0],
                                    variant: face_idx("towAway"),
                                    live: Live::None,
                                });
                                geary_nostop_dirs[dir_idx] = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    fn entry_props(&self, ei: u32) -> Arc<EntryProps> {
        if let Some(e) = self.entry_cache.lock().unwrap().get(&ei) {
            return e.clone();
        }
        let mut ep = EntryProps::default();
        let e = &self.street.plan.entries[ei as usize];
        pads::entry_pads(self, e, &mut ep.props);
        // the furniture walk (trees, palms and every other kind, lamps with their lights).
        let fe = self.furniture().entry(self, ei as usize);
        let first_prop = ep.props.len();
        ep.props.extend(fe.props.iter().copied());
        ep.held.extend(fe.held.iter().copied());
        ep.trees = fe.tree_fates.iter().map(|t| (t.id, (t.why == "placed").then_some(t.at))).collect();
        ep.walk_room_feet.extend(fe.items.iter().filter(|it| it.used_walk_room).map(|it| [it.x, it.z]));
        // (`--tree-basins` or `--streetscape`) a basin (plus flush cast-iron grate on commercial
        // corridors under `--streetscape`) under each street tree and palm on this ribbon's footways.
        if self.tree_basins || self.street.o.streetscape {
            basins::entry_basins(self, e, &fe.props, &mut ep.props);
        }
        ep.lights.extend(fe.lights.iter().copied());
        // (eo-app `--no-shared-poles` turns it off) a street light beside a trolley support pole
        // stands on the pole's spot instead, and holds its wires (`overhead::Overhead::lamp_moves`).
        if overhead::lamp_standards() {
            let f = self.furniture();
            for m in overhead::shared(self).lamp_moves(self, ei).iter() {
                let it = &fe.items[m.item];
                let from = [it.x, it.y, it.z];
                let Some((prop, light)) = f.moved_lamp(it, m.to) else { continue };
                if let Some(p) = ep.props[first_prop..].iter_mut().find(|p| p.model == prop.model && p.pos == from) {
                    *p = prop;
                }
                if let (Some(l), Some(nl)) = (ep.lights.iter_mut().find(|l| l.base == from), light) {
                    *l = nl;
                }
            }
        }
        // (`--no-signal-luminaires` off) a street light beside a signal mast pole stands on the
        // pole instead: its junction draws it (`signal_lamps`), this ribbon no longer.
        for m in signal_lamps::entry_moves(self, ei as usize) {
            if let Some(k) = ep.props[first_prop..].iter().position(|p| matches!(p.model, Model::LampCobra | Model::LampBanner) && p.pos == m.from) {
                ep.props.remove(first_prop + k);
            }
            ep.lights.retain(|l| l.base != m.from);
        }
        if overhead::chinatown() && grant_lamp_way(self.segment_of(e).street_id.as_deref()) {
            let f = self.furniture();
            let h = f.js.consts.lamp_head["column"].height_m;
            for p in &mut ep.props[first_prop..] {
                // A moved trolley support retains its full pole and arm.
                if p.model != Model::LampBanner || !fe.props.iter().any(|q| q.model == p.model && q.pos == p.pos) {
                    continue;
                }
                let Some(l) = ep.lights.iter_mut().find(|l| l.base == p.pos) else { continue };
                p.model = Model::LampHistoric;
                p.variant = GRANT_LAMP_VARIANT;
                let height = h * p.scale[1] as f64;
                *l = f.luminaire([p.pos[0], p.pos[1] + height, p.pos[2]], p.pos, height, p.model);
            }
        }
        ep.parked = parking::plan_entry(self, ei as usize);
        let ep = Arc::new(ep);
        let mut c = self.entry_cache.lock().unwrap();
        if c.len() > 4096 {
            c.clear();
        }
        c.insert(ei, ep.clone());
        ep
    }

    /// (`ground_plants`) The ground plants of ribbon `ei` for the switches that are on
    /// (none for a structure's leg), planned once from its props.
    pub fn entry_ground_plants(&self, ei: u32) -> Arc<Vec<ground_plants::GroundPlant>> {
        if let Some(p) = self.ground_cache.lock().unwrap().get(&ei) {
            return p.clone();
        }
        let e = &self.street.plan.entries[ei as usize];
        let mut out = vec![];
        if ground_plants::any() && e.structure_leg.is_none() {
            let ep = self.entry_props(ei);
            ground_plants::placement::plan_entry(self, e, &ep.props, &mut out);
        }
        let out = Arc::new(out);
        let mut c = self.ground_cache.lock().unwrap();
        if c.len() > 4096 {
            c.clear();
        }
        c.insert(ei, out.clone());
        out
    }

    /// (`ground_plants`) Every ground plant whose foot is in [x0, x1) x [z0, z1) (a props
    /// fine cell), from the ribbons of the street tiles round it, one per lattice cell of
    /// its species (the first ribbon's, in ribbon order), in a fixed order.
    pub fn ground_plants_in(&self, x0: f64, z0: f64, x1: f64, z1: f64) -> Vec<ground_plants::GroundPlant> {
        if !ground_plants::any() {
            return vec![];
        }
        let t = eo_street::STREET_TILE_M;
        let pad = 16.0;
        let mut entries: Vec<u32> = vec![];
        for tz in ((z0 - pad) / t).floor() as i32..=((z1 + pad) / t).floor() as i32 {
            for tx in ((x0 - pad) / t).floor() as i32..=((x1 + pad) / t).floor() as i32 {
                if let Some(tile) = self.street.tiles.get(&(tx, tz)) {
                    entries.extend(tile.spans.iter().map(|s| s.0));
                }
            }
        }
        entries.sort_unstable();
        entries.dedup();
        let table = ground_plants::table();
        let halo = if ground_plants::native_grass() { ground_plants::spacing::diameter() } else { 0.0 };
        let mut taken = std::collections::HashSet::new();
        let mut out = vec![];
        for ei in entries {
            for p in self.entry_ground_plants(ei).iter() {
                if p.pos[0] < x0 - halo || p.pos[0] >= x1 + halo || p.pos[2] < z0 - halo || p.pos[2] >= z1 + halo {
                    continue;
                }
                let c = ground_plants::cell_of(&table[p.species as usize], p.pos[0], p.pos[2]);
                if taken.insert((p.species, c.0, c.1)) {
                    out.push(*p);
                }
            }
        }
        if halo > 0.0 {
            ground_plants::spacing::separate(&mut out, halo);
            out.retain(|p| p.pos[0] >= x0 && p.pos[0] < x1 && p.pos[2] >= z0 && p.pos[2] < z1);
        }
        if ground_plants::on(ground_plants::AREAS) {
            ground_plants::areas::plant(self, [x0, z0, x1, z1], &mut out);
        }
        out
    }

    /// The street-furniture walk's world (its JS export and the frontage attributes of the
    /// city's buildings, read on first use). // props2
    pub fn furniture(&self) -> &Arc<furniture::Furniture> {
        self.furniture.get_or_init(|| Arc::new(furniture::Furniture::new(self).expect("street furniture world")))
    }

    /// Build the furniture world from buildings already loaded (skips reading the city again). // props2
    pub fn install_furniture(&self, buildings: &[eo_data::Building]) -> Result<()> {
        let f = furniture::Furniture::with_buildings(self, furniture::data::FurnitureJs::load()?, buildings)?;
        let _ = self.furniture.set(Arc::new(f));
        Ok(())
    }

    /// The drawn street surface (paving, else the ground carpet, or the
    /// street ground where it is drawn over the carpet: eo-street `ground`,
    /// `--street-ground`) at (x, z).
    pub fn ground(&self, x: f64, z: f64) -> f64 {
        let y = self.street.surface_at(x, z, None);
        if self.street.paved_at(x, z).is_some() {
            return y;
        }
        self.street.overlay_height(x, z).map_or(y, |o| y.max(o))
    }

    /// `sidewalkBand(seg, side, o, clear)`.
    /// When `--streetscape` is enabled, consumes the layout's authoritative
    /// `CorridorRoadsideBand` zones directly from `eo-streetscape` instead of
    /// guessing a band; falls back cleanly to legacy computation when off.
    pub fn band(&self, e: &Entry, side: f64, clear_width: f64) -> Option<Band> {
        if self.street.o.streetscape {
            if let Some(band) = self.streetscape_band(e, side, clear_width) {
                return Some(band);
            }
        }
        let o = &self.street.o;
        let walk = if side > 0.0 { e.walks[0] } else { e.walks[1] };
        if !(walk >= o.min_sidewalk_width) {
            return None;
        }
        let inner = e.half + o.curb_top_width;
        let outer = e.half + walk;
        let usable = outer - inner;
        if !(usable > 0.25) {
            return None;
        }
        let clear = usable.min(clear_width.max(self.std.throughway_min));
        Some(Band { side, walk, inner, outer, usable, clear })
    }

    /// Authoritative `eo-streetscape` roadside zone band for run `e` on `side` (+1 / -1),
    /// anchored in `Entry`'s drawn kerb/footway coordinate frame (`e.half` and `e.walks`)
    /// so `eo-props` consumers (`furniture`, `trees`, `overhead`) never shift into the drawn
    /// carriageway or building footprints and keep the full furnishing zone (`b.outer - b.clear`).
    pub fn streetscape_band(&self, e: &Entry, side: f64, clear_width: f64) -> Option<Band> {
        let o = &self.street.o;
        let drawn_walk = if side > 0.0 { e.walks[0] } else { e.walks[1] };
        if !(drawn_walk >= o.min_sidewalk_width) {
            return None;
        }
        let seg = self.segment_of(e);
        let way_id = seg.street_id.as_deref().unwrap_or(&seg.id);
        let st = station_at(e, e.length * 0.5, false);
        let mid = [st.x, st.z];
        let tk = eo_street::tile_key(mid[0], mid[1]);
        let sw = self.street.streetscape_tile(tk)?;
        let norm = way_id.strip_prefix("sf-street-").unwrap_or(way_id);
        let want_side: i8 = if side > 0.0 { 1 } else { -1 };

        // Align `Entry` tangent polarity with the matching `eo-streetscape` corridor:
        // both `eo-street::frame_at` and `eo-streetscape::right_normal` map `+1` to
        // `(-dz, dx)`, so side polarity flips iff corridor direction opposes `e.points`.
        let b = sw
            .access
            .bands
            .iter()
            .filter_map(|b| {
                let matches_way = b.source_way_ids.iter().any(|id| {
                    let base = id.split(":e").next().unwrap_or(id);
                    base == way_id || base == norm || base.strip_prefix("sf-street-") == Some(norm)
                });
                if !matches_way {
                    return None;
                }
                let (aligned_side, best_d2) = sw
                    .network
                    .corridors
                    .iter()
                    .find(|c| c.id == b.corridor_id && c.points.len() >= 2)
                    .map(|c| {
                        let mut best_d2 = f64::INFINITY;
                        let mut c_dir = [0.0, 0.0];
                        for w in c.points.windows(2) {
                            let (dx, dz) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
                            let l2 = dx * dx + dz * dz;
                            if l2 < 1e-12 {
                                continue;
                            }
                            let t = (((mid[0] - w[0][0]) * dx + (mid[1] - w[0][1]) * dz) / l2).clamp(0.0, 1.0);
                            let (qx, qz) = (w[0][0] + dx * t, w[0][1] + dz * t);
                            let d2 = (mid[0] - qx).powi(2) + (mid[1] - qz).powi(2);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                c_dir = [dx, dz];
                            }
                        }
                        let dot = st.tx * c_dir[0] + st.tz * c_dir[1];
                        (if dot < 0.0 { -b.side } else { b.side }, best_d2)
                    })
                    .unwrap_or((b.side, f64::INFINITY));
                (aligned_side == want_side).then_some((best_d2, b))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, b)| b)?;

        let band_walk = (b.frontage_outer_m - b.kerb_offset_m).max(0.0);
        if !(band_walk >= o.min_sidewalk_width) {
            return None;
        }

        // Anchor into `Entry`'s drawn kerb/footway coordinate frame (`e.half` + `drawn_walk`)
        // and keep `Band.clear` as the minimum required pedestrian clear throughway
        // (not the residual `SidewalkThroughway` strip width).
        let walk = drawn_walk;
        let inner = e.half + o.curb_top_width;
        let outer = e.half + walk;
        let usable = outer - inner;
        if !(usable > 0.25) {
            return None;
        }
        let clear = usable.min(clear_width.max(self.std.throughway_min));
        Some(Band { side, walk, inner, outer, usable, clear })
    }

    /// Direct access to solved `eo-streetscape` roadside zones (trees, planting strips,
    /// hedges, fences, walls, guardrails, bollards) for tile `key` when `--streetscape` is on.
    pub fn streetscape_roadside_zones(&self, key: (i32, i32)) -> Vec<eo_streetscape::access::RoadsideZone> {
        self.street
            .streetscape_tile(key)
            .map(|sw| sw.access.roadside_zones.clone())
            .unwrap_or_default()
    }

    pub fn segment_of(&self, e: &Entry) -> &eo_street::city::Segment {
        &self.street.city.segments[e.road]
    }
}

/// The street world as eo-app builds it (tests, examples, census).
pub fn load_street_world(paths: &eo_data::DataPaths) -> Result<Arc<StreetWorld>> {
    let city = eo_data::City::load(paths)?;
    let grid = Arc::new(eo_data::ElevationGrid::load(paths)?);
    let o = eo_street::StreetOptions::load()?;
    let sc = eo_street::StreetCity::load()?;
    let plan = eo_street::plan::build_plan(&sc, &o);
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let lift = o.open_ground_lift;
    Ok(Arc::new(StreetWorld::from_plan(o, sc, plan, eo_street::Terrain { grid, carpet_lift: lift }, eo_street::BuildingIndex::new(rings))))
}

/// The whole props world from the repo's data.
pub fn load_world(paths: &eo_data::DataPaths) -> Result<PropsWorld> {
    let street = load_street_world(paths)?;
    let std = Standards::load(&CaStandards::load(paths)?)?;
    Ok(PropsWorld::new(street, Arc::new(JsProps::load()?), std))
}

/// `streetStationAt(seg, s, allowMiter)`.
pub fn station_at(e: &Entry, s: f64, miter: bool) -> Frame {
    frame_at(&e.points, &e.cum, s.clamp(0.0, e.length), miter)
}

/// `projectPointOntoSegment` (street-furniture.js): station, distance and lateral (+n positive).
pub fn project(e: &Entry, x: f64, z: f64) -> Option<(f64, f64, f64)> {
    let mut station = 0.0;
    let mut best = f64::INFINITY;
    for i in 0..e.points.len().saturating_sub(1) {
        let (a, b) = (e.points[i], e.points[i + 1]);
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dz * dz;
        if l2 < 1e-9 {
            continue;
        }
        let t = (((x - a[0]) * dx + (z - a[1]) * dz) / l2).clamp(0.0, 1.0);
        let d = (x - (a[0] + dx * t)).hypot(z - (a[1] + dz * t));
        if d >= best {
            continue;
        }
        best = d;
        station = e.cum[i] + l2.sqrt() * t;
    }
    if !best.is_finite() {
        return None;
    }
    let st = station_at(e, station, false);
    Some((station, best, (x - st.x) * st.nx + (z - st.z) * st.nz))
}

/// `streetRandom(seed)`: the JS street's seeded 0..1 stream (mulberry32 on FNV-1a).
pub struct StreetRandom(u32);

impl StreetRandom {
    pub fn new(seed: &str) -> Self {
        StreetRandom(eo_street::hash32(seed).wrapping_add(0x6d2b79f5))
    }
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b79f5);
        let t = self.0;
        let mut r = (t ^ (t >> 15)).wrapping_mul(1 | t);
        r = r.wrapping_add((r ^ (r >> 7)).wrapping_mul(61 | r)) ^ r;
        (r ^ (r >> 14)) as f64 / 4294967296.0
    }
}

/// `pickWeighted(list, draw, weightOf)` (vehicle-catalogue.js).
pub fn pick_weighted<T>(list: &[T], draw: f64, weight: impl Fn(&T) -> f64) -> Option<&T> {
    let total: f64 = list.iter().map(|e| weight(e).max(0.0)).sum();
    if !(total > 0.0) {
        return list.first();
    }
    let mut t = draw.clamp(0.0, 0.999999) * total;
    for e in list {
        t -= weight(e).max(0.0);
        if t <= 0.0 {
            return Some(e);
        }
    }
    list.last()
}

/// Seconds a plan for every tile takes, and counts (census / tests).
pub fn census(w: &PropsWorld, keys: &[(i32, i32)]) -> (HashMap<Model, usize>, usize) {
    let mut by = HashMap::new();
    let mut parked = 0;
    for &k in keys {
        let t = w.plan_tile(k);
        for p in &t.props {
            *by.entry(p.model).or_insert(0) += 1;
        }
        parked += t.parked.len();
    }
    (by, parked)
}

#[cfg(test)]
mod streetscape_hook_tests {
    use super::*;

    #[test]
    fn streetscape_zone_hook_stays_inert_when_off_and_supplies_bands_when_on() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
        let rings: Vec<Vec<[f64; 2]>> = city
            .buildings
            .iter()
            .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
            .collect();

        // Off (default legacy): streetscape_roadside_zones is empty.
        let o_off = eo_street::StreetOptions::load().unwrap();
        assert!(!o_off.streetscape, "--streetscape must be opt-in (off by default)");
        let lift = o_off.open_ground_lift;
        let sw_off = Arc::new(StreetWorld::build(
            o_off,
            eo_street::StreetCity::load().unwrap(),
            eo_street::Terrain { grid: grid.clone(), carpet_lift: lift },
            eo_street::BuildingIndex::new(rings.clone()),
        ));
        let std = Standards::load(&CaStandards::load(&paths).unwrap()).unwrap();
        let js = Arc::new(JsProps::load().unwrap());
        let pw_off = PropsWorld::new(sw_off, js.clone(), std.clone());
        let sample_key = pw_off.street.tile_keys().into_iter().next().unwrap();
        assert!(pw_off.streetscape_roadside_zones(sample_key).is_empty());

        // On (`--streetscape`): streetscape_band returns authoritative bands anchored in Entry's
        // drawn kerb/footway frame, and Hero Corridor props stay at full parity with legacy off!
        let mut o_on = eo_street::StreetOptions::load().unwrap();
        o_on.streetscape = true;
        let sw_on = Arc::new(StreetWorld::build(
            o_on,
            eo_street::StreetCity::load().unwrap(),
            eo_street::Terrain { grid, carpet_lift: lift },
            eo_street::BuildingIndex::new(rings),
        ));
        let pw_on = PropsWorld::new(sw_on, js, std);
        let mut hits = 0usize;
        for e in pw_on.street.plan.entries.iter().take(60) {
            if pw_on.streetscape_band(e, 1.0, 1.5).is_some() {
                hits += 1;
                let b = pw_on.band(e, 1.0, 1.5).unwrap();
                assert!(b.usable > 0.25 && b.clear >= pw_on.std.throughway_min.min(b.usable));
            }
            if hits >= 5 {
                break;
            }
        }
        assert!(hits >= 5, "expected eo-props to consume authoritative eo-streetscape bands");

        // Locate the Ferry Building / downtown east terminus of Market Street (Hero Corridor origin).
        let anchor = pw_on
            .street
            .plan
            .entries
            .iter()
            .filter(|e| pw_on.segment_of(e).street_name == "Market Street")
            .flat_map(|e| e.points.iter().copied())
            .max_by(|a, b| a[0].total_cmp(&b[0]))
            .expect("Market Street must exist in street plan");

        let hero_streets = ["Market Street", "California Street", "The Embarcadero"];
        let mut hero_tiles: std::collections::BTreeSet<(i32, i32)> = std::collections::BTreeSet::new();
        let mut per_street_band_hits = [0usize; 3];
        let mut wide_commercial_checked = 0usize;

        for e in &pw_on.street.plan.entries {
            let name = pw_on.segment_of(e).street_name.as_str();
            let Some(si) = hero_streets.iter().position(|&s| s == name) else { continue };
            let mid = station_at(e, e.length * 0.5, false);
            if (mid.x - anchor[0]).hypot(mid.z - anchor[1]) > 500.0 {
                continue;
            }
            hero_tiles.insert(eo_street::tile_key(mid.x, mid.z));
            for side in [1.0, -1.0] {
                let walk = if side > 0.0 { e.walks[0] } else { e.walks[1] };
                if let Some(b) = pw_on.streetscape_band(e, side, 1.05) {
                    per_street_band_hits[si] += 1;
                    assert!(
                        b.inner >= e.half + pw_on.street.o.curb_top_width - 1e-6,
                        "{name} side={side}: band.inner ({}) fell inside drawn kerb ({})",
                        b.inner,
                        e.half + pw_on.street.o.curb_top_width
                    );
                    assert!(
                        b.outer <= e.half + walk + 1e-6,
                        "{name} side={side}: band.outer ({}) exceeded drawn footway ({})",
                        b.outer,
                        e.half + walk
                    );
                    if walk >= 3.0 {
                        wide_commercial_checked += 1;
                        assert!(
                            b.outer - b.clear > b.inner + 0.12,
                            "{name} side={side}: furnishing strip collapsed (inner={}, outer={}, clear={})",
                            b.inner,
                            b.outer,
                            b.clear
                        );
                    }
                }
            }
        }
        for (si, name) in hero_streets.iter().enumerate() {
            assert!(
                per_street_band_hits[si] > 0,
                "expected streetscape_band hits on Hero Corridor street {name}"
            );
        }
        assert!(wide_commercial_checked > 0, "expected wide commercial sidewalks on Hero Corridor");
        assert!(!hero_tiles.is_empty(), "expected Hero Corridor tiles");

        // Install furniture + overhead on both worlds and verify zero mass prop drop across Hero Corridor tiles.
        pw_off.install_furniture(&city.buildings).unwrap();
        pw_on.install_furniture(&city.buildings).unwrap();
        overhead::install(&pw_off, overhead::DropBuilding::from_city(&city.buildings)).unwrap();
        overhead::install(&pw_on, overhead::DropBuilding::from_city(&city.buildings)).unwrap();

        #[derive(Default, Debug, PartialEq, Eq)]
        struct HeroCounts {
            trees: usize,
            meters: usize,
            bins: usize,
            signs: usize,
            lamps: usize,
            lights: usize,
            total_props: usize,
            overhead_poles: usize,
            overhead_signs: usize,
        }
        let tally = |pw: &PropsWorld| -> HeroCounts {
            let mut c = HeroCounts::default();
            for &tk in &hero_tiles {
                let tp = pw.plan_tile(tk);
                c.total_props += tp.props.len();
                c.lights += tp.lights.len();
                for p in &tp.props {
                    match p.model {
                        Model::Tree | Model::Palm => c.trees += 1,
                        Model::ParkingMeter | Model::PayStation => c.meters += 1,
                        Model::WasteBin => c.bins += 1,
                        Model::SignPole | Model::BusStopFlag | Model::SignPost => c.signs += 1,
                        Model::LampHistoric | Model::LampBanner | Model::LampCobra | Model::LampEmbarcadero => c.lamps += 1,
                        _ => {}
                    }
                }
                let ov = overhead::plan_tile(pw, tk);
                c.overhead_poles += ov.poles.len();
                c.overhead_signs += ov.signs.len();
            }
            c
        };

        let off = tally(&pw_off);
        let on = tally(&pw_on);
        eprintln!("Hero Corridor ({} tiles) off={off:?} on={on:?}", hero_tiles.len());
        assert!(off.trees > 0 && off.meters > 0 && off.bins > 0 && off.signs > 0 && off.lamps > 0 && off.lights > 0);
        assert!(off.overhead_poles > 0);
        assert_eq!(on.trees, off.trees, "--streetscape must not drop Hero Corridor trees");
        assert_eq!(on.meters, off.meters, "--streetscape must not drop Hero Corridor parking meters");
        assert_eq!(on.bins, off.bins, "--streetscape must not drop Hero Corridor waste bins");
        assert!(
            on.signs >= off.signs,
            "--streetscape must preserve every Hero Corridor surveyed sign post (on={} < off={})",
            on.signs,
            off.signs
        );
        assert_eq!(on.lamps, off.lamps, "--streetscape must not drop Hero Corridor street lamp poles");
        assert_eq!(on.lights, off.lights, "--streetscape must not drop or orphan Hero Corridor street lights");
        assert_eq!(on.overhead_poles, off.overhead_poles, "--streetscape must not drop Hero Corridor overhead poles");
        assert_eq!(on.overhead_signs, off.overhead_signs, "--streetscape must not drop Hero Corridor overhead signs");
        assert!(
            on.total_props >= off.total_props,
            "--streetscape must maintain full Hero Corridor prop coverage (on={} < off={})",
            on.total_props,
            off.total_props
        );

        // Verify `--no-procedural-signs` kill switch restores exact Hero Corridor sign & prop parity.
        let mut o_no_proc = eo_street::StreetOptions::load().unwrap();
        o_no_proc.streetscape = true;
        o_no_proc.procedural_signs = false;
        let sw_no_proc = Arc::new(StreetWorld::build(
            o_no_proc,
            eo_street::StreetCity::load().unwrap(),
            eo_street::Terrain { grid: pw_off.street.terrain.grid.clone(), carpet_lift: lift },
            eo_street::BuildingIndex::new(pw_off.street.buildings.rings.clone()),
        ));
        sw_no_proc.copy_streetscape_topology_from(&pw_on.street);
        let pw_no_proc = PropsWorld::new(sw_no_proc, pw_off.js.clone(), pw_off.std.clone());
        pw_no_proc.install_furniture(&city.buildings).unwrap();
        let no_proc = tally(&pw_no_proc);
        assert_eq!(
            no_proc.signs, off.signs,
            "--no-procedural-signs must restore exact Hero Corridor sign post count"
        );
    }

    #[test]
    fn streetscape_regional_signals_support_us_eu_and_jp_styles() {
        use eo_data::standards::SignalPlacementStyle;
        use eo_data::street_contract::{SignalHeadKind, SignalHeadSpec};

        let paths = eo_data::DataPaths::discover().unwrap();
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
        let mut o = eo_street::StreetOptions::load().unwrap();
        o.streetscape = true;
        let lift = o.open_ground_lift;
        let sw = Arc::new(StreetWorld::build(
            o,
            eo_street::StreetCity {
                segments: vec![],
                intersections: vec![],
                crossings: vec![],
                crossing_nodes: vec![],
                continental: vec![],
            },
            eo_street::Terrain { grid, carpet_lift: lift },
            eo_street::BuildingIndex::new(vec![]),
        ));
        let std = Standards::load(&CaStandards::load(&paths).unwrap()).unwrap();
        let js = Arc::new(JsProps::load().unwrap());
        let pw = PropsWorld::new(sw, js, std);

        let specs = vec![
            // US far-side mast arm
            SignalHeadSpec {
                id: 1,
                junction_id: 100,
                kind: SignalHeadKind::VehicleVertical3,
                placement: SignalPlacementStyle::FarSideMastArm,
                pole_pos_3d: [10.0, 0.0, 10.0],
                head_pos_3d: [16.0, 5.8, 10.0],
                face_yaw_rad: 0.0,
                arm_length_m: 6.0,
                lens_order: [0, 1, 2],
                lane_ids: vec![1],
                phase_ids: vec![0],
                level_id: 0,
            },
            // EU near-side pole (no mast arm)
            SignalHeadSpec {
                id: 2,
                junction_id: 200,
                kind: SignalHeadKind::VehicleVertical3,
                placement: SignalPlacementStyle::NearSidePole,
                pole_pos_3d: [40.0, 0.0, 10.0],
                head_pos_3d: [40.0, 2.8, 10.0],
                face_yaw_rad: 0.0,
                arm_length_m: 0.0,
                lens_order: [0, 1, 2],
                lane_ids: vec![2],
                phase_ids: vec![0],
                level_id: 0,
            },
            // JP horizontal overhead (lens_order [2, 1, 0])
            SignalHeadSpec {
                id: 3,
                junction_id: 300,
                kind: SignalHeadKind::VehicleHorizontal3,
                placement: SignalPlacementStyle::HorizontalOverhead,
                pole_pos_3d: [70.0, 0.0, 10.0],
                head_pos_3d: [75.0, 5.5, 10.0],
                face_yaw_rad: 0.0,
                arm_length_m: 5.0,
                lens_order: [2, 1, 0],
                lane_ids: vec![3],
                phase_ids: vec![0],
                level_id: 0,
            },
        ];

        let props = signals::plan_streetscape_signal_specs(&pw, &specs);
        let poles: Vec<_> = props.iter().filter(|p| p.model == Model::SignalPole).collect();
        let arms: Vec<_> = props.iter().filter(|p| p.model == Model::MastArm).collect();
        let heads: Vec<_> = props.iter().filter(|p| p.model == Model::SignalHead).collect();
        assert_eq!(poles.len(), 3, "US + EU + JP should emit 3 poles");
        assert_eq!(arms.len(), 2, "US + JP emit mast arms; EU near-side pole omits mast arm");
        assert_eq!(heads.len(), 3, "US + EU + JP should emit 3 signal heads");
        assert!(poles.iter().any(|p| p.variant == 0), "EU near-side pole uses variant=0");
        assert!(heads.iter().any(|h| h.variant == 2), "EU near-side head uses near-side variant=2");
        assert!(
            heads.iter().any(|h| h.scale[0] > h.scale[1]),
            "JP horizontal overhead head must preserve wide horizontal aspect"
        );

        // `bayshore_us101` (2026-12-08): heads solved on a grade-separated deck (`level_id != 0`)
        // were seated at the contract's deck height over the ground street, in the air (the deck
        // is `eo-structures`', not drawn on the ground tiles): they make no props.
        let mut deck = specs[0].clone();
        deck.id = 4;
        deck.level_id = 2;
        deck.pole_pos_3d = [100.0, 14.0, 10.0];
        deck.head_pos_3d = [106.0, 19.8, 10.0];
        let mut tunnel = specs[1].clone();
        tunnel.id = 5;
        tunnel.level_id = -1;
        assert!(signals::plan_streetscape_signal_specs(&pw, &[deck.clone(), tunnel]).is_empty());
        let mixed = signals::plan_streetscape_signal_specs(&pw, &[specs[0].clone(), deck]);
        assert_eq!(mixed.iter().filter(|p| p.model == Model::SignalPole).count(), 1, "only the ground pole");
        assert!(mixed.iter().all(|p| (p.pos[0] - 100.0).abs() > 1.0), "nothing at the deck head");
    }

    #[test]
    fn streetscape_procedural_signs_fill_gaps_and_respect_kill_switch() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
        let rings: Vec<Vec<[f64; 2]>> = city
            .buildings
            .iter()
            .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
            .collect();
        let std = Standards::load(&CaStandards::load(&paths).unwrap()).unwrap();
        let js = Arc::new(JsProps::load().unwrap());

        let mut o_on = eo_street::StreetOptions::load().unwrap();
        o_on.streetscape = true;
        o_on.procedural_signs = true;
        let lift = o_on.open_ground_lift;
        let sw_on = Arc::new(StreetWorld::build(
            o_on,
            eo_street::StreetCity::load().unwrap(),
            eo_street::Terrain { grid: grid.clone(), carpet_lift: lift },
            eo_street::BuildingIndex::new(rings.clone()),
        ));
        sw_on.prebuild_streetscape_topology(Some(&city));
        let pw_on = PropsWorld::new(sw_on.clone(), js.clone(), std.clone());

        let mut o_no_proc = eo_street::StreetOptions::load().unwrap();
        o_no_proc.streetscape = true;
        o_no_proc.procedural_signs = false;
        let sw_no_proc = Arc::new(StreetWorld::build(
            o_no_proc,
            eo_street::StreetCity::load().unwrap(),
            eo_street::Terrain { grid, carpet_lift: lift },
            eo_street::BuildingIndex::new(rings),
        ));
        sw_no_proc.copy_streetscape_topology_from(&sw_on);
        let pw_no_proc = PropsWorld::new(sw_no_proc, js, std);

        let sample_tiles = [(-1, 2), (0, 2), (14, -13)];
        let mut proc_added = 0usize;
        for tk in sample_tiles {
            let base = signs::plan_tile(&pw_on, tk);
            let existing: Vec<[f64; 2]> = base
                .iter()
                .filter(|p| matches!(p.model, Model::SignPole | Model::SignPost))
                .map(|p| [p.pos[0], p.pos[2]])
                .collect();
            let extra_on = signs::plan_streetscape_signs(&pw_on, tk, &existing);
            let extra_off = signs::plan_streetscape_signs(&pw_no_proc, tk, &existing);
            proc_added += extra_on
                .iter()
                .filter(|p| matches!(p.model, Model::SignPole | Model::SignPost))
                .count();
            assert!(
                extra_off.is_empty(),
                "tile {tk:?}: --no-procedural-signs must suppress all procedural sign emission"
            );
        }
        assert!(
            proc_added > 0,
            "expected procedural signs to fill gaps behind SF surveyed inventory across Market/Van Ness & downtown"
        );
    }

    #[test]
    fn streetscape_round1_signs_grates_and_sf_corridor_identity() {
        // the global creator's props switches eo-app turns on with `--streetscape`
        signal_poles::set_corridor_finishes(true);
        signal_poles::set_fit_name_blades(true);
        sign_atlas::art::set_fallback(true);
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
        let rings: Vec<Vec<[f64; 2]>> = city
            .buildings
            .iter()
            .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
            .collect();
        let std = Standards::load(&CaStandards::load(&paths).unwrap()).unwrap();
        let js = Arc::new(JsProps::load().unwrap());

        let mut o = eo_street::StreetOptions::load().unwrap();
        o.streetscape = true;
        o.procedural_signs = true;
        let lift = o.open_ground_lift;
        let sw = Arc::new(StreetWorld::build(
            o,
            eo_street::StreetCity::load().unwrap(),
            eo_street::Terrain { grid, carpet_lift: lift },
            eo_street::BuildingIndex::new(rings),
        ));
        sw.prebuild_streetscape_topology(Some(&city));
        let pw = PropsWorld::new(sw.clone(), js.clone(), std);

        // 1. Embarcadero & Mission (18, -14): teal finish (0), zero arterial W17-1 SPEED HUMP
        //    signs, zero sign posts on tactile curb ramps, and green overhead street-name blades!
        assert_eq!(
            signal_poles::finish_at(2357.4, -1738.2),
            0,
            "Embarcadero & Mission signal poles must take SF verdigris/teal painted finish (0)"
        );
        assert_eq!(
            signal_poles::finish_at(1190.0, 3210.0),
            1,
            "US-101 / Cesar Chavez signal poles must take bare galvanised finish (1)"
        );
        let legends = signals::name_sign_legends(&sw);
        assert!(legends.windows(2).all(|w| w[0] < w[1]), "name_sign_legends must stay strictly sorted");
        assert!(legends.binary_search(&"THE EMBARCADERO".to_string()).is_ok());
        assert!(legends.binary_search(&"MISSION ST".to_string()).is_ok());
        assert!(legends.binary_search(&signals::HWY_101_NORTH_LEGEND.to_string()).is_ok());
        assert!(legends.binary_search(&signals::CLR_15_5_LEGEND.to_string()).is_ok());

        let warn_face = js.signs.faces.iter().position(|f| f == "warning").expect("warning face") as u16;
        let emb_tile = pw.plan_tile((18, -14));
        let emb_warn = emb_tile
            .props
            .iter()
            .filter(|p| p.model == Model::SignPlate && p.variant == warn_face && signs::is_major_arterial_at(&pw, p.pos[0], p.pos[2]))
            .count();
        assert_eq!(
            emb_warn, 0,
            "major arterial intersections on Embarcadero & Mission (18, -14) must never emit W17-1 SPEED HUMP signs"
        );
        let sign_posts_on_ramps = emb_tile
            .props
            .iter()
            .filter(|p| matches!(p.model, Model::SignPost | Model::SignPole))
            .filter(|p| sw.streetscape_on_curb_ramp_or_crosswalk_apron_at(p.pos[0], p.pos[2], 0.25))
            .count();
        assert_eq!(
            sign_posts_on_ramps, 0,
            "no sign post may stand on a yellow tactile curb ramp or crosswalk apron in Embarcadero & Mission"
        );
        let emb_blades: Vec<&str> = emb_tile
            .fittings
            .iter()
            .filter_map(|f| match f {
                signals::Fitting::NameSign { legend, .. } => Some(legend.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            emb_blades.iter().any(|&l| l == "THE EMBARCADERO" || l == "MISSION ST"),
            "Embarcadero & Mission must emit green overhead street-name blades, got {emb_blades:?}"
        );

        // 2. Valencia & 18th (-2, 14): commercial corridor flush square basins + cast-iron tree grates.
        let val_tile = pw.plan_tile((-2, 14));
        let val_basins = val_tile.props.iter().filter(|p| p.model == Model::TreeBasin).count();
        let val_grates = val_tile.props.iter().filter(|p| p.model == Model::EmbarcaderoTreeGrate).count();
        assert!(val_basins > 0, "Valencia & 18th (-2, 14) must emit flush square tree basins");
        assert!(val_grates > 0, "Valencia & 18th (-2, 14) must emit flush cast-iron tree grates");

        // 3. Market St (-1, 2): Path of Gold historic lamp standards (no generic cobra/banner poles).
        let mkt_entries: Vec<usize> = sw
            .plan
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.structure_leg.is_none()
                    && sw.city.segments[e.road].street_name == "Market Street"
                    && e.points.iter().any(|p| eo_street::tile_key(p[0], p[1]) == (-1, 2))
            })
            .map(|(i, _)| i)
            .collect();
        assert!(!mkt_entries.is_empty(), "expected Market St entries in (-1, 2)");
        let mut mkt_historic = 0usize;
        let mut mkt_modern = 0usize;
        for ei in mkt_entries {
            let fe = pw.furniture().entry(&pw, ei);
            mkt_historic += fe.props.iter().filter(|p| p.model == Model::LampHistoric).count();
            mkt_modern += fe
                .props
                .iter()
                .filter(|p| matches!(p.model, Model::LampCobra | Model::LampBanner))
                .count();
        }
        assert!(mkt_historic > 0, "Market St (-1, 2) must place Path of Gold LampHistoric standards");
        assert_eq!(mkt_modern, 0, "Market St (-1, 2) must never place generic LampCobra/LampBanner poles");

        // 4. Octavia Blvd (-4, 1) & (-4, 2): double-globe twin-acorn lamps + black cast-iron bollards.
        let oct_t1 = pw.plan_tile((-4, 1));
        let oct_t2 = pw.plan_tile((-4, 2));
        let oct_lamps = oct_t1
            .props
            .iter()
            .chain(&oct_t2.props)
            .filter(|p| p.model == Model::LampEmbarcadero)
            .count();
        let oct_bollards = oct_t1
            .props
            .iter()
            .chain(&oct_t2.props)
            .filter(|p| p.model == Model::Bollard && p.variant == 0)
            .count();
        assert!(oct_lamps > 0, "Octavia Blvd must place double-globe LampEmbarcadero standards");
        assert!(oct_bollards > 0, "Octavia Blvd must place black cast-iron corner bollards (variant 0)");

        // 5. US-101 / Cesar Chavez / Bayshore (9, 25): twin-arm cobra median poles + 101 NORTH & 15'-5" signs.
        let bay_tile = pw.plan_tile((9, 25));
        let cobras: Vec<&Prop> = bay_tile.props.iter().filter(|p| p.model == Model::LampCobra).collect();
        let mut twin_pairs = 0usize;
        for (i, a) in cobras.iter().enumerate() {
            for b in &cobras[i + 1..] {
                if (a.pos[0] - b.pos[0]).hypot(a.pos[2] - b.pos[2]) < 0.05 {
                    let dy = (a.yaw - b.yaw).sin().atan2((a.yaw - b.yaw).cos()).abs();
                    if (dy - std::f64::consts::PI).abs() < 0.15 {
                        twin_pairs += 1;
                    }
                }
            }
        }
        assert!(
            twin_pairs > 0,
            "Bayshore / Cesar Chavez (9, 25) must place galvanized twin-arm cobra-head median poles"
        );
        let has_101_guide = bay_tile.fittings.iter().any(|f| {
            matches!(f, signals::Fitting::NameSign { legend, .. } if legend == signals::HWY_101_NORTH_LEGEND)
        });
        let has_clr_15_5 = bay_tile.fittings.iter().any(|f| {
            matches!(f, signals::Fitting::NameSign { legend, .. } if legend == signals::CLR_15_5_LEGEND)
        });
        assert!(has_101_guide, "Bayshore / Cesar Chavez (9, 25) must emit 101 NORTH RIGHT LANE guide sign");
        assert!(has_clr_15_5, "Bayshore / Cesar Chavez (9, 25) must emit 15'-5\" low-clearance diamond");
        // Verify signal_poles::hardware emits both freestanding plates without requiring a MastArm.
        let mut ns = signal_poles::NameSigns::default();
        ns.faces.insert(signals::HWY_101_NORTH_LEGEND.into(), (200, [0.73, 0.45]));
        ns.faces.insert(signals::CLR_15_5_LEGEND.into(), (201, [0.73, 0.45]));
        let sp_loaded = signal_poles::load(&paths.repo_root).unwrap();
        let hw_opts = signal_poles::Options {
            variants: true,
            name_signs: Some(&ns),
            ..Default::default()
        };
        let hw = signal_poles::hardware(&bay_tile.props, &bay_tile.fittings, &sp_loaded.dims, &hw_opts);
        assert!(hw.plates.iter().any(|p| p.face == 200), "101 NORTH guide plate must be emitted by hardware()");
        assert!(hw.plates.iter().any(|p| p.face == 201), "15'-5\" clearance plate must be emitted by hardware()");
    }

    #[test]
    fn embarcadero_teal_mast_arms_blades_and_valencia_sign_snap() {
        // the global creator's props switches eo-app turns on with `--streetscape`
        signal_poles::set_corridor_finishes(true);
        signal_poles::set_fit_name_blades(true);
        sign_atlas::art::set_fallback(true);
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
        let rings: Vec<Vec<[f64; 2]>> = city
            .buildings
            .iter()
            .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
            .collect();
        let ca = CaStandards::load(&paths).unwrap();
        let std = Standards::load(&ca).unwrap();
        let js = Arc::new(JsProps::load().unwrap());

        let mut o = eo_street::StreetOptions::load().unwrap();
        o.streetscape = true;
        o.procedural_signs = true;
        let lift = o.open_ground_lift;
        let sw = Arc::new(StreetWorld::build(
            o,
            eo_street::StreetCity::load().unwrap(),
            eo_street::Terrain { grid, carpet_lift: lift },
            eo_street::BuildingIndex::new(rings),
        ));
        sw.prebuild_streetscape_topology(Some(&city));
        let pw = PropsWorld::new(sw.clone(), js.clone(), std.clone());

        // 1. Embarcadero & Mission verdigris/teal corridor + procedural SignArt fallback D3-1 blades.
        assert!(signal_poles::is_embarcadero_teal_corridor(2357.4, -1738.2));
        assert_eq!(signal_poles::finish_at(2357.4, -1738.2), 0);
        let art = sign_atlas::art::SignArt::load_default()
            .expect("SignArt::load_default() must succeed via fallback even without external/sign-art");
        let legends = signals::name_sign_legends(&sw);
        let arm_atlas = sign_atlas::arm_name_signs(&legends, &art, js.signs.faces.len(), std.overhead_name_cap)
            .expect("arm_name_signs must cook green D3-1 overhead blades");
        assert!(
            arm_atlas.legends.iter().any(|l| l == "THE EMBARCADERO"),
            "arm_name_signs must include THE EMBARCADERO"
        );
        assert!(
            arm_atlas.legends.iter().any(|l| l == "MISSION ST"),
            "arm_name_signs must include MISSION ST"
        );
        // Verify rendered RGBA actually contains FHWA green sheeting and white legend pixels.
        let green_px = arm_atlas
            .rgba
            .chunks_exact(4)
            .filter(|px| px[3] > 200 && px[1] > px[0].saturating_add(25) && px[1] > 60)
            .count();
        let white_px = arm_atlas
            .rgba
            .chunks_exact(4)
            .filter(|px| px[3] > 200 && px[0] > 180 && px[1] > 180 && px[2] > 180)
            .count();
        assert!(green_px > 5000, "overhead D3-1 atlas must draw green reflective fields, got {green_px}");
        assert!(white_px > 1000, "overhead D3-1 atlas must draw crisp white borders & legends, got {white_px}");

        // Verify hardware() at Embarcadero & Mission tile (18, -14) emits finish-0 teal poles/arms
        // AND overhead green street-name blade plates with brackets.
        let sp = signal_poles::load(&paths.repo_root).unwrap();
        let inv = js.signs.faces.len();
        let ns = signal_poles::NameSigns {
            faces: arm_atlas
                .legends
                .iter()
                .enumerate()
                .map(|(i, l)| (l.clone(), ((inv + i) as u32, arm_atlas.sizes[i])))
                .collect(),
        };
        let emb_tile = pw.plan_tile((18, -14));
        let hw = signal_poles::hardware(
            &emb_tile.props,
            &emb_tile.fittings,
            &sp.dims,
            &signal_poles::Options {
                variants: true,
                name_signs: Some(&ns),
                push_buttons: true,
                pole_cut: true,
                level_arm_diameter: true,
                pull_boxes: true,
                sign_channels: true,
                cabinets: &[],
            },
        );
        let emb_arm_finishes: Vec<u8> = emb_tile
            .props
            .iter()
            .zip(&hw.replace)
            .filter(|(p, _)| p.model == Model::MastArm && signal_poles::is_embarcadero_teal_corridor(p.pos[0], p.pos[2]))
            .filter_map(|(_, rep)| rep.map(|pc| pc.finish))
            .collect();
        assert!(!emb_arm_finishes.is_empty(), "Embarcadero & Mission must have mast arms");
        assert!(
            emb_arm_finishes.iter().all(|&f| f == 0),
            "all Embarcadero & Mission mast arms must take finish 0 (SF verdigris teal), got {emb_arm_finishes:?}"
        );
        assert!(
            !hw.plates.is_empty(),
            "Embarcadero & Mission hardware() must emit overhead green street-name blade plates"
        );
        let emb_face_idx = ns.faces.get("THE EMBARCADERO").map(|v| v.0);
        let mis_face_idx = ns.faces.get("MISSION ST").map(|v| v.0);
        assert!(
            hw.plates
                .iter()
                .any(|pl| Some(pl.face) == emb_face_idx || Some(pl.face) == mis_face_idx),
            "Embarcadero & Mission plates must include THE EMBARCADERO or MISSION ST"
        );

        // 2. Valencia & 18th (-2, 14): sign posts snap cleanly into the curbside furnishing zone
        //    rather than standing inland in the pedestrian walkway.
        let val_posts = signs::plan_posts(&pw, (-2, 14), true);
        assert!(!val_posts.is_empty(), "Valencia & 18th (-2, 14) should place street signs");
        let moved_posts = val_posts.iter().filter(|p| p.moved_m > 0.01).count();
        assert!(
            moved_posts > 0,
            "Valencia & 18th inland/off-curb geocoded sign posts should snap cleanly into the curbside furnishing strip"
        );
    }

    #[test]
    fn m8_regional_signal_and_sign_style_matrix() {
        use eo_data::standards::{DrivingSide, Rulebook, SignalPlacementStyle};
        use eo_data::street_contract::{
            SignKind, SignMountKind, SignSpec, SignStyleFamily, SignalHeadKind, SignalHeadSpec,
        };

        let paths = eo_data::DataPaths::discover().unwrap();
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
        let mut o = eo_street::StreetOptions::load().unwrap();
        o.streetscape = true;
        o.procedural_signs = true;
        let lift = o.open_ground_lift;
        let sw = Arc::new(StreetWorld::build(
            o,
            eo_street::StreetCity {
                segments: vec![],
                intersections: vec![],
                crossings: vec![],
                crossing_nodes: vec![],
                continental: vec![],
            },
            eo_street::Terrain { grid, carpet_lift: lift },
            eo_street::BuildingIndex::new(vec![]),
        ));
        let std = Standards::load(&CaStandards::load(&paths).unwrap()).unwrap();
        let js = Arc::new(JsProps::load().unwrap());
        let pw = PropsWorld::new(sw, js, std);

        // Bundled Rulebooks verify zero hardcoded city-name dispatch: driving_side, sign_style,
        // and signal_placement drive sign verge polarity and signal geometry directly.
        let rb_us = Rulebook::bundled("us-ca-sf").unwrap();
        let rb_eu = Rulebook::bundled("un-vienna-baseline").unwrap();
        let rb_jp = Rulebook::bundled("jp-tokyo").unwrap();
        assert_eq!(rb_us.driving_side(), DrivingSide::Right);
        assert_eq!(rb_us.sign_style(), SignStyleFamily::UsMutcd);
        assert_eq!(rb_us.signal_placement(), SignalPlacementStyle::FarSideMastArm);
        assert_eq!(rb_eu.driving_side(), DrivingSide::Right);
        assert_eq!(rb_eu.sign_style(), SignStyleFamily::UnVienna);
        assert_eq!(rb_eu.signal_placement(), SignalPlacementStyle::NearSidePole);
        assert_eq!(rb_jp.driving_side(), DrivingSide::Left);
        assert_eq!(rb_jp.sign_style(), SignStyleFamily::JapanMlit);
        assert_eq!(rb_jp.signal_placement(), SignalPlacementStyle::HorizontalOverhead);

        // Matrix covering all 4 global families: UsMutcd (RHT), UnVienna (RHT), UkTsrgd (LHT), JapanMlit (LHT).
        struct RegionCase {
            name: &'static str,
            driving_side: DrivingSide,
            sign_style: SignStyleFamily,
            signal_placement: SignalPlacementStyle,
            head_kind: SignalHeadKind,
            arm_length_m: f64,
            lens_order: [u8; 3],
            base_x: f64,
        }
        let cases = [
            RegionCase {
                name: "UsMutcd",
                driving_side: DrivingSide::Right,
                sign_style: SignStyleFamily::UsMutcd,
                signal_placement: SignalPlacementStyle::FarSideMastArm,
                head_kind: SignalHeadKind::VehicleVertical3,
                arm_length_m: 6.0,
                lens_order: [0, 1, 2],
                base_x: 10.0,
            },
            RegionCase {
                name: "UnVienna",
                driving_side: DrivingSide::Right,
                sign_style: SignStyleFamily::UnVienna,
                signal_placement: SignalPlacementStyle::NearSidePole,
                head_kind: SignalHeadKind::VehicleVertical3,
                arm_length_m: 0.0,
                lens_order: [0, 1, 2],
                base_x: 40.0,
            },
            RegionCase {
                name: "UkTsrgd",
                driving_side: DrivingSide::Left,
                sign_style: SignStyleFamily::UkTsrgd,
                signal_placement: SignalPlacementStyle::NearSidePole,
                head_kind: SignalHeadKind::VehicleVertical3,
                arm_length_m: 0.0,
                lens_order: [0, 1, 2],
                base_x: 70.0,
            },
            RegionCase {
                name: "JapanMlit",
                driving_side: DrivingSide::Left,
                sign_style: SignStyleFamily::JapanMlit,
                signal_placement: SignalPlacementStyle::HorizontalOverhead,
                head_kind: SignalHeadKind::VehicleHorizontal3,
                arm_length_m: 5.5,
                lens_order: [2, 1, 0], // Green-left / Yellow-center / Red-right
                base_x: 100.0,
            },
        ];

        for (idx, c) in cases.iter().enumerate() {
            // Curb-side lateral sign offset mirrored purely by `DrivingSide::mirror_lateral`:
            // +4.5 m (right verge) for RHT, -4.5 m (left verge) for LHT (UK & Japan).
            let sign_lat = c.driving_side.mirror_lateral(4.5);
            if c.driving_side == DrivingSide::Left {
                assert!(sign_lat < 0.0, "{}: LHT sign must stand on left verge", c.name);
            } else {
                assert!(sign_lat > 0.0, "{}: RHT sign must stand on right verge", c.name);
            }

            let stop_prof = signs::regional_sign_profile(SignKind::Stop, c.sign_style);
            assert_eq!(stop_prof.face, "stop", "{}: stop face", c.name);
            let keep_kind = if c.driving_side == DrivingSide::Left {
                SignKind::KeepLeft
            } else {
                SignKind::KeepRight
            };
            let keep_prof = signs::regional_sign_profile(keep_kind, c.sign_style);
            assert_eq!(keep_prof.face, "regulatory", "{}: keep-side regulatory face", c.name);
            if c.sign_style == SignStyleFamily::JapanMlit {
                assert!(
                    stop_prof.height_scale < stop_prof.width_scale,
                    "Japan MLIT inverted-triangle STOP preserves triangular aspect ratio"
                );
            }

            let sign_specs = vec![
                SignSpec {
                    id: (idx as u64) * 10 + 1,
                    kind: SignKind::Stop,
                    style: c.sign_style,
                    mount: SignMountKind::NearSidePost,
                    pos_3d: [c.base_x + sign_lat, 0.0, 20.0],
                    face_yaw_rad: 0.0,
                    bottom_height_m: 2.15,
                    plate_width_m: 0.75,
                    plate_height_m: 0.75,
                    level_id: 0,
                    corridor_id: 1,
                    junction_id: Some(idx as u64 + 1),
                    lane_ids: vec![1],
                },
                SignSpec {
                    id: (idx as u64) * 10 + 2,
                    kind: SignKind::SpeedLimit { value: 50, kmh: c.sign_style != SignStyleFamily::UsMutcd },
                    style: c.sign_style,
                    mount: SignMountKind::NearSidePost,
                    pos_3d: [c.base_x + sign_lat, 0.0, 32.0],
                    face_yaw_rad: 0.0,
                    bottom_height_m: 2.15,
                    plate_width_m: 0.60,
                    plate_height_m: 0.60,
                    level_id: 0,
                    corridor_id: 1,
                    junction_id: None,
                    lane_ids: vec![1],
                },
                // Grade-separated deck sign must be suppressed on ground tiles.
                SignSpec {
                    id: (idx as u64) * 10 + 3,
                    kind: SignKind::Yield,
                    style: c.sign_style,
                    mount: SignMountKind::NearSidePost,
                    pos_3d: [c.base_x + sign_lat, 12.0, 44.0],
                    face_yaw_rad: 0.0,
                    bottom_height_m: 2.15,
                    plate_width_m: 0.75,
                    plate_height_m: 0.75,
                    level_id: 1,
                    corridor_id: 1,
                    junction_id: None,
                    lane_ids: vec![1],
                },
            ];
            let sign_props = signs::plan_streetscape_sign_specs(&pw, &sign_specs, &[]);
            let sign_plates: Vec<_> = sign_props.iter().filter(|p| p.model == Model::SignPlate).collect();
            let sign_posts: Vec<_> = sign_props.iter().filter(|p| p.model == Model::SignPost).collect();
            assert_eq!(sign_plates.len(), 2, "{}: ground-level STOP + SpeedLimit emitted", c.name);
            assert_eq!(sign_posts.len(), 2, "{}: two ground sign posts emitted", c.name);
            for post in &sign_posts {
                let rel_x = post.pos[0] - c.base_x;
                assert!(
                    (rel_x - sign_lat).abs() < 1e-6,
                    "{}: sign post preserved verge polarity ({rel_x} vs {sign_lat})",
                    c.name
                );
            }

            let sig_spec = SignalHeadSpec {
                id: (idx as u64) + 100,
                junction_id: (idx as u64) + 100,
                kind: c.head_kind,
                placement: c.signal_placement,
                pole_pos_3d: [c.base_x + sign_lat, 0.0, 60.0],
                head_pos_3d: [
                    c.base_x + sign_lat - c.driving_side.sign() * c.arm_length_m,
                    if c.arm_length_m > 0.3 { 5.6 } else { 2.8 },
                    60.0,
                ],
                face_yaw_rad: 0.0,
                arm_length_m: c.arm_length_m,
                lens_order: c.lens_order,
                lane_ids: vec![1],
                phase_ids: vec![0],
                level_id: 0,
            };
            let layout = signals::regional_signal_layout(&sig_spec);
            assert_eq!(layout.lens_order, c.lens_order, "{}: lens order preserved", c.name);
            let sig_props = signals::plan_streetscape_signal_specs(&pw, &[sig_spec]);
            let poles: Vec<_> = sig_props.iter().filter(|p| p.model == Model::SignalPole).collect();
            let arms: Vec<_> = sig_props.iter().filter(|p| p.model == Model::MastArm).collect();
            let heads: Vec<_> = sig_props.iter().filter(|p| p.model == Model::SignalHead).collect();
            assert_eq!(poles.len(), 1, "{}: 1 signal pole", c.name);
            assert_eq!(heads.len(), 1, "{}: 1 signal head", c.name);
            match c.signal_placement {
                SignalPlacementStyle::FarSideMastArm => {
                    assert_eq!(poles[0].variant, 1, "US tall mast pole");
                    assert_eq!(arms.len(), 1, "US cantilevered mast arm");
                    assert_eq!(heads[0].variant, 1, "US overhead head");
                    assert_eq!(heads[0].scale, [1.0, 1.0, 1.0], "US vertical head");
                }
                SignalPlacementStyle::NearSidePole => {
                    assert_eq!(poles[0].variant, 0, "{}: near-side pole", c.name);
                    assert_eq!(arms.len(), 0, "{}: near-side omits mast arm", c.name);
                    assert_eq!(heads[0].variant, 2, "{}: near-side head", c.name);
                    assert_eq!(heads[0].scale, [1.0, 1.0, 1.0], "{}: vertical head", c.name);
                }
                SignalPlacementStyle::HorizontalOverhead => {
                    assert_eq!(poles[0].variant, 1, "JP far-side tall mast pole");
                    assert_eq!(arms.len(), 1, "JP mast arm");
                    assert_eq!(heads[0].variant, 1, "JP overhead head");
                    assert!(
                        heads[0].scale[0] > heads[0].scale[1],
                        "JP horizontal head wide aspect: {:?}",
                        heads[0].scale
                    );
                    assert_eq!(
                        layout.lens_order,
                        [2, 1, 0],
                        "JP horizontal head lens order must be Green-left / Yellow-center / Red-right"
                    );
                }
            }
        }
    }

    #[test]
    fn aged_signs_post_lean_is_deterministic_bounded_and_off_by_default() {
        // Default state stays off so baseline `medium` has zero post tilt.
        signs::set_aged_signs(false);
        assert!(!signs::aged_signs());
        assert_eq!(signs::post_lean_xz(12.3, -45.6), [0.0, 0.0]);
        assert_eq!(signs::pack_post_lean_variant([0.0, 0.0]), 0);
        assert_eq!(signs::unpack_post_lean_variant(0), [0.0, 0.0]);

        // Forced deterministic generator stays strictly within <= 1.5° and varies across sites.
        let mut distinct = std::collections::HashSet::new();
        let mut max_tan = 0.0f64;
        for i in 0..400 {
            let x = (i as f64) * 3.7 - 500.0;
            let z = ((i * 7) as f64) * 2.3 - 300.0;
            let l0 = signs::post_lean_xz_forced(x, z);
            let l1 = signs::post_lean_xz_forced(x, z);
            assert_eq!(l0, l1, "post lean must be deterministic");
            let mag = l0[0].hypot(l0[1]);
            assert!(
                mag <= signs::MAX_POST_LEAN_TAN + 1e-12,
                "post lean exceeded 1.5 deg cap: {mag} > {}",
                signs::MAX_POST_LEAN_TAN
            );
            max_tan = max_tan.max(mag);
            let packed = signs::pack_post_lean_variant(l0);
            let unpacked = signs::unpack_post_lean_variant(packed);
            assert!((unpacked[0] as f64 - l0[0]).abs() < 0.0005);
            assert!((unpacked[1] as f64 - l0[1]).abs() < 0.0005);
            distinct.insert(packed);
        }
        assert!(distinct.len() > 100, "neighboring posts must vary deterministically");
        assert!(max_tan > 0.015, "aged posts should reach subtle visible lean up to 1.5 deg");
    }

    #[test]
    fn fillmore_geary_underpass_signs_and_clearance_preserved() {
        sign_atlas::art::set_fallback(true);
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
        let rings: Vec<Vec<[f64; 2]>> = city
            .buildings
            .iter()
            .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
            .collect();
        let ca = CaStandards::load(&paths).unwrap();
        let std = Standards::load(&ca).unwrap();
        let js = Arc::new(JsProps::load().unwrap());

        let mut o = eo_street::StreetOptions::load().unwrap();
        o.streetscape = true;
        o.procedural_signs = true;
        let lift = o.open_ground_lift;
        let sw = Arc::new(StreetWorld::build(
            o,
            eo_street::StreetCity::load().unwrap(),
            eo_street::Terrain { grid, carpet_lift: lift },
            eo_street::BuildingIndex::new(rings),
        ));
        sw.prebuild_streetscape_topology(Some(&city));
        let pw = PropsWorld::new(sw.clone(), js.clone(), std.clone());

        // 1. Registered legends include Fillmore/Geary clearance, expressway guide, and street blades.
        let legends = signals::name_sign_legends(&sw);
        assert!(legends.binary_search(&signals::CLR_14_0_LEGEND.to_string()).is_ok());
        assert!(legends.binary_search(&signals::HWY_GEARY_EXPRESSWAY_LEGEND.to_string()).is_ok());
        assert!(legends.binary_search(&"FILLMORE ST".to_string()).is_ok());
        assert!(legends.binary_search(&"GEARY BLVD".to_string()).is_ok());

        // Verify arm_name_signs cooks both new legends into the special strip cleanly.
        let art = sign_atlas::art::SignArt::load_default().unwrap();
        let arm_atlas = sign_atlas::arm_name_signs(&legends, &art, js.signs.faces.len(), std.overhead_name_cap)
            .expect("arm_name_signs must include Fillmore/Geary legends");
        assert!(arm_atlas.legends.iter().any(|l| l == signals::CLR_14_0_LEGEND));
        assert!(arm_atlas.legends.iter().any(|l| l == signals::HWY_GEARY_EXPRESSWAY_LEGEND));

        // 2. Grade-separated (`level_id = -1`) ClearanceMaxHeight sign on Geary Blvd is NOT dropped
        //    AND keeps `"warning"` face instead of being overwritten to `"regulatory"`.
        let warn_face = js.signs.faces.iter().position(|f| f == "warning").unwrap() as u16;
        let clr_spec = eo_data::street_contract::SignSpec {
            id: 4242,
            kind: eo_data::street_contract::SignKind::ClearanceMaxHeight { height_m: 4.27 },
            style: eo_data::street_contract::SignStyleFamily::UsMutcd,
            mount: eo_data::street_contract::SignMountKind::OverheadGantry,
            pos_3d: [-1202.8, 4.27, -695.4],
            face_yaw_rad: -std::f64::consts::FRAC_PI_2,
            bottom_height_m: 4.27,
            plate_width_m: 0.914,
            plate_height_m: 0.914,
            level_id: -1,
            corridor_id: 1,
            junction_id: None,
            lane_ids: vec![],
        };
        assert!(signs::is_major_arterial_at(&pw, -1202.8, -695.4), "Geary portal must classify as major arterial");
        let emitted = signs::plan_streetscape_sign_specs(&pw, &[clr_spec], &[]);
        assert_eq!(emitted.len(), 1, "level_id=-1 ClearanceMaxHeight must NOT be dropped");
        assert_eq!(emitted[0].model, Model::SignPlate);
        assert_eq!(
            emitted[0].variant, warn_face,
            "ClearanceMaxHeight on Geary Blvd must keep 'warning' face (not overwritten to 'regulatory')"
        );

        // 3. Corridor hardware across Fillmore/Geary tiles emits CLR:14'-0", HWY:GEARY EXPRESSWAY,
        //    NO LEFT TURN (R3-2), and NO STOPPING / TOW-AWAY signs across EB & WB approaches.
        let mut clr_count = 0usize;
        let mut guide_count = 0usize;
        let mut no_left_count = 0usize;
        let mut tow_count = 0usize;
        let no_left_face = js.signs.faces.iter().position(|f| f == "noLeftTurn").unwrap() as u16;
        let tow_face = js.signs.faces.iter().position(|f| f == "towAway").unwrap() as u16;
        for tk in [(-11, -6), (-10, -6), (-9, -6)] {
            let tile = pw.plan_tile(tk);
            clr_count += tile.fittings.iter().filter(|f| {
                matches!(f, signals::Fitting::NameSign { legend, .. } if legend == signals::CLR_14_0_LEGEND)
            }).count();
            guide_count += tile.fittings.iter().filter(|f| {
                matches!(f, signals::Fitting::NameSign { legend, .. } if legend == signals::HWY_GEARY_EXPRESSWAY_LEGEND)
            }).count();
            no_left_count += tile.props.iter().filter(|p| p.model == Model::SignPlate && p.variant == no_left_face).count();
            tow_count += tile.props.iter().filter(|p| p.model == Model::SignPlate && p.variant == tow_face).count();
        }
        assert!(clr_count >= 2, "expected >= 2 Fillmore/Geary CLR:14'-0\" diamonds (EB & WB), got {clr_count}");
        assert!(guide_count >= 1, "expected >= 1 HWY:GEARY EXPRESSWAY guide sign, got {guide_count}");
        assert!(no_left_count >= 1, "expected >= 1 NO LEFT TURN (R3-2) gore sign, got {no_left_count}");
        assert!(tow_count >= 1, "expected >= 1 NO STOPPING / TOW-AWAY sign, got {tow_count}");

        // 4. Standard `--play-look` (`streetscape = false`) ALSO emits Fillmore/Geary underpass
        //    clearance & gore signs when `fillmore_geary_detail::enabled()` is on, and cleanly
        //    restores 0 when `--no-fillmore-geary-detail` disables it.
        let mut o_play = eo_street::StreetOptions::load().unwrap();
        o_play.streetscape = false;
        let sw_play = Arc::new(StreetWorld::build(
            o_play,
            eo_street::StreetCity::load().unwrap(),
            eo_street::Terrain {
                grid: Arc::new(eo_data::ElevationGrid::load(&paths).unwrap()),
                carpet_lift: lift,
            },
            eo_street::BuildingIndex::new(
                city.buildings
                    .iter()
                    .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
                    .collect(),
            ),
        ));
        let pw_play = PropsWorld::new(sw_play, js.clone(), std.clone());

        eo_landmarks::fillmore_geary_detail::set_enabled(true);
        let (mut play_clr, mut play_guide) = (0usize, 0usize);
        for tk in [(-11, -6), (-10, -6), (-9, -6)] {
            let tile = pw_play.plan_tile(tk);
            play_clr += tile.fittings.iter().filter(|f| {
                matches!(f, signals::Fitting::NameSign { legend, .. } if legend == signals::CLR_14_0_LEGEND)
            }).count();
            play_guide += tile.fittings.iter().filter(|f| {
                matches!(f, signals::Fitting::NameSign { legend, .. } if legend == signals::HWY_GEARY_EXPRESSWAY_LEGEND)
            }).count();
        }
        assert!(play_clr >= 2, "expected >= 2 CLR:14'-0\" diamonds in standard --play-look, got {play_clr}");
        assert!(play_guide >= 1, "expected >= 1 HWY:GEARY EXPRESSWAY sign in standard --play-look, got {play_guide}");

        eo_landmarks::fillmore_geary_detail::set_enabled(false);
        let (mut off_clr, mut off_guide) = (0usize, 0usize);
        for tk in [(-11, -6), (-10, -6), (-9, -6)] {
            let tile = pw_play.plan_tile(tk);
            off_clr += tile.fittings.iter().filter(|f| {
                matches!(f, signals::Fitting::NameSign { legend, .. } if legend == signals::CLR_14_0_LEGEND)
            }).count();
            off_guide += tile.fittings.iter().filter(|f| {
                matches!(f, signals::Fitting::NameSign { legend, .. } if legend == signals::HWY_GEARY_EXPRESSWAY_LEGEND)
            }).count();
        }
        eo_landmarks::fillmore_geary_detail::clear_override();
        assert_eq!(off_clr, 0, "--no-fillmore-geary-detail must disable CLR:14'-0\" when streetscape is off");
        assert_eq!(off_guide, 0, "--no-fillmore-geary-detail must disable HWY:GEARY EXPRESSWAY when streetscape is off");

        // Print exact drawn elevations at Fillmore & Geary for verification.
        eprintln!(
            "Fillmore-Geary StreetWorld surface_at: S_end={:.2}, N_end={:.2}, S_6m={:.2}, N_10m={:.2}, under_EB={:.2}, under_WB={:.2}",
            sw.surface_at(-1188.4, -687.5, None),
            sw.surface_at(-1193.7, -721.3, None),
            sw.surface_at(-1187.5, -681.6, None),
            sw.surface_at(-1195.2, -731.2, None),
            sw.surface_at(-1190.1, -697.4, None),
            sw.surface_at(-1192.0, -710.3, None),
        );
    }
}
#[cfg(test)]
mod floor_cut_tests;
