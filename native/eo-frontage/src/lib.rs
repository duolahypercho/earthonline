//! Earth Online native: the street-to-house join ("frontage").
//!
//! Everything between the public walk and the ground storey of a building:
//! the yard, the path, the driveway, the stoop, the landing at the door, the
//! walls and guards, the storefront entry and the base band. One
//! [`FrontagePlan`] per building, from data and the rulebook, the same code
//! for every building and city (design: `frontage-design-v2.md`).
//!
//! Rules the crate keeps:
//!
//! - **Values come from rows, the survey or geometry.** Every dimension is read
//!   from the `Rulebook` (`scripts/world-data/sources/*-street-standards.json`
//!   through `eo_data::standards`), from the baked per-front survey, or is plain
//!   geometry. A value with none of these is HELD: the element is not built and
//!   [`held`] lists it with its reason. The only literals are the named
//!   measurement tolerances in [`tolerances`], each with its reason.
//! - **Data is fixed.** Measured floors, measured ground and planned openings
//!   are inputs. The planner never lowers a floor or moves a door to make an
//!   element fit; an element that cannot fit is HELD.
//! - **One ground.** The planner reads the ground through
//!   [`input::FrontageGround::base_at`] (the street core's `ground_at_base`: the
//!   ground with no frontage record), so a record it writes can never feed back
//!   into the plan that made it.
//! - **Per tile, pure.** A tile's plans depend only on the inputs read for its
//!   rectangle and a fixed halo ([`store`]).
//!
//! Modules, with the wave-2 track that owns each one after the skeleton
//! (design 13.3):
//!
//! | module | holds | track |
//! |---|---|---|
//! | `input` | `FrontageInput` per building; the `FrontageGround` trait and its test double | W2-2 |
//! | `survey` | the per-front survey records and their reader | W2-2 |
//! | `areas` | source-area priors (district polygons) | W2-2 |
//! | `typology` | the typology chooser R0-R6 | W2-2 |
//! | `levels` | the floor rule and per-opening levels | W2-2 |
//! | `yard` | the setback surface | W2-2 |
//! | `stair` | the stoop stair solver | W2-2 |
//! | `drive` | the garage chain at a roller door | W2-2 |
//! | `walls` | walls, terraces and guards | W2-2 |
//! | `entry` | storefront entries | W2-2 |
//! | `base` | the base band | W2-2 |
//! | `planner` | `plan_building`: the elements in order, and the kit's `FrontageFit` | W2-2 |
//! | `records` | ground records (the plan's surfaces as the ground) | W2-4 |
//! | `solids` | neutral collision output | W2-4 |
//! | `mesh` | neutral kit-pack geometry, near and mid rungs | W2-3 |
//! | `props` | neutral panel instance lists | W2-3 |
//! | `store` | the per-tile plan cache | W2-2 |
//! | `held` | HELD reasons | W2-2 |
//! | `switches` | kill switches and owner-decision policies | W2-2 |
//!
//! `records`, `solids`, `mesh` and `props` derive their output from a finished
//! [`FrontagePlan`] (`records::records_of`, `solids::solids_of`,
//! `mesh::pieces_of`, `props::instances_of`), so no track needs to edit
//! another's module or this file.

use serde::{Deserialize, Serialize};

pub mod areas;
pub mod base;
pub mod drive;
pub mod entry;
pub mod held;
pub mod input;
pub mod levels;
pub mod mesh;
pub mod planner;
pub mod props;
pub mod records;
pub mod solids;
pub mod stair;
pub mod store;
pub mod survey;
pub mod switches;
pub mod tolerances;
pub mod typology;
pub mod walls;
pub mod yard;

/// Version of the planner's output format: part of every frontage cache key.
pub const FRONTAGE_VERSION: &str = "eo-frontage-v1";
/// Digest of this crate's sources at build time (build.rs).
pub const FRONTAGE_SOURCE_HASH: &str = env!("FRONTAGE_SOURCE_HASH");

/// A point in world plan coordinates (x, z), metres.
pub type P2 = [f64; 2];
/// A point in world coordinates (x, y, z), metres, y up.
pub type P3 = [f64; 3];

pub use planner::plan_building;

/// Where an element's values came from (gate G17: no drawn element without a
/// source tag).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Source {
    /// A rulebook row, by id (and key, for an object row).
    Row { id: String, key: Option<String> },
    /// A survey field of the building's front.
    Survey { field: String },
    /// A source-area document (district polygon), by area id.
    Area { id: String },
    /// Plain geometry (the walk plane extended, the PL, a wall line).
    Geometry { what: String },
    /// An owner decision of the design (section 14), by number.
    Decision { number: u8 },
    /// An approved entry of `eo_data::standards::CALIFORNIA_STREET_DEVIATIONS`, by id.
    Deviation { id: String },
    /// The kit's own planned building (F0: openings, storeys, slots).
    Kit { what: String },
}

impl Source {
    pub fn row(id: &str) -> Self {
        Source::Row { id: id.to_string(), key: None }
    }
    pub fn row_key(id: &str, key: &str) -> Self {
        Source::Row { id: id.to_string(), key: Some(key.to_string()) }
    }
    pub fn survey(field: &str) -> Self {
        Source::Survey { field: field.to_string() }
    }
    pub fn geometry(what: &str) -> Self {
        Source::Geometry { what: what.to_string() }
    }
    pub fn kit(what: &str) -> Self {
        Source::Kit { what: what.to_string() }
    }
}

/// One building's frontage plan (design 3.2, stage F1): everything the planner
/// decided for the building, before any mesh. Consumers derive their own
/// output from it (`records`, `solids`, `mesh`, `props`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrontagePlan {
    /// The kit record index of the building (stable within one city build).
    pub building: u32,
    /// The footprint's record id.
    pub record_id: String,
    /// The lot's assessor block and lot, where parcels give one.
    pub blklot: Option<String>,
    pub typology: typology::Typology,
    /// The floor rule and per-opening levels (None: excluded, R0).
    pub levels: Option<levels::Levels>,
    /// The setback surfaces (yard, paths, walk extension), one per front.
    pub yards: Vec<yard::YardPlan>,
    pub stairs: Vec<stair::StairPlan>,
    pub drives: Vec<drive::DrivePlan>,
    pub walls: Vec<walls::WallPlan>,
    pub guards: Vec<walls::Guard>,
    pub entries: Vec<entry::EntryPlan>,
    pub base: Vec<base::BaseBand>,
    /// Every element that was not built, with its reason (gate G17).
    pub held: Vec<held::Held>,
    /// What the kit plans the building with (None: the kit as before).
    pub fit: Option<eo_kit::frontage_fit::FrontageFit>,
}

impl FrontagePlan {
    /// An empty plan for a building (no element, nothing held).
    pub fn empty(building: u32, record_id: &str) -> Self {
        Self { building, record_id: record_id.to_string(), ..Default::default() }
    }
}
