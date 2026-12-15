//! What the planner reads for one building (design 4.1): the `FrontageInput`,
//! the ground through the [`FrontageGround`] trait, and the rulebook rows.
//!
//! The street cores reach the planner only through [`FrontageGround`]. Its
//! implementation for `eo_street::StreetWorld` (`ground_at_base` from the ground
//! track's one ground, interface I1, and the global creator's sidewalk zone
//! rings) lands as a hook after the ground merge; until then the planner runs
//! on the test double [`SyntheticStreet`] and on any other implementation.

use crate::{P2, P3};
use serde::{Deserialize, Serialize};

/// The rulebook every dimension is read from (gate G9).
pub use eo_data::standards::Rulebook;

/// The public walk seen from one point of a building front, looking out along
/// the front's outward normal. Distances are along the normal from the
/// storey-0 wall line, metres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WalkSection {
    /// To the back of walk: the edge of the public surface nearest the
    /// building. Zero (or less) where the walk reaches the facade.
    pub back_of_walk: f64,
    /// To the near and far edges of the clear throughway, where the street core
    /// knows its zones (the global creator's rings).
    pub throughway: Option<[f64; 2]>,
    /// To the kerb top's back edge (the walk's roadway side).
    pub kerb: f64,
}

/// The ground and the public walk, as the street core has them (design 3.1,
/// 3.3). `base_at` is `ground_at_base`: street paving, else street ground,
/// else carpet, with no frontage record, so a frontage record can never feed
/// back into the plan that made it.
pub trait FrontageGround: Send + Sync {
    /// The base ground's height at (x, z), or None where the street core has no
    /// ground there.
    fn base_at(&self, x: f64, z: f64) -> Option<f64>;
    /// The public walk across from `p` on a front whose outward unit normal is
    /// `n`, or None where no public walk lies ahead within the street core's
    /// search reach.
    fn walk_section(&self, p: P2, n: P2) -> Option<WalkSection>;
    /// A tag of everything `base_at` and `walk_section` read, for cache keys.
    fn cache_tag(&self) -> String;
}

/// One front edge of a building's storey-0 wall line, in world plan space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrontEdge {
    /// The kit frame's edge index.
    pub index: usize,
    pub a: P2,
    pub b: P2,
    /// Outward unit normal (toward the street).
    pub n: P2,
}

impl FrontEdge {
    pub fn length(&self) -> f64 {
        ((self.b[0] - self.a[0]).powi(2) + (self.b[1] - self.a[1]).powi(2)).sqrt()
    }
    /// Unit direction from `a` to `b`.
    pub fn u(&self) -> P2 {
        let l = self.length().max(1e-12);
        [(self.b[0] - self.a[0]) / l, (self.b[1] - self.a[1]) / l]
    }
    /// The world point at station `s` along the edge and depth `d` out from it.
    pub fn at(&self, s: f64, d: f64) -> P2 {
        let u = self.u();
        [self.a[0] + u[0] * s + self.n[0] * d, self.a[1] + u[1] * s + self.n[1] * d]
    }
}

/// An opening's kind, as the kit plans it (F0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OpeningKind {
    /// A door (`entrance`).
    Entrance,
    /// A shop front with its door.
    Storefront,
    /// A garage roller door.
    Roller,
    /// A window.
    Window,
    /// A portal (an open arch at grade).
    Portal,
}

/// One storey-0 (or upper) opening of the kit plan at base 0 (stage F0).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpeningIn {
    pub id: String,
    pub kind: OpeningKind,
    /// The front edge it is on (kit frame edge index).
    pub edge: usize,
    pub storey: usize,
    pub s0: f64,
    pub s1: f64,
    /// Bottom and top above the kit's base (base_y 0), metres.
    pub y0: f64,
    pub y1: f64,
    /// Depth of the opening's recess behind the wall line, metres (0: flush).
    pub recess: f64,
    /// The rise of the kit's own steps to this door (its stoop or stair porch),
    /// metres, where the kit plans any.
    pub kit_rise: Option<f64>,
}

/// The kit's storey stack at base 0: bottom and top of each storey, metres.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StoreysIn {
    pub bottoms: Vec<f64>,
    pub tops: Vec<f64>,
    /// The kit's own storey-0 floor rise today (`floorLevel`).
    pub floor_level: f64,
    /// The kit's base or plinth slot height above the storey-0 floor, metres
    /// (`c` in design 7.9; 0 if the archetype has none).
    pub base_slot: f64,
    /// The roof top above base 0.
    pub roof_top: f64,
}

/// Why a building gets no frontage (typology R0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Exclusion {
    ParkingStructure,
    Authored,
    Landmark,
}

/// The dataset fields the typology chooser reads (design 5).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TypologyIn {
    /// Assessor class code (`building-metadata/v1`), e.g. "D", "A5", "C".
    pub assessor_class: Option<String>,
    pub residential_units: Option<u32>,
    /// Ground-floor use categories (`groundFloor`).
    pub ground_floor: Vec<String>,
    /// Retail share of the land use record, where known.
    pub land_use_retail: Option<f64>,
    /// The kit archetype id (`eo_kit::classify`).
    pub archetype: Option<String>,
    /// OSM `building=*`, for an OSM-only city.
    pub osm_building: Option<String>,
    /// An OSM `shop` or `amenity` inside the footprint.
    pub osm_shop_or_amenity: bool,
    pub year_built: Option<i32>,
    pub excluded: Option<Exclusion>,
    /// The city has no assessor data (an OSM-only city).
    pub osm_only: bool,
    /// OSM `building:min_level` or entrance level, for TG houses.
    pub osm_entry_level: Option<f64>,
}

/// The lot, where parcels give one (design 4.1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LotIn {
    pub blklot: String,
    pub ring: Vec<P2>,
    /// The front lot line (the property line, PL), world x/z.
    pub front_line: Vec<P2>,
    /// The lot's width along its front lot line, metres.
    pub width: f64,
}

/// Everything the planner reads for one building (design 4.1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrontageInput {
    pub building: u32,
    pub record_id: String,
    pub footprint: Vec<P2>,
    /// Footprint clipped to the lot (with parcels), else None.
    pub storey0_ring: Option<Vec<P2>>,
    /// The street and service fronts (a building with none gets no plan).
    pub fronts: Vec<FrontEdge>,
    pub openings: Vec<OpeningIn>,
    pub storeys: StoreysIn,
    pub typology: TypologyIn,
    pub lot: Option<LotIn>,
    /// Source-area ids whose polygon holds the building.
    pub areas: Vec<String>,
    /// The kit's bays on the fronts: (edge, s0, s1).
    pub bays: Vec<(usize, f64, f64)>,
}

/// A test double for [`FrontageGround`]: one straight street with its walk
/// running along x, buildings on the side z < `back_of_walk_z` facing +z.
///
/// The walk's surface is y = y0 + grade * x + cross * (z - back_of_walk_z),
/// with `cross` negative toward the kerb (the property line the high edge,
/// as SFPW Standard Plan 87,171 section A-A draws it). The ground behind the
/// back of walk (z < back_of_walk_z) is the same plane, so a setback reads the
/// walk plane extended. Values are test inputs, not rows.
#[derive(Clone, Debug, PartialEq)]
pub struct SyntheticStreet {
    pub y0: f64,
    /// Running grade along x (rise over run).
    pub grade: f64,
    /// Cross slope across the walk (rise over run along +z).
    pub cross: f64,
    pub back_of_walk_z: f64,
    pub walk_width: f64,
    /// Throughway zone as distances from the back of walk, where known.
    pub throughway: Option<[f64; 2]>,
}

impl SyntheticStreet {
    /// The walk surface's height at (x, z).
    pub fn walk_y(&self, x: f64, z: f64) -> f64 {
        self.y0 + self.grade * x + self.cross * (z - self.back_of_walk_z)
    }
}

impl FrontageGround for SyntheticStreet {
    fn base_at(&self, x: f64, z: f64) -> Option<f64> {
        (z <= self.back_of_walk_z + self.walk_width).then(|| self.walk_y(x, z))
    }
    fn walk_section(&self, p: P2, n: P2) -> Option<WalkSection> {
        if n[1] <= 0.0 {
            return None;
        }
        let to = |z: f64| (z - p[1]) / n[1];
        let back = to(self.back_of_walk_z);
        Some(WalkSection {
            back_of_walk: back,
            throughway: self.throughway.map(|[a, b]| [back + a / n[1], back + b / n[1]]),
            kerb: to(self.back_of_walk_z + self.walk_width),
        })
    }
    fn cache_tag(&self) -> String {
        format!("synthetic:{}:{}:{}:{}:{}", self.y0, self.grade, self.cross, self.back_of_walk_z, self.walk_width)
    }
}

/// A test double for [`FrontageGround`] under buildings of any orientation:
/// the ground is the plane y = y0 + gx * x + gz * z everywhere, and every
/// front's back of walk stands `setback` out from it. Values are test inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneGround {
    pub y0: f64,
    pub gx: f64,
    pub gz: f64,
    pub setback: f64,
    pub walk_width: f64,
}

impl FrontageGround for PlaneGround {
    fn base_at(&self, x: f64, z: f64) -> Option<f64> {
        Some(self.y0 + self.gx * x + self.gz * z)
    }
    fn walk_section(&self, _p: P2, _n: P2) -> Option<WalkSection> {
        Some(WalkSection { back_of_walk: self.setback, throughway: None, kerb: self.setback + self.walk_width })
    }
    fn cache_tag(&self) -> String {
        format!("plane:{}:{}:{}:{}:{}", self.y0, self.gx, self.gz, self.setback, self.walk_width)
    }
}

/// A rulebook row value the planner read, with its id and key (gate G9: every
/// dimension through the `Rulebook`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RowValue {
    pub id: String,
    pub key: Option<String>,
    pub value: f64,
}

/// Convenience for a 3-vector.
pub fn p3(p: P2, y: f64) -> P3 {
    [p[0], y, p[1]]
}

/// A row the planner reads: its id and, for an object row, its key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowRef {
    pub id: &'static str,
    pub key: Option<&'static str>,
}

impl RowRef {
    pub const fn scalar(id: &'static str) -> Self {
        Self { id, key: None }
    }
    pub const fn key(id: &'static str, key: &'static str) -> Self {
        Self { id, key: Some(key) }
    }
    /// The HELD reason when this row is missing.
    pub fn missing(&self) -> crate::held::Reason {
        crate::held::Reason::RowMissing { id: self.id.to_string(), key: self.key.map(str::to_string) }
    }
    pub fn source(&self) -> crate::Source {
        crate::Source::Row { id: self.id.to_string(), key: self.key.map(str::to_string) }
    }
}

/// Every row the planner reads (gate G9), by id and key. Rows marked
/// "frontage" are the candidate and new rows of design 8.1 that track W2-1
/// adds to `california-street-standards.json` (commit B1, `data(standards):
/// frontage rows`); the ids and keys here are B1's, the same ones its
/// `Rulebook::frontage_standards()` reads. Until B1 is merged, the elements
/// that need them are held.
pub mod row {
    use super::RowRef;
    // have: in the bundled SF rulebook today
    pub const RISER_MIN: RowRef = RowRef::key("stair-riser-height", "min");
    pub const RISER_MAX_OTHER: RowRef = RowRef::key("stair-riser-height", "max");
    pub const TREAD_MIN_OTHER: RowRef = RowRef::scalar("stair-tread-depth");
    pub const LANDING_DEPTH_OTHER: RowRef = RowRef::scalar("stair-landing-depth");
    pub const FLIGHT_RISE_MAX_OTHER: RowRef = RowRef::scalar("stair-flight-rise-max");
    pub const HANDRAIL_OTHER: RowRef = RowRef::key("public-stair-circular-handrail", "height");
    pub const THRESHOLD_MAX: RowRef = RowRef::scalar("door-threshold-height-max");
    pub const SHOP_ENTRY_STEPS_MAX: RowRef = RowRef::scalar("shop-entry-steps-max");
    pub const RAMP_SLOPE_MAX: RowRef = RowRef::scalar("ramp-running-slope-max");
    pub const LEVEL_CHANGE_MAX: RowRef = RowRef::scalar("level-change-vertical-max");
    pub const THROUGHWAY: RowRef = RowRef::key("sidewalk-throughway-zone-sf", "default");
    // frontage (candidate and NEW rows, design 8.1; W2-1 commit B1)
    /// 2025 CRC stair rows (NEW-S, design 7.3: the SSF 2025 CRC handout).
    pub const RISER_MAX_DWELLING: RowRef = RowRef::key("dwelling-stair-guard-crc", "riserMax");
    pub const TREAD_MIN_DWELLING: RowRef = RowRef::key("dwelling-stair-guard-crc", "treadMin");
    pub const UNIFORMITY: RowRef = RowRef::key("dwelling-stair-guard-crc", "variationMax");
    pub const WIDTH_MIN_DWELLING: RowRef = RowRef::key("dwelling-stair-guard-crc", "widthMin");
    /// Landing depth and flight rise of a dwelling stair (candidate `dwelling-stair-crc`).
    pub const LANDING_DEPTH_DWELLING: RowRef = RowRef::key("dwelling-stair-crc", "landingDepthMin");
    pub const FLIGHT_RISE_MAX_DWELLING: RowRef = RowRef::key("dwelling-stair-crc", "flightRiseMax");
    /// No CBC stair width row exists, in the bundled rulebook or in B1 (design
    /// 7.3 says "per CBC rows (have)", but none is there): a stair of any other
    /// occupancy is held until one is added (CBC 1011.2).
    pub const WIDTH_MIN_OTHER: RowRef = RowRef::key("stair-width-min", "other");
    pub const HANDRAIL_RISERS_MIN_DWELLING: RowRef = RowRef::key("dwelling-stair-guard-crc", "handrailRisersMin");
    pub const HANDRAIL_MIN_DWELLING: RowRef = RowRef::key("dwelling-stair-guard-crc", "handrailHeightMin");
    pub const HANDRAIL_MAX_DWELLING: RowRef = RowRef::key("dwelling-stair-guard-crc", "handrailHeightMax");
    pub const OPENING_SPHERE: RowRef = RowRef::key("dwelling-stair-guard-crc", "guardOpeningSphere");
    pub const GUARD_DROP: RowRef = RowRef::key("guard-required-drop", "dropTrigger");
    pub const GUARD_ZONE: RowRef = RowRef::key("guard-required-drop", "horizontalZone");
    /// 42 in (CBC 1015.3): guards of 3+ unit buildings and every other occupancy (owner decision 3).
    pub const GUARD_HEIGHT_OTHER: RowRef = RowRef::key("guard-height-cbc-1015", "min");
    /// 36 in (CRC R312.1.2): guards of 1-2 unit dwellings (owner decision 3,
    /// 2026-12-09). Not a rulebook row: the recorded deviation
    /// [`DWELLING_GUARD_DEVIATION`], read through `eo_data::standards::deviation`
    /// only once it is approved; until then a dwelling's guard is held
    /// (decision 3), and so is every element that needs one.
    pub const GUARD_HEIGHT_DWELLING: RowRef = RowRef::scalar(DWELLING_GUARD_DEVIATION);
    /// The deviation W2-1 records (B1) for the dwelling guard height.
    pub const DWELLING_GUARD_DEVIATION: &str = "dwelling-guard-height-36in";
    pub const LANDING_DROP_DWELLING: RowRef = RowRef::key("exterior-door-landing-drop-dwelling", "dwellingDropMax");
    pub const LANDING_SLOPE_MAX: RowRef = RowRef::key("exterior-door-landing-drop-dwelling", "exteriorLandingSlopeMax");
    pub const STAIR_WIDTH_SHARE: RowRef = RowRef::key("front-setback-stairs-fences-sf", "stairWidthShareMax");
    /// A warped driveway's rail or diverter (SFPW minor encroachment, node/35276; design G3).
    pub const WARP_RAIL_MIN: RowRef = RowRef::key("warped-driveway-encroachment-sf", "railOrDiverterMin");
    pub const ENCROACH_WIDTH_SHARE: RowRef = RowRef::key("minor-sidewalk-encroachment-limits-sf", "widthShareMax");
    pub const ENCROACH_AREA_SHARE: RowRef = RowRef::key("minor-sidewalk-encroachment-limits-sf", "areaShareMax");
    pub const SLAB_EMBED: RowRef = RowRef::key("sidewalk-slab-thickness-color-sf", "thickness");
    pub const STEPPED_WALK_GRADE: RowRef = RowRef::scalar("sidewalk-stepped-steep-street-sf");
    /// 2025 CBC 1011.5.4.1: the bottom riser may vary across the width on a
    /// walk sloping at most 1:12 (NEW-S, design 7.3 step 6).
    pub const BOTTOM_RISER_SLOPE: RowRef = RowRef::key("stair-bottom-riser-sloped-walk", "slopeAcrossWidthMax");

    /// Every scalar row above read from the rulebook (the handrail band is read
    /// as a range; the dwelling guard is the deviation, read on its own).
    pub const ALL: [RowRef; 33] = [
        RISER_MIN,
        RISER_MAX_OTHER,
        TREAD_MIN_OTHER,
        LANDING_DEPTH_OTHER,
        FLIGHT_RISE_MAX_OTHER,
        THRESHOLD_MAX,
        SHOP_ENTRY_STEPS_MAX,
        RAMP_SLOPE_MAX,
        LEVEL_CHANGE_MAX,
        THROUGHWAY,
        RISER_MAX_DWELLING,
        TREAD_MIN_DWELLING,
        UNIFORMITY,
        WIDTH_MIN_DWELLING,
        LANDING_DEPTH_DWELLING,
        FLIGHT_RISE_MAX_DWELLING,
        WIDTH_MIN_OTHER,
        HANDRAIL_RISERS_MIN_DWELLING,
        HANDRAIL_MIN_DWELLING,
        HANDRAIL_MAX_DWELLING,
        OPENING_SPHERE,
        GUARD_DROP,
        GUARD_ZONE,
        GUARD_HEIGHT_OTHER,
        LANDING_DROP_DWELLING,
        LANDING_SLOPE_MAX,
        STAIR_WIDTH_SHARE,
        WARP_RAIL_MIN,
        ENCROACH_WIDTH_SHARE,
        ENCROACH_AREA_SHARE,
        SLAB_EMBED,
        STEPPED_WALK_GRADE,
        BOTTOM_RISER_SLOPE,
    ];
}

/// The row values the planner read, by row (missing rows are absent).
#[derive(Clone, Debug, Default)]
pub struct Rows {
    values: std::collections::HashMap<(&'static str, Option<&'static str>), f64>,
    /// The rulebook's id and layer chain, for cache keys.
    pub tag: String,
}

impl Rows {
    /// Every planner row read from a rulebook (an object row's key, or a
    /// `[min, max]` pair's ends as `min`/`max` of the key).
    pub fn from_rulebook(rb: &Rulebook) -> Self {
        let all = row::ALL;
        let mut values = std::collections::HashMap::new();
        for r in all {
            let v = match r.key {
                None => rb.metric(r.id).ok(),
                Some(k) => rb.metric_key(r.id, k).ok(),
            };
            if let Some(v) = v {
                values.insert((r.id, r.key), v);
            }
        }
        // the handrail band is a [min, max] pair
        if let Ok([lo, hi]) = rb.metric_range(row::HANDRAIL_OTHER.id, "height") {
            values.insert((row::HANDRAIL_OTHER.id, Some("height-min")), lo);
            values.insert((row::HANDRAIL_OTHER.id, Some("height-max")), hi);
        }
        // a dwelling's guard: the owner's 36 in once the deviation is approved (decision 3)
        if let Ok(v) = eo_data::standards::deviation(row::DWELLING_GUARD_DEVIATION) {
            values.insert((row::GUARD_HEIGHT_DWELLING.id, row::GUARD_HEIGHT_DWELLING.key), v);
        }
        Self { values, tag: rb.layer_ids().join(">") }
    }

    /// Set a value directly (test fixtures that mirror rows not yet in the rulebook).
    pub fn with(mut self, r: RowRef, v: f64) -> Self {
        self.values.insert((r.id, r.key), v);
        self
    }

    /// The row's value, or None when the rulebook lacks it.
    pub fn get(&self, r: RowRef) -> Option<f64> {
        self.values.get(&(r.id, r.key)).copied()
    }

    /// Set the other-occupancy handrail band directly (test fixtures).
    pub fn with_handrail_other(mut self, lo: f64, hi: f64) -> Self {
        self.values.insert((row::HANDRAIL_OTHER.id, Some("height-min")), lo);
        self.values.insert((row::HANDRAIL_OTHER.id, Some("height-max")), hi);
        self
    }

    /// The other-occupancy handrail band (`public-stair-circular-handrail`).
    pub fn handrail_other(&self) -> Option<[f64; 2]> {
        Some([self.values.get(&(row::HANDRAIL_OTHER.id, Some("height-min")))?.to_owned(), self.values.get(&(row::HANDRAIL_OTHER.id, Some("height-max")))?.to_owned()])
    }

    /// A digest of every value read, for cache keys.
    pub fn digest(&self) -> String {
        let mut v: Vec<String> = self.values.iter().map(|((i, k), x)| format!("{i}/{}={x:.6}", k.unwrap_or(""))).collect();
        v.sort();
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.tag.hash(&mut h);
        v.hash(&mut h);
        format!("{:016x}", h.finish())
    }
}

/// Stage F0 from a kit plan at base 0 (design 3.2): the building's fronts
/// (frame edges facing a street), its storey-0 openings, its storey stack and
/// the typology fields the kit record carries. The assessor class, units and
/// ground-floor categories come from `building-metadata/v1` through the data
/// track's join; `meta` passes them in.
pub fn from_kit(building: u32, planned: &eo_kit::pipeline::Planned, meta: TypologyIn) -> FrontageInput {
    let plan = &planned.plan;
    let frame = &planned.frame;
    let fronts: Vec<FrontEdge> = frame
        .edges
        .iter()
        .filter(|e| e.role == "front" || e.role == "front-secondary")
        .map(|e| FrontEdge { index: e.index, a: [e.start.x, e.start.z], b: [e.end.x, e.end.z], n: [e.n.x, e.n.z] })
        .collect();
    let mut openings = vec![];
    for rec in &plan.edges {
        if !fronts.iter().any(|f| f.index == rec.index) {
            continue;
        }
        // an opening the kit squeezed to nothing on a short edge (s1 <= s0) has no door or sill to plan
        for o in rec.openings.iter().filter(|o| o.storey == 0 && o.s1 > o.s0 && o.y1 > o.y0) {
            let kind = match o.type_.as_str() {
                "entrance" => OpeningKind::Entrance,
                "storefront" => OpeningKind::Storefront,
                "roller" => OpeningKind::Roller,
                "portal" => OpeningKind::Portal,
                _ => OpeningKind::Window,
            };
            // the leaf stands at -recess behind the wall face (kit w: + outward)
            let recess = plan
                .parts
                .iter()
                .filter(|p| p.kind == "door-leaf" && p.meta.get("aperture").and_then(|v| v.as_str()) == Some(o.id.as_str()))
                .map(|p| (-p.w1).max(0.0))
                .fold(0.0, f64::max);
            let kit_rise = plan
                .apertures
                .iter()
                .find(|a| a.get("id").and_then(|v| v.as_str()) == Some(o.id.as_str()))
                .and_then(|a| a.get("stoop"))
                .and_then(|s| Some(s.get("risers")?.as_f64()? * s.get("riser")?.as_f64()?));
            openings.push(OpeningIn {
                id: o.id.clone(),
                kind,
                edge: rec.index,
                storey: o.storey,
                s0: o.s0,
                s1: o.s1,
                y0: o.y0 - plan.base_y,
                y1: o.y1 - plan.base_y,
                recess,
                kit_rise,
            });
        }
    }
    let storeys = StoreysIn {
        bottoms: plan.storeys.iter().map(|s| s.y0).collect(),
        tops: plan.storeys.iter().map(|s| s.y1).collect(),
        floor_level: plan.floor_level,
        base_slot: 0.0,
        roof_top: plan.envelope.roof_top,
    };
    let mut typology = meta;
    typology.archetype = Some(planned.classified.archetype.to_string());
    if typology.year_built.is_none() && planned.classified.year_built.is_finite() && planned.classified.year_built > 0.0 {
        typology.year_built = Some(planned.classified.year_built as i32);
    }
    if planned.classified.archetype == eo_kit::classify::PARKING_STRUCTURE {
        typology.excluded = Some(Exclusion::ParkingStructure);
    } else if eo_kit::fillmore_geary_buildings::is_authored_plan(plan) {
        // Bespoke Fillmore-Geary corridor storefronts & the elevated Webster St skybridge
        // author their own grounded plinths/piers; skip generic frontage base bands so
        // there is zero coplanar Z-fighting and zero base band blocking Webster Street.
        typology.excluded = Some(Exclusion::Authored);
    }
    typology.osm_shop_or_amenity |= planned.classified.has_retail_ground;
    let bays = plan
        .edges
        .iter()
        .filter(|e| fronts.iter().any(|f| f.index == e.index))
        .flat_map(|e| e.bays.iter().map(move |b| (e.index, b.s0, b.s1)))
        .collect();
    FrontageInput {
        building,
        record_id: planned.classified.record_id.clone(),
        footprint: frame.polygon.iter().map(|p| [p.x, p.z]).collect(),
        storey0_ring: None,
        fronts,
        openings,
        storeys,
        typology,
        lot: None,
        areas: vec![],
        bays,
    }
}

#[cfg(test)]
mod fillmore_geary_frontage_tests {
    use super::*;

    #[test]
    fn authored_fillmore_geary_buildings_exclude_generic_frontage_and_restore_when_off() {
        let root = eo_kit::repo_root().expect("repo root");
        let (_, kc) = eo_kit::city::KitCity::load(&root).expect("city");
        for key in ["32964237", "118481248", "148481441", "256763516", "ds8411"] {
            let (idx, rec) = kc.records.iter().enumerate().find(|(_, r)| r.key == key).unwrap();
            eo_kit::fillmore_geary_buildings::with_enabled_override(true, || {
                let p = eo_kit::pipeline::plan_building(rec, &kc.world, idx as u32, 0.0).unwrap();
                let fi = from_kit(idx as u32, &p, TypologyIn::default());
                assert_eq!(fi.typology.excluded, Some(Exclusion::Authored), "{key} must exclude generic frontage when authored");
            });
            eo_kit::fillmore_geary_buildings::with_enabled_override(false, || {
                let p = eo_kit::pipeline::plan_building(rec, &kc.world, idx as u32, 0.0).unwrap();
                let fi = from_kit(idx as u32, &p, TypologyIn::default());
                assert_ne!(fi.typology.excluded, Some(Exclusion::Authored), "{key} must restore frontage when kill switch off");
            });
        }
    }
}
