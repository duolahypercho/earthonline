//! HELD elements (design P5, P6, gate G17): an element with no sourced value,
//! or one that cannot fit fixed data, is not built. The building keeps today's
//! output for that element and the plan lists it here with its reason, so the
//! census can count every held element per type and say what would unlock it.

use serde::{Deserialize, Serialize};

/// The element that was held.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Element {
    /// The storey-0 floor rise R (and with it the stair at a main door).
    FloorRise,
    /// A main-level door's whole risers.
    MainDoor,
    /// A grade-level opening's sill (garage, basement door).
    GradeOpening,
    Stair,
    Landing,
    Handrail,
    Guard,
    Driveway,
    /// The step at the downhill jamb of a garage door at zero setback.
    SillStep,
    Warp,
    Wall,
    Terrace,
    /// A freestanding site wall or its coping (no thickness or coping source).
    SiteWall,
    /// The ground classes of a setback (lawn, planting, paving).
    YardClasses,
    StorefrontEntry,
    /// A storefront front that falls more than one riser per bay (split storey).
    SplitStorey,
    BaseBand,
    /// A window whose sill would be buried by the ground in front of it.
    Window,
    /// The source area's prior (a district trait).
    AreaPrior,
    /// The whole frontage of a building (typology R0, or no front).
    Building,
}

/// Why it was held.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Reason {
    /// A rulebook row the element needs is missing or unverified (row id, key).
    RowMissing { id: String, key: Option<String> },
    /// The survey did not measure the field the element needs (field name).
    Unmeasured { field: String },
    /// The value was measured but breaks today's rows, and the owner has not
    /// approved drawing measured non-compliant elements (decision 2).
    MeasuredBreaksRows { what: String },
    /// No placement fits the setback, the recess and the facade (stair solver).
    NoPlacement,
    /// Whole risers at the door do not fit the rows for the door's type.
    RisersDoNotFit,
    /// The element waits on an owner decision (by number).
    Decision { number: u8 },
    /// The element waits on a later kit change (D4 ring, D5 split storey).
    WaitsOn { commit: String },
    /// No source exists for the element (design 8.3).
    NoSource { what: String },
    /// Excluded building (typology R0: parking structure, authored, landmark).
    Excluded { why: String },
    /// No street or service front to plan.
    NoFront,
    /// The street core gave no ground under a point the plan needs.
    NoGround,
    /// Another door of the building is held, so the kit keeps every stoop it
    /// draws and the frontage draws none (no door gets two stairs).
    SiblingHeld,
}

/// One held element of one building.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Held {
    pub element: Element,
    pub reason: Reason,
    /// The front edge (kit frame edge index), where the element belongs to one.
    pub edge: Option<usize>,
    /// The opening id, where the element belongs to one.
    pub opening: Option<String>,
}

impl Held {
    pub fn new(element: Element, reason: Reason) -> Self {
        Self { element, reason, edge: None, opening: None }
    }
    pub fn on_edge(mut self, edge: usize) -> Self {
        self.edge = Some(edge);
        self
    }
    pub fn at_opening(mut self, id: &str) -> Self {
        self.opening = Some(id.to_string());
        self
    }
    pub fn row(element: Element, id: &str, key: Option<&str>) -> Self {
        Self::new(element, Reason::RowMissing { id: id.to_string(), key: key.map(str::to_string) })
    }
    pub fn unmeasured(element: Element, field: &str) -> Self {
        Self::new(element, Reason::Unmeasured { field: field.to_string() })
    }
}

/// Counts of held elements by element type, for the census report.
pub fn counts(held: &[Held]) -> std::collections::BTreeMap<Element, usize> {
    let mut out = std::collections::BTreeMap::new();
    for h in held {
        *out.entry(h.element).or_insert(0) += 1;
    }
    out
}
