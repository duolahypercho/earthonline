//! Source areas and their priors (design 4.3, P10): a trait stated by a
//! district document applies only inside that document's polygon. Outside
//! every polygon the generic type (TG) or the survey applies (decision 12).
//!
//! Polygons come from DataSF Historic Districts (63x5-g3m4) and each
//! document's study area, baked by track W2-1 (commit A4) into
//! `public/data/sf/sf-frontage-areas-v1.json.gz` with its NOTICE.

use crate::P2;
use serde::{Deserialize, Serialize};

/// An entry subtype a document states for a period (Sunset HCS).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EntrySubtype {
    /// The entry at ground level.
    Ground,
    /// A straight stair beside the garage to a recessed door.
    StraightSideStair,
    /// An entry tunnel beside the garage.
    Tunnel,
}

/// A trait a source document states, quoted with its page.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AreaTrait {
    /// The stoop stands beside the bay.
    StairBesideBay,
    /// The stair's sides are solid (cheeks), not balustrades.
    SolidCheeks,
    /// Yards are terraced.
    TerracedYards,
    /// Board-formed concrete site walls.
    BoardFormedWalls,
    /// A cast-stone site wall on the property line.
    CastStoneSiteWall,
    /// Stone site walls with an iron fence.
    StoneWallIronFence,
    /// A granite or cast-stone base course.
    StoneBase,
    /// Entry subtypes by year built: (from, to inclusive, subtype).
    EntryByYear(Vec<(i32, i32, EntrySubtype)>),
}

/// One source document's area.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SourceArea {
    pub id: String,
    pub document: String,
    pub polygon: Vec<P2>,
    /// Period of significance, where the dataset gives one.
    pub period: Option<(i32, i32)>,
    /// (trait, quote, page).
    pub traits: Vec<(AreaTrait, String, String)>,
    /// The polygon stands in for the document's own study area (decision 12's
    /// interim Sunset/Parkside neighbourhood).
    pub approximate: bool,
}

impl SourceArea {
    pub fn contains(&self, p: P2) -> bool {
        point_in_ring(p, &self.polygon)
    }
    pub fn has(&self, want: &AreaTrait) -> bool {
        self.traits.iter().any(|(t, _, _)| std::mem::discriminant(t) == std::mem::discriminant(want))
    }
}

/// Even-odd point in polygon (x/z).
pub fn point_in_ring(p: P2, ring: &[P2]) -> bool {
    let mut inside = false;
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let (a, b) = (ring[i], ring[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// The source areas as the planner reads them.
pub trait AreaSource: Send + Sync {
    /// Every area whose polygon holds `p`.
    fn areas_at(&self, p: P2) -> Vec<&SourceArea>;
    /// The digest of the baked areas file (for cache keys; empty: none read).
    fn digest(&self) -> String;
}

/// An in-memory list of areas (the reader's output, and the test fixture).
#[derive(Clone, Debug, Default)]
pub struct AreaList {
    pub areas: Vec<SourceArea>,
    pub digest: String,
}

impl AreaSource for AreaList {
    fn areas_at(&self, p: P2) -> Vec<&SourceArea> {
        self.areas.iter().filter(|a| a.contains(p)).collect()
    }
    fn digest(&self) -> String {
        self.digest.clone()
    }
}
