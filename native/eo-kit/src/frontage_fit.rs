//! The frontage fit (frontage design v2, 3.6): what the street-to-house
//! planner (`eo-frontage`) fixed for a building, as a plain struct the kit
//! reads while it plans that building.
//!
//! The building datum is split in two:
//!
//! - y_d, the ground at the primary door's foot, is the plan's `base_y`;
//! - R, the rise of the storey-0 finished floor above y_d, replaces the
//!   archetype's own floor band (`floor_rise`); it is never added to it.
//!
//! The height model is unchanged, so the roof stands at y_d + height and moves
//! only by y_d - base_y(today) (gate G13), and no floor is lifted twice.
//!
//! The fit reaches the archetypes through [`with_fit`], scoped to one plan on
//! one thread (as `garages::with_site` does), so `pipeline::plan_building`
//! keeps its signature: `with_fit(&rec.id, &fit, || plan_building(rec, world,
//! id, fit.y_d))`. A building with no fit plans exactly as before.

use serde::{Deserialize, Serialize};
use std::cell::RefCell;

/// Which level an opening is on (design 6.2, P4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OpeningLevel {
    /// The main (storey-0 finished) floor.
    Main,
    /// On grade: a garage under a bay or under the main floor, a basement door.
    Grade,
    /// A level group of a split storey (D5).
    Group(u8),
}

/// One storey-0 opening's level as the frontage fixed it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpeningFit {
    /// The kit's opening id (`OpeningRecord::id`).
    pub id: String,
    /// The kit frame's edge index.
    pub edge: usize,
    pub s0: f64,
    pub s1: f64,
    pub level: OpeningLevel,
    /// The opening's sill, world metres, where the frontage fixed one (a door's
    /// threshold, a garage's sill); None: the kit's own.
    pub sill_y: Option<f64>,
    /// A main-level window the ground in front would bury (design 6.2 step 6):
    /// drawn as a blank base panel, never raised.
    #[serde(default)]
    pub blank: bool,
}

/// Kit parts the frontage draws instead (it owns them under the fit).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Suppress {
    /// The archetype's stoop: its steps, cheeks, rails and porch posts.
    pub stoop: bool,
    /// The base plinth (the frontage's base band takes its place).
    pub plinth: bool,
    /// Skirt above grade.
    pub skirt_above_grade: bool,
}

/// A level group of a split storey (D5): bays `[bay0, bay1)` on their own floor.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelGroup {
    pub bay0: usize,
    pub bay1: usize,
    /// The group's floor above y_d.
    pub rise: f64,
}

/// What the frontage fixed for one building (design 3.6).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrontageFit {
    /// The ground at the primary door's foot: the kit's base_y, world metres.
    pub y_d: f64,
    /// The storey-0 finished floor above y_d. None: held, the archetype keeps
    /// its own floor.
    pub floor_rise: Option<f64>,
    pub openings: Vec<OpeningFit>,
    /// The storey-0 wall line on the lot (D4); None: the footprint.
    pub storey0_ring: Option<Vec<[f64; 2]>>,
    pub suppress: Suppress,
    /// Level groups (D5); empty: one group.
    pub groups: Vec<LevelGroup>,
}

impl FrontageFit {
    /// The fit's level for an opening of the kit, by id.
    pub fn opening(&self, id: &str) -> Option<&OpeningFit> {
        self.openings.iter().find(|o| o.id == id)
    }

    /// The fit's storey-0 opening on a kit edge over the span [s0, s1]: by
    /// position, so the kit's opening ids (a plan counter) need not match the
    /// F0 plan's. The fit's span must lie within `SPAN_MATCH_M` at both ends.
    pub fn opening_at(&self, edge: usize, s0: f64, s1: f64) -> Option<&OpeningFit> {
        self.openings.iter().find(|o| o.edge == edge && (o.s0 - s0).abs() <= SPAN_MATCH_M && (o.s1 - s1).abs() <= SPAN_MATCH_M)
    }

    /// A digest of the fit for cache keys (stable across runs and machines).
    pub fn digest(&self) -> String {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        serde_json::to_string(self).unwrap_or_default().hash(&mut h);
        format!("{:016x}", h.finish())
    }
}

/// How far a fit's opening span may differ from the kit's at each end and
/// still be the same opening: the kit's own geometric epsilon (`elevation.rs`
/// compares spans at 1e-4 m), so only float noise between the F0 plan and the
/// final plan is absorbed.
pub const SPAN_MATCH_M: f64 = 1e-4;

thread_local! {
    static FIT: RefCell<Option<(String, FrontageFit)>> = const { RefCell::new(None) };
}

/// Run `f` (one building's plan) with the fit of record `key` in force on this
/// thread; the previous fit, if any, is restored after, even on a panic.
pub fn with_fit<R>(key: &str, fit: &FrontageFit, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<(String, FrontageFit)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            FIT.with(|s| *s.borrow_mut() = prev);
        }
    }
    let _restore = Restore(FIT.with(|s| s.replace(Some((key.to_string(), fit.clone())))));
    f()
}

/// The fit the plan of record `key` runs with on this thread (None: no fit,
/// the archetype as before).
pub fn current(key: &str) -> Option<FrontageFit> {
    FIT.with(|s| s.borrow().as_ref().filter(|(k, _)| k == key).map(|(_, fit)| fit.clone()))
}

/// The storey-0 floor rise the archetype uses: the fit's measured or ruled
/// rise where it has one, else the archetype's own (`own`).
pub fn floor_rise_or(key: &str, own: f64) -> f64 {
    current(key).and_then(|f| f.floor_rise).unwrap_or(own)
}

/// Whether the frontage draws this building's stoop.
pub fn stoop_suppressed(key: &str) -> bool {
    current(key).map(|f| f.suppress.stoop).unwrap_or(false)
}
