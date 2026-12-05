//! A level's triangle budget, from the programme's one cap table
//! (`native/eo-props/data/veg-budget.json`, compiled in; spec 5.4 item 9).
//!
//! With `--crown-v2` off (`v1`) a level keeps the coupling the generator
//! always had: the wood is thinned (`mesh.rs` `sides`, the squeeze) until it
//! is inside `wood_share` of the level's cap, and the leaves take what the
//! wood leaves (`room = cap - wood`): any wood triangle added removes leaf
//! cards. With it on (`v2`) the near cap goes by the variant's size class and
//! the wood and the leaves each have a fixed budget, so wood never takes leaf
//! room. Either way the trunk allowance (trunk-base geometry: collars, roots;
//! `--trunk-base`) is its own and never enters the leaf room.
//!
//! The knob ladder (spec 8.6) is in the same file, as data; `knobs` reads it.

use super::cook::CookFlags;
use super::form::Level;
use anyhow::{Context, Result};
use serde::Deserialize;
use std::sync::OnceLock;

/// The table, compiled in (its digest is in the arbor cook's key).
pub const BUDGET_JSON: &str = include_str!("../../data/veg-budget.json");

/// A pool variant's nominal size class (by its grown height).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SizeClass {
    Small,
    Medium,
    Large,
}

impl SizeClass {
    /// The class of a tree `h` metres tall (the table's `size_class_m`).
    pub fn of_height(h: f64) -> SizeClass {
        let t = table();
        if h < t.size_class_m.small_below {
            SizeClass::Small
        } else if h > t.size_class_m.large_above {
            SizeClass::Large
        } else {
            SizeClass::Medium
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            SizeClass::Small => "small",
            SizeClass::Medium => "medium",
            SizeClass::Large => "large",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct SizeClassM {
    pub small_below: f64,
    pub large_above: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct V1Level {
    pub cap: usize,
    pub trunk_allowance: usize,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct ByClass {
    pub small: usize,
    pub medium: usize,
    pub large: usize,
}

impl ByClass {
    pub fn of(&self, s: SizeClass) -> usize {
        match s {
            SizeClass::Small => self.small,
            SizeClass::Medium => self.medium,
            SizeClass::Large => self.large,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct V2Level {
    pub cap: ByClass,
    pub trunk_allowance: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct V1 {
    pub wood_share: f64,
    pub near: V1Level,
    pub mid: V1Level,
    pub far: V1Level,
}

#[derive(Clone, Debug, Deserialize)]
pub struct V2 {
    pub wood_share: f64,
    pub near: V2Level,
    pub mid: V2Level,
    pub far: V2Level,
}

/// One rung of the knob ladder: what it changes, from what to what, its estimated saving per
/// bench path (ms, [most, least]) and, once pulled, the measured one.
#[derive(Clone, Debug, Deserialize)]
pub struct Knob {
    pub rank: u32,
    pub knob: String,
    pub param: String,
    pub now: Option<f64>,
    pub pulled: f64,
    pub estimate_ms: std::collections::BTreeMap<String, [f64; 2]>,
    pub measured_ms: Option<std::collections::BTreeMap<String, f64>>,
}

/// (`--arbor2`) The grown trees' near level: its wood this many times the share's, the cap
/// raised by the extra (the leaves keep their room).
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Arbor2 {
    pub near_wood_factor: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Table {
    pub version: u32,
    pub size_class_m: SizeClassM,
    pub v1: V1,
    pub v2: V2,
    pub arbor2: Arbor2,
    pub knobs: Vec<Knob>,
}

impl Table {
    pub fn parse(text: &str) -> Result<Table> {
        serde_json::from_str(text).context("veg-budget.json")
    }
}

/// The table (parsed once; a malformed table is a build-time mistake the tests catch).
pub fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| Table::parse(BUDGET_JSON).expect("eo-props data/veg-budget.json"))
}

/// The knob ladder, in the order it is pulled.
pub fn knobs() -> &'static [Knob] {
    &table().knobs
}

/// How a level's leaves are budgeted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LeafRoom {
    /// What the wood leaves of the cap (v1).
    Remainder,
    /// A fixed number of triangles (v2).
    Fixed(usize),
}

/// One level's budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelBudget {
    /// The triangles the wood and the leaves share (v1) or the level's whole cap (v2).
    pub cap: usize,
    /// The wood's limit: thinned until it is at or under this many triangles.
    pub wood_limit: f64,
    pub leaf: LeafRoom,
    /// The trunk-base triangles the level may add (`--trunk-base`), outside the leaf room.
    pub trunk_allowance: usize,
}

impl LevelBudget {
    /// Whether `wood` triangles of wood are inside the wood's limit (the squeeze stops there).
    pub fn wood_fits(&self, wood: usize) -> bool {
        wood as f64 <= self.wood_limit
    }
    /// The triangles the leaves may take after `wood` triangles of wood (trunk-base triangles
    /// are never counted here).
    pub fn leaf_room(&self, wood: usize) -> usize {
        match self.leaf {
            LeafRoom::Remainder => self.cap.saturating_sub(wood),
            LeafRoom::Fixed(n) => n,
        }
    }
    /// The most triangles a form of this level may have: v1 its cap plus the trunk allowance (the
    /// allowance is spent outside the shared budget), v2 its cap (the allowance comes off it).
    pub fn hard_cap(&self) -> usize {
        match self.leaf {
            LeafRoom::Remainder => self.cap + self.trunk_allowance,
            LeafRoom::Fixed(_) => self.cap,
        }
    }
}

/// A level's budget for a variant of size class `size` under the cook's flags (`crown_v2`, and
/// `arbor2`: its near level's wood `Arbor2::near_wood_factor` times the share's, the cap raised
/// by the extra so the leaves keep their room).
pub fn level(level: Level, size: SizeClass, flags: &CookFlags) -> LevelBudget {
    let b = level_base(level, size, flags);
    if !(flags.arbor2 && level == Level::Near) {
        return b;
    }
    let extra = (b.wood_limit * (table().arbor2.near_wood_factor - 1.0)).max(0.0).floor();
    LevelBudget { cap: b.cap + extra as usize, wood_limit: b.wood_limit + extra, ..b }
}

fn level_base(level: Level, size: SizeClass, flags: &CookFlags) -> LevelBudget {
    let t = table();
    if !flags.crown_v2 {
        let l = match level {
            Level::Near => t.v1.near,
            Level::Mid => t.v1.mid,
            Level::Far => t.v1.far,
        };
        return LevelBudget { cap: l.cap, wood_limit: l.cap as f64 * t.v1.wood_share, leaf: LeafRoom::Remainder, trunk_allowance: l.trunk_allowance };
    }
    let l = match level {
        Level::Near => t.v2.near,
        Level::Mid => t.v2.mid,
        Level::Far => t.v2.far,
    };
    let cap = l.cap.of(size);
    let shared = cap.saturating_sub(l.trunk_allowance);
    let wood = (shared as f64 * t.v2.wood_share).floor() as usize;
    LevelBudget { cap, wood_limit: wood as f64, leaf: LeafRoom::Fixed(shared - wood), trunk_allowance: l.trunk_allowance }
}

/// The near level's cap for a variant of size class `size`, under the cook's flags
/// (`cook::flags`): what every package that quotes the near cap quotes (it was the arbor
/// module's `NEAR_TRIANGLES`).
pub fn near_cap(size: SizeClass) -> usize {
    level(Level::Near, size, &super::cook::flags()).cap
}

#[cfg(test)]
mod tests {
    use super::super::tests::forms;
    use super::*;

    /// The generator's budgets before the table (eo-props arbor mesh.rs at 1e5bcdf6):
    /// `NEAR_TRIANGLES`, `MID_TRIANGLES`, `FAR_TRIANGLES`, `WOOD_SHARE`.
    const BEFORE: [usize; 3] = [6000, 900, 320];
    const BEFORE_WOOD_SHARE: f64 = 0.3;

    /// With `--crown-v2` off, every one of the 288 forms' levels is budgeted as before the table:
    /// the same cap, the same wood squeeze (the same stop at every wood count up to the cap) and
    /// the leaves the cap less the wood.
    #[test]
    fn with_crown_v2_off_every_form_keeps_the_old_coupling() {
        let mut n = 0;
        for f in forms().forms.iter().flatten() {
            n += 1;
            let size = SizeClass::of_height(f.height_m);
            let b = level(f.level, size, &CookFlags::OFF);
            let cap = BEFORE[f.level as usize];
            assert_eq!(b.cap, cap);
            let wood = f.mesh.user.wood_triangles as usize;
            assert_eq!(b.leaf_room(wood), cap.saturating_sub(wood), "{:?} {:?}", f.taxon, f.level);
            for w in [0, wood, wood + 1, cap / 2, cap] {
                assert_eq!(b.wood_fits(w), w as f64 <= cap as f64 * BEFORE_WOOD_SHARE, "{w} at {cap}");
            }
            // every size class alike
            for s in [SizeClass::Small, SizeClass::Medium, SizeClass::Large] {
                assert_eq!(level(f.level, s, &CookFlags::OFF), b);
            }
        }
        assert_eq!(n, 288, "six species, 16 variants, three levels");
        for (l, &cap) in [Level::Near, Level::Mid, Level::Far].iter().zip(&BEFORE) {
            assert_eq!(level(*l, SizeClass::Medium, &CookFlags::OFF).cap, cap);
        }
        assert_eq!(near_cap(SizeClass::Large), 6000, "the base's near cap (it was NEAR_TRIANGLES)");
    }

    /// The trunk allowance never enters the leaf room: with `--crown-v2` off it is spent outside
    /// the shared cap (the leaves the cap less the wood whatever the trunk uses); with it on it
    /// comes off the cap before the wood and the leaves, whose budgets are fixed.
    #[test]
    fn the_trunk_allowance_never_enters_the_leaf_room() {
        let v2 = CookFlags { crown_v2: true, ..CookFlags::OFF };
        for l in [Level::Near, Level::Mid, Level::Far] {
            for s in [SizeClass::Small, SizeClass::Medium, SizeClass::Large] {
                let b = level(l, s, &CookFlags::OFF);
                let without = LevelBudget { trunk_allowance: 0, ..b };
                for w in [0, 100, b.cap / 3, b.cap] {
                    assert_eq!(b.leaf_room(w), without.leaf_room(w));
                    assert_eq!(b.leaf_room(w) + w.min(b.cap), b.cap);
                }
                assert_eq!(b.hard_cap(), b.cap + b.trunk_allowance);
                let c = level(l, s, &v2);
                let LeafRoom::Fixed(leaf) = c.leaf else { panic!("v2 leaves are fixed") };
                for w in [0, 100, c.cap / 3, c.cap] {
                    assert_eq!(c.leaf_room(w), leaf, "the wood never takes the leaves' room under v2");
                }
                assert_eq!(leaf + c.wood_limit as usize + c.trunk_allowance, c.cap);
                assert_eq!(c.hard_cap(), c.cap);
            }
        }
        let near = |s| level(Level::Near, s, &v2).cap;
        assert_eq!((near(SizeClass::Small), near(SizeClass::Medium), near(SizeClass::Large)), (5000, 7000, 9000));
        assert!(level(Level::Near, SizeClass::Medium, &v2).trunk_allowance <= 300);
    }

    /// (`--arbor2`) the near level's wood three times the share's and its cap raised by the
    /// extra, the leaves' room as without it; the mid and far levels as without it.
    #[test]
    fn the_grown_trees_near_wood_is_three_times_with_the_leaves_room_kept() {
        for base in [CookFlags::OFF, CookFlags { crown_v2: true, ..CookFlags::OFF }] {
            let grown = CookFlags { arbor2: true, ..base };
            for s in [SizeClass::Small, SizeClass::Medium, SizeClass::Large] {
                let (a, b) = (level(Level::Near, s, &base), level(Level::Near, s, &grown));
                assert!((b.wood_limit - 3.0 * a.wood_limit).abs() <= 1.0, "{s:?}: {} vs {}", b.wood_limit, a.wood_limit);
                assert_eq!(b.cap - a.cap, (b.wood_limit - a.wood_limit) as usize);
                assert_eq!(a.leaf_room(a.wood_limit as usize), b.leaf_room(b.wood_limit as usize), "{s:?}: the leaves keep their room");
                for l in [Level::Mid, Level::Far] {
                    assert_eq!(level(l, s, &base).cap, level(l, s, &grown).cap);
                }
            }
        }
    }

    /// The knob ladder: ten rungs in order, each with an estimated saving on street_walk that is a
    /// saving (or nothing), none measured yet.
    #[test]
    fn the_knob_ladder_is_the_specs() {
        let k = knobs();
        assert_eq!(k.len(), 10);
        for (i, r) in k.iter().enumerate() {
            assert_eq!(r.rank as usize, i + 1);
            let sw = r.estimate_ms.get("street_walk").expect("a street_walk estimate");
            assert!(sw[0] <= sw[1] && sw[1] <= 0.0, "{}: {sw:?}", r.knob);
            assert!(r.measured_ms.is_none());
        }
        assert_eq!(table().version, 1);
    }
}
