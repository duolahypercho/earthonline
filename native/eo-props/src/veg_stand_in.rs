//! Which model the props library already holds stands for a plant, and every
//! mapped tree of a region with that model (`--planet-trees`).
//!
//! The order is the plant's own Latin name among the survey species, then the
//! closest relative by genus, then by family, then by leaf type and crown
//! shape. A palm is the library's one palm. A shrub or herb is its own name,
//! its ground plant, or nothing: a tree is no stand-in for it. Pure data: the
//! species table, the survey manifest, `plant-families-v1.json` and the plant
//! list. No place is named here.

use crate::arbor::species::SPECIES_TABLE_JSON;
use crate::survey_models;
use crate::veg_region::{Catalog, TreeSurvey};
use crate::veg_traits::{Cycle, Draw, Form, Leaves, PlantType};
use eo_data::osm_buildings::Tags;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

const FAMILIES: &str = include_str!("../data/plant-families-v1.json");
const PALMS: &str = "Arecaceae";

/// How the model was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Step {
    /// The plant's own name has a model.
    Species,
    Genus,
    Family,
    /// Leaf type and crown shape alone, or the one palm.
    Habit,
    /// The ground-plant library holds it.
    Ground,
    NotDrawn,
}

impl Step {
    pub fn name(self) -> &'static str {
        match self {
            Step::Species => "species",
            Step::Genus => "genus",
            Step::Family => "family",
            Step::Habit => "habit",
            Step::Ground => "ground",
            Step::NotDrawn => "not_drawn",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StandIn {
    pub step: Step,
    /// A row of the species table that has a survey model.
    pub row: Option<usize>,
    /// The street form that draws it where no survey model is loaded, `palm`
    /// for the library's palm. None with no `row`: no tree model.
    pub street: Option<String>,
}

/// What is known of the plant asked for.
#[derive(Clone, Debug, Default)]
pub struct Want {
    /// Latin names, the accepted one first.
    pub names: Vec<String>,
    pub family: Option<String>,
    pub leaves: Option<Leaves>,
    pub cycle: Option<Cycle>,
    /// Crown diameter over height.
    pub shape: Option<f32>,
    pub height_m: Option<f32>,
}

/// A row of the species table (only what the choice reads).
struct Kin {
    key: String,
    family: Option<String>,
    palm: bool,
    model: bool,
    needle: bool,
    evergreen: Option<bool>,
    height_m: Option<[f32; 2]>,
    spread_m: Option<[f32; 2]>,
    street: Option<String>,
}

#[derive(Deserialize)]
struct Table {
    rows: Vec<TableRow>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TableRow {
    key: String,
    family: Option<String>,
    rank: String,
    archetype: String,
    street_form: Option<String>,
    habit: Option<Habit>,
    leaf: Option<TableLeaf>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Habit {
    height_m: Option<[Option<f32>; 2]>,
    spread_m: Option<[Option<f32>; 2]>,
}
#[derive(Deserialize)]
struct TableLeaf {
    #[serde(rename = "type")]
    kind: Option<String>,
    persistence: Option<String>,
}

#[derive(Deserialize)]
struct Families {
    families: BTreeMap<String, String>,
}

/// A range from what a row gives; one end stands for both.
fn span(r: Option<[Option<f32>; 2]>) -> Option<[f32; 2]> {
    match r? {
        [Some(a), Some(b)] => Some([a, b]),
        [Some(a), None] | [None, Some(a)] => Some([a, a]),
        [None, None] => None,
    }
}

fn mid(r: [f32; 2]) -> f32 {
    (r[0] + r[1]) * 0.5
}

/// Lower case, without cultivar quotes or hybrid marks.
fn plain(s: &str) -> String {
    s.to_lowercase()
        .replace(['\'', '"'], "")
        .split_whitespace()
        .filter(|w| !matches!(*w, "x" | "×"))
        .map(|w| w.trim_start_matches('×'))
        .collect::<Vec<_>>()
        .join(" ")
}

fn genus(name: &str) -> &str {
    name.split(' ').next().unwrap_or(name)
}

struct Kinship {
    /// In the species table's order, so an index is a row.
    rows: Vec<Kin>,
    /// Genus (lower case) to family.
    families: BTreeMap<String, String>,
}

fn kinship() -> &'static Kinship {
    static K: OnceLock<Kinship> = OnceLock::new();
    K.get_or_init(|| {
        // (both files are compiled in; the tests read them)
        let table: Table = serde_json::from_str(SPECIES_TABLE_JSON).expect("species table");
        let more: Families = serde_json::from_str(FAMILIES).expect("plant-families-v1.json");
        let mut families: BTreeMap<String, String> = more.families.into_iter().map(|(g, f)| (g.to_lowercase(), f)).collect();
        let rows: Vec<Kin> = table
            .rows
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                let special = r.rank == "special";
                let key = if special { String::new() } else { plain(&r.key) };
                let leaf = r.leaf.as_ref();
                let habit = r.habit.as_ref();
                Kin {
                    palm: r.archetype == "palm" || r.family.as_deref() == Some(PALMS),
                    model: !special && survey_models::index(i).is_some(),
                    needle: match leaf.and_then(|l| l.kind.as_deref()) {
                        Some(kind) => matches!(kind, "needle" | "scale"),
                        None => r.archetype == "conifer",
                    },
                    evergreen: match leaf.and_then(|l| l.persistence.as_deref()) {
                        Some("evergreen") => Some(true),
                        Some("deciduous") => Some(false),
                        _ => None,
                    },
                    height_m: span(habit.and_then(|h| h.height_m)),
                    spread_m: span(habit.and_then(|h| h.spread_m)),
                    family: r.family,
                    street: r.street_form,
                    key,
                }
            })
            .collect();
        for r in rows.iter().filter(|r| !r.key.is_empty()) {
            if let Some(f) = &r.family {
                families.entry(genus(&r.key).to_owned()).or_insert_with(|| f.clone());
            }
        }
        Kinship { rows, families }
    })
}

/// The family of a Latin name's genus, where the data says.
pub fn family_of(name: &str) -> Option<&'static str> {
    kinship().families.get(genus(&plain(name))).map(String::as_str)
}

impl Kin {
    /// Smaller is closer: the leaf cycle, the leaf type, the crown's shape,
    /// the height, then the name.
    fn apart(&self, want: &Want) -> (bool, bool, f32, f32) {
        let needle = want.leaves.map(|l| l == Leaves::Needleleaved);
        let evergreen = want.cycle.map(|c| c == Cycle::Evergreen);
        let shape = self.spread_m.zip(self.height_m).map(|(s, h)| mid(s) / mid(h));
        let gap = |a: Option<f32>, b: Option<f32>| a.zip(b).map_or(f32::MAX, |(a, b)| (a - b).abs());
        (
            evergreen.is_some_and(|e| self.evergreen.is_some_and(|own| own != e)),
            needle.is_some_and(|n| n != self.needle),
            gap(shape, want.shape),
            gap(self.height_m.map(mid), want.height_m),
        )
    }
}

fn closest(want: &Want, keep: impl Fn(&Kin) -> bool) -> Option<usize> {
    let rows = &kinship().rows;
    (0..rows.len())
        .filter(|&i| rows[i].model && !rows[i].palm && keep(&rows[i]))
        .min_by(|&a, &b| {
            let (x, y) = (rows[a].apart(want), rows[b].apart(want));
            (x.0, x.1)
                .cmp(&(y.0, y.1))
                .then(x.2.total_cmp(&y.2))
                .then(x.3.total_cmp(&y.3))
                .then_with(|| rows[a].key.cmp(&rows[b].key))
        })
}

/// A tree's stand-in. None: the name, genus and family are all unknown and
/// nothing tells the leaf type or shape either.
pub fn tree(want: &Want) -> Option<StandIn> {
    let k = kinship();
    let names: Vec<String> = want.names.iter().map(|n| plain(n)).filter(|n| !n.is_empty()).collect();
    let found = |row: usize, step: Step| {
        Some(StandIn { step, row: Some(row), street: k.rows[row].street.clone() })
    };
    // a name, or a longer form of a row's name (a variety).
    let own = |n: &str| {
        (0..k.rows.len())
            .filter(|&i| {
                let key = &k.rows[i].key;
                !key.is_empty() && (n == key || n.strip_prefix(key.as_str()).is_some_and(|rest| rest.starts_with(' ')))
            })
            .max_by_key(|&i| k.rows[i].key.len())
    };
    let family = want.family.clone().or_else(|| names.iter().find_map(|n| family_of(n).map(str::to_owned)));
    let palm = || Some(StandIn { step: Step::Habit, row: None, street: Some("palm".into()) });
    if let Some(row) = names.iter().find_map(|n| own(n).filter(|&i| k.rows[i].model)) {
        let step = if k.rows[row].key.contains(' ') { Step::Species } else { Step::Genus };
        return found(row, step);
    }
    if family.as_deref() == Some(PALMS) || names.iter().any(|n| own(n).is_some_and(|i| k.rows[i].palm)) {
        return palm();
    }
    for n in &names {
        if let Some(row) = closest(want, |r| genus(&r.key) == genus(n)) {
            return found(row, Step::Genus);
        }
    }
    let needle = want.leaves.map(|l| l == Leaves::Needleleaved);
    let same_leaf = |r: &Kin| needle.is_none_or(|n| n == r.needle);
    if let Some(f) = &family
        && let Some(row) = closest(want, |r| r.family.as_ref() == Some(f) && same_leaf(r))
    {
        return found(row, Step::Family);
    }
    if needle.is_none() && want.shape.is_none() && want.cycle.is_none() {
        return None;
    }
    found(closest(want, same_leaf)?, Step::Habit)
}

/// What draws a plant of the list.
pub fn of_plant(p: &PlantType) -> StandIn {
    let want = Want {
        names: std::iter::once(&p.latin).chain(&p.aka).cloned().collect(),
        family: None,
        leaves: Some(p.leaves),
        cycle: p.cycle,
        shape: Some((p.crown_m[0] + p.crown_m[1]) / (p.height_m[0] + p.height_m[1])),
        height_m: Some(mid(p.height_m)),
    };
    let none = StandIn { step: Step::NotDrawn, row: None, street: None };
    match p.form {
        Form::Palm => tree(&want)
            .filter(|s| s.step == Step::Species)
            .unwrap_or(StandIn { step: Step::Habit, row: None, street: Some("palm".into()) }),
        Form::Broadleaf | Form::Conifer => tree(&want).unwrap_or(none),
        // a tree of another species is no shrub or herb.
        Form::Shrub | Form::Herb => match (tree(&want).filter(|s| s.step == Step::Species), &p.draw) {
            (Some(own), _) => own,
            (None, Draw::Ground(_)) => StandIn { step: Step::Ground, ..none },
            _ => none,
        },
    }
}

/// One mapped tree as it is to be drawn, in the survey's x/z metres.
#[derive(Clone, Debug, PartialEq)]
pub struct Tree {
    pub key: u64,
    pub ordinal: u32,
    pub pos: [f64; 2],
    pub height_m: f32,
    pub crown_m: f32,
    pub seed: u64,
    /// The map named its species or genus and that name chose the model.
    pub mapped_name: bool,
    pub stand_in: StandIn,
}

/// The stand-in of the species or genus the map itself names.
fn mapped(tags: &Tags, shape: f32, height_m: f32) -> Option<StandIn> {
    let tag = |k: &str| tags.get(k).cloned();
    let names: Vec<String> = tag("species").or_else(|| tag("taxon")).into_iter().chain(tag("genus")).collect();
    if names.is_empty() {
        return None;
    }
    let leaves = match tags.get("leaf_type").map(String::as_str) {
        Some("broadleaved") => Some(Leaves::Broadleaved),
        Some("needleleaved") => Some(Leaves::Needleleaved),
        _ => None,
    };
    let cycle = match tags.get("leaf_cycle").map(String::as_str) {
        Some("deciduous") => Some(Cycle::Deciduous),
        Some("evergreen") => Some(Cycle::Evergreen),
        _ => None,
    };
    let want = Want { names, family: None, leaves: None, cycle: None, shape: Some(shape), height_m: Some(height_m) };
    // leaf tags narrow relatives only when the map gives them.
    let want = Want { leaves, cycle, ..want };
    tree(&want).filter(|s| matches!(s.step, Step::Species | Step::Genus | Step::Family) || s.street.as_deref() == Some("palm"))
}

/// Every mapped tree and row of a region with its model, in the survey's order.
/// A species or genus the map names chooses the model even where the region's
/// plant list has no such plant; its mature size then comes from the species
/// table, unless the map gives one.
pub fn planted(catalog: &Catalog, survey: &TreeSurvey, region: &str) -> Vec<Tree> {
    let all = catalog.plant_trees(survey, region);
    // the mapped trees come first, then the rows'.
    let single = catalog.plant_trees(&TreeSurvey { trees: survey.trees.clone(), rows: Vec::new() }, region).len();
    let of_nodes: BTreeMap<u64, &Tags> = survey.trees.iter().map(|t| (t.key, &t.tags)).collect();
    let of_ways: BTreeMap<u64, &Tags> = survey.rows.iter().map(|r| (r.key, &r.tags)).collect();
    let plants: Vec<StandIn> = catalog.plants.iter().map(of_plant).collect();
    all.into_iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let tags = *if i < single { &of_nodes } else { &of_ways }.get(&p.key)?;
            let shape = p.pick.crown_m / p.pick.height_m;
            let named = mapped(tags, shape, p.pick.height_m);
            let mapped_name = named.is_some();
            let stand_in = named.unwrap_or_else(|| plants[p.pick.plant].clone());
            let (mut height_m, mut crown_m) = (p.pick.height_m, p.pick.crown_m);
            if let Some(row) = stand_in.row.filter(|_| mapped_name && stand_in.step == Step::Species) {
                let k = &kinship().rows[row];
                if let Some([lo, hi]) = k.height_m {
                    if !tags.contains_key("height") {
                        height_m = lo + (hi - lo) * ((p.pick.seed >> 40) as f32 / (1u64 << 24) as f32);
                    }
                    // a mapped height still takes the named species' proportions.
                    if !tags.contains_key("diameter_crown") {
                        crown_m = height_m * k.spread_m.map_or(shape, |s| mid(s) / mid([lo, hi]));
                    }
                }
            }
            Some(Tree { key: p.key, ordinal: p.ordinal, pos: p.pos, height_m, crown_m, seed: p.pick.seed, mapped_name, stand_in })
        })
        .collect()
}

#[cfg(test)]
mod tests;
