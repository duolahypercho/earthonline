//! The San Francisco street-tree species table (`data/sf-tree-species-v1.json`, built by
//! `scripts/world-data/build-sf-tree-species.py` from the DataSF Street Tree List's names and
//! cited botany; sources, licences and digest in its NOTICE).
//!
//! Every raw species name of the list (`public/data/sf/sf-tree-sizes.json.gz`, 658) maps to one
//! row: a taxon with cultivars, synonyms and misspellings merged, or a record that names no taxon.
//! A row has one of twelve archetypes (the later generator's forms) and, until that generator
//! draws them, the street form of today's twelve (`eztree::street_tree_species`) it draws as.
//!
//! * `--species-table`: a list tree joined to a record (`tree_survey`) draws as its row's (or
//!   its cultivar's) street form, in place of `eztree::GENUS_MODELS` / `SPECIES_MODELS`, which
//!   stay for the switch's off path; a palm row keeps the game's palm (`street_form` None).
//! * `--allometry-fix`: a DBH-sized tree's crown over its height is held to its archetype's
//!   range (`crown_per_height`, from the cited taxa of that archetype), unless a cited override
//!   (eo-data `tree_sizes::Override`) already holds its species.

use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};

/// The table, as shipped.
pub const SPECIES_TABLE_JSON: &str = include_str!("../../data/sf-tree-species-v1.json");

/// One row: a taxon, or a kind of record that names none.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Row {
    /// "Tristaniopsis laurina", "Arbutus 'Marina'", "Fraxinus", "Unidentified tree".
    pub key: String,
    pub common: Option<String>,
    pub family: Option<String>,
    /// species, cultivar, genus or special.
    pub rank: String,
    /// One of `ARCHETYPES`.
    pub archetype: String,
    /// The street form it draws as under `--species-table`; None for a palm (the game's palm).
    pub street_form: Option<String>,
    #[serde(default)]
    pub cultivars: BTreeMap<String, Cultivar>,
    /// Where a row no cited taxon covers took its habit: genus, family, plant-finder, default, special.
    pub fallback: Option<String>,
    /// The list's trees it covers.
    pub trees: usize,
    /// Where the SF Plant Finder identifies a plant type.
    pub plant_finder: Option<PlantFinder>,
    /// The raw list names it covers.
    pub names: Vec<String>,
    /// The leaf as the row's sources describe it (None: the row has none).
    #[serde(default)]
    pub leaf: Option<Leaf>,
}

/// A row's leaf (the table's `leaf`; only what the generator reads).
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Leaf {
    /// The blade's length, shortest and longest (cm), as the row's sources give it (either may be
    /// missing).
    pub length_cm: Option<[Option<f64>; 2]>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlantFinder {
    pub plant_type: String,
}

/// A cultivar whose habit differs from its row's.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Cultivar {
    pub street_form: Option<String>,
    pub archetype: Option<String>,
    pub note: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Archetype {
    pub street_form: Option<String>,
    /// [lo, hi] of crown diameter over height (None: no clamp).
    pub crown_per_height: Option<[f64; 2]>,
}

#[derive(Clone, Debug, Deserialize)]
struct NameEntry {
    row: usize,
    cultivar: Option<String>,
}

#[derive(Deserialize)]
struct TableFile {
    archetypes: BTreeMap<String, Archetype>,
    rows: Vec<Row>,
    names: BTreeMap<String, NameEntry>,
}

/// The twelve archetypes, in the plan's order.
pub const ARCHETYPES: [&str; 12] = ["dome", "oval", "flowering-deciduous", "multi-stem", "columnar", "round-deciduous", "vase", "weeping", "palm", "conifer", "eucalypt", "umbrella"];

pub struct SpeciesTable {
    pub rows: Vec<Row>,
    pub archetypes: BTreeMap<String, Archetype>,
    names: HashMap<String, (usize, Option<String>)>,
}

impl SpeciesTable {
    /// The shipped table, parsed once.
    pub fn get() -> Result<&'static SpeciesTable> {
        static T: std::sync::OnceLock<std::result::Result<SpeciesTable, String>> = std::sync::OnceLock::new();
        T.get_or_init(|| Self::parse(SPECIES_TABLE_JSON).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow!("sf-tree-species-v1.json: {e}"))
    }

    pub fn parse(json: &str) -> Result<Self> {
        let f: TableFile = serde_json::from_str(json).context("sf-tree-species-v1.json")?;
        for a in ARCHETYPES {
            anyhow::ensure!(f.archetypes.contains_key(a), "archetype {a} missing");
        }
        for r in &f.rows {
            anyhow::ensure!(f.archetypes.contains_key(&r.archetype), "row {}: archetype {}", r.key, r.archetype);
        }
        let mut names = HashMap::with_capacity(f.names.len());
        for (raw, e) in f.names {
            anyhow::ensure!(e.row < f.rows.len(), "name {raw:?}: row {}", e.row);
            names.insert(raw, (e.row, e.cultivar));
        }
        Ok(Self { rows: f.rows, archetypes: f.archetypes, names })
    }

    /// Zero-based index in the source catalogue, including its name aliases.
    pub fn row_index(&self, raw: &str) -> Option<usize> {
        self.names.get(raw).map(|(i, _)| *i)
    }

    /// The row (and cultivar, where it has a habit of its own) of a raw list name
    /// ("Magnolia grandiflora 'Little Gem' :: Little Gem Magnolia").
    pub fn of_name(&self, raw: &str) -> Option<(&Row, Option<&Cultivar>)> {
        let (i, cv) = self.names.get(raw)?;
        let row = &self.rows[*i];
        Some((row, cv.as_ref().and_then(|c| row.cultivars.get(c))))
    }

    /// How many raw names the table maps.
    pub fn name_count(&self) -> usize {
        self.names.len()
    }

    /// The street form a raw name draws as: its cultivar's, else its row's; None for a palm row
    /// or a name not in the table.
    pub fn street_form(&self, raw: &str) -> Option<&str> {
        let (row, cv) = self.of_name(raw)?;
        cv.and_then(|c| c.street_form.as_deref()).or(row.street_form.as_deref())
    }

    /// The archetype a raw name draws as (its cultivar's, else its row's).
    pub fn archetype(&self, raw: &str) -> Option<&str> {
        let (row, cv) = self.of_name(raw)?;
        Some(cv.and_then(|c| c.archetype.as_deref()).unwrap_or(&row.archetype))
    }

    /// (`--arbor-fit`) The longest leaf (metres) of the row keyed `key` (its taxon, "Platanus x
    /// hispanica"), where the row gives one.
    pub fn longest_leaf_m(&self, key: &str) -> Option<f64> {
        let l = self.rows.iter().find(|r| r.key == key)?.leaf.as_ref()?.length_cm?;
        l[1].filter(|v| v.is_finite() && *v > 0.0).map(|v| v / 100.0)
    }

    /// (`--allometry-fix`) The crown-over-height range of a raw name's archetype, where it has one.
    pub fn crown_per_height(&self, raw: &str) -> Option<[f64; 2]> {
        self.archetypes.get(self.archetype(raw)?)?.crown_per_height
    }
}

/// (`--species-table`) The street variant a raw list name draws as, in the leaf state an overlay
/// observed (as `eztree::species_tree_variant`); None where the table names no form (a palm, a
/// name not in it) or one past `variants`.
pub fn table_tree_variant(raw: &str, variants: usize, leaf: Option<&str>) -> Option<usize> {
    let d = crate::eztree::EzData::get().ok()?;
    let form = SpeciesTable::get().ok()?.street_form(raw)?;
    let base = d.street.species.iter().position(|s| s == form).filter(|&i| i < variants)?;
    let alt = leaf.and_then(|l| d.species.get(&d.street.species[base]).and_then(|s| s.leaf_states.get(l)));
    Some(alt.and_then(|a| d.street.species.iter().position(|s| s == a)).filter(|&i| i < variants).unwrap_or(base))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_draws_as_a_street_form_that_exists() {
        let t = SpeciesTable::get().unwrap();
        let forms = crate::eztree::street_tree_species().unwrap();
        for r in &t.rows {
            match (&r.street_form, r.archetype.as_str()) {
                (None, "palm") => {}
                (Some(f), _) => assert!(forms.contains(f), "{}: {f}", r.key),
                (None, a) => panic!("{}: no street form for archetype {a}", r.key),
            }
            for (c, cv) in &r.cultivars {
                if let Some(f) = &cv.street_form {
                    assert!(forms.contains(f), "{} {c}: {f}", r.key);
                }
            }
        }
        for (a, x) in &t.archetypes {
            if let Some([lo, hi]) = x.crown_per_height {
                assert!(lo > 0.0 && lo <= hi && hi < 3.0, "{a}: {lo} {hi}");
            }
        }
    }

    #[test]
    fn cultivars_and_merges_resolve() {
        let t = SpeciesTable::get().unwrap();
        let (row, cv) = t.of_name("Magnolia grandiflora 'Little Gem' :: Little Gem Magnolia").unwrap();
        assert_eq!(row.key, "Magnolia grandiflora");
        assert_eq!(cv.and_then(|c| c.street_form.as_deref()), Some("street-dome"));
        assert_eq!(t.street_form("Magnolia grandiflora :: Southern Magnolia"), Some("street-full"));
        for raw in ["Ficus retusa nitida :: Banyan Fig", "Ficus nitida :: Laurel Fig", "Ficus microcarpa nitida 'Green Gem' :: Indian Laurel Fig Tree 'Green Gem'"] {
            assert_eq!(t.of_name(raw).unwrap().0.key, "Ficus microcarpa", "{raw}");
        }
        assert_eq!(t.of_name("Podocarpus gracilor :: Fern Pine").unwrap().0.key, "Afrocarpus gracilior");
        assert_eq!(t.of_name("Tristaniopsis laurina 'Elegant' :: Small-leaf Tristania 'Elegant'").unwrap().0.key, "Tristaniopsis laurina");
        assert_eq!(t.of_name("Prunus serrulata 'Kwanzan' :: Kwanzan Flowering Cherry").unwrap().0.key, "Prunus serrulata");
        assert_eq!(t.of_name("Washingtonia robusta :: Mexican Fan Palm").unwrap().0.street_form, None);
        assert_eq!(t.of_name("Tree(s) ::").unwrap().0.key, "Unidentified tree");
        assert!(t.of_name("not a list name").is_none());
    }
}
